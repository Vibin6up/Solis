"""Persistent CPU-only ``solisd`` daemon attached read-only to ``/dev/shm``.

Hard safety guarantees:
- Strictly READ-ONLY on ``/dev/shm/<shm_name>`` (``create=False``, ``close(unlink=False)``).
- Never modifies ``SolisCore`` weights mid-conversation; appends high-surprise /
  off-manifold candidates to a bounded, atomic local inbox queue
  (``<state-dir>/inbox.jsonl`` + ``<state-dir>/inbox_vectors.bin``).
- Handles segment absence and clean reconnect without crashing.
- Keeps GPU 0 VRAM delta at ``+0.00 MiB`` (CPU-only execution).
- Exposes an **opt-in** read-only local Unix domain socket (disabled by default)
  for external top-k retrieval queries returning ``polyphase_n3`` uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import threading
import time
from typing import Any
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from localrsi import PLATONIC_DIM_256
from localrsi.bus.platonic_shm import PLATONIC_TAP_MAGIC, PlatonicShmBus
from localrsi.sleep.surprise_gate import ShockSource
from localrsi.solis.bessel_context import Rank2CayleyContextSpinor
from localrsi.solis.coherence_ingest import text_to_unit_vec
from localrsi.solis.identity import HouseholdMemoryStore
from localrsi.solis.state_lock import (
    DaemonInstanceLock,
    atomic_write_text,
    chmod_private,
    ensure_state_dir,
    peer_uid,
    state_lock,
    validate_socket_path_for_bind,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _gpu0_used_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info(0)
    return float((total - free) / (1024.0 * 1024.0))


class InboxStore:
    """Bounded, atomic local inbox queue backed by ``inbox.jsonl`` + ``inbox_vectors.bin``."""

    def __init__(
        self,
        state_dir: str | Path,
        dim: int = PLATONIC_DIM_256,
        max_items: int = 1024,
    ) -> None:
        self.state_dir = ensure_state_dir(state_dir)
        self.dim = int(dim)
        self.max_items = int(max_items)
        self.jsonl_path = self.state_dir / "inbox.jsonl"
        self.vec_path = self.state_dir / "inbox_vectors.bin"
        self._lock = threading.Lock()

    def _read_entries_unlocked(self) -> list[dict[str, Any]]:
        if not self.jsonl_path.is_file():
            return []
        entries: list[dict[str, Any]] = []
        for line in self.jsonl_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                entries.append(json.loads(s))
            except json.JSONDecodeError:
                continue
        return entries

    def _rewrite_unlocked(
        self, entries: list[dict[str, Any]], vectors: list[tuple[np.ndarray, np.ndarray]]
    ) -> None:
        vec_tmp = self.vec_path.with_suffix(".bin.tmp")
        jsonl_tmp = self.jsonl_path.with_suffix(".jsonl.tmp")
        new_entries: list[dict[str, Any]] = []
        offset = 0
        with vec_tmp.open("wb") as vf:
            for meta, (k_arr, v_arr) in zip(entries, vectors, strict=True):
                kb = np.ascontiguousarray(k_arr, dtype="<f4").tobytes()
                vb = np.ascontiguousarray(v_arr, dtype="<f4").tobytes()
                vf.write(kb)
                vf.write(vb)
                updated = dict(meta)
                updated["vec_offset_bytes"] = offset
                updated["vec_dim"] = self.dim
                new_entries.append(updated)
                offset += len(kb) + len(vb)
        chmod_private(vec_tmp, 0o600)
        os.replace(vec_tmp, self.vec_path)

        content = "".join(json.dumps(e, sort_keys=True) + "\n" for e in new_entries)
        jsonl_tmp.write_text(content, encoding="utf-8")
        chmod_private(jsonl_tmp, 0o600)
        os.replace(jsonl_tmp, self.jsonl_path)

    def _load_vec_pair_unlocked(self, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        dim = int(meta.get("vec_dim", self.dim))
        nbytes = dim * 4
        offset = int(meta["vec_offset_bytes"])
        with self.vec_path.open("rb") as vf:
            vf.seek(offset)
            raw = vf.read(2 * nbytes)
        if len(raw) != 2 * nbytes:
            raise IOError(f"Short read in {self.vec_path} at offset {offset}.")
        k_arr = np.frombuffer(raw[:nbytes], dtype="<f4").copy()
        v_arr = np.frombuffer(raw[nbytes:], dtype="<f4").copy()
        return k_arr, v_arr

    def append(
        self,
        episode_id: str,
        key_vec: np.ndarray | torch.Tensor,
        target_vec: np.ndarray | torch.Tensor,
        source: str = ShockSource.CROSS_MODAL_DISAGREEMENT.value,
        phase_variance: float = 0.0,
        mean_lyapunov: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically append a candidate episode, enforcing ``max_items`` bound."""
        k_np = (
            key_vec.detach().cpu().to(torch.float32).numpy().reshape(-1)
            if isinstance(key_vec, torch.Tensor)
            else np.asarray(key_vec, dtype=np.float32).reshape(-1)
        )
        v_np = (
            target_vec.detach().cpu().to(torch.float32).numpy().reshape(-1)
            if isinstance(target_vec, torch.Tensor)
            else np.asarray(target_vec, dtype=np.float32).reshape(-1)
        )
        if k_np.size != self.dim or v_np.size != self.dim:
            raise ValueError(f"Expected vectors of length {self.dim}, got {k_np.size} and {v_np.size}.")

        meta: dict[str, Any] = {
            "episode_id": str(episode_id),
            "source": str(source),
            "created_utc": _utc_now(),
            "phase_variance": float(phase_variance),
            "mean_lyapunov": float(mean_lyapunov),
            "vec_dim": self.dim,
            "metadata": dict(metadata or {}),
        }

        with state_lock(self.state_dir, exclusive=True), self._lock:
            existing = self._read_entries_unlocked()
            if len(existing) + 1 > self.max_items and self.vec_path.is_file():
                keep_n = max(0, self.max_items - 1)
                kept_meta = existing[-keep_n:] if keep_n > 0 else []
                kept_vecs = [self._load_vec_pair_unlocked(m) for m in kept_meta]
                kept_meta.append(meta)
                kept_vecs.append((k_np, v_np))
                self._rewrite_unlocked(kept_meta, kept_vecs)
                meta["vec_offset_bytes"] = (len(kept_meta) - 1) * 2 * self.dim * 4
                return meta

            offset = self.vec_path.stat().st_size if self.vec_path.is_file() else 0
            fd = os.open(str(self.vec_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            chmod_private(self.vec_path, 0o600)
            with os.fdopen(fd, "ab") as vf:
                vf.write(np.ascontiguousarray(k_np, dtype="<f4").tobytes())
                vf.write(np.ascontiguousarray(v_np, dtype="<f4").tobytes())
                vf.flush()
            meta["vec_offset_bytes"] = int(offset)

            entries = list(existing)
            entries.append(meta)
            atomic_write_text(
                self.jsonl_path,
                "".join(json.dumps(e, sort_keys=True) + "\n" for e in entries),
                mode=0o600,
            )
            return meta

    def read_pending(self) -> list[dict[str, Any]]:
        """Return all pending episodes with decoded ``float32`` ``key`` and ``target`` tensors."""
        with state_lock(self.state_dir, exclusive=False), self._lock:
            entries = self._read_entries_unlocked()
            if not entries or not self.vec_path.is_file():
                return []
            out: list[dict[str, Any]] = []
            for meta in entries:
                try:
                    k_np, v_np = self._load_vec_pair_unlocked(meta)
                except (KeyError, IOError, OSError):
                    continue
                item = dict(meta)
                item["key"] = torch.from_numpy(k_np)
                item["target"] = torch.from_numpy(v_np)
                out.append(item)
            return out

    def clear_ids(self, episode_ids: set[str]) -> int:
        """Atomically remove drained ``episode_ids`` and compact vector storage."""
        if not episode_ids:
            return 0
        with state_lock(self.state_dir, exclusive=True), self._lock:
            entries = self._read_entries_unlocked()
            if not entries:
                return 0
            kept_meta: list[dict[str, Any]] = []
            kept_vecs: list[tuple[np.ndarray, np.ndarray]] = []
            removed = 0
            for meta in entries:
                if meta.get("episode_id") in episode_ids:
                    removed += 1
                    continue
                if self.vec_path.is_file():
                    try:
                        pair = self._load_vec_pair_unlocked(meta)
                    except (KeyError, IOError, OSError):
                        removed += 1
                        continue
                    kept_meta.append(meta)
                    kept_vecs.append(pair)
            if removed > 0:
                self._rewrite_unlocked(kept_meta, kept_vecs)
            return removed

    def count(self) -> int:
        with state_lock(self.state_dir, exclusive=False), self._lock:
            return len(self._read_entries_unlocked())


@dataclass
class SolisDaemonConfig:
    """Configuration for the CPU-only read-only ``solisd`` daemon."""

    shm_name: str = "strata_platonic_tap"
    state_dir: Path = Path(".solis_state")
    read_only: bool = True
    retrieval_socket: Path | None = None
    num_steps: int = 8
    n_phases: int = 3
    surprise_var_threshold: float = 0.055
    surprise_lyapunov_threshold: float = 0.0
    poll_interval_s: float = 0.002
    reconnect_interval_s: float = 0.05
    max_inbox_items: int = 1024
    max_frames: int | None = None
    use_context_spinor: bool = True
    context_tau_scale: float = 0.35
    context_blend: float = 0.35

    def __post_init__(self) -> None:
        self.state_dir = Path(self.state_dir)
        if self.retrieval_socket is not None:
            self.retrieval_socket = Path(self.retrieval_socket)
        if not self.read_only:
            raise ValueError("solisd strictly enforces read_only=True on /dev/shm.")
        if self.n_phases < 1:
            raise ValueError(f"n_phases must be >= 1, got {self.n_phases}.")


class SolisDaemon:
    """Persistent read-only CPU daemon polling ``/dev/shm`` with opt-in Unix retrieval socket."""

    def __init__(self, config: SolisDaemonConfig) -> None:
        self.config = config
        self.store = HouseholdMemoryStore(state_dir=config.state_dir)
        self.store.core.to("cpu")
        self.inbox = InboxStore(
            state_dir=config.state_dir,
            dim=self.store.core.platonic_dim,
            max_items=config.max_inbox_items,
        )
        self.status_path = config.state_dir / "solisd_status.json"
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._daemon_lock = DaemonInstanceLock(config.state_dir)
        self._ledger_stamp: tuple[int, int, int] | None = self._current_ledger_stamp()
        self._bus: PlatonicShmBus | None = None
        self._last_write_seq: int = 0
        self._last_barge_epoch: int | None = None
        self._sock: socket.socket | None = None
        self._sock_thread: threading.Thread | None = None
        self.context_spinor: Rank2CayleyContextSpinor | None = (
            Rank2CayleyContextSpinor(
                dim=self.store.core.platonic_dim,
                tau_scale=config.context_tau_scale,
                device="cpu",
            )
            if config.use_context_spinor
            else None
        )

        self._gpu0_start_mib = _gpu0_used_mib()
        self.stats: dict[str, Any] = {
            "shm_name": config.shm_name,
            "read_only": True,
            "connected": False,
            "magic_hex": hex(PLATONIC_TAP_MAGIC),
            "frames_processed": 0,
            "frames_dropped": 0,
            "crc_failures": 0,
            "surprise_queued": 0,
            "barge_in_flushes": 0,
            "reconnects": 0,
            "socket_queries": 0,
            "gpu0_delta_mib": 0.0,
            "last_phase_variance": 0.0,
            "last_mean_lyapunov": 0.0,
            "context_spinor_enabled": bool(config.use_context_spinor),
            "context_spinor_initialized": False,
            "context_spinor_updates": 0,
            "context_spinor_resets": 0,
            "context_spinor_norm": 0.0,
            "context_spinor_max_norm_error": 0.0,
            "started_utc": _utc_now(),
            "stopped_utc": None,
        }

    def request_stop(self) -> None:
        self._stop_event.set()

    def _try_connect(self) -> bool:
        shm_path = Path("/dev/shm") / self.config.shm_name.lstrip("/")
        if not shm_path.exists():
            return False
        try:
            bus = PlatonicShmBus(name=self.config.shm_name, create=False)
        except (FileNotFoundError, RuntimeError, OSError):
            return False
        self._bus = bus
        w_seq, epoch, _hdr_flags, valid_floor = bus._read_seq_state()
        # On fresh connect start at valid_floor (capped to ring capacity) so existing
        # ready frames in a replayed ring are consumed without dropping them.
        self._last_write_seq = max(int(valid_floor), int(w_seq) - bus.capacity, 0)
        self._last_barge_epoch = int(epoch)
        self.stats["connected"] = True
        self.stats["reconnects"] += 1
        return True

    def _close_bus(self) -> None:
        if self._bus is not None:
            try:
                self._bus.close(unlink=False)
            except Exception:
                pass
            self._bus = None
        self.stats["connected"] = False

    def _process_available_frames(self) -> int:
        if self._bus is None:
            if not self._try_connect():
                return 0
        assert self._bus is not None
        shm_path = Path("/dev/shm") / self.config.shm_name.lstrip("/")
        if not shm_path.exists():
            self._close_bus()
            return 0

        try:
            w_seq, epoch, _hdr_flags, valid_floor = self._bus._read_seq_state()
        except Exception:
            self._close_bus()
            return 0

        if self._last_barge_epoch is not None and epoch != self._last_barge_epoch:
            self._last_barge_epoch = int(epoch)
            self._last_write_seq = max(int(valid_floor), int(w_seq))
            self.stats["barge_in_flushes"] += 1
            with self._state_lock:
                if self.context_spinor is not None:
                    self.context_spinor.reset()
                    self.stats["context_spinor_resets"] += 1
                    self.stats["context_spinor_initialized"] = False
                    self.stats["context_spinor_norm"] = 0.0
            return 0

        self._last_barge_epoch = int(epoch)
        if w_seq <= self._last_write_seq:
            return 0

        min_retained = max(int(valid_floor), int(w_seq) - self._bus.capacity, 0)
        if self._last_write_seq < min_retained:
            self.stats["frames_dropped"] += int(min_retained - self._last_write_seq)
            self._last_write_seq = min_retained

        processed = 0
        while self._last_write_seq < w_seq and not self._stop_event.is_set():
            if self.config.max_frames is not None and self.stats["frames_processed"] >= self.config.max_frames:
                self._stop_event.set()
                break
            seq_idx = self._last_write_seq
            self._last_write_seq += 1
            frame = self._bus._decode_slot(seq_idx, epoch, verify_crc=True)
            if frame is None:
                self.stats["crc_failures"] += 1
                continue

            with self._state_lock:
                pair = self.store.core.refine_from_bus(
                    self._bus,
                    out_bus=None,
                    num_steps=self.config.num_steps,
                    verify_crc=True,
                    track_lyapunov=True,
                    device="cpu",
                    frame=frame,
                    n_phases_override=self.config.n_phases,
                )
                if pair is not None and self.context_spinor is not None:
                    st_vec = self.context_spinor.update(pair[1].refined_key)
                    st_norm = float(torch.linalg.vector_norm(st_vec, ord=2).item())
                    st_err = abs(st_norm - 1.0)
                    self.stats["context_spinor_initialized"] = True
                    self.stats["context_spinor_updates"] += 1
                    self.stats["context_spinor_norm"] = st_norm
                    if st_err > self.stats["context_spinor_max_norm_error"]:
                        self.stats["context_spinor_max_norm_error"] = st_err
            if pair is None:
                continue
            _fr, res = pair
            pvar = float(res.mean_phase_variance)
            lam = float(res.trace.mean_lyapunov) if res.trace is not None else 0.0
            self.stats["frames_processed"] += 1
            self.stats["last_phase_variance"] = pvar
            self.stats["last_mean_lyapunov"] = lam
            processed += 1

            is_surprising = (
                pvar >= self.config.surprise_var_threshold
                or lam >= self.config.surprise_lyapunov_threshold
            )
            if is_surprising:
                ep_id = f"solisd-{frame.seq_id}-{frame.token_idx}-{uuid.uuid4().hex[:6]}"
                self.inbox.append(
                    episode_id=ep_id,
                    key_vec=frame.coords,
                    target_vec=frame.coords,
                    source=ShockSource.CROSS_MODAL_DISAGREEMENT.value,
                    phase_variance=pvar,
                    mean_lyapunov=lam,
                    metadata={
                        "seq_id": int(frame.seq_id),
                        "token_idx": int(frame.token_idx),
                        "token_id": int(frame.token_id),
                        "layer_idx": int(frame.layer_idx),
                    },
                )
                self.stats["surprise_queued"] += 1

        self.stats["gpu0_delta_mib"] = round(_gpu0_used_mib() - self._gpu0_start_mib, 4)
        return processed

    def _current_ledger_stamp(self) -> tuple[int, int, int] | None:
        try:
            st = os.stat(self.store.ledger_path)
        except FileNotFoundError:
            return None
        return (int(st.st_ino), int(st.st_ctime_ns), int(st.st_size))

    def _reload_ledger_if_changed_unlocked(self) -> bool:
        """Hot-reload store when ``ledger.json`` changes or disappears on disk.

        Caller must hold ``state_lock(exclusive=False)`` and ``self._state_lock``.
        """
        stamp = self._current_ledger_stamp()
        if stamp == self._ledger_stamp:
            return False
        if stamp is None:
            self.store.records = {}
            self.store.checkpoints = []
            self.store.auto_mitosis = None
            with torch.no_grad():
                self.store.core.holographic.field.zero_()
            self.store.core._invalidate_cpu_cache()
            self._ledger_stamp = None
            return True
        self.store.load()
        self.store.core.to("cpu")
        self._ledger_stamp = stamp
        return True

    def _handle_socket_request(self, req: dict[str, Any]) -> dict[str, Any]:
        op = str(req.get("op", "status"))
        if op not in {"status", "query"}:
            return {"ok": False, "error": f"unknown op {op!r}"}

        try:
            lock_cm = state_lock(self.config.state_dir, exclusive=False, nonblocking=True)
            lock_cm.__enter__()
        except BlockingIOError:
            return {"ok": False, "busy": True, "error": "state_locked"}

        try:
            if op == "status":
                with self._state_lock:
                    self._reload_ledger_if_changed_unlocked()
                    snap = dict(self.stats)
                    snap["memory_count"] = sum(
                        1 for r in self.store.records.values() if r.status == "active"
                    )
                    snap["inbox_count"] = self.inbox.count()
                return {"ok": True, "status": snap}

            raw_vec = req.get("vector")
            raw_text = req.get("text")
            dim = self.store.core.platonic_dim
            if raw_vec is not None:
                if not isinstance(raw_vec, list) or len(raw_vec) != dim:
                    return {
                        "ok": False,
                        "error": f"vector must be a list of {dim} floats",
                    }
                try:
                    q_t = torch.tensor(raw_vec, dtype=torch.float32, device="cpu")
                except (TypeError, ValueError):
                    return {"ok": False, "error": "vector must contain numeric values"}
                if not torch.isfinite(q_t).all():
                    return {"ok": False, "error": "vector must contain only finite numbers"}
            elif raw_text is not None:
                if not isinstance(raw_text, str) or not raw_text.strip():
                    return {"ok": False, "error": "text must be a non-empty string"}
                vec_np = text_to_unit_vec(raw_text, dim=dim)
                q_t = torch.from_numpy(vec_np).to(dtype=torch.float32, device="cpu") * (
                    float(dim) ** 0.5
                )
            else:
                return {
                    "ok": False,
                    "error": f"query requires either 'vector' ({dim} floats) or non-empty 'text'",
                }

            top_k = max(1, int(req.get("top_k", 5)))
            num_steps = int(req.get("num_steps", self.config.num_steps))
            use_ctx = bool(req.get("use_context", False))
            domain_filter = req.get("domain")

            with self._state_lock:
                self._reload_ledger_if_changed_unlocked()
                if use_ctx and self.context_spinor is not None and self.context_spinor.initialized:
                    q_t = self.context_spinor.disambiguate_cue(
                        q_t, context_blend=self.config.context_blend
                    )
                res = self.store.core.refine_key(
                    q_t,
                    num_steps=num_steps,
                    track_lyapunov=True,
                    n_phases_override=self.config.n_phases,
                )
                active_recs = [r for r in self.store.records.values() if r.status == "active"]
                if domain_filter is not None:
                    domain_str = str(domain_filter)
                    active_recs = [r for r in active_recs if r.domain == domain_str]
                matches: list[dict[str, Any]] = []
                if active_recs:
                    mat = torch.tensor([r.key for r in active_recs], dtype=torch.float32)
                    qn = F.normalize(res.refined_key.unsqueeze(0), dim=-1)
                    mn = F.normalize(mat, dim=-1)
                    sims = (qn @ mn.T).squeeze(0)
                    k_eff = min(top_k, len(active_recs))
                    vals, idxs = torch.topk(sims, k=k_eff)
                    for v, i in zip(vals.tolist(), idxs.tolist()):
                        rec = active_recs[i]
                        matches.append(
                            {
                                "memory_id": rec.memory_id,
                                "label": rec.label,
                                "domain": rec.domain,
                                "cosine": float(v),
                            }
                        )
                self.stats["socket_queries"] += 1
            return {
                "ok": True,
                "matches": matches,
                "phase_variance": float(res.mean_phase_variance),
                "mean_lyapunov": float(res.trace.mean_lyapunov) if res.trace is not None else 0.0,
                "latency_ms": float(res.latency_ms),
                "refined_vector": res.refined_key.tolist(),
            }
        finally:
            lock_cm.__exit__(None, None, None)

    def _serve_socket(self) -> None:
        assert self._sock is not None
        my_uid = os.geteuid()
        while not self._stop_event.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                uid = peer_uid(conn)
                if uid is not None and uid != my_uid:
                    continue
                conn.settimeout(2.0)
                buf = b""
                while b"\n" not in buf and len(buf) < 4 * 1024 * 1024:
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        break
                    if not chunk:
                        break
                    buf += chunk
                line = buf.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    req = json.loads(line)
                    resp = self._handle_socket_request(req)
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    pass

    def _start_socket_server(self) -> None:
        if self.config.retrieval_socket is None:
            return
        sock_path = self.config.retrieval_socket
        validate_socket_path_for_bind(sock_path)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(sock_path))
            os.chmod(sock_path, 0o600)
            srv.listen(8)
            srv.settimeout(0.1)
        except BaseException:
            srv.close()
            raise
        self._sock = srv
        self._sock_thread = threading.Thread(target=self._serve_socket, daemon=True)
        self._sock_thread.start()

    def _stop_socket_server(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._sock_thread is not None:
            self._sock_thread.join(timeout=2.0)
            self._sock_thread = None
        if self.config.retrieval_socket is not None and self.config.retrieval_socket.exists():
            try:
                self.config.retrieval_socket.unlink()
            except OSError:
                pass

    def write_status(self) -> None:
        payload = dict(self.stats)
        payload["inbox_count"] = self.inbox.count()
        atomic_write_text(
            self.status_path,
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            mode=0o600,
        )

    def run(self, install_signals: bool = True) -> dict[str, Any]:
        """Run the polling loop until stop requested or ``max_frames`` reached."""
        if install_signals:
            def _on_signal(_signum: int, _frame: object) -> None:
                self.request_stop()

            signal.signal(signal.SIGTERM, _on_signal)
            signal.signal(signal.SIGINT, _on_signal)

        self._daemon_lock.acquire()
        try:
            self._start_socket_server()
            self.write_status()
            while not self._stop_event.is_set():
                if self._bus is None:
                    if not self._try_connect():
                        self._stop_event.wait(self.config.reconnect_interval_s)
                        continue
                processed = self._process_available_frames()
                if processed == 0:
                    self._stop_event.wait(self.config.poll_interval_s)
        finally:
            self.stats["stopped_utc"] = _utc_now()
            self.stats["gpu0_delta_mib"] = round(_gpu0_used_mib() - self._gpu0_start_mib, 4)
            self._stop_socket_server()
            self._close_bus()
            self.write_status()
            self._daemon_lock.release()
        return dict(self.stats)


__all__ = ["InboxStore", "SolisDaemon", "SolisDaemonConfig"]
