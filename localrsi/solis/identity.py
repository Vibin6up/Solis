"""Household ownership & memory agency controls (``solis`` CLI).

All episodic bindings, structural words, and checkpoints live strictly on local
disk. Provides understandable controls to ``identify``, ``inspect``, ``correct``,
``export``, ``forget``, and atomically ``rollback`` what Solis remembers.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any
import uuid

import torch
from torch import Tensor

from localrsi import HARDWARE_PROFILE, SOLIS_IDENTITY, __version__
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.solis.state_lock import (
    atomic_write_text,
    chmod_private,
    ensure_state_dir,
    state_lock,
)
from localrsi.solis.vocabulary import StructuralVocabulary


def _atomic_save_torch(obj: Any, path: Path, mode: int = 0o600) -> None:
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        torch.save(obj, tmp)
        chmod_private(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class MemoryRecord:
    """Metadata and canonical vectors for a locally stored memory binding."""

    memory_id: str
    label: str
    domain: str
    source: str
    created_utc: str
    updated_utc: str
    key: list[float]
    value: list[float]
    status: str = "active"
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "label": self.label,
            "domain": self.domain,
            "source": self.source,
            "created_utc": self.created_utc,
            "updated_utc": self.updated_utc,
            "key": list(self.key),
            "value": list(self.value),
            "status": self.status,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryRecord:
        return cls(
            memory_id=str(data["memory_id"]),
            label=str(data.get("label", "")),
            domain=str(data.get("domain", "general")),
            source=str(data.get("source", "user")),
            created_utc=str(data.get("created_utc", "")),
            updated_utc=str(data.get("updated_utc", "")),
            key=[float(x) for x in data["key"]],
            value=[float(x) for x in data["value"]],
            status=str(data.get("status", "active")),
            provenance=dict(data.get("provenance", {})),
        )


class HouseholdMemoryStore:
    """Local-first persistent store coupling ``SolisCore`` memories, vocabulary, and rollback."""

    def __init__(
        self,
        state_dir: str | Path,
        core: SolisCore | None = None,
        vocabulary: StructuralVocabulary | None = None,
    ) -> None:
        self.state_dir = ensure_state_dir(state_dir)
        self.ckpt_dir = ensure_state_dir(self.state_dir / "checkpoints")
        self.ledger_path = self.state_dir / "ledger.json"
        self.vocab_path = self.state_dir / "vocabulary.json"
        self.field_path = self.state_dir / "solis_field.pt"
        self.mitosis_path = self.state_dir / "mitosis_channels.pt"

        self.core = core if core is not None else SolisCore(SolisCoreConfig())
        self.vocabulary = vocabulary if vocabulary is not None else StructuralVocabulary()
        self.auto_mitosis: Any = None
        self.records: dict[str, MemoryRecord] = {}
        self.checkpoints: list[str] = []

        if self.ledger_path.is_file():
            self.load()

    def identify(self) -> str:
        return SOLIS_IDENTITY

    def _to_unit_complex(self, vec: list[float] | Tensor) -> Tensor:
        """Isometrically pack real ``256``-PC key into unit ``complex64[128]``."""
        t = vec if isinstance(vec, Tensor) else torch.tensor(vec, dtype=torch.float32)
        tf = t.to(device=self.core.holographic.field.device, dtype=torch.float32)
        z = torch.complex(tf[..., 0::2], tf[..., 1::2]).to(dtype=torch.complex64)
        norm = torch.linalg.vector_norm(z, ord=2)
        return z / torch.clamp(norm, min=self.core.config.eps)

    def _measure_recall_norm(self, key_list: list[float]) -> float:
        z_k = self._to_unit_complex(key_list)
        recalled = self.core.holographic.read(z_k)
        return float(torch.linalg.vector_norm(recalled).item())

    def save(self) -> None:
        with state_lock(self.state_dir, exclusive=True):
            payload = {
                "identity": SOLIS_IDENTITY,
                "version": __version__,
                "checkpoints": list(self.checkpoints),
                "records": {mid: rec.to_dict() for mid, rec in sorted(self.records.items())},
            }
            # Commit sibling files first so ledger.json stamp updates only after
            # all referenced artifacts are completely replaced on disk.
            atomic_write_text(
                self.vocab_path,
                json.dumps(self.vocabulary.to_dict(), indent=2, sort_keys=True) + "\n",
                mode=0o600,
            )
            _atomic_save_torch(self.core.holographic.field.detach().cpu(), self.field_path, mode=0o600)
            if self.auto_mitosis is not None:
                _atomic_save_torch(self.auto_mitosis.state_dict(), self.mitosis_path, mode=0o600)
            elif self.mitosis_path.is_file():
                try:
                    self.mitosis_path.unlink()
                except FileNotFoundError:
                    pass
            atomic_write_text(
                self.ledger_path,
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                mode=0o600,
            )

    def load(self) -> None:
        with state_lock(self.state_dir, exclusive=False):
            if self.ledger_path.is_file():
                data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                self.checkpoints = list(data.get("checkpoints", []))
                self.records = {
                    mid: MemoryRecord.from_dict(rdata)
                    for mid, rdata in data.get("records", {}).items()
                }
            else:
                self.checkpoints = []
                self.records = {}
            if self.vocab_path.is_file():
                self.vocabulary = StructuralVocabulary.load_json(self.vocab_path)
            else:
                self.vocabulary = StructuralVocabulary()
            if self.field_path.is_file():
                saved_field = torch.load(
                    self.field_path,
                    map_location=self.core.holographic.field.device,
                    weights_only=True,
                )
                with torch.no_grad():
                    self.core.holographic.field.copy_(saved_field)
                self.core._invalidate_cpu_cache()
            elif not self.ledger_path.is_file():
                with torch.no_grad():
                    self.core.holographic.field.zero_()
                self.core._invalidate_cpu_cache()
            if self.mitosis_path.is_file():
                from localrsi.sleep.mitosis import AutoMitosisConsolidator

                m_state = torch.load(self.mitosis_path, map_location="cpu", weights_only=True)
                am = AutoMitosisConsolidator(core=self.core)
                am.load_state_dict(m_state)
                self.auto_mitosis = am
            else:
                self.auto_mitosis = None

    def checkpoint(self, tag: str = "") -> str:
        with state_lock(self.state_dir, exclusive=True):
            ckpt_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
            if tag:
                safe_tag = "".join(c for c in tag if c.isalnum() or c in "-_")[:24]
                if safe_tag:
                    ckpt_id = f"{ckpt_id}-{safe_tag}"
            target = ensure_state_dir(self.ckpt_dir / ckpt_id)
            payload = {
                "identity": SOLIS_IDENTITY,
                "version": __version__,
                "records": {mid: rec.to_dict() for mid, rec in sorted(self.records.items())},
            }
            atomic_write_text(
                target / "ledger.json",
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                mode=0o600,
            )
            atomic_write_text(
                target / "vocabulary.json",
                json.dumps(self.vocabulary.to_dict(), indent=2, sort_keys=True) + "\n",
                mode=0o600,
            )
            _atomic_save_torch(
                self.core.holographic.field.detach().cpu(),
                target / "solis_field.pt",
                mode=0o600,
            )
            if self.auto_mitosis is not None:
                _atomic_save_torch(
                    self.auto_mitosis.state_dict(),
                    target / "mitosis_channels.pt",
                    mode=0o600,
                )
            self.checkpoints.append(ckpt_id)
            return ckpt_id

    def rollback(self, checkpoint_id: str | None = None) -> str:
        with state_lock(self.state_dir, exclusive=True):
            if not self.checkpoints:
                raise ValueError("No checkpoints available to roll back to.")
            target_id = self.checkpoints[-1] if checkpoint_id is None else checkpoint_id
            target = self.ckpt_dir / target_id
            if not target.is_dir():
                raise FileNotFoundError(f"Checkpoint {target_id!r} not found at {target}.")
            data = json.loads((target / "ledger.json").read_text(encoding="utf-8"))
            self.records = {
                mid: MemoryRecord.from_dict(rdata) for mid, rdata in data.get("records", {}).items()
            }
            self.vocabulary = StructuralVocabulary.load_json(target / "vocabulary.json")
            saved_field = torch.load(
                target / "solis_field.pt",
                map_location=self.core.holographic.field.device,
                weights_only=True,
            )
            with torch.no_grad():
                self.core.holographic.field.copy_(saved_field)
            ckpt_mitosis = target / "mitosis_channels.pt"
            if ckpt_mitosis.is_file():
                from localrsi.sleep.mitosis import AutoMitosisConsolidator

                m_state = torch.load(ckpt_mitosis, map_location="cpu", weights_only=True)
                am = AutoMitosisConsolidator(core=self.core)
                am.load_state_dict(m_state)
                self.auto_mitosis = am
            else:
                self.auto_mitosis = None
                if self.mitosis_path.is_file():
                    self.mitosis_path.unlink()
            self.core._invalidate_cpu_cache()
            self.save()
            return target_id

    def _write_exact_binding(self, z_k: Tensor, z_v: Tensor) -> None:
        """Write an exact ``eta=1.0`` owner binding across all holographic bands."""
        k_conj = z_k.conj()
        with torch.no_grad():
            for s in range(self.core.holographic.num_bands):
                v_pred = torch.mv(self.core.holographic.field[s], z_k)
                residual = z_v - v_pred
                self.core.holographic.field[s].add_(torch.outer(residual, k_conj))
        self.core._invalidate_cpu_cache()

    def remember(
        self,
        memory_id: str,
        key: Tensor | list[float],
        value: Tensor | list[float] | None = None,
        label: str = "",
        domain: str = "general",
        source: str = "user",
    ) -> MemoryRecord:
        with state_lock(self.state_dir, exclusive=True):
            if memory_id in self.records and self.records[memory_id].status == "active":
                raise ValueError(f"Memory {memory_id!r} already exists; use correct() to update it.")
            k_t = (key if isinstance(key, Tensor) else torch.tensor(key, dtype=torch.float32)).detach().cpu().to(torch.float32).reshape(-1)
            v_t = (
                k_t.clone()
                if value is None
                else (value if isinstance(value, Tensor) else torch.tensor(value, dtype=torch.float32)).detach().cpu().to(torch.float32).reshape(-1)
            )
            if k_t.numel() != self.core.platonic_dim or v_t.numel() != self.core.platonic_dim:
                raise ValueError(f"Keys and values must have length {self.core.platonic_dim}.")

            self.checkpoint(tag=f"pre-add-{memory_id}")
            z_k = self._to_unit_complex(k_t)
            z_v = self._to_unit_complex(v_t)
            self._write_exact_binding(z_k, z_v)

            now = _utc_now()
            rec = MemoryRecord(
                memory_id=memory_id,
                label=label or memory_id,
                domain=domain,
                source=source,
                created_utc=now,
                updated_utc=now,
                key=k_t.tolist(),
                value=v_t.tolist(),
                status="active",
                provenance={"revisions": [{"action": "remember", "utc": now, "source": source}]},
            )
            self.records[memory_id] = rec
            self.save()
            return rec

    def inspect(
        self,
        memory_id: str | None = None,
        domain: str | None = None,
        include_forgotten: bool = False,
    ) -> dict[str, Any]:
        if memory_id is not None:
            rec = self.records[memory_id]
            return {
                "identity": SOLIS_IDENTITY,
                "record": rec.to_dict(),
                "current_recall_norm": self._measure_recall_norm(rec.key),
            }

        selected = []
        for rec in sorted(self.records.values(), key=lambda r: r.memory_id):
            if not include_forgotten and rec.status != "active":
                continue
            if domain is not None and rec.domain != domain:
                continue
            selected.append(
                {
                    "memory_id": rec.memory_id,
                    "label": rec.label,
                    "domain": rec.domain,
                    "source": rec.source,
                    "status": rec.status,
                    "updated_utc": rec.updated_utc,
                }
            )
        return {
            "identity": SOLIS_IDENTITY,
            "version": __version__,
            "memory_count": len(selected),
            "channel_count": int(self.auto_mitosis.channel_count) if self.auto_mitosis is not None else 1,
            "footprint_mib": (
                self.auto_mitosis.memory_mib()
                if self.auto_mitosis is not None
                else self.core.memory_bytes() / (1024 * 1024)
            ),
            "effective_ranks": self.core.holographic.effective_ranks(),
            "vocabulary_words": [
                {"word_id": w.word_id, "promoted": w.promoted, "verified_domains": w.verified_domains()}
                for w in self.vocabulary.list_words()
            ],
            "checkpoints": list(self.checkpoints),
            "records": selected,
        }

    def correct(
        self,
        memory_id: str,
        new_value: Tensor | list[float],
        reason: str = "",
        source: str = "user_correction",
    ) -> MemoryRecord:
        with state_lock(self.state_dir, exclusive=True):
            if memory_id not in self.records:
                raise KeyError(f"Unknown memory_id: {memory_id!r}")
            rec = self.records[memory_id]
            v_t = (new_value if isinstance(new_value, Tensor) else torch.tensor(new_value, dtype=torch.float32)).detach().cpu().to(torch.float32).reshape(-1)
            if v_t.numel() != self.core.platonic_dim:
                raise ValueError(f"new_value must have length {self.core.platonic_dim}.")

            self.checkpoint(tag=f"pre-fix-{memory_id}")
            z_k = self._to_unit_complex(rec.key)
            z_v = self._to_unit_complex(v_t)
            self.core.holographic.forget(z_k)
            self._write_exact_binding(z_k, z_v)

            now = _utc_now()
            rec.value = v_t.tolist()
            rec.updated_utc = now
            rec.source = source
            rec.status = "active"
            revs = list(rec.provenance.get("revisions", []))
            revs.append({"action": "correct", "utc": now, "source": source, "reason": reason})
            rec.provenance["revisions"] = revs
            self.save()
            return rec

    def forget(self, memory_id: str, baseline_tol: float = 1e-5) -> dict[str, Any]:
        with state_lock(self.state_dir, exclusive=True):
            if memory_id not in self.records:
                raise KeyError(f"Unknown memory_id: {memory_id!r}")
            rec = self.records[memory_id]
            self.checkpoint(tag=f"pre-del-{memory_id}")

            pre_norm = self._measure_recall_norm(rec.key)
            z_k = self._to_unit_complex(rec.key)
            z_v = self._to_unit_complex(rec.value)
            v_norm = max(float(torch.linalg.vector_norm(z_v).item()), 1e-12)
            if self.auto_mitosis is not None:
                self.auto_mitosis.forget_episode(rec.key)
                self.core.holographic.forget(z_k)
                post_vec = self.auto_mitosis.read(rec.key)
                post_norm = float(torch.linalg.vector_norm(post_vec).item())
            else:
                self.core.holographic.forget(z_k)
                post_norm = self._measure_recall_norm(rec.key)
            rel_norm = post_norm / v_norm
            self.core._invalidate_cpu_cache()

            now = _utc_now()
            rec.status = "forgotten"
            rec.updated_utc = now
            revs = list(rec.provenance.get("revisions", []))
            revs.append({"action": "forget", "utc": now})
            rec.provenance["revisions"] = revs
            self.save()

            return {
                "memory_id": memory_id,
                "pre_delete_norm": pre_norm,
                "post_delete_norm": post_norm,
                "target_rel_norm_after": rel_norm,
                "dropped_to_baseline": bool(rel_norm <= baseline_tol),
            }

    def export_bundle(self, out_path: str | Path) -> Path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "identity": SOLIS_IDENTITY,
            "version": __version__,
            "exported_utc": _utc_now(),
            "hardware_profile": HARDWARE_PROFILE,
            "records": {mid: rec.to_dict() for mid, rec in sorted(self.records.items())},
            "vocabulary": self.vocabulary.to_dict(),
        }
        atomic_write_text(p, json.dumps(bundle, indent=2, sort_keys=True) + "\n", mode=0o600)
        return p


def main(argv: list[str] | None = None) -> int:
    """Household CLI: ``solis --state-dir <dir> <identify|inspect|correct|export|forget|rollback>``."""
    parser = argparse.ArgumentParser(prog="solis", description="Solis Core household memory controls")
    parser.add_argument("--state-dir", type=Path, default=Path(".solis_state"))
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("identify", help="Print Solis identity statement")

    p_ins = sub.add_parser("inspect", help="Inspect locally stored memories and vocabulary")
    p_ins.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_ins.add_argument("--id", dest="memory_id", default=None)
    p_ins.add_argument("--domain", default=None)
    p_ins.add_argument("--include-forgotten", action="store_true")

    p_cor = sub.add_parser("correct", help="Correct a stored memory value")
    p_cor.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_cor.add_argument("--id", dest="memory_id", required=True)
    p_cor.add_argument("--value-json", type=Path, required=True)
    p_cor.add_argument("--reason", default="")

    p_exp = sub.add_parser("export", help="Export readable JSON backup of memories and vocabulary")
    p_exp.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_exp.add_argument("--out", type=Path, required=True)

    p_fgt = sub.add_parser("forget", help="Delete a memory binding cleanly from Solis Core")
    p_fgt.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_fgt.add_argument("memory_id")

    p_rb = sub.add_parser("rollback", help="Roll back to a prior local checkpoint")
    p_rb.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_rb.add_argument("commit_id", nargs="?", default=None)
    p_rb.add_argument("--checkpoint", default=None)

    p_dm = sub.add_parser("daemon", help="Run persistent read-only solisd daemon on /dev/shm")
    p_dm.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_dm.add_argument("--shm-name", default="strata_platonic_tap")
    p_dm.add_argument("--read-only", action="store_true", default=True)
    p_dm.add_argument("--retrieval-socket", type=Path, default=None)
    p_dm.add_argument("--num-steps", type=int, default=8)
    p_dm.add_argument("--n-phases", type=int, default=3)
    p_dm.add_argument("--surprise-threshold", type=float, default=0.055)
    p_dm.add_argument("--poll-ms", type=float, default=2.0)
    p_dm.add_argument("--max-frames", type=int, default=None)
    p_dm.add_argument("--no-context-spinor", action="store_true", default=False)

    p_sl = sub.add_parser("sleep", help="Run unattended offline sleep consolidation")
    p_sl.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_sl.add_argument("--once", action="store_true", required=True)
    p_sl.add_argument("--batch-size", type=int, default=8)
    p_sl.add_argument("--min-anchor-retention", type=float, default=0.999)
    p_sl.add_argument("--run-active-play", action="store_true", default=False)

    p_demo = sub.add_parser("demo", help="Run fast offline end-to-end Solis demo (< 5s)")
    p_demo.add_argument("--device", default="cpu", choices=("cpu", "cuda"))

    p_ing = sub.add_parser("ingest", help="Zero-LLM-pass local text/episode ingest via Coherence Capital")
    p_ing.add_argument("--state-dir", dest="state_dir", type=Path, default=argparse.SUPPRESS)
    p_ing.add_argument("--text", required=True)
    p_ing.add_argument("--id", dest="memory_id", default=None)
    p_ing.add_argument("--domain", default="ingested")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        from localrsi.solis.demo import run_demo

        run_demo(device=args.device)
        return 0
    if args.cmd == "ingest":
        from localrsi.solis.coherence_ingest import CoherenceCapitalSettler, ZeroLLMIngestor

        store = HouseholdMemoryStore(state_dir=args.state_dir)
        active = [r for r in store.records.values() if r.status == "active"]
        if active:
            anc = torch.tensor([r.key for r in active], dtype=torch.float32)
        else:
            gen = torch.Generator().manual_seed(42)
            anc = torch.randn(8, store.core.platonic_dim, generator=gen, dtype=torch.float32)
        settler = CoherenceCapitalSettler(anchors=anc)
        ingestor = ZeroLLMIngestor(settler=settler, target_scale=float(store.core.platonic_dim) ** 0.5)
        out = ingestor.ingest_text(args.text)
        ep_id = args.memory_id or f"ingest-{uuid.uuid4().hex[:8]}"
        rec = store.remember(
            memory_id=ep_id,
            key=torch.from_numpy(out["vector"]),
            value=torch.from_numpy(out["vector"]),
            label=args.text[:80],
            domain=args.domain,
            source="coherence_ingest",
        )
        print(
            json.dumps(
                {
                    "memory_id": rec.memory_id,
                    "latency_ms": round(out["latency_ms"], 4),
                    "max_anchor_cos": round(out["max_anchor_cos"], 4),
                    "nearest_anchor_idx": out["nearest_anchor_idx"],
                    "zero_llm_pass": True,
                },
                indent=2,
            )
        )
        return 0
    if args.cmd == "daemon":
        from localrsi.daemon.solisd import SolisDaemon, SolisDaemonConfig

        cfg = SolisDaemonConfig(
            shm_name=args.shm_name,
            state_dir=args.state_dir,
            read_only=True,
            retrieval_socket=args.retrieval_socket,
            num_steps=args.num_steps,
            n_phases=args.n_phases,
            surprise_var_threshold=args.surprise_threshold,
            poll_interval_s=args.poll_ms / 1000.0,
            max_frames=args.max_frames,
            use_context_spinor=not args.no_context_spinor,
        )
        stats = SolisDaemon(cfg).run(install_signals=True)
        print(json.dumps(stats, indent=2))
        return 0
    if args.cmd == "sleep":
        from localrsi.sleep.sleep_runner import SleepRunner

        runner = SleepRunner(
            state_dir=args.state_dir,
            batch_size=args.batch_size,
            min_anchor_retention=args.min_anchor_retention,
            run_active_play=args.run_active_play,
        )
        receipt = runner.run_once()
        print(json.dumps(receipt.to_dict(), indent=2))
        return 0 if receipt.committed else 2

    store = HouseholdMemoryStore(state_dir=args.state_dir)

    if args.cmd == "identify":
        print(store.identify())
    elif args.cmd == "inspect":
        print(
            json.dumps(
                store.inspect(
                    memory_id=args.memory_id,
                    domain=args.domain,
                    include_forgotten=args.include_forgotten,
                ),
                indent=2,
            )
        )
    elif args.cmd == "correct":
        val = json.loads(args.value_json.read_text(encoding="utf-8"))
        rec = store.correct(args.memory_id, val, reason=args.reason)
        print(json.dumps({"memory_id": rec.memory_id, "updated_utc": rec.updated_utc}, indent=2))
    elif args.cmd == "export":
        out = store.export_bundle(args.out)
        print(json.dumps({"exported": str(out)}, indent=2))
    elif args.cmd == "forget":
        res = store.forget(args.memory_id)
        print(json.dumps(res, indent=2))
    elif args.cmd == "rollback":
        ckpt = store.rollback(args.commit_id or args.checkpoint)
        print(json.dumps({"rolled_back_to": ckpt}, indent=2))
    return 0


__all__ = ["HouseholdMemoryStore", "MemoryRecord", "main"]

if __name__ == "__main__":
    sys.exit(main())
