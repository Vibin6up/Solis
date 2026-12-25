"""Phase 6 tests for persistent read-only ``solisd`` daemon & opt-in Unix retrieval socket."""

from __future__ import annotations

import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

import pytest
import torch

from benchmarks.real_qwen4_loader import (
    DEFAULT_LPD1_PATH,
    DEFAULT_QWEN3_OOD_PATH,
    fit_platonic_256_pca,
    load_qwen3_cross_model_ood,
    load_qwen4_lpd1_sequences,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.bus import PLATONIC_FLAG_PREFILL, PlatonicShmBus
from localrsi.daemon import InboxStore, SolisDaemon, SolisDaemonConfig
from localrsi.solis import HouseholdMemoryStore


def _send_sock(sock_path: Path, req: dict) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as cli:
        cli.settimeout(3.0)
        cli.connect(str(sock_path))
        cli.sendall((json.dumps(req) + "\n").encode("utf-8"))
        data = b""
        while b"\n" not in data:
            chunk = cli.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data.decode("utf-8"))


@pytest.mark.skipif(
    not (DEFAULT_LPD1_PATH.is_file() and DEFAULT_QWEN3_OOD_PATH.is_file()),
    reason="Real Qwen4/Qwen3 captures unavailable",
)
def test_solisd_reconnect_zero_drop_surprise_queue_and_socket(tmp_path: Path) -> None:
    data = load_qwen4_lpd1_sequences(path=DEFAULT_LPD1_PATH, layers_wanted=(23,), max_seqs=64)
    l23 = data["seq_layers"][23]
    mu, basis, _ = fit_platonic_256_pca(l23[:40], rank=PLATONIC_DIM_256)
    id_vecs = project_to_256pc(l23[:8], mu, basis)
    ood_vecs = load_qwen3_cross_model_ood(mu, basis, path=DEFAULT_QWEN3_OOD_PATH, max_rows=16)[:6]

    state_dir = tmp_path / "daemon_state"
    sock_path = tmp_path / "solis_retrieve.sock"
    shm_name = f"solis_p6_test_{uuid.uuid4().hex[:8]}"

    # Seed stored memories so the opt-in retrieval socket returns ranked matches.
    store = HouseholdMemoryStore(state_dir=state_dir)
    for i in range(4):
        store.remember(f"mem-{i}", id_vecs[i], label=f"Qwen4 Memory {i}", domain="real_qwen4")
    field_before = store.core.holographic.field.detach().clone()

    cfg = SolisDaemonConfig(
        shm_name=shm_name,
        state_dir=state_dir,
        read_only=True,
        retrieval_socket=sock_path,
        num_steps=8,
        n_phases=3,
        surprise_var_threshold=0.05,
        poll_interval_s=0.002,
        reconnect_interval_s=0.02,
    )
    daemon = SolisDaemon(cfg)
    t = threading.Thread(target=daemon.run, kwargs={"install_signals": False}, daemon=True)
    t.start()

    bus: PlatonicShmBus | None = None
    try:
        # 1. Confirm daemon survives segment absence without crashing.
        time.sleep(0.08)
        assert t.is_alive()
        st0 = _send_sock(sock_path, {"op": "status"})
        assert st0["ok"] is True
        assert st0["status"]["connected"] is False

        # 2. Create isolated temp /dev/shm ring & replay real Qwen4 + Qwen3 OOD frames.
        bus = PlatonicShmBus(name=shm_name, capacity=64, create=True)
        for i in range(id_vecs.shape[0]):
            bus.publish_frame(1, i, i, id_vecs[i].numpy(), flags=PLATONIC_FLAG_PREFILL)
        for j in range(ood_vecs.shape[0]):
            bus.publish_frame(2, j, 100 + j, ood_vecs[j].numpy(), flags=PLATONIC_FLAG_PREFILL)

        total_expected = id_vecs.shape[0] + ood_vecs.shape[0]
        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = _send_sock(sock_path, {"op": "status"})["status"]
            if st["frames_processed"] >= total_expected:
                break
            time.sleep(0.02)

        st_final = _send_sock(sock_path, {"op": "status"})["status"]
        assert st_final["frames_processed"] == total_expected
        assert st_final["frames_dropped"] == 0
        assert st_final["reconnects"] >= 1
        assert st_final["surprise_queued"] >= 1
        assert abs(st_final["gpu0_delta_mib"]) < 1.0

        # 3. Verify barge-in flush tracked without crashing.
        bus.publish_frame(3, 0, 777, id_vecs[0].numpy(), flags=PLATONIC_FLAG_PREFILL)
        bus.flush_barge_in()
        time.sleep(0.06)
        st_barge = _send_sock(sock_path, {"op": "status"})["status"]
        assert st_barge["barge_in_flushes"] >= 1

        # 4. Opt-in Unix retrieval socket round-trip returns top-k + polyphase_n3 uncertainty.
        q_resp = _send_sock(
            sock_path,
            {"op": "query", "vector": id_vecs[2].tolist(), "top_k": 3, "num_steps": 8},
        )
        assert q_resp["ok"] is True
        assert len(q_resp["matches"]) == 3
        assert q_resp["matches"][0]["memory_id"] == "mem-2"
        assert q_resp["phase_variance"] >= 0.0

        # 5. Daemon NEVER mutated SolisCore weights mid-conversation.
        assert float((daemon.store.core.holographic.field - field_before).abs().max().item()) == 0.0

        # 6. Pending inbox has real binary vectors readable by InboxStore.
        pending = InboxStore(state_dir=state_dir, dim=PLATONIC_DIM_256).read_pending()
        assert len(pending) == st_final["surprise_queued"]
        assert pending[0]["key"].shape == (PLATONIC_DIM_256,)
    finally:
        daemon.request_stop()
        t.join(timeout=3.0)
        assert not t.is_alive()
        assert not sock_path.exists()
        # Read-only daemon must NOT unlink the /dev/shm segment!
        if bus is not None:
            assert (Path("/dev/shm") / shm_name).exists()
            bus.close(unlink=True)


def test_solisd_cli_sigterm_clean_shutdown(tmp_path: Path) -> None:
    state_dir = tmp_path / "cli_daemon_state"
    sock_path = tmp_path / "cli_retrieve.sock"
    shm_name = f"solis_p6_sig_{uuid.uuid4().hex[:8]}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "localrsi.solis.identity",
            "daemon",
            "--shm-name",
            shm_name,
            "--state-dir",
            str(state_dir),
            "--read-only",
            "--retrieval-socket",
            str(sock_path),
            "--poll-ms",
            "10",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 4.0
        while time.time() < deadline and not sock_path.exists():
            time.sleep(0.05)
        assert sock_path.exists()
        st = _send_sock(sock_path, {"op": "status"})
        assert st["ok"] is True
        proc.send_signal(signal.SIGTERM)
        ret = proc.wait(timeout=5.0)
        assert ret == 0
        assert not sock_path.exists()
        status_file = state_dir / "solisd_status.json"
        assert status_file.is_file()
        saved = json.loads(status_file.read_text(encoding="utf-8"))
        assert saved["stopped_utc"] is not None
        assert saved["read_only"] is True
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


def test_solisd_context_spinor_updates_norm_and_barge_in_reset(tmp_path: Path) -> None:
    if DEFAULT_LPD1_PATH.is_file():
        data = load_qwen4_lpd1_sequences(path=DEFAULT_LPD1_PATH, layers_wanted=(23,), max_seqs=48)
        l23 = data["seq_layers"][23]
        mu, basis, _ = fit_platonic_256_pca(l23, rank=PLATONIC_DIM_256)
        frames = project_to_256pc(l23[:12], mu, basis)
    else:
        gen = torch.Generator().manual_seed(77)
        frames = torch.randn(12, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)

    state_dir = tmp_path / "ctx_daemon_state"
    sock_path = tmp_path / "ctx_retrieve.sock"
    shm_name = f"solis_p7_ctx_{uuid.uuid4().hex[:8]}"
    store = HouseholdMemoryStore(state_dir=state_dir)
    field_before = store.core.holographic.field.detach().clone()

    cfg = SolisDaemonConfig(
        shm_name=shm_name,
        state_dir=state_dir,
        read_only=True,
        retrieval_socket=sock_path,
        num_steps=8,
        n_phases=3,
        poll_interval_s=0.002,
        reconnect_interval_s=0.02,
    )
    assert cfg.use_context_spinor is True
    daemon = SolisDaemon(cfg)
    t = threading.Thread(target=daemon.run, kwargs={"install_signals": False}, daemon=True)
    t.start()
    bus = PlatonicShmBus(name=shm_name, capacity=64, create=True)
    try:
        for i in range(frames.shape[0]):
            bus.publish_frame(1, i, i, frames[i].numpy(), flags=PLATONIC_FLAG_PREFILL)

        deadline = time.time() + 5.0
        while time.time() < deadline:
            st = _send_sock(sock_path, {"op": "status"})["status"]
            if st["context_spinor_updates"] >= frames.shape[0]:
                break
            time.sleep(0.02)

        st = _send_sock(sock_path, {"op": "status"})["status"]
        assert st["context_spinor_enabled"] is True
        assert st["context_spinor_initialized"] is True
        assert st["context_spinor_updates"] == frames.shape[0]
        assert abs(st["context_spinor_norm"] - 1.0) < 1e-6
        assert st["context_spinor_max_norm_error"] < 1e-6
        assert float((daemon.store.core.holographic.field - field_before).abs().max().item()) == 0.0

        # Barge-in flush resets |m_t> cleanly to uninitialized zero state.
        bus.flush_barge_in()
        deadline = time.time() + 3.0
        while time.time() < deadline:
            st_b = _send_sock(sock_path, {"op": "status"})["status"]
            if st_b["context_spinor_resets"] >= 1:
                break
            time.sleep(0.02)
        st_b = _send_sock(sock_path, {"op": "status"})["status"]
        assert st_b["context_spinor_resets"] >= 1
        assert st_b["context_spinor_initialized"] is False
        assert st_b["context_spinor_norm"] == 0.0
    finally:
        daemon.request_stop()
        t.join(timeout=3.0)
        bus.close(unlink=True)

    saved = json.loads((state_dir / "solisd_status.json").read_text(encoding="utf-8"))
    assert saved["context_spinor_enabled"] is True
    assert saved["context_spinor_resets"] >= 1
    assert saved["context_spinor_max_norm_error"] < 1e-6
