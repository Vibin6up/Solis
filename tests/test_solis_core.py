"""Phase 1 tests for unified SolisCore, SU(2) Cayley lift, CPU fast path, /dev/shm refinement, and dark-memory rescue."""

from __future__ import annotations

import uuid

import pytest
import torch

from benchmarks.dark_memory_bench import _make_dark_memory_dataset
from localrsi import PLATONIC_DIM_256, VRAM_BUDGET_MIB
from localrsi.bus import (
    PLATONIC_FLAG_PREFILL,
    PLATONIC_FLAG_SOLIS_REFINED,
    PlatonicShmBus,
    retrieval_metrics,
)
from localrsi.solis import (
    SolisCore,
    SolisCoreConfig,
    cayley_step,
    platonic_to_spinors,
    spinors_to_bloch,
    su2_cayley_step,
)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


@pytest.mark.parametrize("device", DEVICES)
def test_su2_cayley_lift_matches_so3_hopf_projection_k64(device: str) -> None:
    gen = torch.Generator(device=device).manual_seed(77)
    keys = torch.randn(8, PLATONIC_DIM_256, generator=gen, device=device, dtype=torch.float32)
    omega = torch.randn(8, PLATONIC_DIM_256 // 4, 3, generator=gen, device=device, dtype=torch.float32)

    psi, _ = platonic_to_spinors(keys)
    s = spinors_to_bloch(psi)
    dt = 0.05

    max_hopf_diff = 0.0
    max_psi_norm_err = 0.0
    for _ in range(64):
        psi = su2_cayley_step(psi, omega, dt)
        s = cayley_step(s, omega, dt)
        hopf_diff = float((spinors_to_bloch(psi) - s).abs().max().item())
        psi_err = float((torch.linalg.vector_norm(psi, ord=2, dim=-1) - 1.0).abs().max().item())
        max_hopf_diff = max(max_hopf_diff, hopf_diff)
        max_psi_norm_err = max(max_psi_norm_err, psi_err)

    assert max_hopf_diff < 2e-6, f"SU(2)/SO(3) Hopf mismatch over K=64: {max_hopf_diff:.3e}"
    assert max_psi_norm_err < 1e-6, f"SU(2) spinor norm drift over K=64: {max_psi_norm_err:.3e}"


def test_cpu_fast_path_matches_pytorch_exact() -> None:
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, omega=0.1))
    gen = torch.Generator().manual_seed(99)
    mems = torch.randn(24, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    core.imprint_memories(mems, passes=4)
    query = mems[0] + 0.3 * torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32)

    r_fast = core.refine_key(query, num_steps=16, track_lyapunov=False, use_fast_path=True)
    r_torch = core.refine_key(query, num_steps=16, track_lyapunov=False, use_fast_path=False)

    key_diff = float((r_fast.refined_key - r_torch.refined_key).abs().max().item())
    bloch_diff = float((r_fast.bloch_final - r_torch.bloch_final).abs().max().item())
    assert key_diff < 1e-5, f"Fast path key mismatch: {key_diff:.3e}"
    assert bloch_diff < 1e-5, f"Fast path Bloch mismatch: {bloch_diff:.3e}"


def test_solis_core_footprint_and_shm_roundtrip() -> None:
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    mib = core.memory_bytes() / (1024 * 1024)
    assert mib < VRAM_BUDGET_MIB, f"SolisCore footprint {mib:.3f} MiB exceeds {VRAM_BUDGET_MIB} MiB"

    gen = torch.Generator().manual_seed(11)
    mems = torch.randn(16, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    core.imprint_memories(mems, passes=2)

    tag = uuid.uuid4().hex[:8]
    in_bus = PlatonicShmBus(name=f"solis_core_in_{tag}", capacity=16, create=True)
    out_bus = PlatonicShmBus(name=f"solis_core_out_{tag}", capacity=16, create=True)
    try:
        in_bus.publish_frame(seq_id=42, token_idx=5, token_id=7, vec_256=mems[0], flags=PLATONIC_FLAG_PREFILL)
        pair = core.refine_from_bus(in_bus, out_bus, num_steps=8, track_lyapunov=False)
        assert pair is not None
        in_frame, res = pair
        assert in_frame.seq_id == 42
        assert res.num_steps == 8
        assert res.refined_key.dtype == torch.float32
        assert res.refined_key.shape == (PLATONIC_DIM_256,)

        out_frame = out_bus.read_latest(verify_crc=True)
        assert out_frame is not None
        assert out_frame.crc_ok is True
        assert out_frame.flags == (PLATONIC_FLAG_PREFILL | PLATONIC_FLAG_SOLIS_REFINED)
    finally:
        in_bus.close(unlink=True)
        out_bus.close(unlink=True)


def test_solis_core_cpu_k8_latency_under_half_ms() -> None:
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    gen = torch.Generator().manual_seed(23)
    mems = torch.randn(32, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    core.imprint_memories(mems, passes=2)
    query = mems[0]

    for _ in range(25):
        core.refine_key(query, num_steps=8, track_lyapunov=False)

    times = [core.refine_key(query, num_steps=8, track_lyapunov=False).latency_ms for _ in range(300)]
    times.sort()
    p50_ms = times[len(times) // 2]
    assert p50_ms < 0.5, f"SolisCore K=8 CPU p50 latency {p50_ms:.3f} ms exceeds 0.5 ms"


@pytest.mark.parametrize("device", DEVICES)
def test_solis_core_dark_memory_monotonic_and_beats_gamma0(device: str) -> None:
    mem, queries, targets = _make_dark_memory_dataset(
        n_memories=48,
        dim=PLATONIC_DIM_256,
        seed=42,
        device=device,
    )
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256)).to(device)
    core.imprint_memories(mem, passes=8)

    m_static = retrieval_metrics(queries, targets)
    r1 = core.refine_key(queries, num_steps=1, track_lyapunov=True)
    r8 = core.refine_key(queries, num_steps=8, track_lyapunov=True)
    r16 = core.refine_key(queries, num_steps=16, track_lyapunov=True)
    g0_k8 = core.refine_key(queries, num_steps=8, track_lyapunov=True, gamma_override=0.0)
    g0_k16 = core.refine_key(queries, num_steps=16, track_lyapunov=True, gamma_override=0.0)

    m1 = retrieval_metrics(r1.refined_key, targets)
    m8 = retrieval_metrics(r8.refined_key, targets)
    m16 = retrieval_metrics(r16.refined_key, targets)
    mg8 = retrieval_metrics(g0_k8.refined_key, targets)
    mg16 = retrieval_metrics(g0_k16.refined_key, targets)

    assert m_static["mean_cosine"] < m1["mean_cosine"] < m8["mean_cosine"] < m16["mean_cosine"]
    assert m_static["top1"] < m1["top1"] < m8["top1"] < m16["top1"]
    assert m8["mean_cosine"] > mg8["mean_cosine"] and m8["top1"] > mg8["top1"]
    assert m16["mean_cosine"] > mg16["mean_cosine"] and m16["top1"] > mg16["top1"]
    assert r16.trace is not None and r16.trace.overall_max_norm_error < 1e-6
