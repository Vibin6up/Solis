"""Tests for SolisCore batched polyphase rollout (n_phases=3) and cross-phase uncertainty."""

from __future__ import annotations

import math

import pytest
import torch

from benchmarks.dark_memory_bench import _make_dark_memory_dataset
from localrsi import PLATONIC_DIM_256
from localrsi.solis import SolisCore, SolisCoreConfig

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def test_polyphase_config_validation_and_zero_param_overhead() -> None:
    with pytest.raises(ValueError, match="n_phases"):
        SolisCoreConfig(n_phases=0)
    with pytest.raises(ValueError, match="phase_perturb_scale"):
        SolisCoreConfig(phase_perturb_scale=-0.1)

    core_n1 = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=1))
    core_n3 = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=3))

    b1 = core_n1.budget_summary(num_steps=8)
    b3 = core_n3.budget_summary(num_steps=8)
    assert b1["n_phases"] == 1
    assert b3["n_phases"] == 3
    assert b1["memory_bytes"] == b3["memory_bytes"]
    assert b1["float32_equiv_params"] == b3["float32_equiv_params"]
    assert b3["estimated_flops_per_query"] == 3 * b1["estimated_flops_per_query"]


def test_polyphase_n1_matches_baseline_exact() -> None:
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    gen = torch.Generator().manual_seed(7)
    mems = torch.randn(16, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    core.imprint_memories(mems, passes=3)
    q = mems[0]

    r_def = core.refine_key(q, num_steps=8, track_lyapunov=True)
    r_n1 = core.refine_key(q, num_steps=8, track_lyapunov=True, n_phases_override=1)

    assert r_def.phase_variance is None
    assert r_n1.phase_variance is None
    assert r_n1.mean_phase_variance == 0.0
    assert r_n1.n_phases == 1
    assert float((r_def.refined_key - r_n1.refined_key).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_polyphase_n3_single_batched_and_unit_sphere_k64(device: str) -> None:
    mem, dark_q, _ = _make_dark_memory_dataset(
        n_memories=24, dim=PLATONIC_DIM_256, seed=42, device=device
    )
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=3)).to(device)
    core.imprint_memories(mem, passes=4)

    # Single 1D key
    r_single = core.refine_key(dark_q[0], num_steps=64, track_lyapunov=True)
    assert r_single.n_phases == 3
    assert r_single.refined_key.shape == (PLATONIC_DIM_256,)
    assert r_single.phase_variance is not None and r_single.phase_variance.shape == ()
    assert math.isfinite(r_single.mean_phase_variance) and r_single.mean_phase_variance >= 0.0
    assert r_single.trace is not None and r_single.trace.overall_max_norm_error < 1e-6

    # Batched 2D keys
    r_batch = core.refine_key(dark_q[:8], num_steps=64, track_lyapunov=True)
    assert r_batch.n_phases == 3
    assert r_batch.refined_key.shape == (8, PLATONIC_DIM_256)
    assert r_batch.phase_variance is not None and r_batch.phase_variance.shape == (8,)
    assert torch.isfinite(r_batch.phase_variance).all()
    assert bool((r_batch.phase_variance >= 0.0).all().item())
    assert r_batch.trace is not None and r_batch.trace.overall_max_norm_error < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_polyphase_n3_uncertainty_separates_clean_dark_ood(device: str) -> None:
    mem, dark_q, _ = _make_dark_memory_dataset(
        n_memories=48, dim=PLATONIC_DIM_256, seed=42, device=device
    )
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=3)).to(device)
    core.imprint_memories(mem, passes=8)

    gen = torch.Generator(device=device).manual_seed(999)
    ood_q = torch.randn(48, PLATONIC_DIM_256, generator=gen, device=device, dtype=torch.float32)
    ood_q = ood_q / torch.linalg.vector_norm(ood_q, dim=-1, keepdim=True) * math.sqrt(PLATONIC_DIM_256)

    c_k8 = core.refine_key(mem, num_steps=8, track_lyapunov=False).mean_phase_variance
    c_k16 = core.refine_key(mem, num_steps=16, track_lyapunov=False).mean_phase_variance
    d_k16 = core.refine_key(dark_q, num_steps=16, track_lyapunov=False).mean_phase_variance
    o_k8 = core.refine_key(ood_q, num_steps=8, track_lyapunov=False).mean_phase_variance
    o_k16 = core.refine_key(ood_q, num_steps=16, track_lyapunov=False).mean_phase_variance

    assert c_k16 < d_k16 < o_k16
    assert (o_k16 / c_k16) >= 2.0
    assert c_k16 < c_k8
    assert o_k16 > o_k8
