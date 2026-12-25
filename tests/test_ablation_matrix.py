"""Tests for SolisCore matched-budget AblationMode toggles and 5-axis ablation matrix."""

from __future__ import annotations

import pytest
import torch

from benchmarks.ablation_matrix_bench import run_ablation_matrix
from benchmarks.dark_memory_bench import _make_dark_memory_dataset
from localrsi import PLATONIC_DIM_256, VRAM_BUDGET_MIB
from localrsi.solis import AblationMode, SolisCore, SolisCoreConfig

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def test_ablation_mode_coercion_and_budget_parity() -> None:
    cfg_str = SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode="no_precession")
    assert cfg_str.ablation_mode is AblationMode.NO_PRECESSION

    core_full = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    core_mlp = SolisCore(
        SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode=AblationMode.NO_HOLOGRAPHIC_MLP)
    )
    assert core_mlp.holographic is None
    assert core_mlp.kagome is None

    b_full = core_full.budget_summary(num_steps=8)
    b_mlp = core_mlp.budget_summary(num_steps=8)
    for b in (b_full, b_mlp):
        assert set(b.keys()) == {
            "ablation_mode",
            "n_phases",
            "memory_bytes",
            "memory_mib",
            "float32_equiv_params",
            "num_steps",
            "estimated_flops_per_query",
        }
        assert b["memory_mib"] < VRAM_BUDGET_MIB
        assert b["estimated_flops_per_query"] > 0

    gap = abs(b_full["memory_bytes"] - b_mlp["memory_bytes"]) / b_full["memory_bytes"]
    assert gap <= 0.05, f"Matched MLP memory gap {gap*100:.2f}% exceeds 5%"


@pytest.mark.parametrize("device", DEVICES)
def test_all_ablation_modes_semantics(device: str) -> None:
    mem, queries, _ = _make_dark_memory_dataset(
        n_memories=16, dim=PLATONIC_DIM_256, seed=42, device=device
    )
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256)).to(device)
    core.imprint_memories(mem, passes=4)

    r_full = core.refine_key(queries, num_steps=8, track_lyapunov=True)

    # Axis 1: NO_PRECESSION matches gamma_override=0.0
    r_np = core.refine_key(
        queries, num_steps=8, track_lyapunov=True, ablation_override=AblationMode.NO_PRECESSION
    )
    r_g0 = core.refine_key(queries, num_steps=8, track_lyapunov=True, gamma_override=0.0)
    assert float((r_np.refined_key - r_g0.refined_key).abs().max().item()) < 1e-6

    # Axis 2: FLAT_EUCLIDEAN_LN is finite, preserves norm, and differs from Cayley S^2
    r_fln = core.refine_key(
        queries, num_steps=8, track_lyapunov=False, ablation_override=AblationMode.FLAT_EUCLIDEAN_LN
    )
    assert torch.isfinite(r_fln.refined_key).all()
    q_norms = torch.linalg.vector_norm(queries, ord=2, dim=-1)
    fln_norms = torch.linalg.vector_norm(r_fln.refined_key, ord=2, dim=-1)
    assert float((fln_norms - q_norms).abs().max().item()) < 1e-4
    assert float((r_fln.refined_key - r_full.refined_key).abs().max().item()) > 1e-3

    # Axis 3: NO_DAMPING matches alpha_override=0.0, preserves S^2 norm, conservative Lyapunov
    r_nd = core.refine_key(
        queries, num_steps=8, track_lyapunov=True, ablation_override=AblationMode.NO_DAMPING
    )
    r_a0 = core.refine_key(queries, num_steps=8, track_lyapunov=True, alpha_override=0.0)
    assert float((r_nd.refined_key - r_a0.refined_key).abs().max().item()) < 1e-6
    assert r_nd.trace is not None and r_nd.trace.overall_max_norm_error < 1e-6
    # Under state-dependent holographic feedback, alpha=0 is much less dissipative
    # than damped LLG (even though h_bloch drifts with state across steps).
    assert r_full.trace is not None and r_full.trace.mean_lyapunov < r_nd.trace.mean_lyapunov
    assert abs(r_nd.trace.mean_lyapunov) < 0.25 * abs(r_full.trace.mean_lyapunov)

    # Axis 4a: NO_HOLOGRAPHIC_STATIC returns input identically
    r_st = core.refine_key(
        queries, num_steps=8, track_lyapunov=False, ablation_override=AblationMode.NO_HOLOGRAPHIC_STATIC
    )
    assert float((r_st.refined_key - queries).abs().max().item()) == 0.0
    assert r_st.num_steps == 0

    # Axis 4b: NO_HOLOGRAPHIC_MLP trains cleanly and reduces error on memorized keys
    core_mlp = SolisCore(
        SolisCoreConfig(
            platonic_dim=PLATONIC_DIM_256,
            ablation_mode=AblationMode.NO_HOLOGRAPHIC_MLP,
            mlp_train_steps=40,
        )
    ).to(device)
    with torch.no_grad():
        err_before = float(
            torch.nn.functional.mse_loss(
                torch.nn.functional.normalize(core_mlp.refine_key(mem, num_steps=2).refined_key, dim=-1),
                torch.nn.functional.normalize(mem, dim=-1),
            ).item()
        )
    core_mlp.imprint_memories(mem, passes=2)
    with torch.no_grad():
        out_after = core_mlp.refine_key(mem, num_steps=2).refined_key
        assert torch.isfinite(out_after).all()
        err_after = float(
            torch.nn.functional.mse_loss(
                torch.nn.functional.normalize(out_after, dim=-1),
                torch.nn.functional.normalize(mem, dim=-1),
            ).item()
        )
    assert err_after < err_before


def test_ablation_matrix_runner_structure_and_preregistration() -> None:
    report = run_ablation_matrix(seeds=[42], n_memories=32, device="cpu")
    assert len(report["preregistration_sha256"]) == 64
    assert "Kozachkov" in report["citation_note"]
    assert "testable computational priors" in report["framing_note"]
    for key in (
        "budgets",
        "dark_memory_extrapolation",
        "kick_recovery",
        "ta01_transfer",
        "continual_arc",
    ):
        assert key in report
    preds = report["preregistered_predictions"]
    assert len(preds) == report["total_predictions"]
    assert len(report["predictions_passed"]) + len(report["predictions_failed"]) == report["total_predictions"]
    for p in preds:
        assert isinstance(p["passed"], bool)
        assert isinstance(p["observed"], str) and len(p["observed"]) > 0
