"""Tests for Lean-verified Nullspace Mitosis zero-shock channel growth."""

from __future__ import annotations

import pytest
import torch

from localrsi.sleep.mitosis import MitosisManager
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.verify.lean_gate import LeanGate


def _orthonormal_real_rows(n_rows: int, dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(n_rows, dim, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    return q.T.contiguous()


def _devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def test_nullspace_mitosis_lean_theorems_verified() -> None:
    gate = LeanGate()
    assert gate.scan_for_sorry() == []
    for thm in (
        "SolisInvariants.mitosis_zero_coupling_exact",
        "SolisInvariants.rankOneNullspaceOp_eq_zero",
        "SolisInvariants.nullspace_mitosis_preserves_key",
        "SolisInvariants.mitosisAccum_preserves_key",
        "SolisInvariants.mitosis_block_normSq",
    ):
        res = gate.verify_theorem(thm, source_file="NullspaceMitosis.lean", module_name="NullspaceMitosis")
        assert res.passed, f"Lean check failed for {thm}: {res.stderr}"
        assert res.proof_sha256 is not None


@pytest.mark.parametrize("device", _devices())
def test_step0_bit_exact_equivalence(device: str) -> None:
    dim = 256
    rows = _orthonormal_real_rows(40, dim, seed=11).to(device)
    prot = rows[:24]
    ood_k = rows[24:32]

    core = SolisCore(SolisCoreConfig(platonic_dim=dim)).to(device)
    core.imprint_memories(prot, passes=2)

    mgr = MitosisManager(core)
    mgr.register_protected_keys(prot)

    prot_before = mgr.augmented_read(prot)
    ood_before = mgr.augmented_read(ood_k)
    ref_before = core.refine_key(ood_k[0], num_steps=8).refined_key

    ch = mgr.spawn_channel("ch_step0", rank=8, domain="ood_a", candidate_keys=ood_k)
    assert ch.g_coupling == 0.0
    assert float(torch.linalg.norm(ch.aux_field).item()) == 0.0

    prot_after = mgr.augmented_read(prot)
    ood_after = mgr.augmented_read(ood_k)
    ref_after = mgr.augmented_refine_key(ood_k[0], num_steps=8).refined_key

    assert float((prot_after - prot_before).abs().max().item()) == 0.0
    assert float((ood_after - ood_before).abs().max().item()) == 0.0
    assert float((ref_after - ref_before).abs().max().item()) == 0.0


def test_two_disjoint_ood_channels_preserve_anchors_and_siblings() -> None:
    dim = 256
    rows = _orthonormal_real_rows(64, dim, seed=42)
    prot = rows[:24]
    k_a, v_a = rows[24:32], rows[32:40]
    k_b, v_b = rows[40:48], rows[48:56]

    core = SolisCore(SolisCoreConfig(platonic_dim=dim))
    core.imprint_memories(prot, passes=3)
    mgr = MitosisManager(core)
    mgr.register_protected_keys(prot)

    prot_base = mgr.augmented_read(prot)

    mgr.spawn_channel("ch_a", rank=8, domain="domain_a", candidate_keys=k_a)
    stats_a = mgr.activate_and_fit_channel("ch_a", k_a, v_a, g_coupling=1.0)
    assert stats_a["channel_cos_mean"] >= 0.99
    assert stats_a["protected_max_drift"] < 1e-5

    out_a_before_b = mgr.augmented_read(k_a)

    mgr.spawn_channel("ch_b", rank=8, domain="domain_b", candidate_keys=k_b)
    stats_b = mgr.activate_and_fit_channel("ch_b", k_b, v_b, g_coupling=1.0)
    assert stats_b["channel_cos_mean"] >= 0.99
    assert stats_b["protected_max_drift"] < 1e-5

    prot_final = mgr.augmented_read(prot)
    base_norm = float(torch.linalg.norm(prot_base).item()) + 1e-12
    retention = 1.0 - float(torch.linalg.norm(prot_final - prot_base).item()) / base_norm
    assert retention >= 0.99999, f"Expected >= 99.999% anchor retention, got {retention:.8f}"

    # Channel A outputs must remain completely untouched after adding Channel B.
    out_a_after_b = mgr.augmented_read(k_a)
    assert float((out_a_after_b - out_a_before_b).abs().max().item()) < 1e-5


def test_should_spawn_and_cull_dead_channels() -> None:
    core = SolisCore(SolisCoreConfig(platonic_dim=256))
    mgr = MitosisManager(core, surprise_threshold=0.35, lyapunov_threshold=1e-3)

    assert not mgr.should_spawn(surprise_score=0.1, mean_lyapunov=0.05)
    assert not mgr.should_spawn(surprise_score=0.5, mean_lyapunov=1e-5, existing_fit_error=0.05)
    assert mgr.should_spawn(surprise_score=0.5, mean_lyapunov=0.02)
    assert mgr.should_spawn(surprise_score=0.5, mean_lyapunov=0.0, existing_fit_error=0.6)

    mgr.spawn_channel("dead_zero", rank=4, domain="unused")
    rows = _orthonormal_real_rows(16, 256, seed=7)
    mgr.spawn_channel("live", rank=4, domain="used", candidate_keys=rows[:4])
    mgr.activate_and_fit_channel("live", rows[:4], rows[4:8], g_coupling=1.0)

    culled = mgr.cull_dead_channels()
    assert culled == ["dead_zero"]
    assert list(mgr.channels.keys()) == ["live"]
    assert mgr.memory_bytes() < 50 * 1024 * 1024
