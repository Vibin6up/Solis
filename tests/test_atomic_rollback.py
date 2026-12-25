"""Tests for bwrap sandbox, Active-Play (W04), regression battery, and atomic CommitGate."""

from __future__ import annotations

import torch

from benchmarks.regression_battery import run_regression_battery
from localrsi.dream.active_play import ActivePlayEngine, DreamProposal, build_default_curriculum
from localrsi.sleep.mitosis import MitosisManager
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.solis.vocabulary import (
    DomainReading,
    PhaseTrajectory,
    StructuralVocabulary,
    StructuralWord,
    create_seed_w04,
)
from localrsi.verify.commit_gate import CommitGate, GrowthProposal
from localrsi.verify.lean_gate import LeanGate
from localrsi.verify.sandbox_runner import SandboxRunner


def _orthonormal_real_rows(n_rows: int, dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw = torch.randn(n_rows, dim, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    return q.T.contiguous()


def test_sandbox_runner_bwrap_isolation_and_timeout() -> None:
    sb = SandboxRunner(timeout_s=2.0)
    assert sb.isolation_mode == "bwrap"

    ok_res = sb.run("assert sum(range(10)) == 45\nprint('SANDBOX_OK')")
    assert ok_res.passed
    assert ok_res.stdout == "SANDBOX_OK"

    # Root filesystem must be read-only inside bwrap.
    ro_res = sb.run("open('/solis_should_not_exist.txt', 'w')")
    assert not ro_res.passed
    assert "Read-only file system" in ro_res.stderr or "PermissionError" in ro_res.stderr

    # Network namespace must be unshared (no external connect).
    net_res = sb.run(
        "import socket\n"
        "s = socket.socket()\n"
        "s.settimeout(0.5)\n"
        "s.connect(('1.1.1.1', 53))\n"
    )
    assert not net_res.passed

    # Timeout must terminate infinite loops cleanly.
    to_res = sb.run("while True:\n    pass\n", timeout_s=0.5)
    assert not to_res.passed
    assert to_res.timed_out


def test_active_play_promotes_w01_to_w04_and_rejects_fakes() -> None:
    vocab = StructuralVocabulary()
    lean = LeanGate()
    sandbox = SandboxRunner()
    core = SolisCore(SolisCoreConfig(platonic_dim=256))
    engine = ActivePlayEngine(vocabulary=vocab, lean_gate=lean, sandbox=sandbox, core=core)

    receipts = engine.run_curriculum(build_default_curriculum(), bind_to_core=True)
    assert len(receipts) == 4
    for r in receipts:
        assert r.sandbox_passed, f"{r.proposal_id} sandbox failed: {r.rejection_reason}"
        assert r.lean_passed, f"{r.proposal_id} lean failed: {r.rejection_reason}"
        assert r.promoted
        assert r.key_bound
        assert len(r.verified_domains) >= 2
        assert len(r.proof_hashes) == len(r.verified_domains)

    assert [w.word_id for w in vocab.list_words(promoted_only=True)] == ["W01", "W02", "W03", "W04"]

    # Fake Lean theorem must be rejected even if sandbox passes.
    fake_traj = PhaseTrajectory(
        num_scales=2,
        num_steps=2,
        platonic_dim=256,
        phases=[[0.0, 1.0], [1.0, 0.0]],
    )
    fake_word = StructuralWord(
        word_id="W99",
        name="Fake theorem word",
        description="Should never pass LeanGate.",
        arity=1,
        step_count=1,
        trajectory=fake_traj,
        readings={
            "d1": DomainReading(
                domain="d1",
                lhs="x",
                rhs="y",
                rewrite_steps=["wishful thinking"],
                lean_theorem="SolisInvariants.nonexistent_fake_theorem_xyz",
                lean_statement="False",
            ),
            "d2": DomainReading(
                domain="d2",
                lhs="a",
                rhs="b",
                rewrite_steps=["more wishful thinking"],
                lean_theorem="SolisInvariants.another_fake_theorem_xyz",
                lean_statement="False",
            ),
        },
    )
    fake_lean_receipt = engine.evaluate_proposal(
        DreamProposal(
            proposal_id="fake-lean",
            candidate_word=fake_word,
            python_test_code="assert True",
        )
    )
    assert fake_lean_receipt.sandbox_passed
    assert not fake_lean_receipt.lean_passed
    assert not fake_lean_receipt.promoted
    assert "W99" not in {w.word_id for w in vocab.list_words()}

    # Failing sandbox test must be rejected before promotion.
    bad_sb_receipt = engine.evaluate_proposal(
        DreamProposal(
            proposal_id="bad-sandbox",
            candidate_word=create_seed_w04(),
            python_test_code="assert 1 + 1 == 3",
        )
    )
    assert not bad_sb_receipt.sandbox_passed
    assert not bad_sb_receipt.promoted


def test_regression_battery_fast_and_green() -> None:
    res = run_regression_battery()
    assert res["all_passed"], f"Regression battery failed: {res}"
    assert res["elapsed_s"] < 5.0
    assert res["metrics"]["footprint_mib"] < 50.0
    assert res["metrics"]["unit_sphere_k64_max_err"] < 1e-6


def test_commit_gate_passes_two_growth_cycles_and_rolls_back_adversarial() -> None:
    dim = 256
    rows = _orthonormal_real_rows(72, dim, seed=99)
    prot = rows[:24]
    k_c1, v_c1 = rows[24:32], rows[32:40]
    k_c2, v_c2 = rows[40:48], rows[48:56]
    k_bad, v_bad = rows[56:64], rows[64:72]

    core = SolisCore(SolisCoreConfig(platonic_dim=dim))
    core.imprint_memories(prot, passes=3)
    mitosis = MitosisManager(core)
    mitosis.register_protected_keys(prot)
    vocab = StructuralVocabulary()
    gate = CommitGate(mitosis=mitosis, lean_gate=LeanGate(), sandbox=SandboxRunner(), vocabulary=vocab)

    # 2 consecutive valid autonomous growth cycles must commit cleanly.
    r1 = gate.evaluate_and_commit(
        GrowthProposal(
            proposal_id="growth-cycle-1",
            channel_id="ch_ood_1",
            domain="ood_logic",
            k_new=k_c1,
            v_target=v_c1,
            sandbox_test_code="assert (not (not True)) is True\nassert (not (not False)) is False",
            candidate_word=create_seed_w04(),
        ),
        cycle_idx=1,
    )
    assert r1.committed, f"Cycle 1 rejected: {r1.failed_stage} {r1.rejection_reason}"
    assert r1.step0_max_diff == 0.0
    assert r1.anchor_retention >= 0.9999
    assert r1.ood_cos_after >= 0.99
    assert vocab.get("W04").promoted

    r2 = gate.evaluate_and_commit(
        GrowthProposal(
            proposal_id="growth-cycle-2",
            channel_id="ch_ood_2",
            domain="ood_algebra",
            k_new=k_c2,
            v_target=v_c2,
            sandbox_test_code="assert (10 - 3) + (3 - 1) == 10 - 1",
        ),
        cycle_idx=2,
    )
    assert r2.committed, f"Cycle 2 rejected: {r2.failed_stage} {r2.rejection_reason}"
    assert r2.step0_max_diff == 0.0
    assert r2.anchor_retention >= 0.9999
    assert r2.ood_cos_after >= 0.99

    field_before_adv = core.holographic.field.detach().clone()
    channels_before_adv = sorted(mitosis.channels.keys())

    # Adversarial 1: corrupted protected field must roll back bit-exactly.
    adv_corrupt = gate.evaluate_and_commit(
        GrowthProposal(
            proposal_id="adv-corrupt-field",
            channel_id="ch_adv_corrupt",
            domain="adversarial",
            k_new=k_bad,
            v_target=v_bad,
            sandbox_test_code="assert True",
            corrupt_protected_field=True,
        ),
        cycle_idx=3,
    )
    assert not adv_corrupt.committed
    assert adv_corrupt.rolled_back
    assert adv_corrupt.failed_stage == "anchor_retention"
    assert adv_corrupt.rollback_exact_max_diff == 0.0
    assert float((core.holographic.field - field_before_adv).abs().max().item()) == 0.0
    assert sorted(mitosis.channels.keys()) == channels_before_adv

    # Adversarial 2: failing sandbox test must roll back bit-exactly.
    adv_sandbox = gate.evaluate_and_commit(
        GrowthProposal(
            proposal_id="adv-fail-sandbox",
            channel_id="ch_adv_sandbox",
            domain="adversarial",
            k_new=k_bad,
            v_target=v_bad,
            sandbox_test_code="raise RuntimeError('regression caught')",
        ),
        cycle_idx=4,
    )
    assert not adv_sandbox.committed
    assert adv_sandbox.rolled_back
    assert adv_sandbox.failed_stage == "sandbox"
    assert adv_sandbox.rollback_exact_max_diff == 0.0
    assert sorted(mitosis.channels.keys()) == channels_before_adv

    # Adversarial 3: fake Lean theorem must roll back bit-exactly.
    adv_lean = gate.evaluate_and_commit(
        GrowthProposal(
            proposal_id="adv-fake-lean",
            channel_id="ch_adv_lean",
            domain="adversarial",
            k_new=k_bad,
            v_target=v_bad,
            sandbox_test_code="assert True",
            extra_lean_theorems=(("NullspaceMitosis", "SolisInvariants.does_not_exist_999"),),
        ),
        cycle_idx=5,
    )
    assert not adv_lean.committed
    assert adv_lean.rolled_back
    assert adv_lean.failed_stage == "lean_gate"
    assert adv_lean.rollback_exact_max_diff == 0.0
    assert sorted(mitosis.channels.keys()) == channels_before_adv
