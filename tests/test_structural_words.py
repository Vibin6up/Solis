"""Phase 2 tests for LeanGate, StructuralWords.lean (W01..W03), and StructuralWordDistiller."""

from __future__ import annotations

import math

import pytest
import torch

from localrsi import PLATONIC_DIM_256
from localrsi.solis import (
    DomainReading,
    PhaseTrajectory,
    SolisCore,
    SolisCoreConfig,
    StructuralVocabulary,
    StructuralWord,
    StructuralWordDistiller,
    VerificationStatus,
    create_seed_w01,
    create_seed_w02,
    create_seed_w03,
    trajectory_to_platonic_key,
)
from localrsi.verify import LeanGate


def test_lean_gate_verifies_w01_w02_w03_and_promotes() -> None:
    gate = LeanGate()
    ok, msg = gate.build_project()
    assert ok, f"lake build failed: {msg}"
    assert gate.scan_for_sorry() == []

    vocab = StructuralVocabulary()
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    distiller = StructuralWordDistiller(vocabulary=vocab, lean_gate=gate, core=core, min_domains=2)

    for word in (create_seed_w01(), create_seed_w02(), create_seed_w03()):
        assert word.promoted is False
        promoted, results, key_t = distiller.distill_verify_and_promote(word, bind_to_core=True)
        assert promoted is True, f"Failed to promote {word.word_id}: {results}"
        assert len(word.verified_domains()) >= 2
        assert key_t is not None and key_t.shape == (PLATONIC_DIM_256,)
        for dom, res in results.items():
            assert res.passed is True, f"{word.word_id}/{dom} failed: {res.stderr}"
            assert res.proof_sha256 is not None and len(res.proof_sha256) == 64

    assert len(vocab.list_words(promoted_only=True)) == 3

    # Verify global-phase-invariant resonance matching recovers W01
    w01 = vocab.get("W01")
    shifted = PhaseTrajectory(
        num_scales=w01.trajectory.num_scales,
        num_steps=w01.trajectory.num_steps,
        platonic_dim=w01.trajectory.platonic_dim,
        phases=[[p + 1.77 for p in row] for row in w01.trajectory.phases],
    )
    matches = vocab.match(shifted, top_k=1, promoted_only=True)
    assert matches[0][0] == "W01"
    assert matches[0][1] > 1.0 - 1e-6

    # Check embedded Platonic key matches deterministic norm sqrt(256) = 16
    emb = trajectory_to_platonic_key(w01.trajectory, platonic_dim=PLATONIC_DIM_256)
    assert abs(float(torch.linalg.vector_norm(emb).item()) - math.sqrt(PLATONIC_DIM_256)) < 1e-4


def test_lean_gate_rejects_nonexistent_theorem_and_blocks_promotion() -> None:
    gate = LeanGate()
    bad_res = gate.verify_theorem("SolisInvariants.nonexistent_fake_theorem")
    assert bad_res.passed is False
    assert bad_res.proof_sha256 is None

    fake_word = StructuralWord(
        word_id="W99",
        name="Unproven fake word",
        description="Should be rejected by LeanGate.",
        arity=2,
        step_count=1,
        trajectory=PhaseTrajectory(num_scales=1, num_steps=1, phases=[[0.0]]),
        readings={
            "domain_a": DomainReading(
                domain="domain_a",
                lhs="f(x)",
                rhs="g(x)",
                rewrite_steps=["wishful thinking"],
                lean_theorem="SolisInvariants.nonexistent_fake_a",
                lean_statement="False",
            ),
            "domain_b": DomainReading(
                domain="domain_b",
                lhs="p(x)",
                rhs="q(x)",
                rewrite_steps=["more wishful thinking"],
                lean_theorem="SolisInvariants.nonexistent_fake_b",
                lean_statement="False",
            ),
        },
    )
    vocab = StructuralVocabulary()
    distiller = StructuralWordDistiller(vocabulary=vocab, lean_gate=gate, min_domains=2)
    promoted, results, key_t = distiller.distill_verify_and_promote(fake_word)
    assert promoted is False
    assert key_t is None
    assert all(r.status == VerificationStatus.FAILED for r in fake_word.readings.values())
    assert all(not res.passed for res in results.values())
    with pytest.raises(ValueError, match="Cannot promote W99"):
        vocab.promote("W99", min_domains=2)
