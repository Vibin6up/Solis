"""Rule 3 anti-vacuity tests: spec lock, witnesses, counterexamples, and planted-error mutations."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch

import benchmarks.regression_battery as reg_mod
from localrsi.sleep.mitosis import MitosisManager
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.verify.commit_gate import CommitGate, GrowthProposal
from localrsi.verify.lean_gate import LeanGate
from localrsi.verify.sandbox_runner import SandboxRunner


def _copy_lean_project(dst: Path) -> Path:
    src = Path("lean/SolisInvariants")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".lake"))
    return dst


def _ortho_rows(n_rows: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(n_rows, dim, generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    return q.T.contiguous()


def test_anti_vacuity_passes_on_locked_project() -> None:
    gate = LeanGate()
    ok, report = gate.verify_anti_vacuity(strict_file_hash=True)
    assert ok, f"Anti-vacuity failed: {report}"
    assert report["spec_lock_ok"] is True
    assert report["sorry_hits"] == []
    assert report["custom_axioms"] == []
    assert report["build_ok"] is True
    assert len(report["witnesses"]) == 2
    assert len(report["counterexamples"]) == 2
    for info in (*report["witnesses"].values(), *report["counterexamples"].values()):
        assert info["passed"] is True
        assert "sorryAx" not in info["axioms"]

    orb = gate.verify_theorem(
        "SolisInvariants.cayleyOrbit_unit_sphere",
        source_file="UnitSphere.lean",
        module_name="UnitSphere",
    )
    assert orb.passed
    assert set(orb.axioms).issubset({"propext", "Quot.sound", "Classical.choice"})


def test_planted_error_breaks_norm_preservation_caught_by_lock_and_kernel(tmp_path: Path) -> None:
    tmp_proj = _copy_lean_project(tmp_path / "SolisInvariants")
    us_path = tmp_proj / "UnitSphere.lean"
    orig = us_path.read_text(encoding="utf-8")
    target = "add s (smul c (add u w))"
    assert target in orig
    # Deliberately drop the a × (a × s) term to break norm preservation.
    mutated = orig.replace(target, "add s (smul c u)", 1)
    us_path.write_text(mutated, encoding="utf-8")

    # (a) Immutable SPEC_LOCK catches the tampered definition immediately.
    gate = LeanGate(tmp_proj)
    lock_ok, lock_errors = gate.verify_spec_lock()
    assert not lock_ok
    assert any("spec_sha256_mismatch:UnitSphere.lean" in e for e in lock_errors)

    # (b) Even if an attacker re-locks SPEC_LOCK.json on the broken definition,
    #     the Lean 4 kernel STILL rejects cayleyStep_unit_sphere / lake build!
    gate.generate_spec_lock()
    build_ok, build_out = gate.build_project(force=True, enforce_spec_lock=True)
    assert not build_ok
    thm_res = gate.verify_theorem(
        "SolisInvariants.cayleyStep_unit_sphere",
        module_name="UnitSphere",
        enforce_spec_lock=True,
    )
    assert not thm_res.passed
    assert build_out != ""


def test_planted_vacuity_theorem_weakening_rejected_by_commit_gate(tmp_path: Path) -> None:
    tmp_proj = _copy_lean_project(tmp_path / "SolisInvariants")
    us_path = tmp_proj / "UnitSphere.lean"
    orig = us_path.read_text(encoding="utf-8")
    old_thm = (
        "theorem cayleyStep_unit_sphere {R : Type} [SolisField R] (a s : Vec3 R)\n"
        "    (hs : normSq s = 1) : normSq (cayleyStep a s) = 1 := by\n"
        "  rw [cayleyStep_normSq, hs]"
    )
    weak_thm = (
        "theorem cayleyStep_unit_sphere {R : Type} [SolisField R] (a s : Vec3 R)\n"
        "    (_hs : normSq s = 1) : normSq (cayleyStep a s) = normSq (cayleyStep a s) := by\n"
        "  rfl"
    )
    assert old_thm in orig
    us_path.write_text(orig.replace(old_thm, weak_thm, 1), encoding="utf-8")

    tampered_gate = LeanGate(tmp_proj)
    lock_ok, lock_errors = tampered_gate.verify_spec_lock()
    assert not lock_ok
    assert any("spec_sha256_mismatch:UnitSphere.lean" in e for e in lock_errors)

    rows = _ortho_rows(40, 256, seed=123)
    prot, k_new, v_tgt = rows[:24], rows[24:32], rows[32:40]
    core = SolisCore(SolisCoreConfig(platonic_dim=256))
    core.imprint_memories(prot, passes=2)
    mitosis = MitosisManager(core)
    mitosis.register_protected_keys(prot)
    field_snap = core.holographic.field.detach().clone()

    cg = CommitGate(mitosis=mitosis, lean_gate=tampered_gate, sandbox=SandboxRunner())
    receipt = cg.evaluate_and_commit(
        GrowthProposal(
            proposal_id="vacuous-thm-attack",
            channel_id="ch_vacuous",
            domain="adversarial",
            k_new=k_new,
            v_target=v_tgt,
            sandbox_test_code="assert True",
        )
    )
    assert not receipt.committed
    assert receipt.rolled_back
    assert receipt.failed_stage == "lean_gate"
    assert receipt.rollback_exact_max_diff == 0.0
    assert float((core.holographic.field - field_snap).abs().max().item()) == 0.0


def test_planted_custom_axiom_rejected(tmp_path: Path) -> None:
    tmp_proj = _copy_lean_project(tmp_path / "SolisInvariants")
    us_path = tmp_proj / "UnitSphere.lean"
    orig = us_path.read_text(encoding="utf-8")
    planted = orig.replace(
        "end SolisInvariants",
        "\naxiom cheat_solis_axiom : False\n\nend SolisInvariants",
        1,
    )
    us_path.write_text(planted, encoding="utf-8")

    gate = LeanGate(tmp_proj)
    assert len(gate.scan_for_custom_axioms()) >= 1
    lock_ok, lock_errors = gate.verify_spec_lock()
    assert not lock_ok
    assert any("custom_axiom" in e for e in lock_errors)

    # Even if attacker disables spec-lock enforcement, build_project rejects custom axioms!
    build_ok, build_msg = gate.build_project(force=True, enforce_spec_lock=False)
    assert not build_ok
    assert "custom axiom" in build_msg.lower()


def test_planted_python_norm_mutation_rejected_by_regression_and_commit_gate(
    monkeypatch,
) -> None:
    def _broken_euler_step(s: torch.Tensor, omega: torch.Tensor, dt: float | torch.Tensor) -> torch.Tensor:
        return s + dt * torch.linalg.cross(omega, s, dim=-1)

    monkeypatch.setattr(reg_mod, "cayley_step", _broken_euler_step)

    reg = reg_mod.run_regression_battery()
    assert not reg["all_passed"]
    assert reg["checks"]["unit_sphere_k64_under_1e6"] is False
    assert reg["metrics"]["unit_sphere_k64_max_err"] > 1e-3

    rows = _ortho_rows(40, 256, seed=321)
    prot, k_new, v_tgt = rows[:24], rows[24:32], rows[32:40]
    core = SolisCore(SolisCoreConfig(platonic_dim=256))
    core.imprint_memories(prot, passes=2)
    mitosis = MitosisManager(core)
    mitosis.register_protected_keys(prot)
    field_snap = core.holographic.field.detach().clone()

    cg = CommitGate(mitosis=mitosis, lean_gate=LeanGate(), sandbox=SandboxRunner())
    receipt = cg.evaluate_and_commit(
        GrowthProposal(
            proposal_id="broken-python-euler",
            channel_id="ch_euler_bad",
            domain="adversarial",
            k_new=k_new,
            v_target=v_tgt,
            sandbox_test_code="assert True",
        )
    )
    assert not receipt.committed
    assert receipt.rolled_back
    assert receipt.failed_stage == "regression_battery"
    assert receipt.rollback_exact_max_diff == 0.0
    assert float((core.holographic.field - field_snap).abs().max().item()) == 0.0
