"""The 10-Minute ASUS Commit Gate with atomic rollback for Solis Core growth.

Every candidate structural growth step (nullspace mitosis channel + optional
structural word) must pass ALL independent gates before committing:

1. Step-0 zero-shock equivalence (``< 1e-6`` max output diff at ``g_coupling = 0``).
2. Lean-4 kernel verification (core invariants + candidate word readings).
3. Isolated ``bwrap --unshare-net`` sandbox test execution.
4. Protected anchor retention (``>= min_anchor_retention``) and OOD cosine gain.
5. Fast ``< 5s`` regression battery (unit-sphere, footprint, dark memory, zero ``sorry``).

If ANY check fails, ``MitosisManager.restore(snapshot)`` atomically restores
the parent field, protected keys, and channel registry with bit-exact equality.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import torch
from torch import Tensor

from localrsi.sleep.mitosis import MitosisManager, _isometric_pack_unit
from localrsi.solis.vocabulary import StructuralVocabulary, StructuralWord
from localrsi.verify.lean_gate import LeanGate
from localrsi.verify.sandbox_runner import SandboxRunner


@dataclass
class GrowthProposal:
    """Candidate autonomous growth step submitted to ``CommitGate``."""

    proposal_id: str
    channel_id: str
    domain: str
    k_new: Tensor
    v_target: Tensor
    sandbox_test_code: str
    k_eval: Tensor | None = None
    v_eval: Tensor | None = None
    rank: int = 8
    g_coupling: float = 1.0
    candidate_word: StructuralWord | None = None
    word_module_name: str = "StructuralWords"
    extra_lean_theorems: tuple[tuple[str, str], ...] = ()
    corrupt_protected_field: bool = False
    min_ood_gain: float = 0.05
    min_anchor_retention: float = 0.9999


@dataclass
class GateReceipt:
    """Auditable outcome receipt for one ``CommitGate`` evaluation."""

    proposal_id: str
    channel_id: str
    committed: bool
    rolled_back: bool
    failed_stage: str | None
    rejection_reason: str | None
    step0_max_diff: float
    ood_cos_before: float
    ood_cos_after: float
    ood_gain: float
    anchor_retention: float
    anchor_max_drift: float
    lean_checks: dict[str, bool] = field(default_factory=dict)
    sandbox_mode: str = "unknown"
    sandbox_passed: bool = False
    regression_passed: bool = False
    rollback_exact_max_diff: float = 0.0
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "channel_id": self.channel_id,
            "committed": self.committed,
            "rolled_back": self.rolled_back,
            "failed_stage": self.failed_stage,
            "rejection_reason": self.rejection_reason,
            "step0_max_diff": self.step0_max_diff,
            "ood_cos_before": round(self.ood_cos_before, 6),
            "ood_cos_after": round(self.ood_cos_after, 6),
            "ood_gain": round(self.ood_gain, 6),
            "anchor_retention": self.anchor_retention,
            "anchor_max_drift": self.anchor_max_drift,
            "lean_checks": dict(self.lean_checks),
            "sandbox_mode": self.sandbox_mode,
            "sandbox_passed": self.sandbox_passed,
            "regression_passed": self.regression_passed,
            "rollback_exact_max_diff": self.rollback_exact_max_diff,
            "duration_ms": round(self.duration_ms, 3),
        }


def _mean_complex_cos(pred: Tensor, target: Tensor) -> float:
    p = pred.to(dtype=torch.complex128)
    t = target.to(dtype=torch.complex128)
    if p.ndim == 1:
        p = p.unsqueeze(0)
        t = t.unsqueeze(0)
    num = (p.conj() * t).sum(dim=-1).real
    den = torch.linalg.vector_norm(p, dim=-1) * torch.linalg.vector_norm(t, dim=-1) + 1e-12
    return float((num / den).mean().item())


_CORE_REQUIRED_THEOREMS: tuple[tuple[str, str], ...] = (
    ("UnitSphere", "SolisInvariants.cayleyOrbit_unit_sphere"),
    ("NullspaceMitosis", "SolisInvariants.mitosis_zero_coupling_exact"),
    ("NullspaceMitosis", "SolisInvariants.nullspace_mitosis_preserves_key"),
)


class CommitGate:
    """Atomic formal + sandbox + regression gate for Solis Core self-growth."""

    def __init__(
        self,
        mitosis: MitosisManager,
        lean_gate: LeanGate | None = None,
        sandbox: SandboxRunner | None = None,
        vocabulary: StructuralVocabulary | None = None,
        regression_budget_s: float = 5.0,
    ) -> None:
        self.mitosis = mitosis
        self.lean_gate = lean_gate if lean_gate is not None else LeanGate()
        self.sandbox = sandbox if sandbox is not None else SandboxRunner()
        self.vocabulary = vocabulary
        self.regression_budget_s = float(regression_budget_s)
        self.receipts: list[GateReceipt] = []

    def _rollback(self, snap: dict[str, Any]) -> float:
        orig_field = snap["field"]
        self.mitosis.restore(snap)
        with torch.no_grad():
            diff = float((self.mitosis.core.holographic.field - orig_field).abs().max().item())
        return diff

    def evaluate_and_commit(
        self,
        proposal: GrowthProposal,
        cycle_idx: int = 0,
    ) -> GateReceipt:
        """Run all Commit Gate stages; commit iff all pass, else atomically roll back."""
        t0_ns = time.perf_counter_ns()
        snap = self.mitosis.snapshot()
        dev = self.mitosis.device
        eps = self.mitosis.core.config.eps

        k_prot = self.mitosis.protected_keys_complex
        k_prot_rows = k_prot.T.contiguous() if k_prot is not None else None
        base_prot = self.mitosis.augmented_read(k_prot_rows) if k_prot_rows is not None else None

        k_eval = proposal.k_new if proposal.k_eval is None else proposal.k_eval
        v_eval = proposal.v_target if proposal.v_eval is None else proposal.v_eval
        v_eval_z = _isometric_pack_unit(v_eval, device=dev, eps=eps)
        base_ood = self.mitosis.augmented_read(k_eval)
        ood_before = _mean_complex_cos(base_ood, v_eval_z)

        step0_max_diff = 0.0
        ood_after = ood_before
        anchor_retention = 1.0
        anchor_max_drift = 0.0
        lean_checks: dict[str, bool] = {}
        sandbox_mode = self.sandbox.isolation_mode
        sandbox_passed = False
        regression_passed = False

        def _reject(stage: str, reason: str) -> GateReceipt:
            rb_diff = self._rollback(snap)
            receipt = GateReceipt(
                proposal_id=proposal.proposal_id,
                channel_id=proposal.channel_id,
                committed=False,
                rolled_back=True,
                failed_stage=stage,
                rejection_reason=reason,
                step0_max_diff=step0_max_diff,
                ood_cos_before=ood_before,
                ood_cos_after=ood_after,
                ood_gain=ood_after - ood_before,
                anchor_retention=anchor_retention,
                anchor_max_drift=anchor_max_drift,
                lean_checks=lean_checks,
                sandbox_mode=sandbox_mode,
                sandbox_passed=sandbox_passed,
                regression_passed=regression_passed,
                rollback_exact_max_diff=rb_diff,
                duration_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
            )
            self.receipts.append(receipt)
            return receipt

        # Stage 1: Spawn with g_coupling=0 and verify exact step-0 equivalence.
        try:
            self.mitosis.spawn_channel(
                channel_id=proposal.channel_id,
                rank=proposal.rank,
                domain=proposal.domain,
                cycle_idx=cycle_idx,
                candidate_keys=proposal.k_new,
            )
        except Exception as exc:
            return _reject("spawn", f"spawn_error:{exc}")

        if base_prot is not None and k_prot_rows is not None:
            prot_s0 = self.mitosis.augmented_read(k_prot_rows)
            step0_max_diff = max(step0_max_diff, float((prot_s0 - base_prot).abs().max().item()))
        ood_s0 = self.mitosis.augmented_read(k_eval)
        step0_max_diff = max(step0_max_diff, float((ood_s0 - base_ood).abs().max().item()))
        if step0_max_diff >= 1e-6:
            return _reject("step0_equivalence", f"step0_diff={step0_max_diff:.3e}>=1e-6")

        # Stage 2: Fit channel inside its nullspace (and optional adversarial corruption).
        self.mitosis.activate_and_fit_channel(
            channel_id=proposal.channel_id,
            k_new=proposal.k_new,
            v_target=proposal.v_target,
            g_coupling=proposal.g_coupling,
        )
        if proposal.corrupt_protected_field:
            with torch.no_grad():
                self.mitosis.core.holographic.field[0].add_(0.25 + 0.1j)
            self.mitosis.core._invalidate_cpu_cache()

        # Stage 3: Measure protected anchor retention and OOD cosine gain.
        if base_prot is not None and k_prot_rows is not None:
            prot_after = self.mitosis.augmented_read(k_prot_rows)
            diff_p = prot_after - base_prot
            anchor_max_drift = float(diff_p.abs().max().item())
            base_norm = float(torch.linalg.norm(base_prot).item()) + 1e-12
            rel_drift = float(torch.linalg.norm(diff_p).item()) / base_norm
            anchor_retention = max(0.0, 1.0 - rel_drift)
        ood_after = _mean_complex_cos(self.mitosis.augmented_read(k_eval), v_eval_z)
        ood_gain = ood_after - ood_before

        # Stage 4: Lean-4 anti-vacuity lock + kernel verification.
        if self.lean_gate.spec_lock_path.is_file():
            av_ok, av_report = self.lean_gate.verify_anti_vacuity()
            lean_checks["anti_vacuity_lock"] = av_ok
            if not av_ok:
                reason = (
                    "; ".join(av_report.get("spec_lock_errors", []))
                    or av_report.get("build_error")
                    or "anti_vacuity_witness_or_counterexample_failed"
                )
                return _reject("lean_gate", f"anti_vacuity_failed:{reason}")

        for mod_name, thm in (*_CORE_REQUIRED_THEOREMS, *proposal.extra_lean_theorems):
            res = self.lean_gate.verify_theorem(thm, module_name=mod_name)
            lean_checks[thm] = res.passed
            if not res.passed:
                return _reject("lean_gate", f"theorem_failed:{thm}")

        if proposal.candidate_word is not None:
            word_res = self.lean_gate.verify_word_readings(
                proposal.candidate_word, module_name=proposal.word_module_name
            )
            for dom, w_r in word_res.items():
                lean_checks[f"{proposal.candidate_word.word_id}:{dom}"] = w_r.passed
            if not all(w_r.passed for w_r in word_res.values()) or not proposal.candidate_word.can_promote():
                return _reject("lean_gate", f"word_verification_failed:{proposal.candidate_word.word_id}")

        # Stage 5: Isolated bwrap sandbox test execution.
        sb = self.sandbox.run(proposal.sandbox_test_code)
        sandbox_mode = sb.isolation_mode
        sandbox_passed = sb.passed
        if not sb.passed:
            return _reject("sandbox", f"sandbox_failed:{sb.error}")

        # Stage 6: Anchor retention & OOD improvement thresholds.
        if anchor_retention < proposal.min_anchor_retention:
            return _reject(
                "anchor_retention",
                f"anchor_retention={anchor_retention:.6f}<{proposal.min_anchor_retention:.6f}",
            )
        if ood_gain < proposal.min_ood_gain:
            return _reject("ood_gain", f"ood_gain={ood_gain:.4f}<{proposal.min_ood_gain:.4f}")

        # Stage 7: Fast (<5s) regression battery.
        from benchmarks.regression_battery import run_regression_battery

        reg = run_regression_battery(
            core=self.mitosis.core,
            protected_keys=k_prot_rows,
            anchor_baseline=base_prot,
            mitosis=self.mitosis,
            lean_project_dir=self.lean_gate.project_dir,
            budget_s=self.regression_budget_s,
        )
        regression_passed = bool(reg["all_passed"])
        if not regression_passed:
            failed = [k for k, v in reg["checks"].items() if not v]
            return _reject("regression_battery", f"failed_checks:{','.join(failed)}")

        # Commit! Promote optional verified word into vocabulary.
        if proposal.candidate_word is not None and self.vocabulary is not None:
            existing = {w.word_id for w in self.vocabulary.list_words()}
            if proposal.candidate_word.word_id not in existing:
                self.vocabulary.register(proposal.candidate_word)
            self.vocabulary.promote(proposal.candidate_word.word_id)

        receipt = GateReceipt(
            proposal_id=proposal.proposal_id,
            channel_id=proposal.channel_id,
            committed=True,
            rolled_back=False,
            failed_stage=None,
            rejection_reason=None,
            step0_max_diff=step0_max_diff,
            ood_cos_before=ood_before,
            ood_cos_after=ood_after,
            ood_gain=ood_gain,
            anchor_retention=anchor_retention,
            anchor_max_drift=anchor_max_drift,
            lean_checks=lean_checks,
            sandbox_mode=sandbox_mode,
            sandbox_passed=sandbox_passed,
            regression_passed=regression_passed,
            rollback_exact_max_diff=0.0,
            duration_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
        )
        self.receipts.append(receipt)
        return receipt


__all__ = ["CommitGate", "GateReceipt", "GrowthProposal"]
