"""Fast (<5s) regression battery for the Solis Core 10-Minute ASUS Gate.

Checks every core invariant without invoking slow subprocess builds:
- ``unit_sphere_k64_under_1e6``: exact ``K=64`` Cayley norm error ``< 1e-6``.
- ``footprint_under_50_mib``: total core (+ mitosis channels) memory ``< 50 MiB``.
- ``anchor_retention_ge_99_9pct``: AlphaEdit+Woodbury (or active mitosis) retains anchors.
- ``dark_memory_k8_beats_controls``: ``K=8`` phase-locking beats static and ``gamma=0``.
- ``lean_zero_sorry``: zero ``sorry``/``admit`` across all ``lean/SolisInvariants/*.lean``.
- ``lean_spec_lock_intact``: ``SPEC_LOCK.json`` is present and matches locked hashes (never ``PASS`` when missing).
- ``lean_proof_build_verified`` (``--release`` only): runs ``verify_anti_vacuity(strict_file_hash=True)`` and confirms built ``.olean`` artifacts exist.
- ``within_5s_budget``: entire fast Python battery completes under ``budget_s`` (default 5.0s).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor

from benchmarks.dark_memory_bench import _make_dark_memory_dataset
from localrsi.sleep.mitosis import MitosisManager
from localrsi.sleep.surprise_gate import ShockSource, SurpriseEvent
from localrsi.sleep.woodbury_imprint import SleepConsolidator
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.solis.spinor_llg import cayley_step
from localrsi.verify.lean_gate import LeanGate


def _check_unit_sphere_k64() -> tuple[bool, float]:
    gen = torch.Generator().manual_seed(17)
    s0 = torch.randn(32, 3, generator=gen, dtype=torch.float32)
    s0 = s0 / torch.linalg.vector_norm(s0, dim=-1, keepdim=True)
    omega = torch.randn(32, 3, generator=gen, dtype=torch.float32) * 1.5
    s = s0
    max_err = 0.0
    for _ in range(64):
        s = cayley_step(s, omega, dt=0.1)
        err = float((torch.linalg.vector_norm(s, dim=-1) - 1.0).abs().max().item())
        if err > max_err:
            max_err = err
    return max_err < 1e-6, max_err


def _check_footprint_mib(core: SolisCore, mitosis: MitosisManager | None = None) -> tuple[bool, float]:
    if mitosis is not None:
        n_bytes = mitosis.memory_bytes()
    else:
        n_bytes = sum(p.numel() * p.element_size() for p in core.parameters()) + sum(
            b.numel() * b.element_size() for b in core.buffers()
        )
    mib = n_bytes / (1024.0 * 1024.0)
    return mib < 50.0, mib


def _check_anchor_retention(
    mitosis: MitosisManager | None = None,
    protected_keys: Tensor | None = None,
    anchor_baseline: Tensor | None = None,
) -> tuple[bool, float]:
    if mitosis is not None and protected_keys is not None and anchor_baseline is not None:
        after = mitosis.augmented_read(protected_keys)
        base_norm = float(torch.linalg.norm(anchor_baseline).item()) + 1e-12
        drift = float(torch.linalg.norm(after - anchor_baseline).item()) / base_norm
        retention = max(0.0, 1.0 - drift)
        return retention >= 0.999, retention

    # Standalone fast check using a fresh SolisCore + SleepConsolidator.
    gen = torch.Generator().manual_seed(29)
    cfg = SolisCoreConfig(platonic_dim=256)
    tmp_core = SolisCore(cfg)
    raw = torch.randn(24, 256, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    basis = q.T.contiguous()  # [24, 256] orthonormal real rows
    prot = basis[:16]
    ep_k = basis[16:20]
    ep_v = basis[20:24]

    sleep = SleepConsolidator(tmp_core)
    sleep.register_protected_keys(prot)
    # Seed a known binding on protected keys so retention denominator is non-trivial.
    tmp_core.imprint_memories(prot, passes=2)
    for i in range(ep_k.shape[0]):
        sleep.online_wake_step(
            SurpriseEvent(
                event_id=f"reg-{i}",
                key=ep_k[i],
                expected_value=ep_v[i],
                source=ShockSource.VERIFIER_FAILURE,
            )
        )
    stats = sleep.consolidate_sleep()
    return stats.bg_retention >= 0.999, float(stats.bg_retention)


def _check_dark_memory_k8() -> tuple[bool, dict[str, float]]:
    """Fast synthetic clustered-manifold check reusing Phase 1's dark-memory generator."""
    dim = 256
    n_memories = 32
    recipient_mem, queries, targets = _make_dark_memory_dataset(
        n_memories=n_memories,
        dim=dim,
        seed=20261224,
        device="cpu",
    )

    core = SolisCore(SolisCoreConfig(platonic_dim=dim))
    core.imprint_memories(recipient_mem, passes=3)

    core_g0 = SolisCore(SolisCoreConfig(platonic_dim=dim, gamma=0.0))
    core_g0.holographic.field.copy_(core.holographic.field)
    core_g0._invalidate_cpu_cache()

    labels = torch.arange(n_memories)

    def _top1(vecs: Tensor) -> float:
        vn = vecs / torch.clamp(torch.linalg.vector_norm(vecs, dim=-1, keepdim=True), min=1e-8)
        cn = targets / torch.clamp(torch.linalg.vector_norm(targets, dim=-1, keepdim=True), min=1e-8)
        preds = (vn @ cn.T).argmax(dim=-1)
        return float((preds == labels).float().mean().item())

    static_acc = _top1(queries)
    r8 = core.refine_key(queries, num_steps=8, track_lyapunov=False).refined_key
    r0 = core_g0.refine_key(queries, num_steps=8, track_lyapunov=False).refined_key
    k8_acc = _top1(r8)
    g0_acc = _top1(r0)
    passed = k8_acc > static_acc and k8_acc > g0_acc
    return passed, {
        "static_top1": round(static_acc, 4),
        "gamma0_k8_top1": round(g0_acc, 4),
        "solis_k8_top1": round(k8_acc, 4),
    }


def _missing_locked_oleans(lean_gate: LeanGate) -> list[str]:
    lock_data = json.loads(lean_gate.spec_lock_path.read_text(encoding="utf-8"))
    locked_modules = lock_data.get("modules", {})
    lib_dir = lean_gate.project_dir / ".lake" / "build" / "lib"
    missing: list[str] = []
    for fname in sorted(locked_modules):
        mod_name = Path(fname).stem
        olean_path = lib_dir / f"{mod_name}.olean"
        if not olean_path.is_file():
            missing.append(f"{mod_name}.olean")
    return missing


def run_regression_battery(
    core: SolisCore | None = None,
    protected_keys: Tensor | None = None,
    anchor_baseline: Tensor | None = None,
    mitosis: MitosisManager | None = None,
    lean_project_dir: str | Path = Path("lean/SolisInvariants"),
    budget_s: float = 5.0,
    release: bool = False,
) -> dict[str, Any]:
    """Execute the Solis Core regression battery and return metrics, statuses, and gates.

    In fast dev mode (``release=False``), a missing ``SPEC_LOCK.json`` is reported
    explicitly as ``UNVERIFIED`` (failing ``lean_spec_lock_intact``), and the Lean
    proof build is reported explicitly as ``SKIPPED`` / ``UNVERIFIED``.
    In release mode (``release=True``), ``SPEC_LOCK.json`` must be present and
    match verified ``lake build`` + anti-vacuity proof evidence and ``.olean``
    artifacts.
    """
    t0 = time.perf_counter()
    target_core = core if core is not None else SolisCore(SolisCoreConfig(platonic_dim=256))

    us_ok, us_err = _check_unit_sphere_k64()
    fp_ok, fp_mib = _check_footprint_mib(target_core, mitosis=mitosis)
    ar_ok, ar_val = _check_anchor_retention(
        mitosis=mitosis,
        protected_keys=protected_keys,
        anchor_baseline=anchor_baseline,
    )
    dm_ok, dm_metrics = _check_dark_memory_k8()

    lean_gate = LeanGate(lean_project_dir)
    lean_files = [
        p for p in sorted(lean_gate.project_dir.glob("*.lean")) if p.name != "lakefile.lean"
    ]
    sorry_hits = lean_gate.scan_for_sorry() if lean_files else []
    if not lean_files:
        lean_ok = False
        lean_sorry_status = "UNVERIFIED"
    else:
        lean_ok = len(sorry_hits) == 0
        lean_sorry_status = "PASS" if lean_ok else "FAIL"

    lock_exists = lean_gate.spec_lock_path.is_file()
    if not lock_exists:
        lock_ok = False
        lock_errors = [f"SPEC_LOCK.json missing at {lean_gate.spec_lock_path}"]
        lock_status = "UNVERIFIED"
    else:
        lock_ok, lock_errors = lean_gate.verify_spec_lock(strict_file_hash=release)
        lock_status = "PASS" if lock_ok else "FAIL"

    python_elapsed_s = time.perf_counter() - t0
    budget_ok = python_elapsed_s < budget_s

    proof_build_ok: bool | None
    proof_build_errors: list[str] = []
    missing_oleans: list[str] = []
    av_report: dict[str, Any] | None = None
    lean_note = ""

    if not release:
        proof_build_ok = None
        proof_build_status = "SKIPPED"
        lean_verification_status = "FAIL" if (lock_exists and not lock_ok) or (lean_files and not lean_ok) else "UNVERIFIED"
        lean_note = (
            "Lean proof build skipped in fast dev mode; re-run with --release "
            "to verify lake build and anti-vacuity proofs."
        )
    elif not lock_ok:
        proof_build_ok = False
        proof_build_status = "SKIPPED"
        proof_build_errors = list(lock_errors)
        lean_verification_status = "FAIL"
        lean_note = "Lean proof build skipped because SPEC_LOCK.json is missing or invalid."
    else:
        av_ok, av_report = lean_gate.verify_anti_vacuity(strict_file_hash=True)
        missing_oleans = _missing_locked_oleans(lean_gate)
        proof_build_ok = bool(av_ok and not missing_oleans)
        proof_build_status = "PASS" if proof_build_ok else "FAIL"
        lean_verification_status = "PASS" if proof_build_ok else "FAIL"
        if not av_ok:
            if av_report.get("build_error"):
                proof_build_errors.append(str(av_report["build_error"]))
            else:
                proof_build_errors.append("anti_vacuity_verification_failed")
        if missing_oleans:
            proof_build_errors.append(f"missing_oleans:{','.join(missing_oleans)}")

    elapsed_s = time.perf_counter() - t0

    checks: dict[str, bool] = {
        "unit_sphere_k64_under_1e6": us_ok,
        "footprint_under_50_mib": fp_ok,
        "anchor_retention_ge_99_9pct": ar_ok,
        "dark_memory_k8_beats_controls": dm_ok,
        "lean_zero_sorry": lean_ok,
        "lean_spec_lock_intact": lock_ok,
        "within_5s_budget": budget_ok,
    }
    check_statuses: dict[str, str] = {
        "unit_sphere_k64_under_1e6": "PASS" if us_ok else "FAIL",
        "footprint_under_50_mib": "PASS" if fp_ok else "FAIL",
        "anchor_retention_ge_99_9pct": "PASS" if ar_ok else "FAIL",
        "dark_memory_k8_beats_controls": "PASS" if dm_ok else "FAIL",
        "lean_zero_sorry": lean_sorry_status,
        "lean_spec_lock_intact": lock_status,
        "lean_proof_build": proof_build_status,
        "within_5s_budget": "PASS" if budget_ok else "FAIL",
    }
    if release:
        checks["lean_proof_build_verified"] = bool(proof_build_ok)
        check_statuses["lean_proof_build_verified"] = proof_build_status

    lean_verification: dict[str, Any] = {
        "status": lean_verification_status,
        "spec_lock_present": lock_exists,
        "spec_lock_status": lock_status,
        "proof_build_status": proof_build_status,
        "errors": list(lock_errors) + list(proof_build_errors),
    }
    if lean_note:
        lean_verification["note"] = lean_note
    if release:
        lean_verification["missing_oleans"] = missing_oleans
        if av_report is not None:
            lean_verification["anti_vacuity"] = av_report

    return {
        "mode": "release" if release else "dev",
        "all_passed": all(checks.values()),
        "checks": checks,
        "check_statuses": check_statuses,
        "lean_verification": lean_verification,
        "elapsed_s": round(elapsed_s, 4),
        "metrics": {
            "unit_sphere_k64_max_err": us_err,
            "footprint_mib": round(fp_mib, 4),
            "anchor_retention": ar_val,
            "dark_memory": dm_metrics,
            "lean_sorry_hits": sorry_hits,
            "lean_spec_lock_errors": lock_errors,
            "lean_proof_build_errors": proof_build_errors,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Solis Core regression battery")
    parser.add_argument(
        "--release",
        action="store_true",
        help="Fail unless SPEC_LOCK.json is present and matches verified Lean proof-build evidence.",
    )
    parser.add_argument(
        "--lean-project-dir",
        type=Path,
        default=Path("lean/SolisInvariants"),
        help="Path to the Lean SolisInvariants project directory.",
    )
    parser.add_argument(
        "--budget-s",
        type=float,
        default=5.0,
        help="Runtime budget in seconds for the fast Python regression checks.",
    )
    args = parser.parse_args(argv)
    result = run_regression_battery(
        lean_project_dir=args.lean_project_dir,
        budget_s=args.budget_s,
        release=args.release,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
