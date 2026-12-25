#!/usr/bin/env python3
"""Phase 5b: Annealed Gilbert Damping ``alpha(k)`` Stress Benchmark.

Evaluates whether a non-negative explore-then-lock damping schedule
(``alpha_schedule="annealed"``, low ``alpha=0.0`` during the first 65% of
steps followed by a smooth cosine ramp to ``alpha=1.0``) captures both the
harsh-kick escape rate of ``alpha=0.0`` and the attractor lock-in residual of
constant ``alpha=1.0`` on real ``Qwen4-35B-A3B`` Layer-23 representations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.alpha_kagome_probation import _harsh_kick
from benchmarks.real_qwen4_loader import (
    DEFAULT_LPD1_PATH,
    fit_platonic_256_pca,
    load_qwen4_lpd1_sequences,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.bus import retrieval_metrics
from localrsi.solis import SolisCore, SolisCoreConfig, compute_alpha_schedule

PREREG_ANNEALED_ALPHA: tuple[dict[str, str], ...] = (
    {
        "id": "AA1_invariants_preserved",
        "condition": "annealed maintains min_alpha_step >= 0.0 and max_norm_error < 1e-6 across amp = 1.4, 1.8 at K = 32",
    },
    {
        "id": "AA2_annealed_beats_alpha1_escape",
        "condition": "At amp = 1.4, K = 32 or amp = 1.8, K = 32, annealed achieves strictly higher top-1 than constant alpha = 1.0",
    },
    {
        "id": "AA3_annealed_beats_alpha0_residual",
        "condition": "At both amp = 1.4 and amp = 1.8 (K = 32), annealed achieves final_step_residual < 0.5 * alpha0_final_step_residual",
    },
    {
        "id": "AA4_annealed_captures_both_escape_and_lock",
        "condition": "At amp = 1.4, K = 32, annealed achieves top-1 >= alpha0_top1 - 0.05 and final_step_residual < 0.5 * alpha0_final_step_residual",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def run_annealed_alpha_bench(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    amps: tuple[float, ...] = (1.0, 1.4, 1.8),
    num_steps: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_ANNEALED_ALPHA)
    data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l23 = data["seq_layers"][23]
    mu23, basis23, _ = fit_platonic_256_pca(l23[:120], rank=PLATONIC_DIM_256)
    eval_l23 = project_to_256pc(l23[120:], mu23, basis23)
    mem = eval_l23[:48]

    base_core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    base_core.imprint_memories(mem, passes=8)

    configs = (
        ("alpha_0.0", 0.0, 0.0, "constant"),
        ("alpha_1.0", 1.0, 1.0, "constant"),
        ("annealed", 1.0, 0.0, "annealed"),
    )

    results_by_amp: dict[str, dict[str, Any]] = {}
    for amp in amps:
        q_kicked = _harsh_kick(mem, amp=amp, seed=seed + int(amp * 100))
        row: dict[str, Any] = {}
        for label, alpha_max, alpha_min, sched in configs:
            sched_vals = compute_alpha_schedule(
                num_steps=num_steps, alpha=alpha_max, alpha_min=alpha_min, schedule=sched
            )
            r = base_core.refine_key(
                q_kicked,
                num_steps=num_steps,
                track_lyapunov=True,
                alpha_override=alpha_max,
                alpha_min_override=alpha_min,
                alpha_schedule_override=sched,
            )
            m = retrieval_metrics(r.refined_key, mem)
            row[label] = {
                "top1": m["top1"],
                "mean_cosine": m["mean_cosine"],
                "final_step_residual": float(r.trace.step_residuals_mean[-1]) if r.trace else 0.0,
                "mean_lyapunov": float(r.trace.mean_lyapunov) if r.trace else 0.0,
                "max_norm_error": float(r.trace.overall_max_norm_error) if r.trace else 0.0,
                "min_alpha_step": float(min(sched_vals)) if sched_vals else 0.0,
                "max_alpha_step": float(max(sched_vals)) if sched_vals else 0.0,
                "alpha_schedule_values": [round(float(v), 6) for v in sched_vals],
            }
        results_by_amp[str(amp)] = row

    r14 = results_by_amp["1.4"]
    r18 = results_by_amp["1.8"]

    aa1_ok = (
        r14["annealed"]["min_alpha_step"] >= 0.0
        and r18["annealed"]["min_alpha_step"] >= 0.0
        and r14["annealed"]["max_norm_error"] < 1e-6
        and r18["annealed"]["max_norm_error"] < 1e-6
    )
    aa2_ok = (
        r14["annealed"]["top1"] > r14["alpha_1.0"]["top1"]
        or r18["annealed"]["top1"] > r18["alpha_1.0"]["top1"]
    )
    aa3_ok = (
        r14["annealed"]["final_step_residual"] < 0.5 * r14["alpha_0.0"]["final_step_residual"]
        and r18["annealed"]["final_step_residual"] < 0.5 * r18["alpha_0.0"]["final_step_residual"]
    )
    aa4_ok = (
        r14["annealed"]["top1"] >= r14["alpha_0.0"]["top1"] - 0.05
        and r14["annealed"]["final_step_residual"] < 0.5 * r14["alpha_0.0"]["final_step_residual"]
    )

    checks = {
        "AA1_invariants_preserved": (
            aa1_ok,
            f"amp1.4 min_a={r14['annealed']['min_alpha_step']:.3f} norm_err={r14['annealed']['max_norm_error']:.2e} | amp1.8 min_a={r18['annealed']['min_alpha_step']:.3f} norm_err={r18['annealed']['max_norm_error']:.2e}",
        ),
        "AA2_annealed_beats_alpha1_escape": (
            aa2_ok,
            f"amp1.4: ann={r14['annealed']['top1']*100:.1f}% vs a1={r14['alpha_1.0']['top1']*100:.1f}% | amp1.8: ann={r18['annealed']['top1']*100:.1f}% vs a1={r18['alpha_1.0']['top1']*100:.1f}%",
        ),
        "AA3_annealed_beats_alpha0_residual": (
            aa3_ok,
            f"amp1.4: ann={r14['annealed']['final_step_residual']:.3e} vs a0={r14['alpha_0.0']['final_step_residual']:.3e} | amp1.8: ann={r18['annealed']['final_step_residual']:.3e} vs a0={r18['alpha_0.0']['final_step_residual']:.3e}",
        ),
        "AA4_annealed_captures_both_escape_and_lock": (
            aa4_ok,
            f"amp1.4: ann_top1={r14['annealed']['top1']*100:.1f}% (a0={r14['alpha_0.0']['top1']*100:.1f}%) | ann_res={r14['annealed']['final_step_residual']:.3e} (a0={r14['alpha_0.0']['final_step_residual']:.3e})",
        ),
    }
    preds = [
        {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
        for p in PREREG_ANNEALED_ALPHA
    ]

    return {
        "phase": "phase5b_annealed_alpha_damping",
        "data_source": data["source_path"],
        "preregistration_sha256": prereg_sha,
        "num_steps": int(num_steps),
        "amps": [float(a) for a in amps],
        "results_by_amp": results_by_amp,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5b: Annealed alpha(k) stress test")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase5b-annealed-alpha.json"))
    args = parser.parse_args()

    rep = run_annealed_alpha_bench(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 5b: Annealed Damping alpha(k) on Real Qwen4-35B Harsh Kicks (K=32) ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    for amp_s, row in rep["results_by_amp"].items():
        print(f"\n  amp={amp_s}:")
        for label in ("alpha_0.0", "alpha_1.0", "annealed"):
            d = row[label]
            print(
                f"    {label:9s} | top1={d['top1']*100:5.1f}% cos={d['mean_cosine']:.4f} "
                f"res={d['final_step_residual']:.3e} lam={d['mean_lyapunov']:+.4f} "
                f"norm_err={d['max_norm_error']:.2e}"
            )
    print(f"\nPhase 5b Annealed Alpha Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
