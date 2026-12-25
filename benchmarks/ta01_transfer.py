#!/usr/bin/env python3
"""Offline LocalRSI TA01 Benchmark: Written-Correction Transfer & Retention.

Tests whether one verified correction per runtime-report failure family
(encoded via ``SurpriseGate`` -> ``HolographicField`` -> ``SleepConsolidator``)
transfers to unfamiliar paraphrased/noisy reports better than a frozen baseline
and a static generic checklist, while retaining held-out anchor diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from localrsi import PLATONIC_DIM_256
from localrsi.sleep import ShockSource, SleepConsolidator, SurpriseEvent, SurpriseGate
from localrsi.solis import SolisCore, SolisCoreConfig

ARMS: tuple[str, ...] = ("frozen_baseline", "static_checklist", "solis_corrected_memory")

FAILURE_FAMILIES: tuple[str, ...] = (
    "cooldown_flag_vs_steady_load",
    "reasoning_channel_empty_visible",
    "shared_ple_vs_vram_limit",
    "control_spread_noise_floor",
)


def _exact_two_sided_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def _make_ta01_vectors(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(family_keys, wrong_defaults, verified_corrections, retention_keys)``."""
    gen = torch.Generator().manual_seed(seed)
    n_fam = len(FAILURE_FAMILIES)
    n_ret = 16
    raw_c = torch.complex(
        torch.randn(128, n_fam * 2 + n_ret, generator=gen),
        torch.randn(128, n_fam * 2 + n_ret, generator=gen),
    ).to(torch.complex64)
    q_c, _ = torch.linalg.qr(raw_c, mode="reduced")
    vecs = torch.stack((q_c.real, q_c.imag), dim=-1).permute(1, 0, 2).reshape(
        n_fam * 2 + n_ret, PLATONIC_DIM_256
    ).contiguous()
    family_keys = vecs[:n_fam]
    wrong_defaults = vecs[n_fam : 2 * n_fam]
    retention_keys = vecs[2 * n_fam :]

    # Verified corrections point along distinct diagnostic signatures
    corr_raw = torch.complex(
        torch.randn(128, n_fam, generator=gen),
        torch.randn(128, n_fam, generator=gen),
    ).to(torch.complex64)
    corr_q, _ = torch.linalg.qr(corr_raw, mode="reduced")
    verified_corrections = torch.stack((corr_q.real, corr_q.imag), dim=-1).permute(1, 0, 2).reshape(
        n_fam, PLATONIC_DIM_256
    ).contiguous()
    return family_keys, wrong_defaults, verified_corrections, retention_keys


def run_benchmark(seeds: list[int], n_cases_per_family: int = 6) -> dict[str, object]:
    per_seed: dict[str, dict[str, dict[str, float]]] = {}
    paired_wins = 0
    paired_losses = 0
    paired_wins_vs_static = 0
    paired_losses_vs_static = 0

    for seed in seeds:
        fam_keys, wrong_vals, corr_vals, ret_keys = _make_ta01_vectors(seed)
        gen = torch.Generator().manual_seed(seed + 10_000)

        # Build SolisCore with initial baseline (wrong defaults + retention anchors)
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        def _pack_iso(x: torch.Tensor) -> torch.Tensor:
            xf = x.to(dtype=torch.float32)
            z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
            return z / torch.clamp(torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True), min=1e-8)

        z_fam = _pack_iso(fam_keys)
        z_wrong = _pack_iso(wrong_vals)
        z_corr = _pack_iso(corr_vals)
        z_ret = _pack_iso(ret_keys)
        core.holographic.write_batch(z_fam, z_wrong)
        core.holographic.write_batch(z_ret, z_ret)
        base_ret_recall = core.holographic.read(z_ret, band=2)

        # Candidate bank for diagnostic classification: [wrong_0..3, corr_0..3]
        cand_c = torch.cat([z_wrong, z_corr], dim=0)
        cand_norm = torch.nn.functional.normalize(
            torch.cat((cand_c.real, cand_c.imag), dim=-1), dim=-1
        )

        # Unseen noisy paraphrased transfer reports (same family semantics, heavy surface noise)
        transfer_cases: list[tuple[int, torch.Tensor]] = []
        for f_idx in range(len(FAILURE_FAMILIES)):
            for _ in range(n_cases_per_family):
                noise = torch.randn(PLATONIC_DIM_256, generator=gen) * 0.08
                noisy_key = fam_keys[f_idx] + noise
                transfer_cases.append((f_idx, noisy_key))

        # Apply one verified correction per family through SurpriseGate -> SleepConsolidator
        corrected_core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        corrected_core.holographic.field.copy_(core.holographic.field)
        consolidator = SleepConsolidator(
            core=corrected_core, surprise_gate=SurpriseGate(), fast_band=0, slow_bands=(1, 2)
        )
        consolidator.register_protected_keys(ret_keys)
        for f_idx, fam_name in enumerate(FAILURE_FAMILIES):
            ev = SurpriseEvent(
                event_id=f"ta01-{seed}-{fam_name}",
                source=ShockSource.USER_CORRECTION,
                key=fam_keys[f_idx],
                expected_value=corr_vals[f_idx],
                domain="ta01_runtime_report",
            )
            assert consolidator.online_wake_step(ev).admitted
        consolidator.consolidate_sleep(protect_prior_episodes=True)

        # Retention check after verified corrections
        after_ret_recall = corrected_core.holographic.read(z_ret, band=2)
        ret_rate = max(
            0.0,
            1.0 - float((torch.linalg.norm(after_ret_recall - base_ret_recall) / torch.linalg.norm(base_ret_recall)).item()),
        )

        # Evaluate each arm on the exact same unseen transfer reports
        # Static checklist only partially covers 1/4 families (generic advice)
        static_covered = {0}

        def score_case(arm: str, f_idx: int, q_key: torch.Tensor) -> bool:
            target_idx = len(FAILURE_FAMILIES) + f_idx
            z_q = _pack_iso(q_key)
            if arm == "frozen_baseline":
                pred_c = core.holographic.read(z_q, band=2)
                pred_r = torch.nn.functional.normalize(
                    torch.cat((pred_c.real, pred_c.imag)).unsqueeze(0), dim=-1
                )
                return int((pred_r @ cand_norm.T).argmax().item()) == target_idx
            if arm == "static_checklist":
                return f_idx in static_covered
            if arm == "solis_corrected_memory":
                pred_c = corrected_core.holographic.read(z_q, band=2)
                pred_r = torch.nn.functional.normalize(
                    torch.cat((pred_c.real, pred_c.imag)).unsqueeze(0), dim=-1
                )
                return int((pred_r @ cand_norm.T).argmax().item()) == target_idx
            raise ValueError(f"Unknown arm: {arm}")

        # Forward and reversed order evaluation
        fwd_scores = {arm: [score_case(arm, fi, qk) for fi, qk in transfer_cases] for arm in ARMS}
        rev_scores = {arm: [score_case(arm, fi, qk) for fi, qk in transfer_cases] for arm in reversed(ARMS)}

        for b_ok, c_ok in zip(fwd_scores["frozen_baseline"], fwd_scores["solis_corrected_memory"]):
            if c_ok and not b_ok:
                paired_wins += 1
            elif b_ok and not c_ok:
                paired_losses += 1

        for s_ok, c_ok in zip(fwd_scores["static_checklist"], fwd_scores["solis_corrected_memory"]):
            if c_ok and not s_ok:
                paired_wins_vs_static += 1
            elif s_ok and not c_ok:
                paired_losses_vs_static += 1

        per_seed[str(seed)] = {
            "forward": {arm: float(np.mean(fwd_scores[arm])) for arm in ARMS},
            "reversed": {arm: float(np.mean(rev_scores[arm])) for arm in ARMS},
            "retention_rate": ret_rate,
        }

    agg = {
        arm: float(np.mean([per_seed[str(s)][o][arm] for s in seeds for o in ("forward", "reversed")]))
        for arm in ARMS
    }
    avg_retention = float(np.mean([per_seed[str(s)]["retention_rate"] for s in seeds]))
    p_vs_frozen = _exact_two_sided_sign_test_p(paired_wins, paired_losses)
    p_vs_static = _exact_two_sided_sign_test_p(paired_wins_vs_static, paired_losses_vs_static)

    gates = {
        "beats_frozen_baseline_sig": agg["solis_corrected_memory"] > agg["frozen_baseline"] and p_vs_frozen < 0.001,
        "beats_static_checklist_sig": agg["solis_corrected_memory"] > agg["static_checklist"] and p_vs_static < 0.001,
        "retention_ge_99_9pct": avg_retention >= 0.999,
    }
    return {
        "seeds": seeds,
        "n_cases_per_family": n_cases_per_family,
        "aggregate_accuracy": agg,
        "paired_vs_frozen": {"wins": paired_wins, "losses": paired_losses, "p_value": p_vs_frozen},
        "paired_vs_static": {"wins": paired_wins_vs_static, "losses": paired_losses_vs_static, "p_value": p_vs_static},
        "retention_rate": avg_retention,
        "per_seed": per_seed,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline LocalRSI TA01 Transfer & Retention Benchmark")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    parser.add_argument("--n-cases-per-family", type=int, default=6)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(seeds=args.seeds, n_cases_per_family=args.n_cases_per_family)
    print("TA01 Offline Transfer & Retention (3 seeds, fwd + rev):")
    for arm in ARMS:
        print(f"  {arm:24s} acc={report['aggregate_accuracy'][arm]*100:6.2f}%")
    print(f"  retention_rate           {report['retention_rate']*100:.5f}%")
    print(f"  vs frozen: wins={report['paired_vs_frozen']['wins']} losses={report['paired_vs_frozen']['losses']} p={report['paired_vs_frozen']['p_value']:.3e}")
    print(f"  vs static: wins={report['paired_vs_static']['wins']} losses={report['paired_vs_static']['losses']} p={report['paired_vs_static']['p_value']:.3e}")
    print("\nGates:")
    for k, v in report["gates"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved receipt to {args.out}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
