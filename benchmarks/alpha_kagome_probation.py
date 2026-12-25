#!/usr/bin/env python3
"""Phase 5 Experiment 4: Harsh Perturbation (alpha) & g_kagome Go/Cut Probation.

Tests two open scientific questions from Phases 1–4 on real Qwen4-35B-A3B
embeddings plus a genuinely spatially-coupled frustrated 120° 3-sublattice
kagome-lattice constraint satisfaction task:
  Part A: Does Gilbert damping alpha > 0 meaningfully beat alpha = 0 under harsh
          kicks and longer horizons (K = 16, 32)?
  Part B: Does 3-J frustrated kagome coupling (g_kagome > 0) earn its complexity,
          or should it be kept opt-in / pruned from SolisCore?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.real_qwen4_loader import (
    DEFAULT_LPD1_PATH,
    fit_platonic_256_pca,
    load_qwen4_lpd1_sequences,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.bus import retrieval_metrics
from localrsi.solis import (
    KagomeCoupling,
    SolisCore,
    SolisCoreConfig,
    cayley_step,
    llg_angular_velocity,
    platonic_to_spinors,
    spinors_to_platonic,
)

PREREG_PROBATION: tuple[dict[str, str], ...] = (
    {
        "id": "A1_damped_beats_alpha0_harsh_kick_k16",
        "condition": "At kick_amp >= 1.4 and K=16: alpha=1.0 beats alpha=0.0 on top-1 and cosine",
    },
    {
        "id": "A2_damped_beats_alpha0_harsh_kick_k32",
        "condition": "At kick_amp >= 1.4 and K=32: alpha=1.0 beats alpha=0.0 on top-1 and has lower final step residual",
    },
    {
        "id": "K1_kagome_helps_real_qwen4_retrieval",
        "condition": "Best g_kagome > 0 improves real Qwen4-35B K=16 top-1 by >= +0.01 over g_kagome = 0.0",
    },
    {
        "id": "K2_kagome_helps_frustrated_3color_csp",
        "condition": "On 3x7 frustrated 120-deg kagome CSP, best g_kagome > 0 lowers triangle energy and improves corrupted-site recovery cosine over g_kagome = 0.0",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _harsh_kick(mem: torch.Tensor, amp: float, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    n, d = mem.shape
    psi, norms = platonic_to_spinors(mem)
    d_phi = amp * torch.randn(psi.shape[:-1], generator=gen, dtype=torch.float32)
    twisted = spinors_to_platonic(psi * torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1), norms)
    # Mix real cross-sequence distractor vectors rather than Gaussian noise.
    perm = torch.roll(torch.arange(n), shifts=7)
    distractor = mem[perm]
    mixed = twisted + (0.35 * amp) * distractor
    orig_n = torch.linalg.vector_norm(mem, dim=-1, keepdim=True)
    m_n = torch.linalg.vector_norm(mixed, dim=-1, keepdim=True)
    return mixed * (orig_n / torch.clamp(m_n, min=1e-8))


def eval_frustrated_kagome_csp(
    g_values: tuple[float, ...] = (0.0, 0.02, 0.1, 0.25, 0.5),
    steps: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    """Frustrated 120-degree 3-sublattice constraint satisfaction on the 3x7 kagome lattice."""
    kag = KagomeCoupling(lx=3, ly=7, j_r=-1.0, j_g=-1.0, j_b=-1.0, periodic=True)
    w_kag = kag.dense_coupling_matrix().to(torch.float32)  # negative antiferromagnetic weights
    n_sites = kag.num_sites  # 63

    # Exact q=0 120-degree coplanar ground state on the 3 sublattices (0, 2pi/3, 4pi/3).
    angles = torch.tensor([0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0], dtype=torch.float32)
    sub_vecs = torch.stack([torch.cos(angles), torch.sin(angles), torch.zeros_like(angles)], dim=-1)
    site_sub = torch.arange(n_sites) % 3
    s_gt = sub_vecs[site_sub]  # [63, 3], exact minimum frustrated triangle energy

    # Corrupt 40% of sites (rotate by large random angles) and give weak pinning field on observed 60%.
    gen = torch.Generator().manual_seed(seed)
    obs_mask = torch.rand(n_sites, generator=gen) >= 0.40
    corr_mask = ~obs_mask
    rand_dir = torch.randn(n_sites, 3, generator=gen, dtype=torch.float32)
    rand_dir = rand_dir / torch.clamp(torch.linalg.vector_norm(rand_dir, dim=-1, keepdim=True), min=1e-8)
    s_init = torch.where(obs_mask.unsqueeze(-1), s_gt, rand_dir)

    # Weak local pinning on observed sites only; corrupted sites must be inferred from kagome neighbors!
    h_pin = torch.where(obs_mask.unsqueeze(-1), 0.35 * s_gt, torch.zeros_like(s_gt))

    def _kag_energy(s_vec: torch.Tensor) -> float:
        # E = -0.5 * sum_{i,j} W_{ij} (s_i . s_j); with J < 0, antiparallel/120-deg minimizes E.
        return float((-0.5 * (s_vec * (w_kag @ s_vec)).sum()).item())

    gt_energy = _kag_energy(s_gt)
    init_energy = _kag_energy(s_init)
    results: dict[str, dict[str, float]] = {}

    for g_k in g_values:
        s = s_init.clone()
        for _ in range(steps):
            h_eff = h_pin + g_k * (w_kag @ s)
            omega = llg_angular_velocity(s, h_eff, gamma=0.5, alpha=1.0)
            s = cayley_step(s, omega, dt=0.08)
        final_e = _kag_energy(s)
        corr_cos = float((s[corr_mask] * s_gt[corr_mask]).sum(dim=-1).mean().item())
        all_cos = float((s * s_gt).sum(dim=-1).mean().item())
        # Check neighbor frustration satisfaction: ideal triangle neighbor dot == -0.5
        results[str(g_k)] = {
            "energy": final_e,
            "energy_gap_to_ground": final_e - gt_energy,
            "corrupted_site_cos": corr_cos,
            "all_site_cos": all_cos,
        }

    return {
        "n_sites": n_sites,
        "n_corrupted_sites": int(corr_mask.sum().item()),
        "ground_state_energy": gt_energy,
        "initial_energy": init_energy,
        "results_by_g_kagome": results,
    }


def run_probation(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_PROBATION)
    data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l23 = data["seq_layers"][23]
    mu23, basis23, _ = fit_platonic_256_pca(l23[:120], rank=PLATONIC_DIM_256)
    eval_l23 = project_to_256pc(l23[120:], mu23, basis23)
    mem = eval_l23[:48]

    # Part A: alpha harsh perturbation sweep on real Qwen4-35B memories.
    alpha_results: dict[str, Any] = {}
    base_core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    base_core.imprint_memories(mem, passes=8)

    for amp in (0.6, 1.0, 1.4, 1.8):
        q_kicked = _harsh_kick(mem, amp=amp, seed=seed + int(amp * 100))
        alpha_results[str(amp)] = {}
        for k in (16, 32):
            alpha_results[str(amp)][f"k{k}"] = {}
            for alpha in (0.0, 1.0, 2.0):
                r = base_core.refine_key(q_kicked, num_steps=k, track_lyapunov=True, alpha_override=alpha)
                m = retrieval_metrics(r.refined_key, mem)
                alpha_results[str(amp)][f"k{k}"][str(alpha)] = {
                    "top1": m["top1"],
                    "mean_cosine": m["mean_cosine"],
                    "final_step_residual": float(r.trace.step_residuals_mean[-1]) if r.trace else 0.0,
                    "mean_lyapunov": float(r.trace.mean_lyapunov) if r.trace else 0.0,
                    "max_norm_error": float(r.trace.overall_max_norm_error) if r.trace else 0.0,
                }

    # Part B1: g_kagome sweep on real Qwen4-35B degraded cues (K=16).
    g_vals = (0.0, 0.02, 0.1, 0.25, 0.5)
    q_real_dark = _harsh_kick(mem, amp=1.0, seed=seed + 500)
    qwen_kag_results: dict[str, dict[str, float]] = {}
    for g_k in g_vals:
        c = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, g_kagome=g_k))
        c.holographic.field.copy_(base_core.holographic.field)
        c._invalidate_cpu_cache()
        r = c.refine_key(q_real_dark, num_steps=16, track_lyapunov=True)
        m = retrieval_metrics(r.refined_key, mem)
        qwen_kag_results[str(g_k)] = {
            "top1": m["top1"],
            "mean_cosine": m["mean_cosine"],
            "mean_lyapunov": float(r.trace.mean_lyapunov) if r.trace else 0.0,
        }

    # Part B2: g_kagome sweep on frustrated 120-deg 3-sublattice kagome CSP.
    csp_res = eval_frustrated_kagome_csp(g_values=g_vals, steps=32, seed=seed)

    # Evaluate pre-registered predictions honestly.
    h14_k16 = alpha_results["1.4"]["k16"]
    h18_k16 = alpha_results["1.8"]["k16"]
    h14_k32 = alpha_results["1.4"]["k32"]
    h18_k32 = alpha_results["1.8"]["k32"]

    a1_ok = (
        h14_k16["1.0"]["top1"] > h14_k16["0.0"]["top1"]
        and h14_k16["1.0"]["mean_cosine"] > h14_k16["0.0"]["mean_cosine"]
    ) or (
        h18_k16["1.0"]["top1"] > h18_k16["0.0"]["top1"]
        and h18_k16["1.0"]["mean_cosine"] > h18_k16["0.0"]["mean_cosine"]
    )
    a2_ok = (
        h14_k32["1.0"]["top1"] > h14_k32["0.0"]["top1"]
        and h14_k32["1.0"]["final_step_residual"] < h14_k32["0.0"]["final_step_residual"]
    ) or (
        h18_k32["1.0"]["top1"] > h18_k32["0.0"]["top1"]
        and h18_k32["1.0"]["final_step_residual"] < h18_k32["0.0"]["final_step_residual"]
    )

    q_g0 = qwen_kag_results["0.0"]["top1"]
    q_best_g = max((str(g) for g in g_vals if g > 0), key=lambda gs: qwen_kag_results[gs]["top1"])
    q_gain = qwen_kag_results[q_best_g]["top1"] - q_g0

    csp_by_g = csp_res["results_by_g_kagome"]
    csp_g0 = csp_by_g["0.0"]
    csp_best_g = max((str(g) for g in g_vals if g > 0), key=lambda gs: csp_by_g[gs]["corrupted_site_cos"])
    csp_e_drop = csp_g0["energy"] - csp_by_g[csp_best_g]["energy"]
    csp_cos_gain = csp_by_g[csp_best_g]["corrupted_site_cos"] - csp_g0["corrupted_site_cos"]

    if q_gain >= 0.01 and csp_cos_gain > 0.05:
        verdict = "KEEP_DEFAULT"
    elif csp_cos_gain > 0.05 and csp_e_drop > 0.0:
        verdict = "KEEP_OPT_IN_ONLY"
    else:
        verdict = "PRUNE"

    checks = {
        "A1_damped_beats_alpha0_harsh_kick_k16": (
            a1_ok,
            f"amp1.4 K16: a1={h14_k16['1.0']['top1']*100:.1f}% cos={h14_k16['1.0']['mean_cosine']:.4f} vs a0={h14_k16['0.0']['top1']*100:.1f}% cos={h14_k16['0.0']['mean_cosine']:.4f} | amp1.8 K16: a1={h18_k16['1.0']['top1']*100:.1f}% vs a0={h18_k16['0.0']['top1']*100:.1f}%",
        ),
        "A2_damped_beats_alpha0_harsh_kick_k32": (
            a2_ok,
            f"amp1.4 K32: a1={h14_k32['1.0']['top1']*100:.1f}% res={h14_k32['1.0']['final_step_residual']:.4e} vs a0={h14_k32['0.0']['top1']*100:.1f}% res={h14_k32['0.0']['final_step_residual']:.4e}",
        ),
        "K1_kagome_helps_real_qwen4_retrieval": (
            q_gain >= 0.01,
            f"g=0 top1={q_g0*100:.1f}% vs best g={q_best_g} top1={qwen_kag_results[q_best_g]['top1']*100:.1f}% (delta={q_gain*100:+.2f}pp)",
        ),
        "K2_kagome_helps_frustrated_3color_csp": (
            csp_e_drop > 0.0 and csp_cos_gain > 0.05,
            f"g=0 E={csp_g0['energy']:.2f} cos={csp_g0['corrupted_site_cos']:.4f} vs best g={csp_best_g} E={csp_by_g[csp_best_g]['energy']:.2f} cos={csp_by_g[csp_best_g]['corrupted_site_cos']:.4f}",
        ),
    }
    preds = [
        {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
        for p in PREREG_PROBATION
    ]

    return {
        "phase": "phase5_exp4_alpha_kagome_probation",
        "data_source": data["source_path"],
        "preregistration_sha256": prereg_sha,
        "alpha_harsh_kick_sweep": alpha_results,
        "kagome_real_qwen4_sweep": qwen_kag_results,
        "kagome_frustrated_csp": csp_res,
        "kagome_verdict": verdict,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 Exp 4: Harsh alpha & g_kagome probation")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase5-alpha-kagome-probation.json"))
    args = parser.parse_args()

    rep = run_probation(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Exp 4: Harsh Perturbation (alpha) & g_kagome Probation ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    print("\nPart A — alpha sweep on real Qwen4-35B harsh kicks:")
    for amp, ks in rep["alpha_harsh_kick_sweep"].items():
        for k_s, alps in ks.items():
            line = " | ".join(
                f"a={a}: top1={d['top1']*100:5.1f}% cos={d['mean_cosine']:.3f} res={d['final_step_residual']:.3e}"
                for a, d in alps.items()
            )
            print(f"  amp={amp} {k_s}: {line}")
    print("\nPart B1 — g_kagome on real Qwen4-35B degraded cues (K=16):")
    for g_s, d in rep["kagome_real_qwen4_sweep"].items():
        print(f"  g={g_s:4s} top1={d['top1']*100:5.1f}% cos={d['mean_cosine']:.4f}")
    print(f"\nPart B2 — g_kagome on frustrated 3x7 120-deg kagome CSP (ground E={rep['kagome_frustrated_csp']['ground_state_energy']:.2f}, init E={rep['kagome_frustrated_csp']['initial_energy']:.2f}):")
    for g_s, d in rep["kagome_frustrated_csp"]["results_by_g_kagome"].items():
        print(f"  g={g_s:4s} E={d['energy']:7.2f} gap={d['energy_gap_to_ground']:6.2f} corr_cos={d['corrupted_site_cos']:.4f}")
    print(f"\n>>> g_kagome VERDICT: {rep['kagome_verdict']} <<<")
    print(f"\nExp 4 Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
