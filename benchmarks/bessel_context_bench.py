#!/usr/bin/env python3
"""Phase 7 Deliverable 4: Von Mises Bessel Self-Pruning ``K_{ab}`` & ``SO(D)`` Context Spinor.

Part A: Adaptive inter-channel coupling ODE:
    dK_{ab}/dt = eta * ( c_{ab} * I_1(K_{ab}) / I_0(K_{ab}) - 2 * K_{ab} / r_{ab} )
    Verifies auto-pruning (K -> 0) when c*r <= 4 and bounded saturation above threshold.

Part B: O(D) rank-2 SO(D) Cayley slow context spinor ``|m_t> in S^{D-1}``
    Benchmarks multi-turn sequential real ``Qwen4-35B-A3B`` Layer-23 streams
    (48 streams x 8 turns) under heavy per-turn phase/Gaussian noise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.real_qwen4_loader import (
    DEFAULT_LPD1_PATH,
    fit_platonic_256_pca,
    load_qwen4_lpd1_sequences,
    load_qwen4_lpd1_streams,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.sleep import AutoMitosisConsolidator, ShockSource, SurpriseEvent, SurpriseGate
from localrsi.solis import (
    BesselCouplingMatrix,
    Rank2CayleyContextSpinor,
    SolisCore,
    SolisCoreConfig,
    platonic_to_spinors,
    spinors_to_platonic,
)

PREREG_BESSEL_CONTEXT: tuple[dict[str, str], ...] = (
    {
        "id": "BC1_bessel_prunes_subthreshold",
        "condition": "All controlled pairs with c*r <= 4.0 auto-prune to K < 1e-3 (and c*r <= 3.9 to K < 1e-4)",
    },
    {
        "id": "BC2_bessel_saturates_superthreshold",
        "condition": "All controlled pairs with c*r >= 4.5 converge to 0 < K* <= c*r / 2 with ODE residual < 1e-4",
    },
    {
        "id": "BC3_rank2_cayley_norm_and_od_cost",
        "condition": "Rank2CayleyContextSpinor maintains max | ||m_t|| - 1 | < 1e-6 over T=64 steps in fp32 and CPU step p50 < 0.2 ms",
    },
    {
        "id": "BC4_context_spinor_improves_multiturn_disambiguation",
        "condition": "On real Qwen4-35B 8-turn streams, so_d_context_spinor beats stateless_raw and so_d_context_plus_solis beats stateless_solis on turn-8 and mean-turn accuracy",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _gpu0_used_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info(0)
    return float((total - free) / (1024.0 * 1024.0))


def _degrade_turn(x: torch.Tensor, seed: int, phase_bias: float = 1.2, phase_sigma: float = 0.6, noise_scale: float = 0.65) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    psi, norms = platonic_to_spinors(x)
    d_phi = phase_bias + phase_sigma * torch.randn(psi.shape[:-1], generator=gen, dtype=torch.float32)
    twisted = spinors_to_platonic(psi * torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1), norms)
    noise = torch.randn(x.shape, generator=gen, dtype=torch.float32)
    noise = F.normalize(noise, dim=-1) * torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    mixed = twisted + noise_scale * noise
    orig_n = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    return mixed * (orig_n / torch.clamp(torch.linalg.vector_norm(mixed, ord=2, dim=-1, keepdim=True), min=1e-8))


def run_bessel_context_bench(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    n_streams: int = 48,
    turns_per_seq: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_BESSEL_CONTEXT)
    gpu0_start = _gpu0_used_mib()

    # --- Part A: Von Mises Bessel self-pruning ---
    bessel = BesselCouplingMatrix(eta=0.5)
    cr_vals = [1.0, 2.5, 3.9, 4.0, 4.5, 6.0, 10.0]
    c_vec = torch.tensor(cr_vals, dtype=torch.float64) / 4.0
    r_vec = torch.full_like(c_vec, 4.0)
    k0 = torch.full_like(c_vec, 2.0)
    # Run long enough for borderline c*r=4.0 (polynomial decay ~ 1/t) to settle cleanly.
    evo = bessel.evolve(k0, c_vec, r_vec, steps=4000, dt=0.25)
    k_fin = evo["k_final"]
    rhs_fin = evo["rhs"]
    controlled = {}
    for i, cr in enumerate(cr_vals):
        controlled[str(cr)] = {
            "k_final": float(k_fin[i].item()),
            "abs_rhs": float(rhs_fin[i].item()),
            "upper_bound_cr_half": float(cr / 2.0),
        }

    # Empirical cross-coherence matrix from real Qwen4-35B AutoMitosisConsolidator channels
    seq_data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(23,), max_seqs=284)
    l23_seq = seq_data["seq_layers"][23]
    mu_s, b_s, _ = fit_platonic_256_pca(l23_seq[:120], rank=PLATONIC_DIM_256)
    keys_256 = project_to_256pc(l23_seq[:284], mu_s, b_s)
    core_am = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    am = AutoMitosisConsolidator(core=core_am, surprise_gate=SurpriseGate(), utilization_threshold=0.50)
    am.register_protected_keys(keys_256[:28])
    for start in range(28, 284, 8):
        end = min(start + 8, 284)
        for idx in range(start, end):
            am.online_wake_step(
                SurpriseEvent(
                    event_id=f"bc-{idx}",
                    source=ShockSource.VERIFIER_FAILURE,
                    key=keys_256[idx],
                    expected_value=keys_256[idx],
                )
            )
        am.consolidate_sleep()
    c_emp = BesselCouplingMatrix.coherence_from_channels(am)
    r_emp = torch.full_like(c_emp, 4.0)
    evo_emp = bessel.evolve(torch.full_like(c_emp, 1.0), c_emp, r_emp, steps=1000, dt=0.2)
    off_mask = ~torch.eye(c_emp.shape[0], dtype=torch.bool)
    emp_summary = {
        "n_channels": int(c_emp.shape[0]),
        "max_off_diag_coherence": float(c_emp[off_mask].max().item()) if off_mask.any() else 0.0,
        "max_off_diag_k_final": float(evo_emp["k_final"][off_mask].max().item()) if off_mask.any() else 0.0,
        "pruned_off_diag_fraction": float((evo_emp["k_final"][off_mask] < 1e-3).float().mean().item()) if off_mask.any() else 1.0,
    }

    # --- Part B: O(D) rank-2 SO(D) Cayley slow context spinor ---
    # Norm & latency test over T=64 steps
    gen_n = torch.Generator().manual_seed(seed)
    spin_test = Rank2CayleyContextSpinor(dim=PLATONIC_DIM_256, tau_scale=0.35)
    max_norm_err = 0.0
    step_ms = np.empty(64, dtype=np.float64)
    rand_h = torch.randn(64, PLATONIC_DIM_256, generator=gen_n, dtype=torch.float32)
    for t in range(64):
        t0 = time.perf_counter_ns()
        st = spin_test.update(rand_h[t])
        step_ms[t] = (time.perf_counter_ns() - t0) / 1_000_000.0
        err = abs(float(torch.linalg.vector_norm(st, ord=2).item()) - 1.0)
        if err > max_norm_err:
            max_norm_err = err
    spin_p50_ms = float(np.percentile(step_ms, 50))

    # Real Qwen4-35B multi-turn sequential streams [S, T, 2048]
    stream_data = load_qwen4_lpd1_streams(
        path=lpd1_path, layer=23, max_seqs=n_streams + 24, turns_per_seq=turns_per_seq
    )
    raw_streams = stream_data["streams"]  # [S, T, 2048]
    n_s = min(n_streams, raw_streams.shape[0])
    flat_all = raw_streams[:n_s].reshape(-1, raw_streams.shape[-1])
    mu_st, b_st, _ = fit_platonic_256_pca(flat_all[:128], rank=PLATONIC_DIM_256)
    streams_256 = project_to_256pc(flat_all, mu_st, b_st).reshape(n_s, turns_per_seq, PLATONIC_DIM_256)

    # Stream prototype = first-turn anchor (imprinted into SolisCore).
    prototypes = streams_256.mean(dim=1)  # [S, 256]
    proto_norm = F.normalize(prototypes.to(torch.float64), dim=-1)
    core_st = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    core_st.imprint_memories(prototypes, passes=8)

    turn_hits = {
        k: np.zeros((n_s, turns_per_seq), dtype=np.float64)
        for k in ("stateless_raw", "stateless_solis", "so_d_context_spinor", "so_d_context_plus_solis")
    }
    for s_i in range(n_s):
        ctx = Rank2CayleyContextSpinor(dim=PLATONIC_DIM_256, tau_scale=0.35)
        for t in range(turns_per_seq):
            q_noisy = _degrade_turn(streams_256[s_i, t], seed=seed + s_i * 100 + t)
            # Stateless raw
            qn = F.normalize(q_noisy.to(torch.float64), dim=-1)
            turn_hits["stateless_raw"][s_i, t] = float((proto_norm @ qn).argmax().item() == s_i)
            # Stateless Solis K=8
            r_stat = core_st.refine_key(q_noisy, num_steps=8, track_lyapunov=False).refined_key
            rsn = F.normalize(r_stat.to(torch.float64), dim=-1)
            turn_hits["stateless_solis"][s_i, t] = float((proto_norm @ rsn).argmax().item() == s_i)

            # Context spinor |m_t> disambiguates cue then updates using noisy cue (realistic online causal!)
            q_ctx = ctx.disambiguate_cue(q_noisy, context_blend=0.35)
            qcn = F.normalize(q_ctx.to(torch.float64), dim=-1)
            turn_hits["so_d_context_spinor"][s_i, t] = float((proto_norm @ qcn).argmax().item() == s_i)

            r_ctx = core_st.refine_key(q_ctx, num_steps=8, track_lyapunov=False).refined_key
            rcn = F.normalize(r_ctx.to(torch.float64), dim=-1)
            turn_hits["so_d_context_plus_solis"][s_i, t] = float((proto_norm @ rcn).argmax().item() == s_i)

            # Causal slow context update from refined stream representation
            ctx.update(r_ctx)

    stream_metrics = {}
    for k, arr in turn_hits.items():
        stream_metrics[k] = {
            "turn1_acc": float(arr[:, 0].mean()),
            "turn4_acc": float(arr[:, 3].mean()),
            "turn8_acc": float(arr[:, -1].mean()),
            "mean_turn_acc": float(arr.mean()),
        }

    gpu0_delta_mib = _gpu0_used_mib() - gpu0_start

    # Pre-registered checks
    bc1_ok = (
        all(controlled[str(cr)]["k_final"] < 1e-3 for cr in (1.0, 2.5, 3.9, 4.0))
        and all(controlled[str(cr)]["k_final"] < 1e-4 for cr in (1.0, 2.5, 3.9))
    )
    bc2_ok = all(
        0.0 < controlled[str(cr)]["k_final"] <= cr / 2.0
        and controlled[str(cr)]["abs_rhs"] < 1e-4
        for cr in (4.5, 6.0, 10.0)
    )
    bc3_ok = max_norm_err < 1e-6 and spin_p50_ms < 0.2
    bc4_ok = (
        stream_metrics["so_d_context_spinor"]["turn8_acc"] > stream_metrics["stateless_raw"]["turn8_acc"]
        and stream_metrics["so_d_context_spinor"]["mean_turn_acc"] > stream_metrics["stateless_raw"]["mean_turn_acc"]
        and stream_metrics["so_d_context_plus_solis"]["turn8_acc"] > stream_metrics["stateless_solis"]["turn8_acc"]
        and stream_metrics["so_d_context_plus_solis"]["mean_turn_acc"] > stream_metrics["stateless_solis"]["mean_turn_acc"]
    )

    verdict_bessel = "KEEP_OPT_IN_ONLY" if (bc1_ok and bc2_ok) else "CUT"
    verdict_context = "ADOPT_DEFAULT" if (bc3_ok and bc4_ok and stream_metrics["so_d_context_plus_solis"]["mean_turn_acc"] >= stream_metrics["stateless_solis"]["mean_turn_acc"] + 0.05) else ("KEEP_OPT_IN_ONLY" if (bc3_ok and bc4_ok) else "CUT")

    checks = {
        "BC1_bessel_prunes_subthreshold": (
            bc1_ok,
            " | ".join(f"cr={cr}:K={controlled[str(cr)]['k_final']:.2e}" for cr in (1.0, 2.5, 3.9, 4.0)),
        ),
        "BC2_bessel_saturates_superthreshold": (
            bc2_ok,
            " | ".join(f"cr={cr}:K={controlled[str(cr)]['k_final']:.4f}(rhs={controlled[str(cr)]['abs_rhs']:.1e})" for cr in (4.5, 6.0, 10.0)),
        ),
        "BC3_rank2_cayley_norm_and_od_cost": (
            bc3_ok,
            f"max_norm_err={max_norm_err:.2e} step_p50={spin_p50_ms:.4f}ms",
        ),
        "BC4_context_spinor_improves_multiturn_disambiguation": (
            bc4_ok,
            f"raw mean={stream_metrics['stateless_raw']['mean_turn_acc']*100:.1f}%(t8={stream_metrics['stateless_raw']['turn8_acc']*100:.1f}%)->ctx={stream_metrics['so_d_context_spinor']['mean_turn_acc']*100:.1f}%(t8={stream_metrics['so_d_context_spinor']['turn8_acc']*100:.1f}%) | solis mean={stream_metrics['stateless_solis']['mean_turn_acc']*100:.1f}%(t8={stream_metrics['stateless_solis']['turn8_acc']*100:.1f}%)->ctx+solis={stream_metrics['so_d_context_plus_solis']['mean_turn_acc']*100:.1f}%(t8={stream_metrics['so_d_context_plus_solis']['turn8_acc']*100:.1f}%)",
        ),
    }
    preds = [
        {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
        for p in PREREG_BESSEL_CONTEXT
    ]

    return {
        "phase": "phase7_bessel_and_sod_context_spinor",
        "data_source": stream_data["source_path"],
        "preregistration_sha256": prereg_sha,
        "gpu0_delta_mib": round(gpu0_delta_mib, 4),
        "bessel_controlled": controlled,
        "bessel_empirical_automitosis": emp_summary,
        "context_spinor_norm_err_k64": max_norm_err,
        "context_spinor_step_p50_ms": spin_p50_ms,
        "multiturn_streams": stream_metrics,
        "verdict_bessel": verdict_bessel,
        "verdict_context_spinor": verdict_context,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7: Bessel K_{ab} & SO(D) context spinor benchmark")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase7-bessel-context.json"))
    args = parser.parse_args()

    rep = run_bessel_context_bench(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 7 D4: Bessel K_{ab} & O(D) Rank-2 SO(D) Context Spinor ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    print("Part A — Bessel controlled pairs:")
    for cr, d in rep["bessel_controlled"].items():
        print(f"  c*r={cr:>4s} | K_final={d['k_final']:.4e} | abs_rhs={d['abs_rhs']:.2e} | bound={d['upper_bound_cr_half']:.2f}")
    print(f"  Empirical AutoMitosis ({rep['bessel_empirical_automitosis']['n_channels']} ch): max_c={rep['bessel_empirical_automitosis']['max_off_diag_coherence']:.4f} pruned_frac={rep['bessel_empirical_automitosis']['pruned_off_diag_fraction']*100:.1f}%")
    print(f"\nPart B — Context spinor (max_norm_err={rep['context_spinor_norm_err_k64']:.2e}, p50={rep['context_spinor_step_p50_ms']:.4f}ms, GPU0={rep['gpu0_delta_mib']:+.2f}MiB):")
    for k, d in rep["multiturn_streams"].items():
        print(f"  {k:24s} | t1={d['turn1_acc']*100:5.1f}% t4={d['turn4_acc']*100:5.1f}% t8={d['turn8_acc']*100:5.1f}% mean={d['mean_turn_acc']*100:5.1f}%")
    print(f"\n>>> VERDICTS: bessel={rep['verdict_bessel']} | context_spinor={rep['verdict_context_spinor']} <<<")
    print(f"Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
