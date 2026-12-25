#!/usr/bin/env python3
"""Phase 6 Experiment 1: Hardened Noisy-Cue Multi-Channel Routing Benchmark.

Stress-tests ``AutoMitosisConsolidator`` routed daughter channels at
N = 64, 128, 256 real correlated ``Qwen4-35B-A3B`` Layer-23 episodes under
Hopf phase-degraded dark cues plus additive noise.

Compares:
  1. ``argmax_raw``: single-channel ``Re(k^H q)`` argmax without refinement.
  2. ``argmax_refined``: single-channel argmax + ``SolisCore`` ``polyphase_n3`` (K=16).
  3. ``top2_polyphase``: top-2 candidate channel fan-out scored by ``polyphase_n3``
     cross-phase variance + ``0.10 * lambda_L`` contraction (K=16).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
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
    pairwise_cosine_stats,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.sleep import (
    AutoMitosisConsolidator,
    ShockSource,
    SurpriseEvent,
    SurpriseGate,
)
from localrsi.solis import (
    SolisCore,
    SolisCoreConfig,
    platonic_to_spinors,
    spinors_to_platonic,
)

PREREG_NOISY_ROUTING: tuple[dict[str, str], ...] = (
    {
        "id": "NR1_top2_polyphase_improves_routing_accuracy",
        "condition": "At N=128 and N=256, top2_polyphase achieves strictly higher channel_routing_accuracy than single-channel argmax",
    },
    {
        "id": "NR2_top2_polyphase_improves_e2e_top1",
        "condition": "At N=128 and N=256, top2_polyphase achieves strictly higher end-to-end top1_retrieval than both argmax_raw and argmax_refined",
    },
    {
        "id": "NR3_anchor_retention_and_step0_preserved",
        "condition": "Across N=64, 128, 256, anchor_retention >= 0.999, step0_max_diff == 0.0, and memory_mib < 50.0",
    },
    {
        "id": "NR4_cpu_latency_and_zero_gpu0_vram",
        "condition": "Across N=64, 128, 256, |gpu0_delta_mib| < 1.0 and top2_polyphase CPU p50 < 10.0 ms",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _gpu0_used_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info(0)
    return float((total - free) / (1024.0 * 1024.0))


def _make_noisy_dark_cues(
    keys: torch.Tensor,
    seed: int,
    phase_bias: float = 1.0,
    phase_sigma: float = 0.55,
    noise_scale: float = 0.35,
) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed + 909)
    psi, norms = platonic_to_spinors(keys)
    d_phi = phase_bias + phase_sigma * torch.randn(psi.shape[:-1], generator=gen, dtype=torch.float32)
    twisted = spinors_to_platonic(psi * torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1), norms)
    noise = torch.randn(keys.shape, generator=gen, dtype=torch.float32)
    noise = F.normalize(noise, dim=-1) * torch.linalg.vector_norm(keys, ord=2, dim=-1, keepdim=True)
    mixed = twisted + noise_scale * noise
    orig_n = torch.linalg.vector_norm(keys, ord=2, dim=-1, keepdim=True)
    mixed_n = torch.linalg.vector_norm(mixed, ord=2, dim=-1, keepdim=True)
    return mixed * (orig_n / torch.clamp(mixed_n, min=1e-8))


def _probe_tap_mode(shm_name: str = "strata_platonic_tap") -> str:
    return "live" if (Path("/dev/shm") / shm_name).exists() else "replayed_real"


def run_noisy_routing_bench(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    loads: tuple[int, ...] = (64, 128, 256),
    n_anchors: int = 28,
    batch_size: int = 8,
    num_steps: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_NOISY_ROUTING)
    tap_mode = _probe_tap_mode()
    gpu0_start = _gpu0_used_mib()

    data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l23 = data["seq_layers"][23]
    mu23, basis23, exp_var = fit_platonic_256_pca(l23, rank=PLATONIC_DIM_256)
    keys_all = project_to_256pc(l23, mu23, basis23)

    perm = torch.randperm(keys_all.shape[0], generator=torch.Generator().manual_seed(seed))
    anchors_k = keys_all[perm[:n_anchors]]
    ep_pool_k = keys_all[perm[n_anchors:]]
    cos_stats = pairwise_cosine_stats(ep_pool_k)

    results_by_n: dict[str, Any] = {}
    modes = ("argmax_raw", "argmax_refined", "top2_polyphase")

    for n_ep in loads:
        ek = ep_pool_k[:n_ep]
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        am = AutoMitosisConsolidator(
            core=core,
            surprise_gate=SurpriseGate(),
            fast_band=0,
            slow_band=2,
            utilization_threshold=0.50,
            mu=1e-4,
            lam=50.0,
            pack_mode="spinor",
        )
        z_anc = am._pack_unit(anchors_k)
        core.holographic.write_batch(z_anc, z_anc)
        anc_base = core.holographic.read(z_anc, band=2)
        am.register_protected_keys(anchors_k)

        true_ch_idx = torch.empty(n_ep, dtype=torch.long)
        for start in range(0, n_ep, batch_size):
            end = min(start + batch_size, n_ep)
            for idx in range(start, end):
                am.online_wake_step(
                    SurpriseEvent(
                        event_id=f"nr-{n_ep}-{idx}",
                        source=ShockSource.VERIFIER_FAILURE,
                        key=ek[idx],
                        expected_value=ek[idx],
                        domain="noisy_routing",
                    )
                )
            st = am.consolidate_sleep()
            ch_num = int(str(st["channel_id"]).split("_")[1])
            true_ch_idx[start:end] = ch_num

        anc_after = am.read(anchors_k)
        anc_ret = max(
            0.0,
            1.0
            - float(
                (torch.linalg.norm(anc_after - anc_base) / (torch.linalg.norm(anc_base) + 1e-12)).item()
            ),
        )

        queries = _make_noisy_dark_cues(ek, seed=seed + n_ep)
        ek_norm = F.normalize(ek.to(torch.float64), dim=-1)
        targets = torch.arange(n_ep)

        mode_results: dict[str, dict[str, float]] = {}
        for mode in modes:
            out = am.route_and_refine(
                queries,
                routing_mode=mode,
                top_k=2,
                num_steps=num_steps,
                n_phases=3,
                lyapunov_weight=0.10,
                track_lyapunov=True,
            )
            sel = out["selected_channel_indices"].cpu()
            cands = out["candidate_indices"].cpu()
            route_acc = float((sel == true_ch_idx).float().mean().item())
            oracle_t2 = float((cands == true_ch_idx.unsqueeze(1)).any(dim=1).float().mean().item())
            rk = out["refined_keys"].cpu()
            rn = F.normalize(rk.to(torch.float64), dim=-1)
            sim = rn @ ek_norm.T
            top1 = float((sim.argmax(dim=1) == targets).float().mean().item())
            mean_cos = float(sim.diag().mean().item())
            lats = np.asarray(out["per_query_latency_ms"], dtype=np.float64)
            mode_results[mode] = {
                "channel_routing_accuracy": route_acc,
                "top2_oracle_recall": oracle_t2,
                "top1_retrieval": top1,
                "mean_cosine": mean_cos,
                "mean_phase_variance": float(out["phase_variances"].mean().item()),
                "mean_lyapunov": float(out["lyapunovs"].mean().item()),
                "cpu_p50_ms": float(np.percentile(lats, 50)),
                "cpu_p99_ms": float(np.percentile(lats, 99)),
            }

        results_by_n[str(n_ep)] = {
            "channel_count": int(am.channel_count),
            "memory_mib": round(am.memory_mib(), 4),
            "anchor_retention": anc_ret,
            "step0_max_diff": float(am.max_step0_diff),
            "modes": mode_results,
        }

    gpu0_delta_mib = _gpu0_used_mib() - gpu0_start

    if all(str(k) in results_by_n for k in (64, 128, 256)):
        load_keys = ("64", "128", "256")
        r128 = results_by_n["128"]["modes"]
        r256 = results_by_n["256"]["modes"]
        nr1_ok = (
            r128["top2_polyphase"]["channel_routing_accuracy"] > r128["argmax_refined"]["channel_routing_accuracy"]
            and r256["top2_polyphase"]["channel_routing_accuracy"] > r256["argmax_refined"]["channel_routing_accuracy"]
        )
        nr2_ok = (
            r128["top2_polyphase"]["top1_retrieval"] > r128["argmax_raw"]["top1_retrieval"]
            and r128["top2_polyphase"]["top1_retrieval"] > r128["argmax_refined"]["top1_retrieval"]
            and r256["top2_polyphase"]["top1_retrieval"] > r256["argmax_raw"]["top1_retrieval"]
            and r256["top2_polyphase"]["top1_retrieval"] > r256["argmax_refined"]["top1_retrieval"]
        )
        nr3_ok = all(
            results_by_n[k]["anchor_retention"] >= 0.999
            and results_by_n[k]["step0_max_diff"] == 0.0
            and results_by_n[k]["memory_mib"] < 50.0
            for k in load_keys
        )
        nr4_ok = abs(gpu0_delta_mib) < 1.0 and all(
            results_by_n[k]["modes"]["top2_polyphase"]["cpu_p50_ms"] < 10.0 for k in load_keys
        )
        checks = {
            "NR1_top2_polyphase_improves_routing_accuracy": (
                nr1_ok,
                f"N128: top2={r128['top2_polyphase']['channel_routing_accuracy']*100:.1f}% vs argmax={r128['argmax_refined']['channel_routing_accuracy']*100:.1f}% | N256: top2={r256['top2_polyphase']['channel_routing_accuracy']*100:.1f}% vs argmax={r256['argmax_refined']['channel_routing_accuracy']*100:.1f}%",
            ),
            "NR2_top2_polyphase_improves_e2e_top1": (
                nr2_ok,
                f"N128: top2={r128['top2_polyphase']['top1_retrieval']*100:.1f}% vs raw={r128['argmax_raw']['top1_retrieval']*100:.1f}%, ref={r128['argmax_refined']['top1_retrieval']*100:.1f}% | N256: top2={r256['top2_polyphase']['top1_retrieval']*100:.1f}% vs raw={r256['argmax_raw']['top1_retrieval']*100:.1f}%, ref={r256['argmax_refined']['top1_retrieval']*100:.1f}%",
            ),
            "NR3_anchor_retention_and_step0_preserved": (
                nr3_ok,
                " | ".join(
                    f"N={k}:ret={results_by_n[k]['anchor_retention']*100:.4f}%_step0={results_by_n[k]['step0_max_diff']:.1e}_mem={results_by_n[k]['memory_mib']:.3f}MiB"
                    for k in load_keys
                ),
            ),
            "NR4_cpu_latency_and_zero_gpu0_vram": (
                nr4_ok,
                f"gpu0_delta={gpu0_delta_mib:+.2f}MiB | "
                + " ".join(
                    f"N={k}:p50={results_by_n[k]['modes']['top2_polyphase']['cpu_p50_ms']:.2f}ms"
                    for k in load_keys
                ),
            ),
        }
        preds = [
            {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
            for p in PREREG_NOISY_ROUTING
        ]
    else:
        preds = []

    return {
        "phase": "phase6_noisy_multichannel_routing",
        "tap_mode": tap_mode,
        "data_source": data["source_path"],
        "preregistration_sha256": prereg_sha,
        "pca_explained_var_l23": exp_var,
        "real_episode_cosine_stats": cos_stats,
        "n_anchors": n_anchors,
        "loads": list(loads),
        "num_steps": int(num_steps),
        "gpu0_delta_mib": round(gpu0_delta_mib, 4),
        "results_by_n": results_by_n,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 6: Noisy-Cue Multi-Channel Routing Benchmark")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase6-noisy-routing.json"))
    args = parser.parse_args()

    rep = run_noisy_routing_bench(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print(f"=== Phase 6: Hardened Noisy-Cue Multi-Channel Routing (tap_mode={rep['tap_mode']}) ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    print(f"GPU 0 VRAM delta: {rep['gpu0_delta_mib']:+.2f} MiB")
    for n_s, row in rep["results_by_n"].items():
        print(
            f"\n  N={n_s} | ch={row['channel_count']} | mem={row['memory_mib']:.3f}MiB | "
            f"anchor_ret={row['anchor_retention']*100:.4f}% | step0={row['step0_max_diff']:.1e}"
        )
        for m_name, d in row["modes"].items():
            print(
                f"    {m_name:15s} | route={d['channel_routing_accuracy']*100:5.1f}% "
                f"(t2_oracle={d['top2_oracle_recall']*100:5.1f}%) | "
                f"top1={d['top1_retrieval']*100:5.1f}% cos={d['mean_cosine']:.4f} | "
                f"p50={d['cpu_p50_ms']:.2f}ms p99={d['cpu_p99_ms']:.2f}ms"
            )
    print(f"\nPhase 6 Noisy Routing Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
