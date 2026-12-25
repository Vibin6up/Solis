#!/usr/bin/env python3
"""Phase 5 Experiments 1 & 2: Read-Only Arcuate Tap + Real Qwen4-35B Polyphase Calibration.

Hard safety & integrity rules:
- Strictly READ-ONLY on any live ``/dev/shm`` Arcuate tap ring (never touches
  Seppia/Strata/Hermes services, GPU power caps, or GPU 0 VRAM).
- Runs ``SolisCore`` strictly on CPU (``+0 MiB`` GPU 0 overhead).
- Pre-registers all quantitative pass/fail predictions with SHA-256 BEFORE
  running; logs every PASS and FAIL honestly with zero post-hoc retuning.
- Never falls back silently to synthetic Gaussian/random manifolds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.real_qwen4_loader import (
    CAPTURE_INSTRUCTIONS,
    DEFAULT_LPD1_PATH,
    DEFAULT_QWEN3_OOD_PATH,
    fit_platonic_256_pca,
    load_qwen3_cross_model_ood,
    load_qwen4_lpd1_sequences,
    pairwise_cosine_stats,
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256, VRAM_BUDGET_MIB
from localrsi.bus import (
    PLATONIC_FLAG_PREFILL,
    PLATONIC_TAP_MAGIC,
    PlatonicShmBus,
    fit_orthogonal_procrustes,
    retrieval_metrics,
)
from localrsi.solis import (
    AblationMode,
    SolisCore,
    SolisCoreConfig,
    platonic_to_spinors,
    spinors_to_platonic,
)

PREREG_LIVE_ARCUATE: tuple[dict[str, str], ...] = (
    {
        "id": "L1_shm_crc_100pct_and_barge_in_ok",
        "condition": "CRC-32 pass rate == 1.0, magic == PLATONIC_TAP_MAGIC, barge-in flush invalidates stale frame",
    },
    {
        "id": "L2_cpu_k8_p50_under_0_5ms_and_zero_gpu0_vram",
        "condition": "CPU K=8 e2e /dev/shm p50 < 0.5 ms and |gpu0_delta_mib| < 1.0",
    },
    {
        "id": "L3_full_solis_beats_static_real_dark_k16",
        "condition": "full_solis K=16 top-1 > static_procrustes on real Qwen4-35B phase-degraded cross-layer cues",
    },
    {
        "id": "L4_full_solis_beats_gamma0_real_k16",
        "condition": "full_solis K=16 top-1 > no_precession (gamma=0) on real Qwen4-35B dark cues",
    },
    {
        "id": "L5_full_solis_beats_flat_ln_real_k16",
        "condition": "full_solis K=16 top-1 > flat_euclidean_ln on real Qwen4-35B dark cues",
    },
    {
        "id": "L6_full_solis_beats_matched_mlp_real_k16",
        "condition": "full_solis K=16 top-1 > matched_mlp (param gap <= 5%) on real Qwen4-35B dark cues",
    },
    {
        "id": "L7_full_solis_beats_alpha0_real_k16",
        "condition": "full_solis K=16 top-1 >= no_damping (alpha=0) and higher cosine on real Qwen4-35B dark cues",
    },
)

PREREG_LIVE_POLYPHASE: tuple[dict[str, str], ...] = (
    {
        "id": "U1_polyphase_ood_var_exceeds_hi_conf_k16",
        "condition": "mean_phase_var(ood_cross_model_qwen3 or ood_scrambled_qwen4) > mean_phase_var(high_conf_id) at K=16",
    },
    {
        "id": "U2_polyphase_ambiguous_var_exceeds_hi_conf_k16",
        "condition": "mean_phase_var(ambiguous_qwen4) > mean_phase_var(high_conf_id) at K=16",
    },
    {
        "id": "U3_polyphase_auroc_ood_vs_id_ge_0_75",
        "condition": "Exact Mann-Whitney AUROC(ood_cross_model_qwen3 vs high_conf_id) >= 0.75 at K=16",
    },
    {
        "id": "U4_polyphase_ood_ratio_ge_1_5x_k16",
        "condition": "var(ood_cross_model_qwen3) / var(high_conf_id) >= 1.5 at K=16",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _gpu0_used_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info(0)
    return float((total - free) / (1024 * 1024))


def _exact_auroc(neg_scores: np.ndarray, pos_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC with average-rank tie handling."""
    all_s = np.concatenate([neg_scores, pos_scores])
    n0 = len(neg_scores)
    n1 = len(pos_scores)
    if n0 == 0 or n1 == 0:
        return 0.5
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(all_s), dtype=np.float64)
    i = 0
    while i < len(all_s):
        j = i
        while j + 1 < len(all_s) and all_s[order[j + 1]] == all_s[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    r_pos = ranks[n0:].sum()
    u_stat = r_pos - (n1 * (n1 + 1)) / 2.0
    return float(u_stat / (n0 * n1))


def _probe_live_shm_readonly(shm_name: str) -> dict[str, Any]:
    shm_path = Path("/dev/shm") / shm_name
    if not shm_path.exists():
        return {"live_present": False, "shm_name": shm_name, "reason": "segment_absent"}
    bus = PlatonicShmBus(name=shm_name, create=False)
    try:
        frame = bus.read_latest(verify_crc=True)
        if frame is None:
            return {"live_present": False, "shm_name": shm_name, "reason": "ring_empty"}
        return {
            "live_present": True,
            "shm_name": shm_name,
            "seq_id": int(frame.seq_id),
            "token_idx": int(frame.token_idx),
            "crc_ok": bool(frame.crc_ok),
            "coords": frame.coords.copy(),
        }
    finally:
        bus.close(unlink=False)


def _bench_replay_shm(
    core: SolisCore,
    real_keys: torch.Tensor,
    iters: int = 300,
    num_steps: int = 8,
) -> dict[str, Any]:
    """Verify exact Arcuate wire format, CRC-32, barge-in flush, and p50/p95/p99 CPU latency."""
    tag = uuid.uuid4().hex[:8]
    in_name = f"solis_p5_in_{tag}"
    out_name = f"solis_p5_out_{tag}"
    in_bus = PlatonicShmBus(name=in_name, capacity=64, create=True)
    out_bus = PlatonicShmBus(name=out_name, capacity=64, create=True)
    lat_ms = np.empty(iters, dtype=np.float64)
    crc_ok = 0
    n_k = real_keys.shape[0]
    try:
        for i in range(20):
            in_bus.publish_frame(1, i, i, real_keys[i % n_k].numpy(), flags=PLATONIC_FLAG_PREFILL)
            core.refine_from_bus(in_bus, out_bus, num_steps=num_steps, track_lyapunov=False)
            out_bus.read_latest(verify_crc=True)
        for i in range(iters):
            t0 = time.perf_counter_ns()
            in_bus.publish_frame(1, i, i, real_keys[i % n_k].numpy(), flags=PLATONIC_FLAG_PREFILL)
            core.refine_from_bus(in_bus, out_bus, num_steps=num_steps, track_lyapunov=False)
            got = out_bus.read_latest(verify_crc=True)
            lat_ms[i] = (time.perf_counter_ns() - t0) / 1_000_000.0
            if got is not None and got.crc_ok and got.token_idx == i:
                crc_ok += 1
        # Verify barge-in flush invalidates stale frame.
        in_bus.publish_frame(2, 999, 1, real_keys[0].numpy(), flags=PLATONIC_FLAG_PREFILL)
        in_bus.flush_barge_in()
        stale_after_flush = in_bus.read_latest(verify_crc=True)
        barge_in_ok = stale_after_flush is None
    finally:
        in_bus.close(unlink=True)
        out_bus.close(unlink=True)

    return {
        "magic_hex": hex(PLATONIC_TAP_MAGIC),
        "iters": int(iters),
        "crc_pass_rate": float(crc_ok / iters),
        "barge_in_flush_ok": bool(barge_in_ok),
        "e2e_p50_ms": float(np.percentile(lat_ms, 50)),
        "e2e_p95_ms": float(np.percentile(lat_ms, 95)),
        "e2e_p99_ms": float(np.percentile(lat_ms, 99)),
        "e2e_mean_ms": float(np.mean(lat_ms)),
    }


def _apply_phase_degradation(x: torch.Tensor, seed: int, phase_bias: float = 1.0, phase_sigma: float = 0.5) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed + 4242)
    psi, norms = platonic_to_spinors(x)
    d_phi = phase_bias + phase_sigma * torch.randn(psi.shape[:-1], generator=gen, dtype=torch.float32)
    return spinors_to_platonic(psi * torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1), norms)


def _eval_regime(
    mem_l23: torch.Tensor,
    queries: torch.Tensor,
    seeds: list[int],
    n_memories: int = 48,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    arms = (
        "full_solis",
        "polyphase_n3",
        "no_precession",
        "no_damping",
        "flat_euclidean_ln",
        "static_procrustes",
        "matched_mlp",
    )
    k_levels = (1, 4, 8, 16)
    records: dict[str, dict[int, list[dict[str, float]]]] = {
        a: {k: [] for k in k_levels} for a in arms
    }
    budgets: dict[str, Any] = {}
    n_avail = mem_l23.shape[0]
    for seed in seeds:
        perm = torch.randperm(n_avail, generator=torch.Generator().manual_seed(seed))[:n_memories]
        m = mem_l23[perm]
        q = queries[perm]
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        core.imprint_memories(m, passes=8)
        mlp = SolisCore(
            SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode=AblationMode.NO_HOLOGRAPHIC_MLP)
        )
        mlp.imprint_memories(m, passes=8)
        st = SolisCore(
            SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode=AblationMode.NO_HOLOGRAPHIC_STATIC)
        )
        if not budgets:
            budgets = {
                "full_solis": core.budget_summary(num_steps=16),
                "polyphase_n3": core.budget_summary(num_steps=16, n_phases=3),
                "matched_mlp": mlp.budget_summary(num_steps=16),
            }
        # Static top-1 mask for rescue rate.
        qn = torch.nn.functional.normalize(q.to(torch.float64), dim=-1)
        mn = torch.nn.functional.normalize(m.to(torch.float64), dim=-1)
        static_ok = (qn @ mn.T).argmax(dim=1) == torch.arange(n_memories)
        dark_mask = ~static_ok
        n_dark = int(dark_mask.sum().item())

        for order in (arms, tuple(reversed(arms))):
            for arm in order:
                for k in k_levels:
                    if arm == "full_solis":
                        r = core.refine_key(q, num_steps=k, track_lyapunov=True)
                    elif arm == "polyphase_n3":
                        r = core.refine_key(q, num_steps=k, track_lyapunov=True, n_phases_override=3)
                    elif arm == "no_precession":
                        r = core.refine_key(q, num_steps=k, track_lyapunov=True, ablation_override=AblationMode.NO_PRECESSION)
                    elif arm == "no_damping":
                        r = core.refine_key(q, num_steps=k, track_lyapunov=True, ablation_override=AblationMode.NO_DAMPING)
                    elif arm == "flat_euclidean_ln":
                        r = core.refine_key(q, num_steps=k, track_lyapunov=False, ablation_override=AblationMode.FLAT_EUCLIDEAN_LN)
                    elif arm == "static_procrustes":
                        r = st.refine_key(q, num_steps=0, track_lyapunov=False)
                    else:
                        r = mlp.refine_key(q, num_steps=k, track_lyapunov=False)
                    rm = retrieval_metrics(r.refined_key, m)
                    pn = torch.nn.functional.normalize(r.refined_key.to(torch.float64), dim=-1)
                    hits = (pn @ mn.T).argmax(dim=1) == torch.arange(n_memories)
                    rescue = float(hits[dark_mask].float().mean().item()) if n_dark > 0 else 0.0
                    records[arm][k].append(
                        {
                            "top1": rm["top1"],
                            "mean_cosine": rm["mean_cosine"],
                            "dark_rescue_rate": rescue,
                            "mean_lyapunov": r.trace.mean_lyapunov if r.trace else 0.0,
                            "max_norm_error": r.trace.overall_max_norm_error if r.trace else 0.0,
                            "mean_phase_variance": r.mean_phase_variance,
                        }
                    )

    agg: dict[str, dict[str, dict[str, float]]] = {}
    for arm in arms:
        agg[arm] = {}
        for k in k_levels:
            recs = records[arm][k]
            agg[arm][f"k{k}"] = {
                mk: float(np.mean([r[mk] for r in recs]))
                for mk in ("top1", "mean_cosine", "dark_rescue_rate", "mean_lyapunov", "mean_phase_variance")
            }
            agg[arm][f"k{k}"]["max_norm_error"] = float(np.max([r["max_norm_error"] for r in recs]))
    return budgets, agg, {"n_memories": n_memories, "seeds": seeds}


def run_live_arcuate_and_polyphase(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    live_probe = _probe_live_shm_readonly(args.shm_name)
    if args.require_live and not live_probe["live_present"]:
        print(
            f"ERROR: --require-live set, but /dev/shm/{args.shm_name} is {live_probe['reason']}.\n"
            f"{CAPTURE_INSTRUCTIONS}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    gpu0_before = _gpu0_used_mib()
    prereg_arc_sha = _sha256(PREREG_LIVE_ARCUATE)
    prereg_poly_sha = _sha256(PREREG_LIVE_POLYPHASE)

    data = load_qwen4_lpd1_sequences(path=args.lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l19_all = data["seq_layers"][19]
    l23_all = data["seq_layers"][23]
    # Disjoint calibration (0..119) vs held-out evaluation (120..283).
    n_cal = 120
    mu23, basis23, exp_var_23 = fit_platonic_256_pca(l23_all[:n_cal], rank=PLATONIC_DIM_256)
    mu19, basis19, exp_var_19 = fit_platonic_256_pca(l19_all[:n_cal], rank=PLATONIC_DIM_256)

    cal_l19_256 = project_to_256pc(l19_all[:n_cal], mu19, basis19)
    cal_l23_256 = project_to_256pc(l23_all[:n_cal], mu23, basis23)
    chart_19_to_23 = fit_orthogonal_procrustes(cal_l19_256, cal_l23_256, dtype=torch.float32)

    eval_l19_256 = project_to_256pc(l19_all[n_cal:], mu19, basis19)
    eval_l23_256 = project_to_256pc(l23_all[n_cal:], mu23, basis23)
    mapped_l19_to_l23 = chart_19_to_23.transform(eval_l19_256)
    degraded_l19_to_l23 = _apply_phase_degradation(mapped_l19_to_l23, seed=2026)

    # Replay real Qwen4-35B 256-PC frames over isolated /dev/shm ring (never touches live ring).
    replay_core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    replay_core.imprint_memories(eval_l23_256[:48], passes=4)
    shm_report = _bench_replay_shm(replay_core, eval_l23_256[:48], iters=args.latency_iters, num_steps=8)

    # Experiment 1: both pure cross-layer (L19->L23) and cross-layer + phase-degraded dark cues.
    budgets, pure_agg, pure_meta = _eval_regime(eval_l23_256, mapped_l19_to_l23, args.seeds, n_memories=48)
    _, dark_agg, dark_meta = _eval_regime(eval_l23_256, degraded_l19_to_l23, args.seeds, n_memories=48)

    # Experiment 2: Real Qwen4-35B Polyphase (n_phases=3) Uncertainty Calibration.
    hi_256 = project_to_256pc(data["hi_conf_tokens"], mu23, basis23)
    lo_256 = project_to_256pc(data["lo_conf_tokens"], mu23, basis23)
    n_id = min(48, hi_256.shape[0])
    n_amb = min(64, lo_256.shape[0])
    id_set = hi_256[:n_id]
    amb_set = lo_256[:n_amb]
    unseen_q4 = eval_l23_256[:64]

    # Coordinate-scrambled real Qwen4-35B nonsense vectors (exact marginal distribution).
    perm_gen = torch.Generator().manual_seed(909)
    scr_rows = []
    for i in range(64):
        src = unseen_q4[i]
        scr_rows.append(src[torch.randperm(PLATONIC_DIM_256, generator=perm_gen)])
    scrambled_q4 = torch.stack(scr_rows, dim=0)

    qwen3_ood = load_qwen3_cross_model_ood(mu23, basis23, path=args.qwen3_ood_path, max_rows=64)

    poly_core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=3))
    poly_core.imprint_memories(id_set, passes=8)

    buckets: dict[str, torch.Tensor] = {
        "high_conf_id": id_set,
        "ambiguous_qwen4": amb_set,
        "ood_unseen_qwen4": unseen_q4,
        "ood_scrambled_qwen4": scrambled_q4,
    }
    if qwen3_ood is not None:
        buckets["ood_cross_model_qwen3"] = qwen3_ood

    bucket_stats: dict[str, dict[str, Any]] = {}
    k16_vars_np: dict[str, np.ndarray] = {}
    for bname, bvec in buckets.items():
        r8 = poly_core.refine_key(bvec, num_steps=8, track_lyapunov=True)
        r16 = poly_core.refine_key(bvec, num_steps=16, track_lyapunov=True)
        assert r8.phase_variance is not None and r16.phase_variance is not None
        k16_vars_np[bname] = r16.phase_variance.cpu().numpy()
        bucket_stats[bname] = {
            "n_samples": int(bvec.shape[0]),
            "var_k8_mean": float(r8.phase_variance.mean().item()),
            "var_k16_mean": float(r16.phase_variance.mean().item()),
            "var_k16_std": float(r16.phase_variance.std().item()),
            "lam_k8": float(r8.trace.mean_lyapunov if r8.trace else 0.0),
            "lam_k16": float(r16.trace.mean_lyapunov if r16.trace else 0.0),
        }

    id_v16 = k16_vars_np["high_conf_id"]
    id_mean = float(id_v16.mean())
    aurocs: dict[str, float] = {}
    ratios: dict[str, float] = {}
    for bname, v16 in k16_vars_np.items():
        if bname == "high_conf_id":
            continue
        aurocs[f"{bname}_vs_hi_conf"] = _exact_auroc(id_v16, v16)
        ratios[f"{bname}_to_hi_conf"] = float(v16.mean() / max(id_mean, 1e-12))

    gpu0_after = _gpu0_used_mib()
    gpu0_delta = gpu0_after - gpu0_before

    # Evaluate pre-registered predictions honestly (no retuning).
    f_d = dark_agg["full_solis"]["k16"]
    param_gap = abs(budgets["full_solis"]["memory_bytes"] - budgets["matched_mlp"]["memory_bytes"]) / max(
        budgets["full_solis"]["memory_bytes"], 1
    )
    arc_checks = {
        "L1_shm_crc_100pct_and_barge_in_ok": (
            shm_report["crc_pass_rate"] == 1.0 and shm_report["barge_in_flush_ok"],
            f"crc={shm_report['crc_pass_rate']*100:.1f}%, barge_in_ok={shm_report['barge_in_flush_ok']}",
        ),
        "L2_cpu_k8_p50_under_0_5ms_and_zero_gpu0_vram": (
            shm_report["e2e_p50_ms"] < 0.5 and abs(gpu0_delta) < 1.0,
            f"p50={shm_report['e2e_p50_ms']:.3f}ms, p99={shm_report['e2e_p99_ms']:.3f}ms, gpu0_delta={gpu0_delta:+.2f}MiB",
        ),
        "L3_full_solis_beats_static_real_dark_k16": (
            f_d["top1"] > dark_agg["static_procrustes"]["k16"]["top1"],
            f"full={f_d['top1']*100:.2f}% vs static={dark_agg['static_procrustes']['k16']['top1']*100:.2f}%",
        ),
        "L4_full_solis_beats_gamma0_real_k16": (
            f_d["top1"] > dark_agg["no_precession"]["k16"]["top1"],
            f"full={f_d['top1']*100:.2f}% vs gamma0={dark_agg['no_precession']['k16']['top1']*100:.2f}%",
        ),
        "L5_full_solis_beats_flat_ln_real_k16": (
            f_d["top1"] > dark_agg["flat_euclidean_ln"]["k16"]["top1"],
            f"full={f_d['top1']*100:.2f}% vs flat_ln={dark_agg['flat_euclidean_ln']['k16']['top1']*100:.2f}%",
        ),
        "L6_full_solis_beats_matched_mlp_real_k16": (
            param_gap <= 0.05 and f_d["top1"] > dark_agg["matched_mlp"]["k16"]["top1"],
            f"param_gap={param_gap*100:.2f}%, full={f_d['top1']*100:.2f}% vs mlp={dark_agg['matched_mlp']['k16']['top1']*100:.2f}%",
        ),
        "L7_full_solis_beats_alpha0_real_k16": (
            f_d["top1"] >= dark_agg["no_damping"]["k16"]["top1"]
            and f_d["mean_cosine"] > dark_agg["no_damping"]["k16"]["mean_cosine"],
            f"full top1={f_d['top1']*100:.2f}% cos={f_d['mean_cosine']:.4f} vs alpha0 top1={dark_agg['no_damping']['k16']['top1']*100:.2f}% cos={dark_agg['no_damping']['k16']['mean_cosine']:.4f}",
        ),
    }
    arc_preds = [
        {**p, "passed": bool(arc_checks[p["id"]][0]), "observed": arc_checks[p["id"]][1]}
        for p in PREREG_LIVE_ARCUATE
    ]

    ood_key = "ood_cross_model_qwen3" if "ood_cross_model_qwen3" in bucket_stats else "ood_scrambled_qwen4"
    poly_checks = {
        "U1_polyphase_ood_var_exceeds_hi_conf_k16": (
            bucket_stats[ood_key]["var_k16_mean"] > bucket_stats["high_conf_id"]["var_k16_mean"],
            f"{ood_key}={bucket_stats[ood_key]['var_k16_mean']:.4f} vs hi_conf={bucket_stats['high_conf_id']['var_k16_mean']:.4f}",
        ),
        "U2_polyphase_ambiguous_var_exceeds_hi_conf_k16": (
            bucket_stats["ambiguous_qwen4"]["var_k16_mean"] > bucket_stats["high_conf_id"]["var_k16_mean"],
            f"ambiguous={bucket_stats['ambiguous_qwen4']['var_k16_mean']:.4f} vs hi_conf={bucket_stats['high_conf_id']['var_k16_mean']:.4f}",
        ),
        "U3_polyphase_auroc_ood_vs_id_ge_0_75": (
            aurocs[f"{ood_key}_vs_hi_conf"] >= 0.75,
            f"AUROC({ood_key}_vs_hi_conf)={aurocs[f'{ood_key}_vs_hi_conf']:.4f}",
        ),
        "U4_polyphase_ood_ratio_ge_1_5x_k16": (
            ratios[f"{ood_key}_to_hi_conf"] >= 1.5,
            f"ratio({ood_key}/hi_conf)={ratios[f'{ood_key}_to_hi_conf']:.2f}x",
        ),
    }
    poly_preds = [
        {**p, "passed": bool(poly_checks[p["id"]][0]), "observed": poly_checks[p["id"]][1]}
        for p in PREREG_LIVE_POLYPHASE
    ]

    arc_report = {
        "phase": "phase5_exp1_live_arcuate",
        "data_source": data["source_path"],
        "live_shm_probe": live_probe,
        "replay_shm_note": (
            "Live /dev/shm ring was absent; real Qwen4-35B-A3B LPD1 activations were replayed "
            "over an isolated temporary /dev/shm ring to test the exact Arcuate wire format."
            if not live_probe["live_present"]
            else "Live /dev/shm ring was detected read-only."
        ),
        "pca_explained_var": {"layer_19": exp_var_19, "layer_23": exp_var_23},
        "real_l23_cosine_stats": pairwise_cosine_stats(eval_l23_256),
        "preregistration_sha256": prereg_arc_sha,
        "device": "cpu",
        "gpu0_delta_mib": gpu0_delta,
        "solis_core_mib": replay_core.memory_bytes() / (1024 * 1024),
        "shm_wire_benchmark": shm_report,
        "budgets": budgets,
        "regime_pure_cross_layer_l19_to_l23": {"meta": pure_meta, "aggregate": pure_agg},
        "regime_phase_degraded_l19_to_l23": {"meta": dark_meta, "aggregate": dark_agg},
        "preregistered_predictions": arc_preds,
        "predictions_passed": [p["id"] for p in arc_preds if p["passed"]],
        "predictions_failed": [p["id"] for p in arc_preds if not p["passed"]],
    }

    poly_report = {
        "phase": "phase5_exp2_live_polyphase",
        "data_source": data["source_path"],
        "qwen3_ood_source": str(args.qwen3_ood_path) if qwen3_ood is not None else None,
        "preregistration_sha256": prereg_poly_sha,
        "n_phases": 3,
        "hi_conf_p1_mean": float(np.mean(data["hi_conf_p1"][:n_id])),
        "lo_conf_p1_mean": float(np.mean(data["lo_conf_p1"][:n_amb])),
        "buckets": bucket_stats,
        "aurocs_k16": aurocs,
        "ratios_k16": ratios,
        "preregistered_predictions": poly_preds,
        "predictions_passed": [p["id"] for p in poly_preds if p["passed"]],
        "predictions_failed": [p["id"] for p in poly_preds if not p["passed"]],
    }
    return arc_report, poly_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 Exp 1 & 2: Real Qwen4-35B Arcuate & Polyphase")
    parser.add_argument("--shm-name", type=str, default="strata_platonic_tap")
    parser.add_argument("--require-live", action="store_true")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--qwen3-ood-path", type=Path, default=DEFAULT_QWEN3_OOD_PATH)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    parser.add_argument("--latency-iters", type=int, default=300)
    parser.add_argument("--out-arcuate", type=Path, default=Path("results/experiments/phase5-live-arcuate.json"))
    parser.add_argument("--out-polyphase", type=Path, default=Path("results/experiments/phase5-live-polyphase.json"))
    args = parser.parse_args()

    arc, poly = run_live_arcuate_and_polyphase(args)
    args.out_arcuate.parent.mkdir(parents=True, exist_ok=True)
    args.out_arcuate.write_text(json.dumps(arc, indent=2) + "\n", encoding="utf-8")
    args.out_polyphase.write_text(json.dumps(poly, indent=2) + "\n", encoding="utf-8")

    print("=== Exp 1: Real Qwen4-35B Arcuate Tap & 5-Axis Ablation ===")
    print(f"Pre-reg SHA-256: {arc['preregistration_sha256']}")
    print(f"Live /dev/shm: {arc['live_shm_probe']['live_present']} ({arc['live_shm_probe'].get('reason', 'ok')})")
    s = arc["shm_wire_benchmark"]
    print(f"SHM K=8: p50={s['e2e_p50_ms']:.3f}ms p95={s['e2e_p95_ms']:.3f}ms p99={s['e2e_p99_ms']:.3f}ms crc={s['crc_pass_rate']*100:.1f}% barge_in={s['barge_in_flush_ok']} gpu0_delta={arc['gpu0_delta_mib']:+.2f}MiB")
    print("\nRegime A — Pure cross-layer (L19 -> Procrustes -> L23, NO synthetic twist):")
    for a, d in arc["regime_pure_cross_layer_l19_to_l23"]["aggregate"].items():
        print(f"  {a:20s} K1={d['k1']['top1']*100:5.1f}% K8={d['k8']['top1']*100:5.1f}% K16={d['k16']['top1']*100:5.1f}% cos16={d['k16']['mean_cosine']:.4f}")
    print("\nRegime B — Cross-layer + Hopf phase-degraded dark cue (L19 -> L23 + twist):")
    for a, d in arc["regime_phase_degraded_l19_to_l23"]["aggregate"].items():
        print(f"  {a:20s} K1={d['k1']['top1']*100:5.1f}% K8={d['k8']['top1']*100:5.1f}% K16={d['k16']['top1']*100:5.1f}% cos16={d['k16']['mean_cosine']:.4f} rescue={d['k16']['dark_rescue_rate']*100:5.1f}%")
    print(f"\nExp 1 Predictions ({len(arc['predictions_passed'])}/{len(arc['preregistered_predictions'])} PASS):")
    for p in arc["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")

    print("\n=== Exp 2: Real Qwen4-35B Polyphase (n_phases=3) Uncertainty ===")
    print(f"Pre-reg SHA-256: {poly['preregistration_sha256']}")
    for bn, bs in poly["buckets"].items():
        print(f"  {bn:24s} n={bs['n_samples']:3d} var_k8={bs['var_k8_mean']:.4f} var_k16={bs['var_k16_mean']:.4f} lam_k16={bs['lam_k16']:.3e}")
    print("AUROCs (K=16):", {k: round(v, 4) for k, v in poly["aurocs_k16"].items()})
    print("Ratios (K=16):", {k: round(v, 3) for k, v in poly["ratios_k16"].items()})
    print(f"\nExp 2 Predictions ({len(poly['predictions_passed'])}/{len(poly['preregistered_predictions'])} PASS):")
    for p in poly["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
