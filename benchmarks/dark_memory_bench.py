#!/usr/bin/env python3
"""Phase 1 Benchmark: Live Platonic-Bus Key-Refiner & Dark-Memory Rescue.

Evaluates 7 arms across 3 seeds in BOTH forward and reversed order:
- ``static_procrustes``
- ``solis_k1``
- ``solis_k4``
- ``solis_k8``
- ``solis_k16``
- ``ablation_gamma0_k8``
- ``ablation_gamma0_k16``

Also measures end-to-end ``/dev/shm`` round-trip latency for ``K=8`` refinement,
``SolisCore`` fp32 memory footprint, and GPU 0 VRAM delta.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import uuid

import numpy as np
import torch

from localrsi import PLATONIC_DIM_256, VRAM_BUDGET_MIB
from localrsi.bus import (
    PLATONIC_FLAG_PREFILL,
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

ARMS: tuple[str, ...] = (
    "static_procrustes",
    "solis_k1",
    "solis_k4",
    "solis_k8",
    "solis_k16",
    "ablation_gamma0_k8",
    "ablation_gamma0_k16",
)


def _gpu0_used_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info(0)
    return float((total - free) / (1024 * 1024))


def _make_dark_memory_dataset(
    n_memories: int,
    dim: int,
    seed: int,
    device: str,
    phase_bias: float = 1.35,
    phase_sigma: float = 0.70,
    noise_sigma: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate clustered recipient memories and cross-model Procrustes dark-memory queries.

    Models correlated LLM hidden-state clusters (8 topic clusters) mapped across
    an orthogonal Procrustes bridge with coherent + jittered U(1) Hopf fiber phase
    drift and additive token jitter.
    """
    gen = torch.Generator(device=device).manual_seed(seed)

    # Clustered semantic manifold (8 clusters, balanced across n_memories)
    n_clusters = 8
    centers = torch.randn(n_clusters, dim, generator=gen, device=device, dtype=torch.float32)
    centers = centers / torch.linalg.vector_norm(centers, ord=2, dim=-1, keepdim=True)
    mem_rows = []
    for i in range(n_memories):
        c_idx = i % n_clusters
        off = torch.randn(dim, generator=gen, device=device, dtype=torch.float32)
        off = off / torch.linalg.vector_norm(off, ord=2)
        m = 0.72 * centers[c_idx] + 0.69 * off
        m = m / torch.linalg.vector_norm(m, ord=2) * math.sqrt(dim)
        mem_rows.append(m)
    recipient_mem = torch.stack(mem_rows, dim=0)

    # Hidden cross-model orthogonal rotation + slight scale shift
    g_mat = torch.randn(dim, dim, generator=gen, device=device, dtype=torch.float64)
    q_true, _ = torch.linalg.qr(g_mat)
    scale_true = 1.15
    mu_donor = torch.randn(dim, generator=gen, device=device, dtype=torch.float32) * 0.25

    # Fit Procrustes chart on separate clean calibration pairs (never test queries)
    n_cal = max(dim * 2, 512)
    cal_rec = torch.randn(n_cal, dim, generator=gen, device=device, dtype=torch.float32)
    cal_don = (
        mu_donor
        + (cal_rec.to(torch.float64) @ q_true.T).to(torch.float32) / scale_true
        + 0.01 * torch.randn(n_cal, dim, generator=gen, device=device, dtype=torch.float32)
    )
    chart = fit_orthogonal_procrustes(cal_don, cal_rec, dtype=torch.float32).to(device=device)

    # Corrupt recipient memories with coherent + jittered U(1) phase drift + token jitter
    psi, norms = platonic_to_spinors(recipient_mem)
    d_phi = (
        phase_bias
        + phase_sigma * torch.randn(n_memories, dim // 4, generator=gen, device=device, dtype=torch.float32)
    )
    phase_factor = torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1)
    twisted_rec = spinors_to_platonic(psi * phase_factor, norms)
    twisted_rec = twisted_rec + noise_sigma * torch.randn(
        n_memories, dim, generator=gen, device=device, dtype=torch.float32
    )

    donor_queries = mu_donor + (twisted_rec.to(torch.float64) @ q_true.T).to(torch.float32) / scale_true
    mapped_queries = chart.transform(donor_queries)
    return recipient_mem, mapped_queries, recipient_mem


def _eval_arm(
    arm: str,
    core: SolisCore,
    queries: torch.Tensor,
    targets: torch.Tensor,
    static_top1_mask: torch.Tensor,
) -> dict[str, float]:
    mean_phase_var = 0.0
    if arm == "static_procrustes":
        pred = queries
        max_norm_err = 0.0
        mean_lam = 0.0
    elif arm == "solis_k1":
        res = core.refine_key(queries, num_steps=1, track_lyapunov=True)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "solis_k4":
        res = core.refine_key(queries, num_steps=4, track_lyapunov=True)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "solis_k8":
        res = core.refine_key(queries, num_steps=8, track_lyapunov=True)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "solis_k16":
        res = core.refine_key(queries, num_steps=16, track_lyapunov=True)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "ablation_gamma0_k8":
        res = core.refine_key(queries, num_steps=8, track_lyapunov=True, gamma_override=0.0)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "ablation_gamma0_k16":
        res = core.refine_key(queries, num_steps=16, track_lyapunov=True, gamma_override=0.0)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "ablation_flat_euclidean_ln_k8":
        res = core.refine_key(
            queries, num_steps=8, track_lyapunov=False, ablation_override=AblationMode.FLAT_EUCLIDEAN_LN
        )
        pred = res.refined_key
        max_norm_err = 0.0
        mean_lam = 0.0
    elif arm == "ablation_flat_euclidean_ln_k16":
        res = core.refine_key(
            queries, num_steps=16, track_lyapunov=False, ablation_override=AblationMode.FLAT_EUCLIDEAN_LN
        )
        pred = res.refined_key
        max_norm_err = 0.0
        mean_lam = 0.0
    elif arm == "ablation_alpha0_k8":
        res = core.refine_key(queries, num_steps=8, track_lyapunov=True, alpha_override=0.0)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "ablation_alpha0_k16":
        res = core.refine_key(queries, num_steps=16, track_lyapunov=True, alpha_override=0.0)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
    elif arm == "ablation_matched_mlp_k8":
        res = core.refine_key(queries, num_steps=8, track_lyapunov=False)
        pred = res.refined_key
        max_norm_err = 0.0
        mean_lam = 0.0
    elif arm == "ablation_matched_mlp_k16":
        res = core.refine_key(queries, num_steps=16, track_lyapunov=False)
        pred = res.refined_key
        max_norm_err = 0.0
        mean_lam = 0.0
    elif arm == "polyphase_n3_k8":
        res = core.refine_key(queries, num_steps=8, track_lyapunov=True, n_phases_override=3)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
        mean_phase_var = res.mean_phase_variance
    elif arm == "polyphase_n3_k16":
        res = core.refine_key(queries, num_steps=16, track_lyapunov=True, n_phases_override=3)
        pred = res.refined_key
        max_norm_err = res.trace.overall_max_norm_error if res.trace else 0.0
        mean_lam = res.trace.mean_lyapunov if res.trace else 0.0
        mean_phase_var = res.mean_phase_variance
    else:
        raise ValueError(f"Unknown arm: {arm}")

    metrics = retrieval_metrics(pred, targets)
    # Dark-memory rescue rate among queries missed by static Procrustes
    p_norm = torch.nn.functional.normalize(pred.to(torch.float64), dim=-1, eps=1e-12)
    t_norm = torch.nn.functional.normalize(targets.to(torch.float64), dim=-1, eps=1e-12)
    sim = p_norm @ t_norm.T
    correct = sim.argmax(dim=1) == torch.arange(targets.shape[0], device=targets.device)
    dark_mask = ~static_top1_mask
    n_dark = int(dark_mask.sum().item())
    rescue_rate = float(correct[dark_mask].float().mean().item()) if n_dark > 0 else 0.0

    return {
        "top1": metrics["top1"],
        "top5": metrics["top5"],
        "mean_cosine": metrics["mean_cosine"],
        "rel_l2_error": metrics["rel_l2_error"],
        "dark_count": float(n_dark),
        "dark_rescue_rate": rescue_rate,
        "max_norm_error": max_norm_err,
        "mean_lyapunov": mean_lam,
        "mean_phase_variance": mean_phase_var,
    }


def _benchmark_shm_latency(
    core: SolisCore,
    sample_key: torch.Tensor,
    iters: int = 500,
    num_steps: int = 8,
) -> dict[str, float]:
    tag = uuid.uuid4().hex[:8]
    in_name = f"solis_bench_in_{tag}"
    out_name = f"solis_bench_out_{tag}"
    in_bus = PlatonicShmBus(name=in_name, capacity=64, create=True)
    out_bus = PlatonicShmBus(name=out_name, capacity=64, create=True)
    key_np = sample_key.detach().cpu().numpy()
    latencies_ms = np.empty(iters, dtype=np.float64)
    refine_only_ms = np.empty(iters, dtype=np.float64)
    crc_ok = 0

    try:
        # Warmup
        for i in range(25):
            in_bus.publish_frame(1, i, i, key_np, flags=PLATONIC_FLAG_PREFILL)
            core.refine_from_bus(in_bus, out_bus, num_steps=num_steps, track_lyapunov=False)
            out_bus.read_latest(verify_crc=True)

        for i in range(iters):
            t0 = time.perf_counter_ns()
            in_bus.publish_frame(1, i, i, key_np, flags=PLATONIC_FLAG_PREFILL)
            pair = core.refine_from_bus(in_bus, out_bus, num_steps=num_steps, track_lyapunov=False)
            got = out_bus.read_latest(verify_crc=True)
            t1 = time.perf_counter_ns()
            latencies_ms[i] = (t1 - t0) / 1_000_000.0
            if pair is not None:
                refine_only_ms[i] = pair[1].latency_ms
            if got is not None and got.crc_ok and got.token_idx == i:
                crc_ok += 1
    finally:
        in_bus.close(unlink=True)
        out_bus.close(unlink=True)

    return {
        "iters": float(iters),
        "e2e_mean_ms": float(np.mean(latencies_ms)),
        "e2e_p50_ms": float(np.percentile(latencies_ms, 50)),
        "e2e_p95_ms": float(np.percentile(latencies_ms, 95)),
        "refine_mean_ms": float(np.mean(refine_only_ms)),
        "refine_p50_ms": float(np.percentile(refine_only_ms, 50)),
        "refine_p95_ms": float(np.percentile(refine_only_ms, 95)),
        "crc_pass_rate": float(crc_ok / iters),
    }


def run_synthetic_benchmark(args: argparse.Namespace) -> dict[str, object]:
    gpu0_before_mib = _gpu0_used_mib()
    device = args.device
    cfg = SolisCoreConfig(platonic_dim=PLATONIC_DIM_256)

    per_seed: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    extra_ablation_per_seed: dict[str, dict[str, dict[str, float]]] = {}
    budgets: dict[str, dict[str, object]] = {}
    latency_report: dict[str, float] = {}
    core_mib = 0.0

    for seed in args.seeds:
        recipient_mem, dark_queries, targets = _make_dark_memory_dataset(
            n_memories=args.n_memories,
            dim=PLATONIC_DIM_256,
            seed=seed,
            device=device,
            phase_bias=args.phase_bias,
            phase_sigma=args.phase_sigma,
            noise_sigma=args.noise_sigma,
        )
        core = SolisCore(cfg).to(device)
        core.imprint_memories(recipient_mem, passes=8)
        core_mib = core.memory_bytes() / (1024 * 1024)

        p_norm = torch.nn.functional.normalize(dark_queries.to(torch.float64), dim=-1, eps=1e-12)
        t_norm = torch.nn.functional.normalize(targets.to(torch.float64), dim=-1, eps=1e-12)
        static_top1_mask = (p_norm @ t_norm.T).argmax(dim=1) == torch.arange(
            targets.shape[0], device=targets.device
        )

        forward_res: dict[str, dict[str, float]] = {}
        for arm in ARMS:
            forward_res[arm] = _eval_arm(arm, core, dark_queries, targets, static_top1_mask)

        reversed_res: dict[str, dict[str, float]] = {}
        for arm in reversed(ARMS):
            reversed_res[arm] = _eval_arm(arm, core, dark_queries, targets, static_top1_mask)

        per_seed[str(seed)] = {"forward": forward_res, "reversed": reversed_res}

        if getattr(args, "include_ablations", False):
            mlp_cfg = SolisCoreConfig(
                platonic_dim=PLATONIC_DIM_256,
                ablation_mode=AblationMode.NO_HOLOGRAPHIC_MLP,
            )
            mlp_core = SolisCore(mlp_cfg).to(device)
            mlp_core.imprint_memories(recipient_mem, passes=8)
            if not budgets:
                budgets = {
                    "full_solis": core.budget_summary(num_steps=8),
                    "polyphase_n3": core.budget_summary(num_steps=8, n_phases=3),
                    "flat_euclidean_ln": SolisCore(
                        SolisCoreConfig(
                            platonic_dim=PLATONIC_DIM_256,
                            ablation_mode=AblationMode.FLAT_EUCLIDEAN_LN,
                        )
                    ).budget_summary(num_steps=8),
                    "matched_mlp": mlp_core.budget_summary(num_steps=8),
                    "static_procrustes": SolisCore(
                        SolisCoreConfig(
                            platonic_dim=PLATONIC_DIM_256,
                            ablation_mode=AblationMode.NO_HOLOGRAPHIC_STATIC,
                        )
                    ).budget_summary(num_steps=0),
                }
            extra_ablation_per_seed[str(seed)] = {
                "ablation_flat_euclidean_ln_k8": _eval_arm(
                    "ablation_flat_euclidean_ln_k8", core, dark_queries, targets, static_top1_mask
                ),
                "ablation_flat_euclidean_ln_k16": _eval_arm(
                    "ablation_flat_euclidean_ln_k16", core, dark_queries, targets, static_top1_mask
                ),
                "ablation_alpha0_k8": _eval_arm(
                    "ablation_alpha0_k8", core, dark_queries, targets, static_top1_mask
                ),
                "ablation_alpha0_k16": _eval_arm(
                    "ablation_alpha0_k16", core, dark_queries, targets, static_top1_mask
                ),
                "ablation_matched_mlp_k8": _eval_arm(
                    "ablation_matched_mlp_k8", mlp_core, dark_queries, targets, static_top1_mask
                ),
                "ablation_matched_mlp_k16": _eval_arm(
                    "ablation_matched_mlp_k16", mlp_core, dark_queries, targets, static_top1_mask
                ),
                "polyphase_n3_k8": _eval_arm(
                    "polyphase_n3_k8", core, dark_queries, targets, static_top1_mask
                ),
                "polyphase_n3_k16": _eval_arm(
                    "polyphase_n3_k16", core, dark_queries, targets, static_top1_mask
                ),
            }

        if not latency_report:
            latency_report = _benchmark_shm_latency(
                core, dark_queries[0], iters=args.latency_iters, num_steps=8
            )

    gpu0_after_mib = _gpu0_used_mib()
    gpu0_delta_mib = gpu0_after_mib - gpu0_before_mib

    # Aggregate means across all seeds & both orders
    agg: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        vals_top1 = []
        vals_cos = []
        vals_rescue = []
        vals_norm = []
        for s_key in per_seed:
            for order in ("forward", "reversed"):
                r = per_seed[s_key][order][arm]
                vals_top1.append(r["top1"])
                vals_cos.append(r["mean_cosine"])
                vals_rescue.append(r["dark_rescue_rate"])
                vals_norm.append(r["max_norm_error"])
        agg[arm] = {
            "top1_mean": float(np.mean(vals_top1)),
            "mean_cosine": float(np.mean(vals_cos)),
            "dark_rescue_rate": float(np.mean(vals_rescue)),
            "max_norm_error": float(np.max(vals_norm)),
        }

    # Strict Phase 1 pass gates (all seeds, both forward and reversed orders)
    mono_cos_all = True
    mono_top1_all = True
    beats_static_cos_all = True
    beats_static_top1_all = True
    beats_gamma0_cos_k8_all = True
    beats_gamma0_cos_k16_all = True
    beats_gamma0_top1_all = True
    norm_ok_all = True
    for s_key in per_seed:
        for order in ("forward", "reversed"):
            res = per_seed[s_key][order]
            if not (res["solis_k1"]["mean_cosine"] < res["solis_k8"]["mean_cosine"] < res["solis_k16"]["mean_cosine"]):
                mono_cos_all = False
            if not (res["solis_k1"]["top1"] < res["solis_k8"]["top1"] < res["solis_k16"]["top1"]):
                mono_top1_all = False
            if not (res["solis_k8"]["mean_cosine"] > res["static_procrustes"]["mean_cosine"]):
                beats_static_cos_all = False
            if not (
                res["solis_k8"]["top1"] > res["static_procrustes"]["top1"]
                and res["solis_k16"]["top1"] > res["static_procrustes"]["top1"]
            ):
                beats_static_top1_all = False
            if not (res["solis_k8"]["mean_cosine"] > res["ablation_gamma0_k8"]["mean_cosine"]):
                beats_gamma0_cos_k8_all = False
            if not (res["solis_k16"]["mean_cosine"] > res["ablation_gamma0_k16"]["mean_cosine"]):
                beats_gamma0_cos_k16_all = False
            if not (
                res["solis_k8"]["top1"] > res["ablation_gamma0_k8"]["top1"]
                and res["solis_k16"]["top1"] > res["ablation_gamma0_k16"]["top1"]
            ):
                beats_gamma0_top1_all = False
            for arm in ARMS:
                if arm != "static_procrustes" and res[arm]["max_norm_error"] >= 1e-6:
                    norm_ok_all = False

    gates = {
        "core_under_50_mib": core_mib < VRAM_BUDGET_MIB,
        "zero_gpu0_vram_delta": abs(gpu0_delta_mib) < 1.0,
        "latency_k8_p50_under_0_5ms": latency_report["e2e_p50_ms"] < 0.5,
        "crc_pass_rate_100pct": latency_report["crc_pass_rate"] == 1.0,
        "unit_sphere_under_1e6": norm_ok_all,
        "monotonic_cosine_k1_k8_k16_all_seeds_orders": mono_cos_all,
        "monotonic_top1_k1_k8_k16_all_seeds_orders": mono_top1_all,
        "beats_static_cosine_all_seeds_orders": beats_static_cos_all,
        "beats_static_top1_all_seeds_orders": beats_static_top1_all,
        "beats_gamma0_cosine_k8_all_seeds_orders": beats_gamma0_cos_k8_all,
        "beats_gamma0_cosine_k16_all_seeds_orders": beats_gamma0_cos_k16_all,
        "beats_gamma0_top1_all_seeds_orders": beats_gamma0_top1_all,
    }
    all_passed = all(gates.values())

    out: dict[str, object] = {
        "mode": "synthetic",
        "device": device,
        "seeds": list(args.seeds),
        "n_memories": args.n_memories,
        "phase_bias": args.phase_bias,
        "phase_sigma": args.phase_sigma,
        "noise_sigma": args.noise_sigma,
        "solis_core_mib": core_mib,
        "gpu0_before_mib": gpu0_before_mib,
        "gpu0_after_mib": gpu0_after_mib,
        "gpu0_delta_mib": gpu0_delta_mib,
        "latency_shm_k8": latency_report,
        "aggregate": agg,
        "per_seed": per_seed,
        "gates": gates,
        "all_gates_passed": all_passed,
    }
    if extra_ablation_per_seed:
        extra_agg: dict[str, dict[str, float]] = {}
        extra_arms = tuple(next(iter(extra_ablation_per_seed.values())).keys())
        for arm in extra_arms:
            extra_agg[arm] = {
                "top1_mean": float(np.mean([extra_ablation_per_seed[s][arm]["top1"] for s in extra_ablation_per_seed])),
                "mean_cosine": float(np.mean([extra_ablation_per_seed[s][arm]["mean_cosine"] for s in extra_ablation_per_seed])),
                "dark_rescue_rate": float(np.mean([extra_ablation_per_seed[s][arm]["dark_rescue_rate"] for s in extra_ablation_per_seed])),
                "max_norm_error": float(np.max([extra_ablation_per_seed[s][arm]["max_norm_error"] for s in extra_ablation_per_seed])),
                "mean_lyapunov": float(np.mean([extra_ablation_per_seed[s][arm]["mean_lyapunov"] for s in extra_ablation_per_seed])),
                "mean_phase_variance": float(np.mean([extra_ablation_per_seed[s][arm]["mean_phase_variance"] for s in extra_ablation_per_seed])),
            }
        out["ablation_budgets"] = budgets
        out["ablation_aggregate"] = extra_agg
        out["ablation_per_seed"] = extra_ablation_per_seed
    return out


def run_live_shm_probe(args: argparse.Namespace) -> dict[str, object]:
    """Attach read-only to an existing ``/dev/shm`` Platonic tap ring and refine latest key."""
    bus = PlatonicShmBus(name=args.shm_name, create=False)
    try:
        frame = bus.read_latest(verify_crc=True)
        if frame is None:
            return {"mode": "live-shm", "shm_name": args.shm_name, "status": "empty_or_invalid"}
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256)).to(args.device)
        res = core.refine_key(frame.to_torch(device=args.device), num_steps=8, track_lyapunov=True)
        return {
            "mode": "live-shm",
            "shm_name": args.shm_name,
            "status": "ok",
            "seq_id": frame.seq_id,
            "token_idx": frame.token_idx,
            "crc_ok": frame.crc_ok,
            "latency_ms": res.latency_ms,
            "max_norm_error": res.trace.overall_max_norm_error if res.trace else 0.0,
        }
    finally:
        bus.close(unlink=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 Dark-Memory Rescue Benchmark")
    parser.add_argument("--mode", choices=["synthetic", "live-shm"], default="synthetic")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    parser.add_argument("--n-memories", type=int, default=48)
    parser.add_argument("--phase-bias", type=float, default=1.35)
    parser.add_argument("--phase-sigma", type=float, default=0.70)
    parser.add_argument("--noise-sigma", type=float, default=0.85)
    parser.add_argument("--latency-iters", type=int, default=500)
    parser.add_argument("--shm-name", type=str, default="strata_platonic_tap")
    parser.add_argument("--include-ablations", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "live-shm":
        report = run_live_shm_probe(args)
        print(json.dumps(report, indent=2))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return 0 if report.get("status") == "ok" else 1

    report = run_synthetic_benchmark(args)
    print(f"SolisCore fp32 footprint: {report['solis_core_mib']:.4f} MiB (budget < {VRAM_BUDGET_MIB} MiB)")
    print(f"GPU 0 VRAM delta: {report['gpu0_delta_mib']:+.2f} MiB")
    lat = report["latency_shm_k8"]
    print(
        f"/dev/shm K=8 latency: e2e p50={lat['e2e_p50_ms']:.3f} ms, p95={lat['e2e_p95_ms']:.3f} ms, "
        f"mean={lat['e2e_mean_ms']:.3f} ms | refine p50={lat['refine_p50_ms']:.3f} ms | "
        f"crc={lat['crc_pass_rate']*100:.1f}%"
    )
    print("\nAggregate across seeds (forward + reversed):")
    print(f"{'Arm':22s} {'Top-1':>8s} {'Cosine':>9s} {'Rescue':>8s} {'max|s|-1':>10s}")
    for arm in ARMS:
        a = report["aggregate"][arm]
        print(
            f"{arm:22s} {a['top1_mean']*100:7.2f}% {a['mean_cosine']:9.4f} "
            f"{a['dark_rescue_rate']*100:7.2f}% {a['max_norm_error']:10.3e}"
        )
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
