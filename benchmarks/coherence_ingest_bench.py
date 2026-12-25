#!/usr/bin/env python3
"""Phase 7 Deliverable 2: Scale-Invariant Coherence Capital & Zero-LLM-Pass Ingest Benchmark.

Evaluates ``CoherenceCapitalSettler`` + ``ZeroLLMIngestor`` on real
``Qwen4-35B-A3B`` Layer-19 (local cue) -> Layer-23 (target Platonic space)
sequences through a frozen Procrustes chart (zero Layer-23 forward pass and
zero Procrustes refit during ingestion).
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
    project_to_256pc,
)
from localrsi import PLATONIC_DIM_256
from localrsi.bus import fit_orthogonal_procrustes, retrieval_metrics
from localrsi.solis import (
    CoherenceCapitalSettler,
    ZeroLLMIngestor,
    effective_dimensionality,
)

PREREG_COHERENCE_INGEST: tuple[dict[str, str], ...] = (
    {
        "id": "CI1_scale_invariance_1e6",
        "condition": "Max L2 drift between 1x and 1,000,000x coupling rescale < 1e-12 and frozen anchor drift == 0.0",
    },
    {
        "id": "CI2_effective_dimensionality_healthy",
        "condition": "Settled participation ratio satisfies 8.0 <= d_eff <= 0.85 * min(N, D)",
    },
    {
        "id": "CI3_cpu_latency_under_0_171ms",
        "condition": "CPU single-item settle+ingest p50 <= 0.171 ms and |gpu0_delta_mib| < 1.0",
    },
    {
        "id": "CI4_qwen4_alignment_beats_unaligned",
        "condition": "Zero-LLM-pass coherence_ingest achieves strictly higher real Qwen4-35B L23 top-1 and cosine than unaligned raw L19 cues",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _gpu0_used_mib() -> float:
    if not torch.cuda.is_available():
        return 0.0
    free, total = torch.cuda.mem_get_info(0)
    return float((total - free) / (1024.0 * 1024.0))


def run_coherence_ingest_bench(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    n_cal: int = 120,
    n_eval: int = 128,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_COHERENCE_INGEST)
    gpu0_start = _gpu0_used_mib()

    data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l19_all = data["seq_layers"][19]
    l23_all = data["seq_layers"][23]

    perm = torch.randperm(l23_all.shape[0], generator=torch.Generator().manual_seed(seed))
    cal_idx = perm[:n_cal]
    eval_idx = perm[n_cal : n_cal + n_eval]

    mu19, b19, _ = fit_platonic_256_pca(l19_all[cal_idx], rank=PLATONIC_DIM_256)
    mu23, b23, _ = fit_platonic_256_pca(l23_all[cal_idx], rank=PLATONIC_DIM_256)

    cal_l19 = project_to_256pc(l19_all[cal_idx], mu19, b19)
    cal_l23 = project_to_256pc(l23_all[cal_idx], mu23, b23)
    eval_l19 = project_to_256pc(l19_all[eval_idx], mu19, b19)
    eval_l23 = project_to_256pc(l23_all[eval_idx], mu23, b23)

    # Fit frozen Procrustes chart ONCE on calibration anchors (never refit per ingest).
    chart = fit_orthogonal_procrustes(cal_l19, cal_l23)
    r_proc = chart.rotation.to(torch.float64).cpu().numpy()

    settler = CoherenceCapitalSettler(anchors=cal_l19, beta=2.5, lr=0.25, steps=8)
    anchors_before = settler.anchors.copy()
    ingestor = ZeroLLMIngestor(settler=settler, procrustes_map=r_proc, target_scale=float(PLATONIC_DIM_256) ** 0.5)

    # (a) Scale invariance under 1x vs 1,000,000x coupling rescale
    rng = np.random.default_rng(seed)
    w_base = rng.uniform(0.05, 5.0, size=n_cal)
    w_scaled = w_base * 1_000_000.0
    max_scale_drift = 0.0
    for i in range(min(32, eval_l19.shape[0])):
        x1 = settler.settle_one(eval_l19[i], couplings=w_base)
        x2 = settler.settle_one(eval_l19[i], couplings=w_scaled)
        drift = float(np.linalg.norm(x1 - x2))
        if drift > max_scale_drift:
            max_scale_drift = drift
    anchor_drift = float(np.max(np.abs(settler.anchors - anchors_before)))

    # (b) & (c) Batch ingestion latency & effective dimensionality on held-out real sequences
    eval_np = eval_l19.to(torch.float64).numpy()
    anchors_n = settler.anchors
    mapped_vecs = np.empty((eval_np.shape[0], PLATONIC_DIM_256), dtype=np.float32)
    lat_ms = np.empty(eval_np.shape[0], dtype=np.float64)
    # Warm-up
    for i in range(10):
        sim = anchors_n @ (eval_np[i] / max(float(np.linalg.norm(eval_np[i])), 1e-12))
        c = np.exp(2.5 * (sim - float(sim.max())))
        ingestor.ingest_vec(eval_np[i], couplings=c)
    for i in range(eval_np.shape[0]):
        v_raw = eval_np[i]
        v_hat = v_raw / max(float(np.linalg.norm(v_raw)), 1e-12)
        sim = anchors_n @ v_hat
        c = np.exp(2.5 * (sim - float(sim.max())))
        mapped, dt_ms = ingestor.ingest_vec(v_raw, couplings=c)
        mapped_vecs[i] = mapped
        lat_ms[i] = dt_ms

    settled_batch = settler.settle_batch(eval_l19)
    d_eff_raw = effective_dimensionality(eval_l19)
    d_eff_settled = effective_dimensionality(settled_batch)
    d_eff_mapped = effective_dimensionality(mapped_vecs)

    # (d) Real Qwen4-35B L23 retrieval alignment comparison
    unaligned_m = retrieval_metrics(eval_l19, eval_l23)
    direct_proc_eval = (eval_l19.to(torch.float64) @ torch.from_numpy(r_proc)).to(torch.float32)
    direct_proc_m = retrieval_metrics(direct_proc_eval, eval_l23)
    coherence_m = retrieval_metrics(torch.from_numpy(mapped_vecs), eval_l23)

    gpu0_delta_mib = _gpu0_used_mib() - gpu0_start
    p50_ms = float(np.percentile(lat_ms, 50))
    p95_ms = float(np.percentile(lat_ms, 95))
    p99_ms = float(np.percentile(lat_ms, 99))

    d_eff_cap = 0.85 * min(eval_l19.shape[0], PLATONIC_DIM_256)
    ci1_ok = max_scale_drift < 1e-12 and anchor_drift == 0.0
    ci2_ok = 8.0 <= d_eff_settled <= d_eff_cap
    ci3_ok = p50_ms <= 0.171 and abs(gpu0_delta_mib) < 1.0
    ci4_ok = (
        coherence_m["top1"] > unaligned_m["top1"]
        and coherence_m["mean_cosine"] > unaligned_m["mean_cosine"]
    )

    # Explicit verdict: ADOPT_DEFAULT only if it beats direct frozen Procrustes too;
    # otherwise KEEP_OPT_IN_ONLY (if useful zero-LLM ingest) or CUT.
    if ci1_ok and ci2_ok and ci4_ok and coherence_m["top1"] > direct_proc_m["top1"]:
        verdict = "ADOPT_DEFAULT"
    elif ci1_ok and ci2_ok and ci4_ok:
        verdict = "KEEP_OPT_IN_ONLY"
    else:
        verdict = "CUT"

    checks = {
        "CI1_scale_invariance_1e6": (
            ci1_ok,
            f"max_drift_1e6={max_scale_drift:.3e} anchor_drift={anchor_drift:.1e}",
        ),
        "CI2_effective_dimensionality_healthy": (
            ci2_ok,
            f"d_eff_raw={d_eff_raw:.2f} d_eff_settled={d_eff_settled:.2f} d_eff_mapped={d_eff_mapped:.2f} (bounds [8.0, {d_eff_cap:.1f}])",
        ),
        "CI3_cpu_latency_under_0_171ms": (
            ci3_ok,
            f"p50={p50_ms:.4f}ms p95={p95_ms:.4f}ms p99={p99_ms:.4f}ms gpu0_delta={gpu0_delta_mib:+.2f}MiB",
        ),
        "CI4_qwen4_alignment_beats_unaligned": (
            ci4_ok,
            f"coherence top1={coherence_m['top1']*100:.1f}% cos={coherence_m['mean_cosine']:.4f} vs unaligned top1={unaligned_m['top1']*100:.1f}% cos={unaligned_m['mean_cosine']:.4f} | direct_procrustes top1={direct_proc_m['top1']*100:.1f}% cos={direct_proc_m['mean_cosine']:.4f}",
        ),
    }
    preds = [
        {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
        for p in PREREG_COHERENCE_INGEST
    ]

    return {
        "phase": "phase7_coherence_capital_ingest",
        "data_source": data["source_path"],
        "preregistration_sha256": prereg_sha,
        "n_cal_anchors": int(n_cal),
        "n_eval": int(eval_l19.shape[0]),
        "max_scale_drift_1e6": max_scale_drift,
        "anchor_drift": anchor_drift,
        "effective_dimensionality": {
            "raw_l19": d_eff_raw,
            "settled_coherence": d_eff_settled,
            "mapped_l23": d_eff_mapped,
        },
        "latency_ms": {"p50": p50_ms, "p95": p95_ms, "p99": p99_ms},
        "gpu0_delta_mib": round(gpu0_delta_mib, 4),
        "retrieval": {
            "unaligned_l19": unaligned_m,
            "direct_frozen_procrustes": direct_proc_m,
            "coherence_capital_ingest": coherence_m,
        },
        "verdict": verdict,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7: Coherence Capital & zero-LLM ingest bench")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase7-coherence-ingest.json"))
    args = parser.parse_args()

    rep = run_coherence_ingest_bench(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 7 D2: Coherence Capital & Zero-LLM Ingest ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    print(f"Scale drift (1x vs 1e6x): {rep['max_scale_drift_1e6']:.3e} | anchor_drift: {rep['anchor_drift']:.1e}")
    print(f"d_eff: raw={rep['effective_dimensionality']['raw_l19']:.2f} settled={rep['effective_dimensionality']['settled_coherence']:.2f}")
    print(f"Latency: p50={rep['latency_ms']['p50']:.4f}ms p95={rep['latency_ms']['p95']:.4f}ms p99={rep['latency_ms']['p99']:.4f}ms | GPU0={rep['gpu0_delta_mib']:+.2f}MiB")
    for name, m in rep["retrieval"].items():
        print(f"  {name:26s} | top1={m['top1']*100:5.1f}% cos={m['mean_cosine']:.4f}")
    print(f">>> VERDICT: {rep['verdict']} <<<")
    print(f"Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
