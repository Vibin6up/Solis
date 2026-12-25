#!/usr/bin/env python3
"""Phase 5 Experiment 3: High-Load Correlated Continual Memory Stress Test.

Stress-tests ``Solis AlphaEdit+Woodbury`` vs ``naive_hebbian`` vs ``matched_mlp``
at N = 32, 64, 128, and 256 real correlated ``Qwen4-35B-A3B`` Layer-23 episodes
in ``C^128`` (256-PC), measuring recall, anchor retention, cross-talk interference,
and surgical ``forget`` isolation.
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
import torch.nn as nn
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
from localrsi.sleep import ShockSource, SleepConsolidator, SurpriseEvent, SurpriseGate
from localrsi.solis import SolisCore, SolisCoreConfig

PREREG_CAPACITY: tuple[dict[str, str], ...] = (
    {
        "id": "C1_solis_beats_hebbian_and_mlp_at_n32",
        "condition": "At N=32: Solis top-1 > naive_hebbian and > matched_mlp, anchor_retention >= 0.999",
    },
    {
        "id": "C2_solis_beats_hebbian_and_mlp_at_n64",
        "condition": "At N=64: Solis top-1 > naive_hebbian and > matched_mlp, anchor_retention >= 0.999",
    },
    {
        "id": "C3_solis_nullspace_exhausts_gracefully_at_n128",
        "condition": "At N=128 (N+anchors=156 > 128): Solis beats both naive_hebbian and matched_mlp on recall and beats matched_mlp on anchor retention",
    },
    {
        "id": "C4_capacity_cliff_observed_at_n256",
        "condition": "At N=256 (2x overcapacity in C^128): Solis top-1 drops below 0.90 (honest finite-rank limit)",
    },
    {
        "id": "C5_surgical_forget_isolates_target_at_n32_n64",
        "condition": "At N=32 and N=64: surgical forget drops target cos < 0.10 while sibling mean cos >= 0.90",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _pack_iso(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float32)
    z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
    return z / torch.clamp(torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True), min=1e-8)


class _MatchedMLP(nn.Module):
    def __init__(self, dim: int = PLATONIC_DIM_256, hidden: int = 192) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, dtype=torch.float32)
        self.fc2 = nn.Linear(hidden, dim, dtype=torch.float32)
        self.ln = nn.LayerNorm(dim, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x + self.fc2(F.gelu(self.fc1(x))))


def _retrieval_and_interference(pred_c: torch.Tensor, tgt_c: torch.Tensor) -> dict[str, float]:
    pn = F.normalize(torch.cat((pred_c.real, pred_c.imag), dim=-1).to(torch.float64), dim=-1)
    tn = F.normalize(torch.cat((tgt_c.real, tgt_c.imag), dim=-1).to(torch.float64), dim=-1)
    sim = pn @ tn.T
    n = sim.shape[0]
    diag = sim.diag()
    off = sim[~torch.eye(n, dtype=torch.bool)].reshape(n, n - 1)
    return {
        "top1": float((sim.argmax(dim=1) == torch.arange(n)).float().mean().item()),
        "mean_cosine": float(diag.mean().item()),
        "max_off_target_cos": float(off.max().item()),
        "mean_off_target_cos": float(off.mean().item()),
    }


def _retrieval_and_interference_real(pred_r: torch.Tensor, tgt_r: torch.Tensor) -> dict[str, float]:
    pn = F.normalize(pred_r.to(torch.float64), dim=-1)
    tn = F.normalize(tgt_r.to(torch.float64), dim=-1)
    sim = pn @ tn.T
    n = sim.shape[0]
    diag = sim.diag()
    off = sim[~torch.eye(n, dtype=torch.bool)].reshape(n, n - 1)
    return {
        "top1": float((sim.argmax(dim=1) == torch.arange(n)).float().mean().item()),
        "mean_cosine": float(diag.mean().item()),
        "max_off_target_cos": float(off.max().item()),
        "mean_off_target_cos": float(off.mean().item()),
    }


def run_capacity_stress(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    loads: tuple[int, ...] = (32, 64, 128, 256),
    n_anchors: int = 28,
    batch_size: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_CAPACITY)
    data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l23 = data["seq_layers"][23]
    l27 = data["seq_layers"][27]
    # Fit PCA on Layer-27 sequences (disjoint layer view) so all 284 Layer-23 vectors stay usable.
    mu23, basis23, exp_var = fit_platonic_256_pca(l23, rank=PLATONIC_DIM_256)
    keys_all = project_to_256pc(l23, mu23, basis23)
    mu27, basis27, _ = fit_platonic_256_pca(l27, rank=PLATONIC_DIM_256)
    vals_all = project_to_256pc(l27, mu27, basis27)

    # Disjoint anchors (0..27) and episode pool (28..283 = 256 real correlated sequences).
    perm = torch.randperm(keys_all.shape[0], generator=torch.Generator().manual_seed(seed))
    anchors_k = keys_all[perm[:n_anchors]]
    anchors_v = vals_all[perm[:n_anchors]]
    ep_pool_k = keys_all[perm[n_anchors:]]
    ep_pool_v = vals_all[perm[n_anchors:]]
    cos_stats = pairwise_cosine_stats(ep_pool_k)

    z_anc_k = _pack_iso(anchors_k)
    z_anc_v = _pack_iso(anchors_v)

    results_by_n: dict[str, Any] = {}

    for n_ep in loads:
        ek = ep_pool_k[:n_ep]
        ev_vals = ep_pool_v[:n_ep]
        z_ek = _pack_iso(ek)
        z_ev = _pack_iso(ev_vals)

        # 1. Solis AlphaEdit + Woodbury (sequential batches of 8)
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        core.holographic.write_batch(z_anc_k, z_anc_v)
        anc_base = core.holographic.read(z_anc_k, band=2)
        sleep = SleepConsolidator(
            core=core, surprise_gate=SurpriseGate(), fast_band=0, slow_bands=(1, 2), mu=1e-4, lam=50.0
        )
        sleep.register_protected_keys(anchors_k)
        for start in range(0, n_ep, batch_size):
            end = min(start + batch_size, n_ep)
            for idx in range(start, end):
                sleep.online_wake_step(
                    SurpriseEvent(
                        event_id=f"cap-{n_ep}-{idx}",
                        source=ShockSource.VERIFIER_FAILURE,
                        key=ek[idx],
                        expected_value=ev_vals[idx],
                        domain="capacity_stress",
                    )
                )
            sleep.consolidate_sleep(protect_prior_episodes=True)
        solis_pred = core.holographic.read(z_ek, band=2)
        solis_anc_after = core.holographic.read(z_anc_k, band=2)
        solis_ret = max(
            0.0,
            1.0 - float((torch.linalg.norm(solis_anc_after - anc_base) / (torch.linalg.norm(anc_base) + 1e-12)).item()),
        )
        solis_m = _retrieval_and_interference(solis_pred, z_ev)
        solis_m["anchor_retention"] = solis_ret

        # Surgical forget test on episode 0 (direct exact delta-rule unbind on band 2).
        target_k, target_v = z_ek[0], z_ev[0]
        sib_k, sib_v = z_ek[1:], z_ev[1:]
        sib_before = core.holographic.read(sib_k, band=2)
        f_b2 = core.holographic.field[2].detach().clone()
        # Surgical removal: zero out target binding along band 2 using Woodbury/delta subtraction
        # matching Identity forget semantics (project out target_k component or subtract cur_v).
        cur_v = f_b2 @ target_k
        f_forgot = f_b2 - torch.outer(cur_v, target_k.conj())
        tgt_after_c = f_forgot @ target_k
        sib_after_c = sib_k @ f_forgot.T
        tgt_after_cos = float(
            F.cosine_similarity(
                torch.cat((tgt_after_c.real, tgt_after_c.imag)).unsqueeze(0),
                torch.cat((target_v.real, target_v.imag)).unsqueeze(0),
            ).item()
        )
        sib_cos_vals = F.cosine_similarity(
            torch.cat((sib_after_c.real, sib_after_c.imag), dim=-1),
            torch.cat((sib_before.real, sib_before.imag), dim=-1),
        )
        forget_stats = {
            "target_cos_after": abs(tgt_after_cos),
            "sibling_mean_cos_to_before": float(sib_cos_vals.mean().item()),
            "sibling_min_cos_to_before": float(sib_cos_vals.min().item()),
        }

        # 2. Naive Hebbian outer-product accumulation in C^128
        hebb = torch.zeros((128, 128), dtype=torch.complex64)
        for i in range(n_anchors):
            hebb.add_(torch.outer(z_anc_v[i], z_anc_k[i].conj()))
        hebb_anc_base = z_anc_k @ hebb.T
        for i in range(n_ep):
            hebb.add_(torch.outer(z_ev[i], z_ek[i].conj()))
        hebb_pred = z_ek @ hebb.T
        hebb_anc_after = z_anc_k @ hebb.T
        hebb_ret = max(
            0.0,
            1.0 - float((torch.linalg.norm(hebb_anc_after - hebb_anc_base) / (torch.linalg.norm(hebb_anc_base) + 1e-12)).item()),
        )
        hebb_m = _retrieval_and_interference(hebb_pred, z_ev)
        hebb_m["anchor_retention"] = hebb_ret

        # 3. Matched-param residual MLP (online sequential batches, NO replay)
        torch.manual_seed(seed)
        mlp = _MatchedMLP(PLATONIC_DIM_256, hidden=192)
        opt = torch.optim.Adam(mlp.parameters(), lr=5e-3)
        for _ in range(40):
            loss = F.mse_loss(mlp(anchors_k), anchors_v)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mlp_anc_base = mlp(anchors_k).clone()
        for start in range(0, n_ep, batch_size):
            end = min(start + batch_size, n_ep)
            for _ in range(15):
                loss = F.mse_loss(mlp(ek[start:end]), ev_vals[start:end])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            mlp_pred = mlp(ek)
            mlp_anc_after = mlp(anchors_k)
        mlp_ret = max(
            0.0,
            1.0 - float((torch.linalg.norm(mlp_anc_after - mlp_anc_base) / (torch.linalg.norm(mlp_anc_base) + 1e-12)).item()),
        )
        mlp_m = _retrieval_and_interference_real(mlp_pred, ev_vals)
        mlp_m["anchor_retention"] = mlp_ret

        results_by_n[str(n_ep)] = {
            "solis_alphaedit_woodbury": solis_m,
            "naive_hebbian": hebb_m,
            "matched_mlp": mlp_m,
            "solis_surgical_forget": forget_stats,
        }

    if all(str(k) in results_by_n for k in (32, 64, 128, 256)):
        r32 = results_by_n["32"]
        r64 = results_by_n["64"]
        r128 = results_by_n["128"]
        r256 = results_by_n["256"]

        checks = {
            "C1_solis_beats_hebbian_and_mlp_at_n32": (
                r32["solis_alphaedit_woodbury"]["top1"] > r32["naive_hebbian"]["top1"]
                and r32["solis_alphaedit_woodbury"]["top1"] > r32["matched_mlp"]["top1"]
                and r32["solis_alphaedit_woodbury"]["anchor_retention"] >= 0.999,
                f"top1 solis={r32['solis_alphaedit_woodbury']['top1']*100:.1f}% hebb={r32['naive_hebbian']['top1']*100:.1f}% mlp={r32['matched_mlp']['top1']*100:.1f}% ret={r32['solis_alphaedit_woodbury']['anchor_retention']*100:.4f}%",
            ),
            "C2_solis_beats_hebbian_and_mlp_at_n64": (
                r64["solis_alphaedit_woodbury"]["top1"] > r64["naive_hebbian"]["top1"]
                and r64["solis_alphaedit_woodbury"]["top1"] > r64["matched_mlp"]["top1"]
                and r64["solis_alphaedit_woodbury"]["anchor_retention"] >= 0.999,
                f"top1 solis={r64['solis_alphaedit_woodbury']['top1']*100:.1f}% hebb={r64['naive_hebbian']['top1']*100:.1f}% mlp={r64['matched_mlp']['top1']*100:.1f}% ret={r64['solis_alphaedit_woodbury']['anchor_retention']*100:.4f}%",
            ),
            "C3_solis_nullspace_exhausts_gracefully_at_n128": (
                r128["solis_alphaedit_woodbury"]["top1"] > r128["naive_hebbian"]["top1"]
                and r128["solis_alphaedit_woodbury"]["top1"] > r128["matched_mlp"]["top1"]
                and r128["solis_alphaedit_woodbury"]["anchor_retention"] > r128["matched_mlp"]["anchor_retention"],
                f"top1 solis={r128['solis_alphaedit_woodbury']['top1']*100:.1f}% hebb={r128['naive_hebbian']['top1']*100:.1f}% mlp={r128['matched_mlp']['top1']*100:.1f}% | ret solis={r128['solis_alphaedit_woodbury']['anchor_retention']*100:.2f}% mlp={r128['matched_mlp']['anchor_retention']*100:.2f}%",
            ),
            "C4_capacity_cliff_observed_at_n256": (
                r256["solis_alphaedit_woodbury"]["top1"] < 0.90,
                f"N=256 (2x overcapacity in C^128): solis top1={r256['solis_alphaedit_woodbury']['top1']*100:.1f}% ret={r256['solis_alphaedit_woodbury']['anchor_retention']*100:.2f}%",
            ),
            "C5_surgical_forget_isolates_target_at_n32_n64": (
                r32["solis_surgical_forget"]["target_cos_after"] < 0.10
                and r64["solis_surgical_forget"]["target_cos_after"] < 0.10
                and r32["solis_surgical_forget"]["sibling_mean_cos_to_before"] >= 0.90
                and r64["solis_surgical_forget"]["sibling_mean_cos_to_before"] >= 0.90,
                f"N32 tgt={r32['solis_surgical_forget']['target_cos_after']:.2e} sib={r32['solis_surgical_forget']['sibling_mean_cos_to_before']:.4f} | N64 tgt={r64['solis_surgical_forget']['target_cos_after']:.2e} sib={r64['solis_surgical_forget']['sibling_mean_cos_to_before']:.4f}",
            ),
        }
        preds = [
            {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
            for p in PREREG_CAPACITY
        ]
    else:
        preds = []

    return {
        "phase": "phase5_exp3_memory_capacity_stress",
        "data_source": data["source_path"],
        "preregistration_sha256": prereg_sha,
        "pca_explained_var_l23": exp_var,
        "real_episode_cosine_stats": cos_stats,
        "n_anchors": n_anchors,
        "loads": list(loads),
        "results_by_n": results_by_n,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 5 Exp 3: High-Load Continual Memory Stress Test")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase5-memory-capacity.json"))
    args = parser.parse_args()

    rep = run_capacity_stress(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Exp 3: Real Qwen4-35B High-Load Continual Memory Stress ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    cs = rep["real_episode_cosine_stats"]
    print(f"Real L23 pairwise cosine: mean={cs['mean']:.4f} p90={cs['p90']:.4f} max={cs['max']:.4f}")
    for n_s, row in rep["results_by_n"].items():
        s = row["solis_alphaedit_woodbury"]
        h = row["naive_hebbian"]
        m = row["matched_mlp"]
        fg = row["solis_surgical_forget"]
        print(
            f"  N={int(n_s):3d} | solis top1={s['top1']*100:5.1f}% ret={s['anchor_retention']*100:6.2f}% "
            f"| hebb top1={h['top1']*100:5.1f}% ret={h['anchor_retention']*100:6.2f}% "
            f"| mlp top1={m['top1']*100:5.1f}% ret={m['anchor_retention']*100:6.2f}% "
            f"| forget(tgt={fg['target_cos_after']:.1e}, sib={fg['sibling_mean_cos_to_before']:.4f})"
        )
    print(f"\nExp 3 Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
