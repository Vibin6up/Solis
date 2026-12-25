#!/usr/bin/env python3
"""Phase 5b Experiment 3: High-Load Correlated Continual Memory Stress Test with Auto-Mitosis.

Stress-tests ``solis_auto_mitosis`` vs ``solis_single_channel`` (AlphaEdit+Woodbury)
vs ``naive_hebbian`` vs ``matched_mlp`` at N = 32, 64, 128, and 256 real correlated
``Qwen4-35B-A3B`` Layer-23 episodes in ``C^128`` (256-PC), measuring anchor retention,
episode top-1 recall, channel count, Step-0 equivalence, memory footprint (MiB),
and surgical ``forget`` isolation (unnormalized relative norm).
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
from localrsi.sleep import (
    AutoMitosisConsolidator,
    ShockSource,
    SleepConsolidator,
    SurpriseEvent,
    SurpriseGate,
)
from localrsi.solis import SolisCore, SolisCoreConfig

PREREG_CAPACITY: tuple[dict[str, str], ...] = (
    {
        "id": "M1_auto_mitosis_anchor_retention_all_loads",
        "condition": "solis_auto_mitosis achieves anchor_retention >= 0.999 at all loads N = 32, 64, 128, 256",
    },
    {
        "id": "M2_auto_mitosis_top1_and_beats_single_channel",
        "condition": "solis_auto_mitosis achieves top-1 >= 0.99 at N = 32, 64, 128, 256 and strictly beats solis_single_channel on anchor_retention at N = 128 and N = 256",
    },
    {
        "id": "M3_auto_mitosis_step0_equivalence_and_budget",
        "condition": "step0_max_diff == 0.0 across all spawns/loads, channel_count > 1 by N = 128, and memory_mib < 50.0 at N = 256",
    },
    {
        "id": "M4_auto_mitosis_beats_hebbian_and_mlp_retention",
        "condition": "solis_auto_mitosis strictly beats both naive_hebbian and matched_mlp on anchor_retention at all loads N = 32, 64, 128, 256",
    },
    {
        "id": "C5_surgical_forget_rel_norm_at_n32_n64",
        "condition": "At N = 32 and N = 64, both solis_single_channel and solis_auto_mitosis achieve target_rel_norm_after < 1e-5 and sibling_mean_cos_to_before >= 0.99",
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

        # 1a. Solis single-channel AlphaEdit + Woodbury (sequential batches of 8)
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
        solis_m["channel_count"] = 1
        solis_m["memory_mib"] = round(core.memory_bytes() / (1024.0 * 1024.0), 4)

        # Surgical forget test on episode 0 (direct exact delta-rule unbind on band 2)
        # using unnormalized relative residual norm ||r||_2 / ||v||_2 (Phase 5b C5 fix).
        target_k, target_v = z_ek[0], z_ev[0]
        sib_k, _sib_v = z_ek[1:], z_ev[1:]
        sib_before = core.holographic.read(sib_k, band=2)
        f_b2 = core.holographic.field[2].detach().clone()
        cur_v = f_b2 @ target_k
        f_forgot = f_b2 - torch.outer(cur_v, target_k.conj())
        tgt_after_c = f_forgot @ target_k
        sib_after_c = sib_k @ f_forgot.T
        tgt_rel_norm_after = float(
            (torch.linalg.vector_norm(tgt_after_c) / torch.clamp(torch.linalg.vector_norm(target_v), min=1e-12)).item()
        )
        sib_cos_vals = F.cosine_similarity(
            torch.cat((sib_after_c.real, sib_after_c.imag), dim=-1),
            torch.cat((sib_before.real, sib_before.imag), dim=-1),
        )
        forget_stats = {
            "target_rel_norm_after": tgt_rel_norm_after,
            "target_residual_norm": float(torch.linalg.vector_norm(tgt_after_c).item()),
            "sibling_mean_cos_to_before": float(sib_cos_vals.mean().item()),
            "sibling_min_cos_to_before": float(sib_cos_vals.min().item()),
        }

        # 1b. Solis Auto-Mitosis (routed daughter channels triggered at ~50% free nullspace utilization)
        core_am = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        core_am.holographic.write_batch(z_anc_k, z_anc_v)
        am_anc_base = core_am.holographic.read(z_anc_k, band=2)
        auto_mitosis = AutoMitosisConsolidator(
            core=core_am,
            surprise_gate=SurpriseGate(),
            fast_band=0,
            slow_band=2,
            utilization_threshold=0.50,
            mu=1e-4,
            lam=50.0,
        )
        auto_mitosis.register_protected_keys(anchors_k)
        for start in range(0, n_ep, batch_size):
            end = min(start + batch_size, n_ep)
            for idx in range(start, end):
                auto_mitosis.online_wake_step(
                    SurpriseEvent(
                        event_id=f"cap-am-{n_ep}-{idx}",
                        source=ShockSource.VERIFIER_FAILURE,
                        key=ek[idx],
                        expected_value=ev_vals[idx],
                        domain="capacity_stress",
                    )
                )
            auto_mitosis.consolidate_sleep()

        am_pred = auto_mitosis.read(z_ek)
        am_anc_after = auto_mitosis.read(z_anc_k)
        am_ret = max(
            0.0,
            1.0 - float((torch.linalg.norm(am_anc_after - am_anc_base) / (torch.linalg.norm(am_anc_base) + 1e-12)).item()),
        )
        am_m = _retrieval_and_interference(am_pred, z_ev)
        am_m["anchor_retention"] = am_ret
        am_m["channel_count"] = auto_mitosis.channel_count
        am_m["step0_max_diff"] = auto_mitosis.max_step0_diff
        am_m["memory_mib"] = round(auto_mitosis.memory_mib(), 4)
        am_m["spawn_events"] = list(auto_mitosis.spawn_events)

        # Surgical forget test on Auto-Mitosis (episode 0 inside its owning channel).
        am_sib_before = auto_mitosis.read(sib_k)
        am_fg = auto_mitosis.forget_episode(ek[0])
        am_tgt_after_c = auto_mitosis.read(ek[0])
        am_sib_after_c = auto_mitosis.read(sib_k)
        am_tgt_rel_norm_after = float(
            (torch.linalg.vector_norm(am_tgt_after_c) / torch.clamp(torch.linalg.vector_norm(target_v), min=1e-12)).item()
        )
        am_sib_cos_vals = F.cosine_similarity(
            torch.cat((am_sib_after_c.real, am_sib_after_c.imag), dim=-1),
            torch.cat((am_sib_before.real, am_sib_before.imag), dim=-1),
        )
        am_forget_stats = {
            "channel_id": am_fg["channel_id"],
            "target_rel_norm_after": am_tgt_rel_norm_after,
            "target_residual_norm": float(torch.linalg.vector_norm(am_tgt_after_c).item()),
            "sibling_mean_cos_to_before": float(am_sib_cos_vals.mean().item()),
            "sibling_min_cos_to_before": float(am_sib_cos_vals.min().item()),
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
        hebb_m["memory_mib"] = round((hebb.numel() * hebb.element_size()) / (1024.0 * 1024.0), 4)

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
        mlp_bytes = sum(p.numel() * p.element_size() for p in mlp.parameters())
        mlp_m["memory_mib"] = round(mlp_bytes / (1024.0 * 1024.0), 4)

        results_by_n[str(n_ep)] = {
            "solis_auto_mitosis": am_m,
            "solis_single_channel": solis_m,
            "solis_alphaedit_woodbury": solis_m,  # backwards-compatible alias
            "naive_hebbian": hebb_m,
            "matched_mlp": mlp_m,
            "solis_surgical_forget": forget_stats,
            "solis_auto_mitosis_surgical_forget": am_forget_stats,
        }

    if all(str(k) in results_by_n for k in (32, 64, 128, 256)):
        load_keys = ("32", "64", "128", "256")
        r32, r64, r128, r256 = (results_by_n[k] for k in load_keys)

        m1_ok = all(results_by_n[k]["solis_auto_mitosis"]["anchor_retention"] >= 0.999 for k in load_keys)
        m2_ok = (
            all(results_by_n[k]["solis_auto_mitosis"]["top1"] >= 0.99 for k in load_keys)
            and r128["solis_auto_mitosis"]["anchor_retention"] > r128["solis_single_channel"]["anchor_retention"]
            and r256["solis_auto_mitosis"]["anchor_retention"] > r256["solis_single_channel"]["anchor_retention"]
        )
        m3_ok = (
            all(results_by_n[k]["solis_auto_mitosis"]["step0_max_diff"] == 0.0 for k in load_keys)
            and r128["solis_auto_mitosis"]["channel_count"] > 1
            and r256["solis_auto_mitosis"]["memory_mib"] < 50.0
        )
        m4_ok = all(
            results_by_n[k]["solis_auto_mitosis"]["anchor_retention"] > results_by_n[k]["naive_hebbian"]["anchor_retention"]
            and results_by_n[k]["solis_auto_mitosis"]["anchor_retention"] > results_by_n[k]["matched_mlp"]["anchor_retention"]
            for k in load_keys
        )
        c5_ok = (
            r32["solis_surgical_forget"]["target_rel_norm_after"] < 1e-5
            and r64["solis_surgical_forget"]["target_rel_norm_after"] < 1e-5
            and r32["solis_surgical_forget"]["sibling_mean_cos_to_before"] >= 0.99
            and r64["solis_surgical_forget"]["sibling_mean_cos_to_before"] >= 0.99
            and r32["solis_auto_mitosis_surgical_forget"]["target_rel_norm_after"] < 1e-5
            and r64["solis_auto_mitosis_surgical_forget"]["target_rel_norm_after"] < 1e-5
            and r32["solis_auto_mitosis_surgical_forget"]["sibling_mean_cos_to_before"] >= 0.99
            and r64["solis_auto_mitosis_surgical_forget"]["sibling_mean_cos_to_before"] >= 0.99
        )

        checks = {
            "M1_auto_mitosis_anchor_retention_all_loads": (
                m1_ok,
                " | ".join(
                    f"N={k}:{results_by_n[k]['solis_auto_mitosis']['anchor_retention']*100:.4f}%"
                    for k in load_keys
                ),
            ),
            "M2_auto_mitosis_top1_and_beats_single_channel": (
                m2_ok,
                " | ".join(
                    f"N={k}:am_top1={results_by_n[k]['solis_auto_mitosis']['top1']*100:.1f}%_ret={results_by_n[k]['solis_auto_mitosis']['anchor_retention']*100:.2f}%_vs_sc_ret={results_by_n[k]['solis_single_channel']['anchor_retention']*100:.2f}%"
                    for k in load_keys
                ),
            ),
            "M3_auto_mitosis_step0_equivalence_and_budget": (
                m3_ok,
                f"max_step0={max(results_by_n[k]['solis_auto_mitosis']['step0_max_diff'] for k in load_keys):.1e} | ch@128={r128['solis_auto_mitosis']['channel_count']} ch@256={r256['solis_auto_mitosis']['channel_count']} | mem@256={r256['solis_auto_mitosis']['memory_mib']:.4f} MiB",
            ),
            "M4_auto_mitosis_beats_hebbian_and_mlp_retention": (
                m4_ok,
                " | ".join(
                    f"N={k}:am={results_by_n[k]['solis_auto_mitosis']['anchor_retention']*100:.2f}%>hebb={results_by_n[k]['naive_hebbian']['anchor_retention']*100:.2f}%,mlp={results_by_n[k]['matched_mlp']['anchor_retention']*100:.2f}%"
                    for k in load_keys
                ),
            ),
            "C5_surgical_forget_rel_norm_at_n32_n64": (
                c5_ok,
                f"SC N32 rel={r32['solis_surgical_forget']['target_rel_norm_after']:.2e} sib={r32['solis_surgical_forget']['sibling_mean_cos_to_before']:.4f} "
                f"N64 rel={r64['solis_surgical_forget']['target_rel_norm_after']:.2e} sib={r64['solis_surgical_forget']['sibling_mean_cos_to_before']:.4f} | "
                f"AM N32 rel={r32['solis_auto_mitosis_surgical_forget']['target_rel_norm_after']:.2e} sib={r32['solis_auto_mitosis_surgical_forget']['sibling_mean_cos_to_before']:.4f} "
                f"N64 rel={r64['solis_auto_mitosis_surgical_forget']['target_rel_norm_after']:.2e} sib={r64['solis_auto_mitosis_surgical_forget']['sibling_mean_cos_to_before']:.4f}",
            ),
        }
        preds = [
            {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
            for p in PREREG_CAPACITY
        ]
    else:
        preds = []

    return {
        "phase": "phase5b_mitosis_memory_capacity_stress",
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
    parser = argparse.ArgumentParser(description="Phase 5b Exp 3: Auto-Mitosis Continual Memory Stress Test")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase5b-mitosis-capacity.json"))
    args = parser.parse_args()

    rep = run_capacity_stress(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 5b Exp 3: Real Qwen4-35B Auto-Mitosis Continual Memory Stress ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    cs = rep["real_episode_cosine_stats"]
    print(f"Real L23 pairwise cosine: mean={cs['mean']:.4f} p90={cs['p90']:.4f} max={cs['max']:.4f}")
    for n_s, row in rep["results_by_n"].items():
        am = row["solis_auto_mitosis"]
        s = row["solis_single_channel"]
        h = row["naive_hebbian"]
        m = row["matched_mlp"]
        fg = row["solis_surgical_forget"]
        am_fg = row["solis_auto_mitosis_surgical_forget"]
        print(
            f"  N={int(n_s):3d} | auto_mitosis top1={am['top1']*100:5.1f}% ret={am['anchor_retention']*100:6.2f}% ch={am['channel_count']} mem={am['memory_mib']:.3f}MiB step0={am['step0_max_diff']:.1e} "
            f"| single top1={s['top1']*100:5.1f}% ret={s['anchor_retention']*100:6.2f}% "
            f"| hebb top1={h['top1']*100:5.1f}% ret={h['anchor_retention']*100:6.2f}% "
            f"| mlp top1={m['top1']*100:5.1f}% ret={m['anchor_retention']*100:6.2f}% "
            f"| forget SC(rel={fg['target_rel_norm_after']:.1e}, sib={fg['sibling_mean_cos_to_before']:.4f}) AM(rel={am_fg['target_rel_norm_after']:.1e}, sib={am_fg['sibling_mean_cos_to_before']:.4f})"
        )
    print(f"\nPhase 5b Exp 3 Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
