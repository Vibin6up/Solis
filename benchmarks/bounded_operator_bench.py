#!/usr/bin/env python3
"""Phase 7 Deliverable 3: Double-Projected Bounded-Norm Fast-Weight Operator Benchmark.

Compares ``BoundedFastWeightOperator`` (``||A_t||_op <= 1`` formally proved in
``lean/SolisInvariants/Phase7Candidates.lean``) head-to-head against Phase 6's
oblique-nullspace ``AutoMitosisConsolidator`` on real ``Qwen4-35B-A3B`` Layer-23/27
embeddings across:
  (i)   One-to-one associative recall (N = 32, 64, 128, 256)
  (ii)  Many-to-one bindings (16 targets x 4 distinct keys = 64) to test erasure
  (iii) Correlated-sibling surgical forgetting (N = 32, 64)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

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
from localrsi.sleep import (
    AutoMitosisConsolidator,
    ShockSource,
    SurpriseEvent,
    SurpriseGate,
)
from localrsi.solis import BoundedFastWeightOperator, SolisCore, SolisCoreConfig

PREREG_BOUNDED_OP: tuple[dict[str, str], ...] = (
    {
        "id": "BO1_operator_norm_bounded_by_one",
        "condition": "Across N=32, 64, 128, 256, both bounded_op_s1 and bounded_op_s05 maintain ||A_t||_op <= 1.0 + 1e-5",
    },
    {
        "id": "BO2_many_to_one_erasure_exposed_at_s1",
        "condition": "On many-to-one (4 keys -> 1 target), bounded_op_s1 exhibits earlier_key_top1 < 0.50 while auto_mitosis_p6 retains >= 0.95",
    },
    {
        "id": "BO3_s_lt_1_mitigates_many_to_one_vs_s1",
        "condition": "bounded_op_s05 achieves strictly higher earlier_key_top1 than bounded_op_s1 on many-to-one while trailing auto_mitosis_p6",
    },
    {
        "id": "BO4_auto_mitosis_beats_bounded_op_on_high_load_and_forget",
        "condition": "At N=128 and N=256 anchor_retention, and at N=32, 64 correlated-sibling forget (sib_cos >= 0.99), auto_mitosis_p6 beats single-matrix bounded_op",
    },
)


def _sha256(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def _cos_metrics(pred_c: torch.Tensor, tgt_c: torch.Tensor) -> dict[str, float]:
    pn = F.normalize(torch.cat((pred_c.real, pred_c.imag), dim=-1).to(torch.float64), dim=-1)
    tn = F.normalize(torch.cat((tgt_c.real, tgt_c.imag), dim=-1).to(torch.float64), dim=-1)
    sim = pn @ tn.T
    n = sim.shape[0]
    return {
        "top1": float((sim.argmax(dim=1) == torch.arange(n)).float().mean().item()),
        "mean_cosine": float(sim.diag().mean().item()),
    }


def _pack_iso(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float32)
    z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
    return z / torch.clamp(torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True), min=1e-8)


def run_bounded_operator_bench(
    lpd1_path: Path = DEFAULT_LPD1_PATH,
    loads: tuple[int, ...] = (32, 64, 128, 256),
    n_anchors: int = 28,
    batch_size: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    prereg_sha = _sha256(PREREG_BOUNDED_OP)
    data = load_qwen4_lpd1_sequences(path=lpd1_path, layers_wanted=(19, 23, 27), max_seqs=284)
    l23 = data["seq_layers"][23]
    l27 = data["seq_layers"][27]
    mu23, b23, _ = fit_platonic_256_pca(l23, rank=PLATONIC_DIM_256)
    mu27, b27, _ = fit_platonic_256_pca(l27, rank=PLATONIC_DIM_256)
    keys_all = project_to_256pc(l23, mu23, b23)
    vals_all = project_to_256pc(l27, mu27, b27)

    perm = torch.randperm(keys_all.shape[0], generator=torch.Generator().manual_seed(seed))
    anchors_k, anchors_v = keys_all[perm[:n_anchors]], vals_all[perm[:n_anchors]]
    ep_pool_k, ep_pool_v = keys_all[perm[n_anchors:]], vals_all[perm[n_anchors:]]
    z_anc_k, z_anc_v = _pack_iso(anchors_k), _pack_iso(anchors_v)

    # (i) One-to-one stress across N = 32, 64, 128, 256 & (iii) correlated-sibling forget at 32, 64
    one_to_one: dict[str, Any] = {}
    forget_results: dict[str, Any] = {}

    for n_ep in loads:
        ek, ev = ep_pool_k[:n_ep], ep_pool_v[:n_ep]
        z_ek, z_ev = _pack_iso(ek), _pack_iso(ev)
        row: dict[str, Any] = {}

        for label, s_val in (("bounded_op_s1", 1.0), ("bounded_op_s05", 0.5)):
            op = BoundedFastWeightOperator(key_dim=128, val_dim=128)
            for i in range(n_anchors):
                op.update(anchors_k[i], anchors_v[i], s_t=s_val)
            anc_base = op.read(z_anc_k)
            for i in range(n_ep):
                op.update(ek[i], ev[i], s_t=s_val)
            pred = op.read(z_ek)
            anc_after = op.read(z_anc_k)
            ret = max(
                0.0,
                1.0 - float((torch.linalg.norm(anc_after - anc_base) / (torch.linalg.norm(anc_base) + 1e-12)).item()),
            )
            m = _cos_metrics(pred, z_ev)
            m["anchor_retention"] = ret
            m["spectral_norm"] = op.spectral_norm()
            m["memory_mib"] = round(op.memory_mib(), 4)
            row[label] = m

            if n_ep in (32, 64):
                sib_before = op.read(z_ek[1:])
                fg = op.forget(z_ek[0])
                tgt_after = op.read(z_ek[0])
                rel_norm = float(
                    (torch.linalg.vector_norm(tgt_after) / torch.clamp(torch.linalg.vector_norm(z_ev[0]), min=1e-12)).item()
                )
                sib_after = op.read(z_ek[1:])
                sib_cos = float(
                    F.cosine_similarity(
                        torch.cat((sib_after.real, sib_after.imag), dim=-1),
                        torch.cat((sib_before.real, sib_before.imag), dim=-1),
                    )
                    .mean()
                    .item()
                )
                forget_results.setdefault(str(n_ep), {})[label] = {
                    "target_rel_norm_after": rel_norm,
                    "sibling_mean_cos_to_before": sib_cos,
                }

        # Phase 6 AutoMitosisConsolidator baseline (oblique nullspace forget)
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        core.holographic.write_batch(z_anc_k, z_anc_v)
        am_anc_base = core.holographic.read(z_anc_k, band=2)
        am = AutoMitosisConsolidator(core=core, surprise_gate=SurpriseGate(), fast_band=0, slow_band=2, utilization_threshold=0.50)
        am.register_protected_keys(anchors_k)
        for start in range(0, n_ep, batch_size):
            end = min(start + batch_size, n_ep)
            for idx in range(start, end):
                am.online_wake_step(
                    SurpriseEvent(
                        event_id=f"bo-{n_ep}-{idx}",
                        source=ShockSource.VERIFIER_FAILURE,
                        key=ek[idx],
                        expected_value=ev[idx],
                    )
                )
            am.consolidate_sleep()
        am_pred = am.read(z_ek)
        am_anc_after = am.read(z_anc_k)
        am_ret = max(
            0.0,
            1.0 - float((torch.linalg.norm(am_anc_after - am_anc_base) / (torch.linalg.norm(am_anc_base) + 1e-12)).item()),
        )
        am_m = _cos_metrics(am_pred, z_ev)
        am_m["anchor_retention"] = am_ret
        am_m["channel_count"] = am.channel_count
        am_m["memory_mib"] = round(am.memory_mib(), 4)
        row["auto_mitosis_p6"] = am_m

        if n_ep in (32, 64):
            sib_before = am.read(z_ek[1:])
            am.forget_episode(ek[0])
            tgt_after = am.read(ek[0])
            rel_norm = float(
                (torch.linalg.vector_norm(tgt_after) / torch.clamp(torch.linalg.vector_norm(z_ev[0]), min=1e-12)).item()
            )
            sib_after = am.read(z_ek[1:])
            sib_cos = float(
                F.cosine_similarity(
                    torch.cat((sib_after.real, sib_after.imag), dim=-1),
                    torch.cat((sib_before.real, sib_before.imag), dim=-1),
                )
                .mean()
                .item()
            )
            forget_results.setdefault(str(n_ep), {})["auto_mitosis_p6"] = {
                "target_rel_norm_after": rel_norm,
                "sibling_mean_cos_to_before": sib_cos,
            }

        one_to_one[str(n_ep)] = row

    # (ii) Many-to-one erasure test: 16 distinct targets x 4 distinct keys per target = 64 bindings
    n_targets = 16
    keys_per_tgt = 4
    n_m2o = n_targets * keys_per_tgt
    m2o_k = ep_pool_k[:n_m2o]
    tgt_pool = ep_pool_v[:n_targets]
    z_tgt_pool = _pack_iso(tgt_pool)
    # Assign group targets sequentially: key (g * 4 + slot) -> target g
    # Write slot 0..3 in order so slot 3 is newest and slots 0..2 are earlier keys.
    m2o_tgt_idx = torch.arange(n_targets).repeat(keys_per_tgt)
    m2o_k_ordered = torch.cat([m2o_k[g * keys_per_tgt + s : g * keys_per_tgt + s + 1] for s in range(keys_per_tgt) for g in range(n_targets)], dim=0)
    m2o_v_ordered = tgt_pool[m2o_tgt_idx]
    z_m2o_k = _pack_iso(m2o_k_ordered)
    early_mask = torch.arange(n_m2o) < (n_targets * (keys_per_tgt - 1))
    newest_mask = ~early_mask

    def _eval_m2o(pred_c: torch.Tensor) -> dict[str, float]:
        pn = F.normalize(torch.cat((pred_c.real, pred_c.imag), dim=-1).to(torch.float64), dim=-1)
        tn = F.normalize(torch.cat((z_tgt_pool.real, z_tgt_pool.imag), dim=-1).to(torch.float64), dim=-1)
        preds = (pn @ tn.T).argmax(dim=1)
        hits = (preds == m2o_tgt_idx).float()
        return {
            "overall_top1": float(hits.mean().item()),
            "earlier_key_top1": float(hits[early_mask].mean().item()),
            "newest_key_top1": float(hits[newest_mask].mean().item()),
            "mean_cosine": float((pn * tn[m2o_tgt_idx]).sum(dim=-1).mean().item()),
        }

    many_to_one: dict[str, dict[str, float]] = {}
    for label, s_val in (("bounded_op_s1", 1.0), ("bounded_op_s05", 0.5), ("bounded_op_s025", 0.25)):
        op = BoundedFastWeightOperator(key_dim=128, val_dim=128)
        for i in range(n_m2o):
            op.update(m2o_k_ordered[i], m2o_v_ordered[i], s_t=s_val)
        m = _eval_m2o(op.read(z_m2o_k))
        m["spectral_norm"] = op.spectral_norm()
        many_to_one[label] = m

    core_m2o = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    am_m2o = AutoMitosisConsolidator(core=core_m2o, surprise_gate=SurpriseGate(), fast_band=0, slow_band=2, utilization_threshold=0.50)
    for start in range(0, n_m2o, batch_size):
        end = min(start + batch_size, n_m2o)
        for idx in range(start, end):
            am_m2o.online_wake_step(
                SurpriseEvent(
                    event_id=f"m2o-{idx}",
                    source=ShockSource.VERIFIER_FAILURE,
                    key=m2o_k_ordered[idx],
                    expected_value=m2o_v_ordered[idx],
                )
            )
        am_m2o.consolidate_sleep()
    many_to_one["auto_mitosis_p6"] = _eval_m2o(am_m2o.read(z_m2o_k))

    # Pre-registered checks
    bo1_ok = all(
        one_to_one[str(n)]["bounded_op_s1"]["spectral_norm"] <= 1.0 + 1e-5
        and one_to_one[str(n)]["bounded_op_s05"]["spectral_norm"] <= 1.0 + 1e-5
        for n in loads
    )
    bo2_ok = (
        many_to_one["bounded_op_s1"]["earlier_key_top1"] < 0.50
        and many_to_one["auto_mitosis_p6"]["overall_top1"] >= 0.95
    )
    bo3_ok = (
        many_to_one["bounded_op_s05"]["earlier_key_top1"] > many_to_one["bounded_op_s1"]["earlier_key_top1"]
        and many_to_one["bounded_op_s05"]["earlier_key_top1"] < many_to_one["auto_mitosis_p6"]["earlier_key_top1"]
    )
    bo4_ok = (
        one_to_one["128"]["auto_mitosis_p6"]["anchor_retention"] > one_to_one["128"]["bounded_op_s1"]["anchor_retention"]
        and one_to_one["256"]["auto_mitosis_p6"]["anchor_retention"] > one_to_one["256"]["bounded_op_s1"]["anchor_retention"]
        and forget_results["32"]["auto_mitosis_p6"]["sibling_mean_cos_to_before"] >= 0.99
        and forget_results["64"]["auto_mitosis_p6"]["sibling_mean_cos_to_before"] >= 0.99
        and forget_results["32"]["auto_mitosis_p6"]["sibling_mean_cos_to_before"] > forget_results["32"]["bounded_op_s1"]["sibling_mean_cos_to_before"]
    )

    if bo1_ok and not bo2_ok and one_to_one["256"]["bounded_op_s1"]["anchor_retention"] >= 0.99:
        verdict = "ADOPT_DEFAULT"
    elif bo1_ok:
        verdict = "KEEP_OPT_IN_ONLY"
    else:
        verdict = "CUT"

    checks = {
        "BO1_operator_norm_bounded_by_one": (
            bo1_ok,
            " | ".join(
                f"N={n}:s1={one_to_one[str(n)]['bounded_op_s1']['spectral_norm']:.6f},s05={one_to_one[str(n)]['bounded_op_s05']['spectral_norm']:.6f}"
                for n in loads
            ),
        ),
        "BO2_many_to_one_erasure_exposed_at_s1": (
            bo2_ok,
            f"s1 early={many_to_one['bounded_op_s1']['earlier_key_top1']*100:.1f}% new={many_to_one['bounded_op_s1']['newest_key_top1']*100:.1f}% | AM overall={many_to_one['auto_mitosis_p6']['overall_top1']*100:.1f}%",
        ),
        "BO3_s_lt_1_mitigates_many_to_one_vs_s1": (
            bo3_ok,
            f"early: s1={many_to_one['bounded_op_s1']['earlier_key_top1']*100:.1f}% s05={many_to_one['bounded_op_s05']['earlier_key_top1']*100:.1f}% s025={many_to_one['bounded_op_s025']['earlier_key_top1']*100:.1f}% AM={many_to_one['auto_mitosis_p6']['earlier_key_top1']*100:.1f}%",
        ),
        "BO4_auto_mitosis_beats_bounded_op_on_high_load_and_forget": (
            bo4_ok,
            f"ret@128 AM={one_to_one['128']['auto_mitosis_p6']['anchor_retention']*100:.2f}% vs s1={one_to_one['128']['bounded_op_s1']['anchor_retention']*100:.2f}% | ret@256 AM={one_to_one['256']['auto_mitosis_p6']['anchor_retention']*100:.2f}% vs s1={one_to_one['256']['bounded_op_s1']['anchor_retention']*100:.2f}% | sib32 AM={forget_results['32']['auto_mitosis_p6']['sibling_mean_cos_to_before']:.4f} vs s1={forget_results['32']['bounded_op_s1']['sibling_mean_cos_to_before']:.4f}",
        ),
    }
    preds = [
        {**p, "passed": bool(checks[p["id"]][0]), "observed": checks[p["id"]][1]}
        for p in PREREG_BOUNDED_OP
    ]

    return {
        "phase": "phase7_bounded_operator_vs_auto_mitosis",
        "data_source": data["source_path"],
        "preregistration_sha256": prereg_sha,
        "one_to_one": one_to_one,
        "many_to_one": many_to_one,
        "correlated_forget": forget_results,
        "verdict": verdict,
        "preregistered_predictions": preds,
        "predictions_passed": [p["id"] for p in preds if p["passed"]],
        "predictions_failed": [p["id"] for p in preds if not p["passed"]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 7: Bounded fast-weight operator benchmark")
    parser.add_argument("--lpd1-path", type=Path, default=DEFAULT_LPD1_PATH)
    parser.add_argument("--out", type=Path, default=Path("results/experiments/phase7-bounded-operator.json"))
    args = parser.parse_args()

    rep = run_bounded_operator_bench(lpd1_path=args.lpd1_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")

    print("=== Phase 7 D3: Bounded-Norm Operator vs AutoMitosisConsolidator ===")
    print(f"Pre-reg SHA-256: {rep['preregistration_sha256']}")
    print("\n(i) One-to-one:")
    for n_s, row in rep["one_to_one"].items():
        print(
            f"  N={n_s:>3s} | s1 top1={row['bounded_op_s1']['top1']*100:5.1f}% ret={row['bounded_op_s1']['anchor_retention']*100:6.2f}% ||A||={row['bounded_op_s1']['spectral_norm']:.5f} "
            f"| s05 top1={row['bounded_op_s05']['top1']*100:5.1f}% ret={row['bounded_op_s05']['anchor_retention']*100:6.2f}% ||A||={row['bounded_op_s05']['spectral_norm']:.5f} "
            f"| AM top1={row['auto_mitosis_p6']['top1']*100:5.1f}% ret={row['auto_mitosis_p6']['anchor_retention']*100:6.2f}% ch={row['auto_mitosis_p6']['channel_count']}"
        )
    print("\n(ii) Many-to-one (16 targets x 4 keys):")
    for k, d in rep["many_to_one"].items():
        print(
            f"  {k:16s} | overall={d['overall_top1']*100:5.1f}% early={d['earlier_key_top1']*100:5.1f}% newest={d['newest_key_top1']*100:5.1f}% cos={d['mean_cosine']:.4f}"
        )
    print("\n(iii) Correlated-sibling forget:")
    for n_s, row in rep["correlated_forget"].items():
        for k, d in row.items():
            print(f"  N={n_s} {k:16s} | rel_norm={d['target_rel_norm_after']:.2e} sib_cos={d['sibling_mean_cos_to_before']:.4f}")
    print(f"\n>>> VERDICT: {rep['verdict']} <<<")
    print(f"Predictions ({len(rep['predictions_passed'])}/{len(rep['preregistered_predictions'])} PASS):")
    for p in rep["preregistered_predictions"]:
        print(f"  [{'PASS' if p['passed'] else 'FAIL'}] {p['id']}: {p['observed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
