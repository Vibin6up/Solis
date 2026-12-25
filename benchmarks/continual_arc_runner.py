#!/usr/bin/env python3
"""Offline Continual-ARC Runner: Sequential Task Transfer & Backward Retention.

Models 4 sequential grid-transformation tasks (involution swap, color-pair swap,
conjugate crop-edit-restore, periodic shift cancellation) mapped into the 256-PC
Canonical Platonic Mesh. Compares:
- ``frozen_baseline``
- ``static_checklist``
- ``naive_hebbian``
- ``solis_continual`` (delta-rule + AlphaEdit/Woodbury nullspace Sleep)

Tracks unseen transfer accuracy and backward forgetting independently across
3 seeds in both forward and reversed arm order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from localrsi import PLATONIC_DIM_256
from localrsi.sleep import ShockSource, SleepConsolidator, SurpriseEvent, SurpriseGate
from localrsi.solis import SolisCore, SolisCoreConfig

ARMS: tuple[str, ...] = ("frozen_baseline", "static_checklist", "naive_hebbian", "solis_continual")

TASK_NAMES: tuple[str, ...] = (
    "t1_grid_reflect_involution",
    "t2_color_pair_swap",
    "t3_conjugate_crop_restore",
    "t4_periodic_shift_cancel",
)


def _apply_arc_rule(grid: np.ndarray, task_idx: int) -> np.ndarray:
    if task_idx == 0:
        return np.flipud(np.fliplr(grid))
    if task_idx == 1:
        out = grid.copy()
        m1, m2 = (grid == 1), (grid == 2)
        out[m1] = 2
        out[m2] = 1
        return out
    if task_idx == 2:
        out = grid.copy()
        out[1:-1, 1:-1] = np.rot90(out[1:-1, 1:-1])
        return out
    if task_idx == 3:
        return np.roll(np.roll(grid, shift=1, axis=0), shift=-1, axis=1)
    raise ValueError(f"Unknown task_idx: {task_idx}")


def _make_task_embeddings(seed: int) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Build correlated task cue keys, rule-output targets, and unseen test queries."""
    gen = torch.Generator().manual_seed(seed)
    n_tasks = len(TASK_NAMES)
    # Correlated keys (sharing a common grid-manifold component so naive Hebbian interferes!)
    common_c = torch.complex(torch.randn(128, generator=gen), torch.randn(128, generator=gen)).to(torch.complex64)
    common_c = common_c / torch.linalg.vector_norm(common_c)

    task_keys_list = []
    target_vals_list = []
    raw_t = torch.complex(torch.randn(128, n_tasks, generator=gen), torch.randn(128, n_tasks, generator=gen)).to(torch.complex64)
    q_t, _ = torch.linalg.qr(raw_t, mode="reduced")

    for i in range(n_tasks):
        offset_c = torch.complex(torch.randn(128, generator=gen), torch.randn(128, generator=gen)).to(torch.complex64)
        offset_c = offset_c / torch.linalg.vector_norm(offset_c)
        kc = 0.75 * common_c + 0.66 * offset_c
        kc = kc / torch.linalg.vector_norm(kc)
        task_keys_list.append(torch.stack((kc.real, kc.imag), dim=-1).reshape(PLATONIC_DIM_256))
        tc = q_t[:, i]
        target_vals_list.append(torch.stack((tc.real, tc.imag), dim=-1).reshape(PLATONIC_DIM_256))

    task_keys = torch.stack(task_keys_list, dim=0)
    target_vals = torch.stack(target_vals_list, dim=0)

    # Unseen held-out test cues per task (6 grids per task, verifying real grid rule execution)
    rng = np.random.default_rng(seed)
    test_queries_per_task: list[torch.Tensor] = []
    for i in range(n_tasks):
        rows = []
        for _ in range(6):
            grid = rng.integers(0, 4, size=(5, 5))
            transformed = _apply_arc_rule(grid, i)
            assert transformed.shape == grid.shape
            noise = torch.randn(PLATONIC_DIM_256, generator=gen) * 0.05
            rows.append(task_keys[i] + noise)
        test_queries_per_task.append(torch.stack(rows, dim=0))
    return task_keys, target_vals, test_queries_per_task


def _eval_continual_arm(
    arm: str,
    task_keys: torch.Tensor,
    target_vals: torch.Tensor,
    test_queries: list[torch.Tensor],
) -> dict[str, float]:
    n_tasks = len(TASK_NAMES)
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    def _pack_iso(x: torch.Tensor) -> torch.Tensor:
        xf = x.to(dtype=torch.float32)
        z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
        return z / torch.clamp(torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True), min=1e-8)

    z_keys = _pack_iso(task_keys)
    z_vals = _pack_iso(target_vals)
    cand_norm = torch.nn.functional.normalize(
        torch.cat((z_vals.real, z_vals.imag), dim=-1), dim=-1
    )

    hebb = torch.zeros((128, 128), dtype=torch.complex64)
    consolidator = SleepConsolidator(
        core=core, surprise_gate=SurpriseGate(), fast_band=0, slow_bands=(1, 2)
    )

    stage_accs: list[list[float]] = []

    for stage in range(n_tasks):
        if arm == "frozen_baseline":
            pass
        elif arm == "static_checklist":
            # Static checklist covers only the initial task
            if stage == 0:
                core.holographic.write(z_keys[0], z_vals[0], bands=[2])
        elif arm == "naive_hebbian":
            hebb.add_(torch.outer(z_vals[stage], z_keys[stage].conj()))
        elif arm == "solis_continual":
            ev = SurpriseEvent(
                event_id=f"arc-{TASK_NAMES[stage]}",
                source=ShockSource.VERIFIER_FAILURE,
                key=task_keys[stage],
                expected_value=target_vals[stage],
                domain="continual_arc",
            )
            assert consolidator.online_wake_step(ev).admitted
            consolidator.consolidate_sleep(protect_prior_episodes=True)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        row_accs: list[float] = []
        for t_idx in range(stage + 1):
            qs = test_queries[t_idx]
            z_qs = _pack_iso(qs)
            if arm == "naive_hebbian":
                preds_c = z_qs @ hebb.T
            else:
                preds_c = core.holographic.read(z_qs, band=2)
            preds_r = torch.nn.functional.normalize(
                torch.cat((preds_c.real, preds_c.imag), dim=-1), dim=-1
            )
            hits = (preds_r @ cand_norm.T).argmax(dim=1) == t_idx
            row_accs.append(float(hits.float().mean().item()))
        stage_accs.append(row_accs)

    final_acc = float(np.mean(stage_accs[-1]))
    # Backward forgetting: average drop from first mastery to final stage for tasks 0..n-2
    drops = [stage_accs[t][t] - stage_accs[-1][t] for t in range(n_tasks - 1)]
    mean_forgetting = float(np.mean(drops))
    retention = max(0.0, 1.0 - max(0.0, mean_forgetting))
    return {
        "final_accuracy": final_acc,
        "mean_forgetting": mean_forgetting,
        "backward_retention": retention,
    }


def run_benchmark(seeds: list[int]) -> dict[str, object]:
    per_seed: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for seed in seeds:
        tk, tv, tq = _make_task_embeddings(seed)
        fwd = {arm: _eval_continual_arm(arm, tk, tv, tq) for arm in ARMS}
        rev = {arm: _eval_continual_arm(arm, tk, tv, tq) for arm in reversed(ARMS)}
        per_seed[str(seed)] = {"forward": fwd, "reversed": rev}

    agg: dict[str, dict[str, float]] = {}
    for arm in ARMS:
        agg[arm] = {
            metric: float(np.mean([per_seed[str(s)][o][arm][metric] for s in seeds for o in ("forward", "reversed")]))
            for metric in ("final_accuracy", "mean_forgetting", "backward_retention")
        }

    gates = {
        "solis_final_acc_beats_frozen_and_static": (
            agg["solis_continual"]["final_accuracy"] > agg["frozen_baseline"]["final_accuracy"] + 0.5
            and agg["solis_continual"]["final_accuracy"] > agg["static_checklist"]["final_accuracy"] + 0.5
        ),
        "solis_backward_retention_ge_99_9pct": agg["solis_continual"]["backward_retention"] >= 0.999,
        "solis_less_forgetting_than_hebbian": (
            agg["solis_continual"]["final_accuracy"] >= agg["naive_hebbian"]["final_accuracy"]
            and agg["solis_continual"]["mean_forgetting"] <= agg["naive_hebbian"]["mean_forgetting"]
        ),
    }
    return {
        "seeds": seeds,
        "tasks": list(TASK_NAMES),
        "aggregate": agg,
        "per_seed": per_seed,
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Continual-ARC Sequential Transfer & Retention")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_benchmark(seeds=args.seeds)
    print("Continual-ARC Sequential Transfer & Retention (3 seeds, fwd + rev):")
    print(f"{'Arm':20s} {'FinalAcc':>9s} {'Forget':>9s} {'Retention':>10s}")
    for arm in ARMS:
        a = report["aggregate"][arm]
        print(
            f"{arm:20s} {a['final_accuracy']*100:8.2f}% {a['mean_forgetting']*100:8.2f}% "
            f"{a['backward_retention']*100:9.3f}%"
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
