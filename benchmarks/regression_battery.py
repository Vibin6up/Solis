"""Fast (<5s) regression battery for the Solis Core 10-Minute ASUS Gate.

Checks every core invariant without invoking slow subprocess builds:
- ``unit_sphere_k64_under_1e6``: exact ``K=64`` Cayley norm error ``< 1e-6``.
- ``footprint_under_50_mib``: total core (+ mitosis channels) memory ``< 50 MiB``.
- ``anchor_retention_ge_99_9pct``: AlphaEdit+Woodbury (or active mitosis) retains anchors.
- ``dark_memory_k8_beats_controls``: ``K=8`` phase-locking beats static and ``gamma=0``.
- ``lean_zero_sorry``: zero ``sorry``/``admit`` across all ``lean/SolisInvariants/*.lean``.
- ``within_5s_budget``: entire battery completes under ``budget_s`` (default 5.0s).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import Tensor

from benchmarks.dark_memory_bench import _make_dark_memory_dataset
from localrsi.sleep.mitosis import MitosisManager
from localrsi.sleep.surprise_gate import ShockSource, SurpriseEvent
from localrsi.sleep.woodbury_imprint import SleepConsolidator
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.solis.spinor_llg import cayley_step
from localrsi.verify.lean_gate import LeanGate


def _check_unit_sphere_k64() -> tuple[bool, float]:
    gen = torch.Generator().manual_seed(17)
    s0 = torch.randn(32, 3, generator=gen, dtype=torch.float32)
    s0 = s0 / torch.linalg.vector_norm(s0, dim=-1, keepdim=True)
    omega = torch.randn(32, 3, generator=gen, dtype=torch.float32) * 1.5
    s = s0
    max_err = 0.0
    for _ in range(64):
        s = cayley_step(s, omega, dt=0.1)
        err = float((torch.linalg.vector_norm(s, dim=-1) - 1.0).abs().max().item())
        if err > max_err:
            max_err = err
    return max_err < 1e-6, max_err


def _check_footprint_mib(core: SolisCore, mitosis: MitosisManager | None = None) -> tuple[bool, float]:
    if mitosis is not None:
        n_bytes = mitosis.memory_bytes()
    else:
        n_bytes = sum(p.numel() * p.element_size() for p in core.parameters()) + sum(
            b.numel() * b.element_size() for b in core.buffers()
        )
    mib = n_bytes / (1024.0 * 1024.0)
    return mib < 50.0, mib


def _check_anchor_retention(
    mitosis: MitosisManager | None = None,
    protected_keys: Tensor | None = None,
    anchor_baseline: Tensor | None = None,
) -> tuple[bool, float]:
    if mitosis is not None and protected_keys is not None and anchor_baseline is not None:
        after = mitosis.augmented_read(protected_keys)
        base_norm = float(torch.linalg.norm(anchor_baseline).item()) + 1e-12
        drift = float(torch.linalg.norm(after - anchor_baseline).item()) / base_norm
        retention = max(0.0, 1.0 - drift)
        return retention >= 0.999, retention

    # Standalone fast check using a fresh SolisCore + SleepConsolidator.
    gen = torch.Generator().manual_seed(29)
    cfg = SolisCoreConfig(platonic_dim=256)
    tmp_core = SolisCore(cfg)
    raw = torch.randn(24, 256, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    basis = q.T.contiguous()  # [24, 256] orthonormal real rows
    prot = basis[:16]
    ep_k = basis[16:20]
    ep_v = basis[20:24]

    sleep = SleepConsolidator(tmp_core)
    sleep.register_protected_keys(prot)
    # Seed a known binding on protected keys so retention denominator is non-trivial.
    tmp_core.imprint_memories(prot, passes=2)
    for i in range(ep_k.shape[0]):
        sleep.online_wake_step(
            SurpriseEvent(
                event_id=f"reg-{i}",
                key=ep_k[i],
                expected_value=ep_v[i],
                source=ShockSource.VERIFIER_FAILURE,
            )
        )
    stats = sleep.consolidate_sleep()
    return stats.bg_retention >= 0.999, float(stats.bg_retention)


def _check_dark_memory_k8() -> tuple[bool, dict[str, float]]:
    """Fast synthetic clustered-manifold check reusing Phase 1's dark-memory generator."""
    dim = 256
    n_memories = 32
    recipient_mem, queries, targets = _make_dark_memory_dataset(
        n_memories=n_memories,
        dim=dim,
        seed=20261224,
        device="cpu",
    )

    core = SolisCore(SolisCoreConfig(platonic_dim=dim))
    core.imprint_memories(recipient_mem, passes=3)

    core_g0 = SolisCore(SolisCoreConfig(platonic_dim=dim, gamma=0.0))
    core_g0.holographic.field.copy_(core.holographic.field)
    core_g0._invalidate_cpu_cache()

    labels = torch.arange(n_memories)

    def _top1(vecs: Tensor) -> float:
        vn = vecs / torch.clamp(torch.linalg.vector_norm(vecs, dim=-1, keepdim=True), min=1e-8)
        cn = targets / torch.clamp(torch.linalg.vector_norm(targets, dim=-1, keepdim=True), min=1e-8)
        preds = (vn @ cn.T).argmax(dim=-1)
        return float((preds == labels).float().mean().item())

    static_acc = _top1(queries)
    r8 = core.refine_key(queries, num_steps=8, track_lyapunov=False).refined_key
    r0 = core_g0.refine_key(queries, num_steps=8, track_lyapunov=False).refined_key
    k8_acc = _top1(r8)
    g0_acc = _top1(r0)
    passed = k8_acc > static_acc and k8_acc > g0_acc
    return passed, {
        "static_top1": round(static_acc, 4),
        "gamma0_k8_top1": round(g0_acc, 4),
        "solis_k8_top1": round(k8_acc, 4),
    }


def run_regression_battery(
    core: SolisCore | None = None,
    protected_keys: Tensor | None = None,
    anchor_baseline: Tensor | None = None,
    mitosis: MitosisManager | None = None,
    lean_project_dir: str | Path = Path("lean/SolisInvariants"),
    budget_s: float = 5.0,
) -> dict[str, Any]:
    """Execute the fast (<5s) Solis Core regression battery and return metrics + gates."""
    t0 = time.perf_counter()
    target_core = core if core is not None else SolisCore(SolisCoreConfig(platonic_dim=256))

    us_ok, us_err = _check_unit_sphere_k64()
    fp_ok, fp_mib = _check_footprint_mib(target_core, mitosis=mitosis)
    ar_ok, ar_val = _check_anchor_retention(
        mitosis=mitosis,
        protected_keys=protected_keys,
        anchor_baseline=anchor_baseline,
    )
    dm_ok, dm_metrics = _check_dark_memory_k8()
    lean_gate = LeanGate(lean_project_dir)
    sorry_hits = lean_gate.scan_for_sorry()
    lean_ok = len(sorry_hits) == 0
    if lean_gate.spec_lock_path.is_file():
        lock_ok, lock_errors = lean_gate.verify_spec_lock()
    else:
        lock_ok, lock_errors = True, []

    elapsed_s = time.perf_counter() - t0
    budget_ok = elapsed_s < budget_s

    checks = {
        "unit_sphere_k64_under_1e6": us_ok,
        "footprint_under_50_mib": fp_ok,
        "anchor_retention_ge_99_9pct": ar_ok,
        "dark_memory_k8_beats_controls": dm_ok,
        "lean_zero_sorry": lean_ok,
        "lean_spec_lock_intact": lock_ok,
        "within_5s_budget": budget_ok,
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "elapsed_s": round(elapsed_s, 4),
        "metrics": {
            "unit_sphere_k64_max_err": us_err,
            "footprint_mib": round(fp_mib, 4),
            "anchor_retention": ar_val,
            "dark_memory": dm_metrics,
            "lean_sorry_hits": sorry_hits,
            "lean_spec_lock_errors": lock_errors,
        },
    }


def main() -> int:
    result = run_regression_battery()
    print(json.dumps(result, indent=2))
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
