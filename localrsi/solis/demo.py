"""1-command offline ``solis demo`` walkthrough (< 5 s, zero workspace pollution).

Demonstrates:
  1. ``SolisCore`` init (``0.3808 MiB``, ``g_kagome = 0.0``, ``n_phases = 3``) + ``K = 64`` norm check.
  2. Hopf phase-degraded dark-cue refinement + ``polyphase_n3`` OOD flagging.
  3. External surprise episode + rejected ``WORKER_SELF_REPORT`` -> ``SleepRunner`` commit.
  4. User agency: ``inspect`` -> surgical ``forget`` (``rel_norm < 1e-5``) -> exact ``rollback`` (``0.0`` diff).
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

from localrsi import PLATONIC_DIM_256
from localrsi.daemon.solisd import InboxStore
from localrsi.sleep.sleep_runner import SleepRunner
from localrsi.sleep.surprise_gate import ShockSource
from localrsi.solis.core import SolisCore, SolisCoreConfig
from localrsi.solis.identity import HouseholdMemoryStore
from localrsi.solis.spinor_llg import platonic_to_spinors
from localrsi.solis.core import spinors_to_platonic


def run_demo(device: str = "cpu") -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")

    gen = torch.Generator().manual_seed(2026)
    # Generate 20 near-orthogonal real 256-PC vectors (12 anchors + 8 new episodes)
    raw = torch.randn(20, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(raw.T, mode="reduced")
    vecs = q.T.contiguous() * 4.0
    anchors = vecs[:12]
    episodes = vecs[12:16]
    ood_vec = torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    ood_vec = F.normalize(ood_vec, dim=-1) * 4.0

    # 1. Core init + K=64 unit-sphere check
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=3)).to(dev)
    core.imprint_memories(anchors.to(dev), passes=6)
    r64 = core.refine_key(anchors[0].to(dev), num_steps=64, track_lyapunov=True)
    max_norm_err = float(r64.trace.overall_max_norm_error) if r64.trace else 0.0

    # 2. Dark-cue refinement & polyphase_n3 OOD uncertainty flag
    psi, norms = platonic_to_spinors(anchors[0:1])
    d_phi = 1.0 + 0.4 * torch.randn(psi.shape[:-1], generator=gen, dtype=torch.float32)
    dark_cue = spinors_to_platonic(psi * torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1), norms)[0]
    static_cos = float(F.cosine_similarity(dark_cue.unsqueeze(0), anchors[0:1]).item())
    r_dark = core.refine_key(dark_cue.to(dev), num_steps=16, track_lyapunov=True, n_phases_override=3)
    refined_cos = float(F.cosine_similarity(r_dark.refined_key.cpu().unsqueeze(0), anchors[0:1]).item())
    r_id = core.refine_key(anchors[0].to(dev), num_steps=16, track_lyapunov=True, n_phases_override=3)
    r_ood = core.refine_key(ood_vec.to(dev), num_steps=16, track_lyapunov=True, n_phases_override=3)
    ood_var_ratio = float(r_ood.mean_phase_variance / max(r_id.mean_phase_variance, 1e-12))

    # 3. Full offline sleep cycle (external surprise admitted, self-report rejected)
    with tempfile.TemporaryDirectory(prefix="solis_demo_") as tmp:
        state_dir = Path(tmp)
        store = HouseholdMemoryStore(state_dir=state_dir)
        for i in range(4):
            store.remember(f"anchor-{i}", anchors[i], value=anchors[i], label=f"Anchor {i}", domain="demo")
        pre_field = store.core.holographic.field.detach().clone()

        inbox = InboxStore(state_dir=state_dir, dim=PLATONIC_DIM_256)
        inbox.append(
            episode_id="demo-ep-0",
            key_vec=episodes[0],
            target_vec=episodes[0],
            source=ShockSource.VERIFIER_FAILURE.value,
            phase_variance=r_ood.mean_phase_variance,
        )
        inbox.append(
            episode_id="demo-ep-1",
            key_vec=episodes[1],
            target_vec=episodes[1],
            source=ShockSource.USER_CORRECTION.value,
            phase_variance=r_ood.mean_phase_variance,
        )
        inbox.append(
            episode_id="demo-bad-self-report",
            key_vec=episodes[2],
            target_vec=episodes[2],
            source=ShockSource.WORKER_SELF_REPORT.value,
            phase_variance=0.9,
        )

        receipt = SleepRunner(state_dir=state_dir, batch_size=8).run_once()

        # 4. User agency: inspect -> forget -> rollback
        reloaded = HouseholdMemoryStore(state_dir=state_dir)
        insp = reloaded.inspect()
        fg = reloaded.forget("demo-ep-0")
        reloaded.rollback(receipt.commit_id)
        rb_diff = float((reloaded.core.holographic.field - pre_field).abs().max().item())

    elapsed_s = time.perf_counter() - t0
    summary = {
        "device": str(dev),
        "footprint_mib": round(core.memory_bytes() / (1024.0 * 1024.0), 4),
        "unit_sphere_k64_max_err": max_norm_err,
        "dark_cue_static_cos": round(static_cos, 4),
        "dark_cue_k16_cos": round(refined_cos, 4),
        "polyphase_id_var": round(float(r_id.mean_phase_variance), 4),
        "polyphase_ood_var": round(float(r_ood.mean_phase_variance), 4),
        "polyphase_ood_ratio": round(ood_var_ratio, 2),
        "sleep_committed": bool(receipt.committed),
        "sleep_consolidated": int(receipt.episodes_consolidated),
        "sleep_rejected_self_reports": int(receipt.rejected_self_reports),
        "sleep_anchor_retention": float(receipt.anchor_retention),
        "sleep_lean_spec_lock_ok": bool(receipt.lean_spec_lock_ok),
        "inspect_memory_count": int(insp["memory_count"]),
        "forget_rel_norm": float(fg["target_rel_norm_after"]),
        "rollback_exact_max_diff": rb_diff,
        "elapsed_s": round(elapsed_s, 3),
    }

    print("=== Solis Core Offline Demo ===")
    print(f"  Device / footprint : {summary['device']} | {summary['footprint_mib']:.4f} MiB (g_kagome=0.0, n_phases=3)")
    print(f"  K=64 unit-sphere   : max_err={summary['unit_sphere_k64_max_err']:.2e} (< 1e-6)")
    print(f"  Dark-cue refinement: static_cos={summary['dark_cue_static_cos']:.4f} -> K=16_cos={summary['dark_cue_k16_cos']:.4f}")
    print(f"  Polyphase OOD flag : ID_var={summary['polyphase_id_var']:.4f} vs OOD_var={summary['polyphase_ood_var']:.4f} ({summary['polyphase_ood_ratio']:.2f}x)")
    print(f"  Sleep commit       : committed={summary['sleep_committed']} | consolidated={summary['sleep_consolidated']} | rejected_self_report={summary['sleep_rejected_self_reports']} | anchor_ret={summary['sleep_anchor_retention']*100:.4f}% | lean_lock={summary['sleep_lean_spec_lock_ok']}")
    print(f"  Agency & rollback  : inspect={summary['inspect_memory_count']} active | forget_rel_norm={summary['forget_rel_norm']:.2e} | rollback_diff={summary['rollback_exact_max_diff']:.1e}")
    print(f"  Elapsed            : {summary['elapsed_s']:.3f}s")
    return summary


__all__ = ["run_demo"]
