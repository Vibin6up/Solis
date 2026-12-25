"""Phase 6 unit tests: field_override, top2_polyphase routing, receipt integrity, and solis demo."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import torch

from localrsi import PLATONIC_DIM_256
from localrsi.sleep import (
    AutoMitosisConsolidator,
    ShockSource,
    SurpriseEvent,
    SurpriseGate,
)
from localrsi.solis import SolisCore, SolisCoreConfig


def _assert_no_nan_inf(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_inf(v)


def test_field_override_matches_core_field_exact() -> None:
    gen = torch.Generator().manual_seed(17)
    mems = torch.randn(12, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    core.imprint_memories(mems, passes=4)
    f_eff = core._effective_field_matrix(torch.device("cpu"))

    r_base = core.refine_key(mems[0], num_steps=8, track_lyapunov=True, use_fast_path=False)
    r_ovr = core.refine_key(
        mems[0], num_steps=8, track_lyapunov=True, field_override=f_eff
    )
    assert float((r_base.refined_key - r_ovr.refined_key).abs().max().item()) < 1e-6


def test_auto_mitosis_top2_polyphase_routing_api() -> None:
    gen = torch.Generator().manual_seed(29)
    raw = torch.randn(80, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    anchors, episodes = raw[:16], raw[16:]
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    am = AutoMitosisConsolidator(
        core=core, surprise_gate=SurpriseGate(), utilization_threshold=0.50, pack_mode="spinor"
    )
    z_anc = am._pack_unit(anchors)
    core.holographic.write_batch(z_anc, z_anc)
    am.register_protected_keys(anchors)

    for start in range(0, episodes.shape[0], 8):
        for idx in range(start, start + 8):
            am.online_wake_step(
                SurpriseEvent(
                    event_id=f"rt-{idx}",
                    source=ShockSource.VERIFIER_FAILURE,
                    key=episodes[idx],
                    expected_value=episodes[idx],
                )
            )
        am.consolidate_sleep()

    assert am.channel_count >= 2
    out = am.route_and_refine(
        episodes[:4], routing_mode="top2_polyphase", top_k=2, num_steps=8, n_phases=3
    )
    assert out["refined_keys"].shape == (4, PLATONIC_DIM_256)
    assert out["candidate_indices"].shape == (4, 2)
    assert torch.isfinite(out["refined_keys"]).all()


def test_phase6_noisy_routing_receipt_integrity() -> None:
    p = Path("results/experiments/phase6-noisy-routing.json")
    assert p.is_file(), "Missing results/experiments/phase6-noisy-routing.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    _assert_no_nan_inf(data)
    assert data["tap_mode"] in ("live", "replayed_real")
    assert len(data["preregistration_sha256"]) == 64
    preds = data["preregistered_predictions"]
    assert len(preds) == len(data["predictions_passed"]) + len(data["predictions_failed"])


def test_solis_demo_cli_fast_and_clean() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "localrsi.solis.identity", "demo", "--device", "cpu"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Solis Core Offline Demo" in proc.stdout
    assert "committed=True" in proc.stdout
    assert "rollback_diff=0.0e+00" in proc.stdout
