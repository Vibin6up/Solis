"""Phase 4 tests: Short-Hop JEPA 512-D bridge, latent planning, Colab notebooks, and 6-8 GB profile."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import pytest
import torch

from localrsi.bus import (
    JepaBridgeArtifact,
    ShortHopWorldModel,
    fit_jepa_platonic_bridge,
    make_synthetic_jepa_world_dataset,
)
from scripts.verify_household_profile import verify_household_profile

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def test_jepa_bridge_fit_and_weights_only_roundtrip(tmp_path: Path) -> None:
    ds = make_synthetic_jepa_world_dataset(
        seed=42, jepa_dim=1024, platonic_dim=512, num_actions=6, n_states=800, device="cpu"
    )
    bridge = fit_jepa_platonic_bridge(
        jepa_train=ds["jepa_train"],
        platonic_train=ds["platonic_train"],
        jepa_val=ds["jepa_val"],
        platonic_val=ds["platonic_val"],
        source_encoder="test_jepa_1024d",
    )
    assert bridge.jepa_dim == 1024
    assert bridge.platonic_dim == 512
    assert bridge.metrics["orthogonality_error"] < 1e-5
    assert bridge.metrics["heldout_cka"] > 0.98
    assert bridge.metrics["heldout_top1"] >= 0.95

    out_pt = bridge.save_pt(tmp_path / "bridge.pt")
    loaded = JepaBridgeArtifact.load_pt(out_pt, map_location="cpu")
    assert loaded.source_encoder == "test_jepa_1024d"
    assert float((loaded.chart.rotation - bridge.chart.rotation).abs().max().item()) == 0.0
    assert float((loaded.chart.mu_a - bridge.chart.mu_a).abs().max().item()) == 0.0
    assert float((loaded.chart.mu_b - bridge.chart.mu_b).abs().max().item()) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_short_hop_world_model_3hop_planning(device: str) -> None:
    ds = make_synthetic_jepa_world_dataset(
        seed=137, jepa_dim=1024, platonic_dim=512, num_actions=6, n_states=800, device=device
    )
    bridge = fit_jepa_platonic_bridge(
        jepa_train=ds["jepa_train"],
        platonic_train=ds["platonic_train"],
        jepa_val=ds["jepa_val"],
        platonic_val=ds["platonic_val"],
    ).to(device=device)

    wm = ShortHopWorldModel(bridge=bridge, num_actions=6)
    wm.core.to(device)
    wm.action_ops = wm.action_ops.to(device)
    assert wm.memory_bytes() < 50 * 1024 * 1024

    trans = wm.fit_short_hop_transitions(
        ds["trans_z_t"], ds["trans_actions"], ds["trans_z_next"], imprint_attractors=True
    )
    assert trans["mean_step_cosine"] > 0.98

    hits = 0
    for s_j, g_j, oracle in zip(
        ds["plan_starts_jepa"], ds["plan_goals_jepa"], ds["plan_oracle_actions"]
    ):
        plan = wm.plan_short_hops(
            wm.encode_jepa(s_j), wm.encode_jepa(g_j), horizon=3, beam_width=6
        )
        assert len(plan.actions) == 3
        if plan.actions == oracle or plan.goal_cosine >= 0.90:
            hits += 1

    success_rate = hits / len(ds["plan_oracle_actions"])
    assert success_rate >= 0.90, f"3-hop planning success {success_rate:.2f} < 0.90"


def test_household_profile_install_script_and_colab_notebooks() -> None:
    # Validate shell syntax without executing installer side effects.
    proc = subprocess.run(["bash", "-n", "scripts/install_household.sh"], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Validate all 3 Colab notebooks parse as nbformat 4 JSON with valid cells.
    for nb_name in (
        "01_kagome_phase_sweep.ipynb",
        "02_jepa_platonic_align.ipynb",
        "03_overnight_continual_arc.ipynb",
    ):
        nb = json.loads((Path("colab") / nb_name).read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 2

    # Run full offline verifier.
    report = verify_household_profile()
    assert report["all_gates_passed"], f"Household profile gates failed: {report['gates']}"
    assert report["solis_512d_mib"] < 50.0
    assert report["jepa_512d"]["world_model_mib"] < 50.0
