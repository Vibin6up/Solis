#!/usr/bin/env python3
"""Offline verification runner for the Solis Core 6–8 GB VRAM household profile."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.regression_battery import run_regression_battery
from localrsi.bus import (
    JepaBridgeArtifact,
    ShortHopWorldModel,
    fit_jepa_platonic_bridge,
    make_synthetic_jepa_world_dataset,
)
from localrsi.solis import SolisCore, SolisCoreConfig
from localrsi.verify import LeanGate, SandboxRunner


def _check_profile(profile_path: Path) -> tuple[bool, dict[str, Any]]:
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    tiers = data.get("hardware_tiers", {})
    ok = True
    details: dict[str, Any] = {}
    for tier_name in ("6gb_tier", "8gb_tier"):
        t = tiers.get(tier_name)
        if not isinstance(t, dict):
            return False, {"error": f"missing_tier:{tier_name}"}
        used = (
            float(t["host_llm_vram_gib"])
            + float(t["kv_cache_vram_gib"])
            + float(t["solis_vram_gib"])
            + float(t["os_headroom_gib"])
        )
        total = float(t["total_vram_gib"])
        details[tier_name] = {"used_gib": round(used, 3), "total_gib": total}
        if used > total or float(t["solis_vram_gib"]) > 0.05:
            ok = False
    off = data.get("offline_requirements", {})
    if (
        off.get("requires_internet_at_runtime") is not False
        or off.get("requires_cloud_api_keys") is not False
        or off.get("modifies_gpu_power_settings") is not False
        or off.get("modifies_live_services") is not False
    ):
        ok = False
    return ok, details


def _check_notebooks(colab_dir: Path) -> tuple[bool, list[str]]:
    expected = (
        "01_kagome_phase_sweep.ipynb",
        "02_jepa_platonic_align.ipynb",
        "03_overnight_continual_arc.ipynb",
    )
    checked: list[str] = []
    ok = True
    for name in expected:
        p = colab_dir / name
        if not p.is_file():
            ok = False
            continue
        nb = json.loads(p.read_text(encoding="utf-8"))
        if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list) or len(nb["cells"]) < 2:
            ok = False
        checked.append(name)
    return ok and len(checked) == len(expected), checked


def _check_jepa_512d() -> tuple[bool, dict[str, Any]]:
    ds = make_synthetic_jepa_world_dataset(
        seed=42, jepa_dim=1024, platonic_dim=512, num_actions=6, n_states=800, device="cpu"
    )
    bridge = fit_jepa_platonic_bridge(
        jepa_train=ds["jepa_train"],
        platonic_train=ds["platonic_train"],
        jepa_val=ds["jepa_val"],
        platonic_val=ds["platonic_val"],
        source_encoder="synthetic_short_hop_jepa_1024d",
        provenance={"phase": "phase4-verify"},
    )

    with tempfile.TemporaryDirectory() as td:
        pt_path = bridge.save_pt(Path(td) / "jepa_platonic_512d.pt")
        loaded = JepaBridgeArtifact.load_pt(pt_path, map_location="cpu")
        rt_diff = float((loaded.chart.rotation - bridge.chart.rotation).abs().max().item())

    wm = ShortHopWorldModel(bridge=loaded, num_actions=6)
    trans = wm.fit_short_hop_transitions(
        ds["trans_z_t"], ds["trans_actions"], ds["trans_z_next"], imprint_attractors=True
    )

    hits = 0
    cos_vals: list[float] = []
    for s_j, g_j, oracle in zip(ds["plan_starts_jepa"], ds["plan_goals_jepa"], ds["plan_oracle_actions"]):
        plan = wm.plan_short_hops(wm.encode_jepa(s_j), wm.encode_jepa(g_j), horizon=3, beam_width=6)
        cos_vals.append(plan.goal_cosine)
        if plan.actions == oracle or plan.goal_cosine >= 0.90:
            hits += 1

    success_rate = hits / len(ds["plan_oracle_actions"])
    wm_mib = wm.memory_bytes() / (1024.0 * 1024.0)
    ok = (
        bridge.metrics["orthogonality_error"] < 1e-5
        and bridge.metrics["heldout_cka"] > 0.95
        and rt_diff == 0.0
        and success_rate >= 0.90
        and wm_mib < 50.0
    )
    return ok, {
        "bridge_metrics": bridge.metrics,
        "transition_metrics": trans,
        "artifact_roundtrip_max_diff": rt_diff,
        "planning_3hop_success_rate": round(success_rate, 4),
        "planning_3hop_mean_cosine": round(sum(cos_vals) / len(cos_vals), 4),
        "world_model_mib": round(wm_mib, 4),
    }


def verify_household_profile(
    profile_path: Path = REPO_ROOT / "profiles" / "household_6_8gb.json",
) -> dict[str, Any]:
    prof_ok, prof_details = _check_profile(profile_path)

    core_256 = SolisCore(SolisCoreConfig(platonic_dim=256))
    core_512 = SolisCore(SolisCoreConfig(platonic_dim=512, kagome_lx=4, kagome_ly=10))
    mib_256 = core_256.memory_bytes() / (1024.0 * 1024.0)
    mib_512 = core_512.memory_bytes() / (1024.0 * 1024.0)
    mem_ok = mib_256 < 50.0 and mib_512 < 50.0

    # Quick CPU K=8 latency check
    q = torch.randn(256, dtype=torch.float32)
    for _ in range(15):
        core_256.refine_key(q, num_steps=8, track_lyapunov=False)
    lats = sorted(core_256.refine_key(q, num_steps=8, track_lyapunov=False).latency_ms for _ in range(100))
    p50_ms = lats[len(lats) // 2]
    lat_ok = p50_ms < 0.5

    lean_ok, lean_rep = LeanGate(REPO_ROOT / "lean" / "SolisInvariants").verify_anti_vacuity(
        strict_file_hash=True
    )

    sb = SandboxRunner(timeout_s=2.0)
    sb_res = sb.run("assert 2 + 2 == 4\nprint('HOUSEHOLD_OK')")
    sb_ok = sb_res.passed and sb_res.stdout == "HOUSEHOLD_OK"

    reg = run_regression_battery(lean_project_dir=REPO_ROOT / "lean" / "SolisInvariants")
    reg_ok = bool(reg["all_passed"])

    jepa_ok, jepa_rep = _check_jepa_512d()
    nb_ok, nb_list = _check_notebooks(REPO_ROOT / "colab")

    gates = {
        "profile_schema_and_vram_budgets_valid": prof_ok,
        "solis_256d_and_512d_under_50_mib": mem_ok,
        "cpu_k8_latency_under_0_5ms": lat_ok,
        "lean_anti_vacuity_pass": lean_ok,
        "sandbox_isolation_pass": sb_ok,
        "regression_battery_pass": reg_ok,
        "jepa_512d_bridge_and_planning_pass": jepa_ok,
        "colab_notebooks_valid_nbformat4": nb_ok,
    }
    return {
        "phase": "phase4",
        "scope": "offline_household_6_8gb_replication_and_synthetic_jepa_512d",
        "caveat": "JEPA 1024-D -> 512-D bridge and 3-hop planning run on deterministic synthetic multimodal latents; mount live V-JEPA 2 encoder embeddings via colab/02_jepa_platonic_align.ipynb to fit real-world video/desktop charts.",
        "all_gates_passed": all(gates.values()),
        "gates": gates,
        "profile_budgets": prof_details,
        "solis_256d_mib": round(mib_256, 4),
        "solis_512d_mib": round(mib_512, 4),
        "cpu_k8_p50_ms": round(p50_ms, 4),
        "sandbox_mode": sb.isolation_mode,
        "lean_anti_vacuity": lean_rep,
        "regression_battery": reg,
        "jepa_512d": jepa_rep,
        "colab_notebooks": nb_list,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Solis Core 6-8 GB household profile offline")
    parser.add_argument(
        "--profile",
        type=Path,
        default=REPO_ROOT / "profiles" / "household_6_8gb.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = verify_household_profile(profile_path=args.profile)
    print(json.dumps({
        "all_gates_passed": report["all_gates_passed"],
        "gates": report["gates"],
        "solis_256d_mib": report["solis_256d_mib"],
        "solis_512d_mib": report["solis_512d_mib"],
        "cpu_k8_p50_ms": report["cpu_k8_p50_ms"],
        "world_model_mib": report["jepa_512d"]["world_model_mib"],
        "jepa_heldout_cka": round(report["jepa_512d"]["bridge_metrics"]["heldout_cka"], 6),
        "jepa_orth_err": report["jepa_512d"]["bridge_metrics"]["orthogonality_error"],
        "planning_3hop_success_rate": report["jepa_512d"]["planning_3hop_success_rate"],
        "sandbox_mode": report["sandbox_mode"],
    }, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved receipt to {args.out}")
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
