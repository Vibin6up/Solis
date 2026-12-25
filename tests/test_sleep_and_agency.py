"""Phase 2 tests for SurpriseGate, 50-cycle AlphaEdit+Woodbury SleepConsolidator, and HouseholdMemoryStore/CLI."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import torch

from localrsi import PLATONIC_DIM_256, SOLIS_IDENTITY
from localrsi.sleep import ShockSource, SleepConsolidator, SurpriseEvent, SurpriseGate
from localrsi.solis import HouseholdMemoryStore, SolisCore, SolisCoreConfig


def _orthonormal_real_keys(n_keys: int, seed: int = 123) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    raw_c = torch.complex(
        torch.randn(128, n_keys, generator=gen),
        torch.randn(128, n_keys, generator=gen),
    ).to(torch.complex64)
    q_c, _ = torch.linalg.qr(raw_c, mode="reduced")
    return torch.stack((q_c.real, q_c.imag), dim=-1).permute(1, 0, 2).reshape(
        n_keys, PLATONIC_DIM_256
    ).contiguous()


def test_surprise_gate_rejects_worker_self_report_and_admits_external_shocks() -> None:
    gate = SurpriseGate(surprise_threshold=1e-3)
    k = torch.randn(PLATONIC_DIM_256)
    v_exp = torch.randn(PLATONIC_DIM_256)
    v_obs = torch.zeros(PLATONIC_DIM_256)

    bad = SurpriseEvent(
        event_id="self-01",
        source=ShockSource.WORKER_SELF_REPORT,
        key=k,
        expected_value=v_exp,
        observed_value=v_obs,
    )
    dec_bad = gate.evaluate(bad)
    assert dec_bad.admitted is False
    assert dec_bad.reason == "worker_self_report_rejected"
    assert gate.pending() == []

    for src in (ShockSource.VERIFIER_FAILURE, ShockSource.LEAN_FAILURE, ShockSource.USER_CORRECTION):
        ev = SurpriseEvent(
            event_id=f"ext-{src.value}",
            source=src,
            key=k,
            expected_value=v_exp,
            observed_value=v_obs,
        )
        dec = gate.evaluate(ev)
        assert dec.admitted is True
    assert len(gate.pending()) == 3


def test_sleep_consolidator_50_cycles_retention_and_rollback() -> None:
    n_anchors, n_cycles = 32, 50
    all_keys = _orthonormal_real_keys(n_anchors + n_cycles, seed=7)
    anchor_keys = all_keys[:n_anchors]
    ep_keys = all_keys[n_anchors:]

    gen = torch.Generator().manual_seed(8)
    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    consolidator = SleepConsolidator(core=core, surprise_gate=SurpriseGate(), fast_band=0, slow_bands=(1, 2))

    z_anchors = consolidator._to_unit_complex_vec(anchor_keys)
    z_a_vals = torch.complex(
        torch.randn(n_anchors, 128, generator=gen),
        torch.randn(n_anchors, 128, generator=gen),
    ).to(torch.complex64)
    z_a_vals = z_a_vals / torch.linalg.vector_norm(z_a_vals, dim=-1, keepdim=True)
    for b in (1, 2):
        core.holographic.write_batch(z_anchors, z_a_vals, bands=[b])
    consolidator.register_protected_keys(anchor_keys)

    base_recall = core.holographic.read(z_anchors, band=2)
    for c in range(n_cycles):
        v_ep = torch.randn(PLATONIC_DIM_256, generator=gen)
        ev = SurpriseEvent(
            event_id=f"sleep-{c}",
            source=ShockSource.VERIFIER_FAILURE,
            key=ep_keys[c],
            expected_value=v_ep,
        )
        assert consolidator.online_wake_step(ev).admitted is True
        stats = consolidator.consolidate_sleep(protect_prior_episodes=True)
        assert stats.bg_retention >= 0.99999

    after_recall = core.holographic.read(z_anchors, band=2)
    rel_drift = float((torch.linalg.norm(after_recall - base_recall) / torch.linalg.norm(base_recall)).item())
    assert 1.0 - rel_drift >= 0.999, f"Anchor retention dropped: {1.0 - rel_drift:.6f}"

    # Verify atomic rollback restores exact pre-sleep field
    snap_before = core.holographic.field.clone()
    extra_ev = SurpriseEvent(
        event_id="sleep-extra",
        source=ShockSource.LEAN_FAILURE,
        key=torch.randn(PLATONIC_DIM_256, generator=gen),
        expected_value=torch.randn(PLATONIC_DIM_256, generator=gen),
    )
    consolidator.online_wake_step(extra_ev)
    # Capture state after wake write before sleep
    pre_sleep_field = core.holographic.field.clone()
    consolidator.consolidate_sleep(protect_prior_episodes=True)
    assert not torch.equal(core.holographic.field, pre_sleep_field)
    assert consolidator.rollback() is True
    assert torch.equal(core.holographic.field, pre_sleep_field)
    assert not torch.equal(core.holographic.field, snap_before)


def test_household_memory_store_lifecycle_and_cli(tmp_path: Path) -> None:
    keys = _orthonormal_real_keys(6, seed=55)
    vals = _orthonormal_real_keys(6, seed=66)
    state_dir = tmp_path / "solis_state"
    store = HouseholdMemoryStore(state_dir=state_dir)

    assert store.identify() == SOLIS_IDENTITY
    for i in range(5):
        store.remember(f"m{i}", keys[i], value=vals[i], label=f"Fact {i}", domain="family")

    insp = store.inspect()
    assert insp["memory_count"] == 5
    assert insp["footprint_mib"] < 50.0

    # Correct m2 and verify updated recall
    store.correct("m2", vals[5], reason="owner updated fact")
    z_k2 = store._to_unit_complex(keys[2])
    z_v5 = store._to_unit_complex(vals[5])
    rec_after_fix = store.core.holographic.read(z_k2)
    assert float(torch.linalg.vector_norm(rec_after_fix - z_v5).item()) < 1e-5

    # Forget m1 -> post-delete recall drops to baseline (< 1e-5), siblings intact
    fgt = store.forget("m1")
    assert fgt["dropped_to_baseline"] is True
    assert fgt["post_delete_norm"] < 1e-5
    z_k0 = store._to_unit_complex(keys[0])
    z_v0 = store._to_unit_complex(vals[0])
    assert float(torch.linalg.vector_norm(store.core.holographic.read(z_k0) - z_v0).item()) < 1e-5

    # Export JSON bundle
    export_path = tmp_path / "backup.json"
    store.export_bundle(export_path)
    bundle = json.loads(export_path.read_text(encoding="utf-8"))
    assert bundle["identity"] == SOLIS_IDENTITY
    assert "m1" in bundle["records"] and bundle["records"]["m1"]["status"] == "forgotten"

    # CLI smoke test: identify, inspect, rollback
    env_py = sys.executable
    p_id = subprocess.run(
        [env_py, "-m", "localrsi.solis.identity", "--state-dir", str(state_dir), "identify"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert SOLIS_IDENTITY in p_id.stdout

    p_ins = subprocess.run(
        [env_py, "-m", "localrsi.solis.identity", "--state-dir", str(state_dir), "inspect"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_insp = json.loads(p_ins.stdout)
    assert cli_insp["memory_count"] == 4  # m1 forgotten

    p_rb = subprocess.run(
        [env_py, "-m", "localrsi.solis.identity", "--state-dir", str(state_dir), "rollback"],
        capture_output=True,
        text=True,
        check=True,
    )
    rb_data = json.loads(p_rb.stdout)
    assert "pre-del-m1" in rb_data["rolled_back_to"]

    reloaded = HouseholdMemoryStore(state_dir=state_dir)
    assert reloaded.inspect()["memory_count"] == 5
