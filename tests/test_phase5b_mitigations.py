"""Phase 5b unit tests: g_kagome=0 default, Auto-Mitosis trigger, annealed alpha(k), and receipts."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from benchmarks.alpha_kagome_probation import eval_frustrated_kagome_csp
from localrsi import PLATONIC_DIM_256, VRAM_BUDGET_MIB
from localrsi.sleep import (
    AutoMitosisConsolidator,
    ShockSource,
    SurpriseEvent,
    SurpriseGate,
)
from localrsi.solis import (
    SolisCore,
    SolisCoreConfig,
    compute_alpha_schedule,
)

DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
]


def _assert_no_nan_inf(obj: object) -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float found: {obj}"
    elif isinstance(obj, dict):
        for v in obj.values():
            _assert_no_nan_inf(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_no_nan_inf(v)


def _pack_iso(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float32)
    z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
    return z / torch.clamp(torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True), min=1e-8)


def test_g_kagome_default_zero_short_circuit_and_opt_in_csp() -> None:
    cfg_default = SolisCoreConfig()
    assert cfg_default.g_kagome == 0.0

    cfg_csp = SolisCoreConfig.for_kagome_csp(g_kagome=0.5)
    assert cfg_csp.g_kagome == 0.5
    with pytest.raises(ValueError, match="g_kagome > 0"):
        SolisCoreConfig.for_kagome_csp(g_kagome=0.0)

    core_default = SolisCore(cfg_default)
    core_csp = SolisCore(cfg_csp)
    assert (
        core_default.budget_summary(num_steps=8)["estimated_flops_per_query"]
        < core_csp.budget_summary(num_steps=8)["estimated_flops_per_query"]
    )

    gen = torch.Generator().manual_seed(123)
    mems = torch.randn(16, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    query = mems[0] + 0.25 * torch.randn(PLATONIC_DIM_256, generator=gen, dtype=torch.float32)

    for g_k in (0.0, 0.25):
        c = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, g_kagome=g_k))
        c.imprint_memories(mems, passes=4)
        r_fast = c.refine_key(query, num_steps=16, track_lyapunov=False, use_fast_path=True)
        r_torch = c.refine_key(query, num_steps=16, track_lyapunov=False, use_fast_path=False)
        assert float((r_fast.refined_key - r_torch.refined_key).abs().max().item()) < 1e-5
        if g_k == 0.0:
            assert c._cpu_w_kag is None

    csp = eval_frustrated_kagome_csp(g_values=(0.0, 0.5), steps=32, seed=42)
    by_g = csp["results_by_g_kagome"]
    assert by_g["0.5"]["energy"] < by_g["0.0"]["energy"]
    assert by_g["0.5"]["corrupted_site_cos"] > by_g["0.0"]["corrupted_site_cos"] + 0.4


def test_auto_mitosis_trigger_step0_equivalence_and_forget() -> None:
    gen = torch.Generator().manual_seed(7)
    n_anchors = 28
    n_episodes = 128
    raw_k = torch.randn(n_anchors + n_episodes, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    raw_v = torch.randn(n_anchors + n_episodes, PLATONIC_DIM_256, generator=gen, dtype=torch.float32)
    anchors_k, ep_k = raw_k[:n_anchors], raw_k[n_anchors:]
    anchors_v, ep_v = raw_v[:n_anchors], raw_v[n_anchors:]
    z_anc_k, z_anc_v = _pack_iso(anchors_k), _pack_iso(anchors_v)
    z_ep_k, z_ep_v = _pack_iso(ep_k), _pack_iso(ep_v)

    core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
    core.holographic.write_batch(z_anc_k, z_anc_v)
    anc_base = core.holographic.read(z_anc_k, band=2)

    am = AutoMitosisConsolidator(
        core=core,
        surprise_gate=SurpriseGate(),
        fast_band=0,
        slow_band=2,
        utilization_threshold=0.50,
        mu=1e-4,
        lam=50.0,
    )
    am.register_protected_keys(anchors_k)

    for start in range(0, n_episodes, 8):
        for idx in range(start, start + 8):
            am.online_wake_step(
                SurpriseEvent(
                    event_id=f"test-am-{idx}",
                    source=ShockSource.VERIFIER_FAILURE,
                    key=ep_k[idx],
                    expected_value=ep_v[idx],
                    domain="unit_test",
                )
            )
        am.consolidate_sleep()

    assert am.channel_count >= 3
    assert am.max_step0_diff == 0.0
    assert all(ev["step0_max_diff"] == 0.0 for ev in am.spawn_events)
    assert am.memory_mib() < VRAM_BUDGET_MIB

    anc_after = am.read(z_anc_k)
    ret = 1.0 - float((torch.linalg.norm(anc_after - anc_base) / (torch.linalg.norm(anc_base) + 1e-12)).item())
    assert ret >= 0.999

    pred = am.read(z_ep_k)
    pn = F.normalize(torch.cat((pred.real, pred.imag), dim=-1), dim=-1)
    tn = F.normalize(torch.cat((z_ep_v.real, z_ep_v.imag), dim=-1), dim=-1)
    top1 = float((pn @ tn.T).argmax(dim=1).eq(torch.arange(n_episodes)).float().mean().item())
    assert top1 >= 0.99

    # Surgical forget isolation using unnormalized relative norm check
    sib_before = am.read(z_ep_k[1:])
    fg = am.forget_episode(ep_k[0])
    assert fg["relative_norm"] < 1e-5
    tgt_after = am.read(ep_k[0])
    rel_norm = float(
        (torch.linalg.vector_norm(tgt_after) / torch.clamp(torch.linalg.vector_norm(z_ep_v[0]), min=1e-12)).item()
    )
    assert rel_norm < 1e-5
    sib_after = am.read(z_ep_k[1:])
    sib_cos = F.cosine_similarity(
        torch.cat((sib_after.real, sib_after.imag), dim=-1),
        torch.cat((sib_before.real, sib_before.imag), dim=-1),
    )
    assert float(sib_cos.mean().item()) >= 0.99


def test_compute_alpha_schedule_validation_and_nonnegativity() -> None:
    for sched in ("constant", "annealed", "linear_ramp", "cosine_ramp"):
        vals = compute_alpha_schedule(num_steps=32, alpha=1.0, alpha_min=0.0, schedule=sched)
        assert len(vals) == 32
        assert min(vals) >= 0.0
        assert vals[-1] == pytest.approx(1.0)

    ann = compute_alpha_schedule(num_steps=32, alpha=1.0, alpha_min=0.0, schedule="annealed")
    assert all(v == 0.0 for v in ann[:20])
    assert ann[-1] == pytest.approx(1.0)
    assert all(ann[i] <= ann[i + 1] for i in range(len(ann) - 1))

    with pytest.raises(ValueError, match="Unsupported alpha_schedule"):
        compute_alpha_schedule(num_steps=8, alpha=1.0, schedule="bad_schedule")
    with pytest.raises(ValueError, match="alpha must be >= 0"):
        compute_alpha_schedule(num_steps=8, alpha=-0.1, schedule="annealed")
    with pytest.raises(ValueError, match="alpha_min must be >= 0"):
        compute_alpha_schedule(num_steps=8, alpha=1.0, alpha_min=-0.1, schedule="annealed")
    with pytest.raises(ValueError, match="Unsupported alpha_schedule"):
        SolisCoreConfig(alpha_schedule="invalid")


@pytest.mark.parametrize("device", DEVICES)
def test_annealed_alpha_unit_sphere_k64_and_fast_path(device: str) -> None:
    gen = torch.Generator(device=device).manual_seed(55)
    mems = torch.randn(16, PLATONIC_DIM_256, generator=gen, device=device, dtype=torch.float32)
    q = mems[0] + 0.4 * torch.randn(PLATONIC_DIM_256, generator=gen, device=device, dtype=torch.float32)

    core = SolisCore(
        SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, alpha=1.0, alpha_min=0.0, alpha_schedule="annealed")
    ).to(device)
    core.imprint_memories(mems, passes=4)
    res = core.refine_key(q, num_steps=64, track_lyapunov=True, use_fast_path=False)
    assert res.trace is not None and res.trace.overall_max_norm_error < 1e-6

    if device == "cpu":
        res_fast = core.refine_key(q, num_steps=64, track_lyapunov=False, use_fast_path=True)
        assert float((res_fast.refined_key - res.refined_key).abs().max().item()) < 1e-5


def test_phase5b_receipts_integrity() -> None:
    for rel in (
        "results/experiments/phase5b-mitosis-capacity.json",
        "results/experiments/phase5b-annealed-alpha.json",
    ):
        p = Path(rel)
        assert p.is_file(), f"Missing Phase 5b receipt: {rel}"
        data = json.loads(p.read_text(encoding="utf-8"))
        _assert_no_nan_inf(data)
        assert len(data["preregistration_sha256"]) == 64
        preds = data["preregistered_predictions"]
        assert len(preds) == len(data["predictions_passed"]) + len(data["predictions_failed"])
        assert all(isinstance(pr["passed"], bool) for pr in preds)
