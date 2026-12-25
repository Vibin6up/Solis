"""Phase 0 tests for SpinorLLGIntegrator, KagomeCoupling, AnalyticalLaplacian9Pt, and Vocabulary."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from localrsi import PLATONIC_DIM_256, SOLIS_IDENTITY, VRAM_BUDGET_MIB
from localrsi.solis import (
    AnalyticalLaplacian9Pt,
    HolographicField,
    KagomeCoupling,
    MultiScaleKagomeCoupling,
    PhaseTrajectory,
    SpinorLLGIntegrator,
    StructuralVocabulary,
    VerificationStatus,
    cayley_step,
    create_seed_w01,
    platonic_to_bloch,
    rodrigues_step,
    to_wire_bf16,
)

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


def _random_unit_spins(shape: tuple[int, ...], device: str, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    raw = torch.randn(*shape, 3, generator=gen, device=device, dtype=torch.float32)
    return raw / torch.linalg.vector_norm(raw, ord=2, dim=-1, keepdim=True)


def test_identity_and_phase0_vram_budget() -> None:
    assert "Solis" in SOLIS_IDENTITY
    llg = SpinorLLGIntegrator(omega=1.0, gamma=1.0, alpha=0.15, dt=0.05)
    kagome = MultiScaleKagomeCoupling(lx=4, ly=4, num_scales=3)
    lap = AnalyticalLaplacian9Pt(h=1.0, boundary="periodic")
    holo = HolographicField(
        key_dim=PLATONIC_DIM_256,
        val_dim=PLATONIC_DIM_256,
        decay_rates=(0.1, 0.01, 0.001, 0.0),
    )
    total_mib = (
        llg.memory_bytes() + kagome.memory_bytes() + lap.memory_bytes() + holo.memory_bytes()
    ) / (1024 * 1024)
    assert total_mib < VRAM_BUDGET_MIB, f"Phase 0 footprint {total_mib:.3f} MiB exceeds {VRAM_BUDGET_MIB} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_hopf_map_platonic_to_bloch_unit_sphere(device: str) -> None:
    gen = torch.Generator(device=device)
    gen.manual_seed(7)
    keys = torch.randn(16, PLATONIC_DIM_256, generator=gen, device=device, dtype=torch.float32)
    spins, norms = platonic_to_bloch(keys)
    assert spins.dtype == torch.float32
    assert spins.shape == (16, PLATONIC_DIM_256 // 4, 3)
    assert norms.shape == (16, PLATONIC_DIM_256 // 4)
    max_err = float((torch.linalg.vector_norm(spins, ord=2, dim=-1) - 1.0).abs().max().item())
    assert max_err < 1e-6, f"Hopf projection max norm error {max_err:.3e}"
    assert to_wire_bf16(keys).dtype == torch.bfloat16


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["cayley", "rodrigues"])
@pytest.mark.parametrize(
    "omega,gamma,alpha,label",
    [
        (1.0, 1.0, 0.15, "mixed"),
        (1.0, 1.0, 0.0, "pure_precession"),
        (0.5, 0.0, 0.4, "pure_damping"),
    ],
)
def test_unit_sphere_preserved_k64_static_field(
    device: str,
    method: str,
    omega: float,
    gamma: float,
    alpha: float,
    label: str,
) -> None:
    s0 = _random_unit_spins((8, 64), device=device, seed=101)
    gen = torch.Generator(device=device)
    gen.manual_seed(202)
    h_eff = torch.randn(8, 64, 3, generator=gen, device=device, dtype=torch.float32)

    integrator = SpinorLLGIntegrator(
        omega=omega,
        gamma=gamma,
        alpha=alpha,
        dt=0.05,
        method=method,
        strict_fp32=True,
    ).to(device)
    s_final, trace = integrator.evolve(s0, h_eff, num_steps=64)

    assert s_final.dtype == torch.float32
    final_err = float((torch.linalg.vector_norm(s_final, ord=2, dim=-1) - 1.0).abs().max().item())
    assert final_err < 1e-6, f"{device}/{method}/{label} final max norm error: {final_err:.3e}"
    assert trace.overall_max_norm_error < 1e-6, (
        f"{device}/{method}/{label} overall max norm error: {trace.overall_max_norm_error:.3e}"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("method", ["cayley", "rodrigues"])
def test_unit_sphere_preserved_k64_kagome_coupled(device: str, method: str) -> None:
    kagome = MultiScaleKagomeCoupling(
        lx=4,
        ly=4,
        num_scales=3,
        j_rgb_per_scale=[(-1.0, -0.8, -1.2), (-0.6, -1.0, -0.9), (-1.1, -0.7, -0.8)],
        j_z=0.25,
        periodic=True,
    ).to(device)
    s0 = _random_unit_spins((4, 3, kagome.num_sites), device=device, seed=303)
    integrator = SpinorLLGIntegrator(
        omega=0.5,
        gamma=1.0,
        alpha=0.2,
        dt=0.05,
        method=method,
        midpoint=True,
    ).to(device)

    s_final, trace = integrator.evolve(s0, lambda s, _k: kagome.effective_field(s), num_steps=64)
    final_err = float((torch.linalg.vector_norm(s_final, ord=2, dim=-1) - 1.0).abs().max().item())
    assert final_err < 1e-6, f"{device}/{method}/kagome final err {final_err:.3e}"
    assert trace.overall_max_norm_error < 1e-6, (
        f"{device}/{method}/kagome overall err {trace.overall_max_norm_error:.3e}"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_strict_fp32_rejects_bf16_and_fp16(device: str) -> None:
    integrator = SpinorLLGIntegrator().to(device)
    s = _random_unit_spins((2, 4), device=device, seed=1)
    h = torch.zeros_like(s)
    with pytest.raises(TypeError):
        integrator.step(s.to(torch.bfloat16), h.to(torch.bfloat16))
    with pytest.raises(TypeError):
        integrator.step(s.to(torch.float16), h.to(torch.float16))
    with pytest.raises(TypeError):
        cayley_step(s.to(torch.bfloat16), h.to(torch.bfloat16), 0.05)
    with pytest.raises(TypeError):
        rodrigues_step(s.to(torch.bfloat16), h.to(torch.bfloat16), 0.05)


@pytest.mark.parametrize("device", DEVICES)
def test_lyapunov_contraction_vs_conservative_precession(device: str) -> None:
    s0 = _random_unit_spins((4, 32), device=device, seed=55)
    h_eff = torch.zeros_like(s0)
    h_eff[..., 2] = 1.5  # Align spins toward +z

    damped = SpinorLLGIntegrator(omega=0.0, gamma=1.0, alpha=0.8, dt=0.1, method="cayley").to(device)
    s_damped, trace_damped = damped.evolve(s0, h_eff, num_steps=64, tol=1e-5)
    assert trace_damped.energies[-1] < trace_damped.energies[0]
    for e_prev, e_next in zip(trace_damped.energies, trace_damped.energies[1:]):
        assert e_next <= e_prev + 1e-6
    assert trace_damped.mean_lyapunov < 0.0
    assert trace_damped.converged is True
    assert trace_damped.needs_verification is False
    assert float(s_damped[..., 2].mean().item()) > 0.99

    conservative = SpinorLLGIntegrator(omega=0.0, gamma=1.0, alpha=0.0, dt=0.05, method="cayley").to(device)
    _, trace_cons = conservative.evolve(s0, h_eff, num_steps=64, tol=1e-6)
    e0 = trace_cons.energies[0]
    max_energy_drift = max(abs(e - e0) for e in trace_cons.energies)
    assert max_energy_drift < 1e-5, f"Conservative energy drift {max_energy_drift:.3e}"
    assert trace_cons.converged is False
    assert trace_cons.needs_verification is True


@pytest.mark.parametrize("device", DEVICES)
def test_kagome_topology_symmetry_and_frustration(device: str) -> None:
    kagome = KagomeCoupling(lx=4, ly=4, j_r=-1.0, j_g=-0.8, j_b=-1.2, periodic=True).to(device)
    assert kagome.num_sites == 48
    assert torch.all(kagome.degrees() == 4)

    mat = kagome.dense_coupling_matrix()
    assert torch.allclose(mat, mat.T, atol=1e-6)

    # Ideal 120-degree coplanar state on sublattices A, B, C
    s_120 = torch.zeros(1, kagome.num_sites, 3, device=device, dtype=torch.float32)
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    for sub, ang in enumerate(angles):
        s_120[0, sub::3, 0] = math.cos(ang)
        s_120[0, sub::3, 1] = math.sin(ang)

    m_120 = kagome.frustration_metrics(s_120)
    assert m_120["mean_triangle_spin_sum"] < 1e-5
    assert m_120["magnetization"] < 1e-5
    assert kagome.classify_regime(s_120) == "frustrated_120_plateau"

    # Ferromagnetic state
    s_fm = torch.zeros(1, kagome.num_sites, 3, device=device, dtype=torch.float32)
    s_fm[..., 2] = 1.0
    m_fm = kagome.frustration_metrics(s_fm)
    assert abs(m_fm["mean_triangle_spin_sum"] - 3.0) < 1e-5
    assert abs(m_fm["magnetization"] - 1.0) < 1e-5
    assert kagome.classify_regime(s_fm) == "ferromagnetic_locked"
    # Antiferromagnetic J < 0 favors 120-degree frustrated state over FM
    assert m_120["energy_per_site"] < m_fm["energy_per_site"]


@pytest.mark.parametrize("device", DEVICES)
def test_analytical_laplacian_9pt(device: str) -> None:
    lap_p = AnalyticalLaplacian9Pt(h=0.5, boundary="periodic").to(device)
    assert lap_p.memory_bytes() == 0

    const_field = torch.full((2, 16, 16), 3.25, device=device, dtype=torch.float32)
    assert torch.allclose(lap_p(const_field), torch.zeros_like(const_field), atol=1e-5)

    # Exact quadratic polynomial interior check: Delta(x^2 + y^2) = 4
    lap_n = AnalyticalLaplacian9Pt(h=0.25, boundary="neumann").to(device)
    coords = torch.arange(16, device=device, dtype=torch.float32) * 0.25
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    quad = xx * xx + yy * yy
    out = lap_n(quad)
    interior = out[2:-2, 2:-2]
    assert torch.allclose(interior, torch.full_like(interior, 4.0), atol=1e-4)

    # Negative semi-definiteness on periodic grid: <u, L u> <= 0
    gen = torch.Generator(device=device)
    gen.manual_seed(99)
    u = torch.randn(4, 16, 16, generator=gen, device=device, dtype=torch.float32)
    quad_form = (u * lap_p(u)).sum(dim=(-1, -2))
    assert torch.all(quad_form <= 1e-4)


def test_vocabulary_schema_roundtrip_and_promotion_gate(tmp_path: Path) -> None:
    w01 = create_seed_w01()
    assert w01.word_id == "W01"
    assert w01.promoted is False
    assert w01.verified_domains() == []
    assert w01.can_promote(min_domains=2) is False

    vocab = StructuralVocabulary()
    vocab.register(w01)

    # Promotion must fail before independent Lean verification of >= 2 readings
    with pytest.raises(ValueError, match="Cannot promote W01"):
        vocab.promote("W01", min_domains=2)

    # Global-phase-shifted trajectory should still match with coherence 1.0
    shifted = PhaseTrajectory(
        num_scales=w01.trajectory.num_scales,
        num_steps=w01.trajectory.num_steps,
        platonic_dim=w01.trajectory.platonic_dim,
        phases=[[p + 1.234 for p in row] for row in w01.trajectory.phases],
    )
    matches = vocab.match(shifted, top_k=1)
    assert matches[0][0] == "W01"
    assert matches[0][1] > 1.0 - 1e-6

    # JSON round-trip
    out_file = tmp_path / "vocab.json"
    vocab.save_json(out_file)
    loaded = StructuralVocabulary.load_json(out_file)
    loaded_w01 = loaded.get("W01")
    assert loaded_w01.name == w01.name
    assert set(loaded_w01.readings.keys()) == {"list_algebra", "group_algebra", "matrix_transpose"}

    # Verify both readings independently -> promotion allowed
    loaded_w01.readings["list_algebra"].status = VerificationStatus.VERIFIED
    with pytest.raises(ValueError, match="Cannot promote W01"):
        loaded.promote("W01", min_domains=2)
    loaded_w01.readings["group_algebra"].status = VerificationStatus.VERIFIED
    promoted = loaded.promote("W01", min_domains=2)
    assert promoted.promoted is True
    assert len(loaded.list_words(promoted_only=True)) == 1
