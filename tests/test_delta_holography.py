"""Phase 0 tests for multi-scale associative delta-rule HolographicField."""

from __future__ import annotations

import math

import pytest
import torch

from localrsi.solis import HolographicField, complex_to_real, real_to_complex

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))]


def _randn_complex(shape: tuple[int, ...], device: str, seed: int = 0) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    re = torch.randn(*shape, generator=gen, device=device, dtype=torch.float32)
    im = torch.randn(*shape, generator=gen, device=device, dtype=torch.float32)
    return torch.complex(re, im).to(torch.complex64)


def _orthonormal_complex_keys(num_keys: int, dim: int, device: str, seed: int = 123) -> torch.Tensor:
    mat = _randn_complex((dim, num_keys), device=device, seed=seed)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q.T.contiguous()  # (num_keys, dim)


@pytest.mark.parametrize("device", DEVICES)
def test_one_shot_recall_and_real_complex_interop(device: str) -> None:
    field = HolographicField(key_dim=64, val_dim=64, decay_rates=(0.1, 0.01, 0.0)).to(device)
    k = _randn_complex((64,), device=device, seed=1)
    v = _randn_complex((64,), device=device, seed=2)

    res = field.write(k, v)
    assert res.effective_writes == 3
    assert all(not skipped for skipped in res.skipped_bands)

    recalled = field.read(k)
    err = float(torch.linalg.vector_norm(recalled - v).item())
    assert err < 1e-5, f"One-shot recall error {err:.3e}"

    # Verify real <-> complex packing helper
    packed = complex_to_real(k)
    assert packed.shape == (128,)
    assert torch.allclose(real_to_complex(packed), k, atol=1e-6)
    recalled_from_packed = field.read(packed)
    assert torch.allclose(recalled_from_packed, recalled, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_zero_duplicate_write_thresholded_and_unthresholded(device: str) -> None:
    k = _randn_complex((128,), device=device, seed=10)
    v = _randn_complex((128,), device=device, seed=11)

    # Thresholded (default 1e-6): exact zero delta and bit-exact unchanged field
    field_t = HolographicField(
        key_dim=128,
        val_dim=128,
        decay_rates=(0.1, 0.01, 0.001, 0.0),
        write_threshold=1e-6,
    ).to(device)
    first = field_t.write(k, v)
    assert first.effective_writes == 4
    snapshot = field_t.field.clone()

    second = field_t.write(k, v)
    assert second.effective_writes == 0
    assert all(second.skipped_bands)
    assert float(second.delta_norms.max().item()) == 0.0
    assert torch.equal(field_t.field, snapshot)

    # Unthresholded (write_threshold=0.0): raw relative delta Frobenius norm < 1e-6
    field_u = HolographicField(
        key_dim=128,
        val_dim=128,
        decay_rates=(0.1, 0.01, 0.001, 0.0),
        write_threshold=0.0,
    ).to(device)
    v_norm = float(torch.linalg.vector_norm(v).item())
    field_u.write(k, v)
    dup = field_u.write(k, v)
    max_raw_rel_delta = float(dup.delta_norms.max().item()) / v_norm
    assert max_raw_rel_delta < 1e-6, f"Unthresholded duplicate rel delta {max_raw_rel_delta:.3e}"

    # Unit-norm value: absolute raw duplicate delta < 1e-6
    v_unit = v / v_norm
    field_u.reset()
    field_u.write(k, v_unit)
    dup_unit = field_u.write(k, v_unit)
    assert float(dup_unit.delta_norms.max().item()) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_orthogonal_capacity_64_in_128(device: str) -> None:
    dim = 128
    n_items = 64
    field = HolographicField(key_dim=dim, val_dim=dim, decay_rates=(0.01, 0.0)).to(device)
    keys = _orthonormal_complex_keys(n_items, dim, device=device, seed=21)
    vals = _randn_complex((n_items, dim), device=device, seed=22)

    field.write_batch(keys, vals)
    recalled = field.read(keys)
    max_err = float(torch.linalg.vector_norm(recalled - vals, dim=-1).max().item())
    assert max_err < 1e-5, f"Orthogonal 64/128 max recall error {max_err:.3e}"


@pytest.mark.parametrize("device", DEVICES)
def test_correlated_keys_delta_rule_beats_hebbian(device: str) -> None:
    dim = 64
    n_items = 20
    # Correlated keys share a strong common component
    common = _randn_complex((1, dim), device=device, seed=30)
    common = common / torch.linalg.vector_norm(common)
    keys = common + 0.35 * _randn_complex((n_items, dim), device=device, seed=31)
    keys = keys / torch.linalg.vector_norm(keys, dim=-1, keepdim=True)
    vals = _randn_complex((n_items, dim), device=device, seed=32)

    # Naive additive Hebbian memory
    hebb = torch.zeros((dim, dim), device=device, dtype=torch.complex64)
    for i in range(n_items):
        hebb.add_(torch.outer(vals[i], keys[i].conj()))
    hebb_pred = keys @ hebb.T
    hebb_err = float(torch.linalg.vector_norm(hebb_pred - vals, dim=-1).mean().item())

    # Multi-pass delta-rule holographic field
    field = HolographicField(key_dim=dim, val_dim=dim, decay_rates=(0.0,), learning_rates=0.8).to(device)
    for _ in range(15):
        field.write_batch(keys, vals)
    delta_pred = field.read(keys)
    delta_err = float(torch.linalg.vector_norm(delta_pred - vals, dim=-1).mean().item())

    assert delta_err < hebb_err * 0.1, (
        f"Delta error {delta_err:.4e} did not beat Hebbian error {hebb_err:.4e} by 10x"
    )


@pytest.mark.parametrize("device", DEVICES)
def test_multiscale_exponential_decay(device: str) -> None:
    rates = (0.5, 0.05, 0.0)
    dt = 2.0
    field = HolographicField(key_dim=64, val_dim=64, decay_rates=rates).to(device)
    k = _randn_complex((64,), device=device, seed=40)
    v = _randn_complex((64,), device=device, seed=41)

    field.write(k, v)
    field.decay(dt)

    for s, gamma in enumerate(rates):
        recalled_s = field.read(k, band=s)
        expected_scale = math.exp(-gamma * dt)
        err = float(torch.linalg.vector_norm(recalled_s - expected_scale * v).item())
        assert err < 1e-5, f"Band {s} decay mismatch: {err:.3e}"


@pytest.mark.parametrize("device", DEVICES)
def test_forget_removes_target_and_preserves_orthogonal(device: str) -> None:
    keys = _orthonormal_complex_keys(3, 64, device=device, seed=50)
    vals = _randn_complex((3, 64), device=device, seed=51)
    field = HolographicField(key_dim=64, val_dim=64, decay_rates=(0.05, 0.0)).to(device)
    field.write_batch(keys, vals)

    field.forget(keys[1])
    v1_norm = float(torch.linalg.vector_norm(vals[1]).item())
    err_deleted_rel = float(torch.linalg.vector_norm(field.read(keys[1])).item()) / v1_norm
    err_kept_0 = float(torch.linalg.vector_norm(field.read(keys[0]) - vals[0]).item())
    err_kept_2 = float(torch.linalg.vector_norm(field.read(keys[2]) - vals[2]).item())

    assert err_deleted_rel < 1e-6, f"Deleted key still recalled with rel norm {err_deleted_rel:.3e}"
    assert err_kept_0 < 1e-5
    assert err_kept_2 < 1e-5


@pytest.mark.parametrize("device", DEVICES)
def test_rank_and_energy_pruning(device: str) -> None:
    dim = 64
    keys = _orthonormal_complex_keys(10, dim, device=device, seed=60)
    vals = _randn_complex((10, dim), device=device, seed=61)
    # 8 strong modes + 2 tiny modes
    scales = torch.tensor([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 1e-3, 1e-4], device=device)
    vals = vals * scales.unsqueeze(-1)

    field = HolographicField(key_dim=dim, val_dim=dim, decay_rates=(0.0,)).to(device)
    field.write_batch(keys, vals)
    assert field.effective_ranks()[0] == 10

    # Unnormalized complex Gaussian rows have norm ~= sqrt(2*dim) ~= 11.3,
    # so the 2 tiny modes have singular values ~0.011 and ~0.0011 while the 8 strong modes are >= 30.
    stats = field.prune(min_singular_value=0.1)
    assert stats.band_old_ranks == [10]
    assert stats.band_new_ranks == [8]
    assert stats.retained_energy_ratios[0] > 0.999999
    assert field.effective_ranks() == [8]

    stats_max = field.prune(max_rank=4)
    assert stats_max.band_new_ranks == [4]
    assert field.effective_ranks() == [4]

    stats_energy = field.prune(energy_threshold=0.5)
    assert stats_energy.band_new_ranks[0] <= 4
    assert stats_energy.retained_energy_ratios[0] >= 0.5


def test_memory_footprint_256x256_4band_under_5mib() -> None:
    field = HolographicField(
        key_dim=256,
        val_dim=256,
        decay_rates=(0.1, 0.01, 0.001, 0.0),
    )
    mib = field.memory_bytes() / (1024 * 1024)
    # 4 * 256 * 256 * 8 bytes = 2 MiB exact for field buffer + 16 bytes band_weights
    assert mib < 5.0, f"HolographicField footprint {mib:.3f} MiB exceeds 5 MiB"
