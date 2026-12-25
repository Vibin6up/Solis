"""Phase 1 tests for Arcuate-compatible PlatonicShmBus and ProcrustesChart."""

from __future__ import annotations

import ctypes
import struct
import uuid
import zlib

import numpy as np
import pytest
import torch

from localrsi.bus import (
    PLATONIC_COORDS_OFFSET,
    PLATONIC_CRC_OFFSET,
    PLATONIC_FLAG_PREFILL,
    PLATONIC_FLAG_SOLIS_REFINED,
    PLATONIC_FRAME_SIZE,
    PLATONIC_HEADER_FLAG_BARGE_INVALIDATED,
    PLATONIC_HEADER_SIZE,
    PLATONIC_KEY_BYTES,
    PLATONIC_RANK_K,
    PLATONIC_TAP_MAGIC,
    PLATONIC_TAP_VERSION,
    PlatonicShmBus,
    PlatonicTapFrame,
    PlatonicTapHeader,
    compose_charts,
    compute_nullspace_basis,
    fit_orthogonal_procrustes,
    linear_cka,
    pack_platonic_key_bf16,
    retrieval_metrics,
    unpack_platonic_key_bf16,
    unpack_platonic_key_torch,
)


def test_arcuate_wire_layout_constants_and_bf16_roundtrip() -> None:
    assert PLATONIC_TAP_MAGIC == 0x504C41545F544150
    assert PLATONIC_TAP_VERSION == 1
    assert PLATONIC_RANK_K == 256
    assert PLATONIC_KEY_BYTES == 512
    assert PLATONIC_HEADER_SIZE == 64
    assert PLATONIC_FRAME_SIZE == 576
    assert PLATONIC_COORDS_OFFSET == 36
    assert PLATONIC_CRC_OFFSET == 552
    assert ctypes.sizeof(PlatonicTapHeader) == 64
    assert ctypes.sizeof(PlatonicTapFrame) == 576
    assert PlatonicTapFrame.bf16_coords.offset == 36
    assert PlatonicTapFrame.crc32.offset == 552

    rng = np.random.default_rng(7)
    vec = rng.standard_normal(PLATONIC_RANK_K).astype(np.float32)
    packed = pack_platonic_key_bf16(vec)
    assert len(packed) == 512
    unpacked = unpack_platonic_key_bf16(packed)
    assert unpacked.dtype == np.float32
    assert unpacked.shape == (256,)
    # IEEE-754 bfloat16 has 7 mantissa bits (~0.4% max relative error)
    assert np.allclose(unpacked, vec, rtol=1e-2, atol=1e-2)

    # Exact bit-pattern parity with torch.bfloat16 RNE conversion
    t_vec = torch.from_numpy(vec)
    t_bf16_u16 = t_vec.to(torch.bfloat16).view(torch.uint16).numpy()
    raw_u16 = np.frombuffer(packed, dtype="<u2")
    assert np.array_equal(raw_u16, t_bf16_u16)

    t_out = unpack_platonic_key_torch(packed)
    assert t_out.dtype == torch.float32
    assert torch.allclose(t_out, t_vec.to(torch.bfloat16).to(torch.float32))


def test_shm_bus_producer_consumer_crc_and_barge_in() -> None:
    name = f"solis_test_{uuid.uuid4().hex[:8]}"
    writer = PlatonicShmBus(name=name, capacity=16, d_model=2048, layer_idx=24, create=True)
    reader = PlatonicShmBus(name=name, create=False)
    try:
        assert reader.read_latest() is None
        rng = np.random.default_rng(123)
        vec = rng.standard_normal(PLATONIC_RANK_K).astype(np.float32)

        seq0 = writer.publish_frame(
            seq_id=7,
            token_idx=3,
            token_id=999,
            vec_256=vec,
            residual_norm=1.25,
            flags=PLATONIC_FLAG_PREFILL | PLATONIC_FLAG_SOLIS_REFINED,
        )
        assert seq0 == 0
        frame = reader.read_latest(verify_crc=True)
        assert frame is not None
        assert frame.crc_ok is True
        assert frame.seq_id == 7
        assert frame.token_idx == 3
        assert frame.token_id == 999
        assert frame.layer_idx == 24
        assert frame.flags == (PLATONIC_FLAG_PREFILL | PLATONIC_FLAG_SOLIS_REFINED)
        assert np.allclose(frame.coords, vec, rtol=1e-2, atol=1e-2)

        # Verify raw CRC-32 matches Arcuate layout over [0, 552)
        slot_off = PLATONIC_HEADER_SIZE
        raw_slot = bytes(writer._mv[slot_off : slot_off + PLATONIC_FRAME_SIZE])
        calc_crc = zlib.crc32(raw_slot[:PLATONIC_CRC_OFFSET]) & 0xFFFFFFFF
        (stored_crc,) = struct.unpack_from("<I", raw_slot, PLATONIC_CRC_OFFSET)
        assert calc_crc == stored_crc == frame.crc32

        # Corrupt one byte inside payload -> reader must reject when verify_crc=True
        writer._shm.buf[slot_off + PLATONIC_COORDS_OFFSET] ^= 0xFF
        assert reader.read_latest(verify_crc=True) is None
        corrupted = reader.read_latest(verify_crc=False)
        assert corrupted is not None and corrupted.crc_ok is False

        # Publish valid sequence frames and verify read_for_seq
        writer.publish_frame(seq_id=7, token_idx=4, token_id=1000, vec_256=vec)
        writer.publish_frame(seq_id=8, token_idx=0, token_id=1001, vec_256=vec)
        seq7_frames = reader.read_for_seq(seq_id=7, min_token_idx=4, verify_crc=True)
        assert len(seq7_frames) == 1
        assert seq7_frames[0].token_idx == 4

        # Barge-in flush < 0.5 ms and invalidates prior reads
        flush_ms = writer.flush_barge_in()
        assert flush_ms < 0.5, f"flush_barge_in took {flush_ms:.3f} ms"
        assert writer.flags & PLATONIC_HEADER_FLAG_BARGE_INVALIDATED
        assert reader.read_latest() is None

        # RTT sanity check
        rtt = writer.benchmark_rtt(n_frames=200)
        assert rtt["crc_pass_rate"] == 1.0
        assert rtt["p50_us"] < 500.0
    finally:
        reader.close(unlink=False)
        writer.close(unlink=True)


def test_procrustes_isometry_chain_and_nullspace() -> None:
    torch.manual_seed(42)
    n, d = 128, 64
    x = torch.randn(n, d, dtype=torch.float32)
    g = torch.randn(d, d, dtype=torch.float64)
    q_true, _ = torch.linalg.qr(g)
    mu_shift = torch.randn(d, dtype=torch.float32) * 0.5
    scale_true = 1.75
    y = mu_shift + scale_true * (x.to(torch.float64) @ q_true).to(torch.float32)

    chart = fit_orthogonal_procrustes(x, y, dtype=torch.float32)
    assert chart.orthogonality_error() < 1e-6
    assert abs(chart.scale - scale_true) < 1e-5
    y_hat = chart.transform(x)
    assert torch.allclose(y_hat, y, atol=1e-4)
    x_back = chart.inverse_transform(y_hat)
    assert torch.allclose(x_back, x, atol=1e-4)

    metrics = retrieval_metrics(y_hat, y)
    assert metrics["top1"] == 1.0
    assert metrics["top5"] == 1.0
    assert metrics["mean_cosine"] > 0.99999
    assert linear_cka(x, y) > 0.99999

    # Chain A -> B -> C
    g2 = torch.randn(d, d, dtype=torch.float64)
    q2, _ = torch.linalg.qr(g2)
    z = torch.randn(d, dtype=torch.float32) * 0.3 + 0.8 * (y.to(torch.float64) @ q2).to(torch.float32)
    chart_bc = fit_orthogonal_procrustes(y, z, dtype=torch.float32)
    chart_ac = compose_charts(chart, chart_bc, dtype=torch.float32)
    z_hat = chart_ac.transform(x)
    assert torch.allclose(z_hat, z, atol=1e-4)

    # Nullspace basis orthogonality and exact nullity
    low_rank = torch.randn(20, 12, dtype=torch.float32) @ torch.randn(12, 32, dtype=torch.float32)
    n_basis = compute_nullspace_basis(low_rank, rank=12, dtype=torch.float32)
    assert n_basis.shape == (32, 20)
    gram_err = float(torch.linalg.norm(n_basis.T @ n_basis - torch.eye(20)).item())
    assert gram_err < 1e-5
    centered = low_rank - low_rank.mean(dim=0, keepdim=True)
    null_err = float(torch.linalg.norm(centered @ n_basis).item())
    assert null_err < 1e-4
