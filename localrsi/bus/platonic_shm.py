"""Arcuate byte-compatible POSIX ``/dev/shm`` Platonic key ring buffer.

Matches ``arcuate/platonic/shm_tap_ring.py`` and ``arcuate/shm_bus.py``
byte-for-byte:
- 64-byte cache-line-aligned header (``magic = 0x504C41545F544150``, ``"PLAT_TAP"``)
- 576-byte cache-line-aligned frames (9 x 64 B)
- 512-byte little-endian IEEE-754 RNE ``bfloat16`` payload (256 PCs) at offset 36
- CRC-32 checksum over bytes ``[0, 552)`` stored at offset 552
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
import struct
import time
import zlib
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor

PLATONIC_TAP_MAGIC = 0x504C41545F544150  # "PLAT_TAP"
PLATONIC_TAP_VERSION = 1
PLATONIC_RANK_K = 256
PLATONIC_KEY_BYTES = PLATONIC_RANK_K * 2  # 512 bytes
PLATONIC_HEADER_SIZE = 64
PLATONIC_FRAME_SIZE = 576
PLATONIC_COORDS_OFFSET = 36
PLATONIC_CRC_OFFSET = 552

# Frame flags (shared with Strata C++ tap & Arcuate; bit 5 reserved for Solis)
PLATONIC_FLAG_NONE = 0
PLATONIC_FLAG_PREFILL = 1 << 0
PLATONIC_FLAG_MTP_DRAFT = 1 << 1
PLATONIC_FLAG_SINK_TOKEN = 1 << 2
PLATONIC_FLAG_EOS = 1 << 3
PLATONIC_FLAG_RESUMED = 1 << 4
PLATONIC_FLAG_SOLIS_REFINED = 1 << 5

# Header flags
PLATONIC_HEADER_FLAG_BARGE_INVALIDATED = 1 << 0


class PlatonicTapHeader(ctypes.Structure):
    """Cache-line-aligned (64 B) header at offset 0 of ``/dev/shm/strata_platonic_tap``."""

    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_uint64),
        ("version", ctypes.c_uint32),
        ("capacity", ctypes.c_uint32),
        ("d_model", ctypes.c_uint32),
        ("layer_idx", ctypes.c_uint16),
        ("rank_k", ctypes.c_uint16),
        ("write_seq", ctypes.c_uint64),
        ("barge_epoch", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("valid_seq_floor", ctypes.c_uint64),
        ("_reserved", ctypes.c_uint8 * 12),
    ]


class PlatonicTapFrame(ctypes.Structure):
    """Cache-line-aligned (576 B = 9 x 64 B) latent coordinate frame."""

    _layout_ = "ms"
    _pack_ = 1
    _fields_ = [
        ("seq_id", ctypes.c_uint64),
        ("token_idx", ctypes.c_int64),
        ("token_id", ctypes.c_int32),
        ("layer_idx", ctypes.c_uint16),
        ("rank_k", ctypes.c_uint16),
        ("monotonic_ns", ctypes.c_uint64),
        ("residual_norm", ctypes.c_float),
        ("bf16_coords", ctypes.c_uint16 * PLATONIC_RANK_K),
        ("flags", ctypes.c_uint32),
        ("crc32", ctypes.c_uint32),
        ("_pad", ctypes.c_uint8 * 20),
    ]


assert ctypes.sizeof(PlatonicTapHeader) == PLATONIC_HEADER_SIZE
assert ctypes.sizeof(PlatonicTapFrame) == PLATONIC_FRAME_SIZE
assert PlatonicTapFrame.bf16_coords.offset == PLATONIC_COORDS_OFFSET
assert PlatonicTapFrame.crc32.offset == PLATONIC_CRC_OFFSET

_HEADER_STRUCT = struct.Struct("<QIIIHHQQIQ12s")
_HEADER_SEQ_STRUCT = struct.Struct("<QQI")  # write_seq(24), barge_epoch(32), flags(40)
_HEADER_BARGE_STRUCT = struct.Struct("<QQIQ")  # write_seq(24)..valid_seq_floor(44)
_FRAME_BODY_STRUCT = struct.Struct(f"<QqiHHQf{PLATONIC_KEY_BYTES}sI")
_FRAME_TAIL_STRUCT = struct.Struct("<I20s")
_ZERO_12 = b"\x00" * 12
_ZERO_20 = b"\x00" * 20

assert _HEADER_STRUCT.size == PLATONIC_HEADER_SIZE
assert _FRAME_BODY_STRUCT.size == PLATONIC_CRC_OFFSET
assert _FRAME_BODY_STRUCT.size + _FRAME_TAIL_STRUCT.size == PLATONIC_FRAME_SIZE


@dataclass
class PlatonicFrame:
    """Decoded 256-PC Platonic key frame read from ``/dev/shm``."""

    seq_id: int
    token_idx: int
    token_id: int
    layer_idx: int
    rank_k: int
    monotonic_ns: int
    residual_norm: float
    coords: np.ndarray
    flags: int
    crc32: int
    crc_ok: bool
    latency_us: float

    def to_torch(self, device: str | torch.device | None = None) -> Tensor:
        """Return the 256-PC vector as a contiguous ``fp32`` tensor."""
        return torch.as_tensor(self.coords, dtype=torch.float32, device=device).clone()


def _to_f32_array_256(vec_256: np.ndarray | Tensor | Sequence[float]) -> np.ndarray:
    if isinstance(vec_256, Tensor):
        arr = vec_256.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().reshape(-1)
    else:
        arr = np.ascontiguousarray(np.asarray(vec_256, dtype=np.float32).reshape(-1))
    if arr.size != PLATONIC_RANK_K:
        raise ValueError(f"platonic_key must have {PLATONIC_RANK_K} floats, got {arr.size}.")
    return arr


def _f32_to_bf16_u16(vec_256: np.ndarray | Tensor | Sequence[float]) -> np.ndarray:
    """Convert float32[256] vector to IEEE-754 bfloat16 uint16 bit patterns (RNE)."""
    arr = _to_f32_array_256(vec_256)
    u32 = arr.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    rounded = (u32 + rounding_bias) >> np.uint32(16)
    nan_bf16 = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.where(is_nan, nan_bf16, rounded).astype("<u2", copy=False)


def pack_platonic_key_bf16(vec_256: np.ndarray | Tensor | Sequence[float]) -> bytes:
    """Pack a 256-D float vector into an exact 512-byte little-endian bfloat16 payload."""
    return _f32_to_bf16_u16(vec_256).tobytes()


def unpack_platonic_key_bf16(raw_512_bytes: bytes | bytearray | memoryview) -> np.ndarray:
    """Unpack a 512-byte little-endian bfloat16 payload into ``float32[256]``."""
    if len(raw_512_bytes) != PLATONIC_KEY_BYTES:
        raise ValueError(
            f"Expected {PLATONIC_KEY_BYTES} bytes for Platonic key, got {len(raw_512_bytes)}."
        )
    u16 = np.frombuffer(raw_512_bytes, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).copy()


def unpack_platonic_key_torch(
    raw_512_bytes: bytes | bytearray | memoryview,
    device: str | torch.device | None = None,
) -> Tensor:
    """Unpack a 512-byte little-endian bfloat16 payload directly into ``fp32`` tensor."""
    return torch.from_numpy(unpack_platonic_key_bf16(raw_512_bytes)).to(
        device=device, dtype=torch.float32
    )


class PlatonicShmBus:
    """Lock-free POSIX ``/dev/shm`` ring buffer compatible with Arcuate ``PlatonicTapRing``."""

    def __init__(
        self,
        name: str = "strata_platonic_tap",
        capacity: int = 256,
        d_model: int = 2048,
        layer_idx: int = 24,
        rank_k: int = PLATONIC_RANK_K,
        create: bool = True,
    ) -> None:
        shm_name = name.lstrip("/")
        if not shm_name:
            raise ValueError("SharedMemory name must be non-empty.")
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}.")
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}.")
        if rank_k != PLATONIC_RANK_K:
            raise ValueError(f"rank_k must be {PLATONIC_RANK_K}, got {rank_k}.")

        self.name = shm_name
        self._closed = False

        if create:
            total_size = PLATONIC_HEADER_SIZE + capacity * PLATONIC_FRAME_SIZE
            try:
                self._shm = SharedMemory(name=shm_name, create=True, size=total_size)
            except FileExistsError:
                stale = SharedMemory(name=shm_name, create=False)
                stale.close()
                stale.unlink()
                self._shm = SharedMemory(name=shm_name, create=True, size=total_size)

            self.capacity = int(capacity)
            self.d_model = int(d_model)
            self.layer_idx = int(layer_idx)
            self.rank_k = int(rank_k)

            self._mv = memoryview(self._shm.buf)
            self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, 0))
            ctypes.memset(self._base_addr, 0, total_size)
            _HEADER_STRUCT.pack_into(
                self._shm.buf,
                0,
                PLATONIC_TAP_MAGIC,
                PLATONIC_TAP_VERSION,
                self.capacity,
                self.d_model,
                self.layer_idx,
                self.rank_k,
                0,
                0,
                0,
                0,
                _ZERO_12,
            )
        else:
            try:
                self._shm = SharedMemory(name=shm_name, create=False, track=False)
            except TypeError:
                self._shm = SharedMemory(name=shm_name, create=False)
                from multiprocessing import resource_tracker

                try:
                    resource_tracker.unregister(self._shm._name, "shared_memory")
                except Exception:
                    pass

            self._mv = memoryview(self._shm.buf)
            self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._shm.buf, 0))
            (
                magic,
                version,
                cap,
                hdr_d_model,
                hdr_layer_idx,
                hdr_rank_k,
                _,
                _,
                _,
                _,
                _,
            ) = _HEADER_STRUCT.unpack_from(self._shm.buf, 0)
            if magic != PLATONIC_TAP_MAGIC or version != PLATONIC_TAP_VERSION:
                self._mv.release()
                self._shm.close()
                raise RuntimeError(
                    f"Invalid PlatonicShmBus header (magic={magic:#x}, version={version})."
                )
            if cap <= 0 or hdr_rank_k != PLATONIC_RANK_K:
                self._mv.release()
                self._shm.close()
                raise RuntimeError(
                    f"Unsupported PlatonicShmBus geometry (capacity={cap}, rank_k={hdr_rank_k})."
                )
            expected_size = PLATONIC_HEADER_SIZE + cap * PLATONIC_FRAME_SIZE
            if self._shm.size < expected_size:
                self._mv.release()
                self._shm.close()
                raise RuntimeError(
                    f"SharedMemory size {self._shm.size} < expected {expected_size}."
                )
            self.capacity = int(cap)
            self.d_model = int(hdr_d_model)
            self.layer_idx = int(hdr_layer_idx)
            self.rank_k = int(hdr_rank_k)

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("PlatonicShmBus is closed.")

    def _read_seq_state(self) -> tuple[int, int, int, int]:
        return _HEADER_BARGE_STRUCT.unpack_from(self._shm.buf, 24)

    @property
    def write_seq(self) -> int:
        self._ensure_open()
        w_seq, _, _, _ = self._read_seq_state()
        return int(w_seq)

    @property
    def barge_epoch(self) -> int:
        self._ensure_open()
        _, epoch, _, _ = self._read_seq_state()
        return int(epoch)

    @property
    def flags(self) -> int:
        self._ensure_open()
        _, _, hdr_flags, _ = self._read_seq_state()
        return int(hdr_flags)

    def _slot_offset(self, frame_seq: int) -> int:
        return PLATONIC_HEADER_SIZE + (frame_seq % self.capacity) * PLATONIC_FRAME_SIZE

    def publish_frame(
        self,
        seq_id: int,
        token_idx: int,
        token_id: int,
        vec_256: np.ndarray | Tensor | Sequence[float],
        residual_norm: float = 1.0,
        flags: int = PLATONIC_FLAG_NONE,
    ) -> int:
        """Pack ``vec_256`` to IEEE-754 RNE bfloat16, append CRC-32, and publish a frame."""
        self._ensure_open()
        bf16_bytes = pack_platonic_key_bf16(vec_256)
        write_seq, barge_epoch, hdr_flags, _ = self._read_seq_state()
        slot_off = self._slot_offset(write_seq)
        now_ns = time.monotonic_ns()

        _FRAME_BODY_STRUCT.pack_into(
            self._shm.buf,
            slot_off,
            int(seq_id),
            int(token_idx),
            int(token_id),
            self.layer_idx,
            self.rank_k,
            now_ns,
            float(residual_norm),
            bf16_bytes,
            int(flags),
        )
        crc = zlib.crc32(self._mv[slot_off : slot_off + PLATONIC_CRC_OFFSET]) & 0xFFFFFFFF
        _FRAME_TAIL_STRUCT.pack_into(
            self._shm.buf,
            slot_off + PLATONIC_CRC_OFFSET,
            crc,
            _ZERO_20,
        )

        new_flags = hdr_flags & ~PLATONIC_HEADER_FLAG_BARGE_INVALIDATED
        _HEADER_SEQ_STRUCT.pack_into(
            self._shm.buf,
            24,
            write_seq + 1,
            barge_epoch,
            new_flags,
        )
        return int(write_seq)

    def _decode_slot(
        self,
        frame_seq: int,
        epoch_before: int,
        verify_crc: bool,
    ) -> PlatonicFrame | None:
        slot_off = self._slot_offset(frame_seq)
        raw = bytes(self._mv[slot_off : slot_off + PLATONIC_FRAME_SIZE])

        w_after, epoch_after, _, valid_floor_after = self._read_seq_state()
        if (
            epoch_after != epoch_before
            or frame_seq < valid_floor_after
            or w_after - frame_seq > self.capacity
        ):
            return None

        (
            seq_id,
            token_idx,
            token_id,
            layer_idx,
            rank_k,
            monotonic_ns,
            residual_norm,
            bf16_raw,
            frame_flags,
        ) = _FRAME_BODY_STRUCT.unpack_from(raw, 0)
        (crc_stored,) = struct.unpack_from("<I", raw, PLATONIC_CRC_OFFSET)
        crc_calc = zlib.crc32(memoryview(raw)[:PLATONIC_CRC_OFFSET]) & 0xFFFFFFFF
        crc_ok = crc_calc == crc_stored

        if verify_crc and not crc_ok:
            return None

        coords = unpack_platonic_key_bf16(bf16_raw)
        now_ns = time.monotonic_ns()
        latency_us = max(0.0, (now_ns - monotonic_ns) / 1_000.0)
        return PlatonicFrame(
            seq_id=int(seq_id),
            token_idx=int(token_idx),
            token_id=int(token_id),
            layer_idx=int(layer_idx),
            rank_k=int(rank_k),
            monotonic_ns=int(monotonic_ns),
            residual_norm=float(residual_norm),
            coords=coords,
            flags=int(frame_flags),
            crc32=int(crc_stored),
            crc_ok=bool(crc_ok),
            latency_us=float(latency_us),
        )

    def read_latest(self, verify_crc: bool = True) -> PlatonicFrame | None:
        """Read the newest valid frame in the ring, or ``None`` if empty/invalid."""
        self._ensure_open()
        for _ in range(2):
            write_seq, epoch, _, valid_floor = self._read_seq_state()
            if write_seq <= valid_floor or write_seq <= 0:
                return None
            decoded = self._decode_slot(write_seq - 1, epoch, verify_crc=verify_crc)
            if decoded is not None:
                return decoded
        return None

    def read_for_seq(
        self,
        seq_id: int,
        min_token_idx: int = 0,
        verify_crc: bool = True,
    ) -> list[PlatonicFrame]:
        """Read all valid frames matching ``seq_id`` with ``token_idx >= min_token_idx``."""
        self._ensure_open()
        write_seq, epoch, _, valid_floor = self._read_seq_state()
        if write_seq <= valid_floor or write_seq <= 0:
            return []
        start_seq = max(valid_floor, write_seq - self.capacity, 0)
        out: list[PlatonicFrame] = []
        for frame_seq in range(start_seq, write_seq):
            decoded = self._decode_slot(frame_seq, epoch, verify_crc=verify_crc)
            if decoded is None:
                continue
            if decoded.seq_id == seq_id and decoded.token_idx >= min_token_idx:
                out.append(decoded)
        return out

    def flush_barge_in(self) -> float:
        """Increment ``barge_epoch`` and invalidate active ring contents in ``< 0.5 ms``."""
        self._ensure_open()
        t0_ns = time.perf_counter_ns()
        write_seq, epoch, hdr_flags, _ = self._read_seq_state()
        new_flags = hdr_flags | PLATONIC_HEADER_FLAG_BARGE_INVALIDATED
        _HEADER_BARGE_STRUCT.pack_into(
            self._shm.buf,
            24,
            write_seq,
            epoch + 1,
            new_flags,
            write_seq,
        )
        if write_seq > 0 and self.capacity <= 4096:
            ctypes.memset(
                self._base_addr + PLATONIC_HEADER_SIZE,
                0,
                min(write_seq, self.capacity) * PLATONIC_FRAME_SIZE,
            )
        return (time.perf_counter_ns() - t0_ns) / 1_000_000.0

    def benchmark_rtt(self, n_frames: int = 1000) -> dict[str, float]:
        """Measure ``publish_frame`` + ``read_latest`` roundtrip latency over ``n_frames``."""
        self._ensure_open()
        if n_frames <= 0:
            raise ValueError(f"n_frames must be positive, got {n_frames}.")
        rng = np.random.default_rng(42)
        vecs = rng.standard_normal((min(n_frames, 64), PLATONIC_RANK_K)).astype(np.float32)
        latencies_us = np.empty(n_frames, dtype=np.float64)
        crc_ok_count = 0

        for i in range(n_frames):
            vec = vecs[i % len(vecs)]
            t0_ns = time.perf_counter_ns()
            self.publish_frame(
                seq_id=1,
                token_idx=i,
                token_id=100 + (i % 1000),
                vec_256=vec,
                residual_norm=1.0,
                flags=PLATONIC_FLAG_NONE,
            )
            got = self.read_latest(verify_crc=True)
            t1_ns = time.perf_counter_ns()
            latencies_us[i] = (t1_ns - t0_ns) / 1_000.0
            if got is not None and got.crc_ok and got.token_idx == i:
                crc_ok_count += 1

        return {
            "n_frames": float(n_frames),
            "mean_us": float(np.mean(latencies_us)),
            "p50_us": float(np.percentile(latencies_us, 50)),
            "p95_us": float(np.percentile(latencies_us, 95)),
            "crc_pass_rate": float(crc_ok_count / n_frames),
        }

    def close(self, unlink: bool = False) -> None:
        """Close the shared-memory handle and optionally unlink its backing file."""
        if not self._closed:
            self._mv.release()
            self._shm.close()
            self._closed = True
        if unlink:
            try:
                self._shm.unlink()
            except FileNotFoundError:
                pass

    def __enter__(self) -> PlatonicShmBus:
        return self

    def __exit__(self, *_: object) -> None:
        self.close(unlink=False)


__all__ = [
    "PLATONIC_COORDS_OFFSET",
    "PLATONIC_CRC_OFFSET",
    "PLATONIC_FLAG_EOS",
    "PLATONIC_FLAG_MTP_DRAFT",
    "PLATONIC_FLAG_NONE",
    "PLATONIC_FLAG_PREFILL",
    "PLATONIC_FLAG_RESUMED",
    "PLATONIC_FLAG_SINK_TOKEN",
    "PLATONIC_FLAG_SOLIS_REFINED",
    "PLATONIC_FRAME_SIZE",
    "PLATONIC_HEADER_FLAG_BARGE_INVALIDATED",
    "PLATONIC_HEADER_SIZE",
    "PLATONIC_KEY_BYTES",
    "PLATONIC_RANK_K",
    "PLATONIC_TAP_MAGIC",
    "PLATONIC_TAP_VERSION",
    "PlatonicFrame",
    "PlatonicShmBus",
    "PlatonicTapFrame",
    "PlatonicTapHeader",
    "pack_platonic_key_bf16",
    "unpack_platonic_key_bf16",
    "unpack_platonic_key_torch",
]
