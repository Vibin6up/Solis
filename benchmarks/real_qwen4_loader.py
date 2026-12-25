"""Real ``Qwen4-35B-A3B`` activation loader for Phase 5 live-curve benchmarks.

Never falls back silently to synthetic Gaussian/random manifolds: raises
``FileNotFoundError`` with exact read-only capture instructions if the real
``LPD1`` rollout dump is absent.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Any

import numpy as np
import torch
from torch import Tensor

DEFAULT_LPD1_PATH = Path(
    "/home/superman66c/Desktop/6upLabs/Building/Qwen4-LoopD/data/teacher_rollouts_t2_df2.bin"
)
DEFAULT_QWEN3_OOD_PATH = Path(
    "/home/superman66c/Desktop/6upLabs/Building/RealTime-Speech/results/sprint5_platonic/brain_qwen3_states.pt"
)

CAPTURE_INSTRUCTIONS = (
    "No live /dev/shm Arcuate tap ring or captured Qwen4-35B-A3B rollout dump found.\n"
    "To capture a real Qwen4-35B-A3B LPD1 activation batch (read-only on Solis side):\n"
    "  python3 /home/superman66c/Desktop/6upLabs/Building/Qwen4-LoopD/scripts/"
    "collect_teacher_rollouts.py --out <path>/teacher_rollouts.bin --max-prompts 284 --gpu 1\n"
    "Or pass --lpd1-path <path> pointing at an existing real Qwen4 LPD1 binary."
)


def load_qwen4_lpd1_sequences(
    path: Path = DEFAULT_LPD1_PATH,
    layers_wanted: tuple[int, ...] = (19, 23, 27),
    max_seqs: int = 284,
    hi_conf_p1: float = 0.98,
    lo_conf_p1: float = 0.45,
    max_bucket_tokens: int = 128,
) -> dict[str, Any]:
    """Read real ``Qwen4-35B-A3B`` hidden states from an ``LPD1``/``SEQ1`` binary."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing real Qwen4 LPD1 file: {p}\n{CAPTURE_INSTRUCTIONS}")

    seq_vecs: dict[int, list[np.ndarray]] = {ly: [] for ly in layers_wanted}
    hi_conf_vecs: list[np.ndarray] = []
    hi_conf_p1s: list[float] = []
    lo_conf_vecs: list[np.ndarray] = []
    lo_conf_p1s: list[float] = []

    with p.open("rb") as f:
        hdr = f.read(20)
        if len(hdr) != 20:
            raise ValueError(f"Truncated LPD1 header in {p}")
        magic, ver, n_taps, n_embd, top_k = struct.unpack("<4sIIII", hdr)
        if magic != b"LPD1" or ver != 1:
            raise ValueError(f"Invalid LPD1 header in {p}: magic={magic!r}, ver={ver}")
        layers = list(struct.unpack(f"<{n_taps}i", f.read(4 * n_taps)))
        layer_idx = {}
        for ly in layers_wanted:
            if ly not in layers:
                raise ValueError(f"Requested layer {ly} not present in {p} (available={layers})")
            layer_idx[ly] = layers.index(ly)
        target_ly = 23 if 23 in layers_wanted else layers_wanted[0]
        target_li = layer_idx[target_ly]

        taps_floats = n_taps * n_embd
        p_rec = 8 + taps_floats * 2
        g_rec = 12 + taps_floats * 2 + top_k * 4 + top_k * 2 + 4

        n_seqs = 0
        while n_seqs < max_seqs:
            sh = f.read(12)
            if not sh:
                break
            smagic, np_r, ng_r = struct.unpack("<4sII", sh)
            if smagic != b"SEQ1":
                raise ValueError(f"Corrupt SEQ1 marker {smagic!r} at seq {n_seqs} in {p}")
            n_seqs += 1
            f.seek(np_r * p_rec, 1)
            g_blob = f.read(ng_r * g_rec)
            if len(g_blob) != ng_r * g_rec:
                raise ValueError(f"Truncated SEQ1 payload at seq {n_seqs} in {p}")
            if ng_r < 4:
                continue

            # Representative sequence hidden state (early committed generation token).
            m_idx = min(16, ng_r - 1)
            off = m_idx * g_rec
            taps = (
                np.frombuffer(g_blob, dtype=np.float16, count=taps_floats, offset=off + 12)
                .reshape(n_taps, n_embd)
                .astype(np.float32)
            )
            if np.isfinite(taps).all():
                for ly in layers_wanted:
                    seq_vecs[ly].append(taps[layer_idx[ly]].copy())

            # Collect distinct real high-confidence vs ambiguous/high-entropy token states.
            if len(hi_conf_vecs) < max_bucket_tokens or len(lo_conf_vecs) < max_bucket_tokens:
                step = max(1, ng_r // 6)
                for i in range(0, ng_r, step):
                    o = i * g_rec
                    ids_off = o + 12 + taps_floats * 2
                    probs = np.frombuffer(
                        g_blob, dtype=np.float16, count=top_k, offset=ids_off + top_k * 4
                    ).astype(np.float32)
                    p1 = float(probs[0])
                    if not math.isfinite(p1):
                        continue
                    if p1 >= hi_conf_p1 and len(hi_conf_vecs) < max_bucket_tokens:
                        vec = (
                            np.frombuffer(g_blob, dtype=np.float16, count=taps_floats, offset=o + 12)
                            .reshape(n_taps, n_embd)[target_li]
                            .astype(np.float32)
                        )
                        if np.isfinite(vec).all():
                            hi_conf_vecs.append(vec.copy())
                            hi_conf_p1s.append(p1)
                    elif p1 <= lo_conf_p1 and len(lo_conf_vecs) < max_bucket_tokens:
                        vec = (
                            np.frombuffer(g_blob, dtype=np.float16, count=taps_floats, offset=o + 12)
                            .reshape(n_taps, n_embd)[target_li]
                            .astype(np.float32)
                        )
                        if np.isfinite(vec).all():
                            lo_conf_vecs.append(vec.copy())
                            lo_conf_p1s.append(p1)

    seq_tensors = {
        ly: torch.from_numpy(np.stack(vs, axis=0)).to(torch.float32)
        for ly, vs in seq_vecs.items()
    }
    return {
        "source_path": str(p),
        "available_layers": layers,
        "n_embd": int(n_embd),
        "n_seqs": int(seq_tensors[layers_wanted[0]].shape[0]),
        "seq_layers": seq_tensors,
        "hi_conf_tokens": torch.from_numpy(np.stack(hi_conf_vecs, axis=0)).to(torch.float32),
        "hi_conf_p1": hi_conf_p1s,
        "lo_conf_tokens": torch.from_numpy(np.stack(lo_conf_vecs, axis=0)).to(torch.float32),
        "lo_conf_p1": lo_conf_p1s,
    }


def fit_platonic_256_pca(cal_2048: Tensor, rank: int = 256) -> tuple[Tensor, Tensor, float]:
    """Fit centered ``float64`` top-``rank`` PCA basis on disjoint calibration rows."""
    x64 = cal_2048.to(dtype=torch.float64)
    mu = x64.mean(dim=0)
    xc = x64 - mu
    _, sv, vh = torch.linalg.svd(xc, full_matrices=True)
    # Use full basis columns padded cleanly if n_cal < rank.
    basis = vh[:rank].T.contiguous()  # [2048, rank]
    total_e = float((sv ** 2).sum().item()) + 1e-12
    kept_e = float((sv[:rank] ** 2).sum().item())
    return mu.to(torch.float32), basis.to(torch.float32), float(kept_e / total_e)


def project_to_256pc(x_2048: Tensor, mu: Tensor, basis: Tensor, scale_sqrt_dim: bool = True) -> Tensor:
    """Project real ``[N, 2048]`` states into the ``256-PC`` Platonic Mesh."""
    proj = (x_2048.to(torch.float64) - mu.to(torch.float64)) @ basis.to(torch.float64)
    out = proj.to(torch.float32)
    if scale_sqrt_dim:
        norms = torch.linalg.vector_norm(out, ord=2, dim=-1, keepdim=True)
        out = out / torch.clamp(norms, min=1e-8) * math.sqrt(float(basis.shape[1]))
    return out


def load_qwen3_cross_model_ood(
    mu: Tensor,
    basis: Tensor,
    path: Path = DEFAULT_QWEN3_OOD_PATH,
    max_rows: int = 80,
) -> Tensor | None:
    """Load real ``Qwen3-1.7B`` Layer-23 states projected into the ``Qwen4-35B`` PCA basis."""
    p = Path(path)
    if not p.is_file():
        return None
    obj = torch.load(str(p), map_location="cpu", weights_only=False)
    anc = obj["anchor_states"]  # [120, 28, 2048]
    l23 = anc[:max_rows, 23, :].to(torch.float32)
    return project_to_256pc(l23, mu, basis, scale_sqrt_dim=True)


def load_qwen4_lpd1_streams(
    path: Path = DEFAULT_LPD1_PATH,
    layer: int = 23,
    max_seqs: int = 64,
    turns_per_seq: int = 8,
) -> dict[str, Any]:
    """Read real multi-turn sequential ``Qwen4-35B-A3B`` trajectories ``[S, T, 2048]``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing real Qwen4 LPD1 file: {p}\n{CAPTURE_INSTRUCTIONS}")

    streams: list[np.ndarray] = []
    with p.open("rb") as f:
        hdr = f.read(20)
        if len(hdr) != 20:
            raise ValueError(f"Truncated LPD1 header in {p}")
        magic, ver, n_taps, n_embd, top_k = struct.unpack("<4sIIII", hdr)
        if magic != b"LPD1" or ver != 1:
            raise ValueError(f"Invalid LPD1 header in {p}: magic={magic!r}, ver={ver}")
        layers = list(struct.unpack(f"<{n_taps}i", f.read(4 * n_taps)))
        if layer not in layers:
            raise ValueError(f"Requested layer {layer} not present in {p} (available={layers})")
        li = layers.index(layer)
        taps_floats = n_taps * n_embd
        p_rec = 8 + taps_floats * 2
        g_rec = 12 + taps_floats * 2 + top_k * 4 + top_k * 2 + 4

        n_read = 0
        while len(streams) < max_seqs:
            sh = f.read(12)
            if not sh:
                break
            smagic, np_r, ng_r = struct.unpack("<4sII", sh)
            if smagic != b"SEQ1":
                raise ValueError(f"Corrupt SEQ1 marker {smagic!r} at seq {n_read} in {p}")
            n_read += 1
            f.seek(np_r * p_rec, 1)
            g_blob = f.read(ng_r * g_rec)
            if len(g_blob) != ng_r * g_rec:
                raise ValueError(f"Truncated SEQ1 payload at seq {n_read} in {p}")
            if ng_r < turns_per_seq:
                continue
            idxs = np.linspace(0, ng_r - 1, num=turns_per_seq, dtype=np.int64)
            traj = []
            valid = True
            for gi in idxs:
                off = int(gi) * g_rec + 12
                vec = (
                    np.frombuffer(g_blob, dtype=np.float16, count=taps_floats, offset=off)
                    .reshape(n_taps, n_embd)[li]
                    .astype(np.float32)
                )
                if not np.isfinite(vec).all():
                    valid = False
                    break
                traj.append(vec.copy())
            if valid:
                streams.append(np.stack(traj, axis=0))

    if not streams:
        raise ValueError(f"No valid streams of length >= {turns_per_seq} found in {p}")
    return {
        "source_path": str(p),
        "layer": int(layer),
        "n_embd": int(n_embd),
        "turns_per_seq": int(turns_per_seq),
        "streams": torch.from_numpy(np.stack(streams, axis=0)).to(torch.float32),
    }


def pairwise_cosine_stats(x: Tensor) -> dict[str, float]:
    """Summary stats of off-diagonal pairwise cosines of real embeddings."""
    xn = torch.nn.functional.normalize(x.to(torch.float64), dim=-1, eps=1e-12)
    sim = xn @ xn.T
    mask = ~torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
    off = sim[mask].cpu().numpy()
    return {
        "mean": float(np.mean(off)),
        "std": float(np.std(off)),
        "p50": float(np.percentile(off, 50)),
        "p90": float(np.percentile(off, 90)),
        "max": float(np.max(off)),
    }


__all__ = [
    "CAPTURE_INSTRUCTIONS",
    "DEFAULT_LPD1_PATH",
    "DEFAULT_QWEN3_OOD_PATH",
    "fit_platonic_256_pca",
    "load_qwen3_cross_model_ood",
    "load_qwen4_lpd1_sequences",
    "load_qwen4_lpd1_streams",
    "pairwise_cosine_stats",
    "project_to_256pc",
]
