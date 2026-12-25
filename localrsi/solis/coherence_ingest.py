"""Scale-invariant logarithmic Coherence Capital settler & zero-LLM-pass ``solis ingest``.

Implements an Apache-2.0-compatible spherical ascent settler inspired by
Project 89's Coherence Lattice / Platonic Manifold work (``zero_nn``), with
frozen anchors (``0.0`` anchor drift) and exact log-shift scale invariance
under arbitrary positive rescaling of coupling weights (e.g. ``1x`` vs ``1,000,000x``).

Objective on ``S^{D-1}`` with frozen unit anchors ``A in R^{M x D}``:

    J(x; w) = log( sum_j w_j * exp(beta * (a_j . x)) )

Shifting ``log(w)`` by ``-max(log(w))`` leaves softmax weights ``p_j(x)`` and
every tangent ascent step invariant to machine precision (~1e-15).
"""

from __future__ import annotations

import hashlib
import math
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor


def _normalize_rows_f64(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def text_to_unit_vec(text: str, dim: int = 256, ngram_min: int = 3, ngram_max: int = 5) -> np.ndarray:
    """Deterministic offline text -> unit ``float64[dim]`` vector (zero LLM forward pass).

    Uses signed BLAKE2b hashing of character n-grams so local notes/episodes can
    be settled onto ``S^{D-1}`` purely on CPU without loading any language model.
    """
    if dim <= 0:
        raise ValueError(f"dim must be positive, got {dim}.")
    norm_text = " ".join(text.lower().split())
    if not norm_text:
        v = np.zeros(dim, dtype=np.float64)
        v[0] = 1.0
        return v
    padded = f" {norm_text} "
    vec = np.zeros(dim, dtype=np.float64)
    for n in range(ngram_min, ngram_max + 1):
        if len(padded) < n:
            continue
        for i in range(len(padded) - n + 1):
            gram = padded[i : i + n].encode("utf-8")
            digest = hashlib.blake2b(gram, digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            idx = h % dim
            sign = 1.0 if ((h >> 63) & 1) == 0 else -1.0
            vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        vec[0] = 1.0
        return vec
    return vec / norm


def effective_dimensionality(vecs: np.ndarray | Tensor, eps: float = 1e-12) -> float:
    """Participation ratio ``(sum lambda)^2 / sum(lambda^2)`` of centered covariance eigenvalues."""
    arr = (
        vecs.detach().cpu().to(torch.float64).numpy()
        if isinstance(vecs, Tensor)
        else np.asarray(vecs, dtype=np.float64)
    )
    if arr.ndim != 2 or arr.shape[0] < 2:
        return 1.0
    centered = arr - arr.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    eig = sv * sv
    s1 = float(eig.sum())
    s2 = float((eig * eig).sum())
    if s2 <= eps:
        return 1.0
    return float((s1 * s1) / s2)


class CoherenceCapitalSettler:
    """Log-shift scale-invariant spherical ascent settler with frozen anchors.

    Anchors are stored as a read-only ``float64`` array and never mutated during
    settling, guaranteeing exact ``0.0`` anchor drift.
    """

    def __init__(
        self,
        anchors: np.ndarray | Tensor,
        beta: float = 2.5,
        lr: float = 0.25,
        steps: int = 8,
        eps: float = 1e-12,
    ) -> None:
        arr = (
            anchors.detach().cpu().to(torch.float64).numpy()
            if isinstance(anchors, Tensor)
            else np.asarray(anchors, dtype=np.float64)
        )
        if arr.ndim != 2 or arr.shape[0] < 1:
            raise ValueError(f"anchors must be 2D [M, D] with M >= 1, got {arr.shape}.")
        if beta <= 0.0:
            raise ValueError(f"beta must be > 0, got {beta}.")
        if lr <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}.")

        self._anchors = _normalize_rows_f64(arr.copy(), eps=eps)
        self._anchors.setflags(write=False)
        self.num_anchors, self.dim = self._anchors.shape
        self.beta = float(beta)
        self.lr = float(lr)
        self.steps = int(steps)
        self.eps = float(eps)

    @property
    def anchors(self) -> np.ndarray:
        """Read-only frozen anchor matrix ``[M, D]`` (exact ``0.0`` drift)."""
        return self._anchors

    def _log_couplings(self, couplings: np.ndarray | None) -> np.ndarray:
        if couplings is None:
            return np.zeros(self.num_anchors, dtype=np.float64)
        w = np.asarray(couplings, dtype=np.float64).reshape(-1)
        if w.size != self.num_anchors:
            raise ValueError(f"Expected {self.num_anchors} couplings, got {w.size}.")
        w_safe = np.maximum(w, 1e-300)
        lw = np.log(w_safe)
        return lw - float(lw.max())

    def settle_one(
        self,
        init_vec: np.ndarray | Tensor,
        couplings: np.ndarray | None = None,
        steps: int | None = None,
    ) -> np.ndarray:
        """Settle a single vector onto ``S^{D-1}`` via scale-invariant log-ascent."""
        v = (
            init_vec.detach().cpu().to(torch.float64).numpy().reshape(-1)
            if isinstance(init_vec, Tensor)
            else np.asarray(init_vec, dtype=np.float64).reshape(-1)
        )
        if v.size != self.dim:
            raise ValueError(f"Expected vector of length {self.dim}, got {v.size}.")
        n0 = float(np.linalg.norm(v))
        x = v / max(n0, self.eps)
        log_w = self._log_couplings(couplings)
        a_mat = self._anchors
        beta = self.beta
        lr = self.lr
        n_steps = self.steps if steps is None else int(steps)
        eps = self.eps

        for _ in range(n_steps):
            logits = log_w + beta * (a_mat @ x)
            logits -= float(logits.max())
            p = np.exp(logits)
            p /= float(p.sum())
            grad = beta * (p @ a_mat)
            # Riemannian tangent projection onto T_x S^{D-1}
            g_t = grad - float(np.dot(x, grad)) * x
            x_next = x + lr * g_t
            x = x_next / max(float(np.linalg.norm(x_next)), eps)
        return x

    def settle_batch(
        self,
        init_vecs: np.ndarray | Tensor,
        couplings_mat: np.ndarray | None = None,
        steps: int | None = None,
    ) -> np.ndarray:
        """Vectorized batch settle returning ``[N, D]`` unit ``float64`` embeddings."""
        arr = (
            init_vecs.detach().cpu().to(torch.float64).numpy()
            if isinstance(init_vecs, Tensor)
            else np.asarray(init_vecs, dtype=np.float64)
        )
        if arr.ndim != 2 or arr.shape[1] != self.dim:
            raise ValueError(f"Expected [N, {self.dim}], got {arr.shape}.")
        x = _normalize_rows_f64(arr, eps=self.eps)
        if couplings_mat is None:
            log_w = np.zeros((1, self.num_anchors), dtype=np.float64)
        else:
            cm = np.asarray(couplings_mat, dtype=np.float64)
            if cm.ndim == 1:
                cm = cm[None, :]
            lw = np.log(np.maximum(cm, 1e-300))
            log_w = lw - lw.max(axis=-1, keepdims=True)
        a_mat = self._anchors
        a_t = a_mat.T
        beta = self.beta
        lr = self.lr
        n_steps = self.steps if steps is None else int(steps)

        for _ in range(n_steps):
            logits = log_w + beta * (x @ a_t)
            logits -= logits.max(axis=-1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=-1, keepdims=True)
            grad = beta * (p @ a_mat)
            dot = (x * grad).sum(axis=-1, keepdims=True)
            g_t = grad - dot * x
            x = _normalize_rows_f64(x + lr * g_t, eps=self.eps)
        return x


class ZeroLLMIngestor:
    """Maps settled local vectors into target ``Qwen4-35B`` ``256-PC`` space via frozen Procrustes.

    Never refits the Procrustes chart and never invokes a host LLM forward pass.
    """

    def __init__(
        self,
        settler: CoherenceCapitalSettler,
        procrustes_map: np.ndarray | Tensor | None = None,
        target_scale: float = 16.0,
    ) -> None:
        self.settler = settler
        self.dim = settler.dim
        self.target_scale = float(target_scale)
        if procrustes_map is None:
            r_mat = np.eye(self.dim, dtype=np.float64)
        else:
            r_mat = (
                procrustes_map.detach().cpu().to(torch.float64).numpy().copy()
                if isinstance(procrustes_map, Tensor)
                else np.asarray(procrustes_map, dtype=np.float64).copy()
            )
            if r_mat.shape != (self.dim, self.dim):
                raise ValueError(f"procrustes_map must have shape ({self.dim}, {self.dim}), got {r_mat.shape}.")
        r_mat.setflags(write=False)
        self._procrustes_map = r_mat

    @property
    def procrustes_map(self) -> np.ndarray:
        return self._procrustes_map

    def ingest_vec(
        self,
        raw_vec: np.ndarray | Tensor,
        couplings: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        """Settle ``raw_vec`` and apply frozen Procrustes map; returns ``(float32[D], latency_ms)``."""
        t0_ns = time.perf_counter_ns()
        settled = self.settler.settle_one(raw_vec, couplings=couplings)
        mapped = settled @ self._procrustes_map
        norm = float(np.linalg.norm(mapped))
        if norm > 1e-12:
            mapped = mapped * (self.target_scale / norm)
        latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        return mapped.astype(np.float32), float(latency_ms)

    def ingest_text(self, text: str) -> dict[str, Any]:
        """Offline zero-LLM-pass ingestion of plain text onto the Platonic sphere."""
        raw = text_to_unit_vec(text, dim=self.dim)
        # Positive coupling proportional to shifted cosine affinity with frozen anchors
        sim = self.settler.anchors @ raw
        couplings = np.exp(self.settler.beta * (sim - float(sim.max())))
        mapped_f32, latency_ms = self.ingest_vec(raw, couplings=couplings)
        return {
            "vector": mapped_f32,
            "latency_ms": latency_ms,
            "max_anchor_cos": float(sim.max()),
            "nearest_anchor_idx": int(np.argmax(sim)),
        }


__all__ = [
    "CoherenceCapitalSettler",
    "ZeroLLMIngestor",
    "effective_dimensionality",
    "text_to_unit_vec",
]
