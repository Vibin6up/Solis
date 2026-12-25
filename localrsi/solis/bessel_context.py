"""Von Mises Bessel self-pruning coupling ``K_{ab}`` & ``O(D)`` rank-2 ``SO(D)`` context spinor.

Part 1 — Adaptive inter-channel coupling ODE:
    dK_{ab}/dt = eta * ( c_{ab} * I_1(K_{ab}) / I_0(K_{ab}) - 2 * K_{ab} / r_{ab} )
    Uses overflow-free ``torch.special.i1e(K) / torch.special.i0e(K)``.
    For small K, I_1(K)/I_0(K) ≈ K/2, so the linear term is (c_{ab}/2 - 2/r_{ab}) K:
      - Auto-prunes K_{ab} -> 0 when c_{ab} * r_{ab} <= 4.
      - Saturates at a finite positive fixed point 0 < K* <= c_{ab} * r_{ab} / 2 above threshold.

Part 2 — ``O(D)`` rank-2 ``SO(D)`` Cayley slow context spinor ``|m_t> in S^{D-1}``:
    C(a, b, tau) = (I - tau * Omega_{a,b})^{-1} (I + tau * Omega_{a,b})
    Omega_{a,b} = |b><a| - |a><b|,   tau = tau_scale * ||H_t|| / (1 + ||H_t||)
    Proved norm-preserving in ``lean/SolisInvariants/Phase7Candidates.lean``.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def bessel_ratio_i1_i0(k: Tensor) -> Tensor:
    """Overflow-free ``I_1(k) / I_0(k)`` for ``k >= 0`` (exact ``0`` at ``k = 0``)."""
    k_nonneg = k.clamp(min=0.0).to(dtype=torch.float64)
    return torch.special.i1e(k_nonneg) / torch.clamp(torch.special.i0e(k_nonneg), min=1e-300)


class BesselCouplingMatrix:
    """Integrates the von Mises Bessel self-pruning inter-channel coupling ODE."""

    def __init__(self, eta: float = 0.5) -> None:
        if eta <= 0.0:
            raise ValueError(f"eta must be > 0, got {eta}.")
        self.eta = float(eta)

    def rhs(self, k_mat: Tensor, c_mat: Tensor, r_mat: Tensor) -> Tensor:
        k64 = k_mat.to(dtype=torch.float64).clamp(min=0.0)
        c64 = c_mat.to(dtype=torch.float64)
        r64 = r_mat.to(dtype=torch.float64).clamp(min=1e-12)
        return self.eta * (c64 * bessel_ratio_i1_i0(k64) - (2.0 * k64) / r64)

    def step(self, k_mat: Tensor, c_mat: Tensor, r_mat: Tensor, dt: float = 0.1) -> Tensor:
        """RK4 integration step keeping ``K_{ab} >= 0``."""
        k = k_mat.to(dtype=torch.float64).clamp(min=0.0)
        f1 = self.rhs(k, c_mat, r_mat)
        f2 = self.rhs((k + 0.5 * dt * f1).clamp(min=0.0), c_mat, r_mat)
        f3 = self.rhs((k + 0.5 * dt * f2).clamp(min=0.0), c_mat, r_mat)
        f4 = self.rhs((k + dt * f3).clamp(min=0.0), c_mat, r_mat)
        return (k + (dt / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)).clamp(min=0.0)

    def evolve(
        self,
        k_init: Tensor,
        c_mat: Tensor,
        r_mat: Tensor,
        steps: int = 400,
        dt: float = 0.1,
    ) -> dict[str, Any]:
        k = k_init.to(dtype=torch.float64).clamp(min=0.0).clone()
        for _ in range(steps):
            k = self.step(k, c_mat, r_mat, dt=dt)
        res = self.rhs(k, c_mat, r_mat).abs()
        return {
            "k_final": k,
            "max_abs_rhs": float(res.max().item()) if res.numel() > 0 else 0.0,
            "rhs": res,
        }

    @staticmethod
    def coherence_from_channels(auto_mitosis: Any) -> Tensor:
        """Compute symmetric empirical cross-coherence ``c_{ab}`` across ``AutoMitosis`` channels."""
        chs = [ch for ch in auto_mitosis.channels if ch.episode_keys is not None and ch.episode_keys.shape[1] > 0]
        n = len(chs)
        if n == 0:
            return torch.zeros((0, 0), dtype=torch.float64)
        means = []
        for ch in chs:
            ek = ch.episode_keys.to(dtype=torch.complex128)
            r = torch.cat((ek.real, ek.imag), dim=0).mean(dim=1)
            r = r / torch.clamp(torch.linalg.vector_norm(r), min=1e-12)
            means.append(r)
        m_mat = torch.stack(means, dim=0)  # [n, 2*d_k]
        cos_mat = (m_mat @ m_mat.T).abs().clamp(0.0, 1.0)
        return cos_mat


def rank2_cayley_apply(a: Tensor, b: Tensor, tau: float | Tensor, x: Tensor) -> Tensor:
    """Apply exact ``O(D)`` rank-2 ``SO(D)`` Cayley rotation ``C(a, b, tau) x`` in ``fp32``.

    Closed form for orthonormal ``a, b`` (``Omega = b a^T - a b^T``):
        C(a, b, tau) x = x + (2*tau/(1+tau^2)) * (ax * b - bx * a)
                           - (2*tau^2/(1+tau^2)) * (ax * a + bx * b)
    """
    tau_f = float(tau) if not isinstance(tau, Tensor) else tau.to(dtype=x.dtype, device=x.device)
    t2 = tau_f * tau_f
    denom = 1.0 + t2
    c1 = (2.0 * tau_f) / denom
    c2 = (2.0 * t2) / denom
    ax = (a * x).sum(dim=-1, keepdim=True)
    bx = (b * x).sum(dim=-1, keepdim=True)
    return x + c1 * (ax * b - bx * a) - c2 * (ax * a + bx * b)


class Rank2CayleyContextSpinor:
    """Slow cross-turn context spinor ``|m_t> in S^{D-1}`` updated via ``O(D)`` rank-2 Cayley."""

    def __init__(
        self,
        dim: int = 256,
        tau_scale: float = 0.35,
        eps: float = 1e-8,
        device: str | torch.device = "cpu",
    ) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}.")
        if not (0.0 < tau_scale <= 1.0):
            raise ValueError(f"tau_scale must be in (0, 1], got {tau_scale}.")
        self.dim = int(dim)
        self.tau_scale = float(tau_scale)
        self.eps = float(eps)
        self.device = torch.device(device)
        self.state = torch.zeros(self.dim, device=self.device, dtype=torch.float32)
        self.initialized = False

    def reset(self, init_vec: Tensor | None = None) -> Tensor:
        if init_vec is None:
            self.state.zero_()
            self.initialized = False
        else:
            v = init_vec.to(device=self.device, dtype=torch.float32).reshape(self.dim)
            n = torch.linalg.vector_norm(v, ord=2)
            self.state = v / torch.clamp(n, min=self.eps)
            self.initialized = True
        return self.state

    def update(self, h_t: Tensor) -> Tensor:
        """Rotate ``|m_t>`` toward ``h_t`` with bounded step ``tau = tau_scale * ||h_t|| / (1 + ||h_t||)``."""
        h = h_t.to(device=self.device, dtype=torch.float32).reshape(self.dim)
        h_norm = float(torch.linalg.vector_norm(h, ord=2).item())
        if h_norm <= self.eps:
            return self.state
        if not self.initialized:
            self.state = h / h_norm
            self.initialized = True
            return self.state

        a = self.state
        h_dir = h / h_norm
        proj = float(torch.dot(a, h_dir).item())
        h_perp = h_dir - proj * a
        p_norm = float(torch.linalg.vector_norm(h_perp, ord=2).item())
        if p_norm <= self.eps:
            return self.state
        b = h_perp / p_norm
        tau = self.tau_scale * (h_norm / (1.0 + h_norm))
        self.state = rank2_cayley_apply(a, b, tau, a)
        return self.state

    def disambiguate_cue(self, q_t: Tensor, context_blend: float = 0.35) -> Tensor:
        """Blend noisy single-turn cue ``q_t`` with slow context spinor ``|m_t>`` preserving input norm."""
        q = q_t.to(device=self.device, dtype=torch.float32).reshape(self.dim)
        if not self.initialized:
            return q
        q_norm = torch.linalg.vector_norm(q, ord=2)
        q_hat = q / torch.clamp(q_norm, min=self.eps)
        mixed = (1.0 - float(context_blend)) * q_hat + float(context_blend) * self.state
        m_norm = torch.linalg.vector_norm(mixed, ord=2)
        return mixed * (q_norm / torch.clamp(m_norm, min=self.eps))


__all__ = [
    "BesselCouplingMatrix",
    "Rank2CayleyContextSpinor",
    "bessel_ratio_i1_i0",
    "rank2_cayley_apply",
]
