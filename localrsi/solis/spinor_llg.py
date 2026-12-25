"""Exact fp32 Cayley/Rodrigues looped complex spinor LLG integrator.

All internal spinor and Bloch-vector integration steps execute strictly in
``torch.float32`` (never ``bfloat16``) to preserve unit-sphere norm
``||s|| = 1`` without phase drift across ``K=64`` silent thinking steps.
Use :func:`to_wire_bf16` strictly at the ``/dev/shm`` wire boundary.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

FieldSource = Tensor | Callable[[Tensor, int], Tensor]
IntegrationMethod = Literal["cayley", "rodrigues"]


def _check_fp32(tensor: Tensor, name: str, strict_fp32: bool = True) -> None:
    if strict_fp32 and tensor.dtype != torch.float32:
        raise TypeError(
            f"{name} must be torch.float32 inside SpinorLLGIntegrator, got {tensor.dtype}."
        )


def platonic_to_spinors(x: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Lift a real canonical key ``(..., 4*N)`` into unit complex spinors ``(..., N, 2)``.

    Returns ``(psi_hat, norms)`` where ``psi_hat`` is ``torch.complex64`` with
    unit spinor norm along the last axis and ``norms`` is ``torch.float32`` of
    shape ``(..., N)`` preserving the original magnitudes.
    """
    if x.dtype != torch.float32:
        raise TypeError(f"platonic_to_spinors requires float32 input, got {x.dtype}.")
    if x.shape[-1] == 0 or x.shape[-1] % 4 != 0:
        raise ValueError(
            f"Last dimension must be a positive multiple of 4, got {x.shape[-1]}."
        )

    lead = x.shape[:-1]
    n_spinors = x.shape[-1] // 4
    reshaped = x.reshape(*lead, n_spinors, 2, 2)
    psi = torch.complex(reshaped[..., 0], reshaped[..., 1]).to(torch.complex64)
    norms = torch.linalg.vector_norm(psi, ord=2, dim=-1)
    safe_norms = torch.clamp(norms, min=eps)
    psi_hat = psi / safe_norms.unsqueeze(-1)
    return psi_hat, norms


def spinors_to_bloch(psi: Tensor) -> Tensor:
    """Exact Hopf projection ``s_i = psi_i^dagger sigma psi_i`` into ``R^3``.

    Expects ``psi`` of shape ``(..., N, 2)`` in ``complex64`` (or ``complex128``)
    and returns ``fp32`` Bloch vectors of shape ``(..., N, 3)``.
    """
    if not torch.is_complex(psi):
        raise TypeError(f"spinors_to_bloch expects a complex tensor, got {psi.dtype}.")
    if psi.shape[-1] != 2:
        raise ValueError(f"Last dimension of spinor must be 2, got {psi.shape[-1]}.")

    up = psi[..., 0]
    dn = psi[..., 1]
    cross = torch.conj(up) * dn
    sx = (2.0 * cross.real).to(torch.float32)
    sy = (2.0 * cross.imag).to(torch.float32)
    sz = (up.real * up.real + up.imag * up.imag - dn.real * dn.real - dn.imag * dn.imag).to(
        torch.float32
    )
    return torch.stack((sx, sy, sz), dim=-1)


def platonic_to_bloch(x: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Lift a real canonical key ``(..., 4*N)`` to unit Bloch spins ``(..., N, 3)``."""
    psi_hat, norms = platonic_to_spinors(x, eps=eps)
    return spinors_to_bloch(psi_hat), norms


def to_wire_bf16(x: Tensor) -> Tensor:
    """Explicitly downcast an fp32 tensor to ``bfloat16`` for the ``/dev/shm`` wire."""
    if torch.is_complex(x):
        raise TypeError("to_wire_bf16 expects a real tensor, not complex.")
    return x.to(dtype=torch.bfloat16)


def llg_angular_velocity(
    s: Tensor,
    h_eff: Tensor,
    gamma: float | Tensor,
    alpha: float | Tensor,
) -> Tensor:
    """Compute LLG angular velocity ``Omega = gamma * H + alpha * (s x H)``.

    With ``ds/dt = Omega x s``, this matches
    ``ds/dt = -gamma * (s x H) - alpha * (s x (s x H))``.
    """
    _check_fp32(s, "s")
    _check_fp32(h_eff, "h_eff")
    if s.shape[-1] != 3 or h_eff.shape[-1] != 3:
        raise ValueError("s and h_eff must have last dimension 3.")
    sx_h = torch.linalg.cross(s, h_eff, dim=-1)
    return gamma * h_eff + alpha * sx_h


def cayley_step(s: Tensor, omega_vec: Tensor, dt: float | Tensor) -> Tensor:
    """Exact implicit midpoint Cayley rotation step in ``fp32`` (no renormalization).

    Computes ``a = (dt / 2) * omega_vec`` and
    ``s' = s + (2 / (1 + ||a||^2)) * (a x s + a x (a x s))``.
    """
    _check_fp32(s, "s")
    _check_fp32(omega_vec, "omega_vec")
    a = (0.5 * dt) * omega_vec
    a_sq = (a * a).sum(dim=-1, keepdim=True)
    scale = 2.0 / (1.0 + a_sq)
    a_cross_s = torch.linalg.cross(a, s, dim=-1)
    a_cross_a_cross_s = torch.linalg.cross(a, a_cross_s, dim=-1)
    return s + scale * (a_cross_s + a_cross_a_cross_s)


def rodrigues_step(s: Tensor, omega_vec: Tensor, dt: float | Tensor) -> Tensor:
    """Exact Rodrigues exponential rotation ``exp(dt [omega]_x) s`` in ``fp32``.

    Uses the cancellation-free half-angle identity
    ``(1 - cos(theta)) / theta^2 = 0.5 * (sin(theta/2) / (theta/2))^2``
    with a 4th-order Taylor fallback for ``theta < 1e-4``.
    """
    _check_fp32(s, "s")
    _check_fp32(omega_vec, "omega_vec")
    rot = dt * omega_vec
    theta_sq = (rot * rot).sum(dim=-1, keepdim=True)
    theta = torch.sqrt(torch.clamp(theta_sq, min=1e-30))
    half_theta = 0.5 * theta

    small = theta < 1e-4
    c1 = torch.where(
        small,
        1.0 - theta_sq / 6.0,
        torch.sin(theta) / theta,
    )
    sinc_half = torch.where(
        small,
        1.0 - (half_theta * half_theta) / 6.0,
        torch.sin(half_theta) / torch.clamp(half_theta, min=1e-30),
    )
    c2 = 0.5 * sinc_half * sinc_half

    r_cross_s = torch.linalg.cross(rot, s, dim=-1)
    r_cross_r_cross_s = torch.linalg.cross(rot, r_cross_s, dim=-1)
    return s + c1 * r_cross_s + c2 * r_cross_r_cross_s


@dataclass
class LyapunovTrace:
    """Convergence, norm-integrity, and Lyapunov diagnostic trace across ``K`` steps."""

    step_residuals_mean: list[float] = field(default_factory=list)
    step_residuals_max: list[float] = field(default_factory=list)
    energies: list[float] = field(default_factory=list)
    max_norm_errors: list[float] = field(default_factory=list)
    local_lyapunov: list[float] = field(default_factory=list)
    mean_lyapunov: float = 0.0
    converged: bool = False
    needs_verification: bool = True

    @property
    def overall_max_norm_error(self) -> float:
        return max(self.max_norm_errors) if self.max_norm_errors else 0.0


class LyapunovTracker:
    """Tracks step residuals, energy, norm error, and local Lyapunov exponent."""

    def __init__(self, dt: float, tol: float = 1e-6, eps: float = 1e-12) -> None:
        self.dt = float(dt)
        self.tol = float(tol)
        self.eps = float(eps)
        self._prev_delta_norm: float | None = None
        self.trace = LyapunovTrace()

    def update(self, s_prev: Tensor, s_next: Tensor, h_tot: Tensor) -> None:
        with torch.no_grad():
            diff = s_next - s_prev
            diff_sq = (diff * diff).sum(dim=-1)
            res_mean = float(diff_sq.mean().item())
            res_max = float(diff_sq.max().item())
            delta_norm = math.sqrt(max(res_mean, 0.0))

            energy = float((-(s_next * h_tot).sum(dim=-1)).mean().item())
            norms = torch.linalg.vector_norm(s_next, ord=2, dim=-1)
            norm_err = float((norms - 1.0).abs().max().item())

            self.trace.step_residuals_mean.append(res_mean)
            self.trace.step_residuals_max.append(res_max)
            self.trace.energies.append(energy)
            self.trace.max_norm_errors.append(norm_err)

            if self._prev_delta_norm is not None and self.dt > 0.0:
                lam = math.log(
                    (delta_norm + self.eps) / (self._prev_delta_norm + self.eps)
                ) / self.dt
                self.trace.local_lyapunov.append(lam)

            self._prev_delta_norm = delta_norm

    def finalize(self) -> LyapunovTrace:
        if self.trace.local_lyapunov:
            self.trace.mean_lyapunov = sum(self.trace.local_lyapunov) / len(
                self.trace.local_lyapunov
            )
        else:
            self.trace.mean_lyapunov = 0.0

        last_res = self.trace.step_residuals_max[-1] if self.trace.step_residuals_max else float("inf")
        contracting = (
            bool(self.trace.local_lyapunov) and self.trace.mean_lyapunov < 0.0
        )
        self.trace.converged = bool(last_res <= self.tol or (contracting and last_res <= 1e-4))
        self.trace.needs_verification = not self.trace.converged
        return self.trace


class SpinorLLGIntegrator(nn.Module):
    """Tunable ``fp32`` looped complex ``(omega, gamma)`` spinor LLG integrator.

    Parameters
    ----------
    omega:
        Intrinsic Larmor precession frequency along the Bloch z-axis.
    gamma:
        Gyromagnetic precession coupling.
    alpha:
        Gilbert damping rate (clamped/softplus non-negative).
    dt:
        Integration timestep.
    method:
        ``"cayley"`` (exact implicit midpoint) or ``"rodrigues"`` (exact exponential map).
    midpoint:
        If ``True``, run a 2-stage midpoint predictor-corrector using exact
        Cayley/Rodrigues updates on both stages.
    learnable:
        If ``True``, expose ``omega``, ``gamma``, and raw ``alpha`` as ``nn.Parameter``.
    strict_fp32:
        If ``True``, reject non-``float32`` inputs with ``TypeError``.
    """

    def __init__(
        self,
        omega: float = 1.0,
        gamma: float = 1.0,
        alpha: float = 0.15,
        dt: float = 0.05,
        method: IntegrationMethod = "cayley",
        midpoint: bool = False,
        learnable: bool = False,
        strict_fp32: bool = True,
    ) -> None:
        super().__init__()
        if method not in ("cayley", "rodrigues"):
            raise ValueError(f"Unsupported method {method!r}; expected 'cayley' or 'rodrigues'.")
        if alpha < 0.0:
            raise ValueError(f"Gilbert damping alpha must be >= 0, got {alpha}.")
        if dt <= 0.0:
            raise ValueError(f"Timestep dt must be > 0, got {dt}.")

        self.method: IntegrationMethod = method
        self.midpoint = bool(midpoint)
        self.learnable = bool(learnable)
        self.strict_fp32 = bool(strict_fp32)
        self.dt = float(dt)

        omega_t = torch.tensor(float(omega), dtype=torch.float32)
        gamma_t = torch.tensor(float(gamma), dtype=torch.float32)

        if self.learnable:
            # Inverse softplus so softplus(alpha_raw) ~= alpha (with small floor).
            alpha_clamped = max(float(alpha), 1e-6)
            alpha_raw_val = math.log(math.expm1(alpha_clamped))
            self.omega_param = nn.Parameter(omega_t)
            self.gamma_param = nn.Parameter(gamma_t)
            self._alpha_raw = nn.Parameter(torch.tensor(alpha_raw_val, dtype=torch.float32))
            self.register_buffer("_alpha_fixed", None)
        else:
            self.register_buffer("omega_param", omega_t)
            self.register_buffer("gamma_param", gamma_t)
            self.register_parameter("_alpha_raw", None)
            self.register_buffer("_alpha_fixed", torch.tensor(float(alpha), dtype=torch.float32))

        self.register_buffer(
            "_ez",
            torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32),
        )

    @property
    def omega(self) -> Tensor:
        return self.omega_param

    @property
    def gamma(self) -> Tensor:
        return self.gamma_param

    @property
    def alpha(self) -> Tensor:
        if self._alpha_raw is not None:
            return F.softplus(self._alpha_raw)
        assert self._alpha_fixed is not None
        return self._alpha_fixed

    def _total_field(self, h_eff: Tensor) -> Tensor:
        _check_fp32(h_eff, "h_eff", strict_fp32=self.strict_fp32)
        ez = self._ez.to(device=h_eff.device, dtype=torch.float32)
        omega = self.omega.to(device=h_eff.device, dtype=torch.float32)
        return h_eff + omega * ez

    def _rotate(self, s: Tensor, omega_vec: Tensor, dt: float) -> Tensor:
        if self.method == "cayley":
            return cayley_step(s, omega_vec, dt)
        return rodrigues_step(s, omega_vec, dt)

    def step(self, s: Tensor, h_eff: Tensor) -> Tensor:
        """Advance Bloch spins ``s`` by one exact ``fp32`` step."""
        _check_fp32(s, "s", strict_fp32=self.strict_fp32)
        h_tot = self._total_field(h_eff)
        gamma = self.gamma.to(device=s.device, dtype=torch.float32)
        alpha = self.alpha.to(device=s.device, dtype=torch.float32)

        if not self.midpoint:
            omega_vec = llg_angular_velocity(s, h_tot, gamma=gamma, alpha=alpha)
            return self._rotate(s, omega_vec, self.dt)

        omega_1 = llg_angular_velocity(s, h_tot, gamma=gamma, alpha=alpha)
        s_mid = self._rotate(s, omega_1, 0.5 * self.dt)
        omega_mid = llg_angular_velocity(s_mid, h_tot, gamma=gamma, alpha=alpha)
        return self._rotate(s, omega_mid, self.dt)

    def evolve(
        self,
        s0: Tensor,
        field_fn_or_tensor: FieldSource,
        num_steps: int = 64,
        tol: float = 1e-6,
        return_trajectory: bool = False,
    ) -> tuple[Tensor, LyapunovTrace] | tuple[Tensor, LyapunovTrace, Tensor]:
        """Loop ``num_steps`` exact LLG updates and return ``(s_final, trace[, traj])``."""
        _check_fp32(s0, "s0", strict_fp32=self.strict_fp32)
        if num_steps < 1:
            raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

        tracker = LyapunovTracker(dt=self.dt, tol=tol)
        s = s0
        traj: list[Tensor] | None = [s0] if return_trajectory else None
        is_callable = callable(field_fn_or_tensor)

        for k in range(num_steps):
            h_eff = field_fn_or_tensor(s, k) if is_callable else field_fn_or_tensor
            h_tot = self._total_field(h_eff)
            s_next = self.step(s, h_eff)
            tracker.update(s, s_next, h_tot)
            s = s_next
            if traj is not None:
                traj.append(s)

        trace = tracker.finalize()
        if traj is not None:
            return s, trace, torch.stack(traj, dim=0)
        return s, trace

    def memory_bytes(self) -> int:
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total
