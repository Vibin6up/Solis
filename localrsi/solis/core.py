"""Unified ``SolisCore``: looped complex spinor LLG + kagome + delta-rule holography.

Operates natively inside the 256-PC (512-byte) or 512-PC Canonical Platonic Mesh
with strict ``fp32`` / ``complex64`` internal dynamics and an exact cancellation-free
residual SU(2) Cayley spinor lift whose Hopf projection matches ``cayley_step``
to machine precision.

Peer-review framing:
    LLG precession/damping, frustrated 3-J kagome coupling, and delta-rule
    holographic memory are treated strictly as *testable computational priors*
    for LocalRSI—never as literal claims that biological brains run magnetic
    spin precession. As a clean biological parallel for Solis's two-timescale
    split (fast neuronal spinors coupled through a slow, diffuse holographic
    field), see Kozachkov, Kastanenka, & Krotov (PNAS 2023), "Building
    transformers from neurons and astrocytes".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from localrsi.bus.platonic_shm import (
    PLATONIC_FLAG_SOLIS_REFINED,
    PlatonicFrame,
    PlatonicShmBus,
)
from localrsi.solis.holographic_field import HolographicField
from localrsi.solis.kagome_coupling import KagomeCoupling
from localrsi.solis.spinor_llg import (
    LyapunovTrace,
    LyapunovTracker,
    cayley_step,
    llg_angular_velocity,
    platonic_to_spinors,
    spinors_to_bloch,
)


def su2_cayley_step(psi: Tensor, omega_vec: Tensor, dt: float | Tensor) -> Tensor:
    """Exact unitary SU(2) Cayley spinor rotation in cancellation-free residual form.

    Applies ``U(a) = (I - i (a · sigma)) / sqrt(1 + ||a||^2)`` rewritten as
    ``psi' = psi + (-a^2 / (r (1 + r))) * psi - (i / r) * (a · sigma) psi``,
    where ``a = (dt / 2) * omega_vec`` and ``r = sqrt(1 + ||a||^2)``.

    Preserves ``||psi|| = 1`` within ``< 1e-6`` over ``K=64`` steps in ``fp32``
    without ad-hoc renormalization, and matches ``cayley_step`` under the Hopf map.
    """
    if not torch.is_complex(psi):
        raise TypeError(f"su2_cayley_step expects complex spinors, got {psi.dtype}.")
    if omega_vec.dtype != torch.float32:
        raise TypeError(f"omega_vec must be float32, got {omega_vec.dtype}.")
    if psi.shape[-1] != 2 or omega_vec.shape[-1] != 3:
        raise ValueError(
            f"Expected psi (..., N, 2) and omega_vec (..., N, 3); got "
            f"{tuple(psi.shape)} and {tuple(omega_vec.shape)}."
        )

    a = (0.5 * dt) * omega_vec
    ax = a[..., 0]
    ay = a[..., 1]
    az = a[..., 2]
    a2 = ax * ax + ay * ay + az * az
    r = torch.sqrt(1.0 + a2)
    c_diag = -a2 / (r * (1.0 + r))
    inv_r = 1.0 / r

    up = psi[..., 0]
    dn = psi[..., 1]

    zero = torch.zeros_like(az)
    # -i (a · sigma) psi:
    #   row 0: (-i az) up + (-ay - i ax) dn
    #   row 1: (ay - i ax) up + (+i az) dn
    d_up = c_diag * up + (
        torch.complex(zero, -az) * up + torch.complex(-ay, -ax) * dn
    ) * inv_r
    d_dn = c_diag * dn + (
        torch.complex(ay, -ax) * up + torch.complex(zero, az) * dn
    ) * inv_r
    return psi + torch.stack((d_up, d_dn), dim=-1).to(torch.complex64)


def spinors_to_platonic(psi: Tensor, norms: Tensor) -> Tensor:
    """Pack unit spinors ``(..., N, 2)`` and norms ``(..., N)`` back to ``(..., 4*N)`` fp32."""
    if not torch.is_complex(psi):
        raise TypeError(f"spinors_to_platonic expects complex spinors, got {psi.dtype}.")
    scaled = psi * norms.unsqueeze(-1).to(psi.real.dtype)
    re = scaled.real.to(torch.float32)
    im = scaled.imag.to(torch.float32)
    return torch.stack((re, im), dim=-1).reshape(*psi.shape[:-2], psi.shape[-2] * 4)


def _apply_polyphase_spinors(psi: Tensor, n_phases: int, scale: float) -> Tensor:
    """Expand ``[B, N, 2]`` spinors across ``n_phases`` symmetric phases ``2π p / n_phases``.

    For ``n_phases = 3``, phase offsets are exactly ``0, 2π/3, 4π/3`` applied via
    a 3-sublattice U(1) fiber perturbation ``scale * sin(phi_p + 2π j / 3)`` so
    that ``sum_p delta[p, j] == 0`` identically, preserving unit spinor norm
    ``||psi|| = 1`` while breaking global U(1) gauge invariance to probe attractor
    basin stability in a single batched pass.
    """
    b_sz, n_spinors, _ = psi.shape
    phis = (2.0 * math.pi / float(n_phases)) * torch.arange(
        n_phases, device=psi.device, dtype=torch.float32
    )
    idx = torch.arange(n_spinors, device=psi.device, dtype=torch.float32)
    delta = float(scale) * torch.sin(phis.unsqueeze(1) + (2.0 * math.pi / 3.0) * idx.unsqueeze(0))
    fac = torch.polar(torch.ones_like(delta), delta).to(torch.complex64)
    expanded = psi.unsqueeze(1) * fac.unsqueeze(0).unsqueeze(-1)
    return expanded.reshape(b_sz * n_phases, n_spinors, 2).contiguous()


def _aggregate_polyphase_outputs(
    refined_all: Tensor,
    bloch_all: Tensor,
    orig_key_norm: Tensor,
    batch_flat: int,
    n_phases: int,
    platonic_dim: int,
    num_spinors: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Compute cross-phase variance uncertainty and aggregate phase-mean outputs."""
    out_p = refined_all.reshape(batch_flat, n_phases, platonic_dim)
    out_n = F.normalize(out_p, dim=-1, eps=eps)
    phase_var = ((out_n - out_n.mean(dim=1, keepdim=True)) ** 2).sum(dim=-1).mean(dim=-1)
    agg = out_p.mean(dim=1)
    agg_norm = torch.linalg.vector_norm(agg, ord=2, dim=-1, keepdim=True)
    agg = agg * (orig_key_norm / torch.clamp(agg_norm, min=eps))

    bloch_p = bloch_all.reshape(batch_flat, n_phases, num_spinors, 3)
    bloch_agg = F.normalize(bloch_p.mean(dim=1), dim=-1, eps=eps)
    return agg, bloch_agg, phase_var, float(phase_var.mean().item())


VALID_ALPHA_SCHEDULES: tuple[str, ...] = ("constant", "annealed", "linear_ramp", "cosine_ramp")


def compute_alpha_schedule(
    num_steps: int,
    alpha: float,
    alpha_min: float = 0.0,
    schedule: str = "constant",
) -> tuple[float, ...]:
    """Return per-step non-negative Gilbert damping ``alpha(k) >= 0`` for ``k = 0..num_steps-1``."""
    if num_steps < 0:
        raise ValueError(f"num_steps must be >= 0, got {num_steps}.")
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    if alpha_min < 0.0:
        raise ValueError(f"alpha_min must be >= 0, got {alpha_min}.")
    if schedule not in VALID_ALPHA_SCHEDULES:
        raise ValueError(
            f"Unsupported alpha_schedule {schedule!r}; expected one of {VALID_ALPHA_SCHEDULES}."
        )
    if num_steps == 0:
        return ()

    a_max = float(alpha)
    a_min = float(alpha_min)
    if schedule == "constant":
        return (max(0.0, a_max),) * num_steps

    vals: list[float] = []
    if schedule == "annealed":
        # Two-phase explore-then-lock: keep alpha_min during the first 65% of steps
        # so precession can escape harsh kicks, then smoothly cosine-ramp to alpha.
        k_explore = int(0.65 * num_steps)
        ramp_len = max(1, num_steps - k_explore)
        for k in range(num_steps):
            if k < k_explore:
                a_k = a_min
            else:
                u = (k - k_explore + 1) / float(ramp_len)
                w = 0.5 * (1.0 - math.cos(math.pi * u))
                a_k = a_min + (a_max - a_min) * w
            vals.append(max(0.0, float(a_k)))
        return tuple(vals)

    if schedule == "linear_ramp":
        for k in range(num_steps):
            a_k = a_min + (a_max - a_min) * ((k + 1) / float(num_steps))
            vals.append(max(0.0, float(a_k)))
        return tuple(vals)

    # cosine_ramp
    for k in range(num_steps):
        u = (k + 1) / float(num_steps)
        w = 0.5 * (1.0 - math.cos(math.pi * u))
        a_k = a_min + (a_max - a_min) * w
        vals.append(max(0.0, float(a_k)))
    return tuple(vals)


class AblationMode(str, Enum):
    """Matched-budget single-mechanism ablation toggles for ``SolisCore``."""

    NONE = "none"
    NO_PRECESSION = "no_precession"
    FLAT_EUCLIDEAN_LN = "flat_euclidean_ln"
    NO_DAMPING = "no_damping"
    NO_HOLOGRAPHIC_STATIC = "no_holographic_static"
    NO_HOLOGRAPHIC_MLP = "no_holographic_mlp"


@dataclass
class SolisCoreConfig:
    """Configuration for the unified ``< 50 MiB`` fp32 ``SolisCore`` key-refiner."""

    platonic_dim: int = 256
    kagome_lx: int = 3
    kagome_ly: int = 7
    j_rgb: tuple[float, float, float] = (-0.15, -0.12, -0.18)
    decay_rates: tuple[float, ...] = (0.05, 0.005, 0.0)
    learning_rate: float = 0.9
    omega: float = 0.0
    gamma: float = 0.5
    alpha: float = 1.0
    alpha_schedule: str = "constant"
    alpha_min: float = 0.0
    dt: float = 0.08
    g_holo: float = 1.2
    g_phase: float = 2.5
    g_kagome: float = 0.0
    g_anchor: float = 0.02
    norm_blend: float = 0.0
    default_steps: int = 8
    eps: float = 1e-8
    ablation_mode: AblationMode = AblationMode.NONE
    mlp_train_steps: int = 80
    mlp_lr: float = 3e-3
    n_phases: int = 1
    phase_perturb_scale: float = 0.35

    @classmethod
    def for_kagome_csp(
        cls,
        g_kagome: float = 0.5,
        j_rgb: tuple[float, float, float] = (-1.0, -1.0, -1.0),
        **kwargs: Any,
    ) -> SolisCoreConfig:
        """Opt-in frustrated 3-J kagome CSP configuration (``g_kagome > 0``)."""
        if g_kagome <= 0.0:
            raise ValueError(f"CSP mode requires g_kagome > 0, got {g_kagome}.")
        return cls(g_kagome=g_kagome, j_rgb=j_rgb, **kwargs)

    def __post_init__(self) -> None:
        if not isinstance(self.ablation_mode, AblationMode):
            self.ablation_mode = AblationMode(self.ablation_mode)
        if self.alpha < 0.0:
            raise ValueError(f"alpha must be >= 0, got {self.alpha}.")
        if self.alpha_min < 0.0:
            raise ValueError(f"alpha_min must be >= 0, got {self.alpha_min}.")
        if self.alpha_schedule not in VALID_ALPHA_SCHEDULES:
            raise ValueError(
                f"Unsupported alpha_schedule {self.alpha_schedule!r}; "
                f"expected one of {VALID_ALPHA_SCHEDULES}."
            )
        if self.n_phases < 1:
            raise ValueError(f"n_phases must be >= 1, got {self.n_phases}.")
        if self.phase_perturb_scale < 0.0:
            raise ValueError(
                f"phase_perturb_scale must be >= 0, got {self.phase_perturb_scale}."
            )
        if self.platonic_dim <= 0 or self.platonic_dim % 4 != 0:
            raise ValueError(
                f"platonic_dim must be a positive multiple of 4, got {self.platonic_dim}."
            )
        n_spinors = self.platonic_dim // 4
        n_kag = 3 * self.kagome_lx * self.kagome_ly
        if n_kag > n_spinors:
            raise ValueError(
                f"kagome sites ({n_kag}) exceed num_spinors ({n_spinors}) for platonic_dim={self.platonic_dim}."
            )


@dataclass
class RefinementResult:
    """Output and diagnostics from a ``SolisCore`` key-refinement loop."""

    refined_key: Tensor
    bloch_final: Tensor
    trace: LyapunovTrace | None
    num_steps: int
    latency_ms: float
    phase_variance: Tensor | None = None
    mean_phase_variance: float = 0.0
    n_phases: int = 1


class SolisCore(nn.Module):
    """Unified fp32 looped complex spinor LLG + kagome + delta-rule holographic core."""

    def __init__(self, config: SolisCoreConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else SolisCoreConfig()
        cfg = self.config
        self.platonic_dim = cfg.platonic_dim
        self.num_spinors = cfg.platonic_dim // 4
        self.complex_dim = cfg.platonic_dim // 2

        self.num_kagome_sites = 3 * cfg.kagome_lx * cfg.kagome_ly
        self.register_buffer("_ez", torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32))

        if cfg.ablation_mode == AblationMode.NO_HOLOGRAPHIC_MLP:
            self.kagome: KagomeCoupling | None = None
            self.holographic: HolographicField | None = None
            # Match full SolisCore's 3-band complex64 operator parameter count:
            # 3 * complex_dim^2 real scalars ~ 2 * platonic_dim * hidden_dim.
            hidden_dim = max(16, int(round((3 * (self.complex_dim ** 2)) / self.platonic_dim)))
            self.mlp_hidden_dim = hidden_dim
            self.mlp_fc1: nn.Linear | None = nn.Linear(self.platonic_dim, hidden_dim, dtype=torch.float32)
            self.mlp_fc2: nn.Linear | None = nn.Linear(hidden_dim, self.platonic_dim, dtype=torch.float32)
            self.mlp_ln: nn.LayerNorm | None = nn.LayerNorm(self.platonic_dim, dtype=torch.float32)
        else:
            self.kagome = KagomeCoupling(
                lx=cfg.kagome_lx,
                ly=cfg.kagome_ly,
                j_r=cfg.j_rgb[0],
                j_g=cfg.j_rgb[1],
                j_b=cfg.j_rgb[2],
                periodic=True,
            )
            self.holographic = HolographicField(
                key_dim=self.complex_dim,
                val_dim=self.complex_dim,
                decay_rates=cfg.decay_rates,
                learning_rates=cfg.learning_rate,
                eps=cfg.eps,
            )
            self.mlp_hidden_dim = 0
            self.mlp_fc1 = None
            self.mlp_fc2 = None
            self.mlp_ln = None

        # Cached real-float32 NumPy operator views for single-key CPU fast path.
        self._cpu_cache_versions: tuple[int, int] | None = None
        self._cpu_f_re: np.ndarray | None = None
        self._cpu_f_im: np.ndarray | None = None
        self._cpu_w_kag: np.ndarray | None = None

    def _invalidate_cpu_cache(self) -> None:
        self._cpu_cache_versions = None
        self._cpu_f_re = None
        self._cpu_f_im = None
        self._cpu_w_kag = None

    def _ensure_cpu_cache(
        self, need_kagome: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if self.holographic is None or self.kagome is None:
            raise RuntimeError(
                f"CPU holographic cache unavailable for ablation_mode={self.config.ablation_mode.value}."
            )
        cur_versions = (int(self.holographic.field._version), int(self.kagome.j_rgb._version))
        if (
            self._cpu_cache_versions != cur_versions
            or self._cpu_f_re is None
            or self._cpu_f_im is None
        ):
            f_eff = self._effective_field_matrix(torch.device("cpu")).detach().contiguous()
            self._cpu_f_re = np.ascontiguousarray(f_eff.real.numpy(), dtype=np.float32)
            self._cpu_f_im = np.ascontiguousarray(f_eff.imag.numpy(), dtype=np.float32)
            self._cpu_w_kag = None
            self._cpu_cache_versions = cur_versions
        if need_kagome and self._cpu_w_kag is None:
            w_kag = self.kagome.dense_coupling_matrix().detach().to(device="cpu", dtype=torch.float32).contiguous()
            self._cpu_w_kag = np.ascontiguousarray(w_kag.numpy(), dtype=np.float32)
        return self._cpu_f_re, self._cpu_f_im, self._cpu_w_kag

    def _effective_field_matrix(self, device: torch.device) -> Tensor:
        w = self.holographic.band_weights.to(device=device, dtype=torch.float32)
        f = self.holographic.field.to(device=device, dtype=torch.complex64)
        return (f * w.view(self.holographic.num_bands, 1, 1)).sum(dim=0)

    def _pack_complex_keys(self, keys: Tensor) -> Tensor:
        if keys.dtype != torch.float32:
            raise TypeError(f"Expected float32 Platonic keys, got {keys.dtype}.")
        if keys.shape[-1] != self.platonic_dim:
            raise ValueError(f"Expected last dim {self.platonic_dim}, got {keys.shape[-1]}.")
        psi, _ = platonic_to_spinors(keys, eps=self.config.eps)
        return psi.reshape(*keys.shape[:-1], self.complex_dim).contiguous()

    def imprint_memories(
        self,
        keys: Tensor,
        values: Tensor | None = None,
        passes: int = 3,
        dt: float = 0.0,
    ) -> None:
        """Write canonical Platonic keys into holographic memory (or train MLP baseline)."""
        if passes < 1:
            raise ValueError(f"passes must be >= 1, got {passes}.")
        if keys.ndim != 2:
            raise ValueError(f"imprint_memories expects 2D [M, {self.platonic_dim}] keys.")
        if keys.dtype != torch.float32:
            raise TypeError(f"Expected float32 Platonic keys, got {keys.dtype}.")
        if keys.shape[-1] != self.platonic_dim:
            raise ValueError(f"Expected last dim {self.platonic_dim}, got {keys.shape[-1]}.")

        mode = self.config.ablation_mode
        if mode == AblationMode.NO_HOLOGRAPHIC_STATIC:
            return

        if mode == AblationMode.NO_HOLOGRAPHIC_MLP:
            assert self.mlp_fc1 is not None and self.mlp_fc2 is not None and self.mlp_ln is not None
            target = keys if values is None else values
            if target.shape != keys.shape:
                raise ValueError(
                    f"values shape {tuple(target.shape)} != keys shape {tuple(keys.shape)}."
                )
            dev = self._ez.device
            k_in = keys.detach().to(device=dev, dtype=torch.float32)
            t_out = target.detach().to(device=dev, dtype=torch.float32)
            k_scale = torch.linalg.vector_norm(k_in, ord=2, dim=-1, keepdim=True).clamp(min=self.config.eps)
            t_scale = torch.linalg.vector_norm(t_out, ord=2, dim=-1, keepdim=True).clamp(min=self.config.eps)
            k_normed = k_in / k_scale
            t_normed = t_out / t_scale
            gen = torch.Generator(device=dev).manual_seed(12345)
            opt = torch.optim.Adam(
                list(self.mlp_fc1.parameters())
                + list(self.mlp_fc2.parameters())
                + list(self.mlp_ln.parameters()),
                lr=self.config.mlp_lr,
            )
            n_train = min(160, int(self.config.mlp_train_steps) * max(1, passes // 2))
            dt_f = float(self.config.dt)
            sqrt_d = math.sqrt(float(self.platonic_dim))
            with torch.enable_grad():
                for _ in range(n_train):
                    noise = torch.randn(k_normed.shape, generator=gen, device=dev, dtype=torch.float32)
                    noise = noise / torch.clamp(
                        torch.linalg.vector_norm(noise, ord=2, dim=-1, keepdim=True), min=self.config.eps
                    )
                    x_mix = torch.cat([k_normed, k_normed + 0.35 * noise], dim=0)
                    y_mix = torch.cat([t_normed, t_normed], dim=0)
                    x_cur = x_mix
                    # Unroll 2 residual steps during training so K-step rollout stays stable.
                    for _s in range(2):
                        delta = self.mlp_fc2(F.gelu(self.mlp_fc1(x_cur)))
                        x_cur = self.mlp_ln(x_cur + dt_f * delta) / sqrt_d
                    loss = F.mse_loss(x_cur, y_mix)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            return

        assert self.holographic is not None
        z_keys = self._pack_complex_keys(keys)
        if values is None:
            k_norms = torch.linalg.vector_norm(z_keys, ord=2, dim=-1, keepdim=True)
            z_vals = z_keys / torch.clamp(k_norms, min=self.config.eps)
        else:
            if values.shape != keys.shape:
                raise ValueError(
                    f"values shape {tuple(values.shape)} != keys shape {tuple(keys.shape)}."
                )
            z_raw = self._pack_complex_keys(values)
            v_norms = torch.linalg.vector_norm(z_raw, ord=2, dim=-1, keepdim=True)
            z_vals = z_raw / torch.clamp(v_norms, min=self.config.eps)

        for p in range(passes):
            self.holographic.write_batch(z_keys, z_vals, dt=dt if p == 0 else 0.0)
        self._invalidate_cpu_cache()

    def _refine_single_cpu_fast(
        self,
        x_np: np.ndarray,
        steps: int,
        gamma: float,
        alpha: float,
        dt: float,
        omega_z: float,
        g_holo: float,
        g_phase: float,
        g_kagome: float,
        g_anchor: float,
        eps: float,
        alpha_vals: tuple[float, ...] | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Real-valued ``float32`` single-key CPU fast path avoiding OpenBLAS ``cgemv`` contention."""
        use_kag = g_kagome != 0.0
        f_re, f_im, w_kag = self._ensure_cpu_cache(need_kagome=use_kag)
        n_spinors = self.num_spinors
        n_kag = self.num_kagome_sites

        v = x_np.reshape(n_spinors, 4)
        ur = v[:, 0].copy()
        ui = v[:, 1].copy()
        dr = v[:, 2].copy()
        di = v[:, 3].copy()
        norms = np.sqrt(ur * ur + ui * ui + dr * dr + di * di)
        inv_n = 1.0 / np.maximum(norms, eps)
        ur *= inv_n
        ui *= inv_n
        dr *= inv_n
        di *= inv_n

        sx = 2.0 * (ur * dr + ui * di)
        sy = 2.0 * (ur * di - ui * dr)
        sz = (ur * ur + ui * ui) - (dr * dr + di * di)
        sx0 = sx.copy()
        sy0 = sy.copy()
        sz0 = sz.copy()

        half_dt = np.float32(0.5 * dt)
        g_holo_f = np.float32(g_holo)
        g_phase_f = np.float32(g_phase)
        g_kag_f = np.float32(g_kagome)
        g_anc_f = np.float32(g_anchor)
        gamma_f = np.float32(gamma)
        alpha_const_f = np.float32(alpha)
        omega_f = np.float32(omega_z)
        two_f = np.float32(2.0)
        one_f = np.float32(1.0)
        eps_f = np.float32(eps)

        zr = np.empty(self.complex_dim, dtype=np.float32)
        zi = np.empty(self.complex_dim, dtype=np.float32)

        for step_idx in range(steps):
            alpha_f = np.float32(alpha_vals[step_idx]) if alpha_vals is not None else alpha_const_f
            zr[0::2] = ur
            zr[1::2] = dr
            zi[0::2] = ui
            zi[1::2] = di
            z_norm = math.sqrt(float(np.dot(zr, zr) + np.dot(zi, zi)))
            inv_z = np.float32(1.0 / max(z_norm, eps))
            kr = zr * inv_z
            ki = zi * inv_z

            mr = f_re @ kr - f_im @ ki
            mi = f_im @ kr + f_re @ ki
            mur = mr[0::2]
            mdr = mr[1::2]
            mui = mi[0::2]
            mdi = mi[1::2]
            inv_m = one_f / np.maximum(
                np.sqrt(mur * mur + mui * mui + mdr * mdr + mdi * mdi), eps_f
            )
            mur = mur * inv_m
            mui = mui * inv_m
            mdr = mdr * inv_m
            mdi = mdi * inv_m

            hx = g_holo_f * (two_f * (mur * mdr + mui * mdi)) + g_anc_f * sx0
            hy = g_holo_f * (two_f * (mur * mdi - mui * mdr)) + g_anc_f * sy0
            hz = g_holo_f * ((mur * mur + mui * mui) - (mdr * mdr + mdi * mdi)) + g_anc_f * sz0

            if use_kag and w_kag is not None:
                hx[:n_kag] += g_kag_f * (w_kag @ sx[:n_kag])
                hy[:n_kag] += g_kag_f * (w_kag @ sy[:n_kag])
                hz[:n_kag] += g_kag_f * (w_kag @ sz[:n_kag])
            if omega_z != 0.0:
                hz = hz + omega_f

            if g_phase != 0.0:
                ov_im = (ur * mui - ui * mur) + (dr * mdi - di * mdr)
                p_coeff = (-g_phase_f) * ov_im
                ex = hx + p_coeff * sx
                ey = hy + p_coeff * sy
                ez = hz + p_coeff * sz
            else:
                ex, ey, ez = hx, hy, hz

            ax = half_dt * (gamma_f * ex + alpha_f * (sy * ez - sz * ey))
            ay = half_dt * (gamma_f * ey + alpha_f * (sz * ex - sx * ez))
            az = half_dt * (gamma_f * ez + alpha_f * (sx * ey - sy * ex))
            a2 = ax * ax + ay * ay + az * az
            sc = two_f / (one_f + a2)

            ux = ay * sz - az * sy
            uy = az * sx - ax * sz
            uz = ax * sy - ay * sx
            sx = sx + sc * (ux + ay * uz - az * uy)
            sy = sy + sc * (uy + az * ux - ax * uz)
            sz = sz + sc * (uz + ax * uy - ay * ux)

            r = np.sqrt(one_f + a2)
            cd = -a2 / (r * (one_f + r))
            ir = one_f / r
            ur_n = ur + cd * ur + (az * ui - ay * dr + ax * di) * ir
            ui_n = ui + cd * ui + (-az * ur - ay * di - ax * dr) * ir
            dr_n = dr + cd * dr + (ay * ur + ax * ui - az * di) * ir
            di_n = di + cd * di + (ay * ui - ax * ur + az * dr) * ir
            ur, ui, dr, di = ur_n, ui_n, dr_n, di_n

        out = np.empty((n_spinors, 4), dtype=np.float32)
        out[:, 0] = ur * norms
        out[:, 1] = ui * norms
        out[:, 2] = dr * norms
        out[:, 3] = di * norms
        bloch = np.empty((n_spinors, 3), dtype=np.float32)
        bloch[:, 0] = sx
        bloch[:, 1] = sy
        bloch[:, 2] = sz
        return out.reshape(self.platonic_dim), bloch

    def refine_key(
        self,
        key: Tensor,
        num_steps: int | None = None,
        track_lyapunov: bool = True,
        gamma_override: float | None = None,
        alpha_override: float | None = None,
        use_fast_path: bool = True,
        ablation_override: AblationMode | str | None = None,
        n_phases_override: int | None = None,
        alpha_schedule_override: str | None = None,
        alpha_min_override: float | None = None,
        field_override: Tensor | None = None,
    ) -> RefinementResult:
        """Loop ``K`` exact ``fp32`` Cayley + residual SU(2) spinor LLG steps (or ablation)."""
        if key.dtype != torch.float32:
            raise TypeError(f"SolisCore.refine_key requires float32 input, got {key.dtype}.")
        if key.shape[-1] != self.platonic_dim:
            raise ValueError(f"Expected last dim {self.platonic_dim}, got {key.shape[-1]}.")
        if field_override is not None:
            if field_override.shape != (self.complex_dim, self.complex_dim):
                raise ValueError(
                    f"field_override must have shape ({self.complex_dim}, {self.complex_dim}), "
                    f"got {tuple(field_override.shape)}."
                )

        cfg = self.config
        eff_n_phases = int(cfg.n_phases if n_phases_override is None else n_phases_override)
        if eff_n_phases < 1:
            raise ValueError(f"n_phases must be >= 1, got {eff_n_phases}.")
        phase_scale = float(cfg.phase_perturb_scale)
        mode = (
            cfg.ablation_mode
            if ablation_override is None
            else (
                ablation_override
                if isinstance(ablation_override, AblationMode)
                else AblationMode(ablation_override)
            )
        )
        steps = int(cfg.default_steps if num_steps is None else num_steps)
        if steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {steps}.")

        if gamma_override is not None:
            gamma = float(gamma_override)
        elif mode == AblationMode.NO_PRECESSION:
            gamma = 0.0
        else:
            gamma = float(cfg.gamma)

        if alpha_override is not None:
            alpha = float(alpha_override)
        elif mode == AblationMode.NO_DAMPING:
            alpha = 0.0
        else:
            alpha = float(cfg.alpha)

        if mode == AblationMode.NO_DAMPING:
            eff_alpha_min = 0.0
            eff_alpha_schedule = "constant"
        else:
            eff_alpha_min = (
                float(cfg.alpha_min) if alpha_min_override is None else float(alpha_min_override)
            )
            eff_alpha_schedule = (
                cfg.alpha_schedule
                if alpha_schedule_override is None
                else str(alpha_schedule_override)
            )
        alpha_vals = compute_alpha_schedule(
            steps, alpha=alpha, alpha_min=eff_alpha_min, schedule=eff_alpha_schedule
        )

        dt = float(cfg.dt)
        omega_z = float(cfg.omega)
        g_holo = float(cfg.g_holo)
        g_phase = float(cfg.g_phase)
        g_kagome = float(cfg.g_kagome)
        g_anchor = float(cfg.g_anchor)
        norm_blend = float(cfg.norm_blend)
        n_kag = self.num_kagome_sites
        eps = cfg.eps

        single = key.ndim == 1
        x = key.unsqueeze(0) if single else key
        lead = x.shape[:-1]
        batch_flat = 1
        for dim_s in lead:
            batch_flat *= int(dim_s)

        if mode == AblationMode.NO_HOLOGRAPHIC_STATIC:
            t0_ns = time.perf_counter_ns()
            with torch.no_grad():
                x_2d = x.reshape(batch_flat, self.platonic_dim)
                psi, _ = platonic_to_spinors(x_2d, eps=eps)
                bloch_out = spinors_to_bloch(psi).reshape(*lead, self.num_spinors, 3)
                refined = x.clone()
                if single:
                    refined = refined.squeeze(0)
                    bloch_out = bloch_out.squeeze(0)
            return RefinementResult(
                refined_key=refined,
                bloch_final=bloch_out,
                trace=None,
                num_steps=0,
                latency_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                phase_variance=(
                    torch.zeros((), device=key.device, dtype=torch.float32)
                    if (eff_n_phases > 1 and single)
                    else (
                        torch.zeros(lead, device=key.device, dtype=torch.float32)
                        if eff_n_phases > 1
                        else None
                    )
                ),
                mean_phase_variance=0.0,
                n_phases=eff_n_phases,
            )

        if mode == AblationMode.NO_HOLOGRAPHIC_MLP:
            if self.mlp_fc1 is None or self.mlp_fc2 is None or self.mlp_ln is None:
                raise RuntimeError(
                    "NO_HOLOGRAPHIC_MLP requires constructing SolisCore with "
                    "ablation_mode=AblationMode.NO_HOLOGRAPHIC_MLP."
                )
            t0_ns = time.perf_counter_ns()
            x_2d = x.reshape(batch_flat, self.platonic_dim)
            sqrt_d = math.sqrt(float(self.platonic_dim))
            with torch.no_grad():
                orig_norm = torch.linalg.vector_norm(x_2d, ord=2, dim=-1, keepdim=True)
                if eff_n_phases > 1:
                    psi_0, norms_0 = platonic_to_spinors(x_2d, eps=eps)
                    psi_p = _apply_polyphase_spinors(psi_0, eff_n_phases, phase_scale)
                    norms_p = norms_0.unsqueeze(1).expand(-1, eff_n_phases, -1).reshape(
                        batch_flat * eff_n_phases, self.num_spinors
                    )
                    x_in = spinors_to_platonic(psi_p, norms_p)
                    run_norm = orig_norm.unsqueeze(1).expand(-1, eff_n_phases, -1).reshape(
                        batch_flat * eff_n_phases, 1
                    )
                else:
                    x_in = x_2d
                    run_norm = orig_norm
                x_cur = x_in / torch.clamp(run_norm, min=eps)
                for _ in range(steps):
                    delta = self.mlp_fc2(F.gelu(self.mlp_fc1(x_cur)))
                    x_cur = self.mlp_ln(x_cur + dt * delta) / sqrt_d
                refined_all = x_cur * run_norm
                psi_out, _ = platonic_to_spinors(refined_all, eps=eps)
                bloch_all = spinors_to_bloch(psi_out)
                if eff_n_phases > 1:
                    refined_2d, bloch_2d, p_var, mean_pv = _aggregate_polyphase_outputs(
                        refined_all, bloch_all, orig_norm, batch_flat, eff_n_phases,
                        self.platonic_dim, self.num_spinors, eps,
                    )
                    p_var_out: Tensor | None = p_var.squeeze(0) if single else p_var.reshape(*lead)
                else:
                    refined_2d, bloch_2d, p_var_out, mean_pv = refined_all, bloch_all, None, 0.0
                bloch_out = bloch_2d.reshape(*lead, self.num_spinors, 3)
                refined = refined_2d.reshape(*lead, self.platonic_dim)
                if single:
                    refined = refined.squeeze(0)
                    bloch_out = bloch_out.squeeze(0)
            return RefinementResult(
                refined_key=refined,
                bloch_final=bloch_out,
                trace=None,
                num_steps=steps,
                latency_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                phase_variance=p_var_out,
                mean_phase_variance=mean_pv,
                n_phases=eff_n_phases,
            )

        if self.holographic is None or self.kagome is None:
            raise RuntimeError(
                f"Holographic/kagome operators unavailable for ablation_mode={cfg.ablation_mode.value}."
            )

        if mode == AblationMode.FLAT_EUCLIDEAN_LN:
            t0_ns = time.perf_counter_ns()
            x_2d = x.reshape(batch_flat, self.platonic_dim)
            sqrt_d = math.sqrt(float(self.platonic_dim))
            with torch.no_grad():
                orig_norm = torch.linalg.vector_norm(x_2d, ord=2, dim=-1, keepdim=True)
                if eff_n_phases > 1:
                    psi_0, norms_0 = platonic_to_spinors(x_2d, eps=eps)
                    psi_p = _apply_polyphase_spinors(psi_0, eff_n_phases, phase_scale)
                    norms_p = norms_0.unsqueeze(1).expand(-1, eff_n_phases, -1).reshape(
                        batch_flat * eff_n_phases, self.num_spinors
                    )
                    x_run = spinors_to_platonic(psi_p, norms_p)
                    run_norm = orig_norm.unsqueeze(1).expand(-1, eff_n_phases, -1).reshape(
                        batch_flat * eff_n_phases, 1
                    )
                    run_b = batch_flat * eff_n_phases
                else:
                    x_run = x_2d
                    run_norm = orig_norm
                    run_b = batch_flat
                x0 = x_run
                x_cur = x_run
                f_eff_t = (
                    field_override.to(device=x_2d.device, dtype=torch.complex64).T.contiguous()
                    if field_override is not None
                    else self._effective_field_matrix(x_2d.device).T.contiguous()
                )
                w_kag = (
                    self.kagome.dense_coupling_matrix().to(device=x_2d.device, dtype=torch.float32)
                    if g_kagome != 0.0
                    else None
                )
                for _ in range(steps):
                    z = self._pack_complex_keys(x_cur)
                    z_norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
                    k_hat = z / torch.clamp(z_norm, min=eps)
                    z_mem = k_hat @ f_eff_t
                    x_mem_raw = torch.stack((z_mem.real, z_mem.imag), dim=-1).reshape(
                        run_b, self.platonic_dim
                    ).to(torch.float32)
                    x_mem_norm = torch.linalg.vector_norm(x_mem_raw, ord=2, dim=-1, keepdim=True)
                    x_mem = x_mem_raw * (run_norm / torch.clamp(x_mem_norm, min=eps))
                    drive = g_holo * (x_mem - x_cur) + g_anchor * (x0 - x_cur)
                    if w_kag is not None:
                        x_blocks = x_cur.reshape(run_b, self.num_spinors, 4)
                        kag_upd = torch.matmul(w_kag, x_blocks[:, :n_kag, :])
                        drive_blocks = drive.reshape(run_b, self.num_spinors, 4)
                        drive_blocks[:, :n_kag, :] = drive_blocks[:, :n_kag, :] + g_kagome * kag_upd
                        drive = drive_blocks.reshape(run_b, self.platonic_dim)
                    x_next = F.layer_norm(x_cur + dt * drive, (self.platonic_dim,))
                    x_cur = x_next * (run_norm / sqrt_d)
                psi_out, _ = platonic_to_spinors(x_cur, eps=eps)
                bloch_all = spinors_to_bloch(psi_out)
                if eff_n_phases > 1:
                    refined_2d, bloch_2d, p_var, mean_pv = _aggregate_polyphase_outputs(
                        x_cur, bloch_all, orig_norm, batch_flat, eff_n_phases,
                        self.platonic_dim, self.num_spinors, eps,
                    )
                    p_var_out = p_var.squeeze(0) if single else p_var.reshape(*lead)
                else:
                    refined_2d, bloch_2d, p_var_out, mean_pv = x_cur, bloch_all, None, 0.0
                bloch_out = bloch_2d.reshape(*lead, self.num_spinors, 3)
                refined = refined_2d.reshape(*lead, self.platonic_dim)
                if single:
                    refined = refined.squeeze(0)
                    bloch_out = bloch_out.squeeze(0)
            return RefinementResult(
                refined_key=refined,
                bloch_final=bloch_out,
                trace=None,
                num_steps=steps,
                latency_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                phase_variance=p_var_out,
                mean_phase_variance=mean_pv,
                n_phases=eff_n_phases,
            )

        if (
            use_fast_path
            and field_override is None
            and eff_n_phases == 1
            and mode in (AblationMode.NONE, AblationMode.NO_PRECESSION, AblationMode.NO_DAMPING)
            and key.device.type == "cpu"
            and batch_flat == 1
            and not track_lyapunov
            and norm_blend == 0.0
        ):
            t0_ns = time.perf_counter_ns()
            x_np = x.detach().contiguous().numpy().reshape(self.platonic_dim)
            out_np, bloch_np = self._refine_single_cpu_fast(
                x_np=x_np,
                steps=steps,
                gamma=gamma,
                alpha=alpha,
                dt=dt,
                omega_z=omega_z,
                g_holo=g_holo,
                g_phase=g_phase,
                g_kagome=g_kagome,
                g_anchor=g_anchor,
                eps=eps,
                alpha_vals=alpha_vals,
            )
            latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            refined = torch.from_numpy(out_np)
            bloch_out = torch.from_numpy(bloch_np)
            if not single:
                refined = refined.reshape(*lead, self.platonic_dim)
                bloch_out = bloch_out.reshape(*lead, self.num_spinors, 3)
            return RefinementResult(
                refined_key=refined,
                bloch_final=bloch_out,
                trace=None,
                num_steps=steps,
                latency_ms=latency_ms,
            )

        x_2d = x.reshape(batch_flat, self.platonic_dim)
        t0_ns = time.perf_counter_ns()

        with torch.no_grad():
            psi_base, norms_base = platonic_to_spinors(x_2d, eps=eps)
            orig_key_norm = torch.linalg.vector_norm(x_2d, ord=2, dim=-1, keepdim=True)
            if eff_n_phases > 1:
                psi = _apply_polyphase_spinors(psi_base, eff_n_phases, phase_scale)
                norms = norms_base.unsqueeze(1).expand(-1, eff_n_phases, -1).reshape(
                    batch_flat * eff_n_phases, self.num_spinors
                ).contiguous()
                run_batch = batch_flat * eff_n_phases
            else:
                psi = psi_base
                norms = norms_base
                run_batch = batch_flat
            norms_cur = norms.clone()
            orig_total_norm = torch.linalg.vector_norm(norms, ord=2, dim=-1, keepdim=True)
            s = spinors_to_bloch(psi)
            s0 = s

            f_eff_t = (
                field_override.to(device=x_2d.device, dtype=torch.complex64).T.contiguous()
                if field_override is not None
                else self._effective_field_matrix(x_2d.device).T.contiguous()
            )
            w_kag = (
                self.kagome.dense_coupling_matrix().to(device=x_2d.device, dtype=torch.float32)
                if g_kagome != 0.0
                else None
            )
            ez = self._ez.to(device=x_2d.device, dtype=torch.float32)
            omega_bias = omega_z * ez if omega_z != 0.0 else None

            tracker = LyapunovTracker(dt=dt, tol=1e-6) if track_lyapunov else None

            for step_idx in range(steps):
                z = psi.reshape(run_batch, self.complex_dim)
                z_norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
                k_hat = z / torch.clamp(z_norm, min=eps)

                z_mem = k_hat @ f_eff_t
                psi_mem = z_mem.reshape(run_batch, self.num_spinors, 2)
                mem_norms = torch.linalg.vector_norm(psi_mem, ord=2, dim=-1)
                psi_mem_hat = psi_mem / torch.clamp(mem_norms.unsqueeze(-1), min=eps)

                s_mem = spinors_to_bloch(psi_mem_hat)
                h_bloch = g_holo * s_mem + g_anchor * s0

                if w_kag is not None:
                    h_kag = torch.matmul(w_kag, s[:, :n_kag, :])
                    h_bloch[:, :n_kag, :] = h_bloch[:, :n_kag, :] + g_kagome * h_kag

                if omega_bias is not None:
                    h_bloch = h_bloch + omega_bias

                overlap = (psi.conj() * psi_mem_hat).sum(dim=-1)
                if g_phase != 0.0:
                    h_parallel = (-g_phase * overlap.imag).unsqueeze(-1) * s
                    h_eff = h_bloch + h_parallel
                else:
                    h_eff = h_bloch

                omega_vec = llg_angular_velocity(s, h_eff, gamma=gamma, alpha=alpha_vals[step_idx])
                s_next = cayley_step(s, omega_vec, dt)
                psi_next = su2_cayley_step(psi, omega_vec, dt)

                if norm_blend > 0.0:
                    mem_total = torch.linalg.vector_norm(mem_norms, ord=2, dim=-1, keepdim=True)
                    target_norms = mem_norms * (orig_total_norm / torch.clamp(mem_total, min=eps))
                    coherence_gate = overlap.real.clamp(min=0.0)
                    rate = (norm_blend * dt) * coherence_gate
                    norms_cur = norms_cur + rate * (target_norms - norms_cur)

                if tracker is not None:
                    tracker.update(s, s_next, h_bloch)

                s = s_next
                psi = psi_next

            refined_all = spinors_to_platonic(psi, norms_cur)
            if eff_n_phases > 1:
                refined_2d, bloch_2d, p_var, mean_pv = _aggregate_polyphase_outputs(
                    refined_all, s, orig_key_norm, batch_flat, eff_n_phases,
                    self.platonic_dim, self.num_spinors, eps,
                )
                p_var_out: Tensor | None = p_var.squeeze(0) if single else p_var.reshape(*lead)
            else:
                refined_2d, bloch_2d, p_var_out, mean_pv = refined_all, s, None, 0.0
            trace = tracker.finalize() if tracker is not None else None

        latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        refined = refined_2d.reshape(*lead, self.platonic_dim)
        bloch_out = bloch_2d.reshape(*lead, self.num_spinors, 3)
        if single:
            refined = refined.squeeze(0)
            bloch_out = bloch_out.squeeze(0)

        return RefinementResult(
            refined_key=refined,
            bloch_final=bloch_out,
            trace=trace,
            num_steps=steps,
            latency_ms=latency_ms,
            phase_variance=p_var_out,
            mean_phase_variance=mean_pv,
            n_phases=eff_n_phases,
        )

    def refine_from_bus(
        self,
        in_bus: PlatonicShmBus,
        out_bus: PlatonicShmBus | None = None,
        num_steps: int | None = None,
        verify_crc: bool = True,
        track_lyapunov: bool = False,
        device: str | torch.device | None = None,
        frame: PlatonicFrame | None = None,
        n_phases_override: int | None = None,
    ) -> tuple[PlatonicFrame, RefinementResult] | None:
        """Read latest CRC-verified 256-PC key from ``in_bus``, refine, and optionally publish."""
        if frame is None:
            frame = in_bus.read_latest(verify_crc=verify_crc)
        if frame is None:
            return None
        eff_n_phases = int(self.config.n_phases if n_phases_override is None else n_phases_override)
        target_dev = torch.device(device) if device is not None else self._ez.device
        if (
            target_dev.type == "cpu"
            and eff_n_phases == 1
            and self.config.ablation_mode in (AblationMode.NONE, AblationMode.NO_PRECESSION, AblationMode.NO_DAMPING)
            and not track_lyapunov
            and self.config.norm_blend == 0.0
        ):
            cfg = self.config
            steps = int(cfg.default_steps if num_steps is None else num_steps)
            gamma = 0.0 if cfg.ablation_mode == AblationMode.NO_PRECESSION else float(cfg.gamma)
            if cfg.ablation_mode == AblationMode.NO_DAMPING:
                alpha = 0.0
                alpha_vals = compute_alpha_schedule(steps, alpha=0.0, alpha_min=0.0, schedule="constant")
            else:
                alpha = float(cfg.alpha)
                alpha_vals = compute_alpha_schedule(
                    steps,
                    alpha=alpha,
                    alpha_min=float(cfg.alpha_min),
                    schedule=cfg.alpha_schedule,
                )
            t0_ns = time.perf_counter_ns()
            out_np, bloch_np = self._refine_single_cpu_fast(
                x_np=frame.coords,
                steps=steps,
                gamma=gamma,
                alpha=alpha,
                dt=float(cfg.dt),
                omega_z=float(cfg.omega),
                g_holo=float(cfg.g_holo),
                g_phase=float(cfg.g_phase),
                g_kagome=float(cfg.g_kagome),
                g_anchor=float(cfg.g_anchor),
                eps=cfg.eps,
                alpha_vals=alpha_vals,
            )
            latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            res = RefinementResult(
                refined_key=torch.from_numpy(out_np),
                bloch_final=torch.from_numpy(bloch_np),
                trace=None,
                num_steps=steps,
                latency_ms=latency_ms,
            )
            if out_bus is not None:
                out_norm = math.sqrt(float(np.dot(out_np, out_np)))
                out_bus.publish_frame(
                    seq_id=frame.seq_id,
                    token_idx=frame.token_idx,
                    token_id=frame.token_id,
                    vec_256=out_np,
                    residual_norm=out_norm,
                    flags=frame.flags | PLATONIC_FLAG_SOLIS_REFINED,
                )
            return frame, res

        key_t = frame.to_torch(device=target_dev)
        res = self.refine_key(
            key_t,
            num_steps=num_steps,
            track_lyapunov=track_lyapunov,
            n_phases_override=eff_n_phases,
        )
        if out_bus is not None:
            out_norm = float(torch.linalg.vector_norm(res.refined_key).item())
            out_bus.publish_frame(
                seq_id=frame.seq_id,
                token_idx=frame.token_idx,
                token_id=frame.token_id,
                vec_256=res.refined_key,
                residual_norm=out_norm,
                flags=frame.flags | PLATONIC_FLAG_SOLIS_REFINED,
            )
        return frame, res

    def memory_bytes(self) -> int:
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total

    def budget_summary(self, num_steps: int = 8, n_phases: int | None = None) -> dict[str, Any]:
        """Return parameter, memory, and analytical FLOP budget for this mode."""
        mem_b = self.memory_bytes()
        mode = self.config.ablation_mode
        eff_phases = int(self.config.n_phases if n_phases is None else n_phases)
        d = self.platonic_dim
        c = self.complex_dim
        n_s = self.num_spinors
        n_k = self.num_kagome_sites
        kag_enabled = self.config.g_kagome != 0.0
        if mode == AblationMode.NO_HOLOGRAPHIC_STATIC:
            flops = 0
        elif mode == AblationMode.NO_HOLOGRAPHIC_MLP:
            # 2 linear layers (2 * 2 * d * h) + GELU + LayerNorm per step
            flops = eff_phases * num_steps * (4 * d * self.mlp_hidden_dim + 8 * d)
        elif mode == AblationMode.FLAT_EUCLIDEAN_LN:
            # Complex matvec (8 * c^2) + optional kagome (4 * 2 * n_k^2) + LayerNorm per step
            kag_flops = 8 * n_k * n_k if kag_enabled else 0
            flops = eff_phases * num_steps * (8 * c * c + kag_flops + 8 * d)
        else:
            # Complex matvec (8 * c^2) + optional kagome (3 * 2 * n_k^2) + SU(2)/SO(3) Cayley (~80/spinor)
            kag_flops = 6 * n_k * n_k if kag_enabled else 0
            flops = eff_phases * num_steps * (8 * c * c + kag_flops + 80 * n_s)
        return {
            "ablation_mode": mode.value,
            "n_phases": eff_phases,
            "memory_bytes": int(mem_b),
            "memory_mib": round(mem_b / (1024 * 1024), 4),
            "float32_equiv_params": int(mem_b // 4),
            "num_steps": int(num_steps),
            "estimated_flops_per_query": int(flops),
        }


__all__ = [
    "AblationMode",
    "RefinementResult",
    "SolisCore",
    "SolisCoreConfig",
    "VALID_ALPHA_SCHEDULES",
    "compute_alpha_schedule",
    "spinors_to_platonic",
    "su2_cayley_step",
]
