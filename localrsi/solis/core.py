"""Unified ``SolisCore``: looped complex spinor LLG + kagome + delta-rule holography.

Operates natively inside the 256-PC (512-byte) or 512-PC Canonical Platonic Mesh
with strict ``fp32`` / ``complex64`` internal dynamics and an exact cancellation-free
residual SU(2) Cayley spinor lift whose Hopf projection matches ``cayley_step``
to machine precision.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np
import torch
import torch.nn as nn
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
    dt: float = 0.08
    g_holo: float = 1.2
    g_phase: float = 2.5
    g_kagome: float = 0.02
    g_anchor: float = 0.02
    norm_blend: float = 0.0
    default_steps: int = 8
    eps: float = 1e-8

    def __post_init__(self) -> None:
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


class SolisCore(nn.Module):
    """Unified fp32 looped complex spinor LLG + kagome + delta-rule holographic core."""

    def __init__(self, config: SolisCoreConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else SolisCoreConfig()
        cfg = self.config
        self.platonic_dim = cfg.platonic_dim
        self.num_spinors = cfg.platonic_dim // 4
        self.complex_dim = cfg.platonic_dim // 2

        self.kagome = KagomeCoupling(
            lx=cfg.kagome_lx,
            ly=cfg.kagome_ly,
            j_r=cfg.j_rgb[0],
            j_g=cfg.j_rgb[1],
            j_b=cfg.j_rgb[2],
            periodic=True,
        )
        self.num_kagome_sites = self.kagome.num_sites

        self.holographic = HolographicField(
            key_dim=self.complex_dim,
            val_dim=self.complex_dim,
            decay_rates=cfg.decay_rates,
            learning_rates=cfg.learning_rate,
            eps=cfg.eps,
        )
        self.register_buffer("_ez", torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32))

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

    def _ensure_cpu_cache(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cur_versions = (int(self.holographic.field._version), int(self.kagome.j_rgb._version))
        if (
            self._cpu_cache_versions != cur_versions
            or self._cpu_f_re is None
            or self._cpu_f_im is None
            or self._cpu_w_kag is None
        ):
            f_eff = self._effective_field_matrix(torch.device("cpu")).detach().contiguous()
            w_kag = self.kagome.dense_coupling_matrix().detach().to(device="cpu", dtype=torch.float32).contiguous()
            self._cpu_f_re = np.ascontiguousarray(f_eff.real.numpy(), dtype=np.float32)
            self._cpu_f_im = np.ascontiguousarray(f_eff.imag.numpy(), dtype=np.float32)
            self._cpu_w_kag = np.ascontiguousarray(w_kag.numpy(), dtype=np.float32)
            self._cpu_cache_versions = cur_versions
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
        """Write canonical Platonic keys into the multi-scale delta-rule holographic field."""
        if passes < 1:
            raise ValueError(f"passes must be >= 1, got {passes}.")
        if keys.ndim != 2:
            raise ValueError(f"imprint_memories expects 2D [M, {self.platonic_dim}] keys.")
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
    ) -> tuple[np.ndarray, np.ndarray]:
        """Real-valued ``float32`` single-key CPU fast path avoiding OpenBLAS ``cgemv`` contention."""
        f_re, f_im, w_kag = self._ensure_cpu_cache()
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
        alpha_f = np.float32(alpha)
        omega_f = np.float32(omega_z)
        two_f = np.float32(2.0)
        one_f = np.float32(1.0)
        eps_f = np.float32(eps)

        zr = np.empty(self.complex_dim, dtype=np.float32)
        zi = np.empty(self.complex_dim, dtype=np.float32)

        for _ in range(steps):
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

            if g_kagome != 0.0:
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
    ) -> RefinementResult:
        """Loop ``K`` exact ``fp32`` Cayley + residual SU(2) spinor LLG steps."""
        if key.dtype != torch.float32:
            raise TypeError(f"SolisCore.refine_key requires float32 input, got {key.dtype}.")
        if key.shape[-1] != self.platonic_dim:
            raise ValueError(f"Expected last dim {self.platonic_dim}, got {key.shape[-1]}.")

        cfg = self.config
        steps = int(cfg.default_steps if num_steps is None else num_steps)
        if steps < 0:
            raise ValueError(f"num_steps must be >= 0, got {steps}.")

        gamma = float(cfg.gamma if gamma_override is None else gamma_override)
        alpha = float(cfg.alpha if alpha_override is None else alpha_override)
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

        if (
            use_fast_path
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
            psi, norms = platonic_to_spinors(x_2d, eps=eps)
            norms_cur = norms.clone()
            orig_total_norm = torch.linalg.vector_norm(norms, ord=2, dim=-1, keepdim=True)
            s = spinors_to_bloch(psi)
            s0 = s

            f_eff_t = self._effective_field_matrix(x_2d.device).T.contiguous()
            w_kag = (
                self.kagome.dense_coupling_matrix().to(device=x_2d.device, dtype=torch.float32)
                if g_kagome != 0.0
                else None
            )
            ez = self._ez.to(device=x_2d.device, dtype=torch.float32)
            omega_bias = omega_z * ez if omega_z != 0.0 else None

            tracker = LyapunovTracker(dt=dt, tol=1e-6) if track_lyapunov else None

            for _ in range(steps):
                z = psi.reshape(batch_flat, self.complex_dim)
                z_norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
                k_hat = z / torch.clamp(z_norm, min=eps)

                z_mem = k_hat @ f_eff_t
                psi_mem = z_mem.reshape(batch_flat, self.num_spinors, 2)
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

                omega_vec = llg_angular_velocity(s, h_eff, gamma=gamma, alpha=alpha)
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

            refined_2d = spinors_to_platonic(psi, norms_cur)
            trace = tracker.finalize() if tracker is not None else None

        latency_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
        refined = refined_2d.reshape(*lead, self.platonic_dim)
        bloch_out = s.reshape(*lead, self.num_spinors, 3)
        if single:
            refined = refined.squeeze(0)
            bloch_out = bloch_out.squeeze(0)

        return RefinementResult(
            refined_key=refined,
            bloch_final=bloch_out,
            trace=trace,
            num_steps=steps,
            latency_ms=latency_ms,
        )

    def refine_from_bus(
        self,
        in_bus: PlatonicShmBus,
        out_bus: PlatonicShmBus | None = None,
        num_steps: int | None = None,
        verify_crc: bool = True,
        track_lyapunov: bool = False,
        device: str | torch.device | None = None,
    ) -> tuple[PlatonicFrame, RefinementResult] | None:
        """Read latest CRC-verified 256-PC key from ``in_bus``, refine, and optionally publish."""
        frame = in_bus.read_latest(verify_crc=verify_crc)
        if frame is None:
            return None
        target_dev = torch.device(device) if device is not None else self.holographic.field.device
        if (
            target_dev.type == "cpu"
            and not track_lyapunov
            and self.config.norm_blend == 0.0
        ):
            cfg = self.config
            steps = int(cfg.default_steps if num_steps is None else num_steps)
            t0_ns = time.perf_counter_ns()
            out_np, bloch_np = self._refine_single_cpu_fast(
                x_np=frame.coords,
                steps=steps,
                gamma=float(cfg.gamma),
                alpha=float(cfg.alpha),
                dt=float(cfg.dt),
                omega_z=float(cfg.omega),
                g_holo=float(cfg.g_holo),
                g_phase=float(cfg.g_phase),
                g_kagome=float(cfg.g_kagome),
                g_anchor=float(cfg.g_anchor),
                eps=cfg.eps,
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
        res = self.refine_key(key_t, num_steps=num_steps, track_lyapunov=track_lyapunov)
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


__all__ = [
    "RefinementResult",
    "SolisCore",
    "SolisCoreConfig",
    "spinors_to_platonic",
    "su2_cayley_step",
]
