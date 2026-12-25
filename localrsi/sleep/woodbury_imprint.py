"""Closed-form complex Woodbury + AlphaEdit nullspace Sleep consolidation.

Extends Project Arcuate's factored Woodbury nullspace imprint into
``SolisCore``'s complex holographic field ``F``:

- Computes dynamic residual gap ``R_gap = V_target - F @ K_edit``.
- Projects edit keys into the exact orthogonal complement (nullspace ``N``) of
  protected anchor keys ``K_protect`` when ``rank(K_protect) < d_k``.
- Solves the ``m x m`` Woodbury push-through system in ``complex128`` so
  ``dF @ K_protect == 0`` to floating-point precision (``>= 99.999%`` retention).
- Falls back cleanly to soft Woodbury damping when ``K_protect`` spans all dims.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch
from torch import Tensor

from localrsi.sleep.surprise_gate import GateDecision, SurpriseEvent, SurpriseGate
from localrsi.solis.core import SolisCore


@dataclass
class WoodburyImprintStats:
    """Diagnostics for a single Sleep consolidation cycle."""

    cycle_idx: int
    episodes_consolidated: int
    edit_reduction: float
    bg_drift_ratio: float
    bg_retention: float
    old_ranks: list[int]
    new_ranks: list[int]
    solve_ms: float
    used_nullspace_dim: int


def _to_unit_complex_cols(keys: Tensor) -> Tensor:
    """Ensure ``[d_k, m]`` unit-normalized ``complex128`` key columns."""
    z = keys.to(dtype=torch.complex128)
    norms = torch.linalg.vector_norm(z, ord=2, dim=0, keepdim=True)
    return z / torch.clamp(norms, min=1e-12)


def fit_complex_alphaedit_woodbury(
    field_mat: Tensor,
    k_edit: Tensor,
    v_target: Tensor,
    k_protect: Tensor | None = None,
    mu: float = 1e-4,
    lam: float = 50.0,
    nullspace_rtol: float = 1e-6,
    max_rel_fro: float | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Solve exact complex AlphaEdit + Woodbury push-through update ``dF``.

    Parameters
    ----------
    field_mat:
        Current holographic operator ``[d_v, d_k]`` (complex).
    k_edit:
        Edit key columns ``[d_k, m]`` (complex).
    v_target:
        Target value columns ``[d_v, m]`` (complex).
    k_protect:
        Optional protected anchor key columns ``[d_k, n_p]`` (complex).
    mu:
        Ridge damping parameter (> 0).
    lam:
        Soft background penalty weight used only when nullspace is exhausted.
    nullspace_rtol:
        Relative singular-value threshold defining the subspace spanned by ``k_protect``.
    max_rel_fro:
        Optional relative Frobenius norm cap on ``||dF||_F / ||field_mat||_F``.
    """
    if mu <= 0.0:
        raise ValueError(f"mu must be > 0, got {mu}.")
    if field_mat.ndim != 2 or k_edit.ndim != 2 or v_target.ndim != 2:
        raise ValueError("field_mat, k_edit, and v_target must all be 2D matrices.")
    d_v, d_k = field_mat.shape
    if k_edit.shape[0] != d_k or v_target.shape[0] != d_v or k_edit.shape[1] != v_target.shape[1]:
        raise ValueError(
            f"Incompatible shapes: F={tuple(field_mat.shape)}, "
            f"K_edit={tuple(k_edit.shape)}, V_target={tuple(v_target.shape)}."
        )
    if k_edit.shape[1] == 0:
        return torch.zeros_like(field_mat), {
            "edit_reduction": 0.0,
            "bg_drift_ratio": 0.0,
            "bg_retention": 1.0,
            "used_nullspace_dim": float(d_k),
        }

    f64 = field_mat.to(dtype=torch.complex128)
    k_e = _to_unit_complex_cols(k_edit.to(device=f64.device))
    v_t = v_target.to(device=f64.device, dtype=torch.complex128)
    r_gap = v_t - f64 @ k_e
    m = k_e.shape[1]

    used_nullspace_dim = d_k
    k_p: Tensor | None = None

    if k_protect is not None and k_protect.shape[1] > 0:
        k_p = _to_unit_complex_cols(k_protect.to(device=f64.device))
        u_p, sv_p, _ = torch.linalg.svd(k_p, full_matrices=True)
        sv_max = float(sv_p[0].item()) if sv_p.numel() > 0 else 0.0
        rank_p = int((sv_p > (nullspace_rtol * max(sv_max, 1e-12))).sum().item())

        if rank_p < d_k:
            # Exact AlphaEdit projection into orthogonal complement N of K_protect.
            n_basis = u_p[:, rank_p:]  # [d_k, d_k - rank_p]
            used_nullspace_dim = int(n_basis.shape[1])
            k_proj = n_basis @ (n_basis.conj().T @ k_e)  # [d_k, m]
            sys_mat = (k_proj.conj().T @ k_proj) + mu * torch.eye(
                m, device=f64.device, dtype=torch.complex128
            )
            coeff = torch.linalg.solve(sys_mat, k_proj.conj().T)  # [m, d_k]
            df = r_gap @ coeff
        else:
            # Nullspace exhausted: fall back to exact Woodbury push-through with lam penalty.
            used_nullspace_dim = 0
            b_bg = k_p / (float(k_p.shape[1]) ** 0.5)
            a_mat = torch.cat([k_e, (float(lam) ** 0.5) * b_bg], dim=1)
            eye_a = torch.eye(a_mat.shape[1], device=f64.device, dtype=torch.complex128)
            sys_a = mu * eye_a + a_mat.conj().T @ a_mat
            rhs_a = a_mat.conj().T @ k_e
            x_sol = torch.linalg.solve(sys_a, rhs_a)
            right = k_e - a_mat @ x_sol
            df = (1.0 / mu) * (r_gap @ right.conj().T)
    else:
        sys_mat = (k_e.conj().T @ k_e) + mu * torch.eye(
            m, device=f64.device, dtype=torch.complex128
        )
        coeff = torch.linalg.solve(sys_mat, k_e.conj().T)
        df = r_gap @ coeff

    if max_rel_fro is not None:
        f_norm = float(torch.linalg.norm(f64).item())
        df_norm = float(torch.linalg.norm(df).item())
        if f_norm > 0.0 and df_norm > max_rel_fro * f_norm:
            df = df * (max_rel_fro * f_norm / df_norm)

    before_res = float(torch.linalg.norm(r_gap).item())
    after_res = float(torch.linalg.norm((f64 + df) @ k_e - v_t).item())
    edit_reduction = 1.0 - (after_res / (before_res + 1e-12)) if before_res > 0.0 else 1.0

    if k_p is not None:
        bg_base = f64 @ k_p
        bg_delta = df @ k_p
        bg_drift_ratio = float(torch.linalg.norm(bg_delta).item()) / (
            float(torch.linalg.norm(bg_base).item()) + 1e-12
        )
    else:
        bg_drift_ratio = 0.0

    bg_retention = max(0.0, 1.0 - bg_drift_ratio)
    return df.to(dtype=field_mat.dtype), {
        "edit_reduction": float(edit_reduction),
        "bg_drift_ratio": float(bg_drift_ratio),
        "bg_retention": float(bg_retention),
        "used_nullspace_dim": float(used_nullspace_dim),
    }


class SleepConsolidator:
    """Three-timescale Wake/Sleep consolidator wrapping ``SolisCore`` and ``SurpriseGate``."""

    def __init__(
        self,
        core: SolisCore,
        surprise_gate: SurpriseGate | None = None,
        fast_band: int = 0,
        slow_bands: tuple[int, ...] | None = None,
        mu: float = 1e-4,
        lam: float = 50.0,
        nullspace_rtol: float = 1e-6,
    ) -> None:
        self.core = core
        self.surprise_gate = surprise_gate if surprise_gate is not None else SurpriseGate()
        self.fast_band = int(fast_band)
        if slow_bands is None:
            n_b = core.holographic.num_bands
            self.slow_bands = tuple(i for i in range(n_b) if i != self.fast_band) or (0,)
        else:
            self.slow_bands = tuple(int(b) for b in slow_bands)
        self.mu = float(mu)
        self.lam = float(lam)
        self.nullspace_rtol = float(nullspace_rtol)

        self._protected_keys_c: Tensor | None = None  # [d_k, N_bg] complex64
        self._prior_episode_keys_c: Tensor | None = None  # [d_k, N_prior] complex64
        self._cycle_idx = 0
        self._snapshot: tuple[Tensor, Tensor | None, int] | None = None
        self.history: list[WoodburyImprintStats] = []

    def _to_unit_complex_vec(self, x: Tensor) -> Tensor:
        """Isometrically pack real ``(..., 2*D)`` (or complex ``(..., D)``) to unit ``complex64``."""
        dev = self.core.holographic.field.device
        t = x.to(device=dev)
        if torch.is_complex(t):
            z = t.to(dtype=torch.complex64)
        else:
            tf = t.to(dtype=torch.float32)
            z = torch.complex(tf[..., 0::2], tf[..., 1::2]).to(dtype=torch.complex64)
        norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
        return z / torch.clamp(norm, min=self.core.config.eps)

    def register_protected_keys(self, keys: Tensor) -> None:
        """Register held-out anchor keys (e.g. dark-memory/tool suites) to preserve."""
        z = self._to_unit_complex_vec(keys)
        cols = z.unsqueeze(1) if z.ndim == 1 else z.T.contiguous()
        if self._protected_keys_c is None:
            self._protected_keys_c = cols.detach().clone()
        else:
            self._protected_keys_c = torch.cat([self._protected_keys_c, cols.detach()], dim=1)

    def online_wake_step(self, event: SurpriseEvent) -> GateDecision:
        """Evaluate ``event`` through ``SurpriseGate`` and perform one-shot fast-band delta write."""
        decision = self.surprise_gate.evaluate(event, core=self.core)
        if not decision.admitted:
            return decision

        z_k = self._to_unit_complex_vec(event.key)
        z_v = self._to_unit_complex_vec(event.expected_value)
        if z_k.ndim != 1 or z_v.ndim != 1:
            raise ValueError("online_wake_step expects single key and value vectors.")
        self.core.holographic.write(z_k, z_v, dt=0.0, bands=[self.fast_band])
        self.core._invalidate_cpu_cache()
        return decision

    def consolidate_sleep(
        self,
        protect_prior_episodes: bool = True,
        max_rank: int | None = None,
        min_singular_value: float = 0.0,
        energy_threshold: float | None = None,
    ) -> WoodburyImprintStats:
        """Consolidate all admitted Wake episodes into slow band(s) via AlphaEdit+Woodbury."""
        t0_ns = time.perf_counter_ns()
        self._snapshot = (
            self.core.holographic.field.detach().clone(),
            None if self._prior_episode_keys_c is None else self._prior_episode_keys_c.detach().clone(),
            self._cycle_idx,
        )

        drained = self.surprise_gate.drain()
        old_ranks = self.core.holographic.effective_ranks()

        if not drained:
            return WoodburyImprintStats(
                cycle_idx=self._cycle_idx,
                episodes_consolidated=0,
                edit_reduction=1.0,
                bg_drift_ratio=0.0,
                bg_retention=1.0,
                old_ranks=old_ranks,
                new_ranks=old_ranks,
                solve_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
                used_nullspace_dim=self.core.complex_dim,
            )

        k_cols = torch.stack([self._to_unit_complex_vec(ev.key) for ev, _ in drained], dim=1)
        v_cols = torch.stack(
            [self._to_unit_complex_vec(ev.expected_value) for ev, _ in drained], dim=1
        )

        protect_parts: list[Tensor] = []
        if self._protected_keys_c is not None:
            protect_parts.append(self._protected_keys_c)
        if protect_prior_episodes and self._prior_episode_keys_c is not None:
            protect_parts.append(self._prior_episode_keys_c)
        k_protect = torch.cat(protect_parts, dim=1) if protect_parts else None

        edit_reds: list[float] = []
        drifts: list[float] = []
        ns_dims: list[int] = []

        with torch.no_grad():
            for band in self.slow_bands:
                delta, metrics = fit_complex_alphaedit_woodbury(
                    field_mat=self.core.holographic.field[band],
                    k_edit=k_cols,
                    v_target=v_cols,
                    k_protect=k_protect,
                    mu=self.mu,
                    lam=self.lam,
                    nullspace_rtol=self.nullspace_rtol,
                )
                self.core.holographic.field[band].add_(delta)
                edit_reds.append(metrics["edit_reduction"])
                drifts.append(metrics["bg_drift_ratio"])
                ns_dims.append(int(metrics["used_nullspace_dim"]))

        if max_rank is not None or min_singular_value > 0.0 or energy_threshold is not None:
            self.core.holographic.prune(
                max_rank=max_rank,
                min_singular_value=min_singular_value,
                energy_threshold=energy_threshold,
            )

        if self._prior_episode_keys_c is None:
            self._prior_episode_keys_c = k_cols.detach().clone()
        else:
            self._prior_episode_keys_c = torch.cat(
                [self._prior_episode_keys_c, k_cols.detach()], dim=1
            )

        self.core._invalidate_cpu_cache()
        self._cycle_idx += 1
        new_ranks = self.core.holographic.effective_ranks()
        max_drift = max(drifts) if drifts else 0.0

        stats = WoodburyImprintStats(
            cycle_idx=self._cycle_idx,
            episodes_consolidated=len(drained),
            edit_reduction=float(sum(edit_reds) / len(edit_reds)),
            bg_drift_ratio=float(max_drift),
            bg_retention=float(max(0.0, 1.0 - max_drift)),
            old_ranks=old_ranks,
            new_ranks=new_ranks,
            solve_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
            used_nullspace_dim=min(ns_dims) if ns_dims else self.core.complex_dim,
        )
        self.history.append(stats)
        return stats

    def rollback(self) -> bool:
        """Atomically restore ``SolisCore.holographic.field`` to its pre-sleep snapshot."""
        if self._snapshot is None:
            return False
        field_snap, prior_snap, cycle_snap = self._snapshot
        with torch.no_grad():
            self.core.holographic.field.copy_(field_snap)
        self._prior_episode_keys_c = None if prior_snap is None else prior_snap.clone()
        self._cycle_idx = cycle_snap
        self.core._invalidate_cpu_cache()
        self._snapshot = None
        return True


__all__ = [
    "SleepConsolidator",
    "WoodburyImprintStats",
    "fit_complex_alphaedit_woodbury",
]
