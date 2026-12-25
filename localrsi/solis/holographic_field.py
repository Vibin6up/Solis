"""Multi-scale associative delta-rule complex holographic field.

Implements the error-correcting complex operator memory in ``torch.complex64``:

    F_{t+1}^{(s)} = exp(-gamma_s * dt) * F_t^{(s)}
                    + eta_s * (|v_t> - F_t^{(s)} |k_t>) <k_t|

Zero write occurs when a binding is already predicted within ``write_threshold``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
import torch.nn as nn
from torch import Tensor


def real_to_complex(x: Tensor) -> Tensor:
    """Pack a real tensor ``(..., 2*D)`` into ``torch.complex64`` of shape ``(..., D)``."""
    if torch.is_complex(x):
        return x.to(torch.complex64)
    if x.dtype != torch.float32:
        raise TypeError(f"real_to_complex expects float32 real input, got {x.dtype}.")
    if x.shape[-1] == 0 or x.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be a positive even number, got {x.shape[-1]}.")
    half = x.shape[-1] // 2
    return torch.complex(x[..., :half], x[..., half:]).to(torch.complex64)


def complex_to_real(z: Tensor) -> Tensor:
    """Unpack a complex tensor ``(..., D)`` into ``fp32`` real tensor ``(..., 2*D)``."""
    if not torch.is_complex(z):
        raise TypeError(f"complex_to_real expects a complex tensor, got {z.dtype}.")
    return torch.cat((z.real.to(torch.float32), z.imag.to(torch.float32)), dim=-1)


@dataclass
class WriteResult:
    """Per-band diagnostics for one delta-rule holographic write."""

    residual_norms: Tensor
    delta_norms: Tensor
    skipped_bands: list[bool]
    effective_writes: int


@dataclass
class PruneStats:
    """Per-band rank and energy retention statistics from SVD pruning."""

    band_old_ranks: list[int]
    band_new_ranks: list[int]
    retained_energy_ratios: list[float]


class HolographicField(nn.Module):
    """Multi-scale error-correcting delta-rule complex associative memory.

    Parameters
    ----------
    key_dim:
        Complex key dimension ``D_k``.
    val_dim:
        Complex value dimension ``D_v``.
    decay_rates:
        Exponential decay rate ``gamma_s >= 0`` for each scale band ``s``.
    learning_rates:
        Delta-rule step size ``eta_s`` (scalar or per-band sequence).
    band_weights:
        Readout aggregation weights across bands when ``band=None``.
    write_threshold:
        Skip modifying a band when ``||v - F_s k_hat|| <= write_threshold`` and ``dt == 0``.
    eps:
        Numerical floor for key normalization.
    """

    def __init__(
        self,
        key_dim: int = 256,
        val_dim: int = 256,
        decay_rates: Sequence[float] = (0.1, 0.01, 0.001, 0.0),
        learning_rates: Sequence[float] | float = 1.0,
        band_weights: Sequence[float] | None = None,
        write_threshold: float = 1e-6,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if key_dim < 1 or val_dim < 1:
            raise ValueError(f"key_dim and val_dim must be >= 1, got {key_dim}, {val_dim}.")
        if len(decay_rates) < 1:
            raise ValueError("decay_rates must contain at least one band.")
        if any(g < 0.0 for g in decay_rates):
            raise ValueError(f"All decay_rates must be >= 0, got {decay_rates}.")
        if write_threshold < 0.0:
            raise ValueError(f"write_threshold must be >= 0, got {write_threshold}.")

        self.key_dim = int(key_dim)
        self.val_dim = int(val_dim)
        self.num_bands = len(decay_rates)
        self.decay_rates = tuple(float(g) for g in decay_rates)
        self.write_threshold = float(write_threshold)
        self.eps = float(eps)

        if isinstance(learning_rates, (int, float)):
            lr_tuple = tuple(float(learning_rates) for _ in range(self.num_bands))
        else:
            lr_tuple = tuple(float(lr) for lr in learning_rates)
            if len(lr_tuple) != self.num_bands:
                raise ValueError(
                    f"Expected {self.num_bands} learning_rates, got {len(lr_tuple)}."
                )
        self.learning_rates = lr_tuple

        if band_weights is None:
            weights = [1.0 / self.num_bands] * self.num_bands
        else:
            if len(band_weights) != self.num_bands:
                raise ValueError(
                    f"Expected {self.num_bands} band_weights, got {len(band_weights)}."
                )
            weights = [float(w) for w in band_weights]

        self.register_buffer(
            "band_weights",
            torch.tensor(weights, dtype=torch.float32),
        )
        self.register_buffer(
            "field",
            torch.zeros((self.num_bands, self.val_dim, self.key_dim), dtype=torch.complex64),
        )

    def _to_complex64(self, x: Tensor, expected_dim: int, name: str) -> Tensor:
        if torch.is_complex(x):
            z = x.to(device=self.field.device, dtype=torch.complex64)
        elif x.dtype == torch.float32 and x.shape[-1] == 2 * expected_dim:
            z = real_to_complex(x.to(device=self.field.device))
        else:
            raise TypeError(
                f"{name} must be complex64 of dim {expected_dim} or packed float32 of dim "
                f"{2 * expected_dim}, got dtype={x.dtype}, shape={tuple(x.shape)}."
            )
        if z.shape[-1] != expected_dim:
            raise ValueError(f"Expected {name} dim {expected_dim}, got {z.shape[-1]}.")
        return z

    def _normalize_key(self, key: Tensor) -> Tensor:
        k = self._to_complex64(key, self.key_dim, "key")
        norm = torch.linalg.vector_norm(k, ord=2, dim=-1, keepdim=True)
        return k / torch.clamp(norm, min=self.eps)

    def _select_bands(self, bands: Sequence[int] | None) -> list[int]:
        if bands is None:
            return list(range(self.num_bands))
        out = [int(b) for b in bands]
        for b in out:
            if not (0 <= b < self.num_bands):
                raise IndexError(f"Band index {b} out of range [0, {self.num_bands}).")
        return out

    def decay(self, dt: float) -> None:
        """Apply exponential decay ``exp(-gamma_s * dt)`` to every band."""
        if dt < 0.0:
            raise ValueError(f"dt must be >= 0, got {dt}.")
        if dt == 0.0:
            return
        with torch.no_grad():
            for s, gamma in enumerate(self.decay_rates):
                if gamma > 0.0:
                    self.field[s].mul_(math.exp(-gamma * dt))

    def read(self, key: Tensor, band: int | None = None) -> Tensor:
        """Recall complex value(s) associated with ``key`` (``(D_k,)`` or ``(B, D_k)``)."""
        k_hat = self._normalize_key(key)
        single = k_hat.ndim == 1
        if single:
            k_hat = k_hat.unsqueeze(0)
        if k_hat.ndim != 2:
            raise ValueError(f"Expected key shape (D_k,) or (B, D_k), got {tuple(key.shape)}.")

        if band is not None:
            if not (0 <= band < self.num_bands):
                raise IndexError(f"Band index {band} out of range [0, {self.num_bands}).")
            # (V, K) @ (K, B) -> (B, V)
            out = torch.matmul(k_hat, self.field[band].T)
        else:
            w = self.band_weights.to(device=self.field.device, dtype=torch.float32)
            # Combine weighted field matrices first: exact by linearity.
            combined = (self.field * w.view(self.num_bands, 1, 1)).sum(dim=0)
            out = torch.matmul(k_hat, combined.T)

        return out.squeeze(0) if single else out

    def write(
        self,
        key: Tensor,
        value: Tensor,
        dt: float = 0.0,
        bands: Sequence[int] | None = None,
    ) -> WriteResult:
        """Perform an exact one-shot error-correcting delta-rule write."""
        if dt < 0.0:
            raise ValueError(f"dt must be >= 0, got {dt}.")
        k_hat = self._normalize_key(key)
        v = self._to_complex64(value, self.val_dim, "value")
        if k_hat.ndim != 1 or v.ndim != 1:
            raise ValueError(
                f"write() expects single (D_k,) and (D_v,) vectors; use write_batch() for batches."
            )

        selected = self._select_bands(bands)
        residual_norms = torch.zeros(self.num_bands, device=self.field.device, dtype=torch.float32)
        delta_norms = torch.zeros(self.num_bands, device=self.field.device, dtype=torch.float32)
        skipped: list[bool] = [True] * self.num_bands
        effective_writes = 0

        v_norm = float(torch.linalg.vector_norm(v, ord=2).item())
        effective_threshold = self.write_threshold * max(1.0, v_norm)

        k_conj = k_hat.conj()
        with torch.no_grad():
            for s in selected:
                v_pred = torch.mv(self.field[s], k_hat)
                residual = v - v_pred
                r_norm = torch.linalg.vector_norm(residual, ord=2)
                residual_norms[s] = r_norm

                gamma = self.decay_rates[s]
                decay_factor = math.exp(-gamma * dt) if (dt > 0.0 and gamma > 0.0) else 1.0

                if float(r_norm.item()) <= effective_threshold and dt == 0.0:
                    skipped[s] = True
                    continue

                if decay_factor != 1.0:
                    self.field[s].mul_(decay_factor)

                eta = self.learning_rates[s]
                delta = eta * torch.outer(residual, k_conj)
                d_norm = torch.linalg.vector_norm(delta)
                delta_norms[s] = d_norm
                self.field[s].add_(delta)
                skipped[s] = False
                effective_writes += 1

        return WriteResult(
            residual_norms=residual_norms,
            delta_norms=delta_norms,
            skipped_bands=skipped,
            effective_writes=effective_writes,
        )

    def write_batch(
        self,
        keys: Tensor,
        values: Tensor,
        dt: float = 0.0,
        bands: Sequence[int] | None = None,
    ) -> list[WriteResult]:
        """Sequentially apply exact delta-rule writes for batched ``(B, D)`` pairs."""
        if keys.ndim != 2 or values.ndim != 2:
            raise ValueError("write_batch() expects 2D (B, D) tensors.")
        if keys.shape[0] != values.shape[0]:
            raise ValueError(
                f"Batch size mismatch: keys={keys.shape[0]}, values={values.shape[0]}."
            )
        results: list[WriteResult] = []
        for i in range(keys.shape[0]):
            results.append(self.write(keys[i], values[i], dt=dt, bands=bands))
        return results

    def forget(self, key: Tensor, bands: Sequence[int] | None = None) -> None:
        """Project out the memory component along ``key``: ``F -= (F k_hat) k_hat^H``."""
        k_hat = self._normalize_key(key)
        if k_hat.ndim != 1:
            raise ValueError("forget() expects a single (D_k,) key vector.")
        k_conj = k_hat.conj()
        with torch.no_grad():
            for s in self._select_bands(bands):
                proj = torch.mv(self.field[s], k_hat)
                self.field[s].sub_(torch.outer(proj, k_conj))

    def prune(
        self,
        max_rank: int | None = None,
        min_singular_value: float = 0.0,
        energy_threshold: float | None = None,
    ) -> PruneStats:
        """SVD rank and energy pruning per scale band."""
        if max_rank is not None and max_rank < 0:
            raise ValueError(f"max_rank must be >= 0, got {max_rank}.")
        if min_singular_value < 0.0:
            raise ValueError(f"min_singular_value must be >= 0, got {min_singular_value}.")
        if energy_threshold is not None and not (0.0 <= energy_threshold <= 1.0):
            raise ValueError(f"energy_threshold must be in [0, 1], got {energy_threshold}.")

        old_ranks: list[int] = []
        new_ranks: list[int] = []
        retained_ratios: list[float] = []

        with torch.no_grad():
            for s in range(self.num_bands):
                mat = self.field[s]
                u, sv, vh = torch.linalg.svd(mat, full_matrices=False)
                total_energy = float((sv * sv).sum().item())
                sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
                rank_tol = 1e-6 * max(1.0, sv_max)
                old_rank = int((sv > rank_tol).sum().item())
                old_ranks.append(old_rank)

                if total_energy == 0.0:
                    new_ranks.append(0)
                    retained_ratios.append(1.0)
                    continue

                keep = int((sv > min_singular_value).sum().item())
                if energy_threshold is not None:
                    cum_energy = torch.cumsum(sv * sv, dim=0) / total_energy
                    above = torch.nonzero(cum_energy >= energy_threshold, as_tuple=False)
                    r_energy = int(above[0].item()) + 1 if above.numel() > 0 else sv.numel()
                    keep = min(keep, r_energy)
                if max_rank is not None:
                    keep = min(keep, max_rank)

                if keep == 0:
                    self.field[s].zero_()
                    new_ranks.append(0)
                    retained_ratios.append(0.0)
                else:
                    sv_k = sv[:keep].to(u.dtype)
                    reconstructed = (u[:, :keep] * sv_k.unsqueeze(0)) @ vh[:keep, :]
                    self.field[s].copy_(reconstructed)
                    kept_energy = float((sv[:keep] * sv[:keep]).sum().item())
                    new_ranks.append(keep)
                    retained_ratios.append(kept_energy / total_energy)

        return PruneStats(
            band_old_ranks=old_ranks,
            band_new_ranks=new_ranks,
            retained_energy_ratios=retained_ratios,
        )

    def effective_ranks(self, tol: float | None = None) -> list[int]:
        """Return numerical rank per band (relative ``1e-6 * max(1, sigma_max)`` if ``tol`` is None)."""
        ranks: list[int] = []
        with torch.no_grad():
            for s in range(self.num_bands):
                sv = torch.linalg.svdvals(self.field[s])
                if sv.numel() == 0:
                    ranks.append(0)
                    continue
                thresh = (1e-6 * max(1.0, float(sv[0].item()))) if tol is None else float(tol)
                ranks.append(int((sv > thresh).sum().item()))
        return ranks

    def reset(self) -> None:
        """Zero all holographic field bands."""
        with torch.no_grad():
            self.field.zero_()

    def memory_bytes(self) -> int:
        total = 0
        for p in self.parameters():
            total += p.numel() * p.element_size()
        for b in self.buffers():
            total += b.numel() * b.element_size()
        return total
