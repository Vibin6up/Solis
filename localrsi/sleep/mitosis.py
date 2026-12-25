"""Zero-shock Nullspace Mitosis channel growth for ``SolisCore``.

Implements formally-verified (``lean/SolisInvariants/NullspaceMitosis.lean``)
additive channel growth strictly inside the orthogonal complement of protected
keys (and all prior channels):

    F_aug(k) = F(k) + sum_i g_i * (U_i @ (N_i^H @ k))

Key invariants:
- Newly spawned channels start with ``aux_field = 0`` and ``g_coupling = 0.0``,
  giving bit-for-bit identical readout (``0.0`` diff) at step 0.
- ``N_i`` is computed in ``complex128`` via SVD of protected anchor keys (and
  existing channels' bases) so ``N_i^H @ k_protect == 0`` to floating-point
  precision even after arbitrary coupling activation ``g_i > 0``.
- ``snapshot()`` / ``restore()`` provide atomic rollback for the Commit Gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from localrsi.solis.core import RefinementResult, SolisCore


def _isometric_pack_unit(x: Tensor, device: torch.device, eps: float = 1e-8) -> Tensor:
    """Isometrically pack real ``(..., 2*D)`` (or complex ``(..., D)``) to unit ``complex64``."""
    t = x.to(device=device)
    if torch.is_complex(t):
        z = t.to(dtype=torch.complex64)
    else:
        tf = t.to(dtype=torch.float32)
        if tf.shape[-1] % 2 != 0:
            raise ValueError(f"Real vector last dim must be even, got {tf.shape[-1]}.")
        z = torch.complex(tf[..., 0::2], tf[..., 1::2]).to(dtype=torch.complex64)
    norms = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
    return z / torch.clamp(norms, min=eps)


@dataclass
class MitosisChannel:
    """A single rank-``r`` nullspace-orthogonal auxiliary memory channel."""

    channel_id: str
    nullspace_basis: Tensor  # [d_k, r] complex64, orthonormal columns
    aux_field: Tensor  # [d_v, r] complex64
    g_coupling: float = 0.0
    domain: str = "ood"
    created_cycle: int = 0
    active: bool = True

    @property
    def rank(self) -> int:
        return int(self.nullspace_basis.shape[1])

    def memory_bytes(self) -> int:
        return (
            self.nullspace_basis.numel() * self.nullspace_basis.element_size()
            + self.aux_field.numel() * self.aux_field.element_size()
        )

    def clone(self) -> MitosisChannel:
        return MitosisChannel(
            channel_id=self.channel_id,
            nullspace_basis=self.nullspace_basis.detach().clone(),
            aux_field=self.aux_field.detach().clone(),
            g_coupling=float(self.g_coupling),
            domain=self.domain,
            created_cycle=int(self.created_cycle),
            active=bool(self.active),
        )


class MitosisManager:
    """Manages zero-shock nullspace mitosis channels attached to a ``SolisCore``."""

    def __init__(
        self,
        core: SolisCore,
        surprise_threshold: float = 0.35,
        lyapunov_threshold: float = 1e-3,
        nullspace_rtol: float = 1e-6,
        default_rank: int = 8,
        mu: float = 1e-6,
    ) -> None:
        self.core = core
        self.surprise_threshold = float(surprise_threshold)
        self.lyapunov_threshold = float(lyapunov_threshold)
        self.nullspace_rtol = float(nullspace_rtol)
        self.default_rank = int(default_rank)
        self.mu = float(mu)
        self._protected_keys_c: Tensor | None = None  # [d_k, N_p] complex64
        self.channels: dict[str, MitosisChannel] = {}

    @property
    def device(self) -> torch.device:
        return self.core.holographic.field.device

    @property
    def protected_keys_complex(self) -> Tensor | None:
        return self._protected_keys_c

    def register_protected_keys(self, keys: Tensor) -> int:
        """Register protected anchor keys (interleaved isometric complex packing)."""
        z = _isometric_pack_unit(keys, device=self.device, eps=self.core.config.eps)
        cols = z.unsqueeze(1) if z.ndim == 1 else z.T.contiguous()
        if cols.shape[0] != self.core.complex_dim:
            raise ValueError(
                f"Expected key complex_dim={self.core.complex_dim}, got {cols.shape[0]}."
            )
        if self._protected_keys_c is None:
            self._protected_keys_c = cols.detach().clone()
        else:
            self._protected_keys_c = torch.cat([self._protected_keys_c, cols.detach()], dim=1)
        return int(self._protected_keys_c.shape[1])

    def should_spawn(
        self,
        surprise_score: float,
        mean_lyapunov: float,
        existing_fit_error: float = 0.0,
        surprise_threshold: float | None = None,
        lyapunov_threshold: float | None = None,
    ) -> bool:
        """Decide whether residual shock warrants spawning a new mitosis channel."""
        s_thr = self.surprise_threshold if surprise_threshold is None else float(surprise_threshold)
        l_thr = self.lyapunov_threshold if lyapunov_threshold is None else float(lyapunov_threshold)
        return bool(
            surprise_score >= s_thr
            and (mean_lyapunov >= l_thr or existing_fit_error >= s_thr)
        )

    def _compute_available_nullspace(self, exclude_channel_id: str | None = None) -> Tensor:
        """Return orthonormal basis ``[d_k, null_dim]`` in ``complex128``."""
        d_k = self.core.complex_dim
        basis_parts: list[Tensor] = []
        if self._protected_keys_c is not None and self._protected_keys_c.shape[1] > 0:
            basis_parts.append(self._protected_keys_c.to(dtype=torch.complex128))
        for cid, ch in self.channels.items():
            if cid == exclude_channel_id or not ch.active:
                continue
            basis_parts.append(ch.nullspace_basis.to(dtype=torch.complex128))

        if not basis_parts:
            return torch.eye(d_k, device=self.device, dtype=torch.complex128)

        mat = torch.cat(basis_parts, dim=1)
        u_mat, sv, _ = torch.linalg.svd(mat, full_matrices=True)
        sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
        rank_used = int((sv > (self.nullspace_rtol * max(sv_max, 1e-12))).sum().item())
        return u_mat[:, rank_used:]

    def spawn_channel(
        self,
        channel_id: str,
        rank: int | None = None,
        domain: str = "ood",
        cycle_idx: int = 0,
        candidate_keys: Tensor | None = None,
    ) -> MitosisChannel:
        """Spawn a zero-coupled (``g_coupling = 0.0``) nullspace-orthogonal channel."""
        if channel_id in self.channels:
            raise ValueError(f"Channel {channel_id!r} already exists.")
        target_rank = self.default_rank if rank is None else int(rank)
        if target_rank < 1:
            raise ValueError(f"Channel rank must be >= 1, got {target_rank}.")

        n_avail = self._compute_available_nullspace()
        null_dim = int(n_avail.shape[1])
        if null_dim < target_rank:
            raise ValueError(
                f"Insufficient nullspace remaining for channel {channel_id!r}: "
                f"requested rank {target_rank}, available nullspace dim {null_dim}."
            )

        if candidate_keys is not None:
            k_z = _isometric_pack_unit(
                candidate_keys, device=self.device, eps=self.core.config.eps
            )
            k_cols = (k_z.unsqueeze(1) if k_z.ndim == 1 else k_z.T.contiguous()).to(
                dtype=torch.complex128
            )
            # Align channel basis with candidate subspace projected inside n_avail.
            coords = n_avail.conj().T @ k_cols  # [null_dim, m]
            u_c, _, _ = torch.linalg.svd(coords, full_matrices=True)
            basis_128 = n_avail @ u_c[:, :target_rank]
        else:
            basis_128 = n_avail[:, :target_rank]

        # Re-orthonormalize via reduced QR in complex128 for strict unitarity.
        q_mat, _ = torch.linalg.qr(basis_128, mode="reduced")
        d_v = self.core.holographic.val_dim
        channel = MitosisChannel(
            channel_id=channel_id,
            nullspace_basis=q_mat.to(dtype=torch.complex64).detach().contiguous(),
            aux_field=torch.zeros((d_v, target_rank), device=self.device, dtype=torch.complex64),
            g_coupling=0.0,
            domain=domain,
            created_cycle=int(cycle_idx),
            active=True,
        )
        self.channels[channel_id] = channel
        return channel

    def _parent_read_complex(self, z_k: Tensor, band: int = 0) -> Tensor:
        """Read ``F[band] @ z_k`` for single ``[d_k]`` or batched ``[B, d_k]`` keys."""
        f_band = self.core.holographic.field[band]
        if z_k.ndim == 1:
            return f_band @ z_k
        return z_k @ f_band.T

    def augmented_read(
        self,
        keys: Tensor,
        band: int = 0,
        exclude_channel_id: str | None = None,
    ) -> Tensor:
        """Compute ``F[band](k) + sum_i g_i * U_i (N_i^H k)`` (bit-exact when ``g_i == 0``)."""
        z_k = _isometric_pack_unit(keys, device=self.device, eps=self.core.config.eps)
        out = self._parent_read_complex(z_k, band=band)
        for cid, ch in self.channels.items():
            if not ch.active or ch.g_coupling == 0.0 or cid == exclude_channel_id:
                continue
            if z_k.ndim == 1:
                proj = ch.nullspace_basis.conj().T @ z_k
                out = out + ch.g_coupling * (ch.aux_field @ proj)
            else:
                proj = z_k @ ch.nullspace_basis.conj()  # [B, r]
                out = out + ch.g_coupling * (proj @ ch.aux_field.T)
        return out

    def augmented_refine_key(self, key: Tensor, **kwargs: Any) -> RefinementResult:
        """Delegate directly to ``SolisCore.refine_key`` when all couplings are zero."""
        has_active_coupling = any(ch.active and ch.g_coupling != 0.0 for ch in self.channels.values())
        res = self.core.refine_key(key, **kwargs)
        if not has_active_coupling:
            return res
        # When channels are coupled, blend refined readout delta from nullspace channels.
        z_in = _isometric_pack_unit(key, device=self.device, eps=self.core.config.eps)
        if z_in.ndim != 1:
            return res
        aux_delta = torch.zeros(self.core.holographic.val_dim, device=self.device, dtype=torch.complex64)
        for ch in self.channels.values():
            if ch.active and ch.g_coupling != 0.0:
                proj = ch.nullspace_basis.conj().T @ z_in
                aux_delta = aux_delta + ch.g_coupling * (ch.aux_field @ proj)
        if float(torch.linalg.vector_norm(aux_delta).item()) == 0.0:
            return res
        real_delta = torch.stack((aux_delta.real, aux_delta.imag), dim=-1).reshape(-1).to(torch.float32)
        shifted = res.refined_key.to(device=self.device) + real_delta
        target_norm = float(torch.linalg.vector_norm(res.refined_key).item())
        s_norm = float(torch.linalg.vector_norm(shifted).item())
        if s_norm > 0.0 and target_norm > 0.0:
            shifted = shifted * (target_norm / s_norm)
        return RefinementResult(
            refined_key=shifted.to(dtype=res.refined_key.dtype, device=res.refined_key.device),
            lyapunov_trace=res.lyapunov_trace,
            num_steps=res.num_steps,
            latency_ms=res.latency_ms,
        )

    def activate_and_fit_channel(
        self,
        channel_id: str,
        k_new: Tensor,
        v_target: Tensor,
        g_coupling: float = 1.0,
        mu: float | None = None,
        band: int = 0,
    ) -> dict[str, float]:
        """Fit ``aux_field`` inside ``channel.nullspace_basis`` via ``complex128`` ridge LS."""
        ch = self.channels[channel_id]
        if g_coupling == 0.0:
            raise ValueError("g_coupling must be nonzero to activate and fit a channel.")
        reg = self.mu if mu is None else float(mu)

        k_z = _isometric_pack_unit(k_new, device=self.device, eps=self.core.config.eps)
        v_z = _isometric_pack_unit(v_target, device=self.device, eps=self.core.config.eps)
        k_cols = (k_z.unsqueeze(1) if k_z.ndim == 1 else k_z.T.contiguous()).to(
            dtype=torch.complex128
        )
        v_cols = (v_z.unsqueeze(1) if v_z.ndim == 1 else v_z.T.contiguous()).to(
            dtype=torch.complex128
        )
        if k_cols.shape[1] != v_cols.shape[1]:
            raise ValueError(
                f"Mismatched key/value count: {k_cols.shape[1]} vs {v_cols.shape[1]}."
            )

        base_keys_b = k_cols.T.to(dtype=torch.complex64)
        base_out = self._parent_read_complex(base_keys_b, band=band).T.to(dtype=torch.complex128)
        for cid, other in self.channels.items():
            if not other.active or other.g_coupling == 0.0 or cid == channel_id:
                continue
            n_o = other.nullspace_basis.to(dtype=torch.complex128)
            u_o = other.aux_field.to(dtype=torch.complex128)
            base_out = base_out + other.g_coupling * (u_o @ (n_o.conj().T @ k_cols))

        n_128 = ch.nullspace_basis.to(dtype=torch.complex128)
        c_mat = n_128.conj().T @ k_cols  # [r, m]
        r_gap = v_cols - base_out  # [d_v, m]

        r_dim = c_mat.shape[0]
        gram = (c_mat @ c_mat.conj().T) + reg * torch.eye(
            r_dim, device=self.device, dtype=torch.complex128
        )
        # Solve (C C^H + mu I) X = C R^H -> U = (1/g) * X^H.
        rhs = c_mat @ r_gap.conj().T  # [r, d_v]
        x_sol = torch.linalg.solve(gram, rhs)
        u_128 = (1.0 / float(g_coupling)) * x_sol.conj().T  # [d_v, r]

        with torch.no_grad():
            ch.aux_field.copy_(u_128.to(dtype=torch.complex64))
            ch.g_coupling = float(g_coupling)
            ch.active = True

        pred = base_out + ch.g_coupling * (u_128 @ c_mat)
        res_norm = float(torch.linalg.norm(pred - v_cols).item())
        tgt_norm = float(torch.linalg.norm(v_cols).item()) + 1e-12
        cos_num = (pred.conj() * v_cols).sum(dim=0).real
        cos_den = (
            torch.linalg.vector_norm(pred, dim=0) * torch.linalg.vector_norm(v_cols, dim=0) + 1e-12
        )
        cos_mean = float((cos_num / cos_den).mean().item())

        prot_drift = 0.0
        if self._protected_keys_c is not None and self._protected_keys_c.shape[1] > 0:
            kp = self._protected_keys_c.to(dtype=torch.complex128)
            delta_p = ch.g_coupling * (u_128 @ (n_128.conj().T @ kp))
            prot_drift = float(torch.linalg.vector_norm(delta_p, dim=0).max().item())

        sv = torch.linalg.svdvals(u_128)
        sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
        eff_rank = int((sv > 1e-6 * max(sv_max, 1e-12)).sum().item())

        return {
            "fit_residual": res_norm,
            "relative_fit_error": res_norm / tgt_norm,
            "channel_cos_mean": cos_mean,
            "protected_max_drift": prot_drift,
            "effective_rank": float(eff_rank),
        }

    def cull_dead_channels(
        self,
        min_coupling: float = 1e-6,
        min_norm: float = 1e-6,
    ) -> list[str]:
        """Remove inactive or near-zero-norm/coupling channels."""
        culled: list[str] = []
        for cid, ch in list(self.channels.items()):
            u_norm = float(torch.linalg.norm(ch.aux_field).item())
            if (not ch.active) or abs(ch.g_coupling) < min_coupling or u_norm < min_norm:
                del self.channels[cid]
                culled.append(cid)
        return sorted(culled)

    def memory_bytes(self) -> int:
        total = 0
        for p in self.core.parameters():
            total += p.numel() * p.element_size()
        for b in self.core.buffers():
            total += b.numel() * b.element_size()
        for ch in self.channels.values():
            total += ch.memory_bytes()
        return int(total)

    def snapshot(self) -> dict[str, Any]:
        """Capture an atomic deep-copy snapshot of parent core + protected keys + channels."""
        return {
            "field": self.core.holographic.field.detach().clone(),
            "protected_keys": (
                None
                if self._protected_keys_c is None
                else self._protected_keys_c.detach().clone()
            ),
            "channels": {cid: ch.clone() for cid, ch in self.channels.items()},
        }

    def restore(self, snap: dict[str, Any]) -> None:
        """Atomically restore parent core + protected keys + channels from ``snapshot()``."""
        with torch.no_grad():
            self.core.holographic.field.copy_(snap["field"])
        prot = snap["protected_keys"]
        self._protected_keys_c = None if prot is None else prot.detach().clone()
        self.channels = {cid: ch.clone() for cid, ch in snap["channels"].items()}
        self.core._invalidate_cpu_cache()


__all__ = ["MitosisChannel", "MitosisManager"]
