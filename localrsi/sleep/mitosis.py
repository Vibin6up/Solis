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

import time

import torch
from torch import Tensor

from localrsi.sleep.surprise_gate import GateDecision, SurpriseEvent, SurpriseGate
from localrsi.sleep.woodbury_imprint import fit_complex_alphaedit_woodbury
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


@dataclass
class RoutedMitosisChannel:
    """A routed holographic channel initialized from ``anchor_field_base``.

    All channels preserve protected anchors via exact AlphaEdit nullspace projection,
    while scaling episodic capacity linearly across ``ℂ^D`` channel boundaries.
    """

    channel_id: str
    field: Tensor  # [d_v, d_k] complex64
    episode_keys: Tensor | None = None  # [d_k, n_ep] complex64 unit columns
    g_coupling: float = 0.0
    created_cycle: int = 0
    active: bool = True
    is_base_alias: bool = False

    @property
    def episode_count(self) -> int:
        return 0 if self.episode_keys is None else int(self.episode_keys.shape[1])

    def memory_bytes(self) -> int:
        total = 0 if self.is_base_alias else self.field.numel() * self.field.element_size()
        if self.episode_keys is not None:
            total += self.episode_keys.numel() * self.episode_keys.element_size()
        return int(total)


class AutoMitosisConsolidator:
    """Automatic Nullspace Mitosis consolidator triggered at ~50% nullspace utilization.

    Channel 0 aliases ``core.holographic.field[slow_band]``. Whenever the active
    channel reaches ``utilization_threshold`` of the free anchor nullspace (or
    cannot accommodate the incoming batch with margin), a daughter channel is
    spawned initialized to the frozen anchor operator with ``g_coupling = 0.0``.
    Exact ``0.0`` Step-0 equivalence is verified before activating the daughter
    channel and consolidating the incoming batch strictly inside the AlphaEdit
    nullspace of ``K_anchor`` plus that channel's own episodes.
    """

    def __init__(
        self,
        core: SolisCore,
        surprise_gate: SurpriseGate | None = None,
        fast_band: int = 0,
        slow_band: int = 2,
        utilization_threshold: float = 0.50,
        batch_margin: int = 8,
        mu: float = 1e-4,
        lam: float = 50.0,
        nullspace_rtol: float = 1e-6,
        pack_mode: str = "isometric",
    ) -> None:
        if not (0.0 < utilization_threshold <= 1.0):
            raise ValueError(
                f"utilization_threshold must be in (0, 1], got {utilization_threshold}."
            )
        if pack_mode not in ("isometric", "spinor"):
            raise ValueError(f"pack_mode must be 'isometric' or 'spinor', got {pack_mode!r}.")
        self.core = core
        self.surprise_gate = surprise_gate if surprise_gate is not None else SurpriseGate()
        self.fast_band = int(fast_band)
        self.slow_band = int(slow_band)
        self.utilization_threshold = float(utilization_threshold)
        self.batch_margin = int(batch_margin)
        self.mu = float(mu)
        self.lam = float(lam)
        self.nullspace_rtol = float(nullspace_rtol)
        self.pack_mode = str(pack_mode)

        self._protected_keys_c: Tensor | None = None  # [d_k, N_anc] complex64
        self._anchor_rank: int = 0
        self._anchor_field_base: Tensor | None = None
        self._cycle_idx: int = 0
        self.channels: list[RoutedMitosisChannel] = [
            RoutedMitosisChannel(
                channel_id="ch_0",
                field=self.core.holographic.field[self.slow_band],
                episode_keys=None,
                g_coupling=1.0,
                created_cycle=0,
                active=True,
                is_base_alias=True,
            )
        ]
        self.spawn_events: list[dict[str, Any]] = []

    @property
    def device(self) -> torch.device:
        return self.core.holographic.field.device

    @property
    def free_nullspace_dim(self) -> int:
        return max(1, self.core.complex_dim - self._anchor_rank)

    @property
    def channel_count(self) -> int:
        return len(self.channels)

    @property
    def active_channel(self) -> RoutedMitosisChannel:
        return self.channels[-1]

    @property
    def max_step0_diff(self) -> float:
        if not self.spawn_events:
            return 0.0
        return float(max(ev["step0_max_diff"] for ev in self.spawn_events))

    def channel_utilization(self, ch: RoutedMitosisChannel | None = None) -> float:
        target = self.active_channel if ch is None else ch
        return float(target.episode_count) / float(self.free_nullspace_dim)

    def capture_anchor_baseline(self) -> None:
        """Snapshot ``core.holographic.field[slow_band]`` as the anchor template for daughter channels."""
        self._anchor_field_base = self.core.holographic.field[self.slow_band].detach().clone()

    def _pack_unit(self, x: Tensor | list[float]) -> Tensor:
        t = (
            x.to(device=self.device)
            if isinstance(x, Tensor)
            else torch.tensor(x, device=self.device, dtype=torch.float32)
        )
        if torch.is_complex(t) or self.pack_mode == "isometric":
            return _isometric_pack_unit(t, device=self.device, eps=self.core.config.eps)
        tf = t.to(dtype=torch.float32)
        z = self.core._pack_complex_keys(tf)
        norms = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
        return z / torch.clamp(norms, min=self.core.config.eps)

    def register_protected_keys(self, keys: Tensor) -> int:
        """Register protected anchor keys and snapshot the anchor operator baseline."""
        z = self._pack_unit(keys)
        cols = z.unsqueeze(1) if z.ndim == 1 else z.T.contiguous()
        if cols.shape[0] != self.core.complex_dim:
            raise ValueError(
                f"Expected key complex_dim={self.core.complex_dim}, got {cols.shape[0]}."
            )
        if self._protected_keys_c is None:
            self._protected_keys_c = cols.detach().clone()
        else:
            self._protected_keys_c = torch.cat([self._protected_keys_c, cols.detach()], dim=1)

        sv = torch.linalg.svdvals(self._protected_keys_c.to(dtype=torch.complex128))
        sv_max = float(sv[0].item()) if sv.numel() > 0 else 0.0
        self._anchor_rank = int((sv > (self.nullspace_rtol * max(sv_max, 1e-12))).sum().item())
        self.capture_anchor_baseline()
        return int(self._protected_keys_c.shape[1])

    def online_wake_step(self, event: SurpriseEvent) -> GateDecision:
        """Evaluate ``event`` via ``SurpriseGate`` and write one-shot delta to fast band."""
        decision = self.surprise_gate.evaluate(event, core=self.core)
        if not decision.admitted:
            return decision
        z_k = self._pack_unit(event.key)
        z_v = self._pack_unit(event.expected_value)
        if z_k.ndim != 1 or z_v.ndim != 1:
            raise ValueError("online_wake_step expects single key and value vectors.")
        self.core.holographic.write(z_k, z_v, dt=0.0, bands=[self.fast_band])
        self.core._invalidate_cpu_cache()
        return decision

    def _active_routed_channels(self) -> list[RoutedMitosisChannel]:
        return [ch for ch in self.channels if ch.active and ch.g_coupling != 0.0]

    def _channel_similarity_scores(
        self, z_q: Tensor
    ) -> tuple[list[RoutedMitosisChannel], Tensor]:
        """Return active candidate channels and ``[n_candidates, B]`` max ``Re(k^H q)`` scores."""
        routed = self._active_routed_channels()
        b_sz = z_q.shape[0]
        if not routed:
            return [self.channels[0]], torch.zeros((1, b_sz), device=z_q.device, dtype=torch.float32)

        candidates = [ch for ch in routed if ch.episode_keys is not None and ch.episode_keys.shape[1] > 0]
        if not candidates:
            return [routed[0]], torch.zeros((1, b_sz), device=z_q.device, dtype=torch.float32)

        q_re = z_q.real
        q_im = z_q.imag
        scores = torch.empty((len(candidates), b_sz), device=z_q.device, dtype=torch.float32)
        for ci, ch in enumerate(candidates):
            assert ch.episode_keys is not None
            k_re = ch.episode_keys.real
            k_im = ch.episode_keys.imag
            sim = q_re @ k_re + q_im @ k_im  # [B, n_ep]
            scores[ci] = sim.max(dim=1).values
        return candidates, scores

    def _route_indices(self, z_q: Tensor) -> list[tuple[RoutedMitosisChannel, Tensor]]:
        """Assign each query in ``[B, d_k]`` to the active channel with max ``Re(k^H q)``."""
        candidates, scores = self._channel_similarity_scores(z_q)
        best_idx = scores.argmax(dim=0)  # [B]
        assignments: list[tuple[RoutedMitosisChannel, Tensor]] = []
        for ci, ch in enumerate(candidates):
            idxs = torch.nonzero(best_idx == ci, as_tuple=False).squeeze(-1)
            if idxs.numel() > 0:
                assignments.append((ch, idxs))
        return assignments

    def read(self, keys: Tensor) -> Tensor:
        """Content-addressed readout across active routed channels (exact ``0.0`` diff when ``g=0``)."""
        z_k = self._pack_unit(keys)
        single = z_k.ndim == 1
        z_q = z_k.unsqueeze(0) if single else z_k
        d_v = self.core.holographic.val_dim
        out = torch.empty((z_q.shape[0], d_v), device=z_q.device, dtype=torch.complex64)
        for ch, idxs in self._route_indices(z_q):
            out[idxs] = z_q[idxs] @ ch.field.T
        return out.squeeze(0) if single else out

    def route_and_refine(
        self,
        queries: Tensor,
        routing_mode: str = "top2_polyphase",
        top_k: int = 2,
        num_steps: int = 16,
        n_phases: int = 3,
        lyapunov_weight: float = 0.10,
        track_lyapunov: bool = True,
    ) -> dict[str, Any]:
        """Route noisy/degraded real ``256-PC`` queries across channels and refine on ``SolisCore``.

        Modes:
        - ``"argmax_raw"``: single-channel ``Re(k^H q)`` argmax readout (no refinement).
        - ``"argmax_refined"``: single-channel argmax + ``SolisCore`` ``polyphase_n3`` refinement.
        - ``"top2_polyphase"``: top-``k`` candidate fan-out scored by
          ``phase_variance + lyapunov_weight * mean_lyapunov`` (lower = tighter contraction).
        """
        if routing_mode not in ("argmax_raw", "argmax_refined", "top2_polyphase"):
            raise ValueError(f"Unsupported routing_mode {routing_mode!r}.")
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        single = queries.ndim == 1
        q_2d = (queries.unsqueeze(0) if single else queries).to(
            device=self.device, dtype=torch.float32
        )
        b_sz = int(q_2d.shape[0])
        z_q = self._pack_unit(q_2d)
        candidates, scores = self._channel_similarity_scores(z_q)
        n_cand = len(candidates)
        eff_k = min(int(top_k), n_cand)
        topk_vals, topk_idxs = torch.topk(scores.T, k=eff_k, dim=1)  # [B, eff_k]
        _ = topk_vals
        all_idx_map = {id(ch): i for i, ch in enumerate(self.channels)}

        refined_out = torch.empty((b_sz, self.core.platonic_dim), device=self.device, dtype=torch.float32)
        sel_ch_indices = torch.empty(b_sz, device=self.device, dtype=torch.long)
        sel_ch_ids: list[str] = []
        sel_pvars = torch.zeros(b_sz, device=self.device, dtype=torch.float32)
        sel_lyaps = torch.zeros(b_sz, device=self.device, dtype=torch.float32)
        per_q_ms: list[float] = []

        orig_norms = torch.linalg.vector_norm(q_2d, ord=2, dim=-1, keepdim=True)
        eps = self.core.config.eps

        for qi in range(b_sz):
            t0_ns = time.perf_counter_ns()
            q_i = q_2d[qi]
            if routing_mode == "argmax_raw":
                ci = int(topk_idxs[qi, 0].item())
                ch = candidates[ci]
                z_out = ch.field @ z_q[qi]
                r_raw = torch.stack((z_out.real, z_out.imag), dim=-1).reshape(-1).to(torch.float32)
                r_norm = torch.linalg.vector_norm(r_raw, ord=2)
                refined_out[qi] = r_raw * (orig_norms[qi] / torch.clamp(r_norm, min=eps))
                sel_ch_indices[qi] = all_idx_map[id(ch)]
                sel_ch_ids.append(ch.channel_id)
            elif routing_mode == "argmax_refined":
                ci = int(topk_idxs[qi, 0].item())
                ch = candidates[ci]
                res = self.core.refine_key(
                    q_i,
                    num_steps=num_steps,
                    track_lyapunov=track_lyapunov,
                    n_phases_override=n_phases,
                    field_override=ch.field,
                )
                refined_out[qi] = res.refined_key
                sel_ch_indices[qi] = all_idx_map[id(ch)]
                sel_ch_ids.append(ch.channel_id)
                sel_pvars[qi] = float(res.mean_phase_variance)
                sel_lyaps[qi] = float(res.trace.mean_lyapunov) if res.trace is not None else 0.0
            else:
                best_score = float("inf")
                best_res = None
                best_ch = candidates[int(topk_idxs[qi, 0].item())]
                for slot in range(eff_k):
                    ci = int(topk_idxs[qi, slot].item())
                    ch = candidates[ci]
                    res = self.core.refine_key(
                        q_i,
                        num_steps=num_steps,
                        track_lyapunov=track_lyapunov,
                        n_phases_override=n_phases,
                        field_override=ch.field,
                    )
                    lam = float(res.trace.mean_lyapunov) if res.trace is not None else 0.0
                    pvar = float(res.mean_phase_variance)
                    cand_score = pvar + float(lyapunov_weight) * lam
                    if cand_score < best_score:
                        best_score = cand_score
                        best_res = res
                        best_ch = ch
                assert best_res is not None
                refined_out[qi] = best_res.refined_key
                sel_ch_indices[qi] = all_idx_map[id(best_ch)]
                sel_ch_ids.append(best_ch.channel_id)
                sel_pvars[qi] = float(best_res.mean_phase_variance)
                sel_lyaps[qi] = float(best_res.trace.mean_lyapunov) if best_res.trace is not None else 0.0
            per_q_ms.append((time.perf_counter_ns() - t0_ns) / 1_000_000.0)

        # Map candidate-local topk_idxs into full self.channels indices
        cand_to_global = torch.tensor(
            [all_idx_map[id(ch)] for ch in candidates], device=self.device, dtype=torch.long
        )
        global_cands = cand_to_global[topk_idxs]
        return {
            "refined_keys": refined_out.squeeze(0) if single else refined_out,
            "selected_channel_indices": sel_ch_indices.squeeze(0) if single else sel_ch_indices,
            "selected_channel_ids": sel_ch_ids,
            "phase_variances": sel_pvars.squeeze(0) if single else sel_pvars,
            "lyapunovs": sel_lyaps.squeeze(0) if single else sel_lyaps,
            "candidate_indices": global_cands.squeeze(0) if single else global_cands,
            "per_query_latency_ms": per_q_ms,
        }

    def _collect_probe_keys_complex(self) -> Tensor | None:
        parts: list[Tensor] = []
        if self._protected_keys_c is not None and self._protected_keys_c.shape[1] > 0:
            parts.append(self._protected_keys_c)
        for ch in self.channels:
            if ch.episode_keys is not None and ch.episode_keys.shape[1] > 0:
                parts.append(ch.episode_keys)
        if not parts:
            return None
        return torch.cat(parts, dim=1).T.contiguous()  # [N_probe, d_k]

    def spawn_daughter_channel(self) -> RoutedMitosisChannel:
        """Spawn a zero-coupled (``g_coupling = 0.0``) daughter channel from the anchor baseline."""
        if self._anchor_field_base is None:
            self.capture_anchor_baseline()
        assert self._anchor_field_base is not None
        new_id = f"ch_{len(self.channels)}"
        daughter = RoutedMitosisChannel(
            channel_id=new_id,
            field=self._anchor_field_base.detach().clone(),
            episode_keys=None,
            g_coupling=0.0,
            created_cycle=int(self._cycle_idx),
            active=True,
            is_base_alias=False,
        )
        self.channels.append(daughter)
        return daughter

    def _should_auto_spawn(self, incoming_count: int) -> bool:
        ch = self.active_channel
        if ch.episode_count == 0:
            return False
        free = self.free_nullspace_dim
        if (float(ch.episode_count) / float(free)) >= self.utilization_threshold:
            return True
        if ch.episode_count + incoming_count > max(1, free - self.batch_margin):
            return True
        return False

    def consolidate_sleep(self) -> dict[str, Any]:
        """Consolidate drained Wake episodes, spawning a daughter channel if near saturation."""
        drained = self.surprise_gate.drain()
        if not drained:
            return {
                "cycle_idx": self._cycle_idx,
                "episodes_consolidated": 0,
                "channel_id": self.active_channel.channel_id,
                "channel_count": self.channel_count,
                "spawned": False,
                "step0_max_diff": 0.0,
                "bg_retention": 1.0,
            }

        k_cols = torch.stack(
            [self._pack_unit(ev.key) for ev, _ in drained],
            dim=1,
        )
        v_cols = torch.stack(
            [self._pack_unit(ev.expected_value) for ev, _ in drained],
            dim=1,
        )
        n_in = int(k_cols.shape[1])
        spawned = False
        step0_max_diff = 0.0

        if self._should_auto_spawn(n_in):
            prev_ch = self.active_channel
            prev_util = self.channel_utilization(prev_ch)
            prev_eps = prev_ch.episode_count
            probe_z = self._collect_probe_keys_complex()
            pre_out = self.read(probe_z) if probe_z is not None else None

            daughter = self.spawn_daughter_channel()
            spawned = True

            # Verify exact Step-0 equivalence while g_coupling == 0.0.
            if probe_z is not None and pre_out is not None:
                post_out = self.read(probe_z)
                step0_max_diff = float((post_out - pre_out).abs().max().item())
            if step0_max_diff != 0.0:
                raise RuntimeError(
                    f"Auto-mitosis Step-0 equivalence violated on {daughter.channel_id}: "
                    f"max_diff={step0_max_diff:.3e}"
                )
            self.spawn_events.append(
                {
                    "channel_id": daughter.channel_id,
                    "cycle_idx": int(self._cycle_idx),
                    "trigger_utilization": round(prev_util, 4),
                    "prev_channel_episodes": int(prev_eps),
                    "free_nullspace_dim": int(self.free_nullspace_dim),
                    "step0_max_diff": step0_max_diff,
                }
            )
            daughter.g_coupling = 1.0

        ch = self.active_channel
        protect_parts: list[Tensor] = []
        if self._protected_keys_c is not None and self._protected_keys_c.shape[1] > 0:
            protect_parts.append(self._protected_keys_c)
        if ch.episode_keys is not None and ch.episode_keys.shape[1] > 0:
            protect_parts.append(ch.episode_keys)
        k_protect = torch.cat(protect_parts, dim=1) if protect_parts else None

        with torch.no_grad():
            delta, metrics = fit_complex_alphaedit_woodbury(
                field_mat=ch.field,
                k_edit=k_cols,
                v_target=v_cols,
                k_protect=k_protect,
                mu=self.mu,
                lam=self.lam,
                nullspace_rtol=self.nullspace_rtol,
            )
            ch.field.add_(delta)

        if ch.episode_keys is None:
            ch.episode_keys = k_cols.detach().clone()
        else:
            ch.episode_keys = torch.cat([ch.episode_keys, k_cols.detach()], dim=1)

        if ch.is_base_alias:
            self.core._invalidate_cpu_cache()
        self._cycle_idx += 1

        return {
            "cycle_idx": self._cycle_idx,
            "episodes_consolidated": n_in,
            "channel_id": ch.channel_id,
            "channel_count": self.channel_count,
            "channel_utilization": self.channel_utilization(ch),
            "spawned": spawned,
            "step0_max_diff": step0_max_diff,
            "edit_reduction": float(metrics["edit_reduction"]),
            "bg_retention": float(metrics["bg_retention"]),
            "used_nullspace_dim": int(metrics["used_nullspace_dim"]),
        }

    def forget_episode(self, key: Tensor | list[float]) -> dict[str, Any]:
        """Surgically unbind ``key`` inside its owning channel while preserving anchors & siblings.

        Uses exact oblique nullspace projection onto the orthogonal complement of
        ``K_anchor`` and sibling episodes in the channel so both ``(F + dF) k == 0``
        and ``dF k_keep == 0`` to floating-point precision even for correlated real
        embeddings. Falls back to rank-1 subtraction if ``key`` lies entirely in the
        span of ``K_keep``.
        """
        z_k = self._pack_unit(key)
        if z_k.ndim != 1:
            raise ValueError("forget_episode expects a single key vector.")
        ch, _ = self._route_indices(z_k.unsqueeze(0))[0]
        with torch.no_grad():
            f64 = ch.field.to(dtype=torch.complex128)
            k64 = z_k.to(dtype=torch.complex128)
            cur_v = f64 @ k64
            before_norm = float(torch.linalg.vector_norm(cur_v).item())

            keep_parts: list[Tensor] = []
            if self._protected_keys_c is not None and self._protected_keys_c.shape[1] > 0:
                kp = self._protected_keys_c.to(dtype=torch.complex128)
                sim_p = (kp.conj().T @ k64).abs()
                mask_p = sim_p < (1.0 - 1e-5)
                if mask_p.any():
                    keep_parts.append(kp[:, mask_p])
            if ch.episode_keys is not None and ch.episode_keys.shape[1] > 0:
                ke = ch.episode_keys.to(dtype=torch.complex128)
                sim_e = (ke.conj().T @ k64).abs()
                mask_e = sim_e < (1.0 - 1e-5)
                if mask_e.any():
                    keep_parts.append(ke[:, mask_e])

            df64: Tensor | None = None
            if keep_parts:
                k_keep = torch.cat(keep_parts, dim=1)
                u_k, sv_k, _ = torch.linalg.svd(k_keep, full_matrices=True)
                sv_max = float(sv_k[0].item()) if sv_k.numel() > 0 else 0.0
                rank_k = int((sv_k > (self.nullspace_rtol * max(sv_max, 1e-12))).sum().item())
                if rank_k < f64.shape[1]:
                    n_basis = u_k[:, rank_k:]
                    k_perp = n_basis @ (n_basis.conj().T @ k64)
                    denom = torch.dot(k_perp.conj(), k64)
                    if float(denom.abs().item()) > 1e-6:
                        df64 = -torch.outer(cur_v, (k_perp / denom.conj()).conj())

            if df64 is None:
                df64 = -torch.outer(cur_v, k64.conj())

            ch.field.add_(df64.to(dtype=ch.field.dtype))
            after_v = ch.field @ z_k
            residual_norm = float(torch.linalg.vector_norm(after_v).item())
        if ch.is_base_alias:
            self.core._invalidate_cpu_cache()
        return {
            "channel_id": ch.channel_id,
            "before_norm": before_norm,
            "residual_norm": residual_norm,
            "relative_norm": residual_norm / max(before_norm, 1e-12),
        }

    def snapshot(self) -> dict[str, Any]:
        """Capture an atomic deep-copy snapshot of core field and all routed channels."""
        return {
            "core_field": self.core.holographic.field.detach().clone(),
            "protected_keys": (
                None if self._protected_keys_c is None else self._protected_keys_c.detach().clone()
            ),
            "anchor_rank": int(self._anchor_rank),
            "anchor_field_base": (
                None if self._anchor_field_base is None else self._anchor_field_base.detach().clone()
            ),
            "cycle_idx": int(self._cycle_idx),
            "spawn_events": [dict(ev) for ev in self.spawn_events],
            "channels": [
                {
                    "channel_id": ch.channel_id,
                    "field": None if ch.is_base_alias else ch.field.detach().clone(),
                    "episode_keys": None if ch.episode_keys is None else ch.episode_keys.detach().clone(),
                    "g_coupling": float(ch.g_coupling),
                    "created_cycle": int(ch.created_cycle),
                    "active": bool(ch.active),
                    "is_base_alias": bool(ch.is_base_alias),
                }
                for ch in self.channels
            ],
        }

    def restore(self, snap: dict[str, Any]) -> None:
        """Atomically restore core field and all routed channels from ``snapshot()``."""
        with torch.no_grad():
            self.core.holographic.field.copy_(snap["core_field"].to(device=self.device))
        prot = snap["protected_keys"]
        self._protected_keys_c = None if prot is None else prot.detach().to(device=self.device).clone()
        self._anchor_rank = int(snap["anchor_rank"])
        base = snap["anchor_field_base"]
        self._anchor_field_base = None if base is None else base.detach().to(device=self.device).clone()
        self._cycle_idx = int(snap["cycle_idx"])
        self.spawn_events = [dict(ev) for ev in snap["spawn_events"]]
        restored: list[RoutedMitosisChannel] = []
        for entry in snap["channels"]:
            is_alias = bool(entry["is_base_alias"])
            fld = (
                self.core.holographic.field[self.slow_band]
                if is_alias
                else entry["field"].detach().to(device=self.device).clone()
            )
            ek = entry["episode_keys"]
            restored.append(
                RoutedMitosisChannel(
                    channel_id=str(entry["channel_id"]),
                    field=fld,
                    episode_keys=None if ek is None else ek.detach().to(device=self.device).clone(),
                    g_coupling=float(entry["g_coupling"]),
                    created_cycle=int(entry["created_cycle"]),
                    active=bool(entry["active"]),
                    is_base_alias=is_alias,
                )
            )
        self.channels = restored
        self.core._invalidate_cpu_cache()

    def state_dict(self) -> dict[str, Any]:
        """Serialize routed mitosis state as pure CPU tensors & Python primitives (``weights_only=True`` safe)."""
        return {
            "fast_band": int(self.fast_band),
            "slow_band": int(self.slow_band),
            "utilization_threshold": float(self.utilization_threshold),
            "batch_margin": int(self.batch_margin),
            "mu": float(self.mu),
            "lam": float(self.lam),
            "nullspace_rtol": float(self.nullspace_rtol),
            "pack_mode": self.pack_mode,
            "anchor_rank": int(self._anchor_rank),
            "cycle_idx": int(self._cycle_idx),
            "protected_keys": (
                None if self._protected_keys_c is None else self._protected_keys_c.detach().cpu()
            ),
            "anchor_field_base": (
                None if self._anchor_field_base is None else self._anchor_field_base.detach().cpu()
            ),
            "spawn_events": [dict(ev) for ev in self.spawn_events],
            "channels": [
                {
                    "channel_id": ch.channel_id,
                    "field": None if ch.is_base_alias else ch.field.detach().cpu(),
                    "episode_keys": None if ch.episode_keys is None else ch.episode_keys.detach().cpu(),
                    "g_coupling": float(ch.g_coupling),
                    "created_cycle": int(ch.created_cycle),
                    "active": bool(ch.active),
                    "is_base_alias": bool(ch.is_base_alias),
                }
                for ch in self.channels
            ],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Load state saved by ``state_dict()`` into this consolidator."""
        self.fast_band = int(state["fast_band"])
        self.slow_band = int(state["slow_band"])
        self.utilization_threshold = float(state["utilization_threshold"])
        self.batch_margin = int(state["batch_margin"])
        self.mu = float(state["mu"])
        self.lam = float(state["lam"])
        self.nullspace_rtol = float(state["nullspace_rtol"])
        self.pack_mode = str(state.get("pack_mode", "isometric"))
        self._anchor_rank = int(state["anchor_rank"])
        self._cycle_idx = int(state["cycle_idx"])
        prot = state["protected_keys"]
        self._protected_keys_c = None if prot is None else prot.to(device=self.device).detach().clone()
        base = state["anchor_field_base"]
        self._anchor_field_base = None if base is None else base.to(device=self.device).detach().clone()
        self.spawn_events = [dict(ev) for ev in state.get("spawn_events", [])]
        loaded: list[RoutedMitosisChannel] = []
        for entry in state["channels"]:
            is_alias = bool(entry["is_base_alias"])
            fld = (
                self.core.holographic.field[self.slow_band]
                if is_alias
                else entry["field"].to(device=self.device).detach().clone()
            )
            ek = entry["episode_keys"]
            loaded.append(
                RoutedMitosisChannel(
                    channel_id=str(entry["channel_id"]),
                    field=fld,
                    episode_keys=None if ek is None else ek.to(device=self.device).detach().clone(),
                    g_coupling=float(entry["g_coupling"]),
                    created_cycle=int(entry["created_cycle"]),
                    active=bool(entry["active"]),
                    is_base_alias=is_alias,
                )
            )
        self.channels = loaded
        self.core._invalidate_cpu_cache()

    def memory_bytes(self) -> int:
        total = self.core.memory_bytes()
        for ch in self.channels:
            total += ch.memory_bytes()
        if self._anchor_field_base is not None:
            total += self._anchor_field_base.numel() * self._anchor_field_base.element_size()
        if self._protected_keys_c is not None:
            total += self._protected_keys_c.numel() * self._protected_keys_c.element_size()
        return int(total)

    def memory_mib(self) -> float:
        return self.memory_bytes() / (1024.0 * 1024.0)


__all__ = [
    "AutoMitosisConsolidator",
    "MitosisChannel",
    "MitosisManager",
    "RoutedMitosisChannel",
]
