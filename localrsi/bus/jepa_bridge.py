"""Multimodal Short-Hop JEPA -> Canonical Platonic Mesh bridge & latent planner.

Fits a closed-form ``float64``-solved orthogonal Procrustes bridge mapping
lightweight JEPA / V-JEPA 2 encoder latents (e.g. ``1024-D``) into Solis Core's
``512-D`` Canonical Platonic Mesh (saved as ``weights_only=True``-safe ``.pt``
artifacts), and learns per-action ``complex64`` short-hop latent transition
operators for beam-search planning with optional ``SolisCore`` phase refinement.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from localrsi.bus.procrustes import (
    ProcrustesChart,
    fit_orthogonal_procrustes,
    linear_cka,
    retrieval_metrics,
)

if TYPE_CHECKING:
    from localrsi.solis.core import SolisCore


def _pack_iso_complex(x: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Interleaved isometric real ``(..., 2*D)`` -> ``(unit complex64, norms)``."""
    xf = x.to(dtype=torch.float32)
    if xf.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dimension, got {xf.shape[-1]}.")
    z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
    norms = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
    return z / torch.clamp(norms, min=eps), norms


def _unpack_iso_complex(z: Tensor, target_norm: Tensor, eps: float = 1e-8) -> Tensor:
    """Interleaved ``complex64`` -> real ``float32`` scaled to ``target_norm``."""
    z_norm = torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True)
    z_unit = z / torch.clamp(z_norm, min=eps)
    out = torch.stack((z_unit.real, z_unit.imag), dim=-1).reshape(*z.shape[:-1], z.shape[-1] * 2)
    return (out * target_norm).to(dtype=torch.float32)


def _cosine_vec(a: Tensor, b: Tensor) -> float:
    an = torch.linalg.vector_norm(a.to(torch.float64)).item()
    bn = torch.linalg.vector_norm(b.to(torch.float64)).item()
    if an == 0.0 or bn == 0.0:
        return 0.0
    return float(torch.dot(a.to(torch.float64), b.to(torch.float64)).item() / (an * bn))


@dataclass
class JepaBridgeArtifact:
    """Portable ``weights_only=True``-safe JEPA -> Platonic Procrustes bridge."""

    chart: ProcrustesChart
    source_encoder: str
    jepa_dim: int
    platonic_dim: int
    rank_pca: int | None
    metrics: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> JepaBridgeArtifact:
        return JepaBridgeArtifact(
            chart=self.chart.to(device=device, dtype=dtype),
            source_encoder=self.source_encoder,
            jepa_dim=self.jepa_dim,
            platonic_dim=self.platonic_dim,
            rank_pca=self.rank_pca,
            metrics=dict(self.metrics),
            provenance=dict(self.provenance),
        )

    def save_pt(self, path: str | Path) -> Path:
        """Save plain tensors and Python primitives for ``torch.load(..., weights_only=True)``."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "schema_version": 1,
            "source_encoder": str(self.source_encoder),
            "jepa_dim": int(self.jepa_dim),
            "platonic_dim": int(self.platonic_dim),
            "rank_pca": None if self.rank_pca is None else int(self.rank_pca),
            "scale": float(self.chart.scale),
            "mu_a": self.chart.mu_a.detach().cpu().to(torch.float32),
            "mu_b": self.chart.mu_b.detach().cpu().to(torch.float32),
            "rotation": self.chart.rotation.detach().cpu().to(torch.float32),
            "pca_a": (
                None if self.chart.pca_a is None else self.chart.pca_a.detach().cpu().to(torch.float32)
            ),
            "pca_b": (
                None if self.chart.pca_b is None else self.chart.pca_b.detach().cpu().to(torch.float32)
            ),
            "metrics": {str(k): float(v) for k, v in self.metrics.items()},
            "provenance": dict(self.provenance),
        }
        torch.save(payload, str(p))
        return p

    @classmethod
    def load_pt(cls, path: str | Path, map_location: str = "cpu") -> JepaBridgeArtifact:
        """Load safely using ``torch.load(..., weights_only=True)``."""
        payload = torch.load(str(path), map_location=map_location, weights_only=True)
        chart = ProcrustesChart(
            mu_a=payload["mu_a"],
            mu_b=payload["mu_b"],
            rotation=payload["rotation"],
            scale=float(payload["scale"]),
            pca_a=payload.get("pca_a"),
            pca_b=payload.get("pca_b"),
            rank_pca=payload.get("rank_pca"),
        )
        return cls(
            chart=chart,
            source_encoder=str(payload["source_encoder"]),
            jepa_dim=int(payload["jepa_dim"]),
            platonic_dim=int(payload["platonic_dim"]),
            rank_pca=payload.get("rank_pca"),
            metrics={str(k): float(v) for k, v in payload.get("metrics", {}).items()},
            provenance=dict(payload.get("provenance", {})),
        )


def fit_jepa_platonic_bridge(
    jepa_train: Tensor,
    platonic_train: Tensor,
    jepa_val: Tensor,
    platonic_val: Tensor,
    source_encoder: str = "short_hop_jepa_v1",
    rank_pca: int | None = None,
    enforce_proper_rotation: bool = False,
    provenance: dict[str, Any] | None = None,
) -> JepaBridgeArtifact:
    """Fit centered orthogonal Procrustes bridge ``JEPA -> Canonical Platonic Mesh``."""
    jepa_dim = int(jepa_train.shape[-1])
    platonic_dim = int(platonic_train.shape[-1])
    eff_rank = (
        rank_pca
        if rank_pca is not None
        else (min(jepa_dim, platonic_dim) if jepa_dim != platonic_dim else None)
    )

    chart = fit_orthogonal_procrustes(
        jepa_train,
        platonic_train,
        rank_pca=eff_rank,
        enforce_proper_rotation=enforce_proper_rotation,
        dtype=torch.float32,
    )

    pred_train = chart.transform(jepa_train.to(torch.float32))
    pred_val = chart.transform(jepa_val.to(torch.float32))
    plat_val_f = platonic_val.to(torch.float32)
    plat_train_f = platonic_train.to(torch.float32)

    val_ret = retrieval_metrics(pred_val, plat_val_f)
    roundtrip = chart.transform(chart.inverse_transform(pred_val))
    rt_rel = float(
        torch.linalg.norm((roundtrip - pred_val).to(torch.float64)).item()
        / (torch.linalg.norm(pred_val.to(torch.float64)).item() + 1e-12)
    )

    metrics = {
        "train_cka": float(linear_cka(pred_train, plat_train_f)),
        "heldout_cka": float(linear_cka(pred_val, plat_val_f)),
        "heldout_top1": float(val_ret["top1"]),
        "heldout_top5": float(val_ret["top5"]),
        "heldout_cosine": float(val_ret["mean_cosine"]),
        "heldout_rel_l2": float(val_ret["rel_l2_error"]),
        "orthogonality_error": float(chart.orthogonality_error()),
        "roundtrip_rel_l2": rt_rel,
    }
    return JepaBridgeArtifact(
        chart=chart,
        source_encoder=source_encoder,
        jepa_dim=jepa_dim,
        platonic_dim=platonic_dim,
        rank_pca=eff_rank,
        metrics=metrics,
        provenance=dict(provenance) if provenance is not None else {},
    )


@dataclass
class PlanResult:
    """Result of one multi-hop beam-search latent plan inside the Platonic Mesh."""

    actions: list[int]
    goal_cosine: float
    refined_goal_cosine: float
    final_state: Tensor
    trajectory: list[Tensor]
    planning_ms: float


class ShortHopWorldModel:
    """Short-Hop JEPA latent transition model paired with a ``512-D`` ``SolisCore``."""

    def __init__(
        self,
        bridge: JepaBridgeArtifact,
        core: SolisCore | None = None,
        num_actions: int = 6,
    ) -> None:
        if num_actions < 1:
            raise ValueError(f"num_actions must be >= 1, got {num_actions}.")
        self.bridge = bridge
        self.platonic_dim = int(bridge.platonic_dim)
        if core is None:
            from localrsi.solis.core import SolisCore as _SolisCore, SolisCoreConfig as _SolisCoreConfig

            if self.platonic_dim == 512:
                cfg = _SolisCoreConfig(platonic_dim=512, kagome_lx=4, kagome_ly=10)
            else:
                cfg = _SolisCoreConfig(platonic_dim=self.platonic_dim)
            self.core = _SolisCore(cfg)
        else:
            if core.platonic_dim != self.platonic_dim:
                raise ValueError(
                    f"core.platonic_dim ({core.platonic_dim}) != bridge.platonic_dim ({self.platonic_dim})."
                )
            self.core = core

        self.num_actions = int(num_actions)
        c_dim = self.core.complex_dim
        dev = self.core._ez.device
        eye = torch.eye(c_dim, device=dev, dtype=torch.complex64)
        self.action_ops: Tensor = eye.unsqueeze(0).repeat(self.num_actions, 1, 1).contiguous()

    @property
    def device(self) -> torch.device:
        return self.core._ez.device

    def encode_jepa(self, z_jepa: Tensor) -> Tensor:
        """Map JEPA latent(s) into the Canonical Platonic Mesh."""
        return self.bridge.chart.transform(z_jepa.to(device=self.device, dtype=torch.float32))

    def fit_short_hop_transitions(
        self,
        z_t: Tensor,
        actions: Tensor,
        z_next: Tensor,
        mu: float = 1e-4,
        imprint_attractors: bool = True,
    ) -> dict[str, float]:
        """Fit per-action ``complex64`` transition operators ``T_a`` in ``complex128``."""
        if mu <= 0.0:
            raise ValueError(f"mu must be > 0, got {mu}.")
        if z_t.shape != z_next.shape or z_t.ndim != 2:
            raise ValueError("z_t and z_next must be 2D tensors of identical shape.")
        if actions.ndim != 1 or actions.shape[0] != z_t.shape[0]:
            raise ValueError("actions must be 1D matching batch size of z_t.")

        dev = self.device
        zt_z, _ = _pack_iso_complex(z_t.to(device=dev), eps=self.core.config.eps)
        zn_z, _ = _pack_iso_complex(z_next.to(device=dev), eps=self.core.config.eps)
        acts = actions.to(device=dev, dtype=torch.long)
        c_dim = self.core.complex_dim
        eye = torch.eye(c_dim, device=dev, dtype=torch.complex128)

        cos_list: list[float] = []
        rel_errs: list[float] = []

        for a_id in range(self.num_actions):
            mask = acts == a_id
            if int(mask.sum().item()) == 0:
                continue
            k_cols = zt_z[mask].T.to(torch.complex128)  # [c, m]
            v_cols = zn_z[mask].T.to(torch.complex128)  # [c, m]
            # Ridge LS: T_a = V K^H (K K^H + mu I)^{-1}
            gram = (k_cols @ k_cols.conj().T) + mu * eye
            rhs = k_cols @ v_cols.conj().T
            x_sol = torch.linalg.solve(gram, rhs)
            t_128 = x_sol.conj().T
            self.action_ops[a_id].copy_(t_128.to(torch.complex64))

            pred = t_128 @ k_cols
            rel_err = float(
                torch.linalg.norm(pred - v_cols).item() / (torch.linalg.norm(v_cols).item() + 1e-12)
            )
            num = (pred.conj() * v_cols).sum(dim=0).real
            den = torch.linalg.vector_norm(pred, dim=0) * torch.linalg.vector_norm(v_cols, dim=0) + 1e-12
            cos_list.append(float((num / den).mean().item()))
            rel_errs.append(rel_err)

        if imprint_attractors:
            # Imprint a representative subset into SolisCore for optional phase-locking.
            sample = z_next[: min(64, z_next.shape[0])].to(device=dev, dtype=torch.float32)
            self.core.imprint_memories(sample, passes=2)

        return {
            "mean_step_cosine": float(sum(cos_list) / len(cos_list)) if cos_list else 0.0,
            "mean_rel_error": float(sum(rel_errs) / len(rel_errs)) if rel_errs else 0.0,
            "fitted_actions": float(len(cos_list)),
        }

    def predict_step(self, z_plat: Tensor, action_id: int, refine_steps: int = 0) -> Tensor:
        """Predict next Platonic latent under ``action_id`` with optional ``SolisCore`` refinement."""
        if action_id < 0 or action_id >= self.num_actions:
            raise ValueError(f"action_id {action_id} out of range [0, {self.num_actions}).")
        dev = self.device
        x = z_plat.to(device=dev, dtype=torch.float32)
        z_unit, norms = _pack_iso_complex(x, eps=self.core.config.eps)
        t_a = self.action_ops[action_id]
        if z_unit.ndim == 1:
            z_next = t_a @ z_unit
        else:
            z_next = z_unit @ t_a.T
        out = _unpack_iso_complex(z_next, norms, eps=self.core.config.eps)
        if refine_steps > 0:
            out = self.core.refine_key(out, num_steps=refine_steps, track_lyapunov=False).refined_key
        return out

    def plan_short_hops(
        self,
        z_start: Tensor,
        z_goal: Tensor,
        horizon: int = 3,
        beam_width: int = 4,
        refine_steps: int = 0,
        exact_max_leaves: int = 1024,
    ) -> PlanResult:
        """Batched short-hop latent planner (exact when ``num_actions**horizon <= exact_max_leaves``)."""
        if horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {horizon}.")
        if beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {beam_width}.")

        t0_ns = time.perf_counter_ns()
        dev = self.device
        eps = self.core.config.eps
        s0 = z_start.to(device=dev, dtype=torch.float32)
        goal = z_goal.to(device=dev, dtype=torch.float32)

        s0_z, s0_norm = _pack_iso_complex(s0, eps=eps)
        goal_z, _ = _pack_iso_complex(goal, eps=eps)
        exact = (self.num_actions ** horizon) <= exact_max_leaves

        # Batched expansion storing parent indices for fast trajectory reconstruction.
        level_states: list[Tensor] = [s0_z.unsqueeze(0)]  # each [M, c_dim]
        parent_idxs: list[list[int]] = []
        action_taken: list[list[int]] = []

        for _step in range(horizon):
            cur_z = level_states[-1]  # [M, c_dim]
            n_cur = int(cur_z.shape[0])
            exp_list: list[Tensor] = []
            p_list: list[int] = []
            a_list: list[int] = []
            for a_id in range(self.num_actions):
                nxt_z = cur_z @ self.action_ops[a_id].T
                nxt_norm = torch.linalg.vector_norm(nxt_z, ord=2, dim=-1, keepdim=True)
                exp_list.append(nxt_z / torch.clamp(nxt_norm, min=eps))
                p_list.extend(range(n_cur))
                a_list.extend([a_id] * n_cur)
            cand_z = torch.cat(exp_list, dim=0)  # [M * num_actions, c_dim]
            if not exact and cand_z.shape[0] > beam_width:
                scores = (cand_z.conj() * goal_z.unsqueeze(0)).sum(dim=-1).real
                top_idx = torch.topk(scores, k=beam_width).indices.tolist()
                cand_z = cand_z[top_idx]
                p_list = [p_list[i] for i in top_idx]
                a_list = [a_list[i] for i in top_idx]
            level_states.append(cand_z)
            parent_idxs.append(p_list)
            action_taken.append(a_list)

        final_z_all = level_states[-1]
        final_scores = (final_z_all.conj() * goal_z.unsqueeze(0)).sum(dim=-1).real
        best_pos = int(final_scores.argmax().item())
        best_score = float(final_scores[best_pos].item())

        # Reconstruct winning action sequence & real float32 trajectory.
        idx_chain = [best_pos]
        acts_rev: list[int] = []
        for h in range(horizon - 1, -1, -1):
            cur_i = idx_chain[-1]
            acts_rev.append(action_taken[h][cur_i])
            idx_chain.append(parent_idxs[h][cur_i])
        best_acts = list(reversed(acts_rev))
        idx_chain.reverse()

        best_traj: list[Tensor] = [
            _unpack_iso_complex(level_states[h][idx_chain[h]], s0_norm, eps=eps)
            for h in range(horizon + 1)
        ]
        final_state = best_traj[-1]
        if refine_steps > 0:
            refined = self.core.refine_key(
                final_state, num_steps=refine_steps, track_lyapunov=False
            ).refined_key
            refined_cos = _cosine_vec(refined, goal)
        else:
            refined_cos = best_score

        return PlanResult(
            actions=best_acts,
            goal_cosine=best_score,
            refined_goal_cosine=float(refined_cos),
            final_state=final_state,
            trajectory=best_traj,
            planning_ms=(time.perf_counter_ns() - t0_ns) / 1_000_000.0,
        )

    def memory_bytes(self) -> int:
        total = self.core.memory_bytes()
        total += self.action_ops.numel() * self.action_ops.element_size()
        for t in (
            self.bridge.chart.mu_a,
            self.bridge.chart.mu_b,
            self.bridge.chart.rotation,
            self.bridge.chart.pca_a,
            self.bridge.chart.pca_b,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return int(total)


def make_synthetic_jepa_world_dataset(
    seed: int = 42,
    jepa_dim: int = 1024,
    platonic_dim: int = 512,
    num_actions: int = 6,
    n_states: int = 800,
    noise_sigma: float = 0.015,
    device: str = "cpu",
) -> dict[str, Any]:
    """Generate deterministic multimodal JEPA <-> 512-D Platonic pairs + short-hop transitions."""
    if platonic_dim % 2 != 0:
        raise ValueError(f"platonic_dim must be even, got {platonic_dim}.")
    gen = torch.Generator(device=device).manual_seed(seed)
    c_dim = platonic_dim // 2

    # True orthonormal embedding P: R^{platonic_dim} -> R^{jepa_dim} (columns orthonormal).
    raw_emb = torch.randn(jepa_dim, platonic_dim, generator=gen, device=device, dtype=torch.float64)
    p_true, _ = torch.linalg.qr(raw_emb, mode="reduced")  # [jepa_dim, platonic_dim]
    mu_jepa = torch.randn(jepa_dim, generator=gen, device=device, dtype=torch.float32) * 0.2
    scale_jepa = 1.25

    # Generate unit-scale Platonic states (split train / val).
    states = torch.randn(n_states, platonic_dim, generator=gen, device=device, dtype=torch.float32)
    states = states / torch.clamp(torch.linalg.vector_norm(states, dim=-1, keepdim=True), min=1e-8)
    states = states * math.sqrt(float(platonic_dim))
    jepa_latents = (
        mu_jepa
        + (states.to(torch.float64) @ p_true.T).to(torch.float32) * scale_jepa
        + noise_sigma * torch.randn(n_states, jepa_dim, generator=gen, device=device, dtype=torch.float32)
    )

    n_train = int(n_states * 0.75)
    # Build distinct unitary complex action operators U_a in U(c_dim).
    true_ops: list[Tensor] = []
    for _a in range(num_actions):
        mr = torch.randn(c_dim, c_dim, generator=gen, device=device, dtype=torch.float64)
        mi = torch.randn(c_dim, c_dim, generator=gen, device=device, dtype=torch.float64)
        q_u, _ = torch.linalg.qr(torch.complex(mr, mi))
        true_ops.append(q_u.to(torch.complex64))
    true_ops_t = torch.stack(true_ops, dim=0)

    # Sample transition dataset (balanced across actions, covering all states).
    z_t_list: list[Tensor] = []
    a_list: list[int] = []
    z_n_list: list[Tensor] = []
    n_per_action = max(c_dim + 16, 272)
    for a_id in range(num_actions):
        s_a = torch.randn(n_per_action, platonic_dim, generator=gen, device=device, dtype=torch.float32)
        s_a = s_a / torch.clamp(torch.linalg.vector_norm(s_a, dim=-1, keepdim=True), min=1e-8)
        s_a = s_a * math.sqrt(float(platonic_dim))
        zu, ns = _pack_iso_complex(s_a)
        zn = zu @ true_ops_t[a_id].T
        s_next = _unpack_iso_complex(zn, ns)
        z_t_list.append(s_a)
        a_list.extend([a_id] * n_per_action)
        z_n_list.append(s_next)

    # Sample 3-hop planning tasks from held-out validation states.
    n_tasks = 20
    plan_starts: list[Tensor] = []
    plan_goals: list[Tensor] = []
    plan_oracle_actions: list[list[int]] = []
    for _ in range(n_tasks):
        idx = int(torch.randint(n_train, n_states, (1,), generator=gen, device=device).item())
        cur = states[idx]
        seq = [
            int(torch.randint(0, num_actions, (1,), generator=gen, device=device).item())
            for _h in range(3)
        ]
        nxt = cur
        for a_id in seq:
            zu, ns = _pack_iso_complex(nxt)
            nxt = _unpack_iso_complex(true_ops_t[a_id] @ zu, ns)
        plan_starts.append(jepa_latents[idx])
        # Encode goal back through JEPA projection too so planner consumes real bridge outputs.
        g_jepa = (
            mu_jepa
            + (nxt.to(torch.float64) @ p_true.T).to(torch.float32) * scale_jepa
            + noise_sigma * torch.randn(jepa_dim, generator=gen, device=device, dtype=torch.float32)
        )
        plan_goals.append(g_jepa)
        plan_oracle_actions.append(seq)

    return {
        "jepa_train": jepa_latents[:n_train],
        "platonic_train": states[:n_train],
        "jepa_val": jepa_latents[n_train:],
        "platonic_val": states[n_train:],
        "trans_z_t": torch.cat(z_t_list, dim=0),
        "trans_actions": torch.tensor(a_list, device=device, dtype=torch.long),
        "trans_z_next": torch.cat(z_n_list, dim=0),
        "plan_starts_jepa": torch.stack(plan_starts, dim=0),
        "plan_goals_jepa": torch.stack(plan_goals, dim=0),
        "plan_oracle_actions": plan_oracle_actions,
        "true_ops": true_ops_t,
    }


__all__ = [
    "JepaBridgeArtifact",
    "PlanResult",
    "ShortHopWorldModel",
    "fit_jepa_platonic_bridge",
    "make_synthetic_jepa_world_dataset",
]
