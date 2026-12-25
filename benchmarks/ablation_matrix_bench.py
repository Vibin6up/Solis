#!/usr/bin/env python3
"""5-Axis Matched-Budget Ablation Matrix with Pre-Registered Predictions.

Peer-review framing:
    LLG precession/damping, frustrated 3-J kagome coupling, and delta-rule
    holographic memory are evaluated strictly as *testable computational priors*
    for LocalRSI—never as literal claims that biological brains run magnetic
    spin precession. A clean biological parallel for Solis's two-timescale
    split (fast neuronal spinors coupled through a slow, diffuse holographic
    field) is Kozachkov, Kastanenka, & Krotov (PNAS 2023), "Building
    transformers from neurons and astrocytes".

Under a matched fp32 parameter & FLOP budget, toggles one mechanism at a time:
    Axis 1 (Precession):         gamma != 0 vs. gamma = 0 (pure damping)
    Axis 2 (Manifold geometry):  fp32 Cayley S^2/SU(2) vs. flat R^d + LayerNorm
    Axis 3 (Contraction):        alpha > 0 (lambda_L < 0) vs. alpha = 0 (undamped)
    Axis 4 (Coupling / memory):  Kagome + Delta-Holographic F vs. static / matched MLP / no-kagome
    Axis 5 (Pre-registered):     (a) K=1->16 extrapolation, (b) kick/noise recovery,
                                 (c) unseen transfer (TA01 & Continual-ARC)

Logs BOTH confirmed predictions and falsified/failed predictions transparently.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.continual_arc_runner import TASK_NAMES as ARC_TASKS, _make_task_embeddings
from benchmarks.dark_memory_bench import _make_dark_memory_dataset
from benchmarks.ta01_transfer import FAILURE_FAMILIES as TA01_FAMILIES, _make_ta01_vectors
from localrsi import PLATONIC_DIM_256
from localrsi.bus import retrieval_metrics
from localrsi.sleep import ShockSource, SleepConsolidator, SurpriseEvent, SurpriseGate
from localrsi.solis import (
    AblationMode,
    SolisCore,
    SolisCoreConfig,
    platonic_to_spinors,
    spinors_to_platonic,
)

CITATION_NOTE = (
    "Kozachkov, Kastanenka, & Krotov (PNAS 2023), 'Building transformers from "
    "neurons and astrocytes' — biological parallel for Solis Core's two-timescale "
    "split (fast neuronal spinors coupled via a slow, diffuse holographic field)."
)

FRAMING_NOTE = (
    "Mathematical architecture vs. literal brain claim: LLG precession/damping, "
    "3-J kagome frustration, and delta-rule holography are treated strictly as "
    "testable computational priors for LocalRSI, never as claims that biological "
    "brains literally execute magnetic spin precession."
)

PREREGISTERED_PREDICTIONS: tuple[dict[str, str], ...] = (
    {
        "id": "P1_precession_beats_gamma0_k8",
        "axis": "Axis 1: Precession",
        "metric": "dark_memory_k8 (top1 & mean_cosine)",
        "condition": "full_solis K=8 > no_precession (gamma=0) K=8 on both top-1 and cosine",
        "rationale": "Precession rotates keys across the U(1)/S^2 phase drift barrier where pure damping stalls.",
    },
    {
        "id": "P1_precession_beats_gamma0_k16",
        "axis": "Axis 1: Precession",
        "metric": "dark_memory_k16 (top1 & mean_cosine)",
        "condition": "full_solis K=16 > no_precession (gamma=0) K=16 on both top-1 and cosine",
        "rationale": "Sustained phase precession yields continued dark-memory rescue at K=16.",
    },
    {
        "id": "P2_cayley_beats_flat_ln_k8",
        "axis": "Axis 2: Manifold Geometry",
        "metric": "dark_memory_k8 (top1 & mean_cosine)",
        "condition": "full_solis K=8 > flat_euclidean_ln K=8 on both top-1 and cosine",
        "rationale": "Exact S^2/SU(2) Cayley transport preserves spinor coherence without LayerNorm variance distortion.",
    },
    {
        "id": "P2_cayley_beats_flat_ln_k16",
        "axis": "Axis 2: Manifold Geometry",
        "metric": "dark_memory_k16 (top1 & mean_cosine)",
        "condition": "full_solis K=16 > flat_euclidean_ln K=16 on both top-1 and cosine",
        "rationale": "Manifold-preserving dynamics compound advantage over flat R^d + LayerNorm over deeper rollouts.",
    },
    {
        "id": "P3_damped_beats_undamped_k16",
        "axis": "Axis 3: Contraction / Damping",
        "metric": "dark_memory_k16 (top1 & mean_cosine)",
        "condition": "full_solis K=16 > no_damping (alpha=0) K=16 on both top-1 and cosine",
        "rationale": "Gilbert/Jeffreys damping dissipates misalignment energy toward memory attractors.",
    },
    {
        "id": "P3_damped_negative_lyapunov",
        "axis": "Axis 3: Contraction / Damping",
        "metric": "mean_lyapunov (K=16)",
        "condition": "full_solis mean_lyapunov < 0 and abs(no_damping mean_lyapunov) < 1e-3",
        "rationale": "Damped LLG strictly contracts (lambda_L < 0) while undamped precession is conservative.",
    },
    {
        "id": "P4_holo_beats_static_and_mlp_k16",
        "axis": "Axis 4: Coupling / Memory",
        "metric": "dark_memory_k16 (top1 & mean_cosine, param parity <= 5%)",
        "condition": "full_solis K=16 beats both static_procrustes and matched-param no_holographic_mlp",
        "rationale": "One-shot delta-rule holographic operators capture phase-coherent bindings more efficiently than a matched MLP.",
    },
    {
        "id": "P4_kagome_improves_over_no_kagome",
        "axis": "Axis 4: Coupling / Memory",
        "metric": "dark_memory_k16 (top1)",
        "condition": "full_solis (g_kagome=0.02) K=16 top-1 > no_kagome (g_kagome=0.0) K=16 top-1",
        "rationale": "Falsifiable test of whether 3-J kagome frustration helps on synthetic clustered dark memory (expected possibly neutral/negative!).",
    },
    {
        "id": "P5a_solis_monotonic_k1_4_8_16",
        "axis": "Axis 5a: K=1->16 Extrapolation",
        "metric": "dark_memory K in {1,4,8,16} (top1 & mean_cosine)",
        "condition": "full_solis top-1 and cosine strictly increase from K=1 < K=4 < K=8 < K=16",
        "rationale": "Critically damped iterative refinement improves monotonically with loop depth.",
    },
    {
        "id": "P5a_no_damping_fails_monotonic_contraction",
        "axis": "Axis 5a: K=1->16 Extrapolation",
        "metric": "no_damping K=1->16 cosine & lyapunov",
        "condition": "no_damping does not beat full_solis at K=16 and lacks negative Lyapunov rate",
        "rationale": "Conservative orbits oscillate without settling onto memory attractors.",
    },
    {
        "id": "P5b_kick_recovery_beats_all_ablations",
        "axis": "Axis 5b: Kick / Noise Recovery",
        "metric": "mid-trajectory kick recovery top-1 & cosine (K=8+kick+8)",
        "condition": "full_solis beats all 5 ablations (no_precession, flat_ln, no_damping, static, matched_mlp)",
        "rationale": "Combined precession + contraction on S^2 should recover fastest from an external mid-loop phase/noise kick.",
    },
    {
        "id": "P5c_ta01_beats_baselines_and_retains_anchors",
        "axis": "Axis 5c: Unseen Transfer (TA01)",
        "metric": "TA01 unseen transfer accuracy & retention_rate",
        "condition": "solis_corrected_memory > frozen, static_checklist, and matched-param mlp_online_correction; retention >= 99.9%",
        "rationale": "Nullspace Woodbury consolidation writes corrections cleanly without forgetting anchors.",
    },
    {
        "id": "P5c_continual_arc_zero_forgetting_vs_mlp",
        "axis": "Axis 5c: Unseen Transfer (Continual-ARC)",
        "metric": "Continual-ARC final_accuracy & mean_forgetting",
        "condition": "solis_continual >= matched-param mlp_online_sgd and forgetting <= 0.1% and beats frozen/static",
        "rationale": "AlphaEdit+Woodbury sequential writes avoid catastrophic interference that hits online SGD.",
    },
    {
        "id": "P_polyphase_ood_variance_exceeds_clean",
        "axis": "Axis 5d: Polyphase Uncertainty (n_phases=3)",
        "metric": "cross-phase variance on clean_memories vs dark_queries vs ood_random (K=16)",
        "condition": "var(clean) < var(dark) < var(ood) and ood/clean >= 2.0 at K=16",
        "rationale": "Symmetric polyphase perturbation (0, 2pi/3, 4pi/3) contracts on memorized attractors and spreads on OOD inputs.",
    },
    {
        "id": "P_polyphase_n3_matches_n1_k16",
        "axis": "Axis 5d: Polyphase Uncertainty (n_phases=3)",
        "metric": "polyphase_n3 vs full_solis (n_phases=1) dark_memory K=16 top-1 & memory_bytes",
        "condition": "abs(n3_top1 - n1_top1) <= 0.02 and n3_memory_bytes == n1_memory_bytes",
        "rationale": "Batched polyphase rollout adds zero parameters while preserving dark-memory rescue accuracy.",
    },
)


def _preregistration_sha256() -> str:
    payload = json.dumps(PREREGISTERED_PREDICTIONS, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _matched_mlp_hidden_dim(platonic_dim: int = PLATONIC_DIM_256) -> int:
    c = platonic_dim // 2
    return max(16, int(round((3 * c * c) / platonic_dim)))


class _MatchedParamMLP(nn.Module):
    """Matched-parameter (~0.379 MiB fp32) residual MLP baseline for TA01 / Continual-ARC."""

    def __init__(self, dim: int = PLATONIC_DIM_256) -> None:
        super().__init__()
        h = _matched_mlp_hidden_dim(dim)
        self.fc1 = nn.Linear(dim, h, dtype=torch.float32)
        self.fc2 = nn.Linear(h, dim, dtype=torch.float32)
        self.ln = nn.LayerNorm(dim, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x + self.fc2(F.gelu(self.fc1(x))))

    def memory_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.parameters())


def _pack_iso(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(dtype=torch.float32)
    z = torch.complex(xf[..., 0::2], xf[..., 1::2]).to(torch.complex64)
    return z / torch.clamp(torch.linalg.vector_norm(z, ord=2, dim=-1, keepdim=True), min=1e-8)


def _apply_mid_trajectory_kick(
    x: torch.Tensor,
    seed: int,
    phase_kick: float = 0.90,
    noise_kick: float = 0.45,
) -> torch.Tensor:
    """Apply an explicit mid-loop U(1) phase + Gaussian noise kick preserving vector scale."""
    gen = torch.Generator(device=x.device).manual_seed(seed + 77777)
    orig_norm = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    psi, norms = platonic_to_spinors(x)
    d_phi = phase_kick * torch.randn(psi.shape[:-1], generator=gen, device=x.device, dtype=torch.float32)
    kicked = spinors_to_platonic(psi * torch.polar(torch.ones_like(d_phi), d_phi).unsqueeze(-1), norms)
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32)
    noise = noise / torch.clamp(torch.linalg.vector_norm(noise, ord=2, dim=-1, keepdim=True), min=1e-8)
    kicked = kicked + noise_kick * orig_norm * noise
    kicked_norm = torch.linalg.vector_norm(kicked, ord=2, dim=-1, keepdim=True)
    return kicked * (orig_norm / torch.clamp(kicked_norm, min=1e-8))


def _eval_dark_and_kick_suite(
    seeds: list[int],
    n_memories: int = 48,
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    arm_names = (
        "full_solis",
        "polyphase_n3",
        "no_precession",
        "flat_euclidean_ln",
        "no_damping",
        "no_kagome",
        "static_procrustes",
        "matched_mlp",
    )
    k_levels = (1, 4, 8, 16)
    dark_records: dict[str, dict[int, list[dict[str, float]]]] = {
        a: {k: [] for k in k_levels} for a in arm_names
    }
    kick_records: dict[str, list[dict[str, float]]] = {a: [] for a in arm_names}
    budgets: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        mem, queries, targets = _make_dark_memory_dataset(
            n_memories=n_memories,
            dim=PLATONIC_DIM_256,
            seed=seed,
            device=device,
        )
        core_full = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256)).to(device)
        core_full.imprint_memories(mem, passes=8)

        core_no_kag = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, g_kagome=0.0)).to(device)
        core_no_kag.holographic.field.copy_(core_full.holographic.field)
        core_no_kag._invalidate_cpu_cache()

        core_mlp = SolisCore(
            SolisCoreConfig(
                platonic_dim=PLATONIC_DIM_256,
                ablation_mode=AblationMode.NO_HOLOGRAPHIC_MLP,
            )
        ).to(device)
        core_mlp.imprint_memories(mem, passes=8)

        core_static = SolisCore(
            SolisCoreConfig(
                platonic_dim=PLATONIC_DIM_256,
                ablation_mode=AblationMode.NO_HOLOGRAPHIC_STATIC,
            )
        ).to(device)

        if not budgets:
            budgets = {
                "full_solis": core_full.budget_summary(num_steps=16),
                "polyphase_n3": core_full.budget_summary(num_steps=16, n_phases=3),
                "no_precession": SolisCore(
                    SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode=AblationMode.NO_PRECESSION)
                ).budget_summary(num_steps=16),
                "flat_euclidean_ln": SolisCore(
                    SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode=AblationMode.FLAT_EUCLIDEAN_LN)
                ).budget_summary(num_steps=16),
                "no_damping": SolisCore(
                    SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, ablation_mode=AblationMode.NO_DAMPING)
                ).budget_summary(num_steps=16),
                "no_kagome": core_no_kag.budget_summary(num_steps=16),
                "static_procrustes": core_static.budget_summary(num_steps=0),
                "matched_mlp": core_mlp.budget_summary(num_steps=16),
            }

        def _run_arm(arm: str, q_in: torch.Tensor, steps: int) -> tuple[torch.Tensor, float, float, float]:
            if arm == "full_solis":
                r = core_full.refine_key(q_in, num_steps=steps, track_lyapunov=True)
            elif arm == "polyphase_n3":
                r = core_full.refine_key(q_in, num_steps=steps, track_lyapunov=True, n_phases_override=3)
            elif arm == "no_precession":
                r = core_full.refine_key(
                    q_in, num_steps=steps, track_lyapunov=True, ablation_override=AblationMode.NO_PRECESSION
                )
            elif arm == "flat_euclidean_ln":
                r = core_full.refine_key(
                    q_in, num_steps=steps, track_lyapunov=False, ablation_override=AblationMode.FLAT_EUCLIDEAN_LN
                )
            elif arm == "no_damping":
                r = core_full.refine_key(
                    q_in, num_steps=steps, track_lyapunov=True, ablation_override=AblationMode.NO_DAMPING
                )
            elif arm == "no_kagome":
                r = core_no_kag.refine_key(q_in, num_steps=steps, track_lyapunov=True)
            elif arm == "static_procrustes":
                r = core_static.refine_key(q_in, num_steps=0, track_lyapunov=False)
            elif arm == "matched_mlp":
                r = core_mlp.refine_key(q_in, num_steps=steps, track_lyapunov=False)
            else:
                raise ValueError(arm)
            lam = r.trace.mean_lyapunov if r.trace is not None else 0.0
            nerr = r.trace.overall_max_norm_error if r.trace is not None else 0.0
            return r.refined_key, lam, nerr, r.mean_phase_variance

        # Evaluate both forward and reversed order for fairness.
        for order_arms in (arm_names, tuple(reversed(arm_names))):
            for arm in order_arms:
                for k in k_levels:
                    pred, lam, nerr, pvar = _run_arm(arm, queries, k)
                    m = retrieval_metrics(pred, targets)
                    dark_records[arm][k].append(
                        {
                            "top1": m["top1"],
                            "mean_cosine": m["mean_cosine"],
                            "mean_lyapunov": lam,
                            "max_norm_error": nerr,
                            "mean_phase_variance": pvar,
                        }
                    )
                # Mid-trajectory kick recovery: 8 steps -> external kick -> 8 recovery steps.
                mid_x, _, _, _ = _run_arm(arm, queries, 8)
                kicked_x = _apply_mid_trajectory_kick(mid_x, seed=seed)
                rec_x, rec_lam, rec_nerr, rec_pvar = _run_arm(arm, kicked_x, 8)
                mk = retrieval_metrics(rec_x, targets)
                kick_records[arm].append(
                    {
                        "top1": mk["top1"],
                        "mean_cosine": mk["mean_cosine"],
                        "mean_lyapunov": rec_lam,
                        "max_norm_error": rec_nerr,
                        "mean_phase_variance": rec_pvar,
                    }
                )

    dark_agg: dict[str, dict[str, dict[str, float]]] = {}
    for arm in arm_names:
        dark_agg[arm] = {}
        for k in k_levels:
            recs = dark_records[arm][k]
            dark_agg[arm][f"k{k}"] = {
                "top1": float(np.mean([r["top1"] for r in recs])),
                "mean_cosine": float(np.mean([r["mean_cosine"] for r in recs])),
                "mean_lyapunov": float(np.mean([r["mean_lyapunov"] for r in recs])),
                "max_norm_error": float(np.max([r["max_norm_error"] for r in recs])),
                "mean_phase_variance": float(np.mean([r["mean_phase_variance"] for r in recs])),
            }

    kick_agg: dict[str, dict[str, float]] = {}
    for arm in arm_names:
        recs = kick_records[arm]
        kick_agg[arm] = {
            "top1": float(np.mean([r["top1"] for r in recs])),
            "mean_cosine": float(np.mean([r["mean_cosine"] for r in recs])),
            "mean_lyapunov": float(np.mean([r["mean_lyapunov"] for r in recs])),
            "max_norm_error": float(np.max([r["max_norm_error"] for r in recs])),
            "mean_phase_variance": float(np.mean([r["mean_phase_variance"] for r in recs])),
        }

    return budgets, dark_agg, kick_agg


def _eval_polyphase_uncertainty(
    seeds: list[int],
    n_memories: int = 48,
    device: str = "cpu",
) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = {
        "clean_memories": {"k8": [], "k16": [], "k8_lam": [], "k16_lam": []},
        "dark_queries": {"k8": [], "k16": [], "k8_lam": [], "k16_lam": []},
        "ood_random": {"k8": [], "k16": [], "k8_lam": [], "k16_lam": []},
    }
    for seed in seeds:
        mem, dark_q, _ = _make_dark_memory_dataset(
            n_memories=n_memories, dim=PLATONIC_DIM_256, seed=seed, device=device
        )
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256, n_phases=3)).to(device)
        core.imprint_memories(mem, passes=8)

        gen = torch.Generator(device=device).manual_seed(seed + 55555)
        ood_q = torch.randn(n_memories, PLATONIC_DIM_256, generator=gen, device=device, dtype=torch.float32)
        ood_q = ood_q / torch.clamp(torch.linalg.vector_norm(ood_q, dim=-1, keepdim=True), min=1e-8) * (
            PLATONIC_DIM_256 ** 0.5
        )
        for name, inp in (("clean_memories", mem), ("dark_queries", dark_q), ("ood_random", ood_q)):
            r8 = core.refine_key(inp, num_steps=8, track_lyapunov=True)
            r16 = core.refine_key(inp, num_steps=16, track_lyapunov=True)
            buckets[name]["k8"].append(r8.mean_phase_variance)
            buckets[name]["k16"].append(r16.mean_phase_variance)
            buckets[name]["k8_lam"].append(r8.trace.mean_lyapunov if r8.trace else 0.0)
            buckets[name]["k16_lam"].append(r16.trace.mean_lyapunov if r16.trace else 0.0)

    summary = {
        name: {
            "var_k8": float(np.mean(b["k8"])),
            "var_k16": float(np.mean(b["k16"])),
            "lam_k8": float(np.mean(b["k8_lam"])),
            "lam_k16": float(np.mean(b["k16_lam"])),
        }
        for name, b in buckets.items()
    }
    clean_k8 = summary["clean_memories"]["var_k8"]
    clean_k16 = summary["clean_memories"]["var_k16"]
    summary["ood_to_clean_ratio_k8"] = float(summary["ood_random"]["var_k8"] / max(clean_k8, 1e-12))
    summary["ood_to_clean_ratio_k16"] = float(summary["ood_random"]["var_k16"] / max(clean_k16, 1e-12))
    summary["clean_contracts_k8_to_k16"] = bool(clean_k16 < clean_k8)
    return summary


def _eval_ta01_with_mlp(seeds: list[int], n_cases_per_family: int = 6) -> dict[str, Any]:
    arms = ("frozen_baseline", "static_checklist", "mlp_online_correction", "solis_corrected_memory")
    accs: dict[str, list[float]] = {a: [] for a in arms}
    rets: dict[str, list[float]] = {"solis_corrected_memory": [], "mlp_online_correction": []}
    mlp_bytes = 0

    for seed in seeds:
        fam_keys, wrong_vals, corr_vals, ret_keys = _make_ta01_vectors(seed)
        gen = torch.Generator().manual_seed(seed + 10_000)

        # Solis baseline + corrected
        core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        z_fam, z_wrong, z_corr, z_ret = _pack_iso(fam_keys), _pack_iso(wrong_vals), _pack_iso(corr_vals), _pack_iso(ret_keys)
        core.holographic.write_batch(z_fam, z_wrong)
        core.holographic.write_batch(z_ret, z_ret)
        base_ret = core.holographic.read(z_ret, band=2)

        cand_c = torch.cat([z_wrong, z_corr], dim=0)
        cand_norm = F.normalize(torch.cat((cand_c.real, cand_c.imag), dim=-1), dim=-1)
        cand_real = F.normalize(torch.cat([wrong_vals, corr_vals], dim=0), dim=-1)

        corrected_core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
        corrected_core.holographic.field.copy_(core.holographic.field)
        consolidator = SleepConsolidator(
            core=corrected_core, surprise_gate=SurpriseGate(), fast_band=0, slow_bands=(1, 2)
        )
        consolidator.register_protected_keys(ret_keys)
        for fi, fname in enumerate(TA01_FAMILIES):
            ev = SurpriseEvent(
                event_id=f"ablation-ta01-{seed}-{fname}",
                source=ShockSource.USER_CORRECTION,
                key=fam_keys[fi],
                expected_value=corr_vals[fi],
                domain="ta01_ablation",
            )
            assert consolidator.online_wake_step(ev).admitted
        consolidator.consolidate_sleep(protect_prior_episodes=True)
        after_ret = corrected_core.holographic.read(z_ret, band=2)
        solis_ret = max(0.0, 1.0 - float((torch.linalg.norm(after_ret - base_ret) / torch.linalg.norm(base_ret)).item()))
        rets["solis_corrected_memory"].append(solis_ret)

        # Matched-param MLP baseline trained on wrong defaults + retention, then updated online on corrections (no replay)
        torch.manual_seed(seed)
        mlp = _MatchedParamMLP(PLATONIC_DIM_256)
        mlp_bytes = mlp.memory_bytes()
        opt = torch.optim.Adam(mlp.parameters(), lr=5e-3)
        x_init = torch.cat([fam_keys, ret_keys], dim=0)
        y_init = torch.cat([wrong_vals, ret_keys], dim=0)
        for _ in range(40):
            loss = F.mse_loss(mlp(x_init), y_init)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mlp_ret_base = mlp(ret_keys).clone()
        # Online correction without anchor replay
        for _ in range(25):
            loss = F.mse_loss(mlp(fam_keys), corr_vals)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            mlp_ret_after = mlp(ret_keys)
            mlp_ret = max(
                0.0,
                1.0 - float((torch.linalg.norm(mlp_ret_after - mlp_ret_base) / (torch.linalg.norm(mlp_ret_base) + 1e-12)).item()),
            )
        rets["mlp_online_correction"].append(mlp_ret)

        cases: list[tuple[int, torch.Tensor]] = []
        for fi in range(len(TA01_FAMILIES)):
            for _ in range(n_cases_per_family):
                cases.append((fi, fam_keys[fi] + torch.randn(PLATONIC_DIM_256, generator=gen) * 0.08))

        for fi, qk in cases:
            tgt = len(TA01_FAMILIES) + fi
            zq = _pack_iso(qk)
            p_base = core.holographic.read(zq, band=2)
            p_corr = corrected_core.holographic.read(zq, band=2)
            accs["frozen_baseline"].append(
                float(int((F.normalize(torch.cat((p_base.real, p_base.imag)).unsqueeze(0), dim=-1) @ cand_norm.T).argmax().item()) == tgt)
            )
            accs["static_checklist"].append(float(fi == 0))
            accs["solis_corrected_memory"].append(
                float(int((F.normalize(torch.cat((p_corr.real, p_corr.imag)).unsqueeze(0), dim=-1) @ cand_norm.T).argmax().item()) == tgt)
            )
            with torch.no_grad():
                pm = F.normalize(mlp(qk.unsqueeze(0)), dim=-1)
                accs["mlp_online_correction"].append(float(int((pm @ cand_real.T).argmax().item()) == tgt))

    return {
        "mlp_memory_mib": round(mlp_bytes / (1024 * 1024), 4),
        "accuracy": {a: float(np.mean(accs[a])) for a in arms},
        "retention_rate": {a: float(np.mean(rets[a])) for a in rets},
    }


def _eval_continual_arc_with_mlp(seeds: list[int]) -> dict[str, Any]:
    arms = ("frozen_baseline", "static_checklist", "naive_hebbian", "mlp_online_sgd", "solis_continual")
    final_accs: dict[str, list[float]] = {a: [] for a in arms}
    forgettings: dict[str, list[float]] = {a: [] for a in arms}

    for seed in seeds:
        tk, tv, tq = _make_task_embeddings(seed)
        n_tasks = len(ARC_TASKS)
        z_keys, z_vals = _pack_iso(tk), _pack_iso(tv)
        cand_norm = F.normalize(torch.cat((z_vals.real, z_vals.imag), dim=-1), dim=-1)
        cand_real = F.normalize(tv, dim=-1)

        for arm in arms:
            core = SolisCore(SolisCoreConfig(platonic_dim=PLATONIC_DIM_256))
            consolidator = SleepConsolidator(
                core=core, surprise_gate=SurpriseGate(), fast_band=0, slow_bands=(1, 2)
            )
            hebb = torch.zeros((128, 128), dtype=torch.complex64)
            torch.manual_seed(seed)
            mlp = _MatchedParamMLP(PLATONIC_DIM_256)
            opt = torch.optim.Adam(mlp.parameters(), lr=8e-3)

            stage_accs: list[list[float]] = []
            for stage in range(n_tasks):
                if arm == "static_checklist" and stage == 0:
                    core.holographic.write(z_keys[0], z_vals[0], bands=[2])
                elif arm == "naive_hebbian":
                    hebb.add_(torch.outer(z_vals[stage], z_keys[stage].conj()))
                elif arm == "mlp_online_sgd":
                    for _ in range(30):
                        loss = F.mse_loss(mlp(tk[stage : stage + 1]), tv[stage : stage + 1])
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                elif arm == "solis_continual":
                    ev = SurpriseEvent(
                        event_id=f"ablation-arc-{seed}-{ARC_TASKS[stage]}",
                        source=ShockSource.VERIFIER_FAILURE,
                        key=tk[stage],
                        expected_value=tv[stage],
                        domain="continual_arc_ablation",
                    )
                    assert consolidator.online_wake_step(ev).admitted
                    consolidator.consolidate_sleep(protect_prior_episodes=True)

                row_accs: list[float] = []
                for t_idx in range(stage + 1):
                    qs = tq[t_idx]
                    if arm == "mlp_online_sgd":
                        with torch.no_grad():
                            pr = F.normalize(mlp(qs), dim=-1)
                            hits = (pr @ cand_real.T).argmax(dim=1) == t_idx
                    elif arm == "naive_hebbian":
                        pc = _pack_iso(qs) @ hebb.T
                        pr = F.normalize(torch.cat((pc.real, pc.imag), dim=-1), dim=-1)
                        hits = (pr @ cand_norm.T).argmax(dim=1) == t_idx
                    else:
                        pc = core.holographic.read(_pack_iso(qs), band=2)
                        pr = F.normalize(torch.cat((pc.real, pc.imag), dim=-1), dim=-1)
                        hits = (pr @ cand_norm.T).argmax(dim=1) == t_idx
                    row_accs.append(float(hits.float().mean().item()))
                stage_accs.append(row_accs)

            final_accs[arm].append(float(np.mean(stage_accs[-1])))
            drops = [stage_accs[t][t] - stage_accs[-1][t] for t in range(n_tasks - 1)]
            forgettings[arm].append(float(np.mean(drops)))

    return {
        arm: {
            "final_accuracy": float(np.mean(final_accs[arm])),
            "mean_forgetting": float(np.mean(forgettings[arm])),
            "backward_retention": float(max(0.0, 1.0 - max(0.0, float(np.mean(forgettings[arm]))))),
        }
        for arm in arms
    }


def _evaluate_predictions(
    budgets: dict[str, dict[str, Any]],
    dark: dict[str, dict[str, dict[str, float]]],
    kick: dict[str, dict[str, float]],
    ta01: dict[str, Any],
    arc: dict[str, Any],
    poly_unc: dict[str, Any],
) -> list[dict[str, Any]]:
    f = dark["full_solis"]
    p3 = dark["polyphase_n3"]
    np_g0 = dark["no_precession"]
    fln = dark["flat_euclidean_ln"]
    nd = dark["no_damping"]
    nk = dark["no_kagome"]
    st = dark["static_procrustes"]
    mlp = dark["matched_mlp"]

    full_bytes = budgets["full_solis"]["memory_bytes"]
    p3_bytes = budgets["polyphase_n3"]["memory_bytes"]
    mlp_bytes = budgets["matched_mlp"]["memory_bytes"]
    param_gap = abs(full_bytes - mlp_bytes) / max(full_bytes, 1)

    checks: dict[str, tuple[bool, str]] = {
        "P1_precession_beats_gamma0_k8": (
            f["k8"]["top1"] > np_g0["k8"]["top1"] and f["k8"]["mean_cosine"] > np_g0["k8"]["mean_cosine"],
            f"full top1={f['k8']['top1']:.4f} cos={f['k8']['mean_cosine']:.4f} vs gamma0 top1={np_g0['k8']['top1']:.4f} cos={np_g0['k8']['mean_cosine']:.4f}",
        ),
        "P1_precession_beats_gamma0_k16": (
            f["k16"]["top1"] > np_g0["k16"]["top1"] and f["k16"]["mean_cosine"] > np_g0["k16"]["mean_cosine"],
            f"full top1={f['k16']['top1']:.4f} cos={f['k16']['mean_cosine']:.4f} vs gamma0 top1={np_g0['k16']['top1']:.4f} cos={np_g0['k16']['mean_cosine']:.4f}",
        ),
        "P2_cayley_beats_flat_ln_k8": (
            f["k8"]["top1"] > fln["k8"]["top1"] and f["k8"]["mean_cosine"] > fln["k8"]["mean_cosine"],
            f"full top1={f['k8']['top1']:.4f} cos={f['k8']['mean_cosine']:.4f} vs flat_ln top1={fln['k8']['top1']:.4f} cos={fln['k8']['mean_cosine']:.4f}",
        ),
        "P2_cayley_beats_flat_ln_k16": (
            f["k16"]["top1"] > fln["k16"]["top1"] and f["k16"]["mean_cosine"] > fln["k16"]["mean_cosine"],
            f"full top1={f['k16']['top1']:.4f} cos={f['k16']['mean_cosine']:.4f} vs flat_ln top1={fln['k16']['top1']:.4f} cos={fln['k16']['mean_cosine']:.4f}",
        ),
        "P3_damped_beats_undamped_k16": (
            f["k16"]["top1"] > nd["k16"]["top1"] and f["k16"]["mean_cosine"] > nd["k16"]["mean_cosine"],
            f"full top1={f['k16']['top1']:.4f} cos={f['k16']['mean_cosine']:.4f} vs alpha0 top1={nd['k16']['top1']:.4f} cos={nd['k16']['mean_cosine']:.4f}",
        ),
        "P3_damped_negative_lyapunov": (
            f["k16"]["mean_lyapunov"] < 0.0 and abs(nd["k16"]["mean_lyapunov"]) < 1e-3,
            f"full lam={f['k16']['mean_lyapunov']:.4e}, alpha0 lam={nd['k16']['mean_lyapunov']:.4e}",
        ),
        "P4_holo_beats_static_and_mlp_k16": (
            param_gap <= 0.05
            and f["k16"]["top1"] > st["k16"]["top1"]
            and f["k16"]["top1"] > mlp["k16"]["top1"]
            and f["k16"]["mean_cosine"] > st["k16"]["mean_cosine"]
            and f["k16"]["mean_cosine"] > mlp["k16"]["mean_cosine"],
            f"param_gap={param_gap*100:.2f}%, full top1={f['k16']['top1']:.4f} cos={f['k16']['mean_cosine']:.4f} vs static top1={st['k16']['top1']:.4f} mlp top1={mlp['k16']['top1']:.4f}",
        ),
        "P4_kagome_improves_over_no_kagome": (
            f["k16"]["top1"] > nk["k16"]["top1"],
            f"full (g_kag=0.02) top1={f['k16']['top1']:.4f} cos={f['k16']['mean_cosine']:.4f} vs no_kagome top1={nk['k16']['top1']:.4f} cos={nk['k16']['mean_cosine']:.4f}",
        ),
        "P5a_solis_monotonic_k1_4_8_16": (
            (f["k1"]["top1"] < f["k4"]["top1"] < f["k8"]["top1"] < f["k16"]["top1"])
            and (f["k1"]["mean_cosine"] < f["k4"]["mean_cosine"] < f["k8"]["mean_cosine"] < f["k16"]["mean_cosine"]),
            f"top1=[{f['k1']['top1']:.4f}, {f['k4']['top1']:.4f}, {f['k8']['top1']:.4f}, {f['k16']['top1']:.4f}] cos=[{f['k1']['mean_cosine']:.4f}, {f['k4']['mean_cosine']:.4f}, {f['k8']['mean_cosine']:.4f}, {f['k16']['mean_cosine']:.4f}]",
        ),
        "P5a_no_damping_fails_monotonic_contraction": (
            (nd["k16"]["top1"] < f["k16"]["top1"]) and abs(nd["k16"]["mean_lyapunov"]) < 1e-3,
            f"alpha0 k16 top1={nd['k16']['top1']:.4f} (vs full {f['k16']['top1']:.4f}), alpha0 lam={nd['k16']['mean_lyapunov']:.4e}",
        ),
        "P5b_kick_recovery_beats_all_ablations": (
            all(
                kick["full_solis"]["top1"] > kick[other]["top1"]
                for other in ("no_precession", "flat_euclidean_ln", "no_damping", "static_procrustes", "matched_mlp")
            ),
            "kick_top1=" + ", ".join(f"{a}={kick[a]['top1']:.4f}" for a in ("full_solis", "no_precession", "flat_euclidean_ln", "no_damping", "static_procrustes", "matched_mlp")),
        ),
        "P5c_ta01_beats_baselines_and_retains_anchors": (
            ta01["accuracy"]["solis_corrected_memory"] > ta01["accuracy"]["frozen_baseline"]
            and ta01["accuracy"]["solis_corrected_memory"] > ta01["accuracy"]["static_checklist"]
            and ta01["accuracy"]["solis_corrected_memory"] >= ta01["accuracy"]["mlp_online_correction"]
            and ta01["retention_rate"]["solis_corrected_memory"] >= 0.999,
            f"acc solis={ta01['accuracy']['solis_corrected_memory']:.4f} mlp={ta01['accuracy']['mlp_online_correction']:.4f} frozen={ta01['accuracy']['frozen_baseline']:.4f} static={ta01['accuracy']['static_checklist']:.4f} | ret solis={ta01['retention_rate']['solis_corrected_memory']:.6f} mlp={ta01['retention_rate']['mlp_online_correction']:.6f}",
        ),
        "P5c_continual_arc_zero_forgetting_vs_mlp": (
            arc["solis_continual"]["final_accuracy"] >= arc["mlp_online_sgd"]["final_accuracy"]
            and arc["solis_continual"]["mean_forgetting"] <= 0.001
            and arc["solis_continual"]["final_accuracy"] > arc["frozen_baseline"]["final_accuracy"]
            and arc["solis_continual"]["final_accuracy"] > arc["static_checklist"]["final_accuracy"],
            f"final solis={arc['solis_continual']['final_accuracy']:.4f} (fgt={arc['solis_continual']['mean_forgetting']:.4f}) vs mlp={arc['mlp_online_sgd']['final_accuracy']:.4f} (fgt={arc['mlp_online_sgd']['mean_forgetting']:.4f})",
        ),
        "P_polyphase_ood_variance_exceeds_clean": (
            poly_unc["clean_memories"]["var_k16"]
            < poly_unc["dark_queries"]["var_k16"]
            < poly_unc["ood_random"]["var_k16"]
            and poly_unc["ood_to_clean_ratio_k16"] >= 2.0,
            f"var_k16 clean={poly_unc['clean_memories']['var_k16']:.4f} dark={poly_unc['dark_queries']['var_k16']:.4f} ood={poly_unc['ood_random']['var_k16']:.4f} (ratio={poly_unc['ood_to_clean_ratio_k16']:.2f}x)",
        ),
        "P_polyphase_n3_matches_n1_k16": (
            abs(p3["k16"]["top1"] - f["k16"]["top1"]) <= 0.02 and p3_bytes == full_bytes,
            f"n3 top1={p3['k16']['top1']:.4f} vs n1 top1={f['k16']['top1']:.4f}, mem_diff={p3_bytes - full_bytes} B",
        ),
    }

    outcomes: list[dict[str, Any]] = []
    for pred in PREREGISTERED_PREDICTIONS:
        pid = pred["id"]
        ok, obs = checks[pid]
        outcomes.append(
            {
                **pred,
                "passed": bool(ok),
                "observed": obs,
            }
        )
    return outcomes


def run_ablation_matrix(
    seeds: list[int] | None = None,
    n_memories: int = 48,
    device: str = "cpu",
) -> dict[str, Any]:
    seed_list = [42, 137, 2026] if seeds is None else list(seeds)
    prereg_hash = _preregistration_sha256()

    budgets, dark_agg, kick_agg = _eval_dark_and_kick_suite(
        seeds=seed_list, n_memories=n_memories, device=device
    )
    poly_unc = _eval_polyphase_uncertainty(seeds=seed_list, n_memories=n_memories, device=device)
    ta01_res = _eval_ta01_with_mlp(seeds=seed_list)
    arc_res = _eval_continual_arc_with_mlp(seeds=seed_list)
    outcomes = _evaluate_predictions(budgets, dark_agg, kick_agg, ta01_res, arc_res, poly_unc)

    passed = [o["id"] for o in outcomes if o["passed"]]
    failed = [o["id"] for o in outcomes if not o["passed"]]

    return {
        "benchmark": "phase12_5axis_matched_ablation_matrix",
        "framing_note": FRAMING_NOTE,
        "citation_note": CITATION_NOTE,
        "preregistration_sha256": prereg_hash,
        "seeds": seed_list,
        "n_memories": n_memories,
        "device": device,
        "budgets": budgets,
        "dark_memory_extrapolation": dark_agg,
        "kick_recovery": kick_agg,
        "polyphase_uncertainty": poly_unc,
        "ta01_transfer": ta01_res,
        "continual_arc": arc_res,
        "preregistered_predictions": outcomes,
        "predictions_passed": passed,
        "predictions_failed": failed,
        "total_predictions": len(outcomes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="5-Axis Matched-Budget Ablation Matrix")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 2026])
    parser.add_argument("--n-memories", type=int, default=48)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = run_ablation_matrix(seeds=args.seeds, n_memories=args.n_memories, device=args.device)
    print(f"Pre-registration SHA-256: {report['preregistration_sha256']}")
    print("\nMatched Budgets (K=16):")
    for arm, b in report["budgets"].items():
        print(
            f"  {arm:20s} mem={b['memory_mib']:.4f} MiB "
            f"params={b['float32_equiv_params']:6d} flops={b['estimated_flops_per_query']}"
        )
    print("\nDark-Memory Extrapolation (K=1 -> K=16, 3 seeds fwd+rev):")
    print(f"{'Arm':20s} {'K1':>8s} {'K4':>8s} {'K8':>8s} {'K16':>8s} {'K16cos':>8s} {'lam_L':>11s}")
    for arm, d in report["dark_memory_extrapolation"].items():
        print(
            f"{arm:20s} {d['k1']['top1']*100:7.2f}% {d['k4']['top1']*100:7.2f}% "
            f"{d['k8']['top1']*100:7.2f}% {d['k16']['top1']*100:7.2f}% "
            f"{d['k16']['mean_cosine']:8.4f} {d['k16']['mean_lyapunov']:11.3e}"
        )
    print("\nKick / Noise Recovery (K=8 + kick + K=8):")
    for arm, k in report["kick_recovery"].items():
        print(f"  {arm:20s} top1={k['top1']*100:6.2f}% cos={k['mean_cosine']:7.4f}")
    pu = report["polyphase_uncertainty"]
    print("\nPolyphase Uncertainty (n_phases=3 at 0, 2pi/3, 4pi/3):")
    for bucket in ("clean_memories", "dark_queries", "ood_random"):
        b = pu[bucket]
        print(f"  {bucket:16s} var_k8={b['var_k8']:.4f} var_k16={b['var_k16']:.4f} lam_k16={b['lam_k16']:.3e}")
    print(
        f"  ood/clean ratio: k8={pu['ood_to_clean_ratio_k8']:.2f}x "
        f"k16={pu['ood_to_clean_ratio_k16']:.2f}x | clean_contracts={pu['clean_contracts_k8_to_k16']}"
    )
    print("\nTA01 Transfer (vs matched-param MLP):")
    for arm, acc in report["ta01_transfer"]["accuracy"].items():
        ret_s = ""
        if arm in report["ta01_transfer"]["retention_rate"]:
            ret_s = f" ret={report['ta01_transfer']['retention_rate'][arm]*100:.5f}%"
        print(f"  {arm:24s} acc={acc*100:6.2f}%{ret_s}")
    print("\nContinual-ARC Sequential Transfer (vs matched-param MLP):")
    for arm, r in report["continual_arc"].items():
        print(
            f"  {arm:20s} final={r['final_accuracy']*100:6.2f}% "
            f"forget={r['mean_forgetting']*100:6.2f}% ret={r['backward_retention']*100:7.3f}%"
        )
    print(f"\nPre-registered Predictions ({len(report['predictions_passed'])}/{report['total_predictions']} passed):")
    for o in report["preregistered_predictions"]:
        tag = "PASS" if o["passed"] else "FAIL"
        print(f"  [{tag}] {o['id']}: {o['observed']}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved receipt to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
