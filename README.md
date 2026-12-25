# Solis Core (`localrsi.solis`)

**Solis Core** is a compact (`0.3808 MiB` base `256-D`, `< 50 MiB` budget), strict `fp32`/`complex64` geometric continual-learning and key-refinement core for **[LocalRSI](MISSION.md)** (*RSI in every home*). It combines a looped complex spinor Landau–Lifshitz–Gilbert (LLG) integrator on exact `SU(2)`/`S²` Cayley geometry, a multi-scale delta-rule complex holographic memory, automatic nullspace-preserving channel growth (`AutoMitosisConsolidator`), and a Lean 4–verified structural vocabulary (`W01–W04`).

It is designed to sit **read-only** beside a host LLM over a shared-memory **256-PC (512-byte) Canonical Platonic Mesh** ring buffer (from [Arcuate](https://github.com/Vibin6up/arcuate)), running entirely on CPU with **`+0.00 MiB` GPU VRAM overhead** and `p50 ≈ 0.36 ms` latency at `K = 8` refinement steps.

> **Research credit** — Solis draws on [*Plato's Key: The Shared Geometry of Language Models*](https://arxiv.org/abs/2612.33762) by **Vivien Cheng, Jerry Liu, Stuart H. Sul, Yasa Baig, Morris Yau, and Christopher Ré** (2026).
>
> [Stanford Hazy Research article](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Authors’ code](https://github.com/HazyResearch/platos-key) · [How Solis uses this research](#scientific-framing--citation)

Special thanks to [@cirnosad](https://x.com/cirnosad) on X for dropping a few breadcrumbs along the way. ❤️

---

## Why Solis Exists

Online weight fine-tuning of a household LLM causes catastrophic forgetting, demands large VRAM budgets, and makes it hard to inspect, undo, or formally verify what the system learned.

Solis takes a different route aligned with [MISSION.md](MISSION.md):

- **Local ownership & privacy:** All personal memories, revisions, checkpoints, and structural words live on local disk with user controls to `identify`, `inspect`, `correct`, `export`, `forget`, and `rollback`.
- **Modest hardware & offline readiness:** Targets a `6–8 GB` VRAM household profile ([profiles/household_6_8gb.json](profiles/household_6_8gb.json)) with zero subscription or cloud dependency.
- **Exact invariants over silent drift:** Strict `fp32`/`complex64` dynamics preserve `||s|| = 1` within `< 1e-6` over `K = 64` steps, AlphaEdit + Woodbury nullspace updates keep protected anchors intact during continual writes, and Lean `v4.14.0` proofs guard core mathematical invariants and structural words.
- **Honest verification:** Improvements are gated against pre-registered SHA-256 predictions, matched-budget single-mechanism ablations, an isolated `bwrap --unshare-net` sandbox, and atomic rollback when any gate fails.

---

## Architecture & What It Does

```mermaid
flowchart LR
    Host["Host LLM / Captured Layer Tap<br/>(256-PC bf16, 512 B payload)"] -->|"read-only /dev/shm<br/>CRC-32 + barge-in flush"| Bus["PlatonicShmBus + Procrustes<br/>(localrsi/bus/)"]
    Bus --> Core["SolisCore (0.3808 MiB, fp32/c64)<br/>SU(2)/S² Cayley LLG + 3-band Delta Holography<br/>(g_kagome=0 default; n_phases=1 or 3)"]
    Core -->|"refined key + λ_L + phase_var"| Host
    Core <-->|"SurpriseGate (no self-report)<br/>AlphaEdit + Woodbury + Auto-Mitosis"| Sleep["Wake / Sleep Consolidation<br/>(localrsi/sleep/)"]
    Core <-->|"W01..W04 + bwrap + SPEC_LOCK"| Verify["Lean 4.14 Gate & CommitGate<br/>(lean/SolisInvariants/, localrsi/verify/)"]
    Bus <-->|"1024-D → 512-D Procrustes<br/>(6.5169 MiB)"| JEPA["ShortHopWorldModel<br/>(localrsi/bus/jepa_bridge.py)"]
```

### Core Components

| Module | Role |
|---|---|
| **Arcuate `/dev/shm` Platonic Bus** ([platonic_shm.py](localrsi/bus/platonic_shm.py), [procrustes.py](localrsi/bus/procrustes.py)) | Byte-exact lock-free shared-memory ring (`magic = 0x504C41545F544150`, 64 B header, 576 B slots, 512 B `bf16` payload, CRC-32 verification, barge-in flush) plus `float64`-solved orthogonal Procrustes charts. |
| **`SolisCore` Key Refiner** ([core.py](localrsi/solis/core.py), [spinor_llg.py](localrsi/solis/spinor_llg.py), [holographic_field.py](localrsi/solis/holographic_field.py), [kagome_coupling.py](localrsi/solis/kagome_coupling.py)) | Exact cancellation-free residual `SU(2)` Cayley spinor lift matching `SO(3)` Hopf projection (`||s|| = 1` within `< 1e-6` at `K = 64`), tunable precession (`γ`), Gilbert damping (`α`, optional non-negative `alpha_schedule` = `"constant"`, `"annealed"`, `"linear_ramp"`, `"cosine_ramp"`), 3-band error-correcting delta-rule complex holographic memory with SVD rank pruning, and batched polyphase uncertainty (`n_phases = 3` at `0, 2π/3, 4π/3`, zero extra parameters). `3-J` frustrated kagome coupling is **opt-in** (`g_kagome = 0.0` default; use `SolisCoreConfig.for_kagome_csp()` for spatial CSP tasks). |
| **Wake / Sleep Consolidation & Auto-Mitosis** ([surprise_gate.py](localrsi/sleep/surprise_gate.py), [woodbury_imprint.py](localrsi/sleep/woodbury_imprint.py), [mitosis.py](localrsi/sleep/mitosis.py)) | `SurpriseGate` admits external/verifier shocks and unconditionally rejects `WORKER_SELF_REPORT`. `SleepConsolidator` writes slow-band updates in `complex128` via AlphaEdit + Woodbury nullspace projection with atomic rollback. `AutoMitosisConsolidator` spawns routed `complex64 [128, 128]` (`0.125 MiB`) daughter channels at `50%` free nullspace utilization (`56` episodes with `28` anchors), verifying exact `0.0` Step-0 diff on every spawn. |
| **Formal Proofs & Safety Gates** ([lean/SolisInvariants/](lean/SolisInvariants/README.md), [lean_gate.py](localrsi/verify/lean_gate.py), [sandbox_runner.py](localrsi/verify/sandbox_runner.py), [commit_gate.py](localrsi/verify/commit_gate.py), [active_play.py](localrsi/dream/active_play.py)) | Self-contained Lean `v4.14.0` (zero Mathlib, zero `sorry`/`admit`) verifying unit-sphere preservation, Jeffreys contraction, nullspace mitosis, and cross-domain structural words `W01–W04`. Anti-vacuity is enforced via immutable SHA-256 [SPEC_LOCK.json](lean/SolisInvariants/SPEC_LOCK.json), concrete exact-rational (`SolisRat`) witnesses & counterexamples, `#print axioms` checks, `bwrap --unshare-net` execution, and atomic rollback on any failure. |
| **Multimodal Short-Hop World Model** ([jepa_bridge.py](localrsi/bus/jepa_bridge.py)) | `1024-D → 512-D` Procrustes JEPA bridge (`weights_only=True` artifact round-trip) with a batched `512-D` latent planner (`6.5169 MiB` total). |
| **Household Ownership CLI, Daemon & Sleep Loop** ([identity.py](localrsi/solis/identity.py), [solisd.py](localrsi/daemon/solisd.py), [sleep_runner.py](localrsi/sleep/sleep_runner.py), [demo.py](localrsi/solis/demo.py)) | Local-first `solis` command (`demo`, `daemon`, `sleep --once`, `identify`, `inspect`, `correct`, `export`, `forget`, `rollback`) managing read-only `/dev/shm` polling, atomic bounded inbox queueing, opt-in Unix retrieval socket, unattended verified sleep commits with plain-English changelogs, oblique nullspace forget, and exact rollback. |

---

## Scientific Framing & Citation

In *Plato's Key*, Cheng et al. showed how to map hidden states between frozen language models using orthogonal Procrustes alignment and a single scale factor. [Solis’s alignment code](localrsi/bus/procrustes.py) fits that mapping from paired examples. [Arcuate’s shared-memory interface](localrsi/bus/platonic_shm.py) carries each key as 256 bfloat16 values (512 bytes). Solis then applies its own [key refinement and memory algorithms](localrsi/solis/core.py).

LLG precession/damping, frustrated `3-J` kagome coupling, and delta-rule holographic memory are treated strictly as **testable computational priors** for `LocalRSI`—**never** as literal claims that biological brains run magnetic spin precession.

As a clean biological parallel for Solis's two-timescale split (fast spinor state evolution coupled through a slow, diffuse holographic field), see:

> Kozachkov, L., Kastanenka, K. V., & Krotov, D. (2023). *Building transformers from neurons and astrocytes*. Proceedings of the National Academy of Sciences (PNAS).

See [RESEARCH-MASTER-20261224.md](RESEARCH-MASTER-20261224.md) for the full research ledger, including the Phase 7 citation additions and triage log (adopted, opt-in, and deferred/rejected works).

---

## Verified Empirical Results

All Phase 5 and Phase 5b experiments used **real captured `Qwen4-35B-A3B` activations** (`teacher_rollouts_t2_df2.bin`, `284` sequences, layers `[19, 23, 27, 31, 35]`, `n_embd = 2048`) and real `Qwen3-1.7B` Layer-23 cross-model OOD states—with **no silent synthetic fallback**. Predictions were SHA-256 locked before execution and logged with zero post-hoc retuning. See [SOLIS_PHASE5_LIVE_REPORT.md](SOLIS_PHASE5_LIVE_REPORT.md) for full details.

### Footprint, Latency & Verification Health

| Metric | Verified Value | Source |
|---|---:|---|
| Base `SolisCore` (`256-D`) footprint | **`0.3808 MiB`** (`<< 50 MiB`) | `regression_battery` |
| `K = 8` CPU latency (`p50` / `p95` / `p99`) | **`0.359 ms`** / `0.363 ms` / `0.364 ms` | [phase5-live-arcuate.json](results/experiments/phase5-live-arcuate.json) |
| GPU 0 VRAM delta during CPU `/dev/shm` tap | **`+0.00 MiB`** | [phase5-live-arcuate.json](results/experiments/phase5-live-arcuate.json) |
| `K = 8` analytical FLOPs (`g_kagome = 0.0` vs `0.02`) | **`1,089,536`** vs `1,280,048` (**−14.9%**) | `SolisCore.budget_summary()` |
| `K = 64` Cayley unit-sphere max error | **`2.98e-07`** (`< 1e-6`) | `regression_battery` |
| Lean `v4.14.0` build (`lake build`) | **0 errors, 0 warnings, 0 `sorry`** | [lean/SolisInvariants/](lean/SolisInvariants/README.md) |
| Regression battery | **7/7 PASS** in `0.1211 s` | `.venv/bin/python -m benchmarks.regression_battery` |
| Full test suite (`pytest -v tests/`, CPU + CUDA) | **125/125 PASS** | `tests/` |
| Offline 1-command `solis demo` | **PASS** in `0.745 s` (`5.33×` OOD ratio, `2.94e-08` forget rel norm, `0.0` rollback diff) | `.venv/bin/solis demo` |
| Household 6–8 GB offline readiness verifier | **8/8 gates PASS** | [phase4-household-replication.json](results/experiments/phase4-household-replication.json) |

### 1. Real `Qwen4-35B-A3B` Phase-Degraded Retrieval (5-Axis Matched-Budget Ablation)

Receipt: [phase5-live-arcuate.json](results/experiments/phase5-live-arcuate.json) (`7/7` pre-registered predictions PASS; synthetic benchmark reference: **`98.61%`** top-1 in [phase12-ablation-matrix.json](results/experiments/phase12-ablation-matrix.json) — see [Scope Erratum (2026-12-25)](#scope-erratum-2026-12-25)).

| Arm | `K=1` | `K=8` | `K=16` | `K=16` cos | Dark Rescue |
|---|---:|---:|---:|---:|---:|
| **`polyphase_n3` (`n_phases=3`)** | 59.7% | 71.5% | **81.2%** | 0.3775 | **61.6%** |
| **`full_solis` (`n_phases=1`)** | 59.7% | 72.2% | **79.2%** | 0.3726 | **58.1%** |
| `no_damping` (`α=0`) | 60.4% | 72.2% | 77.8% | 0.3524 | 55.5% |
| `static_procrustes` | 57.6% | 57.6% | 57.6% | 0.2533 | 0.0% |
| `flat_euclidean_ln` | 58.3% | 58.3% | 56.2% | 0.2320 | 25.6% |
| `matched_mlp` (`0.56%` param gap) | 59.0% | 56.2% | 49.3% | 0.4427 | 14.1% |
| `no_precession` (`γ=0`) | 56.9% | 52.8% | 44.4% | 0.2417 | 2.0% |

### 2. Real `Qwen4-35B-A3B` Polyphase Uncertainty (`n_phases = 3`, Zero Extra Parameters)

Receipt: [phase5-live-polyphase.json](results/experiments/phase5-live-polyphase.json) (`4/4` PASS).

| Bucket | `n` | `var_k8` | `var_k16` | Ratio vs ID (`K=16`) | AUROC vs ID (`K=16`) | `λ_L` (`K=16`) |
|---|---:|---:|---:|---:|---:|---:|
| `high_conf_id` (`p1 ≥ 0.98`) | 48 | 0.0399 | **0.0319** | 1.00× | — | `-0.9076` |
| `ambiguous_qwen4` (`p1 ≤ 0.45`) | 64 | 0.0627 | **0.0750** | **2.35×** | **1.0000** | `-0.4615` |
| `ood_unseen_qwen4` | 64 | 0.0656 | **0.0834** | **2.62×** | **1.0000** | `-0.4551` |
| `ood_scrambled_qwen4` | 64 | 0.0754 | **0.1026** | **3.22×** | **1.0000** | `-0.4286` |
| `ood_cross_model_qwen3` | 64 | 0.0796 | **0.1114** | **3.49×** | **1.0000** | `-0.4174` |

### 3. High-Load Correlated Continual Memory Stress (`Auto-Mitosis` vs Baselines)

Receipt: [phase5b-mitosis-capacity.json](results/experiments/phase5b-mitosis-capacity.json) (SHA-256 `b6db5556…bf850`, **`5/5` PASS**; Phase 5 single-channel baseline: [phase5-memory-capacity.json](results/experiments/phase5-memory-capacity.json)).

| Load `N` | **Auto-Mitosis** Top-1 / **Anchor Ret** / Ch / MiB | Single-Ch Top-1 / **Anchor Ret** | Hebbian Top-1 / **Anchor Ret** | MLP Top-1 / **Anchor Ret** | Step-0 Diff | Forget `AM` (`rel_norm` / `sib_cos`) |
|---:|---:|---:|---:|---:|---:|---:|
| **32** | **100.0% / 100.00%** / 1 / 0.564 | 100.0% / 100.00% | 100.0% / 41.61% | 100.0% / 16.51% | `0.0` | `2.14e-07` / `0.9939` |
| **64** | **100.0% / 100.00%** / 2 / 0.721 | 100.0% / 100.00% | 100.0% / 10.28% | 100.0% / 13.12% | `0.0` | `2.51e-07` / `0.9956` |
| **128** | **100.0% / 100.00%** / 3 / 0.908 | 95.3% / 47.91% | 97.7% / 0.00% | 96.9% / 16.00% | `0.0` | `2.5e-07` / `0.9978` |
| **256** | **100.0% / 100.00%** / 5 / **1.283** | 94.9% / 4.51% | 85.9% / 0.00% | 96.1% / 14.39% | `0.0` | `2.5e-07` / `0.9989` |

### 4. `g_kagome` Probation & Annealed Damping `α(k)`

- **`g_kagome` verdict — `KEEP_OPT_IN_ONLY`** ([phase5-alpha-kagome-probation.json](results/experiments/phase5-alpha-kagome-probation.json), `1/4` PASS):
  - Flat `95.8%` top-1 across all `g_kagome ∈ {0.0, 0.02, 0.1, 0.25, 0.5}` on real `Qwen4-35B` retrieval (`Δ = +0.00 pp`) → **defaulted to `0.0`**.
  - On frustrated `3×7` 120° 3-sublattice kagome CSP (`ground E = -63.00`, `init E = -27.09`), `g_kagome = 0.5` drops energy to **`-59.66`** (`90.7%` gap closed) and lifts corrupted-site cosine from **`-0.0046` → `+0.4803`**.
- **Annealed damping `α(k)`** ([phase5b-annealed-alpha.json](results/experiments/phase5b-annealed-alpha.json), SHA-256 `dbe79763…17a7d0`, **`2/4` PASS**):
  - At `amp = 1.4, K = 32`, `annealed` (`0.0` for steps `0..19`, cosine ramp to `1.0` for steps `20..31`) achieved **`54.2%`** escape top-1 vs **`37.5%`** (`α = 1.0`) and **`50.0%`** (`α = 0.0`), while preserving `α(k) ≥ 0.0` and `max_norm_error = 4.77e-07 < 1e-6`.
  - Final step residual was *higher* (`2.937e-03` vs `9.709e-04` for `α = 0.0` and `2.776e-04` for `α = 1.0`), failing `AA3` and `AA4` honestly.

### 5. Structural Transfer, Continual-ARC & Self-Growth

- **Structural transfer (`W01–W03`):** `100.00%` vs `frozen 31.94%`, `surface_patch 11.11%` ([phase2-structural-transfer.json](results/experiments/phase2-structural-transfer.json); [Scope Erratum (2026-12-25)](#scope-erratum-2026-12-25)).
- **TA01 written correction:** `100.00%` accuracy / `99.99998%` retention vs matched MLP `57.79686%` retention ([phase2-ta01-transfer.json](results/experiments/phase2-ta01-transfer.json)).
- **Continual-ARC:** `100.00%` final / `0.00%` forgetting vs matched MLP online SGD `25.00%` final / `100.00%` forgetting ([phase2-continual-arc.json](results/experiments/phase2-continual-arc.json); [Scope Erratum (2026-12-25)](#scope-erratum-2026-12-25)).
- **Self-growth & rollback:** Promoted `W01–W04` in `bwrap` + Lean 4; rejected fake Lean word `W99` and adversarial corruptions with `rollback_exact_max_diff = 0.0` ([phase3-growth-gate.json](results/experiments/phase3-growth-gate.json)).
- **Short-Hop JEPA bridge (`1024-D → 512-D`):** `heldout_cka = 0.999959`, `heldout_cosine = 0.999854`, 3-hop exact planning success `1.0` in `6.5169 MiB` ([phase4-household-replication.json](results/experiments/phase4-household-replication.json)).

### 6. Phase 6 Living Loop — Noisy Multi-Channel Routing, `solisd` & Unattended Sleep

Receipt: [phase6-noisy-routing.json](results/experiments/phase6-noisy-routing.json) (`tap_mode = "replayed_real"`, SHA-256 `165f69f2…f793482`, **`2/4` PASS**; see [SOLIS_PHASE6_REPORT.md](SOLIS_PHASE6_REPORT.md)).

- Under Hopf phase twist (`phase_bias = 1.0, phase_sigma = 0.55`) + Gaussian noise (`0.35`) on real `Qwen4-35B-A3B` Layer-23 episodes (`N = 64, 128, 256`), single-channel `Re(k^H q)` argmax already hit **`100.0%`** routing accuracy (so `NR1`/`NR2` failed honestly; `top2_polyphase` flipped 1 near-duplicate at `N = 256` to `99.6%`). Iterative `SolisCore` `polyphase_n3` refinement boosted mean cosine from **`0.39–0.41` → `0.66–0.69` (`+0.27`)** with **`100.0000%` anchor retention**, **`0.0` Step-0 diff**, **`+0.00 MiB` GPU 0 delta**, and `top2_polyphase` CPU `p50 = 6.93–7.08 ms`.
- Oblique nullspace projection inside `AutoMitosisConsolidator.forget_episode()` preserves correlated real `Qwen4-35B` siblings to machine precision while deleting the target (`rel_norm ~ 3.5e-07`, `rollback_exact_max_diff = 0.0`).

### 7. Phase 7 Geometry Unification & Verdicts

Full receipts in [SOLIS_PHASE7_REPORT.md](SOLIS_PHASE7_REPORT.md) and citations in [RESEARCH-MASTER-20261224.md](RESEARCH-MASTER-20261224.md) (**`11/12` pre-registered PASS**, zero post-hoc retuning; `Phase7Candidates.lean` verified with zero `sorry`/custom axioms):

| Candidate | Verdict | Key Real `Qwen4-35B-A3B` Finding |
|---|---|---|
| **`Rank2CayleyContextSpinor` (`\|m_t>`)** | **`ADOPT_DEFAULT`** | **`+39.0 pp` mean-turn / `100.0%` Turn-8** on 8-turn streams (`32.6% → 71.6%` mean, `43.8% → 100.0%` Turn-8) at **`18 µs/turn`**, `norm_err = 3.58e-07`; wired into `solisd` by default with barge-in reset. |
| **Coherence Capital + `solis ingest`** | **`KEEP_OPT_IN_ONLY`** | `1×` vs `1e6×` drift `3.897e-16`, `0.0` anchor drift, `p50 = 0.0916 ms`; `87.5% / 0.5942` vs unaligned `24.2% / 0.2313` vs direct Procrustes `99.2% / 0.5427`. |
| **`BoundedFastWeightOperator` (`‖A‖_op ≤ 1`)** | **`KEEP_OPT_IN_ONLY`** | `‖A‖_op ≤ 1.00000` formally proved; `s=1.0` erases many-to-one early keys (`14.6%` vs `AutoMitosis` `100.0%`) and hits `0.00%` retention at `N=128/256`. |
| **Von Mises Bessel `K_{ab}` coupling** | **`CUT`** | `BC1` FAIL at critical pitchfork boundary `c*r = 4.0` (`K = 1.27e-01`); adds ODE complexity without beating hard-threshold routing. |

---

## Honest Limitations, Failed Predictions & Scope Boundaries

1. **Not a standalone LLM or completed AGI/RSI system.** Solis Core is a compact geometric memory, key-refinement, world-model, and formal-verification module intended to augment a host language model.
2. **Clean cross-layer transfer does not need iterative refinement.** On undegraded `Qwen4-35B` `L19 → Procrustes → L23`, static projection is already `99.3%` top-1. Iterative LLG refinement earns its compute on degraded / phase-twisted / dark-memory cues.
3. **Polyphase `AUROC = 1.0000` is an imprinted-attractor signal, not zero-shot calibration.** In Exp 2, `high_conf_id` states were imprinted into `SolisCore` while the comparison buckets were not. It reliably detects off-attractor / out-of-memory queries, not raw logit entropy on unseen in-distribution facts.
4. **Live `/dev/shm` tap was offline during Phase 5.** `/dev/shm/strata_platonic_tap` was absent when Phase 5 ran, so real captured `Qwen4-35B-A3B` frames were replayed over an isolated temporary `/dev/shm` ring. Passing `--require-live` fails closed with exit code `2` and zero synthetic fallback.
5. **Single-channel `ℂ¹²⁸` rank ceiling & routing assumption.** One `ℂ¹²⁸` channel saturates past ~`100` free nullspace dims (`4.51%` anchor retention at `N = 256`). `AutoMitosisConsolidator` solves this (`100.00%` retention, `1.283 MiB`) via content-addressed max-key routing (`argmax_c max_j Re(k^H q)`); routing robustness under heavily corrupted or adversarial cross-channel queries has not yet been stress-tested.
6. **Annealed damping trade-off (`AA3` / `AA4` FAIL).** Turning damping up only during the final `12` steps (`k = 20..31`) starts active damped descent while spinors are still mid-orbit, raising instantaneous final step velocity (`2.937e-03`) above flat precession (`9.709e-04`). Testing a longer settle tail is open future work.
7. **`g_kagome` contributes `0.00 pp` on flat memory retrieval.** That is why it defaults to `0.0`. Only enable it via `for_kagome_csp()` when solving genuinely spatially-coupled / frustrated multi-constraint problems.
8. **Small formal vocabulary (`W01–W04`).** Cross-domain structural distillation currently covers four algebraic theorems (`W01–W04`). Scaling formal synthesis to broader open-ended domains remains research work.
9. **Earlier failed predictions remain logged on record.** In addition to Phase 5 (`12/20 PASS`, `8/20 FAIL`) and Phase 5b (`7/9 PASS`, `2/9 FAIL`), the synthetic ablation matrix ([phase12-ablation-matrix.json](results/experiments/phase12-ablation-matrix.json); [Scope Erratum (2026-12-25)](#scope-erratum-2026-12-25)) records `12/15 PASS`, `3/15 FAIL` (including `P4_kagome` identical to 4 decimals and `alpha = 0` showing weak negative `λ_L` under state-dependent holographic feedback).

### Scope Erratum (2026-12-25)

Following external audit (`D1`), the historical rows linked above remain unmodified so published SHA-256 digests stay reproducible, with the following scope clarifications:

- **Continual-ARC** ([continual_arc_runner.py](benchmarks/continual_arc_runner.py), [phase2-continual-arc.json](results/experiments/phase2-continual-arc.json)): The four-task Continual-ARC benchmark measures four-way associative retention of correlated cues under noise (grid transforms currently check shape only). Exact output-grid ARC solving requires a separate evaluation.
- **`W01–W03` structural transfer** ([structural_transfer_bench.py](benchmarks/structural_transfer_bench.py), [phase2-structural-transfer.json](results/experiments/phase2-structural-transfer.json)): Measures invariance to controlled transformations on perturbed trajectories.
- **Ablation matrix glossary** ([ablation_matrix_bench.py](benchmarks/ablation_matrix_bench.py), [phase12-ablation-matrix.json](results/experiments/phase12-ablation-matrix.json)): The historical MLP comparator uses Adam (`torch.optim.Adam`) under a legacy SGD label, and the reversed sweep reverses system order rather than task order. Both labels are preserved with this glossary note so historical digests stay reproducible.

---

## Quick Start

### Install

```bash
# Offline-friendly household setup (venv + bwrap/Lean checks + 8-gate verifier)
./scripts/install_household.sh

# Or editable dev install into an existing venv
python3 -m venv --system-site-packages .venv
.venv/bin/pip install --no-build-isolation -e ".[dev]"
```

Optional dependencies for full verification:
- **Lean `v4.14.0`** (`~/.elan/bin/lean`, zero Mathlib required)
- **Bubblewrap** (`/usr/bin/bwrap`) for isolated sandboxed execution (falls back to `subprocess_rlimit` if absent)

### Verify

```bash
# 1. Lean 4 formal invariants (0 errors, 0 warnings, 0 sorry)
(cd lean/SolisInvariants && PATH="$HOME/.elan/bin:$PATH" lake build)

# 2. Fast (<5s) dev regression battery (reports Lean proof build as SKIPPED / UNVERIFIED; fails if SPEC_LOCK.json missing)
.venv/bin/python -m benchmarks.regression_battery

# 2b. Release regression battery (requires SPEC_LOCK.json + verified Lean proof build & .olean artifacts)
.venv/bin/python -m benchmarks.regression_battery --release

# 3. Full test suite (125/125 tests across CPU & CUDA if available)
.venv/bin/pytest -v tests/

# 4. Strict live-only Arcuate /dev/shm tap (exits code 2 if ring absent; no fallback)
.venv/bin/python benchmarks/live_arcuate_bench.py --require-live --shm-name strata_platonic_tap
```

### Python API

```python
import torch
from localrsi.sleep import AutoMitosisConsolidator, ShockSource, SurpriseEvent
from localrsi.solis import SolisCore, SolisCoreConfig

# Default memory/retrieval mode: g_kagome=0.0, fp32/complex64, 0.3808 MiB
core = SolisCore(SolisCoreConfig(platonic_dim=256, n_phases=3))
memories = torch.randn(16, 256, dtype=torch.float32)
core.imprint_memories(memories, passes=8)

# Polyphase key refinement returns refined_key, Lyapunov trace, and cross-phase variance
res = core.refine_key(memories[0], num_steps=16, track_lyapunov=True)
print(res.mean_phase_variance, res.trace.overall_max_norm_error)

# Optional non-negative annealed damping schedule (explore then lock)
res_ann = core.refine_key(
    memories[0],
    num_steps=32,
    alpha_override=1.0,
    alpha_min_override=0.0,
    alpha_schedule_override="annealed",
)

# Opt-in frustrated 3-J kagome CSP mode
csp_core = SolisCore(SolisCoreConfig.for_kagome_csp(g_kagome=0.5))

# Auto-mitosis consolidation scaling past single-channel C^128 rank limits
am = AutoMitosisConsolidator(core=core, utilization_threshold=0.50)
am.register_protected_keys(memories[:8])
am.online_wake_step(
    SurpriseEvent(
        event_id="ep-1",
        source=ShockSource.VERIFIER_FAILURE,
        key=memories[8],
        expected_value=memories[9],
    )
)
am.consolidate_sleep()
```

### Household CLI (`solis`)

```bash
# 1-command offline end-to-end demo (< 1s)
solis demo

# Read-only persistent /dev/shm daemon (opt-in Unix retrieval socket)
solis daemon --shm-name strata_platonic_tap --state-dir .solis_state --read-only
solis daemon --shm-name strata_platonic_tap --state-dir .solis_state --read-only --retrieval-socket /tmp/solis.sock

# Unattended offline sleep cycle (CommitGate + Lean SPEC_LOCK + Markdown changelog)
solis sleep --once --state-dir .solis_state

# Household memory ownership controls
solis --state-dir .solis_state identify
solis --state-dir .solis_state inspect
solis --state-dir .solis_state correct --id <memory_id> --value-json new_value.json --reason "updated fact"
solis --state-dir .solis_state export --out backup.json
solis --state-dir .solis_state forget <memory_id>
solis --state-dir .solis_state rollback <commit_id>
```

### Sidecar Mode (No `/dev/shm` Tap Required)

`solis daemon` also works standalone on CPU without a live `/dev/shm` tap—answering plain `text` or `256-D` `vector` queries with pre-ranking `domain` filtering, cross-process `flock` safety (`.solis.lock` / `.daemon.lock`), live `ledger.json` hot-reload after `solis forget` or `solis sleep --once`, and `SO_PEERCRED` UID checks over `0600` Unix sockets.

See the zero-dependency stdlib-only client example in [examples/sidecar_client/README.md](examples/sidecar_client/README.md) ([solis_sidecar_client.py](examples/sidecar_client/solis_sidecar_client.py)) for a drop-in fail-open (`15 ms` shared deadline), `off`/`shadow`/`assist` integration with prompt-injection-safe `[Solis Associative Memory]` formatting and privacy-preserving `solis_shadow.jsonl` telemetry.

---

## Repository Layout

| Path | Contents |
|---|---|
| [localrsi/solis/](localrsi/solis/) | `SolisCore`, `SU(2)`/`SO(3)` Cayley LLG, multi-scale delta-rule holography, opt-in kagome coupling, structural vocabulary (`W01–W04`), `solis` household CLI. |
| [localrsi/bus/](localrsi/bus/) | Arcuate `/dev/shm` Platonic ring, `float64` Procrustes charts, and Short-Hop JEPA `1024-D → 512-D` world model. |
| [localrsi/daemon/](localrsi/daemon/) | Persistent CPU-only read-only `solisd` daemon, bounded atomic `InboxStore`, and opt-in Unix retrieval socket. |
| [localrsi/sleep/](localrsi/sleep/) | `SurpriseGate`, `SleepConsolidator` (AlphaEdit + Woodbury), `MitosisManager`, `AutoMitosisConsolidator`, and `SleepRunner`. |
| [localrsi/verify/](localrsi/verify/) | `LeanGate` (`SPEC_LOCK.json` + `#print axioms`), `bwrap` `SandboxRunner`, and `CommitGate` atomic rollback. |
| [localrsi/dream/](localrsi/dream/) | `ActivePlayEngine` for structural word discovery & verified promotion. |
| [lean/SolisInvariants/](lean/SolisInvariants/README.md) | Lean `v4.14.0` formal proofs (`UnitSphere`, `JeffreysContraction`, `StructuralWords`, `NullspaceMitosis`) and immutable `SPEC_LOCK.json`. |
| [benchmarks/](benchmarks/) | Pre-registered ablation, real `Qwen4-35B` tap, polyphase, capacity stress, annealed `α(k)`, transfer, Continual-ARC, and fast regression battery. |
| [tests/](tests/) | 125 CPU/CUDA tests including Lean anti-vacuity planted-error mutation tests. |
| [results/experiments/](results/experiments/) | JSON receipts for all experiments with SHA-256 pre-registration hashes (plus untouched baseline logs in `results/baseline/`). |
| [profiles/](profiles/), [scripts/](scripts/), [colab/](colab/) | Household `6–8 GB` VRAM profile, offline installer/verifier, and 3 Colab notebooks. |

## Key Documents

- [MISSION.md](MISSION.md) — Founding mission and household commitments (immutable).
- [SOLIS_PHASE5_LIVE_REPORT.md](SOLIS_PHASE5_LIVE_REPORT.md) — Real `Qwen4-35B-A3B` validation and Phase 5b mitigations.
- [SOLIS_PHASE6_REPORT.md](SOLIS_PHASE6_REPORT.md) — Phase 6 living loop (noisy routing, `solisd`, unattended sleep, `solis demo`).
- [SOLIS_PHASE7_REPORT.md](SOLIS_PHASE7_REPORT.md) — Phase 7 geometry unification (`Phase7Candidates.lean`, `Rank2CayleyContextSpinor`, verdicts).
- [solis_core_localrsi_handoff.md](solis_core_localrsi_handoff.md) — Original architectural handoff specification (immutable).
- [RESEARCH-MASTER-20261224.md](RESEARCH-MASTER-20261224.md) — Full research ledger including Phase 7 citation additions & triage log.

## License

Licensed under the **Apache License, Version 2.0** (`Copyright 2026 Michael Rainwater`). See [LICENSE](LICENSE) and [NOTICE](NOTICE) for full terms and attribution.
