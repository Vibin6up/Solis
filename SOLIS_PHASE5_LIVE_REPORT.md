# Solis Core — Phase 5 Live-Curve Report (`solis-phase5-live-curve`)

- **Branch:** `solis-phase5-live-curve` (from `main` @ `3f2018e`)
- **Date:** 2026-12-25
- **Real data sources (zero synthetic Gaussian fallback):**
  - `Qwen4-35B-A3B` real captured rollout activations: `/home/superman66c/Desktop/6upLabs/Building/Qwen4-LoopD/data/teacher_rollouts_t2_df2.bin` (`284` sequences, layers `[19, 23, 27, 31, 35]`, `n_embd = 2048`, `top_k = 32`).
  - `Qwen3-1.7B` real Layer-23 cross-model OOD states: `/home/superman66c/Desktop/6upLabs/Building/RealTime-Speech/results/sprint5_platonic/brain_qwen3_states.pt`.
- **Live `/dev/shm` tap status:** `/dev/shm/strata_platonic_tap` was absent (`segment_absent`). No live Seppia/Strata/Hermes service or GPU power cap was touched. Real `Qwen4-35B-A3B` `256-PC` frames were replayed over an isolated temporary `/dev/shm` ring (`+0.00 MiB` GPU 0 VRAM delta, CPU-only `SolisCore`).
- **To run strictly against a live ring** (exits code `2` with no fallback if absent):
  ```bash
  .venv/bin/python benchmarks/live_arcuate_bench.py --require-live --shm-name strata_platonic_tap
  ```
- **Immutable anchors:** `MISSION.md`, `RESEARCH-MASTER-20261224.md`, `solis_core_localrsi_handoff.md`, `results/baseline/`, and `lean/SolisInvariants/SPEC_LOCK.json` — **0 bytes altered**.

---

## 1. Pre-Registered Prediction Summary: **12/20 PASS, 8/20 FAIL** (Zero Post-Hoc Retuning)

| Experiment | Receipt | SHA-256 | Passed |
|---|---|---|---|
| **Exp 1 — Live Arcuate Tap & 5-Axis Ablation** | [phase5-live-arcuate.json](results/experiments/phase5-live-arcuate.json) | `9a0075ac…11a78f32` | **7 / 7** |
| **Exp 2 — Real Polyphase (`n_phases=3`) Uncertainty** | [phase5-live-polyphase.json](results/experiments/phase5-live-polyphase.json) | `7d1193b2…a4789b` | **4 / 4** |
| **Exp 3 — High-Load Continual Memory Stress** | [phase5-memory-capacity.json](results/experiments/phase5-memory-capacity.json) | `49c76156…7fa9f1` | **0 / 5** |
| **Exp 4 — Harsh `α` & `g_kagome` Probation** | [phase5-alpha-kagome-probation.json](results/experiments/phase5-alpha-kagome-probation.json) | `9ab03495…31535b8` | **1 / 4** |

---

## 2. Experiment Results & Real-vs-Synthetic Deltas

### Exp 1 — Arcuate `/dev/shm` Wire + Real `Qwen4-35B` Cross-Layer Retrieval (`7/7 PASS`)
- **Wire / latency / VRAM:** `magic = 0x504c41545f544150`, `CRC-32 = 100.0%`, `barge_in = True`, CPU `K=8` **`p50 = 0.359 ms`** / `p95 = 0.363 ms` / `p99 = 0.364 ms`, **`gpu0_delta = +0.00 MiB`**.
- **Regime A (pure `L19 → Procrustes → L23`, zero synthetic twist):** already **`99.3%`** top-1 across all arms (`flat_euclidean_ln` `100.0%` at `K=16`, `matched_mlp cos = 0.8104` vs `full_solis 0.5051`). Clean cross-layer Procrustes transfer does not need iterative key refinement.
- **Regime B (`L19 → L23` + Hopf phase-degraded dark cue, `K=1 → K=8 → K=16`):**

| Arm | `K=1` | `K=8` | `K=16` | `K=16` cos | Dark Rescue |
|---|---:|---:|---:|---:|---:|
| **`polyphase_n3` (`n_phases=3`)** | 59.7% | 71.5% | **81.2%** | 0.3775 | **61.6%** |
| **`full_solis` (`n_phases=1`)** | 59.7% | 72.2% | **79.2%** | 0.3726 | **58.1%** |
| `no_damping` (`α=0`) | 60.4% | 72.2% | 77.8% | 0.3524 | 55.5% |
| `static_procrustes` | 57.6% | 57.6% | 57.6% | 0.2533 | 0.0% |
| `flat_euclidean_ln` | 58.3% | 58.3% | 56.2% | 0.2320 | 25.6% |
| `matched_mlp` (`0.56%` gap) | 59.0% | 56.2% | 49.3% | 0.4427 | 14.1% |
| `no_precession` (`γ=0`) | 56.9% | 52.8% | 44.4% | 0.2417 | 2.0% |

> **Real-vs-synthetic delta:** Real `Qwen4-35B` dark-memory rescue drops from **`98.61%`** (synthetic clustered manifold) to **`79.2%` (`full_solis`) / `81.2%` (`polyphase_n3`)** — yet the mechanism hierarchy holds cleanly: precession (`γ`) + SU(2)/S² Cayley + delta-rule holography beat `γ=0` by **`+34.7 pp`**, `matched_mlp` by **`+29.9 pp`**, `flat_euclidean_ln` by **`+22.9 pp`**, and `static_procrustes` by **`+21.5 pp`**.

### Exp 2 — Real `Qwen4-35B` Polyphase (`n_phases=3`) Uncertainty (`4/4 PASS`)
| Bucket | `n` | `var_k8` | `var_k16` | Ratio vs ID (`K=16`) | AUROC vs ID (`K=16`) | `λ_L` (`K=16`) |
|---|---:|---:|---:|---:|---:|---:|
| `high_conf_id` (`p1 ≥ 0.98`) | 48 | 0.0399 | **0.0319** | 1.00× | — | `-0.9076` |
| `ambiguous_qwen4` (`p1 ≤ 0.45`) | 64 | 0.0627 | **0.0750** | **2.35×** | **1.0000** | `-0.4615` |
| `ood_unseen_qwen4` | 64 | 0.0656 | **0.0834** | **2.62×** | **1.0000** | `-0.4551` |
| `ood_scrambled_qwen4` | 64 | 0.0754 | **0.1026** | **3.22×** | **1.0000** | `-0.4286` |
| `ood_cross_model_qwen3` | 64 | 0.0796 | **0.1114** | **3.49×** | **1.0000** | `-0.4174` |

> **Honest caveat:** `high_conf_id` states were imprinted into `SolisCore` while the four comparison buckets were not. Thus `AUROC = 1.0000` measures **imprinted-attractor membership**, not raw zero-shot logit entropy separation on unseen in-distribution facts.

### Exp 3 — Real `Qwen4-35B` High-Load Continual Memory Stress (`0/5 PASS` — Honest Failure Analysis)
Real `L23` pairwise cosine stats: `mean = -0.0032`, `p90 = 0.0771`, `max = 0.9460`.

| Load `N` | Solis Top-1 / **Anchor Ret** | Hebbian Top-1 / **Anchor Ret** | Matched MLP Top-1 / **Anchor Ret** | Forget (`tgt_cos` / `sib_cos`) |
|---:|---:|---:|---:|---:|
| **32** | 100.0% / **100.00%** | 100.0% / **41.61%** | 100.0% / **16.51%** | `5.27e-01` / `0.9939` |
| **64** | 100.0% / **100.00%** | 100.0% / **10.28%** | 100.0% / **13.12%** | `3.12e-01` / `0.9949` |
| **128** (`156 > 128`) | 95.3% / **47.91%** | 97.7% / **0.00%** | 96.9% / **16.00%** | `3.9e-01` / `0.9949` |
| **256** (`2×` overcap) | 94.9% / **4.51%** | 85.9% / **0.00%** | 96.1% / **14.39%** | `2.0e-01` / `0.9950` |

Why all 5 strict pre-registered predictions failed (and what actually happened):
- **`C1` / `C2`:** Tied at `100.0%` episode top-1 (strict `>` failed), **but Solis dominated anchor retention** (`100.00%` vs Hebbian `41.61% / 10.28%` and MLP `16.51% / 13.12%`).
- **`C3`:** At `N=128` (`128 + 28 = 156 > 128`), Solis preserved **`47.91%`** anchor retention vs Hebbian **`0.00%`** and MLP **`16.00%`**, but slightly trailed Hebbian/MLP on episode top-1 (`95.3%` vs `97.7% / 96.9%`).
- **`C4`:** Solis stayed at `94.9%` episode top-1 at `N=256` (didn't fall below `90%`), while **anchor retention** collapsed to `4.51%` — the real capacity cliff in `ℂ¹²⁸` shows up in **anchor retention**, not episode argmax!
- **`C5`:** Subtracting `outer(F @ k_t, k_t^H)` leaves a `~1e-7` residual vector that, when L2-normalized inside `cosine_similarity`, reports arbitrary residual direction cosine (`0.527` / `0.312`) despite sibling cosine remaining **`0.9939 / 0.9949`**. Future forget checks should gate on **post-delete norm ratio** (`||F' k_t|| / ||F k_t|| < 1e-5`) rather than normalized cosine of a near-zero residual.

### Exp 4 — Harsh Perturbation (`α`) & `g_kagome` Probation (`1/4 PASS`)
- **Part A (`α` harsh kicks on real `Qwen4-35B`):**
  - `A1` & `A2` **FAIL**: Under extreme kicks (`amp = 1.4, 1.8`), `α = 0.0` scored **higher top-1** than `α = 1.0` (`amp=1.4, K=32`: `50.0%` vs `37.5%`). **However**, `α = 1.0` reduced final step residual by **`3.5×–3.9×`** (`2.78e-04` vs `9.71e-04` at `amp=1.4, K=32`, and `5.21e-05` vs `2.05e-04` at `amp=0.6, K=32`). Gilbert damping converges sharply into the nearest attractor basin (even a wrong basin under extreme kick), whereas conservative precession keeps sweeping.
- **Part B1 (`g_kagome` on real `Qwen4-35B` retrieval, `K=16`):** **`K1` FAIL** — `95.8%` top-1 flat across every `g_kagome ∈ {0.0, 0.02, 0.1, 0.25, 0.5}` (`Δ = +0.00 pp`).
- **Part B2 (`g_kagome` on frustrated `3×7` 120° kagome CSP, `ground E = -63.00`, `init E = -27.09`):** **`K2` PASS** — monotonic dramatic win:

| `g_kagome` | Energy `E` | Gap to Ground | Corrupted-Site Cosine |
|---:|---:|---:|---:|
| `0.00` | -27.09 | 35.91 | -0.0046 |
| `0.02` | -31.53 | 31.47 | +0.0369 |
| `0.10` | -44.54 | 18.46 | +0.1810 |
| `0.25` | -55.28 | 7.72 | +0.3451 |
| **`0.50`** | **-59.66** | **3.34** | **+0.4803** |

---

## 3. Go/Cut Verdict on `g_kagome`

> **Verdict: `KEEP_OPT_IN_ONLY`.**
> - **Do NOT enable `g_kagome` as a default hot-path cost for key refinement** (`Δ = +0.00 pp` on both synthetic and real `Qwen4-35B` retrieval).
> - **Do NOT delete `KagomeCoupling` from `SolisCore`** — on genuinely spatially-coupled frustrated 120° 3-sublattice constraint satisfaction (`K2`), it closed **`90.7%`** of the energy gap to ground state and boosted corrupted-site cosine from **`-0.0046` → `+0.4803`**. Keep it strictly opt-in (`g_kagome = 0.0` default for memory lookup, `g_kagome > 0` for multi-constraint / spatial CSP workloads).
