# Solis Core — Phase 7 Geometry Unification Report (`solis-phase7-geometry-unification`)

- **Branch:** `solis-phase7-geometry-unification` (from `solis-phase6-living-loop` @ `b9e668b`; `main` untouched at `92d7556`)
- **Date:** 2026-12-25
- **Real data sources (zero synthetic Gaussian fallback):**
  - `Qwen4-35B-A3B` real captured rollout activations (`teacher_rollouts_t2_df2.bin`, 284 sequences, layers `[19, 23, 27, 31, 35]`, `n_embd = 2048`).
  - `Qwen3-1.7B` real cross-model OOD states (`brain_qwen3_states.pt`).
  - Upstream **Fold-KV** explicitly excluded.
- **Hardware safety:** All Phase 7 benchmarks ran on CPU with **`+0.00 MiB` GPU 0 VRAM delta**. Live Seppia/Strata/Hermes services and 275 W GPU power cap untouched.
- **Immutable anchors (0 bytes altered):** `MISSION.md`, `solis_core_localrsi_handoff.md`, `results/baseline/`, `lean/SolisInvariants/SPEC_LOCK.json`, `UnitSphere.lean`, `JeffreysContraction.lean`, `StructuralWords.lean`, and `NullspaceMitosis.lean`. *(Phase 7 references were appended to `RESEARCH-MASTER-20261224.md` per user instruction without altering prior lines.)*

---

## 1. Pre-Registered Benchmark Summary & Verdicts: **11/12 PASS, 1/12 FAIL**

| Deliverable | Receipt | SHA-256 | Pre-Reg Score | Verdict |
|---|---|---|---|---|
| **D1 — Research Reference Additions** | [RESEARCH-MASTER-20261224.md](RESEARCH-MASTER-20261224.md) | — | 19/19 verbatim URLs | **COMPLETE** |
| **D2 — Coherence Capital + `solis ingest`** | [phase7-coherence-ingest.json](results/experiments/phase7-coherence-ingest.json) | `4d03b823…d17745` | **4 / 4** | **`KEEP_OPT_IN_ONLY`** |
| **D3 — Double-Projected Bounded-Norm Op** | [phase7-bounded-operator.json](results/experiments/phase7-bounded-operator.json) | `9df05f2c…0d7eb6` | **4 / 4** | **`KEEP_OPT_IN_ONLY`** |
| **D4a — Von Mises Bessel `K_{ab}` Coupling** | [phase7-bessel-context.json](results/experiments/phase7-bessel-context.json) | `ddcee9f9…83ec5` | **1 / 2** (`BC1` FAIL) | **`CUT`** |
| **D4b — `O(D)` Rank-2 `SO(D)` Context Spinor** | [phase7-bessel-context.json](results/experiments/phase7-bessel-context.json) | `ddcee9f9…83ec5` | **2 / 2** | **`ADOPT_DEFAULT`** |

*(Zero post-hoc hyperparameter retuning.)*

---

## 2. Deliverable 2 — Coherence Capital & Zero-LLM-Pass `solis ingest` (`4/4 PASS` → `KEEP_OPT_IN_ONLY`)

Implemented in [localrsi/solis/coherence_ingest.py](localrsi/solis/coherence_ingest.py) (`CoherenceCapitalSettler`, `ZeroLLMIngestor`, offline `solis ingest` CLI).
- **Scale invariance (`1×` vs `1,000,000×` coupling rescale):** max L2 drift = **`3.897e-16`** (`< 1e-12`); frozen anchor drift = **`0.0`**.
- **Effective dimensionality (`d_eff`):** raw `L19 = 34.58` → settled **`19.46`** → mapped `14.02` (healthy `[8.0, 108.8]`).
- **CPU latency:** **`p50 = 0.0916 ms`** (`< 0.171 ms` target), `p95 = 0.1243 ms`, `p99 = 0.1306 ms`, `GPU0 = +0.00 MiB`.
- **Real `Qwen4-35B` `L19 → L23` zero-LLM alignment:**

| Arm | Top-1 | Mean Cosine |
|---|---:|---:|
| `unaligned_l19` | 24.2% | 0.2313 |
| **`coherence_capital_ingest`** | **87.5%** | **0.5942** |
| `direct_frozen_procrustes` | **99.2%** | 0.5427 |

**Why `KEEP_OPT_IN_ONLY`:** Coherence Capital boosts mean cosine over direct Procrustes (`0.5942` vs `0.5427`) and beats unaligned cues by `+63.3 pp`, but trails direct frozen Procrustes on top-1 (`87.5%` vs `99.2%`). Keep `solis ingest` opt-in for zero-LLM local text/note ingestion onto the sphere.

---

## 3. Deliverable 3 — Double-Projected Bounded-Norm Operator vs `AutoMitosisConsolidator` (`4/4 PASS` → `KEEP_OPT_IN_ONLY`)

Implemented in [localrsi/solis/bounded_operator.py](localrsi/solis/bounded_operator.py) and formally proved in [lean/SolisInvariants/Phase7Candidates.lean](lean/SolisInvariants/Phase7Candidates.lean).

### (i) One-to-One Associative Recall (Real `Qwen4-35B` `L23 → L27`)
| `N` | `bounded_op_s1` Top-1 / Ret / `‖A‖` | `bounded_op_s05` Top-1 / Ret / `‖A‖` | **`auto_mitosis_p6`** Top-1 / Ret / Ch |
|---:|---:|---:|---:|
| **32** | 100.0% / 27.30% / `1.00000` | 100.0% / 40.73% / `0.65411` | **100.0% / 100.00%** / 1 |
| **64** | 100.0% / 11.60% / `1.00000` | 100.0% / 26.58% / `0.66707` | **100.0% / 100.00%** / 2 |
| **128** | 93.8% / 0.00% / `1.00000` | 98.4% / 9.36% / `0.66738` | **100.0% / 100.00%** / 3 |
| **256** | 68.4% / 0.00% / `1.00000` | 93.0% / 0.00% / `0.67481` | **100.0% / 100.00%** / 5 |

### (ii) Many-to-One Erasure Stress (16 Targets × 4 Distinct Keys = 64)
| Operator | Overall Top-1 | Earlier Keys (`k1..k3`) | Newest Key (`k4`) | Mean Cos |
|---|---:|---:|---:|---:|
| `bounded_op_s1` (`s=1.0`) | 35.9% | **14.6%** | 100.0% | 0.2518 |
| `bounded_op_s05` (`s=0.5`) | 78.1% | 70.8% | 100.0% | 0.5498 |
| `bounded_op_s025` (`s=0.25`) | 96.9% | 95.8% | 100.0% | 0.7043 |
| **`auto_mitosis_p6`** | **100.0%** | **100.0%** | **100.0%** | **1.0000** |

### (iii) Correlated-Sibling Surgical Forget
| `N` | `bounded_op_s1` (`rel` / `sib_cos`) | `bounded_op_s05` (`rel` / `sib_cos`) | **`auto_mitosis_p6`** (`rel` / `sib_cos`) |
|---:|---:|---:|---:|
| **32** | `3.48e-16` / `0.9939` | `2.12e-16` / `0.9941` | `1.05e-07` / **`1.0000`** |
| **64** | `3.09e-16` / `0.9955` | `2.05e-16` / `0.9954` | `1.32e-07` / **`1.0000`** |

**Why `KEEP_OPT_IN_ONLY`:** Formally proved `‖A_t‖_op ≤ 1` holds strictly (`1.00000` at every `N`), **but** left-projection `(I - |v><v|)` causes severe many-to-one erasure at `s = 1.0` (`14.6%` earlier-key recall) and single-matrix anchor retention collapses to `0.00%` at `N = 128/256`. Phase 6's `AutoMitosisConsolidator` remains the default memory engine.

---

## 4. Deliverable 4 — Bessel `K_{ab}` (`CUT`) & `O(D)` Rank-2 `SO(D)` Context Spinor (`ADOPT_DEFAULT`)

Implemented in [localrsi/solis/bessel_context.py](localrsi/solis/bessel_context.py).

### 4a. Von Mises Bessel Self-Pruning `K_{ab}` (`BC1` FAIL, `BC2` PASS → **`CUT`**)
- `c*r = 1.0` → `6.99e-82`, `2.5` → `2.99e-41`, `3.9` → `8.82e-04`, **`4.0` → `1.27e-01`** (fails `BC1` `< 1e-3` because `c*r = 4.0` sits on the critical pitchfork bifurcation with slow polynomial `O(1/t)` decay).
- Super-threshold `c*r = 4.5, 6.0, 10.0` saturated cleanly to `1.0210, 2.1725, 4.3841` (`|rhs| ≤ 1.8e-15`, `BC2` PASS).
- Empirical 5-channel `AutoMitosis` pruned **`100.0%`** of off-diagonal pairs (`max_c = 0.4616`).
- **Why `CUT`:** Adds an extra ODE without clear retrieval utility over hard-threshold channel routing, and failed its strict pre-registered pruning threshold at the critical boundary.

### 4b. `O(D)` Rank-2 `SO(D)` Cayley Slow Context Spinor `|m_t>` (`BC3` & `BC4` PASS → **`ADOPT_DEFAULT`**)
- `K = 64` unit-sphere norm error: **`3.58e-07`** (`< 1e-6`), CPU step **`p50 = 0.0179 ms`** (`18 µs`), `GPU0 = +0.00 MiB`.
- Real `Qwen4-35B-A3B` 8-turn sequential streams (`48` streams × `8` heavily degraded turns):

| Arm | Turn 1 | Turn 4 | Turn 8 | Mean Turn Acc |
|---|---:|---:|---:|---:|
| `stateless_raw` | 10.4% | 16.7% | 27.1% | 16.4% |
| `stateless_solis` (`K=8`) | 14.6% | 41.7% | 43.8% | 32.6% |
| `so_d_context_spinor` | 10.4% | 62.5% | **87.5%** | **53.1%** (`+36.7 pp`) |
| **`so_d_context_plus_solis`** | 14.6% | **87.5%** | **100.0%** | **71.6%** (`+39.0 pp`) |

**Why `ADOPT_DEFAULT`:** Nearly zero compute (`18 µs/turn`, `O(D)` memory), formally proved exact norm preservation in `Phase7Candidates.lean`, and **`+56.2 pp` turn-8 / `+39.0 pp` mean-turn** accuracy jump on real `Qwen4-35B` streams.

---

## 5. Formal Verification & Test Status

- **New Lean 4 module:** [lean/SolisInvariants/Phase7Candidates.lean](lean/SolisInvariants/Phase7Candidates.lean) — zero Mathlib, zero `sorry`, zero custom axioms; proves `boundedUpdate_preserves_norm_le_one`, `boundedUpdateOrbit_norm_le_one`, `rank2Cayley_normSq`, `boundedUpdate_nondegenerate_witness`, and `unprojected_hebbian_exceeds_one_counterexample`.
- **Locked Phase 0–3 modules & `SPEC_LOCK.json`:** **0 bytes altered**.
- **Verification:**
  - `lake build` (`lean/SolisInvariants` including `Phase7Candidates.lean`): **clean** (0 errors, 0 warnings, 0 `sorry`, 0 custom axioms).
  - `.venv/bin/python -m benchmarks.regression_battery`: **7/7 PASS** in `0.1247 s`.
  - `.venv/bin/pytest -v tests/`: **113/113 PASS** (CPU + RTX 3090 CUDA).
