# Solis Core — Curated Research References & Triage Ledger

This ledger catalogs every external paper, repository, and technical note informing **Solis Core** (`localrsi.solis`), its license/provenance, how it maps to Solis modules, and explicit triage decisions (`ADOPTED`, `OPT-IN / EXPERIMENTAL`, or `DEFERRED / REJECTED`). The founding research log [RESEARCH-MASTER-20261224.md](../RESEARCH-MASTER-20261224.md) remains untouched (immutable anchor).

> **Framing reminder:** Spinor precession/damping (LLG), frustrated 3-J kagome coupling, delta-rule holography, Hopfield energy descent, and Hodgkin–Huxley-style excitability are treated strictly as **testable computational priors** for `LocalRSI`—never as literal claims that biological brains run magnetic spin precession.

---

## 1. Adopted & Active Primary References

### Project 89 · Coherence Lattice / The Platonic Manifold (Michael Sharpe, Dec 2026, Apache-2.0)
- **Interactive paper & benchmarks:** https://coherence.greenloom.org/labs/the-platonic-manifold/
- **Umbrella repository (`foundation` Lean 4 proofs & `platonic-manifolds` / `zero_nn v0.17.0`):** https://github.com/project-89/coherence-lattice
- **License / Provenance:** Apache-2.0 (public upstream repository).
- **Solis mapping:** Informs Phase 7 Deliverable 2 (`localrsi/solis/coherence_ingest.py`, `benchmarks/coherence_ingest_bench.py`) — scale-invariant logarithmic Coherence Capital ascent settler with frozen anchors and zero-LLM-pass ingestion through a fixed Procrustes key.
- **Triage:** **OPT-IN / EXPERIMENTAL (Phase 7 benchmarked).**
- **Explicit exclusion:** Upstream **Fold-KV** is **excluded** (upstream deployment hold; no prediction-loss gain over linear RoPE). No private/held Fold-KV code is imported, referenced, or replicated.

### Stanford Hazy Research — Plato's Key
- **Blog post:** https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key
- **Paper:** https://arxiv.org/html/2612.33762v1
- **License / Provenance:** Public academic preprint & technical post.
- **Solis mapping:** Conceptual foundation for cross-model canonical geometric keys (`localrsi/bus/platonic_shm.py`, `localrsi/bus/procrustes.py`, Arcuate 256-PC Platonic Mesh).
- **Triage:** **ADOPTED.**

### Neuron–Astrocyte Two-Timescale Parallel
- **Citation:** Kozachkov, L., Kastanenka, K. V., & Krotov, D. (2023). *Building transformers from neurons and astrocytes*. Proceedings of the National Academy of Sciences (PNAS).
- **URL:** https://www.pnas.org/doi/10.1073/pnas.2219150120
- **License / Provenance:** Peer-reviewed academic journal article (PNAS).
- **Solis mapping:** Clean biological parallel for Solis Core's two-timescale split — fast spinor state evolution coupled through a slow, diffuse holographic field (`localrsi/solis/core.py`, `localrsi/solis/holographic_field.py`).
- **Triage:** **ADOPTED (framing citation).**

### Foundational Dynamical & Biophysical Context *(computational priors, not literal biological claims)*
- **Gilbert, T. L. (2004).** *A phenomenological theory of damping in ferromagnetic materials*. IEEE Transactions on Magnetics.
  - **URL:** https://ieeexplore.ieee.org/document/1353448
  - **Solis mapping:** Gilbert damping term (`α`) and sphere-tangent LLG equation (`localrsi/solis/spinor_llg.py`, `lean/SolisInvariants/JeffreysContraction.lean`).
  - **Triage:** **ADOPTED (computational prior).**
- **Hopfield, J. J. (1982).** *Neural networks and physical systems with emergent collective computational abilities*. PNAS.
  - **URL:** https://www.pnas.org/doi/abs/10.1073/pnas.79.8.2554
  - **Solis mapping:** Energy-based attractor retrieval and associative memory basin dynamics (`localrsi/solis/core.py`, `localrsi/solis/holographic_field.py`).
  - **Triage:** **ADOPTED (computational prior).**
- **Hodgkin, A. L., & Huxley, A. F. (1952).** *A quantitative description of membrane current and its application to conduction and excitation in nerve*. Journal of Physiology.
  - **URL:** https://physoc.onlinelibrary.wiley.com/doi/10.1113/jphysiol.1952.sp004764
  - **Solis mapping:** Historical biophysical reference for nonlinear excitable relaxation / multi-timescale gating priors.
  - **Triage:** **CONTEXTUAL (computational prior).**

### Formal Verification Anti-Vacuity Protocol
- **Citation:** David Jordan / Anthropic (Dec 23, 2026), *Tools for a Golden Library*.
- **URL:** https://www.anthropic.com/research/tools-for-a-golden-library
- **License / Provenance:** Public research article.
- **Solis mapping:** Motivates Solis's three anti-vacuity rules in `lean/SolisInvariants/SPEC_LOCK.json`, `localrsi/verify/lean_gate.py`, and `tests/test_lean_anti_vacuity.py`: immutable SHA-256 spec lock, concrete exact-rational (`SolisRat`) non-degenerate witnesses & counterexamples, `#print axioms` checks, and planted-error mutation tests.
- **Triage:** **ADOPTED.**

### Polyphase Looped Uncertainty Rollouts
- **Paper:** *Polyphase Looped Language Models*: https://arxiv.org/abs/2612.39608
- **Repository:** https://github.com/ndrsn0208/Polyphase-Looped-Language-Models
- **License / Provenance:** Public academic preprint & open-source repository.
- **Solis mapping:** Batched parallel `n_phases = 3` (`0, 2π/3, 4π/3`) phase-rollout mode in `localrsi/solis/core.py` exposing cross-phase variance as a fast uncertainty metric alongside Lyapunov `λ_L` (zero extra parameters; verified in Phase 5 `phase5-live-polyphase.json`).
- **Triage:** **ADOPTED (opt-in `n_phases=3` rollout; default `n_phases=1` baseline preserved).**

### Latent World-Model Prediction
- **Citation:** *I-JEPA* (Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture): https://arxiv.org/abs/2301.08243
- **License / Provenance:** Public academic preprint.
- **Solis mapping:** Informs Phase 4 `ShortHopWorldModel` (`localrsi/bus/jepa_bridge.py`) — `1024-D → 512-D` Procrustes JEPA bridge and batched short-hop latent planning (`6.5169 MiB`).
- **Triage:** **ADOPTED (Phase 4 module).**

---

## 2. Solis Phase 7 Unified Dynamical Operator Specification

Phase 7 evaluates three candidate geometric/dynamical operators head-to-head against Solis v1.0 (`SolisCore` + `AutoMitosisConsolidator`) on real `Qwen4-35B-A3B` activations (see [SOLIS_PHASE7_REPORT.md](../SOLIS_PHASE7_REPORT.md) for pre-registered PASS/FAIL receipts and final `ADOPT_DEFAULT` / `KEEP_OPT_IN_ONLY` / `CUT` verdicts):

1. **Double-Projected Bounded-Norm Fast-Weight Operator** (`localrsi/solis/bounded_operator.py`, `lean/SolisInvariants/Phase7Candidates.lean`):
   $$A_{t+1} = (1 - s_t)\, A_t + s_t \Bigl( |v_t\rangle\langle k_t| + (I - |v_t\rangle\langle v_t|)\, A_t\, (I - |k_t\rangle\langle k_t|) \Bigr), \quad A_0 = 0,\ s_t \in [0, 1]$$
   Formally guarantees $\|A_t\|_{\mathrm{op}} \le 1$ by induction (zero `sorry`, zero custom axioms). Benchmarked on one-to-one recall, many-to-one erasure (`s_t = 1` vs `s_t < 1`), and correlated-sibling surgical forgetting against Phase 6 oblique-nullspace `AutoMitosisConsolidator`.
2. **Von Mises Bessel Self-Pruning Inter-Channel Coupling** (`localrsi/solis/bessel_context.py`):
   $$\frac{dK_{ab}}{dt} = \eta \left( c_{ab}\,\frac{I_1(K_{ab})}{I_0(K_{ab})} - \frac{2\,K_{ab}}{r_{ab}} \right)$$
   Implemented via overflow-free `torch.special.i1e / i0e`. Auto-prunes $K_{ab} \to 0$ when $c_{ab} r_{ab} \le 4$ and saturates at a finite positive fixed point above threshold.
3. **`O(D)` Rank-2 `SO(D)` Cayley Slow Context Spinor** (`localrsi/solis/bessel_context.py`, `lean/SolisInvariants/Phase7Candidates.lean`):
   $$C(a, b, \tau) = (I - \tau\,\Omega_{a,b})^{-1}(I + \tau\,\Omega_{a,b}), \quad \Omega_{a,b} = |b\rangle\langle a| - |a\rangle\langle b|, \quad \tau = \frac{\|H_t\|}{1 + \|H_t\|}$$
   Updates a slow cross-turn context spinor $|m_t\rangle \in S^{D-1}$ in $O(D)$ time with exact norm preservation ($\||m_t\rangle\| = 1$ within $< 10^{-6}$).

---

## 3. Explicitly Deferred / Rejected Triage Log

| Work | Links | Decision & Rationale |
|---|---|---|
| **Hamdi & Sasano (Dec 24, 2026)**, *Neural Network of Transformers* | https://www.alphaxiv.org/abs/2612.nnt | **REJECTED as core architecture** — conceptual parallel for multi-state softmax-free linear messaging (`AutoMitosis` channels), but rejected due to 5×–13× lower LM training throughput and weak whole-sequence reversal accuracy. |
| **`colony.technology`** (`glean`, `pbit`, `qbit`, `draft-lmtlssss-glean`, Zenodo `25614284`) | https://zenodo.org/records/25614284<br>https://datatracker.ietf.org/doc/html/draft-lmtlssss-glean<br>https://github.com/colonytech/glean<br>https://github.com/colonytech/pbit<br>https://github.com/colonytech/qbit | **REJECTED for Solis Core dynamics** — discrete zero-dissipation modular bijections cannot contract onto continuous metriplectic attractors; bookmarked only as minor systems notes. |
| **Gurwell (Dec 2026)**, *The Golden Geodesic as a Spherical Computer* | https://ctftheory.com/golden-geodesic-spherical-computer/ | **REJECTED for core geometry** — relies on standard erasure coding / range-tree / DAG-replay primitives; noted only for future provenance-DAG dependency tracking during `solis forget`. |
| **Upstream Fold-KV** *(within Coherence Lattice)* | *(excluded)* | **EXCLUDED** — upstream deployment hold; no prediction-loss gain over linear RoPE. |
