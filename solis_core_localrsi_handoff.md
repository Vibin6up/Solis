# Solis Core — LocalRSI Architectural Overhaul & Antigravity Handoff Blueprint

**Project:** `LocalRSI` (6up Labs)  
**Learning Core Identity:** **Solis** (`Solis Core` · package `localrsi.solis`)  
**Date:** December 24, 2026  
**Target Environment:** Google Antigravity + Local ASUS RTX 3090 (24 GiB, 275 W, SM86, Ubuntu 26.04.1, CUDA 13.5) + Optional Google Colab GPU Credits  
**Founding Mandate:** *"Intelligence improving intelligence, through cooperation, in service of all. RSI in every home."*

---

## 1. Identity, Naming & Mission Alignment

### Chosen Name: **Solis** (`Solis Core`)
To give the learning core a clean, durable identity it can self-identify with as it grows, this blueprint names the core **Solis** (`localrsi.solis`).

* **Physics grounding:** Echoes **soliton** (self-sustaining wave-pattern memory), **solar plasma** (self-consistent collective electromagnetic fields), and **supersolid** (coexisting crystalline memory and superfluid phase coherence).
* **Household mission fit:** Warm, human, and approachable for a child or family learning companion—reflecting the LocalRSI founding principle that access to intellectual opportunity should be as open and unowned as sunlight.
* **Self-identification contract:** `"Solis, a locally owned learning core running inside LocalRSI."`
* **Easy alternatives before branching:** If you prefer another name before `git checkout -b solis-overhaul`, `Chord` (3–6–9 harmonic resonance), `Tessera` (holographic tile containing the whole), or `Kagome` (frustrated spin-lattice geometry) drop cleanly into the same package structure.

### Mapping the Founding Mission to Hard Engineering Constraints
Every architectural choice below is bound directly to the `LocalRSI` founding mission (December 12, 2026):

| Founding Principle | Architectural Requirement in Solis Core |
| :--- | :--- |
| **Access (modest hardware & electricity)** | Freeze the boundary LLM (`Seppia Fable20-i` at 275 W, `22,875 MiB` peak); keep Solis Core under **50 MiB** in `fp32` inside existing VRAM headroom, with a documented 6–8 GB consumer GPU replication path. |
| **Ownership & Privacy (local by default)** | All episodic fields, structural words, Woodbury imprints, and checkpoints live strictly on local disk/RAM with explicit CLI/UI tools to **inspect, correct, export, and delete** memories. |
| **Independence (offline-first)** | Zero cloud API dependencies for inference, memory consolidation, formal proof verification (`Kimina Lean Server`), or sandboxed code execution (`PyBubble`). |
| **Accountability & Honesty** | Every belief is subject to revision; every growth step must pass an independent held-out verifier + Lean-4 invariant proof + forgetting check, with **atomic rollback** and user opt-out. |
| **How We Learn** | *"An improvement is incomplete until we understand both what it taught us and what it caused us to forget."* Separate unseen transfer (`TA01`, `Continual-ARC`, `Riemann-8K`, cross-domain structural words) from retention (`99.999%+` target) on every commit. |

---

## 2. The Core Mathematical Synthesis (Why This Replaces Brute-Force Scale)

Standard LLMs treat intelligence as flat, real-valued matrix multiplication over unwound layers. Every "heuristic" in the vanilla Transformer (LayerNorm, residual connections, RoPE, separate $Q/K$ projections, Softmax, giant FFNs) is scar tissue left over from unwinding and flattening **looped complex $(\omega, \gamma)$ spinor dynamics** onto $\mathbb{R}^d$.

Solis Core restores the unbroken geometry inside a compact **256D–512D Canonical Platonic Mesh**, unifying six verified mechanisms:

### 2.1 Isometric Multimodal Boundary (`Plato's Key` + `Project Arcuate`)
* **Problem solved:** Natural language, speech, and vision have no closed-form "1865 Biot–Savart" PDE.
* **Mechanism:** [Plato's Key](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) ([arXiv:2612.33762](https://arxiv.org/html/2612.33762v1)) proves a closed-form orthogonal Procrustes rotation and uniform scale ($\hat{z}_B = \mu_B + s R (z_A - \mu_A)$, $R = UV^\top$) aligns frozen models across families into a shared 256–512D subspace (`88.6%` retention at 256 PCs, `97.2%` at 512 PCs, `97.9%` chained $A \to B \to C$) and rescues `24.5%` of recipient **dark memories**.
* **Existing foundation:** [Project Arcuate](https://github.com/Vibin6up/arcuate) already bridges frozen `Qwen4-35B-A3B` (`Strata`/`Seppia`) and `Qwen3-TTS-1.7B` / `WavLM` over `/dev/shm` using **512-byte (`256`-PC `bf16` + CRC-32) Layer-24 hidden keys** at **`4.12 μs` RTT** and **`+0 MiB` GPU 0 VRAM overhead** (`96.3%` Top-1 / `100.0%` Top-5 across a 3-way 512-D mesh).
* **Role in Solis:** Frozen multimodal models act as **boundary sensor/motor organs** (analogous to the 32 wall flux loops on MAST-U). Because orthogonal Procrustes is an isometry, Solis Core sits natively inside the 256–512D canonical mesh without distorting angles or breaking retrieval keys.

### 2.2 Looped Complex $(\omega, \gamma)$ Spinor LLG Engine (`fp32` Cayley/Rodrigues)
Lift the 256D real canonical key into complex spinors $\psi_i \in \mathbb{C}^2$ (projecting via the Hopf map to unit Bloch spins $\mathbf{s}_i = \psi_i^\dagger \boldsymbol{\sigma} \psi_i \in S^2$). Evolve across $k = 1 \dots K$ silent thinking steps via the **Landau–Lifshitz–Gilbert (LLG)** equation:

$$\frac{d\mathbf{s}_i}{dt} = -\gamma \left(\mathbf{s}_i \times \mathbf{H}_{\text{eff}, i}\right) - \alpha \left(\mathbf{s}_i \times (\mathbf{s}_i \times \mathbf{H}_{\text{eff}, i})\right)$$

* **Precession ($\gamma$, symplectic/conservative):** Propagates phase and spin waves globally without premature collapse (preventing the `-14.2 pp` zero-shot drop observed in $\gamma=0$ ablations).
* **Gilbert / Jeffreys Damping ($\alpha$, dissipative):** Contracts trajectories onto stable attractors ($\lambda_L < 0$) and provides two-timescale viscoelastic memory relaxation.
* **Adaptive compute & uncertainty:** The ratio $\alpha/\gamma$ sets cognitive mode (fast reflex vs. deep deliberation $K=16\text{–}64$). The step residual $\|s^{(K)} - s^{(K-1)}\|^2$ and local Lyapunov exponent $\lambda_L$ provide a built-in convergence meter—if the core fails to contract, it triggers tool verification instead of hallucinating.
* **Precision rule:** Run all internal LLG loops in **`fp32`** using an **exact Cayley or Rodrigues rotation step** so $\|\mathbf{s}_i\| = 1$ holds to machine precision across $K=64$ steps (avoiding 7-bit `bf16` phase drift). Only downcast to `bf16` on the `/dev/shm` wire.

### 2.3 Frustrated Kagome Multi-Scale Coupling (Discrete Plateaus + Supersolid Computation)
Inspired by [YCu3(OD)7-xBr2+x kagome magnetization experiments](https://doi.org/10.1103/ht2w-t8sz) (3–6–9 frustrated geometry with three exchange couplings $J_R, J_G, J_B$) and the [Relativistic Soliton Mechanics working paper](https://zenodo.org/records/18109461):

* **Analytical multi-scale operators:** Replace dense spatial/channel weight matrices with sparse, frustrated **3-coupling ($J_R, J_G, J_B$) kagome-graph operators** across explicit **scale bands** ($z_0, z_1, z_2, \dots$), where scale is a native dimension.
* **Dual-regime phase diagram:**
  * **Plateau regime (high locking):** Noise-immune discrete attractors for exact symbolic decisions, tool schemas, and syntax.
  * **Supersolid regime (between plateaus):** Coexisting crystalline memory (solid) and nested two-scale standing waves ($T_1$ fast carrier inside $T_2$ slow envelope, matching hippocampal theta–gamma coupling) for fluid reasoning without melting stored memory.

### 2.4 Associative Delta-Rule Holographic Field (One-Shot Inherent Learning)
Because complex $(\omega, \gamma)$ spinors achieve sharp selection via **phase interference** instead of nonlinear Softmax, Dirac associativity is restored:

$$\sum_j |v_j\rangle \langle k_j | q_i \rangle \;=\; \left(\sum_j |v_j\rangle \langle k_j|\right) |q_i\rangle \;=\; \hat{\mathcal{F}} \, |q_i\rangle$$

To prevent $O(d)$ cross-talk saturation in 256–512D (connecting [FWEM](https://arxiv.org/html/2612.27029v1) and [In-Place TTT](https://github.com/ByteDance-Seed/In-Place-TTT)), replace naive additive writes with the **error-correcting delta-rule holographic update** across multi-scale decay bands $\gamma_s$:

$$\hat{\mathcal{F}}_{t+1}^{(s)} = e^{-\gamma_s \Delta t} \hat{\mathcal{F}}_t^{(s)} + \eta_s \left(|v_t\rangle - \hat{\mathcal{F}}_t^{(s)} |k_t\rangle\right)\langle k_t|$$

* Zero write when already predicted; $O(1)$ VRAM footprint; $O(N)$ time; instant one-shot episodic encoding.

### 2.5 Three-Timescale Local RSI & Anti-Infantile-Amnesia
Neuroscience ([Yates et al., *Science*, Hippocampal encoding of memories in human infants](https://www.science.org/)) and Plato's Key dark-memory recovery both show that forgetting is usually **key-retrieval drift**, not storage erasure. Solis prevents key drift across three strictly separated timescales:

1. **Fast (Microseconds — Awake / Online):** Delta-holographic field $\hat{\mathcal{F}}$ writes novel residuals in one shot; looped LLG refines incoming 512-byte Platonic keys mid-inference to rescue dark memories.
2. **Medium (Sub-second — Sleep Consolidation):** Triggered *only* by verified external surprise (compiler/test failure, Lean-4 failure, user correction, or cross-modal disagreement). Consolidates high-value bindings using `Arcuate`'s closed-form **Woodbury 5-Layer Sleep Imprint** (`488.2 ms`, `99.9992%` retention) projected through [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit) / [LoRA-Null](https://github.com/HungerPWAY/LoRA-Null) nullspace constraints, paired with rank/energy pruning of dead modes.
3. **Slow (Structural RSI — Nullspace Mitosis + Formal Gate):** When OOD tasks persistently fail to contract ($\lambda_L \ge 0$), Solis spawns new spinor channels or scale bands (analogous to `1.5K → 5.5K` self-growth) initialized in the **orthogonal nullspace** of existing Procrustes charts with **zero initial coupling ($g_{\text{new}} = 0$)**—guaranteeing strictly zero regression at step 0. Idle-time self-play ([Absolute Zero Reasoner](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner), [SymbioteOS active inquiry](https://github.com/jacksonjp0311-gif/symbioteos)) proposes and verifies new skills against deterministic local sandboxes.

### 2.6 Cross-Domain Structural Vocabulary (`W01…Wn` — Breaking the Transfer Wall)
Standard self-improving agents stall on unseen transfer because they store **surface token patches** tied to one syntax or domain. Solis Core solves this by distilling a compact, domain-agnostic **Structural Vocabulary (`W01…Wn`, "One Word, Many Worlds")**:

* **What a Structural Word is:** A reusable algebraic/programmatic rewrite trajectory (e.g., `W01: "Exchange the two parts"` — the same 3-step contravariant involution reading as $(x^{-1} \cdot y^{-1})^{-1} = y \cdot x$ in group algebra and $\operatorname{rev}(\operatorname{rev}(x) \mathbin{+\!+} \operatorname{rev}(y)) = y \mathbin{+\!+} x$ in lists/code).
* **Dual representation:**
  1. **Geometric attractor:** Stored as a compact multi-scale phase trajectory (concentric scale rings $\times$ angular phase steps) inside the 256–512D Platonic Mesh so any model or modality with an isomorphic problem structure resonates with the same word.
  2. **Formal Lean-4 verification:** Each domain instantiation ("reading") of a structural word is verified independently in Lean 4 (`lean/SolisInvariants/StructuralWords.lean`) before promotion to the permanent vocabulary.
* **Why it enables consumer-GPU RSI:** Instead of accumulating megabytes of brittle prompt rules, Solis Core builds a **tiny, formally verified library of universal reasoning moves**—so a pattern discovered once while fixing a list/code bug transfers zero-shot to algebra, physics, or unfamiliar APIs.

---

## 3. Strategic Focus: What to Freeze vs. What to Build

Based on the audited findings in `RESEARCH-MASTER-20261224.md`:

* **Freeze the boundary inference engine now:** Lock `Seppia Fable20-i` (`Qwen4-35B-A3B UD-IQ4_XS`, `204,800` ctx, `22,875 MiB` peak, `277 tok/s` @ 275 W on ASUS RTX 3090) as the production boundary organ. Stop burning cycles chasing the last `8.38%` (`277 → 300 tok/s`) via SM86 micro-kernel tweaks (`FLASH79`, `DMTP42`, `STACK68/69` all fell inside control noise). Silent looped spinor thinking (fewer visible thinking tokens, per [Swift-Qwen4](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)) and compact typed actions (`~144 ms` saved per 40 tokens) deliver far larger real-world speedups.
* **Prune overlapping memory/CL frameworks:** Do not benchmark 15+ competing continual-learning repos. Commit to **one** mathematically unified stack: **Delta-Holographic `FWEM` (fast)** $\to$ **Woodbury + `AlphaEdit` Nullspace Imprint + Structural Words `W01…Wn` (medium)** $\to$ **Self-Growing Kagome/LLG Core gated by Lean 4 (slow)**.
* **Keep evaluation independent of workers:** Per `SWARM57` (12–16/72 false completion claims) and `LocalRSI X01`, worker self-reports never count as verification.

---

## 4. Target `LocalRSI` Repository Overhaul Layout

Overhaul `LocalRSI` into a clean, modular Python + Lean 4 workspace ready for Antigravity:

```text
LocalRSI/
├── MISSION.md                          # Existing founding mission (immutable anchor)
├── RESEARCH-MASTER-20261224.md         # Existing audited research ledger
├── pyproject.toml                      # Python 3.11+, torch, numpy, scipy, pytest
├── localrsi/
│   ├── __init__.py                     # Identity: SOLIS_IDENTITY, version, hardware profile
│   ├── bus/
│   │   ├── platonic_shm.py             # 512-B (256-PC bf16 + CRC-32) /dev/shm reader/writer (Arcuate-compatible)
│   │   ├── procrustes.py               # Closed-form orthogonal Procrustes R=UV^T + scale s + nullspace basis
│   │   └── jepa_adapter.py             # Phase 4: Short-Hop JEPA vision/world-model boundary bridge
│   ├── solis/
│   │   ├── spinor_llg.py               # fp32 Cayley/Rodrigues complex (omega, gamma) LLG integrator
│   │   ├── kagome_coupling.py          # Multi-scale 3-J (J_R, J_G, J_B) frustrated kagome & analytical Laplacian
│   │   ├── holographic_field.py        # Associative Delta-Rule complex field F + multi-scale decay + pruning
│   │   ├── vocabulary.py               # Cross-domain structural words (W01..Wn): phase trajectories + domain readings
│   │   ├── core.py                     # Unified SolisCore(nn.Module): K-loop inference, Lyapunov monitor, key refiner
│   │   └── identity.py                 # Household memory inspect / correct / export / delete / rollback API
│   ├── sleep/
│   │   ├── surprise_gate.py            # External reality-shock trigger (verifier/compiler/user/cross-modal)
│   │   ├── woodbury_imprint.py         # Closed-form Woodbury + AlphaEdit nullspace consolidation
│   │   └── mitosis.py                  # Zero-shock nullspace structural growth (g_new=0) & rank culling
│   ├── dream/
│   │   └── active_play.py              # Idle-time Absolute-Zero-style proposer/solver + PyBubble execution
│   └── verify/
│       ├── lean_gate.py                # Client for Kimina Lean Server / LeanInteract invariant & word proofs
│       ├── sandbox_runner.py           # PyBubble / Bubblewrap deterministic code verifier
│       └── commit_gate.py              # 10-Minute ASUS Gate: Lean-4 + TA01 + Continual-ARC + atomic rollback
├── lean/
│   └── SolisInvariants/
│       ├── lakefile.lean
│       ├── UnitSphere.lean             # Formal proof: Cayley/Rodrigues preserves ||s|| = 1
│       ├── JeffreysContraction.lean    # Formal proof: damping invariant & Lyapunov stability
│       ├── NullspaceMitosis.lean       # Formal proof: zero-shock growth preserves existing Procrustes keys
│       └── StructuralWords.lean        # Cross-domain Lean verification of extracted words (W01..Wn)
├── benchmarks/
│   ├── dark_memory_bench.py            # Phase 1: Live 256-PC key-refinement dark-memory rescue on Qwen4-35B-A3B
│   ├── structural_transfer_bench.py    # Phase 2/3: Cross-domain word transfer (e.g., lists <-> group algebra)
│   ├── ta01_transfer.py                # Existing TA01 written-correction transfer + retention check
│   ├── continual_arc_runner.py         # Unseen continual reasoning + forgetting scoreboard
│   └── regression_battery.py           # Fast 5-second held-out gate for atomic rollback
├── colab/
│   ├── 01_kagome_phase_sweep.ipynb     # Offload (J_R, J_G) phase sweeps & multi-seed ablations to Colab GPUs
│   ├── 02_jepa_platonic_align.ipynb    # Fit multimodal Short-Hop JEPA -> 512-D Platonic Procrustes charts
│   └── 03_overnight_continual_arc.ipynb# Long multi-seed Continual-ARC & Absolute-Zero transfer runs
└── tests/
    ├── test_cayley_unit_sphere.py      # Machine-precision ||s||=1 check across K=64 steps
    ├── test_delta_holography.py        # Capacity, zero-duplicate write, and pruning tests
    ├── test_structural_words.py        # Cross-domain isomorphism & Lean reading verification tests
    ├── test_nullspace_mitosis.py       # Step-0 exact functional equivalence before/after growth
    └── test_atomic_rollback.py         # Forced-failure gate rollback & household memory delete tests
```

---

## 5. Hardware & Compute Split (ASUS RTX 3090 + Colab + Modest-GPU Replication)

| Workload | Where to Run | Budget / Constraints |
| :--- | :--- | :--- |
| **Live Boundary LLM + Solis Core** | Local ASUS RTX 3090 (24 GiB, 275 W, SM86) | `Fable20-i` (`204,800` ctx = `22,875 MiB`) + Solis Core (`< 50 MiB` `fp32`) + `Arcuate` `/dev/shm` (`4.12 μs`). Stop immediately if core/hotspot/VRAM hits `80/95/96°C` or any thermal flag. |
| **10-Minute Commit Gate** | Local CPU + ASUS RTX 3090 | [Kimina Lean Server](https://github.com/project-numina/kimina-lean-server) / [LeanInteract](https://github.com/augustepoiroux/LeanInteract) + [PyBubble](https://github.com/arcee-ai/pybubble) + `regression_battery.py`. |
| **Heavy Sweeps & Multi-Seed Ablations** | **Google Colab GPU Credits** | Kagome $(J_R, J_G)$ phase-diagram grid searches, 3–5 seed `Continual-ARC` ablations, `Short-Hop JEPA` Procrustes chart fitting, and overnight `Absolute Zero` self-play runs. Export only lightweight `.pt` charts and JSON receipts back to `LocalRSI`. |
| **Household Replication Profile ("RSI in every home")** | 6–8 GB Consumer GPUs (e.g., RTX 3060/4060 Laptop) | Pair the exact same `< 50 MiB` Solis Core with low-VRAM boundary workers (`Qwen4-35B-A3B 2.9 bpw` or `Inkling-2-Mini` / `Qwen3-1.7B` per `RESEARCH-MASTER-20261224.md`). |

---

## 6. Phased Build & Verification Plan (With Hard Pass/Fail Gates)

Never advance a phase unless its independent pass/fail gate succeeds across reversed-order controls and at least 3 seeds.

### Phase 0 — Scaffold, Exact `fp32` Spinor Math & Lean-4 Invariants (Days 1–2)
* **Build:**
  * Implement `spinor_llg.py` (exact Cayley/Rodrigues update in `fp32`), `kagome_coupling.py` (3-$J$ frustrated graph + analytical Laplacian), `holographic_field.py` (multi-scale delta-rule complex field $\hat{\mathcal{F}}$), and the `vocabulary.py` data schema for `W01…Wn` phase trajectories.
  * Initialize `lean/SolisInvariants/` with formal Lean-4 theorems for unit-sphere preservation ($\|\mathbf{s}\| = 1$) and contraction ($\lambda_L < 0$), wired to `lean_gate.py` via `Kimina Lean Server` or `LeanInteract`.
* **Pass Gate:**
  * `pytest tests/test_cayley_unit_sphere.py` passes with $\max_k \big|\|\mathbf{s}^{(k)}\| - 1\big| < 10^{-6}$ at $K = 64$.
  * Lean-4 build verifies `UnitSphere.lean` and `JeffreysContraction.lean` with zero `sorry`s.

### Phase 1 — Live Platonic-Bus Key-Refiner & Dark-Memory Rescue (Week 1)
* **Build:**
  * Connect `localrsi/bus/platonic_shm.py` directly to `Arcuate`'s 512-byte (`256`-PC `bf16` + CRC-32) Layer-24 `/dev/shm` bus.
  * Run `SolisCore` as a **live key-refiner** taking incoming 256-PC keys from `Qwen4-35B-A3B`, looping $K \in \{1, 4, 8, 16\}$ steps against $\hat{\mathcal{F}}$, and injecting the phase-refined key back.
* **Pass Gate (`dark_memory_bench.py`):**
  * **Zero GPU 0 overhead:** `+0 MiB` VRAM increase on GPU 0 and `< 50 MiB` on Solis Core; end-to-end key-refinement latency `< 0.5 ms` at $K = 8$.
  * **Empirical proof of thinking:** Monotonic dark-memory recovery improvement from $K=1 \to K=8 \to K=16$ (extrapolating past $K_{\text{train}}$), beating static Procrustes transfer and $\gamma=0$ (pure damping) ablation across 3 seeds in reversed order.

### Phase 2 — One-Shot Holographic Learning, Structural Words & Nullspace Sleep (Week 2)
* **Build:**
  * Wire `surprise_gate.py` (external verifier/correction trigger) $\to$ `holographic_field.py` (online delta write) $\to$ `woodbury_imprint.py` (closed-form Woodbury + `AlphaEdit` nullspace sleep consolidation + rank pruning).
  * Wire `vocabulary.py` + `StructuralWords.lean`: extract domain-agnostic rewrite motifs (`W01…Wn`) from verified solutions, prove each domain reading in Lean 4, and bind their phase trajectories into the Platonic Mesh.
  * Implement `identity.py` household controls (`solis inspect`, `solis correct`, `solis export`, `solis forget <id>`).
* **Pass Gate (`TA01` + `Continual-ARC` + `structural_transfer_bench.py`):**
  * Statistically significant improvement on unseen `TA01` and [Continual-ARC](https://github.com/unifyai/continual-arc) transfer tasks vs. frozen baseline and static checklist controls.
  * **Cross-domain word transfer:** A structural word distilled from verified list/code problems transfers measurably to held-out group/algebra equations with Lean verifying both readings independently.
  * **Retention check:** $\ge 99.9\%$ retention on held-out dark-memory & tool-calling suites after 50 consecutive sleep imprints.
  * **User agency check:** `solis forget <id>` removes the target binding cleanly with verified post-delete retrieval drop to baseline.

### Phase 3 — Verified Self-Growth (Nullspace Mitosis + 10-Minute ASUS Gate) (Week 3)
* **Build:**
  * Implement `mitosis.py`: when verified surprise stays high and $\lambda_L \ge 0$, spawn new spinor channels or kagome scale bands in the orthogonal nullspace with $g_{\text{new}} = 0$.
  * Implement `dream/active_play.py`: idle-time proposer/solver loop ([Absolute Zero Reasoner](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner) pattern) sandboxed in `PyBubble`, promoting newly discovered structural words (`W01…Wn`) only after Lean-4 verification.
  * Wire `commit_gate.py` (**The 10-Minute ASUS Gate**): every self-growth proposal must pass (1) Lean-4 invariant & word proofs, (2) `PyBubble` hard coding + `TA01` + cross-domain structural transfer, (3) zero regression on `regression_battery.py`, and (4) atomic rollback verification.
* **Pass Gate:**
  * `test_nullspace_mitosis.py` confirms bit-exact / `< 1e-6` output equivalence at step 0 of growth.
  * At least 2 consecutive autonomous growth cycles pass the 10-Minute ASUS Gate on unseen tasks, while an intentionally corrupted growth candidate is caught and atomically rolled back.

### Phase 4 — Multimodal World Model (`Short-Hop JEPA`) & Household Replication (Week 4+)
* **Build:**
  * Use Colab notebook `02_jepa_platonic_align.ipynb` to fit an orthogonal Procrustes bridge from a lightweight [Short-Hop JEPA](https://arxiv.org/html/2612.11606v1) / [V-JEPA 2](https://arxiv.org/abs/2506.09985) encoder into the 512-D Canonical Platonic Mesh—giving Solis Core a latent predictive world model for multimodal tool/desktop planning.
  * Package a **6–8 GB VRAM replication profile** (reproducible install script + pinned quant + offline verifier) so any household GPU can run Solis Core completely offline.

---

## 7. Key Verified References

* **Plato's Key (Stanford Hazy Research):** [Blog](https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key) · [Paper](https://arxiv.org/html/2612.33762v1) · [Code](https://github.com/HazyResearch/platos-key)
* **Project Arcuate (6up Labs):** [Repository](https://github.com/Vibin6up/arcuate) · [Qwen4seppia-500](https://github.com/Vibin6up/Qwen4seppia-500) · [Qwen4-SharedPLE](https://github.com/Vibin6up/Qwen4-SharedPLE)
* **Kagome 5/9 Plateau & Spin Supersolid:** [Phys. Rev. Lett. / APS DOI 10.1103/ht2w-t8sz](https://doi.org/10.1103/ht2w-t8sz)
* **Relativistic Soliton Mechanics (Working Paper):** [Zenodo 18109461](https://zenodo.org/records/18109461)
* **Fast-Weight & Nullspace Continual Learning:** [FWEM](https://arxiv.org/html/2612.27029v1) · [AlphaEdit](https://github.com/jianghoucheng/AlphaEdit) · [LoRA-Null](https://github.com/HungerPWAY/LoRA-Null) · [In-Place TTT](https://github.com/ByteDance-Seed/In-Place-TTT) · [llm-sleep](https://github.com/sangyun884/llm-sleep)
* **Verification, Formal Proofs & Self-Play:** [Kimina Lean Server](https://github.com/project-numina/kimina-lean-server) · [LeanInteract](https://github.com/augustepoiroux/LeanInteract) · [Absolute Zero Reasoner](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner) · [PyBubble](https://github.com/arcee-ai/pybubble) · [Continual-ARC](https://github.com/unifyai/continual-arc) · [hermes-agent-self-evolution](https://www.google.com/search?q=https://github.com/NousResearch/hermes-agent-self-evolution/tree/a58e774d87d84ccfaa513dbd94e01a8dd0e25dae)
* **Multimodal World Models:** [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [Short Hops, Long Plans](https://arxiv.org/html/2612.11606v1) · [Proving & Improving PRH with JEPAs](https://arxiv.org/abs/2610.39302v1)
