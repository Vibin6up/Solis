# Solis Core Benchmarks (Phases 1–3)

## Peer-Review Framing
LLG precession/damping, frustrated 3-J kagome coupling, and delta-rule holographic
memory are evaluated strictly as **testable computational priors** for `LocalRSI`—never
as literal claims that biological brains run magnetic spin precession. As a clean
biological parallel for Solis's two-timescale split (fast neuronal spinors coupled
through a slow, diffuse holographic field), see:

> Kozachkov, L., Kastanenka, K. V., & Krotov, D. (2023). *Building transformers from
> neurons and astrocytes*. Proceedings of the National Academy of Sciences (PNAS).

## Benchmark Suite

- `dark_memory_bench.py` — Phase 1: 256-PC key-refinement dark-memory rescue (`--include-ablations` adds flat-Euclidean+LayerNorm, `alpha=0`, and matched-param MLP controls).
- `ablation_matrix_bench.py` — Phase 1/2: 5-axis matched-budget ablation matrix with SHA-256 pre-registered predictions covering precession, manifold geometry, damping/contraction, coupling/memory (including no-kagome & matched-param MLP), `K=1→16` extrapolation, mid-trajectory kick recovery, TA01, and Continual-ARC. Logs both passed and failed predictions honestly.
- `structural_transfer_bench.py` — Phase 2/3: Cross-domain structural word transfer (`W01..Wn`, e.g., lists <-> group algebra).
- `ta01_transfer.py` — Phase 2: TA01 written-correction transfer + retention check.
- `continual_arc_runner.py` — Phase 2/3: Unseen Continual-ARC reasoning + forgetting scoreboard.
- `regression_battery.py` — Phase 3: Fast `<5s` held-out gate for atomic rollback.
