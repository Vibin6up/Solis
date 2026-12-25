# Solis Core — Phase 6 Living-Loop Report (`solis-phase6-living-loop`)

- **Branch:** `solis-phase6-living-loop` (from `solis-phase5-live-curve` @ `d18e16b`; `main` untouched at `c83cc73`)
- **Date:** 2026-12-25
- **Tap mode:** `replayed_real` (`/dev/shm/strata_platonic_tap` was absent; real captured `Qwen4-35B-A3B` Layer-23 activations from `teacher_rollouts_t2_df2.bin` and real `Qwen3-1.7B` OOD states from `brain_qwen3_states.pt` were replayed over isolated temporary `/dev/shm` rings — zero synthetic Gaussian fallback).
- **Hardware safety:** Strictly read-only on `/dev/shm`; **`+0.00 MiB` GPU 0 VRAM delta**; live Seppia/Strata/Hermes services and 275 W GPU power cap untouched.
- **Immutable anchors:** `MISSION.md`, `RESEARCH-MASTER-20261224.md`, `solis_core_localrsi_handoff.md`, `results/baseline/`, and `lean/SolisInvariants/SPEC_LOCK.json` — **0 bytes altered**.

---

## 1. Pre-Registered Noisy Multi-Channel Routing (`2/4 PASS, 2/4 FAIL`)

Receipt: [phase6-noisy-routing.json](results/experiments/phase6-noisy-routing.json)
- **Pre-reg SHA-256:** `165f69f239b6300dea62e6ae7c978ea1924ba1f024847516afb09b201f793482`
- **GPU 0 VRAM delta:** **`+0.00 MiB`**
- **Noise regime:** Hopf phase twist (`phase_bias = 1.0, phase_sigma = 0.55`) + additive Gaussian noise (`noise_scale = 0.35`) on real `Qwen4-35B-A3B` Layer-23 auto-associative episodes (`n_anchors = 28`, `batch_size = 8`, `K = 16`, `pack_mode = "spinor"`).

| `N` | Ch / MiB | Anchor Ret | Step-0 Diff | Mode | Route Acc | Top-2 Oracle | E2E Top-1 | Mean Cos | CPU `p50` / `p99` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **64** | 2 / 0.721 | **100.0000%** | `0.0` | `argmax_raw` | 100.0% | 100.0% | 100.0% | 0.3903 | `0.02 ms` / `0.03 ms` |
| **64** | 2 / 0.721 | **100.0000%** | `0.0` | `argmax_refined` | 100.0% | 100.0% | 100.0% | **0.6644** | `3.43 ms` / `15.42 ms` |
| **64** | 2 / 0.721 | **100.0000%** | `0.0` | `top2_polyphase` | 100.0% | 100.0% | 100.0% | **0.6644** | `7.08 ms` / `11.56 ms` |
| **128** | 3 / 0.908 | **100.0000%** | `0.0` | `argmax_raw` | 100.0% | 100.0% | 100.0% | 0.4128 | `0.02 ms` / `0.03 ms` |
| **128** | 3 / 0.908 | **100.0000%** | `0.0` | `argmax_refined` | 100.0% | 100.0% | 100.0% | **0.6850** | `3.47 ms` / `8.83 ms` |
| **128** | 3 / 0.908 | **100.0000%** | `0.0` | `top2_polyphase` | 100.0% | 100.0% | 100.0% | **0.6850** | `6.93 ms` / `14.51 ms` |
| **256** | 5 / 1.283 | **100.0000%** | `0.0` | `argmax_raw` | 100.0% | 100.0% | 100.0% | 0.4078 | `0.02 ms` / `0.03 ms` |
| **256** | 5 / 1.283 | **100.0000%** | `0.0` | `argmax_refined` | 100.0% | 100.0% | 100.0% | **0.6782** | `3.52 ms` / `7.82 ms` |
| **256** | 5 / 1.283 | **100.0000%** | `0.0` | `top2_polyphase` | 99.6% | 100.0% | 100.0% | 0.6776 | `6.95 ms` / `9.02 ms` |

Honest pre-registered prediction outcomes (zero post-hoc retuning):
- **`NR1_top2_polyphase_improves_routing_accuracy` (FAIL):** Single-channel `Re(k^H q)` argmax was already **`100.0%`** at `N = 64, 128, 256` (`cos(1.0) ≈ 0.54` exceeds random cross-channel noise on real Layer-23 vectors with mean cosine `-0.0032`). At `N = 256`, `top2_polyphase` flipped 1 near-duplicate query (`99.6%`).
- **`NR2_top2_polyphase_improves_e2e_top1` (FAIL):** Both `argmax` and `top2_polyphase` hit `100.0%` E2E top-1; the meaningful gain from iterative `SolisCore` `polyphase_n3` refinement was **`+0.27` mean cosine** (`0.39–0.41 → 0.66–0.69`).
- **`NR3_anchor_retention_and_step0_preserved` (PASS):** `100.0000%` anchor retention, `0.0` Step-0 diff, `0.721–1.283 MiB` (`<< 50 MiB`).
- **`NR4_cpu_latency_and_zero_gpu0_vram` (PASS):** `+0.00 MiB` GPU 0 delta, `top2_polyphase` CPU `p50 = 6.93–7.08 ms < 10.0 ms`.

---

## 2. Persistent `solisd` Daemon & Opt-In Retrieval Socket

- Implemented [localrsi/daemon/solisd.py](localrsi/daemon/solisd.py) (`InboxStore`, `SolisDaemon`, `SolisDaemonConfig`) and CLI `solis daemon --shm-name strata_platonic_tap --state-dir <dir> --read-only [--retrieval-socket <path>]`.
- Verified in [tests/test_solisd_daemon.py](tests/test_solisd_daemon.py):
  - Survives `/dev/shm` segment absence and reconnects cleanly when the ring appears.
  - Zero dropped frames (`frames_processed == total_published`, `frames_dropped == 0`) over real replayed `Qwen4-35B-A3B` + `Qwen3-1.7B` OOD frames.
  - Handles CRC-32 validation and barge-in flush without crashing.
  - Never mutates `SolisCore` weights mid-conversation (`0.0` max diff); queues high-surprise frames atomically to `inbox.jsonl` + `inbox_vectors.bin`.
  - Opt-in Unix domain retrieval socket (disabled by default) serves `status` and `query` returning top-k matches + `phase_variance` + `mean_lyapunov`.
  - Clean `SIGTERM` shutdown: exit code `0`, writes `solisd_status.json`, unlinks socket, and never unlinks `/dev/shm`.

---

## 3. Unattended Sleep Cycle, Oblique Nullspace Forget & User Agency

- Implemented [localrsi/sleep/sleep_runner.py](localrsi/sleep/sleep_runner.py) (`SleepRunner`, `SleepCycleReceipt`) and CLI `solis sleep --once --state-dir <dir>`, persisting `mitosis_channels.pt` (`weights_only=True`) inside `HouseholdMemoryStore` ([identity.py](localrsi/solis/identity.py)) alongside `solis inspect`, `solis forget <id>`, and `solis rollback <commit_id>`.
- **Real-data bug caught & fixed during Phase 6 testing:** Naive rank-1 subtraction `F - outer(F k, k^H)` leaked slightly into correlated real `Qwen4-35B` Layer-23 siblings (`sib_cos = 0.9848 < 0.99`), causing our own `CommitGate` to reject the sleep cycle cleanly. Upgraded `AutoMitosisConsolidator.forget_episode()` to exact **oblique nullspace projection** (`dF k_keep == 0`), preserving correlated siblings and anchors to floating-point precision while keeping `rel_norm ~ 3.5e-07` (`< 1e-5`).
- Verified in [tests/test_sleep_cycle_e2e.py](tests/test_sleep_cycle_e2e.py):
  - Clean real `Qwen4-35B` sleep commit rejects planted `WORKER_SELF_REPORT`, writes plain-English Markdown + JSON changelogs (`<state-dir>/sleep_logs/<commit_id>.md`), supports `solis inspect`, `solis forget` (`rel_norm < 1e-5`, sibling cosine `>= 0.99`), and `solis rollback <commit_id>` (`0.0` exact max diff).
  - Adversarial NaN corruption during sleep is caught by `finite_check` and rolled back atomically (`rollback_exact_max_diff == 0.0`).

---

## 4. Offline 1-Command `solis demo` & Verification

```text
=== Solis Core Offline Demo ===
  Device / footprint : cpu | 0.3808 MiB (g_kagome=0.0, n_phases=3)
  K=64 unit-sphere   : max_err=4.77e-07 (< 1e-6)
  Dark-cue refinement: static_cos=0.4349 -> K=16_cos=0.7594
  Polyphase OOD flag : ID_var=0.0197 vs OOD_var=0.1047 (5.33x)
  Sleep commit       : committed=True | consolidated=2 | rejected_self_report=1 | anchor_ret=100.0000% | lean_lock=True
  Agency & rollback  : inspect=6 active | forget_rel_norm=2.94e-08 | rollback_diff=0.0e+00
  Elapsed            : 0.745s
```

- `lake build` (`lean/SolisInvariants`): **clean** (0 errors, 0 warnings, 0 `sorry`).
- `.venv/bin/python -m benchmarks.regression_battery`: **7/7 PASS** in `0.1639 s`.
- `.venv/bin/pytest -v tests/`: **108/108 PASS** in `40.68 s` (CPU + RTX 3090 CUDA).
- `.venv/bin/solis demo`: **PASS** in `0.745 s`.
