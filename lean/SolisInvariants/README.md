# SolisInvariants (Lean 4)

Formal invariant proofs for `localrsi.solis` (self-contained Lean `v4.14.0`, zero Mathlib dependency, zero `sorry`s).

## Status (Phase 0 — Machine-Verified)

Verified locally with `leanprover/lean4:v4.14.0` (`Lake 5.0.0-410fab7`):
`lake build` → **`Build completed successfully.`** (0 errors, 0 warnings, 0 `sorry`s).

- `UnitSphere.lean` — Verified. Proves norm preservation (`normSq (cayleyStep a s) = normSq s`),
  unit-sphere invariance over arbitrary `K`-step Cayley orbits (`cayleyOrbit_unit_sphere`),
  and the implicit midpoint Cayley relation (`cayleyStep_midpoint_eq`).
- `JeffreysContraction.lean` — Verified. Proves LLG sphere-tangency (`dot_s_llgRhs`),
  exact Zeeman energy dissipation (`zeemanRate_eq`), Lyapunov monotonicity for `α ≥ 0`
  (`zeemanRate_nonpos`), conservative precession limit (`zeemanRate_conservative`),
  Jeffreys two-timescale dissipation bound (`jeffreysRate_nonpos`), and discrete residual
  contraction (`discrete_contraction`).

## Planned Modules

- `NullspaceMitosis.lean` — Zero-shock growth preserves existing Procrustes keys (Phase 3).
- `StructuralWords.lean` — Cross-domain Lean verification of extracted structural words (`W01..Wn`, Phase 2).

## Running Verification

```bash
cd lean/SolisInvariants
PATH="$HOME/.elan/bin:$PATH" lake build
```
