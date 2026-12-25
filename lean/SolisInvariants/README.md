# SolisInvariants (Lean 4)

Formal invariant proofs for `localrsi.solis`.

## Status (Phase 0)

- `UnitSphere.lean` — Drafted (self-contained, zero Mathlib dependency, zero `sorry`s).
  Proves norm preservation (`normSq (cayleyStep a s) = normSq s`), unit-sphere
  invariance over arbitrary `K`-step Cayley orbits, and the implicit midpoint
  Cayley relation.
  **Verification status:** Not yet compiled with `lake build` in this environment
  because `lean` / `lake` / `elan` are not installed on this host.

## Planned Modules

- `JeffreysContraction.lean` — Damping invariant & Lyapunov stability.
- `NullspaceMitosis.lean` — Zero-shock growth preserves existing Procrustes keys.
- `StructuralWords.lean` — Cross-domain Lean verification of extracted structural words (`W01..Wn`).

## Running Verification

Once Lean 4 (`elan`) is installed (or via Kimina Lean Server / LeanInteract):

```bash
cd lean/SolisInvariants
lake build
```
