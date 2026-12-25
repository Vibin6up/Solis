# SolisInvariants (Lean 4)

Formal invariant and cross-domain structural word proofs for `localrsi.solis`
(self-contained Lean `v4.14.0`, zero Mathlib dependency, zero `sorry`s, zero `admit`s).

## Status (Phase 3 — Machine-Verified)

Verified locally with `leanprover/lean4:v4.14.0` (`Lake 5.0.0-410fab7`) via `lake build`
and `localrsi.verify.LeanGate` (0 errors, 0 warnings, 0 `sorry`s):

- `UnitSphere.lean` — Norm preservation (`cayleyStep_normSq`), `K`-step unit-sphere
  invariance (`cayleyOrbit_unit_sphere`), midpoint Cayley identity (`cayleyStep_midpoint_eq`),
  plus anti-vacuity checks over concrete exact rationals `SolisRat`:
  - Non-degenerate witnesses: `unitSphere_nondegenerate_witness`, `unitSphere_orbit_k2_witness`
  - Counterexamples: `eulerStep_fails_unit_sphere_counterexample` (`5 ≠ 1`),
    `brokenCayleyStep_fails_unit_sphere_counterexample` (`2 ≠ 1`)
- `SPEC_LOCK.json` — Immutable SHA-256 lock on invariant definitions and theorem
  statement headers enforced by `LeanGate`, `ActivePlayEngine`, `CommitGate`, and
  `benchmarks/regression_battery.py` (alongside `#print axioms` checks rejecting
  `sorryAx` and any custom `axiom`).
- `JeffreysContraction.lean` — LLG sphere-tangency (`dot_s_llgRhs`), Zeeman dissipation
  (`zeemanRate_eq`, `zeemanRate_nonpos`, `zeemanRate_conservative`), Jeffreys
  two-timescale dissipation (`jeffreysRate_nonpos`), and discrete contraction (`discrete_contraction`).
- `StructuralWords.lean` — Verified cross-domain structural words:
  - `W01`: `w01_contravariant_involution`, `w01_list_exchange`, `w01_group_exchange`, `w01_mat2_transpose_exchange`
  - `W02`: `w02_group_conjugate_mul`, `w02_bijection_conjugate_comp`
  - `W03`: `w03_group_telescope`, `w03_field_telescope`
  - `W04`: `w04_bool_not_not`, `w04_list_reverse_reverse`, `w04_group_inv_inv`, `w04_field_neg_neg`
- `NullspaceMitosis.lean` — Zero-shock growth preserves existing Procrustes keys:
  `mitosis_zero_coupling_exact`, `rankOneNullspaceOp_eq_zero`,
  `nullspace_mitosis_preserves_key`, `mitosisAccum_preserves_key`, `mitosis_block_normSq`.

## Running Verification

```bash
cd lean/SolisInvariants
PATH="$HOME/.elan/bin:$PATH" lake build
```
