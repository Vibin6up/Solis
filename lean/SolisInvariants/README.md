# SolisInvariants (Lean 4)

Formal invariant and cross-domain structural word proofs for `localrsi.solis`
(self-contained Lean `v4.14.0`, zero Mathlib dependency, zero `sorry`s, zero `admit`s).

## Status (Phase 3 — Machine-Verified)

Verified locally with `leanprover/lean4:v4.14.0` (`Lake 5.0.0-410fab7`) via `lake build`
and `localrsi.verify.LeanGate` (0 errors, 0 warnings, 0 `sorry`s):

- `UnitSphere.lean` — Norm preservation (`cayleyStep_normSq`), `K`-step unit-sphere
  invariance (`cayleyOrbit_unit_sphere`), and midpoint Cayley identity (`cayleyStep_midpoint_eq`).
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
