import Lake
open Lake DSL

package SolisInvariants where
  -- Self-contained Lean 4 invariant proofs for Solis Core (zero Mathlib dependency).

@[default_target]
lean_lib SolisInvariants where
  roots := #[`UnitSphere, `JeffreysContraction, `StructuralWords, `NullspaceMitosis, `Phase7Candidates]
