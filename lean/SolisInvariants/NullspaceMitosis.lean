/-
  SolisInvariants.NullspaceMitosis
  --------------------------------
  Self-contained formal Lean 4 proofs (zero Mathlib dependency, zero `sorry`s)
  for Solis Core's zero-shock Nullspace Mitosis growth mechanism:

  1. Zero-coupling identity (`mitosis_zero_coupling_exact`):
     A newly spawned channel with coupling `g = 0` produces output bit-exactly
     identical to the parent operator: `f_k + 0 * aux_k = f_k`.
  2. Exact nullspace preservation (`nullspace_mitosis_preserves_key`):
     Any rank-1 auxiliary channel `x ↦ (n · x) * u` whose direction `n` lies in
     the orthogonal complement of a protected key `k` (`n · k = 0`) leaves the
     parent output on `k` completely unchanged for ALL couplings `g`.
  3. Multi-channel accumulation (`mitosisAccum_preserves_key`):
     By induction over any finite list of nullspace-orthogonal mitosis channels,
     the combined grown operator preserves every protected key exactly.
  4. Orthogonal block energy (`mitosis_block_normSq`):
     When parent and auxiliary outputs are orthogonal (`f_k · aux_k = 0`),
     squared output norm decomposes cleanly: `||f_k + g * aux_k||² = ||f_k||² + g² ||aux_k||²`.
-/
import UnitSphere

namespace SolisInvariants

open SolisField

section NullspaceMitosis

variable {R : Type} [SolisField R]

/-- Combined parent + mitosis channel output `f_k + g * aux_k`. -/
def mitosisOut (f_k aux_k : Vec3 R) (g : R) : Vec3 R :=
  Vec3.add f_k (Vec3.smul g aux_k)

/-- Rank-1 nullspace channel operator `x ↦ (n · x) * u`. -/
def rankOneNullspaceOp (u n x : Vec3 R) : Vec3 R :=
  Vec3.smul (Vec3.dot n x) u

/-- Additive identity for `Vec3`. -/
private def vecZero (R : Type) [SolisField R] : Vec3 R := ⟨0, 0, 0⟩

private theorem vec_add_zero (v : Vec3 R) : Vec3.add v (vecZero R) = v := by
  cases v
  unfold Vec3.add vecZero
  simp only [SolisField.add_zero]

private theorem vec_zero_smul (v : Vec3 R) : Vec3.smul (0 : R) v = vecZero R := by
  cases v
  unfold Vec3.smul vecZero
  simp only [SolisField.zero_mul]

private theorem vec_smul_zero (g : R) : Vec3.smul g (vecZero R) = vecZero R := by
  unfold Vec3.smul vecZero
  simp only [SolisField.mul_zero]

/-- At spawn time (`g = 0`), a mitosis channel leaves parent output exactly unchanged. -/
theorem mitosis_zero_coupling_exact (f_k aux_k : Vec3 R) :
    mitosisOut f_k aux_k 0 = f_k := by
  unfold mitosisOut
  rw [vec_zero_smul, vec_add_zero]

/-- A rank-1 channel with `n · k = 0` contributes zero on protected key `k`. -/
theorem rankOneNullspaceOp_eq_zero (u n k : Vec3 R) (h_orth : Vec3.dot n k = 0) :
    rankOneNullspaceOp u n k = vecZero R := by
  unfold rankOneNullspaceOp
  rw [h_orth, vec_zero_smul]

/-- For any coupling `g`, a nullspace-orthogonal rank-1 channel preserves `k` exactly. -/
theorem nullspace_mitosis_preserves_key (f_k u n k : Vec3 R) (g : R)
    (h_orth : Vec3.dot n k = 0) :
    mitosisOut f_k (rankOneNullspaceOp u n k) g = f_k := by
  unfold mitosisOut
  rw [rankOneNullspaceOp_eq_zero u n k h_orth, vec_smul_zero, vec_add_zero]

/-- A single mitosis channel specification: `(coupling g, value u, nullspace dir n)`. -/
structure MitosisSpec (R : Type) where
  g : R
  u : Vec3 R
  n : Vec3 R

/-- Sequentially accumulate a finite list of rank-1 mitosis channels onto `f_k`. -/
def mitosisAccum (f_k : Vec3 R) (channels : List (MitosisSpec R)) (k : Vec3 R) : Vec3 R :=
  match channels with
  | [] => f_k
  | ch :: rest =>
      mitosisAccum (mitosisOut f_k (rankOneNullspaceOp ch.u ch.n k) ch.g) rest k

/-- Any finite sequence of nullspace-orthogonal mitosis channels preserves `k` exactly. -/
theorem mitosisAccum_preserves_key (f_k : Vec3 R) (channels : List (MitosisSpec R)) (k : Vec3 R)
    (h_all_orth : ∀ ch ∈ channels, Vec3.dot ch.n k = 0) :
    mitosisAccum f_k channels k = f_k := by
  induction channels generalizing f_k with
  | nil => rfl
  | cons ch rest ih =>
      unfold mitosisAccum
      have h_head : Vec3.dot ch.n k = 0 := h_all_orth ch (List.mem_cons_self ch rest)
      have h_rest : ∀ c ∈ rest, Vec3.dot c.n k = 0 :=
        fun c hc => h_all_orth c (List.mem_cons_of_mem ch hc)
      rw [nullspace_mitosis_preserves_key f_k ch.u ch.n k ch.g h_head]
      exact ih f_k h_rest

/-- Pythagorean squared-norm decomposition for orthogonal parent/auxiliary outputs. -/
theorem mitosis_block_normSq (f_k aux_k : Vec3 R) (g : R)
    (h_orth : Vec3.dot f_k aux_k = 0) :
    Vec3.normSq (mitosisOut f_k aux_k g) =
      Vec3.normSq f_k + g * g * Vec3.normSq aux_k := by
  unfold mitosisOut Vec3.normSq Vec3.dot Vec3.add Vec3.smul
  have h_cross :
      f_k.x * (g * aux_k.x) + f_k.y * (g * aux_k.y) + f_k.z * (g * aux_k.z) = 0 := by
    calc
      f_k.x * (g * aux_k.x) + f_k.y * (g * aux_k.y) + f_k.z * (g * aux_k.z)
        = g * (f_k.x * aux_k.x) + g * (f_k.y * aux_k.y) + g * (f_k.z * aux_k.z) := by
          simp only [SolisField.mul_left_comm]
      _ = g * (f_k.x * aux_k.x + f_k.y * aux_k.y + f_k.z * aux_k.z) := by
          simp only [← SolisField.left_distrib]
      _ = g * 0 := by
          have : f_k.x * aux_k.x + f_k.y * aux_k.y + f_k.z * aux_k.z = 0 := h_orth
          rw [this]
      _ = 0 := SolisField.mul_zero g
  simp only [SolisField.left_distrib, SolisField.right_distrib]
  calc
    (f_k.x * f_k.x + (g * aux_k.x) * f_k.x + (f_k.x * (g * aux_k.x) + (g * aux_k.x) * (g * aux_k.x)))
      + (f_k.y * f_k.y + (g * aux_k.y) * f_k.y + (f_k.y * (g * aux_k.y) + (g * aux_k.y) * (g * aux_k.y)))
      + (f_k.z * f_k.z + (g * aux_k.z) * f_k.z + (f_k.z * (g * aux_k.z) + (g * aux_k.z) * (g * aux_k.z)))
      = (f_k.x * f_k.x + f_k.y * f_k.y + f_k.z * f_k.z)
        + (f_k.x * (g * aux_k.x) + f_k.y * (g * aux_k.y) + f_k.z * (g * aux_k.z))
        + (f_k.x * (g * aux_k.x) + f_k.y * (g * aux_k.y) + f_k.z * (g * aux_k.z))
        + ((g * aux_k.x) * (g * aux_k.x) + (g * aux_k.y) * (g * aux_k.y) + (g * aux_k.z) * (g * aux_k.z)) := by
          simp only [SolisField.mul_comm (g * aux_k.x) f_k.x,
                     SolisField.mul_comm (g * aux_k.y) f_k.y,
                     SolisField.mul_comm (g * aux_k.z) f_k.z]
          ac_rfl
    _ = (f_k.x * f_k.x + f_k.y * f_k.y + f_k.z * f_k.z) + 0 + 0
        + ((g * g) * (aux_k.x * aux_k.x) + (g * g) * (aux_k.y * aux_k.y) + (g * g) * (aux_k.z * aux_k.z)) := by
          rw [h_cross]
          have hgx : (g * aux_k.x) * (g * aux_k.x) = (g * g) * (aux_k.x * aux_k.x) := by ac_rfl
          have hgy : (g * aux_k.y) * (g * aux_k.y) = (g * g) * (aux_k.y * aux_k.y) := by ac_rfl
          have hgz : (g * aux_k.z) * (g * aux_k.z) = (g * g) * (aux_k.z * aux_k.z) := by ac_rfl
          rw [hgx, hgy, hgz]
    _ = (f_k.x * f_k.x + f_k.y * f_k.y + f_k.z * f_k.z)
        + ((g * g) * (aux_k.x * aux_k.x) + (g * g) * (aux_k.y * aux_k.y) + (g * g) * (aux_k.z * aux_k.z)) := by
          simp only [SolisField.add_zero]

end NullspaceMitosis

end SolisInvariants
