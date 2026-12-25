/-
  SolisInvariants.StructuralWords
  -------------------------------
  Self-contained Lean 4 formal proofs (zero Mathlib dependency, zero `sorry`s)
  for Solis Core's cross-domain Structural Vocabulary (`W01..W03` — "One Word,
  Many Worlds").

  Each word represents a reusable algebraic/programmatic rewrite motif whose
  domain readings are verified independently by the Lean 4 kernel before
  promotion into `StructuralVocabulary`.
-/
import UnitSphere

namespace SolisInvariants

/-- Minimal self-contained group interface (zero Mathlib dependency). -/
class SolisGroup (G : Type u) where
  mul : G → G → G
  one : G
  inv : G → G
  mul_assoc : ∀ a b c : G, mul (mul a b) c = mul a (mul b c)
  one_mul : ∀ a : G, mul one a = a
  mul_left_inv : ∀ a : G, mul (inv a) a = one

namespace SolisGroup

variable {G : Type u} [SolisGroup G]

theorem mul_right_inv (a : G) : mul a (inv a) = one := by
  have h1 : mul (inv (inv a)) (inv a) = one := mul_left_inv (inv a)
  calc
    mul a (inv a)
      = mul one (mul a (inv a)) := (one_mul _).symm
    _ = mul (mul (inv (inv a)) (inv a)) (mul a (inv a)) := by rw [h1]
    _ = mul (inv (inv a)) (mul (inv a) (mul a (inv a))) := mul_assoc _ _ _
    _ = mul (inv (inv a)) (mul (mul (inv a) a) (inv a)) := by rw [mul_assoc (inv a) a (inv a)]
    _ = mul (inv (inv a)) (mul one (inv a)) := by rw [mul_left_inv]
    _ = mul (inv (inv a)) (inv a) := by rw [one_mul]
    _ = one := h1

theorem mul_one (a : G) : mul a one = a := by
  calc
    mul a one
      = mul a (mul (inv a) a) := by rw [mul_left_inv]
    _ = mul (mul a (inv a)) a := (mul_assoc _ _ _).symm
    _ = mul one a := by rw [mul_right_inv]
    _ = a := one_mul a

theorem inv_unique {a b : G} (h : mul b a = one) : b = inv a := by
  calc
    b = mul b one := (mul_one b).symm
    _ = mul b (mul a (inv a)) := by rw [mul_right_inv]
    _ = mul (mul b a) (inv a) := (mul_assoc _ _ _).symm
    _ = mul one (inv a) := by rw [h]
    _ = inv a := one_mul _

theorem inv_inv (a : G) : inv (inv a) = a :=
  (inv_unique (mul_right_inv a)).symm

theorem mul_inv_rev (a b : G) : inv (mul a b) = mul (inv b) (inv a) := by
  apply Eq.symm
  apply inv_unique
  calc
    mul (mul (inv b) (inv a)) (mul a b)
      = mul (inv b) (mul (inv a) (mul a b)) := mul_assoc _ _ _
    _ = mul (inv b) (mul (mul (inv a) a) b) := by rw [mul_assoc (inv a) a b]
    _ = mul (inv b) (mul one b) := by rw [mul_left_inv]
    _ = mul (inv b) b := by rw [one_mul]
    _ = one := mul_left_inv b

end SolisGroup

/-- Minimal 2x2 matrix over any `SolisField R`. -/
structure Mat2 (R : Type) where
  a11 : R
  a12 : R
  a21 : R
  a22 : R

namespace Mat2

variable {R : Type} [SolisField R]

omit [SolisField R] in
@[ext] theorem ext {A B : Mat2 R}
    (h11 : A.a11 = B.a11) (h12 : A.a12 = B.a12)
    (h21 : A.a21 = B.a21) (h22 : A.a22 = B.a22) : A = B := by
  cases A; cases B; simp_all

def transpose (A : Mat2 R) : Mat2 R :=
  ⟨A.a11, A.a21, A.a12, A.a22⟩

def matMul (A B : Mat2 R) : Mat2 R :=
  ⟨A.a11 * B.a11 + A.a12 * B.a21,
   A.a11 * B.a12 + A.a12 * B.a22,
   A.a21 * B.a11 + A.a22 * B.a21,
   A.a21 * B.a12 + A.a22 * B.a22⟩

omit [SolisField R] in
theorem transpose_transpose (A : Mat2 R) : transpose (transpose A) = A := by
  cases A; rfl

theorem transpose_matMul (A B : Mat2 R) :
    transpose (matMul A B) = matMul (transpose B) (transpose A) := by
  ext <;> unfold transpose matMul <;> simp only [SolisField.mul_comm]

end Mat2

/-! ## W01: "Exchange the two parts" (Contravariant Involution Swap) -/

/-- Abstract W01: any contravariant involution satisfies `inv (op (inv x) (inv y)) = op y x`. -/
theorem w01_contravariant_involution {α : Type u} (op : α → α → α) (inv : α → α)
    (h_contra : ∀ a b : α, inv (op a b) = op (inv b) (inv a))
    (h_invol : ∀ a : α, inv (inv a) = a)
    (x y : α) :
    inv (op (inv x) (inv y)) = op y x := by
  rw [h_contra, h_invol, h_invol]

/-- W01 reading (`list_algebra`): `(x.reverse ++ y.reverse).reverse = y ++ x`. -/
theorem w01_list_exchange {α : Type u} (x y : List α) :
    (x.reverse ++ y.reverse).reverse = y ++ x := by
  exact w01_contravariant_involution List.append List.reverse
    List.reverse_append List.reverse_reverse x y

/-- W01 reading (`group_algebra`): `((x⁻¹) * (y⁻¹))⁻¹ = y * x`. -/
theorem w01_group_exchange {G : Type u} [SolisGroup G] (x y : G) :
    SolisGroup.inv (SolisGroup.mul (SolisGroup.inv x) (SolisGroup.inv y)) =
    SolisGroup.mul y x := by
  exact w01_contravariant_involution SolisGroup.mul SolisGroup.inv
    SolisGroup.mul_inv_rev SolisGroup.inv_inv x y

/-- W01 reading (`matrix_transpose`): `(Aᵀ Bᵀ)ᵀ = B A`. -/
theorem w01_mat2_transpose_exchange {R : Type} [SolisField R] (A B : Mat2 R) :
    Mat2.transpose (Mat2.matMul (Mat2.transpose A) (Mat2.transpose B)) =
    Mat2.matMul B A := by
  exact w01_contravariant_involution Mat2.matMul Mat2.transpose
    Mat2.transpose_matMul Mat2.transpose_transpose A B

/-! ## W02: "Conjugate Transport" (Similarity / Adapter Invariant) -/

/-- W02 reading (`group_algebra`): `(g x g⁻¹)(g y g⁻¹) = g (x y) g⁻¹`. -/
theorem w02_group_conjugate_mul {G : Type u} [SolisGroup G] (g x y : G) :
    SolisGroup.mul
      (SolisGroup.mul (SolisGroup.mul g x) (SolisGroup.inv g))
      (SolisGroup.mul (SolisGroup.mul g y) (SolisGroup.inv g)) =
    SolisGroup.mul (SolisGroup.mul g (SolisGroup.mul x y)) (SolisGroup.inv g) := by
  open SolisGroup in
  calc
    mul (mul (mul g x) (inv g)) (mul (mul g y) (inv g))
      = mul (mul g x) (mul (inv g) (mul (mul g y) (inv g))) := mul_assoc _ _ _
    _ = mul (mul g x) (mul (mul (inv g) (mul g y)) (inv g)) := by rw [mul_assoc (inv g) _ _]
    _ = mul (mul g x) (mul (mul (mul (inv g) g) y) (inv g)) := by rw [mul_assoc (inv g) g y]
    _ = mul (mul g x) (mul (mul one y) (inv g)) := by rw [mul_left_inv]
    _ = mul (mul g x) (mul y (inv g)) := by rw [one_mul]
    _ = mul (mul (mul g x) y) (inv g) := (mul_assoc _ _ _).symm
    _ = mul (mul g (mul x y)) (inv g) := by rw [mul_assoc g x y]

/-- W02 reading (`bijection_code`): composing two codec-conjugated maps cancels the interior round-trip. -/
theorem w02_bijection_conjugate_comp {α : Type u} {β : Type v}
    (enc : α → β) (dec : β → α) (f g : β → β)
    (h_retract : ∀ b : β, enc (dec b) = b)
    (a : α) :
    dec (f (enc (dec (g (enc a))))) = dec (f (g (enc a))) := by
  rw [h_retract]

/-! ## W03: "Cancel the Middle Bridge" (Telescoping Cancellation) -/

/-- W03 reading (`group_algebra`): `(x y⁻¹)(y z) = x z`. -/
theorem w03_group_telescope {G : Type u} [SolisGroup G] (x y z : G) :
    SolisGroup.mul (SolisGroup.mul x (SolisGroup.inv y)) (SolisGroup.mul y z) =
    SolisGroup.mul x z := by
  open SolisGroup in
  calc
    mul (mul x (inv y)) (mul y z)
      = mul x (mul (inv y) (mul y z)) := mul_assoc _ _ _
    _ = mul x (mul (mul (inv y) y) z) := by rw [mul_assoc (inv y) y z]
    _ = mul x (mul one z) := by rw [mul_left_inv]
    _ = mul x z := by rw [one_mul]

/-- W03 reading (`field_algebra`): `(x - y) + (y - z) = x - z`. -/
theorem w03_field_telescope {R : Type} [SolisField R] (x y z : R) :
    (x - y) + (y - z) = x - z := by
  simp only [SolisField.sub_eq_add_neg]
  calc
    (x + -y) + (y + -z)
      = x + (-y + y) + -z := by ac_rfl
    _ = x + 0 + -z := by rw [SolisField.add_left_neg']
    _ = x + -z := by rw [SolisField.add_zero]

/-! ## W04: "Double Involution Cancel" (Self-Inverse Cancellation) -/

/-- W04 reading (`bool_logic`): `!!b = b`. -/
theorem w04_bool_not_not (b : Bool) : !(!b) = b := by
  cases b <;> rfl

/-- W04 reading (`list_algebra`): `xs.reverse.reverse = xs`. -/
theorem w04_list_reverse_reverse {α : Type u} (xs : List α) :
    xs.reverse.reverse = xs := by
  exact List.reverse_reverse xs

/-- W04 reading (`group_algebra`): `(a⁻¹)⁻¹ = a`. -/
theorem w04_group_inv_inv {G : Type u} [SolisGroup G] (a : G) :
    SolisGroup.inv (SolisGroup.inv a) = a := by
  exact SolisGroup.inv_inv a

/-- W04 reading (`field_algebra`): `-(-a) = a`. -/
theorem w04_field_neg_neg {R : Type} [SolisField R] (a : R) :
    -(-a) = a := by
  exact SolisField.neg_neg a

end SolisInvariants
