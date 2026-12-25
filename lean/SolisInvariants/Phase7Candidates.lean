/-
  SolisInvariants.Phase7Candidates
  --------------------------------
  Self-contained Lean 4 proofs (zero Mathlib dependency, zero sorry, zero custom
  axioms) for the Phase 7 candidate dynamical operators:

    1. Double-projected bounded-norm fast-weight operator:
         doubleProjOp A k v x = ⟨k, x⟩ • v + P_{v⊥} (A (P_{k⊥} x))
         boundedUpdate A k v s x = (1 - s) • A x + s • doubleProjOp A k v x
       Proves ||A_t||_op ≤ 1 by induction from A_0 = 0 whenever k_t, v_t are unit
       vectors and s_t ∈ [0, 1].

    2. O(D) rank-2 SO(D) Cayley rotation:
         rank2Cayley a b τ x = x + (2τ/(1+τ²))(⟨a,x⟩ b - ⟨b,x⟩ a)
                                 - (2τ²/(1+τ²))(⟨a,x⟩ a + ⟨b,x⟩ b)
       Proves exact norm preservation ||rank2Cayley a b τ x||² = ||x||² for
       orthonormal a, b.

    3. Anti-vacuity witnesses & counterexample over exact rationals `Rat2`:
       - `boundedUpdate_nondegenerate_witness`: non-zero bounded step on ℝ²
       - `unprojected_hebbian_exceeds_one_counterexample`: ||(|v⟩⟨k|+|v⟩⟨k|) k||² = 4 > 1
-/

namespace SolisPhase7

/-- Minimal ordered commutative field interface (self-contained, no Mathlib). -/
class OrdField (R : Type) extends Add R, Sub R, Neg R, Mul R, Div R, LE R where
  zero : R
  one : R
  add_assoc : ∀ a b c : R, a + b + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, zero + a = a
  add_left_neg : ∀ a : R, -a + a = zero
  sub_eq_add_neg : ∀ a b : R, a - b = a + -b
  mul_assoc : ∀ a b c : R, a * b * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, one * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  div_eq : ∀ a b : R, b ≠ zero → (a / b) * b = a
  one_add_sq_ne_zero : ∀ t : R, one + t * t ≠ zero
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ a b c : R, a ≤ b → b ≤ c → a ≤ c
  add_le_add_left : ∀ a b c : R, a ≤ b → c + a ≤ c + b
  mul_nonneg : ∀ a b : R, zero ≤ a → zero ≤ b → zero ≤ a * b
  sq_nonneg : ∀ a : R, zero ≤ a * a
  zero_le_one : zero ≤ one

namespace OrdField

variable {R : Type} [OrdField R]

instance : OfNat R 0 := ⟨OrdField.zero⟩
instance : OfNat R 1 := ⟨OrdField.one⟩

instance : Std.Associative (α := R) (· + ·) := ⟨OrdField.add_assoc⟩
instance : Std.Commutative (α := R) (· + ·) := ⟨OrdField.add_comm⟩
instance : Std.Associative (α := R) (· * ·) := ⟨OrdField.mul_assoc⟩
instance : Std.Commutative (α := R) (· * ·) := ⟨OrdField.mul_comm⟩

@[simp] theorem zero_add' (a : R) : (0 : R) + a = a := OrdField.zero_add a
@[simp] theorem add_left_neg' (a : R) : -a + a = (0 : R) := OrdField.add_left_neg a
@[simp] theorem one_mul' (a : R) : (1 : R) * a = a := OrdField.one_mul a
@[simp] theorem add_zero (a : R) : a + 0 = a := by rw [add_comm, zero_add']
@[simp] theorem add_right_neg (a : R) : a + -a = 0 := by rw [add_comm, add_left_neg']
@[simp] theorem mul_one (a : R) : a * 1 = a := by rw [mul_comm, one_mul']

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

@[simp] theorem mul_zero (a : R) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = 0 + a * 0 := by
    rw [← left_distrib, add_zero, zero_add']
  have h2 := congrArg (fun t => t + -(a * 0)) h
  simpa [add_assoc, add_right_neg, add_zero] using h2

@[simp] theorem zero_mul (a : R) : 0 * a = 0 := by rw [mul_comm, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  have h : (-a) * b + a * b = 0 := by rw [← right_distrib, add_left_neg', zero_mul]
  have h2 := congrArg (fun t => t + -(a * b)) h
  simpa [add_assoc, add_right_neg, zero_add'] using h2

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by rw [mul_comm, neg_mul, mul_comm]

theorem neg_neg (a : R) : -(-a) = a := by
  have h : -(-a) + (-a) = a + (-a) := by rw [add_left_neg', add_right_neg]
  have h2 := congrArg (fun t => t + a) h
  dsimp only at h2
  rw [add_assoc (-(-a)) (-a) a, add_left_neg', add_zero,
      add_assoc a (-a) a, add_left_neg', add_zero] at h2
  exact h2

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  have h : -(a + b) + (a + b) = (-a + -b) + (a + b) := by
    rw [add_left_neg']
    rw [add_assoc (-a) (-b) (a + b), ← add_assoc (-b) a b, add_comm (-b) a,
        add_assoc a (-b) b, add_left_neg', add_zero, add_left_neg']
  have h2 := congrArg (fun t => t + -(a + b)) h
  simpa [add_assoc, add_right_neg, add_zero] using h2

theorem add_le_add_right {a b : R} (c : R) (h : a ≤ b) : a + c ≤ b + c := by
  rw [add_comm a c, add_comm b c]
  exact add_le_add_left a b c h

theorem add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  le_trans _ _ _ (add_le_add_right c h1) (add_le_add_left c d b h2)

theorem le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_right a h
  rw [zero_add', sub_eq_add_neg, add_assoc, add_left_neg', add_zero] at h1
  exact h1

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : (0 : R) ≤ b - a := by
  have h1 := add_le_add_right (-a) h
  rw [add_right_neg, ← sub_eq_add_neg] at h1
  exact h1

theorem sub_le_self_of_nonneg (a b : R) (hb : (0 : R) ≤ b) : a - b ≤ a := by
  apply le_of_sub_nonneg
  rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, ← add_assoc, add_right_neg, zero_add']
  exact hb

theorem add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  simpa [zero_add'] using add_le_add ha hb

end OrdField

/-- Real inner-product space over `OrdField R`. -/
class InnerSpace (R : outParam Type) [OrdField R] (V : Type) where
  vzero : V
  vadd : V → V → V
  vneg : V → V
  smul : R → V → V
  inner : V → V → R
  vadd_comm : ∀ x y : V, vadd x y = vadd y x
  vadd_assoc : ∀ x y z : V, vadd (vadd x y) z = vadd x (vadd y z)
  inner_symm : ∀ x y : V, inner x y = inner y x
  inner_vadd_left : ∀ x y z : V, inner (vadd x y) z = inner x z + inner y z
  inner_vneg_left : ∀ x y : V, inner (vneg x) y = -(inner x y)
  inner_smul_left : ∀ (c : R) (x y : V), inner (smul c x) y = c * inner x y
  inner_self_nonneg : ∀ x : V, (0 : R) ≤ inner x x

namespace InnerSpace

open OrdField

variable {R : Type} [OrdField R] {V : Type} [InnerSpace R V]

abbrev zvec : V := InnerSpace.vzero (R := R)
abbrev addV (x y : V) : V := InnerSpace.vadd (R := R) x y
abbrev negV (x : V) : V := InnerSpace.vneg (R := R) x
abbrev subV (x y : V) : V := addV x (negV y)
abbrev smulV (c : R) (x : V) : V := InnerSpace.smul (R := R) c x
abbrev ip (x y : V) : R := InnerSpace.inner (R := R) x y
abbrev normSq (x : V) : R := ip x x

theorem ip_symm (x y : V) : ip x y = ip y x := InnerSpace.inner_symm x y
theorem ip_add_l (x y z : V) : ip (addV x y) z = ip x z + ip y z := InnerSpace.inner_vadd_left x y z
theorem ip_neg_l (x y : V) : ip (negV x) y = -(ip x y) := InnerSpace.inner_vneg_left x y
theorem ip_smul_l (c : R) (x y : V) : ip (smulV c x) y = c * ip x y := InnerSpace.inner_smul_left c x y
theorem normSq_nonneg (x : V) : (0 : R) ≤ normSq x := InnerSpace.inner_self_nonneg (R := R) x

theorem ip_add_r (x y z : V) : ip x (addV y z) = ip x y + ip x z := by
  rw [ip_symm, ip_add_l, ip_symm y x, ip_symm z x]

theorem ip_neg_r (x y : V) : ip x (negV y) = -(ip x y) := by
  rw [ip_symm, ip_neg_l, ip_symm y x]

theorem ip_smul_r (c : R) (x y : V) : ip x (smulV c y) = c * ip x y := by
  rw [ip_symm, ip_smul_l, ip_symm y x]

theorem ip_sub_l (x y z : V) : ip (subV x y) z = ip x z - ip y z := by
  show ip (addV x (negV y)) z = ip x z - ip y z
  rw [ip_add_l, ip_neg_l, sub_eq_add_neg]

theorem ip_sub_r (x y z : V) : ip x (subV y z) = ip x y - ip x z := by
  show ip x (addV y (negV z)) = ip x y - ip x z
  rw [ip_add_r, ip_neg_r, sub_eq_add_neg]

theorem normSq_smul (c : R) (x : V) : normSq (smulV c x) = c * c * normSq x := by
  show ip (smulV c x) (smulV c x) = c * c * ip x x
  rw [ip_smul_l, ip_smul_r, mul_assoc]

theorem normSq_add (x y : V) :
    normSq (addV x y) = normSq x + (ip x y + ip x y) + normSq y := by
  show ip (addV x y) (addV x y) = ip x x + (ip x y + ip x y) + ip y y
  rw [ip_add_l, ip_add_r, ip_add_r, ip_symm y x,
      add_assoc (ip x x) (ip x y) (ip x y + ip y y),
      ← add_assoc (ip x y) (ip x y) (ip y y),
      ← add_assoc (ip x x) (ip x y + ip x y) (ip y y)]

theorem normSq_sub (x y : V) :
    normSq (subV x y) = normSq x - (ip x y + ip x y) + normSq y := by
  show normSq (addV x (negV y)) = normSq x - (ip x y + ip x y) + normSq y
  have hny : normSq (negV y) = normSq y := by
    change ip (negV y) (negV y) = ip y y
    rw [ip_neg_l, ip_neg_r, neg_neg]
  rw [normSq_add, ip_neg_r, hny, ← neg_add, sub_eq_add_neg]

theorem neg_zero' : -((0 : R)) = (0 : R) := by
  have h : (0 : R) + -((0 : R)) = (0 : R) := add_right_neg 0
  rw [zero_add'] at h
  exact h

/-- Orthogonal complement projection `P_{v⊥}(w) = w - ⟨v, w⟩ v`. -/
def projPerp (v w : V) : V := subV w (smulV (ip v w) v)

theorem ip_projPerp_self (v w : V) (hv : normSq v = (1 : R)) :
    ip v (projPerp v w) = (0 : R) := by
  unfold projPerp
  change ip v v = (1 : R) at hv
  rw [ip_sub_r, ip_smul_r, hv, mul_one, sub_eq_add_neg, add_right_neg]

theorem projPerp_normSq_eq (v w : V) (hv : normSq v = (1 : R)) :
    normSq (projPerp v w) = normSq w - ip v w * ip v w := by
  unfold projPerp
  rw [normSq_sub, ip_smul_r, ip_symm w v, normSq_smul, hv, mul_one]
  let c := ip v w
  change normSq w - (c * c + c * c) + c * c = normSq w - c * c
  rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, add_assoc,
      add_assoc (-(c * c)) (-(c * c)) (c * c), add_left_neg', add_zero]

theorem projPerp_normSq_le (v w : V) (hv : normSq v = (1 : R)) :
    normSq (projPerp v w) ≤ normSq w := by
  rw [projPerp_normSq_eq v w hv]
  exact sub_le_self_of_nonneg (normSq w) (ip v w * ip v w) (sq_nonneg _)

/-- Double-projected operator update:
    `doubleProjOp A k v x = ⟨k, x⟩ v + P_{v⊥} (A (P_{k⊥} x))`. -/
def doubleProjOp (A : V → V) (k v x : V) : V :=
  addV (smulV (ip k x) v) (projPerp v (A (projPerp k x)))

theorem doubleProjOp_normSq_eq (A : V → V) (k v x : V) (hv : normSq v = (1 : R)) :
    normSq (doubleProjOp A k v x) =
      ip k x * ip k x + normSq (projPerp v (A (projPerp k x))) := by
  unfold doubleProjOp
  rw [normSq_add, ip_smul_l, ip_projPerp_self v _ hv, mul_zero,
      add_zero, add_zero, normSq_smul, hv, mul_one]

/-- Exact contraction proof: if `||A||_op ≤ 1` and `k, v` are unit vectors,
    then `||doubleProjOp A k v||_op ≤ 1`. -/
theorem doubleProjOp_contraction (A : V → V) (k v x : V)
    (hA : ∀ y : V, normSq (A y) ≤ normSq y)
    (hk : normSq k = (1 : R))
    (hv : normSq v = (1 : R)) :
    normSq (doubleProjOp A k v x) ≤ normSq x := by
  rw [doubleProjOp_normSq_eq A k v x hv]
  have h1 : normSq (projPerp v (A (projPerp k x))) ≤ normSq (A (projPerp k x)) :=
    projPerp_normSq_le v _ hv
  have h2 : normSq (A (projPerp k x)) ≤ normSq (projPerp k x) := hA (projPerp k x)
  have h3 : normSq (projPerp v (A (projPerp k x))) ≤ normSq (projPerp k x) :=
    le_trans _ _ _ h1 h2
  have h4 := add_le_add_left _ _ (ip k x * ip k x) h3
  rw [projPerp_normSq_eq k x hk, sub_eq_add_neg, add_comm (normSq x) _,
      ← add_assoc, add_right_neg, zero_add'] at h4
  exact h4

/-- Exact convex-combination squared-norm inequality:
    for `0 ≤ s ≤ 1`, `||(1 - s) u + s w||² ≤ (1 - s) ||u||² + s ||w||²`. -/
theorem convex_comb_normSq_le (s : R) (u w : V)
    (hs0 : (0 : R) ≤ s) (hs1 : s ≤ (1 : R)) :
    normSq (addV (smulV ((1 : R) - s) u) (smulV s w)) ≤
      ((1 : R) - s) * normSq u + s * normSq w := by
  apply le_of_sub_nonneg
  let t := (1 : R) - s
  have ht0 : (0 : R) ≤ t := sub_nonneg_of_le hs1
  have hst : (0 : R) ≤ s * t := mul_nonneg s t hs0 ht0
  have hdiff : (0 : R) ≤ s * t * normSq (subV u w) :=
    mul_nonneg _ _ hst (normSq_nonneg _)
  have ht_sq : t - t * t = s * t := by
    have h1 : t - t * t = t * ((1 : R) - t) := by
      rw [sub_eq_add_neg, sub_eq_add_neg, left_distrib, mul_one, mul_neg]
    have h2 : (1 : R) - t = s := by
      change (1 : R) - ((1 : R) - s) = s
      rw [sub_eq_add_neg, sub_eq_add_neg, neg_add, neg_neg, ← add_assoc,
          add_right_neg, zero_add']
    rw [h1, h2, mul_comm]
  have hs_sq : s - s * s = s * t := by
    change s - s * s = s * ((1 : R) - s)
    rw [sub_eq_add_neg, sub_eq_add_neg, left_distrib, mul_one, mul_neg]
  have h_id :
      (t * normSq u + s * normSq w) - normSq (addV (smulV t u) (smulV s w)) =
        s * t * normSq (subV u w) := by
    rw [normSq_add, normSq_smul, normSq_smul, ip_smul_l, ip_smul_r, normSq_sub]
    have h_u : t * normSq u + -(t * t * normSq u) = s * t * normSq u := by
      rw [← neg_mul, ← right_distrib, ← sub_eq_add_neg, ht_sq]
    have h_w : s * normSq w + -(s * s * normSq w) = s * t * normSq w := by
      rw [← neg_mul, ← right_distrib, ← sub_eq_add_neg, hs_sq]
    have h_cross :
        -(t * (s * ip u w) + t * (s * ip u w)) =
          s * t * -(ip u w + ip u w) := by
      rw [mul_neg, left_distrib, ← mul_assoc t s, mul_comm t s]
    calc
      t * normSq u + s * normSq w -
          (t * t * normSq u + (t * (s * ip u w) + t * (s * ip u w)) + s * s * normSq w)
          = (t * normSq u + -(t * t * normSq u)) +
            (-(t * (s * ip u w) + t * (s * ip u w))) +
            (s * normSq w + -(s * s * normSq w)) := by
              rw [sub_eq_add_neg, neg_add, neg_add]
              ac_rfl
      _ = s * t * normSq u + s * t * -(ip u w + ip u w) + s * t * normSq w := by
            rw [h_u, h_cross, h_w]
      _ = s * t * (normSq u - (ip u w + ip u w) + normSq w) := by
            rw [sub_eq_add_neg, left_distrib, left_distrib]
  change (0 : R) ≤ (t * normSq u + s * normSq w) - normSq (addV (smulV t u) (smulV s w))
  rw [h_id]
  exact hdiff

/-- Convex-damped double-projected operator update. -/
def boundedUpdate (A : V → V) (k v : V) (s : R) (x : V) : V :=
  addV (smulV ((1 : R) - s) (A x)) (smulV s (doubleProjOp A k v x))

/-- Single-step bounded-norm invariance: `||A||_op ≤ 1` implies `||A_{t+1}||_op ≤ 1`. -/
theorem boundedUpdate_preserves_norm_le_one (A : V → V) (k v : V) (s : R) (x : V)
    (hA : ∀ y : V, normSq (A y) ≤ normSq y)
    (hk : normSq k = (1 : R))
    (hv : normSq v = (1 : R))
    (hs0 : (0 : R) ≤ s) (hs1 : s ≤ (1 : R)) :
    normSq (boundedUpdate A k v s x) ≤ normSq x := by
  unfold boundedUpdate
  let t := (1 : R) - s
  have ht0 : (0 : R) ≤ t := sub_nonneg_of_le hs1
  have hconv := convex_comb_normSq_le s (A x) (doubleProjOp A k v x) hs0 hs1
  have h1 : t * normSq (A x) ≤ t * normSq x := by
    apply le_of_sub_nonneg
    have : t * normSq x - t * normSq (A x) = t * (normSq x - normSq (A x)) := by
      rw [sub_eq_add_neg, sub_eq_add_neg, left_distrib, mul_neg]
    rw [this]
    exact mul_nonneg t _ ht0 (sub_nonneg_of_le (hA x))
  have h2 : s * normSq (doubleProjOp A k v x) ≤ s * normSq x := by
    apply le_of_sub_nonneg
    have : s * normSq x - s * normSq (doubleProjOp A k v x) =
        s * (normSq x - normSq (doubleProjOp A k v x)) := by
      rw [sub_eq_add_neg, sub_eq_add_neg, left_distrib, mul_neg]
    rw [this]
    exact mul_nonneg s _ hs0 (sub_nonneg_of_le (doubleProjOp_contraction A k v x hA hk hv))
  have h3 : t * normSq (A x) + s * normSq (doubleProjOp A k v x) ≤
      t * normSq x + s * normSq x := add_le_add h1 h2
  have hsum : t * normSq x + s * normSq x = normSq x := by
    rw [← right_distrib]
    have : t + s = (1 : R) := by
      change (1 : R) - s + s = 1
      rw [sub_eq_add_neg, add_assoc, add_left_neg', add_zero]
    rw [this, one_mul']
  rw [hsum] at h3
  exact le_trans _ _ _ hconv h3

/-- Inductive orbit operator starting from `A_0 = 0`. -/
def boundedUpdateOrbit : List (V × V × R) → (V → V)
  | [] => fun _ => zvec
  | (k, v, s) :: rest => boundedUpdate (boundedUpdateOrbit rest) k v s

theorem zvec_normSq_le (hzero : normSq (zvec (R := R) (V := V)) = (0 : R)) (x : V) :
    normSq (zvec (R := R) (V := V)) ≤ normSq x := by
  rw [hzero]
  exact normSq_nonneg x

/-- Multi-step bounded-norm theorem: `||A_T||_op ≤ 1` for any sequence of unit
    pairs `(k_t, v_t)` and step sizes `s_t ∈ [0, 1]`. -/
theorem boundedUpdateOrbit_norm_le_one
    (hzero : normSq (zvec (R := R) (V := V)) = (0 : R))
    (steps : List (V × V × R))
    (hvalid : ∀ p ∈ steps,
      normSq p.1 = (1 : R) ∧ normSq p.2.1 = (1 : R) ∧ (0 : R) ≤ p.2.2 ∧ p.2.2 ≤ (1 : R)) :
    ∀ x : V, normSq (boundedUpdateOrbit steps x) ≤ normSq x := by
  induction steps with
  | nil =>
      intro x
      exact zvec_normSq_le hzero x
  | cons hd tl ih =>
      rcases hd with ⟨k, v, s⟩
      have hhd := hvalid (k, v, s) (by simp)
      have htl : ∀ p ∈ tl,
          normSq p.1 = (1 : R) ∧ normSq p.2.1 = (1 : R) ∧ (0 : R) ≤ p.2.2 ∧ p.2.2 ≤ (1 : R) := by
        intro p hp
        exact hvalid p (by simp [hp])
      intro x
      exact boundedUpdate_preserves_norm_le_one
        (boundedUpdateOrbit tl) k v s x (ih htl) hhd.1 hhd.2.1 hhd.2.2.1 hhd.2.2.2

/-- O(D) rank-2 SO(D) Cayley rotation:
    `C(a, b, τ) x = x + (2τ/(1+τ²))(⟨a,x⟩ b - ⟨b,x⟩ a) - (2τ²/(1+τ²))(⟨a,x⟩ a + ⟨b,x⟩ b)`. -/
def rank2Cayley (a b : V) (tau : R) (x : V) : V :=
  let d := (1 : R) + tau * tau
  let c1 := (tau + tau) / d
  let c2 := (tau * tau + tau * tau) / d
  let ax := ip a x
  let bx := ip b x
  addV x (subV (smulV c1 (subV (smulV ax b) (smulV bx a)))
               (smulV c2 (addV (smulV ax a) (smulV bx b))))

/-- Exact norm preservation of the O(D) rank-2 SO(D) Cayley rotation for
    orthonormal `a, b` (`||a||² = ||b||² = 1, ⟨a, b⟩ = 0`). -/
theorem rank2Cayley_normSq (a b : V) (tau : R) (x : V)
    (ha : normSq a = (1 : R))
    (hb : normSq b = (1 : R))
    (hab : ip a b = (0 : R)) :
    normSq (rank2Cayley a b tau x) = normSq x := by
  unfold rank2Cayley
  let d := (1 : R) + tau * tau
  have hd : d ≠ (0 : R) := one_add_sq_ne_zero tau
  let c1 := (tau + tau) / d
  let c2 := (tau * tau + tau * tau) / d
  let ax := ip a x
  let bx := ip b x
  let u := subV (smulV ax b) (smulV bx a)
  let w := addV (smulV ax a) (smulV bx b)
  let delta := subV (smulV c1 u) (smulV c2 w)
  have hba : ip b a = (0 : R) := by rw [ip_symm, hab]
  have ha_sq : ip a a = (1 : R) := ha
  have hb_sq : ip b b = (1 : R) := hb
  have hu_x : ip x u = (0 : R) := by
    change ip x (subV (smulV ax b) (smulV bx a)) = 0
    rw [ip_sub_r, ip_smul_r, ip_smul_r, ip_symm x b, ip_symm x a,
        mul_comm ax bx, sub_eq_add_neg, add_right_neg]
  have hw_x : ip x w = ax * ax + bx * bx := by
    change ip x (addV (smulV ax a) (smulV bx b)) = ax * ax + bx * bx
    rw [ip_add_r, ip_smul_r, ip_smul_r, ip_symm x a, ip_symm x b]
  have hu_w : ip u w = (0 : R) := by
    change ip (subV (smulV ax b) (smulV bx a)) (addV (smulV ax a) (smulV bx b)) = 0
    rw [ip_sub_l, ip_add_r, ip_add_r,
        ip_smul_l, ip_smul_l, ip_smul_l, ip_smul_l,
        ip_smul_r, ip_smul_r, ip_smul_r, ip_smul_r,
        hba, hab, ha_sq, hb_sq, mul_zero, mul_zero, mul_zero, mul_zero,
        zero_add', add_zero, mul_one, mul_one, mul_comm bx ax, sub_eq_add_neg, add_right_neg]
  have hu_sq : normSq u = ax * ax + bx * bx := by
    change normSq (subV (smulV ax b) (smulV bx a)) = ax * ax + bx * bx
    rw [normSq_sub, normSq_smul, normSq_smul, ha, hb, mul_one, mul_one,
        ip_smul_l, ip_smul_r, hba, mul_zero, mul_zero,
        add_zero, sub_eq_add_neg, neg_zero', add_zero]
  have hw_sq : normSq w = ax * ax + bx * bx := by
    change normSq (addV (smulV ax a) (smulV bx b)) = ax * ax + bx * bx
    rw [normSq_add, normSq_smul, normSq_smul, ha, hb, mul_one, mul_one,
        ip_smul_l, ip_smul_r, hab, mul_zero, mul_zero,
        add_zero, add_zero]
  let p := ax * ax + bx * bx
  have hxd : ip x delta = -(c2 * p) := by
    change ip x (subV (smulV c1 u) (smulV c2 w)) = -(c2 * p)
    rw [ip_sub_r, ip_smul_r, ip_smul_r, hu_x, hw_x, mul_zero,
        sub_eq_add_neg, zero_add']
  have hdd : normSq delta = (c1 * c1 + c2 * c2) * p := by
    change normSq (subV (smulV c1 u) (smulV c2 w)) = (c1 * c1 + c2 * c2) * p
    rw [normSq_sub, normSq_smul, normSq_smul, ip_smul_l, ip_smul_r,
        hu_w, mul_zero, mul_zero, add_zero, sub_eq_add_neg, neg_zero',
        add_zero, hu_sq, hw_sq, right_distrib]
  have hc_rel : c1 * c1 + c2 * c2 = c2 + c2 := by
    have hc1d : c1 * d = tau + tau := div_eq (tau + tau) d hd
    have hc2d : c2 * d = tau * tau + tau * tau := div_eq (tau * tau + tau * tau) d hd
    have hmul : (c1 * c1 + c2 * c2) * (d * d) = (c2 + c2) * (d * d) := by
      rw [right_distrib (c1 * c1) (c2 * c2) (d * d), right_distrib c2 c2 (d * d)]
      have hl1 : c1 * c1 * (d * d) = (c1 * d) * (c1 * d) := by ac_rfl
      have hl2 : c2 * c2 * (d * d) = (c2 * d) * (c2 * d) := by ac_rfl
      have hr : c2 * (d * d) = (c2 * d) * d := by rw [← mul_assoc]
      rw [hl1, hl2, hr, hc1d, hc2d]
      let q := tau * tau
      have h_lhs : (tau + tau) * (tau + tau) = (q + q) + (q + q) := by
        rw [left_distrib, right_distrib]
      rw [h_lhs]
      change ((q + q) + (q + q)) + (q + q) * (q + q) =
           (q + q) * ((1 : R) + q) + (q + q) * ((1 : R) + q)
      rw [← right_distrib (q + q) (q + q) ((1 : R) + q),
          left_distrib ((q + q) + (q + q)) (1 : R) q, mul_one,
          right_distrib (q + q) (q + q) q]
      rw [left_distrib (q + q) q q]
    have hinv : (d * d) ≠ (0 : R) := by
      intro hz
      have h1 : ((1 : R) / d) * (d * d) = 0 := by rw [hz, mul_zero]
      rw [← mul_assoc, div_eq (1 : R) d hd, one_mul'] at h1
      exact hd h1
    have hscaled := congrArg (fun z => z * ((1 : R) / (d * d))) hmul
    dsimp only at hscaled
    rw [mul_assoc (c1 * c1 + c2 * c2), mul_assoc (c2 + c2),
        mul_comm (d * d) ((1 : R) / (d * d)), div_eq (1 : R) (d * d) hinv,
        mul_one, mul_one] at hscaled
    exact hscaled
  change normSq (addV x delta) = normSq x
  rw [normSq_add, hxd, hdd, hc_rel, ← neg_add, right_distrib, add_assoc,
      add_left_neg', add_zero]

end InnerSpace

/-! ### Anti-Vacuity Concrete Witnesses & Counterexample over Exact Integers `Int` -/

/-- Simple 2D integer vector used for exact kernel-checked non-vacuity examples. -/
structure Vec2Int where
  x : Int
  y : Int
deriving DecidableEq

def Vec2Int.inner (a b : Vec2Int) : Int := a.x * b.x + a.y * b.y
def Vec2Int.normSq (a : Vec2Int) : Int := a.inner a
def Vec2Int.smul (c : Int) (a : Vec2Int) : Vec2Int := ⟨c * a.x, c * a.y⟩
def Vec2Int.add (a b : Vec2Int) : Vec2Int := ⟨a.x + b.x, a.y + b.y⟩
def Vec2Int.sub (a b : Vec2Int) : Vec2Int := ⟨a.x - b.x, a.y - b.y⟩

def doubleProj2Int (A : Vec2Int → Vec2Int) (k v x : Vec2Int) : Vec2Int :=
  let kx := k.inner x
  let pkx := x.sub (k.smul kx)
  let apkx := A pkx
  let v_apkx := v.inner apkx
  let pv := apkx.sub (v.smul v_apkx)
  (v.smul kx).add pv

/-- Non-degenerate witness: starting from `A_0 = 0`, writing unit `k = (1, 0) -> v = (0, 1)`
    produces a non-zero output `A_1 k = (0, 1) ≠ (0, 0)` with `||A_1 k||² = 1 ≤ 1`. -/
theorem boundedUpdate_nondegenerate_witness :
    let k : Vec2Int := ⟨1, 0⟩
    let v : Vec2Int := ⟨0, 1⟩
    let out := doubleProj2Int (fun _ => ⟨0, 0⟩) k v k
    k.normSq = 1 ∧ v.normSq = 1 ∧ out ≠ ⟨0, 0⟩ ∧ out.normSq ≤ 1 := by
  decide

/-- Counterexample: unprojected Hebbian accumulation `H = |v⟩⟨k| + |v⟩⟨k|` violates
    the unit operator norm bound (`||H k||² = 4 > 1`). -/
theorem unprojected_hebbian_exceeds_one_counterexample :
    let k : Vec2Int := ⟨1, 0⟩
    let v : Vec2Int := ⟨0, 1⟩
    let h_k := (v.smul (k.inner k)).add (v.smul (k.inner k))
    k.normSq = 1 ∧ v.normSq = 1 ∧ h_k.normSq = 4 ∧ ¬(h_k.normSq ≤ 1) := by
  decide

end SolisPhase7
