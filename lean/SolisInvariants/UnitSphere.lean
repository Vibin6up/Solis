/-
  SolisInvariants.UnitSphere
  --------------------------
  Self-contained formal Lean 4 proof (zero Mathlib dependency) that the exact
  implicit midpoint Cayley rotation step used in `localrsi/solis/spinor_llg.py`:

      a  = (dt / 2) * omega
      s' = s + (2 / (1 + ||a||^2)) * (a × s + a × (a × s))

  preserves the Euclidean squared norm `||s'||^2 = ||s||^2`, keeps every orbit
  on the unit sphere `S^2` for arbitrary `K` steps, and satisfies the implicit
  midpoint Cayley relation:

      s' - a × s' = s + a × s.
-/

namespace SolisInvariants

/-- Minimal commutative ordered field interface (self-contained, no Mathlib). -/
class SolisField (R : Type) extends Add R, Sub R, Neg R, Mul R, Div R where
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
  one_add_sum_sq_ne_zero : ∀ x y z : R, one + (x * x + y * y + z * z) ≠ zero

namespace SolisField

variable {R : Type} [SolisField R]

instance : OfNat R 0 := ⟨SolisField.zero⟩
instance : OfNat R 1 := ⟨SolisField.one⟩

instance : Std.Associative (α := R) (· + ·) := ⟨SolisField.add_assoc⟩
instance : Std.Commutative (α := R) (· + ·) := ⟨SolisField.add_comm⟩
instance : Std.Associative (α := R) (· * ·) := ⟨SolisField.mul_assoc⟩
instance : Std.Commutative (α := R) (· * ·) := ⟨SolisField.mul_comm⟩

@[simp] theorem zero_add' (a : R) : (0 : R) + a = a := SolisField.zero_add a
@[simp] theorem add_left_neg' (a : R) : -a + a = (0 : R) := SolisField.add_left_neg a
@[simp] theorem one_mul' (a : R) : (1 : R) * a = a := SolisField.one_mul a

@[simp] theorem add_zero (a : R) : a + 0 = a := by
  rw [add_comm, zero_add']

@[simp] theorem add_right_neg (a : R) : a + -a = 0 := by
  rw [add_comm, add_left_neg']

@[simp] theorem mul_one (a : R) : a * 1 = a := by
  rw [mul_comm, one_mul']

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← add_assoc, add_comm a b, add_assoc]

theorem mul_left_comm (a b c : R) : a * (b * c) = b * (a * c) := by
  rw [← mul_assoc, mul_comm a b, mul_assoc]

@[simp] theorem mul_zero (a : R) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = 0 + a * 0 := by
    rw [← left_distrib, add_zero, zero_add']
  have h2 := congrArg (fun t => t + -(a * 0)) h
  simpa [add_assoc, add_right_neg, add_zero] using h2

@[simp] theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  have h : (-a) * b + a * b = 0 := by
    rw [← right_distrib, add_left_neg', zero_mul]
  have h2 := congrArg (fun t => t + -(a * b)) h
  simpa [add_assoc, add_right_neg, zero_add'] using h2

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  have h : -(a + b) + (a + b) = (-a + -b) + (a + b) := by
    rw [add_left_neg']
    calc
      (0 : R) = (-a + a) + (-b + b) := by rw [add_left_neg', add_left_neg', add_zero]
      _ = -a + (a + (-b + b)) := by rw [add_assoc]
      _ = -a + (-b + (a + b)) := by rw [add_left_comm a (-b) b]
      _ = (-a + -b) + (a + b) := by rw [← add_assoc]
  have h2 := congrArg (fun t => t + -(a + b)) h
  simpa [add_assoc, add_right_neg, add_zero] using h2

@[simp] theorem neg_neg (a : R) : -(-a) = a := by
  have h : -(-a) + -a = a + -a := by rw [add_left_neg', add_right_neg]
  have h2 := congrArg (fun t => t + a) h
  dsimp only at h2
  rwa [add_assoc, add_left_neg', add_zero, add_assoc, add_left_neg', add_zero] at h2

@[simp] theorem neg_zero : -(0 : R) = 0 := by
  have h := add_left_neg' (0 : R)
  simpa [add_zero] using h

theorem sub_mul (a b c : R) : (a - b) * c = a * c - b * c := by
  rw [sub_eq_add_neg, right_distrib, neg_mul, ← sub_eq_add_neg]

theorem mul_sub (a b c : R) : a * (b - c) = a * b - a * c := by
  rw [mul_comm, sub_mul, mul_comm b a, mul_comm c a]

theorem neg_mul_neg (a b : R) : (-a) * (-b) = a * b := by
  rw [neg_mul, mul_neg, neg_neg]

/-- Canonical scalar `2 = 1 + 1`. -/
def two (R : Type) [SolisField R] : R := (1 : R) + 1

theorem two_mul (a : R) : two R * a = a + a := by
  unfold two
  rw [right_distrib, one_mul']

end SolisField

open SolisField

/-- Three-dimensional vector over `R`. -/
structure Vec3 (R : Type) where
  x : R
  y : R
  z : R

namespace Vec3

variable {R : Type} [SolisField R]

omit [SolisField R] in
@[ext] theorem ext {u v : Vec3 R} (hx : u.x = v.x) (hy : u.y = v.y) (hz : u.z = v.z) :
    u = v := by
  cases u; cases v; simp_all

def add (u v : Vec3 R) : Vec3 R :=
  ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩

def sub (u v : Vec3 R) : Vec3 R :=
  ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩

def smul (c : R) (u : Vec3 R) : Vec3 R :=
  ⟨c * u.x, c * u.y, c * u.z⟩

def dot (u v : Vec3 R) : R :=
  u.x * v.x + u.y * v.y + u.z * v.z

def normSq (u : Vec3 R) : R :=
  dot u u

def cross (u v : Vec3 R) : Vec3 R :=
  ⟨u.y * v.z - u.z * v.y,
   u.z * v.x - u.x * v.z,
   u.x * v.y - u.y * v.x⟩

theorem dot_comm (u v : Vec3 R) : dot u v = dot v u := by
  unfold dot
  rw [mul_comm u.x v.x, mul_comm u.y v.y, mul_comm u.z v.z]

theorem dot_add_left (u v w : Vec3 R) : dot (add u v) w = dot u w + dot v w := by
  unfold dot add
  simp only [right_distrib]
  ac_rfl

theorem dot_add_right (u v w : Vec3 R) : dot u (add v w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_smul_left (c : R) (u v : Vec3 R) : dot (smul c u) v = c * dot u v := by
  unfold dot smul
  simp only [mul_assoc, left_distrib]

theorem dot_smul_right (c : R) (u v : Vec3 R) : dot u (smul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm v u]

theorem normSq_add (u v : Vec3 R) :
    normSq (add u v) = normSq u + two R * dot u v + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u, two_mul]
  ac_rfl

theorem normSq_smul (c : R) (u : Vec3 R) :
    normSq (smul c u) = (c * c) * normSq u := by
  unfold normSq
  rw [dot_smul_left, dot_smul_right, ← mul_assoc]

/-- Scalar triple product cancellation: `a · (a × s) = 0`. -/
theorem dot_self_cross_left (a s : Vec3 R) : dot a (cross a s) = 0 := by
  unfold dot cross
  simp only [mul_sub, sub_eq_add_neg, left_distrib, mul_neg]
  have h1 : a.x * (a.y * s.z) = a.y * (a.x * s.z) := mul_left_comm _ _ _
  have h2 : a.x * (a.z * s.y) = a.z * (a.x * s.y) := mul_left_comm _ _ _
  have h3 : a.y * (a.z * s.x) = a.z * (a.y * s.x) := mul_left_comm _ _ _
  rw [h1, h2, h3]
  calc
    (a.y * (a.x * s.z) + -(a.z * (a.x * s.y))) +
      (a.z * (a.y * s.x) + -(a.y * (a.x * s.z))) +
      (a.z * (a.x * s.y) + -(a.z * (a.y * s.x)))
      = (a.y * (a.x * s.z) + -(a.y * (a.x * s.z))) +
        (a.z * (a.x * s.y) + -(a.z * (a.x * s.y))) +
        (a.z * (a.y * s.x) + -(a.z * (a.y * s.x))) := by ac_rfl
    _ = 0 := by simp

/-- Scalar triple product cancellation: `s · (a × s) = 0`. -/
theorem dot_cross_self_right (a s : Vec3 R) : dot s (cross a s) = 0 := by
  unfold dot cross
  simp only [mul_sub, sub_eq_add_neg, left_distrib, mul_neg]
  have h1 : s.x * (a.y * s.z) = a.y * (s.x * s.z) := mul_left_comm _ _ _
  have h2 : s.x * (a.z * s.y) = a.z * (s.x * s.y) := mul_left_comm _ _ _
  have h3 : s.y * (a.z * s.x) = a.z * (s.x * s.y) := by
    rw [mul_left_comm, mul_comm s.y s.x]
  have h4 : s.y * (a.x * s.z) = a.x * (s.y * s.z) := mul_left_comm _ _ _
  have h5 : s.z * (a.x * s.y) = a.x * (s.y * s.z) := by
    rw [mul_left_comm, mul_comm s.z s.y]
  have h6 : s.z * (a.y * s.x) = a.y * (s.x * s.z) := by
    rw [mul_left_comm, mul_comm s.z s.x]
  rw [h1, h2, h3, h4, h5, h6]
  calc
    (a.y * (s.x * s.z) + -(a.z * (s.x * s.y))) +
      (a.z * (s.x * s.y) + -(a.x * (s.y * s.z))) +
      (a.x * (s.y * s.z) + -(a.y * (s.x * s.z)))
      = (a.y * (s.x * s.z) + -(a.y * (s.x * s.z))) +
        (a.z * (s.x * s.y) + -(a.z * (s.x * s.y))) +
        (a.x * (s.y * s.z) + -(a.x * (s.y * s.z))) := by ac_rfl
    _ = 0 := by simp

/-- Skew-symmetry identity: `u · (a × u) = 0` (special case of `dot_cross_self_right`). -/
theorem dot_cross_self_left (a u : Vec3 R) : dot u (cross a u) = 0 :=
  dot_cross_self_right a u

/-- Skew-symmetry of the cross-product operator: `x · (a × y) = -(y · (a × x))`. -/
theorem dot_cross_swap (a x y : Vec3 R) :
    dot x (cross a y) = - dot y (cross a x) := by
  have h : dot x (cross a y) + dot y (cross a x) = 0 := by
    unfold dot cross
    simp only [mul_sub, sub_eq_add_neg, left_distrib, mul_neg]
    have hx1 : x.x * (a.y * y.z) = y.z * (a.y * x.x) := by
      rw [mul_left_comm, mul_comm x.x y.z, mul_left_comm]
    have hx2 : x.x * (a.z * y.y) = y.y * (a.z * x.x) := by
      rw [mul_left_comm, mul_comm x.x y.y, mul_left_comm]
    have hx3 : x.y * (a.z * y.x) = y.x * (a.z * x.y) := by
      rw [mul_left_comm, mul_comm x.y y.x, mul_left_comm]
    have hx4 : x.y * (a.x * y.z) = y.z * (a.x * x.y) := by
      rw [mul_left_comm, mul_comm x.y y.z, mul_left_comm]
    have hx5 : x.z * (a.x * y.y) = y.y * (a.x * x.z) := by
      rw [mul_left_comm, mul_comm x.z y.y, mul_left_comm]
    have hx6 : x.z * (a.y * y.x) = y.x * (a.y * x.z) := by
      rw [mul_left_comm, mul_comm x.z y.x, mul_left_comm]
    rw [hx1, hx2, hx3, hx4, hx5, hx6]
    calc
      (y.z * (a.y * x.x) + -(y.y * (a.z * x.x)) +
        (y.x * (a.z * x.y) + -(y.z * (a.x * x.y))) +
        (y.y * (a.x * x.z) + -(y.x * (a.y * x.z)))) +
        (y.x * (a.y * x.z) + -(y.x * (a.z * x.y)) +
        (y.y * (a.z * x.x) + -(y.y * (a.x * x.z))) +
        (y.z * (a.x * x.y) + -(y.z * (a.y * x.x))))
        = (y.z * (a.y * x.x) + -(y.z * (a.y * x.x))) +
          (y.y * (a.z * x.x) + -(y.y * (a.z * x.x))) +
          (y.x * (a.z * x.y) + -(y.x * (a.z * x.y))) +
          (y.z * (a.x * x.y) + -(y.z * (a.x * x.y))) +
          (y.y * (a.x * x.z) + -(y.y * (a.x * x.z))) +
          (y.x * (a.y * x.z) + -(y.x * (a.y * x.z))) := by ac_rfl
      _ = 0 := by simp
  have h2 := congrArg (fun t => t + -dot y (cross a x)) h
  simpa [add_assoc, add_right_neg, zero_add'] using h2

/-- Triple product identity: `s · (a × (a × s)) = - ||a × s||^2`. -/
theorem dot_self_cross_cross (a s : Vec3 R) :
    dot s (cross a (cross a s)) = - normSq (cross a s) := by
  unfold normSq
  exact dot_cross_swap a s (cross a s)

/-- BAC–CAB vector triple product identity: `a × (a × s) = (a · s) a - ||a||^2 s`. -/
theorem cross_cross_eq (a s : Vec3 R) :
    cross a (cross a s) = sub (smul (dot a s) a) (smul (normSq a) s) := by
  ext
  · unfold cross sub smul normSq dot
    simp only [mul_sub, left_distrib, right_distrib, sub_eq_add_neg, mul_neg, neg_add, neg_neg]
    have c1 : a.x * s.x * a.x = a.x * a.x * s.x := by
      rw [mul_assoc, mul_comm s.x a.x, ← mul_assoc]
    have c2 : a.y * s.y * a.x = a.y * (a.x * s.y) := by
      rw [mul_assoc, mul_comm s.y a.x]
    have c3 : a.z * s.z * a.x = a.z * (a.x * s.z) := by
      rw [mul_assoc, mul_comm s.z a.x]
    have c4 : a.y * a.y * s.x = a.y * (a.y * s.x) := mul_assoc _ _ _
    have c5 : a.z * a.z * s.x = a.z * (a.z * s.x) := mul_assoc _ _ _
    rw [c1, c2, c3, c4, c5]
    calc
      a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) + (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))
        = 0 + (a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) +
          (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))) := by rw [zero_add']
      _ = (a.x * a.x * s.x + -(a.x * a.x * s.x)) +
          (a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) +
          (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))) := by rw [add_right_neg]
      _ = (a.x * a.x * s.x + a.y * (a.x * s.y) + a.z * (a.x * s.z)) +
          (-(a.x * a.x * s.x) + -(a.y * (a.y * s.x)) + -(a.z * (a.z * s.x))) := by ac_rfl
  · unfold cross sub smul normSq dot
    simp only [mul_sub, left_distrib, right_distrib, sub_eq_add_neg, mul_neg, neg_add, neg_neg]
    have c1 : a.y * s.y * a.y = a.y * a.y * s.y := by
      rw [mul_assoc, mul_comm s.y a.y, ← mul_assoc]
    have c2 : a.x * s.x * a.y = a.x * (a.y * s.x) := by
      rw [mul_assoc, mul_comm s.x a.y]
    have c3 : a.z * s.z * a.y = a.z * (a.y * s.z) := by
      rw [mul_assoc, mul_comm s.z a.y]
    have c4 : a.x * a.x * s.y = a.x * (a.x * s.y) := mul_assoc _ _ _
    have c5 : a.z * a.z * s.y = a.z * (a.z * s.y) := mul_assoc _ _ _
    rw [c1, c2, c3, c4, c5]
    calc
      a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) + (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))
        = 0 + (a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) +
          (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))) := by rw [zero_add']
      _ = (a.y * a.y * s.y + -(a.y * a.y * s.y)) +
          (a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) +
          (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))) := by rw [add_right_neg]
      _ = (a.x * (a.y * s.x) + a.y * a.y * s.y + a.z * (a.y * s.z)) +
          (-(a.x * (a.x * s.y)) + -(a.y * a.y * s.y) + -(a.z * (a.z * s.y))) := by ac_rfl
  · unfold cross sub smul normSq dot
    simp only [mul_sub, left_distrib, right_distrib, sub_eq_add_neg, mul_neg, neg_add, neg_neg]
    have c1 : a.z * s.z * a.z = a.z * a.z * s.z := by
      rw [mul_assoc, mul_comm s.z a.z, ← mul_assoc]
    have c2 : a.x * s.x * a.z = a.x * (a.z * s.x) := by
      rw [mul_assoc, mul_comm s.x a.z]
    have c3 : a.y * s.y * a.z = a.y * (a.z * s.y) := by
      rw [mul_assoc, mul_comm s.y a.z]
    have c4 : a.x * a.x * s.z = a.x * (a.x * s.z) := mul_assoc _ _ _
    have c5 : a.y * a.y * s.z = a.y * (a.y * s.z) := mul_assoc _ _ _
    rw [c1, c2, c3, c4, c5]
    calc
      a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) + (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))
        = 0 + (a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) +
          (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))) := by rw [zero_add']
      _ = (a.z * a.z * s.z + -(a.z * a.z * s.z)) +
          (a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) +
          (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))) := by rw [add_right_neg]
      _ = (a.x * (a.z * s.x) + a.y * (a.z * s.y) + a.z * a.z * s.z) +
          (-(a.x * (a.x * s.z)) + -(a.y * (a.y * s.z)) + -(a.z * a.z * s.z)) := by ac_rfl

/-- Orthogonal double-cross norm identity: `||a × (a × s)||^2 = ||a||^2 * ||a × s||^2`. -/
theorem cross_cross_normSq (a s : Vec3 R) :
    normSq (cross a (cross a s)) = normSq a * normSq (cross a s) := by
  let u := cross a s
  have hau : dot a u = 0 := dot_self_cross_left a s
  have h1 : dot u (cross a (cross a u)) = - normSq (cross a u) :=
    dot_self_cross_cross a u
  have h2 : dot u (cross a (cross a u)) = -(normSq a * normSq u) := by
    rw [cross_cross_eq a u, hau]
    unfold dot sub smul normSq
    simp only [zero_mul, zero_add', sub_eq_add_neg, mul_neg, neg_add, neg_mul]
    rw [mul_left_comm u.x _ u.x, mul_left_comm u.y _ u.y, mul_left_comm u.z _ u.z]
    rw [← neg_add, ← neg_add, ← left_distrib, ← left_distrib]
    rfl
  have h3 := congrArg (fun t => -t) (h1.symm.trans h2)
  simpa [neg_neg] using h3

end Vec3

open Vec3

/-- Non-vanishing of the Cayley denominator `1 + ||a||^2`. -/
theorem one_add_normSq_ne_zero {R : Type} [SolisField R] (a : Vec3 R) :
    (1 : R) + normSq a ≠ 0 :=
  SolisField.one_add_sum_sq_ne_zero a.x a.y a.z

/-- Exact implicit midpoint Cayley rotation step matching `localrsi/solis/spinor_llg.py`. -/
def cayleyStep {R : Type} [SolisField R] (a s : Vec3 R) : Vec3 R :=
  let c := two R / ((1 : R) + normSq a)
  let u := cross a s
  let w := cross a u
  add s (smul c (add u w))

/-- Core theorem: the Cayley step preserves squared Euclidean norm identically. -/
theorem cayleyStep_normSq {R : Type} [SolisField R] (a s : Vec3 R) :
    normSq (cayleyStep a s) = normSq s := by
  unfold cayleyStep
  let denom : R := (1 : R) + normSq a
  let c : R := two R / denom
  let u : Vec3 R := cross a s
  let w : Vec3 R := cross a u
  change normSq (add s (smul c (add u w))) = normSq s
  have hdenom : denom ≠ 0 := one_add_normSq_ne_zero a
  have hc : c * denom = two R := SolisField.div_eq (two R) denom hdenom
  have hsu : dot s u = 0 := dot_cross_self_right a s
  have hsw : dot s w = -normSq u := dot_self_cross_cross a s
  have huw : dot u w = 0 := dot_cross_self_left a u
  have hww : normSq w = normSq a * normSq u := cross_cross_normSq a s
  rw [normSq_add, dot_smul_right, dot_add_right, hsu, hsw, zero_add',
      normSq_smul, normSq_add, huw, hww]
  have hmid : two R * (0 : R) = 0 := mul_zero _
  rw [hmid, add_zero]
  have hsum : normSq u + normSq a * normSq u = denom * normSq u := by
    change normSq u + normSq a * normSq u = ((1 : R) + normSq a) * normSq u
    rw [right_distrib, one_mul']
  rw [hsum]
  have hcancel : two R * (c * -normSq u) + (c * c) * (denom * normSq u) = 0 := by
    calc
      two R * (c * -normSq u) + (c * c) * (denom * normSq u)
        = -(c * two R * normSq u) + (c * (c * denom)) * normSq u := by
            simp only [mul_neg, neg_mul, mul_assoc, mul_left_comm, mul_comm (two R) c]
      _ = -(c * two R * normSq u) + (c * two R) * normSq u := by rw [hc]
      _ = 0 := add_left_neg' _
  rw [add_assoc, hcancel, add_zero]

/-- Unit-sphere invariance for a single Cayley step. -/
theorem cayleyStep_unit_sphere {R : Type} [SolisField R] (a s : Vec3 R)
    (hs : normSq s = 1) : normSq (cayleyStep a s) = 1 := by
  rw [cayleyStep_normSq, hs]

/-- `K`-step Cayley orbit driven by an arbitrary field sequence `aSeq`. -/
def cayleyOrbit {R : Type} [SolisField R] (aSeq : Nat → Vec3 R) : Nat → Vec3 R → Vec3 R
  | 0, s => s
  | k + 1, s => cayleyStep (aSeq k) (cayleyOrbit aSeq k s)

/-- Unit-sphere invariance across any finite `K`-step Cayley orbit (including `K = 64`). -/
theorem cayleyOrbit_unit_sphere {R : Type} [SolisField R] (aSeq : Nat → Vec3 R)
    (k : Nat) (s : Vec3 R) (hs : normSq s = 1) :
    normSq (cayleyOrbit aSeq k s) = 1 := by
  induction k with
  | zero => exact hs
  | succ n ih => exact cayleyStep_unit_sphere (aSeq n) (cayleyOrbit aSeq n s) ih

/-- Implicit midpoint Cayley identity: `s' - a × s' = s + a × s`. -/
theorem cayleyStep_midpoint_eq {R : Type} [SolisField R] (a s : Vec3 R) :
    sub (cayleyStep a s) (cross a (cayleyStep a s)) = add s (cross a s) := by
  unfold cayleyStep
  let denom : R := (1 : R) + normSq a
  let c : R := two R / denom
  let u : Vec3 R := cross a s
  let w : Vec3 R := cross a u
  change sub (add s (smul c (add u w))) (cross a (add s (smul c (add u w)))) = add s u
  have hdenom : denom ≠ 0 := one_add_normSq_ne_zero a
  have hc : c * denom = two R := SolisField.div_eq (two R) denom hdenom
  have h_cross_add : ∀ x y : Vec3 R, cross a (add x y) = add (cross a x) (cross a y) := by
    intro x y
    ext <;> unfold cross add <;> simp only [left_distrib, sub_eq_add_neg, neg_add] <;> ac_rfl
  have h_cross_smul : ∀ (k : R) (x : Vec3 R), cross a (smul k x) = smul k (cross a x) := by
    intro k x
    ext <;> unfold cross smul <;> simp only [mul_sub, mul_left_comm]
  have h_aw : cross a w = sub (smul (dot a u) a) (smul (normSq a) u) := cross_cross_eq a u
  have hau : dot a u = 0 := dot_self_cross_left a s
  have h_aw' : cross a w = smul (-normSq a) u := by
    rw [h_aw, hau]
    ext <;> unfold sub smul <;> simp only [zero_mul, zero_add', sub_eq_add_neg, neg_mul]
  rw [h_cross_add, h_cross_smul, h_cross_add, h_aw']
  ext <;> unfold sub add smul <;>
    simp only [sub_eq_add_neg, neg_add, neg_mul, mul_neg, neg_neg, left_distrib, right_distrib]
  · have hcu : c * u.x + c * (normSq a * u.x) = u.x + u.x := by
      calc
        c * u.x + c * (normSq a * u.x) = c * (((1 : R) + normSq a) * u.x) := by
          rw [right_distrib, one_mul', left_distrib]
        _ = (c * denom) * u.x := by rw [← mul_assoc]
        _ = two R * u.x := by rw [hc]
        _ = u.x + u.x := two_mul u.x
    calc
      s.x + (c * u.x + c * w.x) + (-u.x + (-(c * w.x) + c * (normSq a * u.x)))
        = s.x + (c * u.x + c * (normSq a * u.x)) + -u.x + (c * w.x + -(c * w.x)) := by ac_rfl
      _ = s.x + (u.x + u.x) + -u.x + 0 := by rw [hcu, add_right_neg]
      _ = s.x + u.x := by rw [add_zero, add_assoc, add_assoc, add_right_neg, add_zero]
  · have hcu : c * u.y + c * (normSq a * u.y) = u.y + u.y := by
      calc
        c * u.y + c * (normSq a * u.y) = c * (((1 : R) + normSq a) * u.y) := by
          rw [right_distrib, one_mul', left_distrib]
        _ = (c * denom) * u.y := by rw [← mul_assoc]
        _ = two R * u.y := by rw [hc]
        _ = u.y + u.y := two_mul u.y
    calc
      s.y + (c * u.y + c * w.y) + (-u.y + (-(c * w.y) + c * (normSq a * u.y)))
        = s.y + (c * u.y + c * (normSq a * u.y)) + -u.y + (c * w.y + -(c * w.y)) := by ac_rfl
      _ = s.y + (u.y + u.y) + -u.y + 0 := by rw [hcu, add_right_neg]
      _ = s.y + u.y := by rw [add_zero, add_assoc, add_assoc, add_right_neg, add_zero]
  · have hcu : c * u.z + c * (normSq a * u.z) = u.z + u.z := by
      calc
        c * u.z + c * (normSq a * u.z) = c * (((1 : R) + normSq a) * u.z) := by
          rw [right_distrib, one_mul', left_distrib]
        _ = (c * denom) * u.z := by rw [← mul_assoc]
        _ = two R * u.z := by rw [hc]
        _ = u.z + u.z := two_mul u.z
    calc
      s.z + (c * u.z + c * w.z) + (-u.z + (-(c * w.z) + c * (normSq a * u.z)))
        = s.z + (c * u.z + c * (normSq a * u.z)) + -u.z + (c * w.z + -(c * w.z)) := by ac_rfl
      _ = s.z + (u.z + u.z) + -u.z + 0 := by rw [hcu, add_right_neg]
      _ = s.z + u.z := by rw [add_zero, add_assoc, add_assoc, add_right_neg, add_zero]

/-! ## Anti-Vacuity: Concrete Rational Model (`SolisRat`), Witnesses & Counterexamples -/

section AntiVacuity

/-- Representation of an exact rational number `num / den` with strictly positive denominator. -/
structure RatRep where
  num : Int
  den : Int
  den_pos : den > 0

/-- Cross-multiplication equivalence on `RatRep`. -/
def ratEquiv (a b : RatRep) : Prop :=
  a.num * b.den = b.num * a.den

private theorem ratEquiv_refl (a : RatRep) : ratEquiv a a := rfl

private theorem ratEquiv_symm {a b : RatRep} (h : ratEquiv a b) : ratEquiv b a := h.symm

private theorem ratEquiv_trans {a b c : RatRep} (hab : ratEquiv a b) (hbc : ratEquiv b c) :
    ratEquiv a c := by
  unfold ratEquiv at *
  have hb_ne : b.den ≠ 0 := by have := b.den_pos; omega
  have hmul : (a.num * c.den) * b.den = (c.num * a.den) * b.den := by
    calc
      (a.num * c.den) * b.den
        = (a.num * b.den) * c.den := by rw [Int.mul_assoc, Int.mul_comm c.den b.den, ← Int.mul_assoc]
      _ = (b.num * a.den) * c.den := by rw [hab]
      _ = (b.num * c.den) * a.den := by rw [Int.mul_assoc, Int.mul_comm a.den c.den, ← Int.mul_assoc]
      _ = (c.num * b.den) * a.den := by rw [hbc]
      _ = (c.num * a.den) * b.den := by rw [Int.mul_assoc, Int.mul_comm b.den a.den, ← Int.mul_assoc]
  exact Int.eq_of_mul_eq_mul_right hb_ne hmul

/-- Concrete exact rational field (self-contained, zero Mathlib dependency). -/
def SolisRat : Type := Quot ratEquiv

namespace SolisRat

def mkRat (n d : Int) (hd : d > 0) : SolisRat := Quot.mk ratEquiv ⟨n, d, hd⟩

def ofInt (n : Int) : SolisRat := mkRat n 1 (by omega)

def zero : SolisRat := ofInt 0
def one : SolisRat := ofInt 1

private def repAdd (a b : RatRep) : RatRep :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

private def repNeg (a : RatRep) : RatRep :=
  ⟨-a.num, a.den, a.den_pos⟩

private def repMul (a b : RatRep) : RatRep :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

private def repInv (a : RatRep) : RatRep :=
  if hpos : a.num > 0 then ⟨a.den, a.num, hpos⟩
  else if hneg : a.num < 0 then ⟨-a.den, -a.num, by omega⟩
  else ⟨0, 1, by omega⟩

private theorem repAdd_equiv {a a' b b' : RatRep}
    (ha : ratEquiv a a') (hb : ratEquiv b b') :
    ratEquiv (repAdd a b) (repAdd a' b') := by
  unfold ratEquiv repAdd at *
  dsimp only
  simp only [Int.add_mul]
  have h1 : a.num * b.den * (a'.den * b'.den) = a'.num * b'.den * (a.den * b.den) := by
    calc
      a.num * b.den * (a'.den * b'.den)
        = (a.num * a'.den) * (b.den * b'.den) := by
          simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      _ = (a'.num * a.den) * (b.den * b'.den) := by rw [ha]
      _ = a'.num * b'.den * (a.den * b.den) := by
          simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have h2 : b.num * a.den * (a'.den * b'.den) = b'.num * a'.den * (a.den * b.den) := by
    calc
      b.num * a.den * (a'.den * b'.den)
        = (b.num * b'.den) * (a.den * a'.den) := by
          simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      _ = (b'.num * b.den) * (a.den * a'.den) := by rw [hb]
      _ = b'.num * a'.den * (a.den * b.den) := by
          simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  rw [h1, h2]

private theorem repNeg_equiv {a a' : RatRep} (ha : ratEquiv a a') :
    ratEquiv (repNeg a) (repNeg a') := by
  unfold ratEquiv repNeg at *
  dsimp only
  rw [Int.neg_mul, Int.neg_mul, ha]

private theorem repMul_equiv {a a' b b' : RatRep}
    (ha : ratEquiv a a') (hb : ratEquiv b b') :
    ratEquiv (repMul a b) (repMul a' b') := by
  unfold ratEquiv repMul at *
  dsimp only
  calc
    a.num * b.num * (a'.den * b'.den)
      = (a.num * a'.den) * (b.num * b'.den) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
    _ = (a'.num * a.den) * (b'.num * b.den) := by rw [ha, hb]
    _ = a'.num * b'.num * (a.den * b.den) := by
        simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

private theorem repInv_equiv {a a' : RatRep} (ha : ratEquiv a a') :
    ratEquiv (repInv a) (repInv a') := by
  unfold ratEquiv repInv at *
  have hda : a.den > 0 := a.den_pos
  have hda' : a'.den > 0 := a'.den_pos
  by_cases h1 : a.num > 0 <;> by_cases h2 : a'.num > 0
  · simp [h1, h2]
    rw [Int.mul_comm a.den a'.num, Int.mul_comm a'.den a.num]
    exact ha.symm
  · have : a.num * a'.den > 0 := Int.mul_pos h1 hda'
    have hle : a'.num * a.den ≤ 0 := by
      have hn : a'.num ≤ 0 := by omega
      have hmul := Int.mul_le_mul_of_nonneg_right hn (by omega : (0 : Int) ≤ a.den)
      simpa using hmul
    omega
  · have : a'.num * a.den > 0 := Int.mul_pos h2 hda
    have hle : a.num * a'.den ≤ 0 := by
      have hn : a.num ≤ 0 := by omega
      have hmul := Int.mul_le_mul_of_nonneg_right hn (by omega : (0 : Int) ≤ a'.den)
      simpa using hmul
    omega
  · by_cases h3 : a.num < 0 <;> by_cases h4 : a'.num < 0
    · simp [h1, h2, h3, h4]
      rw [Int.mul_comm a.den a'.num, Int.mul_comm a'.den a.num]
      exact ha.symm
    · have hzero : a'.num = 0 := by omega
      rw [hzero, Int.zero_mul] at ha
      have hneg : a.num * a'.den < 0 := Int.mul_neg_of_neg_of_pos h3 hda'
      omega
    · have hzero : a.num = 0 := by omega
      rw [hzero, Int.zero_mul] at ha
      have hneg : a'.num * a.den < 0 := Int.mul_neg_of_neg_of_pos h4 hda
      omega
    · simp [h1, h2, h3, h4]

def add : SolisRat → SolisRat → SolisRat :=
  Quot.lift
    (fun a => Quot.lift (fun b => Quot.mk ratEquiv (repAdd a b))
      (fun _ _ hb => Quot.sound (repAdd_equiv (ratEquiv_refl a) hb)))
    (fun a a' ha => by
      funext x
      refine Quot.inductionOn x (fun b => ?_)
      exact Quot.sound (repAdd_equiv ha (ratEquiv_refl b)))

def neg : SolisRat → SolisRat :=
  Quot.lift (fun a => Quot.mk ratEquiv (repNeg a))
    (fun _ _ ha => Quot.sound (repNeg_equiv ha))

def sub (a b : SolisRat) : SolisRat := add a (neg b)

def mul : SolisRat → SolisRat → SolisRat :=
  Quot.lift
    (fun a => Quot.lift (fun b => Quot.mk ratEquiv (repMul a b))
      (fun _ _ hb => Quot.sound (repMul_equiv (ratEquiv_refl a) hb)))
    (fun a a' ha => by
      funext x
      refine Quot.inductionOn x (fun b => ?_)
      exact Quot.sound (repMul_equiv ha (ratEquiv_refl b)))

def inv : SolisRat → SolisRat :=
  Quot.lift (fun a => Quot.mk ratEquiv (repInv a))
    (fun _ _ ha => Quot.sound (repInv_equiv ha))

def div (a b : SolisRat) : SolisRat := mul a (inv b)

/-- Equivalence extraction on `SolisRat` (used to refute inequalities cleanly). -/
def ratEq : SolisRat → SolisRat → Prop :=
  Quot.lift
    (fun a => Quot.lift (fun b => ratEquiv a b)
      (fun b b' hb => propext ⟨fun h => ratEquiv_trans h hb, fun h => ratEquiv_trans h (ratEquiv_symm hb)⟩))
    (fun a a' ha => by
      funext x
      refine Quot.inductionOn x (fun b => ?_)
      exact propext ⟨fun h => ratEquiv_trans (ratEquiv_symm ha) h, fun h => ratEquiv_trans ha h⟩)

private theorem ratEq_refl (x : SolisRat) : ratEq x x :=
  Quot.inductionOn x (fun a => ratEquiv_refl a)

theorem ratEq_of_eq {x y : SolisRat} (h : x = y) : ratEq x y := by
  rw [h]
  exact ratEq_refl y

/-- Strict positivity predicate on `SolisRat`. -/
def ratPos : SolisRat → Prop :=
  Quot.lift (fun a => a.num > 0) (fun a b hab => by
    have hda : a.den > 0 := a.den_pos
    have hdb : b.den > 0 := b.den_pos
    apply propext
    constructor
    · intro ha
      have hmul : a.num * b.den > 0 := Int.mul_pos ha hdb
      rw [hab] at hmul
      by_cases hb : b.num > 0
      · exact hb
      · have hle := Int.mul_le_mul_of_nonneg_right (by omega : b.num ≤ 0) (by omega : (0 : Int) ≤ a.den)
        simp at hle
        omega
    · intro hb
      have hmul : b.num * a.den > 0 := Int.mul_pos hb hda
      rw [← hab] at hmul
      by_cases ha : a.num > 0
      · exact ha
      · have hle := Int.mul_le_mul_of_nonneg_right (by omega : a.num ≤ 0) (by omega : (0 : Int) ≤ b.den)
        simp at hle
        omega)

/-- Non-negativity predicate on `SolisRat`. -/
def ratNonneg : SolisRat → Prop :=
  Quot.lift (fun a => a.num ≥ 0) (fun a b hab => by
    have hda : a.den > 0 := a.den_pos
    have hdb : b.den > 0 := b.den_pos
    apply propext
    constructor
    · intro ha
      have hmul : 0 ≤ a.num * b.den := Int.mul_nonneg (by omega) (by omega)
      rw [hab] at hmul
      by_cases hb : b.num ≥ 0
      · exact hb
      · have hlt : b.num * a.den < 0 := Int.mul_neg_of_neg_of_pos (by omega) hda
        omega
    · intro hb
      have hmul : 0 ≤ b.num * a.den := Int.mul_nonneg (by omega) (by omega)
      rw [← hab] at hmul
      by_cases ha : a.num ≥ 0
      · exact ha
      · have hlt : a.num * b.den < 0 := Int.mul_neg_of_neg_of_pos (by omega) hdb
        omega)

private theorem sq_nonneg (x : SolisRat) : ratNonneg (mul x x) :=
  Quot.inductionOn x (fun a => by
    change a.num * a.num ≥ 0
    by_cases h : 0 ≤ a.num
    · have := Int.mul_nonneg h h; omega
    · have hn : 0 ≤ -a.num := by omega
      have := Int.mul_nonneg hn hn
      rw [Int.neg_mul_neg] at this
      omega)

private theorem nonneg_add {x y : SolisRat} (hx : ratNonneg x) (hy : ratNonneg y) :
    ratNonneg (add x y) := by
  revert hx hy
  refine Quot.inductionOn x (fun a => Quot.inductionOn y (fun b hx hy => ?_))
  change a.num ≥ 0 at hx
  change b.num ≥ 0 at hy
  change a.num * b.den + b.num * a.den ≥ 0
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg (by omega) (by have := b.den_pos; omega)
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg (by omega) (by have := a.den_pos; omega)
  omega

private theorem pos_one_add_nonneg {x : SolisRat} (hx : ratNonneg x) :
    ratPos (add one x) := by
  revert hx
  refine Quot.inductionOn x (fun a hx => ?_)
  change a.num ≥ 0 at hx
  change 1 * a.den + a.num * 1 > 0
  have hda : a.den > 0 := a.den_pos
  omega

private theorem ne_zero_of_pos {x : SolisRat} (hx : ratPos x) : x ≠ zero := by
  intro heq
  have h := ratEq_of_eq heq
  revert h hx
  exact Quot.inductionOn x (fun a hpos heq_rep => by
    change a.num * 1 = 0 * a.den at heq_rep
    change a.num > 0 at hpos
    simp at heq_rep
    omega)

private theorem add_assoc_rat (a b c : SolisRat) : add (add a b) c = add a (add b c) :=
  Quot.inductionOn a (fun ra => Quot.inductionOn b (fun rb => Quot.inductionOn c (fun rc => by
    apply Quot.sound
    unfold ratEquiv repAdd
    dsimp only
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm, Int.add_assoc])))

private theorem add_comm_rat (a b : SolisRat) : add a b = add b a :=
  Quot.inductionOn a (fun ra => Quot.inductionOn b (fun rb => by
    apply Quot.sound
    unfold ratEquiv repAdd
    dsimp only
    simp only [Int.add_comm, Int.mul_comm]))

private theorem zero_add_rat (a : SolisRat) : add zero a = a :=
  Quot.inductionOn a (fun ra => by
    apply Quot.sound
    unfold ratEquiv repAdd
    dsimp only
    simp)

private theorem add_left_neg_rat (a : SolisRat) : add (neg a) a = zero :=
  Quot.inductionOn a (fun ra => by
    apply Quot.sound
    unfold ratEquiv repAdd repNeg
    dsimp only
    simp [Int.neg_mul, Int.add_left_neg])

private theorem mul_assoc_rat (a b c : SolisRat) : mul (mul a b) c = mul a (mul b c) :=
  Quot.inductionOn a (fun ra => Quot.inductionOn b (fun rb => Quot.inductionOn c (fun rc => by
    apply Quot.sound
    unfold ratEquiv repMul
    dsimp only
    simp only [Int.mul_assoc])))

private theorem mul_comm_rat (a b : SolisRat) : mul a b = mul b a :=
  Quot.inductionOn a (fun ra => Quot.inductionOn b (fun rb => by
    apply Quot.sound
    unfold ratEquiv repMul
    dsimp only
    simp only [Int.mul_comm]))

private theorem one_mul_rat (a : SolisRat) : mul one a = a :=
  Quot.inductionOn a (fun ra => by
    apply Quot.sound
    unfold ratEquiv repMul
    dsimp only
    simp)

private theorem left_distrib_rat (a b c : SolisRat) : mul a (add b c) = add (mul a b) (mul a c) :=
  Quot.inductionOn a (fun ra => Quot.inductionOn b (fun rb => Quot.inductionOn c (fun rc => by
    apply Quot.sound
    unfold ratEquiv repAdd repMul
    dsimp only
    simp only [Int.mul_add, Int.add_mul, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm])))

private theorem div_eq_rat (a b : SolisRat) (hb : b ≠ zero) : mul (div a b) b = a := by
  revert hb
  refine Quot.inductionOn a (fun ra => Quot.inductionOn b (fun rb hb => ?_))
  have hnum_ne : rb.num ≠ 0 := by
    intro hz
    apply hb
    apply Quot.sound
    change rb.num * 1 = 0 * rb.den
    simp [hz]
  apply Quot.sound
  unfold ratEquiv repMul repInv
  by_cases hpos : rb.num > 0
  · simp [hpos]
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  · have hneg : rb.num < 0 := by omega
    simp [hpos, hneg]
    simp only [Int.mul_neg, Int.neg_mul, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]

private theorem one_add_sum_sq_ne_zero_rat (x y z : SolisRat) :
    add one (add (add (mul x x) (mul y y)) (mul z z)) ≠ zero := by
  apply ne_zero_of_pos
  apply pos_one_add_nonneg
  exact nonneg_add (nonneg_add (sq_nonneg x) (sq_nonneg y)) (sq_nonneg z)

end SolisRat

instance : SolisField SolisRat where
  add := SolisRat.add
  sub := SolisRat.sub
  neg := SolisRat.neg
  mul := SolisRat.mul
  div := SolisRat.div
  zero := SolisRat.zero
  one := SolisRat.one
  add_assoc := SolisRat.add_assoc_rat
  add_comm := SolisRat.add_comm_rat
  zero_add := SolisRat.zero_add_rat
  add_left_neg := SolisRat.add_left_neg_rat
  sub_eq_add_neg := fun _ _ => rfl
  mul_assoc := SolisRat.mul_assoc_rat
  mul_comm := SolisRat.mul_comm_rat
  one_mul := SolisRat.one_mul_rat
  left_distrib := SolisRat.left_distrib_rat
  div_eq := SolisRat.div_eq_rat
  one_add_sum_sq_ne_zero := SolisRat.one_add_sum_sq_ne_zero_rat

/-- Concrete unit spin vector `s0 = (1, 0, 0)` on `S^2` over `SolisRat`. -/
def witnessS0 : Vec3 SolisRat := ⟨SolisRat.ofInt 1, SolisRat.ofInt 0, SolisRat.ofInt 0⟩

/-- Concrete non-zero rotation vector `a0 = (0, 0, 1)` over `SolisRat`. -/
def witnessA0 : Vec3 SolisRat := ⟨SolisRat.ofInt 0, SolisRat.ofInt 0, SolisRat.ofInt 1⟩

private theorem rat_eq_mk {n1 d1 n2 d2 : Int} {h1 : d1 > 0} {h2 : d2 > 0}
    (h : n1 * d2 = n2 * d1) :
    SolisRat.mkRat n1 d1 h1 = SolisRat.mkRat n2 d2 h2 :=
  Quot.sound h

private theorem witnessS0_normSq : Vec3.normSq witnessS0 = (1 : SolisRat) := by
  unfold Vec3.normSq Vec3.dot witnessS0
  dsimp only
  apply Quot.sound
  unfold ratEquiv SolisRat.repAdd SolisRat.repMul
  rfl

private theorem cayleyStep_witness_eval :
    cayleyStep witnessA0 witnessS0 = ⟨SolisRat.ofInt 0, SolisRat.ofInt 1, SolisRat.ofInt 0⟩ := by
  ext <;>
    unfold cayleyStep witnessA0 witnessS0 Vec3.add Vec3.smul Vec3.cross Vec3.normSq Vec3.dot SolisField.two <;>
    dsimp only <;>
    apply Quot.sound <;>
    unfold ratEquiv SolisRat.repAdd SolisRat.repMul SolisRat.repNeg SolisRat.repInv <;>
    simp

private theorem witness_zero_ne_one : SolisRat.ofInt 0 ≠ SolisRat.ofInt 1 := by
  intro h
  have heq := SolisRat.ratEq_of_eq h
  change (0 : Int) * 1 = 1 * 1 at heq
  omega

/-- Rule 2a (non-degenerate witness): `SolisField` is inhabited, `||s0||^2 = 1`,
    `cayleyStep a0 s0 ≠ s0` (non-trivial 90° rotation), and `||cayleyStep a0 s0||^2 = 1`. -/
theorem unitSphere_nondegenerate_witness :
    Vec3.normSq witnessS0 = 1 ∧
    cayleyStep witnessA0 witnessS0 ≠ witnessS0 ∧
    Vec3.normSq (cayleyStep witnessA0 witnessS0) = 1 := by
  refine ⟨witnessS0_normSq, ?_, cayleyStep_unit_sphere witnessA0 witnessS0 witnessS0_normSq⟩
  intro heq
  rw [cayleyStep_witness_eval] at heq
  have hx := congrArg Vec3.x heq
  exact witness_zero_ne_one hx

private theorem cayleyOrbit_k2_witness_eval :
    cayleyOrbit (fun _ => witnessA0) 2 witnessS0 =
      ⟨SolisRat.ofInt (-1), SolisRat.ofInt 0, SolisRat.ofInt 0⟩ := by
  change cayleyStep witnessA0 (cayleyStep witnessA0 witnessS0) =
    ⟨SolisRat.ofInt (-1), SolisRat.ofInt 0, SolisRat.ofInt 0⟩
  rw [cayleyStep_witness_eval]
  ext <;>
    unfold cayleyStep witnessA0 Vec3.add Vec3.smul Vec3.cross Vec3.normSq Vec3.dot SolisField.two <;>
    dsimp only <;>
    apply Quot.sound <;>
    unfold ratEquiv SolisRat.repAdd SolisRat.repMul SolisRat.repNeg SolisRat.repInv <;>
    simp

/-- Rule 2a (multi-step witness): `K = 2` Cayley orbit moves `s0` to `-s0 ≠ s0` on `S^2`. -/
theorem unitSphere_orbit_k2_witness :
    Vec3.normSq witnessS0 = 1 ∧
    cayleyOrbit (fun _ => witnessA0) 2 witnessS0 ≠ witnessS0 ∧
    Vec3.normSq (cayleyOrbit (fun _ => witnessA0) 2 witnessS0) = 1 := by
  refine ⟨witnessS0_normSq, ?_, cayleyOrbit_unit_sphere (fun _ => witnessA0) 2 witnessS0 witnessS0_normSq⟩
  intro heq
  rw [cayleyOrbit_k2_witness_eval] at heq
  have hx := congrArg Vec3.x heq
  have hrep := SolisRat.ratEq_of_eq hx
  change (-1 : Int) * 1 = 1 * 1 at hrep
  omega

/-- Non-unit explicit Euler step `s + 2 (a × s)` (used for Rule 2b counterexample). -/
def eulerStep {R : Type} [SolisField R] (a s : Vec3 R) : Vec3 R :=
  Vec3.add s (Vec3.smul (two R) (Vec3.cross a s))

/-- Rule 2b (counterexample): explicit Euler step leaves the unit sphere (`normSq = 5 ≠ 1`). -/
theorem eulerStep_fails_unit_sphere_counterexample :
    ∃ a s : Vec3 SolisRat, Vec3.normSq s = 1 ∧ Vec3.normSq (eulerStep a s) ≠ 1 := by
  refine ⟨witnessA0, witnessS0, witnessS0_normSq, ?_⟩
  intro h
  have heq : Vec3.normSq (eulerStep witnessA0 witnessS0) = SolisRat.ofInt 5 := by
    unfold eulerStep witnessA0 witnessS0 Vec3.normSq Vec3.dot Vec3.add Vec3.smul Vec3.cross SolisField.two
    dsimp only
    apply Quot.sound
    unfold ratEquiv SolisRat.repAdd SolisRat.repMul SolisRat.repNeg
    simp
  rw [heq] at h
  have hrep := SolisRat.ratEq_of_eq h
  change (5 : Int) * 1 = 1 * 1 at hrep
  omega

/-- Broken Cayley step dropping the `a × (a × s)` term (used for Rule 2b counterexample). -/
def brokenCayleyStep {R : Type} [SolisField R] (a s : Vec3 R) : Vec3 R :=
  Vec3.add s (Vec3.smul (two R / ((1 : R) + Vec3.normSq a)) (Vec3.cross a s))

/-- Rule 2b (counterexample): dropping `a × (a × s)` leaves the unit sphere (`normSq = 2 ≠ 1`). -/
theorem brokenCayleyStep_fails_unit_sphere_counterexample :
    ∃ a s : Vec3 SolisRat, Vec3.normSq s = 1 ∧ Vec3.normSq (brokenCayleyStep a s) ≠ 1 := by
  refine ⟨witnessA0, witnessS0, witnessS0_normSq, ?_⟩
  intro h
  have heq : Vec3.normSq (brokenCayleyStep witnessA0 witnessS0) = SolisRat.ofInt 2 := by
    unfold brokenCayleyStep witnessA0 witnessS0 Vec3.normSq Vec3.dot Vec3.add Vec3.smul Vec3.cross SolisField.two
    dsimp only
    apply Quot.sound
    unfold ratEquiv SolisRat.repAdd SolisRat.repMul SolisRat.repNeg SolisRat.repInv
    simp
  rw [heq] at h
  have hrep := SolisRat.ratEq_of_eq h
  change (2 : Int) * 1 = 1 * 1 at hrep
  omega

end AntiVacuity

end SolisInvariants
