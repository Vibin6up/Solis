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
class SolisField (R : Type) extends Add R, Sub R, Neg R, Mul R, Div R, Zero R, One R where
  add_assoc : ∀ a b c : R, a + b + c = a + (b + c)
  add_comm : ∀ a b : R, a + b = b + a
  zero_add : ∀ a : R, 0 + a = a
  add_left_neg : ∀ a : R, -a + a = 0
  sub_eq_add_neg : ∀ a b : R, a - b = a + -b
  mul_assoc : ∀ a b c : R, a * b * c = a * (b * c)
  mul_comm : ∀ a b : R, a * b = b * a
  one_mul : ∀ a : R, 1 * a = a
  left_distrib : ∀ a b c : R, a * (b + c) = a * b + a * c
  div_eq : ∀ a b : R, b ≠ 0 → (a / b) * b = a
  one_add_sum_sq_ne_zero : ∀ x y z : R, (1 : R) + (x * x + y * y + z * z) ≠ 0

namespace SolisField

variable {R : Type} [SolisField R]

@[simp] theorem add_zero (a : R) : a + 0 = a := by
  rw [add_comm, zero_add]

@[simp] theorem add_right_neg (a : R) : a + -a = 0 := by
  rw [add_comm, add_left_neg]

@[simp] theorem mul_one (a : R) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : R) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem add_left_comm (a b c : R) : a + (b + c) = b + (a + c) := by
  rw [← add_assoc, add_comm a b, add_assoc]

theorem mul_left_comm (a b c : R) : a * (b * c) = b * (a * c) := by
  rw [← mul_assoc, mul_comm a b, mul_assoc]

@[simp] theorem mul_zero (a : R) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = 0 + a * 0 := by
    rw [← left_distrib, add_zero, zero_add]
  have h2 := congrArg (fun t => t + -(a * 0)) h
  simpa [add_assoc, add_right_neg, add_zero] using h2

@[simp] theorem zero_mul (a : R) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

theorem neg_mul (a b : R) : (-a) * b = -(a * b) := by
  have h : (-a) * b + a * b = 0 := by
    rw [← right_distrib, add_left_neg, zero_mul]
  have h2 := congrArg (fun t => t + -(a * b)) h
  simpa [add_assoc, add_right_neg, zero_add] using h2

theorem mul_neg (a b : R) : a * (-b) = -(a * b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem neg_add (a b : R) : -(a + b) = -a + -b := by
  have h : -(a + b) + (a + b) = (-a + -b) + (a + b) := by
    rw [add_left_neg]
    calc
      (0 : R) = (-a + a) + (-b + b) := by rw [add_left_neg, add_left_neg, add_zero]
      _ = -a + (a + (-b + b)) := by rw [add_assoc]
      _ = -a + (-b + (a + b)) := by rw [add_left_comm a (-b) b]
      _ = (-a + -b) + (a + b) := by rw [← add_assoc]
  have h2 := congrArg (fun t => t + -(a + b)) h
  simpa [add_assoc, add_right_neg, add_zero] using h2

@[simp] theorem neg_neg (a : R) : -(-a) = a := by
  have h : -(-a) + -a = a + -a := by rw [add_left_neg, add_right_neg]
  have h2 := congrArg (fun t => t + a) h
  simpa [add_assoc, add_left_neg, add_zero] using h2

@[simp] theorem neg_zero : -(0 : R) = 0 := by
  have h := add_left_neg (0 : R)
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
  rw [right_distrib, one_mul]

end SolisField

open SolisField

/-- Three-dimensional vector over `R`. -/
structure Vec3 (R : Type) where
  x : R
  y : R
  z : R

namespace Vec3

variable {R : Type} [SolisField R]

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
  simp only [mul_sub, sub_eq_add_neg]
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
  simp only [mul_sub, sub_eq_add_neg]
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
    simp only [mul_sub, sub_eq_add_neg]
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
  simpa [add_assoc, add_right_neg, zero_add] using h2

/-- Triple product identity: `s · (a × (a × s)) = - ||a × s||^2`. -/
theorem dot_self_cross_cross (a s : Vec3 R) :
    dot s (cross a (cross a s)) = - normSq (cross a s) := by
  unfold normSq
  exact dot_cross_swap a s (cross a s)

/-- BAC–CAB vector triple product identity: `a × (a × s) = (a · s) a - ||a||^2 s`. -/
theorem cross_cross_eq (a s : Vec3 R) :
    cross a (cross a s) = sub (smul (dot a s) a) (smul (normSq a) s) := by
  ext <;> unfold cross sub smul dot normSq <;>
    simp only [mul_sub, right_distrib, sub_eq_add_neg, neg_add, neg_neg]
  · calc
      a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) + (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))
        = (a.x * s.x * a.x + a.y * s.y * a.x + a.z * s.z * a.x) +
          (-(a.x * a.x * s.x) + -(a.y * a.y * s.x) + -(a.z * a.z * s.x)) := by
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
              a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) +
                (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))
                = 0 + (a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) +
                  (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))) := by rw [zero_add]
              _ = (a.x * a.x * s.x + -(a.x * a.x * s.x)) +
                  (a.y * (a.x * s.y) + -(a.y * (a.y * s.x)) +
                  (-(a.z * (a.z * s.x)) + a.z * (a.x * s.z))) := by rw [add_right_neg]
              _ = (a.x * a.x * s.x + a.y * (a.x * s.y) + a.z * (a.x * s.z)) +
                  (-(a.x * a.x * s.x) + -(a.y * (a.y * s.x)) + -(a.z * (a.z * s.x))) := by ac_rfl
  · calc
      a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) + (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))
        = (a.x * s.x * a.y + a.y * s.y * a.y + a.z * s.z * a.y) +
          (-(a.x * a.x * s.y) + -(a.y * a.y * s.y) + -(a.z * a.z * s.y)) := by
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
              a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) +
                (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))
                = 0 + (a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) +
                  (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))) := by rw [zero_add]
              _ = (a.y * a.y * s.y + -(a.y * a.y * s.y)) +
                  (a.z * (a.y * s.z) + -(a.z * (a.z * s.y)) +
                  (-(a.x * (a.x * s.y)) + a.x * (a.y * s.x))) := by rw [add_right_neg]
              _ = (a.x * (a.y * s.x) + a.y * a.y * s.y + a.z * (a.y * s.z)) +
                  (-(a.x * (a.x * s.y)) + -(a.y * a.y * s.y) + -(a.z * (a.z * s.y))) := by ac_rfl
  · calc
      a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) + (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))
        = (a.x * s.x * a.z + a.y * s.y * a.z + a.z * s.z * a.z) +
          (-(a.x * a.x * s.z) + -(a.y * a.y * s.z) + -(a.z * a.z * s.z)) := by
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
              a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) +
                (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))
                = 0 + (a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) +
                  (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))) := by rw [zero_add]
              _ = (a.z * a.z * s.z + -(a.z * a.z * s.z)) +
                  (a.x * (a.z * s.x) + -(a.x * (a.x * s.z)) +
                  (-(a.y * (a.y * s.z)) + a.y * (a.z * s.y))) := by rw [add_right_neg]
              _ = (a.x * (a.z * s.x) + a.y * (a.z * s.y) + a.z * a.z * s.z) +
                  (-(a.x * (a.x * s.z)) + -(a.y * (a.y * s.z)) + -(a.z * a.z * s.z)) := by ac_rfl

/-- Orthogonal double-cross norm identity: `||a × (a × s)||^2 = ||a||^2 * ||a × s||^2`. -/
theorem cross_cross_normSq (a s : Vec3 R) :
    normSq (cross a (cross a s)) = normSq a * normSq (cross a s) := by
  set u := cross a s
  have hau : dot a u = 0 := dot_self_cross_left a s
  -- Apply BAC-CAB to `cross a (cross a u)` and dot with `u`:
  -- ||a × u||^2 = - u · (a × (a × u)) = - u · ((a·u) a - ||a||^2 u) = ||a||^2 ||u||^2
  have h1 : dot u (cross a (cross a u)) = - normSq (cross a u) :=
    dot_self_cross_cross a u
  have h2 : dot u (cross a (cross a u)) = -(normSq a * normSq u) := by
    rw [cross_cross_eq a u, hau]
    unfold dot sub smul normSq
    simp only [zero_mul, zero_add, sub_eq_add_neg, mul_neg, neg_add, neg_mul]
    have hx :
        -(u.x * ((a.x * a.x + a.y * a.y + a.z * a.z) * u.x)) +
        -(u.y * ((a.x * a.x + a.y * a.y + a.z * a.z) * u.y)) +
        -(u.z * ((a.x * a.x + a.y * a.y + a.z * a.z) * u.z))
        = -((a.x * a.x + a.y * a.y + a.z * a.z) *
            (u.x * u.x + u.y * u.y + u.z * u.z)) := by
      simp only [left_distrib, neg_add, mul_left_comm]
    exact hx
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
  set denom : R := (1 : R) + normSq a
  set c : R := two R / denom
  set u : Vec3 R := cross a s
  set w : Vec3 R := cross a u
  have hdenom : denom ≠ 0 := one_add_normSq_ne_zero a
  have hc : c * denom = two R := SolisField.div_eq (two R) denom hdenom
  have hsu : dot s u = 0 := dot_cross_self_right a s
  have hsw : dot s w = -normSq u := dot_self_cross_cross a s
  have huw : dot u w = 0 := dot_cross_self_left a u
  have hww : normSq w = normSq a * normSq u := cross_cross_normSq a s
  rw [normSq_add, dot_smul_right, dot_add_right, hsu, hsw, zero_add,
      normSq_smul, normSq_add, huw, hww]
  have hmid : two R * (0 : R) = 0 := mul_zero _
  rw [hmid, add_zero]
  have hsum : normSq u + normSq a * normSq u = denom * normSq u := by
    change normSq u + normSq a * normSq u = ((1 : R) + normSq a) * normSq u
    rw [right_distrib, one_mul]
  rw [hsum]
  have hcancel : two R * (c * -normSq u) + (c * c) * (denom * normSq u) = 0 := by
    calc
      two R * (c * -normSq u) + (c * c) * (denom * normSq u)
        = -(c * two R * normSq u) + (c * (c * denom)) * normSq u := by
            simp only [mul_neg, neg_mul, mul_assoc, mul_left_comm, mul_comm (two R) c]
      _ = -(c * two R * normSq u) + (c * two R) * normSq u := by rw [hc]
      _ = 0 := add_left_neg _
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
  set denom : R := (1 : R) + normSq a
  set c : R := two R / denom
  set u : Vec3 R := cross a s
  set w : Vec3 R := cross a u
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
    ext <;> unfold sub smul <;> simp only [zero_mul, zero_add, sub_eq_add_neg, neg_mul]
  rw [h_cross_add, h_cross_smul, h_cross_add, h_aw']
  ext <;> unfold sub add smul <;>
    simp only [sub_eq_add_neg, neg_add, neg_mul, mul_neg, neg_neg, left_distrib, right_distrib]
  · have hcu : c * u.x + c * (normSq a * u.x) = u.x + u.x := by
      calc
        c * u.x + c * (normSq a * u.x) = c * (((1 : R) + normSq a) * u.x) := by
          rw [right_distrib, one_mul, left_distrib]
        _ = (c * denom) * u.x := by rw [← mul_assoc]
        _ = two R * u.x := by rw [hc]
        _ = u.x + u.x := two_mul u.x
    calc
      s.x + (c * u.x + c * w.x) + (-(u.x) + (-(c * w.x) + -(c * (-(normSq a * u.x)))))
        = s.x + (c * u.x + c * (normSq a * u.x)) + -(u.x) + (c * w.x + -(c * w.x)) := by
            simp only [mul_neg, neg_neg]; ac_rfl
      _ = s.x + (u.x + u.x) + -(u.x) + 0 := by rw [hcu, add_right_neg]
      _ = s.x + u.x := by rw [add_zero, add_assoc, add_assoc, add_right_neg, add_zero]
  · have hcu : c * u.y + c * (normSq a * u.y) = u.y + u.y := by
      calc
        c * u.y + c * (normSq a * u.y) = c * (((1 : R) + normSq a) * u.y) := by
          rw [right_distrib, one_mul, left_distrib]
        _ = (c * denom) * u.y := by rw [← mul_assoc]
        _ = two R * u.y := by rw [hc]
        _ = u.y + u.y := two_mul u.y
    calc
      s.y + (c * u.y + c * w.y) + (-(u.y) + (-(c * w.y) + -(c * (-(normSq a * u.y)))))
        = s.y + (c * u.y + c * (normSq a * u.y)) + -(u.y) + (c * w.y + -(c * w.y)) := by
            simp only [mul_neg, neg_neg]; ac_rfl
      _ = s.y + (u.y + u.y) + -(u.y) + 0 := by rw [hcu, add_right_neg]
      _ = s.y + u.y := by rw [add_zero, add_assoc, add_assoc, add_right_neg, add_zero]
  · have hcu : c * u.z + c * (normSq a * u.z) = u.z + u.z := by
      calc
        c * u.z + c * (normSq a * u.z) = c * (((1 : R) + normSq a) * u.z) := by
          rw [right_distrib, one_mul, left_distrib]
        _ = (c * denom) * u.z := by rw [← mul_assoc]
        _ = two R * u.z := by rw [hc]
        _ = u.z + u.z := two_mul u.z
    calc
      s.z + (c * u.z + c * w.z) + (-(u.z) + (-(c * w.z) + -(c * (-(normSq a * u.z)))))
        = s.z + (c * u.z + c * (normSq a * u.z)) + -(u.z) + (c * w.z + -(c * w.z)) := by
            simp only [mul_neg, neg_neg]; ac_rfl
      _ = s.z + (u.z + u.z) + -(u.z) + 0 := by rw [hcu, add_right_neg]
      _ = s.z + u.z := by rw [add_zero, add_assoc, add_assoc, add_right_neg, add_zero]

end SolisInvariants
