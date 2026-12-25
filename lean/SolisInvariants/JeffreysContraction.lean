/-
  SolisInvariants.JeffreysContraction
  -----------------------------------
  Self-contained formal Lean 4 proof (zero Mathlib dependency) of the LLG
  sphere-tangency invariant, Gilbert damping Lyapunov monotonicity, Jeffreys
  two-timescale dissipation bound, and discrete residual contraction.
-/
import UnitSphere

namespace SolisInvariants

open SolisField Vec3

/-- Ordered extension of `SolisField` with minimal non-negativity axioms. -/
class OrderedSolisField (R : Type) extends SolisField R, LE R where
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  add_le_add_left : ∀ {a b : R} (c : R), a ≤ b → c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, (0 : R) ≤ a → (0 : R) ≤ b → (0 : R) ≤ a * b
  mul_self_nonneg : ∀ a : R, (0 : R) ≤ a * a
  neg_nonpos_of_nonneg : ∀ {a : R}, (0 : R) ≤ a → -a ≤ (0 : R)
  mul_le_mul_of_nonneg_left : ∀ {a b c : R}, (0 : R) ≤ c → a ≤ b → c * a ≤ c * b

namespace OrderedSolisField

variable {R : Type} [OrderedSolisField R]

theorem add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h1 : a + (0 : R) ≤ a + b := add_le_add_left a hb
  rw [add_zero] at h1
  exact le_trans ha h1

theorem normSq_nonneg (u : Vec3 R) : (0 : R) ≤ normSq u := by
  unfold normSq dot
  exact add_nonneg (add_nonneg (mul_self_nonneg u.x) (mul_self_nonneg u.y))
                   (mul_self_nonneg u.z)

end OrderedSolisField

open OrderedSolisField

/-- Continuous LLG right-hand side `Ω × s` with `Ω = γ h + α (s × h)`, matching
    `ds/dt = -γ (s × h) - α (s × (s × h))` in `localrsi/solis/spinor_llg.py`. -/
def llgRhs {R : Type} [SolisField R] (gamma alpha : R) (s h : Vec3 R) : Vec3 R :=
  add (smul gamma (cross h s)) (smul alpha (cross (cross s h) s))

/-- Sphere-tangency invariant: `s · llgRhs(γ, α, s, h) = 0`. -/
theorem dot_s_llgRhs {R : Type} [SolisField R] (gamma alpha : R) (s h : Vec3 R) :
    dot s (llgRhs gamma alpha s h) = 0 := by
  unfold llgRhs
  rw [dot_add_right, dot_smul_right, dot_smul_right,
      dot_cross_self_right h s, dot_cross_self_right (cross s h) s]
  simp

/-- Cross-product skew symmetry: `h · (s × h) = 0`, and `(a × b) · c = a · (b × c)`. -/
theorem dot_cross_s_h_s_h {R : Type} [SolisField R] (s h : Vec3 R) :
    dot (cross (cross s h) s) h = normSq (cross s h) := by
  unfold normSq dot cross
  simp only [sub_mul, right_distrib, left_distrib, sub_eq_add_neg, neg_mul, mul_neg]
  simp only [mul_comm, mul_assoc, mul_left_comm]
  ac_rfl

/-- Energy-gradient pairing: `llgRhs(γ, α, s, h) · h = α ||s × h||^2`. -/
theorem dot_llgRhs_h {R : Type} [SolisField R] (gamma alpha : R) (s h : Vec3 R) :
    dot (llgRhs gamma alpha s h) h = alpha * normSq (cross s h) := by
  unfold llgRhs
  rw [dot_add_left, dot_smul_left, dot_smul_left,
      dot_comm (cross h s) h, dot_self_cross_left h s,
      dot_cross_s_h_s_h s h]
  simp

/-- Time derivative of Zeeman energy `E = -s · h` along continuous LLG flow. -/
def zeemanRate {R : Type} [SolisField R] (gamma alpha : R) (s h : Vec3 R) : R :=
  -dot (llgRhs gamma alpha s h) h

/-- Exact dissipation identity: `dE/dt = -α ||s × h||^2`. -/
theorem zeemanRate_eq {R : Type} [SolisField R] (gamma alpha : R) (s h : Vec3 R) :
    zeemanRate gamma alpha s h = -(alpha * normSq (cross s h)) := by
  unfold zeemanRate
  rw [dot_llgRhs_h]

/-- Lyapunov monotonicity: for non-negative Gilbert damping `α ≥ 0`, `dE/dt ≤ 0`. -/
theorem zeemanRate_nonpos {R : Type} [OrderedSolisField R]
    (gamma alpha : R) (s h : Vec3 R) (hα : (0 : R) ≤ alpha) :
    zeemanRate gamma alpha s h ≤ (0 : R) := by
  rw [zeemanRate_eq]
  exact neg_nonpos_of_nonneg (mul_nonneg hα (normSq_nonneg (cross s h)))

/-- Conservative limit: when `α = 0`, energy is strictly conserved (`dE/dt = 0`). -/
theorem zeemanRate_conservative {R : Type} [SolisField R] (gamma : R) (s h : Vec3 R) :
    zeemanRate gamma 0 s h = 0 := by
  rw [zeemanRate_eq]
  simp

/-- Jeffreys two-timescale viscoelastic dissipation rate:
    `dE_J/dt = -(α ||s × h_tot||^2 + β τ⁻¹ ||m - s||^2)`. -/
def jeffreysRate {R : Type} [SolisField R]
    (alpha beta invTau : R) (s hTot m : Vec3 R) : R :=
  -(alpha * normSq (cross s hTot) + beta * invTau * normSq (sub m s))

/-- Jeffreys dissipation invariant: `dE_J/dt ≤ 0` whenever `α, β, τ⁻¹ ≥ 0`. -/
theorem jeffreysRate_nonpos {R : Type} [OrderedSolisField R]
    (alpha beta invTau : R) (s hTot m : Vec3 R)
    (hα : (0 : R) ≤ alpha) (hβ : (0 : R) ≤ beta) (hτ : (0 : R) ≤ invTau) :
    jeffreysRate alpha beta invTau s hTot m ≤ (0 : R) := by
  unfold jeffreysRate
  apply neg_nonpos_of_nonneg
  exact add_nonneg
    (mul_nonneg hα (normSq_nonneg (cross s hTot)))
    (mul_nonneg (mul_nonneg hβ hτ) (normSq_nonneg (sub m s)))

/-- Natural-number power in `R`. -/
def powR {R : Type} [SolisField R] (q : R) : Nat → R
  | 0 => 1
  | k + 1 => q * powR q k

/-- Discrete Lyapunov contraction: if `r_{n+1} ≤ q r_n` with `q ≥ 0`, then `r_k ≤ q^k r_0`. -/
theorem discrete_contraction {R : Type} [OrderedSolisField R]
    (q : R) (r : Nat → R) (hq : (0 : R) ≤ q)
    (hstep : ∀ n : Nat, r (n + 1) ≤ q * r n) :
    ∀ k : Nat, r k ≤ powR q k * r 0 := by
  intro k
  induction k with
  | zero =>
    unfold powR
    rw [one_mul']
    exact le_refl (r 0)
  | succ n ih =>
    unfold powR
    have h1 : r (n + 1) ≤ q * r n := hstep n
    have h2 : q * r n ≤ q * (powR q n * r 0) := mul_le_mul_of_nonneg_left hq ih
    have h3 : q * (powR q n * r 0) = q * powR q n * r 0 := (mul_assoc q (powR q n) (r 0)).symm
    rw [h3] at h2
    exact le_trans h1 h2

end SolisInvariants
