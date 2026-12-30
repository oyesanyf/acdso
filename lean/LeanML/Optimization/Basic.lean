/-
  LeanML.Optimization.Basic
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Completed for ACDSO zero-Mathlib Lean 4 (v4.36.0): loss functions, midpoint
  convexity, and L-smooth quadratic gradient descent monotonicity.
-/
import LeanML.Foundations
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Optimization

/-- 1D quadratic objective `Q(w) = a * w^2 - 2 * b * w`. -/
def quadObj (a b w : Int) : Int :=
  AcdsoFormal.Supervised.quadObj a b w

/-- Scalar squared-loss midpoint convexity: `(a + b)^2 <= 2 * (a^2 + b^2)`. -/
theorem mse_midpoint_convex (a b : Int) :
    (a + b) * (a + b) <= 2 * (a * a + b * b) :=
  AcdsoFormal.Optimization.mse_midpoint_convex a b

/-- Empirical squared-loss midpoint convexity over any finite sample list. -/
theorem squared_loss_midpoint_convex (w1 w2 : Int) (xs : List ScalarPair) :
    AcdsoFormal.Optimization.scaledSquaredLoss (w1 + w2) 2 xs <=
      2 * (AcdsoFormal.Optimization.squaredLoss w1 xs + AcdsoFormal.Optimization.squaredLoss w2 xs) :=
  AcdsoFormal.Optimization.squared_loss_midpoint_convex w1 w2 xs

/-- Hinge-loss midpoint convexity: `hinge(2m, s1 + s2) <= hinge(m, s1) + hinge(m, s2)`. -/
theorem hinge_loss_midpoint_convex (m s1 s2 : Int) :
    AcdsoFormal.Supervised.hingeLoss (2 * m) (s1 + s2) <=
      AcdsoFormal.Supervised.hingeLoss m s1 + AcdsoFormal.Supervised.hingeLoss m s2 :=
  AcdsoFormal.Supervised.hingeLoss_midpoint_convex m s1 s2

/-- Exact cleared-denominator L-smooth gradient descent single-step descent lemma:
for step size `eta = p / q` with `0 <= p` and `a * p <= 2 * q`, one GD step never
increases the quadratic objective `Q`. -/
theorem gd_quadratic_descent_step (a b w p q : Int)
    (hp : 0 <= p) (hStep : a * p <= 2 * q) :
    a * ((q * w - p * (a * w - b)) * (q * w - p * (a * w - b))) -
      2 * b * q * (q * w - p * (a * w - b)) <=
      (q * q) * quadObj a b w :=
  AcdsoFormal.Supervised.gd_quadratic_descent_step a b w p q hp hStep

/-- Unit-denominator GD step (`q = 1`): when `0 <= p` and `a * p <= 2`,
`Q(w - p * (a * w - b)) <= Q(w)`. -/
def gdStepUnit (a b p w : Int) : Int :=
  w - p * (a * w - b)

theorem gd_unit_step_nonincreasing (a b w p : Int)
    (hp : 0 <= p) (hStep : a * p <= 2) :
    quadObj a b (gdStepUnit a b p w) <= quadObj a b w := by
  have h := gd_quadratic_descent_step a b w p 1 hp (by omega)
  unfold quadObj AcdsoFormal.Supervised.quadObj at h ⊢
  unfold gdStepUnit
  simpa using h

/-- Iterated `k`-step unit gradient descent trajectory. -/
def gdIterateUnit (a b p : Int) : Nat → Int → Int
  | 0, w => w
  | Nat.succ k, w => gdIterateUnit a b p k (gdStepUnit a b p w)

/-- Multi-step GD monotonicity: after any `k : Nat` L-smooth GD iterations,
`Q(w_k) <= Q(w_0)`. -/
theorem gd_quadratic_multi_step_monotone (a b p : Int) (k : Nat) (w : Int)
    (hp : 0 <= p) (hStep : a * p <= 2) :
    quadObj a b (gdIterateUnit a b p k w) <= quadObj a b w := by
  induction k generalizing w with
  | zero => exact Int.le_refl _
  | succ k ih =>
    simp only [gdIterateUnit]
    have h1 : quadObj a b (gdStepUnit a b p w) <= quadObj a b w :=
      gd_unit_step_nonincreasing a b w p hp hStep
    have h2 : quadObj a b (gdIterateUnit a b p k (gdStepUnit a b p w)) <=
        quadObj a b (gdStepUnit a b p w) :=
      ih (gdStepUnit a b p w)
    exact Int.le_trans h2 h1

end LeanML.Optimization
