/-
  LeanML.Foundations.Losses.Squared
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Foundations.Losses.Basic

set_option autoImplicit false

namespace LeanML.Foundations.Losses

/-- Pointwise squared error `(prediction - target)^2`. -/
def squaredError (prediction target : Int) : Int :=
  residual prediction target * residual prediction target

/-- Empirical squared loss summed over paired prediction and target lists. -/
def squaredLoss (predictions targets : List Int) : Int :=
  empiricalLoss squaredError predictions targets

theorem squaredError_nonneg (prediction target : Int) :
    0 <= squaredError prediction target :=
  AcdsoFormal.Physics.int_sq_nonneg (residual prediction target)

theorem squaredError_self (x : Int) : squaredError x x = 0 := by
  simp [squaredError, residual]

theorem squaredLoss_nonneg (predictions targets : List Int) :
    0 <= squaredLoss predictions targets :=
  empiricalLoss_nonneg squaredError squaredError_nonneg predictions targets

theorem squaredLoss_self (xs : List Int) :
    squaredLoss xs xs = 0 :=
  empiricalLoss_self_zero squaredError squaredError_self xs

theorem squaredError_midpoint_convex (r1 r2 : Int) :
    (r1 + r2) * (r1 + r2) <= 2 * (r1 * r1 + r2 * r2) :=
  AcdsoFormal.Optimization.mse_midpoint_convex r1 r2

end LeanML.Foundations.Losses
