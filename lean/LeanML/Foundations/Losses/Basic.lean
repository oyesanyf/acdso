/-
  LeanML.Foundations.Losses.Basic
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): shared pointwise and
  finite-sample empirical loss definitions over paired prediction/target lists.
-/
import LeanML.Init

set_option autoImplicit false

namespace LeanML.Foundations.Losses

/-- Pointwise scalar residual `prediction - target`. -/
def residual (prediction target : Int) : Int :=
  prediction - target

/-- Sum of a pointwise loss over paired prediction and target lists. -/
def empiricalLoss {α β : Type}
    (pointLoss : α → β → Int) : List α → List β → Int
  | [], _ => 0
  | _, [] => 0
  | p :: ps, t :: ts => pointLoss p t + empiricalLoss pointLoss ps ts

/-- Empirical loss is non-negative whenever the pointwise loss is non-negative. -/
theorem empiricalLoss_nonneg {α β : Type}
    (pointLoss : α → β → Int)
    (hpoint : ∀ a b, 0 <= pointLoss a b)
    (preds : List α) (targets : List β) :
    0 <= empiricalLoss pointLoss preds targets := by
  induction preds generalizing targets with
  | nil => exact Int.le_refl 0
  | cons p ps ih =>
    cases targets with
    | nil => exact Int.le_refl 0
    | cons t ts =>
      simp only [empiricalLoss]
      exact Int.add_nonneg (hpoint p t) (ih ts)

/-- Empirical loss vanishes identically when pointwise self-loss is zero. -/
theorem empiricalLoss_self_zero {α : Type}
    (pointLoss : α → α → Int)
    (hself : ∀ a, pointLoss a a = 0)
    (xs : List α) :
    empiricalLoss pointLoss xs xs = 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp [empiricalLoss, hself x, ih]

end LeanML.Foundations.Losses
