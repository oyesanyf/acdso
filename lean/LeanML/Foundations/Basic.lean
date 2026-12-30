/-
  LeanML.Foundations.Basic
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init

set_option autoImplicit false

namespace LeanML.Foundations

/-- Sum of an integer-valued function over a finite list of samples. -/
def listSum {α : Type} (f : α → Int) : List α → Int
  | [] => 0
  | x :: xs => f x + listSum f xs

/-- Non-negativity of a finite sum of non-negative terms. -/
theorem listSum_nonneg {α : Type} (f : α → Int) (hf : ∀ x, 0 <= f x) (xs : List α) :
    0 <= listSum f xs := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons x rest ih =>
    simp only [listSum]
    exact Int.add_nonneg (hf x) ih

/-- Sum of identically zero terms is zero. -/
theorem listSum_zero {α : Type} (f : α → Int) (hf : ∀ x, f x = 0) (xs : List α) :
    listSum f xs = 0 := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp [listSum, hf x, ih]

end LeanML.Foundations
