/-
  LeanML.Supervised.Classification.SVM
  ACDSO completion of the formerly `(TBD)` Support Vector Machines module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Supervised.Classification.SVM

open AcdsoFormal.MLFoundations
open AcdsoFormal.Supervised

/-- SVM hinge loss `max(0, margin - signedScore)`. -/
def hingeLoss (margin signedScore : Int) : Int :=
  AcdsoFormal.Supervised.hingeLoss margin signedScore

/-- Total empirical hinge loss over labeled vectors `(x_i, y_i)`. -/
def totalHingeLoss (margin : Int) (w : SampleVec) (xs : List (SampleVec × Int)) : Int :=
  AcdsoFormal.Supervised.totalHingeLoss margin w xs

/-- Soft-margin L2 SVM objective `lam * ‖w‖^2 + C * sum hinge_i`. -/
def softMarginObjective (lam cPen margin : Int) (w : SampleVec)
    (xs : List (SampleVec × Int)) : Int :=
  lam * sqNorm w + cPen * totalHingeLoss margin w xs

theorem hingeLoss_nonneg (margin score : Int) :
    0 <= hingeLoss margin score :=
  AcdsoFormal.Supervised.hingeLoss_nonneg margin score

theorem svm_margin_zero_hinge (margin score : Int) (h : margin <= score) :
    hingeLoss margin score = 0 :=
  AcdsoFormal.Supervised.svm_margin_zero_hinge margin score h

theorem hingeLoss_midpoint_convex (m s1 s2 : Int) :
    hingeLoss (2 * m) (s1 + s2) <= hingeLoss m s1 + hingeLoss m s2 :=
  AcdsoFormal.Supervised.hingeLoss_midpoint_convex m s1 s2

theorem svm_soft_margin_nonneg (lam cPen margin : Int) (w : SampleVec)
    (xs : List (SampleVec × Int)) (hLam : 0 <= lam) (hC : 0 <= cPen) :
    0 <= softMarginObjective lam cPen margin w xs :=
  AcdsoFormal.Supervised.svm_soft_margin_nonneg lam cPen margin w xs hLam hC

end LeanML.Supervised.Classification.SVM
