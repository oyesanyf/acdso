/-
  LeanMLTests.SVM
  Verification suite for LeanML.Supervised.Classification.SVM.
-/
import LeanML.Supervised.Classification.SVM

open LeanML.Supervised.Classification.SVM

#check @hingeLoss
#check @totalHingeLoss
#check @softMarginObjective
#check @hingeLoss_nonneg
#check @svm_margin_zero_hinge
#check @hingeLoss_midpoint_convex
#check @svm_soft_margin_nonneg

example : hingeLoss 1 3 = 0 := svm_margin_zero_hinge 1 3 (by omega)
example : hingeLoss 1 (-2) = 3 := by decide
