/-
  LeanMLTests.Affine
  Verification suite for LeanML.Supervised.Regression.Linear.Affine.
-/
import LeanML.Supervised.Regression.Linear.Affine

open LeanML.Supervised.Regression.Linear.Affine

#check @loss
#check @affineDesignMatrix
#check @intercept_optimal_for_slope
#check @affine_ols_minimizes

example : loss [(1, 3), (2, 5), (3, 7)] 2 1 = 0 := by decide
