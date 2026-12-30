/-
  LeanMLTests.Polynomial
  Verification suite for LeanML.Supervised.Regression.Polynomial.
-/
import LeanML.Supervised.Regression.Polynomial

open LeanML.Supervised.Regression.Polynomial

#check @polyFeatures
#check @polyFeatures_length
#check @polyDesignMatrix
#check @polyEval
#check @polyLoss
#check @polynomial_ols_minimizes

example : polyFeatures 3 2 = [1, 2, 4, 8] := by decide
example : polyEval 2 [1, 2, 3] 4 = 57 := by decide
example : polyLoss 2 [0, 1, 2] [1, 6, 17] [1, 2, 3] = 0 := by decide
