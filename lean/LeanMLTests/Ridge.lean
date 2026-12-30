/-
  LeanMLTests.Ridge
  Verification suite for LeanML.Supervised.Regression.Ridge.
-/
import LeanML.Supervised.Regression.Ridge

open LeanML.Supervised.Regression.Ridge

#check @ridgeLoss1D
#check @scaledRidgeLoss1D
#check @multivariateRidgeLoss
#check @ridge_denom_pos
#check @ridge_1d_minimizes
#check @ridge_multivariate_minimizes

example : 0 < AcdsoFormal.Optimization.sumXX [(0, 5), (0, -2)] + 1 :=
  ridge_denom_pos 1 [(0, 5), (0, -2)] (by omega)
