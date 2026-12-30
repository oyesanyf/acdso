/-
  LeanMLTests.NormedSpaces
  Verification suite for LeanML.Foundations.NormedSpaces.
-/
import LeanML.Foundations.NormedSpaces

open LeanML.Foundations.NormedSpaces

#check @squaredNormLoss_eq_squaredMetricLoss
#check @squaredNormLoss_nonneg
#check @innerProd_comm
#check @parallelogram_law
#check @cauchy_schwarz

example : innerProd [1, 2, 3] [4, -5, 6] = 12 := by decide
example : squaredNorm [3, 4] = 25 := by decide
example : innerProd [1, 2] [3, 4] * innerProd [1, 2] [3, 4] <=
    squaredNorm [1, 2] * squaredNorm [3, 4] :=
  cauchy_schwarz [1, 2] [3, 4] rfl
