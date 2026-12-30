/-
  LeanMLTests.Origin
  Verification suite for LeanML.Supervised.Regression.Linear.Origin.
-/
import LeanML.Supervised.Regression.Linear.Origin

open LeanML.Supervised.Regression.Linear.Origin

#check @Sxx
#check @Sxy
#check @Syy
#check @loss
#check @scaledLoss
#check @aStar_minimizes_rational
#check @aStar_minimizes_int

example : Sxx [(1, 2), (2, 4), (3, 6)] = 14 := by decide
example : loss [(1, 2), (2, 4), (3, 6)] 2 = 0 := by decide
