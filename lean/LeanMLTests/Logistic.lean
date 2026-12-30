/-
  LeanMLTests.Logistic
  Verification suite for LeanML.Supervised.Classification.Logistic.
-/
import LeanML.Supervised.Classification.Logistic

open LeanML.Supervised.Classification.Logistic

#check @linearScore
#check @sigmoidNum
#check @sigmoidDen
#check @sigmoid_strict_bounds
#check @sigmoid_complement_symm
#check @sigmoid_monotone
#check @sigmoid_half_threshold

example : sigmoidNum 0 * 2 = sigmoidDen 0 := by decide
example : sigmoidNum (-2) * sigmoidDen 3 <= sigmoidNum 3 * sigmoidDen (-2) :=
  sigmoid_monotone (-2) 3 (by omega)
