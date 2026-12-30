/-
  LeanMLTests.VectorSpaces
  Verification suite for LeanML.Foundations.VectorSpaces.
-/
import LeanML.Foundations.VectorSpaces

open LeanML.Foundations.VectorSpaces

#check @linearCombination_length
#check @linearCombination_zero_weights
#check @linearCombination_zero_vectors
#check @linearCombination_add_weights
#check @linearCombination_add_vectors
#check @centroid_sse_decomposition
#check @centroid_minimizes_sse

example : linearCombination 2 [2, 3] [[1, -1], [4, 2]] = [14, 4] := by decide
example : scaledCentroid 2 [[2, 4], [6, 8]] = [8, 12] := by decide
