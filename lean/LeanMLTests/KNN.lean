/-
  LeanMLTests.KNN
  Verification suite for LeanML.Supervised.Classification.KNN.
-/
import LeanML.Supervised.Classification.KNN

open LeanML.Supervised.Classification.KNN

#check @neighborSqDist
#check @countVotes
#check @knn_self_distance_zero
#check @knn_distance_scale_order_invariant
#check @knn_unanimous_majority

example : countVotes 1 [1, 1, 1, 1] = 4 := by decide
example : neighborSqDist [1, 2] [1, 2] = 0 := knn_self_distance_zero [1, 2]
