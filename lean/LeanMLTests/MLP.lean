/-
  LeanMLTests.MLP
  Verification suite for LeanML.Supervised.NeuralNets.MLP.
-/
import LeanML.Supervised.NeuralNets.MLP

open LeanML.Supervised.NeuralNets.MLP

#check @relu
#check @reluVec
#check @mlpTwoLayerForward
#check @relu_nonneg
#check @relu_idempotent
#check @relu_subadditive
#check @relu_lipschitz
#check @reluVec_all_nonneg

example : relu (-5) = 0 := by decide
example : relu 7 = 7 := by decide
example : mlpTwoLayerForward [[1, -2], [3, 1]] [0, -1] [2, 1] 1 [2, 1] = 7 := by decide
