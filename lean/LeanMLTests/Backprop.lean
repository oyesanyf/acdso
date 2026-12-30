/-
  LeanMLTests.Backprop
  Verification suite for LeanML.Supervised.NeuralNets.Backprop.
-/
import LeanML.Supervised.NeuralNets.Backprop

open LeanML.Supervised.NeuralNets.Backprop

#check @twoLayerMseLoss
#check @backpropGradW1
#check @backpropGradW2
#check @backprop_chain_rule_w1_exact
#check @backprop_chain_rule_w2_exact

example : twoLayerMseLoss 2 5 (1 + 3) 1 2 0 =
    twoLayerMseLoss 2 5 1 1 2 0 + backpropGradW1 2 5 1 1 2 0 * 3 + ((2 * 2) * (2 * 2)) * (3 * 3) :=
  backprop_chain_rule_w1_exact 2 5 1 1 2 0 3
