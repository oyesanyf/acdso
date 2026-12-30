/-
  LeanMLTests.Perceptron
  Verification suite for LeanML.Supervised.NeuralNets.Perceptron.
-/
import LeanML.Supervised.NeuralNets.Perceptron

open LeanML.Supervised.NeuralNets.Perceptron

#check @perceptronUpdate
#check @perceptron_mistake_improves_margin
#check @perceptron_novikoff_alignment_step
#check @perceptron_novikoff_norm_step
#check @perceptron_novikoff_mistake_bound

example : perceptronUpdate [1, -1] [2, 3] 1 = [3, 2] := by decide
