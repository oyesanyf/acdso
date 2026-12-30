/-
  LeanML.Supervised.NeuralNets.Backprop
  ACDSO completion of the formerly `(TBD)` Backpropagation Correctness module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.NeuralNets

set_option autoImplicit false

namespace LeanML.Supervised.NeuralNets.Backprop

/-- Two-layer scalar network squared error loss. -/
def twoLayerMseLoss (x y w1 b1 w2 b2 : Int) : Int :=
  AcdsoFormal.NeuralNets.twoLayerMseLoss x y w1 b1 w2 b2

/-- Reverse-mode backpropagation adjoint `dL / dw1`. -/
def backpropGradW1 (x y w1 b1 w2 b2 : Int) : Int :=
  AcdsoFormal.NeuralNets.backpropGradW1 x y w1 b1 w2 b2

/-- Reverse-mode backpropagation adjoint `dL / dw2`. -/
def backpropGradW2 (x y w1 b1 w2 b2 : Int) : Int :=
  AcdsoFormal.NeuralNets.backpropGradW2 x y w1 b1 w2 b2

/-- Exact algebraic backpropagation correctness for layer-1 weight `w1`. -/
theorem backprop_chain_rule_w1_exact (x y w1 b1 w2 b2 eps : Int) :
    twoLayerMseLoss x y (w1 + eps) b1 w2 b2 =
      twoLayerMseLoss x y w1 b1 w2 b2 +
        backpropGradW1 x y w1 b1 w2 b2 * eps +
        ((w2 * x) * (w2 * x)) * (eps * eps) :=
  AcdsoFormal.NeuralNets.backprop_chain_rule_w1_exact x y w1 b1 w2 b2 eps

/-- Exact algebraic backpropagation correctness for layer-2 weight `w2`. -/
theorem backprop_chain_rule_w2_exact (x y w1 b1 w2 b2 eps : Int) :
    twoLayerMseLoss x y w1 b1 (w2 + eps) b2 =
      twoLayerMseLoss x y w1 b1 w2 b2 +
        backpropGradW2 x y w1 b1 w2 b2 * eps +
        ((w1 * x + b1) * (w1 * x + b1)) * (eps * eps) :=
  AcdsoFormal.NeuralNets.backprop_chain_rule_w2_exact x y w1 b1 w2 b2 eps

end LeanML.Supervised.NeuralNets.Backprop
