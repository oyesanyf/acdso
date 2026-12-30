/-
  LeanML.Supervised.NeuralNets.MLP
  ACDSO completion of the formerly `(TBD)` Multi-Layer Perceptron module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.NeuralNets

set_option autoImplicit false

namespace LeanML.Supervised.NeuralNets.MLP

/-- Exact ReLU activation `max(0, x)`. -/
def relu (x : Int) : Int := AcdsoFormal.NeuralNets.relu x

/-- Element-wise ReLU layer. -/
def reluVec (zs : SampleVec) : SampleVec := AcdsoFormal.NeuralNets.reluVec zs

/-- Exact 2-layer MLP forward pass `⟨w2, relu(W1 x + b1)⟩ + b2`. -/
def mlpTwoLayerForward
    (W1 : DesignMatrix) (b1 w2 : SampleVec) (b2 : Int) (x : SampleVec) : Int :=
  AcdsoFormal.NeuralNets.mlpTwoLayerForward W1 b1 w2 b2 x

theorem relu_nonneg (x : Int) : 0 <= relu x :=
  AcdsoFormal.NeuralNets.relu_nonneg x

theorem relu_idempotent (x : Int) : relu (relu x) = relu x :=
  AcdsoFormal.NeuralNets.relu_idempotent x

theorem relu_subadditive (a b : Int) : relu (a + b) <= relu a + relu b :=
  AcdsoFormal.NeuralNets.relu_subadditive a b

theorem relu_lipschitz (a b : Int) :
    (Int.natAbs (relu a - relu b) : Int) <= (Int.natAbs (a - b) : Int) :=
  AcdsoFormal.NeuralNets.relu_lipschitz a b

theorem reluVec_all_nonneg (zs : SampleVec) : ∀ h ∈ reluVec zs, 0 <= h :=
  AcdsoFormal.NeuralNets.reluVec_all_nonneg zs

end LeanML.Supervised.NeuralNets.MLP
