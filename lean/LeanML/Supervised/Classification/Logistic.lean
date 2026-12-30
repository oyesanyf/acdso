/-
  LeanML.Supervised.Classification.Logistic
  ACDSO completion of the formerly `(TBD)` Logistic Regression module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Supervised.Classification.Logistic

open AcdsoFormal.MLFoundations
open AcdsoFormal.Supervised

/-- Linear logit score `z = ⟨w, x⟩ + b`. -/
def linearScore (w x : SampleVec) (b : Int) : Int :=
  dotProd w x + b

/-- Numerator of the exact rational logistic link `sigma(z) = (1 + |z| + z) / (2 * (1 + |z|))`. -/
def sigmoidNum (z : Int) : Int := rationalSigmoidNum z

/-- Denominator of the exact rational logistic link `2 * (1 + |z|)`. -/
def sigmoidDen (z : Int) : Int := rationalSigmoidDen z

/-- Logistic probability strictly lies inside `(0, 1)`: `0 < sigmoidNum z < sigmoidDen z`. -/
theorem sigmoid_strict_bounds (z : Int) :
    0 < sigmoidNum z ∧ sigmoidNum z < sigmoidDen z :=
  logistic_sigmoid_bounds z

/-- Exact complement symmetry: `sigma(z) + sigma(-z) = 1`. -/
theorem sigmoid_complement_symm (z : Int) :
    sigmoidNum z + sigmoidNum (-z) = sigmoidDen z :=
  logistic_sigmoid_symm z

/-- Monotonicity of logistic probabilities with respect to signed logit margin. -/
theorem sigmoid_monotone (z1 z2 : Int) (h : z1 <= z2) :
    sigmoidNum z1 * sigmoidDen z2 <= sigmoidNum z2 * sigmoidDen z1 :=
  logistic_sigmoid_monotone z1 z2 h

/-- Decision threshold consistency: a non-negative logit `0 <= z` yields probability `>= 1/2`
(`sigmoidDen z <= 2 * sigmoidNum z`). -/
theorem sigmoid_half_threshold (z : Int) (hz : 0 <= z) :
    sigmoidDen z <= 2 * sigmoidNum z := by
  unfold sigmoidDen sigmoidNum rationalSigmoidDen rationalSigmoidNum
  omega

end LeanML.Supervised.Classification.Logistic
