/-
  LeanML.Supervised.NeuralNets.Perceptron
  ACDSO completion of the formerly `(TBD)` Single-Layer Perceptron module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.NeuralNets

set_option autoImplicit false

namespace LeanML.Supervised.NeuralNets.Perceptron

open AcdsoFormal.MLFoundations
open AcdsoFormal.NeuralNets

/-- Single Perceptron mistake update `w' = w + y * x`. -/
def perceptronUpdate (w x : SampleVec) (y : Int) : SampleVec :=
  AcdsoFormal.NeuralNets.perceptronUpdate w x y

theorem perceptron_mistake_improves_margin (w x : SampleVec) (y : Int)
    (hLen : w.length = x.length) (hLabel : y * y = 1) :
    y * dotProd (perceptronUpdate w x y) x = y * dotProd w x + sqNorm x :=
  AcdsoFormal.NeuralNets.perceptron_mistake_improves_margin w x y hLen hLabel

theorem perceptron_novikoff_alignment_step (w wStar x : SampleVec) (y gamma : Int)
    (hLen : w.length = x.length)
    (hMargin : gamma <= y * dotProd wStar x) :
    dotProd w wStar + gamma <= dotProd (perceptronUpdate w x y) wStar :=
  AcdsoFormal.NeuralNets.perceptron_novikoff_alignment_step w wStar x y gamma hLen hMargin

theorem perceptron_novikoff_norm_step (w x : SampleVec) (y rSq : Int)
    (hLen : w.length = x.length)
    (hLabel : y * y = 1)
    (hMistake : y * dotProd w x <= 0)
    (hRadius : sqNorm x <= rSq) :
    sqNorm (perceptronUpdate w x y) <= sqNorm w + rSq :=
  AcdsoFormal.NeuralNets.perceptron_novikoff_norm_step w x y rSq hLen hLabel hMistake hRadius

/-- Full Novikoff Perceptron Mistake Bound Theorem. -/
theorem perceptron_novikoff_mistake_bound
    (w wStar : SampleVec) (k : Nat) (gamma rSq : Int)
    (hLen : w.length = wStar.length)
    (hGamma : 0 <= gamma)
    (hAlign : (k : Int) * gamma <= dotProd w wStar)
    (hNorm : sqNorm w <= (k : Int) * rSq) :
    ((k : Int) * gamma) * ((k : Int) * gamma) <= ((k : Int) * rSq) * sqNorm wStar :=
  AcdsoFormal.NeuralNets.perceptron_novikoff_mistake_bound w wStar k gamma rSq hLen hGamma hAlign hNorm

end LeanML.Supervised.NeuralNets.Perceptron
