/-
  LeanML.Supervised.Regression.Ridge
  ACDSO completion of the formerly `(TBD)` L2-Regularized Ridge Regression module
  in `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Supervised.Regression.Ridge

open AcdsoFormal.MLFoundations
open AcdsoFormal.Supervised

/-- 1D Ridge loss `SSE(w) + lam * w^2`. -/
def ridgeLoss1D (lam w : Int) (xs : List ScalarPair) : Int :=
  AcdsoFormal.Optimization.ridgeLoss lam w xs

/-- Cleared-denominator 1D Ridge loss `q^2 * SSE(p / q) + lam * p^2`. -/
def scaledRidgeLoss1D (lam p q : Int) (xs : List ScalarPair) : Int :=
  AcdsoFormal.Optimization.scaledRidgeLoss lam p q xs

/-- Multivariate L2-regularized Ridge loss `‖X w - y‖^2 + lam * ‖w‖^2`. -/
def multivariateRidgeLoss (X : DesignMatrix) (y w : SampleVec) (lam : Int) : Int :=
  sqDist (matVecMul X w) y + lam * sqNorm w

/-- Positive-definiteness of 1D Ridge normal denominator `S_xx + lam > 0` for `lam > 0`. -/
theorem ridge_denom_pos (lam : Int) (xs : List ScalarPair) (hLam : 0 < lam) :
    0 < AcdsoFormal.Optimization.sumXX xs + lam :=
  AcdsoFormal.Optimization.ridge_denom_pos lam xs hLam

/-- Exact 1D cleared-denominator Ridge optimality for all rational slopes `w = p / q`. -/
theorem ridge_1d_minimizes (lam p q : Int) (xs : List ScalarPair) :
    (q * q) * ((AcdsoFormal.Optimization.sumXX xs + lam) * AcdsoFormal.Optimization.sumYY xs -
        AcdsoFormal.Optimization.sumXY xs * AcdsoFormal.Optimization.sumXY xs) <=
      (AcdsoFormal.Optimization.sumXX xs + lam) * scaledRidgeLoss1D lam p q xs :=
  AcdsoFormal.Optimization.ridge_optimality lam p q xs

/-- Multivariate Ridge loss is always non-negative whenever `lam >= 0`. -/
theorem multivariateRidgeLoss_nonneg (X : DesignMatrix) (y w : SampleVec) (lam : Int)
    (hLam : 0 <= lam) :
    0 <= multivariateRidgeLoss X y w lam :=
  Int.add_nonneg (sqDist_nonneg _ _) (Int.mul_nonneg hLam (sqNorm_nonneg w))

/-- Exact arbitrary-dimension Multivariate Ridge Optimality Theorem:
whenever `lam >= 0` and `wStar` satisfies the Ridge normal equations
`⟨X delta, X wStar - y⟩ + lam * ⟨delta, wStar⟩ = 0`, `wStar` globally minimizes
`‖X w - y‖^2 + lam * ‖w‖^2`. -/
theorem ridge_multivariate_minimizes
    (X : DesignMatrix) (y wStar delta : SampleVec) (lam : Int)
    (hLam : 0 <= lam)
    (hDim : wStar.length = delta.length)
    (hRows : X.length = y.length)
    (hRidgeNormal :
      dotProd (matVecMul X delta) (vecSub (matVecMul X wStar) y) + lam * dotProd delta wStar = 0) :
    multivariateRidgeLoss X y wStar lam <= multivariateRidgeLoss X y (vecAdd wStar delta) lam :=
  multivariate_ridge_optimality X y wStar delta lam hLam hDim hRows hRidgeNormal

end LeanML.Supervised.Regression.Ridge
