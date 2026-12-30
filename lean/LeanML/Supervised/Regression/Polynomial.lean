/-
  LeanML.Supervised.Regression.Polynomial
  ACDSO completion of the formerly `(TBD)` Polynomial Regression module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Supervised.Regression.Polynomial

open AcdsoFormal.MLFoundations
open AcdsoFormal.Supervised

/-- Vandermonde polynomial feature vector `[1, x, x^2, ..., x^deg]`. -/
def polyFeatures (deg : Nat) (x : Int) : SampleVec :=
  AcdsoFormal.Supervised.polyFeatures deg x

theorem polyFeatures_length (deg : Nat) (x : Int) :
    (polyFeatures deg x).length = deg + 1 := by
  unfold polyFeatures
  induction deg with
  | zero => rfl
  | succ d ih =>
    simp [AcdsoFormal.Supervised.polyFeatures, ih]

/-- Vandermonde design matrix `Phi(x)` of shape `(n, deg + 1)`. -/
def polyDesignMatrix (deg : Nat) (xs : List Int) : DesignMatrix :=
  xs.map (polyFeatures deg)

theorem polyDesignMatrix_length (deg : Nat) (xs : List Int) :
    (polyDesignMatrix deg xs).length = xs.length := by
  simp [polyDesignMatrix]

/-- Degree-`deg` polynomial model prediction `p_w(x) = ⟨w, [1, x, ..., x^deg]⟩`. -/
def polyEval (deg : Nat) (w : SampleVec) (x : Int) : Int :=
  dotProd (polyFeatures deg x) w

/-- Empirical squared error of polynomial regression over `(xs, ys)`. -/
def polyLoss (deg : Nat) (xs ys w : List Int) : Int :=
  sqDist (matVecMul (polyDesignMatrix deg xs) w) ys

theorem polyLoss_nonneg (deg : Nat) (xs ys w : List Int) :
    0 <= polyLoss deg xs ys w :=
  sqDist_nonneg _ _

/-- Exact arbitrary-degree Polynomial Regression OLS optimality theorem:
whenever coefficient vector `wStar` satisfies the Vandermonde normal equations
`⟨Phi delta, Phi wStar - y⟩ = 0`, `wStar` globally minimizes `polyLoss deg xs ys`. -/
theorem polynomial_ols_minimizes
    (deg : Nat) (xs ys wStar delta : List Int)
    (hDim : wStar.length = delta.length)
    (hRows : xs.length = ys.length)
    (hNormalEq :
      dotProd (matVecMul (polyDesignMatrix deg xs) delta)
        (vecSub (matVecMul (polyDesignMatrix deg xs) wStar) ys) = 0) :
    polyLoss deg xs ys wStar <= polyLoss deg xs ys (vecAdd wStar delta) := by
  unfold polyLoss
  exact multivariate_ols_optimality
    (polyDesignMatrix deg xs) ys wStar delta
    hDim (by rw [polyDesignMatrix_length, hRows]) hNormalEq

end LeanML.Supervised.Regression.Polynomial
