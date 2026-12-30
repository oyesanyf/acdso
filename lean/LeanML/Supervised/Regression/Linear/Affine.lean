/-
  Copyright (c) 2026 Alisson Matheus Silva. All rights reserved.
  Released under Apache 2.0 license as described in the file LICENSE.
  Original Author: Alisson Matheus Silva (https://github.com/itsalissonsilva/lean-ml).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): exact affine OLS optimality
  for `y = w * x + b` via both empirical centroid intercept minimization and
  2-parameter multivariate normal equations.
-/
import LeanML.Init
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Supervised.Regression.Linear.Affine

open AcdsoFormal.MLFoundations
open AcdsoFormal.Supervised

/-- Empirical squared loss `loss(w, b) = sum_i ((w * x_i + b) - y_i)^2`. -/
def loss (xs : List ScalarPair) (w b : Int) : Int :=
  affineSquaredLoss w b xs

/-- Design matrix `[x_i, 1]` for affine regression `y = w * x + b`. -/
def affineDesignMatrix (xs : List Int) : DesignMatrix :=
  xs.map (fun x => [x, 1])

theorem affineDesignMatrix_length (xs : List Int) :
    (affineDesignMatrix xs).length = xs.length := by
  simp [affineDesignMatrix]

/-- For any fixed slope `w`, the empirical mean of residuals `b* = mean(y_i - w * x_i)`
globally minimizes `n * loss(w, b)` over all `b : Int`. -/
theorem intercept_optimal_for_slope (xs : List ScalarPair) (w b : Int) :
    ((affineResiduals w xs).length : Int) * sumSqList (affineResiduals w xs) -
      sumList (affineResiduals w xs) * sumList (affineResiduals w xs) <=
      ((affineResiduals w xs).length : Int) * loss xs w b :=
  affine_ols_intercept_optimality w b xs

/-- Joint 2-parameter affine OLS optimality: whenever `[wStar, bStar]` satisfies the
normal equations against any perturbation `[dw, db]`, `(wStar, bStar)` globally minimizes
empirical squared error over all `(wStar + dw, bStar + db)`. -/
theorem affine_ols_minimizes
    (x y : List Int) (wStar bStar dw db : Int)
    (hRows : x.length = y.length)
    (hNormalEq :
      dotProd (matVecMul (affineDesignMatrix x) [dw, db])
        (vecSub (matVecMul (affineDesignMatrix x) [wStar, bStar]) y) = 0) :
    sqDist (matVecMul (affineDesignMatrix x) [wStar, bStar]) y <=
      sqDist (matVecMul (affineDesignMatrix x) (vecAdd [wStar, bStar] [dw, db])) y := by
  exact multivariate_ols_optimality
    (affineDesignMatrix x) y [wStar, bStar] [dw, db]
    rfl (by rw [affineDesignMatrix_length, hRows]) hNormalEq

end LeanML.Supervised.Regression.Linear.Affine
