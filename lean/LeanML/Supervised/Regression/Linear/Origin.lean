/-
  Copyright (c) 2026 Alisson Matheus Silva. All rights reserved.
  Released under Apache 2.0 license as described in the file LICENSE.
  Original Author: Alisson Matheus Silva (https://github.com/itsalissonsilva/lean-ml).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): exact cleared-denominator
  OLS optimality proof for regression through the origin `y = w * x`.
-/
import LeanML.Init

set_option autoImplicit false

namespace LeanML.Supervised.Regression.Linear.Origin

/-- `Sxx = sum_i x_i^2`. -/
def Sxx (xs : List ScalarPair) : Int := AcdsoFormal.Optimization.sumXX xs

/-- `Sxy = sum_i x_i * y_i`. -/
def Sxy (xs : List ScalarPair) : Int := AcdsoFormal.Optimization.sumXY xs

/-- `Syy = sum_i y_i^2`. -/
def Syy (xs : List ScalarPair) : Int := AcdsoFormal.Optimization.sumYY xs

/-- Squared loss `loss(w) = sum_i (w * x_i - y_i)^2`. -/
def loss (xs : List ScalarPair) (w : Int) : Int :=
  AcdsoFormal.Optimization.squaredLoss w xs

/-- Cleared-denominator squared loss `q^2 * loss(p / q) = sum_i (p * x_i - q * y_i)^2`. -/
def scaledLoss (xs : List ScalarPair) (p q : Int) : Int :=
  AcdsoFormal.Optimization.scaledSquaredLoss p q xs

theorem Sxx_nonneg (xs : List ScalarPair) : 0 <= Sxx xs :=
  AcdsoFormal.Optimization.sumXX_nonneg xs

theorem loss_nonneg (xs : List ScalarPair) (w : Int) : 0 <= loss xs w :=
  AcdsoFormal.Optimization.squared_loss_nonneg w xs

/-- Exact cleared-denominator OLS optimality for all rational slopes `w = p / q`:
`q^2 * (Sxx * Syy - Sxy^2) <= Sxx * scaledLoss(p, q)` with equality at `a* = Sxy / Sxx`. -/
theorem aStar_minimizes_rational (xs : List ScalarPair) (p q : Int) :
    (q * q) * (Sxx xs * Syy xs - Sxy xs * Sxy xs) <= Sxx xs * scaledLoss xs p q :=
  AcdsoFormal.Optimization.origin_ols_optimality p q xs

/-- Exact integer-slope OLS optimality: `Sxx * Syy - Sxy^2 <= Sxx * loss(w)`. -/
theorem aStar_minimizes_int (xs : List ScalarPair) (w : Int) :
    Sxx xs * Syy xs - Sxy xs * Sxy xs <= Sxx xs * loss xs w :=
  AcdsoFormal.Optimization.origin_ols_int_optimality w xs

end LeanML.Supervised.Regression.Linear.Origin
