/-
  LeanML.Foundations.MetricSpaces
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): L1 metric and squared-L2
  metric pointwise and empirical losses over finite vector samples.
-/
import LeanML.Foundations.Losses.Basic

set_option autoImplicit false

namespace LeanML.Foundations.MetricSpaces

open AcdsoFormal.MLFoundations
open LeanML.Foundations.Losses

/-- Pointwise L1 metric loss between equal-dimensional sample vectors. -/
def metricLoss (prediction target : SampleVec) : Int :=
  l1Dist prediction target

/-- Pointwise squared Euclidean metric loss between sample vectors. -/
def squaredMetricLoss (prediction target : SampleVec) : Int :=
  sqDist prediction target

/-- Sum of pointwise L1 metric losses over paired finite sample lists. -/
def empiricalMetricLoss (predictions targets : List SampleVec) : Int :=
  empiricalLoss metricLoss predictions targets

/-- Sum of pointwise squared metric losses over paired finite sample lists. -/
def empiricalSquaredMetricLoss (predictions targets : List SampleVec) : Int :=
  empiricalLoss squaredMetricLoss predictions targets

theorem metricLoss_nonneg (prediction target : SampleVec) :
    0 <= metricLoss prediction target :=
  l1Dist_nonneg prediction target

theorem metricLoss_self (x : SampleVec) : metricLoss x x = 0 :=
  l1Dist_self x

theorem metricLoss_comm (x y : SampleVec) : metricLoss x y = metricLoss y x :=
  l1Dist_symm x y

theorem metricLoss_triangle (x y z : SampleVec)
    (h1 : x.length = y.length) (h2 : y.length = z.length) :
    metricLoss x z <= metricLoss x y + metricLoss y z :=
  l1Dist_triangle x y z h1 h2

theorem squaredMetricLoss_nonneg (prediction target : SampleVec) :
    0 <= squaredMetricLoss prediction target :=
  sqDist_nonneg prediction target

theorem squaredMetricLoss_self (x : SampleVec) : squaredMetricLoss x x = 0 :=
  sqDist_self x

theorem squaredMetricLoss_comm (x y : SampleVec) :
    squaredMetricLoss x y = squaredMetricLoss y x :=
  sqDist_symm x y

theorem empiricalMetricLoss_nonneg (predictions targets : List SampleVec) :
    0 <= empiricalMetricLoss predictions targets :=
  empiricalLoss_nonneg metricLoss metricLoss_nonneg predictions targets

theorem empiricalSquaredMetricLoss_nonneg (predictions targets : List SampleVec) :
    0 <= empiricalSquaredMetricLoss predictions targets :=
  empiricalLoss_nonneg squaredMetricLoss squaredMetricLoss_nonneg predictions targets

theorem empiricalMetricLoss_self (predictions : List SampleVec) :
    empiricalMetricLoss predictions predictions = 0 :=
  empiricalLoss_self_zero metricLoss metricLoss_self predictions

theorem empiricalSquaredMetricLoss_self (predictions : List SampleVec) :
    empiricalSquaredMetricLoss predictions predictions = 0 :=
  empiricalLoss_self_zero squaredMetricLoss squaredMetricLoss_self predictions

end LeanML.Foundations.MetricSpaces
