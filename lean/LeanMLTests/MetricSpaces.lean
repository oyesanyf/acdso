/-
  LeanMLTests.MetricSpaces
  Verification suite for LeanML.Foundations.MetricSpaces.
-/
import LeanML.Foundations.MetricSpaces

open LeanML.Foundations.MetricSpaces

#check @metricLoss_nonneg
#check @metricLoss_self
#check @metricLoss_comm
#check @metricLoss_triangle
#check @squaredMetricLoss_nonneg
#check @empiricalMetricLoss_nonneg
#check @empiricalSquaredMetricLoss_nonneg

example : metricLoss [1, 2] [4, -1] = 6 := by decide
example : squaredMetricLoss [1, 2] [4, -1] = 18 := by decide
example : empiricalMetricLoss [[1, 2], [0, 0]] [[1, 2], [0, 0]] = 0 :=
  empiricalMetricLoss_self [[1, 2], [0, 0]]
