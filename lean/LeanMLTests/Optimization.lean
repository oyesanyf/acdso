/-
  LeanMLTests.Optimization
  Verification suite for LeanML.Optimization.Basic.
-/
import LeanML.Optimization

open LeanML.Optimization

#check @mse_midpoint_convex
#check @squared_loss_midpoint_convex
#check @hinge_loss_midpoint_convex
#check @gd_quadratic_descent_step
#check @gd_unit_step_nonincreasing
#check @gd_quadratic_multi_step_monotone

example : quadObj 1 3 (gdIterateUnit 1 3 1 4 10) <= quadObj 1 3 10 :=
  gd_quadratic_multi_step_monotone 1 3 1 4 10 (by omega) (by omega)
