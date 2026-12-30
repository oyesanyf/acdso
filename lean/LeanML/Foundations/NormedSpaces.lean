/-
  LeanML.Foundations.NormedSpaces
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): inner products, squared norms,
  parallelogram law, arbitrary-dimension Cauchy-Schwarz, and metric compatibility.
-/
import LeanML.Foundations.MetricSpaces

set_option autoImplicit false

namespace LeanML.Foundations.NormedSpaces

open AcdsoFormal.MLFoundations
open LeanML.Foundations.MetricSpaces

/-- Finite-dimensional Euclidean inner product `⟨u, v⟩`. -/
def innerProd (u v : SampleVec) : Int := dotProd u v

/-- Squared L2 norm `‖u‖^2 = ⟨u, u⟩`. -/
def squaredNorm (u : SampleVec) : Int := sqNorm u

/-- Pointwise squared norm loss `‖prediction - target‖^2`. -/
def squaredNormLoss (prediction target : SampleVec) : Int :=
  squaredNorm (vecSub prediction target)

theorem squaredNormLoss_eq_squaredMetricLoss (prediction target : SampleVec) :
    squaredNormLoss prediction target = squaredMetricLoss prediction target :=
  (sqDist_eq_sqNorm_sub prediction target).symm

theorem squaredNormLoss_nonneg (prediction target : SampleVec) :
    0 <= squaredNormLoss prediction target :=
  sqNorm_nonneg (vecSub prediction target)

theorem squaredNormLoss_self (x : SampleVec) : squaredNormLoss x x = 0 := by
  rw [squaredNormLoss_eq_squaredMetricLoss]
  exact squaredMetricLoss_self x

theorem squaredNormLoss_comm (x y : SampleVec) :
    squaredNormLoss x y = squaredNormLoss y x := by
  rw [squaredNormLoss_eq_squaredMetricLoss, squaredNormLoss_eq_squaredMetricLoss]
  exact squaredMetricLoss_comm x y

theorem innerProd_comm (u v : SampleVec) : innerProd u v = innerProd v u :=
  dotProd_comm u v

theorem squaredNorm_nonneg (u : SampleVec) : 0 <= squaredNorm u :=
  sqNorm_nonneg u

theorem parallelogram_law (u v : SampleVec) (h : u.length = v.length) :
    squaredNorm (vecAdd u v) + squaredNorm (vecSub u v) =
      2 * (squaredNorm u + squaredNorm v) :=
  AcdsoFormal.MLFoundations.parallelogram_law u v h

theorem cauchy_schwarz (u v : SampleVec) (h : u.length = v.length) :
    innerProd u v * innerProd u v <= squaredNorm u * squaredNorm v :=
  AcdsoFormal.MLFoundations.cauchy_schwarz_vec u v h

end LeanML.Foundations.NormedSpaces
