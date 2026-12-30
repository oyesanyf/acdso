/-
  LeanML.Unsupervised.Clustering.KMeans
  ACDSO completion of the formerly `(TBD)` K-Means Clustering module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Unsupervised.Basic
import AcdsoFormal.Unsupervised

set_option autoImplicit false

namespace LeanML.Unsupervised.Clustering.KMeans

open AcdsoFormal.MLFoundations
open AcdsoFormal.Unsupervised

/-- Total K-Means within-cluster squared Euclidean distortion. -/
def kmeansDistortion (assignments : List (SampleVec × SampleVec)) : Int :=
  AcdsoFormal.Unsupervised.kmeansDistortion assignments

theorem kmeans_distortion_nonneg (assignments : List (SampleVec × SampleVec)) :
    0 <= kmeansDistortion assignments :=
  AcdsoFormal.Unsupervised.kmeans_distortion_nonneg assignments

/-- E-step assignment monotonicity: reassigning every point to a closer center
never increases total distortion. -/
theorem kmeans_assign_step_nonincreasing
    (pts : List SampleVec)
    (oldAssign newAssign : SampleVec → SampleVec)
    (hClosest : ∀ x ∈ pts, sqDist x (newAssign x) <= sqDist x (oldAssign x)) :
    kmeansDistortion (pts.map (fun x => (x, newAssign x))) <=
      kmeansDistortion (pts.map (fun x => (x, oldAssign x))) :=
  AcdsoFormal.Unsupervised.kmeans_assign_step_nonincreasing pts oldAssign newAssign hClosest

/-- M-step centroid update optimality. -/
theorem kmeans_mstep_centroid_optimal (c : Int) (cluster : List Int) :
    (cluster.length : Int) * sumSqList cluster - sumList cluster * sumList cluster <=
      (cluster.length : Int) * sseAt c cluster :=
  AcdsoFormal.Unsupervised.kmeans_mstep_centroid_optimal c cluster

/-- Combined Lloyd iteration monotone descent. -/
theorem kmeans_lloyd_iteration_monotone (d0 d1 d2 : Int)
    (hNonneg : 0 <= d2) (hEStep : d1 <= d0) (hMStep : d2 <= d1) :
    0 <= d2 ∧ d2 <= d0 :=
  AcdsoFormal.Unsupervised.kmeans_lloyd_iteration_monotone d0 d1 d2 hNonneg hEStep hMStep

end LeanML.Unsupervised.Clustering.KMeans
