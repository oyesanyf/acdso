/-
  LeanML.Supervised.Classification.KNN
  ACDSO completion of the formerly `(TBD)` K-Nearest Neighbors module in
  `itsalissonsilva/lean-ml` (Apache-2.0), adapted to zero-Mathlib Lean 4 (v4.36.0).
-/
import LeanML.Init
import AcdsoFormal.Supervised

set_option autoImplicit false

namespace LeanML.Supervised.Classification.KNN

open AcdsoFormal.MLFoundations
open AcdsoFormal.Supervised

/-- Squared Euclidean neighbor distance. -/
def neighborSqDist (u v : SampleVec) : Int := sqDist u v

/-- Vote counter among retrieved `k` neighbor labels. -/
def countVotes (lbl : Int) (neighbors : List Int) : Nat :=
  AcdsoFormal.Supervised.countVotes lbl neighbors

/-- Exact distance from a query point to itself is zero (1-NN exact memorization property). -/
theorem knn_self_distance_zero (x : SampleVec) :
    neighborSqDist x x = 0 :=
  sqDist_self x

/-- Uniform feature scaling preserves exact nearest-neighbor distance rankings. -/
theorem knn_distance_scale_order_invariant (c : Int) (x a b : SampleVec)
    (h : neighborSqDist x a <= neighborSqDist x b) :
    neighborSqDist (vecScale c x) (vecScale c a) <=
      neighborSqDist (vecScale c x) (vecScale c b) :=
  AcdsoFormal.Supervised.knn_distance_scale_order_invariant c x a b h

/-- Unanimous majority soundness: when all `k` retrieved neighbors share label `lbl`,
`lbl` receives all `k` votes. -/
theorem knn_unanimous_majority (lbl : Int) (neighbors : List Int)
    (hAll : ∀ v ∈ neighbors, v = lbl) :
    countVotes lbl neighbors = neighbors.length :=
  AcdsoFormal.Supervised.knn_unanimous_majority lbl neighbors hAll

end LeanML.Supervised.Classification.KNN
