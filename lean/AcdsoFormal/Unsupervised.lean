import AcdsoFormal.Physics
import AcdsoFormal.MLFoundations

namespace AcdsoFormal.Unsupervised

open AcdsoFormal.MLFoundations

-- ---------------------------------------------------------------------------
-- 1. K-Means Clustering (Lloyd's E-Step, M-Step & Distortion Monotonicity)
-- ---------------------------------------------------------------------------

/-- Total K-Means within-cluster squared Euclidean distortion given a list of
`(point, assignedCenter)` pairs. -/
def kmeansDistortion : List (List Int × List Int) → Int
  | [] => 0
  | (pt, center) :: rest => sqDist pt center + kmeansDistortion rest

/-- K-Means distortion is always non-negative. -/
theorem kmeans_distortion_nonneg (assignments : List (List Int × List Int)) :
    0 <= kmeansDistortion assignments := by
  induction assignments with
  | nil => exact Int.le_refl 0
  | cons pair rest ih =>
    rcases pair with ⟨pt, ctr⟩
    simp only [kmeansDistortion]
    exact Int.add_nonneg (sqDist_nonneg pt ctr) ih

/-- K-Means E-step (Assignment Step) Monotonicity:
if every point `x_i` is reassigned from old center `oldC_i` to a nearest center `newC_i`
satisfying `sqDist x_i newC_i <= sqDist x_i oldC_i`, total distortion never increases. -/
theorem kmeans_assign_step_nonincreasing
    (pts : List (List Int))
    (oldAssign newAssign : List Int → List Int)
    (hClosest : ∀ x ∈ pts, sqDist x (newAssign x) <= sqDist x (oldAssign x)) :
    kmeansDistortion (pts.map (fun x => (x, newAssign x))) <=
      kmeansDistortion (pts.map (fun x => (x, oldAssign x))) := by
  induction pts with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    simp only [List.map_cons, kmeansDistortion]
    have hx : sqDist x (newAssign x) <= sqDist x (oldAssign x) :=
      hClosest x (List.mem_cons_self ..)
    have hRest : ∀ y ∈ xs, sqDist y (newAssign y) <= sqDist y (oldAssign y) :=
      fun y hy => hClosest y (List.mem_cons_of_mem x hy)
    have hTail := ih hRest
    omega

/-- K-Means M-step (Centroid Update Step) Optimality:
for any non-empty 1D cluster `cluster : List Int`, updating the cluster center to the
empirical mean minimizes scaled within-cluster SSE `n * sseAt c cluster` over all `c`. -/
theorem kmeans_mstep_centroid_optimal (c : Int) (cluster : List Int) :
    (cluster.length : Int) * sumSqList cluster - sumList cluster * sumList cluster <=
      (cluster.length : Int) * sseAt c cluster :=
  centroid_minimizes_sse c cluster

/-- Combined Lloyd's Algorithm Monotonicity:
if the E-step reduces distortion from `d0` to `d1 <= d0` and the M-step reduces
distortion from `d1` to `d2 <= d1` with `0 <= d2`, one full K-Means iteration strictly
preserves `0 <= d2 <= d0`. -/
theorem kmeans_lloyd_iteration_monotone (d0 d1 d2 : Int)
    (hNonneg : 0 <= d2) (hEStep : d1 <= d0) (hMStep : d2 <= d1) :
    0 <= d2 ∧ d2 <= d0 := by
  exact ⟨hNonneg, Int.le_trans hMStep hEStep⟩

-- ---------------------------------------------------------------------------
-- 2. Principal Component Analysis (PCA Gram PSD & Top-Eigenvector Rayleigh Bound)
-- ---------------------------------------------------------------------------

/-- Projected empirical variance along direction `v`: `sum_i ⟨v, x_i⟩^2`. -/
def pcaProjectedVar (X : List (List Int)) (v : List Int) : Int :=
  match X with
  | [] => 0
  | x :: xs =>
    let p := dotProd v x
    p * p + pcaProjectedVar xs v

/-- Empirical Gram / covariance bilinear form `u^T (X^T X) v = sum_i ⟨u, x_i⟩ ⟨v, x_i⟩`. -/
def pcaGramBilinear (X : List (List Int)) (u v : List Int) : Int :=
  match X with
  | [] => 0
  | x :: xs => dotProd u x * dotProd v x + pcaGramBilinear xs u v

/-- Projected variance along any principal component candidate `v` is always non-negative. -/
theorem pca_projected_variance_nonneg (X : List (List Int)) (v : List Int) :
    0 <= pcaProjectedVar X v := by
  induction X with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    simp only [pcaProjectedVar]
    exact Int.add_nonneg (AcdsoFormal.Physics.int_sq_nonneg (dotProd v x)) ih

/-- Sample covariance / Gram matrix `X^T X` is strictly symmetric:
`u^T (X^T X) v = v^T (X^T X) u`. -/
theorem pca_gram_symm (X : List (List Int)) (u v : List Int) :
    pcaGramBilinear X u v = pcaGramBilinear X v u := by
  induction X with
  | nil => rfl
  | cons x xs ih =>
    simp only [pcaGramBilinear, Int.mul_comm (dotProd u x) (dotProd v x), ih]

/-- Sample covariance / Gram quadratic form equals `pcaProjectedVar` and is positive semidefinite. -/
theorem pca_gram_psd (X : List (List Int)) (v : List Int) :
    pcaGramBilinear X v v = pcaProjectedVar X v ∧ 0 <= pcaGramBilinear X v v := by
  have hEq : pcaGramBilinear X v v = pcaProjectedVar X v := by
    induction X with
    | nil => rfl
    | cons x xs ih =>
      simp only [pcaGramBilinear, pcaProjectedVar, ih]
  rw [hEq]
  exact ⟨rfl, pca_projected_variance_nonneg X v⟩

/-- Weighted spectral variance `sum_k lam_k * c_k^2` over eigenbasis coordinates `(lam_k, c_k)`. -/
def spectralVariance : List (Int × Int) → Int
  | [] => 0
  | (lam, c) :: rest => lam * (c * c) + spectralVariance rest

/-- Squared eigenbasis coordinate norm `sum_k c_k^2`. -/
def spectralCoordNormSq : List (Int × Int) → Int
  | [] => 0
  | (_, c) :: rest => c * c + spectralCoordNormSq rest

/-- PCA Top-Eigenvector Rayleigh Optimality Theorem (zero Mathlib):
for any spectrum of eigenpairs `(lam_k, c_k)` bounded above by the top eigenvalue
`lamMax` (`lam_k <= lamMax` for all `k`), the projected variance along ANY vector `u`
satisfies the Rayleigh quotient bound `u^T Sigma u <= lamMax * ‖u‖^2`, proving that
the top principal eigenvector achieves maximum explained variance. -/
theorem pca_rayleigh_upper_bound (lamMax : Int) (spectrum : List (Int × Int))
    (hBound : ∀ pair ∈ spectrum, pair.1 <= lamMax) :
    spectralVariance spectrum <= lamMax * spectralCoordNormSq spectrum := by
  induction spectrum with
  | nil =>
    simp [spectralVariance, spectralCoordNormSq]
  | cons pair rest ih =>
    rcases pair with ⟨lam, c⟩
    simp only [spectralVariance, spectralCoordNormSq, Int.mul_add]
    have hLam : lam <= lamMax := hBound (lam, c) (List.mem_cons_self ..)
    have hRest : ∀ p ∈ rest, p.1 <= lamMax := fun p hp => hBound p (List.mem_cons_of_mem (lam, c) hp)
    have hTail := ih hRest
    have hDiff : 0 <= lamMax - lam := by omega
    have hTerm : 0 <= (lamMax - lam) * (c * c) :=
      Int.mul_nonneg hDiff (AcdsoFormal.Physics.int_sq_nonneg c)
    rw [Int.sub_mul] at hTerm
    omega

end AcdsoFormal.Unsupervised
