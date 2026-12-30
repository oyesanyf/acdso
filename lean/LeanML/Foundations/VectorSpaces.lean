/-
  LeanML.Foundations.VectorSpaces
  Adapted from https://github.com/itsalissonsilva/lean-ml (Apache-2.0).
  Modified for ACDSO zero-Mathlib Lean 4 (v4.36.0): finite linear combinations
  and exact cleared-denominator centroids with global SSE minimization proof.
-/
import LeanML.Init

set_option autoImplicit false

namespace LeanML.Foundations.VectorSpaces

open AcdsoFormal.MLFoundations

/-- Dimension-`d` zero vector. -/
def vecZero : Nat → SampleVec
  | 0 => []
  | Nat.succ d => 0 :: vecZero d

theorem vecZero_length (d : Nat) : (vecZero d).length = d := by
  induction d with
  | zero => rfl
  | succ k ih => simp [vecZero, ih]

theorem vecAdd_zero_right (u : SampleVec) :
    vecAdd u (vecZero u.length) = u := by
  induction u with
  | nil => rfl
  | cons x xs ih => simp [vecZero, vecAdd, ih]

theorem vecAdd_zero_left (u : SampleVec) :
    vecAdd (vecZero u.length) u = u := by
  induction u with
  | nil => rfl
  | cons x xs ih => simp [vecZero, vecAdd, ih]

theorem vecScale_zero_scalar (u : SampleVec) :
    vecScale 0 u = vecZero u.length := by
  induction u with
  | nil => rfl
  | cons x xs ih => simp [vecScale, vecZero, ih]

theorem vecScale_zero_vec (w : Int) (d : Nat) :
    vecScale w (vecZero d) = vecZero d := by
  induction d with
  | zero => rfl
  | succ k ih => simp [vecZero, vecScale, ih]

theorem vecScale_add_scalar (a b : Int) (u : SampleVec) :
    vecScale (a + b) u = vecAdd (vecScale a u) (vecScale b u) := by
  induction u with
  | nil => rfl
  | cons x xs ih =>
    simp only [vecScale, vecAdd, Int.add_mul, ih]

theorem vecScale_add_vec (w : Int) (u v : SampleVec) :
    vecScale w (vecAdd u v) = vecAdd (vecScale w u) (vecScale w v) := by
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp only [vecAdd, vecScale, Int.mul_add, ih ys]

theorem vecAdd_assoc (u v w : SampleVec) :
    vecAdd (vecAdd u v) w = vecAdd u (vecAdd v w) := by
  induction u generalizing v w with
  | nil => rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      cases w with
      | nil => rfl
      | cons z zs =>
        simp only [vecAdd, Int.add_assoc, ih ys zs]

theorem vecAdd_comm (u v : SampleVec) :
    vecAdd u v = vecAdd v u := by
  induction u generalizing v with
  | nil => cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp only [vecAdd, Int.add_comm x y, ih ys]

private theorem vecAdd_four_shuffle (a b c d : SampleVec) :
    vecAdd (vecAdd a b) (vecAdd c d) = vecAdd (vecAdd a c) (vecAdd b d) := by
  rw [vecAdd_assoc a b (vecAdd c d)]
  rw [← vecAdd_assoc b c d, vecAdd_comm b c, vecAdd_assoc c b d]
  rw [← vecAdd_assoc a c (vecAdd b d)]

/-- Finite linear combination `sum_i w_i * v_i` in dimension `d`. -/
def linearCombination (d : Nat) : List Int → List SampleVec → SampleVec
  | [], _ => vecZero d
  | _, [] => vecZero d
  | w :: ws, v :: vs => vecAdd (vecScale w v) (linearCombination d ws vs)

theorem linearCombination_length (d : Nat) (ws : List Int) (vs : List SampleVec)
    (hLen : ∀ v ∈ vs, v.length = d) :
    (linearCombination d ws vs).length = d := by
  induction ws generalizing vs with
  | nil => exact vecZero_length d
  | cons w ws ih =>
    cases vs with
    | nil => exact vecZero_length d
    | cons v vs =>
      have hv : v.length = d := hLen v (List.mem_cons_self ..)
      have hRest : ∀ u ∈ vs, u.length = d := fun u hu => hLen u (List.mem_cons_of_mem v hu)
      have hTail : (linearCombination d ws vs).length = d := ih vs hRest
      simp only [linearCombination]
      have hEq : (vecScale w v).length = (linearCombination d ws vs).length := by
        rw [vecScale_length, hv, hTail]
      rw [vecAdd_length _ _ hEq, vecScale_length, hv]

/-- A linear combination with all-zero weights equals the zero vector. -/
theorem linearCombination_zero_weights (d : Nat) (vs : List SampleVec)
    (hLen : ∀ v ∈ vs, v.length = d) :
    linearCombination d (vs.map (fun _ => (0 : Int))) vs = vecZero d := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    have hv : v.length = d := hLen v (List.mem_cons_self ..)
    have hRest : ∀ u ∈ vs, u.length = d := fun u hu => hLen u (List.mem_cons_of_mem v hu)
    simp only [List.map_cons, linearCombination, ih hRest, vecScale_zero_scalar, hv]
    have hZ : vecAdd (vecZero d) (vecZero (vecZero d).length) = vecZero d :=
      vecAdd_zero_right (vecZero d)
    simpa [vecZero_length] using hZ

/-- A linear combination of zero vectors equals the zero vector. -/
theorem linearCombination_zero_vectors (d : Nat) (ws : List Int) :
    linearCombination d ws (ws.map (fun _ => vecZero d)) = vecZero d := by
  induction ws with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.map_cons, linearCombination, ih, vecScale_zero_vec]
    have hZ : vecAdd (vecZero d) (vecZero (vecZero d).length) = vecZero d :=
      vecAdd_zero_right (vecZero d)
    simpa [vecZero_length] using hZ

/-- Additivity of `linearCombination` in the weight vector. -/
theorem linearCombination_add_weights (d : Nat) (ws ws' : List Int) (vs : List SampleVec)
    (hw : ws.length = ws'.length) :
    linearCombination d (vecAdd ws ws') vs =
      vecAdd (linearCombination d ws vs) (linearCombination d ws' vs) := by
  induction ws generalizing ws' vs with
  | nil =>
    cases ws' with
    | nil =>
      simp only [vecAdd, linearCombination]
      have hZ : vecAdd (vecZero d) (vecZero (vecZero d).length) = vecZero d :=
        vecAdd_zero_right (vecZero d)
      simpa [vecZero_length] using hZ.symm
    | cons _ _ => simp at hw
  | cons w ws ih =>
    cases ws' with
    | nil => simp at hw
    | cons w' ws' =>
      simp only [List.length_cons, Nat.succ.injEq] at hw
      cases vs with
      | nil =>
        simp only [vecAdd, linearCombination]
        have hZ : vecAdd (vecZero d) (vecZero (vecZero d).length) = vecZero d :=
          vecAdd_zero_right (vecZero d)
        simpa [vecZero_length] using hZ.symm
      | cons v vs =>
        simp only [vecAdd, linearCombination, ih ws' vs hw, vecScale_add_scalar]
        exact vecAdd_four_shuffle _ _ _ _

/-- Additivity of `linearCombination` in the sample vectors (zipped pairwise). -/
theorem linearCombination_add_vectors (d : Nat) (ws : List Int) (vs vs' : List SampleVec)
    (hv : vs.length = vs'.length) :
    linearCombination d ws (vs.zipWith vecAdd vs') =
      vecAdd (linearCombination d ws vs) (linearCombination d ws vs') := by
  induction ws generalizing vs vs' with
  | nil =>
    simp only [linearCombination]
    have hZ : vecAdd (vecZero d) (vecZero (vecZero d).length) = vecZero d :=
      vecAdd_zero_right (vecZero d)
    simpa [vecZero_length] using hZ.symm
  | cons w ws ih =>
    cases vs with
    | nil =>
      cases vs' with
      | nil =>
        simp only [List.zipWith, linearCombination]
        have hZ : vecAdd (vecZero d) (vecZero (vecZero d).length) = vecZero d :=
          vecAdd_zero_right (vecZero d)
        simpa [vecZero_length] using hZ.symm
      | cons _ _ => simp at hv
    | cons v vs =>
      cases vs' with
      | nil => simp at hv
      | cons v' vs' =>
        simp only [List.length_cons, Nat.succ.injEq] at hv
        simp only [List.zipWith, linearCombination, ih vs vs' hv, vecScale_add_vec]
        exact vecAdd_four_shuffle _ _ _ _

/-- Exact cleared-denominator centroid (`n * mean = sum_i v_i`) in dimension `d`. -/
def scaledCentroid (d : Nat) (vs : List SampleVec) : SampleVec :=
  linearCombination d (vs.map (fun _ => (1 : Int))) vs

/-- Exact scalar centroid bias-variance SSE decomposition. -/
theorem centroid_sse_decomposition (c : Int) (xs : List Int) :
    (xs.length : Int) * sseAt c xs =
      ((xs.length : Int) * c - sumList xs) * ((xs.length : Int) * c - sumList xs) +
        ((xs.length : Int) * sumSqList xs - sumList xs * sumList xs) :=
  AcdsoFormal.MLFoundations.centroid_sse_decomposition c xs

/-- The empirical centroid globally minimizes squared Euclidean error over all centers `c`. -/
theorem centroid_minimizes_sse (c : Int) (xs : List Int) :
    (xs.length : Int) * sumSqList xs - sumList xs * sumList xs <=
      (xs.length : Int) * sseAt c xs :=
  AcdsoFormal.MLFoundations.centroid_minimizes_sse c xs

end LeanML.Foundations.VectorSpaces
