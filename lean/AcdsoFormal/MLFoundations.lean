import AcdsoFormal.Physics
import AcdsoFormal.Optimization

namespace AcdsoFormal.MLFoundations

/-- Exact integer L1 (Manhattan) distance between finite vectors. -/
def l1Dist : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => (Int.natAbs (x - y) : Int) + l1Dist xs ys

/-- Exact squared Euclidean distance between finite vectors. -/
def sqDist : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => (x - y) * (x - y) + sqDist xs ys

/-- Component-wise vector addition. -/
def vecAdd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x + y) :: vecAdd xs ys

/-- Component-wise vector subtraction. -/
def vecSub : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x - y) :: vecSub xs ys

/-- Scalar multiplication of a finite integer vector. -/
def vecScale (c : Int) : List Int → List Int
  | [] => []
  | x :: xs => (c * x) :: vecScale c xs

/-- Finite Euclidean inner product `⟨u, v⟩ = sum_i u_i * v_i`. -/
def dotProd : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + dotProd xs ys

/-- Squared L2 norm `‖u‖^2 = ⟨u, u⟩`. -/
def sqNorm (u : List Int) : Int := dotProd u u

/-- Sum of scalar samples `sum_i x_i`. -/
def sumList : List Int → Int
  | [] => 0
  | x :: xs => x + sumList xs

/-- Sum of squared scalar samples `sum_i x_i^2`. -/
def sumSqList : List Int → Int
  | [] => 0
  | x :: xs => x * x + sumSqList xs

/-- Sum of squared errors around a candidate center `c`: `sum_i (x_i - c)^2`. -/
def sseAt (c : Int) : List Int → Int
  | [] => 0
  | x :: xs => (x - c) * (x - c) + sseAt c xs

-- ---------------------------------------------------------------------------
-- Metric Space Axioms (L1 & Squared Euclidean)
-- ---------------------------------------------------------------------------

/-- L1 distance is always non-negative. -/
theorem l1Dist_nonneg (u v : List Int) : 0 <= l1Dist u v := by
  induction u generalizing v with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    cases v with
    | nil => exact Int.le_refl 0
    | cons y ys =>
      simp only [l1Dist]
      exact Int.add_nonneg (Int.natCast_nonneg _) (ih ys)

/-- L1 distance from any vector to itself is zero. -/
theorem l1Dist_self (u : List Int) : l1Dist u u = 0 := by
  induction u with
  | nil => rfl
  | cons x xs ih =>
    simp [l1Dist, ih]

/-- L1 distance is strictly symmetric. -/
theorem l1Dist_symm (u v : List Int) : l1Dist u v = l1Dist v u := by
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp only [l1Dist, ih ys]
      have hAbs : Int.natAbs (x - y) = Int.natAbs (y - x) := by omega
      rw [hAbs]

/-- L1 distance obeys the exact triangle inequality on equal-length vectors. -/
theorem l1Dist_triangle (u v w : List Int)
    (h1 : u.length = v.length) (h2 : v.length = w.length) :
    l1Dist u w <= l1Dist u v + l1Dist v w := by
  induction u generalizing v w with
  | nil =>
    cases v with
    | nil =>
      cases w with
      | nil => exact Int.le_refl 0
      | cons _ _ => simp at h2
    | cons _ _ => simp at h1
  | cons x xs ih =>
    cases v with
    | nil => simp at h1
    | cons y ys =>
      cases w with
      | nil => simp at h2
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at h1 h2
        have hTail := ih ys zs h1 h2
        have hScalar :
            (Int.natAbs (x - z) : Int) <= (Int.natAbs (x - y) : Int) + (Int.natAbs (y - z) : Int) := by
          omega
        simp only [l1Dist]
        omega

/-- Squared Euclidean distance is always non-negative. -/
theorem sqDist_nonneg (u v : List Int) : 0 <= sqDist u v := by
  induction u generalizing v with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    cases v with
    | nil => exact Int.le_refl 0
    | cons y ys =>
      simp only [sqDist]
      exact Int.add_nonneg (AcdsoFormal.Physics.int_sq_nonneg (x - y)) (ih ys)

/-- Squared Euclidean distance from any vector to itself is zero. -/
theorem sqDist_self (u : List Int) : sqDist u u = 0 := by
  induction u with
  | nil => rfl
  | cons x xs ih =>
    simp [sqDist, ih]

/-- Squared Euclidean distance is strictly symmetric. -/
theorem sqDist_symm (u v : List Int) : sqDist u v = sqDist v u := by
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp only [sqDist, ih ys]
      have hSq : (x - y) * (x - y) = (y - x) * (y - x) := by
        have hNeg : y - x = -(x - y) := by omega
        rw [hNeg, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      rw [hSq]

/-- Squared Euclidean distance equals `sqNorm (vecSub u v)`. -/
theorem sqDist_eq_sqNorm_sub (u v : List Int) : sqDist u v = sqNorm (vecSub u v) := by
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp [sqDist, sqNorm, vecSub, dotProd] at ih ⊢
      exact ih ys

-- ---------------------------------------------------------------------------
-- Inner-Product / Vector Space / Normed Space Axioms
-- ---------------------------------------------------------------------------

/-- Inner product is symmetric: `⟨u, v⟩ = ⟨v, u⟩`. -/
theorem dotProd_comm (u v : List Int) : dotProd u v = dotProd v u := by
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp only [dotProd, Int.mul_comm x y, ih ys]

/-- Squared L2 norm is always non-negative. -/
theorem sqNorm_nonneg (u : List Int) : 0 <= sqNorm u := by
  unfold sqNorm
  induction u with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    simp only [dotProd]
    exact Int.add_nonneg (AcdsoFormal.Physics.int_sq_nonneg x) ih

/-- Left additivity of the inner product on equal-length vectors. -/
theorem dotProd_add_left (u v w : List Int) (huv : u.length = v.length) :
    dotProd (vecAdd u v) w = dotProd u w + dotProd v w := by
  induction u generalizing v w with
  | nil =>
    cases v with
    | nil => simp [vecAdd, dotProd]
    | cons _ _ => simp at huv
  | cons x xs ih =>
    cases v with
    | nil => simp at huv
    | cons y ys =>
      cases w with
      | nil => simp [vecAdd, dotProd]
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at huv
        simp only [vecAdd, dotProd, ih ys zs huv, Int.add_mul]
        omega

/-- Left subtraction linearity of the inner product on equal-length vectors. -/
theorem dotProd_sub_left (u v w : List Int) (huv : u.length = v.length) :
    dotProd (vecSub u v) w = dotProd u w - dotProd v w := by
  induction u generalizing v w with
  | nil =>
    cases v with
    | nil => simp [vecSub, dotProd]
    | cons _ _ => simp at huv
  | cons x xs ih =>
    cases v with
    | nil => simp at huv
    | cons y ys =>
      cases w with
      | nil => simp [vecSub, dotProd]
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at huv
        simp only [vecSub, dotProd, ih ys zs huv, Int.sub_mul]
        omega

/-- Scalar homogeneity of the inner product: `⟨c u, v⟩ = c ⟨u, v⟩`. -/
theorem dotProd_scale_left (c : Int) (u v : List Int) :
    dotProd (vecScale c u) v = c * dotProd u v := by
  induction u generalizing v with
  | nil =>
    cases v <;> simp [vecScale, dotProd]
  | cons x xs ih =>
    cases v with
    | nil => simp [vecScale, dotProd]
    | cons y ys =>
      simp only [vecScale, dotProd, ih ys, Int.mul_add, Int.mul_assoc]

/-- Length preservation for `vecAdd`, `vecSub`, `vecScale`. -/
theorem vecAdd_length (u v : List Int) (h : u.length = v.length) :
    (vecAdd u v).length = u.length := by
  induction u generalizing v with
  | nil => rfl
  | cons x xs ih =>
    cases v with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [vecAdd, ih ys h]

theorem vecSub_length (u v : List Int) (h : u.length = v.length) :
    (vecSub u v).length = u.length := by
  induction u generalizing v with
  | nil => rfl
  | cons x xs ih =>
    cases v with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp [vecSub, ih ys h]

theorem vecScale_length (c : Int) (u : List Int) :
    (vecScale c u).length = u.length := by
  induction u with
  | nil => rfl
  | cons x xs ih => simp [vecScale, ih]

/-- Norm-squared expansion: `‖u + v‖^2 = ‖u‖^2 + 2⟨u, v⟩ + ‖v‖^2`. -/
theorem sqNorm_add_expand (u v : List Int) (h : u.length = v.length) :
    sqNorm (vecAdd u v) = sqNorm u + 2 * dotProd u v + sqNorm v := by
  unfold sqNorm
  rw [dotProd_add_left u v (vecAdd u v) h]
  rw [dotProd_comm u (vecAdd u v), dotProd_add_left u v u h]
  rw [dotProd_comm v (vecAdd u v), dotProd_add_left u v v h]
  rw [dotProd_comm v u]
  omega

/-- Norm-squared difference expansion: `‖u - v‖^2 = ‖u‖^2 - 2⟨u, v⟩ + ‖v‖^2`. -/
theorem sqNorm_sub_expand (u v : List Int) (h : u.length = v.length) :
    sqNorm (vecSub u v) = sqNorm u - 2 * dotProd u v + sqNorm v := by
  unfold sqNorm
  rw [dotProd_sub_left u v (vecSub u v) h]
  rw [dotProd_comm u (vecSub u v), dotProd_sub_left u v u h]
  rw [dotProd_comm v (vecSub u v), dotProd_sub_left u v v h]
  rw [dotProd_comm v u]
  omega

/-- Exact parallelogram law in any finite dimension:
`‖u + v‖^2 + ‖u - v‖^2 = 2 (‖u‖^2 + ‖v‖^2)`. -/
theorem parallelogram_law (u v : List Int) (h : u.length = v.length) :
    sqNorm (vecAdd u v) + sqNorm (vecSub u v) = 2 * (sqNorm u + sqNorm v) := by
  rw [sqNorm_add_expand u v h, sqNorm_sub_expand u v h]
  omega

/-- Scaling a vector scales its squared norm by `c^2`: `‖c u‖^2 = c^2 ‖u‖^2`. -/
theorem sqNorm_scale (c : Int) (u : List Int) :
    sqNorm (vecScale c u) = (c * c) * sqNorm u := by
  unfold sqNorm
  rw [dotProd_scale_left c u (vecScale c u)]
  rw [dotProd_comm u (vecScale c u), dotProd_scale_left c u u]
  rw [Int.mul_assoc]

private theorem zip_sumXX_eq_sqNorm (u v : List Int) (h : u.length = v.length) :
    AcdsoFormal.Optimization.sumXX (u.zip v) = sqNorm u := by
  unfold sqNorm
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases v with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp only [List.zip_cons_cons, AcdsoFormal.Optimization.sumXX, dotProd, ih ys h]

private theorem zip_sumXY_eq_dotProd (u v : List Int) (h : u.length = v.length) :
    AcdsoFormal.Optimization.sumXY (u.zip v) = dotProd u v := by
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases v with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp only [List.zip_cons_cons, AcdsoFormal.Optimization.sumXY, dotProd, ih ys h]

private theorem zip_sumYY_eq_sqNorm (u v : List Int) (h : u.length = v.length) :
    AcdsoFormal.Optimization.sumYY (u.zip v) = sqNorm v := by
  unfold sqNorm
  induction u generalizing v with
  | nil =>
    cases v with
    | nil => rfl
    | cons _ _ => simp at h
  | cons x xs ih =>
    cases v with
    | nil => simp at h
    | cons y ys =>
      simp only [List.length_cons, Nat.succ.injEq] at h
      simp only [List.zip_cons_cons, AcdsoFormal.Optimization.sumYY, dotProd, ih ys h]

private theorem sqNorm_zero_implies_dotProd_zero (u v : List Int) (h0 : sqNorm u = 0) :
    dotProd u v = 0 := by
  unfold sqNorm at h0
  induction u generalizing v with
  | nil =>
    cases v <;> rfl
  | cons x xs ih =>
    cases v with
    | nil => rfl
    | cons y ys =>
      simp only [dotProd] at h0 ⊢
      have hx2 : 0 <= x * x := AcdsoFormal.Physics.int_sq_nonneg x
      have hxs : 0 <= dotProd xs xs := sqNorm_nonneg xs
      have hxZero2 : x * x = 0 := by omega
      have hxsZero : dotProd xs xs = 0 := by omega
      have hxZero : x = 0 := by
        by_cases hx : x = 0
        · exact hx
        · have hpos : 0 < x * x := by
            by_cases hgt : 0 < x
            · exact Int.mul_pos hgt hgt
            · have hneg : 0 < -x := by omega
              have hsq : (-x) * (-x) = x * x := by
                rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
              rw [← hsq]
              exact Int.mul_pos hneg hneg
          omega
      rw [hxZero, ih ys hxsZero]
      simp

/-- Exact Cauchy-Schwarz inequality in arbitrary finite dimension (zero Mathlib):
`⟨u, v⟩^2 <= ‖u‖^2 * ‖v‖^2`. -/
theorem cauchy_schwarz_vec (u v : List Int) (h : u.length = v.length) :
    dotProd u v * dotProd u v <= sqNorm u * sqNorm v := by
  have hu : 0 <= sqNorm u := sqNorm_nonneg u
  by_cases hZero : sqNorm u = 0
  · have hDot : dotProd u v = 0 := sqNorm_zero_implies_dotProd_zero u v hZero
    rw [hDot, hZero]
    simp
  · have hPos : 0 < sqNorm u := by omega
    let xs := u.zip v
    have hSxx : AcdsoFormal.Optimization.sumXX xs = sqNorm u := zip_sumXX_eq_sqNorm u v h
    have hSxy : AcdsoFormal.Optimization.sumXY xs = dotProd u v := zip_sumXY_eq_dotProd u v h
    have hSyy : AcdsoFormal.Optimization.sumYY xs = sqNorm v := zip_sumYY_eq_sqNorm u v h
    have hNonneg : 0 <= AcdsoFormal.Optimization.scaledSquaredLoss (dotProd u v) (sqNorm u) xs :=
      AcdsoFormal.Optimization.scaled_squared_loss_nonneg (dotProd u v) (sqNorm u) xs
    rw [AcdsoFormal.Optimization.scaled_squared_loss_expand, hSxx, hSxy, hSyy] at hNonneg
    -- Simplify `d^2 * u2 - 2*(d*u2)*d + u2^2 * v2 = u2 * (u2 * v2 - d^2)`
    have hFactor :
        (dotProd u v * dotProd u v) * sqNorm u -
          2 * (dotProd u v * sqNorm u) * dotProd u v +
          (sqNorm u * sqNorm u) * sqNorm v =
          sqNorm u * (sqNorm u * sqNorm v - dotProd u v * dotProd u v) := by
      have t1 : (dotProd u v * dotProd u v) * sqNorm u = sqNorm u * (dotProd u v * dotProd u v) :=
        Int.mul_comm _ _
      have t2 : 2 * (dotProd u v * sqNorm u) * dotProd u v =
          2 * (sqNorm u * (dotProd u v * dotProd u v)) := by
        calc
          2 * (dotProd u v * sqNorm u) * dotProd u v
              = 2 * ((dotProd u v * sqNorm u) * dotProd u v) := by rw [Int.mul_assoc]
          _ = 2 * ((sqNorm u * dotProd u v) * dotProd u v) := by rw [Int.mul_comm (dotProd u v) (sqNorm u)]
          _ = 2 * (sqNorm u * (dotProd u v * dotProd u v)) := by rw [Int.mul_assoc]
      have t3 : (sqNorm u * sqNorm u) * sqNorm v = sqNorm u * (sqNorm u * sqNorm v) :=
        Int.mul_assoc _ _ _
      have hSub : sqNorm u * (sqNorm u * sqNorm v - dotProd u v * dotProd u v) =
          sqNorm u * (sqNorm u * sqNorm v) - sqNorm u * (dotProd u v * dotProd u v) :=
        Int.mul_sub _ _ _
      rw [t1, t2, t3, hSub]
      omega
    rw [hFactor] at hNonneg
    by_cases hDiff : 0 <= sqNorm u * sqNorm v - dotProd u v * dotProd u v
    · omega
    · have hNegDiff : 0 < -(sqNorm u * sqNorm v - dotProd u v * dotProd u v) := by omega
      have hNegProd : 0 < sqNorm u * (-(sqNorm u * sqNorm v - dotProd u v * dotProd u v)) :=
        Int.mul_pos hPos hNegDiff
      rw [Int.mul_neg] at hNegProd
      omega

-- ---------------------------------------------------------------------------
-- Finite Sample Centroids & Exact Bias-Variance Decomposition
-- ---------------------------------------------------------------------------

/-- Exact expansion of `sseAt c xs = sum_i (x_i - c)^2`. -/
theorem sseAt_expand (c : Int) (xs : List Int) :
    sseAt c xs = sumSqList xs - 2 * c * sumList xs + (xs.length : Int) * (c * c) := by
  induction xs with
  | nil => simp [sseAt, sumSqList, sumList]
  | cons x rest ih =>
    simp only [sseAt, sumSqList, sumList, List.length_cons, Int.natCast_add]
    rw [ih]
    have hSq : (x - c) * (x - c) = x * x - 2 * c * x + c * c := by
      have h1 : (x - c) * (x - c) = x * x - x * c - (c * x - c * c) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
      have h2 : x * c = c * x := Int.mul_comm x c
      have h3 : 2 * c * x = 2 * (c * x) := Int.mul_assoc 2 c x
      rw [h2] at h1
      rw [h3]
      omega
    have hMul1 : 2 * c * (x + sumList rest) = 2 * c * x + 2 * c * sumList rest :=
      Int.mul_add (2 * c) x (sumList rest)
    have hMul2 : ((rest.length : Int) + ((1 : Nat) : Int)) * (c * c) =
        (rest.length : Int) * (c * c) + c * c := by
      rw [Int.add_mul]
      simp
    rw [hSq, hMul1, hMul2]
    omega

/-- Exact bias-variance / centroid decomposition:
`n * SSE(c) = (n * c - sum x_i)^2 + (n * sum x_i^2 - (sum x_i)^2)`. -/
theorem centroid_sse_decomposition (c : Int) (xs : List Int) :
    (xs.length : Int) * sseAt c xs =
      ((xs.length : Int) * c - sumList xs) * ((xs.length : Int) * c - sumList xs) +
        ((xs.length : Int) * sumSqList xs - sumList xs * sumList xs) := by
  rw [sseAt_expand c xs]
  generalize (xs.length : Int) = n
  generalize sumList xs = s
  generalize sumSqList xs = q
  have hL : n * (q - 2 * c * s + n * (c * c)) =
      n * q - n * (2 * c * s) + n * (n * (c * c)) := by
    rw [Int.mul_add, Int.mul_sub]
  have hSq : (n * c - s) * (n * c - s) = (n * c) * (n * c) - 2 * ((n * c) * s) + s * s := by
    have h1 : (n * c - s) * (n * c - s) = (n * c) * (n * c) - (n * c) * s - (s * (n * c) - s * s) := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have h2 : s * (n * c) = (n * c) * s := Int.mul_comm s (n * c)
    rw [h2] at h1
    omega
  have hTerm1 : (n * c) * (n * c) = n * (n * (c * c)) := by
    calc
      (n * c) * (n * c) = n * (c * (n * c)) := by rw [Int.mul_assoc]
      _ = n * (n * (c * c)) := by rw [Int.mul_left_comm c n c]
  have hTerm2 : 2 * ((n * c) * s) = n * (2 * c * s) := by
    calc
      2 * ((n * c) * s) = 2 * (n * (c * s)) := by rw [Int.mul_assoc]
      _ = n * (2 * (c * s)) := by rw [Int.mul_left_comm]
      _ = n * (2 * c * s) := by rw [← Int.mul_assoc 2 c s]
  rw [hL, hSq, hTerm1, hTerm2]
  omega

/-- The empirical centroid `mu = (sum x_i) / n` globally minimizes squared Euclidean error
over all candidate centers `c`. -/
theorem centroid_minimizes_sse (c : Int) (xs : List Int) :
    (xs.length : Int) * sumSqList xs - sumList xs * sumList xs <=
      (xs.length : Int) * sseAt c xs := by
  rw [centroid_sse_decomposition c xs]
  have hsq : 0 <= ((xs.length : Int) * c - sumList xs) * ((xs.length : Int) * c - sumList xs) :=
    AcdsoFormal.Physics.int_sq_nonneg _
  omega

end AcdsoFormal.MLFoundations
