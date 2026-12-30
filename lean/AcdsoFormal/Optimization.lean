import AcdsoFormal.Physics

namespace AcdsoFormal.Optimization

/-- Sum of squared features `S_xx = sum_i x_i^2` over finite samples `(x_i, y_i)`. -/
def sumXX : List (Int × Int) → Int
  | [] => 0
  | (x, _) :: xs => x * x + sumXX xs

/-- Sum of cross-products `S_xy = sum_i x_i * y_i` over finite samples `(x_i, y_i)`. -/
def sumXY : List (Int × Int) → Int
  | [] => 0
  | (x, y) :: xs => x * y + sumXY xs

/-- Sum of squared targets `S_yy = sum_i y_i^2` over finite samples `(x_i, y_i)`. -/
def sumYY : List (Int × Int) → Int
  | [] => 0
  | (_, y) :: xs => y * y + sumYY xs

/-- Exact empirical squared error `SSE(w) = sum_i (w * x_i - y_i)^2` for origin linear model `y = w * x`. -/
def squaredLoss (w : Int) : List (Int × Int) → Int
  | [] => 0
  | (x, y) :: xs => (w * x - y) * (w * x - y) + squaredLoss w xs

/-- Cleared-denominator squared error `q^2 * SSE(p / q) = sum_i (p * x_i - q * y_i)^2`
for any rational slope `w = p / q`. -/
def scaledSquaredLoss (p q : Int) : List (Int × Int) → Int
  | [] => 0
  | (x, y) :: xs => (p * x - q * y) * (p * x - q * y) + scaledSquaredLoss p q xs

/-- Empirical L2-regularized Ridge loss `SSE(w) + lam * w^2`. -/
def ridgeLoss (lam w : Int) (xs : List (Int × Int)) : Int :=
  squaredLoss w xs + lam * (w * w)

/-- Cleared-denominator L2-regularized Ridge loss `q^2 * SSE(p / q) + lam * p^2`
for rational slope `w = p / q`. -/
def scaledRidgeLoss (lam p q : Int) (xs : List (Int × Int)) : Int :=
  scaledSquaredLoss p q xs + lam * (p * p)

private theorem int_sq_diff (u v : Int) :
    (u - v) * (u - v) = u * u - 2 * (u * v) + v * v := by
  have h1 : (u - v) * (u - v) = u * u - u * v - (v * u - v * v) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have h2 : v * u = u * v := Int.mul_comm v u
  rw [h2] at h1
  omega

private theorem int_scaled_term_expand (p q x y : Int) :
    (p * x - q * y) * (p * x - q * y) =
      (p * p) * (x * x) - 2 * (p * q) * (x * y) + (q * q) * (y * y) := by
  have h := int_sq_diff (p * x) (q * y)
  have hpx : (p * x) * (p * x) = (p * p) * (x * x) := by
    calc
      (p * x) * (p * x) = p * (x * (p * x)) := by rw [Int.mul_assoc]
      _ = p * (p * (x * x)) := by rw [Int.mul_left_comm x p x]
      _ = (p * p) * (x * x) := by rw [Int.mul_assoc]
  have hqy : (q * y) * (q * y) = (q * q) * (y * y) := by
    calc
      (q * y) * (q * y) = q * (y * (q * y)) := by rw [Int.mul_assoc]
      _ = q * (q * (y * y)) := by rw [Int.mul_left_comm y q y]
      _ = (q * q) * (y * y) := by rw [Int.mul_assoc]
  have hxy : (p * x) * (q * y) = (p * q) * (x * y) := by
    calc
      (p * x) * (q * y) = p * (x * (q * y)) := by rw [Int.mul_assoc]
      _ = p * (q * (x * y)) := by rw [Int.mul_left_comm x q y]
      _ = (p * q) * (x * y) := by rw [Int.mul_assoc]
  have h2xy : 2 * ((p * x) * (q * y)) = 2 * (p * q) * (x * y) := by
    rw [hxy, ← Int.mul_assoc]
  rw [h, hpx, hqy, h2xy]

private theorem complete_square_poly (a b c p q : Int) :
    a * ((p * p) * a - 2 * (p * q) * b + (q * q) * c) =
      (a * p - q * b) * (a * p - q * b) + (q * q) * (a * c - b * b) := by
  have hsq := int_sq_diff (a * p) (q * b)
  have hap : (a * p) * (a * p) = a * ((p * p) * a) := by
    calc
      (a * p) * (a * p) = a * (p * (a * p)) := by rw [Int.mul_assoc]
      _ = a * (p * (p * a)) := by rw [Int.mul_comm a p]
      _ = a * ((p * p) * a) := by rw [Int.mul_assoc]
  have hqb : (q * b) * (q * b) = (q * q) * (b * b) := by
    calc
      (q * b) * (q * b) = q * (b * (q * b)) := by rw [Int.mul_assoc]
      _ = q * (q * (b * b)) := by rw [Int.mul_left_comm b q b]
      _ = (q * q) * (b * b) := by rw [Int.mul_assoc]
  have hmid : 2 * ((a * p) * (q * b)) = a * (2 * (p * q) * b) := by
    calc
      2 * ((a * p) * (q * b)) = 2 * (a * (p * (q * b))) := by rw [Int.mul_assoc]
      _ = a * (2 * (p * (q * b))) := by rw [Int.mul_left_comm]
      _ = a * (2 * ((p * q) * b)) := by rw [← Int.mul_assoc p q b]
      _ = a * (2 * (p * q) * b) := by rw [← Int.mul_assoc 2 (p * q) b]
  have hqqc : a * ((q * q) * c) = (q * q) * (a * c) := by
    rw [Int.mul_left_comm]
  have hlhs :
      a * ((p * p) * a - 2 * (p * q) * b + (q * q) * c) =
        a * ((p * p) * a) - a * (2 * (p * q) * b) + a * ((q * q) * c) := by
    rw [Int.mul_add, Int.mul_sub]
  have hrhs_tail : (q * q) * (a * c - b * b) = (q * q) * (a * c) - (q * q) * (b * b) := by
    rw [Int.mul_sub]
  rw [hlhs, hsq, hap, hqb, hmid, hqqc, hrhs_tail]
  omega

/-- `sumXX xs` is always non-negative. -/
theorem sumXX_nonneg (xs : List (Int × Int)) : 0 <= sumXX xs := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp only [sumXX]
    exact Int.add_nonneg (AcdsoFormal.Physics.int_sq_nonneg x) ih

/-- Empirical squared loss is always non-negative for every slope `w` and finite dataset. -/
theorem squared_loss_nonneg (w : Int) (xs : List (Int × Int)) : 0 <= squaredLoss w xs := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp only [squaredLoss]
    exact Int.add_nonneg (AcdsoFormal.Physics.int_sq_nonneg (w * x - y)) ih

/-- Cleared-denominator squared loss is always non-negative for every rational slope `p / q`. -/
theorem scaled_squared_loss_nonneg (p q : Int) (xs : List (Int × Int)) :
    0 <= scaledSquaredLoss p q xs := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp only [scaledSquaredLoss]
    exact Int.add_nonneg (AcdsoFormal.Physics.int_sq_nonneg (p * x - q * y)) ih

/-- Exact quadratic expansion of `scaledSquaredLoss p q xs` in terms of sufficient statistics `(S_xx, S_xy, S_yy)`. -/
theorem scaled_squared_loss_expand (p q : Int) (xs : List (Int × Int)) :
    scaledSquaredLoss p q xs =
      (p * p) * sumXX xs - 2 * (p * q) * sumXY xs + (q * q) * sumYY xs := by
  induction xs with
  | nil =>
    simp [scaledSquaredLoss, sumXX, sumXY, sumYY]
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp only [scaledSquaredLoss, sumXX, sumXY, sumYY]
    rw [ih, int_scaled_term_expand p q x y]
    have h1 : (p * p) * (x * x + sumXX rest) = (p * p) * (x * x) + (p * p) * sumXX rest :=
      Int.mul_add (p * p) (x * x) (sumXX rest)
    have h2 : 2 * (p * q) * (x * y + sumXY rest) =
        2 * (p * q) * (x * y) + 2 * (p * q) * sumXY rest :=
      Int.mul_add (2 * (p * q)) (x * y) (sumXY rest)
    have h3 : (q * q) * (y * y + sumYY rest) = (q * q) * (y * y) + (q * q) * sumYY rest :=
      Int.mul_add (q * q) (y * y) (sumYY rest)
    rw [h1, h2, h3]
    omega

/-- Relation between `squaredLoss w xs` and `scaledSquaredLoss w 1 xs`. -/
theorem squared_loss_eq_scaled_one (w : Int) (xs : List (Int × Int)) :
    squaredLoss w xs = scaledSquaredLoss w 1 xs := by
  induction xs with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp [squaredLoss, scaledSquaredLoss, ih]

/-- Exact cleared-denominator origin OLS optimality for all rational weights `w = p / q`:
`S_xx * (q^2 * SSE(p / q)) >= q^2 * (S_xx * S_yy - S_xy^2)`, with equality at the OLS
closed form `p = S_xy, q = S_xx`. -/
theorem origin_ols_optimality (p q : Int) (xs : List (Int × Int)) :
    (q * q) * (sumXX xs * sumYY xs - sumXY xs * sumXY xs) <=
      sumXX xs * scaledSquaredLoss p q xs := by
  rw [scaled_squared_loss_expand p q xs]
  rw [complete_square_poly (sumXX xs) (sumXY xs) (sumYY xs) p q]
  have hsq : 0 <= (sumXX xs * p - q * sumXY xs) * (sumXX xs * p - q * sumXY xs) :=
    AcdsoFormal.Physics.int_sq_nonneg (sumXX xs * p - q * sumXY xs)
  omega

/-- Exact integer-weight origin OLS optimality: `S_xx * S_yy - S_xy^2 <= S_xx * SSE(w)`. -/
theorem origin_ols_int_optimality (w : Int) (xs : List (Int × Int)) :
    sumXX xs * sumYY xs - sumXY xs * sumXY xs <= sumXX xs * squaredLoss w xs := by
  have h := origin_ols_optimality w 1 xs
  rw [← squared_loss_eq_scaled_one w xs] at h
  simpa using h

/-- Positive-definiteness of the L2-regularized Ridge normal denominator `S_xx + lam > 0`
whenever `lam > 0` (even when features are degenerate with `S_xx = 0`). -/
theorem ridge_denom_pos (lam : Int) (xs : List (Int × Int)) (hLam : 0 < lam) :
    0 < sumXX xs + lam := by
  have hxx : 0 <= sumXX xs := sumXX_nonneg xs
  omega

/-- Exact cleared-denominator L2-regularized Ridge optimality for all rational weights `w = p / q`:
`(S_xx + lam) * (q^2 * SSE(p / q) + lam * p^2) >= q^2 * ((S_xx + lam) * S_yy - S_xy^2)`,
with exact equality at the Ridge closed form `p = S_xy, q = S_xx + lam`. -/
theorem ridge_optimality (lam p q : Int) (xs : List (Int × Int)) :
    (q * q) * ((sumXX xs + lam) * sumYY xs - sumXY xs * sumXY xs) <=
      (sumXX xs + lam) * scaledRidgeLoss lam p q xs := by
  unfold scaledRidgeLoss
  rw [scaled_squared_loss_expand p q xs]
  have hReorg :
      (p * p) * sumXX xs - 2 * (p * q) * sumXY xs + (q * q) * sumYY xs + lam * (p * p) =
        (p * p) * (sumXX xs + lam) - 2 * (p * q) * sumXY xs + (q * q) * sumYY xs := by
    have hDist : (p * p) * (sumXX xs + lam) = (p * p) * sumXX xs + (p * p) * lam :=
      Int.mul_add (p * p) (sumXX xs) lam
    have hComm : lam * (p * p) = (p * p) * lam := Int.mul_comm lam (p * p)
    rw [hDist, hComm]
    omega
  rw [hReorg]
  rw [complete_square_poly (sumXX xs + lam) (sumXY xs) (sumYY xs) p q]
  have hsq :
      0 <= ((sumXX xs + lam) * p - q * sumXY xs) * ((sumXX xs + lam) * p - q * sumXY xs) :=
    AcdsoFormal.Physics.int_sq_nonneg ((sumXX xs + lam) * p - q * sumXY xs)
  omega

/-- Scalar squared-loss midpoint convexity: `(a + b)^2 <= 2 * (a^2 + b^2)` (equivalently
`((a + b) / 2)^2 <= (a^2 + b^2) / 2`). -/
theorem mse_midpoint_convex (a b : Int) :
    (a + b) * (a + b) <= 2 * (a * a + b * b) := by
  have hDiff : 0 <= (a - b) * (a - b) := AcdsoFormal.Physics.int_sq_nonneg (a - b)
  have hExpSub := int_sq_diff a b
  have hExpAdd : (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
    have h1 : (a + b) * (a + b) = a * a + a * b + (b * a + b * b) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have h2 : b * a = a * b := Int.mul_comm b a
    rw [h2] at h1
    omega
  omega

/-- Empirical squared-loss midpoint convexity over any finite sample list:
`4 * SSE((w1 + w2) / 2) = scaledSquaredLoss (w1 + w2) 2 xs <= 2 * (SSE(w1) + SSE(w2))`. -/
theorem squared_loss_midpoint_convex (w1 w2 : Int) (xs : List (Int × Int)) :
    scaledSquaredLoss (w1 + w2) 2 xs <= 2 * (squaredLoss w1 xs + squaredLoss w2 xs) := by
  induction xs with
  | nil =>
    simp [scaledSquaredLoss, squaredLoss]
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp only [scaledSquaredLoss, squaredLoss]
    have hSum : (w1 + w2) * x - 2 * y = (w1 * x - y) + (w2 * x - y) := by
      rw [Int.add_mul]
      omega
    rw [hSum]
    have hPt := mse_midpoint_convex (w1 * x - y) (w2 * x - y)
    omega

end AcdsoFormal.Optimization
