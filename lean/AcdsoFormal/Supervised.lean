import AcdsoFormal.Physics
import AcdsoFormal.Optimization
import AcdsoFormal.MLFoundations

namespace AcdsoFormal.Supervised

open AcdsoFormal.MLFoundations

-- ---------------------------------------------------------------------------
-- 1. Gradient Descent L-Smooth Quadratic Descent Lemma
-- ---------------------------------------------------------------------------

/-- 1D quadratic objective `Q(w) = a * w^2 - 2 * b * w` (scaled by 2 from `1/2 a w^2 - b w`). -/
def quadObj (a b w : Int) : Int := a * (w * w) - 2 * b * w

private theorem int_sq_sub (u v : Int) :
    (u - v) * (u - v) = u * u - 2 * (u * v) + v * v := by
  have h1 : (u - v) * (u - v) = u * u - u * v - (v * u - v * v) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have h2 : v * u = u * v := Int.mul_comm v u
  rw [h2] at h1
  omega

/-- Exact cleared-denominator gradient descent step lemma:
for any curvature `a > 0` and rational step size `eta = p / q` satisfying `0 <= p`,
`0 < q`, and `a * p <= 2 * q` (i.e. `0 <= eta <= 2 / a`), one GD step
`w' = w - (p / q) * (a * w - b)` never increases the quadratic loss `Q`. -/
theorem gd_quadratic_descent_step (a b w p q : Int)
    (hp : 0 <= p) (hStep : a * p <= 2 * q) :
    a * ((q * w - p * (a * w - b)) * (q * w - p * (a * w - b))) -
      2 * b * q * (q * w - p * (a * w - b)) <=
      (q * q) * quadObj a b w := by
  let g : Int := a * w - b
  have hSq : (q * w - p * g) * (q * w - p * g) =
      (q * w) * (q * w) - 2 * ((q * w) * (p * g)) + (p * g) * (p * g) :=
    int_sq_sub (q * w) (p * g)
  have hIdentity :
      a * ((q * w - p * g) * (q * w - p * g)) - 2 * b * q * (q * w - p * g) =
        (q * q) * quadObj a b w - p * (2 * q - a * p) * (g * g) := by
    rw [hSq]
    unfold quadObj
    have hA : a * ((q * w) * (q * w) - 2 * ((q * w) * (p * g)) + (p * g) * (p * g)) =
        a * ((q * w) * (q * w)) - a * (2 * ((q * w) * (p * g))) + a * ((p * g) * (p * g)) := by
      rw [Int.mul_add, Int.mul_sub]
    have hB : 2 * b * q * (q * w - p * g) = 2 * b * q * (q * w) - 2 * b * q * (p * g) :=
      Int.mul_sub _ _ _
    have hR : (q * q) * (a * (w * w) - 2 * b * w) =
        (q * q) * (a * (w * w)) - (q * q) * (2 * b * w) :=
      Int.mul_sub _ _ _
    have t1 : a * ((q * w) * (q * w)) = (q * q) * (a * (w * w)) := by
      calc
        a * ((q * w) * (q * w)) = a * (q * (w * (q * w))) := by rw [Int.mul_assoc]
        _ = a * (q * (q * (w * w))) := by rw [Int.mul_left_comm w q w]
        _ = a * ((q * q) * (w * w)) := by rw [← Int.mul_assoc q q (w * w)]
        _ = (q * q) * (a * (w * w)) := by rw [Int.mul_left_comm]
    have t2 : 2 * b * q * (q * w) = (q * q) * (2 * b * w) := by
      calc
        2 * b * q * (q * w) = (2 * b) * (q * (q * w)) := by rw [Int.mul_assoc]
        _ = (2 * b) * ((q * q) * w) := by rw [← Int.mul_assoc q q w]
        _ = (q * q) * ((2 * b) * w) := by rw [Int.mul_left_comm]
    have t3 : a * ((p * g) * (p * g)) = (a * p) * p * (g * g) := by
      calc
        a * ((p * g) * (p * g)) = a * (p * (g * (p * g))) := by rw [Int.mul_assoc]
        _ = a * (p * (p * (g * g))) := by rw [Int.mul_left_comm g p g]
        _ = (a * p) * (p * (g * g)) := by rw [← Int.mul_assoc a p (p * (g * g))]
        _ = (a * p) * p * (g * g) := by rw [← Int.mul_assoc (a * p) p (g * g)]
    have t4 : a * (2 * ((q * w) * (p * g))) - 2 * b * q * (p * g) =
        2 * q * p * (g * g) := by
      have s1 : a * (2 * ((q * w) * (p * g))) = (2 * q * p) * ((a * w) * g) := by
        calc
          a * (2 * ((q * w) * (p * g))) = 2 * (a * ((q * w) * (p * g))) := by rw [Int.mul_left_comm]
          _ = 2 * (a * (q * (w * (p * g)))) := by rw [Int.mul_assoc q w (p * g)]
          _ = 2 * (q * (a * (w * (p * g)))) := by rw [Int.mul_left_comm a q]
          _ = (2 * q) * (a * (p * (w * g))) := by rw [← Int.mul_assoc 2 q, Int.mul_left_comm w p g]
          _ = (2 * q) * (p * (a * (w * g))) := by rw [Int.mul_left_comm a p]
          _ = (2 * q * p) * ((a * w) * g) := by rw [← Int.mul_assoc (2 * q) p, ← Int.mul_assoc a w g]
      have s2 : 2 * b * q * (p * g) = (2 * q * p) * (b * g) := by
        calc
          2 * b * q * (p * g) = (2 * (b * q)) * (p * g) := by rw [Int.mul_assoc 2 b q]
          _ = (2 * (q * b)) * (p * g) := by rw [Int.mul_comm b q]
          _ = ((2 * q) * b) * (p * g) := by rw [← Int.mul_assoc 2 q b]
          _ = (2 * q) * (b * (p * g)) := by rw [Int.mul_assoc]
          _ = (2 * q) * (p * (b * g)) := by rw [Int.mul_left_comm b p g]
          _ = (2 * q * p) * (b * g) := by rw [← Int.mul_assoc (2 * q) p]
      have s3 : (a * w) * g - b * g = g * g := by
        rw [← Int.sub_mul]
      rw [s1, s2, ← Int.mul_sub, s3]
    have t5 : p * (2 * q - a * p) * (g * g) = 2 * q * p * (g * g) - (a * p) * p * (g * g) := by
      have d1 : p * (2 * q - a * p) = 2 * q * p - (a * p) * p := by
        rw [Int.mul_sub, Int.mul_comm p (2 * q), Int.mul_comm p (a * p)]
      rw [d1, Int.sub_mul]
    rw [hA, hB, hR, t1, t2, t3, t5]
    omega
  change a * ((q * w - p * g) * (q * w - p * g)) - 2 * b * q * (q * w - p * g) <= (q * q) * quadObj a b w
  rw [hIdentity]
  have hDiff : 0 <= 2 * q - a * p := by omega
  have hTerm1 : 0 <= p * (2 * q - a * p) := Int.mul_nonneg hp hDiff
  have hTerm2 : 0 <= p * (2 * q - a * p) * (g * g) :=
    Int.mul_nonneg hTerm1 (AcdsoFormal.Physics.int_sq_nonneg g)
  omega

-- ---------------------------------------------------------------------------
-- 2. Affine Linear Regression (`y = w * x + b`) Exact Optimality
-- ---------------------------------------------------------------------------

/-- Residual list `y_i - w * x_i` for affine linear regression `y = w * x + b`. -/
def affineResiduals (w : Int) : List (Int × Int) → List Int
  | [] => []
  | (x, y) :: xs => (y - w * x) :: affineResiduals w xs

/-- Exact empirical squared error for affine model `y = w * x + b`:
`sum_i ((w * x_i + b) - y_i)^2 = sseAt b (affineResiduals w xs)`. -/
def affineSquaredLoss (w b : Int) : List (Int × Int) → Int
  | [] => 0
  | (x, y) :: xs => ((w * x + b) - y) * ((w * x + b) - y) + affineSquaredLoss w b xs

/-- Exact equivalence between `affineSquaredLoss w b xs` and `sseAt b (affineResiduals w xs)`. -/
theorem affine_loss_eq_sseAt_residuals (w b : Int) (xs : List (Int × Int)) :
    affineSquaredLoss w b xs = sseAt b (affineResiduals w xs) := by
  induction xs with
  | nil => rfl
  | cons pair rest ih =>
    rcases pair with ⟨x, y⟩
    simp only [affineSquaredLoss, affineResiduals, sseAt, ih]
    have hNeg : (w * x + b) - y = -((y - w * x) - b) := by omega
    rw [hNeg, Int.neg_mul, Int.mul_neg, Int.neg_neg]

/-- Exact Affine OLS intercept optimality: for any fixed slope `w`, the empirical
intercept `b* = mean(y_i - w * x_i)` globally minimizes `n * affineSquaredLoss w b xs`
over all `b : Int`. -/
theorem affine_ols_intercept_optimality (w b : Int) (xs : List (Int × Int)) :
    ((affineResiduals w xs).length : Int) * sumSqList (affineResiduals w xs) -
      sumList (affineResiduals w xs) * sumList (affineResiduals w xs) <=
      ((affineResiduals w xs).length : Int) * affineSquaredLoss w b xs := by
  rw [affine_loss_eq_sseAt_residuals w b xs]
  exact centroid_minimizes_sse b (affineResiduals w xs)

-- ---------------------------------------------------------------------------
-- 3. Multivariate Linear, Affine, Polynomial & Ridge Regression (Arbitrary Dimension d)
-- ---------------------------------------------------------------------------

/-- Vandermonde polynomial feature vector `[1, x, x^2, ..., x^deg]` for degree-`deg`
polynomial regression. -/
def polyFeatures : Nat → Int → List Int
  | 0, _ => [1]
  | Nat.succ d, x => 1 :: (polyFeatures d x).map (fun v => x * v)

/-- Design matrix-vector product `(X w)_i = ⟨X_i, w⟩`. -/
def matVecMul (X : List (List Int)) (w : List Int) : List Int :=
  X.map (fun row => dotProd row w)

theorem matVecMul_length (X : List (List Int)) (w : List Int) :
    (matVecMul X w).length = X.length := by
  simp [matVecMul]

/-- Linearity of `matVecMul`: `X (w + delta) = X w + X delta`. -/
theorem matVecMul_add (X : List (List Int)) (w delta : List Int)
    (hLen : w.length = delta.length) :
    matVecMul X (vecAdd w delta) = vecAdd (matVecMul X w) (matVecMul X delta) := by
  induction X with
  | nil => rfl
  | cons row rows ih =>
    simp only [matVecMul, List.map_cons, vecAdd]
    have hDot : dotProd row (vecAdd w delta) = dotProd row w + dotProd row delta := by
      rw [dotProd_comm row (vecAdd w delta), dotProd_add_left w delta row hLen]
      rw [dotProd_comm w row, dotProd_comm delta row]
    rw [hDot]
    exact congrArg (fun tl => (dotProd row w + dotProd row delta) :: tl) ih

private theorem vecSub_vecAdd_comm (a d y : List Int)
    (h1 : a.length = y.length) (h2 : a.length = d.length) :
    vecSub (vecAdd a d) y = vecAdd (vecSub a y) d := by
  induction a generalizing d y with
  | nil =>
    cases d with
    | nil => cases y <;> rfl
    | cons _ _ => simp at h2
  | cons x xs ih =>
    cases d with
    | nil => simp at h2
    | cons u us =>
      cases y with
      | nil => simp at h1
      | cons z zs =>
        simp only [List.length_cons, Nat.succ.injEq] at h1 h2
        simp only [vecAdd, vecSub]
        have hHead : (x + u) - z = (x - z) + u := by omega
        rw [hHead, ih us zs h1 h2]

/-- Exact multivariate OLS optimality theorem covering Linear, Affine, and arbitrary-degree
Polynomial Regression: whenever `wStar` satisfies the normal equations (residual `X wStar - y`
orthogonal to `X delta`), perturbing `wStar` by any `delta` strictly/weakly increases SSE. -/
theorem multivariate_ols_optimality
    (X : List (List Int)) (y wStar delta : List Int)
    (hDim : wStar.length = delta.length)
    (hRows : X.length = y.length)
    (hNormalEq : dotProd (matVecMul X delta) (vecSub (matVecMul X wStar) y) = 0) :
    sqDist (matVecMul X wStar) y <= sqDist (matVecMul X (vecAdd wStar delta)) y := by
  rw [matVecMul_add X wStar delta hDim]
  rw [sqDist_eq_sqNorm_sub, sqDist_eq_sqNorm_sub]
  have hLenA : (matVecMul X wStar).length = y.length := by rw [matVecMul_length, hRows]
  have hLenD : (matVecMul X delta).length = (matVecMul X wStar).length := by
    rw [matVecMul_length, matVecMul_length]
  rw [vecSub_vecAdd_comm (matVecMul X wStar) (matVecMul X delta) y hLenA hLenD.symm]
  have hSubLen : (vecSub (matVecMul X wStar) y).length = (matVecMul X delta).length := by
    rw [vecSub_length (matVecMul X wStar) y hLenA, hLenD.symm]
  rw [sqNorm_add_expand _ _ hSubLen]
  rw [dotProd_comm (vecSub (matVecMul X wStar) y) (matVecMul X delta), hNormalEq]
  have hNonneg : 0 <= sqNorm (matVecMul X delta) := sqNorm_nonneg _
  omega

/-- Exact multivariate L2-regularized Ridge optimality theorem in arbitrary dimension `d`:
whenever `lam >= 0` and `wStar` satisfies the Ridge normal equations
`⟨X delta, X wStar - y⟩ + lam * ⟨delta, wStar⟩ = 0`, `wStar` globally minimizes
`‖X w - y‖^2 + lam * ‖w‖^2`. -/
theorem multivariate_ridge_optimality
    (X : List (List Int)) (y wStar delta : List Int) (lam : Int)
    (hLam : 0 <= lam)
    (hDim : wStar.length = delta.length)
    (hRows : X.length = y.length)
    (hRidgeNormal :
      dotProd (matVecMul X delta) (vecSub (matVecMul X wStar) y) + lam * dotProd delta wStar = 0) :
    sqDist (matVecMul X wStar) y + lam * sqNorm wStar <=
      sqDist (matVecMul X (vecAdd wStar delta)) y + lam * sqNorm (vecAdd wStar delta) := by
  rw [matVecMul_add X wStar delta hDim]
  rw [sqDist_eq_sqNorm_sub, sqDist_eq_sqNorm_sub]
  have hLenA : (matVecMul X wStar).length = y.length := by rw [matVecMul_length, hRows]
  have hLenD : (matVecMul X delta).length = (matVecMul X wStar).length := by
    rw [matVecMul_length, matVecMul_length]
  rw [vecSub_vecAdd_comm (matVecMul X wStar) (matVecMul X delta) y hLenA hLenD.symm]
  have hSubLen : (vecSub (matVecMul X wStar) y).length = (matVecMul X delta).length := by
    rw [vecSub_length (matVecMul X wStar) y hLenA, hLenD.symm]
  rw [sqNorm_add_expand _ _ hSubLen]
  rw [sqNorm_add_expand wStar delta hDim]
  rw [dotProd_comm (vecSub (matVecMul X wStar) y) (matVecMul X delta)]
  rw [dotProd_comm wStar delta]
  have hLamDist :
      lam * (sqNorm wStar + 2 * dotProd delta wStar + sqNorm delta) =
        lam * sqNorm wStar + 2 * (lam * dotProd delta wStar) + lam * sqNorm delta := by
    rw [Int.mul_add, Int.mul_add, Int.mul_left_comm lam 2 (dotProd delta wStar)]
  rw [hLamDist]
  have hNonneg1 : 0 <= sqNorm (matVecMul X delta) := sqNorm_nonneg _
  have hNonneg2 : 0 <= lam * sqNorm delta := Int.mul_nonneg hLam (sqNorm_nonneg delta)
  omega

-- ---------------------------------------------------------------------------
-- 4. Logistic Regression (Exact Rational Sigmoid Probability & Margin Laws)
-- ---------------------------------------------------------------------------

/-- Numerator of the exact rational logistic link `sigma(z) = (1 + |z| + z) / (2 * (1 + |z|))`. -/
def rationalSigmoidNum (z : Int) : Int := 1 + (Int.natAbs z : Int) + z

/-- Denominator of the exact rational logistic link `2 * (1 + |z|)`. -/
def rationalSigmoidDen (z : Int) : Int := 2 * (1 + (Int.natAbs z : Int))

/-- Rational logistic probability strictly lies in `(0, 1)`: `0 < num < den`. -/
theorem logistic_sigmoid_bounds (z : Int) :
    0 < rationalSigmoidNum z ∧ rationalSigmoidNum z < rationalSigmoidDen z := by
  unfold rationalSigmoidNum rationalSigmoidDen
  omega

/-- Exact complement symmetry of logistic probabilities: `sigma(z) + sigma(-z) = 1`. -/
theorem logistic_sigmoid_symm (z : Int) :
    rationalSigmoidNum z + rationalSigmoidNum (-z) = rationalSigmoidDen z := by
  unfold rationalSigmoidNum rationalSigmoidDen
  omega

/-- Monotonicity of logistic link in signed margin (`z1 <= z2 -> sigma(z1) <= sigma(z2)`). -/
theorem logistic_sigmoid_monotone (z1 z2 : Int) (h : z1 <= z2) :
    rationalSigmoidNum z1 * rationalSigmoidDen z2 <=
      rationalSigmoidNum z2 * rationalSigmoidDen z1 := by
  unfold rationalSigmoidNum rationalSigmoidDen
  let a1 : Int := (Int.natAbs z1 : Int)
  let a2 : Int := (Int.natAbs z2 : Int)
  change (1 + a1 + z1) * (2 * (1 + a2)) <= (1 + a2 + z2) * (2 * (1 + a1))
  have h1 : 0 <= a1 := Int.natCast_nonneg _
  have h2 : 0 <= a2 := Int.natCast_nonneg _
  have hRel : z1 * (1 + a2) <= z2 * (1 + a1) := by
    by_cases hz1 : 0 <= z1
    · have ha1 : a1 = z1 := by dsimp [a1]; omega
      have ha2 : a2 = z2 := by dsimp [a2]; omega
      rw [ha1, ha2]
      have hl : z1 * (1 + z2) = z1 + z1 * z2 := by rw [Int.mul_add, Int.mul_one]
      have hr : z2 * (1 + z1) = z2 + z1 * z2 := by
        rw [Int.mul_add, Int.mul_one, Int.mul_comm z2 z1]
      rw [hl, hr]
      omega
    · by_cases hz2 : 0 <= z2
      · have hNeg : z1 * (1 + a2) <= 0 := by
          have hp : 0 <= 1 + a2 := by omega
          have h0 := Int.mul_nonneg (show 0 <= -z1 by omega) hp
          rw [Int.neg_mul] at h0
          omega
        have hPos : 0 <= z2 * (1 + a1) := Int.mul_nonneg hz2 (by omega)
        omega
      · have ha1 : a1 = -z1 := by dsimp [a1]; omega
        have ha2 : a2 = -z2 := by dsimp [a2]; omega
        rw [ha1, ha2]
        have hl : z1 * (1 + -z2) = z1 - z1 * z2 := by
          rw [Int.mul_add, Int.mul_one, Int.mul_neg]
          omega
        have hr : z2 * (1 + -z1) = z2 - z1 * z2 := by
          rw [Int.mul_add, Int.mul_one, Int.mul_neg, Int.mul_comm z2 z1]
          omega
        rw [hl, hr]
        omega
  have hExpL : (1 + a1 + z1) * (2 * (1 + a2)) =
      2 * ((1 + a1) * (1 + a2)) + 2 * (z1 * (1 + a2)) := by
    have p1 : (1 + a1 + z1) * (2 * (1 + a2)) =
        (1 + a1) * (2 * (1 + a2)) + z1 * (2 * (1 + a2)) := Int.add_mul (1 + a1) z1 _
    rw [p1, Int.mul_left_comm (1 + a1) 2 (1 + a2), Int.mul_left_comm z1 2 (1 + a2)]
  have hExpR : (1 + a2 + z2) * (2 * (1 + a1)) =
      2 * ((1 + a1) * (1 + a2)) + 2 * (z2 * (1 + a1)) := by
    have p1 : (1 + a2 + z2) * (2 * (1 + a1)) =
        (1 + a2) * (2 * (1 + a1)) + z2 * (2 * (1 + a1)) := Int.add_mul (1 + a2) z2 _
    rw [p1, Int.mul_left_comm (1 + a2) 2 (1 + a1), Int.mul_comm (1 + a2) (1 + a1),
      Int.mul_left_comm z2 2 (1 + a1)]
  rw [hExpL, hExpR]
  omega

-- ---------------------------------------------------------------------------
-- 5. Support Vector Machines (Hinge Loss Convexity & Soft-Margin Bounds)
-- ---------------------------------------------------------------------------

/-- Exact SVM hinge loss `max(0, margin - signedScore)`. -/
def hingeLoss (margin signedScore : Int) : Int :=
  if margin <= signedScore then 0 else margin - signedScore

/-- Hinge loss is always non-negative. -/
theorem hingeLoss_nonneg (margin score : Int) : 0 <= hingeLoss margin score := by
  unfold hingeLoss
  split <;> omega

/-- Correctly classified points at or beyond the SVM margin incur identically zero hinge loss. -/
theorem svm_margin_zero_hinge (margin score : Int) (h : margin <= score) :
    hingeLoss margin score = 0 := by
  unfold hingeLoss
  simp [h]

/-- Exact convexity (subadditivity) of SVM hinge loss:
`2 * hinge(m, (s1 + s2) / 2) = hinge(2*m, s1 + s2) <= hinge(m, s1) + hinge(m, s2)`. -/
theorem hingeLoss_midpoint_convex (m s1 s2 : Int) :
    hingeLoss (2 * m) (s1 + s2) <= hingeLoss m s1 + hingeLoss m s2 := by
  unfold hingeLoss
  split <;> split <;> split <;> omega

/-- Total empirical hinge loss over a dataset of `(x_i, y_i)` samples. -/
def totalHingeLoss (margin : Int) (w : List Int) : List (List Int × Int) → Int
  | [] => 0
  | (x, y) :: rest => hingeLoss margin (y * dotProd w x) + totalHingeLoss margin w rest

/-- Total soft-margin L2 SVM objective `lam * ‖w‖^2 + C * sum hinge_i` is non-negative. -/
theorem svm_soft_margin_nonneg (lam cPen margin : Int) (w : List Int)
    (xs : List (List Int × Int)) (hLam : 0 <= lam) (hC : 0 <= cPen) :
    0 <= lam * sqNorm w + cPen * totalHingeLoss margin w xs := by
  have hHinge : 0 <= totalHingeLoss margin w xs := by
    induction xs with
    | nil => exact Int.le_refl 0
    | cons pair rest ih =>
      rcases pair with ⟨x, y⟩
      simp only [totalHingeLoss]
      exact Int.add_nonneg (hingeLoss_nonneg margin (y * dotProd w x)) ih
  exact Int.add_nonneg (Int.mul_nonneg hLam (sqNorm_nonneg w)) (Int.mul_nonneg hC hHinge)

-- ---------------------------------------------------------------------------
-- 6. K-Nearest Neighbors (KNN Distance Invariance & Unanimous Vote Soundness)
-- ---------------------------------------------------------------------------

/-- Uniform feature scaling preserves exact KNN squared-distance ordering:
`d(x, a) <= d(x, b) -> d(c x, c a) <= d(c x, c b)`. -/
theorem knn_distance_scale_order_invariant (c : Int) (x a b : List Int)
    (h : sqDist x a <= sqDist x b) :
    sqDist (vecScale c x) (vecScale c a) <= sqDist (vecScale c x) (vecScale c b) := by
  have hScaleDist : ∀ u v : List Int,
      sqDist (vecScale c u) (vecScale c v) = (c * c) * sqDist u v := by
    intro u v
    induction u generalizing v with
    | nil =>
      cases v <;> simp [vecScale, sqDist]
    | cons ux uxs ih =>
      cases v with
      | nil => simp [vecScale, sqDist]
      | cons vx vxs =>
        simp only [vecScale, sqDist, ih vxs, Int.mul_add]
        have hTerm : (c * ux - c * vx) * (c * ux - c * vx) = (c * c) * ((ux - vx) * (ux - vx)) := by
          rw [← Int.mul_sub c ux vx]
          calc
            (c * (ux - vx)) * (c * (ux - vx))
                = c * ((ux - vx) * (c * (ux - vx))) := by rw [Int.mul_assoc]
            _ = c * (c * ((ux - vx) * (ux - vx))) := by rw [Int.mul_left_comm (ux - vx) c (ux - vx)]
            _ = (c * c) * ((ux - vx) * (ux - vx)) := by rw [← Int.mul_assoc]
        rw [hTerm]
  rw [hScaleDist x a, hScaleDist x b]
  have hC2 : 0 <= c * c := AcdsoFormal.Physics.int_sq_nonneg c
  have hDiff : 0 <= sqDist x b - sqDist x a := by omega
  have hProd : 0 <= (c * c) * (sqDist x b - sqDist x a) := Int.mul_nonneg hC2 hDiff
  rw [Int.mul_sub] at hProd
  omega

/-- Count votes matching label `lbl` among a list of neighbor labels. -/
def countVotes (lbl : Int) : List Int → Nat
  | [] => 0
  | v :: vs => (if v == lbl then 1 else 0) + countVotes lbl vs

/-- Unanimous KNN vote soundness: if all `k` retrieved neighbors share label `lbl`,
`lbl` receives all `k` votes (strict majority for any `k > 0`). -/
theorem knn_unanimous_majority (lbl : Int) (neighbors : List Int)
    (hAll : ∀ v ∈ neighbors, v = lbl) :
    countVotes lbl neighbors = neighbors.length := by
  induction neighbors with
  | nil => rfl
  | cons v vs ih =>
    have hv : v = lbl := hAll v (List.mem_cons_self ..)
    have hRest : ∀ u ∈ vs, u = lbl := fun u hu => hAll u (List.mem_cons_of_mem v hu)
    simp [countVotes, hv, ih hRest]
    omega

end AcdsoFormal.Supervised
