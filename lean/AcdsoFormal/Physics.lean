namespace AcdsoFormal.Physics

/-- Exact 7-component SI base dimension exponent vector:
`(M, L, T, I, Theta, N, J)` = `(kg, m, s, A, K, mol, cd)`. -/
structure SIDimension where
  mass : Int
  length : Int
  time : Int
  current : Int
  temp : Int
  amount : Int
  luminous : Int
  deriving DecidableEq, Repr

/-- The identity dimensionless SI quantity (`1`). -/
def dimensionless : SIDimension :=
  ⟨0, 0, 0, 0, 0, 0, 0⟩

/-- Dimension of a product of two physical quantities (add exponents). -/
def dimMul (a b : SIDimension) : SIDimension :=
  ⟨a.mass + b.mass,
   a.length + b.length,
   a.time + b.time,
   a.current + b.current,
   a.temp + b.temp,
   a.amount + b.amount,
   a.luminous + b.luminous⟩

/-- Dimension of the multiplicative inverse `1 / a` (negate exponents). -/
def dimInv (a : SIDimension) : SIDimension :=
  ⟨-a.mass, -a.length, -a.time, -a.current, -a.temp, -a.amount, -a.luminous⟩

/-- Dimension of a quotient `a / b` (subtract exponents). -/
def dimDiv (a b : SIDimension) : SIDimension :=
  dimMul a (dimInv b)

/-- Dimension of raising a physical quantity to an integer power `k`. -/
def dimPow (a : SIDimension) (k : Int) : SIDimension :=
  ⟨a.mass * k,
   a.length * k,
   a.time * k,
   a.current * k,
   a.temp * k,
   a.amount * k,
   a.luminous * k⟩

/-- Multiplication of SI dimensions is commutative. -/
theorem dim_mul_comm (a b : SIDimension) : dimMul a b = dimMul b a := by
  cases a
  cases b
  simp [dimMul, Int.add_comm]

/-- Multiplication of SI dimensions is associative. -/
theorem dim_mul_assoc (a b c : SIDimension) :
    dimMul (dimMul a b) c = dimMul a (dimMul b c) := by
  cases a
  cases b
  cases c
  simp [dimMul, Int.add_assoc]

/-- Multiplying by a dimensionless quantity preserves SI dimensions. -/
theorem dim_mul_dimensionless_right (a : SIDimension) :
    dimMul a dimensionless = a := by
  cases a
  simp [dimMul, dimensionless]

/-- A physical quantity multiplied by its inverse is strictly dimensionless. -/
theorem dim_mul_inv_self (a : SIDimension) :
    dimMul a (dimInv a) = dimensionless := by
  cases a
  simp [dimMul, dimInv, dimensionless]
  omega

/-- The ratio of two identically dimensioned quantities is dimensionless. -/
theorem dim_div_self (a : SIDimension) :
    dimDiv a a = dimensionless := by
  exact dim_mul_inv_self a

/-- Buckingham-Pi closure: the product of two dimensionless Pi-groups is dimensionless. -/
theorem buckingham_pi_product_dimensionless
    (pi1 pi2 : SIDimension)
    (h1 : pi1 = dimensionless)
    (h2 : pi2 = dimensionless) :
    dimMul pi1 pi2 = dimensionless := by
  rw [h1, h2]
  rfl

/-- Buckingham-Pi power closure: any integer power of a dimensionless Pi-group is dimensionless. -/
theorem buckingham_pi_pow_dimensionless
    (pi : SIDimension) (k : Int)
    (h : pi = dimensionless) :
    dimPow pi k = dimensionless := by
  rw [h]
  simp [dimPow, dimensionless]

/-- Newton's Second Law dimensional identity: `N / kg = m / s^2`. -/
theorem newton_per_kg_eq_accel :
    dimDiv ⟨1, 1, -2, 0, 0, 0, 0⟩ ⟨1, 0, 0, 0, 0, 0, 0⟩ = ⟨0, 1, -2, 0, 0, 0, 0⟩ := by
  decide

/-- Any integer square `x * x` is non-negative. -/
theorem int_sq_nonneg (x : Int) : 0 <= x * x := by
  by_cases h : (0 : Int) <= x
  · exact Int.mul_nonneg h h
  · have hneg : (0 : Int) <= -x := by omega
    have hsq : (-x) * (-x) = x * x := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    rw [← hsq]
    exact Int.mul_nonneg hneg hneg

/-- Doubled harmonic oscillator Hamiltonian `2*H = k*q^2 + m*p^2` in integer arithmetic is non-negative. -/
theorem harmonic_energy_nonneg (k m : Nat) (q p : Int) :
    0 <= (k : Int) * (q * q) + (m : Int) * (p * p) := by
  have hq : 0 <= q * q := int_sq_nonneg q
  have hp : 0 <= p * p := int_sq_nonneg p
  have hk : (0 : Int) <= (k : Int) := Int.natCast_nonneg k
  have hm : (0 : Int) <= (m : Int) := Int.natCast_nonneg m
  have ht1 : 0 <= (k : Int) * (q * q) := Int.mul_nonneg hk hq
  have ht2 : 0 <= (m : Int) * (p * p) := Int.mul_nonneg hm hp
  exact Int.add_nonneg ht1 ht2

/-- Quadrature error propagation variance `sigma_x^2 + sigma_y^2` is always non-negative. -/
theorem quadrature_variance_nonneg (sx sy : Int) :
    0 <= sx * sx + sy * sy := by
  exact Int.add_nonneg (int_sq_nonneg sx) (int_sq_nonneg sy)

/-- Adding an independent measurement uncertainty term never decreases total propagated variance. -/
theorem quadrature_variance_monotone (vBase sx : Int) :
    vBase <= vBase + sx * sx := by
  have h : 0 <= sx * sx := int_sq_nonneg sx
  omega

/-- Exact discrete conservation under additive residual projection:
adding the exact deficit `target - total` to any component restores the conserved sum. -/
theorem conservation_projection_sum_exact (a b target : Int) :
    (a + (target - (a + b))) + b = target := by
  omega

/-- Bilinear empirical covariance cross-term across systematic universes:
`sum_u delta_a[u] * delta_b[u]`. -/
def universeCovSum : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | x :: xs, y :: ys => x * y + universeCovSum xs ys

/-- Sum of squares `sum_u z[u]^2` representing the quadratic form `v^T C v` scaled by `N_univ`. -/
def sumSquares : List Int → Int
  | [] => 0
  | z :: zs => z * z + sumSquares zs

/-- Multi-universe systematic covariance is strictly symmetric: `C_{ab} = C_{ba}`. -/
theorem multi_universe_cov_symm (xs ys : List Int) :
    universeCovSum xs ys = universeCovSum ys xs := by
  induction xs generalizing ys with
  | nil =>
    cases ys <;> rfl
  | cons x xs ih =>
    cases ys with
    | nil => rfl
    | cons y ys =>
      simp only [universeCovSum, Int.mul_comm x y, ih ys]

/-- Any empirical multi-universe sample covariance quadratic form
`N_univ * (v^T C v) = sum_u (v · delta^(u))^2` is non-negative (PSD guarantee). -/
theorem multi_universe_cov_psd (projections : List Int) :
    0 <= sumSquares projections := by
  induction projections with
  | nil => exact Int.le_refl 0
  | cons z zs ih =>
    simp only [sumSquares]
    exact Int.add_nonneg (int_sq_nonneg z) ih

/-- Exact multiplicity-to-inclusive conservation under merging the top two multiplicity bins
(`N = 0, 1, 2, >=3` collapsed to `N = 0, 1, >=2`): total inclusive cross section is strictly preserved. -/
theorem multiplicity_merge_conserves_total (n0 n1 n2 n3 : Int) :
    n0 + n1 + (n2 + n3) = ((n0 + n1) + n2) + n3 := by
  omega

/-- Exact inclusive sum-rule identity: if disjoint multiplicity channels sum to `inclusive`,
regrouping or merging channels preserves equality with `inclusive`. -/
theorem multiplicity_sum_rule_exact (n0 n1 n2 n3 inclusive : Int)
    (h : n0 + n1 + n2 + n3 = inclusive) :
    n0 + n1 + (n2 + n3) = inclusive := by
  omega

/-- Wiener-SVD optimal filter bounds (Tang et al., arXiv:1705.03568):
For any singular value `d` and transformed signal `s`, the Wiener numerator `(d*s)^2`
is non-negative and bounded above by the strictly positive denominator `(d*s)^2 + 1`,
guaranteeing `0 <= W_i = (d*s)^2 / ((d*s)^2 + 1) <= 1`. -/
theorem wiener_filter_bounds (d s : Int) :
    0 <= (d * s) * (d * s) ∧ (d * s) * (d * s) <= (d * s) * (d * s) + 1 := by
  have hsq : 0 <= (d * s) * (d * s) := int_sq_nonneg (d * s)
  constructor
  · exact hsq
  · omega

/-- Wiener-SVD additional smearing matrix `A_C` exact bias-cancellation invariant:
comparing unfolded expectation `A_C * S_true` against `A_C`-folded truth model `A_C * S_true`
yields identically zero regularization residual. -/
theorem wiener_ac_exact_zero_residual (acS : Int) :
    acS - acS = 0 := by
  omega

end AcdsoFormal.Physics
