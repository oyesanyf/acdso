namespace AcdsoFormal.SLT

/-- Exact rationalized specification for Hoeffding-style generalization bounds
and minimax rate certificates in cleared-denominator `Nat` arithmetic. -/
structure SLTCertificateSpec where
  nSamples : Nat
  nFeatures : Nat
  rangeNum : Nat
  rangeDen : Nat
  logTermNum : Nat
  logTermDen : Nat
  epsNum : Nat
  epsDen : Nat
  nSamplesPos : 0 < nSamples
  nFeaturesPos : 0 < nFeatures
  rangeDenPos : 0 < rangeDen
  logTermDenPos : 0 < logTermDen
  epsDenPos : 0 < epsDen
  deriving Repr

/-- Cleared-denominator Hoeffding sample sufficiency predicate:
`R^2 * logTerm / (2 * n * eps^2) <= 1` expressed as
`rangeNum^2 * logTermNum * epsDen^2 <= 2 * nSamples * epsNum^2 * rangeDen^2 * logTermDen`. -/
def HoeffdingSufficient (spec : SLTCertificateSpec) : Prop :=
  spec.rangeNum * spec.rangeNum * spec.logTermNum * (spec.epsDen * spec.epsDen) <=
    2 * spec.nSamples * (spec.epsNum * spec.epsNum) *
      (spec.rangeDen * spec.rangeDen) * spec.logTermDen

/-- Increasing the sample count preserves Hoeffding sufficiency. -/
theorem hoeffding_monotone_in_samples
    (spec : SLTCertificateSpec) (nExtra : Nat)
    (hSuff : HoeffdingSufficient spec) :
    HoeffdingSufficient {
      spec with
      nSamples := spec.nSamples + nExtra
      nSamplesPos := Nat.lt_of_lt_of_le spec.nSamplesPos (Nat.le_add_right spec.nSamples nExtra)
    } := by
  unfold HoeffdingSufficient at *
  have hSamples : spec.nSamples <= spec.nSamples + nExtra := Nat.le_add_right spec.nSamples nExtra
  have hTwo : 2 * spec.nSamples <= 2 * (spec.nSamples + nExtra) :=
    Nat.mul_le_mul_left 2 hSamples
  have hStep1 :
      2 * spec.nSamples * (spec.epsNum * spec.epsNum) <=
        2 * (spec.nSamples + nExtra) * (spec.epsNum * spec.epsNum) :=
    Nat.mul_le_mul_right (spec.epsNum * spec.epsNum) hTwo
  have hStep2 :
      2 * spec.nSamples * (spec.epsNum * spec.epsNum) * (spec.rangeDen * spec.rangeDen) <=
        2 * (spec.nSamples + nExtra) * (spec.epsNum * spec.epsNum) *
          (spec.rangeDen * spec.rangeDen) :=
    Nat.mul_le_mul_right (spec.rangeDen * spec.rangeDen) hStep1
  have hStep3 :
      2 * spec.nSamples * (spec.epsNum * spec.epsNum) *
          (spec.rangeDen * spec.rangeDen) * spec.logTermDen <=
        2 * (spec.nSamples + nExtra) * (spec.epsNum * spec.epsNum) *
          (spec.rangeDen * spec.rangeDen) * spec.logTermDen :=
    Nat.mul_le_mul_right spec.logTermDen hStep2
  exact Nat.le_trans hSuff hStep3

/-- Increasing the target tolerance `epsNum` preserves Hoeffding sufficiency. -/
theorem hoeffding_monotone_in_eps
    (spec : SLTCertificateSpec) (epsNum2 : Nat)
    (hEps : spec.epsNum <= epsNum2)
    (hSuff : HoeffdingSufficient spec) :
    HoeffdingSufficient { spec with epsNum := epsNum2 } := by
  unfold HoeffdingSufficient at *
  have hSq : spec.epsNum * spec.epsNum <= epsNum2 * epsNum2 := Nat.mul_le_mul hEps hEps
  have hStep1 :
      2 * spec.nSamples * (spec.epsNum * spec.epsNum) <=
        2 * spec.nSamples * (epsNum2 * epsNum2) :=
    Nat.mul_le_mul_left (2 * spec.nSamples) hSq
  have hStep2 :
      2 * spec.nSamples * (spec.epsNum * spec.epsNum) * (spec.rangeDen * spec.rangeDen) <=
        2 * spec.nSamples * (epsNum2 * epsNum2) * (spec.rangeDen * spec.rangeDen) :=
    Nat.mul_le_mul_right (spec.rangeDen * spec.rangeDen) hStep1
  have hStep3 :
      2 * spec.nSamples * (spec.epsNum * spec.epsNum) *
          (spec.rangeDen * spec.rangeDen) * spec.logTermDen <=
        2 * spec.nSamples * (epsNum2 * epsNum2) *
          (spec.rangeDen * spec.rangeDen) * spec.logTermDen :=
    Nat.mul_le_mul_right spec.logTermDen hStep2
  exact Nat.le_trans hSuff hStep3

/-- Sample sufficiency certificate: if a baseline sample threshold `nMin`
already satisfies the cleared-denominator Hoeffding inequality and `nMin <= spec.nSamples`,
then `spec` satisfies `HoeffdingSufficient spec`. -/
theorem hoeffding_sample_sufficient
    (spec : SLTCertificateSpec) (nMin : Nat) (hMinPos : 0 < nMin)
    (hBound :
      spec.rangeNum * spec.rangeNum * spec.logTermNum * (spec.epsDen * spec.epsDen) <=
        2 * nMin * (spec.epsNum * spec.epsNum) *
          (spec.rangeDen * spec.rangeDen) * spec.logTermDen)
    (hSamplesGe : nMin <= spec.nSamples) :
    HoeffdingSufficient spec := by
  have hDiff : spec.nSamples = nMin + (spec.nSamples - nMin) := by omega
  let baseSpec : SLTCertificateSpec := {
    spec with
    nSamples := nMin
    nSamplesPos := hMinPos
  }
  have hBaseSuff : HoeffdingSufficient baseSpec := hBound
  have hRaised : HoeffdingSufficient {
    baseSpec with
    nSamples := nMin + (spec.nSamples - nMin)
    nSamplesPos := Nat.lt_of_lt_of_le hMinPos (Nat.le_add_right nMin (spec.nSamples - nMin))
  } := hoeffding_monotone_in_samples baseSpec (spec.nSamples - nMin) hBaseSuff
  unfold HoeffdingSufficient at hRaised ⊢
  simp only [baseSpec] at hRaised
  rw [← hDiff] at hRaised
  exact hRaised

/-- Exact rationalized Weyl matrix perturbation specification. -/
structure MatrixPerturbationSpec where
  minSingularNum : Nat
  pertFrobNum : Nat
  scaleDen : Nat
  scaleDenPos : 0 < scaleDen
  deriving Repr

/-- Weyl singular-value stability margin is strictly positive whenever the Frobenius
perturbation norm is strictly smaller than the minimum singular value. -/
theorem weyl_margin_positive
    (spec : MatrixPerturbationSpec)
    (hStable : spec.pertFrobNum < spec.minSingularNum) :
    0 < spec.minSingularNum - spec.pertFrobNum := by
  omega

/-- Adding non-negative ridge regularization strictly preserves positivity and
monotonically enlarges the Weyl stability margin. -/
theorem ridge_condition_margin
    (spec : MatrixPerturbationSpec) (lambdaNum : Nat)
    (hStable : spec.pertFrobNum < spec.minSingularNum) :
    0 < (spec.minSingularNum + lambdaNum) - spec.pertFrobNum ∧
      spec.minSingularNum - spec.pertFrobNum <=
        (spec.minSingularNum + lambdaNum) - spec.pertFrobNum := by
  constructor <;> omega

/-- Cleared-denominator minimax rate monotonicity in sample count:
for `n1 <= n2`, `(d * logTermNum) / n2 <= (d * logTermNum) / n1` written as
`d * logTermNum * n1 <= d * logTermNum * n2`. -/
theorem minimax_rate_monotone_samples
    (d logTermNum n1 n2 : Nat)
    (hOrder : n1 <= n2) :
    d * logTermNum * n1 <= d * logTermNum * n2 := by
  exact Nat.mul_le_mul_left (d * logTermNum) hOrder

end AcdsoFormal.SLT
