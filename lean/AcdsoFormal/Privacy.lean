namespace AcdsoFormal.Privacy

/-- Exact symmetry of the discrete Gaussian quadratic lattice exponent `(-k)^2 = k^2`. -/
theorem discrete_gaussian_exponent_symm (k : Int) : (-k) * (-k) = k * k := by
  exact Int.neg_mul_neg k k

/-- Non-negativity of the quadratic lattice exponent `k^2`. -/
theorem discrete_gaussian_exponent_nonneg (k : Int) : 0 <= k * k := by
  by_cases hk : 0 <= k
  · exact Int.mul_nonneg hk hk
  · have hkNeg : 0 <= -k := by omega
    have hProd : 0 <= (-k) * (-k) := Int.mul_nonneg hkNeg hkNeg
    rw [Int.neg_mul_neg] at hProd
    exact hProd

/-- Rationalized Rényi Differential Privacy specification for the Discrete Gaussian
mechanism with noise scale `sigma = sigmaNum / sigmaDen`, L2 sensitivity
`sens = sensNum / sensDen`, and Rényi order `alpha = alphaNum / alphaDen > 1`. -/
structure DPGaussianSpec where
  sigmaNum : Nat
  sigmaDen : Nat
  sensNum : Nat
  sensDen : Nat
  alphaNum : Nat
  alphaDen : Nat
  sigmaNumPos : 0 < sigmaNum
  sigmaDenPos : 0 < sigmaDen
  sensDenPos : 0 < sensDen
  alphaDenPos : 0 < alphaDen
  alphaGtOne : alphaDen < alphaNum
  deriving Repr

/-- Numerator of `rdp_epsilon = (alpha * sens^2) / (2 * sigma^2)`. -/
def rdpEpsNum (spec : DPGaussianSpec) : Nat :=
  spec.alphaNum * (spec.sensNum * spec.sensNum) * (spec.sigmaDen * spec.sigmaDen)

/-- Denominator of `rdp_epsilon = (alpha * sens^2) / (2 * sigma^2)`. -/
def rdpEpsDen (spec : DPGaussianSpec) : Nat :=
  2 * spec.alphaDen * (spec.sensDen * spec.sensDen) * (spec.sigmaNum * spec.sigmaNum)

/-- The denominator of the discrete Gaussian Rényi-DP bound is strictly positive. -/
theorem rdp_gaussian_den_pos (spec : DPGaussianSpec) : 0 < rdpEpsDen spec := by
  unfold rdpEpsDen
  have hAlpha : 0 < 2 * spec.alphaDen := Nat.mul_pos (by decide) spec.alphaDenPos
  have hSensSq : 0 < spec.sensDen * spec.sensDen := Nat.mul_pos spec.sensDenPos spec.sensDenPos
  have hSigmaSq : 0 < spec.sigmaNum * spec.sigmaNum := Nat.mul_pos spec.sigmaNumPos spec.sigmaNumPos
  exact Nat.mul_pos (Nat.mul_pos hAlpha hSensSq) hSigmaSq

/-- Increasing the noise parameter `sigmaNum` (holding other parameters fixed)
monotonically tightens (decreases or preserves) the Rényi-DP epsilon bound. -/
theorem rdp_gaussian_monotone_sigma
    (spec : DPGaussianSpec) (sigmaNum2 : Nat)
    (hSigmaPos2 : 0 < sigmaNum2)
    (hSigmaLe : spec.sigmaNum <= sigmaNum2) :
    let spec2 : DPGaussianSpec := { spec with sigmaNum := sigmaNum2, sigmaNumPos := hSigmaPos2 }
    rdpEpsNum spec2 * rdpEpsDen spec <= rdpEpsNum spec * rdpEpsDen spec2 := by
  intro spec2
  unfold rdpEpsNum rdpEpsDen
  simp only [spec2]
  have hSigmaSq : spec.sigmaNum * spec.sigmaNum <= sigmaNum2 * sigmaNum2 :=
    Nat.mul_le_mul hSigmaLe hSigmaLe
  have hPrefix :
      2 * spec.alphaDen * (spec.sensDen * spec.sensDen) * (spec.sigmaNum * spec.sigmaNum) <=
        2 * spec.alphaDen * (spec.sensDen * spec.sensDen) * (sigmaNum2 * sigmaNum2) :=
    Nat.mul_le_mul_left (2 * spec.alphaDen * (spec.sensDen * spec.sensDen)) hSigmaSq
  exact Nat.mul_le_mul_left
    (spec.alphaNum * (spec.sensNum * spec.sensNum) * (spec.sigmaDen * spec.sigmaDen))
    hPrefix

/-- Sequential composition of two rational Rényi-DP budgets preserves positivity
of the combined denominator and is bounded monotonically in the first component. -/
theorem rdp_sequential_composition
    (e1Num e1Den e1Num' e2Num e2Den : Nat)
    (hD1 : 0 < e1Den) (hD2 : 0 < e2Den)
    (hLe : e1Num <= e1Num') :
    0 < e1Den * e2Den ∧
      e1Num * e2Den + e2Num * e1Den <= e1Num' * e2Den + e2Num * e1Den := by
  constructor
  · exact Nat.mul_pos hD1 hD2
  · have hMul : e1Num * e2Den <= e1Num' * e2Den := Nat.mul_le_mul_right e2Den hLe
    exact Nat.add_le_add_right hMul (e2Num * e1Den)

/-- Homogeneous `k`-fold composition of a discrete Gaussian Rényi-DP mechanism
scales linearly in `k` (`k1 <= k2 -> k1 * rdpEpsNum spec <= k2 * rdpEpsNum spec`). -/
theorem rdp_homogeneous_composition
    (spec : DPGaussianSpec) (k1 k2 : Nat)
    (hSteps : k1 <= k2) :
    k1 * rdpEpsNum spec <= k2 * rdpEpsNum spec := by
  exact Nat.mul_le_mul_right (rdpEpsNum spec) hSteps

/-- Numerator of the converted `(eps, delta)`-DP bound
`dp_eps = rdp_eps + (logInvDelta / ((alphaNum - alphaDen) / alphaDen))`
in exact cleared-denominator form. -/
def dpEpsNum (spec : DPGaussianSpec) (logInvDeltaNum logInvDeltaDen : Nat) : Nat :=
  rdpEpsNum spec * (logInvDeltaDen * (spec.alphaNum - spec.alphaDen)) +
    logInvDeltaNum * spec.alphaDen * rdpEpsDen spec

/-- Denominator of the converted `(eps, delta)`-DP bound. -/
def dpEpsDen (spec : DPGaussianSpec) (logInvDeltaDen : Nat) : Nat :=
  rdpEpsDen spec * (logInvDeltaDen * (spec.alphaNum - spec.alphaDen))

/-- Positivity of the converted `(eps, delta)`-DP denominator. -/
theorem dp_den_pos
    (spec : DPGaussianSpec) (logInvDeltaDen : Nat)
    (hLogDenPos : 0 < logInvDeltaDen) :
    0 < dpEpsDen spec logInvDeltaDen := by
  unfold dpEpsDen
  have hAlphaDiffPos : 0 < spec.alphaNum - spec.alphaDen := Nat.sub_pos_of_lt spec.alphaGtOne
  exact Nat.mul_pos (rdp_gaussian_den_pos spec) (Nat.mul_pos hLogDenPos hAlphaDiffPos)

/-- Monotonicity of converted `(eps, delta)`-DP epsilon with respect to `ln(1 / delta)`
(smaller `delta` / larger `ln(1 / delta)` increases or preserves `dp_epsilon`). -/
theorem rdp_to_dp_monotone_delta
    (spec : DPGaussianSpec) (logInvDeltaNum1 logInvDeltaNum2 logInvDeltaDen : Nat)
    (hLogLe : logInvDeltaNum1 <= logInvDeltaNum2) :
    dpEpsNum spec logInvDeltaNum1 logInvDeltaDen <=
      dpEpsNum spec logInvDeltaNum2 logInvDeltaDen := by
  unfold dpEpsNum
  have hMul1 :
      logInvDeltaNum1 * spec.alphaDen <= logInvDeltaNum2 * spec.alphaDen :=
    Nat.mul_le_mul_right spec.alphaDen hLogLe
  have hMul2 :
      logInvDeltaNum1 * spec.alphaDen * rdpEpsDen spec <=
        logInvDeltaNum2 * spec.alphaDen * rdpEpsDen spec :=
    Nat.mul_le_mul_right (rdpEpsDen spec) hMul1
  exact Nat.add_le_add_left hMul2 (rdpEpsNum spec * (logInvDeltaDen * (spec.alphaNum - spec.alphaDen)))

private theorem dp_cross_mul_helper (a1 b1 a2 b2 c k : Nat)
    (hRdp : a2 * b1 <= a1 * b2) :
    (a2 * k + c * b2) * (b1 * k) <= (a1 * k + c * b1) * (b2 * k) := by
  have hMul : a2 * b1 * (k * k) <= a1 * b2 * (k * k) := Nat.mul_le_mul_right (k * k) hRdp
  have hAdd :
      a2 * b1 * (k * k) + c * (b1 * b2 * k) <=
        a1 * b2 * (k * k) + c * (b1 * b2 * k) :=
    Nat.add_le_add_right hMul (c * (b1 * b2 * k))
  have hL : (a2 * k + c * b2) * (b1 * k) = a2 * b1 * (k * k) + c * (b1 * b2 * k) := by
    rw [Nat.add_mul]
    have hL1 : a2 * k * (b1 * k) = a2 * b1 * (k * k) := by
      rw [Nat.mul_assoc a2 k (b1 * k), Nat.mul_left_comm k b1 k, ← Nat.mul_assoc a2 b1 (k * k)]
    have hL2 : c * b2 * (b1 * k) = c * (b1 * b2 * k) := by
      rw [Nat.mul_assoc c b2 (b1 * k), Nat.mul_comm b2 (b1 * k), Nat.mul_assoc b1 k b2,
        Nat.mul_comm k b2, ← Nat.mul_assoc b1 b2 k]
    rw [hL1, hL2]
  have hR : (a1 * k + c * b1) * (b2 * k) = a1 * b2 * (k * k) + c * (b1 * b2 * k) := by
    rw [Nat.add_mul]
    have hR1 : a1 * k * (b2 * k) = a1 * b2 * (k * k) := by
      rw [Nat.mul_assoc a1 k (b2 * k), Nat.mul_left_comm k b2 k, ← Nat.mul_assoc a1 b2 (k * k)]
    have hR2 : c * b1 * (b2 * k) = c * (b1 * b2 * k) := by
      rw [Nat.mul_assoc c b1 (b2 * k), ← Nat.mul_assoc b1 b2 k]
    rw [hR1, hR2]
  rw [hL, hR]
  exact hAdd

/-- Monotonicity of converted `(eps, delta)`-DP epsilon with respect to noise scale `sigmaNum`:
larger `sigmaNum` yields smaller or equal `(eps, delta)`-DP epsilon. -/
theorem rdp_to_dp_monotone_sigma
    (spec : DPGaussianSpec) (sigmaNum2 logInvDeltaNum logInvDeltaDen : Nat)
    (hSigmaPos2 : 0 < sigmaNum2)
    (hSigmaLe : spec.sigmaNum <= sigmaNum2) :
    let spec2 : DPGaussianSpec := { spec with sigmaNum := sigmaNum2, sigmaNumPos := hSigmaPos2 }
    dpEpsNum spec2 logInvDeltaNum logInvDeltaDen * dpEpsDen spec logInvDeltaDen <=
      dpEpsNum spec logInvDeltaNum logInvDeltaDen * dpEpsDen spec2 logInvDeltaDen := by
  intro spec2
  have hRdp : rdpEpsNum spec2 * rdpEpsDen spec <= rdpEpsNum spec * rdpEpsDen spec2 :=
    rdp_gaussian_monotone_sigma spec sigmaNum2 hSigmaPos2 hSigmaLe
  unfold dpEpsNum dpEpsDen
  exact dp_cross_mul_helper
    (rdpEpsNum spec) (rdpEpsDen spec)
    (rdpEpsNum spec2) (rdpEpsDen spec2)
    (logInvDeltaNum * spec.alphaDen)
    (logInvDeltaDen * (spec.alphaNum - spec.alphaDen))
    hRdp

end AcdsoFormal.Privacy
