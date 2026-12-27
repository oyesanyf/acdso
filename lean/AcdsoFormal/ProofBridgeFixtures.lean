import AcdsoFormal.Spec

namespace AcdsoFormal.ProofBridgeFixtures

/-- Multi-step tactic fixture combining sample monotonicity and Weyl perturbation margin
for deterministic Python-to-Lean proof-state extraction and stepping. -/
theorem slt_margin_chain
    (spec : AcdsoFormal.SLT.SLTCertificateSpec)
    (mat : AcdsoFormal.SLT.MatrixPerturbationSpec)
    (nExtra lambdaNum : Nat)
    (hSuff : AcdsoFormal.SLT.HoeffdingSufficient spec)
    (hStable : mat.pertFrobNum < mat.minSingularNum) :
    AcdsoFormal.SLT.HoeffdingSufficient {
      spec with
      nSamples := spec.nSamples + nExtra
      nSamplesPos := Nat.lt_of_lt_of_le spec.nSamplesPos (Nat.le_add_right spec.nSamples nExtra)
    } ∧ 0 < (mat.minSingularNum + lambdaNum) - mat.pertFrobNum := by
  have hSlt :
      AcdsoFormal.SLT.HoeffdingSufficient {
        spec with
        nSamples := spec.nSamples + nExtra
        nSamplesPos := Nat.lt_of_lt_of_le spec.nSamplesPos (Nat.le_add_right spec.nSamples nExtra)
      } := by
    exact AcdsoFormal.SLT.hoeffding_monotone_in_samples spec nExtra hSuff
  have hRidge := AcdsoFormal.SLT.ridge_condition_margin mat lambdaNum hStable
  have hPos : 0 < (mat.minSingularNum + lambdaNum) - mat.pertFrobNum := by
    exact hRidge.1
  exact ⟨hSlt, hPos⟩

/-- Multi-step tactic fixture verifying homogeneous DP composition and denominator
positivity across repeated mechanism invocations. -/
theorem dp_composition_chain
    (spec : AcdsoFormal.Privacy.DPGaussianSpec)
    (k1 k2 logInvDeltaDen : Nat)
    (hSteps : k1 <= k2)
    (hDenPos : 0 < logInvDeltaDen) :
    k1 * AcdsoFormal.Privacy.rdpEpsNum spec <= k2 * AcdsoFormal.Privacy.rdpEpsNum spec ∧
      0 < AcdsoFormal.Privacy.dpEpsDen spec logInvDeltaDen := by
  have hComp : k1 * AcdsoFormal.Privacy.rdpEpsNum spec <=
      k2 * AcdsoFormal.Privacy.rdpEpsNum spec := by
    exact AcdsoFormal.Privacy.rdp_homogeneous_composition spec k1 k2 hSteps
  have hDpPos : 0 < AcdsoFormal.Privacy.dpEpsDen spec logInvDeltaDen := by
    exact AcdsoFormal.Privacy.dp_den_pos spec logInvDeltaDen hDenPos
  constructor
  · exact hComp
  · exact hDpPos

/-- Multi-step tactic fixture encoding a data-pipeline numeric contract range invariant:
if a bounded column range `[lo, hi]` contains `x`, and `lo <= lo'` / `hi' <= hi` is a
tighter sub-contract checked against `[lo, hi]`, valid bounds remain ordered and non-empty. -/
theorem contract_range_invariant
    (lo x hi totalCount outOfRangeCount : Nat)
    (hLower : lo <= x)
    (hUpper : x <= hi)
    (hZeroViol : outOfRangeCount = 0)
    (hNonEmpty : 0 < totalCount) :
    lo <= hi ∧ outOfRangeCount < totalCount := by
  have hOrdered : lo <= hi := by
    exact Nat.le_trans hLower hUpper
  have hStrict : outOfRangeCount < totalCount := by
    rw [hZeroViol]
    exact hNonEmpty
  exact ⟨hOrdered, hStrict⟩

end AcdsoFormal.ProofBridgeFixtures
