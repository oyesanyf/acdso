import AcdsoFormal.SLT
import AcdsoFormal.Privacy

namespace AcdsoFormal.Spec

abbrev SLTCertificateSpec := AcdsoFormal.SLT.SLTCertificateSpec
abbrev MatrixPerturbationSpec := AcdsoFormal.SLT.MatrixPerturbationSpec
abbrev DPGaussianSpec := AcdsoFormal.Privacy.DPGaussianSpec

/-- Canonical ACDSO formal verification bundle combining statistical learning theory,
matrix perturbation stability, and Rényi differential privacy specifications. -/
structure AcdsoFormalBundle where
  slt : SLTCertificateSpec
  matrix : MatrixPerturbationSpec
  privacy : DPGaussianSpec
  deriving Repr

/-- Headline soundness theorem for ACDSO formal verification:
given a Hoeffding-sufficient SLT certificate, a Weyl-stable matrix perturbation spec,
and a valid discrete Gaussian DP spec, the combined bundle guarantees:
1. Hoeffding sufficiency is preserved under any sample expansion `nExtra`,
2. Weyl singular-value stability margin is strictly positive,
3. Discrete Gaussian Rényi-DP denominator is strictly positive, and
4. Lattice quadratic exponent symmetry holds for all integer offsets `k`. -/
theorem acdso_formal_headline_soundness
    (bundle : AcdsoFormalBundle)
    (nExtra : Nat)
    (k : Int)
    (hSuff : AcdsoFormal.SLT.HoeffdingSufficient bundle.slt)
    (hMatrix : bundle.matrix.pertFrobNum < bundle.matrix.minSingularNum) :
    AcdsoFormal.SLT.HoeffdingSufficient {
      bundle.slt with
      nSamples := bundle.slt.nSamples + nExtra
      nSamplesPos := Nat.lt_of_lt_of_le
        bundle.slt.nSamplesPos
        (Nat.le_add_right bundle.slt.nSamples nExtra)
    } ∧
      (0 < bundle.matrix.minSingularNum - bundle.matrix.pertFrobNum) ∧
      (0 < AcdsoFormal.Privacy.rdpEpsDen bundle.privacy) ∧
      ((-k) * (-k) = k * k) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact AcdsoFormal.SLT.hoeffding_monotone_in_samples bundle.slt nExtra hSuff
  · exact AcdsoFormal.SLT.weyl_margin_positive bundle.matrix hMatrix
  · exact AcdsoFormal.Privacy.rdp_gaussian_den_pos bundle.privacy
  · exact AcdsoFormal.Privacy.discrete_gaussian_exponent_symm k

end AcdsoFormal.Spec
