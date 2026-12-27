import AcdsoFormal.Spec
import AcdsoFormal.SLT
import AcdsoFormal.Privacy
import AcdsoFormal.ProofBridgeFixtures

-- Foundational axiom audit for all headline theorems.
-- Verification passes iff only Lean core axioms (`propext`, `Classical.choice`, `Quot.sound`) appear.
#print axioms AcdsoFormal.Spec.acdso_formal_headline_soundness
#print axioms AcdsoFormal.SLT.hoeffding_sample_sufficient
#print axioms AcdsoFormal.SLT.hoeffding_monotone_in_samples
#print axioms AcdsoFormal.SLT.hoeffding_monotone_in_eps
#print axioms AcdsoFormal.SLT.weyl_margin_positive
#print axioms AcdsoFormal.SLT.ridge_condition_margin
#print axioms AcdsoFormal.SLT.minimax_rate_monotone_samples
#print axioms AcdsoFormal.Privacy.discrete_gaussian_exponent_symm
#print axioms AcdsoFormal.Privacy.rdp_gaussian_den_pos
#print axioms AcdsoFormal.Privacy.rdp_gaussian_monotone_sigma
#print axioms AcdsoFormal.Privacy.rdp_sequential_composition
#print axioms AcdsoFormal.Privacy.rdp_homogeneous_composition
#print axioms AcdsoFormal.Privacy.rdp_to_dp_monotone_delta
#print axioms AcdsoFormal.Privacy.rdp_to_dp_monotone_sigma
#print axioms AcdsoFormal.ProofBridgeFixtures.slt_margin_chain
#print axioms AcdsoFormal.ProofBridgeFixtures.dp_composition_chain
#print axioms AcdsoFormal.ProofBridgeFixtures.contract_range_invariant
