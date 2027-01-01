import AcdsoFormal.Spec
import AcdsoFormal.SLT
import AcdsoFormal.Privacy
import AcdsoFormal.Physics
import AcdsoFormal.Astro
import AcdsoFormal.Pareto
import AcdsoFormal.Autoresearch
import AcdsoFormal.Optimization
import AcdsoFormal.MLFoundations
import AcdsoFormal.Supervised
import AcdsoFormal.NeuralNets
import AcdsoFormal.Unsupervised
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
#print axioms AcdsoFormal.Physics.dim_mul_comm
#print axioms AcdsoFormal.Physics.dim_mul_assoc
#print axioms AcdsoFormal.Physics.dim_mul_inv_self
#print axioms AcdsoFormal.Physics.buckingham_pi_product_dimensionless
#print axioms AcdsoFormal.Physics.buckingham_pi_pow_dimensionless
#print axioms AcdsoFormal.Physics.newton_per_kg_eq_accel
#print axioms AcdsoFormal.Physics.harmonic_energy_nonneg
#print axioms AcdsoFormal.Physics.quadrature_variance_nonneg
#print axioms AcdsoFormal.Physics.quadrature_variance_monotone
#print axioms AcdsoFormal.Physics.conservation_projection_sum_exact
#print axioms AcdsoFormal.Physics.multi_universe_cov_symm
#print axioms AcdsoFormal.Physics.multi_universe_cov_psd
#print axioms AcdsoFormal.Physics.multiplicity_merge_conserves_total
#print axioms AcdsoFormal.Physics.multiplicity_sum_rule_exact
#print axioms AcdsoFormal.Physics.wiener_filter_bounds
#print axioms AcdsoFormal.Physics.wiener_ac_exact_zero_residual
#print axioms AcdsoFormal.Astro.undiluted_depth_ge_observed
#print axioms AcdsoFormal.Astro.companion_radius_sq_monotone_in_rstar
#print axioms AcdsoFormal.Astro.neb_flux_ratio_lower_bound
#print axioms AcdsoFormal.Astro.durationPhysicalBool_iff
#print axioms AcdsoFormal.Astro.gate0Bool_iff_Gate0Pass
#print axioms AcdsoFormal.Astro.gate1Bool_iff_Gate1Pass
#print axioms AcdsoFormal.Astro.gate2Bool_iff_Gate2Pass
#print axioms AcdsoFormal.Astro.astroPromoteBool_iff_AstroPromotable
#print axioms AcdsoFormal.Astro.missing_tpf_never_promoted
#print axioms AcdsoFormal.Astro.missing_gate2_never_promoted
#print axioms AcdsoFormal.Astro.off_target_tpf_never_promoted
#print axioms AcdsoFormal.Astro.depth_over_cap_never_promoted
#print axioms AcdsoFormal.Astro.giant_companion_never_promoted
#print axioms AcdsoFormal.Astro.high_ruwe_never_promoted
#print axioms AcdsoFormal.Astro.catalog_eb_never_promoted
#print axioms AcdsoFormal.Astro.deep_unverified_radius_never_promoted
#print axioms AcdsoFormal.Astro.fleet_merge_comm
#print axioms AcdsoFormal.Astro.fleet_merge_assoc
#print axioms AcdsoFormal.Astro.fleet_merge_idem
#print axioms AcdsoFormal.Astro.refuted_dominates_promoted
#print axioms AcdsoFormal.Pareto.feasibleBool_iff_Feasible
#print axioms AcdsoFormal.Pareto.dominatesBool_iff_Dominates
#print axioms AcdsoFormal.Pareto.dominates_irrefl
#print axioms AcdsoFormal.Pareto.dominates_asymm
#print axioms AcdsoFormal.Pareto.dominates_trans
#print axioms AcdsoFormal.Pareto.feasible_filter_sound
#print axioms AcdsoFormal.Pareto.pareto_frontier_nondominated
#print axioms AcdsoFormal.Pareto.promoted_champion_sound
#print axioms AcdsoFormal.Autoresearch.arFeasibleBool_iff_ArFeasible
#print axioms AcdsoFormal.Autoresearch.arFeasible_implies_feasible
#print axioms AcdsoFormal.Autoresearch.scalar_accept_preserves_feasibility
#print axioms AcdsoFormal.Autoresearch.scalar_ratchet_monotone
#print axioms AcdsoFormal.Autoresearch.scalar_keep_strictly_improves
#print axioms AcdsoFormal.Autoresearch.scalar_discard_preserves_incumbent
#print axioms AcdsoFormal.Autoresearch.scalar_chain_soundness
#print axioms AcdsoFormal.Autoresearch.pareto_accept_preserves_feasibility
#print axioms AcdsoFormal.Autoresearch.pareto_ratchet_weakly_better
#print axioms AcdsoFormal.Autoresearch.pareto_ratchet_metric_nondecreasing
#print axioms AcdsoFormal.Autoresearch.pareto_keep_strictly_dominates
#print axioms AcdsoFormal.Autoresearch.pareto_ratchet_acyclic
#print axioms AcdsoFormal.Autoresearch.pareto_chain_dominates_initial
#print axioms AcdsoFormal.Autoresearch.frontier_champion_sound
#print axioms AcdsoFormal.Autoresearch.frontier_infeasible_excluded
#print axioms AcdsoFormal.Optimization.sumXX_nonneg
#print axioms AcdsoFormal.Optimization.squared_loss_nonneg
#print axioms AcdsoFormal.Optimization.scaled_squared_loss_nonneg
#print axioms AcdsoFormal.Optimization.origin_ols_optimality
#print axioms AcdsoFormal.Optimization.origin_ols_int_optimality
#print axioms AcdsoFormal.Optimization.ridge_denom_pos
#print axioms AcdsoFormal.Optimization.ridge_optimality
#print axioms AcdsoFormal.Optimization.mse_midpoint_convex
#print axioms AcdsoFormal.Optimization.squared_loss_midpoint_convex
#print axioms AcdsoFormal.MLFoundations.l1Dist_nonneg
#print axioms AcdsoFormal.MLFoundations.l1Dist_symm
#print axioms AcdsoFormal.MLFoundations.l1Dist_triangle
#print axioms AcdsoFormal.MLFoundations.sqDist_nonneg
#print axioms AcdsoFormal.MLFoundations.sqDist_symm
#print axioms AcdsoFormal.MLFoundations.dotProd_comm
#print axioms AcdsoFormal.MLFoundations.sqNorm_nonneg
#print axioms AcdsoFormal.MLFoundations.parallelogram_law
#print axioms AcdsoFormal.MLFoundations.cauchy_schwarz_vec
#print axioms AcdsoFormal.MLFoundations.centroid_sse_decomposition
#print axioms AcdsoFormal.MLFoundations.centroid_minimizes_sse
#print axioms AcdsoFormal.Supervised.gd_quadratic_descent_step
#print axioms AcdsoFormal.Supervised.affine_ols_intercept_optimality
#print axioms AcdsoFormal.Supervised.multivariate_ols_optimality
#print axioms AcdsoFormal.Supervised.multivariate_ridge_optimality
#print axioms AcdsoFormal.Supervised.logistic_sigmoid_bounds
#print axioms AcdsoFormal.Supervised.logistic_sigmoid_symm
#print axioms AcdsoFormal.Supervised.logistic_sigmoid_monotone
#print axioms AcdsoFormal.Supervised.hingeLoss_nonneg
#print axioms AcdsoFormal.Supervised.svm_margin_zero_hinge
#print axioms AcdsoFormal.Supervised.hingeLoss_midpoint_convex
#print axioms AcdsoFormal.Supervised.svm_soft_margin_nonneg
#print axioms AcdsoFormal.Supervised.knn_distance_scale_order_invariant
#print axioms AcdsoFormal.Supervised.knn_unanimous_majority
#print axioms AcdsoFormal.NeuralNets.perceptron_mistake_improves_margin
#print axioms AcdsoFormal.NeuralNets.perceptron_novikoff_alignment_step
#print axioms AcdsoFormal.NeuralNets.perceptron_novikoff_norm_step
#print axioms AcdsoFormal.NeuralNets.perceptron_novikoff_mistake_bound
#print axioms AcdsoFormal.NeuralNets.relu_nonneg
#print axioms AcdsoFormal.NeuralNets.relu_idempotent
#print axioms AcdsoFormal.NeuralNets.relu_subadditive
#print axioms AcdsoFormal.NeuralNets.relu_lipschitz
#print axioms AcdsoFormal.NeuralNets.backprop_chain_rule_w1_exact
#print axioms AcdsoFormal.NeuralNets.backprop_chain_rule_w2_exact
#print axioms AcdsoFormal.Unsupervised.kmeans_distortion_nonneg
#print axioms AcdsoFormal.Unsupervised.kmeans_assign_step_nonincreasing
#print axioms AcdsoFormal.Unsupervised.kmeans_mstep_centroid_optimal
#print axioms AcdsoFormal.Unsupervised.kmeans_lloyd_iteration_monotone
#print axioms AcdsoFormal.Unsupervised.pca_projected_variance_nonneg
#print axioms AcdsoFormal.Unsupervised.pca_gram_symm
#print axioms AcdsoFormal.Unsupervised.pca_gram_psd
#print axioms AcdsoFormal.Unsupervised.pca_rayleigh_upper_bound
#print axioms AcdsoFormal.ProofBridgeFixtures.slt_margin_chain
#print axioms AcdsoFormal.ProofBridgeFixtures.dp_composition_chain
#print axioms AcdsoFormal.ProofBridgeFixtures.contract_range_invariant
