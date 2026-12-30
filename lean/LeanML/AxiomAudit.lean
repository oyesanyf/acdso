/-
  LeanML.AxiomAudit
  Foundational axiom audit for every headline theorem across the adapted LeanML library.
  Verification passes iff only Lean core axioms (`propext`, `Classical.choice`, `Quot.sound`) appear.
-/
import LeanML.Init
import LeanML.Foundations
import LeanML.Optimization
import LeanML.Supervised
import LeanML.Unsupervised

#print axioms LeanML.Foundations.MetricSpaces.metricLoss_nonneg
#print axioms LeanML.Foundations.MetricSpaces.metricLoss_triangle
#print axioms LeanML.Foundations.MetricSpaces.empiricalMetricLoss_nonneg
#print axioms LeanML.Foundations.MetricSpaces.empiricalSquaredMetricLoss_nonneg
#print axioms LeanML.Foundations.VectorSpaces.linearCombination_zero_weights
#print axioms LeanML.Foundations.VectorSpaces.linearCombination_zero_vectors
#print axioms LeanML.Foundations.VectorSpaces.linearCombination_add_weights
#print axioms LeanML.Foundations.VectorSpaces.linearCombination_add_vectors
#print axioms LeanML.Foundations.VectorSpaces.centroid_sse_decomposition
#print axioms LeanML.Foundations.VectorSpaces.centroid_minimizes_sse
#print axioms LeanML.Foundations.NormedSpaces.squaredNormLoss_eq_squaredMetricLoss
#print axioms LeanML.Foundations.NormedSpaces.parallelogram_law
#print axioms LeanML.Foundations.NormedSpaces.cauchy_schwarz
#print axioms LeanML.Foundations.Losses.empiricalLoss_nonneg
#print axioms LeanML.Foundations.Losses.squaredLoss_nonneg
#print axioms LeanML.Optimization.mse_midpoint_convex
#print axioms LeanML.Optimization.squared_loss_midpoint_convex
#print axioms LeanML.Optimization.hinge_loss_midpoint_convex
#print axioms LeanML.Optimization.gd_quadratic_descent_step
#print axioms LeanML.Optimization.gd_unit_step_nonincreasing
#print axioms LeanML.Optimization.gd_quadratic_multi_step_monotone
#print axioms LeanML.Supervised.Regression.Linear.Origin.aStar_minimizes_rational
#print axioms LeanML.Supervised.Regression.Linear.Origin.aStar_minimizes_int
#print axioms LeanML.Supervised.Regression.Linear.Affine.intercept_optimal_for_slope
#print axioms LeanML.Supervised.Regression.Linear.Affine.affine_ols_minimizes
#print axioms LeanML.Supervised.Regression.Polynomial.polyFeatures_length
#print axioms LeanML.Supervised.Regression.Polynomial.polynomial_ols_minimizes
#print axioms LeanML.Supervised.Regression.Ridge.ridge_denom_pos
#print axioms LeanML.Supervised.Regression.Ridge.ridge_1d_minimizes
#print axioms LeanML.Supervised.Regression.Ridge.ridge_multivariate_minimizes
#print axioms LeanML.Supervised.Classification.Logistic.sigmoid_strict_bounds
#print axioms LeanML.Supervised.Classification.Logistic.sigmoid_complement_symm
#print axioms LeanML.Supervised.Classification.Logistic.sigmoid_monotone
#print axioms LeanML.Supervised.Classification.Logistic.sigmoid_half_threshold
#print axioms LeanML.Supervised.Classification.SVM.hingeLoss_nonneg
#print axioms LeanML.Supervised.Classification.SVM.svm_margin_zero_hinge
#print axioms LeanML.Supervised.Classification.SVM.hingeLoss_midpoint_convex
#print axioms LeanML.Supervised.Classification.SVM.svm_soft_margin_nonneg
#print axioms LeanML.Supervised.Classification.KNN.knn_self_distance_zero
#print axioms LeanML.Supervised.Classification.KNN.knn_distance_scale_order_invariant
#print axioms LeanML.Supervised.Classification.KNN.knn_unanimous_majority
#print axioms LeanML.Supervised.NeuralNets.Perceptron.perceptron_mistake_improves_margin
#print axioms LeanML.Supervised.NeuralNets.Perceptron.perceptron_novikoff_alignment_step
#print axioms LeanML.Supervised.NeuralNets.Perceptron.perceptron_novikoff_norm_step
#print axioms LeanML.Supervised.NeuralNets.Perceptron.perceptron_novikoff_mistake_bound
#print axioms LeanML.Supervised.NeuralNets.MLP.relu_nonneg
#print axioms LeanML.Supervised.NeuralNets.MLP.relu_idempotent
#print axioms LeanML.Supervised.NeuralNets.MLP.relu_subadditive
#print axioms LeanML.Supervised.NeuralNets.MLP.relu_lipschitz
#print axioms LeanML.Supervised.NeuralNets.MLP.reluVec_all_nonneg
#print axioms LeanML.Supervised.NeuralNets.Backprop.backprop_chain_rule_w1_exact
#print axioms LeanML.Supervised.NeuralNets.Backprop.backprop_chain_rule_w2_exact
#print axioms LeanML.Unsupervised.Clustering.KMeans.kmeans_distortion_nonneg
#print axioms LeanML.Unsupervised.Clustering.KMeans.kmeans_assign_step_nonincreasing
#print axioms LeanML.Unsupervised.Clustering.KMeans.kmeans_mstep_centroid_optimal
#print axioms LeanML.Unsupervised.Clustering.KMeans.kmeans_lloyd_iteration_monotone
#print axioms LeanML.Unsupervised.DimensionReduction.PCA.pca_projected_variance_nonneg
#print axioms LeanML.Unsupervised.DimensionReduction.PCA.pca_gram_symm
#print axioms LeanML.Unsupervised.DimensionReduction.PCA.pca_gram_psd
#print axioms LeanML.Unsupervised.DimensionReduction.PCA.pca_rayleigh_upper_bound
