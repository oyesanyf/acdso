# LeanML (ACDSO Complete Zero-Mathlib Fork & Adaptation)

Formally verified machine learning algorithms in [Lean 4](https://lean-lang.org/) (`v4.36.0`), forked and adapted from [`itsalissonsilva/lean-ml`](https://github.com/itsalissonsilva/lean-ml) (Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE)) with **all 10 formerly `(TBD)` modules completed**, zero `sorry`, and zero Mathlib dependency so the entire library builds and passes axiom audits in under 60 seconds.

## Structure (100% Complete — Zero TBD)

* **Foundations:** Metric spaces, vector spaces, norms, inner products, finite-sample losses
  * **LeanML.Foundations.MetricSpaces:** L1 metric and squared-metric losses over finite samples (`metricLoss_triangle`, `empiricalMetricLoss_nonneg`, `empiricalSquaredMetricLoss_nonneg`)
  * **LeanML.Foundations.VectorSpaces:** Finite linear combinations and exact centroids (`linearCombination_add_*`, `centroid_sse_decomposition`, `centroid_minimizes_sse`)
  * **LeanML.Foundations.NormedSpaces:** Inner products, squared norms, parallelogram law, Cauchy-Schwarz (`parallelogram_law`, `cauchy_schwarz`)
  * **LeanML.Foundations.Losses.Basic & Squared:** Pointwise residuals, empirical losses, squared error convexity
* **Optimization (`LeanML.Optimization.Basic`):** Loss functions, midpoint convexity, L-smooth quadratic gradient descent (`gd_quadratic_descent_step`, `gd_quadratic_multi_step_monotone`)
* **Supervised (`LeanML.Supervised`)**
  * **Regression.Linear.Origin:** `y = w * x` with exact OLS optimality (`aStar_minimizes_rational`, `aStar_minimizes_int`)
  * **Regression.Linear.Affine:** `y = w * x + b` with exact OLS intercept & joint optimality (`intercept_optimal_for_slope`, `affine_ols_minimizes`)
  * **Regression.Polynomial:** Degree-`d` Vandermonde polynomial regression OLS optimality (`polynomial_ols_minimizes`)
  * **Regression.Ridge:** 1D & arbitrary-dimension L2-regularized Ridge regression optimality (`ridge_denom_pos`, `ridge_1d_minimizes`, `ridge_multivariate_minimizes`)
  * **Classification.Logistic:** Exact rational logistic link bounds, complement symmetry, margin monotonicity (`sigmoid_strict_bounds`, `sigmoid_complement_symm`, `sigmoid_monotone`)
  * **Classification.SVM:** Hinge loss non-negativity, margin zero-hinge, midpoint convexity, soft-margin objective (`hingeLoss_midpoint_convex`, `svm_soft_margin_nonneg`)
  * **Classification.KNN:** Feature-scaling distance order invariance and unanimous vote soundness (`knn_distance_scale_order_invariant`, `knn_unanimous_majority`)
  * **NeuralNets.Perceptron:** Single-layer perceptron margin update and full Novikoff mistake bound (`perceptron_novikoff_mistake_bound`)
  * **NeuralNets.MLP:** 2-layer MLP forward pass and ReLU non-negativity, idempotence, subadditivity, and 1-Lipschitzness (`relu_lipschitz`, `reluVec_all_nonneg`)
  * **NeuralNets.Backprop:** Exact algebraic reverse-mode backpropagation chain-rule correctness (`backprop_chain_rule_w1_exact`, `backprop_chain_rule_w2_exact`)
* **Unsupervised (`LeanML.Unsupervised`)**
  * **Clustering.KMeans:** Distortion non-negativity, E-step assignment monotonicity, M-step centroid optimality, and combined Lloyd monotone descent (`kmeans_lloyd_iteration_monotone`)
  * **DimensionReduction.PCA:** Empirical projected variance, Gram matrix symmetry & PSD, and top-eigenvector Rayleigh quotient upper bound (`pca_gram_psd`, `pca_rayleigh_upper_bound`)
* **Audit & Tests:** `LeanML.AxiomAudit` (verifies Lean core axioms only) and `LeanMLTests` (16 module test suites)

## Building

```bash
cd lean
lake build AcdsoFormal LeanML LeanMLTests
lake env lean AcdsoFormal/AxiomAudit.lean
lake env lean LeanML/AxiomAudit.lean
```
