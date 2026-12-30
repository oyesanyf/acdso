# ACDSO Autoresearch Charter: Unsupervised Clustering (`clustering`)

## Objective
Edit ONLY `experiment.py` to implement `build_clusterer(context)` returning an unsupervised clustering estimator with `.fit_predict(X)` producing at least 2 valid clusters.

## Immutable Oracle & Metrics
- Primary metric: `silhouette_score` on standardized locked multi-geometry validation data (higher is better).
- Risk penalty: degenerate tiny-cluster or singleton collapse fraction (lower is better).
- Robustness drop: bootstrap cluster instability `1 - ARI` across subsampled refits (lower is better).
- Hard budgets: all 5 resource/risk bounds are strictly enforced by the Lean 4 verified ratchet.
- Never bypass AST validation, OS containment, or sealed holdout evaluation.
