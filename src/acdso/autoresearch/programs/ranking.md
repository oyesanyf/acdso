# ACDSO Autoresearch Charter: Learning-to-Rank (`ranking`)

## Objective
Edit ONLY `experiment.py` to implement `build_ranker(context)` returning a clone- and pickle-safe scikit-learn scoring pipeline (`.fit(X, y)` and `.predict(X)`) for grouped query-document relevance ranking.

## Immutable Oracle & Metrics
- Primary metric: mean group `ndcg_at_10` computed via `acdso.ranking.ndcg_at_k` over strictly group-disjoint query folds (higher is better; zero query leakage).
- Risk penalty: cross-query NDCG instability / tail degradation (lower is better).
- Robustness drop: NDCG degradation under feature perturbation stress testing (lower is better).
- Hard budgets: all 5 resource/risk bounds are strictly enforced by the Lean 4 verified ratchet.
- Never bypass AST validation, OS containment, or sealed holdout evaluation.
