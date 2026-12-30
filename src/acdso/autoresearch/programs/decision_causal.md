# ACDSO Autoresearch Charter: Causal & Decision Intelligence (`decision_causal`)

## Objective
Edit ONLY `experiment.py` to implement `build_causal_estimator(context)` returning an estimator with `.fit(X, T, Y)` and `.predict_cate(X)` that estimates heterogeneous conditional average treatment effects (CATE) from confounded observational data.

## Immutable Oracle & Metrics
- Primary metric: `pehe` (Precision in Estimation of Heterogeneous Effect — RMSE against locked ground-truth CATE; lower is better, canonical `-pehe`).
- Risk penalty: normalized absolute ATE estimation bias under propensity confounding (lower is better).
- Robustness drop: CATE sensitivity shift under mild covariate/confounder perturbation (lower is better).
- Hard budgets: all 5 resource/risk bounds are strictly enforced by the Lean 4 verified ratchet.
- Never bypass AST validation, OS containment, or sealed holdout evaluation.
