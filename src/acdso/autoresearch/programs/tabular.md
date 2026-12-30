# ACDSO Autoresearch Charter: Tabular Risk-Aware AutoML

## Objective
Iteratively edit ONLY `experiment.py` (exporting `build_pipeline(context)`) to maximize
cross-validated predictive score while respecting ACDSO's 5-bound production budget
(`train_time_s`, `peak_mem_mb`, `latency_ms_per_row`, `risk_penalty`, `robustness_drop`).

## Hard Invariants
- Never touch locked oracle files, CV splits, risk evaluators, or the sealed holdout split.
- Only use allowlisted importable `sklearn`, `numpy`, `pandas`, `scipy`, and safe `acdso` primitives.
- Keep `build_pipeline(context)` 100% compatible with `sklearn.base.clone()` and `pickle`.
- Prefer simpler, lower-latency, lower-variance models whenever CV score is tied.
- Every keep decision is governed by the formally verified Lean 4 ratchet (`AcdsoFormal.Autoresearch`).
