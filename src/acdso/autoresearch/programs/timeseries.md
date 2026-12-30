# ACDSO Autoresearch Charter: Walk-Forward Time Series Forecasting

## Objective
Iteratively edit ONLY `experiment.py` (exporting `build_forecaster(context)`) to minimize
walk-forward MASE / RMSE while preserving strict temporal causality (zero look-ahead leakage)
and staying within ACDSO's 5-bound production budget.

## Hard Invariants
- Never access future timestamps or the sealed final forecast horizon.
- Use only lagged features, causal rolling statistics, calendar/Fourier harmonics, and
  allowlisted `numpy`, `pandas`, `scipy`, `sklearn`, or `statsmodels` estimators.
- Every trial is evaluated under immutable `WalkForwardSplit` and `evaluate_forecast`.
