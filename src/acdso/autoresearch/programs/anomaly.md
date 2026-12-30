# ACDSO Autoresearch Charter: Anomaly & Drift Detection (`anomaly`)

## Objective
Edit ONLY `experiment.py` to implement `build_anomaly_detector(context)` returning an unsupervised/semi-supervised anomaly detector with `.fit(X_train)` and `.decision_score(X)` (higher score = more anomalous).

## Immutable Oracle & Metrics
- Primary metric: `pr_auc` (Average Precision across point bursts, contextual correlation breaks, and regime-shift anomalies; higher is better).
- Risk penalty: false-alarm rate at 90% anomaly recall (lower is better).
- Robustness drop: relative PR-AUC drop under sensor noise and feature-scale drift (lower is better).
- Hard budgets: wall time, peak RSS, latency, risk penalty, and robustness drop are strictly enforced by the Lean 4 verified ratchet.
- Never bypass AST validation, OS containment, or sealed holdout evaluation.
