# ACDSO Autoresearch Charter: Symbolic Physical Law Discovery

## Objective
Iteratively edit ONLY `experiment.py` (exporting `build_physics_model(context)`) to discover
compact, accurate, dimensionally consistent symbolic equations via `ACDSOSymbolicRegressor`
while penalizing unnecessary expression complexity and extrapolation drift.

## Hard Invariants
- Never alter the locked trajectory dataset, residual oracle, or sealed extrapolation holdout.
- Favor parsimonious closed-form expressions that generalize cleanly beyond the training domain.
- Respect all 5 hard resource, risk, and robustness constraints.
