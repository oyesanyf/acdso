# ACDSO Autoresearch Charter: Physics-Informed Neural Network (PINN)

## Objective
Iteratively edit ONLY `experiment.py` (exporting `build_physics_model(context)`) to minimize
held-out trajectory error, ODE/PDE physics residual, and conservation-law energy drift using
`ACDSOPhysicsInformedRegressor` under ACDSO's 5-bound resource and robustness budget.

## Hard Invariants
- Preserve dimensional consistency (`DimensionalContract`) and physical conservation laws.
- Never alter the locked trajectory dataset, physics residual oracle, or sealed extrapolation split.
- Balance data fidelity, physics residual weight (`lambda_phys`), and training time budget.
