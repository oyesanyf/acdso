# ACDSO Autoresearch Charter: Blinded MINERvA MC Unfolding & A_C Optimization

## Objective
Iteratively edit ONLY `experiment.py` (exporting `build_unfolding_strategy(context)`) to
optimize Wiener-SVD (`unfold_wiener_svd`) regularization order, boundary damping, prior
normalization, and D'Agostini cross-check stability on strictly blinded Monte Carlo ensembles.

## Hard Invariants
- Never unblind real data or disable Monte Carlo blinding locks (mechanically enforced via `BlindingViolationError`).
- Optimize split-half closure reduced chi2, alternate-generator unfolding bias-to-systematic
  ratio, and Wiener-SVD additional smearing matrix `A_C` diagonal fidelity & smoothness.
- Sealed alternate-generator MC reweighting is evaluated only at champion export.
