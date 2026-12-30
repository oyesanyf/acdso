# ACDSO Autoresearch Charter: TESS Exoplanet Detrending & Injection-Recovery

## Objective
Iteratively edit ONLY `experiment.py` (exporting `detrend_candidate(lc)`) to maximize
Gate 2 real-light-curve injection-recovery completeness while minimizing median transit
depth bias, residual CDPP noise, and false alarms.

## Hard Invariants
- Gate 0 (data quality & momentum dumps), Gate 1 (SNR/SPN, odd/even, secondary eclipse, centroid),
  and Gate 2 (injection-recovery closure) thresholds are strictly immutable inside `acdso.astro.vetting`.
- Never alter or weaken vetting gates; optimize only the detrending algorithm so real shallow
  transits are preserved without distorting transit depth or introducing harmonics.
