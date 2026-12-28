# NASA TESS Live Benchmark — TOI-700 (TIC 150428135)

- **Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Benchmark Report:** [https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md](https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md)
- **Generated (UTC):** `2026-12-28T18:10:17.857625+00:00`
- **Target:** `TIC 150428135` (TESS)
- **Data Coverage:** `168,788` kept cadences across `357.06 d` baseline (sectors: `[1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]`, cadence ~ `2.00 min`)
- **Detrending:** `savgol` (window `1.5 d`, segments `23`, MAD `1668.4 ppm`, 1h CDPP ~ `333.9 ppm`)
- **Fail-Closed Promotion Status:** `PROMOTED`

## Stop/Go Vetting Gate Summary (Gates 0–2)

| Gate | Status | Summary |
| :--- | :---: | :--- |
| `GATE0` | **PASS** | Gate 0 PASS (168,788 kept cadences, baseline=357.06 d, finite=82.1%, momentum_dump_coincidence=4.2%) |
| `GATE1` | **PASS** | Gate 1 PASS (3/4 candidate(s) cleared all false-positive checks) |
| `GATE2` | **PASS** | Gate 2 PASS (completeness=100.0%, median_depth_bias=2.6%) |

## Recovered Transit Candidates

| Rank | Period (d) | T0 | Dur (h) | Depth (ppm) | White SNR | SPN | SDE | N_tr | Odd/Even sigma | Sec SNR (phase) | Centroid sigma | Gate 1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 16.05150 | 1340.0850 | 1.32 | 2150.1 +/- 77.3 | 27.82 | 25.21 | 26.41 | 12 | 1.53 | 2.73 (0.40) | 1.17 | PASS |
| 2 | 9.97662 | 1331.3620 | 2.38 | 515.3 +/- 41.3 | 12.47 | 11.18 | 11.22 | 24 | 3.08 | 1.53 (0.37) | 0.97 | FAIL |
| 3 | 37.42683 | 1330.4600 | 2.38 | 800.3 +/- 74.8 | 10.70 | 9.54 | 9.64 | 7 | 0.77 | 2.64 (0.54) | 1.06 | PASS |
| 4 | 27.81049 | 1352.9990 | 2.38 | 594.1 +/- 74.9 | 7.93 | 7.08 | 6.05 | 7 | 0.29 | 3.00 (0.48) | 0.40 | PASS |

## Gate 2: Real-Light-Curve Injection-Recovery Closure

- **Completeness:** `6/6` (`100.0%`)
- **Median |Depth Bias|:** `2.62%` (limit `<= 15%`)
- **Harmonic Misidentifications:** `0`

### NASA Exoplanet Archive Benchmark Verification (`TOI-700`)

- Reference: Gilbert et al. (2020) AJ 160 116; Rodriguez et al. (2020) AJ 160 117; Gilbert et al. (2023) ApJL 944 L35
| Planet | Published P (d) | Recovered P (d) | Rel. Error | Match (<1%) |
| :--- | :---: | :---: | :---: | :---: |
| TOI-700 b | 9.9770 | 9.97662 | 0.004% | MATCH |
| TOI-700 c | 16.0511 | 16.05150 | 0.002% | MATCH |
| TOI-700 d | 37.4260 | 37.42683 | 0.002% | MATCH |
| TOI-700 e | 27.8098 | 27.81049 | 0.002% | MATCH |

## Diagnostic Figures

### `fig1_raw_and_detrended_lightcurve`
![fig1_raw_and_detrended_lightcurve](figures/fig1_raw_and_detrended_lightcurve.png)

### `fig2_bls_periodogram_and_phase_fold`
![fig2_bls_periodogram_and_phase_fold](figures/fig2_bls_periodogram_and_phase_fold.png)

### `fig3_gate1_odd_even_and_secondary`
![fig3_gate1_odd_even_and_secondary](figures/fig3_gate1_odd_even_and_secondary.png)

### `fig4_gate2_injection_recovery_closure`
![fig4_gate2_injection_recovery_closure](figures/fig4_gate2_injection_recovery_closure.png)
