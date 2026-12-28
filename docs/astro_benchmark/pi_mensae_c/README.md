# NASA TESS Live Benchmark — Pi Mensae c (TIC 261136679)

- **Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Benchmark Report:** [https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md](https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md)
- **Generated (UTC):** `2026-12-28T18:02:53.566767+00:00`
- **Target:** `TIC 261136679` (TESS)
- **Data Coverage:** `49,457` kept cadences across `83.21 d` baseline (sectors: `[11, 12, 13]`, cadence ~ `2.00 min`)
- **Detrending:** `savgol` (window `0.75 d`, segments `6`, MAD `154.8 ppm`, 1h CDPP ~ `36.0 ppm`)
- **Fail-Closed Promotion Status:** `PROMOTED`

## Stop/Go Vetting Gate Summary (Gates 0–2)

| Gate | Status | Summary |
| :--- | :---: | :--- |
| `GATE0` | **PASS** | Gate 0 PASS (49,457 kept cadences, baseline=83.21 d, finite=82.3%, momentum_dump_coincidence=0.0%) |
| `GATE1` | **PASS** | Gate 1 PASS (1/2 candidate(s) cleared all false-positive checks) |
| `GATE2` | **PASS** | Gate 2 PASS (completeness=100.0%, median_depth_bias=2.8%) |

## Recovered Transit Candidates

| Rank | Period (d) | T0 | Dur (h) | Depth (ppm) | White SNR | SPN | SDE | N_tr | Odd/Even sigma | Sec SNR (phase) | Centroid sigma | Gate 1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 6.26852 | 1601.2849 | 2.74 | 302.2 +/- 2.9 | 105.23 | 46.77 | 19.33 | 12 | 1.60 | 9.11 (0.64) | 0.86 | PASS |
| 2 | 13.41529 | 1602.1159 | 2.02 | 127.0 +/- 4.7 | 26.78 | 12.86 | 6.63 | 6 | 4.70 | 4.58 (0.63) | 0.78 | FAIL |

## Gate 2: Real-Light-Curve Injection-Recovery Closure

- **Completeness:** `6/6` (`100.0%`)
- **Median |Depth Bias|:** `2.79%` (limit `<= 15%`)
- **Harmonic Misidentifications:** `0`

### NASA Exoplanet Archive Benchmark Verification (`Pi Mensae c`)

- Reference: Huang et al. (2018) ApJL 868 L39; Gandolfi et al. (2018) A&A 619 L10
| Planet | Published P (d) | Recovered P (d) | Rel. Error | Match (<1%) |
| :--- | :---: | :---: | :---: | :---: |
| Pi Mensae c | 6.2679 | 6.26852 | 0.010% | MATCH |

## Diagnostic Figures

### `fig1_raw_and_detrended_lightcurve`
![fig1_raw_and_detrended_lightcurve](figures/fig1_raw_and_detrended_lightcurve.png)

### `fig2_bls_periodogram_and_phase_fold`
![fig2_bls_periodogram_and_phase_fold](figures/fig2_bls_periodogram_and_phase_fold.png)

### `fig3_gate1_odd_even_and_secondary`
![fig3_gate1_odd_even_and_secondary](figures/fig3_gate1_odd_even_and_secondary.png)

### `fig4_gate2_injection_recovery_closure`
![fig4_gate2_injection_recovery_closure](figures/fig4_gate2_injection_recovery_closure.png)
