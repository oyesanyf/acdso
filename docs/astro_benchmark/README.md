# ACDSO `acdso.astro` Live NASA TESS MAST Exoplanet Benchmark

- **Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Benchmark Report:** [https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md](https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md)
- **Generated (UTC):** `2026-12-28T18:10:17.857625+00:00`
- **Data Source:** Live NASA TESS SPOC 2-minute FITS light curves retrieved from MAST (cached outside git in `C:\dataset\astro\`).
- **Vetting Protocol:** Fail-closed Gates 0–2 (`TransitVettingRunner`), exact white SNR (`depth / depth_err`), correlated Signal-to-Pink-Noise (SPN), odd/even consistency, phase `[0.35, 0.65]` secondary eclipse scan, centroid offset, and real-light-curve trapezoid injection-recovery closure.

## Cross-Target Summary

| Target | TIC ID | Sectors | Cadences | Baseline (d) | Gate 0 | Gate 1 | Gate 2 | Promoted |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pi Mensae c** | `TIC 261136679` | `[11, 12, 13]` | 49,457 | 83.21 | **PASS** | **PASS** | **PASS** | YES (1) |
| **TOI-700** | `TIC 150428135` | `[1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13]` | 168,788 | 357.06 | **PASS** | **PASS** | **PASS** | YES (3) |

## Pi Mensae c (`TIC 261136679`)

- **Detrending:** `savgol` (`window=0.75 d`, `segments=6`, `raw_MAD=154.5 ppm -> det_MAD=154.8 ppm`, `1h CDPP~36.0 ppm`)
- **Gate 2 Real-LC Injection-Recovery:** `6/6` (`100.0%`), median `|depth bias| = 2.79%`, harmonics = `0`

### Recovered Candidates

| Rank | Period (d) | Dur (h) | Depth (ppm) | White SNR | SPN | SDE | N_tr | Odd/Even sigma | Sec SNR (phase) | Centroid sigma | Gate 1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 6.26852 | 2.74 | 302.2 +/- 2.9 | 105.23 | 46.77 | 19.33 | 12 | 1.60 | 9.11 (0.64) | 0.86 | PASS |
| 2 | 13.41529 | 2.02 | 127.0 +/- 4.7 | 26.78 | 12.86 | 6.63 | 6 | 4.70 | 4.58 (0.63) | 0.78 | FAIL |

### NASA Exoplanet Archive Comparison

- Reference: Huang et al. (2018) ApJL 868 L39; Gandolfi et al. (2018) A&A 619 L10
| Planet | Published P (d) | Recovered P (d) | Rel. Error | Match (<1%) |
| :--- | :---: | :---: | :---: | :---: |
| Pi Mensae c | 6.2679 | 6.26852 | 0.010% | MATCH |

### Figures

![Pi Mensae c — fig1_raw_and_detrended_lightcurve](pi_mensae_c/figures/fig1_raw_and_detrended_lightcurve.png)
![Pi Mensae c — fig2_bls_periodogram_and_phase_fold](pi_mensae_c/figures/fig2_bls_periodogram_and_phase_fold.png)
![Pi Mensae c — fig3_gate1_odd_even_and_secondary](pi_mensae_c/figures/fig3_gate1_odd_even_and_secondary.png)
![Pi Mensae c — fig4_gate2_injection_recovery_closure](pi_mensae_c/figures/fig4_gate2_injection_recovery_closure.png)

- Full target report: [`pi_mensae_c/README.md`](pi_mensae_c/README.md) | [`pi_mensae_c/report.html`](pi_mensae_c/report.html) | [`pi_mensae_c/astro_results.json`](pi_mensae_c/astro_results.json)

## TOI-700 (`TIC 150428135`)

- **Detrending:** `savgol` (`window=1.5 d`, `segments=23`, `raw_MAD=1669.3 ppm -> det_MAD=1668.4 ppm`, `1h CDPP~333.9 ppm`)
- **Gate 2 Real-LC Injection-Recovery:** `6/6` (`100.0%`), median `|depth bias| = 2.62%`, harmonics = `0`

### Recovered Candidates

| Rank | Period (d) | Dur (h) | Depth (ppm) | White SNR | SPN | SDE | N_tr | Odd/Even sigma | Sec SNR (phase) | Centroid sigma | Gate 1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 16.05150 | 1.32 | 2150.1 +/- 77.3 | 27.82 | 25.21 | 26.41 | 12 | 1.53 | 2.73 (0.40) | 1.17 | PASS |
| 2 | 9.97662 | 2.38 | 515.3 +/- 41.3 | 12.47 | 11.18 | 11.22 | 24 | 3.08 | 1.53 (0.37) | 0.97 | FAIL |
| 3 | 37.42683 | 2.38 | 800.3 +/- 74.8 | 10.70 | 9.54 | 9.64 | 7 | 0.77 | 2.64 (0.54) | 1.06 | PASS |
| 4 | 27.81049 | 2.38 | 594.1 +/- 74.9 | 7.93 | 7.08 | 6.05 | 7 | 0.29 | 3.00 (0.48) | 0.40 | PASS |

### NASA Exoplanet Archive Comparison

- Reference: Gilbert et al. (2020) AJ 160 116; Rodriguez et al. (2020) AJ 160 117; Gilbert et al. (2023) ApJL 944 L35
| Planet | Published P (d) | Recovered P (d) | Rel. Error | Match (<1%) |
| :--- | :---: | :---: | :---: | :---: |
| TOI-700 b | 9.9770 | 9.97662 | 0.004% | MATCH |
| TOI-700 c | 16.0511 | 16.05150 | 0.002% | MATCH |
| TOI-700 d | 37.4260 | 37.42683 | 0.002% | MATCH |
| TOI-700 e | 27.8098 | 27.81049 | 0.002% | MATCH |

### Figures

![TOI-700 — fig1_raw_and_detrended_lightcurve](toi_700/figures/fig1_raw_and_detrended_lightcurve.png)
![TOI-700 — fig2_bls_periodogram_and_phase_fold](toi_700/figures/fig2_bls_periodogram_and_phase_fold.png)
![TOI-700 — fig3_gate1_odd_even_and_secondary](toi_700/figures/fig3_gate1_odd_even_and_secondary.png)
![TOI-700 — fig4_gate2_injection_recovery_closure](toi_700/figures/fig4_gate2_injection_recovery_closure.png)

- Full target report: [`toi_700/README.md`](toi_700/README.md) | [`toi_700/report.html`](toi_700/report.html) | [`toi_700/astro_results.json`](toi_700/astro_results.json)
