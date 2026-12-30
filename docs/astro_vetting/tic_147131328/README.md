# Deep Vetting Report: TIC 147131328

- **Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Report Folder**: [https://github.com/oyesanyf/acdso/tree/main/docs/astro_vetting/tic_147131328](https://github.com/oyesanyf/acdso/tree/main/docs/astro_vetting/tic_147131328)
- **Vetted (UTC)**: `2026-12-29T22:50:29.936425+00:00`
- **Final Disposition**: **`FALSE_POSITIVE_NEB`**
- **CTOI-Worthy Planet Candidate?**: **NO**

## 1. Executive Verdict

**Blocking False-Positive / Vetting Findings:**
- `grazing_v_shape:v_metric=0.89`
- `unphysical_transit_duration:t14=9.16h_vs_circ_max=1.45h`
- `tpf_off_target_centroid:16.3arcsec_5.8sigma`
- `gate2_injection_recovery_fail`
- `single_sector_non_persistent:1/4_sectors_detected`

**Advisory Follow-Up Warnings:**
- `crowded_aperture:contratio=0.0243083332,n_bright_nebs=4`

## 2. Multi-Sector TESS Light Curve & Ephemeris Persistence

- **Author / Product**: `SPOC` (1 sector(s): `[1]`)
- **Total Kept Cadences / Baseline**: `18,192` cadences over `27.76 d`
- **Detrended Photometric Precision**: MAD = `11746.1 ppm`, 1h CDPP ~ `2477.0 ppm`
- **Multi-Sector Primary BLS Signal**: `P = 4.191150 d`, `T0 = 1327.70691 BTJD`, `Duration = 3.60 h`, `Depth = 4471.0 +/- 501.2 ppm`, `SNR = 8.92`, `SPN = 8.33`, `SDE = 7.23`, `N_transits = 7`
- **Original Single-Sector Ephemeris (`P = 4.191103 d`) on Full Multi-Sector Data**: `Depth = 4471.0 +/- 501.2 ppm`, `SNR = 8.92`, `SPN = 8.33`, `Odd/Even = 1.18 sigma`

### Per-Sector Persistence Table

| Sector | Author | Cadences | Baseline (d) | Transits | Depth (ppm) | Err (ppm) | White SNR | Pink SPN | Odd/Even (sigma) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `SPOC` | 18192 | 27.76 | 7 | 4471.0 | 501.2 | 8.92 | 8.33 | 1.18 |
| 28 | `TESS-SPOC` | 2683 | 22.65 | 4 | -1133.9 | 623.0 | -1.82 | -1.89 | 0.76 |
| 68 | `TESS-SPOC` | 8973 | 24.34 | 5 | 1145.2 | 565.3 | 2.03 | 2.09 | 0.22 |
| 95 | `QLP` | 4612 | 10.89 | 3 | 294.6 | 625.3 | 0.47 | 0.48 | 4.18 |

## 3. TIC v8.2 & Gaia DR3 Stellar Parameters, RUWE & Crowding

| Parameter | Value |
|---|---|
| Catalog Sources | `mast_tic_v8.2,mast_gaia_dr3_cone` |
| ICRS Coordinates (RA, Dec) | `322.077018 deg, -42.487130 deg` |
| Gaia DR3 Source ID | `6578740293642527488` |
| TESS `Tmag` / Gaia `Gmag` (`BP-RP`) | `13.792` / `14.990` (`2.561`) |
| Stellar Radius `R_*` / Mass `M_*` | `0.339 R_sun` / `0.321 M_sun` |
| `T_eff` / `log g` / Distance | `3403 K` / `4.89` / `86.8 pc` |
| **Gaia DR3 `RUWE`** (binary flag > 1.4) | **`1.089`** (`ruwe_binary_flag=False`) |
| `ipd_frac_multi_peak` / `non_single_star` / `phot_variable_flag` | `2.0` / `0` / `NOT_AVAILABLE` |
| TIC Contamination Ratio / Dilution Factor `(1 + C)` | `0.0243` / `1.0243` |
| Nearby Gaia DR3 Stars (`<= 60"`) / Bright NEB-Capable | `6` / `4` |

### Closest / Brightest Gaia DR3 Neighbors Capable of Diluted Blending

| Gaia DR3 Source ID | Sep (") | Gmag | Delta G | Flux Ratio | Max 100% EB Depth (ppm) | Can Explain Depth? |
|---|---:|---:|---:|---:|---:|---|
| `6578740293641370752` | 26.48 | 19.68 | +4.68 | 0.0134 | 8735 | `True` |
| `6578740224923049856` | 27.21 | 15.71 | +0.72 | 0.5162 | 337464 | `True` |
| `6578740186266617088` | 57.39 | 18.33 | +3.34 | 0.0461 | 30169 | `True` |
| `6578740323706259072` | 57.77 | 20.15 | +5.16 | 0.0086 | 5646 | `True` |

## 4. Trapezoid V-Shape vs. U-Shape Fit, Companion Radius & Ellipsoidal / Secondary Scan

- **Morphology Class**: `V_SHAPED_GRAZING` (`T23 / T14 = 0.113`, V-shape metric `1 - T23/T14 = 0.887`, `Delta chi2 (U - V) = 5.07`)
- **Transit Duration vs. Circular Physical Limit**: fitted `T14 = 9.16 h` vs. max circular equatorial duration `T14_max = 1.45 h` (ratio = `6.33x`, `unphysical_duration_flag=True`)
- **Dilution-Corrected Companion Radius**: `R_p / R_* = 0.0657` -> **`R_p = 2.43 R_Earth` (`0.22 R_Jup`)** (`giant_companion_eb_flag=False`, `grazing_v_shape_flag=True`)
- **Out-of-Transit Harmonics**: `A(P) = 416.1 ppm`, `A(P/2) = 326.4 ppm`, `Max Harmonic / Depth = 0.093` (`sinusoidal_ellipsoidal_flag=False`)
- **Full-Phase `[0.10, 0.90]` Secondary Eclipse Scan**: max at phase `0.630` (`depth = 905.5 ppm`, `SNR = 1.76`, `depth_ratio = 0.203`, `eccentric_secondary_flag=False`)

## 5. Target Pixel File (TPF) Difference-Image Centroids

| Sector | Frames (In / OOT) | Transits | OOT Centroid (x, y) | Diff Centroid (x, y) | Offset (pix) | Offset (arcsec) | Significance (sigma) | Off-Target Flag | Closest NEB Match |
|---:|---|---:|---|---|---:|---:|---:|---|---|
| 1 | 662 / 3524 | 7 | (4.92, 4.46) | (5.24, 3.75) | 0.776 | 16.29" | 5.84 | `True` | `6578740224923049856` (27.207") |

## 6. External Catalog Cross-Match (ExoFOP / CTOI / NASA TAP / TESS-EB / VSX / Gaia VEB)

- **Catalog Status**: `CLEAN_NO_MATCH` | Flags: `[]`
- **NASA Confirmed / NASA TOI**: `0` / `0`
- **ExoFOP TOIs / CTOIs**: `0` / `0`
- **Prsa et al. (2022) TESS EB Catalog Matches**: `0`
- **AAVSO VSX Matches (`<= 60"`)**: `0`
- **Gaia DR3 VEB Matches (`<= 60"`)**: `0`

## 7. Fail-Closed Gates 0, 1, and 2 (Real-LC Injection-Recovery Closure)

- **Gate 0**: `PASS` — Gate 0 PASS (18,192 kept cadences, baseline=27.76 d, finite=90.6%, momentum_dump_coincidence=0.0%)
- **Gate 1**: `PASS` — Gate 1 PASS (1/3 candidate(s) cleared all false-positive checks)
- **Gate 2**: `FAIL` — Gate 2 FAIL (2 violation(s): Injection-recovery completeness 66.7% < required 80%.) (Completeness=`66.7%`, Median Depth Bias=`22.2%`, Trials=`4/6`)

## 8. Diagnostic Figures

### `fig1_multisector_lc_and_persistence`
![fig1_multisector_lc_and_persistence](figures/fig1_multisector_lc_and_persistence.png)

### `fig2_phase_fold_trapezoid_uv_and_oddeven`
![fig2_phase_fold_trapezoid_uv_and_oddeven](figures/fig2_phase_fold_trapezoid_uv_and_oddeven.png)

### `fig3_tpf_difference_image_and_gaia_dr3`
![fig3_tpf_difference_image_and_gaia_dr3](figures/fig3_tpf_difference_image_and_gaia_dr3.png)

### `fig4_secondary_ellipsoidal_and_gate2_closure`
![fig4_secondary_ellipsoidal_and_gate2_closure](figures/fig4_secondary_ellipsoidal_and_gate2_closure.png)
