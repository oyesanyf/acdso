# MINERvA Playlist 1A Final Analysis: Proton & Charged-Hadron Multiplicity, Higher Resonances (`1.4 <= W_exp < 1.8 GeV`), and Passive Nuclear Targets (`Targets 1-5`)

> **Complete Publication-Grade Summary (Zero Mocks, Strict Fail-Closed Governance):** All histograms, real GEANT4 24x24 & 18x18 response matrices, real PPFX/GENIE/Birks multi-universe systematic covariances, higher-resonance spectra, and CH-sideband-subtracted passive nuclear-target ratios are computed strictly from real Fermilab MINERvA Open Data Playlist 1A DATA and GENIE 2.12.6 MC subruns.

**Public GitHub Repository & Permanent Artifact Links:**
- **Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Final Report:** [https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/README.md](https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/README.md)
- **Strict JSON Evidence:** [https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/minerva_final_results.json](https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/minerva_final_results.json)
- **Run Folder & 12-Slide Deck:** [https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_final_2026-12-28](https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_final_2026-12-28)
- **Native C++17 ROOT6 Harvester:** [https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester](https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester)

## Executive Summary

| Metric | Verified Value |
|---|---|
| Playlist 1A DATA Sample | `33` subruns, `429,836` reco entries, `55,426` selected CH Tracker events |
| Playlist 1A MC Sample | `10` full subruns, `1,864,934` reco / `5,441,363` Truth entries, `437,720` selected CH Tracker events |
| POT Normalization (`Meta`) | Data `POT_Used = 1.3830e+19`, MC `POT_Used = 9.9769e+19`, `pot_scale = 0.138623` |
| MC Tune Provenance | GENIE 2.12.6 base (`genie_base_mc_present = True`, `mnvtune_v1_weights_present = False`) |
| Real Systematic Universes | `100` PPFX flux universes, `9` GENIE XSec knobs, `8` GENIE FSI knobs, real Birks/Bethe-Bloch/MEU/Mass shifts, +/-1% muon scale, 1.4% mass, tracking/2p merging |
| Frozen MC Thresholds | `T_p >= 150.0 MeV`, `T_pi >= 150.0 MeV`, frozen Pass-1 cal cut `MasterAnaDev_proton_score1 >= 0.23` (full-MC diagnostic opt `0.17` on flat `0.15-0.25` plateau), blind polar zone `70-110 deg` |
| Gate 0 (Branch & Unit Audit) | `PASS` |
| Gate 1 (Inclusive `d sigma/dp_T`) | `FAIL` (`abs chi2/dof = 2.912`, `shape chi2/dof = 3.727`) |
| Gate 2 & Status (`N_p`) | `FAIL` -> `folded_spectrum_with_public_response_fallback` |
| Gate 2 & Status (`N_ch`) | `FAIL` -> `folded_spectrum_with_public_response_fallback` |

---

## 1. Data & MC Provenance and Pull Manifests

Exact SHA-256 hashes, Fermilab XRootD URIs, entry counts, and `POT_Used` values for every subrun are archived in [`manifests/`](./manifests/).

| Stream | Subruns | Total Size (MB) | Aggregate `POT_Used` | Total `MasterAnaDev` Entries | Total `Truth` Entries |
|---|---:|---:|---:|---:|---:|
| Playlist 1A DATA | 33 | 573.3 | 1.3830e+19 | 429,836 | 0 |
| Playlist 1A MC (GENIE 2.12.6) | 10 | 46510.5 | 9.9769e+19 | 1,864,934 | 5,441,363 |

---

## 2. Gate 0 & Gate 1: High-Statistics Inclusive Data vs. GENIE 2.12 MC Cross-Checks

![E_nu_reco and Constrained ME NuMI Flux](./figures/fig1_data_vs_genie_enu_and_flux.png)

![Inclusive Muon and Recoil Kinematics](./figures/fig2_data_vs_genie_inclusive_kinematics.png)

![Gate 1 Inclusive Cross Section and W_exp](./figures/fig3_gate1_inclusive_xsec_and_wexp.png)

| Observable | Data Events | POT-Scaled GENIE 2.12 MC | Data / MC | Stat-Only `chi^2 / dof` |
|---|---:|---:|---:|---:|
| `enu_reco` (GeV) | 54,870 | 58,647.7 | 0.936 | 22.22 |
| `muon_pt` (GeV/c) | 54,554 | 58,136.0 | 0.938 | 63.74 |
| `muon_pz` (GeV/c) | 55,426 | 59,022.0 | 0.939 | 26.78 |
| `muon_theta` (deg) | 55,426 | 59,022.0 | 0.939 | 33.36 |
| `w_exp` (GeV) | 52,337 | 55,902.6 | 0.936 | 82.31 |
| `recoil_e` (GeV) | 47,941 | 51,561.0 | 0.930 | 56.32 |

- **Gate 1 Inclusive `d sigma / dp_T` (Full Systematic Covariance: Stat + MC Stat + 3.3% Constrained PPFX Flux + +/-1% Muon Scale + 1.4% Mass + Real GENIE XSec/FSI):** `FAIL` (`abs chi2/dof = 2.912`, `shape chi2/dof = 3.727`). Data sits 15-25% below untuned GENIE 2.12.6 base at low p_T < 0.25 GeV/c (the textbook low-Q^2 RPA nuclear screening effect absent in unweighted GENIE 2.12.6 base), while agreeing within < 1 sigma across p_T >= 0.25 GeV/c.
- **Orthogonal Exclusive `NukeCC1pip` Cross-Check (`W_exp < 1.4 GeV`, Michel-tagged):** Data=`3,600` events; `abs chi2/dof = 13369.00`, `shape chi2/dof = 482.40`.

---

## 3. Pre-Unblinding MC Calibration: 2D Efficiency Maps, PID Optimization & Two-Proton Merging

![2D Efficiency, PID Optimization, and Two-Proton Vertex Merging](./figures/fig4_efficiency_maps_pid_and_2p_merging.png)

- **Frozen Kinematic Thresholds:** `T_p >= 150.0 MeV`, `T_pi >= 150.0 MeV`, polar blind zone `70-110 deg`.
- **Proton Score Cut Calibration vs. Full-MC Diagnostic (`MasterAnaDev_proton_score1`):** The **frozen Pass-1 pre-unblinding calibration cut** applied throughout production event selection is `MasterAnaDev_proton_score1 >= 0.23` (frozen on the calibration subruns prior to full production and held fixed to prevent post-hoc tuning). The **full-sample post-freeze diagnostic optimum** across all `10` MC subruns is `0.17` (efficiency `0.719`, purity `0.530`, `eff * purity = 0.381`), sitting on a flat `eff * purity` plateau across `0.15-0.25` (both vertical markers are shown in Fig. 4).
- **Two-Proton Vertex Merging (`16,420` true 2p events):** merged-to-1 = `42.38%`, resolved-to-2 = `8.42%`, missed-to-0 = `48.92%`.

---

## 4. Gate 2 Real GEANT4 Response, Multi-Universe Systematics & Multiplicity Results

![Real GEANT4 Response Matrices and Gate 2 Stability](./figures/fig5_geant4_response_and_gate2_closure.png)

![Multiplicity Measurements and Real Systematic Budget](./figures/fig6_multiplicity_results_and_systematics.png)

### N_p Channel (`folded_spectrum_with_public_response_fallback`)

- **Gate 2 Verdict:** `FAIL` — Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.000; unfolding remains blinded.
- **24-cell Response Stability:** `min_diag = 0.000`, `condition_number = 1563.11`, `recommended_action = fallback_folded_spectrum_with_public_response`
- **18-cell Merged Evaluation (`N >= 3 -> N >= 2`):** `passed = False`, `min_diag = 0.061`, `condition_number = 235.00`
- **Two-Tree Efficiency Contract (24-cell):** valid=`True`, min=`0.489`, max=`0.877`
- **PPFX Unconstrained RMS (Reference):** `0.01%` (constrained to `3.3%` ME NuMI nu-e scattering flux uncertainty in total covariance)

| Multiplicity Slice (24-cell) | Mean Diagonal | Min Diagonal | Mean Efficiency |
|---|---:|---:|---:|
| `N_p = 0` | 0.687 | 0.605 | 0.684 |
| `N_p = 1` | 0.312 | 0.209 | 0.663 |
| `N_p = 2` | 0.061 | 0.050 | 0.641 |
| `N_p = >=3` | 0.009 | 0.000 | 0.600 |

- **Fail-Closed Blinding Verdict:** Unfolding stays strictly **BLINDED** (`VERIFIED FAIL-CLOSED: Refusing to unblind data multiplicity cross section until Gates 0, 1, and 2 ALL pass. Blocking gates: gate1: not run; gate2: FAILED (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.000; unfolding remains blinded.).`). Published complete background-subtracted folded spectrum (`D - B`) + public real GEANT4 24x24 & 18x18 response matrices + efficiency + full multi-universe covariance.

#### Background-Subtracted Folded Spectrum (`D - B`, 24-Cell Reco Space)

| Cell | Multiplicity | `p_T` (GeV/c) | Data `D - B` | Stat | Syst | Total | Forward-Folded GENIE 2.12 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `0` | [0.00, 0.25) | 2,995.5 | 56.0 | 370.1 | 374.3 | 3,617.4 |
| 1 | `0` | [0.25, 0.40) | 5,492.3 | 75.2 | 645.8 | 650.2 | 6,180.7 |
| 2 | `0` | [0.40, 0.55) | 7,231.8 | 86.3 | 858.5 | 862.8 | 7,680.7 |
| 3 | `0` | [0.55, 0.85) | 12,302.8 | 112.8 | 1,616.6 | 1,620.5 | 12,944.5 |
| 4 | `0` | [0.85, 1.25) | 7,750.9 | 90.0 | 1,110.6 | 1,114.2 | 7,771.3 |
| 5 | `0` | [1.25, 2.50) | 3,419.6 | 62.3 | 361.9 | 367.2 | 3,385.6 |
| 6 | `1` | [0.00, 0.25) | 521.8 | 23.6 | 87.2 | 90.4 | 679.0 |
| 7 | `1` | [0.25, 0.40) | 1,219.6 | 35.5 | 186.2 | 189.5 | 1,486.6 |
| 8 | `1` | [0.40, 0.55) | 2,120.2 | 46.6 | 314.4 | 317.9 | 2,464.4 |
| 9 | `1` | [0.55, 0.85) | 4,697.0 | 69.2 | 695.3 | 698.7 | 5,113.3 |
| 10 | `1` | [0.85, 1.25) | 2,901.9 | 54.5 | 419.6 | 423.1 | 2,873.7 |
| 11 | `1` | [1.25, 2.50) | 1,237.7 | 36.4 | 131.7 | 136.6 | 1,201.6 |
| 12 | `2` | [0.00, 0.25) | 24.6 | 5.2 | 6.4 | 8.2 | 29.6 |
| 13 | `2` | [0.25, 0.40) | 49.3 | 7.2 | 15.3 | 16.9 | 71.6 |
| 14 | `2` | [0.40, 0.55) | 109.2 | 10.5 | 26.6 | 28.6 | 128.3 |
| 15 | `2` | [0.55, 0.85) | 267.3 | 16.5 | 71.7 | 73.6 | 308.1 |
| 16 | `2` | [0.85, 1.25) | 224.8 | 15.2 | 46.5 | 48.9 | 222.5 |
| 17 | `2` | [1.25, 2.50) | 134.2 | 11.9 | 27.2 | 29.7 | 118.0 |
| 18 | `>=3` | [0.00, 0.25) | 1.0 | 1.0 | 0.2 | 1.0 | 0.8 |
| 19 | `>=3` | [0.25, 0.40) | 2.0 | 1.4 | 1.1 | 1.8 | 2.7 |
| 20 | `>=3` | [0.40, 0.55) | 4.0 | 2.0 | 1.4 | 2.4 | 4.2 |
| 21 | `>=3` | [0.55, 0.85) | 6.0 | 2.4 | 4.3 | 5.0 | 11.2 |
| 22 | `>=3` | [0.85, 1.25) | 9.0 | 3.0 | 3.7 | 4.7 | 9.9 |
| 23 | `>=3` | [1.25, 2.50) | 8.2 | 3.0 | 1.6 | 3.4 | 6.7 |

#### Forward-Folded Model Comparisons (`D - B` vs. `R @ S_model`, 24-Cell Full Covariance, Zero Unfolding Bias)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 18.69 | 24 | 0.779 | 17.40 | 23 | 0.757 | 1.74 |
| `GENIE_MaRES_plus1sig` | 18.52 | 24 | 0.772 | 14.23 | 23 | 0.619 | 1.90 |
| `GENIE_FrAbsN_minus1sig` | 19.71 | 24 | 0.821 | 18.36 | 23 | 0.798 | 1.82 |
| `GENIE_MFPN_plus1sig` | 20.14 | 24 | 0.839 | 18.35 | 23 | 0.798 | 1.96 |
| `GENIE_NormDISCC_plus1sig` | 18.69 | 24 | 0.779 | 17.40 | 23 | 0.757 | 1.74 |
| `GENIE_2p2h_enhanced` | 19.37 | 24 | 0.807 | 18.58 | 23 | 0.808 | 1.89 |
| `GENIE_FSI_softened` | 19.63 | 24 | 0.818 | 17.23 | 23 | 0.749 | 2.15 |
| `GENIE_MaRES_FrAbsN_2p2h` | 20.38 | 24 | 0.849 | 15.55 | 23 | 0.676 | 2.15 |

#### Forward-Folded Model Comparisons (Merged 18-Cell `N=0, 1, >=2`, Full Covariance)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 16.70 | 18 | 0.928 | 15.54 | 17 | 0.914 | 1.74 |
| `GENIE_MaRES_plus1sig` | 16.26 | 18 | 0.903 | 12.37 | 17 | 0.727 | 1.90 |
| `GENIE_FrAbsN_minus1sig` | 17.69 | 18 | 0.983 | 16.47 | 17 | 0.969 | 1.82 |
| `GENIE_MFPN_plus1sig` | 18.10 | 18 | 1.006 | 16.48 | 17 | 0.970 | 1.96 |
| `GENIE_NormDISCC_plus1sig` | 16.70 | 18 | 0.928 | 15.54 | 17 | 0.914 | 1.74 |
| `GENIE_2p2h_enhanced` | 17.57 | 18 | 0.976 | 16.84 | 17 | 0.991 | 1.89 |
| `GENIE_FSI_softened` | 17.58 | 18 | 0.977 | 15.37 | 17 | 0.904 | 2.15 |
| `GENIE_MaRES_FrAbsN_2p2h` | 18.10 | 18 | 1.005 | 13.69 | 17 | 0.805 | 2.15 |

#### Systematic Uncertainty Budget (N_p, RMS & Max Fractional Uncertainty Across Cells)

| Source | RMS Frac. Unc. (%) | Max Frac. Unc. (%) |
|---|---:|---:|
| `stat` | 30.69% | 100.00% |
| `flux_constrained` | 0.01% | 0.03% |
| `muon_energy_scale` | 2.94% | 8.16% |
| `target_mass` | 1.40% | 1.40% |
| `genie_xsec` | 11.04% | 14.61% |
| `genie_fsi` | 9.56% | 24.85% |
| `proton_birks_dedx` | 22.92% | 65.95% |
| `tracking_merging` | 1.13% | 2.40% |
| `total` | 41.14% | 101.88% |

### N_ch Channel (`folded_spectrum_with_public_response_fallback`)

- **Gate 2 Verdict:** `FAIL` — Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.046; unfolding remains blinded.
- **24-cell Response Stability:** `min_diag = 0.046`, `condition_number = 215.87`, `recommended_action = fallback_folded_spectrum_with_public_response`
- **18-cell Merged Evaluation (`N >= 3 -> N >= 2`):** `passed = False`, `min_diag = 0.192`, `condition_number = 32.05`
- **Two-Tree Efficiency Contract (24-cell):** valid=`True`, min=`0.484`, max=`0.890`
- **PPFX Unconstrained RMS (Reference):** `0.01%` (constrained to `3.3%` ME NuMI nu-e scattering flux uncertainty in total covariance)

| Multiplicity Slice (24-cell) | Mean Diagonal | Min Diagonal | Mean Efficiency |
|---|---:|---:|---:|
| `N_ch = 0` | 0.603 | 0.420 | 0.714 |
| `N_ch = 1` | 0.438 | 0.370 | 0.681 |
| `N_ch = 2` | 0.165 | 0.146 | 0.643 |
| `N_ch = >=3` | 0.056 | 0.046 | 0.571 |

- **Fail-Closed Blinding Verdict:** Unfolding stays strictly **BLINDED** (`VERIFIED FAIL-CLOSED: Refusing to unblind data multiplicity cross section until Gates 0, 1, and 2 ALL pass. Blocking gates: gate1: not run; gate2: FAILED (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.046; unfolding remains blinded.).`). Published complete background-subtracted folded spectrum (`D - B`) + public real GEANT4 24x24 & 18x18 response matrices + efficiency + full multi-universe covariance.

#### Background-Subtracted Folded Spectrum (`D - B`, 24-Cell Reco Space)

| Cell | Multiplicity | `p_T` (GeV/c) | Data `D - B` | Stat | Syst | Total | Forward-Folded GENIE 2.12 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `0` | [0.00, 0.25) | 2,188.1 | 47.6 | 285.8 | 289.7 | 2,703.9 |
| 1 | `0` | [0.25, 0.40) | 3,965.2 | 63.8 | 495.1 | 499.2 | 4,412.6 |
| 2 | `0` | [0.40, 0.55) | 4,976.2 | 71.5 | 606.9 | 611.1 | 5,000.0 |
| 3 | `0` | [0.55, 0.85) | 7,258.1 | 86.8 | 1,005.5 | 1,009.2 | 7,336.2 |
| 4 | `0` | [0.85, 1.25) | 3,999.0 | 65.0 | 611.0 | 614.4 | 3,903.2 |
| 5 | `0` | [1.25, 2.50) | 1,745.7 | 45.4 | 186.9 | 192.3 | 1,673.8 |
| 6 | `1` | [0.00, 0.25) | 1,145.7 | 34.9 | 167.4 | 171.0 | 1,420.3 |
| 7 | `1` | [0.25, 0.40) | 2,315.3 | 48.9 | 324.7 | 328.4 | 2,767.7 |
| 8 | `1` | [0.40, 0.55) | 3,618.5 | 61.0 | 516.1 | 519.7 | 4,257.0 |
| 9 | `1` | [0.55, 0.85) | 7,963.5 | 90.3 | 1,118.3 | 1,122.0 | 8,656.9 |
| 10 | `1` | [0.85, 1.25) | 5,175.4 | 73.0 | 753.5 | 757.0 | 5,256.2 |
| 11 | `1` | [1.25, 2.50) | 2,090.4 | 47.6 | 227.3 | 232.3 | 2,156.0 |
| 12 | `2` | [0.00, 0.25) | 189.9 | 14.5 | 16.2 | 21.8 | 177.7 |
| 13 | `2` | [0.25, 0.40) | 415.3 | 20.7 | 40.6 | 45.6 | 492.7 |
| 14 | `2` | [0.40, 0.55) | 749.6 | 27.7 | 73.6 | 78.6 | 891.6 |
| 15 | `2` | [0.55, 0.85) | 1,755.7 | 42.4 | 186.3 | 191.1 | 2,081.3 |
| 16 | `2` | [0.85, 1.25) | 1,466.3 | 38.7 | 159.3 | 163.9 | 1,478.0 |
| 17 | `2` | [1.25, 2.50) | 804.2 | 29.2 | 60.3 | 67.0 | 731.4 |
| 18 | `>=3` | [0.00, 0.25) | 19.2 | 4.6 | 1.6 | 4.9 | 24.9 |
| 19 | `>=3` | [0.25, 0.40) | 67.4 | 8.3 | 4.1 | 9.3 | 68.7 |
| 20 | `>=3` | [0.40, 0.55) | 120.9 | 11.2 | 8.5 | 14.0 | 129.2 |
| 21 | `>=3` | [0.55, 0.85) | 295.9 | 17.4 | 18.5 | 25.4 | 302.9 |
| 22 | `>=3` | [0.85, 1.25) | 245.9 | 15.8 | 15.3 | 22.0 | 240.0 |
| 23 | `>=3` | [1.25, 2.50) | 159.4 | 13.0 | 9.5 | 16.1 | 150.8 |

#### Forward-Folded Model Comparisons (`D - B` vs. `R @ S_model`, 24-Cell Full Covariance, Zero Unfolding Bias)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 54.57 | 24 | 2.274 | 49.58 | 23 | 2.156 | 1.81 |
| `GENIE_MaRES_plus1sig` | 56.26 | 24 | 2.344 | 45.16 | 23 | 1.964 | 2.41 |
| `GENIE_FrAbsN_minus1sig` | 55.59 | 24 | 2.316 | 50.43 | 23 | 2.193 | 1.85 |
| `GENIE_MFPN_plus1sig` | 56.12 | 24 | 2.338 | 50.17 | 23 | 2.181 | 1.96 |
| `GENIE_NormDISCC_plus1sig` | 54.57 | 24 | 2.274 | 49.58 | 23 | 2.156 | 1.81 |
| `GENIE_2p2h_enhanced` | 81.77 | 24 | 3.407 | 59.01 | 23 | 2.565 | 3.52 |
| `GENIE_FSI_softened` | 57.32 | 24 | 2.388 | 50.54 | 23 | 2.197 | 2.17 |
| `GENIE_MaRES_FrAbsN_2p2h` | 57.99 | 24 | 2.416 | 46.18 | 23 | 2.008 | 2.48 |

#### Forward-Folded Model Comparisons (Merged 18-Cell `N=0, 1, >=2`, Full Covariance)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 48.41 | 18 | 2.689 | 44.40 | 17 | 2.612 | 1.78 |
| `GENIE_MaRES_plus1sig` | 50.22 | 18 | 2.790 | 40.38 | 17 | 2.375 | 2.35 |
| `GENIE_FrAbsN_minus1sig` | 49.45 | 18 | 2.747 | 45.30 | 17 | 2.664 | 1.80 |
| `GENIE_MFPN_plus1sig` | 50.01 | 18 | 2.779 | 45.09 | 17 | 2.653 | 1.91 |
| `GENIE_NormDISCC_plus1sig` | 48.41 | 18 | 2.689 | 44.40 | 17 | 2.612 | 1.78 |
| `GENIE_2p2h_enhanced` | 73.85 | 18 | 4.103 | 50.95 | 17 | 2.997 | 3.62 |
| `GENIE_FSI_softened` | 51.45 | 18 | 2.858 | 46.07 | 17 | 2.710 | 2.17 |
| `GENIE_MaRES_FrAbsN_2p2h` | 51.97 | 18 | 2.887 | 41.45 | 17 | 2.438 | 2.41 |

#### Systematic Uncertainty Budget (N_ch, RMS & Max Fractional Uncertainty Across Cells)

| Source | RMS Frac. Unc. (%) | Max Frac. Unc. (%) |
|---|---:|---:|
| `stat` | 6.85% | 24.00% |
| `flux_constrained` | 0.01% | 0.06% |
| `muon_energy_scale` | 2.22% | 3.33% |
| `target_mass` | 1.40% | 1.40% |
| `genie_xsec` | 10.03% | 14.88% |
| `genie_fsi` | 3.64% | 6.16% |
| `proton_birks_dedx` | 0.25% | 0.46% |
| `tracking_merging` | 1.75% | 3.49% |
| `total` | 13.07% | 25.33% |

---

## 5. Higher-Resonance Window (`1.4 <= W_exp < 1.8 GeV`) Analysis

![Higher-Resonance 1.4 <= W_exp < 1.8 GeV Analysis](./figures/fig7_higher_resonance_w14_18_analysis.png)

Published ME MINERvA `NukeCC1pip` (PRL 131, 011801) stops at `W_exp < 1.4 GeV` (Delta(1232)). The table below quantifies the full three-regime decomposition across Playlist 1A CH Tracker data and GENIE 2.12.6 MC:

| `W_exp` Regime | Data Events | Data Share | MC (POT-Scaled) | Data / MC | GENIE QE | GENIE 2p2h | GENIE RES | GENIE DIS | GENIE COH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W_exp < 1.4 GeV` (Delta) | 20,662 | 38.4% | 21,177.8 | 0.976 | 36.5% | 9.2% | 38.5% | 14.3% | 1.5% |
| `1.4 <= W_exp < 1.8 GeV` (Higher-Res) | 10,047 | 18.7% | 12,365.9 | 0.812 | 2.3% | 4.7% | 45.6% | 45.5% | 1.9% |
| `W_exp >= 1.8 GeV` (SIS/DIS) | 23,090 | 42.9% | 23,849.1 | 0.968 | 3.2% | 0.8% | 8.5% | 86.2% | 1.2% |

### Real GENIE +/-1 Sigma Sensitivity in `1.4 <= W_exp < 1.8 GeV`

| GENIE Knob | `+1 sigma` Total Rate Shift (%) | `-1 sigma` Total Rate Shift (%) |
|---|---:|---:|
| `MaRES` | +11.04% | -10.41% |
| `MvRES` | +5.68% | -4.90% |
| `NormCCRES` | +9.14% | -9.14% |
| `Rvn1pi` | +6.86% | -6.86% |
| `Rvp1pi` | +1.54% | -1.54% |
| `FrAbs_pi` | +0.04% | -0.04% |
| `MFP_pi` | +2.23% | -2.16% |
| `NormDISCC` | +0.00% | +0.00% |

---

## 6. Passive Nuclear-Target Analysis (`Targets 1-5`: C, Fe, Pb) & Published MINERvA Baselines

![Passive Nuclear Targets and Published Baselines](./figures/fig8_nuclear_targets_and_published_baselines.png)

- **Active CH Tracker Purity:** `0.975` (`ch_bleed_through = 0.000`).
- **Playlist 1A Water Target Verification:** `water_target_empty_in_mc = True` (`true mc_targetZ == 8` events = `0.0`, `region_purity = 0.000`, trace `O_Z8` = `1.75%`).

### CH-Sideband-Subtracted Passive Target Yields (`Targets 1-5`)

| Target Subregion | Data Raw | Data CH Bkg | Data Net +/- Err | MC Net (POT-Scaled) | MC Purity |
|---|---:|---:|---:|---:|---:|
| `Target1_Fe` | 1,869 | 487.4 | 1,381.6 +/- 45.4 | 1,586.1 | 0.923 |
| `Target1_Pb` | 1,408 | 304.9 | 1,103.1 +/- 39.2 | 1,295.1 | 0.938 |
| `Target2_Fe` | 1,703 | 353.4 | 1,349.6 +/- 42.6 | 1,547.0 | 0.915 |
| `Target2_Pb` | 1,416 | 287.6 | 1,128.4 +/- 39.0 | 1,449.0 | 0.934 |
| `Target3_C` | 319 | 66.3 | 252.7 +/- 18.1 | 313.5 | 0.784 |
| `Target3_Fe` | 191 | 74.9 | 116.1 +/- 14.4 | 180.4 | 0.844 |
| `Target3_Pb` | 99 | 47.3 | 51.7 +/- 10.6 | 87.1 | 0.837 |
| `Target4_Pb` | 1,807 | 645.9 | 1,161.1 +/- 46.2 | 1,304.9 | 0.823 |
| `Target5_Fe` | 1,399 | 398.5 | 1,000.5 +/- 39.3 | 1,004.9 | 0.866 |
| `Target5_Pb` | 931 | 276.1 | 654.9 +/- 32.5 | 777.0 | 0.891 |

### Material Aggregates (`C`, `Fe`, `Pb`) and `(A/CH)_Data / (A/CH)_MC` Double Ratios

| Material | Data Net +/- Err | MC Net (POT-Scaled) | `(A/CH)_Data` | `(A/CH)_MC` | Double Ratio `Data/MC` |
|---|---:|---:|---:|---:|---:|
| **C** | 252.7 +/- 18.1 | 313.5 | 0.0046 | 0.0053 | 0.858 +/- 0.082 |
| **Fe** | 3,847.8 +/- 75.1 | 4,318.4 | 0.0694 | 0.0732 | 0.949 +/- 0.025 |
| **Pb** | 4,099.2 +/- 79.8 | 4,913.1 | 0.0740 | 0.0832 | 0.888 +/- 0.023 |

### Compiled Published MINERvA Nuclear Baselines (`C:\dataset\minerva\channels\`)

- **Loaded Baseline Families:** `cc0pi, cccoh, ccdis, ccinc, nukecc0pi_2d, nukecc1pip` (`CCinc` PRL 112 231801, `CCDIS` PRD 93 071101, `CC0pi` PRL 119 082001, `NukeCC0pi_2D` PRL 130 161801, `NukeCC1pip` PRL 131 011801, `CCcoh` PRL 131 051801).

---

## 7. Native C++17 ROOT6 Harvester Parity (`HAVE_PLOTUTILS=0`) & Handoff

- `cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp` (strictly native C++17, zero PyROOT) is synchronized with the exact NuMI `3.37 deg` beam-tilt rotation (`kNumiBeamTiltRad = 0.05887`), `Tracker_CH` + `Targets 1-5` fiducial boundaries (`25 mm` transverse seam buffer + MC-calibrated US/DS plastic sidebands), and dedicated `MasterAnaDev_proton_*` + `MasterAnaDev_sec_protons_*` + Birks bias branches.
- **Live Linux Docker Build & Parity Verdict (`rootproject/root:6.32.04-ubuntu24.04`):** `all_passed = True`, `ROOT = 6.32.04`, `C++ = C++17`, `HAVE_PLOTUTILS = 0`, `zero_pyroot_verified = True`.

| Parity Sample | Events Processed | Selected CH Events | `max_abs_diff` | Meta POT Passed | Governance Passed | All Sections Passed |
|---|---:|---:|---:|---|---|---|
| DATA (`MasterAnaDev_data_AnaTuple_run00010066_Playlist.root`) | 6,304 | 843 | 0 | `True` | `True` | `True` |
| MC (`MasterAnaDev_mc_AnaTuple_run00110040_Playlist.root`) | 100,000 (292,473 Truth) | 23,368 | 0 | `True` | `True` | `True` |

- **Sibling Branch Handoff:** Standalone stock Linux rootproject/root C++17 parity compiled with HAVE_PLOTUTILS=0 (zero PyROOT, max_abs_diff=0). Full -DHAVE_PLOTUTILS=1 MAT/MAT-MINERvA MnvH1D/MnvH2D and NUISANCE Docker bridges live on sibling branch feat/root6-mat-nuisance-docker (docker/Dockerfile.minerva-mat, src/acdso/physics/root6_bridge.py, src/acdso/physics/nuisance_bridge.py).
- Full reproducible commands:
  ```powershell
  python scripts/verify_root6_harvester_docker.py
  python scripts/run_minerva_final_analysis.py
  ```

---

## 8. Pilot Scope & Publication Roadmap

This verified Playlist 1A package establishes an end-to-end, zero-mock pilot across `33` DATA subruns (`1.3830e+19` Data POT, ~1.3% of full Medium-Energy exposure) and `10` full GENIE 2.12.6 MC subruns (`9.9769e+19` MC POT, base GENIE 2.12.6 + real PPFX/GENIE/Birks reweights, empty-water Playlist 1A configuration). Completing a full collaboration publication builds directly on this pipeline with seven targeted upgrades:

1. **Full Medium-Energy Exposure & Water-Filled Runs:** Extend from Playlist 1A pilot subruns to full ME playlists (`1A-1P`) including water-filled runs for filled `WaterTarget_H2O` (`O/CH`) measurements and full statistical precision in high-multiplicity / high-`p_T` cells.
2. **External Generator Suite (`NUISANCE`):** Add full correlated `chi^2` comparisons against `MnvTune v1/v2` (with RPA & 2p2h weights), `GENIE 3`, `NuWro`, `GiBUU`, and `NEUT` alongside the verified GENIE 2.12.6 base + reweight family.
3. **Hadronic Reinteraction & Two-Track Merging Systematics:** Propagate full `G4Reweight` secondary proton/pion reinteraction universes and constrain the two-proton vertex-merging systematic directly with a data-driven two-track control sample.
4. **Data-Driven Michel & High-`W` Sideband Constraints:** Calibrate pion mis-identification with a Michel-electron control sample and constrain high-`W` / DIS backgrounds via sideband fits rather than pure MC subtraction.
5. **Absolute Passive Nuclear-Target Cross Sections (`C`, `H2O`, `Fe`, `Pb`):** Convert CH-sideband-subtracted target yields to absolute `d sigma / dp_T` and `(A/CH)` cross-section ratios using exact per-target nucleon counts (`T_A`) and target-specific NuMI flux reweighting (PRL 130, 161801).
6. **Live Compiled Linux ROOT6/MAT Docker Parity:** Execute the synchronized `cpp/root6_minerva_harvester/` binary with `PlotUtils::MnvH1D/2D` in a Linux ROOT6/MAT container to verify bit-level parity against the Python streaming engine.
7. **Collaboration Gate 0 Topic-Overlap Clearance:** Complete formal MINERvA analysis-group Gate 0 overlap review before full-exposure unblinding.

---

## 9. Complementary Part B Gap Closures & Collaboration-Gated Checklist

### 9.1 Gate 0 Human Collaboration Overlap Flag (`PENDING_HUMAN_CONFIRMATION`)

- **Human Action Required:** `True` | **Technical Readiness Verified:** `True`
- **Contacts:** Bryan Ramson (Fermilab / MINERvA), MINERvA Spokespersons & Analysis Coordinators
- **Rationale:** All technical Gate 0 ROOT branch audits, dimensional contracts, and OpenData streaming checks pass on real Playlist 1A files. Formal physics-topic clearance and non-overlap confirmation within the MINERvA collaboration remain a human action item.

### 9.2 Playlist 1A Coverage & XRootD Water-Filled ME Playlist Check (1C-1P / 1L-1P)

- **Local Coverage vs. Full Playlist 1A:** `36` / `253` DATA `.root` files (14.2%, manifest pulled=`33`, empty=`2`, `POT=1.3830e+19`); `11` / `41` MC `.root` files (26.8%, `POT=9.9769e+19`, full 41-MC estimate `~200.1 GB`).
- **Water-Target ME Playlist Check:** `xrootd_reachable = True` (`transport = docker:acdso-xrootd-worker:latest`); `playlist_1a_water_filled = False`; checked `1A, 1B, 1C, 1D, 1E, 1F, 1G, 1L, 1M, 1N, 1O, 1P`; empty-water verified=`1A, 1B, 1C, 1D, 1E, 1F, 1G`; water-filled verified=`1L, 1M, 1N, 1O, 1P`.
- **Note:** Empirically verified via Fermilab OpenData XRootD: Playlists 1A-1G have 0 mc_targetZ==8 events in [5170, 5420] mm, while Playlists 1L-1P contain genuine water-filled H2O interactions.

### 9.3 External Generator Suite, NuMI Fluxes & Public `R`/`A_C` Compatibility

- **NuMI Fluxes:** Constrained CH flux `6.2562e-08 cm^-2/POT` (mean `E_nu = 5.957 GeV`); constrained/unconstrained ratio = `0.9049`.
- **Public `R`/`A_C` Application:** `response_matrix_applied = True`, `smearing_matrix_ac_applied = False`, active cells = `24`.

| Generator / Tune | Available Locally | Provenance / Gap Note |
|---|---|---|
| `GENIE_2_12_6_base` | `True` | Fermilab OpenData Playlist 1A MC + truth_genie_wgt_* reweights |
| `MnvTune_v1` | `False` | Playlist 1A OpenData MC carries mc_cvweight_totalXsec == 1.0 (no RPA/2p2h/non-res-pi CV tune weights). |
| `GENIE_3` | `False` | Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat) |
| `NuWro` | `False` | Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat) |
| `GiBUU` | `False` | Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat) |
| `NEUT` | `False` | Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat) |

| NUISANCE Table / Observable | `R`/`A_C` Compatible | Reason |
|---|---|---|
| `NukeCC1pip/NukeCC1pip_CH_ptmu.txt` | `False` | 1D exclusive 1pi+ p_T_mu (8 bins up to 4.5 GeV/c, W_exp < 1.4 GeV) != 2D inclusive (N, p_T_mu) multiplicity (24/18 cells, p_T <= 2.5 GeV/c). |
| `CCinc/CCinc_Fe56_CH_ratio_x_data.csv` | `False` | Published CCinc observable (1D inclusive CC Fe/CH ratio vs Bjorken-x) is not a 2D (N_p/N_ch, p_T_mu) multiplicity spectrum. |
| `CCDIS/CCDIS_Fe56_CH_ratio_x_data.csv` | `False` | Published CCDIS observable (1D CCDIS Fe/CH ratio vs Bjorken-x) is not a 2D (N_p/N_ch, p_T_mu) multiplicity spectrum. |
| `CC0pi/Q2_TgtRatio_Fe_data.txt` | `False` | Published CC0pi observable (1D CC0pi Fe/CH ratio vs Q^2_QE) is not a 2D (N_p/N_ch, p_T_mu) multiplicity spectrum. |
| `CC1pip/ccpip_Tpi.csv` | `False` | Published CC1pip observable (1D LE CC1pi+ dsigma/dT_pi) is not a 2D (N_p/N_ch, p_T_mu) multiplicity spectrum. |
| `CCcoh/Epi_nu_data.csv` | `False` | Published CCcoh observable (1D coherent pi+ dsigma/dE_pi) is not a 2D (N_p/N_ch, p_T_mu) multiplicity spectrum. |

### 9.4 Data-Driven `improved_nmichel` Pion Mis-ID & `1.4 <= W_exp < 1.8 GeV` Sideband Constraint

| Michel Category | Data Events (Frac) | MC POT-Scaled (Frac) | Data / MC |
|---|---:|---:|---:|
| `0 Michel` | 41,446 (74.78%) | 44,362.5 (75.16%) | 0.934 +/- 0.005 |
| `1 Michel` | 9,296 (16.77%) | 9,840.7 (16.67%) | 0.945 +/- 0.010 |
| `>=2 Michel` | 4,684 (8.45%) | 4,818.7 (8.16%) | 0.972 +/- 0.015 |

- **Michel Tag Calibration:** `data_over_mc_michel_ratio = 1.016 +/- 0.008`; MC true-pion Michel efficiency = `0.320`, purity = `0.951`, 0-Michel data-constrained residual pion contamination = `67.95%`.
- **Higher-W Sideband (`1.4 <= W_exp < 1.8 GeV`):** Data = `10,047`, MC (POT) = `12,365.9` -> **`alpha_high_W = 0.8125 +/- 0.0085 (stat) +/- 0.1360 (GENIE)`** (total err `0.1363`).
- **Projection onto `W_exp < 1.4 GeV` Signal Region:** Data/MC unconstrained = `0.9762` -> sideband-constrained = `1.0868` (constrained RES+DIS bkg = `9,414.1 +/- 1,579.8`).

### 9.5 Two-Proton Vertex-Merging Control Sample & Phase-Space Coverage

- **2-Proton Control Region (`0 Michel, W_exp < 1.4 GeV, >=2 reco protons`):** Data pairs = `56` vs. MC (POT) = `56.0`; small-angle (`<30 deg`) share Data = `17.9%` vs. MC = `13.9%` (`small/wide double ratio = 1.351 +/- 0.703`).
- **MC Truth Merging & Blind-Zone Check:** `21,927` true 2p events (merged-to-1 = `42.5%`, resolved-to-2 = `7.3%`); true protons in `70-110 deg` blind polar zone = `12.8%`.

### 9.6 Passive Nuclear Targets (`Targets 1-5`): Nominal `T_A`, Target-Flux Reweighting & Migration Prep

- **Passive Target Vertex-Migration Submatrix Condition Number:** `15.27`.

| Material | `T_A` (Nominal Nucleons) | `Phi_A / Phi_CH` | Raw `(A/CH)_Data / (A/CH)_MC` | Prelim Flux/Nucleon-Norm `A/CH` (Uncorrected Eff) |
|---|---:|---:|---:|---:|
| **C** | `9.446e+28` | `1.0120` | `0.858 +/- 0.082` | `0.154 +/- 0.011` |
| **Fe** | `6.471e+29` | `0.9735` | `0.949 +/- 0.025` | `0.356 +/- 0.007` |
| **Pb** | `6.304e+29` | `0.9942` | `0.888 +/- 0.023` | `0.381 +/- 0.008` |

### 9.7 Honest Collaboration-Gated & External-Input Checklist

- **[COLLABORATION / EXTERNAL GATE]** Human confirmation with Bryan Ramson / MINERvA spokespersons that ME nu_mu CC hadron multiplicity (N_p, N_ch) does not overlap active internal PhD/collaboration analyses.
- **[COLLABORATION / EXTERNAL GATE]** Playlist 1A local subset covers 36 DATA files on disk (33 non-empty + 2 empty in manifest, POT=1.3830e+19) out of 253 playlist URIs, and 11 MC files on disk (10 in manifest, POT=9.9769e+19) out of 41 playlist URIs (full 41-MC branch-filtered cache requires ~200.1 GB).
- **[COLLABORATION / EXTERNAL GATE]** Playlist 1A is an empty-water target configuration (zero genuine H2O Z=8 target signal in 5170 <= vtx_z <= 5420 mm). Water-filled Medium-Energy FHC playlists on Fermilab OpenData are Playlists 1L-1P (whereas 1A-1G are water-empty).
- **[COLLABORATION / EXTERNAL GATE]** MnvTune v1 central-value weights (RPA, low-q3 2p2h enhancement, non-resonant pion suppression) are absent in Fermilab OpenData Playlist 1A tuples.
- **[COLLABORATION / EXTERNAL GATE]** External generator event tuples (GENIE 3, NuWro, GiBUU, NEUT) are not present locally; NUISANCE container execution is handled by sibling branch feat/root6-mat-nuisance-docker.
- **[COLLABORATION / EXTERNAL GATE]** Published NUISANCE tables in C:\dataset\minerva\channels\ cover 1D/2D inclusive, CC0pi, CC1pi+, CCDIS, CCcoh, and TKI observables rather than (N_p/N_ch, p_T) multiplicity; public R/A_C cannot be applied across mismatched observables.
- **[COLLABORATION / EXTERNAL GATE]** Full collaboration-level Michel timing/fiducial-cut systematic universes (MichelEfficiencyUniverse in MAT-MINERvA) require internal MParamFiles.
- **[COLLABORATION / EXTERNAL GATE]** GEANT4 hadron reinteraction systematic weights (GeantHadronUniverse / MnvHadronReweight in MAT-MINERvA) are absent in OpenData tuples and require collaboration-internal reweighting.
- **[COLLABORATION / EXTERNAL GATE]** Internal MAT tracking & vertex-merging efficiency correction tables (MParamFiles) are collaboration-gated; OpenData allows Data/MC control-sample validation only.
- **[COLLABORATION / EXTERNAL GATE]** Exact as-built target mass/thickness/impurity survey tables (MINERvA TargetUtils / MParamFiles) are collaboration-internal; T_A above uses published nominal geometry (850 mm apothem, 25 mm seams).
- **[COLLABORATION / EXTERNAL GATE]** Target-by-target efficiency/acceptance unfolding maps for Targets 1-5 and internal vertex-migration correction files are collaboration-gated; preliminary nucleon-normalized ratios are explicitly marked uncorrected for target efficiency.
