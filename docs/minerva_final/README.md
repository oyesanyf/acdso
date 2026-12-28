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
| Frozen MC Thresholds | `T_p >= 150.0 MeV`, `T_pi >= 150.0 MeV`, frozen Pass-1 cal cut `MasterAnaDev_proton_score1 >= 0.23` (full-MC diagnostic opt `0.18` on flat `0.15-0.25` plateau), blind polar zone `70-110 deg` |
| Gate 0 (Branch & Unit Audit) | `PASS` |
| Gate 1 (Inclusive `d sigma/dp_T`) | `FAIL` (`abs chi2/dof = 2.723`, `shape chi2/dof = 3.463`) |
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

- **Gate 1 Inclusive `d sigma / dp_T` (Full Systematic Covariance: Stat + MC Stat + 3.3% Constrained PPFX Flux + +/-1% Muon Scale + 1.4% Mass + Real GENIE XSec/FSI):** `FAIL` (`abs chi2/dof = 2.723`, `shape chi2/dof = 3.463`). Data sits 15-25% below untuned GENIE 2.12.6 base at low p_T < 0.25 GeV/c (the textbook low-Q^2 RPA nuclear screening effect absent in unweighted GENIE 2.12.6 base), while agreeing within < 1 sigma across p_T >= 0.25 GeV/c.
- **Orthogonal Exclusive `NukeCC1pip` Cross-Check (`W_exp < 1.4 GeV`, Michel-tagged):** Data=`3,600` events; `abs chi2/dof = 13369.00`, `shape chi2/dof = 482.40`.

---

## 3. Pre-Unblinding MC Calibration: 2D Efficiency Maps, PID Optimization & Two-Proton Merging

![2D Efficiency, PID Optimization, and Two-Proton Vertex Merging](./figures/fig4_efficiency_maps_pid_and_2p_merging.png)

- **Frozen Kinematic Thresholds:** `T_p >= 150.0 MeV`, `T_pi >= 150.0 MeV`, polar blind zone `70-110 deg`.
- **Proton Score Cut Calibration vs. Full-MC Diagnostic (`MasterAnaDev_proton_score1`):** The **frozen Pass-1 pre-unblinding calibration cut** applied throughout production event selection is `MasterAnaDev_proton_score1 >= 0.23` (frozen on the calibration subruns prior to full production and held fixed to prevent post-hoc tuning). The **full-sample post-freeze diagnostic optimum** across all `10` MC subruns is `0.18` (efficiency `0.719`, purity `0.530`, `eff * purity = 0.381`), sitting on a flat `eff * purity` plateau across `0.15-0.25` (both vertical markers are shown in Fig. 4).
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
- **PPFX Unconstrained RMS (Reference):** `8.65%` (constrained to `3.3%` ME NuMI nu-e scattering flux uncertainty in total covariance)

| Multiplicity Slice (24-cell) | Mean Diagonal | Min Diagonal | Mean Efficiency |
|---|---:|---:|---:|
| `N_p = 0` | 0.687 | 0.605 | 0.684 |
| `N_p = 1` | 0.312 | 0.209 | 0.663 |
| `N_p = 2` | 0.061 | 0.050 | 0.641 |
| `N_p = >=3` | 0.009 | 0.000 | 0.600 |

- **Fail-Closed Blinding Verdict:** Unfolding stays strictly **BLINDED** (`VERIFIED FAIL-CLOSED: Refusing to unblind data multiplicity cross section until Gates 0, 1, and 2 ALL pass. Blocking gates: gate1: FAILED (inclusive reduced chi2=2.723 exceeds threshold 2.000); gate2: FAILED (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.000; unfolding remains blinded.).`). Published complete background-subtracted folded spectrum (`D - B`) + public real GEANT4 24x24 & 18x18 response matrices + efficiency + full multi-universe covariance.

#### Background-Subtracted Folded Spectrum (`D - B`, 24-Cell Reco Space)

| Cell | Multiplicity | `p_T` (GeV/c) | Data `D - B` | Stat | Syst | Total | Forward-Folded GENIE 2.12 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `0` | [0.00, 0.25) | 2,995.5 | 56.0 | 382.7 | 386.8 | 3,617.4 |
| 1 | `0` | [0.25, 0.40) | 5,492.3 | 75.2 | 667.8 | 672.0 | 6,180.7 |
| 2 | `0` | [0.40, 0.55) | 7,231.8 | 86.3 | 883.3 | 887.6 | 7,680.7 |
| 3 | `0` | [0.55, 0.85) | 12,302.8 | 112.8 | 1,654.0 | 1,657.8 | 12,944.5 |
| 4 | `0` | [0.85, 1.25) | 7,750.9 | 90.0 | 1,129.0 | 1,132.6 | 7,771.3 |
| 5 | `0` | [1.25, 2.50) | 3,419.6 | 62.3 | 372.9 | 378.0 | 3,385.6 |
| 6 | `1` | [0.00, 0.25) | 521.8 | 23.6 | 88.5 | 91.6 | 679.0 |
| 7 | `1` | [0.25, 0.40) | 1,219.6 | 35.5 | 187.7 | 191.0 | 1,486.6 |
| 8 | `1` | [0.40, 0.55) | 2,120.2 | 46.6 | 316.9 | 320.3 | 2,464.4 |
| 9 | `1` | [0.55, 0.85) | 4,697.0 | 69.2 | 698.6 | 702.0 | 5,113.3 |
| 10 | `1` | [0.85, 1.25) | 2,901.9 | 54.5 | 418.3 | 421.8 | 2,873.7 |
| 11 | `1` | [1.25, 2.50) | 1,237.7 | 36.4 | 127.1 | 132.2 | 1,201.6 |
| 12 | `2` | [0.00, 0.25) | 24.6 | 5.2 | 3.7 | 6.4 | 29.6 |
| 13 | `2` | [0.25, 0.40) | 49.3 | 7.2 | 10.4 | 12.6 | 71.6 |
| 14 | `2` | [0.40, 0.55) | 109.2 | 10.5 | 17.7 | 20.6 | 128.3 |
| 15 | `2` | [0.55, 0.85) | 267.3 | 16.5 | 47.0 | 49.8 | 308.1 |
| 16 | `2` | [0.85, 1.25) | 224.8 | 15.2 | 35.5 | 38.6 | 222.5 |
| 17 | `2` | [1.25, 2.50) | 134.2 | 11.9 | 16.2 | 20.1 | 118.0 |
| 18 | `>=3` | [0.00, 0.25) | 1.0 | 1.0 | 0.2 | 1.0 | 0.8 |
| 19 | `>=3` | [0.25, 0.40) | 2.0 | 1.4 | 0.5 | 1.5 | 2.7 |
| 20 | `>=3` | [0.40, 0.55) | 4.0 | 2.0 | 1.2 | 2.3 | 4.2 |
| 21 | `>=3` | [0.55, 0.85) | 6.0 | 2.4 | 2.5 | 3.5 | 11.2 |
| 22 | `>=3` | [0.85, 1.25) | 9.0 | 3.0 | 2.6 | 4.0 | 9.9 |
| 23 | `>=3` | [1.25, 2.50) | 8.2 | 3.0 | 1.5 | 3.4 | 6.7 |

#### Forward-Folded Model Comparisons (`D - B` vs. `R @ S_model`, 24-Cell Full Covariance, Zero Unfolding Bias)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 18.70 | 24 | 0.779 | 17.42 | 23 | 0.757 | 1.77 |
| `GENIE_MaRES_plus1sig` | 18.31 | 24 | 0.763 | 14.23 | 23 | 0.619 | 1.99 |
| `GENIE_FrAbsN_minus1sig` | 19.64 | 24 | 0.818 | 18.29 | 23 | 0.795 | 1.82 |
| `GENIE_MFPN_plus1sig` | 20.03 | 24 | 0.835 | 18.27 | 23 | 0.794 | 1.93 |
| `GENIE_NormDISCC_plus1sig` | 18.70 | 24 | 0.779 | 17.42 | 23 | 0.757 | 1.77 |
| `GENIE_2p2h_enhanced` | 20.39 | 24 | 0.850 | 19.54 | 23 | 0.850 | 2.21 |
| `GENIE_FSI_softened` | 19.55 | 24 | 0.815 | 17.22 | 23 | 0.749 | 2.08 |
| `GENIE_MaRES_FrAbsN_2p2h` | 20.01 | 24 | 0.834 | 15.47 | 23 | 0.673 | 2.13 |

#### Forward-Folded Model Comparisons (Merged 18-Cell `N=0, 1, >=2`, Full Covariance)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 16.52 | 18 | 0.918 | 15.38 | 17 | 0.905 | 1.76 |
| `GENIE_MaRES_plus1sig` | 15.87 | 18 | 0.882 | 12.24 | 17 | 0.720 | 1.98 |
| `GENIE_FrAbsN_minus1sig` | 17.45 | 18 | 0.969 | 16.25 | 17 | 0.956 | 1.81 |
| `GENIE_MFPN_plus1sig` | 17.82 | 18 | 0.990 | 16.25 | 17 | 0.956 | 1.93 |
| `GENIE_NormDISCC_plus1sig` | 16.52 | 18 | 0.918 | 15.38 | 17 | 0.905 | 1.76 |
| `GENIE_2p2h_enhanced` | 18.21 | 18 | 1.011 | 17.44 | 17 | 1.026 | 2.20 |
| `GENIE_FSI_softened` | 17.30 | 18 | 0.961 | 15.19 | 17 | 0.893 | 2.08 |
| `GENIE_MaRES_FrAbsN_2p2h` | 17.57 | 18 | 0.976 | 13.50 | 17 | 0.794 | 2.13 |

#### Systematic Uncertainty Budget (N_p, RMS & Max Fractional Uncertainty Across Cells)

| Source | RMS Frac. Unc. (%) | Max Frac. Unc. (%) |
|---|---:|---:|
| `stat` | 30.69% | 100.00% |
| `flux_constrained` | 3.30% | 5.65% |
| `muon_energy_scale` | 2.94% | 8.16% |
| `target_mass` | 1.40% | 1.40% |
| `genie_xsec` | 11.04% | 14.61% |
| `genie_fsi` | 9.56% | 24.85% |
| `proton_birks_dedx` | 11.31% | 29.90% |
| `tracking_merging` | 1.13% | 2.40% |
| `total` | 36.14% | 101.74% |

### N_ch Channel (`folded_spectrum_with_public_response_fallback`)

- **Gate 2 Verdict:** `FAIL` — Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.046; unfolding remains blinded.
- **24-cell Response Stability:** `min_diag = 0.046`, `condition_number = 215.87`, `recommended_action = fallback_folded_spectrum_with_public_response`
- **18-cell Merged Evaluation (`N >= 3 -> N >= 2`):** `passed = False`, `min_diag = 0.192`, `condition_number = 32.05`
- **Two-Tree Efficiency Contract (24-cell):** valid=`True`, min=`0.484`, max=`0.890`
- **PPFX Unconstrained RMS (Reference):** `7.73%` (constrained to `3.3%` ME NuMI nu-e scattering flux uncertainty in total covariance)

| Multiplicity Slice (24-cell) | Mean Diagonal | Min Diagonal | Mean Efficiency |
|---|---:|---:|---:|
| `N_ch = 0` | 0.603 | 0.420 | 0.714 |
| `N_ch = 1` | 0.438 | 0.370 | 0.681 |
| `N_ch = 2` | 0.165 | 0.146 | 0.643 |
| `N_ch = >=3` | 0.056 | 0.046 | 0.571 |

- **Fail-Closed Blinding Verdict:** Unfolding stays strictly **BLINDED** (`VERIFIED FAIL-CLOSED: Refusing to unblind data multiplicity cross section until Gates 0, 1, and 2 ALL pass. Blocking gates: gate1: FAILED (inclusive reduced chi2=2.723 exceeds threshold 2.000); gate2: FAILED (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.046; unfolding remains blinded.).`). Published complete background-subtracted folded spectrum (`D - B`) + public real GEANT4 24x24 & 18x18 response matrices + efficiency + full multi-universe covariance.

#### Background-Subtracted Folded Spectrum (`D - B`, 24-Cell Reco Space)

| Cell | Multiplicity | `p_T` (GeV/c) | Data `D - B` | Stat | Syst | Total | Forward-Folded GENIE 2.12 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `0` | [0.00, 0.25) | 2,188.1 | 47.6 | 297.3 | 301.1 | 2,703.9 |
| 1 | `0` | [0.25, 0.40) | 3,965.2 | 63.8 | 513.8 | 517.8 | 4,412.6 |
| 2 | `0` | [0.40, 0.55) | 4,976.2 | 71.5 | 625.9 | 630.0 | 5,000.0 |
| 3 | `0` | [0.55, 0.85) | 7,258.1 | 86.8 | 1,029.5 | 1,033.2 | 7,336.2 |
| 4 | `0` | [0.85, 1.25) | 3,999.0 | 65.0 | 621.6 | 625.0 | 3,903.2 |
| 5 | `0` | [1.25, 2.50) | 1,745.7 | 45.4 | 192.7 | 198.0 | 1,673.8 |
| 6 | `1` | [0.00, 0.25) | 1,145.7 | 34.9 | 172.9 | 176.3 | 1,420.3 |
| 7 | `1` | [0.25, 0.40) | 2,315.3 | 48.9 | 335.2 | 338.7 | 2,767.7 |
| 8 | `1` | [0.40, 0.55) | 3,618.5 | 61.0 | 532.4 | 535.9 | 4,257.0 |
| 9 | `1` | [0.55, 0.85) | 7,963.5 | 90.3 | 1,149.2 | 1,152.8 | 8,656.9 |
| 10 | `1` | [0.85, 1.25) | 5,175.4 | 73.0 | 769.6 | 773.1 | 5,256.2 |
| 11 | `1` | [1.25, 2.50) | 2,090.4 | 47.6 | 236.5 | 241.3 | 2,156.0 |
| 12 | `2` | [0.00, 0.25) | 189.9 | 14.5 | 17.0 | 22.3 | 177.7 |
| 13 | `2` | [0.25, 0.40) | 415.3 | 20.7 | 43.2 | 48.0 | 492.7 |
| 14 | `2` | [0.40, 0.55) | 749.6 | 27.7 | 78.5 | 83.3 | 891.6 |
| 15 | `2` | [0.55, 0.85) | 1,755.7 | 42.4 | 197.1 | 201.6 | 2,081.3 |
| 16 | `2` | [0.85, 1.25) | 1,466.3 | 38.7 | 165.4 | 169.9 | 1,478.0 |
| 17 | `2` | [1.25, 2.50) | 804.2 | 29.2 | 64.6 | 70.9 | 731.4 |
| 18 | `>=3` | [0.00, 0.25) | 19.2 | 4.6 | 1.8 | 4.9 | 24.9 |
| 19 | `>=3` | [0.25, 0.40) | 67.4 | 8.3 | 4.7 | 9.5 | 68.7 |
| 20 | `>=3` | [0.40, 0.55) | 120.9 | 11.2 | 9.3 | 14.5 | 129.2 |
| 21 | `>=3` | [0.55, 0.85) | 295.9 | 17.4 | 20.5 | 26.9 | 302.9 |
| 22 | `>=3` | [0.85, 1.25) | 245.9 | 15.8 | 17.0 | 23.2 | 240.0 |
| 23 | `>=3` | [1.25, 2.50) | 159.4 | 13.0 | 10.8 | 16.9 | 150.8 |

#### Forward-Folded Model Comparisons (`D - B` vs. `R @ S_model`, 24-Cell Full Covariance, Zero Unfolding Bias)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 53.70 | 24 | 2.237 | 47.02 | 23 | 2.044 | 1.71 |
| `GENIE_MaRES_plus1sig` | 54.43 | 24 | 2.268 | 42.81 | 23 | 1.861 | 2.29 |
| `GENIE_FrAbsN_minus1sig` | 54.75 | 24 | 2.281 | 47.84 | 23 | 2.080 | 1.74 |
| `GENIE_MFPN_plus1sig` | 55.15 | 24 | 2.298 | 47.58 | 23 | 2.069 | 1.85 |
| `GENIE_NormDISCC_plus1sig` | 53.70 | 24 | 2.237 | 47.02 | 23 | 2.044 | 1.71 |
| `GENIE_2p2h_enhanced` | 72.53 | 24 | 3.022 | 56.07 | 23 | 2.438 | 3.32 |
| `GENIE_FSI_softened` | 57.04 | 24 | 2.377 | 48.04 | 23 | 2.089 | 2.09 |
| `GENIE_MaRES_FrAbsN_2p2h` | 56.07 | 24 | 2.336 | 43.79 | 23 | 1.904 | 2.35 |

#### Forward-Folded Model Comparisons (Merged 18-Cell `N=0, 1, >=2`, Full Covariance)

| Model | Abs `chi^2` | dof | Abs `chi^2/dof` | Shape `chi^2` | Shape dof | Shape `chi^2/dof` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_base` | 47.59 | 18 | 2.644 | 42.48 | 17 | 2.499 | 1.71 |
| `GENIE_MaRES_plus1sig` | 48.54 | 18 | 2.696 | 38.62 | 17 | 2.272 | 2.21 |
| `GENIE_FrAbsN_minus1sig` | 48.66 | 18 | 2.703 | 43.35 | 17 | 2.550 | 1.70 |
| `GENIE_MFPN_plus1sig` | 49.10 | 18 | 2.728 | 43.15 | 17 | 2.538 | 1.82 |
| `GENIE_NormDISCC_plus1sig` | 47.59 | 18 | 2.644 | 42.48 | 17 | 2.499 | 1.71 |
| `GENIE_2p2h_enhanced` | 65.16 | 18 | 3.620 | 48.80 | 17 | 2.871 | 3.40 |
| `GENIE_FSI_softened` | 51.15 | 18 | 2.842 | 44.15 | 17 | 2.597 | 2.09 |
| `GENIE_MaRES_FrAbsN_2p2h` | 50.21 | 18 | 2.790 | 39.65 | 17 | 2.333 | 2.27 |

#### Systematic Uncertainty Budget (N_ch, RMS & Max Fractional Uncertainty Across Cells)

| Source | RMS Frac. Unc. (%) | Max Frac. Unc. (%) |
|---|---:|---:|
| `stat` | 6.85% | 24.00% |
| `flux_constrained` | 3.30% | 4.38% |
| `muon_energy_scale` | 2.22% | 3.33% |
| `target_mass` | 1.40% | 1.40% |
| `genie_xsec` | 10.03% | 14.88% |
| `genie_fsi` | 3.64% | 6.16% |
| `proton_birks_dedx` | 0.25% | 0.46% |
| `tracking_merging` | 1.75% | 3.49% |
| `total` | 13.48% | 25.71% |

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
- **Playlist 1A Water Target Verification:** `water_target_empty_in_mc = True` (`region_purity = 0.000`, trace `mc_targetZ == 8` = `14.5` events = `1.75%` of tank-region events from tank walls/epoxy).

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

## 7. Native C++17 ROOT6 Harvester Parity & Reproducibility

- `cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp` (zero PyROOT) is synchronized with the exact NuMI `3.37 deg` beam-tilt rotation (`kNumiBeamTiltRad = 0.05887`), `Tracker_CH` + `Targets 1-5` fiducial boundaries (`25 mm` transverse seam buffer + MC-calibrated US/DS plastic sidebands), and dedicated `MasterAnaDev_proton_*` + `MasterAnaDev_sec_protons_*` + Birks bias branches.
- Full reproducible command:
  ```powershell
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
