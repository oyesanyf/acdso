# MINERvA Medium-Energy $\nu_\mu$ CC Hadron Multiplicity, Higher Resonances ($1.4 \le W_{\exp} < 1.8\text{ GeV}$), and Passive Nuclear Targets (`C`, `H2O`, `Fe`, `Pb`): Full Publication Package

> **Zero Mocks, Strict Fail-Closed Governance, Full Open-Science Reproducibility:** Every histogram, real GEANT4 response matrix, multi-universe systematic covariance, 100k-event multi-generator NUISANCE prediction, water-filled Playlist 1P `H2O` measurement, and C++17 ROOT6/MAT parity check is derived strictly from real Fermilab MINERvA Open Data and live compiled HEP generators.

**Permanent Public Links (`oyesanyf/acdso`):**
- **GitHub Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Compiled APS REVTeX 4.2 Paper (PDF):** [https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf](https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf)
- **GitHub Full-Paper Report:** [https://github.com/oyesanyf/acdso/blob/main/docs/minerva_full_paper/README.md](https://github.com/oyesanyf/acdso/blob/main/docs/minerva_full_paper/README.md)
- **Strict RFC 8259 JSON Results:** [https://github.com/oyesanyf/acdso/blob/main/docs/minerva_full_paper/minerva_full_paper_results.json](https://github.com/oyesanyf/acdso/blob/main/docs/minerva_full_paper/minerva_full_paper_results.json)
- **HEPData YAML/JSON Data Release (`15` tables):** [https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata](https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata)
- **Run Archive & 12-Slide Plain-Language Deck:** [https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_full_paper_2026-12-28](https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_full_paper_2026-12-28)
- **Native C++17 ROOT6/MAT Harvester (Zero PyROOT):** [https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester](https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester)

## Executive Summary

| Metric | Verified Full-Paper Value |
|---|---|
| Expanded Playlist 1A DATA | `238` subruns, `2,791,649` reco entries, `358,725` selected CH Tracker events (`POT_Used = 8.9689e+19`) |
| Expanded Playlist 1A MC | `12` full subruns, `2,236,838` reco / `6,528,315` Truth entries (`POT_Used = 1.1972e+20`, `pot_scale = 0.74919`) |
| Water-Filled Playlist 1P (`H2O`) | `40` DATA + `3` MC subruns (`POT_Used = 4.6758e+19`), `water_target_empty_in_mc = False`, Oxygen `Z=8` purity = `77.0%` (`H2O` `Z=8+1` = `85.7%`) |
| High-Stat Live NUISANCE Suite | `100,000` events/generator on CH (`GENIE 3.04 AR23/G18_10a/G21_11a`, `NuWro 21.09.2`, `NEUT 5`) + `50,000` events/target on `C`, `H2O`, `Fe`, `Pb` |
| Gate 1 Inclusive `d sigma/dp_T` (6-bin) | `NEUT 5` **PASS** (`abs chi2/dof = 1.05`, `shape = 0.96`, `max |pull| = 0.64`); `MnvTune v1 (reweighted)` cuts low-`p_T` `max |pull|` `1.88 -> 1.34` (`abs = 5.15`) |
| Data-Driven Michel & 2p Merging | Proton-sel Michel Data/MC = `1.057 +/- 0.053`; 2p opening-angle `<30/>=30 deg` double ratio = `1.28 +/- 0.28` |
| High-W Sideband & Higher-Res (`1.4-1.8 GeV`) | `alpha_high_W (>1.8 GeV) = 0.977 +/- 0.051` (`>1.9 GeV`: `0.985`); Data = `64,570` events |
| C++17 ROOT6/MAT Parity (`-DHAVE_PLOTUTILS=1`) | `all_exact_parity = True` (`max |Delta| = 0` on Data & MC, `libMAT.so` + `libMAT-MINERvA.so`, zero PyROOT, fail-closed exit code `2`) |
| Gate 0 Collaboration Clearance | Technical Gate 0 `PASS`; formal MINERvA co-spokespersons topic-overlap & authorship clearance explicitly documented as required human step prior to arXiv/journal submission |

---

## 1. Expanded Exposure, Constrained Fluxes & Gate 1 (`GENIE 2.12 base`, `MnvTune v1`, & 5 Live NUISANCE Generators)

![Expanded Exposure and Fluxes](./figures/fig1_exposure_flux_and_enu.png)

![Gate 1 Inclusive Cross Section and 7 Models](./figures/fig2_gate1_inclusive_pt_mnvtune_and_generators.png)

| Model (6-bin Inclusive `d sigma/dp_T`, `0 <= p_T < 2.5 GeV/c`) | Abs `chi^2/dof` | Abs Red. `chi^2` | Shape `chi^2/dof` | Shape Red. `chi^2` | Max `|pull|` |
|---|---:|---:|---:|---:|---:|
| `GENIE_2_12_6_base` | 30.96/6 | 5.159 | 26.28/5 | 5.256 | 1.88 |
| `GENIE_2_12_6_MnvTune_v1_reweighted` | 30.91/6 | 5.151 | 30.11/5 | 6.021 | 1.34 |
| `GENIE_3_AR23` | 160.80/6 | 26.800 | 47.57/5 | 9.515 | 2.51 |
| `GENIE_3_G18_10a` | 126.72/6 | 21.120 | 32.98/5 | 6.597 | 2.58 |
| `GENIE_3_G21_11a` | 168.17/6 | 28.028 | 31.35/5 | 6.270 | 2.53 |
| `NuWro_21_09` | 95.24/6 | 15.874 | 112.15/5 | 22.430 | 1.90 |
| `NEUT_5` | 6.31/6 | 1.052 | 4.82/5 | 0.965 | 0.64 |

---

## 2. Data-Driven Michel Pion Mis-ID Calibration, 2-Proton Merging Control & `T_p` Threshold Study

![Michel Calibration and 2p Merging](./figures/fig3_michel_misid_and_2p_merging_control.png)

![Efficiency PID and Tp Threshold Sensitivity](./figures/fig4_efficiency_pid_and_tp_threshold_sensitivity.png)

---

## 3. Real GEANT4 Response, Public Wiener-SVD `A_C`, Multiplicity Spectra & Augmented Systematic Budget

![GEANT4 Response and Wiener-SVD A_C](./figures/fig5_geant4_response_and_wiener_ac.png)

![Proton Multiplicity 7-Model Comparison](./figures/fig6_np_multiplicity_and_6gen_comparison.png)

![Charged-Hadron Multiplicity and Systematic Budget](./figures/fig7_nch_multiplicity_and_systematic_budget.png)

| Model (Forward-Folded Full Augmented Cov.) | `N_p` 24c Abs | `N_p` 24c Shape | `N_p` 18c Abs | `N_ch` 24c Abs | `N_ch` 24c Shape | `N_ch` 18c Abs |
|---|---:|---:|---:|---:|---:|---:|
| `GENIE_2_12_6_base` | 1.91 | 1.53 | 2.20 | 3.87 | 2.90 | 4.64 |
| `GENIE_2_12_6_MnvTune_v1_reweighted` | 1.86 | 1.70 | 2.08 | 7.65 | 5.17 | 8.98 |
| `GENIE_3_AR23` | 3.17 | 2.35 | 3.85 | 5.56 | 5.49 | 6.60 |
| `GENIE_3_G18_10a` | 2.68 | 1.98 | 3.23 | 5.25 | 4.97 | 6.14 |
| `GENIE_3_G21_11a` | 2.22 | 1.65 | 2.48 | 5.15 | 4.38 | 5.81 |
| `NuWro_21_09` | 5.13 | 5.10 | 6.41 | 13.17 | 17.78 | 13.96 |
| `NEUT_5` | 1.53 | 1.33 | 1.56 | 3.32 | 3.62 | 2.82 |

---

## 4. Higher-Resonance Window (`1.4 <= W_exp < 1.8 GeV`) with High-`W` Sideband Constraint

![Higher-Resonance Sideband Analysis](./figures/fig8_higher_resonance_w14_18_sideband.png)

---

## 5. Absolute Passive Nuclear-Target Cross Sections (`C`, `H2O`, `Fe`, `Pb`) & `(A/CH)` Ratios

![Passive Nuclear Targets Absolute Cross Sections and Ratios](./figures/fig9_nuclear_targets_xsec_and_a_ch_ratios.png)

| Target | Playlist | Data Net Yield | Integrated `sigma_A` (`10^-38 cm^2/nuc`) | Data `(A/CH)` | GENIE 2.12 `(A/CH)` | GENIE 3 AR23 `(A/CH)` | NuWro 21.09 `(A/CH)` | NEUT 5 `(A/CH)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `C` | 1A | 1,596 +/- 46 | 2.851 +/- 0.157 | 0.962 +/- 0.042 | 1.102 | 1.032 | 1.032 | 1.041 |
| `H2O` | 1P (Water) | 1,916 +/- 46 | 3.163 +/- 0.168 | 1.024 +/- 0.042 | 1.025 | 0.971 | 0.977 | 0.983 |
| `Fe` | 1A | 27,118 +/- 184 | 2.713 +/- 0.129 | 0.915 +/- 0.030 | 0.922 | 1.040 | 1.041 | 1.049 |
| `Pb` | 1A | 29,715 +/- 193 | 2.769 +/- 0.132 | 0.934 +/- 0.031 | 0.999 | -- | 1.099 | -- |

---

## 6. Live C++17 ROOT6/MAT Parity (`-DHAVE_PLOTUTILS=1`, Zero PyROOT) & Published `nuiscomp` Channels

![C++17 ROOT6/MAT Parity and NUISANCE Benchmarks](./figures/fig10_root6_mat_cpp_parity_and_nuiscomp.png)

## 7. Governance & Collaboration Gate 0 Transparency

Formal MINERvA co-spokespersons Gate 0 topic-overlap and authorship clearance is explicitly documented as a required human step prior to arXiv or journal submission. All code, HEPData YAML/JSON tables, LaTeX source, and compiled publication PDF are openly auditable at [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso).
