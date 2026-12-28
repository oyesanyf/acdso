# CERN ROOT6 + MAT/MAT-MINERvA + NUISANCE/GENIE/NuWro/NEUT Docker Bridge Verification Report

- **Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Timestamp (UTC):** `2026-12-28T22:43:23.918119+00:00`
- **Zero-Mock Invariant:** Every number below comes from live compiled C++17 CERN ROOT6 + official `MinervaExpt/MAT` + `MinervaExpt/MAT-MINERvA` execution on real Fermilab Playlist 1A Data/MC AnaTuples and live NUISANCE (`nuiscomp`, `nuisflat`) + GENIE 3.04.00 / NuWro 21.09.2 / NEUT event generation folded against `MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root` (`flux_ch;1`). **ZERO PyROOT, ZERO mocks.**

## 1. Containerized HEP Toolchain & Provenance

| Image | Image ID | Base Image | Core Framework / Git SHA | Key Linked Libraries / Generators |
| :--- | :--- | :--- | :--- | :--- |
| `acdso-minerva-mat:latest` | `sha256:e02af67adcf8` | `rootproject/root:6.32.04-ubuntu24.04` | ROOT `6.32.04`, `MAT` `5d066e7a87`, `MAT-MINERvA` `5bf46c535a` | `HAVE_PLOTUTILS=1`, `libMAT.so` (`linked=True`), `libMAT-MINERvA.so` (`linked=True`), `pyroot_used=False` |
| `acdso-nuisance-gen:latest` | `sha256:813b04fbf8f4` | `nuisancemc/nuisance:Q2-2024` | NUISANCE `Fitter Version Tag: v2r8` (`f218ea40ce`), ROOT `6.30.04` | GENIE `3_04_00` (`AR23_20i_00_000, G1802a00000, G18_10a_02_11b, G21_11a_00_000`), NuWro `21.09.2`, NEUT |

### Fail-Closed Blinding Verification (Compiled C++17 Binary Inside Docker)

- **Command probed:** `--input MasterAnaDev_data_AnaTuple_run00010066_Playlist.root --unblind-multiplicity` *(without `--gates-verified`)*
- **Exit Code:** `2` (expected `2`), **`BLINDING_VIOLATION` emitted:** `True`, **Output files suppressed:** `True` -> **PASS**

## 2. Compiled C++17 ROOT6/MAT vs. ACDSO Python Exact Parity (Real Playlist 1A Data & MC)

Native `PlotUtils::MnvH1D` & `PlotUtils::MnvH2D` objects written by the compiled C++17 binary: `mnv_pt_inclusive, mnv_enu_reco, mnv_recoil_e, mnv_w_exp, mnv_response_24x24, mnv_enu_migration, mnv_target_bleedthrough`.

| Dataset | Input Staging | Total Events | Selected Events (Tracker CH) | `POT_Used` Parity | Cutflow Max `|Delta|` | 15-Region Census Max `|Delta|` | Inclusive `p_T` Max `|Delta|` | `E_nu_reco` Max `|Delta|` | `E_recoil` Max `|Delta|` | Overall Parity |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Playlist 1A DATA (`run00010066`) | `native_TTree_direct_ro` | 6,304 | 843 | EXACT (`2.0498e+17`) | `0` | `0` | `0` | `0` | `0` | **PASS (100% EXACT)** |
| Playlist 1A MC (`run00110040`) | `RNTuple_to_TTree_lossless` | 100,000 | 23,368 | EXACT (`5.3644e+18`) | `0` | `0` | `0` | `0` | `0` | **PASS (100% EXACT)** |

![C++17 ROOT6/MAT vs Python Parity](figures/fig1_cpp_vs_python_parity.png)

## 3. Live Multi-Generator Truth Predictions Folded Against Constrained ME NuMI Flux

- **Flux file:** `C:\dataset\minerva\flux\MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root` (`flux_ch;1`)
- **Integrated flux:** `6.256194e-08 nu / cm^2 / POT`, mean energy `5.957 GeV`, peak `5.850 GeV`
- **Uniform-bin flux parity for rate-sampling generators:** `NuWro_21_09` and `NEUT_5` receive a lossless `0.1 GeV` uniform-bin projection of `flux_ch;1` (preserving exact integrated flux and `<E_nu>` to machine precision) so `TH1::GetRandom()` energy sampling and `Integral("width")` cross-section normalization agree identically across all 5 generators.

| Generator Model | Tune / Physics | Events Generated | Inclusive $\sigma$ ($10^{-38}$ cm$^2$/nuc) | Selected CC $\sigma$ ($10^{-38}$ cm$^2$/nuc) | QE (%) | 2p2h (%) | RES (%) | DIS (%) | $N_p=0$ (%) | $N_p=1$ (%) | $N_p\ge 2$ (%) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GENIE_2_12_6_Playlist1A` | `GENIE_2_12_6_base_GEANT4` | 65,608 | 3.2524 | 3.2524 | 15.8 | 4.9 | 28.1 | 49.7 | 46.7 | 46.2 | 7.1 |
| `GENIE_3_AR23` | `AR23_20i_00_000` | 15,000 | 5.0776 | 2.4098 | 12.0 | 5.2 | 27.5 | 54.2 | 44.4 | 49.0 | 6.6 |
| `GENIE_3_G18_10a` | `G18_10a_02_11b` | 15,000 | 5.0506 | 2.4216 | 12.6 | 4.1 | 27.1 | 55.3 | 43.8 | 49.4 | 6.8 |
| `GENIE_3_G21_11a` | `G21_11a_00_000` | 15,000 | 5.2923 | 2.5957 | 13.6 | 5.0 | 34.2 | 46.4 | 44.4 | 49.5 | 6.1 |
| `NuWro_21_09` | `NuWro_21.09.2_LFG_MEC_CH` | 15,000 | 5.3624 | 2.5800 | 14.1 | 4.2 | 32.0 | 48.7 | 43.0 | 53.0 | 4.0 |
| `NEUT_5` | `NEUT_5_LFG_Nieves2p2h_CH` | 15,000 | 5.8042 | 2.8096 | 14.4 | 3.6 | 26.5 | 54.8 | 39.3 | 54.5 | 6.2 |

![Multi-Generator Inclusive pT and Interaction Channels](figures/fig2_multi_generator_inclusive_pt_and_modes.png)

## 4. Real GEANT4 24x24 Response Folding & Wiener-SVD $A_C$ Correlated $\chi^2$ Comparison

All 5 live NUISANCE generators + Playlist 1A GENIE 2.12.6 truth predictions are forward-folded through the real GEANT4 24x24 `(N_p, p_T)` response matrix exported by `minerva_multiplicity_harvester` on `MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root`, and compared in unfolded cross-section space via Wiener-SVD additional smearing matrix $A_C$ (`m_reg = A_C @ m_true`) with full absolute and Peelle-free shape-only covariance (`correlated_chi2_summary`).

| Rank | Generator | Folded Reco Events (at `run00010066` POT) | Absolute $\chi^2 / \mathrm{ndf}$ (Wiener-SVD $A_C$) | Abs Reduced $\chi^2$ | Shape-Only $\chi^2 / \mathrm{ndf}$ | Shape Reduced $\chi^2$ | Max $|\mathrm{Pull}|$ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `GENIE_2_12_6_Playlist1A` | 863.5 | 0.00 / 24 | 0.000 | 0.00 / 23 | 0.000 | 0.00 |
| 2 | `NuWro_21_09` | 679.2 | 97.98 / 24 | 4.083 | 134.47 / 23 | 5.846 | 5.52 |
| 3 | `GENIE_3_G21_11a` | 683.2 | 109.87 / 24 | 4.578 | 143.47 / 23 | 6.238 | 5.19 |
| 4 | `GENIE_3_AR23` | 631.8 | 120.43 / 24 | 5.018 | 167.57 / 23 | 7.286 | 5.53 |
| 5 | `GENIE_3_G18_10a` | 635.1 | 143.88 / 24 | 5.995 | 207.72 / 23 | 9.031 | 6.11 |
| 6 | `NEUT_5` | 726.6 | 350.95 / 24 | 14.623 | 492.50 / 23 | 21.413 | 5.16 |

![24-Cell Multi-Generator Wiener-SVD A_C Comparison](figures/fig3_multi_generator_24cell_wiener_ac.png)

## 5. Published MINERvA ME (`NukeCC1pip`) & Live NUISANCE `nuiscomp` Channel Comparisons

### 5a. Apples-to-Apples Medium-Energy Published Channel: `NukeCC1pip_CH_ptmu` (PRL 131, 011801, $W < 1.4\text{ GeV}$, Full Covariance)

| Rank | Generator (ME `flux_ch;1`) | Abs $\chi^2 / \mathrm{ndf}$ | Abs Reduced $\chi^2$ | Shape $\chi^2 / \mathrm{ndf}$ | Shape Reduced $\chi^2$ | Max $|\mathrm{Pull}|$ |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | `NuWro_21_09` | 60.20 / 8 | 7.524 | 89.65 / 7 | 12.808 | 3.23 |
| 2 | `GENIE_3_G21_11a` | 84.81 / 8 | 10.601 | 105.54 / 7 | 15.077 | 4.98 |
| 3 | `GENIE_3_AR23` | 105.07 / 8 | 13.134 | 146.75 / 7 | 20.964 | 7.47 |
| 4 | `GENIE_3_G18_10a` | 113.22 / 8 | 14.152 | 207.12 / 7 | 29.588 | 7.52 |
| 5 | `NEUT_5` | 163.51 / 8 | 20.438 | 222.83 / 7 | 31.832 | 5.00 |

### 5b. Live NUISANCE `nuiscomp` Published Channels (Unit-Aligned Full Covariance vs. Official `likelihood_hist`)

*Note:* `MINERvA_CC0pi_XSec_1Dpt_nu` and `MINERvA_CC1pip_XSec_1Dpmu_nu_2017` in NUISANCE Q2-2024 are MINERvA Low-Energy (LE, $\langle E_\nu \rangle \approx 3.5\text{ GeV}$) releases compared here against ME-flux ($\langle E_\nu \rangle \approx 5.96\text{ GeV}$) inputs to verify end-to-end `nuiscomp` execution and exact `*_COV` (`10^{-76}` unit-aligned) vs. `likelihood_hist` numerical agreement.

| Published MINERvA Channel | Generator | Bins | ACDSO Abs $\chi^2 / \mathrm{ndf}$ | NUISANCE `likelihood_hist` $\chi^2$ | Shape $\chi^2 / \mathrm{ndf}$ | Covariance Source |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `MINERvA_CC0pi_XSec_1Dpt_nu` | `GENIE_3_AR23` | 13 | 396.53 / 13 | 396.53 | 356.93 / 12 | `nuiscomp_full_covariance` |
| `MINERvA_CC0pi_XSec_1Dpt_nu` | `GENIE_3_G18_10a` | 13 | 269.77 / 13 | 269.77 | 249.77 / 12 | `nuiscomp_full_covariance` |
| `MINERvA_CC0pi_XSec_1Dpt_nu` | `GENIE_3_G21_11a` | 13 | 687.85 / 13 | 687.85 | 435.20 / 12 | `nuiscomp_full_covariance` |
| `MINERvA_CC0pi_XSec_1Dpt_nu` | `NuWro_21_09` | 13 | 351.96 / 13 | 351.96 | 261.58 / 12 | `nuiscomp_full_covariance` |
| `MINERvA_CC0pi_XSec_1Dpt_nu` | `NEUT_5` | 13 | 519.96 / 13 | 519.96 | 295.68 / 12 | `nuiscomp_full_covariance` |
| `MINERvA_CC1pip_XSec_1Dpmu_nu_2017` | `GENIE_3_AR23` | 8 | 2126.71 / 8 | 2126.71 | 2356.74 / 7 | `nuiscomp_full_covariance` |
| `MINERvA_CC1pip_XSec_1Dpmu_nu_2017` | `GENIE_3_G18_10a` | 8 | 2079.54 / 8 | 2079.54 | 2044.18 / 7 | `nuiscomp_full_covariance` |
| `MINERvA_CC1pip_XSec_1Dpmu_nu_2017` | `GENIE_3_G21_11a` | 8 | 3048.36 / 8 | 3048.36 | 1918.08 / 7 | `nuiscomp_full_covariance` |
| `MINERvA_CC1pip_XSec_1Dpmu_nu_2017` | `NuWro_21_09` | 8 | 2804.01 / 8 | 2804.01 | 1875.11 / 7 | `nuiscomp_full_covariance` |
| `MINERvA_CC1pip_XSec_1Dpmu_nu_2017` | `NEUT_5` | 8 | 4217.19 / 8 | 4217.19 | 2451.21 / 7 | `nuiscomp_full_covariance` |

![NUISANCE nuiscomp Published MINERvA Channels](figures/fig4_nuiscomp_published_minerva_channels.png)

## 6. Reproducible Commands & Code Links

- [`docker/Dockerfile.minerva-mat`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/docker/Dockerfile.minerva-mat)
- [`docker/Dockerfile.nuisance-gen`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/docker/Dockerfile.nuisance-gen)
- [`cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp)
- [`src/acdso/physics/root6_bridge.py`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/src/acdso/physics/root6_bridge.py)
- [`src/acdso/physics/nuisance_bridge.py`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/src/acdso/physics/nuisance_bridge.py)
- [`scripts/run_root6_mat_parity_and_nuisance.py`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/scripts/run_root6_mat_parity_and_nuisance.py)
- [`tests/test_root6_mat_nuisance_bridge.py`](https://github.com/oyesanyf/acdso/blob/feat/root6-mat-nuisance-docker/tests/test_root6_mat_nuisance_bridge.py)
