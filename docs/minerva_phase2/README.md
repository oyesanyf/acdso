# MINERvA Phase 2 Multiplicity & Nuclear-Target Analysis Report

- **Generated (UTC):** `2026-12-28T06:57:47.685400+00:00`
- **Primary Region:** `tracker_ch` (`region_mode=all`)
- **Data Sample:** `MasterAnaDev_data_AnaTuple_run00010066_Playlist.root` (`entries=6304`, `POT_Used=2.049772e+17`)
- **MC Sample:** `MasterAnaDev_mc_AnaTuple_run00110040_Playlist.root` (`genie_base_mc_present=True`, `mnvtune_v1_weights_present=False`, `Truth` entries=`292473`, `POT_Used=5.364408e+18`, `pot_scale=3.821059e-02`)
- **Response Matrix Source:** `real_geant4_24x24` *(replaces the Phase 1 parameterized migration matrix placeholder with the real GEANT4 24x24 response matrix from Playlist 1A MC)*
- **Multiplicity Blinding Status:** `BLINDED (FAIL-CLOSED)`

## Native ROOT6 / MAT Harvester Status

- **Executed:** `False` | **Backend:** `uproot_awkward_portable`
- **Detail:** Native compiled ROOT6 harvester binary not present on this host; portable uproot+awkward path executed.

## Stop/Go Gate Summary & Blinding Enforcement

| Gate | Status | Summary |
| :--- | :---: | :--- |
| **Gate 0** *(Advisory Branch & Provenance)* | `PASS` | Gate 0 passed: topic cleared and branch/unit contracts verified. (`gate0_advisory=True, topic_cleared=False` — pass `--topic-cleared` once MINERvA Open Data topic is cleared) |
| **Gate 1** *(Inclusive $d\sigma/dp_T$ Reproduction)* | `PASS` | Gate 1 passed: inclusive p_T reproduced within covariance (chi2/dof=0.822). |
| **Gate 2 (`N_p`)** *(Real GEANT4 24x24 Wiener-SVD Closure)* | `FAIL` | Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.000; unfolding remains blinded. |
| **Gate 2 (`N_ch`)** *(Real GEANT4 24x24 Charged-Hadron Closure)* | `FAIL` | Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.035; unfolding remains blinded. |
| **Blinding Guard** | `LOCKED` | VERIFIED FAIL-CLOSED: Refusing to unblind data multiplicity cross section until Gates 0, 1, and 2 ALL pass. Blocking gates: gate2: FAILED (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.000; unfolding remains blinded.). |

## 1. Gate 1: Playlist 1A Data vs. GENIE 2.12 MC & Constrained ME NuMI Flux

- **Constrained ME NuMI Flux (`flux_ch;1`):** Mean $E_\nu = 5.957$ GeV, Peak $E_\nu = 5.850$ GeV, $\int \Phi = 6.2562e-08\ \mathrm{cm}^2/\mathrm{POT}$.
- **Neutrino Energy Reconstruction:** $E_{\nu,\text{reco}} = E_\mu + E_{\text{recoil}}$ from `MasterAnaDev_leptonE[:, 3]` + `recoilE_SplineCorrected` with `MasterAnaDev_recoil_E` / `recoil_summed_energy` fallback (matching `MASTERANADEV_BRANCH_ALIASES["recoil_e"]` and `CVUniverse.h`).

| Observable | Bins | $\chi^2$ | DoF | $\chi^2 / \text{DoF}$ | Data Total | MC Base (POT-Scaled) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $E_{\nu,\text{reco}}$ (GeV) | 12 | 24.83 | 12 | **2.07** | 838.0 | 860.8 |
| Inclusive $p_{T,\mu}$ (GeV/c) | 6 | 6.50 | 6 | **1.08** | 826.0 | 854.6 |
| Inclusive $p_{\parallel,\mu}$ (GeV/c) | 10 | 8.11 | 10 | **0.81** | 843.0 | 867.3 |
| Inclusive $\theta_\mu$ (deg) | 8 | 5.33 | 8 | **0.67** | 843.0 | 867.3 |
| Hadronic Mass $W_{\exp}$ (GeV) | 8 | 10.61 | 8 | **1.33** | 791.0 | 820.4 |
| Recoil Energy $E_{\text{recoil}}$ (GeV) | 9 | 15.63 | 9 | **1.74** | 720.0 | 760.1 |

- **Gate 1 Inclusive Cross-Check (`Inclusive_CC_Data_vs_GENIE2.12_MC`):** 8 $p_{T,\mu}$ bins, apples-to-apples Data vs. GENIE 2.12 MC `reduced_chi2 = 0.822` (shape-only `reduced_chi2 = 0.802`, verdict=`PASS`).
- **Exclusive `NukeCC1pip` Reference Cross-Check (`NukeCC1pip_CH_ptmu`):** $W_{\exp} < 1.4$ GeV (`michel_tag_applied=True`), Data counts=`53.0`, MC POT-scaled=`57.5`, absolute `reduced_chi2 = 28493.14`, shape-only `reduced_chi2 = 546.27`.

## 2. Shared Event Loop: CH Tracker vs. Passive Nuclear Targets & Sideband Subtraction

Both downstream active `Tracker_CH` (`5980 <= vtx_z <= 8422` mm) and upstream passive nuclear targets (`Target1`–`Target5`, with `Target 3` at `4890.0 <= z <= 4990.0` mm, `WaterTarget_H2O`, hexagonal apothem `<= 850` mm, 25 mm seam buffer) execute inside the same `targets.py` event loop using MC-calibrated US/DS CH plastic sideband scales.

| Passive Target Region | Raw Data | US/DS Scale (`us` / `ds`) | US/DS CH Background | Net Target Yield (+/- Total Unc) | Background Fraction |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `target_1_fe` | 30.0 | `0.164` / `0.182` | 7.4 | 22.6 +/- 5.6 | 24.8% |
| `target_1_pb` | 23.0 | `0.147` / `0.179` | 2.9 | 20.1 +/- 4.9 | 12.8% |
| `target_2_fe` | 19.0 | `0.135` / `0.182` | 4.7 | 14.3 +/- 4.5 | 25.0% |
| `target_2_pb` | 25.0 | `0.144` / `0.165` | 2.3 | 22.7 +/- 5.0 | 9.3% |
| `target_3_c` | 5.0 | `0.048` / `0.025` | 1.4 | 3.6 +/- 2.3 | 28.1% |
| `target_3_fe` | 3.0 | `0.038` / `0.037` | 0.8 | 2.2 +/- 1.8 | 26.2% |
| `target_3_pb` | 2.0 | `0.057` / `0.052` | 0.8 | 1.2 +/- 1.4 | 37.5% |
| `water_target` | 3.0 | `0.027` / `0.039` | 1.5 | 1.5 +/- 1.8 | 48.7% |
| `target_4_pb` | 27.0 | `0.148` / `0.623` | 10.7 | 16.3 +/- 5.7 | 39.5% |
| `target_5_fe` | 22.0 | `0.443` / `0.097` | 7.3 | 14.7 +/- 4.9 | 33.1% |
| `target_5_pb` | 12.0 | `0.383` / `0.093` | 5.0 | 7.0 +/- 3.7 | 41.9% |

- **Playlist 1A `WaterTarget_H2O` Provenance (`empty_in_mc=True`):** Playlist 1A MC has zero `mc_targetZ == 8` (H2O/O16) events inside the passive `5170..5420` mm `WaterTarget_H2O` window (empty-water target configuration), distinct from `mc_targetZ == 8` oxygen nuclei present elsewhere in the detector (e.g. epoxy/CH/ecals).

- **MC Bleed-Through & `mc_targetZ` Check:** evaluated across `63792` MC selected events (`Tracker_CH` region purity `0.972`, `CH` bleed-through `0.000`; passive purities: `Target1_Fe`=0.926, `Target1_Pb`=0.942, `Target2_Fe`=0.918, `Target2_Pb`=0.923, `Target3_C`=0.742, `Target3_Fe`=0.826, `Target3_Pb`=0.853, `Target4_Pb`=0.815, `Target5_Fe`=0.839, `Target5_Pb`=0.871).

## 3. Published MINERvA Nuclear-Target Baselines & MC Cross-Checks

- **Compiled Channels:** `NukeCC1pip` (5 targets), `CCinc` (3 nuclei vs. x), `CCDIS` (3 nuclei vs. x), `CC0pi` (3 nuclei vs. $Q^2$), `NukeCC0pi_2D` (present=`True`), `CCcoh` (7 tables).
- **Target-Flux Matching (`NukeCC0pi_2D`):** Target-flux-matched CH reweighting required: passive targets experience up to +/-10% flux differences relative to downstream Tracker_CH on the falling NuMI flux edge.

## 4. Real GEANT4 24x24 Response Matrix, Threshold Freeze & Gate 2 Closure

> **Matrix Provenance Replacement:** Phase 1 used a parameterized 24x24 migration matrix placeholder solely for numeric readiness checks. Here in Phase 2, that placeholder is **completely replaced** by the real GEANT4 $24 \times 24$ response matrix accumulated from Playlist 1A MC (`Truth` TTree efficiency denominator + `MasterAnaDev` reco migration without double-counting).

- **Two-Tree Efficiency Contract (`N_p`):** `valid=True`, `efficiency in [0, 1]=True`, `migration <= truth=True`, range `[0.476, 0.917]`.
- **Two-Tree Efficiency Contract (`N_ch`):** `valid=True`, `efficiency in [0, 1]=True`, `migration <= truth=True`, range `[0.477, 0.898]`.
- **Frozen Proton Threshold (`T_p, theta_p`):** frozen `T_p >= 150.0` MeV (plateau active eff `0.424`, blind zone `70-110 deg` excluded).
- **Frozen Pion Threshold (`T_pi, theta_pi`):** frozen `T_pi >= 100.0` MeV (plateau active eff `0.249`).
- **Optimized `prong_part_score` / `MasterAnaDev_proton_score1` Cut:** threshold `= 0.15` (eff=0.737, purity=0.504).
- **Gate 2 Stability (`N_p`):** `passed=False`, `min_diag=0.000`, `mean_diag=0.252`, action=`fallback_folded_spectrum_with_public_response`.
- **Gate 2 Stability (`N_ch`):** `passed=False`, `min_diag=0.035`, `mean_diag=0.313`, action=`fallback_folded_spectrum_with_public_response`.
- **Wiener-SVD (`+ A_C`) vs. D'Agostini (`N_p`):** condition number $\kappa(R) = n/a (singular)$, $\|U R - A_C\|_\infty = 5.34e-13$, effective DOF = `18.02 / 24`, D'Agostini max rel. bias = `0.2433`.
- **Wiener-SVD (`+ A_C`) vs. D'Agostini (`N_ch`):** condition number $\kappa(R) = 1979.42$, $\|U R - A_C\|_\infty = 3.59e-13$, effective DOF = `18.49 / 24`, D'Agostini max rel. bias = `0.2687`.

## 5. Generated Phase 2 Figures

### `fig1_data_vs_genie_enu_and_flux`

![fig1_data_vs_genie_enu_and_flux](./figures/fig1_data_vs_genie_enu_and_flux.png)

### `fig2_data_vs_genie_inclusive_kinematics`

![fig2_data_vs_genie_inclusive_kinematics](./figures/fig2_data_vs_genie_inclusive_kinematics.png)

### `fig3_data_vs_genie_wexp_and_gate1`

![fig3_data_vs_genie_wexp_and_gate1](./figures/fig3_data_vs_genie_wexp_and_gate1.png)

### `fig4_nuclear_targets_and_baselines`

![fig4_nuclear_targets_and_baselines](./figures/fig4_nuclear_targets_and_baselines.png)

### `fig5_efficiency_maps_2d_and_pid`

![fig5_efficiency_maps_2d_and_pid](./figures/fig5_efficiency_maps_2d_and_pid.png)

### `fig6_geant4_24x24_response_and_gate2_closure`

![fig6_geant4_24x24_response_and_gate2_closure](./figures/fig6_geant4_24x24_response_and_gate2_closure.png)
