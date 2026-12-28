# MINERvA Proton & Charged-Hadron Multiplicity — Phase 1 Real-Data Report

**Prepared for:** Bryan Ramson (`bjrams87@fnal.gov`)  
**Run timestamp (UTC):** `2026-12-28T00:47:26Z`  
**Reproducibility:** Generated via [`scripts/minerva_multiplicity_report.py`](../../scripts/minerva_multiplicity_report.py) using [`src/acdso/physics/`](../../src/acdso/physics/) (`io.py`, `unfolding.py`, `covariance.py`, `efficiency.py`, `cross_section_gates.py`)  
**Machine-readable run output:** [`minerva_phase1_results.json`](minerva_phase1_results.json)

> [!IMPORTANT]
> **Scope & Blinding Status (Phase 1 Real-Data Run):** Every event count, flux integral, cross-section point, and covariance audit below comes from real MINERvA files on disk (`612` files, `223.37 MB`), including Fermilab Medium-Energy (ME) Playlist 1A Data file `MasterAnaDev_data_AnaTuple_run00010066_Playlist.root` (`6,304` events, `3,687` branches). **No Playlist 1A Monte Carlo (MC) AnaTuple has been processed in Phase 1.** Accordingly, data multiplicity (`N_p`, `N_ch`) remains **blinded**, Gate 1 and Gate 2 are **not run**, and Section 4's unfolding numbers are a **code & methodology readiness benchmark** using a **Phase 1 parameterized migration matrix placeholder**, which is **replaced in Phase 2 (`docs/minerva_phase2/`) by the real GEANT4 $24 \times 24$ response matrix from Playlist 1A MC**.

---

## Executive Summary

Incorporating your guidance directly — prioritizing **Wiener-SVD (`arXiv:1705.03568`) with the additional smearing matrix $A_C$** (keeping Iterative D'Agostini and unregularized matrix inversion as cross-checks), building a full correlated covariance + Peelle-free shape-only engine, keeping Gate 0 advisory, and focusing physics attention on **higher-order resonances and non-resonant pion background in $1.4 < W < 1.8\text{ GeV}$** — the first real-data run established:

1. **Playlist 1A Open Data Branch & Cutflow Verification (`run00010066`):** All `8/8` required reconstructed branch families are populated in `MasterAnaDev` (`3,687` total branches: `2,829` scalar + `858` jagged `std::vector`/array branches), including proton/pion PID scores, Birks-shifted proton branches, `MasterAnaDev_W`, and `improved_nmichel`. The official 6-cut `MINERvA-101` inclusive selection retains **`843 / 6,304` events (`13.37%`)** from `POT_Used = 2.04977e+17`.
2. **Higher-Order Resonance Window ($1.4 \le W_{\exp} < 1.8\text{ GeV}$):** Real Playlist 1A inclusive events strongly populate this transition region — **`158 / 815` valid events (`19.39%`)** sit directly in $1.4 \le W_{\exp} < 1.8\text{ GeV}$ (median $W_{\exp} = 1.639\text{ GeV}$, mean $1.908\text{ GeV}$). Scaling to the full `4.1M`-event ME $\nu$-mode exposure implies roughly **$\sim 8 \times 10^5$ selected events** in $1.4 \le W_{\exp} < 1.8\text{ GeV}$, bridging the published `NukeCC1pip` $W_{\exp} < 1.4\text{ GeV}$ baseline (nuclear attenuation $\sigma/A \propto A^{-0.238 \pm 0.111}$, $\chi^2_\nu = 0.107$) and the $W_{\exp} \ge 1.8\text{ GeV}$ SIS/DIS continuum (`42.70%`).
3. **Michel Electron Availability for $\pi^\pm$ Mis-ID:** Among the `843` selected inclusive events, **`26.3%`** (`222` events: `150` with `1` Michel, `72` with $\ge 2$ Michels; mean `0.375` Michels/event) carry Michel tags in `improved_nmichel`, confirming the branch is populated to constrain pions mislabelled as protons.
4. **Wiener-SVD ($+ A_C$) & Full-Covariance Engine Validated:** Across `20` published MINERvA covariance matrices (`17` NUISANCE channel families), all pass positive semi-definiteness (PSD) and Peelle-free shape-only invariance ($\chi^2_{\text{shape}} \sim 10^{-26}\text{–}10^{-30}$ under a pure `+10%` normalization shift). In a controlled unfolding benchmark on real `NukeCC1pip_CH_Wexp` + its published $4 \times 4$ total covariance using a Pb-warped prior, Wiener-SVD recovers $\|U_{\text{WSVD}} R - A_C\|_\infty = 1.69 \times 10^{-13}$ and $\chi^2(\hat{S}_{\text{WSVD}}, A_C S_{\text{true}}) = 9.49 \times 10^{-23}$, whereas 4-iteration D'Agostini exhibits `33.87%` max relative prior bias ($\chi^2 = 12.43$).

---

## 1. Real Dataset Inventory & NuMI Flux Verification

### 1.1 Files Processed on Disk (`612` Files, `223.37 MB`)

| Dataset Section | Real Files | Size (MB) | Contents |
| :--- | ---: | ---: | :--- |
| `channels/` | `561` | `32.34` | 17 NUISANCE MINERvA channel families (`NukeCC1pip`, `CCinc`, `CC0pi`, `CCQE`, `CC1pi0`, `CCNpip`, `CCDIS`, `CCcoh`, etc.) |
| `flux/` | `6` | `2.95` | Official ME constrained/unconstrained and LE `ROOT:TH1` NuMI flux histograms |
| `catalog/` | `26` | `0.43` | 69 INSPIRE MINERvA papers, 257 documented `MasterAnaDev` branches, `MAT-MINERvA` systematic universe headers |
| `opendata_root/` | `2` | `187.03` | Real ME Playlist 1A Data `.root` (`MasterAnaDev_data_AnaTuple_run00010066_Playlist.root`) |
| `acdso_ready/` | `9` | `0.02` | Extracted CSV summaries for plotting and regression cross-checks |

### 1.2 Real NuMI Flux Histograms (`ROOT:TH1`)

| Flux File | Histogram Key | Bins | Mean $E_\nu$ (GeV) | Peak $E_\nu$ (GeV) | Integrated Flux |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root` | `flux_ch;1` | `128` | **`5.957`** | **`5.850`** | `6.2562e-04` |
| `MINERvA_ME_Flux_No_Constraint.root` | `reweightedflux_rebinned_CV_WithStatErr;1` | `38` | `5.956` | `5.750` | `6.9136e-04` |
| `minerva_le_flux.root` | `numu_fhc;1` | `200` | `4.373` | `3.250` | `1.4294e+02` |

Unit/range checks on the loaded constrained ME flux table passed with `0` violations (`bin_center` and `bin_width` verified in GeV).

![Real NuMI ME vs LE Neutrino Flux and Playlist 1A Data Inclusive Muon pT Yield](figures/fig1_numi_flux_and_playlist1a_cutflow.png)

---

## 2. Playlist 1A Open Data (`run00010066`) Audit & Inclusive Selection

Using out-of-core jagged `.root` streaming (`uproot.iterate` + `awkward` in [`src/acdso/physics/io.py`](../../src/acdso/physics/io.py)), we audited and streamed `MasterAnaDev_data_AnaTuple_run00010066_Playlist.root` (`TTree: MasterAnaDev`, `6,304` entries, `2,829` scalar + `858` jagged branches) across `2` bounded chunks (flattening `7,368` per-prong rows in chunk 1 with constant memory).

- **Recorded exposure (`Meta` tree):** `POT_Used = 2.049772e+17`, `POT_Total = 2.049775e+17`, `Total_Reco_Entries = 6,304`.

### 2.1 Reconstructed Branch Population Audit (Advisory Gate 0 — `8/8` Populated)

| Analysis Quantity | Resolved `MasterAnaDev` Branch | Type | Sampled Non-Empty / Valid (of 2,000) | Notes |
| :--- | :--- | :--- | ---: | :--- |
| Muon $p_T$, $p_\parallel$, $E_\mu$ | `MasterAnaDev_leptonE` | `double[4]` | `2,000` (`8,000` elems) | Stored in MeV (scaled to GeV) |
| Muon angle $\theta_\mu$ | `muon_theta` | `double` | `2,000` | Radians (`0.0049`–`1.512`) |
| Proton PID score | `MasterAnaDev_proton_score1` | `double` | `497` | Non-sentinel range `[0.0, 1.0]` |
| Prong energy/momentum | `prong_part_E` | `vector<vector<double>>` | `2,000` (`11,760` elems) | Jagged per-prong array |
| Prong direction | `prong_axis_vector` | `vector<vector<double>>` | `2,000` (`1,420` finite) | Jagged per-prong axis |
| Prong containment/exit | `FailContainedProng` | `int32_t` | `2,000` | Binary flag (`0` / `1`) |
| Michel electrons | `improved_nmichel` | `int32_t` | `2,000` | Count `0..5` |
| Hadronic mass $W_{\exp}$ | `MasterAnaDev_W` | `double` | `815 / 843` selected | Present directly on selected events |

Precomputed Birks-shifted proton branches (`MasterAnaDev_proton_E_Birks_bias`, `MasterAnaDev_proton_score1_Birks_bias`, `MasterAnaDev_sec_protons_E_Birks_bias`) and track-multiplicity counters (`VertexTrackMultiplicity`, `n_anchored_long_trk_prongs`, `n_anchored_short_trk_prongs`, `n_iso_trk_prongs`) are also present in the tuple.

### 2.2 Official 6-Cut `MINERvA-101-Cross-Section` Inclusive Cutflow

| Cut Stage | Passing Events | Cumulative Retention |
| :--- | ---: | ---: |
| Total AnaTuple entries | **6,304** | `100.00%` |
| Fiducial $Z$ (`5980 <= vtx_z <= 8422` mm) | **2,658** | `42.16%` |
| Hexagonal apothem (`<= 850` mm) | **1,656** | `26.27%` |
| MINOS track match (`isMinosMatchTrack == 1`) | **913** | `14.48%` |
| Negative muon charge (`qp < 0`, $\nu_\mu$ FHC) | **874** | `13.86%` |
| Dead time (`tdead <= 1`) | **860** | `13.64%` |
| Muon polar angle ($\theta_\mu < 20^\circ$) | **844** | `13.39%` |
| Muon longitudinal momentum ($1.5 < p_\parallel < 60\text{ GeV/c}$) | **843** | **`13.37%`** |

### 2.3 Gate-1-Safe Inclusive Muon $p_T$ Counts (Multiplicity Blinded)

| $p_{T,\mu}$ Bin (GeV/c) | Bin Width (GeV/c) | Selected Events | Yield Density (Events / GeV/c) |
| :--- | ---: | ---: | ---: |
| `[0.00, 0.25)` | `0.25` | **69** | `276.0` |
| `[0.25, 0.40)` | `0.15` | **125** | `833.3` |
| `[0.40, 0.55)` | `0.15` | **148** | **`986.7`** *(peak)* |
| `[0.55, 0.85)` | `0.30` | **245** | `816.7` |
| `[0.85, 1.25)` | `0.40` | **156** | `390.0` |
| `[1.25, 2.50)` | `1.25` | **83** | `66.4` |
| **Total in `[0.00, 2.50)`** | `2.50` | **826** | `330.4` |

### 2.4 PID & Michel Diagnostics on the `843` Selected Events (No Multiplicity Unblinding)

- **`MasterAnaDev_proton_score1`** (`n = 468` valid tracks): mean `0.277`, median `0.143`, `44.7% > 0.2`, `24.8% > 0.5`.
- **`MasterAnaDev_pion_score1`** (`n = 468` valid tracks): mean `0.454`, median `0.485`, `48.1% > 0.5`.
- **`improved_nmichel`** (`n = 843` events): `621` (`73.7%`) with `0` Michels, `150` (`17.8%`) with `1` Michel, `72` (`8.5%`) with $\ge 2$ Michels (`26.3%` with $\ge 1$ Michel; mean `0.375` Michels/event).

![Real Playlist 1A Data Proton vs Pion PID Scores and Michel Electron Multiplicity](figures/fig4_playlist1a_pid_birks_diagnostics.png)

---

## 3. Higher-Order Resonances ($1.4 < W < 1.8\text{ GeV}$) & Non-Resonant Pion Background

In the ME ($\langle E_\nu \rangle \approx 6\text{ GeV}$) beam, existing MINERvA `NukeCC1pip` measurements stop at $W_{\exp} < 1.4\text{ GeV}$ and treat $W_{\exp} > 1.5\text{ GeV}$ as a background sideband. Extending with precision into $1.4 < W < 1.8\text{ GeV}$ directly probes the second-resonance region ($P_{11}(1440)$, $D_{13}(1520)$, $S_{11}(1535)$) and its interference with non-resonant pion production.

### 3.1 Real Playlist 1A Data $W_{\exp}$ Breakdown (`MasterAnaDev_W`)

| Hadronic Invariant Mass Regime | Dominant Physics Content | Selected Events | Sample Share |
| :--- | :--- | ---: | ---: |
| $W_{\exp} < 1.4\text{ GeV}$ | QE + 2p2h + $\Delta(1232)$ | **309** | `37.91%` |
| **$1.4 \le W_{\exp} < 1.8\text{ GeV}$** | **Higher resonances ($P_{11}, D_{13}, S_{11}$) + non-resonant $\pi$** | **158** | **`19.39%`** |
| $W_{\exp} \ge 1.8\text{ GeV}$ | Shallow inelastic (SIS) & DIS | **348** | `42.70%` |
| **Total with valid `MasterAnaDev_W`** | Median `1.639 GeV`, Mean `1.908 GeV` | **815** | `100.00%` |

Almost **1 in 5** selected ME $\nu_\mu$ CC interactions falls directly in $1.4 \le W_{\exp} < 1.8\text{ GeV}$ (~$8 \times 10^5$ events across the full `4.1M`-event ME $\nu$-mode sample), meaning statistical uncertainty will not limit exclusionary tests of resonance form-factor and non-resonant background models once systematics are evaluated on MC.

### 3.2 Published MINERvA `NukeCC1pip` $W_{\exp} < 1.4\text{ GeV}$ Baseline Across Nuclei

| Target | Peak $W_{\exp}$ (GeV) | Integrated $\sigma(W_{\exp} < 1.4\text{ GeV})$ ($\mathrm{cm}^2/\text{nucleon}$) | Mean $\|r_{ij}\|$ |
| :--- | ---: | ---: | ---: |
| `CH` | `1.25` | `(2.416 ± 0.187)e-39` | `0.561` |
| `C` | `1.25` | `(2.029 ± 0.551)e-39` | `0.235` |
| `H2O` | `1.15` | `(1.769 ± 0.433)e-39` | `0.275` |
| `Fe` | `1.25` | `(1.548 ± 0.311)e-39` | `0.278` |
| `Pb` | `1.35` | `(1.053 ± 0.187)e-39` | `0.319` |

A weighted power-law fit across pure nuclear targets (`C`, `Fe`, `Pb`) yields:

$$\frac{\sigma}{A} \propto A^{-0.238 \pm 0.111} \implies \sigma_{\text{nucleus}} \propto A^{0.762 \pm 0.111} \approx A^{2/3} \quad (\chi^2_\nu = 0.107)$$

consistent with surface-dominated pion FSI absorption below $1.4\text{ GeV}$.

### 3.3 Relevant Literature Anchor Points for $1.4 < W < 1.8\text{ GeV}$

- **`arXiv:1606.07127`** (MINERvA $\nu/\bar{\nu}$ pion production on CH): directly contrasts $W < 1.4\text{ GeV}$ ($\Delta(1232)$) vs. $W < 1.8\text{ GeV}$ (higher resonances + non-resonant $\pi$).
- **`arXiv:1910.03791`** (*PRD* 100, 072005): MINERvA-based GENIE pion tuning quantifying $\sim 50\%$ non-resonant pion suppression and resonance form-factor tensions.
- **`arXiv:1711.02403` & `arXiv:2203.15594`** (Kabirnezhad MK model): chiral Born non-resonant diagrams, coherent resonance–background interference, and $P_{11}(1440)/D_{13}(1520)/S_{11}(1535)$ vector/axial form factors up to $W \sim 2\text{ GeV}$.
- **`arXiv:1705.03568`** (Tang et al., *JINST* 12 P10002): Wiener-SVD unfolding with $A_C$ for exact generator comparison without unquantified regularization bias.

![Published MINERvA NukeCC1pip dsigma/dWexp Across 5 Nuclei and Playlist 1A Data Wexp Regimes](figures/fig2_higher_resonances_w_region.png)

---

## 4. Wiener-SVD ($+ A_C$) Unfolding & Full-Covariance Engine Validation

### 4.1 Unfolding Methodology Readiness Check (Phase 1 Parameterized Placeholder — Replaced by Real GEANT4 24x24 in Phase 2)

> [!NOTE]
> **Explicit Matrix Provenance Reminder:** The migration matrix used in this Phase 1 readiness benchmark (and in Figure 3 below) is a **parameterized placeholder** (`~65%` efficiency, `72%–78%` diagonal) constructed solely to verify the Wiener-SVD (`+ A_C`), D'Agostini, and Matrix Inversion numerical pipelines before Playlist 1A MC is streamed. In **Phase 2** (`docs/minerva_phase2/`), this parameterized placeholder is **replaced by the real GEANT4 $24 \times 24$ response matrix** accumulated from Playlist 1A MC (`Truth` TTree denominator + `MasterAnaDev` reco migration).

We implemented **Wiener-SVD (`unfold_wiener_svd`)** in [`src/acdso/physics/unfolding.py`](../../src/acdso/physics/unfolding.py) as the primary unfolding method, returning the unfolded spectrum $\hat{S}_{\text{WSVD}}$, propagated covariance $V_S$, Wiener filter weights $W_i$, and the exact additional smearing matrix $A_C = U_{\text{WSVD}} R$ (plus cross-section bin-width scaling $A_C^{(\sigma)}$), with **Iterative D'Agostini** and **Unregularized Matrix Inversion** wired as cross-checks.

To verify the numerics before Playlist 1A MC arrives, we ran two controlled benchmarks using the **Phase 1 parameterized migration matrix placeholder** (`~65%` efficiency, `72%–78%` diagonal; replaced in Phase 2 by the real GEANT4 $24 \times 24$ response matrix from Playlist 1A MC) against real MINERvA spectra and covariances:

| Readiness Benchmark *(Phase 1 Parameterized Matrix Placeholder)* | $\kappa(R)$ | $\|U_{\text{WSVD}} R - A_C\|_\infty$ | Wiener Eff. DOF | Wiener-SVD vs. $A_C S_{\text{true}}$ | D'Agostini (4 iter) Max Rel. Bias | Matrix Inv. Max Rel. Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real `NukeCC1pip_CH_Wexp` + published $4 \times 4$ cov** *(Pb-warped prior)* | `1.39` | `1.69e-13` | `3.699 / 4` | **$\chi^2 = 9.49 \times 10^{-23}$** | `33.87%` ($\chi^2 = 12.43$) | `6.44e-16` |
| **24-Cell ($4 \times 6$) Grid anchored to real Playlist 1A $p_T$ shape** *(Phase 1 parameterized matrix — replaced by real GEANT4 $24\times 24$ in Phase 2)* | `2.82` | `3.14e-13` | `21.51 / 24` | **Max rel. err `3.86e-13`** | `0.046%` | `< 1e-13` |

Under prior mismatch (as occurs when testing alternate higher-resonance or non-resonant tunes against a GENIE 2.12 response), D'Agostini pulls the unfolded spectrum toward the MC prior (`33.87%` max bias, $\chi^2 = 12.43$), while Wiener-SVD absorbs regularization into $A_C$ so truth-level models folded via $A_C S_{\text{model}}$ have zero regularization bias.

![24x24 Wiener-SVD Additional Smearing Matrix AC and Wiener Filter Spectrum — Phase 1 Parameterized Migration Matrix Placeholder (Replaced by Real GEANT4 24x24 Response Matrix in Phase 2)](figures/fig3_wiener_svd_ac_and_covariance.png)

### 4.2 Full-Covariance & Shape-Only Matrix Audits (`20` Real Published Matrices)

We validated our covariance & correlated-$\chi^2$ routines in [`src/acdso/physics/covariance.py`](../../src/acdso/physics/covariance.py) (`multi_universe_covariance`, Peelle-free area-normalized `compute_shape_only_covariance`, `correlated_chi2_summary`) against `20` published MINERvA matrices (`17` channel families). Representative results from `NukeCC1pip`:

| Published MINERvA Matrix | Bins | PSD | Mean $\|r_{ij}\|$ | `+10%` Norm Shift Abs $\chi^2$ | `+10%` Norm Shift Shape $\chi^2$ |
| :--- | ---: | :---: | ---: | ---: | ---: |
| `NukeCC1pip_C_ptmu_cov_stat.txt` | `8` | `True` | `0.057` | `0.876` | `7.48e-29` |
| `NukeCC1pip_C_ptmu_cov_syst.txt` | `8` | `True` | `0.535` | `2.01` | `7.56e-28` |
| `NukeCC1pip_C_ptmu_cov_total.txt` | `8` | `True` | `0.161` | `0.400` | `6.45e-29` |
| `NukeCC1pip_C_Wexp_cov_total.txt` | `4` | `True` | `0.235` | `0.396` | `2.35e-30` |
| `NukeCC1pip_CH_ptmu_cov_stat.txt` | `8` | `True` | `0.042` | `106` | `1.41e-27` |
| `NukeCC1pip_CH_ptmu_cov_syst.txt` | `8` | `True` | `0.661` | `3.10` | `1.70e-26` |
| `NukeCC1pip_CH_ptmu_cov_total.txt` | `8` | `True` | `0.559` | `2.69` | `1.25e-27` |
| `NukeCC1pip_CH_Wexp_cov_total.txt` | `4` | `True` | `0.561` | `2.28` | `1.39e-30` |

All `10` systematic families (`flux`, `muon_energy_scale`, `target_mass`, `hadron_reinteraction`, `proton_score_birks_dedx`, `tracking_prong_merging`, `fsi_rescattering`, `2p2h_nucleon_pairing`, `res_dis_hadronization`, `unfolding_spread`) and `6` truth-level generator targets (`GENIE 2.12 base`, `GENIE 2.12 MINERvA tune`, `GENIE 3`, `NuWro`, `GiBUU`, `NEUT`) are wired in [`src/acdso/physics/cross_section_gates.py`](../../src/acdso/physics/cross_section_gates.py) to propagate universes through Wiener-SVD and evaluate absolute + shape-only $\chi^2$ against $A_C^{(\sigma)} S_{\text{model}}$.

---

## 5. Current Blinding Status & Next Steps (Playlist 1A MC)

| Gate | Status | Notes |
| :--- | :---: | :--- |
| **Gate 0** *(Advisory: branch & unit checks)* | **PASS** | `8/8` Playlist 1A reco branch groups resolved & populated; flux units verified |
| **Gate 1** *(Inclusive $d\sigma/dp_T$ reproduction)* | **NOT RUN** | Requires Playlist 1A MC (`~21.4 GB/file` on OSDF) for efficiency $\varepsilon$, background $B$, and MC POT |
| **Gate 2** *(Efficiency maps, threshold freeze & fake-data closure)* | **NOT RUN** | Requires Playlist 1A MC truth + reco prongs and systematic universe weights |
| **Data Multiplicity ($N_p$, $N_{\text{ch}}$)** | **BLINDED** | Enforced fail-closed until Gates 1 & 2 pass |

### Immediate Next Steps Once Playlist 1A MC Is Available
1. **Confirm Playlist 1A MC file list & scope:** Confirm which OSDF/XRootD Playlist 1A MC files to pull first, and whether to prioritize (a) the $24$-cell proton/charged-hadron multiplicity measurement, (b) the $1.4 < W < 1.8\text{ GeV}$ charged-pion / higher-resonance extension, or run both from the same event loop.
2. **Build real MC $(T_p, \theta_p)$ and $(T_\pi, \theta_\pi)$ efficiency maps:** Freeze kinematic thresholds, optimize the `MasterAnaDev_proton_score1` efficiency $\times$ purity cut (and test multi-feature PID + two-proton vertex-merging detection on MC).
3. **Accumulate the real GEANT4 $24 \times 24$ response matrix & systematic universes:** Check $N \ge 3$ diagonal fractions (auto-merging to $N \ge 2$ if migration is too large), run Gate 1 (inclusive $p_T$ cross section) and Gate 2 (split-half + single-knob/combined reweighted fake-data closure with Wiener-SVD $+ A_C$ vs. D'Agostini), and evaluate real multi-universe covariance + truth-level generator $\chi^2$ tables.
