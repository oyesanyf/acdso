# MINERvA Proton & Charged-Hadron Multiplicity Analysis Report (Real Dataset)

> [!IMPORTANT]
> **Transparent Data Provenance & Fail-Closed Blinding (Phase 1):** All numbers and figures in this report come strictly from **real MINERvA files on disk** under `C:\dataset\minerva` (`612` files, `223.33 MB`): (1) published cross sections, covariances, and NuMI fluxes from **NUISANCE / HEPData**, and (2) **one real Fermilab ME Playlist 1A DATA AnaTuple** (`MasterAnaDev_data_AnaTuple_run00010066_Playlist.root`, `196.12 MB`, `6,304` real data events, `3,687` branches — **DATA ONLY, zero MC truth branches**). **Playlist 1A GENIE 2.12.6 / MnvTune v1 MC has NOT yet been processed in Phase 1**, so no Data-vs-GENIE 2.12 $E_\nu$ overlay is fabricated here, Gates 1 & 2 remain `WAITING FOR MC`, data multiplicity yields (`N_p`, `N_ch`) remain **strictly blinded** (`BlindingViolationError` verified), and Section 4's unfolding matrix is a **Phase 1 parameterized migration matrix placeholder** (replaced in Phase 2 by the **real GEANT4 $24 \times 24$ response matrix** from Playlist 1A MC).
>
> **Nuclear-Target Separation:** Our multiplicity selection isolates the **downstream active CH scintillator tracker ONLY** (`5980 <= vtx_z <= 8422` mm, Modules 27–79, hexagonal apothem $\le 850$ mm, >160 mm downstream of passive Target 5). Multi-target (`C, H2O, Fe, Pb`) plots and ratio comparisons (`CCinc`, `CCDIS`, `CC0pi`, `NukeCC1pip`, `NukeCC0pi_2D`) come from published MINERvA NUISANCE releases; upstream passive nuclear-target separation (`Targets 1–5 + Water` with 25 mm transverse seam buffers, US/DS CH plastic sideband subtraction, target-specific NuMI flux reweighting, and `mc_targetZ` tagging) is explicitly implemented in `cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp` (`--region tracker_ch|nuclear_targets|all`).

---

## Executive Summary

Incorporating Bryan Ramson's direct physics guidance alongside ACDSO's formal verification engine, this run folder documents the end-to-end execution of ACDSO's HEP cross-section suite on the real MINERvA dataset:

- **Primary Unfolding Formalism:** **Wiener-SVD (`arXiv:1705.03568`)** producing an exact additional smearing matrix $A_C$ so external event generators (`GENIE 2.12 base`, `GENIE 2.12 MINERvA tune`, `GENIE 3`, `NuWro`, `GiBUU`, `NEUT`) are folded through $A_C^{(\sigma)}$ with **zero regularization bias**, cross-checked against **Iterative D'Agostini** and **Unregularized Matrix Inversion**.
- **Real Playlist 1A Data Audit (`run00010066`):** Gate 0 branch population audit **PASSED (`8/8` logical reco groups resolved, `0` missing, `0` unpopulated)** via out-of-core jagged streaming (`uproot` + `awkward`). The official 6-cut `MINERvA-101-Cross-Section` selection retains **`843 / 6,304` events (`13.37%`)** from `POT_Used = 2.04977e+17`.
- **Higher-Order Resonance Frontier ($1.4 < W < 1.8\text{ GeV}$):** Real Playlist 1A selected events populate the post-$\Delta(1232)$ resonance region heavily — **`158 / 815` valid events (`19.39%`)** fall directly in $1.4 \le W_{\exp} < 1.8\text{ GeV}$ ($P_{11}(1440)$, $D_{13}(1520)$, $S_{11}(1535)$ + non-resonant $\pi$ background), bridging the published `NukeCC1pip` $W_{\exp} < 1.4\text{ GeV}$ baseline (whose nuclear attenuation scales as $\sigma/A \propto A^{-0.238 \pm 0.111}$, $\chi^2_\nu = 0.107$) and the $W_{\exp} \ge 1.8\text{ GeV}$ SIS/DIS continuum (`42.70%`).
- **Full-Covariance & Wiener-SVD Verification:** All `20` audited published MINERvA matrices (`17` channel families) pass PSD checks and Peelle-free shape-only invariance. On real `NukeCC1pip_CH_Wexp` + its real $4 \times 4$ total covariance, Wiener-SVD achieves $\|U_{\text{WSVD}} R - A_C\|_\infty = 1.69 \times 10^{-13}$ and $\chi^2(\hat{S}_{\text{WSVD}}, A_C S_{\text{true}}) = 9.49 \times 10^{-23}$ versus `33.87%` max relative bias ($\chi^2 = 12.43$) for 4-iteration D'Agostini. On the full 24-cell ($4 \times 6$) grid anchored to real Playlist 1A $p_T$, $\kappa(R) = 2.82$ and Wiener-SVD retains `21.51 / 24` effective degrees of freedom.
- **Scoped Lean 4 Operator Proofs:** `lean/AcdsoFormal/Physics.lean` + `lean/AcdsoFormal/AxiomAudit.lean` verify **`39` total theorems (`12` physics/HEP theorems, `0` `sorry`, standard axioms only)** covering covariance symmetry/PSD, multiplicity merging/sum-rule conservation, Wiener filter $[0,1]$ bounds, and exact $A_C$ zero regularization residual.

---

## 1. Real MINERvA Dataset Inventory & NuMI Flux Verification

### 1.1 On-Disk Inventory (`612` Files, `223.33 MB`)

| Dataset Section | Directory | Real Files | Size (MB) | Role in Analysis |
| :--- | :--- | ---: | ---: | :--- |
| Published Channels & Covariances | `channels/` | `561` | `32.34` | 17 NUISANCE MINERvA channel families (incl. `NukeCC1pip`, `CCinc`, `CC0pi`, `CCQE`) |
| NuMI Beam Fluxes | `flux/` | `6` | `2.95` | Official ME constrained/unconstrained & LE `ROOT:TH1` neutrino fluxes |
| Metadata & Tutorial Reference | `catalog/` | `26` | `0.43` | 69 INSPIRE papers, 257 documented `MasterAnaDev` branches, `MAT-MINERvA` cuts |
| Fermilab Open Data AnaTuple | `opendata_root/` | `2` | `187.03` | Real ME Playlist 1A Data `.root` (`run00010066`, `6,304` events, `3,687` branches) |
| ACDSO Tidy Reference Tables | `acdso_ready/` | `9` | `0.02` | WebUI-ready cross-section and flux CSV extracts |

### 1.2 Real NuMI Flux Histograms & `DimensionalContract` Audit

| Real Flux File (`.root` `TH1`) | Bins | Mean $E_\nu$ (GeV) | Peak $E_\nu$ (GeV) | Integrated Flux |
| :--- | ---: | ---: | ---: | ---: |
| `MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root` (`flux_ch;1`) | `128` | **`5.957`** | **`5.850`** | `6.2562e-04` |
| `MINERvA_ME_Flux_No_Constraint.root` (`reweightedflux_...;1`) | `38` | `5.956` | `5.750` | `6.9136e-04` |
| `minerva_le_flux.root` (`numu_fhc;1`) | `200` | `4.373` | `3.250` | `1.4294e+02` |
| `bin_content_is_rate/MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root` | `128` | `12.553` | `5.850` | `9.3895e-05` |
| `bin_content_is_rate/MINERvA_ME_Flux_No_Constraint.root` | `38` | `10.562` | `5.750` | `4.3441e-04` |
| `bin_content_is_rate/minerva_le_flux.root` | `200` | `4.373` | `3.250` | `7.1472e+01` |

ACDSO's `DimensionalContract` on the loaded constrained ME flux table returned **`passed = True`** (`2` unit columns verified in `GeV`, `0` violations, anchored to Lean theorem `AcdsoFormal.Physics.dim_div_self`).

![Real NuMI ME vs LE Neutrino Flux and Playlist 1A Data Inclusive Muon pT Spectrum](./figures/fig1_numi_flux_and_playlist1a_cutflow.png)

---

## 2. Real Fermilab Playlist 1A Open Data (`run00010066`) Analysis

- **Sample Classification:** `[DATA]` (`TTree: MasterAnaDev`, **`6,304` entries**, **`3,687` branches**: `2,829` scalar + **`858` jagged** variable-length `std::vector` / fixed-vector arrays).
- **Recorded Exposure (`Meta` tree):** `POT_Used = 2.049772e+17`, `POT_Total = 2.049775e+17`.
- **Gate 0 Data Branch Population Audit (Advisory):** **`passed = True`** — all `8/8` logical reco groups resolved and populated (`0` missing, `0` unpopulated).
- **Out-of-Core Streaming Verification:** `iter_root_jagged` streamed all `6,304` events across `2` bounded chunks and flattened `7,368` per-prong rows from chunk 1 with constant memory footprint.

### 2.1 Official 6-Cut `MINERvA-101-Cross-Section` Inclusive Cutflow

| Cut Stage (Official `MINERvA-101-Cross-Section`) | Passing Events | Cumulative Retention |
| :--- | ---: | ---: |
| Total AnaTuple events | **6,304** | `100.00%` |
| Fiducial Z (`5980 <= vtx_z <= 8422` mm) | **2,658** | `42.16%` |
| Hexagonal Apothem (`<= 850` mm) | **1,656** | `26.27%` |
| MINOS Track Match (`isMinosMatchTrack == 1`) | **913** | `14.48%` |
| Negative Muon Charge (`qp < 0`, $\nu_\mu$ FHC) | **874** | `13.86%` |
| Dead Time (`tdead <= 1`) | **860** | `13.64%` |
| Muon Polar Angle ($\theta_\mu < 20^\circ$) | **844** | `13.39%` |
| Muon Parallel Momentum ($1.5 < p_\parallel < 60\text{ GeV/c}$) | **843** | **`13.37%`** |

### 2.2 Gate-1-Safe Inclusive Muon $p_T$ Counts (Multiplicity Strictly Blinded)

| $p_{T,\mu}$ Bin (GeV/c) | Bin Width (GeV/c) | Raw Selected Events | Yield Density (Events / GeV/c) |
| :--- | ---: | ---: | ---: |
| `[0.00, 0.25)` | `0.25` | **69** | `276.0` |
| `[0.25, 0.40)` | `0.15` | **125** | `833.3` |
| `[0.40, 0.55)` | `0.15` | **148** | **`986.7`** *(peak)* |
| `[0.55, 0.85)` | `0.30` | **245** | `816.7` |
| `[0.85, 1.25)` | `0.40` | **156** | `390.0` |
| `[1.25, 2.50)` | `1.25` | **83** | `66.4` |
| **Total in `[0.00, 2.50)`** | `2.50` | **826** | `330.4` |

### 2.3 Real Playlist 1A Proton/Pion PID & Michel Pion-MisID Diagnostics

- **`MasterAnaDev_proton_score1`** (`n = 468` valid tracks): mean `0.277`, median `0.143`, `44.7% > 0.2`, **`24.8% > 0.5`**.
- **`MasterAnaDev_pion_score1`** (`n = 468` valid tracks): mean `0.454`, median `0.485`, **`48.1% > 0.5`**.
- **`improved_nmichel`** (`n = 843` selected events): **`621` (`73.7%`)** with `0` Michels, **`150` (`17.8%`)** with `1` Michel, and **`72` (`8.5%`)** with $\ge 2$ Michels (**`26.3%`** carry at least one Michel tag, mean `0.375` Michels/event).

![Real Playlist 1A Data Proton vs Pion Score and Michel Electron Multiplicity Diagnostics](./figures/fig4_playlist1a_pid_birks_diagnostics.png)

---

## 3. Higher-Order Resonances ($1.4 < W < 1.8\text{ GeV}$) & Non-Resonant Pion Background

### 3.1 Real Playlist 1A Data $W_{\exp}$ (`MasterAnaDev_W`) Regime Breakdown

| Hadronic Invariant Mass Regime | Dominant Physics Content | Selected Events | Sample Share |
| :--- | :--- | ---: | ---: |
| $W_{\exp} < 1.4\text{ GeV}$ | QE + 2p2h + $\Delta(1232)$ resonance | **309** | `37.91%` |
| **$1.4 \le W_{\exp} < 1.8\text{ GeV}$** | **Higher-order resonances ($P_{11}(1440), D_{13}(1520), S_{11}(1535)$) + non-resonant $\pi$** | **158** | **`19.39%`** |
| $W_{\exp} \ge 1.8\text{ GeV}$ | Shallow Inelastic (SIS) & Deep Inelastic Scattering (DIS) | **348** | `42.70%` |
| **Valid `MasterAnaDev_W` Total** | All regimes combined | **815** | `100.00%` |

### 3.2 Real Published MINERvA `NukeCC1pip` $W_{\exp} < 1.4\text{ GeV}$ Baseline & Nuclear $A$-Scaling

| Nuclear Target | Mass Number $A$ | Peak $W_{\exp}$ (GeV) | Integrated $\sigma(W_{\exp} < 1.4\text{ GeV})$ ($\mathrm{cm}^2/\text{nucleon}$) | Mean $|r_{ij}|$ |
| :--- | ---: | ---: | ---: | ---: |
| `CH` | `13.0` | `1.25` | `(2.416 +/- 0.187)e-39` | `0.561` |
| `C` | `12.0` | `1.25` | `(2.029 +/- 0.551)e-39` | `0.235` |
| `H2O` | `18.0` | `1.15` | `(1.769 +/- 0.433)e-39` | `0.275` |
| `Fe` | `55.85` | `1.25` | `(1.548 +/- 0.311)e-39` | `0.278` |
| `Pb` | `207.2` | `1.35` | `(1.053 +/- 0.187)e-39` | `0.319` |

ACDSO's weighted Bayesian regression (`ACDSOUncertaintyRegressor`) across pure nuclei (`C`, `Fe`, `Pb`) yields $\sigma / A \propto A^{-0.238 \pm 0.111}$ ($\sigma_{\text{nucleus}} \propto A^{0.762 \pm 0.111} \approx A^{2/3}$, $\chi^2_\nu = 0.107$).

![Published MINERvA NukeCC1pip dsigma/dWexp Across 5 Nuclei and Playlist 1A Data Wexp Regimes](./figures/fig2_higher_resonances_w_region.png)

---

## 4. Primary Wiener-SVD ($+ A_C$) Unfolding & Full-Covariance Audits

> [!NOTE]
> **Parameterized vs. GEANT4 Matrix Reminder:** The $24 \times 24$ migration matrix and $A_C$ benchmark below (Figure 3) use a **Phase 1 parameterized migration matrix placeholder** (to validate the Wiener-SVD operator algebra prior to MC ingestion). It is **replaced in Phase 2 (`docs/minerva_phase2/`) by the real GEANT4 $24 \times 24$ response matrix** accumulated from Playlist 1A MC.

| Benchmark Configuration *(Phase 1 Parameterized Matrix Placeholder)* | Condition $\kappa(R)$ | $\|U_{\text{WSVD}} R - A_C\|_\infty$ | Wiener Eff. DOF | Wiener-SVD vs. $A_C S_{\text{true}}$ | D'Agostini (4 iter) Max Rel. Bias | Matrix Inv. Max Rel. Bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Real `NukeCC1pip_CH_Wexp` + Real $4\times 4$ Cov** *(Pb-warped prior; parameterized matrix)* | `1.39` | **`1.69e-13`** | **`3.699 / 4`** | **$\chi^2 = 9.49 \times 10^{-23}$** | `33.87%` ($\chi^2 = 12.43$) | `6.44e-16` |
| **24-Cell ($4 \times 6$) Grid Anchored to Real Playlist 1A $p_T$** *(Phase 1 parameterized placeholder — replaced by real GEANT4 $24\times 24$ in Phase 2)* | **`2.82`** | **`3.14e-13`** | **`21.51 / 24`** | **Max rel. err `3.86e-13`** | `0.046%` | `< 1e-13` |

![24x24 Wiener-SVD Additional Smearing Matrix AC and Wiener Filter Spectrum — Phase 1 Parameterized Migration Matrix Placeholder (Replaced by Real GEANT4 24x24 Response Matrix in Phase 2)](./figures/fig3_wiener_svd_ac_and_covariance.png)

---

## 5. Comparisons Across Published MINERvA Nuclear-Target Data (Real On-Disk Tables)

| Published Channel | Paper | Targets & Observable | Audited Real On-Disk `A / CH` Numbers | Nuclear Physics Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **`CCinc`** | `PRL 112, 231801` | C, Fe, Pb / CH vs. $E_\nu$ (`2–20 GeV`) & $x$ (`0–1.5`) | Low-$x$ `[0,0.1)`: `Pb/CH = 0.936 ± 0.041`; High-$x$ `[1.1,1.5)`: `Fe/CH = 1.449 ± 0.095`, `Pb/CH = 1.758 ± 0.103`; vs. $E_\nu$: `Pb/CH ~ 1.07–1.21` | Nuclear shadowing at low $x$ transitions to steep Fermi-motion + SRC/2p2h excess at $x > 1$; $E_\nu$ ratio tracks $N/A$ neutron excess. |
| **`CCDIS`** | `PRD 93, 071101` | C, Fe, Pb / CH vs. $E_\nu$ (`5–50 GeV`) & $x$ (`0–0.75`) | Low-$x$ `[0,0.1)`: `Pb/CH = 0.875 ± 0.084`; High-$x$ `[0.4,0.75)`: `Pb/CH = 1.154 ± 0.076`; $E_\nu > 10\text{ GeV}$: `Pb/CH ~ 1.01–1.04` | Pure DIS isolates shadowing & EMC/antishadowing where GENIE 2.12 base nuclear PDFs underpredict low-$x$ suppression. |
| **`CC0pi` $Q^2_{QE}$** | `PRL 119, 082001` | C, Fe, Pb / CH vs. $Q^2_{QE}$ (`0.15–1.5 GeV^2`) | $Q^2=0.15$: `Fe/CH = 1.559 ± 0.190`, `Pb/CH = 1.454 ± 0.243`; $Q^2=1.10$: `Fe/CH = 0.645 ± 0.180`, `Pb/CH = 0.626 ± 0.175` | Strong low-$Q^2$ 2p2h/nuclear enhancement flipping to high-$Q^2$ FSI suppression relative to GENIE 2.12 base. |
| **ME `NukeCC1pip`** | `PRL 131, 011801` | CH, C, H2O, Fe, Pb ($W_{\exp} < 1.4\text{ GeV}$, $p_{T,\mu}$) | Integrated $\sigma$: `CH 2.42e-39` → `Pb 1.05e-39`; Fit: $\sigma/A \propto A^{-0.238 \pm 0.111}$ ($\sigma_{\text{nuc}} \propto A^{0.76}$) | Opposite sign to low-$Q^2$ CC0$\pi$: pion FSI absorption suppresses heavy-target single-$\pi^+$ by 56%. |
| **ME `NukeCC0pi_2D` & 2023–26** | `PRL 130, 161801`, `PRL 131, 051801`, `PRD 112, 052005`, `PRL 137, 251801` | 5 nuclei 2D $(p_T, p_\parallel)$, Coherent $\pi^+$, ME proton & $\bar{\nu}_\mu$ $A$-scaling | Passive targets experience up to **$\pm 10\%$ NuMI flux shift** on the falling edge vs. tracker CH (`NukeCC0pi_2D/README.txt`) | CH must be reweighted to each passive target's flux before forming `A/CH` ratios; opposing pion-absorption vs. proton-knockout trends motivate our multiplicity measurement. |

---

## 6. Scoped Lean 4 Operator Proofs & Blinded Stop/Go Gates

- **Lean 4 (`lean/AcdsoFormal/Physics.lean` + `AxiomAudit.lean`):** `39` total theorems (`12` physics/HEP theorems, `0` `sorry`, standard axioms only): `multi_universe_cov_symm`, `multi_universe_cov_psd`, `multiplicity_merge_conserves_total`, `multiplicity_sum_rule_exact`, `wiener_filter_bounds`, `wiener_ac_exact_zero_residual`.
- **Blinded Stop/Go Gate Runner (`BlindedCrossSectionGateRunner`):**
  - **Gate 0 (Advisory):** `PASS` (`8/8` Playlist 1A reco branch groups resolved & populated; `DimensionalContract` passed).
  - **GENIE 2.12 Base MC & $E_\nu$ Cross-Checks:** `NEXT STEP #1` (Playlist 1A GENIE 2.12.6 / MnvTune v1 MC not yet pulled; C++17 harvester upgraded with `h_enu_reco`, `h_enu_true`, `h_enu_migration`, `mc_intType` QE/RES/DIS/COH/2p2h, `vtx`, $p_\parallel$, $\theta_\mu$, $Q^2$, $q_3$, `tdead`, and `--region tracker_ch|nuclear_targets|all`).
  - **Gate 1 & Gate 2:** `NOT RUN` (awaiting Playlist 1A GENIE 2.12 MC `~21.4 GB/file` on OSDF).
  - **Unblinding:** `BLINDED (FAIL-CLOSED)` (`BlindingViolationError` verified).

### Machine-Readable Artifacts & Slides in This Run Folder

- [`slides_for_bryan.html`](./slides_for_bryan.html) *(updated interactive 12-slide deck addressing GENIE 2.12 provenance, $E_\nu$ cross-checks, nuclear-target separation & published nuclear comparisons; click **Print / Save PDF** for 16:9 PDF slides)*
- [`slides_for_bryan.md`](./slides_for_bryan.md) *(GitHub-rendered 12-slide deck)*
- [`minerva_multiplicity_report.json`](./minerva_multiplicity_report.json)
- [`figures/`](./figures/) (`fig1` .. `fig4`)
- [`gate_artifacts/`](./gate_artifacts/)
- Native compiled C++17 ROOT6 / MAT harvester: [`../../../cpp/root6_minerva_harvester/`](../../../cpp/root6_minerva_harvester/README.md)
