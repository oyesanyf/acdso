# MINERvA Multiplicity, GENIE 2.12 Plan & Nuclear-Target Review (Updated Slides for Bryan)

> **Interactive / Print-to-PDF version:** Open [`slides_for_bryan.html`](./slides_for_bryan.html) in any browser and press **Print / Save PDF** for clean 16:9 landscape slides ready to send by email (or run `python scripts/export_bryan_slides.py` to generate a single-file base64-embedded HTML deck and optional `.pptx`).

---

## Slide 1 — Proton & Charged-Hadron Multiplicity in MINERvA Open Data

**Updated Progress Summary for Bryan Ramson · December 2026**

- **On-Disk Sources:** `612` real files (`223 MB`): NUISANCE/HEPData published releases + **1** Fermilab Playlist 1A DATA run (`run00010066`)
- **GENIE 2.12 Base MC Status:** **NOT PULLED YET** (zero fabricated Data/MC; native ROOT6 harvester ready to ingest)
- **Multiplicity Target:** **Downstream CH Tracker ONLY** (`5980 <= vtx_z <= 8422 mm`, >160 mm past passive Targets 1–5)
- **Primary Unfolding:** **Wiener-SVD (`+ A_C`)** with Iterative D'Agostini & Matrix Inversion cross-checks *(Phase 1 benchmark uses a parameterized migration matrix placeholder, replaced in Phase 2 by the real GEANT4 $24\times 24$ response matrix from Playlist 1A MC)*
- **Blinding Status:** Strictly **LOCKED / BLINDED** until Playlist 1A GENIE 2.12 MC passes Gates 1 & 2

---

## Slide 2 — What Are We Measuring (CH Tracker Multiplicity)

For ~6 GeV $\nu_\mu$ CC interactions in **MINERvA's active hydrocarbon (CH) tracker**, we count escaping protons ($N_p$) and total charged hadrons ($N_{\text{ch}}$) in bins of muon $p_T$, with **no $W$ cut**:

1. **Nuclear Rescattering (FSI):** Hadrons bouncing, losing energy, or absorbing inside carbon reshape $N_p$ and $N_{\text{ch}}$.
2. **Two-Nucleon Knockouts (2p2h):** Correlated nucleon pairs populate $N_p = 2$ at low-to-moderate $p_T$ (alongside pion absorption).
3. **Higher Resonances & Hadronization:** Keeping no $W$ cut captures $1.4 < W < 1.8\text{ GeV}$ resonances and $N_{\text{ch}} \ge 3$ multi-hadron showers.

**Built-in sanity check:** Summing over $N = 0, 1, 2, \ge 3$ must reproduce the published inclusive muon $p_T$ cross section.

---

## Slide 3 — Transparent Data Provenance: What We Pulled vs. What Is Still Missing

| Piece | Exact Source | Status | What Is Inside |
| :--- | :--- | :---: | :--- |
| **Published Cross Sections & Covariances** (`channels/`) | **NUISANCE / HEPData** public MINERvA releases | **ON DISK** | `561` files across `17` families (`CCinc`, `CCDIS`, `CC0pi`, `NukeCC0pi_2D`, `NukeCC1pip`, etc.) — published unfolded tables, not raw AnaTuples. |
| **NuMI Beam Fluxes** (`flux/`) | **NUISANCE / MINERvA** public release | **ON DISK** | `6` ROOT `TH1` histograms; ME constrained $\nu_\mu$ mean $E_\nu = \mathbf{5.96\text{ GeV}}$ (peak **5.85 GeV**). |
| **1 Real Playlist 1A DATA AnaTuple** (`opendata_root/`) | **Fermilab Open Data** (`fndcadoor.fnal.gov`) | **ON DISK (DATA ONLY)** | `MasterAnaDev_data_AnaTuple_run00010066_Playlist.root` (`196 MB`, `6,304` real data events, `3,687` branches, `POT_Used = 2.05e17`). **Zero MC truth branches.** |
| **GENIE 2.12.6 / MnvTune v1 Playlist 1A MC** | **Fermilab Open Data OSDF** (`MC/Playlist1A/`) | **NOT PULLED YET** | Official base simulation + MnvTune v1 weights + MAT universes (`~21 GB/file`). Required for Data/MC $E_\nu$ overlays and Gates 1 & 2. |

> **Direct answer on GENIE 2.12 evidence:** We have **not yet pulled** Playlist 1A GENIE 2.12 MC. We refuse to fake MC overlays, which is why no Data-vs-GENIE 2.12 $E_\nu$ plot was shown yet and why Gates 1 & 2 remain locked.

---

## Slide 4 — GENIE 2.12 Base-Model Extraction & $E_\nu$ Cross-Check Plan

- **Wired into Native C++17 ROOT6 Harvester (`minerva_multiplicity_harvester.cpp`):**
  - Books `h_enu_reco` from $E_{\nu,\text{reco}} = E_\mu + E_{\text{recoil}}$ (`MasterAnaDev_leptonE[3] + recoilE_SplineCorrected`, matching `CVUniverse.h`) across 12 ME bins (`0–50 GeV`).
  - On **MC ONLY**, binds `mc_incomingE`, `mc_intType`, and `mc_targetZ` to book `h_enu_true`, `h_enu_migration` (2D), and GENIE 2.12 channel templates (**QE=1, RES=2, DIS=3, COH=4, 2p2h=8**).
  - Writes `"genie_base_mc_present": true/false` directly from branch verification — never fabricates MC on DATA.
- **Standard MINERvA Paper & TechNote Data/MC Cross-Checks:**
  - POT & ME flux normalization (`PRD 104 092007`, `MINERvA-101-Cross-Section`).
  - Vertex uniformity (`vtx_x, vtx_y, vtx_z`), dead time (`tdead <= 1`), MINOS curvature match.
  - Inclusive muon $p_T$, $p_\parallel$, $\theta_\mu$, $Q^2$, $q_3$, $W_{\exp}$, and $E_{\nu,\text{reco}}$ vs. **both GENIE 2.12 base and MnvTune v1** (`PRD 101 112007`, `PRD 100 072005`, `PRL 116 071802`).

---

## Slide 5 — First Look at Real Playlist 1A DATA (`run00010066`, Blinded)

- Applying the official 6 `MINERvA-101-Cross-Section` CH-tracker cuts selects **843 / 6,304 events (13.37%)**, peaking at **$p_{T,\mu} = 0.40\text{–}0.55\text{ GeV/c}$**.
- **26.3%** of selected events carry $\ge 1$ Michel tag (`improved_nmichel`), ready for pion mis-ID calibration.
- Next plot once MC arrives: POT-normalized **GENIE 2.12 base + MnvTune v1** overlay on both $E_{\nu,\text{reco}}$ and $p_{T,\mu}$.

![Real NuMI flux and Playlist 1A inclusive muon pT](./figures/fig1_numi_flux_and_playlist1a_cutflow.png)

---

## Slide 6 — How Nuclear Targets Are Separated in MINERvA

> **Key Clarification:** Our **multiplicity measurement is strictly downstream CH Tracker ONLY** (`5980 <= vtx_z <= 8422 mm`, Modules 27–79, apothem $\le 850\text{ mm}$). The multi-target (`CH, C, H2O, Fe, Pb`) plots came from **published MINERvA `NukeCC1pip` tables** — not from our single Playlist 1A CH data run.

When separating MINERvA's upstream passive nuclear targets (`z < 5850 mm`), our C++17 ROOT6 harvester (`--region tracker_ch|nuclear_targets|all`) implements:

1. **Longitudinal $z$-Plane Windows:** Target 1 (`4481 mm`, Fe/Pb), Target 2 (`4702 mm`, Fe/Pb), Target 3 (`4923 mm`, C/Fe/Pb), Water Target (`5170–5420 mm`, $\text{H}_2\text{O}$), Target 4 (`5645 mm`, Pb), Target 5 (`5778 mm`, Fe/Pb) — all **>160 mm upstream** of the CH tracker.
2. **Transverse $(x,y)$ Sector Cuts + 25 mm Seam Buffer:** Excludes vertices near internal Fe/Pb/C boundaries inside composite targets (`classify_detector_region()`).
3. **CH Plastic Sideband Subtraction (`PlasticSideband_US_DS`):** Active scintillator planes immediately upstream/downstream of each passive foil constrain and subtract mis-reconstructed CH spillover.
4. **Target-Specific NuMI Flux Reweighting (`PRL 130 161801`):** Passive targets experience up to **$\pm 10\%$ flux shifts** on the falling edge relative to tracker CH; CH must be flux-reweighted to each target before forming `A/CH` ratios, cross-checked via `mc_targetZ` (`Z = 1, 6, 8, 26, 82`).

---

## Slide 7 — Comparisons Across Published MINERvA Nuclear-Target Data

| Published Paper | Targets & Observable | Real Audited On-Disk Numbers (`A / CH`) | Nuclear Physics Takeaway |
| :--- | :--- | :--- | :--- |
| **`CCinc`** (`PRL 112 231801`) | C, Fe, Pb / CH vs. $E_\nu$ (`2–20 GeV`) & $x$ (`0–1.5`) | Low-$x$ `[0,0.1)`: **Pb/CH = `0.936 ± 0.041`**; High-$x$ `[1.1,1.5)`: **Fe/CH = `1.449`**, **Pb/CH = `1.758 ± 0.103`** | Low-$x$ shadowing flips to steep Fermi-motion + SRC/2p2h excess at $x > 1$; vs. $E_\nu$, `Pb/CH ~ 1.11` reflects $N/A$ neutron excess. |
| **`CCDIS`** (`PRD 93 071101`) | C, Fe, Pb / CH vs. $E_\nu$ (`5–50 GeV`) & $x$ (`0–0.75`) | Low-$x$ `[0,0.1)`: **Pb/CH = `0.875 ± 0.084`**; High-$x$ `[0.4,0.75)`: **Pb/CH = `1.154 ± 0.076`**; $E_\nu > 10\text{ GeV}$: `1.01–1.04` | Pure DIS confirms shadowing & EMC/antishadowing where GENIE 2.12 base underpredicts low-$x$ suppression. |
| **`CC0pi` $Q^2_{QE}$** (`PRL 119 082001`) | C, Fe, Pb / CH vs. $Q^2_{QE}$ (`0.15–1.5 GeV^2`) | $Q^2=0.15$: **Fe/CH = `1.559 ± 0.190`**, **Pb/CH = `1.454 ± 0.243`**; $Q^2=1.10$: **Fe/CH = `0.645`**, **Pb/CH = `0.626 ± 0.175`** | Sharp low-$Q^2$ 2p2h/nuclear enhancement flipping to high-$Q^2$ FSI suppression vs. GENIE 2.12 base. |
| **ME `NukeCC1pip`** (`PRL 131 011801`) | CH, C, H2O, Fe, Pb ($W_{\exp} < 1.4\text{ GeV}$, $p_{T,\mu}$) | Integrated $\sigma$: **CH `2.42` → Pb `1.05` $\times 10^{-39}$**; Fit: **$\sigma/A \propto A^{-0.238 \pm 0.111}$** ($\sigma \propto A^{0.76}$) | Opposite sign to low-$Q^2$ CC0$\pi$: strong surface pion FSI absorption cuts Pb single-$\pi^+$ by **56%**. |
| **ME `NukeCC0pi_2D` & 2023–26 Results** | `PRL 130 161801`, `PRL 131 051801`, `PRD 112 052005`, `PRL 137 251801` | Flux-matched 2D $(p_T, p_\parallel)$ on 5 nuclei; Coherent $\pi^+ \propto A^{1/3}$; ME proton & $\bar{\nu}_\mu$ $A$-scaling | Models struggle to explain pion absorption and multi-proton knockout simultaneously. |

> **Why this motivates multiplicity:** Heavy nuclei absorb pions (`NukeCC1pip` $\propto A^{-0.24}$) while enhancing low-$Q^2$ CC0$\pi$ & knocked-out nucleons (`Fe/Pb` +45–56%) — migrating events from $N_\pi \ge 1$ directly into $N_p \ge 2$!

---

## Slide 8 — Higher Resonances & Non-Resonant Pions ($1.4 < W < 1.8\text{ GeV}$)

- Published 6 GeV MINERvA `NukeCC1pip` stops at $W < 1.4\text{ GeV}$ ($\Delta(1232)$) and scales as $\sigma_{\text{nucleus}} \propto A^{0.76 \pm 0.11}$.
- Real Playlist 1A CH-tracker data places **158 / 815 events (19.4%)** directly in **$1.4 \le W < 1.8\text{ GeV}$** ($P_{11}(1440)$, $D_{13}(1520)$, $S_{11}(1535)$ + non-resonant pions; ~800k events in full exposure).
- Literature integrated: `arXiv:1606.07127`, `arXiv:1910.03791`, `arXiv:1711.02403`, `arXiv:2203.15594`.
- *(Note: Phase 1 unfolding readiness in Slide 9 uses a parameterized migration matrix placeholder; Phase 2 replaces it with the real GEANT4 $24 \times 24$ response matrix from Playlist 1A MC.)*

![Published MINERvA NukeCC1pip Wexp baseline and Playlist 1A Wexp regimes](./figures/fig2_higher_resonances_w_region.png)

---

## Slide 9 — Primary Unfolding: Wiener-SVD ($+ A_C$) with D'Agostini Cross-Check

> **Explicit Matrix Provenance Reminder:** The $24 \times 24$ $A_C$ matrix shown here is a **Phase 1 parameterized migration matrix placeholder** for methodology verification; it is **replaced in Phase 2 by the real GEANT4 $24 \times 24$ response matrix from Playlist 1A MC**.

- **Wiener-SVD (`arXiv:1705.03568`)** is primary; **Iterative D'Agostini** & **Matrix Inversion** are cross-checks.
- Under prior mismatch on real `NukeCC1pip`, 4-iteration D'Agostini had **33.9%** max relative bias ($\chi^2 = 12.4$), whereas multiplying generator truth by $A_C$ achieves **zero regularization bias** ($\chi^2 = 9.5 \times 10^{-23}$).
- Phase 1 parameterized 24-cell ($4 \times 6$) grid stability: condition number $\kappa = \mathbf{2.82}$, retaining **21.5 / 24** effective independent bins.

![24x24 Wiener-SVD additional smearing matrix AC and Wiener filter — Phase 1 parameterized migration matrix placeholder (replaced in Phase 2 by real GEANT4 24x24 response matrix)](./figures/fig3_wiener_svd_ac_and_covariance.png)

---

## Slide 10 — Full 24×24 Uncertainties & Detector Diagnostics

- **All 10 systematic error families wired:** Flux (3.3%), muon energy scale (1%), target mass (1.4%), detector hadron reinteraction, Birks/$dE/dx$/proton score, tracking/prong merging, FSI, 2p2h, RES/DIS/hadronization, and unfolding spread.
- **Peelle-free shape-only $\chi^2$:** Verified across 20 real MINERvA matrices (+10% overall normalization shift gives ~0 shape $\chi^2$).
- Real Playlist 1A proton/pion scores and Michel electron counts are populated and audited.

![Real Playlist 1A proton/pion PID scores and Michel electron counts](./figures/fig4_playlist1a_pid_birks_diagnostics.png)

---

## Slide 11 — Native Compiled C++17 ROOT6 / MAT Architecture (Zero PyROOT)

- **Native C++17 Harvester (`cpp/root6_minerva_harvester/`):** Compiles via CMake or `root-config` Makefile (`TChain`, `TTreeReader`, `ROOT::EnableImplicitMT()`, `TH1D`, `TH2D`, `TMatrixD`, optional `-DHAVE_PLOTUTILS=1` `PlotUtils::MnvH1D`). Zero PyROOT.
- **Upgraded for GENIE 2.12 & Target Separation:** Books `h_enu_reco`, `h_enu_true`, `h_enu_migration`, GENIE 2.12 channels (QE/RES/DIS/COH/2p2h), `vtx x/y/z`, `p_||`, `theta_mu`, `Q^2`, `q_3`, `tdead`, plus `--region tracker_ch|nuclear_targets|all` (`classify_detector_region()` + US/DS plastic sidebands + `mc_targetZ`).
- **Fail-Closed Blinding & Scoped Lean 4:** Refuses `--unblind-multiplicity` without `--gates-verified`; Lean 4 checks only software math invariants (covariance PSD, sum-rule conservation, Wiener $[0,1]$ bounds).

---

## Slide 12 — Validation Gates & Immediate Next Steps

| Stage / Gate | Exact Requirement | Status |
| :--- | :--- | :---: |
| **Gate 0** *(Advisory)* | 8/8 reco branch groups populated, flux units checked, provenance documented | **PASSED (DATA)** |
| **GENIE 2.12 $E_\nu$ Cross-Checks** | Pull Playlist 1A MC (`GENIE 2.12 base + MnvTune v1`), overlay Data/MC in $E_\nu$, `vtx`, $p_\parallel$, $\theta_\mu$, $Q^2$, $q_3$ vs. published MINERvA checks | **NEXT STEP #1** |
| **Gate 1 & Gate 2** *(Required)* | Reproduce published inclusive $p_T$ within covariance; freeze $(T,\theta)$ thresholds on MC; pass split-half + alternate-model Wiener-SVD closure | **WAITING FOR MC** |
| **Unblinding & Publication** | Open CH-tracker $N_p$ & $N_{\text{ch}}$ spectra on Playlist 1A → full 4.1M exposure + publish $A_C$, $24\times 24$ covariance, and $1.4 < W < 1.8\text{ GeV}$ tests | **BLINDED (LOCKED)** |
