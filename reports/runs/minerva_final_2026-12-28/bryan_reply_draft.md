STATUS: UNSENT PART B FOLLOW-UP DRAFT FOR USER REVIEW — DO NOT SEND AUTOMATICALLY

**To:** Bryan Ramson (Fermilab / MINERvA)
**Subject:** Follow-up: MINERvA Playlist 1A Complementary Part B Gap Closures & C++17 ROOT6 Docker Parity (`acdso`)

Hi Bryan,

Following up on the Playlist 1A Pilot package, here is the completed complementary Part B gap-closure and C++17 ROOT6 Docker parity update built strictly from real Fermilab MINERvA Open Data Playlist 1A tuples, public NuMI flux histograms, and published NUISANCE/HEPData tables—with fail-closed blinding governance and explicit flagging of every item that remains collaboration-gated.

### Repository & Permanent Links
- **GitHub Repository:** https://github.com/oyesanyf/acdso
- **Final Analysis Report:** https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/README.md
- **Strict JSON Evidence:** https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/minerva_final_results.json
- **Run Folder & 12-Slide Deck:** https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_final_2026-12-28
- **Native C++17 ROOT6 Harvester (Zero PyROOT):** https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester

---

### 1. Summary of Pilot (Part A) Results on Playlist 1A Open Data
- **Sample & Normalization (`Meta` `POT_Used`):**
  - **DATA:** 33 non-empty subruns (`429,836` reco entries, `55,426` selected CH Tracker events, `POT_Used = 1.3830e+19`).
  - **MC:** 10 full subruns (`1,864,934` reco / `5,441,363` Truth entries, `437,720` selected CH Tracker events, `POT_Used = 9.9769e+19`, `pot_scale = 0.138623`).
  - **MC Provenance:** GENIE 2.12.6 base (`genie_base_mc_present = True`, `mnvtune_v1_weights_present = False`), with 100 real PPFX flux universes, 9 GENIE XSec knobs, 8 GENIE FSI knobs, and real Birks/Bethe-Bloch/MEU/Mass proton shifts.
- **Stop/Go Gates (Fail-Closed Governance):**
  - **Gate 0 (Technical Branch & Unit Audit):** `PASS` (see Gate 0 human collaboration overlap flag below).
  - **Gate 1 (Inclusive `dsigma/dp_T` vs. GENIE 2.12.6 Base):** `FAIL` (`abs chi2/dof = 2.723`, `shape chi2/dof = 3.463`)—expected without `MnvTune v1` RPA/2p2h/non-res-pion weights.
  - **Gate 2 (`N_p` & `N_ch`):** `FAIL` at both 24-cell and 18-cell (`N_p` `min_diag = 0.000` / `0.060`; `N_ch` `min_diag = 0.046` / `0.191`). Both channels remain **strictly blinded on unfolding** and publish complete background-subtracted folded spectra (`D - B`), public GEANT4 24x24 & 18x18 response matrices, two-tree efficiencies, and full multi-universe covariances (`N_p` forward-folded GENIE 2.12 base `abs chi2/dof = 0.764`, `shape = 0.742`; `N_ch` `abs chi2/dof = 2.223`, `shape = 2.031`).
- **Higher-Resonance Window (`1.4 <= W_exp < 1.8 GeV`):**
  - `10,047` Data events (`18.7%` of selected CH Tracker sample) vs. `12,365.9` POT-scaled MC (`Data/MC = 0.812`; GENIE 2.12 composition: `45.6%` RES, `45.5%` DIS, `4.7%` 2p2h, `2.3%` QE, `1.9%` COH), plus real +/-1 sigma sensitivities for `MaRES` (`+11.04%/-10.41%`), `NormCCRES` (`+/-9.14%`), `Rvn1pi` (`+/-6.86%`), and `MFP_pi`.
- **Passive Nuclear Targets (`Targets 1-5`):**
  - Active `Tracker_CH` purity `0.975`; CH-sideband-subtracted `(A/CH)_Data / (A/CH)_MC` double ratios: **C** = `0.858 +/- 0.065`, **Fe** = `0.949 +/- 0.020`, **Pb** = `0.888 +/- 0.019`.

---

### 2. Summary of Complementary Part B Gap Closures
1. **Playlist Coverage & Water-Target Check:** Local cache holds `36/253` DATA `.root` files (`14.2%`) and `11/41` MC `.root` files (`26.8%`; full 41-MC branch-filtered cache ~`200.1 GB`). Playlist 1A is confirmed water-empty (`0` true `mc_targetZ == 8` events in `[5170, 5420]` mm); water-target signal requires water-filled ME playlists (`1L-1P` / `1C-1P` studies).
2. **External Generator Suite & Public `R`/`A_C` Audit:** NuMI constrained CH flux `6.2562e-08 cm^-2/POT` (constrained/unconstrained ratio `0.9049`). Published 1D/other NUISANCE tables are explicitly flagged as incompatible with 2D `(N, p_T)` `R`/`A_C` matrices; `MnvTune v1` is absent in Open Data tuples and external GENIE 3 / NuWro / GiBUU / NEUT tuples are flagged unavailable locally (containerized NUISANCE bridge lives on sibling branch `feat/root6-mat-nuisance-docker`).
3. **Data-Driven `improved_nmichel` & `1.4 <= W_exp < 1.8 GeV` Sideband Constraint:**
   - Michel multiplicity Data/MC ratio: `0 Michel = 0.934 +/- 0.005`, `1 Michel = 0.945 +/- 0.010`, `>=2 Michel = 0.972 +/- 0.015`; overall `data_over_mc_michel_ratio = 1.016 +/- 0.008` (MC true-pion efficiency `0.320`, purity `0.951`).
   - Higher-W sideband scale factor: **`alpha_high_W = 0.8125 +/- 0.0085 (stat) +/- 0.1360 (GENIE)`** (total err `0.1363`), shifting `W_exp < 1.4 GeV` Data/MC from `0.9762` (unconstrained) to `1.0868` (sideband-constrained RES+DIS background).
4. **Two-Proton Merging Control Sample (`0 Michel, W_exp < 1.4 GeV, >=2 reco protons`):** `56` Data vs. `56.0` MC pairs; small-angle (`<30 deg`) share `17.9%` Data vs. `13.9%` MC (`small/wide double ratio = 1.351 +/- 0.703`); `12.7%` of true protons occupy the `70-110 deg` blind polar zone.
5. **Targets 1-5 Cross-Section Prep:** Nominal `T_A` (`C = 9.446e+28`, `Fe = 6.471e+29`, `Pb = 6.304e+29` nucleons using 850 mm apothem & 25 mm seams), per-target flux ratios (`Phi_C/Phi_CH = 1.0120`, `Phi_Fe/Phi_CH = 0.9735`, `Phi_Pb/Phi_CH = 0.9942`), and passive vertex-migration matrix condition number `15.27`. Preliminary flux/nucleon-normalized ratios (`C = 0.154`, `Fe = 0.356`, `Pb = 0.381`) are explicitly marked **uncorrected for target acceptance/efficiency**.
6. **Live C++17 ROOT6 Docker Parity (`HAVE_PLOTUTILS=0`, Zero PyROOT):** Compiled and run in `rootproject/root:6.32.04-ubuntu24.04` against real Playlist 1A DATA (`6,304` events, `843` selected) and MC (`100,000` reco / `292,473` Truth, `23,368` selected) with **`max_abs_diff = 0`** across all 6 physics parity sections (`all_passed = True`). Full `-DHAVE_PLOTUTILS=1` MAT/MAT-MINERvA and NUISANCE Docker integration is handled on sibling branch `feat/root6-mat-nuisance-docker`.

---

### 3. Honest Collaboration-Gated Checklist (Action Items)
1. **Gate 0 Human Collaboration Overlap Check (`PENDING_HUMAN_CONFIRMATION`):** Confirm with you and MINERvA spokespersons/coordinators that ME `nu_mu` CC hadron multiplicity (`N_p`, `N_ch`) does not overlap active internal MINERvA analyses.
2. **Water-Filled Playlists (`1C-1P` / `1L-1P`):** Pull/analyze water-filled Medium-Energy playlists (`1L-1P`) for genuine H2O target cross sections (Playlist 1A is water-empty).
3. **Internal Tunes & External Generators:** `MnvTune v1` central-value weights (absent in Open Data Playlist 1A) and external GENIE 3 / NuWro / GiBUU / NEUT event generations.
4. **Internal Detector Systematics & Target Survey Tables:** Collaboration-internal GEANT4 hadron reinteraction systematic weights (`GeantHadronUniverse`), internal MAT tracking/Michel efficiency tables (`MParamFiles`), and exact as-built Targets 1-5 mass/thickness survey & target-by-target efficiency/unfolding maps.

---

### Generated Attachments for Review
- `docs/minerva_final/README.md` (Full Technical Report + Tables + All 8 Figures)
- `reports/runs/minerva_final_2026-12-28/slides_for_bryan_standalone.html` (Self-contained 12-slide HTML deck with embedded base64 PNG figures)
- `docs/minerva_final/minerva_final_results.json` (Strict JSON summary, `allow_nan=False`)

Best regards,
[Your Name]
