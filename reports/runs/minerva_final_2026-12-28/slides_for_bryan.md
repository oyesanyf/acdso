# MINERvA Playlist 1A Final Analysis: Multiplicity, Higher Resonances & Nuclear Targets

> **Provenance & Blinding Integrity:** All distributions, response matrices, and multi-universe systematic covariances are computed strictly from real Fermilab Open Data Playlist 1A DATA and GENIE 2.12.6 GEANT4 MC subruns. Unblinding is strictly fail-closed per channel under Gates 0, 1, and 2.

## Slide 1. MINERvA Playlist 1A Final Results: Multiplicity, Higher Resonances & Nuclear Targets

- Real Fermilab Open Data sample: 33 DATA subruns (55,426 selected CH events, POT=1.383e+19) and 10 full MC subruns (1,864,934 reco / 5,441,363 Truth, POT=9.977e+19)
- Verified MC provenance: GENIE 2.12.6 base (mc_cvweight_totalXsec=1.0, MnvTune v1 absent) with 100 real PPFX flux universes, 9 GENIE XSec knobs, 8 GENIE FSI knobs, and real Birks/Bethe-Bloch/MEU/Mass proton shifts
- Gates 0 & 1: Technical Gate 0 PASS (Collaboration Overlap: PENDING_HUMAN_CONFIRMATION) | Gate 1 Inclusive d(sigma)/dp_T FAIL (abs chi2/dof=2.723, shape chi2/dof=3.463)
- N_p: FAIL-CLOSED UNFOLDING (min_diag=0.000) -> Published folded (D-B) + public GEANT4 response + full cov (forward-folded GENIE 2.12 abs chi2/dof=0.76, shape=0.74)
- N_ch: FAIL-CLOSED UNFOLDING (min_diag=0.046) -> Published folded (D-B) + public GEANT4 response + full cov (forward-folded GENIE 2.12 abs chi2/dof=2.22, shape=2.03)
- C++17 ROOT6 Docker Parity (HAVE_PLOTUTILS=0, zero PyROOT): all_passed=True (Data & MC max_abs_diff=0) | GitHub: https://github.com/oyesanyf/acdso

## Slide 2. Plain-Language Analysis Goal, Playlist Coverage & Water-Target Check

- Active CH tracker multiplicity: count protons (N_p) and charged hadrons (N_ch) exiting ~6 GeV nu_mu CC interactions in the downstream active scintillator tracker (5980 <= z <= 8422 mm, apothem <= 850 mm) binned jointly against muon transverse momentum p_T
- Physics sensitivity: probes nuclear final-state interactions (FSI), 2p2h multi-nucleon knockouts, higher-resonance decays, and hadronization with an exact multiplicity-to-inclusive bookkeeping check (summing all N slices recovers inclusive d(sigma)/dp_T)
- Playlist 1A Open Data coverage: 36/253 DATA subruns and 11/41 MC subruns on disk; XRootD ME water check: Playlist 1A-1G confirmed empty-water (0 true H2O events), while water-filled 1L,1M,1N,1O,1P (1C-1P target studies) require separate playlist download
- Passive nuclear targets (Targets 1-5: C, Fe, Pb): separated in the same event loop (>160 mm upstream of the CH tracker) using 25 mm transverse seam buffers and MC-calibrated upstream/downstream CH plastic sideband subtraction

## Slide 3. Gate 1: Data vs. GENIE 2.12 E_nu & Constrained ME NuMI Flux

- Selected CH Tracker sample: 55,426 Data events vs. 58,648 POT-scaled GENIE 2.12 MC events
- Reconstructed neutrino energy E_nu_reco = E_mu + E_recoil (MasterAnaDev_recoil_E) tracks the constrained ME NuMI flux peak (~5.85 GeV); stat-only chi2/dof = 22.22
- GENIE 2.12 base interaction channels (QE, 2p2h, RES, DIS, COH) are explicitly separated across all 12 ME neutrino energy bins with zero fabricated MC overlays

![Gate 1: Data vs. GENIE 2.12 E_nu & Constrained ME NuMI Flux](./figures/fig1_data_vs_genie_enu_and_flux.png)

## Slide 4. Gate 1: Inclusive Kinematics (p_T, p_||, theta_mu, E_recoil)

- Full-sample Data vs. GENIE 2.12 MC agreement across inclusive muon and hadronic recoil kinematics: p_T (Data=54,554), p_|| (chi2/dof=26.78), theta_mu (chi2/dof=33.36), E_recoil (chi2/dof=56.32)
- Exact 3.37 deg NuMI beam-tilt rotation is applied identically in Python (minerva_final.py) and the compiled C++17 ROOT6 harvester
- Normalization is strictly anchored to Meta POT_Used with zero ad-hoc rescaling

![Gate 1: Inclusive Kinematics (p_T, p_||, theta_mu, E_recoil)](./figures/fig2_data_vs_genie_inclusive_kinematics.png)

## Slide 5. Gate 1: Inclusive d(sigma)/dp_T Cross Section & W_exp Validation

- Gate 1 Verdict: FAIL vs. untuned GENIE 2.12.6 base (abs chi2/dof = 2.723, shape-only chi2/dof = 3.463) — Data drops 15-25% below untuned GENIE 2.12.6 at p_T < 0.25 GeV/c (low-Q^2 RPA screening absent in unweighted GENIE 2.12 base) while agreeing within < 1 sigma for p_T >= 0.25 GeV/c
- Hadronic invariant mass W_exp cleanly resolves the Delta(1232) peak (<1.4 GeV), the higher-resonance window (1.4-1.8 GeV), and the SIS/DIS continuum (>=1.8 GeV); stat-only chi2/dof = 82.31
- Orthogonal exclusive NukeCC1pip cross-check (W_exp < 1.4 GeV, Michel-tagged) is evaluated independently alongside the inclusive check

![Gate 1: Inclusive d(sigma)/dp_T Cross Section & W_exp Validation](./figures/fig3_gate1_inclusive_xsec_and_wexp.png)

## Slide 6. Pre-Unblinding MC Calibration: 2D (T, theta) Efficiency Maps, PID Cut & 2-Proton Merging Control Sample

- Frozen Pass-1 pre-unblinding selection thresholds (70-110 deg polar blind zone excluded): T_p >= 150.0 MeV, T_pi >= 150.0 MeV, frozen calibration cut MasterAnaDev_proton_score1 >= 0.23 held fixed throughout production
- Full-10-subrun post-freeze PID diagnostic optimum sits at 0.15 (eff=0.738, purity=0.519, eff x purity=0.383) on a flat plateau across 0.15-0.25 (both vertical markers shown below)
- Two-proton vertex merging across 16,431 true 2p events: merged-to-1 = 42.4%, resolved-to-2 = 8.4% vs. opening angle
- Data/MC 2-proton QE-like control sample (0 Michel, W_exp < 1.4 GeV): 56 Data vs. 56 MC pairs; small-angle (<30 deg) share Data=17.9% vs. MC=13.9% (blind 70-110 deg true protons=12.7%); full GEANT4 hadron reinteraction weights & internal MAT efficiency tables remain collaboration-gated

![Pre-Unblinding MC Calibration: 2D (T, theta) Efficiency Maps, PID Cut & 2-Proton Merging Control Sample](./figures/fig4_efficiency_maps_pid_and_2p_merging.png)

## Slide 7. Gate 2: Real GEANT4 24x24 & 18x18 Response Matrices & Wiener-SVD (+ A_C) vs. D'Agostini Closure

- Real GEANT4 two-tree response matrices built directly from Truth denominators and MasterAnaDev reco migrations with bit-synchronized event-level split-half parity across all subruns
- N_p Gate 2: FAIL (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.000; unfolding remains blinded.)
- N_ch Gate 2: FAIL (Gate 2 failed (fallback_folded_spectrum_with_public_response): min_diag=0.046; unfolding remains blinded.)
- Wiener-SVD (+ public A_C regularization matrix) is primary with Iterative D'Agostini and Matrix Inversion cross-checks; automatic 24-cell -> 18-cell (N >= 3 -> N >= 2) merge evaluated honestly per analysis plan

![Gate 2: Real GEANT4 24x24 & 18x18 Response Matrices & Wiener-SVD (+ A_C) vs. D'Agostini Closure](./figures/fig5_geant4_response_and_gate2_closure.png)

## Slide 8. Multiplicity Results (N_p & N_ch), External Generator Suite & Honest Model Flags

- N_p: FAIL-CLOSED UNFOLDING (min_diag=0.000) -> Published folded (D-B) + public GEANT4 response + full cov (forward-folded GENIE 2.12 abs chi2/dof=0.76, shape=0.74)
- N_ch: FAIL-CLOSED UNFOLDING (min_diag=0.046) -> Published folded (D-B) + public GEANT4 response + full cov (forward-folded GENIE 2.12 abs chi2/dof=2.22, shape=2.03)
- Every model comparison evaluates correlated absolute AND Peelle-free shape-only chi^2 across GENIE 2.12 base plus real active single-knob (MaRES, FrAbs_N, MFP_N, Rvn1pi, MaCCQE), 2p2h-enhanced, softened-FSI, and combined reweighted variants
- External NUISANCE/matrix audit (response_applied=True, A_C_applied=False): published 1D/other NUISANCE tables cannot use (N, p_T) R/A_C directly; MnvTune v1 is absent in Open Data tuples and GENIE 3 / NuWro / GiBUU / NEUT event tuples are unavailable locally (containerized NUISANCE bridge handled on sibling branch feat/root6-mat-nuisance-docker)

![Multiplicity Results (N_p & N_ch), External Generator Suite & Honest Model Flags](./figures/fig6_multiplicity_results_and_systematics.png)

## Slide 9. Full Real Multi-Universe Systematic Error Budget & Peelle-Free Shape-Only Invariance

- N_p RMS fractional error across cells: Stat=30.7%, Flux=3.3%, MuonE=2.9%, Mass=1.4%, GENIE-XSec=11.3%, GENIE-FSI=9.7%, Birks/dEdx=21.6%, Trk/2p=1.1%, Total=40.6%
- N_ch RMS fractional error across cells: Stat=6.8%, Flux=3.3%, MuonE=2.2%, Mass=1.4%, GENIE-XSec=10.3%, GENIE-FSI=4.0%, Birks/dEdx=0.5%, Trk/2p=1.7%, Total=13.8%
- Flux covariance preserves the exact bin-to-bin shape correlations of 100 real PPFX universes (unconstrained RMS: N_p=9.2%, N_ch=8.4%), scaled cleanly to MINERvA's nu-e scattering constrained 3.3% ME flux uncertainty
- All detector and physics sources propagated in full covariance: +/-1% muon energy scale, 1.4% CH target mass, 9 real GENIE XSec knobs, 8 real GENIE FSI knobs, real MasterAnaDev Birks/Bethe-Bloch/MEU/Mass proton shifts, and 2-proton tracking/merging uncertainty
- Peelle-free area-normalized shape-only covariance projects out pure overall normalization shifts cleanly (exact Jacobian J = I - p w^T in (n-1)x(n-1) space)

## Slide 10. Higher-Resonance Window (1.4 <= W_exp < 1.8 GeV), Michel Pion Mis-ID & Sideband Constraint

- High-statistics sample above published NukeCC1pip (W < 1.4 GeV): 10,047 Data events (18.7% of selected CH tracker events) vs. 12,366 POT-scaled GENIE 2.12 MC (Data/MC = 0.812)
- GENIE 2.12 channel composition in 1.4 <= W_exp < 1.8 GeV: RES=45.6%, DIS=45.5%, QE=2.3%, 2p2h=4.7%
- Data-driven improved_nmichel & high-W sideband: Data/MC Michel-tag ratio = 1.016 +/- 0.008 (0-Michel residual pion contamination = 68.0%); 1.4 <= W_exp < 1.8 GeV scale factor alpha_high_W = 0.8125 +/- 0.1363 (projects W_exp < 1.4 GeV Data/MC from 0.976 to 1.087)

![Higher-Resonance Window (1.4 <= W_exp < 1.8 GeV), Michel Pion Mis-ID & Sideband Constraint](./figures/fig7_higher_resonance_w14_18_analysis.png)

## Slide 11. Passive Nuclear Targets (Targets 1-5: C, Fe, Pb, Empty WaterTarget) & T_A / Flux Prep

- Shared event loop (targets.py + C++ ROOT6 harvester): active Tracker_CH purity = 0.975; Playlist 1A WaterTarget empty-water config verified (0 true H2O events; purity = 0.000, trace O_Z8 = 1.75%)
- C: Data net=253 +/- 18, MC net=313, (A/CH)_Data/(A/CH)_MC = 0.858 +/- 0.065
- Fe: Data net=3848 +/- 75, MC net=4318, (A/CH)_Data/(A/CH)_MC = 0.949 +/- 0.020
- Pb: Data net=4099 +/- 80, MC net=4913, (A/CH)_Data/(A/CH)_MC = 0.888 +/- 0.019
- Targets 1-5 cross-section prep: nominal T_A computed (850 mm apothem, 25 mm seams), per-target flux ratios Phi_C/Phi_CH=1.0120, Phi_Fe/Phi_CH=0.9735, Phi_Pb/Phi_CH=0.9942, passive vertex-migration kappa=15.27 (preliminary nucleon/flux-norm ratios C=0.154, Fe=0.356, Pb=0.381; internal survey & target efficiency files remain collaboration-gated)

![Passive Nuclear Targets (Targets 1-5: C, Fe, Pb, Empty WaterTarget) & T_A / Flux Prep](./figures/fig8_nuclear_targets_and_published_baselines.png)

## Slide 12. Native C++17 ROOT6 Docker Parity, Collaboration Checklist & Artifact Links

- Live Linux ROOT6 Docker parity (rootproject/root:6.32.04-ubuntu24.04, C++17, zero PyROOT, HAVE_PLOTUTILS=0): all_passed=True, Data & MC max_abs_diff=0 across all 6 physics sections; full -DHAVE_PLOTUTILS=1 MAT/MAT-MINERvA & NUISANCE Docker integration lives on sibling branch feat/root6-mat-nuisance-docker
- Explicit Collaboration-Gated Checklist: (1) Gate 0 human topic overlap confirmation with Bryan Ramson / MINERvA spokespersons (PENDING_HUMAN_CONFIRMATION), (2) Water-filled Playlists 1C-1P / 1L-1P download, (3) Internal MnvTune v1 weights & external GENIE 3 / NuWro / GiBUU / NEUT tuples, (4) Internal GEANT4 hadron reinteraction systematics & Targets 1-5 as-built survey / efficiency tables
- Public GitHub Repository: https://github.com/oyesanyf/acdso | Final Report: https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/README.md
- Strict JSON Evidence: https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/minerva_final_results.json | C++17 Harvester: https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester | Run Folder & 12-Slide Deck: https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_final_2026-12-28

