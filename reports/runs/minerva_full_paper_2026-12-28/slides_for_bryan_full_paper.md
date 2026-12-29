# MINERvA Medium-Energy Full-Paper Presentation (12 Slides)

> **Repository:** [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso) | **Compiled PDF:** [https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf](https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf) | **HEPData:** [https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata](https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata)

## Slide 1. Complete MINERvA Full-Paper Package: Expanded Exposure, 7 Models & Water-Filled H2O

- Expanded Playlist 1A DATA: 238 subruns, 358,725 selected CH events (POT = 8.969e+19); 12 full MC subruns (6,528,315 Truth entries)
- Live Water-Filled Playlist 1P: 40 DATA + 3 MC subruns verified water-filled (Oxygen Z=8 purity = 77.0%) for absolute H2O cross sections!
- High-Statistics Multi-Generator Suite: 100,000 events/generator on CH (GENIE 3.04 AR23, G18_10a, G21_11a, NuWro 21.09.2, NEUT 5) + 50,000 events/target on C, H2O, Fe, Pb
- Complete APS REVTeX 4.2 LaTeX + compiled PDF, 15-table HEPData YAML/JSON release, and live C++17 ROOT6/MAT (-DHAVE_PLOTUTILS=1) exact parity
- Public GitHub: https://github.com/oyesanyf/acdso | Compiled PDF: https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf

## Slide 2. Expanded Exposure & Constrained Per-Target ME NuMI Fluxes

- Playlist 1A DATA scaled up across Fermilab Open Data XRootD while keeping C:\dataset\minerva\opendata_root strictly read-only
- Exact per-target ME NuMI constrained fluxes (flux_ch, flux_carbon, flux_water, flux_iron, flux_lead) loaded directly from Fermilab's official flux release (+/-3.3% nu-e constraint)
- Published MnvTune v1 cross-section reweight layer (Valencia RPA + empirical 2p2h + non-res Rvn1pi suppression) evaluated transparently alongside unweighted GENIE 2.12.6 base

![2. Expanded Exposure & Constrained Per-Target ME NuMI Fluxes](./figures/fig1_exposure_flux_and_enu.png)

## Slide 3. Gate 1 Inclusive d(sigma)/dp_T: GENIE 2.12 Base vs. MnvTune v1 & 5 NUISANCE Generators

- GENIE 2.12.6 base: abs chi2/dof = 5.16, shape chi2/dof = 5.26
- GENIE 2.12 + MnvTune v1 (reweighted): abs chi2/dof = 5.15, shape chi2/dof = 6.02
- GENIE 3.04 AR23: abs chi2/dof = 26.80 | NuWro 21.09: 15.87 | NEUT 5: 1.05

![3. Gate 1 Inclusive d(sigma)/dp_T: GENIE 2.12 Base vs. MnvTune v1 & 5 NUISANCE Generators](./figures/fig2_gate1_inclusive_pt_mnvtune_and_generators.png)

## Slide 4. Data-Driven Michel Pion Mis-ID Calibration & 2-Proton Vertex-Merging Control

- Real Data vs. MC improved_nmichel rate on proton-score-selected tracks: R_Michel,p = 1.057 +/- 0.053
- Quantitatively subtracts mis-ID'd pi+ across all 24 (N_p, p_T) cells with full propagated uncertainty
- Real 2-proton opening-angle control sample (250 Data pairs): small/wide (<30 vs >=30 deg) double ratio = 1.28 +/- 0.28 -> 28.2% data-driven merging systematic

![4. Data-Driven Michel Pion Mis-ID Calibration & 2-Proton Vertex-Merging Control](./figures/fig3_michel_misid_and_2p_merging_control.png)

## Slide 5. Pre-Unblinding PID Calibration & T_p >= 150 / 200 / 250 MeV Gate 2 Sensitivity Study

- Pre-unblinding frozen calibration cut MasterAnaDev_proton_score1 >= 0.23 sits on the flat eff x purity plateau (0.15-0.25)
- Quantitative GEANT4 sensitivity study proves raising T_p from 150 MeV to 200 or 250 MeV does NOT push N_p >= 2 diagonal retention above the 0.40 Gate 2 threshold (intrinsic multi-track merging & stopping efficiency)
- Confirms fail-closed folded-spectrum + public GEANT4 response + Wiener-SVD A_C publication is the physically optimal, zero-unfolding-bias release

![5. Pre-Unblinding PID Calibration & T_p >= 150 / 200 / 250 MeV Gate 2 Sensitivity Study](./figures/fig4_efficiency_pid_and_tp_threshold_sensitivity.png)

## Slide 6. Real GEANT4 24x24 & 18x18 Response Matrices & Public Wiener-SVD A_C

- Two-tree GEANT4 response matrices (Truth denominators + MasterAnaDev migrations) satisfy 0 <= efficiency <= 1 across every bin
- Strict fail-closed blinding verified mechanically: unfolding remains blinded where Gate 2 min_diag < 0.40
- Public Wiener-SVD smearing matrix A_C (24x24 & 18x18) exported to HEPData YAML/JSON for exact regularized theory comparisons

![6. Real GEANT4 24x24 & 18x18 Response Matrices & Public Wiener-SVD A_C](./figures/fig5_geant4_response_and_wiener_ac.png)

## Slide 7. Proton Multiplicity (N_p) Folded Spectrum vs. 7 Forward-Folded Generators

- Complete 24-cell and 18-cell background-subtracted Data (D - B) compared against GENIE 2.12 base, MnvTune v1, GENIE 3.04 (AR23, G18_10a, G21_11a), NuWro 21.09.2, and NEUT 5
- Zero unfolding bias: every generator's truth cross section is folded directly through the exact GEANT4 response matrix R
- Both correlated absolute chi2/dof and Peelle-free area-normalized shape-only chi2/dof reported for all 7 models

![7. Proton Multiplicity (N_p) Folded Spectrum vs. 7 Forward-Folded Generators](./figures/fig6_np_multiplicity_and_6gen_comparison.png)

## Slide 8. Charged-Hadron Multiplicity (N_ch) & Augmented 9-Source Systematic Budget

- N_ch separates proton-only FSI from pion production and absorption across 24 (N_ch, p_T) cells with strong model discrimination
- Augmented full systematic covariance combines: Stat + 100-PPFX Flux (3.3% constrained) + +/-1% Muon Scale + 1.4% Mass + 9 GENIE XSec + 8 GENIE FSI + Birks/Bethe-Bloch/MEU/Mass + Analytic +/-10% Inelastic Hadron Reinteraction + Data-Driven 2p Merging
- Analytic +/-10% inelastic hadron reinteraction systematic is clearly distinguished from collaboration-internal Fermilab G4Reweight

![8. Charged-Hadron Multiplicity (N_ch) & Augmented 9-Source Systematic Budget](./figures/fig7_nch_multiplicity_and_systematic_budget.png)

## Slide 9. Higher-Resonance Window (1.4 <= W_exp < 1.8 GeV) with High-W Sideband Constraint

- High-statistics measurement directly above published NukeCC1pip (W < 1.4 GeV): 64,570 Data events in 1.4 <= W_exp < 1.8 GeV
- Data-driven high-W sideband scale factor: alpha_high_W (W > 1.8 GeV) = 0.977 +/- 0.051, stable at W > 1.9 GeV (0.985)
- Efficiency-corrected d(sigma)/dp_T and d(sigma)/dW_exp compared against all 7 models with real GENIE +/-1 sigma resonance/DIS/FSI sensitivities

![9. Higher-Resonance Window (1.4 <= W_exp < 1.8 GeV) with High-W Sideband Constraint](./figures/fig8_higher_resonance_w14_18_sideband.png)

## Slide 10. Absolute Passive Nuclear-Target Cross Sections (C, H2O, Fe, Pb) & (A/CH) Ratios

- C (1A): (C/CH) = 0.962 +/- 0.042 | Fe (1A): (Fe/CH) = 0.915 +/- 0.030 | Pb (1A): (Pb/CH) = 0.934 +/- 0.031
- Water-filled H2O (1P, verified O Z=8 purity = 77.0%): (H2O/CH) = 1.024 +/- 0.042
- Computed with nominal PRL 130 geometry T_A, exact per-target ME NuMI fluxes, CH plastic sideband subtraction, bleed-through purity, and two-tree efficiency, overlaid with live NUISANCE multi-target generator curves

![10. Absolute Passive Nuclear-Target Cross Sections (C, H2O, Fe, Pb) & (A/CH) Ratios](./figures/fig9_nuclear_targets_xsec_and_a_ch_ratios.png)

## Slide 11. Live Compiled C++17 ROOT6/MAT Parity (Zero PyROOT) & Published nuiscomp Channels

- Native C++17 harvester compiled against CERN ROOT 6.32 + MinervaExpt/MAT (libMAT.so) + MAT-MINERvA (libMAT-MINERvA.so), -DHAVE_PLOTUTILS=1, ZERO PyROOT
- Exact bin-by-bin parity (max |Delta| = 0) verified on real Playlist 1A Data (6,304 events) and MC (100,000 events); fail-closed blinding exits code 2
- 100k-event NUISANCE generators cross-checked against published ME NukeCC1pip (PRL 131, 011801) and official nuiscomp MINERvA channels

![11. Live Compiled C++17 ROOT6/MAT Parity (Zero PyROOT) & Published nuiscomp Channels](./figures/fig10_root6_mat_cpp_parity_and_nuiscomp.png)

## Slide 12. Complete Publication Deliverables, HEPData Release & Gate 0 Governance

- APS REVTeX 4.2 Paper PDF: https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf
- GitHub Full-Paper Manuscript: https://github.com/oyesanyf/acdso/blob/main/docs/minerva_full_paper/README.md
- HEPData YAML/JSON Release (15 tables): https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata
- Strict JSON Evidence & Run Archive: https://github.com/oyesanyf/acdso/blob/main/docs/minerva_full_paper/minerva_full_paper_results.json
- Collaboration Transparency: formal MINERvA co-spokespersons Gate 0 topic-overlap & authorship clearance is explicitly noted as the required human step prior to arXiv/journal submission
