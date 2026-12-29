Hi Bryan,

Thank you again for the very clear, constructive review feedback. As you suggested, I kept the archived v1 full-paper draft completely untouched for side-by-side comparison and produced two collaboration-ready documents directly addressing every point you raised:

1. MINERvA Internal Technical Note (attached: minerva_multiplicity_technote.pdf)
2. 16:9 Collaboration Presentation Slides (attached: minerva_collaboration_slides.pdf)

Summary of how each of your four points is addressed using real Fermilab MINERvA ODP minervame1A (238 Data / 12 MC subruns) and water-filled minervame1P (40 Data / 3 MC subruns) data:

1. Resolving Figure 1(a) E_nu Discrepancy & Diagnostic Fit Question:
   - Root cause verified event-by-event: v1 Fig. 1(a) plotted raw unconstrained PPFX (mc_cvweight_total), which sits 9-10% above Fermilab's official nu-e constrained ME NuMI flux (Phi_con / Phi_unc = 0.9047 across 2-8 GeV, Valencia et al., PRD 100, 092001), and omitted systematic bands and ratio panels.
   - Applying exact event-by-event w_nue(E_nu,true) reweighting alongside the constrained PPFX + BeamFocus + muon (+/-1%) + recoil (+/-2%) + target mass (1.4%) + 17 GENIE systematic bands moves the integral E_nu Data/MC ratio from 0.934 (unconstrained v1) to 1.030 (constrained GENIE 2.12 base) and 1.057 (constrained GENIE 2.12 + MnvTune v1, full-cov chi2/dof = 1.18). Every Data/MC plot across all seven inclusive kinematics (E_nu, p_T, p_||, theta_mu, E_recoil, W_exp, Q^2) now includes a bottom Data/MC ratio panel with shaded 1-sigma systematic bands.
   - Fit vs. unfolding clarification: v1 performed unfolding only (no fit). I added a diagnostic linearized Gaussian nuisance-parameter pull fit on E_nu_reco — both floating experimental systematics only (pre-fit full-cov chi2/dof = 3.23, post-fit data chi2/dof = 2.28, max |pull| = 2.03 sigma) and adding six leading GENIE knobs (post-fit data chi2/dof = 0.81, max |pull| = 2.37 sigma). This is strictly diagnostic and is not used to tune MC prior to cross-section extraction.

2. Differential Efficiency, Differential Purity, Cut Waterfall & Explicit Figures of Merit:
   - Computed two-tree (Truth / MasterAnaDev across all 12 full MC subruns) differential efficiency, differential purity, and eff x pur across all seven inclusive observables, proton kinetic energy T_p, proton polar angle theta_p (explicitly showing the 70-110 deg transverse blind zone), MasterAnaDev_proton_score1, pion T_pi, and true multiplicities N_p and N_ch, along with a complete cumulative cut-by-cut waterfall (final inclusive efficiency = 64.8%, sample purity = 96.4%).
   - Defined and compared three explicit PID Figures of Merit (FOM_1 = eff x pur, FOM_2 = S/sqrt(S+B), FOM_3 = eff x pur^2), showing that the frozen cut at 0.23 sits cleanly on the flat 99% FOM_1 plateau while curbing charged-pion misidentification, alongside a four-point unfolding-stability FOM table across T_p >= 125, 150, 200, and 250 MeV.

3. Dimensionality Clarification, Real 2D (p_T, p_||) & (p_T, W_exp) Cross-Checks, and 3D Roadmap:
   - Clarified explicitly that the primary multiplicity measurement is already a simultaneous double-differential 2D extraction in (p_T,mu, N_p) and (p_T,mu, N_ch) (24-cell and merged 18-cell grids), not separate 1D extractions.
   - Added a new real 2D double-differential inclusive benchmark d^2 sigma / (dp_T,mu dp_||,mu) across 6x6 = 36 cells (35 active cells) with full 36x36 systematic covariance and all seven interaction models including five live 100k-event NUISANCE flat trees (constrained MnvTune v1 leads 2D at chi2/dof = 11.42, improving over GENIE 2.12 base 13.33; GENIE 3.04 G18_10a = 12.96; NEUT 5 = 15.09), plus a 2D higher-resonance (p_T,mu, W_exp) cross-check in 1.4 <= W < 1.8 GeV (24 cells, constrained high-W sideband alpha = 1.075).
   - Quantified triple-differential 3D occupancy across 72 cells for both (p_T, p_||, N_p) and (p_T, E_recoil, N_p), showing Playlist 1A vs. full ME exposure (10.61e20 POT, 11.83x): 72/72 cells exceed 50 events and 69/72 exceed 200 events at full ME exposure.

4. Collaboration-Standard Terminology, ODP Provenance & DUNE/RES-SIS Motivation:
   - Removed all custom step-gate shorthand from the v1 draft throughout the Tech Note and slides, replacing it with standard MINERvA collaboration terminology (Sample & Branch Readiness Audit, Inclusive nu_mu CC Benchmark Cross-Check, MC Unfolding Closure & Fake-Data Tests) and explicit Fermilab ODP MAD_minervame1A_* / MAD_minervame1P_* provenance, with a concise mapping table back to v1.
   - Added a focused DUNE + RES-to-SIS transition motivation section and slide citing NuSTEC, Sajjad Athar & Morfin, DUNE TDR, Mosel, MicroBooNE, and MINERvA ME publications (deferring a full journal-style Introduction rewrite until after collaboration discussion).

Permanent Public Links on GitHub (oyesanyf/acdso):
- MINERvA Internal Technical Note PDF: https://github.com/oyesanyf/acdso/blob/main/technote/minerva_multiplicity_technote.pdf
- 16:9 Collaboration Meeting Slides PDF: https://github.com/oyesanyf/acdso/blob/main/technote/minerva_collaboration_slides.pdf
- Tech Note Summary & Figures: https://github.com/oyesanyf/acdso/blob/main/docs/minerva_technote/README.md
- Complete Tech Note Results JSON: https://github.com/oyesanyf/acdso/blob/main/docs/minerva_technote/minerva_technote_results.json
- Run Archive & Standalone HTML Slides: https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_technote_2026-12-29
- Archived v1 Full Paper (preserved untouched): https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf
- HEPData Release (20 YAML/JSON tables): https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata
- Native C++17 ROOT6/MAT Harvester: https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester

Please feel free to circulate both the Tech Note and the 16:9 slides to the collaboration ahead of the meeting, and let me know any follow-up checks or questions the group would like prioritized.

Best regards,
Femi Oyesanya
