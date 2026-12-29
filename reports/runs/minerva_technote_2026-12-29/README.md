# MINERvA Internal Technical Note & Collaboration Review Package

> **Author:** Femi Oyesanya | **Status:** MINERvA Internal Technical Note & Collaboration Meeting Presentation Deck | **Archived v1 Draft Paper:** Preserved untouched at `paper/minerva_multiplicity_paper.pdf` for side-by-side comparison.

## Permanent Public Links (`oyesanyf/acdso`)
- **Compiled MINERvA Internal Technical Note (PDF):** [https://github.com/oyesanyf/acdso/blob/main/technote/minerva_multiplicity_technote.pdf](https://github.com/oyesanyf/acdso/blob/main/technote/minerva_multiplicity_technote.pdf)
- **Compiled 16:9 LaTeX Beamer Collaboration Slides (PDF):** [https://github.com/oyesanyf/acdso/blob/main/technote/minerva_collaboration_slides.pdf](https://github.com/oyesanyf/acdso/blob/main/technote/minerva_collaboration_slides.pdf)
- **Tech Note Results JSON (Strict RFC 8259):** [https://github.com/oyesanyf/acdso/blob/main/docs/minerva_technote/minerva_technote_results.json](https://github.com/oyesanyf/acdso/blob/main/docs/minerva_technote/minerva_technote_results.json)
- **Run Archive & Standalone HTML Slides:** [https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_technote_2026-12-29](https://github.com/oyesanyf/acdso/tree/main/reports/runs/minerva_technote_2026-12-29)
- **Preserved Archived v1 Full Paper (Untouched):** [https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf](https://github.com/oyesanyf/acdso/blob/main/paper/minerva_multiplicity_paper.pdf)
- **HEPData YAML/JSON Data Release (20 Tables):** [https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata](https://github.com/oyesanyf/acdso/tree/main/docs/minerva_full_paper/hepdata)
- **Native C++17 ROOT6/MAT Harvester (Zero PyROOT):** [https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester](https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester)

## Executive Summary of Collaboration Review Cross-Checks

| Review Item | Quantitative Resolution (Real Fermilab ODP `minervame1A` / `minervame1P`) |
|---|---|
| **1. Fig. 1(a) Flux Constraint Solved** | Official Fermilab `Phi_con / Phi_unc = 0.9047` across `2-8 GeV` (`global = 0.9049`). Reweighting MC event-by-event shifts integral `E_nu` Data/MC from `0.934` (unconstrained v1) to `1.030` (constrained base) and `1.057` (constrained MnvTune v1, full-cov `chi2/dof = 1.18`). |
| **2. Diagnostic Gaussian Pull Fit** | Confirmed v1 performed unfolding only (no fit). New diagnostic pull fit on `E_nu_reco` gives pre-fit full-cov `chi2/dof = 3.23` -> post-fit data `chi2/dof = 2.28` (Exp-only, max `|pull| = 2.03 sigma`) and `0.81` (Exp+GENIE, max `|pull| = 2.37 sigma`); diagnostic only, not used to tune MC. |
| **3. Differential Eff./Purity & Explicit FOMs** | Two-tree (`Truth`/`MasterAnaDev`, 12 full MC subruns) differential efficiency & purity across all 7 inclusive variables, `T_p`, `theta_p` (70-110 deg blind zone explicit), `score1`, `T_pi`, `N_p`, `N_ch`; inclusive final `eff = 64.8%`, `purity = 96.4%`; 3 PID FOMs confirm `0.23` lies on the flat 99% `eff*pur` plateau; 4-point `T_p = 125/150/200/250 MeV` stability table. |
| **4. 2D `(p_T, p_||)` & `(p_T, W)` + 3D Roadmap** | Primary multiplicity measurement is already simultaneous 2D `(p_T, N_p)` / `(p_T, N_ch)`. Added real 2D inclusive `d^2 sigma / dp_T dp_||` (`35/36` active cells, full 36x36 cov., 7 models: constrained `MnvTune v1` improves over `GENIE 2.12 base` `13.33 -> 11.42`; `GENIE 3 G18_10a` = `12.96`; `NEUT 5` = `15.09`), real 2D higher-resonance `(p_T, W)` (`alpha_W>1.8 = 1.075`), and exact 3D `(p_T, p_||, N_p)` & `(p_T, E_rec, N_p)` occupancy forecasts (`72/72` cells > 50 events at full ME `10.61e20 POT`). |
| **5. Collaboration Terminology & ODP Provenance** | Replaced v1 internal shorthand (`Gate 0/1/2`) throughout the Tech Note & Slides with standard MINERvA collaboration terminology and explicit ODP `MAD_minervame1A_*` / `MAD_minervame1P_*` provenance. |

## Figures

![Solving v1 Fig. 1(a) with nu-e Flux Constraint](./figures/tn_fig01_enu_flux_constraint_solved.png)

![Inclusive 6-Observable Kinematics With Ratio Panels](./figures/tn_fig02_inclusive_kinematics_ratios.png)

![Diagnostic Gaussian Nuisance Pull Fit](./figures/tn_fig03_nuisance_pull_fit.png)

![Differential Efficiency and Purity Across Inclusive Variables](./figures/tn_fig04_diff_eff_purity_inclusive.png)

![Differential Efficiency and Purity Across Hadron Cut Variables](./figures/tn_fig05_diff_eff_purity_hadrons.png)

![Cut Waterfall and Explicit Proton PID Figures of Merit](./figures/tn_fig06_cut_waterfall_and_pid_fom.png)

![Real 2D Double-Differential Inclusive Cross Section](./figures/tn_fig07_2d_pt_pz_inclusive_slices.png)

![2D Higher-Resonance Cross Section and 3D Feasibility Roadmap](./figures/tn_fig08_2d_higher_res_pt_w_and_3d_roadmap.png)

![Real GEANT4 Response Matrix and Tp Stability FOM](./figures/tn_fig09_response_and_tp_stability.png)

![Joint 2D Proton Multiplicity Forward-Folded Spectra with Ratios](./figures/tn_fig10_np_multiplicity_ratios.png)

![Joint 2D Charged-Hadron Multiplicity and Systematic Budget](./figures/tn_fig11_nch_multiplicity_and_syst_budget.png)

![Michel Pion Mis-ID and Two-Proton Vertex-Merging Controls](./figures/tn_fig12_michel_and_2p_controls.png)

![Passive Nuclear Targets Absolute Cross Sections and A/CH Ratios](./figures/tn_fig13_nuclear_targets_ratios.png)

![C++17 ROOT6/MAT Exact Parity and 1D vs 2D Model Summary](./figures/tn_fig14_root6_mat_parity_and_nuiscomp.png)
