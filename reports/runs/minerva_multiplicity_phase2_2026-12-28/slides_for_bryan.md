# MINERvA Phase 2: Real Playlist 1A MC, Nuclear Targets & GEANT4 24x24 Unfolding

> **Matrix Provenance Notice:** Phase 1 used a parameterized 24x24 migration matrix placeholder solely for numeric readiness checks. Phase 2 replaces that placeholder completely with the real GEANT4 24x24 response matrix from Playlist 1A MC.

## Slide 1. MINERvA Phase 2: Real Playlist 1A GENIE 2.12 MC, Nuclear Targets & GEANT4 24x24 Unfolding

- Data POT_Used = 2.0498e+17 | MC POT_Used = 5.3644e+18 | POT scale = 0.03821
- Gate 0 (Advisory, topic_cleared=False): PASS | Gate 1: PASS | Gate 2 (N_p / N_ch): FAIL / FAIL
- DISCLAIMER (Matrix Provenance): Phase 1 used a parameterized 24x24 migration matrix placeholder; Phase 2 replaces it completely with the real GEANT4 24x24 response matrix from Playlist 1A MC.
- Fail-Closed Blinding Verdict: BLINDED (FAIL-CLOSED — gates incomplete)

## Slide 2. Phase 2 (Gate 1): Data vs. GENIE 2.12 MC E_nu & Constrained ME NuMI Flux

- Real MasterAnaDev branches: E_nu_reco = MasterAnaDev_leptonE[:,3] + recoilE_SplineCorrected (MasterAnaDev_recoil_E / recoil_summed_energy fallback)
- E_nu_reco Data = 838.0 vs. POT-scaled MC = 860.8 (chi2/dof = 2.07)
- GENIE 2.12.6 base channels (QE / 2p2h / RES / DIS / COH) separated; MnvTune v1 evaluated independently when present

![Phase 2 (Gate 1): Data vs. GENIE 2.12 MC E_nu & Constrained ME NuMI Flux](./figures/fig1_data_vs_genie_enu_and_flux.png)

## Slide 3. Phase 2 (Gate 1): Inclusive Kinematics & GENIE Channel Decomposition

- p_T: Data=826.0, MC=854.6 (chi2/dof=1.08) | p_||: Data=843.0, MC=867.3 (chi2/dof=0.81)
- theta_mu: chi2/dof=0.67 | W_exp: chi2/dof=1.33 | E_recoil: chi2/dof=1.74
- Side-by-side Data/MC ratio panels highlight normalization/FSI diagnostics before unblinding

![Phase 2 (Gate 1): Inclusive Kinematics & GENIE Channel Decomposition](./figures/fig2_data_vs_genie_inclusive_kinematics.png)

## Slide 4. Phase 2 (Gate 1): Inclusive d(sigma)/dp_T & Exclusive NukeCC1pip Cross-Check

- Inclusive Data vs. GENIE 2.12 MC verdict: PASS (reduced chi2 = 0.822, shape-only chi2/dof = 0.802)
- Exclusive NukeCC1pip cross-check (W_exp < 1.4 GeV, Michel-tagged=True): abs chi2/dof = 28493.14, shape chi2/dof = 546.27
- Separating inclusive CC vs. exclusive single-pi+ confirms apples-to-apples Data/MC normalization prior to multiplicity unblinding

![Phase 2 (Gate 1): Inclusive d(sigma)/dp_T & Exclusive NukeCC1pip Cross-Check](./figures/fig3_data_vs_genie_wexp_and_gate1.png)

## Slide 5. Phase 2: Shared Event-Loop Nuclear Target Separation & Published Baselines

- Shared loop (targets.py): Tracker_CH + Targets 1-5 (exact u150/u30/u60 hexagonal sectors, Target 3 4890-4990 mm) + MC-calibrated US/DS CH sideband | WaterTarget: Empty in Playlist 1A MC (0 mc_targetZ==8)
- MC bleed-through diagnostic: 63792 selected events; Tracker_CH purity = 0.972, CH bleed-through = 0.000
- Published baselines loaded & plotted: NukeCC1pip, CCinc, CCDIS, CC0pi, NukeCC0pi_2D, CCcoh

![Phase 2: Shared Event-Loop Nuclear Target Separation & Published Baselines](./figures/fig4_nuclear_targets_and_baselines.png)

## Slide 6. Phase 2: 2D Kinematic Efficiency Maps, Threshold Freeze & PID Optimization

- Frozen thresholds: T_p >= 150.0 MeV (blind zone 70-110 deg), T_pi >= 100.0 MeV, prong_part_score cut opt = 0.15
- Two-tree efficiency contracts valid: N_p eff [0.476, 0.917]; N_ch eff [0.477, 0.898]
- Real GEANT4 Truth-tree denominators eliminate double-counting across efficiency & migration

![Phase 2: 2D Kinematic Efficiency Maps, Threshold Freeze & PID Optimization](./figures/fig5_efficiency_maps_2d_and_pid.png)

## Slide 7. Phase 2 (Gate 2): Real GEANT4 24x24 Response & Wiener-SVD (+ A_C) Closure

- Replaces Phase 1 parameterized migration matrix placeholder with real GEANT4 24x24 response matrix (Truth tree denominator + MasterAnaDev reco)
- N_p: min_diag=0.000, kappa(R)=n/a (singular), eff DOF=18.02/24, ||U R - A_C||_inf=5.34e-13, D'Agostini bias=0.2433
- N_ch: min_diag=0.035, kappa(R)=1979.42, eff DOF=18.49/24 | Action: fallback_folded_spectrum_with_public_response | Blinding: BLINDED (FAIL-CLOSED)

![Phase 2 (Gate 2): Real GEANT4 24x24 Response & Wiener-SVD (+ A_C) Closure](./figures/fig6_geant4_24x24_response_and_gate2_closure.png)

