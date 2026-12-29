# MINERvA Open Data — Next Publishable Papers Queue (Workspace Research Memory)

> **Status:** Paper #1 (*ME nu_mu CC Proton & Charged-Hadron Multiplicity on CH, Higher Resonances, and Passive Nuclear Targets*) shipped on `main` (`22d4f8a`, PR #11, 6/6 CI green `52460717306`) and emailed with the compiled 12-page APS REVTeX 4.2 PDF to Bryan Ramson (`Message ID: 1a2c06eb049b1d72`). The 6 papers below are queued to execute next on the exact same Open Data pipeline.
> **Shared Infrastructure:** Reuses the verified **ACDSO + C++17 CERN ROOT6/MAT (`-DHAVE_PLOTUTILS=1`, zero PyROOT) + NUISANCE (`GENIE 3 AR23/G18_10a/G21_11a`, `NuWro 21.09.2`, `NEUT 5`) + Wiener-SVD (`+ A_C`) + Multi-Universe Covariance + Fail-Closed Blinding Gates + `acdso-discovery` 24/7 Swarm** pipeline in `https://github.com/oyesanyf/acdso`.

---

## Queued Papers (6 Brand-New Publishable Papers from MINERvA Open Data)

### Paper #2 — Dedicated Higher-Resonance CC pi+ / Multi-Pion Paper (1.4 <= W_exp < 1.8 GeV)
- **Physics Target:** Probing higher-order baryon resonances (N*, Delta*) and non-resonant pion backgrounds right above the Delta(1232) region where existing published ME CC1pi+ stops (W_exp < 1.4 GeV). Specifically called out by Bryan Ramson as high-impact physics.
- **Open Data Scope:** ME nu_mu (FHC) CH tracker + passive targets; `improved_nmichel` pion tagging + data-driven high-W (W_exp > 1.8 GeV) background sideband constraint (`alpha_high_W`).
- **Primary Observables:** `d^2 sigma / dp_T dW_exp`, `d sigma / dT_pi`, `d sigma / d theta_pi`, 1pi+ vs. multi-pi yields across `1.4 <= W_exp < 1.8 GeV`, full GENIE +/-1 sigma (`MaRES`, `MvRES`, `NormCCRES`, `Rvn1pi`, `Rvp1pi`, `MFP_pi`) & multi-generator chi2.

### Paper #3 — Nuclear A-Dependence of Proton & Charged-Hadron Multiplicity (C, H2O, Fe, Pb vs. CH)
- **Physics Target:** Directly measures how intranuclear final-state rescattering (FSI) grows with nuclear radius (`A^(1/3)`) across light to heavy nuclei.
- **Open Data Scope:** ME nu_mu (FHC) water-empty (`1A-1G`) and water-filled (`1L-1P`) playlists across `Tracker_CH`, `Targets 1-5` (`C`, `Fe`, `Pb`), and `WaterTarget_H2O`, using shared CH plastic sideband subtraction, per-target NuMI fluxes, and NIM A 743 fiducial nucleon counts `T_A`.
- **Primary Observables:** Target-to-CH multiplicity ratios `[d^2 sigma^A / dp_T dN] / [d^2 sigma^CH / dp_T dN]`, mean multiplicity `<N_p(A)>` & `<N_ch(A)>` scaling vs. `A^(1/3)`, and per-target NUISANCE generator comparisons.

### Paper #4 — Antineutrino (nu_bar_mu, RHC) Proton & Charged-Hadron Multiplicity vs. nu_mu (FHC)
- **Physics Target:** Exceptionally clean isolation of FSI and 2p2h pairing: primary `nu_bar_mu p -> mu+ n` produces a neutron, so emerging final-state protons overwhelmingly originate from intranuclear rescattering, 2p2h emission, or resonance decay.
- **Open Data Scope:** ME nu_bar_mu (RHC, positive-charge `mu+` MINOS match `qp > 0`) vs. ME nu_mu (FHC, `qp < 0`) in the identical CH tracker fiducial volume.
- **Primary Observables:** `d^2 sigma^(nu_bar_mu) / dp_T dN_p`, `d^2 sigma^(nu_bar_mu) / dp_T dN_ch`, and FHC/RHC multiplicity ratios with correlated flux/detector covariance cancellation.

### Paper #5 — Medium-Energy DIS Nuclear Ratios (C, H2O, Fe, Pb / CH) vs. Bjorken x and Q^2
- **Physics Target:** MINERvA's classic DIS nuclear-effect / EMC paper (`arXiv:1601.06313`) used only the Low-Energy (~3 GeV) beam; Medium Energy (~6 GeV) unlocks far higher high-x and high-Q^2 DIS statistics (`W_exp >= 2.0 GeV`, `Q^2 >= 1.0 GeV^2`).
- **Open Data Scope:** ME nu_mu (FHC) + water-filled (`1L-1P`) playlists across `Targets 1-5`, `WaterTarget_H2O`, and `Tracker_CH`.
- **Primary Observables:** `(d sigma^A / dx_Bj) / (d sigma^CH / dx_Bj)` and double-differential `(x_Bj, Q^2)` nuclear ratios testing shadowing, anti-shadowing, and the EMC slope on `C`, `H2O`, `Fe`, `Pb`.

### Paper #6 — Multi-Target & Multi-Proton Transverse Kinematic Imbalance (TKI: delta p_T, delta alpha_T, delta phi_T)
- **Physics Target:** Extends TKI from single-proton CH into heavy nuclei (`Fe`, `Pb`, `C`, `H2O`) and two-proton / resonance topologies to cleanly separate initial-state Fermi motion from intranuclear FSI and 2p2h.
- **Open Data Scope:** ME nu_mu (FHC) `Tracker_CH` + `Targets 1-5` + `WaterTarget_H2O` using dedicated primary + secondary proton kinematics (`MasterAnaDev_proton_*`, `MasterAnaDev_sec_protons_*`) and muon 4-momentum rotated into the NuMI beam frame (`+3.37 deg`).
- **Primary Observables:** `d sigma / d(delta p_T)`, `d sigma / d(delta alpha_T)`, `d sigma / d(delta phi_T)`, and `delta p_TT` across `CH`, `C`, `H2O`, `Fe`, `Pb` for `1p` and `2p` final states.

### Paper #7 — Beam-Energy Evolution of Multiplicity & Hadronization (LE ~3 GeV vs. ME ~6 GeV)
- **Physics Target:** Direct measurement of the transition from resonance dominance to PYTHIA/AGKY hadronization inside the exact same physical detector.
- **Open Data Scope:** Low-Energy (`LE`, `<E_nu> ~ 3 GeV`) + Medium-Energy (`ME`, `<E_nu> ~ 6 GeV`) nu_mu Open Data in the identical CH tracker selection and thresholds.
- **Primary Observables:** Joint LE vs. ME `(N_p, N_ch)` multiplicity distributions as a function of `W_exp`, `Q^2`, and `E_nu`, testing generator hadronization continuity across energy regimes.

---

## Standard Governance & Engineering Checklist (Inherited for All 6 Papers)
1. **Zero Mocks & Strict Scientific Honesty:** Real Fermilab Open Data + real GEANT4 MC + live 0-100 GeV NUISANCE/GENIE/NuWro/NEUT truth runs only.
2. **Fail-Closed Blinding Gates (Gates 0-2):** Wiener-SVD (`+ A_C`) primary + Iterative D'Agostini cross-check; automatic folded-spectrum + public response fallback if multi-track migration fails Gate 2.
3. **Native C++17 ROOT6/MAT Parity (Zero PyROOT):** Verified `max |Delta| = 0` inside `acdso-minerva-mat:latest` (`-DHAVE_PLOTUTILS=1`).
4. **Full Publication Bundle:** REVTeX 4.2 LaTeX + compiled PDF, HEPData YAML/JSON release, GitHub-rendered Markdown with clickable URLs, 12-slide plain-language deck, 6/6 CI green, and formal MINERvA co-spokespersons Gate 0 overlap clearance noted before submission.
