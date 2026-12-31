# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_092109_273](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_092109_273)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_092109_273](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_092109_273)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_092109_273
- **Published (UTC)**: 2026-12-31T09:21:09.273236+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: deterministic_fallback
- **Participating Models**: deterministic_fallback
- **Agreement Score**: 1.0
- **Directives Posted**: 1
- **Quirks Diagnosed**: 5
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
Prioritizing blinded MINERvA 1.4-1.8 GeV higher-resonance unfolding closure, passive nuclear target sideband verification, and bright TESS multi-transit vetting.

### Prioritized Scientific Questions
- **Q1 [minerva]**: Does proton-multiplicity migration in the higher-resonance window (1.4 <= W_exp < 1.8 GeV) remain stable across Wiener-SVD (+A_C) and D'Agostini unfolding as Playlist 1A-1B MC statistics accumulate?
- **Q2 [minerva]**: Are passive nuclear Targets 1-5 (Fe, Pb, C) plastic-sideband subtraction scale factors consistent between upstream and downstream CH scintillator planes?
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 91 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 88569358 (TIC 88569358, sector 20) passed Gate 0 (SNR=98.26909229021724, P=19.513772827377462d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 199632719 (TIC 199632719, sector 14) passed Gate 0 (SNR=13.504388066116508, P=11.01123345557941d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 160195393 (TIC 160195393, sector 14) passed Gate 0 (SNR=1259.779179636274, P=0.5728966007587802d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:sinusoidal_ellipsoidal_modulation, gate2:centroid_shift_exceeds_3sigma, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 313452324 (TIC 313452324, sector 14) passed Gate 0 (SNR=18.228149095856484, P=15.458799020204848d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 147611185 (TIC 147611185, sector 14) passed Gate 0 (SNR=1222.3506593709064, P=0.5524972155502158d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:sinusoidal_ellipsoidal_modulation, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
