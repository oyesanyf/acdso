# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_124205_410](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_124205_410)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_124205_410](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_124205_410)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_124205_410
- **Published (UTC)**: 2026-12-30T12:42:05.410388+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: deterministic_fallback
- **Participating Models**: deterministic_fallback
- **Agreement Score**: 1.0
- **Directives Posted**: 1
- **Quirks Diagnosed**: 3
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
Prioritizing blinded MINERvA 1.4-1.8 GeV higher-resonance unfolding closure, passive nuclear target sideband verification, and bright TESS multi-transit vetting.

### Prioritized Scientific Questions
- **Q1 [minerva]**: Does proton-multiplicity migration in the higher-resonance window (1.4 <= W_exp < 1.8 GeV) remain stable across Wiener-SVD (+A_C) and D'Agostini unfolding as Playlist 1A-1B MC statistics accumulate?
- **Q2 [minerva]**: Are passive nuclear Targets 1-5 (Fe, Pb, C) plastic-sideband subtraction scale factors consistent between upstream and downstream CH scintillator planes?
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 76 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 159191044 (TIC 159191044, sector 15) passed Gate 0 (SNR=773.2595756624239, P=0.6009044613347302d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:sinusoidal_ellipsoidal_modulation, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 157272202 (TIC 157272202, sector 15) passed Gate 0 (SNR=118.79392369837497, P=13.484587694547596d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:v_shaped_grazing_eb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 138618021 (TIC 138618021, sector 15) passed Gate 0 (SNR=57.44502592966009, P=11.422179641338175d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate2:tpf_difference_image_off_target_neb (agreement=0.63, requires_human_review=True)
