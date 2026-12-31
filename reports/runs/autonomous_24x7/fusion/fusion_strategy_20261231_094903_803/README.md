# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_094903_803](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_094903_803)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_094903_803](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_094903_803)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_094903_803
- **Published (UTC)**: 2026-12-31T09:49:03.803412+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 74 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 259266354 (TIC 259266354, sector 14) passed Gate 0 (SNR=16.553514758263447, P=17.961512844168237d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 219765652 (TIC 219765652, sector 14) passed Gate 0 (SNR=100.4897411191684, P=0.6660060311629217d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate2:centroid_shift_exceeds_3sigma, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 259719464 (TIC 259719464, sector 1) passed Gate 0 (SNR=19.98001932350402, P=17.387688053262796d) but failed adversarial vetting: gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 159449069 (TIC 159449069, sector 74) passed Gate 0 (SNR=11.155124677314065, P=18.488194824543797d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 29834988 (TIC 29834988, sector 4) passed Gate 0 (SNR=9.817719146297142, P=14.816616480804527d) but failed adversarial vetting: gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
