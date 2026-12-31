# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_100054_414](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_100054_414)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_100054_414](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_100054_414)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_100054_414
- **Published (UTC)**: 2026-12-31T10:00:54.415070+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 79 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 32092043 (TIC 32092043, sector 2) passed Gate 0 (SNR=13.385144969282775, P=15.526405398935283d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.5897, requires_human_review=True)
- **[astro]** TIC 261726676 (TIC 261726676, sector 1) passed Gate 0 (SNR=16.484493321636812, P=14.176285042588633d) but failed adversarial vetting: gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.5216, requires_human_review=True)
- **[astro]** TIC 271892595 (TIC 271892595, sector 2) passed Gate 0 (SNR=18.39440600719192, P=15.635814305128738d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.4769, requires_human_review=True)
- **[astro]** TIC 267427710 (TIC 267427710, sector 94) passed Gate 0 (SNR=10.943553676171236, P=10.733382576894584d) but failed adversarial vetting: gate1:v_shaped_grazing_eb, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.558, requires_human_review=True)
- **[astro]** TIC 348503219 (TIC 348503219, sector 26) passed Gate 0 (SNR=21.835633079195414, P=18.463048639592397d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate2:tpf_difference_image_off_target_neb (agreement=0.6683, requires_human_review=True)
