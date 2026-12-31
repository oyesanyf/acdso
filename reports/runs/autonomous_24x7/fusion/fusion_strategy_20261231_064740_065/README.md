# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_064740_065](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_064740_065)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_064740_065](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_064740_065)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_064740_065
- **Published (UTC)**: 2026-12-31T06:47:40.065071+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 86 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 256516208 (TIC 256516208, sector 24) passed Gate 0 (SNR=67.46937806410978, P=3.572094095744014d) but failed adversarial vetting: gate1:secondary_eclipse_detected (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 359588615 (TIC 359588615, sector 14) passed Gate 0 (SNR=14.988466095218856, P=14.663157211185991d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 219819747 (TIC 219819747, sector 14) passed Gate 0 (SNR=15.307683074101506, P=14.059253511862808d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.6517, requires_human_review=True)
- **[astro]** TIC 42980456 (TIC 42980456, sector 40) passed Gate 0 (SNR=36.251194828829405, P=1.445348069351173d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:v_shaped_grazing_eb, gate2:tpf_difference_image_off_target_neb (agreement=0.5276, requires_human_review=True)
- **[astro]** TIC 470152814 (TIC 470152814, sector 18) passed Gate 0 (SNR=128.57225286366366, P=12.272946389779772d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.5101, requires_human_review=True)
