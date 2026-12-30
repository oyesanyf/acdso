# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_202744_915](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_202744_915)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_202744_915](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_202744_915)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_202744_915
- **Published (UTC)**: 2026-12-30T20:27:44.915471+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 87 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 48219876 (TIC 48219876, sector 14) passed Gate 0 (SNR=16.014386912291, P=19.90769297553027d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.5663, requires_human_review=True)
- **[astro]** TIC 372388222 (TIC 372388222, sector 17) passed Gate 0 (SNR=17.927382275440053, P=17.12573906054033d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 332474962 (TIC 332474962, sector 14) passed Gate 0 (SNR=30.52554295809633, P=19.840924453930423d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.6387, requires_human_review=True)
- **[astro]** TIC 233061961 (TIC 233061961, sector 14) passed Gate 0 (SNR=13.98669201773419, P=10.84282689307282d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 280073785 (TIC 280073785, sector 14) passed Gate 0 (SNR=10.957811992323023, P=9.38516817870515d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
