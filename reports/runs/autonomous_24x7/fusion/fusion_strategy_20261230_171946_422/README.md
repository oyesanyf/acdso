# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_171946_422](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_171946_422)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_171946_422](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_171946_422)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_171946_422
- **Published (UTC)**: 2026-12-30T17:19:46.422281+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 65 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 279055353 (TIC 279055353, sector 61) passed Gate 0 (SNR=9.517873961411485, P=17.533671605422768d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.6846, requires_human_review=True)
- **[astro]** TIC 97407616 (TIC 97407616, sector 1) passed Gate 0 (SNR=60.482678404535534, P=12.011980139685274d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate2:tpf_difference_image_off_target_neb (agreement=0.6115, requires_human_review=True)
- **[astro]** TIC 300511791 (TIC 300511791, sector 1) passed Gate 0 (SNR=14.063277701137661, P=14.060540959752435d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.5656, requires_human_review=True)
- **[astro]** TIC 238921850 (TIC 238921850, sector 5) passed Gate 0 (SNR=11.286115812149385, P=4.86269545268184d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=0.6079, requires_human_review=True)
- **[astro]** TIC 358402454 (TIC 358402454, sector 1) passed Gate 0 (SNR=14.455464230433833, P=18.43205661891484d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=0.5813, requires_human_review=True)
