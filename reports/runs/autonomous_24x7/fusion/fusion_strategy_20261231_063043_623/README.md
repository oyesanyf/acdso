# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_063043_623](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_063043_623)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_063043_623](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_063043_623)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_063043_623
- **Published (UTC)**: 2026-12-31T06:30:43.623716+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 83 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 399954374 (TIC 399954374, sector 74) passed Gate 0 (SNR=17.58746803210802, P=15.763448555726029d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:momentum_dump_coincident_artifact (agreement=0.6135, requires_human_review=True)
- **[astro]** TIC 271669080 (TIC 271669080, sector 15) passed Gate 0 (SNR=13.571701957922775, P=18.277332683461783d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 350477495 (TIC 350477495, sector 4) passed Gate 0 (SNR=14.336200464575029, P=18.395342925055843d) but failed adversarial vetting: gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=0.6085, requires_human_review=True)
- **[astro]** TIC 270557257 (TIC 270557257, sector 1) passed Gate 0 (SNR=9.418079970405287, P=1.2116608953982182d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 306573321 (TIC 306573321, sector 1) passed Gate 0 (SNR=11.676545434663588, P=12.537319019887011d) but failed adversarial vetting: gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=0.4537, requires_human_review=True)
