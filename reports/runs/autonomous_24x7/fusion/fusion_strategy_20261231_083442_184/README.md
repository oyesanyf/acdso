# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_083442_184](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_083442_184)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_083442_184](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_083442_184)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_083442_184
- **Published (UTC)**: 2026-12-31T08:34:42.185059+00:00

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
- **[astro]** TIC 299943844 (TIC 299943844, sector 1) passed Gate 0 (SNR=12.412710957938605, P=19.499707783880982d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 125755119 (TIC 125755119, sector 42) passed Gate 0 (SNR=460.8091426344556, P=0.9660133141013205d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:sinusoidal_ellipsoidal_modulation, gate2:centroid_shift_exceeds_3sigma (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 232084837 (TIC 232084837, sector 1) passed Gate 0 (SNR=53.521648332194395, P=1.084068374000793d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:sinusoidal_ellipsoidal_modulation, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 177113903 (TIC 177113903, sector 1) passed Gate 0 (SNR=18.01463414974941, P=13.12414554919996d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=0.63, requires_human_review=True)
- **[astro]** TIC 220458085 (TIC 220458085, sector 6) passed Gate 0 (SNR=13.023791185922784, P=13.999976343731067d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
