# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_122252_584](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_122252_584)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_122252_584](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_122252_584)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_122252_584
- **Published (UTC)**: 2026-12-30T12:22:52.584646+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: deterministic_fallback
- **Participating Models**: deterministic_fallback
- **Agreement Score**: 1.0
- **Directives Posted**: 1
- **Quirks Diagnosed**: 2
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
Prioritizing blinded MINERvA 1.4-1.8 GeV higher-resonance unfolding closure, passive nuclear target sideband verification, and bright TESS multi-transit vetting.

### Prioritized Scientific Questions
- **Q1 [minerva]**: Does proton-multiplicity migration in the higher-resonance window (1.4 <= W_exp < 1.8 GeV) remain stable across Wiener-SVD (+A_C) and D'Agostini unfolding as Playlist 1A-1B MC statistics accumulate?
- **Q2 [minerva]**: Are passive nuclear Targets 1-5 (Fe, Pb, C) plastic-sideband subtraction scale factors consistent between upstream and downstream CH scintillator planes?
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 73 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 429865806 (TIC 429865806, sector 71) passed Gate 0 (SNR=12.765650248433117, P=11.998552142514857d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 178267049 (TIC 178267049, sector 71) passed Gate 0 (SNR=3327.5181560709657, P=1.4653513099475286d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:giant_companion_radius_gt_2.2_rjup, gate1:known_catalog_eb_or_fp, gate2:centroid_shift_exceeds_3sigma (agreement=1.0, requires_human_review=True)
