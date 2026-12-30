# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_044742_195](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_044742_195)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_044742_195](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_044742_195)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_044742_195
- **Published (UTC)**: 2026-12-30T04:47:42.195228+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: deterministic_fallback
- **Participating Models**: deterministic_fallback
- **Agreement Score**: 1.0
- **Directives Posted**: 3
- **Quirks Diagnosed**: 3
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
Prioritizing blinded MINERvA 1.4-1.8 GeV higher-resonance unfolding closure, passive nuclear target sideband verification, and bright TESS multi-transit vetting.

### Prioritized Scientific Questions
- **Q1 [minerva]**: Does proton-multiplicity migration in the higher-resonance window (1.4 <= W_exp < 1.8 GeV) remain stable across Wiener-SVD (+A_C) and D'Agostini unfolding as Playlist 1A-1B MC statistics accumulate?
- **Q2 [minerva]**: Are passive nuclear Targets 1-5 (Fe, Pb, C) plastic-sideband subtraction scale factors consistent between upstream and downstream CH scintillator planes?
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 67 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 369864755 (TIC 369864755, sector 12) passed Gate 0 (SNR=14.773942937776113, P=17.875944593321154d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate2:tpf_difference_image_off_target_neb (agreement=0.6326, requires_human_review=True)
- **[astro]** TIC 466134845 (TIC 466134845, sector 13) passed Gate 0 (SNR=26.35893434749499, P=17.896045993839998d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate2:tpf_difference_image_off_target_neb (agreement=0.6094, requires_human_review=True)
- **[astro]** TIC 388203226 (TIC 388203226, sector 12) passed Gate 0 (SNR=126.88136428817324, P=0.8137592488326268d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.6579, requires_human_review=True)
