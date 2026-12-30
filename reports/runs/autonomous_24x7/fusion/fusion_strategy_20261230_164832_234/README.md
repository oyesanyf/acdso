# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_164832_234](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_164832_234)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_164832_234](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_164832_234)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_164832_234
- **Published (UTC)**: 2026-12-30T16:48:32.234814+00:00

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
- **[astro]** TIC 380335616 (TIC 380335616, sector 39) passed Gate 0 (SNR=12.844814251451307, P=7.450709612331621d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.5662, requires_human_review=True)
- **[astro]** TIC 150107703 (TIC 150107703, sector 7) passed Gate 0 (SNR=13.083477161924945, P=13.0094635083001d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.5258, requires_human_review=True)
- **[astro]** TIC 231089264 (TIC 231089264, sector 1) passed Gate 0 (SNR=11.713126768908724, P=19.14387148953223d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=0.6661, requires_human_review=True)
- **[astro]** TIC 350334901 (TIC 350334901, sector 1) passed Gate 0 (SNR=14.414443669908854, P=17.595169048800543d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=0.5267, requires_human_review=True)
- **[astro]** TIC 384196595 (TIC 384196595, sector 12) passed Gate 0 (SNR=785.9003461303735, P=13.875392262813714d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:giant_companion_radius_gt_2.2_rjup, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
