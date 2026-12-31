# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_103431_107](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_103431_107)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_103431_107](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_103431_107)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_103431_107
- **Published (UTC)**: 2026-12-31T10:34:31.107723+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 88 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 377731192 (TIC 377731192, sector 15) passed Gate 0 (SNR=274.88048798428696, P=0.6837680542201182d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:sinusoidal_ellipsoidal_modulation, gate2:centroid_shift_exceeds_3sigma (agreement=0.4587, requires_human_review=True)
- **[astro]** TIC 164558055 (TIC 164558055, sector 26) passed Gate 0 (SNR=315.12447447253004, P=1.213748029262372d) but failed adversarial vetting: gate2:centroid_shift_exceeds_3sigma (agreement=0.4875, requires_human_review=True)
- **[astro]** TIC 439716210 (TIC 439716210, sector 81) passed Gate 0 (SNR=46.376561810439675, P=0.62382922860784d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected (agreement=0.7042, requires_human_review=True)
- **[astro]** TIC 376883641 (TIC 376883641, sector 14) passed Gate 0 (SNR=9.317522288009906, P=17.697041393425533d) but failed adversarial vetting: gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 121393780 (TIC 121393780, sector 14) passed Gate 0 (SNR=1070.8337612945957, P=7.637881980026605d) but failed adversarial vetting: gate1:giant_companion_radius_gt_2.2_rjup, gate2:centroid_shift_exceeds_3sigma (agreement=1.0, requires_human_review=True)
