# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_000935_603](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_000935_603)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_000935_603](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_000935_603)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_000935_603
- **Published (UTC)**: 2026-12-31T00:09:35.603933+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: deterministic_fallback
- **Participating Models**: deterministic_fallback
- **Agreement Score**: 1.0
- **Directives Posted**: 1
- **Quirks Diagnosed**: 4
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
Prioritizing blinded MINERvA 1.4-1.8 GeV higher-resonance unfolding closure, passive nuclear target sideband verification, and bright TESS multi-transit vetting.

### Prioritized Scientific Questions
- **Q1 [minerva]**: Does proton-multiplicity migration in the higher-resonance window (1.4 <= W_exp < 1.8 GeV) remain stable across Wiener-SVD (+A_C) and D'Agostini unfolding as Playlist 1A-1B MC statistics accumulate?
- **Q2 [minerva]**: Are passive nuclear Targets 1-5 (Fe, Pb, C) plastic-sideband subtraction scale factors consistent between upstream and downstream CH scintillator planes?
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 85 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 353807883 (TIC 353807883, sector 14) passed Gate 0 (SNR=12.525444786646311, P=17.219665470179706d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.6047, requires_human_review=True)
- **[astro]** TIC 286548040 (TIC 286548040, sector 55) passed Gate 0 (SNR=503.99231188651487, P=5.495948960103325d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:giant_companion_radius_gt_2.2_rjup, gate2:injection_recovery_closure_failed (agreement=0.557, requires_human_review=True)
- **[astro]** TIC 219106078 (TIC 219106078, sector 14) passed Gate 0 (SNR=16.918382404881676, P=10.157250247787228d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.6098, requires_human_review=True)
- **[astro]** TIC 362227254 (TIC 362227254, sector 14) passed Gate 0 (SNR=20.349047850350125, P=19.163744014176164d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:momentum_dump_coincident_artifact, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.5071, requires_human_review=True)
