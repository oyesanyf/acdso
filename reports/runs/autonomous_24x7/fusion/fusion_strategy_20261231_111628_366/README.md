# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_111628_366](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_111628_366)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_111628_366](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_111628_366)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_111628_366
- **Published (UTC)**: 2026-12-31T11:16:28.366612+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.4931
- **Directives Posted**: 0
- **Quirks Diagnosed**: 5
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
The next steps in our research will focus on understanding the mass distribution of exoplanets, optimizing heavy-ion collision experiments, and studying the impact of pre-main-sequence hot starts on exoplanet formation. T

### Prioritized Scientific Questions
- **Q1 [astro]**: What is the distribution of exoplanet masses around low-mass stars, and how does it compare to the distribution of planets around solar-type stars?
- **Q2 [minerva]**: Can the MPD physics performance be optimized for Xe+W collisions at 2.87 GeV by adjusting the collision parameters?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 358626679 (TIC 358626679, sector 75) passed Gate 0 (SNR=177.38163322561508, P=1.1943866863441202d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate2:centroid_shift_exceeds_3sigma, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.4932, requires_human_review=True)
- **[astro]** TIC 320524751 (TIC 320524751, sector 24) passed Gate 0 (SNR=1040.3232694951187, P=8.952281884435944d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:giant_companion_radius_gt_2.2_rjup, gate2:centroid_shift_exceeds_3sigma, gate2:injection_recovery_closure_failed (agreement=0.562, requires_human_review=True)
- **[astro]** TIC 290032774 (TIC 290032774, sector 14) passed Gate 0 (SNR=3681.981558282049, P=0.5778424572829638d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:giant_companion_radius_gt_2.2_rjup, gate2:centroid_shift_exceeds_3sigma, gate2:injection_recovery_closure_failed (agreement=0.5051, requires_human_review=True)
- **[astro]** TIC 165531514 (TIC 165531514, sector 24) passed Gate 0 (SNR=37.69655638181277, P=3.107416904032246d) but failed adversarial vetting: gate2:centroid_shift_exceeds_3sigma, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.6851, requires_human_review=True)
- **[astro]** TIC 272719652 (TIC 272719652, sector 14) passed Gate 0 (SNR=50.8883767095701, P=17.30229624452517d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=0.5257, requires_human_review=True)
