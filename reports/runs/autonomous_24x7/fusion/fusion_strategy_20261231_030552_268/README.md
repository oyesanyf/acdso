# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_030552_268](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_030552_268)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_030552_268](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_030552_268)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_030552_268
- **Published (UTC)**: 2026-12-31T03:05:52.268927+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.5245
- **Directives Posted**: 0
- **Quirks Diagnosed**: 3
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
The next steps in our research will focus on understanding the universal cutoff in exoplanet mass-ratios, the impact of stellar evolution on exoplanet habitability, and the use of particle physics data to study dark matter and exoplanetary magnetic fields. These questions are designed to be falsifiable.

### Prioritized Scientific Questions
- **Q1 [astro]**: Can the observed universal cutoff in the exoplanet mass-ratio distribution be explained by a physical mechanism such as tidal forces or dynamical interactions?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 160585813 (TIC 160585813, sector 14) passed Gate 0 (SNR=761.9425175754415, P=1.3819050339033019d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:giant_companion_radius_gt_2.2_rjup, gate2:centroid_shift_exceeds_3sigma, gate2:injection_recovery_closure_failed (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 230129793 (TIC 230129793, sector 40) passed Gate 0 (SNR=15.2640401538905, P=17.434980343183742d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb, gate2:injection_recovery_closure_failed (agreement=0.4809, requires_human_review=True)
- **[astro]** TIC 417680998 (TIC 417680998, sector 40) passed Gate 0 (SNR=10.221254053961767, P=6.9791923400190115d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.4699, requires_human_review=True)
