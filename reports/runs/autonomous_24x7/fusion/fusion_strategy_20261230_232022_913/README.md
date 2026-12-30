# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_232022_913](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_232022_913)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_232022_913](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_232022_913)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_232022_913
- **Published (UTC)**: 2026-12-30T23:20:22.913647+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.5786
- **Directives Posted**: 0
- **Quirks Diagnosed**: 3
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
This proposal focuses on investigating the prevalence of planets with specific masses in the next TESS sector, comparing the orbital parameters of planets around different types of stars, and analyzing an event recorded by the LZ detector to determine if it is a background event or a transient. Additionally, it aims to measure the transverse mass distribution of $Λ(1405)$ particles to resolve the two-pole puzzle.

### Prioritized Scientific Questions
- **Q1 [astro]**: What is the prevalence of planets with masses between 5 and 10 Earth masses in the next TESS sector 81?
- **Q2 [astro]**: How do the orbital parameters of planets in the habitable zone of low-mass stars compare to those of planets around solar-type stars?
- **Q3 [minerva]**: Can the LZ event be attributed to a known astrophysical transient or is it a background event?
- **Q4 [minerva]**: How does the transverse mass distribution of $Λ(1405)$ particles compare to theoretical predictions?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 219777482 (TIC 219777482, sector 14) passed Gate 0 (SNR=101.39837022470792, P=18.105253628655056d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.5947, requires_human_review=True)
- **[astro]** TIC 232609078 (TIC 232609078, sector 14) passed Gate 0 (SNR=42.07273802090847, P=12.811563272147644d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:giant_companion_radius_gt_2.2_rjup, gate1:non_persistent_out_of_sample_sectors (agreement=0.4523, requires_human_review=True)
- **[astro]** TIC 259099556 (TIC 259099556, sector 14) passed Gate 0 (SNR=13.051193741870176, P=18.41222519079945d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate1:known_catalog_eb_or_fp (agreement=1.0, requires_human_review=True)
