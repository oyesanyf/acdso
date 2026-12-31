# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_060203_011](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_060203_011)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_060203_011](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_060203_011)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_060203_011
- **Published (UTC)**: 2026-12-31T06:02:03.011357+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.5172
- **Directives Posted**: 0
- **Quirks Diagnosed**: 5
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
The next steps will focus on investigating the frequency of exoplanets in a specific mass range, comparing the orbital parameters of exoplanets around different types of stars, analyzing the LZ event for correlations with known transient sources, and measuring the transverse mass distribution of $Λ(1405)$ particles at different collision energies.

### Prioritized Scientific Questions
- **Q1 [astro]**: What is the frequency of exoplanets with masses between 10 and 20 Earth masses in the next TESS sector (Sector 76)?
- **Q2 [astro]**: How do the orbital parameters of exoplanets in the habitable zone of low-mass stars compare to those of planets around solar-type stars?
- **Q3 [minerva]**: Can the LZ event be attributed to a specific astrophysical transient or is it a background event?
- **Q4 [minerva]**: How does the transverse mass distribution of $Λ(1405)$ particles compare across different collision energies?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 300243592 (TIC 300243592, sector 1) passed Gate 0 (SNR=22.135816929741672, P=14.297475153747131d) but failed adversarial vetting: gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.6374, requires_human_review=True)
- **[astro]** TIC 219799330 (TIC 219799330, sector 14) passed Gate 0 (SNR=12.319590283350907, P=12.111907810478876d) but failed adversarial vetting: gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.4192, requires_human_review=True)
- **[astro]** TIC 237103436 (TIC 237103436, sector 14) passed Gate 0 (SNR=9.608168551400569, P=15.165699355170283d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected (agreement=0.5242, requires_human_review=True)
- **[astro]** TIC 237927164 (TIC 237927164, sector 2) passed Gate 0 (SNR=13.474643545445387, P=14.96118747599395d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 229588267 (TIC 229588267, sector 40) passed Gate 0 (SNR=10.379184190349623, P=17.97970645764782d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors, gate2:tpf_difference_image_off_target_neb (agreement=0.4084, requires_human_review=True)
