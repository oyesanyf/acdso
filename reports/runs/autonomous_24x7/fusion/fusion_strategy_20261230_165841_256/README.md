# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_165841_256](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_165841_256)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_165841_256](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_165841_256)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_165841_256
- **Published (UTC)**: 2026-12-30T16:58:41.256393+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.6011
- **Directives Posted**: 0
- **Quirks Diagnosed**: 5
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
This proposal focuses on understanding the prevalence of specific exoplanet masses, comparing orbital parameters of exoplanets around different types of stars, optimizing collision parameters for particle physics studies, evaluating the impact of proton tagging, and studying the behavior of $Λ(1405)$ particles in various astrophysical environments. Each question is designed to address specific gaps in our current knowledge and to improve our understanding of both astrophysical and particle physics phenomena.

### Prioritized Scientific Questions
- **Q1 [astro]**: What is the prevalence of planets with masses between 10 and 20 Earth masses in the next TESS sector 65?
- **Q2 [astro]**: How do the orbital parameters of exoplanets in the habitable zone of low-mass stars compare to those of exoplanets around solar-type stars?
- **Q3 [minerva]**: Can the MPD physics performance be improved in Xe+W collisions at 2.87 GeV by optimizing the collision parameters?
- **Q4 [minerva]**: What is the impact of proton tagging on the reconstruction of resonance and recoil mass in $Z$ plus invisible searches?
- **Q5 [astro]**: How do the transverse mass distributions of $Λ(1405)$ particles compare between different astrophysical sources?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 401975722 (TIC 401975722, sector 12) passed Gate 0 (SNR=205.0869770907735, P=14.301923388752005d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:giant_companion_radius_gt_2.2_rjup, gate1:non_persistent_out_of_sample_sectors (agreement=0.5423, requires_human_review=True)
- **[astro]** TIC 453455638 (TIC 453455638, sector 64) passed Gate 0 (SNR=14.119616642224234, P=17.389653538868256d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected (agreement=0.4058, requires_human_review=True)
- **[astro]** TIC 350708370 (TIC 350708370, sector 1) passed Gate 0 (SNR=12.382620270107884, P=19.13513938780704d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.5209, requires_human_review=True)
- **[astro]** TIC 264765942 (TIC 264765942, sector 4) passed Gate 0 (SNR=25.021886209575392, P=18.584978010201787d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 143855075 (TIC 143855075, sector 1) passed Gate 0 (SNR=8.991258593432326, P=15.643233567092519d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:v_shaped_grazing_eb (agreement=0.6048, requires_human_review=True)
