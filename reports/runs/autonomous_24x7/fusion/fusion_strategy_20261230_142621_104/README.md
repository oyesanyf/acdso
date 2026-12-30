# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_142621_104](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_142621_104)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_142621_104](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_142621_104)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_142621_104
- **Published (UTC)**: 2026-12-30T14:26:21.104595+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.5011
- **Directives Posted**: 0
- **Quirks Diagnosed**: 2
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
This proposal focuses on understanding the prevalence of specific exoplanet masses and their evolutionary histories, as well as improving the performance of particle physics experiments. These questions are designed to address the current gaps in our knowledge and refine our understanding of both exoplanets and particle behavior.

### Prioritized Scientific Questions
- **Q1 [astro]**: What is the prevalence of planets with masses between 10 and 20 Earth masses in the next TESS sector (85)?
- **Q2 [astro]**: How do the evolutionary histories of known exoplanets in the habitable zone change with the pre-main-sequence hot starts and ocean condensation around low-mass stars?
- **Q3 [minerva]**: Can the MPD physics performance be improved in fixed-target Xe+W collisions at $\sqrt{s_\mathrm{NN}}=2.87$ GeV?
- **Q4 [minerva]**: What are the specific charge and orbital reversal conditions for particles in a corotating dipole field?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 233684027 (TIC 233684027, sector 14) passed Gate 0 (SNR=11.844752617631801, P=12.008854546559546d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.5527, requires_human_review=True)
- **[astro]** TIC 229592446 (TIC 229592446, sector 14) passed Gate 0 (SNR=8.747960977114824, P=17.17353264029865d) but failed adversarial vetting: gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
