# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_110331_974](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_110331_974)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_110331_974](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261231_110331_974)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261231_110331_974
- **Published (UTC)**: 2026-12-31T11:03:31.975074+00:00

## Multi-Model LLM Fusion Strategy & Quirk Briefing

- **Backend**: ollama_multi_model_fusion
- **Participating Models**: qwen2.5:7b, gemma2:9b, glm4:9b
- **Agreement Score**: 0.4778
- **Directives Posted**: 0
- **Quirks Diagnosed**: 5
- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False

### Plain-Language Briefing
This set of scientific questions focuses on understanding the universal cutoff in exoplanet mass-ratio distribution, the effects of pre-main-sequence hot starts and ocean condensation on exoplanet habitability, the role of transverse-mass distributions in resolving the two-pole puzzle in particle physics, and the impact of proton-tagged $Z$ plus invisible searches on dark matter detection at the LHC. Each question is designed to be falsifiable and grounded in recent research findings.

### Prioritized Scientific Questions
- **Q1 [astro]**: How does the observed universal cutoff in the exoplanet mass-ratio distribution, as reported in Gaia DR4, influence our understanding of planetary formation and evolution?
- **Q2 [astro]**: What are the effects of pre-main-sequence hot starts and ocean condensation around low-mass stars on the habitability of exoplanets in their habitable zones?
- **Q3 [minerva]**: Can the transverse-mass distributions in $Λ(1405)$ decays, as discussed in the paper 'Resolving the Two-Pole Puzzle through Transverse-Mass Distributions: The Case of $Λ(1405)$', be used to resolve the two-pole puzzle in particle physics?
- **Q4 [minerva]**: How do proton-tagged $Z$ plus invisible searches at the LHC, as described in the paper 'Resonance and Recoil Mass Reconstruction in Proton-Tagged $Z$ plus Invisible Searches at the LHC', impact the search for dark matter particles?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 47577452 (TIC 47577452, sector 14) passed Gate 0 (SNR=12.974120086048096, P=16.942169193772187d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.4877, requires_human_review=True)
- **[astro]** TIC 233076668 (TIC 233076668, sector 14) passed Gate 0 (SNR=23.474468724009128, P=14.088438661293857d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate1:single_transit_outlier_dominance, gate1:non_persistent_out_of_sample_sectors (agreement=0.5571, requires_human_review=True)
- **[astro]** Synthetic canary calibration drift detected (6/8, failed=pos_warm_super_earth, pos_warm_mini_neptune, TPR=33.3%, FPR=0.0%). (agreement=0.3861, requires_human_review=True)
- **[astro]** TIC 241353887 (TIC 241353887, sector 42) passed Gate 0 (SNR=15.408196783463442, P=7.882605031887781d) but failed adversarial vetting: gate1:eccentric_secondary_eclipse_detected, gate2:tpf_difference_image_off_target_neb (agreement=0.4957, requires_human_review=True)
- **[astro]** TIC 232617358 (TIC 232617358, sector 24) passed Gate 0 (SNR=4693.166453431356, P=2.229342198494823d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:giant_companion_radius_gt_2.2_rjup, gate2:centroid_shift_exceeds_3sigma, gate2:injection_recovery_closure_failed (agreement=0.8053, requires_human_review=True)
