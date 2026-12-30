# ACDSO Multi-Model LLM Fusion Scientific Strategy

- **GitHub Repository**: [https://github.com/oyesanyf/acdso](https://github.com/oyesanyf/acdso)
- **Published Report (GitHub)**: [https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_173907_382](https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_173907_382)
- **Main Branch Reference**: [https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_173907_382](https://github.com/oyesanyf/acdso/tree/main/reports/runs/autonomous_24x7/fusion/fusion_strategy_20261230_173907_382)
- **Discovery Log (GitHub)**: [https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md](https://github.com/oyesanyf/acdso/blob/autonomous/discoveries/docs/autonomous_discoveries/DISCOVERY_LOG.md)
- **Track**: fusion
- **Run ID**: fusion_strategy_20261230_173907_382
- **Published (UTC)**: 2026-12-30T17:39:07.382627+00:00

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
- **Q3 [astro]**: Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector 66 exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?

### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)
- **[astro]** TIC 33837347 (TIC 33837347, sector 1) passed Gate 0 (SNR=15.940507584290911, P=19.25649315167486d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=1.0, requires_human_review=True)
- **[astro]** TIC 350024707 (TIC 350024707, sector 1) passed Gate 0 (SNR=9.195458235658982, P=15.2016647926344d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:non_persistent_out_of_sample_sectors (agreement=0.7106, requires_human_review=True)
- **[astro]** TIC 229806012 (TIC 229806012, sector 1) passed Gate 0 (SNR=19.638495459095314, P=17.330883836693666d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:eccentric_secondary_eclipse_detected, gate1:non_persistent_out_of_sample_sectors (agreement=0.7128, requires_human_review=True)
- **[astro]** TIC 30270183 (TIC 30270183, sector 1) passed Gate 0 (SNR=11.45939102351771, P=17.479883007464718d) but failed adversarial vetting: gate1:secondary_eclipse_detected, gate1:eccentric_secondary_eclipse_detected, gate1:v_shaped_grazing_eb, gate1:non_persistent_out_of_sample_sectors (agreement=0.6555, requires_human_review=True)
- **[astro]** TIC 441003396 (TIC 441003396, sector 11) passed Gate 0 (SNR=39.62700352196195, P=14.501899550988302d) but failed adversarial vetting: gate1:odd_even_depth_mismatch, gate1:secondary_eclipse_detected, gate1:v_shaped_grazing_eb (agreement=0.7337, requires_human_review=True)
