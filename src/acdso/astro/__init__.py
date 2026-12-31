"""ACDSO Exoplanet Transit Detection & False-Positive Vetting Suite.

Provides:
- Out-of-core TESS / Kepler / K2 FITS light-curve I/O with ``astropy.io.fits``
  (``memmap=True``) + pure-stdlib binary FITS BINTABLE fallback and NASA MAST
  caching via ``lightkurve`` (``io.py``).
- Gap-split iterative transit-safe stellar variability detrending using
  Savitzky-Golay, B-spline, and Tukey biweight estimators (``detrend.py``).
- Exact white-SNR (``depth / depth_err``), correlated Signal-to-Pink-Noise
  (SPN), and SDE periodic Box Least Squares (``astropy`` + vectorized NumPy
  Kovacs-Zucker-Mazeh solver) with iterative multi-planet masking and optional
  Transit Least Squares (``search.py``).
- Fail-closed Gate 0-2 false-positive vetting (momentum dumps, odd/even depth
  consistency, phase-0.5 secondary eclipse scan, centroid shift, real-LC
  trapezoid injection-recovery closure, and NASA benchmark verification)
  (``vetting.py``).
- Strict RFC 8259 JSON audit trails, standalone HTML/Markdown reports, 4
  publication figures, and unified CLI runner (``report.py``).
"""

from __future__ import annotations

from acdso.astro.canary import (
    CALIBRATION_KIND,
    DEFAULT_CANARY_SPECS,
    CanaryCaseSpec,
    run_synthetic_canary_calibration,
    synthesize_tess_canary_lightcurve,
)
from acdso.astro.deep_vetting import (
    R_JUP_IN_R_EARTH,
    R_SUN_IN_R_EARTH,
    TESS_PIXEL_SCALE_ARCSEC,
    GaiaDR3VettingResult,
    analyze_ellipsoidal_and_secondary,
    analyze_individual_transit_robustness,
    analyze_tpf_difference_image,
    check_out_of_sample_sector_persistence,
    fetch_mast_tpf_paths,
    fit_trapezoid_morphology,
    query_external_vetting_catalogs,
    query_tic_and_gaia_dr3,
    run_deep_vetting_suite,
)
from acdso.astro.detrend import (
    VALID_DETREND_METHODS,
    DetrendResult,
    detrend_lightcurve,
    split_lightcurve_segments,
)
from acdso.astro.io import (
    TESS_DEFAULT_QUALITY_BITMASK,
    TESS_HARD_QUALITY_BITMASK,
    TESS_HARDEST_QUALITY_BITMASK,
    TESS_MOMENTUM_DUMP_BIT,
    TESS_SCATTERED_LIGHT_BIT,
    LightCurveData,
    fetch_mast_lightcurve,
    iter_fits_lightcurve_chunks,
    load_fits_lightcurve,
    resolve_quality_bitmask,
    stitch_lightcurves,
    write_fits_bintable_stdlib,
)
from acdso.astro.report import (
    generate_astro_figures,
    generate_astro_report,
    run_astro_cli,
)
from acdso.astro.search import (
    TransitCandidate,
    TransitPeriodogram,
    compute_sde_spectrum,
    compute_signal_to_pink_noise,
    measure_transit_statistics,
    search_transits_bls,
    search_transits_tls,
)
from acdso.astro.vetting import (
    KNOWN_TRANSIT_BENCHMARKS,
    AstroGateVerdict,
    TransitVettingRunner,
    VettingBlindingError,
    inject_trapezoid_transit,
    resolve_benchmark_entry,
    run_bls_and_vet,
    run_injection_recovery_closure,
)

__all__ = [
    # I/O & Streaming
    "TESS_DEFAULT_QUALITY_BITMASK",
    "TESS_HARD_QUALITY_BITMASK",
    "TESS_HARDEST_QUALITY_BITMASK",
    "TESS_MOMENTUM_DUMP_BIT",
    "TESS_SCATTERED_LIGHT_BIT",
    "LightCurveData",
    "resolve_quality_bitmask",
    "write_fits_bintable_stdlib",
    "load_fits_lightcurve",
    "stitch_lightcurves",
    "iter_fits_lightcurve_chunks",
    "fetch_mast_lightcurve",
    # Detrending
    "VALID_DETREND_METHODS",
    "DetrendResult",
    "split_lightcurve_segments",
    "detrend_lightcurve",
    # Periodic Search (BLS / TLS)
    "TransitPeriodogram",
    "TransitCandidate",
    "compute_sde_spectrum",
    "compute_signal_to_pink_noise",
    "measure_transit_statistics",
    "search_transits_bls",
    "search_transits_tls",
    # Fail-Closed Gate 0-2 Vetting & Injection-Recovery Closure
    "KNOWN_TRANSIT_BENCHMARKS",
    "AstroGateVerdict",
    "VettingBlindingError",
    "TransitVettingRunner",
    "resolve_benchmark_entry",
    "inject_trapezoid_transit",
    "run_bls_and_vet",
    "run_injection_recovery_closure",
    # Deep Vetting (Gaia DR3, TPF Difference Images, Trapezoid U/V, External Catalogs)
    "R_SUN_IN_R_EARTH",
    "R_JUP_IN_R_EARTH",
    "TESS_PIXEL_SCALE_ARCSEC",
    "GaiaDR3VettingResult",
    "query_tic_and_gaia_dr3",
    "query_external_vetting_catalogs",
    "fit_trapezoid_morphology",
    "analyze_ellipsoidal_and_secondary",
    "analyze_individual_transit_robustness",
    "check_out_of_sample_sector_persistence",
    "fetch_mast_tpf_paths",
    "analyze_tpf_difference_image",
    "run_deep_vetting_suite",
    # Reporting & CLI
    "generate_astro_figures",
    "generate_astro_report",
    "run_astro_cli",
    # Periodic Synthetic Canary Calibration (Quarantined Pos+Neg Controls)
    "CALIBRATION_KIND",
    "CanaryCaseSpec",
    "DEFAULT_CANARY_SPECS",
    "synthesize_tess_canary_lightcurve",
    "run_synthetic_canary_calibration",
]
