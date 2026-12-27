"""ACDSO Physics & Scientific Machine Learning Suite.

Provides:
- SI Dimensional Analysis, Unit Parsing, Dimensional Contracts & Buckingham-Pi
  dimensionless feature extraction (`units.py`).
- Physics-Informed Surrogates with exact analytical ODE/PDE residual losses,
  hard conservation-sum projection, and Rust-accelerated symplectic Hamiltonian
  integrators (`pinn.py`).
- Dimensionally-aware Symbolic Regression / closed-form physical equation
  discovery (`symbolic.py`).
- Measurement Uncertainty Propagation (Taylor Jacobian & Monte Carlo),
  heteroscedastic weighted chi-squared diagnostics, and Errors-in-Variables
  Bayesian posterior regression (`uncertainty.py`).
- Full Multi-Universe Systematic Covariance, area-normalized shape-only covariance,
  and correlated chi-squared diagnostics (`covariance.py`).
- 2D HEP Cross-Section Unfolding, 24x24 response accumulation, automatic
  multiplicity merging, and Gate 2 fake-data closure suite (`unfolding.py`).
- Fail-closed Blinded Cross-Section Stop/Go Gate Runner (`cross_section_gates.py`).
- Native scientific file format loaders for FITS, NetCDF, HDF5, and CERN ROOT,
  including out-of-core jagged ROOT streaming via `uproot.iterate` + `awkward` (`io.py`).
"""

from __future__ import annotations

from acdso.physics.covariance import (
    MultiUniverseCovarianceResult,
    build_total_covariance,
    compute_shape_only_covariance,
    correlated_chi2_summary,
    covariance_to_correlation,
    lateral_shift_covariance,
    multi_universe_covariance,
)
from acdso.physics.cross_section_gates import (
    MINERVA_KINEMATIC_CUTS,
    MINERVA_REQUIRED_BRANCH_CANDIDATES,
    MINERVA_SYSTEMATIC_FAMILIES,
    MINERVA_TRUTH_GENERATOR_MODELS,
    BlindedCrossSectionGateRunner,
    BlindingViolationError,
    GateVerdict,
    UnblindedCrossSectionResult,
    build_minerva_dimensional_contract,
    propagate_universes_through_unfolding,
)
from acdso.physics.efficiency import (
    DEFAULT_PION_KE_EDGES_MEV,
    DEFAULT_PROTON_KE_EDGES_MEV,
    DEFAULT_THETA_EDGES_DEG,
    EfficiencyMap2D,
    analyze_two_proton_vertex_merging,
    compute_efficiency_map_2d,
    freeze_kinematic_thresholds,
    optimize_proton_score_cut,
)
from acdso.physics.io import (
    SCIENTIFIC_SUFFIXES,
    audit_root_tree_branches,
    flatten_jagged_chunk,
    inspect_root_branches,
    iter_root_jagged,
    list_root_keys,
    load_fits_table,
    load_hdf5_table,
    load_netcdf_table,
    load_root_table,
    load_scientific_file,
    reduce_root_jagged,
    write_fits_bintable_stdlib,
)
from acdso.physics.pinn import (
    VALID_PHYSICS_LAWS,
    ACDSOPhysicsInformedRegressor,
    symplectic_integrate_harmonic,
    symplectic_integrate_kepler,
)
from acdso.physics.symbolic import (
    ACDSOSymbolicRegressor,
    SymbolicEquationCandidate,
    eval_rpn_batch,
)
from acdso.physics.uncertainty import (
    ACDSOUncertaintyRegressor,
    UncertaintyResult,
    propagate_uncertainty,
    weighted_chi2_metrics,
)
from acdso.physics.unfolding import (
    MINERVA_PT_EDGES,
    Gate2ClosureReport,
    MultiplicityGridSpec,
    ResponseMatrixAccumulator,
    UnfoldingResult,
    build_response_matrix,
    build_wiener_curvature_matrix,
    check_multiplicity_sum_rule,
    covariance_chi2,
    diagnose_response_stability,
    extract_differential_cross_section,
    merge_multiplicity_bins,
    run_gate2_closure_suite,
    run_unfolding_closure_test,
    scale_smearing_matrix_for_xsec,
    split_events_half_closure,
    unfold_dagostini,
    unfold_matrix_inversion,
    unfold_wiener_svd,
    wiener_svd_model_chi2,
)
from acdso.physics.units import (
    DIMENSIONLESS,
    SI_BASIS_NAMES,
    SI_BASIS_UNITS,
    DimensionalConsistencyError,
    DimensionalContract,
    DimensionlessGroup,
    DimensionVector,
    ParsedUnit,
    PhysicalQuantity,
    buckingham_pi_groups,
    check_equation_dimensions,
    convert_dataframe_to_si,
    parse_unit,
)

__all__ = [
    # Units & Buckingham-Pi
    "SI_BASIS_NAMES",
    "SI_BASIS_UNITS",
    "DIMENSIONLESS",
    "DimensionVector",
    "ParsedUnit",
    "PhysicalQuantity",
    "DimensionalConsistencyError",
    "DimensionlessGroup",
    "DimensionalContract",
    "parse_unit",
    "check_equation_dimensions",
    "buckingham_pi_groups",
    "convert_dataframe_to_si",
    # Physics-Informed & Symplectic
    "VALID_PHYSICS_LAWS",
    "ACDSOPhysicsInformedRegressor",
    "symplectic_integrate_harmonic",
    "symplectic_integrate_kepler",
    # Symbolic Regression
    "SymbolicEquationCandidate",
    "ACDSOSymbolicRegressor",
    "eval_rpn_batch",
    # Uncertainty Propagation & Weighted Bayesian
    "UncertaintyResult",
    "ACDSOUncertaintyRegressor",
    "propagate_uncertainty",
    "weighted_chi2_metrics",
    # Full Multi-Universe Covariance & Correlated Chi-Squared
    "MultiUniverseCovarianceResult",
    "multi_universe_covariance",
    "lateral_shift_covariance",
    "covariance_to_correlation",
    "compute_shape_only_covariance",
    "build_total_covariance",
    "correlated_chi2_summary",
    # 2D (T, theta) Efficiency Maps, Threshold Freezing & Prong PID Diagnostics
    "DEFAULT_PROTON_KE_EDGES_MEV",
    "DEFAULT_PION_KE_EDGES_MEV",
    "DEFAULT_THETA_EDGES_DEG",
    "EfficiencyMap2D",
    "compute_efficiency_map_2d",
    "freeze_kinematic_thresholds",
    "optimize_proton_score_cut",
    "analyze_two_proton_vertex_merging",
    # 2D HEP Cross-Section Unfolding (Wiener-SVD + A_C Primary, D'Agostini & Inversion Cross-Checks)
    "MINERVA_PT_EDGES",
    "MultiplicityGridSpec",
    "ResponseMatrixAccumulator",
    "UnfoldingResult",
    "Gate2ClosureReport",
    "build_response_matrix",
    "build_wiener_curvature_matrix",
    "unfold_wiener_svd",
    "scale_smearing_matrix_for_xsec",
    "wiener_svd_model_chi2",
    "unfold_dagostini",
    "unfold_matrix_inversion",
    "extract_differential_cross_section",
    "covariance_chi2",
    "check_multiplicity_sum_rule",
    "run_unfolding_closure_test",
    "merge_multiplicity_bins",
    "diagnose_response_stability",
    "split_events_half_closure",
    "run_gate2_closure_suite",
    # Blinded Cross-Section Stop/Go Gate Runner
    "MINERVA_KINEMATIC_CUTS",
    "MINERVA_REQUIRED_BRANCH_CANDIDATES",
    "MINERVA_SYSTEMATIC_FAMILIES",
    "MINERVA_TRUTH_GENERATOR_MODELS",
    "BlindingViolationError",
    "GateVerdict",
    "UnblindedCrossSectionResult",
    "BlindedCrossSectionGateRunner",
    "build_minerva_dimensional_contract",
    "propagate_universes_through_unfolding",
    # Scientific I/O & Out-of-Core Jagged ROOT Streaming
    "SCIENTIFIC_SUFFIXES",
    "list_root_keys",
    "inspect_root_branches",
    "audit_root_tree_branches",
    "iter_root_jagged",
    "reduce_root_jagged",
    "flatten_jagged_chunk",
    "load_fits_table",
    "load_netcdf_table",
    "load_hdf5_table",
    "load_root_table",
    "load_scientific_file",
    "write_fits_bintable_stdlib",
]
