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
- Native scientific file format loaders for FITS, NetCDF, HDF5, and CERN ROOT (`io.py`).
"""

from __future__ import annotations

from acdso.physics.io import (
    SCIENTIFIC_SUFFIXES,
    list_root_keys,
    load_fits_table,
    load_hdf5_table,
    load_netcdf_table,
    load_root_table,
    load_scientific_file,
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
    UnfoldingResult,
    build_response_matrix,
    check_multiplicity_sum_rule,
    covariance_chi2,
    extract_differential_cross_section,
    run_unfolding_closure_test,
    unfold_dagostini,
    unfold_matrix_inversion,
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
    # 2D HEP Cross-Section Unfolding & Full-Covariance Diagnostics
    "UnfoldingResult",
    "build_response_matrix",
    "unfold_dagostini",
    "unfold_matrix_inversion",
    "extract_differential_cross_section",
    "covariance_chi2",
    "check_multiplicity_sum_rule",
    "run_unfolding_closure_test",
    # Scientific I/O
    "SCIENTIFIC_SUFFIXES",
    "list_root_keys",
    "load_fits_table",
    "load_netcdf_table",
    "load_hdf5_table",
    "load_root_table",
    "load_scientific_file",
    "write_fits_bintable_stdlib",
]
