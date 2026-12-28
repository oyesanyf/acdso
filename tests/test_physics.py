"""Comprehensive real-math acceptance & parity tests for the ACDSO Physics & Scientific ML Suite.

Covers:
1. SI dimensional analysis, unit conversions, affine temperatures, dimensional
   contracts, and exact rational Buckingham-Pi dimensionless group extraction.
2. Physics-Informed Surrogate Regression (ODE/PDE analytical derivatives +
   exact hard conservation-sum projection) and Rust/Python symplectic Hamiltonian
   integrators (Velocity Verlet & 4th-order Yoshida for Harmonic & Kepler orbits).
3. Dimensionally-aware Symbolic Regression recovering Newton's Law of Gravitation,
   Kinetic Energy, and Pendulum Period + Rust/Python RPN batch evaluation parity.
4. Measurement Uncertainty Propagation (Taylor Jacobian + covariance & Monte Carlo)
   and Errors-in-Variables Bayesian Posterior Regression (`y_err`, `X_err`, chi2_nu).
5. Native Scientific File Loaders (real binary FITS BINTABLE & NetCDF3 roundtrips
   through `load_scientific_file`, CLI `load_user_file`, and WebUI `/api/upload`).
6. Lean 4 Physics formal theorems verification (`lean/AcdsoFormal/Physics.lean`).
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import acdso
from acdso.cli.io import load_user_file
from acdso.contracts import ColumnContract, DataFrameContract
from acdso.formal import verify_lean_project
from acdso.physics import (
    MINERVA_PT_EDGES,
    MINERVA_SYSTEMATIC_FAMILIES,
    MINERVA_TRUTH_GENERATOR_MODELS,
    ACDSOPhysicsInformedRegressor,
    ACDSOSymbolicRegressor,
    ACDSOUncertaintyRegressor,
    BlindedCrossSectionGateRunner,
    BlindingViolationError,
    DimensionalConsistencyError,
    DimensionalContract,
    EfficiencyMap2D,
    MultiplicityGridSpec,
    PhysicalQuantity,
    ResponseMatrixAccumulator,
    analyze_two_proton_vertex_merging,
    audit_root_tree_branches,
    buckingham_pi_groups,
    build_minerva_dimensional_contract,
    build_response_matrix,
    build_total_covariance,
    build_wiener_curvature_matrix,
    check_equation_dimensions,
    check_multiplicity_sum_rule,
    compute_efficiency_map_2d,
    compute_shape_only_covariance,
    convert_dataframe_to_si,
    correlated_chi2_summary,
    covariance_chi2,
    covariance_to_correlation,
    diagnose_response_stability,
    eval_rpn_batch,
    extract_differential_cross_section,
    flatten_jagged_chunk,
    freeze_kinematic_thresholds,
    inspect_root_branches,
    iter_root_jagged,
    lateral_shift_covariance,
    list_root_keys,
    load_fits_table,
    load_netcdf_table,
    load_root_table,
    load_scientific_file,
    merge_multiplicity_bins,
    multi_universe_covariance,
    optimize_proton_score_cut,
    parse_unit,
    propagate_uncertainty,
    propagate_universes_through_unfolding,
    reduce_root_jagged,
    run_gate2_closure_suite,
    run_unfolding_closure_test,
    scale_smearing_matrix_for_xsec,
    split_events_half_closure,
    symplectic_integrate_harmonic,
    symplectic_integrate_kepler,
    unfold_dagostini,
    unfold_matrix_inversion,
    unfold_wiener_svd,
    weighted_chi2_metrics,
    wiener_svd_model_chi2,
    write_fits_bintable_stdlib,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


class TestSIDimensionalAnalysisAndBuckinghamPi:
    """SI unit algebra, dimensional homogeneity checks, contracts, and Buckingham-Pi theorem."""

    def test_si_unit_parsing_equivalences_and_affine_temperature(self):
        assert parse_unit("N/kg").is_compatible_with(parse_unit("m/s^2"))
        assert parse_unit("J").is_compatible_with(parse_unit("kg*m^2/s^2"))
        assert parse_unit("N*m").is_compatible_with(parse_unit("eV"))
        assert parse_unit("Pa*s").is_compatible_with(parse_unit("kg/(m*s)"))
        assert check_equation_dimensions("W", "J/s") is True
        assert check_equation_dimensions("m/s", "m/s^2", raise_on_mismatch=False) is False

        with pytest.raises(DimensionalConsistencyError):
            check_equation_dimensions("m/s", "m/s^2", raise_on_mismatch=True)

        # Scalar unit conversions & arithmetic
        d_km = PhysicalQuantity.from_str(2.5, "km")
        d_m = d_km.to("m")
        assert math.isclose(d_m.value, 2500.0, rel_tol=1e-12)
        d_sum = d_m + PhysicalQuantity.from_str(500.0, "m")
        assert math.isclose(d_sum.value, 3000.0, rel_tol=1e-12)

        with pytest.raises(DimensionalConsistencyError):
            _ = d_m + PhysicalQuantity.from_str(5.0, "s")

        # Affine Celsius <-> Kelvin <-> Fahrenheit
        t_c = PhysicalQuantity.from_str(100.0, "degC")
        assert math.isclose(t_c.to("K").value, 373.15, rel_tol=1e-12)
        assert math.isclose(t_c.to("degF").value, 212.0, rel_tol=1e-12)

        # High-energy physics MeV -> J, GeV/c momentum, and barn / cm^2/nucleon cross sections
        e_mev = PhysicalQuantity.from_str(1.0, "MeV")
        assert math.isclose(e_mev.to("J").value, 1.602176634e-13, rel_tol=1e-12)
        p_gev_c = parse_unit("GeV/c")
        assert p_gev_c.is_compatible_with(parse_unit("kg*m/s"))
        assert parse_unit("mb").is_compatible_with(parse_unit("cm^2/nucleon"))
        assert math.isclose(PhysicalQuantity.from_str(1.0, "barn").to("cm^2").value, 1e-24, rel_tol=1e-12)
        assert parse_unit("cm^2/(GeV/c)^2/nucleon").is_compatible_with(parse_unit("m^2/(kg*m/s)^2"))

    def test_buckingham_pi_reynolds_number_and_pendulum(self):
        # Fluid mechanics: rho (kg/m^3), v (m/s), L (m), mu (Pa*s) -> 1 Pi group: Reynolds number rho*v*L/mu
        re_groups = buckingham_pi_groups({"rho": "kg/m^3", "v": "m/s", "L": "m", "mu": "Pa*s"})
        assert len(re_groups) == 1
        re_grp = re_groups[0]
        assert re_grp.verified_dimensionless is True
        exps = re_grp.exponents
        assert exps == {"rho": 1, "v": 1, "L": 1, "mu": -1}

        # Pendulum: L (m), g (m/s^2), T (s), m (kg) -> 1 Pi group independent of mass m: g * T^2 / L
        pend_groups = buckingham_pi_groups({"L": "m", "g": "m/s^2", "T": "s", "m": "kg"})
        assert len(pend_groups) == 1
        p_grp = pend_groups[0]
        assert p_grp.verified_dimensionless is True
        assert "m" not in p_grp.exponents
        assert abs(p_grp.exponents["T"]) == 2
        assert abs(p_grp.exponents["L"]) == 1
        assert abs(p_grp.exponents["g"]) == 1

    def test_dimensional_contract_validation_si_conversion_and_pi_features(self):
        df = pd.DataFrame(
            {
                "rho": [1000.0, 1.225, 800.0],
                "v": [2.0, 10.0, 1.5],
                "L": [50.0, 100.0, 20.0],  # cm
                "mu": [1e-3, 1.8e-5, 2e-3],
                "temp": [25.0, 20.0, 30.0],  # degC
            }
        )
        contract = DimensionalContract(
            column_units={"rho": "kg/m^3", "v": "m/s", "L": "cm", "mu": "Pa*s", "temp": "degC"},
            expected_equations=[("N/kg", "m/s^2"), ("kg*m^2/s^2", "J")],
            strictly_positive_columns=["rho", "L", "mu"],
        )
        rep = contract.validate(df, raise_on_error=True)
        assert rep["passed"] is True
        json.dumps(rep, allow_nan=False)

        si_df = convert_dataframe_to_si(df, contract.column_units)
        assert math.isclose(float(si_df["L"].iloc[0]), 0.50, rel_tol=1e-12)
        assert math.isclose(float(si_df["temp"].iloc[0]), 298.15, rel_tol=1e-12)

        pi_df, groups = contract.build_pi_features(df, columns=["rho", "v", "L", "mu"])
        assert len(groups) == 1
        # Re = 1000 * 2.0 * 0.50 / 1e-3 = 1_000_000
        assert math.isclose(float(pi_df["pi_1"].iloc[0]), 1_000_000.0, rel_tol=1e-9)

        # Below absolute zero (-300 degC < 0 K) fails dimensional contract
        bad_df = df.copy()
        bad_df.loc[0, "temp"] = -300.0
        bad_rep = contract.validate(bad_df, raise_on_error=False)
        assert bad_rep["passed"] is False
        assert any(v["rule"] == "below_absolute_zero" for v in bad_rep["violations"])


class TestPhysicsInformedAndSymplecticIntegrators:
    """Physics-informed ODE/PDE regression, exact conservation projection, and symplectic integrators."""

    def test_pinn_harmonic_oscillator_enforces_ode_and_analytical_derivatives(self):
        omega = 2.0
        t_train = np.linspace(0.0, 3.0, 14).reshape(-1, 1)
        y_train = np.cos(omega * t_train[:, 0])
        t_test = np.linspace(0.0, 3.0, 60).reshape(-1, 1)
        y_true = np.cos(omega * t_test[:, 0])

        model = ACDSOPhysicsInformedRegressor(
            law="harmonic_oscillator",
            law_params={"omega": omega},
            lambda_physics=25.0,
            n_centers=28,
            n_collocation=96,
            alpha=1e-8,
        ).fit(t_train, y_train, X_boundary=np.array([[0.0]]), y_boundary=np.array([1.0]))

        preds, du, d2u = model.predict_with_derivatives(t_test)
        r2 = float(model.score(t_test, y_true))
        assert r2 > 0.999, f"Expected harmonic oscillator PINN R2 > 0.999, got {r2:.6f}"
        assert model.physics_residual_rms_ < 5e-2
        ode_res = d2u[:, 0] + (omega * omega) * preds
        assert float(np.sqrt(np.mean(ode_res * ode_res))) < 5e-2
        json.dumps(model.audit_trail_, allow_nan=False)

    def test_pinn_heat_1d_and_hard_conservation_sum(self):
        # 1D Heat equation u_t = alpha * u_xx, analytical solution u(t, x) = exp(-alpha*pi^2*t)*sin(pi*x)
        alpha = 0.08
        rng = np.random.RandomState(42)
        t_s = rng.uniform(0.0, 1.0, size=60)
        x_s = rng.uniform(0.0, 1.0, size=60)
        X_tr = np.column_stack([t_s, x_s])
        y_tr = np.exp(-alpha * (math.pi**2) * t_s) * np.sin(math.pi * x_s)

        t_te = rng.uniform(0.0, 1.0, size=40)
        x_te = rng.uniform(0.0, 1.0, size=40)
        X_te = np.column_stack([t_te, x_te])
        y_te = np.exp(-alpha * (math.pi**2) * t_te) * np.sin(math.pi * x_te)

        heat = ACDSOPhysicsInformedRegressor(
            law="heat_1d",
            law_params={"alpha": alpha},
            lambda_physics=5.0,
            n_centers=40,
            n_collocation=120,
            alpha=1e-7,
            random_state=42,
        ).fit(X_tr, y_tr)
        assert float(heat.score(X_te, y_te)) > 0.99
        assert heat.physics_residual_rms_ < 0.25

        # Multi-output chemical mass conservation: cA(t) + cB(t) + cC(t) === 1.0
        t_c = np.linspace(0.0, 4.0, 30).reshape(-1, 1)
        cA = np.exp(-0.6 * t_c[:, 0])
        cB = 0.6 * (1.0 - cA)
        cC = 1.0 - cA - cB
        Y_cons = np.column_stack([cA, cB, cC])

        cons_model = ACDSOPhysicsInformedRegressor(
            law="conservation_sum",
            conserve_sum=1.0,
            n_centers=20,
            alpha=1e-7,
        ).fit(t_c, Y_cons)
        preds_cons = cons_model.predict(np.linspace(0.0, 4.0, 50).reshape(-1, 1))
        assert preds_cons.shape == (50, 3)
        max_err = float(np.max(np.abs(np.sum(preds_cons, axis=1) - 1.0)))
        assert max_err < 1e-12
        assert cons_model.conservation_max_error_ < 1e-12

    def test_symplectic_harmonic_and_kepler_rust_vs_python_parity(self, monkeypatch):
        # Rust (when available) vs pure-Python fallback exact parity
        h_default = symplectic_integrate_harmonic(1.0, 0.0, omega=2.0, dt=0.01, steps=500, method="yoshida4")
        k_default = symplectic_integrate_kepler(0.5, 0.0, 0.0, math.sqrt(3.0), mu=1.0, dt=0.005, steps=500, method="yoshida4")

        assert h_default["max_rel_energy_drift"] < 1e-7
        assert k_default["max_rel_energy_drift"] < 1e-6
        assert k_default["max_abs_ang_mom_drift"] < 1e-11

        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        h_py = symplectic_integrate_harmonic(1.0, 0.0, omega=2.0, dt=0.01, steps=500, method="yoshida4")
        k_py = symplectic_integrate_kepler(0.5, 0.0, 0.0, math.sqrt(3.0), mu=1.0, dt=0.005, steps=500, method="yoshida4")

        assert h_py["backend"] == "python-fallback"
        assert math.isclose(h_default["q"][-1], h_py["q"][-1], rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(k_default["qx"][-1], k_py["qx"][-1], rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(k_default["max_abs_ang_mom_drift"], k_py["max_abs_ang_mom_drift"], rel_tol=1e-9, abs_tol=1e-12)


class TestSymbolicRegressionEquationDiscovery:
    """Closed-form physical law recovery with dimensional constraints and Rust RPN parity."""

    def test_recovers_newton_gravity_kinetic_energy_and_pendulum_period(self):
        rng = np.random.RandomState(42)
        n = 120

        # 1. Newton's Law of Gravitation: F = 6.674 * (m1 * m2) / r^2
        df_g = pd.DataFrame(
            {
                "m1": rng.uniform(1.0, 10.0, size=n),
                "m2": rng.uniform(1.0, 10.0, size=n),
                "r": rng.uniform(0.8, 5.0, size=n),
            }
        )
        y_g = 6.674 * (df_g["m1"] * df_g["m2"]) / (df_g["r"] ** 2)
        sr_g = ACDSOSymbolicRegressor(max_terms=2, include_trig=False, include_exp_log=False).fit(df_g, y_g)
        assert float(sr_g.score(df_g, y_g)) > 0.99999
        assert "(m1*m2)/r^2" in sr_g.best_expression_
        assert len(sr_g.pareto_front_) >= 1
        json.dumps(sr_g.audit_trail_, allow_nan=False)

        # 2. Dimensionally-constrained Kinetic Energy: E = 0.5 * m * v^2 (must reject distractor time t!)
        df_ke = pd.DataFrame(
            {
                "m": rng.uniform(0.5, 20.0, size=n),
                "v": rng.uniform(0.5, 15.0, size=n),
                "t": rng.uniform(1.0, 10.0, size=n),
            }
        )
        y_ke = 0.5 * df_ke["m"] * (df_ke["v"] ** 2)
        sr_ke = ACDSOSymbolicRegressor(
            max_terms=2,
            feature_units={"m": "kg", "v": "m/s", "t": "s"},
            target_unit="J",
        ).fit(df_ke, y_ke)
        assert float(sr_ke.score(df_ke, y_ke)) > 0.99999
        assert "m*v^2" in sr_ke.best_expression_
        assert "t" not in sr_ke.best_expression_
        assert sr_ke.audit_trail_["dimensionally_constrained"] is True

        # 3. Dimensionally-constrained Pendulum Period: T = 2*pi*sqrt(L/g) (must reject mass m!)
        df_p = pd.DataFrame(
            {
                "L": rng.uniform(0.2, 5.0, size=n),
                "g": rng.uniform(1.6, 24.8, size=n),
                "m": rng.uniform(0.1, 10.0, size=n),
            }
        )
        y_p = 2.0 * math.pi * np.sqrt(df_p["L"] / df_p["g"])
        sr_p = ACDSOSymbolicRegressor(
            max_terms=2,
            feature_units={"L": "m", "g": "m/s^2", "m": "kg"},
            target_unit="s",
        ).fit(df_p, y_p)
        assert float(sr_p.score(df_p, y_p)) > 0.99999
        assert "sqrt(L/g)" in sr_p.best_expression_
        assert "m" not in sr_p.best_expression_

    def test_eval_rpn_batch_rust_vs_python_parity(self, monkeypatch):
        X = np.array([[2.0, 3.0, 2.0], [4.0, 5.0, 2.0], [1.5, 2.5, 0.5]], dtype=float)
        progs = [
            [(0, 0.0), (0, 1.0), (4, 0.0), (0, 2.0), (11, 0.0), (5, 0.0)],  # (x0*x1)/x2^2
            [(0, 0.0), (6, 0.0), (0, 1.0), (7, 0.0), (2, 0.0)],  # sin(x0) + cos(x1)
        ]
        res_default = eval_rpn_batch(X, progs)
        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        res_py = eval_rpn_batch(X, progs)
        for a, b in zip(res_default, res_py):
            assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


class TestUncertaintyPropagationAndBayesianRegression:
    """First-order Taylor & Monte Carlo error propagation + Orear/York weighted Bayesian regression."""

    def test_taylor_and_monte_carlo_propagation_matches_analytic_quadrature(self):
        def _model(X: np.ndarray) -> np.ndarray:
            return X[:, 0] ** 2 + 3.0 * X[:, 1]

        X0 = np.array([[2.0, 1.0], [3.0, -2.0]])
        X_err = np.array([[0.05, 0.10], [0.02, 0.04]])
        # Analytic sigma = sqrt((2*x*sx)^2 + (3*sy)^2)
        expected_std = np.sqrt((2.0 * X0[:, 0] * X_err[:, 0]) ** 2 + (3.0 * X_err[:, 1]) ** 2)

        t_res = propagate_uncertainty(_model, X0, X_err, method="taylor")
        mc_res = propagate_uncertainty(_model, X0, X_err, method="monte_carlo", n_samples=8000, seed=7)

        assert np.allclose(t_res.std, expected_std, rtol=1e-5)
        assert np.allclose(mc_res.std, expected_std, rtol=0.05)
        assert bool(np.all(t_res.ci_low < t_res.mean)) and bool(np.all(t_res.mean < t_res.ci_high))
        json.dumps(t_res.to_dict(), allow_nan=False)

        # Positive covariance increases propagated variance for positively signed partial derivatives
        cov = np.array([[0.05**2, 0.8 * 0.05 * 0.10], [0.8 * 0.05 * 0.10, 0.10**2]])
        t_cov = propagate_uncertainty(_model, X0[:1], X_err[:1], cov=cov, method="taylor")
        assert float(t_cov.std[0]) > float(t_res.std[0])

    def test_uncertainty_regressor_downweights_noisy_outliers_and_rust_chi2_parity(self, monkeypatch):
        rng = np.random.RandomState(123)
        x = np.linspace(0.0, 10.0, 40)
        y_err = np.full_like(x, 0.1)
        x_err = np.full_like(x, 0.02)
        y = 1.5 + 2.5 * x + rng.normal(0.0, 0.1, size=len(x))
        # Inject one high-uncertainty outlier that unweighted OLS would chase, but WLS downweights
        y[20] += 15.0
        y_err[20] = 20.0

        reg = ACDSOUncertaintyRegressor(degree=1).fit(x.reshape(-1, 1), y, y_err=y_err, X_err=x_err)
        assert abs(float(reg.coef_[0]) - 1.5) < 0.2
        assert abs(float(reg.coef_[1]) - 2.5) < 0.05
        assert 0.2 < reg.reduced_chi2_ < 3.0

        # Predictive epistemic uncertainty is larger far from training domain and increases with X_err
        X_query = np.array([[5.0], [25.0]])
        mean_q, std_no_xerr = reg.predict(X_query, return_std=True)
        _, std_with_xerr = reg.predict(X_query, X_err=np.array([[0.2], [0.2]]), return_std=True)
        assert float(std_no_xerr[1]) > float(std_no_xerr[0])
        assert bool(np.all(std_with_xerr > std_no_xerr))
        json.dumps(reg.audit_trail_, allow_nan=False)

        # Rust vs Python parity for weighted_chi2_metrics
        preds = reg.predict(x.reshape(-1, 1))
        st_default = weighted_chi2_metrics(y, preds, y_err, n_params=2)
        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        st_py = weighted_chi2_metrics(y, preds, y_err, n_params=2)
        assert st_py["backend"] == "python-fallback"
        assert math.isclose(st_default["chi2"], st_py["chi2"], rel_tol=1e-12)
        assert math.isclose(st_default["reduced_chi2"], st_py["reduced_chi2"], rel_tol=1e-12)
        assert math.isclose(st_default["weighted_r2"], st_py["weighted_r2"], rel_tol=1e-12)


class TestScientificFileLoadersAndLeanPhysicsTheorems:
    """Real binary FITS/NetCDF roundtrips through CLI & WebUI, plus Lean 4 Physics theorem audit."""

    def test_fits_bintable_and_netcdf3_roundtrip_cli_and_webui(self, tmp_path: Path, monkeypatch):
        from scipy.io import netcdf_file  # type: ignore[import-untyped]
        import acdso.webui.app as webui_app
        from acdso.webui import create_app

        # 1. Real binary FITS BINTABLE file
        df_obs = pd.DataFrame(
            {
                "ra_deg": [10.5, 22.1, 45.75, 180.0],
                "flux_jy": [1.25e-3, 4.50e-3, 0.85e-3, 9.10e-3],
                "n_photons": [120, 450, 88, 912],
                "source_id": ["SRC_A", "SRC_B", "SRC_C", "SRC_D"],
            }
        )
        fits_path = write_fits_bintable_stdlib(df_obs, tmp_path / "catalog.fits")
        loaded_fits = load_fits_table(fits_path)
        assert list(loaded_fits.columns) == list(df_obs.columns)
        assert len(loaded_fits) == 4
        assert np.allclose(loaded_fits["flux_jy"].to_numpy(dtype=float), df_obs["flux_jy"].to_numpy(dtype=float))
        assert loaded_fits["source_id"].tolist() == ["SRC_A", "SRC_B", "SRC_C", "SRC_D"]

        # Same FITS file loads transparently through CLI load_user_file()
        cli_fits = load_user_file(str(fits_path))
        assert len(cli_fits) == 4 and "flux_jy" in cli_fits.columns

        # 2. Real binary NetCDF3 file via SciPy
        nc_path = tmp_path / "beamline.nc"
        with netcdf_file(str(nc_path), "w") as nc:
            nc.createDimension("obs", 5)
            v_t = nc.createVariable("time_s", "d", ("obs",))
            v_e = nc.createVariable("energy_mev", "d", ("obs",))
            v_t[:] = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
            v_e[:] = np.array([12.1, 12.4, 12.2, 12.9, 13.0], dtype=np.float64)

        loaded_nc = load_netcdf_table(nc_path)
        assert len(loaded_nc) == 5
        assert set(["time_s", "energy_mev"]).issubset(set(loaded_nc.columns))
        cli_nc = load_user_file(str(nc_path))
        assert len(cli_nc) == 5
        assert len(load_scientific_file(nc_path)) == 5

        # 3. WebUI /api/upload accepts real .fits and .nc binary files directly
        up_dir = tmp_path / "webui_uploads"
        rep_dir = tmp_path / "webui_reports"
        up_dir.mkdir()
        rep_dir.mkdir()
        monkeypatch.setattr(webui_app, "UPLOAD_DIR", up_dir)
        monkeypatch.setattr(webui_app, "REPORTS_DIR", rep_dir)
        monkeypatch.setattr(webui_app, "LOG_DIR", rep_dir / "webui_logs")
        client = create_app().test_client()

        r_fits = client.post(
            "/api/upload",
            data={"file": (io.BytesIO(fits_path.read_bytes()), "catalog.fits")},
            content_type="multipart/form-data",
        )
        assert r_fits.status_code == 200, r_fits.get_data(as_text=True)
        assert r_fits.get_json()["rows"] == 4

        r_nc = client.post(
            "/api/upload",
            data={"file": (io.BytesIO(nc_path.read_bytes()), "beamline.nc")},
            content_type="multipart/form-data",
        )
        assert r_nc.status_code == 200, r_nc.get_data(as_text=True)
        assert r_nc.get_json()["rows"] == 5

        # Real binary ROOT roundtrip when uproot is installed, otherwise clear ImportError (never mocks)
        try:
            import uproot  # type: ignore[import-not-found]
        except ImportError:
            fake_root = tmp_path / "events.root"
            fake_root.write_bytes(b"root")
            with pytest.raises(ImportError, match="uproot"):
                load_root_table(fake_root)
        else:
            # 1) Multi-key ROOT file with TH1D flux histogram + TH2D double-differential cross section
            hist_root = tmp_path / "minerva_flux_and_xsec.root"
            edges_e = np.array([0.0, 2.0, 4.0, 6.0, 10.0], dtype=np.float64)
            flux_vals = np.array([1.2e-3, 4.8e-3, 6.1e-3, 1.9e-3], dtype=np.float64)
            x_edges = np.array([0.0, 1.5, 3.0], dtype=np.float64)
            y_edges = np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float64)
            z_vals = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float64)
            with uproot.recreate(str(hist_root)) as rf_out:
                rf_out["flux_numu"] = (flux_vals, edges_e)
                rf_out["xsec_2d"] = (z_vals, x_edges, y_edges)

            keys_info = list_root_keys(hist_root)
            kinds = {k["key"].split(";")[0]: k["kind"] for k in keys_info}
            assert kinds["flux_numu"] == "TH1"
            assert kinds["xsec_2d"] == "TH2"

            df_h1 = load_root_table(hist_root)
            assert len(df_h1) == 4
            assert list(df_h1.columns) == ["bin_low", "bin_high", "bin_center", "bin_width", "value", "error"]
            assert np.allclose(df_h1["bin_center"].to_numpy(dtype=float), [1.0, 3.0, 5.0, 8.0])
            assert np.allclose(df_h1["value"].to_numpy(dtype=float), flux_vals)

            df_h2 = load_root_table(hist_root, tree="xsec_2d")
            assert len(df_h2) == 6
            assert set(["x_center", "y_center", "value", "error"]).issubset(df_h2.columns)
            assert np.allclose(df_h2["value"].to_numpy(dtype=float), z_vals.ravel())

            # 2) Multi-TTree ROOT file auto-selects largest TTree & supports entry_stop/branches
            tree_root = tmp_path / "minerva_anatuple.root"
            with uproot.recreate(str(tree_root)) as rf_t:
                rf_t["Meta"] = {"pot": np.array([1.0e20], dtype=np.float64)}
                rf_t["MasterAnaDev"] = {
                    "mc_incomingE": np.array([3.2, 5.8, 6.1, 4.4, 7.0], dtype=np.float64),
                    "mc_Q2": np.array([0.25, 0.60, 0.90, 0.40, 1.15], dtype=np.float64),
                }

            df_auto = load_root_table(tree_root, entry_stop=3)
            assert len(df_auto) == 3
            assert set(["mc_incomingE", "mc_Q2"]).issubset(df_auto.columns)
            df_branch = load_scientific_file(tree_root, branches=["mc_Q2"], entry_stop=2)
            assert list(df_branch.columns) == ["mc_Q2"] and len(df_branch) == 2

    def test_lean_physics_theorems_and_lazy_top_level_exports(self):
        assert acdso.ACDSOPhysicsInformedRegressor is ACDSOPhysicsInformedRegressor
        assert acdso.ACDSOSymbolicRegressor is ACDSOSymbolicRegressor
        assert acdso.ACDSOUncertaintyRegressor is ACDSOUncertaintyRegressor
        assert acdso.DimensionalContract is DimensionalContract
        assert acdso.buckingham_pi_groups is buckingham_pi_groups

        report = verify_lean_project(LEAN_DIR, run_lake_build=True, use_leangate_cli=True)
        assert report.passed is True, f"Lean verification failed: {report.diagnostics}\n{report.lean_stderr}"
        assert "AcdsoFormal/Physics.lean" in report.files_checked
        for thm in (
            "dim_mul_inv_self",
            "buckingham_pi_product_dimensionless",
            "newton_per_kg_eq_accel",
            "harmonic_energy_nonneg",
            "quadrature_variance_nonneg",
            "conservation_projection_sum_exact",
            "multi_universe_cov_symm",
            "multi_universe_cov_psd",
            "multiplicity_merge_conserves_total",
            "multiplicity_sum_rule_exact",
            "wiener_filter_bounds",
            "wiener_ac_exact_zero_residual",
        ):
            assert thm in report.theorems_verified, f"Missing Lean physics theorem {thm}"
        assert report.sorry_count == 0
        assert report.custom_axioms == []


class TestHEPUnfoldingAndMultiplicityGates:
    """24-cell 2D D'Agostini vs matrix-inversion unfolding, shape-only chi2, and multiplicity sum rule."""

    def test_24_cell_multiplicity_unfolding_closure_and_sum_rule(self):
        # Simulate a realistic 4 multiplicity bins (N=0,1,2,>=3) x 6 p_T bins = 24 cells
        n_mult, n_pt = 4, 6
        n_cells = n_mult * n_pt
        pt_edges = np.array([0.0, 0.25, 0.40, 0.55, 0.85, 1.25, 2.50], dtype=float)
        pt_widths = np.diff(pt_edges)

        # True MC prior vs shifted alternate-model truth (e.g. harder FSI / enhanced 2p2h)
        base_pt = np.array([4500.0, 6200.0, 5800.0, 5100.0, 3200.0, 1400.0], dtype=float)
        mult_fracs_mc = np.array([0.36, 0.39, 0.17, 0.08], dtype=float)
        mult_fracs_alt = np.array([0.32, 0.37, 0.21, 0.10], dtype=float)
        truth_mc = (mult_fracs_mc[:, None] * base_pt[None, :]).ravel()
        truth_alt = (mult_fracs_alt[:, None] * (1.06 * base_pt)[None, :]).ravel()

        # Construct realistic 24x24 detector response with bin-to-bin p_T smearing and proton-loss migration
        R = np.zeros((n_cells, n_cells), dtype=float)
        for nm in range(n_mult):
            for jp in range(n_pt):
                t_idx = nm * n_pt + jp
                eff_t = 0.65 - 0.08 * nm  # lower efficiency at higher multiplicity
                # Stay in same (N, p_T) cell vs lose 1 proton (N -> N-1) vs migrate +/- 1 p_T bin
                R[t_idx, t_idx] += eff_t * 0.72
                if nm > 0:
                    R[(nm - 1) * n_pt + jp, t_idx] += eff_t * 0.16
                else:
                    R[t_idx, t_idx] += eff_t * 0.16
                if jp > 0:
                    R[nm * n_pt + (jp - 1), t_idx] += eff_t * 0.06
                else:
                    R[t_idx, t_idx] += eff_t * 0.06
                if jp + 1 < n_pt:
                    R[nm * n_pt + (jp + 1), t_idx] += eff_t * 0.06
                else:
                    R[t_idx, t_idx] += eff_t * 0.06

        # Build from counts via build_response_matrix to verify normalization parity
        mig_counts = R * truth_mc[None, :]
        R_built, eff_built = build_response_matrix(mig_counts, truth_mc)
        assert np.allclose(R_built, R, atol=1e-12)
        assert np.allclose(eff_built, np.sum(R, axis=0), atol=1e-12)

        # Gate 2 fake-data closure test
        fake_reco = R @ truth_alt
        syst_env = 0.05 * truth_alt  # 5% systematic uncertainty envelope
        closure = run_unfolding_closure_test(
            truth_alt,
            R,
            fake_reco,
            truth_prior=truth_mc,
            n_iterations=6,
            syst_errors=syst_env,
            n_mult_bins=n_mult,
            n_kin_bins=n_pt,
        )
        assert closure["n_cells"] == 24
        assert closure["max_rel_bias_inversion"] < 1e-10
        assert closure["max_rel_bias_dagostini"] < 0.02
        assert closure["bias_within_syst"] is True
        assert closure["min_diagonal_fraction"] > 0.65
        json.dumps(closure, allow_nan=False)

        # Differential cross-section extraction + exact multiplicity-to-inclusive sum rule
        dag = unfold_dagostini(fake_reco, R, truth_prior=truth_mc, n_iterations=6)
        inv = unfold_matrix_inversion(fake_reco, R)
        assert dag.covariance is not None and inv.covariance is not None
        assert np.allclose(inv.unfolded, truth_alt, rtol=1e-10)

        flux = 3.0e11
        n_targets = 3.0e29
        widths_24 = np.tile(pt_widths, n_mult)
        xsec_24, cov_24 = extract_differential_cross_section(
            inv.unfolded,
            eff_built,
            flux,
            n_targets,
            widths_24,
            unfolded_cov=inv.covariance,
            already_efficiency_corrected=True,
        )
        assert cov_24 is not None and cov_24.shape == (24, 24)
        inc_truth = np.sum(truth_alt.reshape(n_mult, n_pt), axis=0) / (flux * n_targets * pt_widths)
        inc_cov = np.diag((0.03 * inc_truth) ** 2)
        sum_check = check_multiplicity_sum_rule(
            xsec_24.reshape(n_mult, n_pt),
            inc_truth,
            inclusive_cov=inc_cov,
            rtol=1e-9,
        )
        assert sum_check["within_rtol"] is True
        assert sum_check["passes_covariance_gate"] is True

        # Absolute vs shape-only full-covariance chi^2: pure normalization shift gives shape chi^2 == 0!
        scaled_model = 1.15 * inc_truth
        chi2_abs = covariance_chi2(inc_truth, scaled_model, inc_cov, shape_only=False)
        chi2_shape = covariance_chi2(inc_truth, scaled_model, inc_cov, shape_only=True)
        assert chi2_abs["chi2"] > 100.0
        assert chi2_shape["dof"] == n_pt - 1
        assert chi2_shape["chi2"] < 1e-12


def _make_24cell_response(
    *,
    high_mult_diag_frac: float = 0.72,
    high_mult_leak_to_2: float = 0.16,
) -> tuple[MultiplicityGridSpec, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a physically structured 24-cell (N=0,1,2,>=3 x 6 p_T) response & truth."""
    grid = MultiplicityGridSpec.minerva_default()
    n_mult, n_pt = grid.n_mult_bins, grid.n_kin_bins
    n_cells = grid.n_cells

    base_pt = np.array([4800.0, 6400.0, 5900.0, 5200.0, 3400.0, 1600.0], dtype=float)
    mult_fracs_mc = np.array([0.36, 0.39, 0.17, 0.08], dtype=float)
    truth_mc = (mult_fracs_mc[:, None] * base_pt[None, :]).ravel()

    R = np.zeros((n_cells, n_cells), dtype=float)
    for nm in range(n_mult):
        for jp in range(n_pt):
            t_idx = nm * n_pt + jp
            eff_t = 0.66 - 0.07 * nm
            if nm == n_mult - 1:
                stay = high_mult_diag_frac
                drop = high_mult_leak_to_2
                pt_shift = max(0.0, 0.5 * (1.0 - stay - drop))
            else:
                stay = 0.72
                drop = 0.16
                pt_shift = 0.06
            R[t_idx, t_idx] += eff_t * stay
            if nm > 0:
                R[(nm - 1) * n_pt + jp, t_idx] += eff_t * drop
            else:
                R[t_idx, t_idx] += eff_t * drop
            if jp > 0:
                R[nm * n_pt + (jp - 1), t_idx] += eff_t * pt_shift
            else:
                R[t_idx, t_idx] += eff_t * pt_shift
            if jp + 1 < n_pt:
                R[nm * n_pt + (jp + 1), t_idx] += eff_t * pt_shift
            else:
                R[t_idx, t_idx] += eff_t * pt_shift

    mig_counts = R * truth_mc[None, :]
    return grid, R, mig_counts, truth_mc


class TestMultiUniverseCovarianceAndCorrelatedChi2:
    """Full many-universe covariance, lateral shifts, shape-only area normalization, and correlated chi2."""

    def test_multi_universe_and_lateral_shift_covariance_exact(self):
        rng = np.random.RandomState(42)
        n_bins = 24
        cv = np.linspace(1.0e-39, 4.5e-39, n_bins, dtype=float)
        # 50 correlated flux universes
        z = rng.normal(0.0, 1.0, size=(50, 3))
        loadings = rng.uniform(-0.04, 0.06, size=(3, n_bins))
        univs = cv[None, :] * (1.0 + z @ loadings)

        cov_u = multi_universe_covariance(cv, univs, ddof=0)
        diffs = univs - cv[None, :]
        expected = (diffs.T @ diffs) / 50.0
        assert cov_u.shape == (n_bins, n_bins)
        assert np.allclose(cov_u, expected, rtol=1e-12, atol=0.0)
        assert np.allclose(cov_u, cov_u.T, rtol=1e-12, atol=0.0)

        # ddof=1 scales exactly by N / (N - 1)
        cov_u1 = multi_universe_covariance(cv, univs, ddof=1)
        assert np.allclose(cov_u1, cov_u * (50.0 / 49.0), rtol=1e-12, atol=0.0)

        # Lateral shifts: 2-sided two_universe vs half_difference & 1-sided
        up = cv * 1.03
        dn = cv * 0.97
        c_two = lateral_shift_covariance(cv, up, dn, mode="two_universe")
        c_half = lateral_shift_covariance(cv, up, dn, mode="half_difference")
        c_one = lateral_shift_covariance(cv, up)
        assert np.allclose(c_two, c_half, rtol=1e-12, atol=0.0)
        assert np.allclose(c_two, c_one, rtol=1e-12, atol=0.0)

        # Edge cases: mismatched shapes and invalid ddof rejected
        with pytest.raises(ValueError):
            multi_universe_covariance(cv, univs[:, :-1])
        with pytest.raises(ValueError):
            multi_universe_covariance(cv, univs[:1], ddof=1)

    def test_shape_only_covariance_unequal_bin_widths_and_scale_invariance(self):
        pt_widths = np.diff(np.array(MINERVA_PT_EDGES, dtype=float))
        # Physical MINERvA cross-section scale (~1e-39 cm^2 / (GeV/c) / nucleon)
        cv = np.array([1.2, 2.5, 2.8, 2.1, 1.1, 0.35], dtype=float) * 1e-39

        rng = np.random.RandomState(17)
        # Small correlated + shape shifts across 80 universes
        norm_shift = rng.normal(0.0, 0.08, size=(80, 1))
        shape_tilt = rng.normal(0.0, 0.015, size=(80, 1)) * np.linspace(-1.0, 1.0, 6)[None, :]
        univs = cv[None, :] * (1.0 + norm_shift + shape_tilt)
        cov_abs = multi_universe_covariance(cv, univs, ddof=0)

        # Jacobian shape-only covariance has exact zero null-mode along bin_widths: w^T C_shape = 0
        s_cv, cov_sh_jac = compute_shape_only_covariance(cv, cov_abs, bin_widths=pt_widths)
        assert math.isclose(float(np.dot(pt_widths, s_cv)), 1.0, rel_tol=1e-12)
        assert np.allclose(cov_sh_jac @ pt_widths, 0.0, atol=1e-14 * float(np.max(np.abs(cov_sh_jac))))

        # Nonlinear universe shape-only covariance agrees closely for small perturbations
        s_cv2, cov_sh_nl = compute_shape_only_covariance(cv, cov_abs, bin_widths=pt_widths, universes=univs)
        assert np.allclose(s_cv, s_cv2, rtol=1e-12)
        assert np.allclose(cov_sh_jac, cov_sh_nl, rtol=0.10, atol=1e-8)

        # Rescaled-to-CV-area shape covariance preserves physical units
        cv_back, cov_sh_rescaled = compute_shape_only_covariance(
            cv, cov_abs, bin_widths=pt_widths, rescale_to_cv_area=True
        )
        assert np.allclose(cv_back, cv, rtol=1e-12)
        assert float(np.trace(cov_sh_rescaled)) < float(np.trace(cov_abs))

        # Correlated chi^2 summary: pure normalization shift gives high absolute chi^2 and ZERO shape chi^2
        # Add small independent stat variance so covariance is full-rank
        cov_full = cov_abs + np.diag((0.02 * cv) ** 2)
        shifted_norm = 1.25 * cv
        c_summary = correlated_chi2_summary(cv, shifted_norm, cov_full, bin_widths=pt_widths)
        assert c_summary["absolute"]["chi2"] > 5.0
        assert c_summary["shape_only"] is not None
        assert c_summary["shape_only"]["dof"] == 5
        assert c_summary["shape_only"]["chi2"] < 1e-11
        assert c_summary["is_psd"] is True
        json.dumps(c_summary, allow_nan=False)

    def test_build_total_covariance_7_source_minerva_error_budget(self):
        rng = np.random.RandomState(99)
        grid = MultiplicityGridSpec.minerva_default()
        n_cells = grid.n_cells
        cv = rng.uniform(0.5e-39, 3.0e-39, size=n_cells)
        stat_cov = np.diag((0.025 * cv) ** 2)

        def _make_group(n_u: int, amp: float) -> np.ndarray:
            return cv[None, :] * (1.0 + rng.normal(0.0, amp, size=(n_u, n_cells)))

        budget = build_total_covariance(
            cv,
            stat_cov=stat_cov,
            universe_groups={
                "flux": _make_group(40, 0.05),
                "reinteraction": _make_group(25, 0.02),
                "fsi": _make_group(25, 0.03),
                "2p2h": _make_group(15, 0.025),
                "hadronization": _make_group(15, 0.02),
            },
            lateral_shifts={
                "muon_scale": (cv * 1.015, cv * 0.985),
                "birks": (cv * 1.01, cv * 0.99),
            },
            extra_covariances={"unfolding": np.diag((0.01 * cv) ** 2)},
            bin_widths=grid.cell_widths,
        )
        assert budget.total_cov.shape == (24, 24)
        assert set(budget.syst_cov_by_source.keys()) == {
            "flux",
            "reinteraction",
            "fsi",
            "2p2h",
            "hadronization",
            "muon_scale",
            "birks",
            "unfolding",
        }
        expected_tot = stat_cov + sum(budget.syst_cov_by_source.values())
        assert np.allclose(budget.total_cov, expected_tot, rtol=1e-12, atol=0.0)
        corr = covariance_to_correlation(budget.total_cov)
        assert np.allclose(np.diag(corr), 1.0, atol=1e-12)
        assert bool(np.all((corr >= -1.0 - 1e-12) & (corr <= 1.0 + 1e-12)))
        json.dumps(budget.to_dict(include_matrices=True), allow_nan=False)

    def test_pure_normalization_covariance_shape_only_and_list_lateral_shifts(self):
        # Pure overall normalization covariance has identically zero shape variance
        cv = np.array([1.0, 2.0, 1.5, 0.5], dtype=float) * 1e-39
        widths = np.array([0.25, 0.15, 0.30, 0.50], dtype=float)
        cov_norm_only = (0.10**2) * np.outer(cv, cv)

        # Pure normalization shift -> same shape -> exact 0 shape chi^2 and p_value == 1.0
        same_shape = 1.20 * cv
        s_same = correlated_chi2_summary(cv, same_shape, cov_norm_only, bin_widths=widths)
        assert s_same["shape_only"] is not None
        assert s_same["shape_only"]["chi2"] == 0.0
        assert s_same["shape_only"]["p_value"] == 1.0
        c_same = covariance_chi2(cv, same_shape, cov_norm_only, shape_only=True, bin_widths=widths)
        assert c_same["chi2"] == 0.0 and c_same["p_value"] == 1.0
        json.dumps(s_same, allow_nan=False)

        # Genuine shape distortion under zero shape variance must NOT falsely return chi2=0 / p=1
        diff_shape = cv * np.array([1.30, 0.80, 1.00, 1.10], dtype=float)
        s_diff = correlated_chi2_summary(cv, diff_shape, cov_norm_only, bin_widths=widths)
        assert s_diff["shape_only"] is not None
        assert s_diff["shape_only"]["p_value"] == 0.0
        assert s_diff["shape_only"]["chi2"] is None
        assert s_diff["shape_only"].get("zero_shape_variance") is True
        c_diff = covariance_chi2(cv, diff_shape, cov_norm_only, shape_only=True, bin_widths=widths)
        assert c_diff["p_value"] == 0.0 and c_diff["chi2"] is None
        json.dumps(s_diff, allow_nan=False)

        # build_total_covariance accepts [up, down] list lateral shifts and 2-bin 1-sided tuple shifts
        cv2 = np.array([1.2, 2.4], dtype=float)
        b2 = build_total_covariance(
            cv2,
            lateral_shifts={
                "list_pair": [cv2 * 1.05, cv2 * 0.95],  # type: ignore[dict-item]
                "one_sided_tuple": (1.26, 2.52),
            },
        )
        assert b2.total_cov.shape == (2, 2)
        expected_one = lateral_shift_covariance(cv2, [1.26, 2.52])
        assert np.allclose(b2.syst_cov_by_source["list_pair"], expected_one, rtol=1e-12)
        assert np.allclose(b2.syst_cov_by_source["one_sided_tuple"], expected_one, rtol=1e-12)


class TestResponseAccumulatorMergingAndGate2Closure:
    """Streaming 24x24 accumulator, automatic N>=3 -> N>=2 merge, and Gate 2 closure suite."""

    def test_streaming_accumulator_and_exact_24_to_18_bin_merge(self):
        rng = np.random.RandomState(2026)
        grid = MultiplicityGridSpec.minerva_default()
        n_ev = 4000
        true_mult = rng.choice([0, 1, 2, 3, 4], size=n_ev, p=[0.35, 0.35, 0.18, 0.08, 0.04])
        true_pt = rng.uniform(0.0, 2.45, size=n_ev)
        # Reconstructed values with small p_T smearing and occasional proton loss
        reco_pt = np.clip(true_pt + rng.normal(0.0, 0.05, size=n_ev), 0.0, 2.49)
        lost_p = rng.uniform(0.0, 1.0, size=n_ev) < 0.15
        reco_mult = np.maximum(0, true_mult - lost_p.astype(int))
        is_sig = rng.uniform(0.0, 1.0, size=n_ev) < 0.88
        is_sel = rng.uniform(0.0, 1.0, size=n_ev) < 0.65
        weights = rng.uniform(0.5, 1.5, size=n_ev)

        # Accumulate in 4 chunks vs single batch -> exact numerical parity
        acc_chunked = ResponseMatrixAccumulator(grid)
        for s in range(0, n_ev, 1000):
            e = s + 1000
            acc_chunked.add_mc_chunk(
                true_mult[s:e],
                true_pt[s:e],
                reco_mult[s:e],
                reco_pt[s:e],
                is_signal=is_sig[s:e],
                is_selected=is_sel[s:e],
                weights=weights[s:e],
            )
        acc_batch = ResponseMatrixAccumulator(grid)
        acc_batch.add_mc_chunk(
            true_mult, true_pt, reco_mult, reco_pt, is_signal=is_sig, is_selected=is_sel, weights=weights
        )
        b_chunked = acc_chunked.build()
        b_batch = acc_batch.build()
        assert np.allclose(b_chunked["response_matrix"], b_batch["response_matrix"], atol=1e-12)
        assert np.allclose(b_chunked["background_counts"], b_batch["background_counts"], atol=1e-12)
        assert b_chunked["n_mc_events_processed"] == n_ev

        # Exact 24 -> 18 multiplicity merge (N>=3 merged into N>=2)
        merged = merge_multiplicity_bins(
            b_batch["migration_counts"],
            b_batch["truth_counts"],
            grid,
            new_max_multiplicity=2,
            vectors={"bkg": b_batch["background_counts"]},
            covariances={"bkg_cov": b_batch["background_cov"]},
        )
        assert merged["grid"].n_cells == 18
        assert merged["grid"].multiplicity_labels == ("0", "1", ">=2")
        assert math.isclose(
            float(np.sum(merged["truth_counts"])),
            float(np.sum(b_batch["truth_counts"])),
            rel_tol=1e-12,
        )
        assert math.isclose(
            float(np.sum(merged["migration_counts"])),
            float(np.sum(b_batch["migration_counts"])),
            rel_tol=1e-12,
        )
        assert merged["vectors"]["bkg"].shape == (18,)
        assert merged["covariances"]["bkg_cov"].shape == (18, 18)

    def test_gate2_closure_suite_pass_merge_and_fallback_paths(self):
        # Path A: Well-conditioned 24x24 response with independent split halves + alternate models -> PASS
        grid, R, mig, truth_mc = _make_24cell_response(high_mult_diag_frac=0.72, high_mult_leak_to_2=0.16)
        rng = np.random.RandomState(42)
        # Generate independent Half A and Half B Poisson event realizations (reconstructed + missed)
        eff_mc = np.sum(R, axis=0)
        mig_a = rng.poisson(0.5 * mig).astype(float)
        missed_a = rng.poisson(0.5 * truth_mc * np.maximum(1.0 - eff_mc, 0.0)).astype(float)
        truth_a = np.sum(mig_a, axis=0) + missed_a
        mig_b = rng.poisson(0.5 * mig).astype(float)
        missed_b = rng.poisson(0.5 * truth_mc * np.maximum(1.0 - eff_mc, 0.0)).astype(float)
        truth_b = np.sum(mig_b, axis=0) + missed_b

        # Two shifted alternate models (enhanced 2p2h & harder FSI)
        alt_2p2h = truth_mc * np.repeat([0.92, 0.98, 1.12, 1.18], 6)
        alt_fsi = truth_mc * np.repeat([1.06, 0.97, 0.95, 1.10], 6)
        syst_env = 0.06 * truth_mc

        rep_pass = run_gate2_closure_suite(
            mig,
            truth_mc,
            split_half=(mig_a, truth_a, mig_b, truth_b),
            alternate_models={
                "2p2h_enhanced": (alt_2p2h, R @ alt_2p2h),
                "fsi_shifted": (alt_fsi, R @ alt_fsi),
            },
            syst_errors=syst_env,
            grid=grid,
            iteration_candidates=(2, 4, 6),
        )
        assert rep_pass.passed is True
        assert rep_pass.recommended_action == "proceed_full_grid"
        assert rep_pass.unfolding_fractional_bias_covariance.shape == (24, 24)
        json.dumps(rep_pass.to_dict(), allow_nan=False)

        # Path B: N>=3 collapses (only 22% diagonal, 66% leaks into N=2) -> recommends merge to N>=2 (18 cells)!
        grid_w, R_weak, mig_weak, truth_weak = _make_24cell_response(
            high_mult_diag_frac=0.22, high_mult_leak_to_2=0.66
        )
        diag_w = diagnose_response_stability(R_weak, grid_w, min_diagonal_fraction=0.40)
        assert diag_w["highest_multiplicity_stable"] is False
        assert diag_w["recommend_merge_highest"] is True

        rep_merge = run_gate2_closure_suite(
            mig_weak,
            truth_weak,
            alternate_models={"2p2h_enhanced": (alt_2p2h, R_weak @ alt_2p2h)},
            syst_errors=0.08 * truth_weak,
            grid=grid_w,
            iteration_candidates=(4, 6),
            min_diagonal_fraction=0.40,
            auto_evaluate_merge=True,
        )
        assert rep_merge.passed is False
        assert rep_merge.recommended_action == "merge_highest_multiplicity"
        assert rep_merge.merged_report is not None
        assert rep_merge.merged_report.passed is True
        assert rep_merge.merged_report.n_cells == 18

        # Path C: Impossible systematic tolerance (0.01% envelope) -> recommends folded spectrum fallback
        rep_fb = run_gate2_closure_suite(
            mig,
            truth_mc,
            alternate_models={"extreme_shift": (alt_2p2h, R @ alt_2p2h)},
            syst_errors=1e-4 * truth_mc,
            grid=grid,
            iteration_candidates=(2,),
            auto_evaluate_merge=True,
        )
        assert rep_fb.passed is False
        assert rep_fb.recommended_action == "fallback_folded_spectrum_with_public_response"

        # Event-level split_events_half_closure preserves exact total event sum
        rc = rng.randint(0, 24, size=1200)
        tc = rc.copy()
        split_ev = split_events_half_closure(rc, tc, n_cells=24, seed=7)
        assert math.isclose(
            float(np.sum(split_ev["truth_half_a"]) + np.sum(split_ev["truth_half_b"])),
            1200.0,
            rel_tol=1e-12,
        )

    def test_split_half_calibration_low_high_efficiency_and_zero_syst_fail_closed(self):
        # Exact calibrated PSD split-half covariance gives E[chi^2 / dof] ~ 1 at BOTH low (0.20) & high (0.85) eff
        for eff_val in (0.20, 0.85):
            n_cells = 6
            R = np.diag(np.full(n_cells, eff_val, dtype=float))
            truth_nom = np.full(n_cells, 4000.0, dtype=float)
            mig_nom = R * truth_nom[None, :]
            red_chi2s = []
            for seed_i in range(20):
                rng_i = np.random.RandomState(1000 + seed_i)
                mig_a = rng_i.poisson(0.5 * mig_nom).astype(float)
                miss_a = rng_i.poisson(0.5 * truth_nom * (1.0 - eff_val)).astype(float)
                truth_a = np.sum(mig_a, axis=0) + miss_a
                mig_b = rng_i.poisson(0.5 * mig_nom).astype(float)
                miss_b = rng_i.poisson(0.5 * truth_nom * (1.0 - eff_val)).astype(float)
                truth_b = np.sum(mig_b, axis=0) + miss_b
                rep = run_gate2_closure_suite(
                    mig_nom,
                    truth_nom,
                    split_half=(mig_a, truth_a, mig_b, truth_b),
                    iteration_candidates=(3,),
                    auto_evaluate_merge=False,
                )
                assert rep.split_half_result is not None
                c2_info = rep.split_half_result["chi2_closure"]
                assert isinstance(c2_info, dict)
                red_chi2s.append(float(c2_info["reduced_chi2"]))
            mean_red = float(np.mean(red_chi2s))
            assert 0.5 < mean_red < 1.6, f"Expected calibrated reduced chi^2 ~ 1 at eff={eff_val}, got {mean_red:.3f}"

        # Zero systematic error on a biased bin must fail closed (never divide by 1.0 and falsely pass!)
        grid, R, mig, truth_mc = _make_24cell_response()
        alt = truth_mc * np.repeat([0.90, 1.00, 1.10, 1.15], 6)
        zero_syst = np.zeros_like(truth_mc)
        cl = run_unfolding_closure_test(alt, R, R @ alt, truth_prior=truth_mc, n_iterations=2, syst_errors=zero_syst)
        assert cl["bias_within_syst"] is False
        assert cl["max_bias_to_syst_ratio"] is None
        json.dumps(cl, allow_nan=False)

        # Accumulator rejects half-specified reco inputs
        acc = ResponseMatrixAccumulator(grid)
        with pytest.raises(ValueError, match="both be provided or both be None"):
            acc.add_mc_chunk([1, 2], [0.3, 0.6], reco_mult=[1, 2], reco_kin=None)


class TestBlindedCrossSectionGateRunnerAndJaggedRoot:
    """Fail-closed Gate 0/1/2 blinding enforcement, automatic artifact persistence, and jagged ROOT streaming."""

    def test_blinded_runner_refuses_unblinding_until_all_gates_pass_and_saves_artifacts(self, tmp_path: Path):
        grid, R, mig, truth_mc = _make_24cell_response(high_mult_diag_frac=0.72, high_mult_leak_to_2=0.16)
        eff = np.sum(R, axis=0)
        flux = 3.2e11
        n_targets = 3.0e29
        pt_widths = grid.kinematic_widths

        # Simulated true data spectrum (slightly shifted from MC prior) & background
        truth_data = truth_mc * np.repeat([0.96, 1.01, 1.05, 1.03], 6)
        bkg_counts = 0.12 * (R @ truth_mc)
        data_counts = (R @ truth_data) + bkg_counts
        inc_xsec_true = np.sum(truth_data.reshape(4, 6), axis=0) / (flux * n_targets * pt_widths)
        inc_cov = np.diag((0.05 * inc_xsec_true) ** 2)

        out_dir = tmp_path / "minerva_run"
        runner = BlindedCrossSectionGateRunner(grid, output_dir=out_dir)

        # 1) Before ANY gate passes -> MUST refuse to unblind!
        assert runner.is_unblinded is False
        with pytest.raises(BlindingViolationError) as exc0:
            runner.extract_unblinded_multiplicity(data_counts, bkg_counts, R, flux, n_targets)
        assert len(exc0.value.blocking_gates) == 3

        # Blinded MC-only artifacts CAN be saved safely without exposing data multiplicity
        blind_paths = runner.save_blinded_artifacts(
            response_matrix=R, efficiency=eff, mc_folded_spectrum=R @ truth_mc, background_counts=bkg_counts
        )
        assert Path(blind_paths["response_matrix_npy"]).is_file()
        assert Path(blind_paths["gate_audit_json"]).is_file()

        # 2) Gate 0 fails when topic is NOT cleared
        sample_df = pd.DataFrame(
            {
                "p_T_mu": [0.18, 0.45, 0.72, 1.10],
                "p_parallel_mu": [3.5, 5.2, 6.1, 4.0],
                "theta_mu": [5.0, 9.2, 12.5, 14.0],
                "proton_KE": [180.0, 250.0, 310.0, 145.0],
                "pion_KE": [65.0, 80.0, 50.0, 120.0],
            }
        )
        dim_contract = build_minerva_dimensional_contract()
        df_contract = DataFrameContract(
            columns=[
                ColumnContract(name="p_T_mu", dtype="float", nullable=False, min_value=0.0, max_value=2.5),
                ColumnContract(name="theta_mu", dtype="float", nullable=False, min_value=0.0, max_value=20.0),
            ]
        )
        v0_fail = runner.run_gate0(
            topic_cleared=False,
            sample_df=sample_df,
            dataframe_contract=df_contract,
            dimensional_contract=dim_contract,
        )
        assert v0_fail.passed is False
        with pytest.raises(BlindingViolationError):
            runner.export_folded_fallback(data_counts, bkg_counts, R)

        # Now Gate 0 passes with topic clearance + contracts
        v0_ok = runner.run_gate0(
            topic_cleared=True,
            sample_df=sample_df,
            dataframe_contract=df_contract,
            dimensional_contract=dim_contract,
        )
        assert v0_ok.passed is True
        # Still blinded because Gate 1 & Gate 2 have not passed!
        with pytest.raises(BlindingViolationError):
            runner.extract_unblinded_multiplicity(data_counts, bkg_counts, R, flux, n_targets)

        # 3) Gate 1 fails if inclusive p_T disagrees strongly with published measurement
        v1_fail = runner.run_gate1(inc_xsec_true * 1.40, inc_xsec_true, inc_cov)
        assert v1_fail.passed is False
        with pytest.raises(BlindingViolationError):
            runner.extract_unblinded_multiplicity(data_counts, bkg_counts, R, flux, n_targets)

        # Gate 1 passes when inclusive p_T matches within covariance
        v1_ok = runner.run_gate1(inc_xsec_true * 1.01, inc_xsec_true, inc_cov)
        assert v1_ok.passed is True
        # Still blinded because Gate 2 has not passed!
        with pytest.raises(BlindingViolationError):
            runner.extract_unblinded_multiplicity(data_counts, bkg_counts, R, flux, n_targets)

        # Folded-spectrum fallback IS allowed once Gates 0 & 1 pass
        fb = runner.export_folded_fallback(data_counts, bkg_counts, R, output_dir=tmp_path / "fallback")
        assert Path(fb["saved_artifacts"]["folded_spectrum_json"]).is_file()

        # 4) Gate 2 passes on split halves + alternate model
        rng = np.random.RandomState(42)
        mig_a = rng.poisson(0.5 * mig).astype(float)
        missed_a = rng.poisson(0.5 * truth_mc * np.maximum(1.0 - eff, 0.0)).astype(float)
        truth_a = np.sum(mig_a, axis=0) + missed_a
        mig_b = rng.poisson(0.5 * mig).astype(float)
        missed_b = rng.poisson(0.5 * truth_mc * np.maximum(1.0 - eff, 0.0)).astype(float)
        truth_b = np.sum(mig_b, axis=0) + missed_b
        alt_mod = truth_mc * np.repeat([0.94, 1.00, 1.08, 1.12], 6)
        v2_ok = runner.run_gate2(
            mig,
            truth_mc,
            split_half=(mig_a, truth_a, mig_b, truth_b),
            alternate_models={"2p2h_alt": (alt_mod, R @ alt_mod)},
            syst_errors=0.06 * truth_mc,
            iteration_candidates=(3, 4, 6),
        )
        assert v2_ok.passed is True
        assert runner.is_unblinded is True

        # 5) Propagate multi-universe flux & background systematics through unfolding and extract final xsec!
        univ_groups = propagate_universes_through_unfolding(
            data_counts,
            bkg_counts,
            R,
            eff,
            flux,
            n_targets,
            grid.cell_widths,
            truth_prior=truth_mc,
            n_iterations=runner.gate2_report.recommended_iterations if runner.gate2_report else 4,
            universe_specs={
                "flux": {"flux": flux * (1.0 + rng.normal(0.0, 0.04, size=12))},
                "bkg_norm": {"background": bkg_counts[None, :] * (1.0 + rng.normal(0.0, 0.05, size=(10, 1)))},
            },
        )
        assert univ_groups["flux"].shape == (12, 24)
        assert univ_groups["bkg_norm"].shape == (10, 24)

        unblinded = runner.extract_unblinded_multiplicity(
            data_counts,
            bkg_counts,
            R,
            flux,
            n_targets,
            truth_prior=truth_mc,
            universe_groups=univ_groups,
            model_predictions={"MC_CV": truth_mc / (flux * n_targets * grid.cell_widths)},
        )
        assert unblinded.cross_section.shape == (24,)
        assert unblinded.covariance_result.total_cov.shape == (24, 24)
        assert "flux" in unblinded.covariance_result.syst_cov_by_source
        assert "unfolding" in unblinded.covariance_result.syst_cov_by_source
        assert unblinded.sum_rule_check is not None
        assert unblinded.sum_rule_check["passes_covariance_gate"] is True
        assert "MC_CV" in unblinded.model_comparisons

        # Verify all required artifacts were saved automatically and are valid strict JSON
        for key in (
            "folded_spectrum_json",
            "folded_spectrum_csv",
            "response_matrix_npy",
            "response_matrix_json",
            "efficiency_json",
            "total_covariance_npy",
            "shape_only_covariance_npy",
            "covariance_json",
            "unfolded_cross_section_csv",
            "unfolded_cross_section_json",
            "gate_audit_json",
        ):
            p = Path(unblinded.saved_artifacts[key])
            assert p.is_file(), f"Expected saved artifact missing: {key}"
            if p.suffix == ".json":
                json.loads(p.read_text(encoding="utf-8"))

        # Top-level lazy exports
        assert acdso.BlindedCrossSectionGateRunner is BlindedCrossSectionGateRunner
        assert acdso.multi_universe_covariance is multi_universe_covariance
        assert acdso.iter_root_jagged is iter_root_jagged
        assert acdso.MultiplicityGridSpec is MultiplicityGridSpec

    def test_out_of_core_jagged_root_reader_and_branch_audit(self, tmp_path: Path):
        try:
            import awkward as ak  # type: ignore[import-not-found]
            import uproot  # type: ignore[import-not-found]
        except ImportError:
            fake_root = tmp_path / "minerva_jagged.root"
            fake_root.write_bytes(b"root")
            with pytest.raises(ImportError, match="uproot|awkward"):
                list(iter_root_jagged(fake_root))
            return

        # Write TWO real multi-event ROOT files with scalar muon branches + variable-length jagged prong arrays
        root_f1 = tmp_path / "playlist1a_part1.root"
        root_f2 = tmp_path / "playlist1a_part2.root"
        for idx, dst in enumerate((root_f1, root_f2)):
            base = idx * 6
            with uproot.recreate(str(dst)) as rf:
                rf["Meta"] = {"pot": np.array([1.2e20], dtype=np.float64)}
                rf["MasterAnaDev"] = {
                    "muon_pT": np.array([0.15, 0.32, 0.48, 0.70, 1.05, 1.80], dtype=np.float64),
                    "muon_pz": np.array([4.0, 5.5, 6.2, 3.8, 7.1, 4.9], dtype=np.float64),
                    "muon_theta": np.array([4.5, 7.2, 10.1, 12.8, 15.0, 18.2], dtype=np.float64),
                    "n_michel": np.array([0, 1, 0, 0, 2, 0], dtype=np.int32),
                    "dead_branch": np.full(6, -9999.0, dtype=np.float64),
                    "prong_proton_score": ak.Array(
                        [
                            [],
                            [0.82],
                            [0.91, 0.14],
                            [0.76, 0.88, 0.65],
                            [0.21, 0.94],
                            [0.85, 0.79, 0.62, 0.90],
                        ]
                    ),
                    "prong_KE": ak.Array(
                        [
                            [],
                            [210.0 + base],
                            [185.0, 60.0],
                            [150.0, 320.0, 140.0],
                            [45.0, 260.0],
                            [135.0, 190.0, 220.0, 310.0],
                        ]
                    ),
                    "prong_exiting": ak.Array(
                        [
                            [],
                            [0],
                            [0, 1],
                            [0, 0, 0],
                            [1, 0],
                            [0, 0, 1, 0],
                        ]
                    ),
                }

        # 1) Branch metadata inspection classifies jagged vs scalar cleanly
        insp = inspect_root_branches(root_f1)
        assert insp["tree"] == "MasterAnaDev"
        assert insp["num_entries"] == 6
        b_by_name = {b["name"]: b for b in insp["branches"]}
        assert b_by_name["muon_pT"]["is_jagged"] is False
        assert b_by_name["prong_proton_score"]["is_jagged"] is True
        assert b_by_name["prong_KE"]["is_jagged"] is True

        # 2) Gate 0 branch audit detects populated alias branches AND catches sentinel-only / missing branches
        audit_ok = audit_root_tree_branches(
            root_f1,
            {
                "muon_pt": ["missing_alias", "muon_pT"],
                "proton_score": ["prong_proton_score"],
                "michel": ["n_michel"],
            },
            sample_entries=6,
        )
        assert audit_ok["passed"] is True
        assert audit_ok["resolved_branches"]["muon_pt"] == "muon_pT"
        assert audit_ok["branch_details"]["proton_score"]["n_nonempty_events"] == 5
        json.dumps(audit_ok, allow_nan=False)

        audit_bad = audit_root_tree_branches(
            root_f1,
            ["muon_pT", "dead_branch", "nonexistent_truth_branch"],
            sample_entries=6,
        )
        assert audit_bad["passed"] is False
        assert "nonexistent_truth_branch" in audit_bad["missing_branches"]
        assert "dead_branch" in audit_bad["unpopulated_branches"]

        # 3) Multi-file out-of-core streaming with step_size=4 & entry window [2, 10)
        chunks = list(
            iter_root_jagged(
                [root_f1, root_f2],
                expressions=["muon_pT", "prong_proton_score", "prong_KE"],
                step_size=4,
                entry_start=2,
                entry_stop=10,
            )
        )
        assert sum(len(c) for c in chunks) == 8

        # 4) Streaming map-reduce counting protons (score > 0.5 and KE > 125 MeV) directly into accumulator
        grid = MultiplicityGridSpec.minerva_default()
        acc = ResponseMatrixAccumulator(grid)

        def _reduce_chunk(state: ResponseMatrixAccumulator, chunk: Any) -> ResponseMatrixAccumulator:
            is_proton = (chunk["prong_proton_score"] > 0.5) & (chunk["prong_KE"] > 125.0)
            n_protons = np.asarray(ak.to_numpy(ak.sum(is_proton, axis=1)), dtype=np.int64)
            pt_vals = np.asarray(ak.to_numpy(chunk["muon_pT"]), dtype=np.float64)
            state.add_data_chunk(n_protons, pt_vals)
            return state

        final_acc, stream_stats = reduce_root_jagged(
            [root_f1, root_f2],
            _reduce_chunk,
            acc,
            expressions=["muon_pT", "prong_proton_score", "prong_KE"],
            step_size=3,
        )
        assert stream_stats["n_events"] == 12
        assert stream_stats["n_chunks"] == 4
        # Per file, proton counts for the 6 events are [0, 1, 1, 3, 1, 4->clip 3] -> total 12 events
        built = final_acc.build()
        assert math.isclose(float(np.sum(built["data_counts"])), 12.0, rel_tol=1e-12)
        # Check N>=3 bin received events 3 and 5 from both files (4 events total)
        assert math.isclose(float(np.sum(built["data_counts"].reshape(4, 6)[3])), 4.0, rel_tol=1e-12)

        # 5) Flatten bounded Awkward chunk to tidy per-prong pandas DataFrame (including 0-prong event!)
        first_chunk = next(
            iter_root_jagged(
                root_f1,
                expressions=["muon_pT", "prong_proton_score", "prong_KE", "prong_exiting"],
                step_size=6,
            )
        )
        prong_df = flatten_jagged_chunk(first_chunk)
        # Total prongs across the 6 events: 0 + 1 + 2 + 3 + 2 + 4 = 12
        assert len(prong_df) == 12
        assert set(["event_idx", "prong_idx", "muon_pT", "prong_proton_score", "prong_KE", "prong_exiting"]).issubset(
            prong_df.columns
        )
        # Event 0 had 0 prongs, so event_idx 0 does not appear; event 3 has prong_idx [0, 1, 2]
        assert 0 not in set(prong_df["event_idx"].tolist())
        assert prong_df.loc[prong_df["event_idx"] == 3, "prong_idx"].tolist() == [0, 1, 2]

        # 6) Mismatched jagged array lengths raise clear ValueError
        bad_chunk = ak.Array({"a": [[1, 2], [3]], "b": [[10], [20, 30]]})
        with pytest.raises(ValueError, match="lengths that do not match"):
            flatten_jagged_chunk(bad_chunk, jagged_fields=["a", "b"])

        # 7) Paths containing literal '[' / ']' brackets work without glob misclassification
        bracket_dir = tmp_path / "case[0]"
        bracket_dir.mkdir()
        bracket_root = bracket_dir / "sample.root"
        bracket_root.write_bytes(root_f1.read_bytes())
        b_chunks = list(iter_root_jagged(bracket_root, expressions=["muon_pT"], step_size=6))
        assert sum(len(c) for c in b_chunks) == 6

        # 8) Multi-file iter_root_jagged applies raw [entry_start, entry_stop) BEFORE cut (matching single-file!)
        cut_chunks = list(
            iter_root_jagged(
                [root_f1, root_f2],
                expressions=["muon_pT"],
                cut="muon_pT > 0.40",
                step_size=3,
                entry_start=2,
                entry_stop=10,
            )
        )
        pt_streamed = np.concatenate([np.asarray(ak.to_numpy(c["muon_pT"])) for c in cut_chunks])
        assert np.allclose(pt_streamed, [0.48, 0.70, 1.05, 1.80, 0.48, 0.70], rtol=1e-12)

        # 8b) Cut referencing an auxiliary branch not in `expressions` drops the extra cut-only field
        aux_cut_chunks = list(
            iter_root_jagged(
                root_f1,
                expressions=["muon_pT"],
                cut="n_michel >= 1",
                step_size=6,
            )
        )
        assert len(aux_cut_chunks) == 1
        assert list(aux_cut_chunks[0].fields) == ["muon_pT"]
        assert np.allclose(np.asarray(ak.to_numpy(aux_cut_chunks[0]["muon_pT"])), [0.32, 1.05], rtol=1e-12)

        # 8c) Explicit classic TTree (`mktree`) also obeys entry window + cut identically
        ttree_root = tmp_path / "classic_ttree.root"
        with uproot.recreate(str(ttree_root)) as rf:
            rf.mktree("MasterAnaDev", {"muon_pT": np.float64, "n_michel": np.int32})
            rf["MasterAnaDev"].extend(
                {
                    "muon_pT": np.array([0.15, 0.32, 0.48, 0.70, 1.05, 1.80], dtype=np.float64),
                    "n_michel": np.array([0, 1, 0, 0, 2, 0], dtype=np.int32),
                }
            )
        ttree_chunks = list(
            iter_root_jagged(
                ttree_root,
                expressions=["muon_pT"],
                cut="muon_pT > 0.40",
                step_size=3,
                entry_start=1,
                entry_stop=5,
            )
        )
        assert np.allclose(
            np.concatenate([np.asarray(ak.to_numpy(c["muon_pT"])) for c in ttree_chunks]),
            [0.48, 0.70, 1.05],
            rtol=1e-12,
        )

        # 9) flatten_jagged_chunk cleanly expands 3D fixed-width inner vectors (e.g., prong_axis_vector)
        vec3_chunk = ak.Array(
            {
                "muon_pT": [0.2, 0.5, 0.9],
                "prong_KE": [[], [200.0], [150.0, 260.0]],
                "prong_axis_vector": [[], [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
            }
        )
        df_vec3 = flatten_jagged_chunk(vec3_chunk)
        assert len(df_vec3) == 3
        assert set(["prong_axis_vector_0", "prong_axis_vector_1", "prong_axis_vector_2"]).issubset(df_vec3.columns)
        assert np.allclose(df_vec3["prong_axis_vector_0"].to_numpy(dtype=float), [1.0, 0.0, 0.0])

    def test_gate2_blinding_enforces_fake_data_merged_18cell_unblinding_and_eff_universes(self, tmp_path: Path):
        # 1) Calling run_gate2 without fake-data tests MUST fail closed and keep data blinded
        grid, R, mig, truth_mc = _make_24cell_response(high_mult_diag_frac=0.72, high_mult_leak_to_2=0.16)
        flux = 3.0e11
        n_targets = 3.0e29
        runner_strict = BlindedCrossSectionGateRunner(grid, output_dir=tmp_path / "strict")
        sample_df = pd.DataFrame(
            {"p_T_mu": [0.3], "p_parallel_mu": [4.0], "theta_mu": [8.0], "proton_KE": [200.0], "pion_KE": [60.0]}
        )
        assert runner_strict.run_gate0(
            topic_cleared=True, sample_df=sample_df, dimensional_contract=build_minerva_dimensional_contract()
        ).passed
        inc_x = np.sum(truth_mc.reshape(4, 6), axis=0) / (flux * n_targets * grid.kinematic_widths)
        assert runner_strict.run_gate1(inc_x, inc_x, np.diag((0.05 * inc_x) ** 2)).passed
        v2_empty = runner_strict.run_gate2(mig, truth_mc)
        assert v2_empty.passed is False
        assert runner_strict.is_unblinded is False

        # 2) Unblinding after automatic 24 -> 18 cell merge when N>=3 collapses
        grid_w, R_w, mig_w, truth_w = _make_24cell_response(high_mult_diag_frac=0.22, high_mult_leak_to_2=0.66)
        eff_w = np.sum(R_w, axis=0)
        rng = np.random.RandomState(77)
        mig_a = rng.poisson(0.5 * mig_w).astype(float)
        truth_a = np.sum(mig_a, axis=0) + rng.poisson(0.5 * truth_w * np.maximum(1.0 - eff_w, 0.0)).astype(float)
        mig_b = rng.poisson(0.5 * mig_w).astype(float)
        truth_b = np.sum(mig_b, axis=0) + rng.poisson(0.5 * truth_w * np.maximum(1.0 - eff_w, 0.0)).astype(float)
        alt_w = truth_w * np.repeat([0.95, 1.00, 1.05, 1.08], 6)

        runner_m = BlindedCrossSectionGateRunner(grid_w, output_dir=tmp_path / "merged_run")
        assert runner_m.run_gate0(
            topic_cleared=True, sample_df=sample_df, dimensional_contract=build_minerva_dimensional_contract()
        ).passed
        inc_w = np.sum(truth_w.reshape(4, 6), axis=0) / (flux * n_targets * grid_w.kinematic_widths)
        assert runner_m.run_gate1(inc_w, inc_w, np.diag((0.05 * inc_w) ** 2)).passed
        v2_m = runner_m.run_gate2(
            mig_w,
            truth_w,
            split_half=(mig_a, truth_a, mig_b, truth_b),
            alternate_models={"alt": (alt_w, R_w @ alt_w)},
            syst_errors=0.08 * truth_w,
            iteration_candidates=(4, 6),
            min_diagonal_fraction=0.40,
            auto_evaluate_merge=True,
        )
        assert v2_m.passed is True
        assert runner_m.is_unblinded is True
        assert runner_m.active_grid.n_cells == 18

        bkg_24 = 0.10 * (R_w @ truth_w)
        data_24 = (R_w @ truth_w) + bkg_24
        # Passing unmerged 24-cell arrays to an 18-cell active runner must raise ValueError
        with pytest.raises(ValueError, match="active 18-cell grid"):
            runner_m.extract_unblinded_multiplicity(data_24, bkg_24, R_w, flux, n_targets)

        merged_inputs = merge_multiplicity_bins(
            mig_w,
            truth_w,
            grid_w,
            new_max_multiplicity=2,
            vectors={"data": data_24, "bkg": bkg_24},
        )
        unb_18 = runner_m.extract_unblinded_multiplicity(
            merged_inputs["vectors"]["data"],
            merged_inputs["vectors"]["bkg"],
            merged_inputs["response_matrix"],
            flux,
            n_targets,
            truth_prior=merged_inputs["truth_counts"],
        )
        assert unb_18.cross_section.shape == (18,)
        assert unb_18.sum_rule_check is not None
        assert unb_18.sum_rule_check["passes_covariance_gate"] is True

        # 3) propagate_universes_through_unfolding: shape checks, eff shifts, and already_efficiency_corrected=False
        eff = np.sum(R, axis=0)
        bkg = 0.10 * (R @ truth_mc)
        data_c = (R @ truth_mc) + bkg
        with pytest.raises(ValueError, match="background"):
            propagate_universes_through_unfolding(
                data_c, bkg, R, eff, flux, n_targets, grid.cell_widths,
                universe_specs={"bad_bkg": {"background": bkg}},  # 1D instead of (n_univ, 24)
            )
        with pytest.raises(ValueError, match="unit-column smearing matrix"):
            propagate_universes_through_unfolding(
                data_c, bkg, R, eff, flux, n_targets, grid.cell_widths,
                universe_specs={"flux": {"flux": [flux]}},
                already_efficiency_corrected=False,
            )

        # Efficiency-only shift on full R matches exact 1 / 1.10 scaling on truth_mc
        eff_shift = propagate_universes_through_unfolding(
            data_c, bkg, R, eff, flux, n_targets, grid.cell_widths,
            truth_prior=truth_mc,
            n_iterations=4,
            universe_specs={"eff_up": {"efficiency": np.vstack([eff, 1.10 * eff])}},
        )["eff_up"]
        assert np.allclose(eff_shift[1], eff_shift[0] / 1.10, rtol=1e-10)

        # Unit-column smearing matrix S with already_efficiency_corrected=False matches full R identically
        S_unit = R / eff[None, :]
        xsec_from_S = propagate_universes_through_unfolding(
            data_c, bkg, S_unit, eff, flux, n_targets, grid.cell_widths,
            truth_prior=eff * truth_mc,
            n_iterations=4,
            universe_specs={"nom": {"flux": [flux]}},
            already_efficiency_corrected=False,
        )["nom"][0]
        assert np.allclose(xsec_from_S, eff_shift[0], rtol=1e-10)


class TestWienerSVDAndEfficiencyMaps:
    """Wiener-SVD (+ A_C) primary unfolding, 2D (T, theta) efficiency maps, proton PID, and 2p merging."""

    def test_wiener_svd_ac_exact_identity_covariance_and_model_chi2(self, tmp_path: Path):
        grid, R, mig, truth_mc = _make_24cell_response(high_mult_diag_frac=0.72, high_mult_leak_to_2=0.16)
        eff = np.sum(R, axis=0)
        truth_alt = truth_mc * np.repeat([0.93, 1.01, 1.09, 1.15], 6)
        meas_alt = R @ truth_alt
        meas_cov = np.diag(np.maximum(meas_alt, 1.0))

        # Test all curvature orders (0=norm, 1=first-diff, 2=second-diff block-diagonal over 4x6 grid)
        for reg_order in (0, 1, 2):
            C = build_wiener_curvature_matrix(grid.n_cells, reg_order=reg_order, grid=grid)
            assert C.shape == (24, 24)
            # Block-diagonal structure: zero coupling between N=0 and N=1 multiplicity slices
            assert np.allclose(C[:6, 6:12], 0.0)

            wsvd = unfold_wiener_svd(
                meas_alt,
                R,
                signal_prior=truth_mc,
                measured_cov=meas_cov,
                reg_order=reg_order,
                grid=grid,
            )
            assert wsvd.method == "wiener_svd"
            assert wsvd.smearing_matrix is not None
            assert wsvd.wiener_filter is not None
            assert wsvd.covariance is not None

            # Exact Wiener filter bounds 0 <= W_i <= 1 (matching Lean 4 wiener_filter_bounds)
            assert bool(np.all((wsvd.wiener_filter >= 0.0) & (wsvd.wiener_filter <= 1.0)))

            # Exact algebraic identity A_C == U_WSVD @ R
            assert np.allclose(wsvd.unfolding_matrix @ R, wsvd.smearing_matrix, rtol=1e-10, atol=1e-10)

            # Exact zero regularization bias against A_C @ truth_alt
            ac_truth = wsvd.smearing_matrix @ truth_alt
            assert np.allclose(wsvd.unfolded, ac_truth, rtol=1e-10, atol=1e-10)

            # Covariance is symmetric PSD
            assert np.allclose(wsvd.covariance, wsvd.covariance.T, rtol=1e-12, atol=1e-12)
            min_eig = float(np.min(np.linalg.eigvalsh(wsvd.covariance)))
            assert min_eig >= -1e-9

        # Cross-section space A_C^(sigma) and wiener_svd_model_chi2 at 1e-39 cm^2 physical scale
        flux = 3.0e11
        n_targets = 3.0e29
        wsvd2 = unfold_wiener_svd(meas_alt, R, signal_prior=truth_mc, measured_cov=meas_cov, reg_order=2, grid=grid)
        assert wsvd2.smearing_matrix is not None and wsvd2.covariance is not None
        xsec_wsvd, cov_xsec = extract_differential_cross_section(
            wsvd2.unfolded, eff, flux, n_targets, grid.cell_widths, unfolded_cov=wsvd2.covariance
        )
        assert cov_xsec is not None
        ac_xsec = scale_smearing_matrix_for_xsec(wsvd2.smearing_matrix, grid.cell_widths)
        xsec_true_alt = truth_alt / (flux * n_targets * grid.cell_widths)
        xsec_true_mc = truth_mc / (flux * n_targets * grid.cell_widths)

        # True model folded through A_C gives exact chi2 == 0!
        c2_true = wiener_svd_model_chi2(xsec_wsvd, xsec_true_alt, cov_xsec, ac_xsec, bin_widths=grid.cell_widths)
        assert c2_true["folded_with_ac"] is True
        assert c2_true["absolute"]["chi2"] < 1e-10
        assert c2_true["shape_only"] is not None and c2_true["shape_only"]["chi2"] < 1e-10
        json.dumps(c2_true, allow_nan=False)

        # Discrepant MC CV model yields clear nonzero chi2
        c2_mc = wiener_svd_model_chi2(xsec_wsvd, xsec_true_mc, cov_xsec, ac_xsec, bin_widths=grid.cell_widths)
        assert c2_mc["absolute"]["chi2"] > 10.0

        # Advisory Gate 0 mode (per Bryan Ramson) keeps Gates 1 & 2 strictly fail-closed while persisting A_C
        runner_adv = BlindedCrossSectionGateRunner(
            grid,
            output_dir=tmp_path / "wsvd_adv",
            gate0_advisory=True,
            unfolding_method="wiener_svd",
        )
        assert runner_adv.is_unblinded is False
        inc_x = np.sum(xsec_true_alt.reshape(4, 6), axis=0)
        assert runner_adv.run_gate1(inc_x, inc_x, np.diag((0.05 * inc_x) ** 2)).passed
        assert runner_adv.is_unblinded is False  # Gate 2 still blocks!

        rng = np.random.RandomState(2026)
        mig_a = rng.poisson(0.5 * mig).astype(float)
        truth_a = np.sum(mig_a, axis=0) + rng.poisson(0.5 * truth_mc * np.maximum(1.0 - eff, 0.0)).astype(float)
        mig_b = rng.poisson(0.5 * mig).astype(float)
        truth_b = np.sum(mig_b, axis=0) + rng.poisson(0.5 * truth_mc * np.maximum(1.0 - eff, 0.0)).astype(float)
        assert runner_adv.run_gate2(
            mig,
            truth_mc,
            split_half=(mig_a, truth_a, mig_b, truth_b),
            alternate_models={"alt": (truth_alt, meas_alt)},
            syst_errors=0.06 * truth_mc,
            iteration_candidates=(3, 4, 6),
        ).passed
        assert runner_adv.is_unblinded is True

        unb = runner_adv.extract_unblinded_multiplicity(
            meas_alt,
            np.zeros_like(meas_alt),
            R,
            flux,
            n_targets,
            truth_prior=truth_mc,
            model_predictions={"GENIE_alt": xsec_true_alt},
        )
        assert unb.primary_method == "wiener_svd"
        assert unb.wiener_svd_unfolded is not None
        assert unb.smearing_matrix_ac is not None
        assert Path(unb.saved_artifacts["smearing_matrix_ac_npy"]).is_file()
        assert Path(unb.saved_artifacts["smearing_matrix_ac_json"]).is_file()
        assert unb.model_comparisons["GENIE_alt"]["folded_with_ac"] is True
        assert unb.model_comparisons["GENIE_alt"]["absolute"]["chi2"] < 1e-10
        assert len(MINERVA_SYSTEMATIC_FAMILIES) == 10
        assert len(MINERVA_TRUTH_GENERATOR_MODELS) == 6
        assert acdso.unfold_wiener_svd is unfold_wiener_svd
        assert acdso.compute_efficiency_map_2d is compute_efficiency_map_2d

    def test_2d_efficiency_maps_threshold_freezing_pid_and_two_proton_merging(self):
        rng = np.random.RandomState(314)
        n_p = 8000
        # Simulated protons: efficiency turns on smoothly above T_p ~ 125 MeV, zero in 70-110 deg blind band
        ke_p = rng.uniform(0.0, 950.0, size=n_p)
        th_p = rng.uniform(0.0, 180.0, size=n_p)
        in_blind = (th_p >= 70.0) & (th_p <= 110.0)
        eff_prob = np.where(in_blind, 0.02, 0.72 / (1.0 + np.exp(-(ke_p - 115.0) / 15.0)))
        is_rec_p = rng.uniform(0.0, 1.0, size=n_p) < eff_prob

        emap = compute_efficiency_map_2d(ke_p, th_p, is_rec_p, species="proton")
        assert isinstance(emap, EfficiencyMap2D)
        assert emap.efficiency.shape == (emap.n_ke_bins, emap.n_theta_bins)
        assert bool(np.any(emap.blind_theta_mask))
        json.dumps(emap.to_dict(), allow_nan=False)

        frozen = freeze_kinematic_thresholds(emap, min_efficiency=0.45, provisional_threshold_mev=125.0)
        assert frozen["plateau_found"] is True
        assert frozen["frozen_ke_threshold_mev"] <= 125.0
        assert frozen["provisional_threshold_acceptable"] is True
        assert frozen["plateau_active_efficiency"] > 0.55
        json.dumps(frozen, allow_nan=False)

        # Proton-score PID cut optimization maximizes efficiency * purity cleanly
        scores_p = np.clip(rng.normal(0.78, 0.14, size=2000), 0.0, 1.0)
        scores_pi = np.clip(rng.normal(0.24, 0.15, size=2000), 0.0, 1.0)
        pid_res = optimize_proton_score_cut(
            np.concatenate([scores_p, scores_pi]),
            np.concatenate([np.ones(2000, dtype=bool), np.zeros(2000, dtype=bool)]),
        )
        assert 0.35 < pid_res["optimal_threshold"] < 0.70
        assert pid_res["optimal_efficiency"] > 0.85
        assert pid_res["optimal_purity"] > 0.85
        json.dumps(pid_res, allow_nan=False)

        # Two-proton vertex merging diagnostic (higher merge rate at narrow opening angles!)
        n_ev = 2000
        true_np = np.full(n_ev, 2, dtype=int)
        dtheta = rng.uniform(0.0, 180.0, size=n_ev)
        merge_p = np.where(dtheta < 30.0, 0.55, 0.10)
        u_draw = rng.uniform(0.0, 1.0, size=n_ev)
        reco_np = np.where(u_draw < merge_p, 1, 2)
        m_diag = analyze_two_proton_vertex_merging(true_np, reco_np, opening_angle_deg=dtheta)
        assert m_diag["n_true_two_proton_events"] == 2000.0
        assert 0.10 < m_diag["merged_to_1_fraction"] < 0.30
        narrow_bin = m_diag["by_opening_angle"][0]
        wide_bin = m_diag["by_opening_angle"][-1]
        assert narrow_bin["merged_to_1_fraction"] > wide_bin["merged_to_1_fraction"] + 0.25
        json.dumps(m_diag, allow_nan=False)


class TestNativeRoot6HarvesterBridge:
    """Verify native compiled C++17 ROOT6/MAT harvester sources, bridge, and fail-closed blinding."""

    def test_root6_cpp_sources_and_bridge_never_import_pyroot(self, tmp_path):
        from acdso.physics import (
            build_root6_harvester_command,
            detect_root6_environment,
            load_harvested_root6_outputs,
        )

        env = detect_root6_environment()
        assert env["preferred_production_backend"] == "root6_cpp"
        assert env["pyroot_used"] is False
        assert env["cpp_source_present"] is True
        assert env["cmake_present"] is True

        cpp_text = Path(env["cpp_source_path"]).read_text(encoding="utf-8")
        assert "TTreeReader" in cpp_text
        assert "TChain" in cpp_text
        assert "HAVE_PLOTUTILS" in cpp_text
        assert "BLINDING_VIOLATION" in cpp_text
        # GENIE 2.12 base-model E_nu cross-checks & explicit nuclear-target separation
        assert "h_enu_reco" in cpp_text
        assert "mc_incomingE" in cpp_text
        assert "mc_intType" in cpp_text
        assert "mc_targetZ" in cpp_text
        assert "genie_base_mc_present" in cpp_text
        assert "classify_detector_region" in cpp_text
        assert "PlasticSideband_US_DS" in cpp_text

        fake_bin = tmp_path / "minerva_multiplicity_harvester"
        out_root = tmp_path / "harvested.root"
        out_json = tmp_path / "harvest_summary.json"

        # Invalid region rejected cleanly
        with pytest.raises(ValueError, match="region"):
            build_root6_harvester_command(
                fake_bin,
                input_files=[tmp_path / "data.root"],
                region="invalid_region",
                output_root=out_root,
                output_json=out_json,
            )

        # Fail-closed blinding check in command builder
        with pytest.raises(ValueError, match="blinding"):
            build_root6_harvester_command(
                fake_bin,
                input_files=[tmp_path / "data.root"],
                output_root=out_root,
                output_json=out_json,
                unblind_multiplicity=True,
                gates_verified=False,
            )

        argv = build_root6_harvester_command(
            fake_bin,
            input_files=[tmp_path / "run1.root"],
            region="tracker_ch",
            output_root=out_root,
            output_json=out_json,
            max_events=5000,
        )
        assert "--input" in argv
        assert "--region" in argv and "tracker_ch" in argv
        assert "--output-root" in argv
        assert "--output-json" in argv
        assert "--unblind-multiplicity" not in argv

        # Load harvested JSON summary produced by native C++ harvester
        out_json.write_text(
            json.dumps(
                {
                    "harvester_backend": "root6_cpp",
                    "root_version": "6.32/02",
                    "plotutils_mat_enabled": True,
                    "sample_kind": "DATA",
                    "blinded": True,
                    "cutflow": {"total_events": 6304, "after_muon_pz_1p5_to_60gev": 843},
                    "w_exp_regions": {
                        "n_valid_w_events": 815,
                        "delta_region_lt_1p4_gev": 309,
                        "higher_res_region_1p4_to_1p8_gev": 158,
                        "sis_dis_region_ge_1p8_gev": 348,
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded = load_harvested_root6_outputs(out_json)
        assert loaded["harvester_backend"] == "root6_cpp"
        assert loaded["blinded"] is True
        assert loaded["cutflow"]["after_muon_pz_1p5_to_60gev"] == 843

    def test_published_nuclear_comparisons_and_provenance_audit(self, tmp_path):
        from acdso.physics.cli_runner import _analyze_published_nuclear_comparisons

        # Mirror exact NUISANCE table layouts for CCinc, CCDIS, and CC0pi nuclear target ratios
        (tmp_path / "channels" / "CCinc").mkdir(parents=True)
        (tmp_path / "channels" / "CCDIS").mkdir(parents=True)
        (tmp_path / "channels" / "CC0pi").mkdir(parents=True)
        (tmp_path / "channels" / "NukeCC0pi_2D").mkdir(parents=True)
        (tmp_path / "channels" / "NukeCC0pi_2D" / "nuke_cc0pi_2d.root").write_bytes(b"root")

        (tmp_path / "channels" / "CCinc" / "CCinc_Pb208_CH_ratio_x_data.csv").write_text(
            "0.0 0.936 0.041\n0.1 1.021 0.035\n1.1 1.758 0.103\n1.5 0.000 0.000\n",
            encoding="utf-8",
        )
        (tmp_path / "channels" / "CCDIS" / "CCDIS_Pb208_CH_ratio_x_data.csv").write_text(
            "0.00 0.875\n0.10 0.974\n0.40 1.154\n0.75 0.0\n",
            encoding="utf-8",
        )
        (tmp_path / "channels" / "CC0pi" / "Q2_TgtRatio_Fe_data.txt").write_text(
            "0.15 1.559 0.190\n0.375 1.212 0.119\n1.1 0.645 0.180\n1.5 0 0\n",
            encoding="utf-8",
        )

        res = _analyze_published_nuclear_comparisons(tmp_path)
        assert math.isclose(res["ccinc_nuclear_ratios"]["vs_x"]["Pb208"]["first_bin_ratio"], 0.936)
        assert math.isclose(res["ccinc_nuclear_ratios"]["vs_x"]["Pb208"]["last_bin_ratio"], 1.758)
        assert math.isclose(res["ccdis_nuclear_ratios"]["vs_x"]["Pb208"]["first_bin_ratio"], 0.875)
        assert math.isclose(res["ccdis_nuclear_ratios"]["vs_x"]["Pb208"]["last_bin_ratio"], 1.154)
        assert math.isclose(res["cc0pi_q2_nuclear_ratios"]["vs_Q2"]["Fe"]["low_q2_ratio"], 1.559)
        assert math.isclose(res["cc0pi_q2_nuclear_ratios"]["vs_Q2"]["Fe"]["high_q2_ratio"], 0.645)
        assert res["nukecc0pi_2d"]["present"] is True
        assert "5980 <= vtx_z <= 8422" in res["nuclear_target_separation_method"]["multiplicity_analysis_target"]
        json.dumps(res, allow_nan=False)
