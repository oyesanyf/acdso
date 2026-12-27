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

import numpy as np
import pandas as pd
import pytest

import acdso
from acdso.cli.io import load_user_file
from acdso.formal import verify_lean_project
from acdso.physics import (
    ACDSOPhysicsInformedRegressor,
    ACDSOSymbolicRegressor,
    ACDSOUncertaintyRegressor,
    DimensionalConsistencyError,
    DimensionalContract,
    PhysicalQuantity,
    buckingham_pi_groups,
    check_equation_dimensions,
    convert_dataframe_to_si,
    eval_rpn_batch,
    load_fits_table,
    load_netcdf_table,
    load_root_table,
    load_scientific_file,
    parse_unit,
    propagate_uncertainty,
    symplectic_integrate_harmonic,
    symplectic_integrate_kepler,
    weighted_chi2_metrics,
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

        # High-energy physics MeV -> J
        e_mev = PhysicalQuantity.from_str(1.0, "MeV")
        assert math.isclose(e_mev.to("J").value, 1.602176634e-13, rel_tol=1e-12)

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

        # Missing optional ROOT backend raises clear ImportError with install hint (never mocks)
        fake_root = tmp_path / "events.root"
        fake_root.write_bytes(b"root")
        try:
            load_root_table(fake_root)
        except ImportError as exc:
            assert "uproot" in str(exc) and "acdso[physics]" in str(exc)
        except Exception:
            # If uproot happens to be installed, parsing dummy bytes raises a format error (also valid)
            pass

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
        ):
            assert thm in report.theorems_verified, f"Missing Lean physics theorem {thm}"
        assert report.sorry_count == 0
        assert report.custom_axioms == []
