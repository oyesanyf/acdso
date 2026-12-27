"""Parity and fallback tests between Rust (`acdso._rust_core`) and pure-Python
implementations for formal SLT certificates, CKS20 DP sampling, numeric contracts,
KS/PSI/JS drift metrics, and TypedTable schema/matrix projection.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

import acdso._rust_accel as rust_accel
from acdso.contracts import (
    ColumnContract,
    DataContractError,
    DataFrameContract,
    TypedPipelineGate,
    ValidatedTabularFrame,
    validate_dataframe_contract,
)
from acdso.contracts.validator import (
    _python_distribution_drift_metrics,
    _python_ks_two_sample,
    _python_validate_numeric_column,
)
from acdso.formal import (
    certify_slt_generalization,
    compose_dp_gaussian_budget,
    sample_discrete_gaussian,
)


def _has_new_rust_symbols() -> bool:
    rs = rust_accel.get_rust_core()
    return rs is not None and all(
        hasattr(rs, name)
        for name in (
            "compute_slt_certificate",
            "compute_dp_privacy_budget",
            "sample_discrete_gaussian",
            "validate_numeric_column",
            "validate_typed_table_schema",
            "execute_typed_numeric_projection",
            "ks_two_sample",
            "distribution_drift_metrics",
        )
    )


class TestFormalRustPythonParity:
    """Verify exact numerical and schema parity between Rust and Python fallback paths."""

    def test_slt_certificate_parity_and_sha256(self, monkeypatch):
        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_cert = certify_slt_generalization(
            n_samples=350,
            n_features=12,
            empirical_risk=0.045,
            hypothesis_complexity=24.0,
            confidence_delta=0.01,
            value_range=2.0,
            min_singular_value=3.2,
            perturbation_frobenius=0.75,
        )
        assert py_cert.backend == "python-native"
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        if not _has_new_rust_symbols():
            pytest.skip("acdso._rust_core missing new formal/contract symbols; rebuild wheel via maturin")

        rs_cert = certify_slt_generalization(
            n_samples=350,
            n_features=12,
            empirical_risk=0.045,
            hypothesis_complexity=24.0,
            confidence_delta=0.01,
            value_range=2.0,
            min_singular_value=3.2,
            perturbation_frobenius=0.75,
        )
        assert rs_cert.backend == "acdso-core-rs"
        assert math.isclose(rs_cert.generalization_gap_bound, py_cert.generalization_gap_bound, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_cert.risk_upper_bound, py_cert.risk_upper_bound, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_cert.minimax_rate_bound, py_cert.minimax_rate_bound, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_cert.perturbed_stability_margin, py_cert.perturbed_stability_margin, rel_tol=1e-12, abs_tol=1e-12)
        assert rs_cert.matrix_stable == py_cert.matrix_stable
        assert rs_cert.certified == py_cert.certified
        assert rs_cert.certificate_sha256 == py_cert.certificate_sha256

    def test_dp_budget_and_cks20_sampling_parity(self, monkeypatch):
        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_budget = compose_dp_gaussian_budget(sigma=4.0, sensitivity=1.5, delta=1e-6, steps=5)
        py_samp = sample_discrete_gaussian(count=3000, sigma=2.5, sensitivity=1.0, delta=1e-6, seed=101)
        assert py_budget.backend == "python-native"
        assert py_samp.backend == "python-native"
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        if not _has_new_rust_symbols():
            pytest.skip("acdso._rust_core missing new formal/contract symbols; rebuild wheel via maturin")

        rs_budget = compose_dp_gaussian_budget(sigma=4.0, sensitivity=1.5, delta=1e-6, steps=5)
        assert rs_budget.backend == "acdso-core-rs"
        assert math.isclose(rs_budget.rdp_alpha, py_budget.rdp_alpha, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_budget.per_step_rdp_epsilon, py_budget.per_step_rdp_epsilon, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_budget.total_rdp_epsilon, py_budget.total_rdp_epsilon, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_budget.dp_epsilon, py_budget.dp_epsilon, rel_tol=1e-12, abs_tol=1e-12)
        assert rs_budget.certificate_sha256 == py_budget.certificate_sha256

        rs_samp = sample_discrete_gaussian(count=3000, sigma=2.5, sensitivity=1.0, delta=1e-6, seed=101)
        assert rs_samp.backend == "acdso-core-rs"
        assert len(rs_samp.samples) == len(py_samp.samples) == 3000
        assert math.isclose(rs_samp.rdp_alpha, py_samp.rdp_alpha, rel_tol=1e-12)
        assert math.isclose(rs_samp.dp_epsilon, py_samp.dp_epsilon, rel_tol=1e-12)
        # Both independent exact CKS20 samplers have mean ~ 0 and variance ~ 2.5^2 = 6.25
        assert abs(rs_samp.empirical_mean) < 0.25
        assert abs(py_samp.empirical_mean) < 0.25
        assert abs(rs_samp.empirical_variance - 6.25) < 1.25
        assert abs(py_samp.empirical_variance - 6.25) < 1.25

    def test_validate_numeric_column_and_ks_drift_parity(self):
        rng = np.random.RandomState(42)
        vals = rng.normal(loc=10.0, scale=2.5, size=250).astype(np.float64)
        vals[3] = np.nan
        vals[9] = np.inf
        vals[15] = 25.0  # out of range [0.0, 20.0]

        py_stats = _python_validate_numeric_column(vals, min_value=0.0, max_value=20.0)
        assert py_stats["nan_count"] == 1
        assert py_stats["inf_count"] == 1
        assert py_stats["out_of_range_count"] >= 1

        ref = rng.normal(0.0, 1.0, size=200)
        same = rng.normal(0.0, 1.0, size=200)
        shifted = rng.normal(3.0, 1.0, size=200)

        py_ks_same_d, py_ks_same_p = _python_ks_two_sample(ref, same)
        py_ks_shift_d, py_ks_shift_p = _python_ks_two_sample(ref, shifted)
        py_drift_same = _python_distribution_drift_metrics(ref, same, n_bins=10)
        py_drift_shift = _python_distribution_drift_metrics(ref, shifted, n_bins=10)

        assert py_ks_same_p > 0.05
        assert py_ks_shift_d > 0.7 and py_ks_shift_p < 1e-6
        assert py_drift_same["psi"] < 0.2
        assert py_drift_shift["psi"] > 1.0

        if not _has_new_rust_symbols():
            pytest.skip("acdso._rust_core missing new formal/contract symbols; rebuild wheel via maturin")

        rs = rust_accel.get_rust_core()
        assert rs is not None
        rs_stats = dict(rs.validate_numeric_column(vals, min_value=0.0, max_value=20.0))
        for int_key in ("total_count", "finite_count", "nan_count", "inf_count", "out_of_range_count"):
            assert rs_stats[int_key] == py_stats[int_key]
        for flt_key in ("mean", "std", "min", "max", "q25", "median", "q75"):
            assert math.isclose(rs_stats[flt_key], py_stats[flt_key], rel_tol=1e-10, abs_tol=1e-10)

        # Extreme finite values [1e308, -1e308] must return std=None, strict finite JSON, and matching quartiles
        extreme_arr = np.array([1e308, -1e308], dtype=np.float64)
        py_extreme = _python_validate_numeric_column(extreme_arr)
        rs_extreme = dict(rs.validate_numeric_column(extreme_arr))
        json.dumps(py_extreme, allow_nan=False)
        json.dumps(rs_extreme, allow_nan=False)
        assert py_extreme["std"] is None
        assert rs_extreme["std"] is None
        for q_key in ("q25", "median", "q75"):
            assert math.isfinite(py_extreme[q_key]) and math.isfinite(rs_extreme[q_key])
            assert math.isclose(rs_extreme[q_key], py_extreme[q_key], rel_tol=1e-12, abs_tol=1e-12)
        for val_d in (py_extreme, rs_extreme):
            for v in val_d.values():
                if isinstance(v, float):
                    assert math.isfinite(v)

        rs_ks_same_d, rs_ks_same_p = rs.ks_two_sample(ref, same)
        rs_ks_shift_d, rs_ks_shift_p = rs.ks_two_sample(ref, shifted)
        assert math.isclose(rs_ks_same_d, py_ks_same_d, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(rs_ks_shift_d, py_ks_shift_d, rel_tol=1e-12, abs_tol=1e-12)
        assert rs_ks_same_p > 0.05
        assert rs_ks_shift_p < 1e-6

        rs_drift_same = dict(rs.distribution_drift_metrics(ref, same, n_bins=10))
        rs_drift_shift = dict(rs.distribution_drift_metrics(ref, shifted, n_bins=10))
        assert rs_drift_same["n_bins"] == py_drift_same["n_bins"] == 10
        assert rs_drift_shift["n_bins"] == py_drift_shift["n_bins"] == 10
        assert math.isclose(rs_drift_same["psi"], py_drift_same["psi"], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(rs_drift_same["js_divergence"], py_drift_same["js_divergence"], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(rs_drift_shift["psi"], py_drift_shift["psi"], rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(rs_drift_shift["js_divergence"], py_drift_shift["js_divergence"], rel_tol=1e-9, abs_tol=1e-9)

        # Constant-array drift parity: [0.0]*20 vs [10.0]*20 and [0.0]*20 vs [0.0]*20 with n_bins=5
        zeros = np.zeros(20, dtype=np.float64)
        tens = np.full(20, 10.0, dtype=np.float64)
        for cur_arr in (tens, zeros):
            py_const = _python_distribution_drift_metrics(zeros, cur_arr, n_bins=5)
            rs_const = dict(rs.distribution_drift_metrics(zeros, cur_arr, n_bins=5))
            assert rs_const["n_bins"] == py_const["n_bins"]
            assert math.isclose(rs_const["psi"], py_const["psi"], rel_tol=1e-9, abs_tol=1e-9)
            assert math.isclose(rs_const["js_divergence"], py_const["js_divergence"], rel_tol=1e-9, abs_tol=1e-9)

    def test_typed_table_validation_and_numeric_projection_parity(self):
        df = pd.DataFrame(
            {
                "id_int": [1, 2, 3, 4, 5],
                "score": [0.1, 0.4, 0.6, 0.8, 0.95],
                "flag": [True, False, True, True, False],
                "ts": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"]),
                "tag": ["a", "b", "c", "d", "e"],
            }
        )
        contract = DataFrameContract(
            allow_extra_columns=False,
            strict_column_order=True,
            columns=[
                ColumnContract(name="id_int", dtype="int", nullable=False, unique=True, min_value=1),
                ColumnContract(name="score", dtype="float", nullable=False, min_value=0.0, max_value=1.0),
                ColumnContract(name="flag", dtype="bool", nullable=False),
                ColumnContract(name="ts", dtype="datetime", nullable=False),
                ColumnContract(name="tag", dtype="string", nullable=False, unique=True),
            ],
        )

        py_rep = validate_dataframe_contract(df, contract, use_rust=False)
        py_frame = ValidatedTabularFrame.from_dataframe(df, contract, use_rust=False)
        py_mat, py_cols = py_frame.to_numeric_matrix(["id_int", "score", "flag", "ts"], use_rust=False)
        assert py_rep.passed is True
        assert py_mat.shape == (5, 4)

        if not _has_new_rust_symbols():
            pytest.skip("acdso._rust_core missing new formal/contract symbols; rebuild wheel via maturin")

        rs_rep = validate_dataframe_contract(df, contract, use_rust=True)
        rs_frame = ValidatedTabularFrame.from_dataframe(df, contract, use_rust=True)
        rs_mat, rs_cols = rs_frame.to_numeric_matrix(["id_int", "score", "flag", "ts"], use_rust=True)
        assert rs_rep.passed is True
        assert rs_rep.backend == "acdso-core-rs"
        assert rs_frame.backend == "acdso-core-rs"
        assert rs_cols == py_cols
        assert np.allclose(rs_mat, py_mat, rtol=1e-12, atol=1e-12)

        # Violation parity: bool in int column must fail on both Rust and Python paths
        bad_df = df.copy()
        bad_df["id_int"] = bad_df["flag"]
        with pytest.raises(DataContractError):
            ValidatedTabularFrame.from_dataframe(bad_df, contract, use_rust=False)
        with pytest.raises(DataContractError):
            ValidatedTabularFrame.from_dataframe(bad_df, contract, use_rust=True)

        # TypedPipelineGate end-to-end parity
        from sklearn.linear_model import Ridge

        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        num_contract = DataFrameContract(
            columns=[
                ColumnContract(name="id_int", dtype="int", nullable=False),
                ColumnContract(name="score", dtype="float", nullable=False),
            ]
        )
        g_py = TypedPipelineGate(num_contract, estimator=Ridge(), use_rust=False).fit(df[["id_int", "score"]], y)
        g_rs = TypedPipelineGate(num_contract, estimator=Ridge(), use_rust=True).fit(df[["id_int", "score"]], y)
        assert np.allclose(g_rs.predict(df[["id_int", "score"]]), g_py.predict(df[["id_int", "score"]]), atol=1e-12)
