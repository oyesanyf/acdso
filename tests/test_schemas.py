"""Comprehensive end-to-end tests for Pandera boundary schemas across ACDSO.

Tests all five pipeline boundaries:
1. Raw input & target validation (lazy multi-violation capture, RiskReport hooks)
2. Post-preprocessing feature matrix validation (dense Pandera & sparse zero-copy)
3. Strict candidate evaluation & resource-budget promotion ledger (+ DataFrameModel)
4. Inference-time input drift validation (missing/extra cols, dtype incompatibility,
   imputable test nulls, and pickle round-trip safety)
5. Prediction & predict_proba output contracts (row parity, finite floats, simplex sums)
Plus native zero-mock fallback parity when Pandera is unavailable and sklearn clone().
"""

from __future__ import annotations

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression

import acdso
import acdso.schemas as schemas
from acdso import ACDSOClassifier, ACDSORegressor
from acdso.schemas import (
    HAS_PANDERA,
    CandidateLedgerModel,
    InferredInputSchema,
    PredictionOutputModel,
    SchemaBoundaryError,
    build_candidate_ledger_dataframe,
    build_candidate_ledger_schema,
    build_predict_proba_schema,
    build_prediction_schema,
    build_processed_features_schema,
    build_raw_input_schema,
    build_target_schema,
    validate_candidate_ledger,
    validate_predict_proba,
    validate_predictions,
    validate_processed_features,
    validate_raw_input,
    validate_target,
)


def _make_cls_df(n_rows: int = 80, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    X_arr, y_arr = make_classification(
        n_samples=n_rows,
        n_features=6,
        n_informative=4,
        n_redundant=1,
        random_state=seed,
    )
    X_df = pd.DataFrame(X_arr, columns=[f"feat_{i}" for i in range(X_arr.shape[1])])
    X_df["cat_col"] = np.where(np.arange(n_rows) % 2 == 0, "alpha", "beta")
    y_ser = pd.Series(y_arr, name="churn_label")
    return X_df, y_ser


def _make_reg_df(n_rows: int = 80, seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    X_arr, y_arr = make_regression(
        n_samples=n_rows,
        n_features=5,
        n_informative=4,
        noise=0.5,
        random_state=seed,
    )
    X_df = pd.DataFrame(X_arr, columns=[f"x_{i}" for i in range(X_arr.shape[1])])
    y_ser = pd.Series(y_arr, name="price_usd")
    return X_df, y_ser


class TestSchemaBuildersAndUnitBoundaries:
    """Direct unit tests for all five schema boundary builders and typed DataFrameModels."""

    def test_raw_input_lazy_collects_multiple_violations_and_all_string_df(self):
        # All-string DataFrame with zero numeric columns must NOT crash the inf check
        str_df = pd.DataFrame({"a": [f"v{i}" for i in range(25)], "b": ["ok"] * 25})
        ok_res = validate_raw_input(str_df, min_rows=20, max_null_fraction=0.20, raise_on_error=True)
        assert ok_res.passed is True
        if HAS_PANDERA:
            assert ok_res.backend == "pandera"

        # Multiple simultaneous violations: too few rows, excess nulls, duplicate columns, +inf
        bad_df = pd.DataFrame(
            [
                [1.0, np.nan, np.inf],
                [2.0, np.nan, 3.0],
                [3.0, np.nan, 4.0],
            ],
            columns=["dup", "mostly_null", "dup"],
        )
        res = validate_raw_input(bad_df, min_rows=20, max_null_fraction=0.20, lazy=True, raise_on_error=False)
        assert res.passed is False
        assert res.n_violations >= 3
        assert len(res.failure_cases) >= 3
        json.dumps(res.to_dict(), allow_nan=False)

        with pytest.raises(SchemaBoundaryError) as exc_info:
            validate_raw_input(bad_df, min_rows=20, max_null_fraction=0.20, lazy=True, raise_on_error=True)
        assert len(exc_info.value.failure_cases) >= 3

    def test_target_schema_accepts_arbitrary_names_and_rejects_bad_targets(self):
        y_named = pd.Series([0, 1, 0, 1, 1], name="arbitrary_target_name")
        res_ok = validate_target(y_named, task="classification", raise_on_error=True)
        assert res_ok.passed is True

        y_reg_ok = pd.Series([1.5, 2.5, 3.5, 4.5], name="revenue_k")
        assert validate_target(y_reg_ok, task="regression", raise_on_error=True).passed is True

        # Constant + null target
        y_bad = pd.Series([1.0, 1.0, np.nan], name="bad_y")
        res_bad = validate_target(y_bad, task="regression", lazy=True, raise_on_error=False)
        assert res_bad.passed is False
        assert res_bad.n_violations >= 2

        # Infinite regression target
        y_inf = pd.Series([1.0, 2.0, float("inf")], name="inf_y")
        with pytest.raises(SchemaBoundaryError):
            validate_target(y_inf, task="regression", raise_on_error=True)

    def test_processed_features_dense_and_scipy_sparse_zero_copy(self):
        # Clean dense DataFrame
        X_dense = pd.DataFrame(np.ones((10, 4), dtype=np.float64), columns=["a", "b", "c", "d"])
        res_dense = validate_processed_features(X_dense, raise_on_error=True)
        assert res_dense.passed is True
        assert res_dense.metadata["matrix_format"] == "dense"

        # Dirty dense with NaN + Inf + string column
        X_bad_dense = pd.DataFrame({"num": [1.0, np.nan, np.inf], "txt": ["a", "b", "c"]})
        res_bad_d = validate_processed_features(X_bad_dense, lazy=True, raise_on_error=False)
        assert res_bad_d.passed is False
        assert res_bad_d.n_violations >= 2

        # Clean SciPy sparse CSR matrix (zero-copy .data check)
        X_sp = sparse.csr_matrix(np.eye(12, dtype=np.float64))
        res_sp = validate_processed_features(X_sp, raise_on_error=True)
        assert res_sp.passed is True
        assert res_sp.metadata["matrix_format"] == "scipy_sparse"
        assert res_sp.metadata["nnz"] == 12

        # Corrupted SciPy sparse matrix containing NaN and Inf in .data
        X_sp_bad = sparse.csr_matrix(np.array([[1.0, np.nan], [np.inf, 2.0]]))
        with pytest.raises(SchemaBoundaryError) as exc_info:
            validate_processed_features(X_sp_bad, lazy=True, raise_on_error=True)
        assert exc_info.value.result.n_violations == 2

    def test_candidate_ledger_schema_optional_budgets_pareto_rule_and_dataframe_model(self):
        good_ledger = pd.DataFrame(
            [
                {
                    "model_name": "RandomForest",
                    "cv_score": 0.92,
                    "latency_ms_per_row": 0.4,
                    "peak_mem_mb": 42.0,
                    "train_time_s": 1.2,
                    "is_pareto_optimal": True,
                    "promoted": True,
                },
                {
                    "model_name": "LogisticRegression",
                    "cv_score": 0.88,
                    "latency_ms_per_row": 0.1,
                    "peak_mem_mb": 12.0,
                    "train_time_s": 0.3,
                    "is_pareto_optimal": True,
                    "promoted": False,
                },
            ]
        )
        # Unconstrained None budgets must work cleanly
        assert validate_candidate_ledger(good_ledger, raise_on_error=True).passed is True
        # Tight passing budgets
        assert (
            validate_candidate_ledger(
                good_ledger,
                max_latency_ms_per_row=1.0,
                max_peak_mem_mb=100.0,
                max_train_time_s=5.0,
                raise_on_error=True,
            ).passed
            is True
        )
        # Typed DataFrameModel validation
        validated_model_df = CandidateLedgerModel.validate(good_ledger, lazy=True)
        assert len(validated_model_df) == 2

        # Budget violation must fail closed
        with pytest.raises(SchemaBoundaryError):
            validate_candidate_ledger(good_ledger, max_latency_ms_per_row=0.2, raise_on_error=True)

        # Promoting a non-Pareto candidate must fail closed
        non_pareto_promoted = good_ledger.copy()
        non_pareto_promoted.loc[0, "is_pareto_optimal"] = False
        with pytest.raises(SchemaBoundaryError):
            validate_candidate_ledger(non_pareto_promoted, raise_on_error=True)

        # Promoting two champions simultaneously must fail closed
        two_promoted = good_ledger.copy()
        two_promoted["promoted"] = True
        with pytest.raises(SchemaBoundaryError):
            validate_candidate_ledger(two_promoted, raise_on_error=True)

        # Duplicate model names must fail closed
        dup_names = good_ledger.copy()
        dup_names["model_name"] = "SameModel"
        with pytest.raises(SchemaBoundaryError):
            validate_candidate_ledger(dup_names, raise_on_error=True)

        # Helper builder deduplicates and sets flags accurately
        r1 = SimpleNamespace(name="A", metric=0.9, latency_ms_per_row=0.2, peak_mem_mb=10.0, train_time_s=0.5)
        r2 = SimpleNamespace(name="B", metric=0.8, latency_ms_per_row=0.5, peak_mem_mb=20.0, train_time_s=1.0)
        built = build_candidate_ledger_dataframe([r1, r2], [r1], r1)
        assert validate_candidate_ledger(built, raise_on_error=True).passed is True
        assert int(built["promoted"].sum()) == 1

    def test_prediction_and_predict_proba_contracts_and_model(self):
        preds_reg = np.array([1.2, 3.4, 5.6], dtype=np.float64)
        assert validate_predictions(preds_reg, n_rows=3, task="regression", raise_on_error=True).passed is True
        out_df = PredictionOutputModel.validate(pd.DataFrame({"prediction": preds_reg}), lazy=True)
        assert len(out_df) == 3

        with pytest.raises(SchemaBoundaryError):
            validate_predictions(preds_reg, n_rows=4, task="regression", raise_on_error=True)
        with pytest.raises(SchemaBoundaryError):
            validate_predictions(np.array([1.0, np.nan, 3.0]), n_rows=3, task="regression", raise_on_error=True)
        with pytest.raises(SchemaBoundaryError):
            validate_predictions(np.array([1.0, np.inf, 3.0]), n_rows=3, task="regression", raise_on_error=True)

        proba_ok = np.array([[0.2, 0.8], [0.6, 0.4], [0.0, 1.0]])
        assert validate_predict_proba(proba_ok, n_rows=3, n_classes=2, raise_on_error=True).passed is True

        # Probabilities that do not sum to 1.0 must fail closed
        proba_bad_sum = np.array([[0.2, 0.2], [0.6, 0.4]])
        with pytest.raises(SchemaBoundaryError):
            validate_predict_proba(proba_bad_sum, n_rows=2, n_classes=2, raise_on_error=True)

        # Negative probability must fail closed
        proba_neg = np.array([[-0.1, 1.1], [0.5, 0.5]])
        with pytest.raises(SchemaBoundaryError):
            validate_predict_proba(proba_neg, n_rows=2, n_classes=2, raise_on_error=True)

    @pytest.mark.skipif(not HAS_PANDERA, reason="Pandera not installed")
    def test_pandera_schema_builder_factories_return_real_pandera_objects(self):
        pa = schemas.get_pandera_module()
        assert pa is not None
        assert isinstance(build_raw_input_schema(), pa.DataFrameSchema)
        assert isinstance(build_target_schema("classification"), pa.SeriesSchema)
        assert isinstance(build_processed_features_schema(), pa.DataFrameSchema)
        assert isinstance(build_candidate_ledger_schema(), pa.DataFrameSchema)
        assert isinstance(build_prediction_schema(5, "regression"), pa.DataFrameSchema)
        assert isinstance(build_predict_proba_schema(5, 3), pa.DataFrameSchema)


class TestEndToEndEstimatorSchemaIntegration:
    """Full fit/predict/predict_proba/pickle/clone tests on ACDSOClassifier & ACDSORegressor."""

    def test_classifier_strict_mode_end_to_end_drift_and_pickle_roundtrip(self):
        X, y = _make_cls_df(n_rows=80, seed=42)
        X_train, y_train = X.iloc[:60], y.iloc[:60]
        X_test = X.iloc[60:].copy()

        clf = ACDSOClassifier(
            cv=2,
            max_candidates=3,
            enable_stacking=False,
            random_state=42,
            schema_mode="strict",
            max_null_fraction=0.20,
            min_rows=20,
            certify_slt=True,
        )
        # sklearn clone() must preserve all __init__ schema parameters verbatim
        clf_cloned = clone(clf)
        assert clf_cloned.schema_mode == "strict"
        assert clf_cloned.max_null_fraction == 0.20
        assert clf_cloned.min_rows == 20

        clf.fit(X_train, y_train)
        assert clf.schema_report_ is not None
        assert clf.schema_report_["mode"] == "strict"
        assert clf.schema_report_["passed"] is True
        assert clf.schema_report_["total_violations"] == 0
        boundary_names = {b["boundary"] for b in clf.schema_report_["boundaries"]}
        assert {"raw_input", "raw_target", "candidate_ledger", "processed_features_fit"}.issubset(
            boundary_names
        )

        # RiskReport and audit_trail_ both contain full JSON-serializable schema telemetry
        assert clf.risk_report_ is not None
        assert "raw_input" in clf.risk_report_["schema_validation"]
        assert clf.risk_report_["schema_failure_cases"] == []
        assert clf.audit_trail_ is not None
        assert "schema_boundaries" in clf.audit_trail_
        assert "candidate_ledger" in clf.audit_trail_
        assert "slt_certificate" in clf.audit_trail_
        json.dumps(clf.audit_trail_, allow_nan=False)

        # Candidate ledger strictly obeys promoted => is_pareto_optimal
        assert clf.candidate_ledger_ is not None
        promoted_rows = clf.candidate_ledger_.loc[clf.candidate_ledger_["promoted"]]
        assert len(promoted_rows) == 1
        assert bool(promoted_rows["is_pareto_optimal"].all())

        # Valid predict & predict_proba return numpy arrays and record inference boundaries
        preds = clf.predict(X_test)
        assert isinstance(preds, np.ndarray)
        assert preds.shape == (len(X_test),)
        assert clf.last_inference_schema_report_ is not None
        assert clf.last_inference_schema_report_["passed"] is True
        inf_names = {b["boundary"] for b in clf.last_inference_schema_report_["boundaries"]}
        assert {"inference_input_drift", "processed_features_predict", "prediction_output"} == inf_names

        if hasattr(clf.best_estimator_, "predict_proba"):
            proba = clf.predict_proba(X_test)
            assert isinstance(proba, np.ndarray)
            assert proba.shape[0] == len(X_test)
            assert clf.last_inference_schema_report_["passed"] is True

        # Legitimate test-time imputable nulls & out-of-training-range values must NOT spuriously fail
        X_extrap = X_test.copy()
        X_extrap.iloc[0, 0] = 9999.0  # extrapolated value beyond training max
        X_extrap.iloc[1, 1] = np.nan  # imputable test null
        preds_extrap = clf.predict(X_extrap)
        assert preds_extrap.shape == (len(X_extrap),)

        # Inference drift: missing column, extra column, and incompatible dtype MUST fail closed in strict mode
        X_missing = X_test.drop(columns=["feat_0"])
        with pytest.raises(SchemaBoundaryError) as exc_miss:
            clf.predict(X_missing)
        assert any(fc.get("column") == "feat_0" for fc in exc_miss.value.failure_cases)

        X_extra = X_test.copy()
        X_extra["unexpected_feature"] = 1.0
        with pytest.raises(SchemaBoundaryError):
            clf.predict(X_extra)

        X_bad_dtype = X_test.copy()
        X_bad_dtype["feat_0"] = "not_a_number"
        with pytest.raises(SchemaBoundaryError):
            clf.predict(X_bad_dtype)

        # Full pickle round-trip of fitted estimator + inferred drift schema
        payload = pickle.dumps(clf)
        clf_unpickled = pickle.loads(payload)
        preds_rt = clf_unpickled.predict(X_test)
        assert np.array_equal(preds, preds_rt)
        with pytest.raises(SchemaBoundaryError):
            clf_unpickled.predict(X_missing)

    def test_regressor_audit_mode_captures_lazy_failures_into_risk_report_and_strict_blocks(self):
        X, y = _make_reg_df(n_rows=40, seed=11)
        # Inject excess nulls (50% in x_0) -> violates default max_null_fraction=0.20
        X_dirty = X.copy()
        X_dirty.iloc[:20, 0] = np.nan

        # Default schema_mode="audit": records failure cases into RiskReport without breaking fit()
        reg_audit = ACDSORegressor(
            cv=2,
            max_candidates=2,
            enable_stacking=False,
            random_state=11,
            schema_mode="audit",
            max_null_fraction=0.20,
            min_rows=20,
        )
        reg_audit.fit(X_dirty, y)
        assert reg_audit.schema_report_ is not None
        assert reg_audit.schema_report_["passed"] is False
        assert reg_audit.schema_report_["total_violations"] >= 1
        assert len(reg_audit.risk_report_["schema_failure_cases"]) >= 1
        assert any("raw_input" in w for w in reg_audit.risk_report_["warnings"])
        preds = reg_audit.predict(X.iloc[:10])
        assert preds.shape == (10,)

        # schema_mode="strict": fails closed immediately before training
        reg_strict = ACDSORegressor(
            cv=2,
            max_candidates=2,
            enable_stacking=False,
            random_state=11,
            schema_mode="strict",
            max_null_fraction=0.20,
            min_rows=20,
        )
        with pytest.raises(SchemaBoundaryError) as exc_info:
            reg_strict.fit(X_dirty, y)
        assert exc_info.value.result.boundary == "raw_input"
        assert len(exc_info.value.failure_cases) >= 1

    def test_best_score_selection_mode_preserves_pareto_promotion_invariant_and_off_mode(self):
        X, y = _make_cls_df(n_rows=60, seed=99)
        clf_best = ACDSOClassifier(
            cv=2,
            max_candidates=3,
            enable_stacking=False,
            selection_mode="best_score",
            schema_mode="strict",
            random_state=99,
        )
        clf_best.fit(X, y)
        assert clf_best.schema_report_["passed"] is True
        promoted = clf_best.candidate_ledger_.loc[clf_best.candidate_ledger_["promoted"]]
        assert len(promoted) == 1
        assert bool(promoted["is_pareto_optimal"].all())

        # schema_mode="off" disables checks cleanly
        clf_off = ACDSOClassifier(
            cv=2,
            max_candidates=2,
            enable_stacking=False,
            schema_mode="off",
            random_state=99,
        )
        clf_off.fit(X.iloc[:12], y.iloc[:12])  # < 20 rows, allowed when off
        assert clf_off.schema_report_["mode"] == "off"
        assert clf_off.schema_report_["boundaries"] == []
        out = clf_off.predict(X.iloc[:5])
        assert out.shape == (5,)
        assert clf_off.last_inference_schema_report_["mode"] == "off"


class TestZeroMockNativeFallbackParity:
    """Verify truthful native fallback when Pandera is absent (zero mocks)."""

    def test_native_fallback_reports_acdso_contracts_backend_and_enforces_all_boundaries(self, monkeypatch):
        monkeypatch.setattr(schemas, "get_pandera_module", lambda: None)

        df_ok = pd.DataFrame({"a": np.arange(25, dtype=float), "b": np.arange(25, dtype=float) * 2.0})
        r_raw = validate_raw_input(df_ok, raise_on_error=True)
        assert r_raw.passed is True
        assert r_raw.backend == "acdso.contracts"

        r_tgt = validate_target(pd.Series([0, 1] * 12 + [0]), task="classification", raise_on_error=True)
        assert r_tgt.passed is True
        assert r_tgt.backend == "acdso.contracts"

        r_proc = validate_processed_features(df_ok, raise_on_error=True)
        assert r_proc.passed is True
        assert r_proc.backend == "acdso.contracts"

        inf_schema = InferredInputSchema.from_training_data(df_ok)
        assert inf_schema.backend == "acdso.contracts"
        assert inf_schema.validate(df_ok.iloc[:5], raise_on_error=True).backend == "acdso.contracts"
        with pytest.raises(SchemaBoundaryError):
            inf_schema.validate(df_ok.drop(columns=["a"]), raise_on_error=True)

        ledger = pd.DataFrame(
            [
                {
                    "model_name": "M1",
                    "cv_score": 0.91,
                    "latency_ms_per_row": 0.5,
                    "peak_mem_mb": 20.0,
                    "train_time_s": 1.0,
                    "is_pareto_optimal": True,
                    "promoted": True,
                }
            ]
        )
        r_led = validate_candidate_ledger(ledger, max_latency_ms_per_row=1.0, raise_on_error=True)
        assert r_led.passed is True
        assert r_led.backend == "acdso.contracts"
        with pytest.raises(SchemaBoundaryError):
            validate_candidate_ledger(ledger, max_latency_ms_per_row=0.1, raise_on_error=True)

        r_pred = validate_predictions(np.array([1.0, 2.0]), n_rows=2, task="regression", raise_on_error=True)
        assert r_pred.backend == "acdso.contracts"
        r_proba = validate_predict_proba(np.array([[0.3, 0.7], [0.6, 0.4]]), n_rows=2, n_classes=2, raise_on_error=True)
        assert r_proba.backend == "acdso.contracts"

        # Top-level lazy exports check
        assert acdso.SchemaBoundaryError is SchemaBoundaryError
        assert acdso.validate_raw_input is validate_raw_input
        assert acdso.CandidateLedgerModel is CandidateLedgerModel
