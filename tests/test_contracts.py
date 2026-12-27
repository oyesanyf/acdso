"""Acceptance and regression tests for ACDSO data-pipeline contracts,
TypedPipelineGate, validate_data(), and ACDSOClassifier/ACDSORegressor wiring.
"""

from __future__ import annotations

import copy
import json
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression

import acdso
from acdso import ACDSOClassifier, ACDSORegressor
from acdso.contracts import (
    ColumnContract,
    ContractReport,
    DataContractError,
    DataFrameContract,
    TypedPipelineGate,
    ValidatedTabularFrame,
    matches_column_dtype,
    validate_dataframe_contract,
    validate_with_external_adapters,
)
from acdso.eda import validate_data


def _sample_clean_df(n: int = 120, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    age = rng.randint(18, 70, size=n)
    income = np.round(rng.normal(loc=50000.0, scale=8000.0, size=n).clip(15000.0, 120000.0), 2)
    active = rng.choice([True, False], size=n)
    tier = rng.choice(["basic", "pro", "enterprise"], size=n)
    record_id = [f"USR-{i:05d}" for i in range(n)]
    return pd.DataFrame(
        {
            "record_id": record_id,
            "age": age,
            "income": income,
            "active": active,
            "tier": tier,
        }
    )


def _sample_contract(ref_income: list[float]) -> DataFrameContract:
    return DataFrameContract(
        name="customer_features_v1",
        min_rows=10,
        allow_extra_columns=False,
        strict_column_order=True,
        columns=[
            ColumnContract(
                name="record_id",
                dtype="string",
                nullable=False,
                unique=True,
                regex=r"^USR-\d{5}$",
            ),
            ColumnContract(
                name="age",
                dtype="int",
                nullable=False,
                min_value=18,
                max_value=100,
            ),
            ColumnContract(
                name="income",
                dtype="float",
                nullable=False,
                allow_inf=False,
                min_value=10000.0,
                max_value=200000.0,
                mean_range=(40000.0, 60000.0),
                std_range=(3000.0, 15000.0),
                quantile_bounds={0.5: (42000.0, 58000.0)},
                reference_values=ref_income,
                ks_alpha=0.001,
                max_psi=0.5,
                max_js_divergence=0.25,
            ),
            ColumnContract(name="active", dtype="bool", nullable=False),
            ColumnContract(
                name="tier",
                dtype="string",
                nullable=False,
                allowed_values=["basic", "pro", "enterprise"],
            ),
        ],
    )


class TestColumnAndDataFrameContracts:
    """Deterministic schema, dtype, range, and distribution drift checks."""

    def test_valid_dataset_passes_and_contract_roundtrips_pickle_json_deepcopy(self):
        ref_df = _sample_clean_df(n=150, seed=42)
        cur_df = _sample_clean_df(n=150, seed=7)
        contract = _sample_contract(ref_df["income"].tolist())

        report = validate_dataframe_contract(cur_df, contract, raise_on_error=True)
        assert isinstance(report, ContractReport)
        assert report.passed is True
        assert report.violations == []
        assert report.n_rows == 150
        assert report.n_cols == 5
        json.dumps(report.to_dict(), allow_nan=False)

        # Serialization & clone safety
        reloaded = DataFrameContract.from_dict(contract.to_dict())
        assert reloaded.column_names() == contract.column_names()
        unpickled = pickle.loads(pickle.dumps(contract))
        deep_copied = copy.deepcopy(contract)
        assert validate_dataframe_contract(cur_df, unpickled).passed is True
        assert validate_dataframe_contract(cur_df, deep_copied).passed is True

    def test_bool_does_not_match_numeric_or_int_dtype(self):
        s_bool = pd.Series([True, False, True])
        s_int = pd.Series([1, 2, 3], dtype="int64")
        s_float = pd.Series([1.5, 2.5], dtype="float64")
        s_cat = pd.Series(pd.Categorical(["a", "b"]))
        s_dt = pd.Series(pd.to_datetime(["2026-01-01", "2026-01-02"]))

        assert matches_column_dtype(s_bool, "bool") is True
        assert matches_column_dtype(s_bool, "numeric") is False
        assert matches_column_dtype(s_bool, "int") is False
        assert matches_column_dtype(s_int, "int") is True
        assert matches_column_dtype(s_int, "numeric") is True
        assert matches_column_dtype(s_float, "float") is True
        assert matches_column_dtype(s_float, "numeric") is True
        assert matches_column_dtype(s_cat, "categorical") is True
        assert matches_column_dtype(s_dt, "datetime") is True

    @pytest.mark.parametrize(
        "mutator,expected_rule",
        [
            (lambda d: d.assign(age=d["age"].astype(str)), "dtype"),
            (lambda d: d.assign(age=d["active"]), "dtype"),
            (lambda d: d.assign(age=d["age"].where(d.index != 0, -5)), "value_range"),
            (lambda d: d.assign(income=d["income"].where(d.index != 3, np.inf)), "allow_inf"),
            (lambda d: d.assign(income=d["income"].where(d.index != 4, np.nan)), "nullable"),
            (lambda d: d.assign(tier=d["tier"].where(d.index != 1, "vip")), "allowed_values"),
            (lambda d: d.assign(record_id=d["record_id"].where(d.index != 2, "BAD-ID")), "regex"),
            (lambda d: d.assign(record_id=d["record_id"].where(d.index != 2, d["record_id"].iloc[0])), "unique"),
            (lambda d: d.drop(columns=["tier"]), "required"),
            (lambda d: d.assign(extra_col=1), "allow_extra_columns"),
            (lambda d: d[["age", "record_id", "income", "active", "tier"]], "strict_column_order"),
            (lambda d: d.assign(income=d["income"] + 30000.0), "ks_drift"),
        ],
    )
    def test_contract_catches_each_violation_deterministically(self, mutator, expected_rule: str):
        ref_df = _sample_clean_df(n=150, seed=42)
        base_df = _sample_clean_df(n=150, seed=7)
        contract = _sample_contract(ref_df["income"].tolist())
        bad_df = mutator(base_df.copy())

        report = validate_dataframe_contract(bad_df, contract, raise_on_error=False)
        assert report.passed is False
        rules_found = {v.rule for v in report.violations}
        assert expected_rule in rules_found, f"Expected {expected_rule!r}, got {rules_found}"

        with pytest.raises(DataContractError) as exc_info:
            validate_dataframe_contract(bad_df, contract, raise_on_error=True)
        assert exc_info.value.report.passed is False

    def test_infer_from_dataframe_and_psi_js_drift_detection(self):
        rng = np.random.RandomState(11)
        train_df = pd.DataFrame(
            {
                "x0": rng.normal(0.0, 1.0, size=300),
                "x1": rng.uniform(0.0, 10.0, size=300),
                "grp": rng.choice(["g1", "g2"], size=300),
            }
        )
        inferred = DataFrameContract.infer_from_dataframe(
            train_df,
            include_range_bounds=True,
            include_distribution_stats=True,
            include_reference_values=True,
        )
        assert validate_dataframe_contract(train_df, inferred).passed is True

        # Severe distribution shift caught by PSI / JS divergence
        drift_contract = DataFrameContract(
            columns=[
                ColumnContract(
                    name="x0",
                    dtype="float",
                    reference_values=train_df["x0"].tolist(),
                    max_psi=0.25,
                    max_js_divergence=0.10,
                )
            ]
        )
        shifted = pd.DataFrame({"x0": rng.normal(5.0, 1.0, size=300)})
        drift_rep = validate_dataframe_contract(shifted, drift_contract)
        assert drift_rep.passed is False
        drift_rules = {v.rule for v in drift_rep.violations}
        assert "max_psi" in drift_rules and "max_js_divergence" in drift_rules


class TestTypedPipelineGateEDAAndEstimators:
    """Integration with ValidatedTabularFrame, TypedPipelineGate, validate_data, and Core estimators."""

    def test_validated_tabular_frame_and_typed_pipeline_gate(self):
        X, y = make_classification(
            n_samples=120, n_features=4, n_informative=3, n_redundant=0, random_state=42
        )
        cols = [f"f{i}" for i in range(4)]
        df = pd.DataFrame(X, columns=cols)
        y_s = pd.Series(y, name="label")

        feat_contract = DataFrameContract.infer_from_dataframe(df, include_range_bounds=False)
        # Include target column in input_contract to verify inference excludes target column cleanly
        full_contract = DataFrameContract(
            columns=[*feat_contract.columns, ColumnContract(name="label", dtype="int", allowed_values=[0, 1])]
        )
        target_contract = DataFrameContract(
            columns=[ColumnContract(name="label", dtype="int", allowed_values=[0, 1])]
        )

        vframe = ValidatedTabularFrame.from_dataframe(df, feat_contract)
        assert vframe.shape == (120, 4)
        sub = vframe.select(["f0", "f2"])
        assert sub.columns == ["f0", "f2"]
        mat, mat_cols = sub.to_numeric_matrix()
        assert mat.shape == (120, 2)
        assert mat_cols == ["f0", "f2"]

        gate = TypedPipelineGate(
            input_contract=full_contract,
            target_contract=target_contract,
            estimator=LogisticRegression(max_iter=500, random_state=42),
            certify_slt=True,
        )
        gate.fit(df, y_s)
        assert gate.validated_report_ is not None and gate.validated_report_.passed is True
        assert gate.slt_certificate_ is not None and gate.slt_certificate_.certified is True

        preds = gate.predict(df.iloc[:20])
        assert preds.shape == (20,)
        proba = gate.predict_proba(df.iloc[:20])
        assert proba.shape == (20, 2)

        bad_df = df.iloc[:10].copy()
        bad_df.iloc[0, 0] = np.nan
        with pytest.raises(DataContractError):
            gate.predict(bad_df)

        # Regression: fit(X_features_df, bad_y) must enforce target_contract even when target col is omitted from X
        bad_y = pd.Series([99] * len(df), name="label")
        with pytest.raises(DataContractError):
            gate.fit(df, bad_y)

        # Regression: fit(X_ndarray, y) succeeds when input_contract includes target column
        gate_arr = TypedPipelineGate(
            input_contract=full_contract,
            target_contract=target_contract,
            estimator=LogisticRegression(max_iter=500, random_state=42),
            certify_slt=False,
        )
        gate_arr.fit(df.to_numpy(), y)
        assert gate_arr.predict(df.iloc[:10].to_numpy()).shape == (10,)

        # Regression: ValidatedTabularFrame(..., use_rust=True) passes valid float64 DataFrame with float allowed_values
        float_df = pd.DataFrame({"val": np.array([1.0, 2.0, 1.0, 2.0], dtype=np.float64)})
        float_contract = DataFrameContract(
            columns=[ColumnContract(name="val", dtype="float", nullable=False, allowed_values=[1.0, 2.0])]
        )
        v_float = ValidatedTabularFrame.from_dataframe(float_df, float_contract, use_rust=True)
        assert v_float.shape == (4, 1)

        # Regression: Int64 DataFrame with float allowed_values=[1.0, 2.0] passes both validate_dataframe_contract and ValidatedTabularFrame
        int_df = pd.DataFrame({"v": pd.Series([1, 2, 1], dtype="Int64")})
        int_contract = DataFrameContract(
            columns=[ColumnContract(name="v", dtype="int", nullable=False, allowed_values=[1.0, 2.0])]
        )
        rep_int = validate_dataframe_contract(int_df, int_contract, raise_on_error=True, use_rust=True)
        assert rep_int.passed is True
        v_int = ValidatedTabularFrame.from_dataframe(int_df, int_contract, use_rust=True)
        assert v_int.shape == (3, 1)

    def test_validate_data_eda_backward_compat_and_contract_merge(self):
        df = _sample_clean_df(n=40, seed=5)
        legacy = validate_data(df, rules={"required_columns": ["age", "income"], "max_missing_pct": 0.1})
        assert legacy["passed"] is True
        assert "contract_report" not in legacy

        bad_df = df.copy()
        bad_df.loc[0, "age"] = -99
        contract = DataFrameContract(
            columns=[ColumnContract(name="age", dtype="int", min_value=0, max_value=120)]
        )
        res = validate_data(bad_df, contract=contract)
        assert res["passed"] is False
        assert "contract_report" in res
        assert res["contract_report"]["passed"] is False
        assert any(f["rule"] == "contract:value_range" for f in res["failures"])

    def test_classifier_and_regressor_contract_and_slt_wiring(self):
        X, y = make_classification(
            n_samples=100, n_features=4, n_informative=3, n_redundant=0, random_state=42
        )
        X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(4)])
        y_s = pd.Series(y, name="target_cls")

        feat_contract = DataFrameContract.infer_from_dataframe(X_df, include_range_bounds=False)
        clf_contract = DataFrameContract(
            columns=[*feat_contract.columns, ColumnContract(name="target_cls", dtype="int", allowed_values=[0, 1])]
        )

        clf = ACDSOClassifier(
            cv=3,
            max_candidates=2,
            enable_stacking=False,
            random_state=42,
            data_contract=clf_contract,
            certify_slt=True,
        )
        cloned = clone(clf)
        assert cloned.get_params()["certify_slt"] is True

        clf.fit(X_df, y_s)
        assert clf.contract_report_ is not None and clf.contract_report_["passed"] is True
        assert clf.slt_certificate_ is not None and clf.slt_certificate_["certified"] is True
        assert "contract_report" in clf.audit_trail_
        assert "slt_certificate" in clf.audit_trail_
        json.dumps(clf.audit_trail_, allow_nan=False)

        # Predict on features without target column succeeds
        preds = clf.predict(X_df.iloc[:15])
        assert preds.shape == (15,)
        proba = clf.predict_proba(X_df.iloc[:15])
        assert proba.shape == (15, 2)

        # Inference data violating contract raises DataContractError before model runs
        bad_X = X_df.iloc[:10].copy()
        bad_X.iloc[2, 1] = np.nan
        with pytest.raises(DataContractError):
            clf.predict(bad_X)

        # Regression end-to-end
        Xr, yr = make_regression(n_samples=100, n_features=4, noise=0.5, random_state=42)
        Xr_df = pd.DataFrame(Xr, columns=[f"r{i}" for i in range(4)])
        reg_contract = DataFrameContract.infer_from_dataframe(Xr_df, include_range_bounds=False)
        reg = ACDSORegressor(
            cv=3,
            max_candidates=2,
            enable_stacking=False,
            random_state=42,
            data_contract=reg_contract,
            certify_slt=True,
        )
        reg.fit(Xr_df, yr)
        assert reg.contract_report_ is not None and reg.contract_report_["passed"] is True
        assert reg.slt_certificate_ is not None and reg.slt_certificate_["certified"] is True
        reg_preds = reg.predict(Xr_df.iloc[:12])
        assert reg_preds.shape == (12,)

    def test_validate_with_external_adapters_honest_reporting(self):
        df = _sample_clean_df(n=30, seed=9)
        contract = DataFrameContract.infer_from_dataframe(df, include_range_bounds=False)
        out = validate_with_external_adapters(df, contract, backend="auto")
        assert out["passed"] is True
        assert out["report"]["passed"] is True
        assert isinstance(out["external_available"], bool)
        assert out["adapter"] in ("native", "pandera", "great_expectations")

    def test_top_level_lazy_exports_for_contracts(self):
        assert acdso.DataFrameContract is DataFrameContract
        assert acdso.TypedPipelineGate is TypedPipelineGate
        assert acdso.DataContractError is DataContractError
