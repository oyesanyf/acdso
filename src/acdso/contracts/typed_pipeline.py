"""Typed tabular pipeline execution gates backed by Rust (`acdso._rust_core`) or NumPy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from acdso._rust_accel import get_rust_core
from acdso.contracts.schema import DataFrameContract, infer_series_contract_dtype
from acdso.contracts.validator import (
    ContractReport,
    ContractViolation,
    DataContractError,
    validate_dataframe_contract,
)

if TYPE_CHECKING:
    from acdso.formal.types import SLTCertificate


def _pack_series_for_rust(
    name: str, series: pd.Series
) -> Tuple[str, str, Any, Optional[List[bool]]]:
    """Pack a pandas Series into `(name, dtype_str, values, valid_mask)` for Rust PyO3."""
    na_mask = series.isna().to_numpy(dtype=bool)
    has_nulls = bool(na_mask.any())
    valid_mask: Optional[List[bool]] = (~na_mask).tolist() if has_nulls else None

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        vals = series.fillna(False).to_numpy(dtype=bool).tolist()
        return (name, "bool", vals, valid_mask)
    if pd.api.types.is_datetime64_any_dtype(dtype):
        if getattr(dtype, "tz", None) is not None:
            s_ns = series.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
        else:
            s_ns = series.astype("datetime64[ns]")
        epoch_i64 = (s_ns.astype("int64") // 1_000_000_000).to_numpy(dtype=np.int64)
        if has_nulls:
            epoch_i64 = np.where(na_mask, 0, epoch_i64)
        return (name, "datetime_epoch", epoch_i64.tolist(), valid_mask)
    if pd.api.types.is_integer_dtype(dtype):
        if has_nulls:
            arr_i = series.fillna(0).to_numpy(dtype=np.int64)
        else:
            arr_i = series.to_numpy(dtype=np.int64)
        return (name, "int64", arr_i.tolist(), valid_mask)
    if pd.api.types.is_float_dtype(dtype):
        arr_f = series.to_numpy(dtype=np.float64, na_value=np.nan)
        return (name, "float64", arr_f.tolist(), valid_mask)

    # Strings, categoricals, or object columns
    raw_list = series.tolist()
    str_vals = [str(v) if not bool(m) else "" for v, m in zip(raw_list, na_mask.tolist())]
    return (name, "utf8", str_vals, valid_mask)


def _pack_dataframe_for_rust(
    df: pd.DataFrame,
) -> List[Tuple[str, str, Any, Optional[List[bool]]]]:
    cols: List[Tuple[str, str, Any, Optional[List[bool]]]] = []
    for idx in range(df.shape[1]):
        col_name = str(df.columns[idx])
        cols.append(_pack_series_for_rust(col_name, df.iloc[:, idx]))
    return cols


def _format_allowed_values_for_rust(c_dtype: str, allowed: Optional[List[Any]]) -> Optional[List[str]]:
    if allowed is None:
        return None
    out: List[str] = []
    for v in allowed:
        s = str(v)
        out.append(s)
        if (
            c_dtype != "string"
            and isinstance(v, float)
            and math.isfinite(v)
            and v.is_integer()
        ):
            int_s = str(int(v))
            if int_s != s:
                out.append(int_s)
    return out


def _contract_to_rust_specs(contract: DataFrameContract) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for c in contract.columns:
        spec_dict: Dict[str, Any] = {
            "name": c.name,
            "dtype": c.dtype,
            "required": c.required,
            "nullable": c.nullable,
            "max_missing_ratio": c.max_missing_ratio,
            "allow_inf": c.allow_inf,
            "min_value": c.min_value,
            "max_value": c.max_value,
            "allowed_values": _format_allowed_values_for_rust(c.dtype, c.allowed_values),
            "unique": c.unique,
            "mean_range": list(c.mean_range) if c.mean_range is not None else None,
            "std_range": list(c.std_range) if c.std_range is not None else None,
            "reference_values": (
                list(c.reference_values) if c.reference_values is not None else None
            ),
            "ks_alpha": c.ks_alpha,
            "max_psi": c.max_psi,
            "max_js_divergence": c.max_js_divergence,
            "n_bins": int(c.n_bins),
        }
        specs.append(spec_dict)
    return specs


@dataclass
class ValidatedTabularFrame:
    """Validated tabular frame wrapper guaranteeing contract compliance before execution."""

    _df: pd.DataFrame
    contract: DataFrameContract
    report: ContractReport
    backend: str

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        contract: DataFrameContract,
        *,
        use_rust: bool = True,
    ) -> "ValidatedTabularFrame":
        """Validate ``df`` against ``contract`` and return a ValidatedTabularFrame."""
        report = validate_dataframe_contract(
            df, contract, raise_on_error=True, use_rust=use_rust
        )

        rs = get_rust_core() if use_rust else None
        backend = report.backend
        if rs is not None and not df.columns.has_duplicates and df.shape[0] > 0:
            rs_table_fn: Any = getattr(rs, "validate_typed_table_schema", None)
            if callable(rs_table_fn):
                packed_cols = _pack_dataframe_for_rust(df)
                rust_specs = _contract_to_rust_specs(contract)
                raw_rs_res: Any = rs_table_fn(
                    packed_cols,
                    rust_specs,
                    allow_extra=contract.allow_extra_columns,
                    strict_order=contract.strict_column_order,
                )
                rs_res: Dict[str, Any] = dict(raw_rs_res)
                if not bool(rs_res.get("passed", True)):
                    rs_violations = [
                        ContractViolation(
                            column=str(v.get("column", "__dataframe__")),
                            rule=str(v.get("rule", "typed_schema")),
                            message=str(v.get("message", "Rust typed schema violation")),
                            count=int(v.get("count", 1)),
                        )
                        for v in rs_res.get("violations", [])
                    ]
                    merged = ContractReport(
                        passed=False,
                        n_rows=report.n_rows,
                        n_cols=report.n_cols,
                        violations=rs_violations,
                        warnings=report.warnings,
                        column_metrics=report.column_metrics,
                        backend="acdso-core-rs",
                        contract_name=contract.name,
                        checked_columns=report.checked_columns,
                    )
                    raise DataContractError(merged)
                backend = "acdso-core-rs"

        return cls(
            _df=df.copy(deep=True),
            contract=contract,
            report=report,
            backend=backend,
        )

    @property
    def shape(self) -> Tuple[int, int]:
        return (int(self._df.shape[0]), int(self._df.shape[1]))

    @property
    def columns(self) -> List[str]:
        return [str(c) for c in self._df.columns]

    def __len__(self) -> int:
        return int(len(self._df))

    def to_dataframe(self, copy: bool = True) -> pd.DataFrame:
        """Return the validated DataFrame."""
        return self._df.copy(deep=True) if copy else self._df

    def select(self, columns: Sequence[str]) -> "ValidatedTabularFrame":
        """Project validated columns into a narrowed ValidatedTabularFrame."""
        req_cols = [str(c) for c in columns]
        missing = [c for c in req_cols if c not in self._df.columns]
        if missing:
            raise KeyError(f"Requested columns not present in ValidatedTabularFrame: {missing}")
        sub_df = cast(pd.DataFrame, self._df[req_cols].copy(deep=True))
        keep_set = set(req_cols)
        sub_contract = DataFrameContract(
            columns=[c for c in self.contract.columns if c.name in keep_set],
            allow_extra_columns=self.contract.allow_extra_columns,
            strict_column_order=self.contract.strict_column_order,
            min_rows=self.contract.min_rows,
            max_rows=self.contract.max_rows,
            max_duplicate_ratio=self.contract.max_duplicate_ratio,
            name=self.contract.name,
        )
        return ValidatedTabularFrame.from_dataframe(sub_df, sub_contract)

    def to_numeric_matrix(
        self,
        feature_columns: Optional[Sequence[str]] = None,
        *,
        use_rust: bool = True,
    ) -> Tuple[np.ndarray[Any, Any], List[str]]:
        """Project selected numeric/bool/datetime columns into a finite float64 2D matrix."""
        if feature_columns is None:
            selected = [
                str(self._df.columns[idx])
                for idx in range(self._df.shape[1])
                if infer_series_contract_dtype(self._df.iloc[:, idx])
                in ("int", "float", "bool", "datetime")
            ]
        else:
            selected = [str(c) for c in feature_columns]

        if not selected:
            raise ValueError("feature_columns must contain at least one column.")

        missing = [c for c in selected if c not in self._df.columns]
        if missing:
            raise ValueError(f"Missing feature column(s) for numeric projection: {missing}")

        n_rows = int(self._df.shape[0])
        if n_rows == 0:
            return np.empty((0, len(selected)), dtype=np.float64), selected

        def _col_series(col_name: str) -> pd.Series:
            s_raw = self._df[col_name]
            if isinstance(s_raw, pd.DataFrame):
                return s_raw.iloc[:, 0]
            return s_raw

        rs = get_rust_core() if use_rust else None
        if rs is not None:
            proj_fn: Any = getattr(rs, "execute_typed_numeric_projection", None)
            if callable(proj_fn):
                packed = [_pack_series_for_rust(c, _col_series(c)) for c in selected]
                proj_res: Any = proj_fn(packed, selected)
                flat_f64, out_rows, out_cols, out_names = proj_res
                mat = np.asarray(flat_f64, dtype=np.float64).reshape(int(out_rows), int(out_cols))
                return mat, [str(n) for n in out_names]

        # Pure-Python / NumPy fallback matching Rust semantics strictly
        cols_arr: List[np.ndarray[Any, Any]] = []
        for col in selected:
            s = _col_series(col)
            inferred = infer_series_contract_dtype(s)
            if inferred in ("string", "categorical", "any") and not (
                pd.api.types.is_numeric_dtype(s.dtype)
                or pd.api.types.is_bool_dtype(s.dtype)
                or pd.api.types.is_datetime64_any_dtype(s.dtype)
            ):
                raise ValueError(f"Cannot project non-numeric utf8 column {col!r} to float64.")
            if bool(s.isna().any()):
                raise ValueError(f"Column {col!r} contains null values during numeric projection.")
            if pd.api.types.is_datetime64_any_dtype(s.dtype):
                if getattr(s.dtype, "tz", None) is not None:
                    s_ns = s.dt.tz_convert("UTC").dt.tz_localize(None).astype("datetime64[ns]")
                else:
                    s_ns = s.astype("datetime64[ns]")
                arr = (s_ns.astype("int64") // 1_000_000_000).to_numpy(dtype=np.float64)
            elif pd.api.types.is_bool_dtype(s.dtype):
                arr = s.to_numpy(dtype=np.float64)
            else:
                arr = s.to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Column {col!r} contains non-finite values during projection.")
            cols_arr.append(arr)

        mat_py = np.column_stack(cols_arr).astype(np.float64, copy=False)
        return np.ascontiguousarray(mat_py, dtype=np.float64), selected


class TypedPipelineGate:
    """Typed schema + optional SLT certification gate wrapping any estimator."""

    def __init__(
        self,
        input_contract: DataFrameContract,
        target_contract: Optional[DataFrameContract] = None,
        estimator: Optional[Any] = None,
        certify_slt: bool = False,
        use_rust: bool = True,
    ) -> None:
        self.input_contract = input_contract
        self.target_contract = target_contract
        self.estimator = estimator
        self.certify_slt = bool(certify_slt)
        self.use_rust = bool(use_rust)

        self.validated_report_: Optional[ContractReport] = None
        self.slt_certificate_: Optional[SLTCertificate] = None
        self.target_columns_: List[str] = (
            target_contract.column_names() if target_contract is not None else []
        )

    def _coerce_dataframe(self, X: Any, contract: DataFrameContract) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        arr = np.asarray(X)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        decl_cols = contract.column_names()
        if arr.ndim == 2 and len(decl_cols) == arr.shape[1]:
            return pd.DataFrame(arr, columns=pd.Index(decl_cols))
        return pd.DataFrame(arr, columns=pd.Index([f"col_{i}" for i in range(arr.shape[1])]))

    def _validate_target(self, y: Any) -> None:
        if y is None or self.target_contract is None:
            return
        if isinstance(y, pd.DataFrame):
            df_y = y
        elif isinstance(y, pd.Series):
            t_name = (
                str(y.name)
                if y.name is not None
                else (
                    self.target_contract.column_names()[0]
                    if self.target_contract.column_names()
                    else "target"
                )
            )
            df_y = y.to_frame(name=t_name)
        else:
            t_cols = self.target_contract.column_names() or ["target"]
            y_arr = np.asarray(y)
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 1)
            df_y = pd.DataFrame(y_arr, columns=pd.Index(t_cols[: y_arr.shape[1]]))
        validate_dataframe_contract(
            df_y, self.target_contract, raise_on_error=True, use_rust=self.use_rust
        )

    def validate_inputs(
        self,
        X: Any,
        y: Optional[Any] = None,
        *,
        for_inference: bool = False,
    ) -> ValidatedTabularFrame:
        """Validate features ``X`` (and optional target ``y``) against active contracts."""
        if for_inference:
            eff_contract = (
                self.input_contract.for_inference(self.target_columns_)
                if self.target_columns_
                else self.input_contract
            )
        elif isinstance(X, pd.DataFrame):
            missing_targets = [c for c in self.target_columns_ if c not in X.columns]
            eff_contract = (
                self.input_contract.for_inference(missing_targets)
                if missing_targets
                else self.input_contract
            )
        else:
            eff_contract = (
                self.input_contract.for_inference(self.target_columns_)
                if self.target_columns_
                else self.input_contract
            )

        df_x = self._coerce_dataframe(X, eff_contract)
        validated = ValidatedTabularFrame.from_dataframe(
            df_x, eff_contract, use_rust=self.use_rust
        )
        if not for_inference:
            self._validate_target(y)
        return validated

    def fit(self, X: Any, y: Optional[Any] = None, **kwargs: Any) -> "TypedPipelineGate":
        """Validate training inputs, fit wrapped estimator, and optionally compute SLT certificate."""
        target_names: List[str] = (
            list(self.target_contract.column_names()) if self.target_contract is not None else []
        )
        if isinstance(y, pd.Series) and y.name is not None and str(y.name) not in target_names:
            target_names.append(str(y.name))
        elif isinstance(y, pd.DataFrame):
            for c in y.columns:
                if str(c) not in target_names:
                    target_names.append(str(c))
        self.target_columns_ = target_names

        validated = self.validate_inputs(X, y=y, for_inference=False)

        self.validated_report_ = validated.report

        if self.estimator is not None:
            fit_fn = getattr(self.estimator, "fit")
            if y is not None:
                fit_fn(validated.to_dataframe(copy=False), y, **kwargs)
            else:
                fit_fn(validated.to_dataframe(copy=False), **kwargs)

        if self.certify_slt:
            from acdso.formal.slt import certify_estimator_risk, certify_slt_generalization

            df_v = validated.to_dataframe(copy=False)
            if self.estimator is not None and y is not None and hasattr(self.estimator, "predict"):
                y_arr = np.asarray(y)
                y_pred = np.asarray(self.estimator.predict(df_v))
                is_cls = hasattr(self.estimator, "classes_") or (
                    np.issubdtype(y_arr.dtype, np.integer) and len(np.unique(y_arr)) <= 50
                )
                task_kind: Literal["classification", "regression"] = (
                    "classification" if is_cls else "regression"
                )
                self.slt_certificate_ = certify_estimator_risk(
                    X=df_v,
                    y_true=y_arr.tolist(),
                    y_pred=y_pred.tolist(),
                    task=task_kind,
                )
            else:
                self.slt_certificate_ = certify_slt_generalization(
                    n_samples=max(1, int(df_v.shape[0])),
                    n_features=max(1, int(df_v.shape[1])),
                    empirical_risk=0.0,
                )
        return self

    def predict(self, X: Any) -> np.ndarray[Any, Any]:
        """Validate inference features (excluding target columns) and run estimator.predict."""
        if self.estimator is None:
            raise RuntimeError("TypedPipelineGate has no estimator configured.")
        validated = self.validate_inputs(X, for_inference=True)
        predict_fn = getattr(self.estimator, "predict")
        return np.asarray(predict_fn(validated.to_dataframe(copy=False)))

    def predict_proba(self, X: Any) -> np.ndarray[Any, Any]:
        """Validate inference features (excluding target columns) and run estimator.predict_proba."""
        if self.estimator is None:
            raise RuntimeError("TypedPipelineGate has no estimator configured.")
        if not hasattr(self.estimator, "predict_proba"):
            raise AttributeError("Wrapped estimator does not support predict_proba().")
        validated = self.validate_inputs(X, for_inference=True)
        proba_fn = getattr(self.estimator, "predict_proba")
        return np.asarray(proba_fn(validated.to_dataframe(copy=False)))
