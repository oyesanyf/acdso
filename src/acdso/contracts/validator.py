"""DataFrame contract validation with optional Rust acceleration and external adapters."""

from __future__ import annotations

import importlib
import math
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
from scipy import stats

from acdso._rust_accel import get_rust_core
from acdso.contracts.schema import ColumnContract, DataFrameContract


def _finite_or_none(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


@dataclass
class ContractViolation:
    """Single schema or statistical violation produced during contract validation."""

    column: str
    rule: str
    message: str
    severity: Literal["error", "warning"] = "error"
    count: int = 1
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return cast(
            Dict[str, Any],
            _sanitize_json(
                {
                    "column": self.column,
                    "rule": self.rule,
                    "message": self.message,
                    "severity": self.severity,
                    "count": int(self.count),
                    "details": dict(self.details),
                }
            ),
        )


@dataclass
class ContractReport:
    """Structured report from validating a DataFrame against a DataFrameContract."""

    passed: bool
    n_rows: int
    n_cols: int
    violations: List[ContractViolation] = field(default_factory=list)
    warnings: List[ContractViolation] = field(default_factory=list)
    column_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    backend: str = "python-native"
    contract_name: Optional[str] = None
    checked_columns: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Return a concise human-readable summary of contract validation results."""
        if self.passed:
            return (
                f"Contract passed ({self.n_rows} rows, {len(self.checked_columns)} checked cols, "
                f"backend={self.backend})."
            )
        preview = "; ".join(f"{v.column}[{v.rule}]: {v.message}" for v in self.violations[:5])
        extra = "" if len(self.violations) <= 5 else f" (+{len(self.violations) - 5} more)"
        return f"Contract failed with {len(self.violations)} violation(s): {preview}{extra}"

    def to_dict(self) -> Dict[str, Any]:
        return cast(
            Dict[str, Any],
            _sanitize_json(
                {
                    "passed": self.passed,
                    "n_rows": int(self.n_rows),
                    "n_cols": int(self.n_cols),
                    "violations": [v.to_dict() for v in self.violations],
                    "warnings": [w.to_dict() for w in self.warnings],
                    "column_metrics": dict(self.column_metrics),
                    "backend": self.backend,
                    "contract_name": self.contract_name,
                    "checked_columns": list(self.checked_columns),
                }
            ),
        )


class DataContractError(ValueError):
    """Raised when a DataFrame violates a DataFrameContract."""

    def __init__(self, report: ContractReport, message: Optional[str] = None) -> None:
        self.report = report
        super().__init__(message or report.summary())


def matches_column_dtype(series: pd.Series, expected_dtype: str) -> bool:
    """Check whether a pandas Series satisfies the expected contract dtype family.

    Handles pandas 1.3 through 3.1+ (including StringDtype vs object, and
    ensuring bool never matches ``"numeric"`` or ``"int"``).
    """
    if expected_dtype == "any":
        return True

    dtype = series.dtype
    is_bool = bool(pd.api.types.is_bool_dtype(dtype))

    if expected_dtype == "bool":
        return is_bool
    if expected_dtype == "numeric":
        return bool(pd.api.types.is_numeric_dtype(dtype)) and not is_bool
    if expected_dtype == "int":
        return bool(pd.api.types.is_integer_dtype(dtype)) and not is_bool
    if expected_dtype == "float":
        return bool(pd.api.types.is_float_dtype(dtype))
    if expected_dtype == "datetime":
        return bool(pd.api.types.is_datetime64_any_dtype(dtype))
    if expected_dtype == "categorical":
        return isinstance(dtype, pd.CategoricalDtype)
    if expected_dtype == "string":
        if isinstance(dtype, pd.StringDtype):
            return True
        if (
            is_bool
            or bool(pd.api.types.is_numeric_dtype(dtype))
            or bool(pd.api.types.is_datetime64_any_dtype(dtype))
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            return False
        if bool(pd.api.types.is_object_dtype(dtype)) or bool(pd.api.types.is_string_dtype(dtype)):
            clean = series.dropna()
            if len(clean) == 0:
                return True
            return all(isinstance(v, str) for v in clean.tolist())
        return False
    return False


def _overflow_safe_quantile_sorted(
    sorted_vals: np.ndarray[Any, Any], q: float
) -> Optional[float]:
    """Overflow-safe linear quantile on sorted finite values matching Rust `linear_quantile_in_place`."""
    n = int(sorted_vals.size)
    if n == 0:
        return None
    if n == 1:
        return _finite_or_none(sorted_vals[0])
    pos = float(q) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - float(lo)
    lo_val = float(sorted_vals[lo])
    if lo == hi:
        return _finite_or_none(lo_val)
    hi_val = float(sorted_vals[hi])
    diff = hi_val - lo_val
    if math.isfinite(diff):
        return _finite_or_none(lo_val + frac * diff)
    return _finite_or_none((1.0 - frac) * lo_val + frac * hi_val)


def _python_validate_numeric_column(
    values: np.ndarray[Any, Any],
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
) -> Dict[str, Any]:
    """Pure-Python/NumPy fallback matching `acdso._rust_core.validate_numeric_column`."""
    arr = np.asarray(values, dtype=np.float64)
    total_count = int(arr.size)
    nan_count = int(np.isnan(arr).sum())
    inf_count = int(np.isinf(arr).sum())
    finite_mask = np.isfinite(arr)
    finite = arr[finite_mask]
    finite_count = int(finite.size)

    out_of_range_count = 0
    if finite_count > 0:
        if min_value is not None:
            out_of_range_count += int((finite < min_value).sum())
        if max_value is not None:
            out_of_range_count += int((finite > max_value).sum())
        # Avoid double-counting if somehow min > max (disallowed, but safe)
        if min_value is not None and max_value is not None:
            out_of_range_count = int(((finite < min_value) | (finite > max_value)).sum())

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean_v = _finite_or_none(np.mean(finite))
            std_v = _finite_or_none(np.std(finite, ddof=1) if finite_count > 1 else 0.0)
        sorted_fin = np.sort(finite)
        min_v = _finite_or_none(sorted_fin[0])
        max_v = _finite_or_none(sorted_fin[-1])
        q25_v = _overflow_safe_quantile_sorted(sorted_fin, 0.25)
        med_v = _overflow_safe_quantile_sorted(sorted_fin, 0.50)
        q75_v = _overflow_safe_quantile_sorted(sorted_fin, 0.75)
    else:
        mean_v = std_v = min_v = max_v = q25_v = med_v = q75_v = None

    return {
        "total_count": total_count,
        "finite_count": finite_count,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "out_of_range_count": out_of_range_count,
        "mean": mean_v,
        "std": std_v,
        "min": min_v,
        "max": max_v,
        "q25": q25_v,
        "median": med_v,
        "q75": q75_v,
    }


def _python_ks_two_sample(
    sample_a: np.ndarray[Any, Any], sample_b: np.ndarray[Any, Any]
) -> Tuple[float, float]:
    """Pure-SciPy fallback matching `acdso._rust_core.ks_two_sample`."""
    a = np.asarray(sample_a, dtype=np.float64)
    b = np.asarray(sample_b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        raise ValueError("ks_two_sample requires at least one finite value in both samples.")
    res: Any = stats.ks_2samp(a, b)
    stat_f = float(res.statistic)
    pval_f = float(res.pvalue)
    return (
        max(0.0, min(1.0, stat_f if math.isfinite(stat_f) else 0.0)),
        max(0.0, min(1.0, pval_f if math.isfinite(pval_f) else 1.0)),
    )


def _python_distribution_drift_metrics(
    reference: np.ndarray[Any, Any],
    current: np.ndarray[Any, Any],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Pure-NumPy quantile-binned PSI and JS-divergence matching `acdso._rust_core.distribution_drift_metrics`."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if ref.size == 0 or cur.size == 0:
        raise ValueError("distribution_drift_metrics requires finite reference and current samples.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")

    ref_sorted = np.sort(ref)
    n_ref = int(ref_sorted.size)
    cuts: List[float] = []
    for b in range(1, int(n_bins)):
        q = float(b) / float(n_bins)
        pos = q * float(n_ref - 1)
        lo_i = int(math.floor(pos))
        hi_i = int(math.ceil(pos))
        frac = pos - float(lo_i)
        lo_val = float(ref_sorted[lo_i])
        hi_val = float(ref_sorted[hi_i])
        span = hi_val - lo_val
        if math.isfinite(span):
            edge = lo_val + frac * span
        else:
            edge = (1.0 - frac) * lo_val + frac * hi_val
        if not cuts or edge > cuts[-1] + 1e-12:
            cuts.append(edge)

    ref_is_constant = bool(float(ref_sorted[n_ref - 1]) <= float(ref_sorted[0]) + 1e-12)
    if ref_is_constant or (int(n_bins) >= 3 and len(cuts) < 2):
        cuts = []
        lo_all = min(float(ref_sorted[0]), float(np.min(cur)))
        hi_all = max(float(ref_sorted[n_ref - 1]), float(np.max(cur)))
        span_all = hi_all - lo_all
        if (
            math.isfinite(lo_all)
            and math.isfinite(hi_all)
            and hi_all > lo_all + 1e-12
            and math.isfinite(span_all)
        ):
            for b in range(1, int(n_bins)):
                cuts.append(lo_all + span_all * (float(b) / float(n_bins)))

    actual_bins = len(cuts) + 1
    if cuts:
        cuts_arr = np.asarray(cuts, dtype=np.float64)
        ref_idx = np.searchsorted(cuts_arr, ref_sorted, side="left")
        cur_idx = np.searchsorted(cuts_arr, cur, side="left")
        ref_counts = np.bincount(ref_idx, minlength=actual_bins).astype(np.float64)
        cur_counts = np.bincount(cur_idx, minlength=actual_bins).astype(np.float64)
    else:
        ref_counts = np.array([float(ref_sorted.size)], dtype=np.float64)
        cur_counts = np.array([float(cur.size)], dtype=np.float64)

    eps = 1e-6
    ref_denom = float(ref_sorted.size) + eps * float(actual_bins)
    cur_denom = float(cur.size) + eps * float(actual_bins)
    p = (ref_counts + eps) / ref_denom
    q_dist = (cur_counts + eps) / cur_denom

    psi = float(np.sum((q_dist - p) * np.log(q_dist / p)))
    m = 0.5 * (p + q_dist)
    js_div = float(0.5 * (np.sum(p * np.log(p / m)) + np.sum(q_dist * np.log(q_dist / m))))
    return {
        "psi": max(0.0, psi if math.isfinite(psi) else 0.0),
        "js_divergence": max(0.0, js_div if math.isfinite(js_div) else 0.0),
        "n_bins": int(actual_bins),
    }


def _series_to_float64(series: pd.Series) -> np.ndarray[Any, Any]:
    """Safely convert numeric or numeric-like Series to contiguous float64 numpy array."""
    if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        num = pd.Series(pd.to_numeric(series, errors="coerce"))
        arr = num.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _needs_numeric_stats(series: pd.Series, spec: ColumnContract) -> bool:
    if spec.dtype in ("numeric", "int", "float"):
        return True
    if (
        spec.min_value is not None
        or spec.max_value is not None
        or spec.mean_range is not None
        or spec.std_range is not None
        or spec.quantile_bounds is not None
        or spec.reference_values is not None
        or not spec.allow_inf
    ):
        if pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype):
            return True
    return False


def validate_dataframe_contract(
    df: pd.DataFrame,
    contract: DataFrameContract,
    *,
    raise_on_error: bool = False,
    use_rust: bool = True,
) -> ContractReport:
    """Validate a pandas DataFrame against a DataFrameContract.

    Uses ``acdso._rust_core`` when compiled and ``use_rust=True``, with exact
    NumPy/SciPy fallbacks when Rust is disabled or unavailable.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if not isinstance(contract, DataFrameContract):
        raise TypeError(f"Expected DataFrameContract, got {type(contract).__name__}.")

    rs = get_rust_core() if use_rust else None
    has_rust_contracts = rs is not None and callable(getattr(rs, "validate_numeric_column", None))
    backend = "acdso-core-rs" if has_rust_contracts else "python-native"

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    violations: List[ContractViolation] = []
    warnings_list: List[ContractViolation] = []
    column_metrics: Dict[str, Dict[str, Any]] = {}
    checked_columns: List[str] = []

    # Table-level checks
    if n_rows < contract.min_rows:
        violations.append(
            ContractViolation(
                column="__dataframe__",
                rule="min_rows",
                message=f"Row count {n_rows} is below min_rows={contract.min_rows}.",
                count=1,
            )
        )
    if contract.max_rows is not None and n_rows > contract.max_rows:
        violations.append(
            ContractViolation(
                column="__dataframe__",
                rule="max_rows",
                message=f"Row count {n_rows} exceeds max_rows={contract.max_rows}.",
                count=1,
            )
        )
    if contract.max_duplicate_ratio is not None and n_rows > 0:
        dup_ratio = float(df.duplicated().mean())
        if dup_ratio > contract.max_duplicate_ratio:
            violations.append(
                ContractViolation(
                    column="__dataframe__",
                    rule="max_duplicate_ratio",
                    message=(
                        f"Duplicate row ratio {dup_ratio:.4f} exceeds "
                        f"max_duplicate_ratio={contract.max_duplicate_ratio:.4f}."
                    ),
                    count=int(df.duplicated().sum()),
                )
            )

    df_cols_str = [str(c) for c in df.columns]
    df_col_set = set(df_cols_str)
    declared_names = contract.column_names()
    declared_set = set(declared_names)

    if not contract.allow_extra_columns:
        extra_cols = [c for c in df_cols_str if c not in declared_set]
        if extra_cols:
            violations.append(
                ContractViolation(
                    column="__dataframe__",
                    rule="allow_extra_columns",
                    message=f"Unexpected extra columns present: {extra_cols}.",
                    count=len(extra_cols),
                    details={"extra_columns": extra_cols},
                )
            )

    if contract.strict_column_order:
        present_declared = [c for c in declared_names if c in df_col_set]
        actual_ordered = [c for c in df_cols_str if c in declared_set]
        if present_declared != actual_ordered:
            violations.append(
                ContractViolation(
                    column="__dataframe__",
                    rule="strict_column_order",
                    message=(
                        f"Column order mismatch: expected {present_declared}, got {actual_ordered}."
                    ),
                    count=1,
                )
            )

    # Column-level checks
    for spec in contract.columns:
        col_name = spec.name
        if col_name not in df.columns:
            if spec.required:
                violations.append(
                    ContractViolation(
                        column=col_name,
                        rule="required",
                        message=f"Required column {col_name!r} is missing.",
                        count=1,
                    )
                )
            continue

        checked_columns.append(col_name)
        series = df[col_name]
        if isinstance(series, pd.DataFrame):
            # Duplicate column names in df: check first occurrence cleanly
            series = series.iloc[:, 0]

        dtype_ok = matches_column_dtype(series, spec.dtype)
        if not dtype_ok:
            violations.append(
                ContractViolation(
                    column=col_name,
                    rule="dtype",
                    message=(
                        f"Column {col_name!r} has dtype {str(series.dtype)!r}, "
                        f"expected {spec.dtype!r}."
                    ),
                    count=1,
                )
            )

        n_missing = int(series.isna().sum())
        missing_ratio = float(n_missing / n_rows) if n_rows > 0 else 0.0
        col_meta: Dict[str, Any] = {
            "dtype": str(series.dtype),
            "expected_dtype": spec.dtype,
            "n_rows": n_rows,
            "n_missing": n_missing,
            "missing_ratio": missing_ratio,
        }

        if not spec.nullable and n_missing > 0:
            violations.append(
                ContractViolation(
                    column=col_name,
                    rule="nullable",
                    message=f"Column {col_name!r} contains {n_missing} null value(s) but nullable=False.",
                    count=n_missing,
                )
            )

        if spec.max_missing_ratio is not None and missing_ratio > spec.max_missing_ratio:
            violations.append(
                ContractViolation(
                    column=col_name,
                    rule="max_missing_ratio",
                    message=(
                        f"Missing ratio {missing_ratio:.4f} exceeds "
                        f"max_missing_ratio={spec.max_missing_ratio:.4f}."
                    ),
                    count=n_missing,
                )
            )

        # Numeric & statistical checks (skip when dtype failed and column is non-numeric)
        if _needs_numeric_stats(series, spec) and (
            pd.api.types.is_numeric_dtype(series.dtype) and not pd.api.types.is_bool_dtype(series.dtype)
        ):
            arr = _series_to_float64(series)
            rs_val_fn: Any = getattr(rs, "validate_numeric_column", None) if rs is not None else None
            if callable(rs_val_fn):
                raw_stats: Any = rs_val_fn(arr, min_value=spec.min_value, max_value=spec.max_value)
                num_stats: Dict[str, Any] = dict(raw_stats)
            else:
                num_stats = _python_validate_numeric_column(
                    arr, min_value=spec.min_value, max_value=spec.max_value
                )
            col_meta.update(num_stats)

            inf_count = int(num_stats["inf_count"])
            if not spec.allow_inf and inf_count > 0:
                violations.append(
                    ContractViolation(
                        column=col_name,
                        rule="allow_inf",
                        message=f"Column {col_name!r} contains {inf_count} non-finite (+/-inf) value(s).",
                        count=inf_count,
                    )
                )

            out_count = int(num_stats["out_of_range_count"])
            if out_count > 0:
                violations.append(
                    ContractViolation(
                        column=col_name,
                        rule="value_range",
                        message=(
                            f"Column {col_name!r} has {out_count} value(s) outside "
                            f"[{spec.min_value}, {spec.max_value}]."
                        ),
                        count=out_count,
                        details={
                            "min_value": spec.min_value,
                            "max_value": spec.max_value,
                            "observed_min": num_stats.get("min"),
                            "observed_max": num_stats.get("max"),
                        },
                    )
                )

            finite_count = int(num_stats["finite_count"])
            if spec.mean_range is not None:
                obs_mean = num_stats.get("mean")
                lo, hi = spec.mean_range
                if obs_mean is None or not (lo <= float(obs_mean) <= hi):
                    violations.append(
                        ContractViolation(
                            column=col_name,
                            rule="mean_range",
                            message=(
                                f"Column {col_name!r} mean {obs_mean} is outside [{lo}, {hi}]."
                            ),
                            count=1,
                        )
                    )

            if spec.std_range is not None:
                obs_std = num_stats.get("std")
                lo, hi = spec.std_range
                if obs_std is None or not (lo <= float(obs_std) <= hi):
                    violations.append(
                        ContractViolation(
                            column=col_name,
                            rule="std_range",
                            message=f"Column {col_name!r} std {obs_std} is outside [{lo}, {hi}].",
                            count=1,
                        )
                    )

            if spec.quantile_bounds is not None:
                finite_vals = np.sort(arr[np.isfinite(arr)])
                for q_val, (lo, hi) in spec.quantile_bounds.items():
                    if finite_vals.size == 0:
                        violations.append(
                            ContractViolation(
                                column=col_name,
                                rule="quantile_bounds",
                                message=(
                                    f"Column {col_name!r} has no finite values for quantile {q_val}."
                                ),
                                count=1,
                            )
                        )
                        continue
                    if abs(q_val - 0.25) < 1e-12 and num_stats.get("q25") is not None:
                        qv = float(num_stats["q25"])
                    elif abs(q_val - 0.5) < 1e-12 and num_stats.get("median") is not None:
                        qv = float(num_stats["median"])
                    elif abs(q_val - 0.75) < 1e-12 and num_stats.get("q75") is not None:
                        qv = float(num_stats["q75"])
                    else:
                        qv_opt = _overflow_safe_quantile_sorted(finite_vals, q_val)
                        if qv_opt is None:
                            violations.append(
                                ContractViolation(
                                    column=col_name,
                                    rule="quantile_bounds",
                                    message=(
                                        f"Column {col_name!r} quantile({q_val}) is non-finite."
                                    ),
                                    count=1,
                                )
                            )
                            continue
                        qv = float(qv_opt)
                    if not (lo <= qv <= hi):
                        violations.append(
                            ContractViolation(
                                column=col_name,
                                rule="quantile_bounds",
                                message=(
                                    f"Column {col_name!r} quantile({q_val})={qv:.6g} is outside [{lo}, {hi}]."
                                ),
                                count=1,
                            )
                        )

            if spec.reference_values is not None and len(spec.reference_values) > 0:
                finite_vals = np.ascontiguousarray(arr[np.isfinite(arr)], dtype=np.float64)
                ref_arr = np.ascontiguousarray(
                    np.asarray(spec.reference_values, dtype=np.float64), dtype=np.float64
                )
                ref_arr = ref_arr[np.isfinite(ref_arr)]
                if finite_count > 0 and ref_arr.size > 0:
                    if spec.ks_alpha is not None:
                        ks_fn: Any = getattr(rs, "ks_two_sample", None) if rs is not None else None
                        if callable(ks_fn):
                            ks_res: Any = ks_fn(ref_arr, finite_vals)
                            ks_stat, ks_p = ks_res
                        else:
                            ks_stat, ks_p = _python_ks_two_sample(ref_arr, finite_vals)
                        col_meta["ks_stat"] = float(ks_stat)
                        col_meta["ks_p_value"] = float(ks_p)
                        if float(ks_p) < spec.ks_alpha:
                            violations.append(
                                ContractViolation(
                                    column=col_name,
                                    rule="ks_drift",
                                    message=(
                                        f"Column {col_name!r} failed 2-sample KS drift check "
                                        f"(p={float(ks_p):.4g} < alpha={spec.ks_alpha:.4g}, D={float(ks_stat):.4g})."
                                    ),
                                    count=1,
                                    details={"ks_stat": float(ks_stat), "ks_p_value": float(ks_p)},
                                )
                            )

                    if spec.max_psi is not None or spec.max_js_divergence is not None:
                        drift_fn: Any = (
                            getattr(rs, "distribution_drift_metrics", None)
                            if rs is not None
                            else None
                        )
                        if callable(drift_fn):
                            raw_drift: Any = drift_fn(ref_arr, finite_vals, n_bins=spec.n_bins)
                            drift: Dict[str, Any] = dict(raw_drift)
                        else:
                            drift = _python_distribution_drift_metrics(
                                ref_arr, finite_vals, n_bins=spec.n_bins
                            )
                        psi_val = float(drift["psi"])
                        js_val = float(drift["js_divergence"])
                        col_meta["psi"] = psi_val
                        col_meta["js_divergence"] = js_val

                        if spec.max_psi is not None and psi_val > spec.max_psi:
                            violations.append(
                                ContractViolation(
                                    column=col_name,
                                    rule="max_psi",
                                    message=(
                                        f"Column {col_name!r} PSI={psi_val:.4f} exceeds "
                                        f"max_psi={spec.max_psi:.4f}."
                                    ),
                                    count=1,
                                    details={"psi": psi_val},
                                )
                            )
                        if (
                            spec.max_js_divergence is not None
                            and js_val > spec.max_js_divergence
                        ):
                            violations.append(
                                ContractViolation(
                                    column=col_name,
                                    rule="max_js_divergence",
                                    message=(
                                        f"Column {col_name!r} JS-divergence={js_val:.4f} exceeds "
                                        f"max_js_divergence={spec.max_js_divergence:.4f}."
                                    ),
                                    count=1,
                                    details={"js_divergence": js_val},
                                )
                            )

        # Categorical / string / general value checks
        clean_series = series.dropna()
        if spec.allowed_values is not None and len(clean_series) > 0:
            allowed_set = set(spec.allowed_values)
            invalid_mask = ~clean_series.isin(allowed_set)
            n_invalid = int(invalid_mask.sum())
            if n_invalid > 0:
                bad_samples = pd.Series(clean_series[invalid_mask]).unique().tolist()[:5]
                violations.append(
                    ContractViolation(
                        column=col_name,
                        rule="allowed_values",
                        message=(
                            f"Column {col_name!r} has {n_invalid} value(s) outside allowed set "
                            f"(examples: {bad_samples})."
                        ),
                        count=n_invalid,
                    )
                )

        if spec.regex is not None and len(clean_series) > 0:
            pattern = re.compile(spec.regex)
            bad_regex_count = sum(1 for v in clean_series.tolist() if pattern.search(str(v)) is None)
            if bad_regex_count > 0:
                violations.append(
                    ContractViolation(
                        column=col_name,
                        rule="regex",
                        message=(
                            f"Column {col_name!r} has {bad_regex_count} value(s) not matching "
                            f"regex {spec.regex!r}."
                        ),
                        count=bad_regex_count,
                    )
                )

        if spec.unique and len(clean_series) > 0:
            n_dup = int(len(clean_series) - clean_series.nunique(dropna=True))
            if n_dup > 0:
                violations.append(
                    ContractViolation(
                        column=col_name,
                        rule="unique",
                        message=f"Column {col_name!r} contains {n_dup} duplicate non-null value(s).",
                        count=n_dup,
                    )
                )

        column_metrics[col_name] = col_meta

    report = ContractReport(
        passed=len(violations) == 0,
        n_rows=n_rows,
        n_cols=n_cols,
        violations=violations,
        warnings=warnings_list,
        column_metrics=column_metrics,
        backend=backend,
        contract_name=contract.name,
        checked_columns=checked_columns,
    )
    if raise_on_error and not report.passed:
        raise DataContractError(report)
    return report


def _try_pandera_adapter(
    df: pd.DataFrame, contract: DataFrameContract
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Run optional Pandera schema check if pandera is installed."""
    pa: Optional[Any] = None
    for mod_name in ("pandera.pandas", "pandera"):
        try:
            cand = importlib.import_module(mod_name)
            if hasattr(cand, "DataFrameSchema") and hasattr(cand, "Column"):
                pa = cand
                break
        except ImportError:
            continue
    if pa is None:
        return False, None

    columns_schema: Dict[str, Any] = {}
    for spec in contract.columns:
        checks: List[Any] = []
        if spec.min_value is not None:
            checks.append(pa.Check.ge(spec.min_value))
        if spec.max_value is not None:
            checks.append(pa.Check.le(spec.max_value))
        if spec.allowed_values is not None:
            checks.append(pa.Check.isin(spec.allowed_values))
        if spec.regex is not None:
            checks.append(pa.Check.str_matches(spec.regex))
        columns_schema[spec.name] = pa.Column(
            nullable=spec.nullable,
            required=spec.required,
            unique=spec.unique,
            checks=checks or None,
        )

    schema = pa.DataFrameSchema(columns_schema, strict=not contract.allow_extra_columns)
    try:
        schema.validate(df, lazy=True)
        return True, {"passed": True, "errors": [], "failure_cases": []}
    except Exception as exc:
        fc_attr = getattr(exc, "failure_cases", None)
        failure_cases = (
            fc_attr.to_dict(orient="records")
            if isinstance(fc_attr, pd.DataFrame)
            else []
        )
        return True, {"passed": False, "errors": [str(exc)], "failure_cases": failure_cases}


def _try_great_expectations_adapter(
    df: pd.DataFrame, contract: DataFrameContract
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """Run optional Great Expectations validation if great_expectations is installed."""
    try:
        ge = importlib.import_module("great_expectations")
    except ImportError:
        return False, None

    try:
        from_pandas = getattr(ge, "from_pandas", None)
        if callable(from_pandas):
            ge_df: Any = from_pandas(df)
            results: List[Dict[str, Any]] = []
            all_ok = True
            for spec in contract.columns:
                if spec.required:
                    res = ge_df.expect_column_to_exist(spec.name)
                    ok = bool(res.get("success", False))
                    all_ok = all_ok and ok
                    results.append({"column": spec.name, "expectation": "exist", "success": ok})
                if spec.name in df.columns and not spec.nullable:
                    res = ge_df.expect_column_values_to_not_be_null(spec.name)
                    ok = bool(res.get("success", False))
                    all_ok = all_ok and ok
                    results.append({"column": spec.name, "expectation": "not_null", "success": ok})
                if (
                    spec.name in df.columns
                    and (spec.min_value is not None or spec.max_value is not None)
                ):
                    res = ge_df.expect_column_values_to_be_between(
                        spec.name, min_value=spec.min_value, max_value=spec.max_value
                    )
                    ok = bool(res.get("success", False))
                    all_ok = all_ok and ok
                    results.append({"column": spec.name, "expectation": "between", "success": ok})
            return True, {"passed": all_ok, "results": results}
        return True, {"passed": True, "version": getattr(ge, "__version__", None), "results": []}
    except Exception as exc:
        return True, {"passed": False, "error": str(exc)}


def validate_with_external_adapters(
    df: pd.DataFrame,
    contract: DataFrameContract,
    backend: Literal["auto", "pandera", "great_expectations", "native"] = "auto",
) -> Dict[str, Any]:
    """Validate with ACDSO native contract engine and optional Pandera / GE adapters.

    Always runs real native contract validation and never mocks optional
    third-party backends when they are not installed.
    """
    report = validate_dataframe_contract(df, contract, raise_on_error=False)
    adapter_used = "native"
    external_available = False
    external_details: Optional[Dict[str, Any]] = None

    if backend in ("auto", "pandera"):
        avail, details = _try_pandera_adapter(df, contract)
        if avail:
            adapter_used = "pandera"
            external_available = True
            external_details = details

    if (not external_available and backend == "auto") or backend == "great_expectations":
        avail, details = _try_great_expectations_adapter(df, contract)
        if avail:
            adapter_used = "great_expectations"
            external_available = True
            external_details = details

    combined_passed = report.passed and (
        bool(external_details.get("passed", True)) if external_details is not None else True
    )
    return {
        "adapter": adapter_used,
        "external_available": external_available,
        "passed": combined_passed,
        "report": report.to_dict(),
        "external_details": external_details,
    }
