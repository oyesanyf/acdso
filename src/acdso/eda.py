"""
ACDSO v2.0 - Auto EDA Module
=============================

Production-grade Automatic Exploratory Data Analysis with multi-objective optimization.

This module applies the same algorithmic approach as ACDSO AutoML:
- Multi-objective evaluation (quality, thoroughness, speed)
- Risk-aware analysis (data quality issues, anomalies)
- Pareto optimization for analysis trade-offs
- Comprehensive audit trail for reproducibility

Key Features:
- Statistical profiling (distributions, correlations, outliers)
- Data quality assessment (missing values, duplicates, cardinality)
- Anomaly detection
- Feature relationship analysis
- Visualization recommendations
- LLM-powered insights (optional)
- Integration with popular EDA tools (ydata-profiling, sweetviz, dataprep)

Integrations:
    - ydata-profiling (formerly pandas-profiling): Full dataset profiling
    - sweetviz: Comparison and target analysis
    - dataprep: Fast EDA with visualizations
    - great_expectations: Data validation
    - D-Tale: Interactive exploration

Basic Usage:
    >>> from acdso import ACDSOAutoEDA
    >>> eda = ACDSOAutoEDA(verbose=1)
    >>> report = eda.analyze(df)
    >>> eda.print_summary()
    
With External Tools:
    >>> eda = ACDSOAutoEDA(backend="ydata-profiling")
    >>> report = eda.analyze(df)
    >>> eda.to_html("report.html")

Standalone Functions:
    >>> from acdso.eda import quick_profile, compare_datasets, validate_data
    >>> profile = quick_profile(df)
    >>> comparison = compare_datasets(df1, df2)
"""

from __future__ import annotations

import html as _html
import json
import math
import os
import time
import warnings
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, Literal

import numpy as np
import pandas as pd
from scipy import stats

from acdso.utils import split_columns, compute_missing_ratio


def _finite_float(val: Any, ndigits: Optional[int] = None) -> Optional[float]:
    """Return a finite Python float (optionally rounded), or None if non-finite."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, ndigits) if ndigits is not None else f


def _sanitize_json_obj(obj: Any) -> Any:
    """Recursively sanitize dicts/lists/scalars for strict RFC 8259 JSON (allow_nan=False)."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    return obj


# ============================================================================
# Backend Detection
# ============================================================================

def _check_ydata_profiling() -> bool:
    """Check if ydata-profiling is available."""
    try:
        import ydata_profiling
        return True
    except ImportError:
        try:
            import pandas_profiling
            return True
        except ImportError:
            return False

def _check_sweetviz() -> bool:
    """Check if sweetviz is available."""
    try:
        import sweetviz
        return True
    except ImportError:
        return False

def _check_dataprep() -> bool:
    """Check if dataprep is available."""
    try:
        from dataprep.eda import create_report
        return True
    except ImportError:
        return False

def _check_great_expectations() -> bool:
    """Check if great_expectations is available."""
    try:
        import great_expectations
        return True
    except ImportError:
        return False

def _check_dtale() -> bool:
    """Check if D-Tale is available."""
    try:
        import dtale
        return True
    except ImportError:
        return False


# Available backends
_AVAILABLE_BACKENDS: Dict[str, bool] = {}

def get_available_backends() -> Dict[str, bool]:
    """
    Get dictionary of available EDA backends.
    
    Returns
    -------
    Dict[str, bool]
        Dictionary mapping backend names to availability status.
    
    Example
    -------
    >>> from acdso.eda import get_available_backends
    >>> backends = get_available_backends()
    >>> print(backends)
    {'native': True, 'ydata-profiling': True, 'sweetviz': False, ...}
    """
    global _AVAILABLE_BACKENDS
    if not _AVAILABLE_BACKENDS:
        _AVAILABLE_BACKENDS = {
            "native": True,  # Always available
            "ydata-profiling": _check_ydata_profiling(),
            "sweetviz": _check_sweetviz(),
            "dataprep": _check_dataprep(),
            "great_expectations": _check_great_expectations(),
            "dtale": _check_dtale(),
        }
    return _AVAILABLE_BACKENDS.copy()


class EDABackend(str, Enum):
    """Supported EDA backends."""
    NATIVE = "native"
    YDATA_PROFILING = "ydata-profiling"
    SWEETVIZ = "sweetviz"
    DATAPREP = "dataprep"
    GREAT_EXPECTATIONS = "great_expectations"
    DTALE = "dtale"


# ============================================================================
# Data Classes for EDA Results
# ============================================================================

@dataclass
class ColumnProfile:
    """Profile for a single column."""
    name: str
    dtype: str
    n_unique: int
    n_missing: int
    missing_pct: float
    
    # For numeric columns
    mean: Optional[float] = None
    std: Optional[float] = None
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    median: Optional[float] = None
    q25: Optional[float] = None
    q75: Optional[float] = None
    skewness: Optional[float] = None
    kurtosis: Optional[float] = None
    n_zeros: Optional[int] = None
    n_negative: Optional[int] = None
    n_outliers_iqr: Optional[int] = None
    n_outliers_zscore: Optional[int] = None
    
    # For categorical columns
    top_value: Optional[str] = None
    top_value_count: Optional[int] = None
    top_value_pct: Optional[float] = None
    cardinality_ratio: Optional[float] = None
    
    # Quality flags
    is_constant: bool = False
    is_id_like: bool = False
    is_highly_skewed: bool = False
    has_outliers: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class CorrelationResult:
    """Correlation analysis result."""
    feature_1: str
    feature_2: str
    correlation: float
    p_value: Optional[float] = None
    method: str = "pearson"
    
    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


@dataclass 
class AnomalyResult:
    """Anomaly detection result."""
    row_index: int
    anomaly_score: float
    anomaly_type: str
    affected_columns: List[str]
    description: str
    
    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


@dataclass
class DataQualityReport:
    """Comprehensive data quality report."""
    n_rows: int
    n_cols: int
    n_numeric: int
    n_categorical: int
    n_datetime: int
    
    # Missing data
    total_missing: int
    total_missing_pct: float
    cols_with_missing: int
    cols_all_missing: int
    
    # Duplicates
    n_duplicate_rows: int
    duplicate_pct: float
    
    # Constants
    n_constant_cols: int
    constant_cols: List[str]
    
    # High cardinality
    n_id_like_cols: int
    id_like_cols: List[str]
    
    # Memory
    memory_mb: float
    
    # Quality score (0-100)
    quality_score: float
    
    # Issues and recommendations
    issues: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


@dataclass
class EDACandidate:
    """
    Represents an EDA analysis candidate with multi-objective metrics.
    
    Similar to CandidateResult in AutoML, but for EDA analysis types.
    """
    name: str
    analysis_type: str
    
    # Metrics
    quality_score: float       # How thorough/accurate the analysis is (0-1)
    compute_time_s: float      # How long the analysis took
    coverage: float            # What fraction of data was analyzed (0-1)
    insight_count: int         # Number of insights generated
    
    # Multi-objective vector
    objectives: Tuple[float, ...]
    
    # Results
    results: Dict[str, Any] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['objectives'] = list(self.objectives)
        return d


@dataclass
class EDAReport:
    """
    Complete EDA report with all analysis results.
    
    JSON-serializable for audit trail and reproducibility.
    """
    # Dataset overview
    dataset_name: str
    n_rows: int
    n_cols: int
    analysis_timestamp: str
    
    # Profiling
    column_profiles: List[Dict[str, Any]]
    data_quality: Dict[str, Any]
    
    # Correlations
    high_correlations: List[Dict[str, Any]]
    correlation_matrix: Optional[Dict[str, Dict[str, float]]] = None
    
    # Anomalies
    anomalies: List[Dict[str, Any]] = field(default_factory=list)
    
    # Statistics
    statistical_summary: Dict[str, Any] = field(default_factory=dict)
    
    # Insights (AI Information if LLM used)
    insights: List[str] = field(default_factory=list)
    
    # Recommendations
    recommendations: List[str] = field(default_factory=list)
    
    # Performance
    total_analysis_time_s: float = 0.0
    
    # Pareto optimization results
    pareto_front: List[Dict[str, Any]] = field(default_factory=list)
    selected_analyses: List[str] = field(default_factory=list)

    # Scale guard / subsampling metadata
    subsampled: bool = False
    original_n_rows: Optional[int] = None
    sampling_metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_json_obj(asdict(self))


# ============================================================================
# EDA Analysis Functions
# ============================================================================

def _profile_numeric_column(series: pd.Series, name: str) -> ColumnProfile:
    """Profile a single numeric column (delegates to vectorized batch profiler)."""
    df_one = pd.DataFrame({name: series})
    return _profile_numeric_batch(df_one, [name])[str(name)]


def _profile_numeric_batch(df: pd.DataFrame, cols: List[str]) -> Dict[str, ColumnProfile]:
    """Vectorized batch profiling for numeric columns."""
    profiles: Dict[str, ColumnProfile] = {}
    if not cols:
        return profiles

    n_total = len(df)
    if n_total == 0:
        for col in cols:
            profiles[str(col)] = ColumnProfile(
                name=str(col),
                dtype=str(df[col].dtype),
                n_unique=0,
                n_missing=0,
                missing_pct=0.0,
                is_constant=True,
            )
        return profiles

    sub = df[cols]
    bool_cols = [c for c in cols if sub[c].dtype == "bool" or str(sub[c].dtype) == "boolean"]
    if bool_cols:
        sub = sub.copy()
        for bc in bool_cols:
            sub[bc] = sub[bc].astype("float64")

    raw_arr = sub.astype(float, copy=False).to_numpy(dtype=float, copy=False)
    nan_mask = np.isnan(raw_arr)
    finite_mask = np.isfinite(raw_arr)
    n_missing_arr = np.sum(nan_mask, axis=0)
    n_finite_arr = np.sum(finite_mask, axis=0)
    arr = raw_arr if finite_mask.all() else np.where(finite_mask, raw_arr, np.nan)

    non_empty_idx = np.flatnonzero(n_finite_arr > 0)
    empty_idx = np.flatnonzero(n_finite_arr == 0)

    for idx in empty_idx.tolist():
        col = cols[idx]
        profiles[str(col)] = ColumnProfile(
            name=str(col),
            dtype=str(sub.iloc[:, idx].dtype),
            n_unique=0,
            n_missing=int(n_missing_arr[idx]),
            missing_pct=round(int(n_missing_arr[idx]) / n_total * 100, 2) if n_total > 0 else 0.0,
            is_constant=True,
        )

    if non_empty_idx.size > 0:
        arr_v = arr[:, non_empty_idx]
        nan_v = ~finite_mask[:, non_empty_idx]
        nv_v = n_finite_arr[non_empty_idx]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            means = np.nanmean(arr_v, axis=0)
            stds = np.where(nv_v > 1, np.nanstd(arr_v, axis=0, ddof=1), 0.0)
            mins = np.nanmin(arr_v, axis=0)
            maxs = np.nanmax(arr_v, axis=0)
            q25, medians, q75 = np.nanpercentile(arr_v, [25.0, 50.0, 75.0], axis=0)
            skews = np.asarray(
                np.ma.filled(stats.skew(arr_v, axis=0, nan_policy="omit"), 0.0), dtype=float
            )
            kurts = np.asarray(
                np.ma.filled(stats.kurtosis(arr_v, axis=0, nan_policy="omit"), 0.0), dtype=float
            )

        skews = np.nan_to_num(skews, nan=0.0, posinf=0.0, neginf=0.0)
        kurts = np.nan_to_num(kurts, nan=0.0, posinf=0.0, neginf=0.0)
        stds = np.nan_to_num(stds, nan=0.0, posinf=0.0, neginf=0.0)

        n_zeros = np.sum(arr_v == 0, axis=0)
        n_neg = np.sum(arr_v < 0, axis=0)
        iqr = q75 - q25
        n_outliers_iqr = np.sum(
            (~nan_v) & ((arr_v < (q25 - 1.5 * iqr)) | (arr_v > (q75 + 1.5 * iqr))),
            axis=0,
        )
        safe_stds = np.where(stds > 0, stds, 1.0)
        n_outliers_z = np.where(
            stds > 0,
            np.sum((~nan_v) & (np.abs(arr_v - means) > (3.0 * safe_stds)), axis=0),
            0,
        )

        for pos, idx in enumerate(non_empty_idx.tolist()):
            col = cols[idx]
            n_miss = int(n_missing_arr[idx])
            n_val = int(nv_v[pos])
            min_v = _finite_float(mins[pos], 6)
            max_v = _finite_float(maxs[pos], 6)
            if min_v is not None and max_v is not None and min_v == max_v:
                n_unique = 1
            else:
                n_unique = int(sub.iloc[:, idx].nunique(dropna=True))
            skew_v = _finite_float(skews[pos], 4) or 0.0
            kurt_v = _finite_float(kurts[pos], 4) or 0.0
            n_iqr = int(n_outliers_iqr[pos])
            profiles[str(col)] = ColumnProfile(
                name=str(col),
                dtype=str(sub.iloc[:, idx].dtype),
                n_unique=n_unique,
                n_missing=n_miss,
                missing_pct=round(n_miss / n_total * 100, 2) if n_total > 0 else 0.0,
                mean=_finite_float(means[pos], 6),
                std=_finite_float(stds[pos], 6),
                min_val=min_v,
                max_val=max_v,
                median=_finite_float(medians[pos], 6),
                q25=_finite_float(q25[pos], 6),
                q75=_finite_float(q75[pos], 6),
                skewness=skew_v,
                kurtosis=kurt_v,
                n_zeros=int(n_zeros[pos]),
                n_negative=int(n_neg[pos]),
                n_outliers_iqr=n_iqr,
                n_outliers_zscore=int(n_outliers_z[pos]),
                is_constant=n_unique == 1,
                is_id_like=n_unique == n_val,
                is_highly_skewed=abs(skew_v) > 2.0,
                has_outliers=n_iqr > 0,
            )

    return profiles


def _profile_categorical_column(series: pd.Series, name: str) -> ColumnProfile:
    """Profile a categorical column (single-pass value_counts)."""
    n_total = len(series)
    n_missing = int(series.isna().sum())
    clean = series if n_missing == 0 else series.dropna()

    if len(clean) == 0:
        return ColumnProfile(
            name=name,
            dtype=str(series.dtype),
            n_unique=0,
            n_missing=n_missing,
            missing_pct=100.0,
            is_constant=True,
        )

    value_counts = clean.value_counts()
    value_counts = value_counts[value_counts > 0]
    n_unique = int(len(value_counts))
    top_value = str(value_counts.index[0]) if n_unique > 0 else None
    top_count = int(value_counts.iloc[0]) if n_unique > 0 else 0

    return ColumnProfile(
        name=name,
        dtype=str(series.dtype),
        n_unique=n_unique,
        n_missing=n_missing,
        missing_pct=round(n_missing / n_total * 100, 2) if n_total > 0 else 0.0,
        top_value=top_value,
        top_value_count=top_count,
        top_value_pct=round(top_count / len(clean) * 100, 2) if len(clean) > 0 else 0.0,
        cardinality_ratio=round(n_unique / len(clean), 4) if len(clean) > 0 else 0.0,
        is_constant=n_unique == 1,
        is_id_like=n_unique >= 0.95 * (n_total - n_missing),
    )


def _compute_correlations(
    df: pd.DataFrame,
    numeric_cols: List[str],
    threshold: float = 0.7,
    method: str = "pearson",
) -> Tuple[List[CorrelationResult], Dict[str, Dict[str, float]]]:
    """Compute correlations between numeric columns (vectorized with Student-t p-values)."""
    if len(numeric_cols) < 2:
        return [], {}

    cols = numeric_cols[:50]
    df_num = df[cols].astype(float)
    df_num = df_num.where(np.isfinite(df_num), np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "pearson":
            corr_matrix = df_num.corr(method="pearson")
        elif method == "spearman":
            corr_matrix = df_num.corr(method="spearman")
        else:
            corr_matrix = df_num.corr()

    corr_dict = {
        str(c): {str(k): _finite_float(v) for k, v in col_dict.items()}
        for c, col_dict in corr_matrix.to_dict().items()
    }

    R = corr_matrix.to_numpy(dtype=float)
    iu, ju = np.triu_indices(len(cols), k=1)
    r_vals = R[iu, ju]
    mask = np.isfinite(r_vals) & (np.abs(r_vals) >= threshold)

    high_corrs: List[CorrelationResult] = []
    if np.any(mask):
        hit_i = iu[mask]
        hit_j = ju[mask]
        hit_r = r_vals[mask]

        arr_num = df_num.astype(float, copy=False).to_numpy(dtype=float, copy=False)
        if not np.isnan(arr_num).any():
            n_pairs = np.full(len(hit_r), float(len(df_num)), dtype=float)
        else:
            valid = (~np.isnan(arr_num)).astype(np.int32)
            n_pair_mat = valid.T @ valid
            n_pairs = n_pair_mat[hit_i, hit_j].astype(float)

        p_vals: List[Optional[float]] = [None] * len(hit_r)
        valid_p = (n_pairs > 2.0) & (np.abs(hit_r) < 1.0)
        perfect_p = (n_pairs > 2.0) & (np.abs(hit_r) >= 1.0)

        if np.any(valid_p):
            r_sub = hit_r[valid_p]
            df_sub = n_pairs[valid_p] - 2.0
            t_stat = r_sub * np.sqrt(df_sub / np.maximum(1e-300, 1.0 - r_sub * r_sub))
            computed_p = 2.0 * stats.t.sf(np.abs(t_stat), df=df_sub)
            for out_idx, pv in zip(np.flatnonzero(valid_p).tolist(), computed_p.tolist()):
                p_vals[out_idx] = float(pv)
        for out_idx in np.flatnonzero(perfect_p).tolist():
            p_vals[out_idx] = 0.0

        for idx_hit in range(len(hit_r)):
            c1 = cols[int(hit_i[idx_hit])]
            c2 = cols[int(hit_j[idx_hit])]
            pv = p_vals[idx_hit]
            high_corrs.append(CorrelationResult(
                feature_1=str(c1),
                feature_2=str(c2),
                correlation=round(float(hit_r[idx_hit]), 4),
                p_value=round(float(pv), 6) if pv is not None else None,
                method=method,
            ))

    high_corrs.sort(key=lambda x: abs(x.correlation), reverse=True)
    return high_corrs, corr_dict


def _detect_anomalies(
    df: pd.DataFrame,
    numeric_cols: List[str],
    max_anomalies: int = 100,
) -> List[AnomalyResult]:
    """Detect anomalies using vectorized statistical checks."""
    anomalies: List[AnomalyResult] = []

    if not numeric_cols or len(df) == 0:
        return anomalies

    cols = numeric_cols[:20]
    df_num = df[cols]
    bool_cols = [c for c in cols if df_num[c].dtype == "bool" or str(df_num[c].dtype) == "boolean"]
    if bool_cols:
        df_num = df_num.copy()
        for col in bool_cols:
            df_num[col] = df_num[col].astype("float64")

    arr = df_num.astype(float, copy=False).to_numpy(dtype=float, copy=True)
    arr[~np.isfinite(arr)] = np.nan
    row_index = df.index
    valid_counts = np.sum(~np.isnan(arr), axis=0)

    def _safe_row_index(idx_val: Any, pos: int) -> int:
        if isinstance(idx_val, (bool, np.bool_)):
            return int(pos)
        if isinstance(idx_val, (int, np.integer)):
            return int(idx_val)
        if isinstance(idx_val, (float, np.floating)):
            fval = float(idx_val)
            return int(fval) if math.isfinite(fval) and fval.is_integer() else int(pos)
        try:
            return int(idx_val)
        except (TypeError, ValueError, OverflowError):
            return int(pos)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(arr, axis=0)
        stds = np.where(valid_counts > 1, np.nanstd(arr, axis=0, ddof=1), 0.0)

    stds = np.nan_to_num(stds, nan=0.0)

    # Z-score based anomalies
    for j, col in enumerate(cols):
        if len(anomalies) >= max_anomalies:
            break
        if valid_counts[j] < 10 or stds[j] <= 0:
            continue
        z_col = np.abs((arr[:, j] - means[j]) / stds[j])
        extreme_pos = np.flatnonzero(z_col > 4.0)[:10]
        for pos in extreme_pos.tolist():
            if len(anomalies) >= max_anomalies:
                break
            idx_val = row_index[pos]
            anomalies.append(AnomalyResult(
                row_index=_safe_row_index(idx_val, pos),
                anomaly_score=round(float(z_col[pos]), 2),
                anomaly_type="extreme_value",
                affected_columns=[str(col)],
                description=f"Value {arr[pos, j]:.4g} is {z_col[pos]:.1f} std from mean",
            ))

    # Multi-variate anomalies (rows with multiple outliers)
    if len(cols) >= 3 and len(anomalies) < max_anomalies:
        safe_stds = np.where(stds > 0, stds, np.nan)
        z_mat = np.abs((arr - means) / safe_stds)
        z_mat = np.nan_to_num(z_mat, nan=0.0)
        outlier_mask = z_mat > 3.0
        extreme_counts = np.sum(outlier_mask, axis=1)
        multi_pos = np.flatnonzero(extreme_counts >= 3)[:20]

        for pos in multi_pos.tolist():
            if len(anomalies) >= max_anomalies:
                break
            idx_val = row_index[pos]
            affected = [str(cols[j]) for j in np.flatnonzero(outlier_mask[pos]).tolist()]
            anomalies.append(AnomalyResult(
                row_index=_safe_row_index(idx_val, pos),
                anomaly_score=round(float(extreme_counts[pos]), 2),
                anomaly_type="multivariate_outlier",
                affected_columns=affected,
                description=f"Row has extreme values in {len(affected)} columns",
            ))

    return anomalies


def _assess_data_quality(
    df: pd.DataFrame,
    profiles: List[ColumnProfile],
) -> DataQualityReport:
    """Assess overall data quality (single-pass missingness and exact duplicate shortcut)."""
    n_rows, n_cols = df.shape
    num_cols, cat_cols = split_columns(df)

    dt_cols = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]

    # Single-pass missing counts
    na_counts = df.isna().sum()
    total_missing = int(na_counts.sum())
    cols_with_missing = int((na_counts > 0).sum())
    cols_all_missing = int((na_counts == n_rows).sum())

    # Duplicates with exact O(1) uniqueness shortcut
    if n_rows <= 1 or any(p.n_unique == n_rows and p.n_missing == 0 for p in profiles):
        n_dups = 0
    else:
        try:
            if n_rows <= 100_000:
                n_dups = int(df.duplicated().sum())
            elif n_rows <= 250_000:
                n_dups = int(pd.util.hash_pandas_object(df, index=False).duplicated().sum())
            else:
                sample_dups = int(df.iloc[:100_000].duplicated().sum())
                n_dups = int(round(sample_dups * (n_rows / 100_000)))
        except Exception:
            n_dups = 0

    constant_cols = [p.name for p in profiles if p.is_constant]
    id_like_cols = [p.name for p in profiles if p.is_id_like and not p.is_constant]

    # Memory (avoid deep object traversal on huge DataFrames)
    try:
        if n_rows <= 50_000:
            memory_mb = float(df.memory_usage(deep=True).sum() / (1024 * 1024))
        else:
            sample_bytes = float(df.iloc[:10_000].memory_usage(deep=True).sum())
            memory_mb = float((sample_bytes * (n_rows / 10_000)) / (1024 * 1024))
    except Exception:
        memory_mb = 0.0
    
    # Quality score calculation (0-100)
    # Penalize: missing data, duplicates, constant columns, etc.
    score = 100.0
    
    # Missing data penalty (up to -30 points)
    missing_pct = total_missing / (n_rows * n_cols) if n_rows * n_cols > 0 else 0
    score -= min(30, missing_pct * 100)
    
    # Duplicate penalty (up to -20 points)
    dup_pct = n_dups / n_rows if n_rows > 0 else 0
    score -= min(20, dup_pct * 50)
    
    # Constant columns penalty (up to -15 points)
    const_pct = len(constant_cols) / n_cols if n_cols > 0 else 0
    score -= min(15, const_pct * 30)
    
    # ID-like columns penalty (up to -10 points)
    id_pct = len(id_like_cols) / n_cols if n_cols > 0 else 0
    score -= min(10, id_pct * 20)
    
    score = max(0, min(100, score))
    
    # Issues and recommendations
    issues = []
    recommendations = []
    
    if missing_pct > 0.05:
        issues.append(f"High missing data: {missing_pct:.1%} of values are missing")
        recommendations.append("Consider imputation strategies or removing columns with >50% missing")
    
    if dup_pct > 0.01:
        issues.append(f"Duplicate rows detected: {n_dups} ({dup_pct:.1%})")
        recommendations.append("Review and potentially remove duplicate rows")
    
    if constant_cols:
        issues.append(f"Constant columns found: {constant_cols[:5]}")
        recommendations.append("Remove constant columns as they provide no predictive value")
    
    if id_like_cols:
        issues.append(f"ID-like columns detected: {id_like_cols[:5]}")
        recommendations.append("Exclude ID columns from modeling or use for grouping only")
    
    # Check for highly skewed columns
    skewed_cols = [p.name for p in profiles if p.skewness is not None and abs(p.skewness) > 2]
    if skewed_cols:
        issues.append(f"Highly skewed columns: {skewed_cols[:5]}")
        recommendations.append("Consider log or Box-Cox transformation for skewed features")
    
    # Check for columns with many outliers
    outlier_cols = [p.name for p in profiles 
                    if p.n_outliers_iqr is not None and p.n_outliers_iqr > 0.1 * n_rows]
    if outlier_cols:
        issues.append(f"Columns with many outliers: {outlier_cols[:5]}")
        recommendations.append("Investigate outliers; consider winsorization or robust scaling")
    
    return DataQualityReport(
        n_rows=n_rows,
        n_cols=n_cols,
        n_numeric=len(num_cols),
        n_categorical=len(cat_cols),
        n_datetime=len(dt_cols),
        total_missing=total_missing,
        total_missing_pct=round(missing_pct * 100, 2),
        cols_with_missing=cols_with_missing,
        cols_all_missing=cols_all_missing,
        n_duplicate_rows=n_dups,
        duplicate_pct=round(dup_pct * 100, 2),
        n_constant_cols=len(constant_cols),
        constant_cols=constant_cols,
        n_id_like_cols=len(id_like_cols),
        id_like_cols=id_like_cols,
        memory_mb=round(memory_mb, 2),
        quality_score=round(score, 1),
        issues=issues,
        recommendations=recommendations,
    )


def _compute_statistical_summary(
    df: pd.DataFrame,
    profiles: List[ColumnProfile],
) -> Dict[str, Any]:
    """Compute overall statistical summary."""
    num_profiles = [p for p in profiles if p.mean is not None]
    cat_profiles = [p for p in profiles if p.top_value is not None]
    
    summary = {
        "numeric_features": {
            "count": len(num_profiles),
            "total_missing": sum(p.n_missing for p in num_profiles),
            "avg_missing_pct": np.mean([p.missing_pct for p in num_profiles]) if num_profiles else 0,
            "n_with_zeros": sum(1 for p in num_profiles if p.n_zeros and p.n_zeros > 0),
            "n_with_negatives": sum(1 for p in num_profiles if p.n_negative and p.n_negative > 0),
            "n_with_outliers": sum(1 for p in num_profiles if p.has_outliers),
            "n_highly_skewed": sum(1 for p in num_profiles if p.is_highly_skewed),
        },
        "categorical_features": {
            "count": len(cat_profiles),
            "total_unique_values": sum(p.n_unique for p in cat_profiles),
            "avg_cardinality": np.mean([p.n_unique for p in cat_profiles]) if cat_profiles else 0,
            "n_high_cardinality": sum(1 for p in cat_profiles 
                                      if p.cardinality_ratio and p.cardinality_ratio > 0.5),
        },
        "constants_and_ids": {
            "n_constant": sum(1 for p in profiles if p.is_constant),
            "n_id_like": sum(1 for p in profiles if p.is_id_like),
        },
    }
    
    return summary


# ============================================================================
# Pareto Optimization for EDA
# ============================================================================

def _eda_pareto_front(candidates: List[EDACandidate]) -> List[EDACandidate]:
    """
    Compute Pareto front for EDA candidates.
    
    Objectives (all to maximize):
    - Quality score
    - Coverage
    - Insight count (normalized)
    - Negative compute time (minimize time = maximize -time)
    """
    if not candidates:
        return []
    
    front = []
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other.name == cand.name:
                continue
            # Check if 'other' dominates 'cand'
            # other dominates if better or equal in all objectives, strictly better in at least one
            better_eq = (
                other.quality_score >= cand.quality_score and
                other.coverage >= cand.coverage and
                other.insight_count >= cand.insight_count and
                other.compute_time_s <= cand.compute_time_s
            )
            strictly_better = (
                other.quality_score > cand.quality_score or
                other.coverage > cand.coverage or
                other.insight_count > cand.insight_count or
                other.compute_time_s < cand.compute_time_s
            )
            if better_eq and strictly_better:
                dominated = True
                break
        
        if not dominated:
            front.append(cand)
    
    return front


def _eda_knee_point(candidates: List[EDACandidate]) -> EDACandidate:
    """Select knee-point from EDA Pareto front."""
    if len(candidates) == 1:
        return candidates[0]
    
    # Score based on combined objectives
    scores = []
    for c in candidates:
        # Weighted combination favoring quality and coverage
        score = (
            0.4 * c.quality_score +
            0.3 * c.coverage +
            0.2 * (c.insight_count / max(1, max(x.insight_count for x in candidates))) +
            0.1 * (1.0 - c.compute_time_s / max(0.001, max(x.compute_time_s for x in candidates)))
        )
        scores.append(score)
    
    best_idx = int(np.argmax(scores))
    return candidates[best_idx]


# ============================================================================
# Main Auto EDA Class
# ============================================================================

class ACDSOAutoEDA:
    """
    ACDSO v2.0 Auto EDA - Risk-Optimized Exploratory Data Analysis.
    
    A production-oriented Auto EDA that uses multi-objective optimization
    to balance analysis thoroughness, speed, and insight quality.
    
    Parameters
    ----------
    correlation_threshold : float, default=0.7
        Minimum correlation to flag as "high correlation".
    
    outlier_method : str, default="iqr"
        Method for outlier detection ("iqr", "zscore", or "both").
    
    max_columns : int, default=100
        Maximum columns to profile in detail.
    
    max_correlations : int, default=50
        Maximum correlations to compute (for performance).
    
    max_anomalies : int, default=100
        Maximum anomalies to return.
    
    time_budget_s : float, optional
        Maximum time budget for analysis.
    
    llm_advisor : callable, optional
        Optional LLM advisor for generating insights.
    
    verbose : int, default=0
        Verbosity level (0=silent, 1=progress, 2=detailed).
    
    Attributes
    ----------
    report_ : EDAReport
        Complete EDA report after calling analyze().
    
    column_profiles_ : List[ColumnProfile]
        Column profiles after analysis.
    
    data_quality_ : DataQualityReport
        Data quality assessment.
    
    pareto_front_ : List[EDACandidate]
        Pareto-optimal analysis candidates.
    
    Examples
    --------
    >>> from acdso import ACDSOAutoEDA
    >>> eda = ACDSOAutoEDA(verbose=1)
    >>> report = eda.analyze(df)
    >>> print(report.data_quality)
    >>> print(report.recommendations)
    """
    
    def __init__(
        self,
        correlation_threshold: float = 0.7,
        outlier_method: str = "iqr",
        max_columns: int = 100,
        max_correlations: int = 50,
        max_anomalies: int = 100,
        time_budget_s: Optional[float] = None,
        llm_advisor: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        verbose: int = 0,
        max_in_memory_rows: Optional[int] = 200_000,
        random_state: Optional[int] = 42,
    ) -> None:
        self.correlation_threshold = correlation_threshold
        self.outlier_method = outlier_method
        self.max_columns = max_columns
        self.max_correlations = max_correlations
        self.max_anomalies = max_anomalies
        self.time_budget_s = time_budget_s
        self.llm_advisor = llm_advisor
        self.verbose = verbose
        self.max_in_memory_rows = max_in_memory_rows
        self.random_state = random_state

        # Results (populated after analyze)
        self.report_: Optional[EDAReport] = None
        self.column_profiles_: List[ColumnProfile] = []
        self.data_quality_: Optional[DataQualityReport] = None
        self.pareto_front_: List[EDACandidate] = []
        self.all_candidates_: List[EDACandidate] = []
        self.anomaly_detector_: Optional[Any] = None
        self.audit_trail_: Dict[str, Any] = {}

    def _log(self, msg: str, level: int = 1) -> None:
        """Log message if verbose level is sufficient."""
        if self.verbose >= level:
            print(f"[ACDSO AutoEDA] {msg}")

    def _subsample_for_memory(
        self,
        data: Union[pd.DataFrame, np.ndarray],
    ) -> Tuple[Union[pd.DataFrame, np.ndarray], Dict[str, Any]]:
        """Apply deterministic bounded subsampling when input exceeds ``max_in_memory_rows``."""
        if self.max_in_memory_rows is not None:
            if isinstance(self.max_in_memory_rows, bool) or int(self.max_in_memory_rows) < 1:
                raise ValueError(
                    f"max_in_memory_rows must be a positive integer or None, got {self.max_in_memory_rows!r}."
                )
        orig_rows = int(len(data))
        if self.max_in_memory_rows is None or orig_rows <= int(self.max_in_memory_rows):
            return data, {
                "max_in_memory_rows": int(self.max_in_memory_rows) if self.max_in_memory_rows is not None else None,
                "subsampled": False,
                "original_rows": orig_rows,
                "analyzed_rows": orig_rows,
                "sampling_method": "none",
            }

        limit = int(self.max_in_memory_rows)
        rng = np.random.RandomState(self.random_state)
        idx = np.sort(rng.choice(orig_rows, size=limit, replace=False).astype(np.intp))
        sampled = data.iloc[idx] if hasattr(data, "iloc") else data[idx]
        return sampled, {
            "max_in_memory_rows": limit,
            "subsampled": True,
            "original_rows": orig_rows,
            "analyzed_rows": int(len(sampled)),
            "sampling_method": "uniform_deterministic",
        }
    
    def analyze(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        dataset_name: str = "dataset",
    ) -> EDAReport:
        """
        Perform comprehensive EDA on the dataset.
        
        Parameters
        ----------
        data : pd.DataFrame or np.ndarray
            Input data to analyze.
        dataset_name : str, default="dataset"
            Name for the dataset (for reporting).
        
        Returns
        -------
        EDAReport
            Comprehensive EDA report.
        """
        t_start = time.time()
        timestamp = pd.Timestamp.now().isoformat()

        data_bounded, scale_meta = self._subsample_for_memory(data)

        # Convert to DataFrame if needed (zero-copy read-only reference for DataFrames)
        if isinstance(data_bounded, np.ndarray):
            df_orig = pd.DataFrame(data_bounded, columns=[f"col_{i}" for i in range(data_bounded.shape[1])])
        else:
            df_orig = data_bounded

        has_dup_cols = bool(df_orig.columns.has_duplicates)
        orig_names = [str(c) for c in df_orig.columns]
        if has_dup_cols:
            internal_names = [f"__acdso_col_{i}" for i in range(df_orig.shape[1])]
            col_map = dict(zip(internal_names, orig_names))
            df = df_orig.copy()
            df.columns = internal_names
        else:
            col_map = {str(c): str(c) for c in df_orig.columns}
            df = df_orig

        self._log(f"Starting analysis of '{dataset_name}' ({df.shape[0]} rows, {df.shape[1]} cols)")

        candidates: List[EDACandidate] = []

        # =====================================================================
        # Analysis 1: Column Profiling
        # =====================================================================
        self._log("Running column profiling...", level=1)
        t0 = time.time()

        num_cols, cat_cols = split_columns(df)
        num_set = set(num_cols)

        # Profile columns (up to max_columns)
        cols_to_profile = list(df.columns)[:self.max_columns]
        num_to_profile = [c for c in cols_to_profile if c in num_set]
        cat_to_profile = [c for c in cols_to_profile if c not in num_set]

        profile_map = _profile_numeric_batch(df, num_to_profile)
        if len(cat_to_profile) >= 8 and len(df) >= 5000:
            n_workers = min(4, os.cpu_count() or 1, len(cat_to_profile))
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                cat_profs = list(pool.map(lambda c: _profile_categorical_column(df[c], str(c)), cat_to_profile))
            for col, prof in zip(cat_to_profile, cat_profs):
                profile_map[str(col)] = prof
        else:
            for col in cat_to_profile:
                profile_map[str(col)] = _profile_categorical_column(df[col], str(col))

        profiles: List[ColumnProfile] = [profile_map[str(col)] for col in cols_to_profile]
        if has_dup_cols:
            for p in profiles:
                p.name = col_map.get(p.name, p.name)
        
        profiling_time = time.time() - t0
        profiling_insights = sum([
            sum(1 for p in profiles if p.is_constant),
            sum(1 for p in profiles if p.is_id_like),
            sum(1 for p in profiles if p.has_outliers),
            sum(1 for p in profiles if p.is_highly_skewed),
            sum(1 for p in profiles if p.missing_pct > 10),
        ])
        
        candidates.append(EDACandidate(
            name="column_profiling",
            analysis_type="profiling",
            quality_score=0.95,
            compute_time_s=profiling_time,
            coverage=len(cols_to_profile) / len(df.columns) if len(df.columns) > 0 else 1.0,
            insight_count=profiling_insights,
            objectives=(0.95, len(cols_to_profile) / max(1, len(df.columns)), 
                       profiling_insights, -profiling_time),
            results={"n_profiles": len(profiles)},
        ))
        
        self.column_profiles_ = profiles
        
        # =====================================================================
        # Analysis 2: Data Quality Assessment
        # =====================================================================
        self._log("Assessing data quality...", level=1)
        t0 = time.time()
        
        quality_report = _assess_data_quality(df, profiles)
        quality_time = time.time() - t0
        
        candidates.append(EDACandidate(
            name="data_quality",
            analysis_type="quality",
            quality_score=0.90,
            compute_time_s=quality_time,
            coverage=1.0,
            insight_count=len(quality_report.issues) + len(quality_report.recommendations),
            objectives=(0.90, 1.0, len(quality_report.issues), -quality_time),
            results={"quality_score": quality_report.quality_score},
        ))
        
        self.data_quality_ = quality_report
        
        # =====================================================================
        # Analysis 3: Correlation Analysis
        # =====================================================================
        self._log("Computing correlations...", level=1)
        t0 = time.time()
        
        high_corrs, corr_matrix = _compute_correlations(
            df, num_cols,
            threshold=self.correlation_threshold,
            method="pearson",
        )
        if has_dup_cols:
            for hc in high_corrs:
                hc.feature_1 = col_map.get(hc.feature_1, hc.feature_1)
                hc.feature_2 = col_map.get(hc.feature_2, hc.feature_2)
        corr_time = time.time() - t0
        
        candidates.append(EDACandidate(
            name="correlation_analysis",
            analysis_type="correlation",
            quality_score=0.85 if len(num_cols) >= 2 else 0.0,
            compute_time_s=corr_time,
            coverage=min(1.0, len(num_cols) / self.max_correlations) if num_cols else 0.0,
            insight_count=len(high_corrs),
            objectives=(0.85, min(1.0, len(num_cols) / 50), len(high_corrs), -corr_time),
            results={"n_high_correlations": len(high_corrs)},
        ))
        
        # =====================================================================
        # Analysis 4: Anomaly Detection
        # =====================================================================
        self._log("Detecting anomalies...", level=1)
        t0 = time.time()
        
        anomalies = _detect_anomalies(df, num_cols, max_anomalies=self.max_anomalies)
        if has_dup_cols:
            for anom in anomalies:
                anom.affected_columns = [col_map.get(c, c) for c in anom.affected_columns]
        anomaly_time = time.time() - t0
        
        candidates.append(EDACandidate(
            name="anomaly_detection",
            analysis_type="anomaly",
            quality_score=0.80,
            compute_time_s=anomaly_time,
            coverage=min(1.0, len(num_cols) / 20) if num_cols else 0.0,
            insight_count=len(anomalies),
            objectives=(0.80, min(1.0, len(num_cols) / 20), len(anomalies), -anomaly_time),
            results={"n_anomalies": len(anomalies)},
        ))
        
        # =====================================================================
        # Analysis 5: Statistical Summary
        # =====================================================================
        self._log("Computing statistical summary...", level=1)
        t0 = time.time()
        
        stat_summary = _compute_statistical_summary(df, profiles)
        stat_time = time.time() - t0
        
        candidates.append(EDACandidate(
            name="statistical_summary",
            analysis_type="statistics",
            quality_score=0.90,
            compute_time_s=stat_time,
            coverage=1.0,
            insight_count=sum(len(v) if isinstance(v, dict) else 1 for v in stat_summary.values()),
            objectives=(0.90, 1.0, 10, -stat_time),
            results=stat_summary,
        ))
        
        self.all_candidates_ = candidates
        
        # =====================================================================
        # Pareto Optimization
        # =====================================================================
        self._log("Computing Pareto front...", level=1)
        front = _eda_pareto_front(candidates)
        self.pareto_front_ = front
        
        # Select best analyses (knee-point)
        if front:
            best = _eda_knee_point(front)
            selected_analyses = [c.name for c in front]
            self._log(f"Pareto front size: {len(front)}, Best: {best.name}")
        else:
            selected_analyses = [c.name for c in candidates]
        
        # =====================================================================
        # LLM Insights (if advisor provided)
        # =====================================================================
        insights = []
        if self.llm_advisor is not None:
            self._log("Generating LLM insights...", level=1)
            try:
                llm_input = {
                    "dataset_name": dataset_name,
                    "n_rows": int(df.shape[0]),
                    "n_cols": int(df.shape[1]),
                    "columns": [str(c) for c in df.columns],
                    "quality_score": quality_report.quality_score,
                    "issues": quality_report.issues,
                    "high_correlations": [c.to_dict() for c in high_corrs[:10]],
                    "n_anomalies": len(anomalies),
                }
                llm_out = self.llm_advisor(llm_input) or {}
                
                if "insights" in llm_out:
                    raw_insights = llm_out["insights"]
                    if isinstance(raw_insights, list):
                        insights = [f"[AI Information] {i}" for i in raw_insights]
                    elif isinstance(raw_insights, str):
                        insights = [f"[AI Information] {raw_insights}"]
                
                if "note" in llm_out and llm_out["note"]:
                    insights.append(f"[AI Information] {llm_out['note']}")
                    
            except Exception as e:
                self._log(f"LLM advisor error: {e}", level=2)
        
        # =====================================================================
        # Generate Recommendations
        # =====================================================================
        recommendations = list(quality_report.recommendations)
        
        if high_corrs:
            recommendations.append(
                f"Consider removing or combining highly correlated features "
                f"({len(high_corrs)} pairs with |r| >= {self.correlation_threshold})"
            )
        
        if anomalies:
            recommendations.append(
                f"Investigate {len(anomalies)} detected anomalies before modeling"
            )

        if scale_meta.get("subsampled"):
            recommendations.append(
                f"Dataset deterministically subsampled from {scale_meta['original_rows']} "
                f"to {scale_meta['analyzed_rows']} rows (max_in_memory_rows={scale_meta['max_in_memory_rows']})."
            )

        # =====================================================================
        # Build Final Report
        # =====================================================================
        total_time = time.time() - t_start

        sanitized_scale_meta = _sanitize_json_obj(scale_meta)
        report = EDAReport(
            dataset_name=dataset_name,
            n_rows=int(df.shape[0]),
            n_cols=int(df.shape[1]),
            analysis_timestamp=timestamp,
            column_profiles=[p.to_dict() for p in profiles],
            data_quality=quality_report.to_dict(),
            high_correlations=[c.to_dict() for c in high_corrs],
            correlation_matrix=corr_matrix if len(corr_matrix) <= 30 else None,
            anomalies=[a.to_dict() for a in anomalies],
            statistical_summary=stat_summary,
            insights=insights,
            recommendations=recommendations,
            total_analysis_time_s=round(total_time, 3),
            pareto_front=[c.to_dict() for c in front],
            selected_analyses=selected_analyses,
            subsampled=bool(sanitized_scale_meta.get("subsampled", False)),
            original_n_rows=int(sanitized_scale_meta["original_rows"]),
            sampling_metadata=sanitized_scale_meta,
        )

        self.report_ = report
        prev_audit = dict(self.audit_trail_) if isinstance(getattr(self, "audit_trail_", None), dict) else {}
        prev_audit.update(
            {
                **sanitized_scale_meta,
                "dataset_name": dataset_name,
                "n_rows": int(df.shape[0]),
                "n_cols": int(df.shape[1]),
                "quality_score": quality_report.quality_score,
            }
        )
        self.audit_trail_ = _sanitize_json_obj(prev_audit)
        
        self._log(f"Analysis complete in {total_time:.2f}s")
        self._log(f"Quality Score: {quality_report.quality_score:.1f}/100")
        self._log(f"Issues Found: {len(quality_report.issues)}")
        self._log(f"Recommendations: {len(recommendations)}")
        
        return report
    
    def print_summary(self) -> None:
        """Print a formatted summary of the EDA results."""
        if self.report_ is None:
            print("No analysis performed yet. Call analyze() first.")
            return
        
        r = self.report_
        q = self.data_quality_
        
        print("\n" + "=" * 70)
        print(f"  ACDSO AUTO EDA REPORT: {r.dataset_name}")
        print("=" * 70)
        
        # Dataset Overview
        print("\n[DATASET OVERVIEW]")
        print(f"  • Rows: {r.n_rows:,}")
        print(f"  • Columns: {r.n_cols}")
        print(f"  • Numeric: {q.n_numeric}")
        print(f"  • Categorical: {q.n_categorical}")
        print(f"  • Datetime: {q.n_datetime}")
        print(f"  • Memory: {q.memory_mb:.2f} MB")
        
        # Data Quality
        print("\n[DATA QUALITY]")
        print(f"  ★ Quality Score: {q.quality_score:.1f}/100")
        print(f"  • Missing Values: {q.total_missing:,} ({q.total_missing_pct:.1f}%)")
        print(f"  • Duplicate Rows: {q.n_duplicate_rows:,} ({q.duplicate_pct:.1f}%)")
        print(f"  • Constant Columns: {q.n_constant_cols}")
        print(f"  • ID-like Columns: {q.n_id_like_cols}")
        
        # Issues
        if q.issues:
            print("\n[ISSUES DETECTED]")
            for i, issue in enumerate(q.issues, 1):
                print(f"  ⚠ {i}. {issue}")
        
        # High Correlations
        if r.high_correlations:
            print(f"\n[HIGH CORRELATIONS] (top 5 of {len(r.high_correlations)})")
            for corr in r.high_correlations[:5]:
                print(f"  • {corr['feature_1']} ↔ {corr['feature_2']}: r={corr['correlation']:.3f}")
        
        # Anomalies
        if r.anomalies:
            print(f"\n[ANOMALIES DETECTED] ({len(r.anomalies)} total)")
            for anom in r.anomalies[:5]:
                print(f"  • Row {anom['row_index']}: {anom['description']}")
            if len(r.anomalies) > 5:
                print(f"  ... and {len(r.anomalies) - 5} more")
        
        # Recommendations
        if r.recommendations:
            print("\n[RECOMMENDATIONS]")
            for i, rec in enumerate(r.recommendations, 1):
                print(f"  {i}. {rec}")
        
        # AI Insights
        if r.insights:
            print("\n[AI INSIGHTS]")
            for insight in r.insights:
                print(f"  • {insight}")
        
        # Performance
        print(f"\n[ANALYSIS PERFORMANCE]")
        print(f"  • Total Time: {r.total_analysis_time_s:.2f}s")
        print(f"  • Pareto Front: {len(r.pareto_front)} analyses")
        
        print("\n" + "=" * 70)
    
    def get_column_profile(self, column_name: str) -> Optional[ColumnProfile]:
        """Get profile for a specific column."""
        for p in self.column_profiles_:
            if p.name == column_name:
                return p
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        """Export report as dictionary."""
        if self.report_ is None:
            return {}
        return self.report_.to_dict()
    
    def to_json(self, filepath: str) -> None:
        """Save report to JSON file."""
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(_sanitize_json_obj(self.to_dict()), f, indent=2, allow_nan=False)
    
    def to_html(self, filepath: str) -> None:
        """
        Export report as HTML file.
        
        Parameters
        ----------
        filepath : str
            Path to save HTML report.
        """
        if self.report_ is None:
            raise RuntimeError("No analysis performed yet. Call analyze() first.")
        
        html = self._generate_html_report()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(html)
    
    def _generate_html_report(self) -> str:
        """Generate HTML report from EDA results."""
        r = self.report_
        q = self.data_quality_
        esc = lambda s: _html.escape(str(s), quote=True)
        
        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ACDSO Auto EDA Report - {esc(r.dataset_name)}</title>
    <style>
        :root {{
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --text-primary: #c9d1d9;
            --text-secondary: #8b949e;
            --accent: #58a6ff;
            --success: #3fb950;
            --warning: #d29922;
            --error: #f85149;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            padding: 2rem;
        }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1, h2, h3 {{ color: var(--accent); margin-bottom: 1rem; }}
        h1 {{ font-size: 2rem; border-bottom: 2px solid var(--accent); padding-bottom: 0.5rem; }}
        h2 {{ font-size: 1.5rem; margin-top: 2rem; }}
        .card {{
            background: var(--bg-secondary);
            border-radius: 8px;
            padding: 1.5rem;
            margin: 1rem 0;
            border: 1px solid #30363d;
        }}
        .metric {{
            display: inline-block;
            background: var(--bg-primary);
            padding: 0.5rem 1rem;
            border-radius: 4px;
            margin: 0.25rem;
        }}
        .metric-label {{ color: var(--text-secondary); font-size: 0.875rem; }}
        .metric-value {{ font-size: 1.25rem; font-weight: bold; }}
        .quality-score {{
            font-size: 3rem;
            font-weight: bold;
            color: var(--success);
        }}
        .issue {{ color: var(--warning); margin: 0.5rem 0; }}
        .recommendation {{ color: var(--text-secondary); margin: 0.5rem 0; padding-left: 1rem; }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 1rem 0;
        }}
        th, td {{
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid #30363d;
        }}
        th {{ background: var(--bg-primary); color: var(--accent); }}
        tr:hover {{ background: rgba(88, 166, 255, 0.1); }}
        .footer {{
            margin-top: 2rem;
            padding-top: 1rem;
            border-top: 1px solid #30363d;
            color: var(--text-secondary);
            font-size: 0.875rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔍 ACDSO Auto EDA Report</h1>
        <p style="color: var(--text-secondary);">Dataset: <strong>{esc(r.dataset_name)}</strong> | Generated: {esc(r.analysis_timestamp)}</p>
        
        <div class="card">
            <h2>📊 Dataset Overview</h2>
            <div class="metric">
                <div class="metric-label">Rows</div>
                <div class="metric-value">{r.n_rows:,}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Columns</div>
                <div class="metric-value">{r.n_cols}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Numeric</div>
                <div class="metric-value">{q.n_numeric}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Categorical</div>
                <div class="metric-value">{q.n_categorical}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Memory</div>
                <div class="metric-value">{q.memory_mb:.1f} MB</div>
            </div>
        </div>
        
        <div class="card">
            <h2>⭐ Data Quality Score</h2>
            <div class="quality-score">{q.quality_score:.0f}/100</div>
            <div style="margin-top: 1rem;">
                <div class="metric">
                    <div class="metric-label">Missing Values</div>
                    <div class="metric-value">{q.total_missing:,} ({q.total_missing_pct:.1f}%)</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Duplicates</div>
                    <div class="metric-value">{q.n_duplicate_rows:,} ({q.duplicate_pct:.1f}%)</div>
                </div>
                <div class="metric">
                    <div class="metric-label">Constant Cols</div>
                    <div class="metric-value">{q.n_constant_cols}</div>
                </div>
            </div>
        </div>
        
        {"<div class='card'><h2>⚠️ Issues Detected</h2>" + "".join(f"<div class='issue'>• {esc(issue)}</div>" for issue in q.issues) + "</div>" if q.issues else ""}
        
        {"<div class='card'><h2>📈 High Correlations</h2><table><tr><th>Feature 1</th><th>Feature 2</th><th>Correlation</th></tr>" + "".join(f"<tr><td>{esc(c['feature_1'])}</td><td>{esc(c['feature_2'])}</td><td>{c['correlation']:.4f}</td></tr>" for c in r.high_correlations[:10]) + "</table></div>" if r.high_correlations else ""}
        
        <div class="card">
            <h2>💡 Recommendations</h2>
            {"".join(f"<div class='recommendation'>{i}. {esc(rec)}</div>" for i, rec in enumerate(r.recommendations, 1)) if r.recommendations else "<p>No specific recommendations.</p>"}
        </div>
        
        <div class="card">
            <h2>📋 Column Profiles</h2>
            <table>
                <tr>
                    <th>Column</th>
                    <th>Type</th>
                    <th>Missing %</th>
                    <th>Unique</th>
                    <th>Flags</th>
                </tr>
                {"".join(f"<tr><td>{esc(p['name'])}</td><td>{esc(p['dtype'])}</td><td>{p['missing_pct']:.1f}%</td><td>{p['n_unique']}</td><td>{'⚠️ Constant' if p.get('is_constant') else ''}{'🔑 ID-like' if p.get('is_id_like') else ''}{'📊 Skewed' if p.get('is_highly_skewed') else ''}</td></tr>" for p in r.column_profiles[:50])}
            </table>
        </div>
        
        <div class="footer">
            <p>Generated by ACDSO v2.0 Auto EDA | Analysis time: {r.total_analysis_time_s:.2f}s</p>
        </div>
    </div>
</body>
</html>"""
        return html
    
    def to_markdown(self, filepath: str) -> None:
        """Export report as Markdown file."""
        if self.report_ is None:
            raise RuntimeError("No analysis performed yet. Call analyze() first.")
        
        md = self._generate_markdown_report()
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(md)
    
    def _generate_markdown_report(self) -> str:
        """Generate Markdown report from EDA results."""
        r = self.report_
        q = self.data_quality_
        
        lines = [
            f"# ACDSO Auto EDA Report: {r.dataset_name}",
            f"",
            f"*Generated: {r.analysis_timestamp}*",
            f"",
            f"## Dataset Overview",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Rows | {r.n_rows:,} |",
            f"| Columns | {r.n_cols} |",
            f"| Numeric | {q.n_numeric} |",
            f"| Categorical | {q.n_categorical} |",
            f"| Memory | {q.memory_mb:.2f} MB |",
            f"",
            f"## Data Quality Score: {q.quality_score:.0f}/100",
            f"",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Missing Values | {q.total_missing:,} ({q.total_missing_pct:.1f}%) |",
            f"| Duplicate Rows | {q.n_duplicate_rows:,} ({q.duplicate_pct:.1f}%) |",
            f"| Constant Columns | {q.n_constant_cols} |",
            f"| ID-like Columns | {q.n_id_like_cols} |",
            f"",
        ]
        
        if q.issues:
            lines.extend([
                "## Issues Detected",
                "",
            ])
            for issue in q.issues:
                lines.append(f"- ⚠️ {issue}")
            lines.append("")
        
        if r.high_correlations:
            lines.extend([
                "## High Correlations",
                "",
                "| Feature 1 | Feature 2 | Correlation |",
                "|-----------|-----------|-------------|",
            ])
            for c in r.high_correlations[:10]:
                lines.append(f"| {c['feature_1']} | {c['feature_2']} | {c['correlation']:.4f} |")
            lines.append("")
        
        if r.recommendations:
            lines.extend([
                "## Recommendations",
                "",
            ])
            for i, rec in enumerate(r.recommendations, 1):
                lines.append(f"{i}. {rec}")
            lines.append("")
        
        lines.extend([
            "---",
            f"*Analysis time: {r.total_analysis_time_s:.2f}s | Generated by ACDSO v2.0*",
        ])
        
        return "\n".join(lines)

    def fit_anomaly_detector(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        algorithm: str = "auto",
        contamination: Union[str, float] = "auto",
        **kwargs: Any,
    ) -> Any:
        """Fit and store a trainable ``ACDSOAnomalyDetector`` on ``data``.

        Uses a lazy import of ``acdso.anomaly`` so importing ``acdso.eda``
        never eagerly loads scikit-learn.
        """
        from acdso.anomaly import ACDSOAnomalyDetector

        data_fit, anom_scale_meta = self._subsample_for_memory(data)
        self.audit_trail_["anomaly_detector_scale_guard"] = _sanitize_json_obj(anom_scale_meta)

        kwargs.setdefault("verbose", self.verbose)
        detector = ACDSOAnomalyDetector(
            algorithm=algorithm,
            contamination=contamination,
            **kwargs,
        )
        detector.fit(data_fit)
        self.anomaly_detector_ = detector
        return detector

    def score_anomalies(
        self,
        data: Union[pd.DataFrame, np.ndarray],
    ) -> np.ndarray:
        """Score unseen observations using the fitted ``anomaly_detector_``."""
        if self.anomaly_detector_ is None:
            raise RuntimeError(
                "No anomaly detector fitted yet. Call fit_anomaly_detector() first."
            )
        return self.anomaly_detector_.anomaly_scores(data)


# ============================================================================
# Backend Adapters
# ============================================================================

class EDABackendAdapter(ABC):
    """Abstract base class for EDA backend adapters."""
    
    @abstractmethod
    def analyze(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Run analysis and return results."""
        pass
    
    @abstractmethod
    def to_html(self, filepath: str) -> None:
        """Export report as HTML."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name."""
        pass


class YDataProfilingAdapter(EDABackendAdapter):
    """
    Adapter for ydata-profiling (formerly pandas-profiling).
    
    ydata-profiling provides comprehensive statistical profiling
    with interactive HTML reports.
    
    Install: pip install ydata-profiling
    
    Parameters
    ----------
    minimal : bool, default=False
        Use minimal mode for faster analysis.
    explorative : bool, default=True
        Enable explorative mode with more details.
    title : str, default="ACDSO EDA Report"
        Report title.
    """
    
    def __init__(
        self,
        minimal: bool = False,
        explorative: bool = True,
        title: str = "ACDSO EDA Report",
    ):
        self.minimal = minimal
        self.explorative = explorative
        self.title = title
        self._profile = None
        
        # Import check
        try:
            from ydata_profiling import ProfileReport
            self._ProfileReport = ProfileReport
        except ImportError:
            try:
                from pandas_profiling import ProfileReport
                self._ProfileReport = ProfileReport
            except ImportError:
                raise ImportError(
                    "ydata-profiling is not installed. "
                    "Install with: pip install ydata-profiling"
                )
    
    @property
    def name(self) -> str:
        return "ydata-profiling"
    
    def analyze(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Run ydata-profiling analysis."""
        self._profile = self._ProfileReport(
            df,
            title=self.title,
            minimal=self.minimal,
            explorative=self.explorative,
            **kwargs,
        )
        
        # Extract summary statistics
        try:
            description = self._profile.get_description()
            # Handle both dict and BaseDescription object
            if hasattr(description, 'variables'):
                n_variables = len(description.variables) if description.variables else len(df.columns)
            elif isinstance(description, dict):
                n_variables = len(description.get("variables", {}))
            else:
                n_variables = len(df.columns)
        except Exception:
            n_variables = len(df.columns)
        
        return {
            "backend": self.name,
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "variables": n_variables,
            "profile_available": True,
        }
    
    def to_html(self, filepath: str) -> None:
        """Export ydata-profiling report as HTML."""
        if self._profile is None:
            raise RuntimeError("No analysis performed. Call analyze() first.")
        self._profile.to_file(filepath)
    
    def to_widgets(self):
        """Get Jupyter widgets for interactive display."""
        if self._profile is None:
            raise RuntimeError("No analysis performed. Call analyze() first.")
        return self._profile.to_widgets()


class SweetvizAdapter(EDABackendAdapter):
    """
    Adapter for Sweetviz EDA library.
    
    Sweetviz provides beautiful visualizations and comparison reports.
    
    Install: pip install sweetviz
    
    Parameters
    ----------
    target_feat : str, optional
        Target feature for analysis.
    compare_df : pd.DataFrame, optional
        DataFrame to compare against.
    """
    
    def __init__(
        self,
        target_feat: Optional[str] = None,
        compare_df: Optional[pd.DataFrame] = None,
    ):
        self.target_feat = target_feat
        self.compare_df = compare_df
        self._report = None
        
        try:
            import sweetviz as sv
            self._sv = sv
        except ImportError:
            raise ImportError(
                "sweetviz is not installed. "
                "Install with: pip install sweetviz"
            )
    
    @property
    def name(self) -> str:
        return "sweetviz"
    
    def analyze(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Run Sweetviz analysis."""
        if self.compare_df is not None:
            self._report = self._sv.compare(
                [df, "Source"],
                [self.compare_df, "Compare"],
                target_feat=self.target_feat,
                **kwargs,
            )
        else:
            self._report = self._sv.analyze(
                df,
                target_feat=self.target_feat,
                **kwargs,
            )
        
        return {
            "backend": self.name,
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "target_feature": self.target_feat,
            "comparison_mode": self.compare_df is not None,
        }
    
    def to_html(self, filepath: str) -> None:
        """Export Sweetviz report as HTML."""
        if self._report is None:
            raise RuntimeError("No analysis performed. Call analyze() first.")
        self._report.show_html(filepath, open_browser=False)


class DataprepAdapter(EDABackendAdapter):
    """
    Adapter for Dataprep EDA library.
    
    Dataprep provides fast EDA with interactive visualizations.
    
    Install: pip install dataprep
    
    Parameters
    ----------
    display : List[str], optional
        Sections to display (e.g., ["Overview", "Variables"]).
    """
    
    def __init__(self, display: Optional[List[str]] = None):
        self.display = display
        self._report = None
        
        try:
            from dataprep.eda import create_report
            self._create_report = create_report
        except ImportError:
            raise ImportError(
                "dataprep is not installed. "
                "Install with: pip install dataprep"
            )
    
    @property
    def name(self) -> str:
        return "dataprep"
    
    def analyze(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Run Dataprep analysis."""
        self._report = self._create_report(df, **kwargs)
        
        return {
            "backend": self.name,
            "n_rows": len(df),
            "n_cols": len(df.columns),
        }
    
    def to_html(self, filepath: str) -> None:
        """Export Dataprep report as HTML."""
        if self._report is None:
            raise RuntimeError("No analysis performed. Call analyze() first.")
        self._report.save(filepath)


class DTaleAdapter(EDABackendAdapter):
    """
    Adapter for D-Tale interactive EDA.
    
    D-Tale provides interactive browser-based data exploration.
    
    Install: pip install dtale
    """
    
    def __init__(self):
        self._dtale_instance = None
        
        try:
            import dtale
            self._dtale = dtale
        except ImportError:
            raise ImportError(
                "dtale is not installed. "
                "Install with: pip install dtale"
            )
    
    @property
    def name(self) -> str:
        return "dtale"
    
    def analyze(self, df: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """Launch D-Tale instance."""
        self._dtale_instance = self._dtale.show(df, **kwargs)
        
        return {
            "backend": self.name,
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "url": self._dtale_instance._url if self._dtale_instance else None,
        }
    
    def to_html(self, filepath: str) -> None:
        """D-Tale is interactive; export not directly supported."""
        raise NotImplementedError(
            "D-Tale is an interactive tool. Use open_browser() instead."
        )
    
    def open_browser(self) -> None:
        """Open D-Tale in browser."""
        if self._dtale_instance is None:
            raise RuntimeError("No D-Tale instance. Call analyze() first.")
        self._dtale_instance.open_browser()


def get_backend_adapter(
    backend: Union[str, EDABackend],
    **kwargs,
) -> EDABackendAdapter:
    """
    Get the appropriate backend adapter.
    
    Parameters
    ----------
    backend : str or EDABackend
        Backend to use.
    **kwargs
        Additional arguments for the backend adapter.
    
    Returns
    -------
    EDABackendAdapter
        Configured backend adapter.
    
    Raises
    ------
    ValueError
        If backend is not supported or not installed.
    """
    if isinstance(backend, EDABackend):
        backend = backend.value
    
    backends = get_available_backends()
    
    if backend == "native":
        return None  # Use native ACDSOAutoEDA
    
    if backend not in backends:
        raise ValueError(
            f"Unknown backend: {backend}. "
            f"Available: {list(backends.keys())}"
        )
    
    if not backends[backend]:
        raise ImportError(
            f"Backend '{backend}' is not installed. "
            f"See installation instructions in documentation."
        )
    
    adapter_map = {
        "ydata-profiling": YDataProfilingAdapter,
        "sweetviz": SweetvizAdapter,
        "dataprep": DataprepAdapter,
        "dtale": DTaleAdapter,
    }
    
    return adapter_map[backend](**kwargs)


# ============================================================================
# Standalone Utility Functions
# ============================================================================

def quick_profile(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
) -> Dict[str, ColumnProfile]:
    """
    Quick column profiling without full EDA.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to profile.
    columns : List[str], optional
        Specific columns to profile. If None, profiles all columns.
    
    Returns
    -------
    Dict[str, ColumnProfile]
        Dictionary mapping column names to their profiles.
    
    Example
    -------
    >>> from acdso.eda import quick_profile
    >>> profiles = quick_profile(df)
    >>> print(profiles['age'].mean)
    >>> print(profiles['age'].has_outliers)
    """
    num_cols, cat_cols = split_columns(df)
    num_set = set(num_cols)
    cols = [c for c in (columns if columns else list(df.columns)) if c in df.columns]
    num_sel = [c for c in cols if c in num_set]
    cat_sel = [c for c in cols if c not in num_set]

    profile_map = _profile_numeric_batch(df, num_sel)
    for col in cat_sel:
        profile_map[str(col)] = _profile_categorical_column(df[col], str(col))

    return {col: profile_map[str(col)] for col in cols}


def compare_datasets(
    df1: pd.DataFrame,
    df2: pd.DataFrame,
    name1: str = "Dataset 1",
    name2: str = "Dataset 2",
) -> Dict[str, Any]:
    """
    Compare two datasets for schema and distribution differences.
    
    Parameters
    ----------
    df1, df2 : pd.DataFrame
        DataFrames to compare.
    name1, name2 : str
        Names for the datasets.
    
    Returns
    -------
    Dict[str, Any]
        Comparison results including schema differences and statistics.
    
    Example
    -------
    >>> from acdso.eda import compare_datasets
    >>> comparison = compare_datasets(train_df, test_df, "Train", "Test")
    >>> print(comparison['schema_differences'])
    >>> print(comparison['distribution_drift'])
    """
    result = {
        "dataset_1": {"name": name1, "shape": df1.shape},
        "dataset_2": {"name": name2, "shape": df2.shape},
        "schema_differences": [],
        "distribution_drift": [],
        "summary": {},
    }
    
    # Schema comparison
    cols1 = set(df1.columns)
    cols2 = set(df2.columns)
    
    only_in_1 = cols1 - cols2
    only_in_2 = cols2 - cols1
    common = cols1 & cols2
    
    if only_in_1:
        result["schema_differences"].append({
            "type": "missing_in_dataset_2",
            "columns": list(only_in_1),
        })
    
    if only_in_2:
        result["schema_differences"].append({
            "type": "missing_in_dataset_1",
            "columns": list(only_in_2),
        })
    
    # Type mismatches
    for col in common:
        if df1[col].dtype != df2[col].dtype:
            result["schema_differences"].append({
                "type": "dtype_mismatch",
                "column": col,
                "dtype_1": str(df1[col].dtype),
                "dtype_2": str(df2[col].dtype),
            })
    
    # Distribution drift (for numeric columns)
    num_cols = [c for c in common if pd.api.types.is_numeric_dtype(df1[c])]
    
    for col in num_cols[:20]:  # Limit for performance
        try:
            clean1 = df1[col].dropna()
            clean2 = df2[col].dropna()
            
            # Convert boolean to int for statistics
            if clean1.dtype == 'bool' or clean1.dtype == 'boolean':
                clean1 = clean1.astype(int)
            if clean2.dtype == 'bool' or clean2.dtype == 'boolean':
                clean2 = clean2.astype(int)
            
            if len(clean1) < 10 or len(clean2) < 10:
                continue
            
            # KS test for distribution difference
            statistic, pvalue = stats.ks_2samp(clean1, clean2)
            
            if pvalue < 0.05:  # Significant drift
                result["distribution_drift"].append({
                    "column": col,
                    "ks_statistic": round(float(statistic), 4),
                    "p_value": round(float(pvalue), 6),
                    "mean_1": round(float(clean1.mean()), 4),
                    "mean_2": round(float(clean2.mean()), 4),
                    "std_1": round(float(clean1.std()), 4),
                    "std_2": round(float(clean2.std()), 4),
                })
        except Exception:
            continue
    
    # Summary
    result["summary"] = {
        "common_columns": len(common),
        "schema_issues": len(result["schema_differences"]),
        "columns_with_drift": len(result["distribution_drift"]),
        "compatible": len(result["schema_differences"]) == 0,
    }
    
    return result


def validate_data(
    df: pd.DataFrame,
    rules: Optional[Dict[str, Any]] = None,
    contract: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Validate data against quality rules and an optional DataFrameContract.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to validate.
    rules : Dict[str, Any], optional
        Validation rules. If None (and ``contract`` is None), uses default rules.
        
        Supported rules:
        - max_missing_pct: Maximum missing percentage per column
        - max_duplicate_pct: Maximum duplicate row percentage
        - required_columns: List of required columns
        - column_types: Dict mapping columns to expected types
        - value_ranges: Dict mapping columns to (min, max) tuples
    contract : DataFrameContract or dict, optional
        Declarative DataFrameContract to validate against and merge into the report.
    
    Returns
    -------
    Dict[str, Any]
        Validation results with passed/failed status.
    
    Example
    -------
    >>> from acdso.eda import validate_data
    >>> rules = {
    ...     'max_missing_pct': 0.1,
    ...     'required_columns': ['id', 'value'],
    ...     'value_ranges': {'age': (0, 120)},
    ... }
    >>> result = validate_data(df, rules)
    >>> print(result['passed'])
    >>> print(result['failures'])
    """
    if rules is None:
        if contract is None:
            rules = {
                "max_missing_pct": 0.5,
                "max_duplicate_pct": 0.1,
            }
        else:
            rules = {}
    
    result: Dict[str, Any] = {
        "passed": True,
        "checks_run": 0,
        "checks_passed": 0,
        "failures": [],
        "warnings": [],
    }
    
    # Check missing percentage
    if "max_missing_pct" in rules:
        result["checks_run"] += 1
        max_pct = rules["max_missing_pct"]
        
        for col in df.columns:
            missing_pct = df[col].isna().mean()
            if missing_pct > max_pct:
                result["passed"] = False
                result["failures"].append({
                    "rule": "max_missing_pct",
                    "column": col,
                    "expected": f"<= {max_pct:.1%}",
                    "actual": f"{missing_pct:.1%}",
                })
        
        if not any(f["rule"] == "max_missing_pct" for f in result["failures"]):
            result["checks_passed"] += 1
    
    # Check duplicates
    if "max_duplicate_pct" in rules:
        result["checks_run"] += 1
        max_pct = rules["max_duplicate_pct"]
        dup_pct = df.duplicated().mean()
        
        if dup_pct > max_pct:
            result["passed"] = False
            result["failures"].append({
                "rule": "max_duplicate_pct",
                "expected": f"<= {max_pct:.1%}",
                "actual": f"{dup_pct:.1%}",
            })
        else:
            result["checks_passed"] += 1
    
    # Check required columns
    if "required_columns" in rules:
        result["checks_run"] += 1
        missing = [c for c in rules["required_columns"] if c not in df.columns]
        
        if missing:
            result["passed"] = False
            result["failures"].append({
                "rule": "required_columns",
                "missing": missing,
            })
        else:
            result["checks_passed"] += 1
    
    # Check column types
    if "column_types" in rules:
        result["checks_run"] += 1
        type_errors = []
        
        for col, expected_type in rules["column_types"].items():
            if col not in df.columns:
                continue
            
            actual_type = str(df[col].dtype)
            if expected_type not in actual_type:
                type_errors.append({
                    "column": col,
                    "expected": expected_type,
                    "actual": actual_type,
                })
        
        if type_errors:
            result["passed"] = False
            result["failures"].append({
                "rule": "column_types",
                "errors": type_errors,
            })
        else:
            result["checks_passed"] += 1
    
    # Check value ranges
    if "value_ranges" in rules:
        result["checks_run"] += 1
        range_errors = []
        
        for col, (min_val, max_val) in rules["value_ranges"].items():
            if col not in df.columns:
                continue
            
            if not pd.api.types.is_numeric_dtype(df[col]):
                continue
            
            clean = df[col].dropna()
            actual_min = clean.min()
            actual_max = clean.max()
            
            if actual_min < min_val or actual_max > max_val:
                range_errors.append({
                    "column": col,
                    "expected_range": (min_val, max_val),
                    "actual_range": (float(actual_min), float(actual_max)),
                })
        
        if range_errors:
            result["passed"] = False
            result["failures"].append({
                "rule": "value_ranges",
                "errors": range_errors,
            })
        else:
            result["checks_passed"] += 1

    if contract is not None:
        from acdso.contracts.schema import DataFrameContract
        from acdso.contracts.validator import validate_dataframe_contract

        contract_obj = (
            DataFrameContract.from_dict(contract)
            if isinstance(contract, dict)
            else contract
        )
        contract_report = validate_dataframe_contract(
            df, contract_obj, raise_on_error=False
        )
        result["checks_run"] += 1
        if contract_report.passed:
            result["checks_passed"] += 1
        else:
            result["passed"] = False
            for viol in contract_report.violations:
                result["failures"].append({
                    "rule": f"contract:{viol.rule}",
                    "column": viol.column,
                    "message": viol.message,
                    "count": viol.count,
                    "details": viol.details,
                })
        for warn in contract_report.warnings:
            result["warnings"].append(warn.message)
        result["contract_report"] = contract_report.to_dict()

    return result


def infer_data_types(df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """
    Infer semantic data types for columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to analyze.
    
    Returns
    -------
    Dict[str, Dict[str, Any]]
        Dictionary mapping columns to inferred type information.
    
    Example
    -------
    >>> from acdso.eda import infer_data_types
    >>> types = infer_data_types(df)
    >>> print(types['email']['semantic_type'])  # 'email'
    >>> print(types['age']['semantic_type'])    # 'numeric_continuous'
    """
    result = {}
    
    # Patterns for common types
    patterns = {
        "email": r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$',
        "url": r'^https?://[^\s]+$',
        "phone": r'^\+?[\d\s\-\(\)]{7,}$',
        "ip_address": r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$',
        "uuid": r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
        "date": r'^\d{4}-\d{2}-\d{2}$',
    }
    
    for col in df.columns:
        series = df[col]
        dtype = str(series.dtype)
        n_unique = series.nunique()
        n_total = len(series) - series.isna().sum()
        
        info = {
            "pandas_dtype": dtype,
            "semantic_type": None,
            "suggested_dtype": None,
            "cardinality": n_unique,
            "cardinality_ratio": n_unique / n_total if n_total > 0 else 0,
        }
        
        # Numeric types
        if pd.api.types.is_numeric_dtype(series):
            if n_unique <= 10 and n_unique < 0.05 * n_total:
                info["semantic_type"] = "categorical_numeric"
                info["suggested_dtype"] = "category"
            elif pd.api.types.is_integer_dtype(series):
                info["semantic_type"] = "numeric_discrete"
            else:
                info["semantic_type"] = "numeric_continuous"
        
        # DateTime
        elif pd.api.types.is_datetime64_any_dtype(series):
            info["semantic_type"] = "datetime"
        
        # Object/String types
        elif series.dtype == object:
            sample = series.dropna().head(100).astype(str)
            
            # Check patterns
            for pattern_name, pattern in patterns.items():
                try:
                    matches = sample.str.match(pattern, na=False).mean()
                    if matches > 0.8:
                        info["semantic_type"] = pattern_name
                        break
                except Exception:
                    continue
            
            if info["semantic_type"] is None:
                # Check if categorical
                if n_unique <= 20 or n_unique < 0.01 * n_total:
                    info["semantic_type"] = "categorical"
                    info["suggested_dtype"] = "category"
                elif n_unique == n_total:
                    info["semantic_type"] = "identifier"
                else:
                    info["semantic_type"] = "text"
        
        result[col] = info
    
    return result


def get_preprocessing_recommendations(
    df: pd.DataFrame,
    target: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Get preprocessing recommendations for modeling.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to analyze.
    target : str, optional
        Target column name.
    
    Returns
    -------
    List[Dict[str, Any]]
        List of preprocessing recommendations.
    
    Example
    -------
    >>> from acdso.eda import get_preprocessing_recommendations
    >>> recs = get_preprocessing_recommendations(df, target='price')
    >>> for rec in recs:
    ...     print(f"{rec['column']}: {rec['action']}")
    """
    recommendations = []
    profiles = quick_profile(df)
    num_cols, cat_cols = split_columns(df)
    
    for col, profile in profiles.items():
        if col == target:
            continue
        
        rec = {
            "column": col,
            "current_dtype": profile.dtype,
            "action": None,
            "reason": None,
            "priority": "low",
        }
        
        # Missing value handling
        if profile.missing_pct > 0:
            if profile.missing_pct > 50:
                rec["action"] = "drop_column"
                rec["reason"] = f"High missing rate ({profile.missing_pct:.1f}%)"
                rec["priority"] = "high"
            elif col in num_cols:
                rec["action"] = "impute_median"
                rec["reason"] = f"Missing values ({profile.missing_pct:.1f}%)"
                rec["priority"] = "medium"
            else:
                rec["action"] = "impute_mode"
                rec["reason"] = f"Missing values ({profile.missing_pct:.1f}%)"
                rec["priority"] = "medium"
            recommendations.append(rec.copy())
        
        # Constant columns
        if profile.is_constant:
            recommendations.append({
                "column": col,
                "action": "drop_column",
                "reason": "Constant value - no predictive power",
                "priority": "high",
            })
            continue
        
        # ID-like columns
        if profile.is_id_like:
            recommendations.append({
                "column": col,
                "action": "drop_column",
                "reason": "ID-like column - not useful for modeling",
                "priority": "high",
            })
            continue
        
        # Highly skewed numeric
        if profile.is_highly_skewed and col in num_cols:
            recommendations.append({
                "column": col,
                "action": "log_transform",
                "reason": f"Highly skewed (skewness={profile.skewness:.2f})",
                "priority": "medium",
            })
        
        # High cardinality categorical
        if col in cat_cols and profile.cardinality_ratio and profile.cardinality_ratio > 0.5:
            recommendations.append({
                "column": col,
                "action": "reduce_cardinality",
                "reason": f"High cardinality ({profile.n_unique} unique values)",
                "priority": "medium",
            })
        
        # Outliers
        if profile.has_outliers and profile.n_outliers_iqr:
            pct = profile.n_outliers_iqr / (len(df) - profile.n_missing) * 100
            if pct > 5:
                recommendations.append({
                    "column": col,
                    "action": "clip_outliers",
                    "reason": f"Many outliers ({profile.n_outliers_iqr}, {pct:.1f}%)",
                    "priority": "medium",
                })
    
    # Sort by priority
    priority_order = {"high": 0, "medium": 1, "low": 2}
    recommendations.sort(key=lambda x: priority_order.get(x.get("priority", "low"), 2))
    
    return recommendations

