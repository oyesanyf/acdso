"""Centralized Pandera DataFrame/Series boundary contracts for ACDSO.

Enforces fail-closed or lazy-audit data contracts across all five ACDSO
pipeline boundaries:

1. Raw ingestion & target validation (before ``fit()``), plus automatic
   picklable inference drift-schema inference.
2. Post-preprocessing feature matrix validation (dense DataFrames via Pandera
   and SciPy sparse matrices zero-copy via ``.data`` / ``.dtype``).
3. Strict candidate evaluation & resource-budget promotion ledger validation
   (unique candidate names, finite CV scores, optional latency/memory/time
   budget caps, at most one promoted champion, and ``promoted => Pareto``).
4. Inference-time input drift validation (column & dtype compatibility).
5. Prediction and ``predict_proba`` output contracts (row parity, finite
   non-NaN values, and ``[0, 1]`` probability-simplex row sums).

Runtime validation uses Pandera (``pandera.pandas`` / ``pandera>=0.20``) when
installed and falls back transparently to ACDSO's native NumPy/pandas contract
checks when Pandera is absent—always reporting the active backend truthfully
and never mocking third-party behavior. Formal mathematical invariants
(Pareto strict partial order, budget gatekeeper soundness, SLT bounds) live
in ``lean/AcdsoFormal`` and ``acdso.formal``.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

SchemaBackend = Literal["pandera", "acdso.contracts"]
SchemaMode = Literal["off", "audit", "strict"]
VALID_SCHEMA_MODES: Tuple[str, ...] = ("off", "audit", "strict")


def get_pandera_module() -> Optional[Any]:
    """Return the active Pandera pandas module when installed, else ``None``."""
    for mod_name in ("pandera.pandas", "pandera"):
        try:
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "DataFrameSchema") and hasattr(mod, "Column"):
                return mod
        except ImportError:
            continue
    return None


def get_pandera_version() -> Optional[str]:
    """Return installed Pandera version string, or ``None`` if unavailable."""
    try:
        top = importlib.import_module("pandera")
        ver = getattr(top, "__version__", None)
        return str(ver) if ver is not None else None
    except ImportError:
        return None


HAS_PANDERA: bool = get_pandera_module() is not None


def _sanitize_json_scalar(value: Any) -> Any:
    """Convert arbitrary pandas/NumPy/Pandera scalars to strict RFC 8259 JSON values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else str(fv)
    if isinstance(value, (str,)):
        return value
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_scalar(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_scalar(v) for k, v in value.items()}
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def _normalize_schema_mode(mode: str) -> SchemaMode:
    norm = str(mode).strip().lower()
    if norm not in VALID_SCHEMA_MODES:
        raise ValueError(
            f"Unsupported schema_mode {mode!r}. Expected one of {VALID_SCHEMA_MODES}."
        )
    return cast(SchemaMode, norm)


def coerce_input_to_dataframe(
    X: Any,
    column_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert DataFrame, ndarray, or sparse matrix to a pandas DataFrame for validation."""
    if isinstance(X, pd.DataFrame):
        return X
    if hasattr(X, "toarray") and hasattr(X, "shape"):
        arr = np.asarray(X.toarray())
    else:
        arr = np.asarray(X)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    elif arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    n_cols = int(arr.shape[1]) if arr.ndim >= 2 else 1
    if column_names is not None and len(column_names) == n_cols:
        cols = [str(c) for c in column_names]
    else:
        cols = [f"col_{i}" for i in range(n_cols)]
    return pd.DataFrame(arr, columns=pd.Index(cols))


def coerce_target_to_series(y: Any) -> pd.Series:
    """Convert target array-like or single-column DataFrame to a pandas Series."""
    if isinstance(y, pd.Series):
        return y
    if isinstance(y, pd.DataFrame):
        if y.shape[1] == 1:
            return cast(pd.Series, y.iloc[:, 0])
        return pd.Series(y.to_numpy().ravel())
    arr = np.asarray(y)
    if arr.ndim > 1 and arr.shape[1] == 1:
        arr = arr.ravel()
    return pd.Series(arr)


def _is_sparse_matrix(obj: Any) -> bool:
    return bool(hasattr(obj, "toarray") and hasattr(obj, "data") and hasattr(obj, "shape"))


def _canonical_dtype_family(dtype: Any) -> str:
    """Map a pandas/NumPy dtype into a stable compatibility family for drift checks."""
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    if isinstance(dtype, pd.CategoricalDtype):
        return "categorical"
    if pd.api.types.is_integer_dtype(dtype):
        return "int"
    if pd.api.types.is_float_dtype(dtype):
        return "float"
    if isinstance(dtype, pd.StringDtype) or pd.api.types.is_string_dtype(dtype):
        return "string"
    if pd.api.types.is_object_dtype(dtype):
        return "object"
    return "any"


def _dtypes_compatible(expected_family: str, actual_family: str) -> bool:
    if expected_family == "any" or actual_family == "any":
        return True
    if expected_family == actual_family:
        return True
    # int <-> float upcasting is safe at inference (e.g. missing values promote int to float)
    if expected_family in ("int", "float") and actual_family in ("int", "float"):
        return True
    # string <-> object <-> categorical are compatible for ACDSO's categorical/text encoder
    if expected_family in ("string", "object", "categorical") and actual_family in (
        "string",
        "object",
        "categorical",
    ):
        return True
    return False


# ---------------------------------------------------------------------------
# Structured Result & Error Types
# ---------------------------------------------------------------------------


@dataclass
class SchemaBoundaryResult:
    """Structured outcome of validating a single ACDSO pipeline boundary."""

    boundary: str
    passed: bool
    backend: SchemaBackend
    n_rows: int
    n_cols: int
    n_violations: int = 0
    failure_cases: List[Dict[str, Any]] = field(default_factory=list)
    error_summary: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize strictly to JSON-safe primitives (zero NaN/Inf)."""
        return {
            "boundary": str(self.boundary),
            "passed": bool(self.passed),
            "backend": str(self.backend),
            "n_rows": int(self.n_rows),
            "n_cols": int(self.n_cols),
            "n_violations": int(self.n_violations),
            "failure_cases": [
                cast(Dict[str, Any], _sanitize_json_scalar(fc)) for fc in self.failure_cases
            ],
            "error_summary": str(self.error_summary) if self.error_summary is not None else None,
            "metadata": cast(Dict[str, Any], _sanitize_json_scalar(self.metadata)),
        }


class SchemaBoundaryError(ValueError):
    """Fail-closed exception raised when an ACDSO boundary contract fails in strict mode."""

    def __init__(self, result: SchemaBoundaryResult) -> None:
        self.result = result
        self.failure_cases = list(result.failure_cases)
        summary = result.error_summary or f"{result.n_violations} schema violation(s)"
        super().__init__(
            f"ACDSO schema boundary '{result.boundary}' failed "
            f"({result.backend}, {result.n_violations} violation(s)): {summary}"
        )


def extract_schema_failure_cases(exc: BaseException) -> List[Dict[str, Any]]:
    """Extract normalized JSON-safe failure_cases records from Pandera or native errors."""
    fc_attr = getattr(exc, "failure_cases", None)
    if isinstance(fc_attr, pd.DataFrame):
        records: List[Dict[str, Any]] = []
        for raw_rec in fc_attr.to_dict(orient="records"):
            records.append(cast(Dict[str, Any], _sanitize_json_scalar(raw_rec)))
        return records
    if isinstance(fc_attr, list):
        return [cast(Dict[str, Any], _sanitize_json_scalar(r)) for r in fc_attr]
    return [
        {
            "schema_context": type(exc).__name__,
            "column": None,
            "check": str(exc),
            "failure_case": None,
        }
    ]


# ---------------------------------------------------------------------------
# Picklable Top-Level Check Callables (ZERO lambdas for pickle/joblib safety)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MinRowsCheck:
    min_rows: int

    def __call__(self, df: pd.DataFrame) -> bool:
        return int(len(df)) >= self.min_rows


@dataclass(frozen=True)
class _ExactRowsCheck:
    expected_rows: int

    def __call__(self, df: pd.DataFrame) -> bool:
        return int(len(df)) == self.expected_rows


@dataclass(frozen=True)
class _MaxNullFractionCheck:
    max_null_fraction: float

    def __call__(self, df: pd.DataFrame) -> bool:
        if df.shape[0] == 0 or df.shape[1] == 0:
            return True
        max_null = float(np.max(np.asarray(df.isna().mean(), dtype=np.float64)))
        return bool(math.isfinite(max_null) and max_null <= self.max_null_fraction)


def _check_min_one_column(df: pd.DataFrame) -> bool:
    return int(df.shape[1]) >= 1


def _check_no_duplicate_columns(df: pd.DataFrame) -> bool:
    return not bool(df.columns.duplicated().any())


def _check_no_inf_numeric_df(df: pd.DataFrame) -> bool:
    num_cols = [
        idx
        for idx in range(df.shape[1])
        if pd.api.types.is_numeric_dtype(df.iloc[:, idx].dtype)
        and not pd.api.types.is_bool_dtype(df.iloc[:, idx].dtype)
    ]
    for idx in num_cols:
        arr = df.iloc[:, idx].to_numpy(dtype=np.float64, na_value=0.0)
        if bool(np.isinf(arr).any()):
            return False
    return True


def _check_series_no_nulls(s: pd.Series) -> bool:
    return int(s.isna().sum()) == 0


def _check_series_min_two_unique(s: pd.Series) -> bool:
    return int(s.nunique(dropna=True)) >= 2


def _check_series_finite_numeric(s: pd.Series) -> bool:
    if not pd.api.types.is_numeric_dtype(s.dtype) or pd.api.types.is_bool_dtype(s.dtype):
        return False
    arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
    return bool(np.all(np.isfinite(arr)))


def _check_df_no_nans(df: pd.DataFrame) -> bool:
    return int(df.isna().sum().sum()) == 0


def _check_df_all_numeric(df: pd.DataFrame) -> bool:
    return all(pd.api.types.is_numeric_dtype(dt) for dt in df.dtypes)


def _check_df_all_finite_numeric(df: pd.DataFrame) -> bool:
    for idx in range(df.shape[1]):
        col = df.iloc[:, idx]
        if pd.api.types.is_numeric_dtype(col.dtype) and not pd.api.types.is_bool_dtype(col.dtype):
            arr = col.to_numpy(dtype=np.float64, na_value=np.nan)
            if not bool(np.all(np.isfinite(arr))):
                return False
    return True


def _check_at_most_one_promoted(df: pd.DataFrame) -> bool:
    if "promoted" not in df.columns:
        return False
    return int(df["promoted"].astype(bool).sum()) <= 1


def _check_promoted_on_pareto_frontier(df: pd.DataFrame) -> bool:
    if "promoted" not in df.columns or "is_pareto_optimal" not in df.columns:
        return False
    promoted_mask = df["promoted"].astype(bool)
    if int(promoted_mask.sum()) == 0:
        return True
    return bool(df.loc[promoted_mask, "is_pareto_optimal"].astype(bool).all())


def _check_proba_simplex_rows(df: pd.DataFrame) -> bool:
    if df.shape[0] == 0 or df.shape[1] == 0:
        return True
    arr = df.to_numpy(dtype=np.float64, na_value=np.nan)
    if not bool(np.all(np.isfinite(arr))):
        return False
    if bool(np.any((arr < -1e-7) | (arr > 1.0 + 1e-7))):
        return False
    row_sums = np.sum(arr, axis=1)
    return bool(np.all(np.abs(row_sums - 1.0) <= 1e-4))


def _check_series_all_finite(s: pd.Series) -> bool:
    arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
    return bool(np.all(np.isfinite(arr)))


# ---------------------------------------------------------------------------
# 1. Input Data & Target Schema Builders
# ---------------------------------------------------------------------------


def build_raw_input_schema(
    max_null_fraction: float = 0.20,
    min_rows: int = 20,
    allow_inf: bool = False,
) -> Any:
    """Build dynamic Pandera ``DataFrameSchema`` for arbitrary user feature DataFrames."""
    if not math.isfinite(float(max_null_fraction)) or not (0.0 <= float(max_null_fraction) <= 1.0):
        raise ValueError(f"max_null_fraction must be in [0, 1], got {max_null_fraction!r}.")
    if int(min_rows) < 1:
        raise ValueError(f"min_rows must be >= 1, got {min_rows!r}.")

    pa = get_pandera_module()
    if pa is None:
        raise ImportError(
            "Pandera is required to construct a DataFrameSchema object. "
            "Install with: pip install 'pandera>=0.20.0'"
        )

    checks: List[Any] = [
        pa.Check(
            _MinRowsCheck(int(min_rows)),
            name="min_rows",
            error=f"Input dataset must contain at least {int(min_rows)} rows.",
        ),
        pa.Check(
            _check_min_one_column,
            name="min_columns",
            error="Input dataset must contain at least 1 feature column.",
        ),
        pa.Check(
            _MaxNullFractionCheck(float(max_null_fraction)),
            name="max_null_fraction",
            error=f"At least one feature exceeds {float(max_null_fraction):.0%} null values.",
        ),
        pa.Check(
            _check_no_duplicate_columns,
            name="no_duplicate_columns",
            error="Duplicate column names detected in input DataFrame.",
        ),
    ]
    if not allow_inf:
        checks.append(
            pa.Check(
                _check_no_inf_numeric_df,
                name="no_infinite_numeric",
                error="Infinite numeric values detected in input DataFrame.",
            )
        )
    return pa.DataFrameSchema(
        columns={},
        strict=False,
        coerce=False,
        checks=checks,
        name="raw_input",
    )


def build_target_schema(task: str = "classification") -> Any:
    """Build Pandera ``SeriesSchema`` validating target ``y`` (accepts any Series name)."""
    task_norm = str(task).strip().lower()
    if task_norm not in ("classification", "regression"):
        raise ValueError(f"Unsupported task {task!r}; expected 'classification' or 'regression'.")

    pa = get_pandera_module()
    if pa is None:
        raise ImportError(
            "Pandera is required to construct a SeriesSchema object. "
            "Install with: pip install 'pandera>=0.20.0'"
        )

    checks: List[Any] = [
        pa.Check(_check_series_no_nulls, name="target_no_nulls", error="Target y cannot contain nulls."),
        pa.Check(
            _check_series_min_two_unique,
            name="target_min_two_unique",
            error="Target y must have at least 2 unique values.",
        ),
    ]
    if task_norm == "regression":
        checks.append(
            pa.Check(
                _check_series_finite_numeric,
                name="target_finite_numeric",
                error="Regression target must be finite and numeric.",
            )
        )
    return pa.SeriesSchema(name=None, checks=checks, nullable=False)


# ---------------------------------------------------------------------------
# 2. Preprocessed Feature Matrix Schema
# ---------------------------------------------------------------------------


def build_processed_features_schema() -> Any:
    """Build Pandera ``DataFrameSchema`` for dense preprocessed feature matrices."""
    pa = get_pandera_module()
    if pa is None:
        raise ImportError(
            "Pandera is required to construct PROCESSED_FEATURES_SCHEMA. "
            "Install with: pip install 'pandera>=0.20.0'"
        )
    return pa.DataFrameSchema(
        columns={},
        strict=False,
        coerce=False,
        checks=[
            pa.Check(
                _check_min_one_column,
                name="processed_min_columns",
                error="Preprocessed feature matrix must have at least 1 feature column.",
            ),
            pa.Check(
                _check_df_no_nans,
                name="processed_no_nans",
                error="NaN values remain after preprocessing.",
            ),
            pa.Check(
                _check_df_all_numeric,
                name="processed_all_numeric",
                error="All preprocessed features must be numeric before model training.",
            ),
            pa.Check(
                _check_no_inf_numeric_df,
                name="processed_no_infs",
                error="Infinite values introduced during preprocessing.",
            ),
        ],
        name="processed_features",
    )


PROCESSED_FEATURES_SCHEMA: Optional[Any] = (
    build_processed_features_schema() if HAS_PANDERA else None
)


# ---------------------------------------------------------------------------
# 3. Strict Candidate Telemetry & Resource-Budget Ledger Schema
# ---------------------------------------------------------------------------


def build_candidate_ledger_schema(
    max_latency_ms_per_row: Optional[float] = None,
    max_peak_mem_mb: Optional[float] = None,
    max_train_time_s: Optional[float] = None,
) -> Any:
    """Build strict Pandera ``DataFrameSchema`` for ACDSO's internal evaluation ledger."""
    pa = get_pandera_module()
    if pa is None:
        raise ImportError(
            "Pandera is required to construct a candidate ledger schema. "
            "Install with: pip install 'pandera>=0.20.0'"
        )

    lat_checks: List[Any] = [
        pa.Check.ge(0.0, error="Latency must be non-negative."),
        pa.Check(_check_series_all_finite, name="latency_finite", error="Latency must be finite."),
    ]
    if max_latency_ms_per_row is not None:
        lat_checks.append(
            pa.Check.le(float(max_latency_ms_per_row), error="Latency exceeds budget.")
        )

    mem_checks: List[Any] = [
        pa.Check.ge(0.0, error="Peak memory must be non-negative."),
        pa.Check(_check_series_all_finite, name="peak_mem_finite", error="Peak memory must be finite."),
    ]
    if max_peak_mem_mb is not None:
        mem_checks.append(
            pa.Check.le(float(max_peak_mem_mb), error="Peak memory exceeds budget.")
        )

    time_checks: List[Any] = [
        pa.Check.ge(0.0, error="Training time must be non-negative."),
        pa.Check(_check_series_all_finite, name="train_time_finite", error="Training time must be finite."),
    ]
    if max_train_time_s is not None:
        time_checks.append(
            pa.Check.le(float(max_train_time_s), error="Training time exceeds budget.")
        )

    return pa.DataFrameSchema(
        columns={
            "model_name": pa.Column(str, nullable=False, unique=True),
            "cv_score": pa.Column(
                float,
                checks=[
                    pa.Check(_check_series_all_finite, name="cv_score_finite", error="CV score must be finite."),
                ],
                nullable=False,
                coerce=True,
            ),
            "latency_ms_per_row": pa.Column(float, checks=lat_checks, nullable=False, coerce=True),
            "peak_mem_mb": pa.Column(float, checks=mem_checks, nullable=False, coerce=True),
            "train_time_s": pa.Column(float, checks=time_checks, nullable=False, coerce=True),
            "is_pareto_optimal": pa.Column(bool, nullable=False, coerce=True),
            "promoted": pa.Column(bool, nullable=False, coerce=True),
        },
        strict=True,
        checks=[
            pa.Check(
                _check_at_most_one_promoted,
                name="at_most_one_promoted",
                error="At most one candidate model may be promoted to champion.",
            ),
            pa.Check(
                _check_promoted_on_pareto_frontier,
                name="promoted_on_pareto_frontier",
                error="Promoted model must lie on the Pareto frontier.",
            ),
        ],
        name="candidate_ledger",
    )


# ---------------------------------------------------------------------------
# 4. Prediction & Predict-Proba Output Contracts
# ---------------------------------------------------------------------------


def build_prediction_schema(n_rows: int, task: str = "classification") -> Any:
    """Build Pandera ``DataFrameSchema`` verifying prediction count and validity."""
    pa = get_pandera_module()
    if pa is None:
        raise ImportError(
            "Pandera is required to construct a prediction schema. "
            "Install with: pip install 'pandera>=0.20.0'"
        )
    task_norm = str(task).strip().lower()
    checks: List[Any] = [
        pa.Check(_ExactRowsCheck(int(n_rows)), name="row_count_match", error="Prediction row count mismatch."),
        pa.Check(_check_df_no_nans, name="predictions_no_nans", error="Predictions contain NaNs."),
    ]
    if task_norm == "regression":
        checks.append(
            pa.Check(
                _check_df_all_finite_numeric,
                name="predictions_finite",
                error="Regression predictions contain infinite or non-finite values.",
            )
        )
        return pa.DataFrameSchema(
            columns={"prediction": pa.Column(float, nullable=False, coerce=True)},
            strict=False,
            checks=checks,
            name="prediction_output_regression",
        )
    return pa.DataFrameSchema(
        columns={"prediction": pa.Column(nullable=False)},
        strict=False,
        checks=checks,
        name="prediction_output_classification",
    )


def build_predict_proba_schema(n_rows: int, n_classes: int) -> Any:
    """Build Pandera ``DataFrameSchema`` verifying probability bounds and simplex row sums."""
    pa = get_pandera_module()
    if pa is None:
        raise ImportError(
            "Pandera is required to construct a predict_proba schema. "
            "Install with: pip install 'pandera>=0.20.0'"
        )
    cols: Dict[str, Any] = {
        f"proba_{i}": pa.Column(
            float,
            checks=[
                pa.Check.ge(-1e-7, error="Predicted probability < 0."),
                pa.Check.le(1.0 + 1e-7, error="Predicted probability > 1."),
            ],
            nullable=False,
            coerce=True,
        )
        for i in range(int(n_classes))
    }
    return pa.DataFrameSchema(
        columns=cols,
        strict=True,
        checks=[
            pa.Check(_ExactRowsCheck(int(n_rows)), name="proba_row_count", error="predict_proba row count mismatch."),
            pa.Check(_check_proba_simplex_rows, name="proba_simplex_sum", error="predict_proba rows must sum to 1."),
        ],
        name="predict_proba_output",
    )


# ---------------------------------------------------------------------------
# 5. Typed Pydantic-Style DataFrameModel Classes (when Pandera is installed)
# ---------------------------------------------------------------------------

_pa_mod = get_pandera_module()
if _pa_mod is not None and hasattr(_pa_mod, "DataFrameModel"):
    _pa_rt: Any = _pa_mod
    from pandera.typing import Series as PanderaSeries

    class CandidateLedgerModel(_pa_rt.DataFrameModel):  # type: ignore[misc]
        """Typed Pandera DataFrameModel for ACDSO's strict candidate promotion ledger."""

        model_name: PanderaSeries[str] = _pa_rt.Field(unique=True, nullable=False)
        cv_score: PanderaSeries[float] = _pa_rt.Field(nullable=False, coerce=True)
        latency_ms_per_row: PanderaSeries[float] = _pa_rt.Field(ge=0.0, nullable=False, coerce=True)
        peak_mem_mb: PanderaSeries[float] = _pa_rt.Field(ge=0.0, nullable=False, coerce=True)
        train_time_s: PanderaSeries[float] = _pa_rt.Field(ge=0.0, nullable=False, coerce=True)
        is_pareto_optimal: PanderaSeries[bool] = _pa_rt.Field(nullable=False, coerce=True)
        promoted: PanderaSeries[bool] = _pa_rt.Field(nullable=False, coerce=True)

        class Config:
            strict = True
            coerce = True

        @_pa_rt.dataframe_check  # type: ignore[untyped-decorator]
        def _at_most_one_champion(cls, df: pd.DataFrame) -> bool:  # noqa: N805
            return _check_at_most_one_promoted(df)

        @_pa_rt.dataframe_check  # type: ignore[untyped-decorator]
        def _champion_is_pareto(cls, df: pd.DataFrame) -> bool:  # noqa: N805
            return _check_promoted_on_pareto_frontier(df)

    class PredictionOutputModel(_pa_rt.DataFrameModel):  # type: ignore[misc]
        """Typed Pandera DataFrameModel for single-target regression prediction outputs."""

        prediction: PanderaSeries[float] = _pa_rt.Field(nullable=False, coerce=True)

        class Config:
            strict = False
            coerce = True

        @_pa_rt.dataframe_check  # type: ignore[untyped-decorator]
        def _finite_predictions(cls, df: pd.DataFrame) -> bool:  # noqa: N805
            return _check_df_all_finite_numeric(df)
else:

    class CandidateLedgerModel:  # type: ignore[no-redef]
        """Fallback validator interface when Pandera is not installed."""

        @classmethod
        def validate(cls, df: pd.DataFrame, lazy: bool = True) -> pd.DataFrame:
            res = validate_candidate_ledger(df, lazy=lazy, raise_on_error=True)
            assert res.passed
            return df

    class PredictionOutputModel:  # type: ignore[no-redef]
        """Fallback validator interface when Pandera is not installed."""

        @classmethod
        def validate(cls, df: pd.DataFrame, lazy: bool = True) -> pd.DataFrame:
            res = validate_predictions(
                df["prediction"],
                n_rows=len(df),
                task="regression",
                lazy=lazy,
                raise_on_error=True,
            )
            assert res.passed
            return df


# ---------------------------------------------------------------------------
# 6. Picklable Inferred Training-Time Drift Schema
# ---------------------------------------------------------------------------


@dataclass
class InferredInputSchema:
    """Picklable training-time column & dtype schema used for inference drift checks.

    Uses ``pandera.infer_schema`` when Pandera is installed—stripping brittle
    ``[min, max]`` range checks so legitimate test-time extrapolation or
    imputable nulls do not cause spurious crashes while missing/extra columns
    and incompatible dtypes are caught immediately.
    """

    columns: List[str]
    dtype_families: Dict[str, str]
    nullable_columns: Dict[str, bool]
    allow_test_nulls: bool = True
    strict_columns: bool = True
    backend: SchemaBackend = "acdso.contracts"
    pandera_yaml: Optional[str] = None

    @classmethod
    def from_training_data(
        cls,
        X: Any,
        *,
        allow_test_nulls: bool = True,
        strict_columns: bool = True,
    ) -> "InferredInputSchema":
        """Infer a picklable drift schema from training feature input ``X``."""
        df = coerce_input_to_dataframe(X)
        cols = [str(c) for c in df.columns]
        # Handle duplicate columns deterministically by keeping first occurrence dtype
        families: Dict[str, str] = {}
        nullables: Dict[str, bool] = {}
        for idx, col_name in enumerate(cols):
            if col_name in families:
                continue
            s = df.iloc[:, idx]
            families[col_name] = _canonical_dtype_family(s.dtype)
            nullables[col_name] = bool(allow_test_nulls or s.isna().any())

        pa = get_pandera_module()
        pa_yaml: Optional[str] = None
        backend: SchemaBackend = "acdso.contracts"
        if pa is not None and not df.columns.duplicated().any() and df.shape[1] > 0:
            try:
                inferred = pa.infer_schema(df)
                # Strip brittle training [min, max] checks while keeping column + dtype schema
                clean_cols: Dict[str, Any] = {}
                for cname, col_obj in inferred.columns.items():
                    cname_s = str(cname)
                    clean_cols[cname_s] = pa.Column(
                        dtype=col_obj.dtype,
                        nullable=bool(allow_test_nulls or col_obj.nullable),
                        required=True,
                        checks=None,
                    )
                drift_schema = pa.DataFrameSchema(
                    columns=clean_cols,
                    strict=bool(strict_columns),
                    coerce=False,
                    name="inferred_inference_drift",
                )
                to_yaml = getattr(drift_schema, "to_yaml", None)
                if callable(to_yaml):
                    pa_yaml = str(to_yaml())
                backend = "pandera"
            except Exception:
                pa_yaml = None
                backend = "acdso.contracts"

        return cls(
            columns=list(families.keys()),
            dtype_families=families,
            nullable_columns=nullables,
            allow_test_nulls=bool(allow_test_nulls),
            strict_columns=bool(strict_columns),
            backend=backend,
            pandera_yaml=pa_yaml,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "columns": list(self.columns),
            "dtype_families": dict(self.dtype_families),
            "nullable_columns": dict(self.nullable_columns),
            "allow_test_nulls": bool(self.allow_test_nulls),
            "strict_columns": bool(self.strict_columns),
            "backend": str(self.backend),
        }

    def validate(
        self,
        X: Any,
        *,
        lazy: bool = True,
        raise_on_error: bool = False,
    ) -> SchemaBoundaryResult:
        """Validate inference input ``X`` against training columns and dtype families."""
        is_raw_df = isinstance(X, pd.DataFrame)
        df = coerce_input_to_dataframe(X, column_names=self.columns if not is_raw_df else None)
        n_rows, n_cols = int(df.shape[0]), int(df.shape[1])

        failure_cases: List[Dict[str, Any]] = []
        actual_cols = [str(c) for c in df.columns]
        expected_set = set(self.columns)
        actual_set = set(actual_cols)

        missing = [c for c in self.columns if c not in actual_set]
        for c in missing:
            failure_cases.append(
                {
                    "schema_context": "DataFrameSchema",
                    "column": c,
                    "check": "column_in_dataframe",
                    "failure_case": f"Missing training feature column '{c}'",
                }
            )

        if self.strict_columns:
            extra = [c for c in actual_cols if c not in expected_set]
            for c in extra:
                failure_cases.append(
                    {
                        "schema_context": "DataFrameSchema",
                        "column": c,
                        "check": "column_in_schema",
                        "failure_case": f"Unexpected feature column '{c}' not seen at fit()",
                    }
                )

        if df.columns.duplicated().any():
            failure_cases.append(
                {
                    "schema_context": "DataFrameSchema",
                    "column": None,
                    "check": "no_duplicate_columns",
                    "failure_case": "Duplicate column names in inference DataFrame",
                }
            )

        for c in self.columns:
            if c not in actual_set:
                continue
            col_obj = df[c]
            s = col_obj.iloc[:, 0] if isinstance(col_obj, pd.DataFrame) else col_obj
            actual_fam = _canonical_dtype_family(s.dtype)
            exp_fam = self.dtype_families.get(c, "any")
            if not _dtypes_compatible(exp_fam, actual_fam):
                failure_cases.append(
                    {
                        "schema_context": "Column",
                        "column": c,
                        "check": f"dtype_compatible('{exp_fam}')",
                        "failure_case": f"Expected dtype family '{exp_fam}', got '{actual_fam}' ({s.dtype})",
                    }
                )
            if not self.nullable_columns.get(c, True) and int(s.isna().sum()) > 0:
                failure_cases.append(
                    {
                        "schema_context": "Column",
                        "column": c,
                        "check": "not_nullable",
                        "failure_case": f"Found {int(s.isna().sum())} unexpected null(s) in '{c}'",
                    }
                )

        # Also run Pandera column-level check when available and compatible (records backend truthfully)
        pa = get_pandera_module()
        active_backend: SchemaBackend = "pandera" if pa is not None else "acdso.contracts"
        if pa is not None and not failure_cases and not df.columns.duplicated().any():
            pa_cols: Dict[str, Any] = {
                c: pa.Column(
                    nullable=bool(self.nullable_columns.get(c, True)),
                    required=True,
                )
                for c in self.columns
            }
            pa_schema = pa.DataFrameSchema(
                columns=pa_cols,
                strict=bool(self.strict_columns),
                coerce=False,
                name="inference_drift",
            )
            try:
                pa_schema.validate(df, lazy=lazy)
            except Exception as exc:
                failure_cases.extend(extract_schema_failure_cases(exc))

        passed = len(failure_cases) == 0
        summary = (
            None
            if passed
            else "; ".join(
                f"{fc.get('column') or 'dataframe'}: {fc.get('check')}" for fc in failure_cases[:5]
            )
        )
        result = SchemaBoundaryResult(
            boundary="inference_input_drift",
            passed=passed,
            backend=active_backend,
            n_rows=n_rows,
            n_cols=n_cols,
            n_violations=len(failure_cases),
            failure_cases=failure_cases,
            error_summary=summary,
            metadata={"expected_columns": len(self.columns)},
        )
        if raise_on_error and not result.passed:
            raise SchemaBoundaryError(result)
        return result


# ---------------------------------------------------------------------------
# 7. Unified High-Level Boundary Validators (Pandera + Zero-Mock Native Fallback)
# ---------------------------------------------------------------------------


def _run_pandera_schema(
    schema: Any,
    data: Any,
    *,
    boundary: str,
    n_rows: int,
    n_cols: int,
    lazy: bool = True,
    raise_on_error: bool = False,
    metadata: Optional[Dict[str, Any]] = None,
) -> SchemaBoundaryResult:
    try:
        schema.validate(data, lazy=lazy)
        return SchemaBoundaryResult(
            boundary=boundary,
            passed=True,
            backend="pandera",
            n_rows=n_rows,
            n_cols=n_cols,
            n_violations=0,
            failure_cases=[],
            error_summary=None,
            metadata=dict(metadata or {}),
        )
    except Exception as exc:
        cases = extract_schema_failure_cases(exc)
        summary = "; ".join(
            str(fc.get("check") or fc.get("failure_case") or "violation") for fc in cases[:5]
        ) or str(exc)
        res = SchemaBoundaryResult(
            boundary=boundary,
            passed=False,
            backend="pandera",
            n_rows=n_rows,
            n_cols=n_cols,
            n_violations=max(1, len(cases)),
            failure_cases=cases,
            error_summary=summary,
            metadata=dict(metadata or {}),
        )
        if raise_on_error:
            raise SchemaBoundaryError(res) from exc
        return res


def validate_raw_input(
    X: Any,
    *,
    max_null_fraction: float = 0.20,
    min_rows: int = 20,
    allow_inf: bool = False,
    lazy: bool = True,
    raise_on_error: bool = False,
) -> SchemaBoundaryResult:
    """Validate raw input features ``X`` at Boundary 1 using Pandera (or native fallback)."""
    df = coerce_input_to_dataframe(X)
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    pa = get_pandera_module()
    if pa is not None:
        schema = build_raw_input_schema(
            max_null_fraction=max_null_fraction,
            min_rows=min_rows,
            allow_inf=allow_inf,
        )
        return _run_pandera_schema(
            schema,
            df,
            boundary="raw_input",
            n_rows=n_rows,
            n_cols=n_cols,
            lazy=lazy,
            raise_on_error=raise_on_error,
            metadata={"max_null_fraction": float(max_null_fraction), "min_rows": int(min_rows)},
        )

    cases: List[Dict[str, Any]] = []
    if n_rows < int(min_rows):
        cases.append(
            {
                "schema_context": "DataFrameSchema",
                "column": None,
                "check": "min_rows",
                "failure_case": f"n_rows={n_rows} < min_rows={int(min_rows)}",
            }
        )
    if n_cols < 1:
        cases.append(
            {
                "schema_context": "DataFrameSchema",
                "column": None,
                "check": "min_columns",
                "failure_case": "0 columns",
            }
        )
    if not _MaxNullFractionCheck(float(max_null_fraction))(df):
        cases.append(
            {
                "schema_context": "DataFrameSchema",
                "column": None,
                "check": "max_null_fraction",
                "failure_case": f"max null fraction exceeds {float(max_null_fraction):.2%}",
            }
        )
    if not _check_no_duplicate_columns(df):
        cases.append(
            {
                "schema_context": "DataFrameSchema",
                "column": None,
                "check": "no_duplicate_columns",
                "failure_case": "Duplicate columns detected",
            }
        )
    if not allow_inf and not _check_no_inf_numeric_df(df):
        cases.append(
            {
                "schema_context": "DataFrameSchema",
                "column": None,
                "check": "no_infinite_numeric",
                "failure_case": "Infinite numeric values detected",
            }
        )
    passed = len(cases) == 0
    res = SchemaBoundaryResult(
        boundary="raw_input",
        passed=passed,
        backend="acdso.contracts",
        n_rows=n_rows,
        n_cols=n_cols,
        n_violations=len(cases),
        failure_cases=cases,
        error_summary=None if passed else "; ".join(str(c["check"]) for c in cases),
        metadata={"max_null_fraction": float(max_null_fraction), "min_rows": int(min_rows)},
    )
    if raise_on_error and not res.passed:
        raise SchemaBoundaryError(res)
    return res


def validate_target(
    y: Any,
    *,
    task: str = "classification",
    lazy: bool = True,
    raise_on_error: bool = False,
) -> SchemaBoundaryResult:
    """Validate target vector ``y`` at Boundary 1 using Pandera (or native fallback)."""
    s = coerce_target_to_series(y)
    n_rows = int(len(s))
    task_norm = str(task).strip().lower()
    pa = get_pandera_module()
    if pa is not None:
        schema = build_target_schema(task=task_norm)
        return _run_pandera_schema(
            schema,
            s,
            boundary="raw_target",
            n_rows=n_rows,
            n_cols=1,
            lazy=lazy,
            raise_on_error=raise_on_error,
            metadata={"task": task_norm, "target_name": str(s.name) if s.name is not None else None},
        )

    cases: List[Dict[str, Any]] = []
    if not _check_series_no_nulls(s):
        cases.append(
            {
                "schema_context": "SeriesSchema",
                "column": str(s.name) if s.name is not None else "target",
                "check": "target_no_nulls",
                "failure_case": f"{int(s.isna().sum())} null value(s)",
            }
        )
    if not _check_series_min_two_unique(s):
        cases.append(
            {
                "schema_context": "SeriesSchema",
                "column": str(s.name) if s.name is not None else "target",
                "check": "target_min_two_unique",
                "failure_case": f"nunique={int(s.nunique(dropna=True))}",
            }
        )
    if task_norm == "regression" and not _check_series_finite_numeric(s):
        cases.append(
            {
                "schema_context": "SeriesSchema",
                "column": str(s.name) if s.name is not None else "target",
                "check": "target_finite_numeric",
                "failure_case": "Non-numeric or non-finite regression target",
            }
        )
    passed = len(cases) == 0
    res = SchemaBoundaryResult(
        boundary="raw_target",
        passed=passed,
        backend="acdso.contracts",
        n_rows=n_rows,
        n_cols=1,
        n_violations=len(cases),
        failure_cases=cases,
        error_summary=None if passed else "; ".join(str(c["check"]) for c in cases),
        metadata={"task": task_norm},
    )
    if raise_on_error and not res.passed:
        raise SchemaBoundaryError(res)
    return res


def validate_processed_features(
    X_proc: Any,
    *,
    boundary: str = "processed_features",
    lazy: bool = True,
    raise_on_error: bool = False,
) -> SchemaBoundaryResult:
    """Validate post-preprocessing feature matrix (sparse zero-copy or dense Pandera)."""
    if _is_sparse_matrix(X_proc):
        n_rows, n_cols = int(X_proc.shape[0]), int(X_proc.shape[1])
        data_arr = np.asarray(X_proc.data)
        cases: List[Dict[str, Any]] = []
        if n_cols < 1:
            cases.append(
                {
                    "schema_context": "SparseMatrix",
                    "column": None,
                    "check": "processed_min_columns",
                    "failure_case": "0 feature columns",
                }
            )
        if not np.issubdtype(data_arr.dtype, np.number) and not np.issubdtype(data_arr.dtype, np.bool_):
            cases.append(
                {
                    "schema_context": "SparseMatrix",
                    "column": None,
                    "check": "processed_all_numeric",
                    "failure_case": f"Non-numeric sparse dtype {data_arr.dtype}",
                }
            )
        else:
            f_data = data_arr.astype(np.float64, copy=False)
            n_nan = int(np.isnan(f_data).sum())
            n_inf = int(np.isinf(f_data).sum())
            if n_nan > 0:
                cases.append(
                    {
                        "schema_context": "SparseMatrix",
                        "column": None,
                        "check": "processed_no_nans",
                        "failure_case": f"{n_nan} NaN entries in sparse matrix",
                    }
                )
            if n_inf > 0:
                cases.append(
                    {
                        "schema_context": "SparseMatrix",
                        "column": None,
                        "check": "processed_no_infs",
                        "failure_case": f"{n_inf} Inf entries in sparse matrix",
                    }
                )
        passed = len(cases) == 0
        res = SchemaBoundaryResult(
            boundary=boundary,
            passed=passed,
            backend="acdso.contracts",
            n_rows=n_rows,
            n_cols=n_cols,
            n_violations=len(cases),
            failure_cases=cases,
            error_summary=None if passed else "; ".join(str(c["check"]) for c in cases),
            metadata={"matrix_format": "scipy_sparse", "nnz": int(data_arr.size)},
        )
        if raise_on_error and not res.passed:
            raise SchemaBoundaryError(res)
        return res

    df = coerce_input_to_dataframe(X_proc)
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    pa = get_pandera_module()
    if pa is not None:
        schema = PROCESSED_FEATURES_SCHEMA or build_processed_features_schema()
        return _run_pandera_schema(
            schema,
            df,
            boundary=boundary,
            n_rows=n_rows,
            n_cols=n_cols,
            lazy=lazy,
            raise_on_error=raise_on_error,
            metadata={"matrix_format": "dense"},
        )

    cases_d: List[Dict[str, Any]] = []
    if not _check_min_one_column(df):
        cases_d.append({"schema_context": "DataFrameSchema", "column": None, "check": "processed_min_columns", "failure_case": "0 columns"})
    if not _check_df_no_nans(df):
        cases_d.append({"schema_context": "DataFrameSchema", "column": None, "check": "processed_no_nans", "failure_case": "NaNs remain"})
    if not _check_df_all_numeric(df):
        cases_d.append({"schema_context": "DataFrameSchema", "column": None, "check": "processed_all_numeric", "failure_case": "Non-numeric column"})
    if not _check_no_inf_numeric_df(df):
        cases_d.append({"schema_context": "DataFrameSchema", "column": None, "check": "processed_no_infs", "failure_case": "Inf values remain"})
    passed_d = len(cases_d) == 0
    res_d = SchemaBoundaryResult(
        boundary=boundary,
        passed=passed_d,
        backend="acdso.contracts",
        n_rows=n_rows,
        n_cols=n_cols,
        n_violations=len(cases_d),
        failure_cases=cases_d,
        error_summary=None if passed_d else "; ".join(str(c["check"]) for c in cases_d),
        metadata={"matrix_format": "dense"},
    )
    if raise_on_error and not res_d.passed:
        raise SchemaBoundaryError(res_d)
    return res_d


def build_candidate_ledger_dataframe(
    results: Sequence[Any],
    pareto_front_results: Sequence[Any],
    selected_result: Optional[Any],
) -> pd.DataFrame:
    """Build the canonical 7-column candidate evaluation & promotion ledger DataFrame."""
    pareto_names = {str(getattr(r, "name", "")) for r in pareto_front_results}
    selected_name = str(getattr(selected_result, "name", "")) if selected_result is not None else None
    rows: List[Dict[str, Any]] = []
    seen_names: Dict[str, int] = {}
    for r in results:
        base_name = str(getattr(r, "name", "unknown"))
        count = seen_names.get(base_name, 0)
        seen_names[base_name] = count + 1
        model_name = base_name if count == 0 else f"{base_name}__{count}"
        rows.append(
            {
                "model_name": model_name,
                "cv_score": float(getattr(r, "metric", float("nan"))),
                "latency_ms_per_row": float(getattr(r, "latency_ms_per_row", 0.0)),
                "peak_mem_mb": float(getattr(r, "peak_mem_mb", 0.0)),
                "train_time_s": float(getattr(r, "train_time_s", 0.0)),
                "is_pareto_optimal": bool(base_name in pareto_names),
                "promoted": bool(selected_name is not None and base_name == selected_name and count == 0),
            }
        )
    if not rows:
        return pd.DataFrame(
            {
                "model_name": pd.Series(dtype="object"),
                "cv_score": pd.Series(dtype="float64"),
                "latency_ms_per_row": pd.Series(dtype="float64"),
                "peak_mem_mb": pd.Series(dtype="float64"),
                "train_time_s": pd.Series(dtype="float64"),
                "is_pareto_optimal": pd.Series(dtype="bool"),
                "promoted": pd.Series(dtype="bool"),
            }
        )
    return pd.DataFrame(rows)


def validate_candidate_ledger(
    ledger_df: pd.DataFrame,
    *,
    max_latency_ms_per_row: Optional[float] = None,
    max_peak_mem_mb: Optional[float] = None,
    max_train_time_s: Optional[float] = None,
    lazy: bool = True,
    raise_on_error: bool = False,
) -> SchemaBoundaryResult:
    """Validate ACDSO's strict candidate evaluation & promotion ledger."""
    n_rows, n_cols = int(ledger_df.shape[0]), int(ledger_df.shape[1])
    pa = get_pandera_module()
    if pa is not None:
        schema = build_candidate_ledger_schema(
            max_latency_ms_per_row=max_latency_ms_per_row,
            max_peak_mem_mb=max_peak_mem_mb,
            max_train_time_s=max_train_time_s,
        )
        return _run_pandera_schema(
            schema,
            ledger_df,
            boundary="candidate_ledger",
            n_rows=n_rows,
            n_cols=n_cols,
            lazy=lazy,
            raise_on_error=raise_on_error,
            metadata={
                "max_latency_ms_per_row": max_latency_ms_per_row,
                "max_peak_mem_mb": max_peak_mem_mb,
                "max_train_time_s": max_train_time_s,
            },
        )

    expected_cols = [
        "model_name",
        "cv_score",
        "latency_ms_per_row",
        "peak_mem_mb",
        "train_time_s",
        "is_pareto_optimal",
        "promoted",
    ]
    cases: List[Dict[str, Any]] = []
    if set(ledger_df.columns) != set(expected_cols):
        cases.append(
            {
                "schema_context": "DataFrameSchema",
                "column": None,
                "check": "strict_columns",
                "failure_case": f"Columns {list(ledger_df.columns)} != {expected_cols}",
            }
        )
    else:
        mn_col = cast(pd.Series, ledger_df["model_name"])
        if bool(mn_col.isna().any()) or bool(mn_col.duplicated().any()):
            cases.append({"schema_context": "Column", "column": "model_name", "check": "unique_not_null", "failure_case": "Duplicate or null model_name"})
        if not _check_series_all_finite(cast(pd.Series, ledger_df["cv_score"])):
            cases.append({"schema_context": "Column", "column": "cv_score", "check": "cv_score_finite", "failure_case": "Non-finite cv_score"})
        for cname, cap in (
            ("latency_ms_per_row", max_latency_ms_per_row),
            ("peak_mem_mb", max_peak_mem_mb),
            ("train_time_s", max_train_time_s),
        ):
            arr = ledger_df[cname].to_numpy(dtype=np.float64, na_value=np.nan)
            if not bool(np.all(np.isfinite(arr))) or bool(np.any(arr < 0.0)):
                cases.append({"schema_context": "Column", "column": cname, "check": "ge(0.0)", "failure_case": f"Negative or non-finite {cname}"})
            if cap is not None and bool(np.any(arr > float(cap))):
                cases.append({"schema_context": "Column", "column": cname, "check": f"le({cap})", "failure_case": f"{cname} exceeds budget {cap}"})
        if not _check_at_most_one_promoted(ledger_df):
            cases.append({"schema_context": "DataFrameSchema", "column": "promoted", "check": "at_most_one_promoted", "failure_case": "More than 1 promoted model"})
        if not _check_promoted_on_pareto_frontier(ledger_df):
            cases.append({"schema_context": "DataFrameSchema", "column": "promoted", "check": "promoted_on_pareto_frontier", "failure_case": "Promoted model not Pareto-optimal"})

    passed = len(cases) == 0
    res = SchemaBoundaryResult(
        boundary="candidate_ledger",
        passed=passed,
        backend="acdso.contracts",
        n_rows=n_rows,
        n_cols=n_cols,
        n_violations=len(cases),
        failure_cases=cases,
        error_summary=None if passed else "; ".join(str(c["check"]) for c in cases),
    )
    if raise_on_error and not res.passed:
        raise SchemaBoundaryError(res)
    return res


def validate_predictions(
    preds: Any,
    *,
    n_rows: int,
    task: str = "classification",
    lazy: bool = True,
    raise_on_error: bool = False,
) -> SchemaBoundaryResult:
    """Validate prediction output array/Series against row-count and validity contracts."""
    arr = np.asarray(preds).ravel()
    pred_df = pd.DataFrame({"prediction": arr})
    pa = get_pandera_module()
    if pa is not None:
        schema = build_prediction_schema(int(n_rows), task=task)
        return _run_pandera_schema(
            schema,
            pred_df,
            boundary="prediction_output",
            n_rows=int(len(pred_df)),
            n_cols=1,
            lazy=lazy,
            raise_on_error=raise_on_error,
            metadata={"expected_rows": int(n_rows), "task": str(task)},
        )

    cases: List[Dict[str, Any]] = []
    if len(pred_df) != int(n_rows):
        cases.append({"schema_context": "DataFrameSchema", "column": "prediction", "check": "row_count_match", "failure_case": f"{len(pred_df)} != {int(n_rows)}"})
    if not _check_df_no_nans(pred_df):
        cases.append({"schema_context": "DataFrameSchema", "column": "prediction", "check": "predictions_no_nans", "failure_case": "NaN predictions"})
    if str(task).strip().lower() == "regression" and not _check_df_all_finite_numeric(pred_df):
        cases.append({"schema_context": "DataFrameSchema", "column": "prediction", "check": "predictions_finite", "failure_case": "Non-finite regression predictions"})
    passed = len(cases) == 0
    res = SchemaBoundaryResult(
        boundary="prediction_output",
        passed=passed,
        backend="acdso.contracts",
        n_rows=int(len(pred_df)),
        n_cols=1,
        n_violations=len(cases),
        failure_cases=cases,
        error_summary=None if passed else "; ".join(str(c["check"]) for c in cases),
        metadata={"expected_rows": int(n_rows), "task": str(task)},
    )
    if raise_on_error and not res.passed:
        raise SchemaBoundaryError(res)
    return res


def validate_predict_proba(
    proba: Any,
    *,
    n_rows: int,
    n_classes: Optional[int] = None,
    lazy: bool = True,
    raise_on_error: bool = False,
) -> SchemaBoundaryResult:
    """Validate ``predict_proba`` matrix for row parity, ``[0, 1]`` bounds, and simplex sum."""
    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    k = int(n_classes) if n_classes is not None else int(arr.shape[1])
    proba_df = pd.DataFrame(arr, columns=pd.Index([f"proba_{i}" for i in range(int(arr.shape[1]))]))

    pa = get_pandera_module()
    if pa is not None:
        schema = build_predict_proba_schema(int(n_rows), k)
        return _run_pandera_schema(
            schema,
            proba_df,
            boundary="predict_proba_output",
            n_rows=int(proba_df.shape[0]),
            n_cols=int(proba_df.shape[1]),
            lazy=lazy,
            raise_on_error=raise_on_error,
            metadata={"expected_rows": int(n_rows), "expected_classes": k},
        )

    cases: List[Dict[str, Any]] = []
    if int(proba_df.shape[0]) != int(n_rows):
        cases.append({"schema_context": "DataFrameSchema", "column": None, "check": "proba_row_count", "failure_case": f"{proba_df.shape[0]} != {int(n_rows)}"})
    if int(proba_df.shape[1]) != k:
        cases.append({"schema_context": "DataFrameSchema", "column": None, "check": "proba_class_count", "failure_case": f"{proba_df.shape[1]} != {k}"})
    if not _check_proba_simplex_rows(proba_df):
        cases.append({"schema_context": "DataFrameSchema", "column": None, "check": "proba_simplex_sum", "failure_case": "Probabilities outside [0, 1] or row sums != 1"})
    passed = len(cases) == 0
    res = SchemaBoundaryResult(
        boundary="predict_proba_output",
        passed=passed,
        backend="acdso.contracts",
        n_rows=int(proba_df.shape[0]),
        n_cols=int(proba_df.shape[1]),
        n_violations=len(cases),
        failure_cases=cases,
        error_summary=None if passed else "; ".join(str(c["check"]) for c in cases),
        metadata={"expected_rows": int(n_rows), "expected_classes": k},
    )
    if raise_on_error and not res.passed:
        raise SchemaBoundaryError(res)
    return res


__all__ = [
    "HAS_PANDERA",
    "VALID_SCHEMA_MODES",
    "SchemaBackend",
    "SchemaMode",
    "SchemaBoundaryResult",
    "SchemaBoundaryError",
    "InferredInputSchema",
    "CandidateLedgerModel",
    "PredictionOutputModel",
    "PROCESSED_FEATURES_SCHEMA",
    "get_pandera_module",
    "get_pandera_version",
    "coerce_input_to_dataframe",
    "coerce_target_to_series",
    "extract_schema_failure_cases",
    "build_raw_input_schema",
    "build_target_schema",
    "build_processed_features_schema",
    "build_candidate_ledger_schema",
    "build_prediction_schema",
    "build_predict_proba_schema",
    "build_candidate_ledger_dataframe",
    "validate_raw_input",
    "validate_target",
    "validate_processed_features",
    "validate_candidate_ledger",
    "validate_predictions",
    "validate_predict_proba",
]
