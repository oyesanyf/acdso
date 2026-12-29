"""Pure picklable dataframe and column schema contracts for ACDSO."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

VALID_COLUMN_DTYPES = frozenset(
    {
        "any",
        "numeric",
        "int",
        "float",
        "bool",
        "string",
        "categorical",
        "datetime",
    }
)

_DTYPE_ALIASES: Dict[str, str] = {
    "any": "any",
    "numeric": "numeric",
    "number": "numeric",
    "int": "int",
    "int32": "int",
    "int64": "int",
    "integer": "int",
    "float": "float",
    "float32": "float",
    "float64": "float",
    "double": "float",
    "bool": "bool",
    "boolean": "bool",
    "string": "string",
    "str": "string",
    "utf8": "string",
    "categorical": "categorical",
    "category": "categorical",
    "datetime": "datetime",
    "datetime64": "datetime",
    "datetime_epoch": "datetime",
}


def normalize_column_dtype(dtype: str) -> str:
    """Normalize a column dtype specification to a canonical contract family."""
    key = str(dtype).strip().lower()
    canonical = _DTYPE_ALIASES.get(key)
    if canonical is None or canonical not in VALID_COLUMN_DTYPES:
        raise ValueError(
            f"Unsupported column dtype {dtype!r}. Expected one of {sorted(VALID_COLUMN_DTYPES)}."
        )
    return canonical


def _validate_finite_range(
    rng: Optional[Tuple[float, float]], label: str
) -> Optional[Tuple[float, float]]:
    if rng is None:
        return None
    if len(rng) != 2:
        raise ValueError(f"{label} must be a (min, max) 2-tuple, got {rng!r}.")
    lo = float(rng[0])
    hi = float(rng[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"{label} bounds must be finite, got {rng!r}.")
    if lo > hi:
        raise ValueError(f"{label} lower bound {lo} cannot exceed upper bound {hi}.")
    return (lo, hi)


def infer_series_contract_dtype(series: pd.Series) -> str:
    """Infer canonical contract dtype from a pandas Series (pandas 1.3 through 3.1+)."""
    dtype = series.dtype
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
    if isinstance(dtype, pd.StringDtype):
        return "string"
    if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
        clean = series.dropna()
        if len(clean) == 0:
            return "string" if pd.api.types.is_string_dtype(dtype) else "any"
        if all(isinstance(v, str) for v in clean.tolist()):
            return "string"
    return "any"


@dataclass
class ColumnContract:
    """Declarative schema and statistical distribution contract for a single column."""

    name: str
    dtype: str = "any"
    required: bool = True
    nullable: bool = True
    max_missing_ratio: Optional[float] = None
    allow_inf: bool = False
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    allowed_values: Optional[List[Any]] = None
    regex: Optional[str] = None
    unique: bool = False
    mean_range: Optional[Tuple[float, float]] = None
    std_range: Optional[Tuple[float, float]] = None
    quantile_bounds: Optional[Dict[float, Tuple[float, float]]] = None
    reference_values: Optional[List[float]] = None
    ks_alpha: Optional[float] = None
    max_psi: Optional[float] = None
    max_js_divergence: Optional[float] = None
    n_bins: int = 10

    def __post_init__(self) -> None:
        self.name = str(self.name)
        self.dtype = normalize_column_dtype(self.dtype)
        self.required = bool(self.required)
        self.nullable = bool(self.nullable)
        self.allow_inf = bool(self.allow_inf)
        self.unique = bool(self.unique)

        if self.max_missing_ratio is not None:
            ratio = float(self.max_missing_ratio)
            if not math.isfinite(ratio) or ratio < 0.0 or ratio > 1.0:
                raise ValueError(
                    f"max_missing_ratio must be in [0.0, 1.0], got {self.max_missing_ratio!r}."
                )
            self.max_missing_ratio = ratio

        if self.min_value is not None:
            self.min_value = float(self.min_value)
            if not math.isfinite(self.min_value):
                raise ValueError(f"min_value must be finite, got {self.min_value!r}.")
        if self.max_value is not None:
            self.max_value = float(self.max_value)
            if not math.isfinite(self.max_value):
                raise ValueError(f"max_value must be finite, got {self.max_value!r}.")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(
                f"min_value ({self.min_value}) cannot exceed max_value ({self.max_value})."
            )

        if self.allowed_values is not None:
            self.allowed_values = list(self.allowed_values)

        if self.regex is not None:
            self.regex = str(self.regex)
            re.compile(self.regex)

        self.mean_range = _validate_finite_range(self.mean_range, "mean_range")
        self.std_range = _validate_finite_range(self.std_range, "std_range")
        if self.std_range is not None and self.std_range[0] < 0.0:
            raise ValueError(f"std_range lower bound must be >= 0, got {self.std_range!r}.")

        if self.quantile_bounds is not None:
            normalized_q: Dict[float, Tuple[float, float]] = {}
            for q_raw, bounds in self.quantile_bounds.items():
                q_val = float(q_raw)
                if not math.isfinite(q_val) or q_val < 0.0 or q_val > 1.0:
                    raise ValueError(f"Quantile key must be in [0.0, 1.0], got {q_raw!r}.")
                validated = _validate_finite_range(bounds, f"quantile_bounds[{q_val}]")
                assert validated is not None
                normalized_q[q_val] = validated
            self.quantile_bounds = normalized_q

        if self.reference_values is not None:
            refs: List[float] = []
            for v in self.reference_values:
                fv = float(v)
                if math.isfinite(fv):
                    refs.append(fv)
            self.reference_values = refs

        if self.ks_alpha is not None:
            alpha = float(self.ks_alpha)
            if not math.isfinite(alpha) or alpha <= 0.0 or alpha >= 1.0:
                raise ValueError(f"ks_alpha must be in (0.0, 1.0), got {self.ks_alpha!r}.")
            self.ks_alpha = alpha

        if self.max_psi is not None:
            psi = float(self.max_psi)
            if not math.isfinite(psi) or psi < 0.0:
                raise ValueError(f"max_psi must be finite and >= 0, got {self.max_psi!r}.")
            self.max_psi = psi

        if self.max_js_divergence is not None:
            jsd = float(self.max_js_divergence)
            if not math.isfinite(jsd) or jsd < 0.0:
                raise ValueError(
                    f"max_js_divergence must be finite and >= 0, got {self.max_js_divergence!r}."
                )
            self.max_js_divergence = jsd

        if isinstance(self.n_bins, bool) or int(self.n_bins) < 1:
            raise ValueError(f"n_bins must be a positive integer, got {self.n_bins!r}.")
        self.n_bins = int(self.n_bins)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize column contract to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "dtype": self.dtype,
            "required": self.required,
            "nullable": self.nullable,
            "max_missing_ratio": self.max_missing_ratio,
            "allow_inf": self.allow_inf,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "allowed_values": list(self.allowed_values) if self.allowed_values is not None else None,
            "regex": self.regex,
            "unique": self.unique,
            "mean_range": list(self.mean_range) if self.mean_range is not None else None,
            "std_range": list(self.std_range) if self.std_range is not None else None,
            "quantile_bounds": (
                {str(k): list(v) for k, v in self.quantile_bounds.items()}
                if self.quantile_bounds is not None
                else None
            ),
            "reference_values": (
                list(self.reference_values) if self.reference_values is not None else None
            ),
            "ks_alpha": self.ks_alpha,
            "max_psi": self.max_psi,
            "max_js_divergence": self.max_js_divergence,
            "n_bins": self.n_bins,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ColumnContract":
        """Reconstruct a ColumnContract from a serialized dictionary."""
        q_raw = data.get("quantile_bounds")
        q_bounds: Optional[Dict[float, Tuple[float, float]]] = None
        if isinstance(q_raw, Mapping):
            q_bounds = {
                float(k): (float(v[0]), float(v[1]))
                for k, v in q_raw.items()
            }
        mean_raw = data.get("mean_range")
        std_raw = data.get("std_range")
        return cls(
            name=str(data["name"]),
            dtype=str(data.get("dtype", "any")),
            required=bool(data.get("required", True)),
            nullable=bool(data.get("nullable", True)),
            max_missing_ratio=data.get("max_missing_ratio"),
            allow_inf=bool(data.get("allow_inf", False)),
            min_value=data.get("min_value"),
            max_value=data.get("max_value"),
            allowed_values=data.get("allowed_values"),
            regex=data.get("regex"),
            unique=bool(data.get("unique", False)),
            mean_range=(float(mean_raw[0]), float(mean_raw[1])) if mean_raw is not None else None,
            std_range=(float(std_raw[0]), float(std_raw[1])) if std_raw is not None else None,
            quantile_bounds=q_bounds,
            reference_values=data.get("reference_values"),
            ks_alpha=data.get("ks_alpha"),
            max_psi=data.get("max_psi"),
            max_js_divergence=data.get("max_js_divergence"),
            n_bins=int(data.get("n_bins", 10)),
        )


@dataclass
class DataFrameContract:
    """Pure, picklable, sklearn.clone()-safe schema contract for a pandas DataFrame."""

    columns: List[ColumnContract] = field(default_factory=list)
    allow_extra_columns: bool = True
    strict_column_order: bool = False
    min_rows: int = 1
    max_rows: Optional[int] = None
    max_duplicate_ratio: Optional[float] = None
    name: Optional[str] = None

    def __post_init__(self) -> None:
        normalized_cols: List[ColumnContract] = []
        seen: set[str] = set()
        raw_columns: Iterable[Any] = self.columns
        for c in raw_columns:
            if isinstance(c, ColumnContract):
                col_obj = c
            elif isinstance(c, Mapping):
                col_obj = ColumnContract.from_dict(c)
            else:
                raise TypeError(f"Expected ColumnContract or Mapping, got {type(c).__name__}.")
            if col_obj.name in seen:
                raise ValueError(f"Duplicate column contract name: {col_obj.name!r}.")
            seen.add(col_obj.name)
            normalized_cols.append(col_obj)
        self.columns = normalized_cols
        self.allow_extra_columns = bool(self.allow_extra_columns)
        self.strict_column_order = bool(self.strict_column_order)

        if isinstance(self.min_rows, bool) or int(self.min_rows) < 0:
            raise ValueError(f"min_rows must be a non-negative integer, got {self.min_rows!r}.")
        self.min_rows = int(self.min_rows)

        if self.max_rows is not None:
            if isinstance(self.max_rows, bool) or int(self.max_rows) < self.min_rows:
                raise ValueError(
                    f"max_rows ({self.max_rows!r}) must be >= min_rows ({self.min_rows})."
                )
            self.max_rows = int(self.max_rows)

        if self.max_duplicate_ratio is not None:
            dup_r = float(self.max_duplicate_ratio)
            if not math.isfinite(dup_r) or dup_r < 0.0 or dup_r > 1.0:
                raise ValueError(
                    f"max_duplicate_ratio must be in [0.0, 1.0], got {self.max_duplicate_ratio!r}."
                )
            self.max_duplicate_ratio = dup_r

    def column_names(self) -> List[str]:
        """Return ordered list of column names declared in this contract."""
        return [c.name for c in self.columns]

    def get_column(self, name: str) -> Optional[ColumnContract]:
        """Look up a ColumnContract by column name."""
        for col in self.columns:
            if col.name == name:
                return col
        return None

    def without_columns(self, cols: Iterable[str]) -> "DataFrameContract":
        """Return a new DataFrameContract excluding the specified column names."""
        excluded = {str(c) for c in cols}
        return DataFrameContract(
            columns=[c for c in self.columns if c.name not in excluded],
            allow_extra_columns=self.allow_extra_columns,
            strict_column_order=self.strict_column_order,
            min_rows=self.min_rows,
            max_rows=self.max_rows,
            max_duplicate_ratio=self.max_duplicate_ratio,
            name=self.name,
        )

    def for_inference(self, target_columns: Iterable[str] = ()) -> "DataFrameContract":
        """Return a feature-only contract suitable for inference (`predict(X)`)."""
        return self.without_columns(target_columns)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize dataframe contract to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "columns": [c.to_dict() for c in self.columns],
            "allow_extra_columns": self.allow_extra_columns,
            "strict_column_order": self.strict_column_order,
            "min_rows": self.min_rows,
            "max_rows": self.max_rows,
            "max_duplicate_ratio": self.max_duplicate_ratio,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DataFrameContract":
        """Reconstruct a DataFrameContract from a serialized dictionary."""
        raw_cols: Sequence[Mapping[str, Any]] = data.get("columns", [])
        return cls(
            columns=[ColumnContract.from_dict(c) for c in raw_cols],
            allow_extra_columns=bool(data.get("allow_extra_columns", True)),
            strict_column_order=bool(data.get("strict_column_order", False)),
            min_rows=int(data.get("min_rows", 1)),
            max_rows=data.get("max_rows"),
            max_duplicate_ratio=data.get("max_duplicate_ratio"),
            name=data.get("name"),
        )

    @classmethod
    def infer_from_dataframe(
        cls,
        df: pd.DataFrame,
        *,
        include_range_bounds: bool = True,
        include_distribution_stats: bool = False,
        include_reference_values: bool = False,
        allow_extra_columns: bool = True,
        strict_column_order: bool = False,
        min_rows: int = 1,
        name: Optional[str] = None,
    ) -> "DataFrameContract":
        """Infer a concrete DataFrameContract directly from an observed DataFrame."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")

        col_contracts: List[ColumnContract] = []
        for col_name in df.columns:
            s = df[col_name]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            inferred_dtype = infer_series_contract_dtype(s)
            has_na = bool(s.isna().any())

            min_val: Optional[float] = None
            max_val: Optional[float] = None
            mean_rng: Optional[Tuple[float, float]] = None
            std_rng: Optional[Tuple[float, float]] = None
            ref_vals: Optional[List[float]] = None

            if inferred_dtype in ("int", "float"):
                arr = s.to_numpy(dtype=np.float64, na_value=np.nan)
                finite = arr[np.isfinite(arr)]
                if finite.size > 0:
                    if include_range_bounds:
                        min_val = float(np.min(finite))
                        max_val = float(np.max(finite))
                    if include_distribution_stats:
                        mean_v = float(np.mean(finite))
                        std_v = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
                        margin = max(1e-6, 3.0 * std_v)
                        mean_rng = (mean_v - margin, mean_v + margin)
                        std_rng = (0.0, max(1e-6, std_v * 3.0))
                    if include_reference_values:
                        if finite.size > 5000:
                            step = max(1, int(finite.size // 5000))
                            sampled = finite[::step][:5000]
                        else:
                            sampled = finite
                        ref_vals = [float(x) for x in sampled.tolist()]

            col_contracts.append(
                ColumnContract(
                    name=str(col_name),
                    dtype=inferred_dtype,
                    required=True,
                    nullable=has_na,
                    allow_inf=False,
                    min_value=min_val,
                    max_value=max_val,
                    mean_range=mean_rng,
                    std_range=std_rng,
                    reference_values=ref_vals,
                )
            )

        return cls(
            columns=col_contracts,
            allow_extra_columns=allow_extra_columns,
            strict_column_order=strict_column_order,
            min_rows=min_rows,
            name=name,
        )
