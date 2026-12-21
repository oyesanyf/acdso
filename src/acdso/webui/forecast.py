"""Period aggregation and short-series forecasting for the web GUI.

Why this exists
---------------
``AutoTS`` selects a model but cannot extrapolate: ``AutoTSResult`` exposes
``predict(X)``, which needs future feature rows, and there is no
``forecast(horizon)`` anywhere in the package.  So the autonomous report can
show a leaderboard but never actual future periods.

The other half of the problem is grain.  Vendor exports are usually one row
per (period, entity, action) -- a JFrog transfer export is 4,135 rows across
13 months.  Fitting on that grain asks "how many bytes did this one row
move", which is not the question anyone has, and it scores negative R2.  The
question is "how much will we move next month", and that needs the rows
collapsed to one value per period first.

So: aggregate to the period grain, then forecast with methods that are
honest about a 13-point series.  Nothing here is clever, deliberately -- on a
dozen points a transparent trend you can defend in a meeting beats a
boosted-tree score nobody can explain.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

#: Below this many periods, a fitted trend is not meaningfully better than
#: eyeballing it, and we say so in the warnings.
MIN_POINTS_FOR_TREND = 6

VALID_AGGS = ("sum", "mean", "max", "count")
VALID_GRAINS = ("auto", "D", "W", "M", "Q", "Y")


@dataclass
class SeriesSpec:
    """How to collapse a raw export into one value per period."""

    date_col: str
    value_col: str
    agg: str = "sum"  # sum | mean | max | count
    grain: str = "auto"  # auto | D | W | M | Q | Y
    group_filters: dict[str, list[str]] = field(default_factory=dict)
    drop_first: bool = False
    drop_last: bool = False


def _parse_dates(series: pd.Series) -> pd.Series:
    import pandas as pd

    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC").dt.tz_localize(None)
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", FutureWarning)
        try:
            parsed = pd.to_datetime(series, format="mixed", errors="coerce")
        except ValueError:
            try:
                parsed = pd.to_datetime(series, format="mixed", utc=True, errors="coerce")
            except TypeError:
                parsed = pd.to_datetime(series, utc=True, errors="coerce")
        except TypeError:
            try:
                parsed = pd.to_datetime(series, errors="coerce")
            except ValueError:
                parsed = pd.to_datetime(series, utc=True, errors="coerce")

    if isinstance(parsed.dtype, pd.DatetimeTZDtype):
        return parsed.dt.tz_convert("UTC").dt.tz_localize(None)

    raw_non_null = int(series.notna().sum())
    parsed_non_null = int(parsed.notna().sum()) if pd.api.types.is_datetime64_any_dtype(parsed) else 0
    if not pd.api.types.is_datetime64_any_dtype(parsed) or parsed_non_null < raw_non_null:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("ignore", FutureWarning)
            try:
                parsed_utc = pd.to_datetime(series, format="mixed", utc=True, errors="coerce")
            except TypeError:
                parsed_utc = pd.to_datetime(series, utc=True, errors="coerce")
        if isinstance(parsed_utc.dtype, pd.DatetimeTZDtype):
            parsed_utc = parsed_utc.dt.tz_convert("UTC").dt.tz_localize(None)
        if not pd.api.types.is_datetime64_any_dtype(parsed) or int(parsed_utc.notna().sum()) > parsed_non_null:
            parsed = parsed_utc

    return parsed


def _infer_grain(dates: pd.Series) -> str:
    """Guess the period grain from the parsed dates."""
    unique = dates.dropna().drop_duplicates().sort_values()
    if len(unique) < 2:
        return "M"
    # All values on the first of a month, one per month -> monthly export.
    if (unique.dt.day == 1).all() and unique.dt.to_period("M").nunique() == len(unique):
        return "M"
    deltas = unique.diff().dropna().dt.days
    median = float(deltas.median())
    if median <= 1.5:
        return "D"
    if median <= 9:
        return "W"
    if median <= 45:
        return "M"
    if median <= 135:
        return "Q"
    return "Y"


def aggregate_series(df: pd.DataFrame, spec: SeriesSpec) -> tuple[pd.Series, dict[str, Any]]:
    """Collapse ``df`` to one ``value_col`` figure per period.

    Returns the series (PeriodIndex) and metadata describing what was done,
    including how many raw rows fed each period so partial periods are
    visible rather than silently blended into the trend.
    """
    import pandas as pd

    if spec.agg not in VALID_AGGS:
        raise ValueError(f"Unsupported aggregation: {spec.agg!r}. Choose from {', '.join(VALID_AGGS)}.")
    if spec.grain not in VALID_GRAINS:
        raise ValueError(f"Unsupported grain: {spec.grain!r}. Choose from {', '.join(VALID_GRAINS)}.")

    missing = [c for c in (spec.date_col, spec.value_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Column(s) not in the file: {', '.join(missing)}")

    if spec.group_filters is not None and not isinstance(spec.group_filters, dict):
        raise ValueError("group_filters must be a mapping of column name to allowed values.")

    cols_needed = list(
        dict.fromkeys(
            [spec.date_col, spec.value_col]
            + [c for c in (spec.group_filters or {}).keys() if c in df.columns]
        )
    )
    work = df[cols_needed].copy()
    applied_filters = {}
    for column, allowed in (spec.group_filters or {}).items():
        if allowed is None:
            continue
        if isinstance(allowed, (str, int, float, bool)):
            allowed_list = [str(allowed)]
        elif isinstance(allowed, (list, tuple, set)):
            allowed_list = [str(a) for a in allowed]
        else:
            raise ValueError(f"Invalid filter values for column '{column}': expected a list or scalar.")
        if column in work.columns and allowed_list:
            work = work[work[column].astype(str).isin(allowed_list)]
            applied_filters[column] = allowed_list
    if work.empty:
        raise ValueError("No rows left after filtering.")

    if pd.api.types.is_numeric_dtype(work[spec.date_col]) or pd.api.types.is_bool_dtype(work[spec.date_col]):
        raise ValueError(
            f"Column '{spec.date_col}' is numeric, not a date/period column. "
            "Pick a column holding dates or period labels."
        )

    if spec.agg != "count":
        work[spec.value_col] = pd.to_numeric(work[spec.value_col], errors="coerce")

    parsed = _parse_dates(work[spec.date_col])
    if parsed.isna().all():
        raise ValueError(
            f"Could not read '{spec.date_col}' as dates. "
            "Pick the column holding the period (e.g. Date)."
        )
    work = work.assign(_parsed=parsed).dropna(subset=["_parsed", spec.value_col])
    if work.empty:
        raise ValueError(
            f"No valid (date, value) rows found for '{spec.date_col}' and '{spec.value_col}'."
        )

    grain = _infer_grain(work["_parsed"]) if spec.grain == "auto" else spec.grain
    periods = work["_parsed"].dt.to_period(grain)

    grouped = work.groupby(periods)[spec.value_col]
    series = grouped.count() if spec.agg == "count" else getattr(grouped, spec.agg)()
    row_counts = grouped.size()
    series = series.sort_index()
    row_counts = row_counts.reindex(series.index)

    # Fill gaps so the trend sees real spacing, not compressed time.
    if len(series) > 1:
        p_min, p_max = series.index.min(), series.index.max()
        try:
            span = int((p_max - p_min).n) + 1
        except Exception:
            span = 0
        if span > 20_000:
            raise ValueError(
                f"Date range spans {span:,} '{grain}' periods (max 20,000 allowed). "
                "Choose a coarser grain (e.g. 'M' or 'Y') or filter the date range."
            )
        full = pd.period_range(p_min, p_max, freq=grain)
        series = series.reindex(full, fill_value=0.0)
        row_counts = row_counts.reindex(full, fill_value=0)

    dropped = []
    if spec.drop_first and len(series) > 2:
        dropped.append(str(series.index[0]))
        series, row_counts = series.iloc[1:], row_counts.iloc[1:]
    if spec.drop_last and len(series) > 2:
        dropped.append(str(series.index[-1]))
        series, row_counts = series.iloc[:-1], row_counts.iloc[:-1]

    meta = {
        "grain": grain,
        "agg": spec.agg,
        "rows_in": int(len(df)),
        "rows_used": int(len(work)),
        "periods": int(len(series)),
        "row_counts": {str(p): int(c) for p, c in row_counts.items()},
        "dropped_periods": dropped,
        "filters": applied_filters,
    }
    return series.astype(float), meta


# ---------------------------------------------------------------------------
# Forecasters -- each maps history -> the next ``h`` values
# ---------------------------------------------------------------------------


def _naive(y: np.ndarray, h: int) -> np.ndarray:
    import numpy as np

    return np.repeat(y[-1], h)


def _mean_last3(y: np.ndarray, h: int) -> np.ndarray:
    import numpy as np

    return np.repeat(y[-min(3, len(y)):].mean(), h)


def _drift(y: np.ndarray, h: int) -> np.ndarray:
    import numpy as np

    if len(y) < 2:
        return _naive(y, h)
    slope = (y[-1] - y[0]) / (len(y) - 1)
    return y[-1] + slope * np.arange(1, h + 1)


def _linear_trend(y: np.ndarray, h: int) -> np.ndarray:
    import numpy as np

    if len(y) < 3:
        return _drift(y, h)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    return intercept + slope * np.arange(len(y), len(y) + h)


def _trend_last6(y: np.ndarray, h: int) -> np.ndarray:
    """Linear trend on the recent window -- ignores an old, flatter regime."""
    import numpy as np

    window = y[-min(6, len(y)):]
    if len(window) < 3:
        return _drift(y, h)
    x = np.arange(len(window), dtype=float)
    slope, intercept = np.polyfit(x, window, 1)
    return intercept + slope * np.arange(len(window), len(window) + h)


FORECASTERS: dict[str, Any] = {
    "last value": _naive,
    "mean of last 3": _mean_last3,
    "drift (first to last)": _drift,
    "linear trend (all)": _linear_trend,
    "linear trend (last 6)": _trend_last6,
}


def _backtest(y: np.ndarray, fn: Any) -> float | None:
    """One-step-ahead expanding-window MAE. ``None`` if too short to test."""
    import numpy as np

    n = len(y)
    folds = min(4, n - 3)
    if folds < 1:
        return None
    errors = []
    for k in range(folds):
        cut = n - folds + k
        pred = fn(y[:cut], 1)[0]
        errors.append(abs(pred - y[cut]))
    return float(np.mean(errors))


def forecast_series(series: pd.Series, horizon: int = 3) -> dict[str, Any]:
    """Forecast ``horizon`` periods, choosing the method by backtest MAE."""
    import numpy as np

    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or int(horizon) <= 0:
        raise ValueError("Horizon must be a positive integer (>= 1).")
    horizon = int(horizon)

    y = series.to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Series contains NaN or infinite values.")
    if len(y) < 3:
        raise ValueError(
            f"Only {len(y)} period(s) after aggregation -- need at least 3 to forecast. "
            "Check the date column and the aggregation grain."
        )

    scored = []
    for name, fn in FORECASTERS.items():
        mae = _backtest(y, fn)
        scored.append({"method": name, "mae": mae, "values": fn(y, horizon).tolist()})

    testable = [s for s in scored if s["mae"] is not None]
    chosen = min(testable, key=lambda s: s["mae"]) if testable else scored[0]

    # Negative volume is meaningless; a downward-fitted trend can produce it.
    values = [max(0.0, v) for v in chosen["values"]]
    clipped = any(v < 0 for v in chosen["values"])

    last_period = series.index[-1]
    future = [str(last_period + i) for i in range(1, horizon + 1)]

    fc_warnings = []
    if len(y) < MIN_POINTS_FOR_TREND:
        fc_warnings.append(
            f"Only {len(y)} periods of history -- treat this as a direction, not a number."
        )
    if not testable:
        fc_warnings.append("Series too short to backtest; showing the simplest method untested.")
    if clipped:
        fc_warnings.append("Fitted trend went negative and was clipped to zero.")
    recent = y[-min(3, len(y)):].mean()
    earlier = y[: max(1, len(y) - 3)].mean()
    if earlier > 0 and recent / earlier > 2:
        fc_warnings.append(
            f"Recent periods average {recent / earlier:.1f}x the earlier ones -- there is a "
            "level shift in this series, so a single trend line understates the recent regime."
        )
    fc_warnings.append(
        "First and last periods are partial if the export window does not align to "
        "period boundaries. Use the drop-edge options to exclude them."
    )

    return {
        "history": [{"period": str(p), "value": float(v)} for p, v in series.items()],
        "forecast": [{"period": p, "value": v} for p, v in zip(future, values)],
        "chosen_method": chosen["method"],
        "chosen_mae": chosen["mae"],
        "methods": [
            {"method": s["method"], "mae": s["mae"],
             "values": [max(0.0, v) for v in s["values"]]}
            for s in scored
        ],
        "history_total": float(y.sum()),
        "forecast_total": float(sum(values)),
        "warnings": fc_warnings,
    }


def run_forecast(df: pd.DataFrame, spec: SeriesSpec, horizon: int = 3) -> dict[str, Any]:
    """Aggregate then forecast, returning both halves plus provenance."""
    series, meta = aggregate_series(df, spec)
    result = forecast_series(series, horizon)
    result["aggregation"] = meta
    result["value_col"] = spec.value_col
    result["date_col"] = spec.date_col
    return result
