"""Immutable walk-forward time-series forecasting oracle harness (zero temporal leakage)."""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_TS_BASELINE = '''"""ACDSO Autoresearch Walk-Forward Time-Series Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import Ridge


class CausalLagForecaster:
    """Strictly causal autoregressive lag + linear trend forecaster."""

    def __init__(self, lags: int = 8, alpha: float = 1.0) -> None:
        self.lags = int(lags)
        self.alpha = float(alpha)
        self._model = Ridge(alpha=self.alpha)
        self._history: np.ndarray[Any, Any] = np.asarray([], dtype=np.float64)

    def _design(self, y: np.ndarray[Any, Any]) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        n = y.size
        rows = []
        targets = []
        for idx in range(self.lags, n):
            win = y[idx - self.lags : idx][::-1]
            feats = np.concatenate([win, np.asarray([float(idx) / max(1.0, float(n))], dtype=np.float64)])
            rows.append(feats)
            targets.append(float(y[idx]))
        return np.asarray(rows, dtype=np.float64), np.asarray(targets, dtype=np.float64)

    def fit(self, y_train: np.ndarray[Any, Any]) -> "CausalLagForecaster":
        arr = np.asarray(y_train, dtype=np.float64).ravel()
        self._history = arr.copy()
        X_mat, y_vec = self._design(arr)
        self._model.fit(X_mat, y_vec)
        return self

    def predict(self, horizon: int) -> np.ndarray[Any, Any]:
        buf = list(self._history.tolist())
        n_ref = max(1.0, float(len(buf)))
        preds = []
        for _ in range(int(horizon)):
            win = np.asarray(buf[-self.lags :][::-1], dtype=np.float64)
            t_feat = float(len(buf)) / n_ref
            x = np.concatenate([win, np.asarray([t_feat], dtype=np.float64)]).reshape(1, -1)
            yhat = float(self._model.predict(x)[0])
            preds.append(yhat)
            buf.append(yhat)
        return np.asarray(preds, dtype=np.float64)


def build_forecaster(context: Mapping[str, Any]) -> CausalLagForecaster:
    return CausalLagForecaster(lags=8, alpha=1.0)
'''

_TS_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Causal Fourier seasonal harmonics (period=12, 24) + Ridge(alpha=0.5) with 12 lags",
        '''from __future__ import annotations

from typing import Any, Mapping, Tuple

import numpy as np
from sklearn.linear_model import Ridge


class CausalFourierLagForecaster:
    def __init__(self, lags: int = 12, alpha: float = 0.5) -> None:
        self.lags = int(lags)
        self.alpha = float(alpha)
        self._model = Ridge(alpha=self.alpha)
        self._history: np.ndarray[Any, Any] = np.asarray([], dtype=np.float64)

    def _row(self, buf: Sequence[float], idx: int, n_ref: float) -> np.ndarray[Any, Any]:
        win = np.asarray(buf[idx - self.lags : idx][::-1], dtype=np.float64)
        mean_w = float(np.mean(win))
        t_val = float(idx)
        harmonics = np.asarray(
            [
                t_val / n_ref,
                mean_w,
                np.sin(2.0 * np.pi * t_val / 12.0),
                np.cos(2.0 * np.pi * t_val / 12.0),
                np.sin(2.0 * np.pi * t_val / 24.0),
                np.cos(2.0 * np.pi * t_val / 24.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([win, harmonics])

    def fit(self, y_train: np.ndarray[Any, Any]) -> "CausalFourierLagForecaster":
        arr = np.asarray(y_train, dtype=np.float64).ravel()
        self._history = arr.copy()
        buf = arr.tolist()
        n_ref = max(1.0, float(arr.size))
        X_mat = np.asarray([self._row(buf, i, n_ref) for i in range(self.lags, arr.size)], dtype=np.float64)
        y_vec = arr[self.lags :]
        self._model.fit(X_mat, y_vec)
        return self

    def predict(self, horizon: int) -> np.ndarray[Any, Any]:
        buf = self._history.tolist()
        n_ref = max(1.0, float(len(buf)))
        preds = []
        for _ in range(int(horizon)):
            x = self._row(buf, len(buf), n_ref).reshape(1, -1)
            yhat = float(self._model.predict(x)[0])
            preds.append(yhat)
            buf.append(yhat)
        return np.asarray(preds, dtype=np.float64)


from typing import Sequence


def build_forecaster(context: Mapping[str, Any]) -> CausalFourierLagForecaster:
    return CausalFourierLagForecaster(lags=12, alpha=0.5)
''',
    ),
    (
        "Huber-robust seasonal + differenced lag forecaster (lags=16)",
        '''from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class CausalHuberSeasonalForecaster:
    def __init__(self, lags: int = 16) -> None:
        self.lags = int(lags)
        self._model = Pipeline([("sc", StandardScaler()), ("huber", HuberRegressor(max_iter=500, alpha=0.2))])
        self._history: np.ndarray[Any, Any] = np.asarray([], dtype=np.float64)

    def _row(self, buf: Sequence[float], idx: int, n_ref: float) -> np.ndarray[Any, Any]:
        win = np.asarray(buf[idx - self.lags : idx][::-1], dtype=np.float64)
        diff1 = float(win[0] - win[1])
        t_val = float(idx)
        extra = np.asarray(
            [
                t_val / n_ref,
                diff1,
                np.sin(2.0 * np.pi * t_val / 12.0),
                np.cos(2.0 * np.pi * t_val / 12.0),
                np.sin(2.0 * np.pi * t_val / 24.0),
                np.cos(2.0 * np.pi * t_val / 24.0),
            ],
            dtype=np.float64,
        )
        return np.concatenate([win, extra])

    def fit(self, y_train: np.ndarray[Any, Any]) -> "CausalHuberSeasonalForecaster":
        arr = np.asarray(y_train, dtype=np.float64).ravel()
        self._history = arr.copy()
        buf = arr.tolist()
        n_ref = max(1.0, float(arr.size))
        X_mat = np.asarray([self._row(buf, i, n_ref) for i in range(self.lags, arr.size)], dtype=np.float64)
        self._model.fit(X_mat, arr[self.lags :])
        return self

    def predict(self, horizon: int) -> np.ndarray[Any, Any]:
        buf = self._history.tolist()
        n_ref = max(1.0, float(len(buf)))
        preds = []
        for _ in range(int(horizon)):
            x = self._row(buf, len(buf), n_ref).reshape(1, -1)
            yhat = float(self._model.predict(x)[0])
            preds.append(yhat)
            buf.append(yhat)
        return np.asarray(preds, dtype=np.float64)


def build_forecaster(context: Mapping[str, Any]) -> CausalHuberSeasonalForecaster:
    return CausalHuberSeasonalForecaster(lags=16)
''',
    ),
)


def _build_benchmark_series(seed: int, n_points: int = 240) -> np.ndarray[Any, Any]:
    rng = np.random.default_rng(int(seed))
    t = np.arange(n_points, dtype=np.float64)
    y = (
        25.0
        + 0.08 * t
        + 4.5 * np.sin(2.0 * np.pi * t / 12.0)
        + 2.1 * np.cos(2.0 * np.pi * t / 24.0 + 0.4)
        + rng.normal(0.0, 0.45, size=n_points)
    )
    return y.astype(np.float64)


class TimeSeriesHarness(DomainHarness):
    """Immutable WalkForwardSplit + evaluate_forecast (MASE) oracle with sealed final horizon."""

    domain = "timeseries"
    mutable_target_relpath = "experiment.py"
    metric_name = "mase"
    higher_is_better = False  # Lower MASE is better; canonical metric = -MASE

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _TS_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _TS_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        import pandas as pd

        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        if config.dataset_path is not None and Path(config.dataset_path).is_file():
            df = pd.read_csv(config.dataset_path)
            col = config.target_col or str(df.select_dtypes(include=["number"]).columns[-1])
            series = df[col].dropna().to_numpy(dtype=np.float64)
        else:
            series = _build_benchmark_series(config.seed, n_points=240)

        horizon = max(8, min(24, int(series.size * 0.12)))
        y_dev = series[:-horizon]
        y_hold = series[-horizon:]

        dev_path = oracle_dir / "ts_dev.npz"
        hold_path = oracle_dir / "ts_sealed_holdout.npz"
        meta_path = oracle_dir / "oracle_meta.json"
        np.savez(dev_path, y=y_dev)
        np.savez(hold_path, y=y_hold)
        meta = {
            "domain": self.domain,
            "n_dev": int(y_dev.size),
            "horizon": int(y_hold.size),
            "seasonality": 12,
            "dev_path": str(dev_path.resolve()),
            "sealed_holdout_path": str(hold_path.resolve()),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta, [dev_path, hold_path, meta_path]

    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        from acdso.timeseries.metrics import mae, mase, rmse, smape
        from acdso.timeseries.splits import WalkForwardSplit

        y_dev = np.asarray(np.load(Path(str(oracle_state["dev_path"])))["y"], dtype=np.float64)
        seasonality = int(oracle_state.get("seasonality", 12))
        horizon = int(oracle_state.get("horizon", 16))

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_forecaster", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_forecaster(context)")

        splitter = WalkForwardSplit(n_splits=3, test_size=min(horizon, max(6, y_dev.size // 8)), expanding=True)
        tracemalloc.start()
        t0 = time.perf_counter()

        fold_mases: List[float] = []
        fold_rmses: List[float] = []
        fold_smapes: List[float] = []
        stress_mase_deltas: List[float] = []
        rng = np.random.default_rng(int(seed) + 31)

        for tr_idx, te_idx in splitter.split(y_dev):
            if (time.perf_counter() - t0) > float(time_budget_s):
                raise TimeoutError(f"WalkForwardSplit exceeded time_budget_s={time_budget_s:.1f}s")
            # Enforce strict causality: all train indices strictly precede all test indices
            if int(np.max(tr_idx)) >= int(np.min(te_idx)):
                raise ValueError("Temporal causality violation in walk-forward split.")
            y_tr = y_dev[tr_idx]
            y_te = y_dev[te_idx]
            fc: Any = build_fn({"seasonality": seasonality, "horizon": int(y_te.size), "seed": int(seed)})
            fc.fit(y_tr)
            preds = np.asarray(fc.predict(int(y_te.size)), dtype=np.float64).ravel()
            if preds.size != y_te.size or not bool(np.all(np.isfinite(preds))):
                raise ValueError("Non-finite or wrong-length forecast predictions (NaN fast-fail).")
            m_val = float(mase(y_te, preds, y_train=y_tr, seasonality=seasonality))
            if not math.isfinite(m_val):
                raise ValueError("Non-finite MASE detected.")
            fold_mases.append(m_val)
            fold_rmses.append(float(rmse(y_te, preds)))
            fold_smapes.append(float(smape(y_te, preds)))

            # Perturbation robustness: small 2% std observation jitter on train
            y_tr_noisy = y_tr + rng.normal(0.0, 0.02 * float(np.std(y_tr) or 1.0), size=y_tr.size)
            fc_n: Any = build_fn({"seasonality": seasonality, "horizon": int(y_te.size), "seed": int(seed)})
            fc_n.fit(y_tr_noisy)
            preds_n = np.asarray(fc_n.predict(int(y_te.size)), dtype=np.float64).ravel()
            m_noisy = float(mase(y_te, preds_n, y_train=y_tr, seasonality=seasonality))
            stress_mase_deltas.append(max(0.0, m_noisy - m_val) if math.isfinite(m_noisy) else 1.0)

        train_time_s = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        t_lat = time.perf_counter()
        fc_full: Any = build_fn({"seasonality": seasonality, "horizon": horizon, "seed": int(seed)})
        fc_full.fit(y_dev)
        _ = fc_full.predict(horizon)
        lat_ms = ((time.perf_counter() - t_lat) * 1000.0) / max(1, horizon)

        mean_mase = float(np.mean(fold_mases))
        std_mase = float(np.std(fold_mases))
        metrics = TrialMetrics(
            metric=mean_mase,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=lat_ms,
            risk_penalty=float(min(1.0, 0.35 * std_mase)),
            robustness_drop=float(min(1.0, float(np.mean(stress_mase_deltas)) if stress_mase_deltas else 0.0)),
            metric_name="mase",
            higher_is_better=False,
            raw_metric=mean_mase,
            extra={
                "fold_mases": fold_mases,
                "mean_rmse": float(np.mean(fold_rmses)),
                "mean_smape": float(np.mean(fold_smapes)),
                "mean_mae": float(mae(y_dev[-horizon:], fc_full.predict(horizon))) if y_dev.size >= horizon else 0.0,
            },
        )
        return metrics, {"fold_mases": fold_mases, "mean_rmse": float(np.mean(fold_rmses))}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        from acdso.timeseries.metrics import mase, rmse

        y_dev = np.asarray(np.load(Path(str(oracle_state["dev_path"])))["y"], dtype=np.float64)
        y_hold = np.asarray(np.load(Path(str(oracle_state["sealed_holdout_path"])))["y"], dtype=np.float64)
        seasonality = int(oracle_state.get("seasonality", 12))
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath, "_acdso_ar_holdout_ts")
        fc = mod.build_forecaster({"seasonality": seasonality, "horizon": int(y_hold.size), "seed": int(seed)})
        fc.fit(y_dev)
        preds = np.asarray(fc.predict(int(y_hold.size)), dtype=np.float64).ravel()
        hold_mase = float(mase(y_hold, preds, y_train=y_dev, seasonality=seasonality))
        hold_rmse = float(rmse(y_hold, preds))
        return {
            "metric_name": "mase",
            "sealed_holdout_score": -hold_mase,
            "sealed_holdout_mase": hold_mase,
            "sealed_holdout_rmse": hold_rmse,
        }
