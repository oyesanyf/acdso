"""Immutable tabular AutoML oracle harness (locked CV + Risk + Robustness + Sealed Holdout)."""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_TABULAR_BASELINE_CLF = '''"""ACDSO Autoresearch Tabular Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    """Return a clone- and pickle-safe sklearn Pipeline."""
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(C=1.0, max_iter=500, random_state=seed)),
        ]
    )
'''

_TABULAR_BASELINE_REG = '''"""ACDSO Autoresearch Tabular Regression Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    """Return a clone- and pickle-safe sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )
'''

_TABULAR_MUTATIONS_CLF: Tuple[Tuple[str, str], ...] = (
    (
        "RobustScaler + L2-regularized LogisticRegression (C=0.35)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(C=0.35, max_iter=600, random_state=seed)),
        ]
    )
''',
    ),
    (
        "HistGradientBoostingClassifier (max_depth=4, lr=0.06, l2=1.0)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.06,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
''',
    ),
    (
        "ExtraTreesClassifier (n_estimators=120, max_depth=8, min_samples_leaf=2)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                ExtraTreesClassifier(
                    n_estimators=120,
                    max_depth=8,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
''',
    ),
    (
        "PowerTransformer + Calibrated LogisticRegression (C=0.15)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", PowerTransformer(method="yeo-johnson", standardize=True)),
            ("model", LogisticRegression(C=0.15, max_iter=600, random_state=seed)),
        ]
    )
''',
    ),
    (
        "Polynomial interaction degree-2 + Ridge-regularized LogisticRegression (C=0.1)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
            ("model", LogisticRegression(C=0.1, max_iter=800, random_state=seed)),
        ]
    )
''',
    ),
)

_TABULAR_MUTATIONS_REG: Tuple[Tuple[str, str], ...] = (
    (
        "RobustScaler + Ridge(alpha=5.0)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("model", Ridge(alpha=5.0)),
        ]
    )
''',
    ),
    (
        "HistGradientBoostingRegressor (max_depth=4, lr=0.05, l2=1.0)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=120,
                    max_depth=4,
                    learning_rate=0.05,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]
    )
''',
    ),
    (
        "ExtraTreesRegressor (n_estimators=120, max_depth=8, min_samples_leaf=2)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=120,
                    max_depth=8,
                    min_samples_leaf=2,
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
''',
    ),
    (
        "StandardScaler + ElasticNet(alpha=0.1, l1_ratio=0.3)",
        '''from __future__ import annotations
from typing import Any, Mapping
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=0.1, l1_ratio=0.3, max_iter=2000, random_state=seed)),
        ]
    )
''',
    ),
)


def _infer_task(y: np.ndarray[Any, Any], requested: str) -> str:
    req = str(requested).strip().lower()
    if req in ("classification", "regression"):
        return req
    uniq = np.unique(y)
    if y.dtype.kind in ("i", "u", "b", "U", "S", "O") and uniq.size <= 20:
        return "classification"
    return "regression"


def _load_or_build_dataset(config: AutoresearchConfig) -> Tuple[pd.DataFrame, np.ndarray[Any, Any], str, str]:
    if config.dataset_path is not None and Path(config.dataset_path).is_file():
        df = pd.read_csv(config.dataset_path)
        tcol = config.target_col or str(df.columns[-1])
        if tcol not in df.columns:
            raise ValueError(f"Target column {tcol!r} not found in {config.dataset_path}")
        y_series = df[tcol]
        X_df = df.drop(columns=[tcol]).select_dtypes(include=["number", "bool"]).astype(np.float64)
        if X_df.shape[1] == 0:
            raise ValueError("Dataset must contain at least one numeric/bool feature column.")
        y_arr = y_series.to_numpy()
        task = _infer_task(y_arr, config.task)
        if task == "classification" and y_arr.dtype.kind not in ("i", "u"):
            codes, _ = pd.factorize(y_series)
            y_arr = codes.astype(np.int64)
        else:
            y_arr = y_arr.astype(np.float64 if task == "regression" else np.int64)
        return X_df, y_arr, task, str(config.dataset_path.name)

    from sklearn.datasets import load_breast_cancer, load_diabetes

    if str(config.task).strip().lower() == "regression":
        ds_r: Any = load_diabetes(as_frame=True)
        return ds_r.data.astype(np.float64), ds_r.target.to_numpy(dtype=np.float64), "regression", "sklearn_diabetes"
    ds_c: Any = load_breast_cancer(as_frame=True)
    return ds_c.data.astype(np.float64), ds_c.target.to_numpy(dtype=np.int64), "classification", "sklearn_breast_cancer"


class TabularHarness(DomainHarness):
    """Immutable tabular AutoML oracle with sealed 20% holdout & 6-objective profiling."""

    domain = "tabular"
    mutable_target_relpath = "experiment.py"
    metric_name = "cv_score"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        if str(config.task).strip().lower() == "regression":
            return _TABULAR_BASELINE_REG
        return _TABULAR_BASELINE_CLF

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        if str(config.task).strip().lower() == "regression":
            return _TABULAR_MUTATIONS_REG
        return _TABULAR_MUTATIONS_CLF

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        from sklearn.model_selection import train_test_split

        from acdso.risk import analyze_risk, compute_risk_penalty

        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)

        X_df, y_arr, task, ds_name = _load_or_build_dataset(config)
        strat = y_arr if task == "classification" else None
        X_dev_raw, X_hold_raw, y_dev_raw, y_hold_raw = train_test_split(
            X_df.to_numpy(dtype=np.float64),
            y_arr,
            test_size=0.20,
            random_state=int(config.seed),
            stratify=strat,
        )
        X_dev = np.asarray(X_dev_raw, dtype=np.float64)
        X_hold = np.asarray(X_hold_raw, dtype=np.float64)
        y_dev = np.asarray(y_dev_raw)
        y_hold = np.asarray(y_hold_raw)
        feature_names = [str(c) for c in X_df.columns]
        dev_df = pd.DataFrame(X_dev, columns=pd.Index(feature_names))
        risk_rep = analyze_risk(dev_df, pd.Series(y_dev), task=task)
        base_risk_penalty = float(compute_risk_penalty(risk_rep, cv_score_std=0.0))

        dev_path = oracle_dir / "dev_split.npz"
        hold_path = oracle_dir / "sealed_holdout.npz"
        meta_path = oracle_dir / "oracle_meta.json"

        np.savez(dev_path, X=X_dev, y=y_dev)
        np.savez(hold_path, X=X_hold, y=y_hold)

        scorer = config.scorer
        if not scorer or scorer == "auto":
            scorer = "f1_weighted" if task == "classification" else "r2"

        meta = {
            "domain": self.domain,
            "dataset_name": ds_name,
            "task": task,
            "scorer": scorer,
            "cv": max(2, int(config.cv)),
            "n_dev_rows": int(X_dev.shape[0]),
            "n_holdout_rows": int(X_hold.shape[0]),
            "n_features": int(X_dev.shape[1]),
            "feature_names": feature_names,
            "base_risk_penalty": base_risk_penalty,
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
        from sklearn.base import clone
        from sklearn.metrics import get_scorer

        from acdso.cv import build_cv_splitter

        dev = np.load(Path(str(oracle_state["dev_path"])))
        X_dev = np.asarray(dev["X"], dtype=np.float64)
        y_dev = np.asarray(dev["y"])
        task = str(oracle_state["task"])
        scorer_name = str(oracle_state["scorer"])
        cv_folds = int(oracle_state.get("cv", 3))
        base_risk = float(oracle_state.get("base_risk_penalty", 0.0))

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_pipeline", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_pipeline(context)")

        ctx = {
            "task": task,
            "n_samples": int(X_dev.shape[0]),
            "n_features": int(X_dev.shape[1]),
            "seed": int(seed),
            "time_budget_s": float(time_budget_s),
        }
        pipeline = build_fn(ctx)
        # Verify sklearn clone() compatibility immediately
        _ = clone(pipeline)

        splitter = build_cv_splitter(
            cv=cv_folds,
            task=task,
            random_state=int(seed),
        )
        scorer = get_scorer(scorer_name)

        tracemalloc.start()
        t0 = time.perf_counter()
        fold_scores: List[float] = []
        stress_drops: List[float] = []
        rng = np.random.default_rng(int(seed) + 17)
        col_stds = np.std(X_dev, axis=0)
        col_stds = np.where(col_stds > 0.0, col_stds, 1.0)

        for train_idx, val_idx in splitter.split(X_dev, y_dev):
            if (time.perf_counter() - t0) > float(time_budget_s):
                raise TimeoutError(f"Inner CV exceeded time_budget_s={time_budget_s:.1f}s")
            est: Any = clone(pipeline)
            est.fit(X_dev[train_idx], y_dev[train_idx])
            score_clean = float(scorer(est, X_dev[val_idx], y_dev[val_idx]))
            if not math.isfinite(score_clean):
                raise ValueError("Non-finite CV score detected (NaN fast-fail).")
            fold_scores.append(score_clean)

            # Gaussian feature-noise robustness stress test (5% std perturbation)
            X_noisy = X_dev[val_idx] + rng.normal(0.0, 0.05, size=X_dev[val_idx].shape) * col_stds
            score_noisy = float(scorer(est, X_noisy, y_dev[val_idx]))
            drop = max(0.0, score_clean - score_noisy) if math.isfinite(score_noisy) else 1.0
            stress_drops.append(drop)

        # Full dev fit & latency measurement
        final_est: Any = clone(pipeline)
        final_est.fit(X_dev, y_dev)
        train_time_s = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        t_lat = time.perf_counter()
        n_reps = 5
        for _ in range(n_reps):
            _ = final_est.predict(X_dev)
        lat_ms_per_row = ((time.perf_counter() - t_lat) * 1000.0) / max(1, n_reps * int(X_dev.shape[0]))

        mean_score = float(np.mean(fold_scores))
        std_score = float(np.std(fold_scores))
        robustness_drop = float(np.mean(stress_drops)) if stress_drops else 0.0
        # Combine dataset base risk with CV instability penalty
        risk_penalty = float(min(1.0, max(0.0, base_risk + 0.5 * std_score)))

        metrics = TrialMetrics(
            metric=mean_score,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=lat_ms_per_row,
            risk_penalty=risk_penalty,
            robustness_drop=robustness_drop,
            metric_name=scorer_name,
            higher_is_better=True,
            extra={
                "cv_scores": fold_scores,
                "cv_std": std_score,
                "task": task,
                "dataset_name": oracle_state.get("dataset_name"),
            },
        )
        return metrics, {"cv_scores": fold_scores, "cv_std": std_score}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        from sklearn.base import clone
        from sklearn.metrics import get_scorer

        dev = np.load(Path(str(oracle_state["dev_path"])))
        hold = np.load(Path(str(oracle_state["sealed_holdout_path"])))
        X_dev, y_dev = np.asarray(dev["X"], dtype=np.float64), np.asarray(dev["y"])
        X_hold, y_hold = np.asarray(hold["X"], dtype=np.float64), np.asarray(hold["y"])
        task = str(oracle_state["task"])
        scorer_name = str(oracle_state["scorer"])

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath, "_acdso_ar_holdout_tab")
        pipeline: Any = clone(
            mod.build_pipeline(
                {
                    "task": task,
                    "n_samples": int(X_dev.shape[0]),
                    "n_features": int(X_dev.shape[1]),
                    "seed": int(seed),
                }
            )
        )
        pipeline.fit(X_dev, y_dev)
        scorer = get_scorer(scorer_name)
        holdout_score = float(scorer(pipeline, X_hold, y_hold))
        dev_train_score = float(scorer(pipeline, X_dev, y_dev))
        return {
            "metric_name": scorer_name,
            "sealed_holdout_score": holdout_score,
            "dev_fit_score": dev_train_score,
            "n_holdout_rows": int(X_hold.shape[0]),
        }
