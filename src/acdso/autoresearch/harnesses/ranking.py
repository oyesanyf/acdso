"""Immutable grouped learning-to-rank oracle harness (`ranking`, zero query leakage)."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_RANKING_BASELINE = '''"""ACDSO Autoresearch Learning-to-Rank Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_ranker(context: Mapping[str, Any]) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )
'''

_RANKING_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "HistGradientBoostingRegressor rank scorer (max_depth=4, lr=0.06)",
        '''from __future__ import annotations

from typing import Any, Mapping

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline


def build_ranker(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            (
                "model",
                HistGradientBoostingRegressor(
                    max_depth=4,
                    learning_rate=0.06,
                    max_iter=120,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            )
        ]
    )
''',
    ),
    (
        "PolynomialFeatures(degree=2) + Ridge(alpha=2.0) pairwise interaction ranker",
        '''from __future__ import annotations

from typing import Any, Mapping

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def build_ranker(context: Mapping[str, Any]) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", Ridge(alpha=2.0)),
        ]
    )
''',
    ),
    (
        "ExtraTreesRegressor(n_estimators=60, max_depth=8) ranker",
        '''from __future__ import annotations

from typing import Any, Mapping

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline


def build_ranker(context: Mapping[str, Any]) -> Pipeline:
    seed = int(context.get("seed", 42))
    return Pipeline(
        steps=[
            (
                "model",
                ExtraTreesRegressor(
                    n_estimators=60,
                    max_depth=8,
                    random_state=seed,
                    n_jobs=1,
                ),
            )
        ]
    )
''',
    ),
)


def _generate_grouped_ltr_data(
    rng: np.random.Generator,
    *,
    n_queries: int,
    docs_per_query: int = 12,
    n_features: int = 8,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    n_rows = n_queries * docs_per_query
    X = rng.normal(0.0, 1.0, size=(n_rows, n_features))
    qids = np.repeat(np.arange(n_queries, dtype=np.int64), docs_per_query)
    # Non-linear interaction relevance score discretized to graded relevance 0..4
    latent = (
        1.1 * X[:, 0]
        - 0.7 * X[:, 1]
        + 1.4 * X[:, 0] * X[:, 2]
        - 0.8 * (X[:, 3] ** 2)
        + 0.6 * np.tanh(X[:, 4] + X[:, 5])
        + rng.normal(0.0, 0.25, size=n_rows)
    )
    y = np.zeros(n_rows, dtype=np.float64)
    for q in range(n_queries):
        mask = qids == q
        qs = latent[mask]
        edges = np.quantile(qs, [0.35, 0.60, 0.80, 0.92])
        y[mask] = np.digitize(qs, edges).astype(np.float64)
    return X, y, qids


def _mean_group_ndcg(
    y_true: np.ndarray[Any, Any],
    y_score: np.ndarray[Any, Any],
    qids: np.ndarray[Any, Any],
    k: int = 10,
) -> Tuple[float, float]:
    from acdso.ranking import ndcg_at_k

    scores: List[float] = []
    for q in np.unique(qids):
        m = qids == q
        val = float(ndcg_at_k(y_true[m], y_score[m], k=k))
        scores.append(val)
    arr = np.asarray(scores, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))


class RankingHarness(DomainHarness):
    """Immutable group-disjoint Learning-to-Rank oracle harness."""

    domain = "ranking"
    metric_name = "ndcg_at_10"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _RANKING_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _RANKING_MUTATIONS

    def locked_signatures(self, oracle_state: Mapping[str, Any]) -> Tuple[str, ...]:
        return ("def build_ranker(context):",)

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(config.seed))
        X_tr, y_tr, q_tr = _generate_grouped_ltr_data(rng, n_queries=60)
        X_val, y_val, q_val = _generate_grouped_ltr_data(rng, n_queries=30)
        X_hold, y_hold, q_hold = _generate_grouped_ltr_data(rng, n_queries=30)

        npz_path = oracle_dir / "ranking_splits.npz"
        np.savez(
            npz_path,
            X_tr=X_tr,
            y_tr=y_tr,
            q_tr=q_tr,
            X_val=X_val,
            y_val=y_val,
            q_val=q_val,
            X_hold=X_hold,
            y_hold=y_hold,
            q_hold=q_hold,
        )
        meta_path = oracle_dir / "oracle_state.json"
        meta: Dict[str, Any] = {
            "domain": self.domain,
            "npz_path": str(npz_path.resolve()),
            "n_train_queries": 60,
            "n_val_queries": 30,
            "n_holdout_queries": 30,
            "n_features": int(X_tr.shape[1]),
            "seed": int(config.seed),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta, [npz_path, meta_path]

    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        data = np.load(str(oracle_state["npz_path"]))
        X_tr = np.asarray(data["X_tr"], dtype=np.float64)
        y_tr = np.asarray(data["y_tr"], dtype=np.float64)
        X_val = np.asarray(data["X_val"], dtype=np.float64)
        y_val = np.asarray(data["y_val"], dtype=np.float64)
        q_val = np.asarray(data["q_val"], dtype=np.int64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_ranker", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_ranker(context)")

        model: Any = build_fn({"seed": int(seed), "n_features": int(X_tr.shape[1])})
        tracemalloc.start()
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_time_s = max(1e-6, time.perf_counter() - t0)

        t_inf = time.perf_counter()
        preds = np.asarray(model.predict(X_val), dtype=np.float64).ravel()
        inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_val))
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        if preds.shape[0] != y_val.shape[0] or not np.all(np.isfinite(preds)):
            raise ValueError("Ranker produced invalid shape or non-finite scores.")

        ndcg_val, ndcg_std = _mean_group_ndcg(y_val, preds, q_val, k=10)

        # Robustness perturbation
        rng_s = np.random.default_rng(int(seed) + 997)
        preds_s = np.asarray(model.predict(X_val + rng_s.normal(0.0, 0.12, size=X_val.shape)), dtype=np.float64).ravel()
        ndcg_stress, _ = _mean_group_ndcg(y_val, preds_s, q_val, k=10)
        rob_drop = max(0.0, min(1.0, ndcg_val - ndcg_stress))

        metrics = TrialMetrics(
            metric=ndcg_val,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=inf_ms,
            risk_penalty=float(min(1.0, max(0.0, ndcg_std))),
            robustness_drop=float(rob_drop),
            metric_name=self.metric_name,
            higher_is_better=True,
            raw_metric=ndcg_val,
            extra={"ndcg_std": ndcg_std},
        )
        return metrics, {"ndcg_at_10": ndcg_val, "ndcg_std": ndcg_std, "robustness_drop": rob_drop}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        data = np.load(str(oracle_state["npz_path"]))
        X_tr = np.asarray(data["X_tr"], dtype=np.float64)
        y_tr = np.asarray(data["y_tr"], dtype=np.float64)
        X_hold = np.asarray(data["X_hold"], dtype=np.float64)
        y_hold = np.asarray(data["y_hold"], dtype=np.float64)
        q_hold = np.asarray(data["q_hold"], dtype=np.int64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        model: Any = getattr(mod, "build_ranker")({"seed": int(seed), "n_features": int(X_tr.shape[1])})
        model.fit(X_tr, y_tr)
        preds = np.asarray(model.predict(X_hold), dtype=np.float64).ravel()
        hold_ndcg, hold_std = _mean_group_ndcg(y_hold, preds, q_hold, k=10)
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": hold_ndcg,
            "ndcg_std": hold_std,
            "n_holdout_rows": int(len(y_hold)),
        }
