"""Immutable anomaly & behavioral-drift detection oracle harness (`anomaly`).

Evaluates unsupervised/semi-supervised anomaly detectors across three realistic
anomaly regimes (point bursts, contextual correlation breaks, and subtle covariance
regime shifts) on locked normal-training, validation, and sealed-holdout splits.
Directly lays the statistical anomaly-vetting foundation for behavioral break-in /
break-out telemetry detection.
"""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_ANOMALY_BASELINE = '''"""ACDSO Autoresearch Anomaly Detector Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class BaselineIsolationDetector:
    """Standardized IsolationForest anomaly detector."""

    def __init__(self, seed: int = 42) -> None:
        self._scaler = StandardScaler()
        self._model = IsolationForest(
            n_estimators=100,
            contamination=0.08,
            random_state=int(seed),
            n_jobs=1,
        )

    def fit(self, X_train: np.ndarray[Any, Any]) -> "BaselineIsolationDetector":
        Xs = self._scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        self._model.fit(Xs)
        return self

    def decision_score(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        return np.asarray(-self._model.score_samples(Xs), dtype=np.float64)


def build_anomaly_detector(context: Mapping[str, Any]) -> BaselineIsolationDetector:
    return BaselineIsolationDetector(seed=int(context.get("seed", 42)))
'''

_ANOMALY_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Ledoit-Wolf style regularized Mahalanobis + PCA reconstruction residual detector",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler


class MahalanobisPCADetector:
    """Combines shrunk Mahalanobis distance with PCA subspace reconstruction error."""

    def __init__(self, n_components: int = 4) -> None:
        self._scaler = RobustScaler()
        self._cov = LedoitWolf()
        self._n_components = int(n_components)
        self._pca = PCA(n_components=self._n_components)
        self._m_scale = 1.0
        self._r_scale = 1.0

    def fit(self, X_train: np.ndarray[Any, Any]) -> "MahalanobisPCADetector":
        Xs = self._scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        self._cov.fit(Xs)
        k = max(1, min(self._n_components, Xs.shape[1] - 1))
        self._pca = PCA(n_components=k)
        Z = self._pca.fit_transform(Xs)
        rec = self._pca.inverse_transform(Z)
        res_tr = np.mean((Xs - rec) ** 2, axis=1)
        mah_tr = np.sqrt(np.maximum(0.0, self._cov.mahalanobis(Xs)))
        self._m_scale = max(float(np.std(mah_tr)), 1e-6)
        self._r_scale = max(float(np.std(res_tr)), 1e-6)
        return self

    def decision_score(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        mah = np.sqrt(np.maximum(0.0, self._cov.mahalanobis(Xs))) / self._m_scale
        rec = self._pca.inverse_transform(self._pca.transform(Xs))
        res = np.mean((Xs - rec) ** 2, axis=1) / self._r_scale
        return np.asarray(0.65 * mah + 0.35 * res, dtype=np.float64)


def build_anomaly_detector(context: Mapping[str, Any]) -> MahalanobisPCADetector:
    return MahalanobisPCADetector(n_components=4)
''',
    ),
    (
        "RobustScaler + LocalOutlierFactor(novelty=True, n_neighbors=24) + Mahalanobis ensemble",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler


class HybridLOFMahalanobisDetector:
    """Blends local density outlier score with global covariance Mahalanobis distance."""

    def __init__(self, n_neighbors: int = 24) -> None:
        self._scaler = RobustScaler()
        self._lof = LocalOutlierFactor(n_neighbors=int(n_neighbors), novelty=True, n_jobs=1)
        self._cov = LedoitWolf()
        self._l_med = 0.0
        self._l_iqr = 1.0
        self._m_med = 0.0
        self._m_iqr = 1.0

    def fit(self, X_train: np.ndarray[Any, Any]) -> "HybridLOFMahalanobisDetector":
        Xs = self._scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        self._lof.fit(Xs)
        self._cov.fit(Xs)
        l_tr = -self._lof.score_samples(Xs)
        m_tr = np.sqrt(np.maximum(0.0, self._cov.mahalanobis(Xs)))
        self._l_med = float(np.median(l_tr))
        self._l_iqr = max(float(np.percentile(l_tr, 75) - np.percentile(l_tr, 25)), 1e-6)
        self._m_med = float(np.median(m_tr))
        self._m_iqr = max(float(np.percentile(m_tr, 75) - np.percentile(m_tr, 25)), 1e-6)
        return self

    def decision_score(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        l_sc = (-self._lof.score_samples(Xs) - self._l_med) / self._l_iqr
        m_sc = (np.sqrt(np.maximum(0.0, self._cov.mahalanobis(Xs))) - self._m_med) / self._m_iqr
        return np.asarray(0.55 * m_sc + 0.45 * l_sc, dtype=np.float64)


def build_anomaly_detector(context: Mapping[str, Any]) -> HybridLOFMahalanobisDetector:
    return HybridLOFMahalanobisDetector(n_neighbors=24)
''',
    ),
    (
        "Elliptic + IsolationForest + Mahalanobis rank-calibrated ensemble",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


class CalibratedCovarianceForestDetector:
    """Rank-normalized ensemble of LedoitWolf Mahalanobis and IsolationForest."""

    def __init__(self, seed: int = 42) -> None:
        self._scaler = RobustScaler()
        self._cov = LedoitWolf()
        self._iforest = IsolationForest(n_estimators=120, random_state=int(seed), n_jobs=1)
        self._m_mu = 0.0
        self._m_sd = 1.0
        self._f_mu = 0.0
        self._f_sd = 1.0

    def fit(self, X_train: np.ndarray[Any, Any]) -> "CalibratedCovarianceForestDetector":
        Xs = self._scaler.fit_transform(np.asarray(X_train, dtype=np.float64))
        self._cov.fit(Xs)
        self._iforest.fit(Xs)
        m_tr = np.sqrt(np.maximum(0.0, self._cov.mahalanobis(Xs)))
        f_tr = -self._iforest.score_samples(Xs)
        self._m_mu = float(np.mean(m_tr))
        self._m_sd = max(float(np.std(m_tr)), 1e-6)
        self._f_mu = float(np.mean(f_tr))
        self._f_sd = max(float(np.std(f_tr)), 1e-6)
        return self

    def decision_score(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        m_z = (np.sqrt(np.maximum(0.0, self._cov.mahalanobis(Xs))) - self._m_mu) / self._m_sd
        f_z = (-self._iforest.score_samples(Xs) - self._f_mu) / self._f_sd
        return np.asarray(0.70 * m_z + 0.30 * f_z, dtype=np.float64)


def build_anomaly_detector(context: Mapping[str, Any]) -> CalibratedCovarianceForestDetector:
    return CalibratedCovarianceForestDetector(seed=int(context.get("seed", 42)))
''',
    ),
)


def _generate_telemetry_regime_data(
    rng: np.random.Generator,
    *,
    n_normal: int,
    n_anom: int,
    n_features: int = 10,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Generate correlated normal telemetry + 3 anomaly modes (burst, correlation-break, shift)."""
    latent = rng.normal(0.0, 1.0, size=(n_normal, 3))
    proj = np.asarray(
        [
            [1.0, 0.2, 0.0, 0.8, -0.5, 0.3, 0.1, -0.2, 0.6, 0.0],
            [0.0, 0.9, -0.4, 0.3, 0.7, -0.2, 0.5, 0.4, -0.1, 0.3],
            [0.2, -0.3, 0.8, -0.1, 0.2, 0.9, -0.6, 0.5, 0.2, -0.7],
        ],
        dtype=np.float64,
    )
    X_norm = latent @ proj + rng.normal(0.0, 0.18, size=(n_normal, n_features))

    if n_anom <= 0:
        return X_norm, np.zeros(n_normal, dtype=np.int64)

    n1 = n_anom // 3
    n2 = n_anom // 3
    n3 = n_anom - n1 - n2

    # Mode 1: Localized point burst on subset of channels
    lat1 = rng.normal(0.0, 1.0, size=(n1, 3))
    X_a1 = lat1 @ proj + rng.normal(0.0, 0.18, size=(n1, n_features))
    X_a1[:, 0] += rng.choice([-1.0, 1.0], size=n1) * rng.uniform(2.0, 3.2, size=n1)
    X_a1[:, 5] -= rng.uniform(1.5, 2.5, size=n1)

    # Mode 2: Subtle correlation break (each marginal stays inside normal range, covariance violated!)
    lat2 = rng.normal(0.0, 0.9, size=(n2, 3))
    X_a2 = lat2 @ proj + rng.normal(0.0, 0.18, size=(n2, n_features))
    X_a2[:, 3] = -X_a2[:, 3] + rng.normal(0.0, 0.15, size=n2)
    X_a2[:, 4] = -X_a2[:, 4] + rng.normal(0.0, 0.15, size=n2)

    # Mode 3: Multi-channel covert drift
    lat3 = rng.normal(0.0, 1.0, size=(n3, 3))
    X_a3 = lat3 @ proj + rng.normal(0.0, 0.22, size=(n3, n_features))
    drift = np.asarray([0.7, -0.7, 0.8, -0.6, 0.5, -0.7, 0.8, -0.5, 0.6, -0.6], dtype=np.float64)
    X_a3 = X_a3 + drift

    X = np.vstack([X_norm, X_a1, X_a2, X_a3])
    y = np.concatenate([np.zeros(n_normal, dtype=np.int64), np.ones(n_anom, dtype=np.int64)])
    perm = rng.permutation(len(y))
    return X[perm], y[perm]


def _far_at_recall(y_true: np.ndarray[Any, Any], scores: np.ndarray[Any, Any], target_recall: float = 0.90) -> float:
    """Compute False-Alarm Rate (FPR) at ``target_recall``."""
    pos_scores = scores[y_true == 1]
    neg_scores = scores[y_true == 0]
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.0
    thresh = float(np.quantile(pos_scores, max(0.0, 1.0 - target_recall)))
    return float(np.mean(neg_scores >= thresh))


class AnomalyHarness(DomainHarness):
    """Immutable anomaly & telemetry-drift detection oracle harness."""

    domain = "anomaly"
    metric_name = "pr_auc"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _ANOMALY_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _ANOMALY_MUTATIONS

    def locked_signatures(self, oracle_state: Mapping[str, Any]) -> Tuple[str, ...]:
        return ("def build_anomaly_detector(context):",)

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(config.seed))

        X_tr, _ = _generate_telemetry_regime_data(rng, n_normal=480, n_anom=0)
        X_val, y_val = _generate_telemetry_regime_data(rng, n_normal=320, n_anom=48)
        X_hold, y_hold = _generate_telemetry_regime_data(rng, n_normal=320, n_anom=48)

        npz_path = oracle_dir / "anomaly_splits.npz"
        np.savez(
            npz_path,
            X_train=X_tr,
            X_val=X_val,
            y_val=y_val,
            X_hold=X_hold,
            y_hold=y_hold,
        )
        meta_path = oracle_dir / "oracle_state.json"
        meta: Dict[str, Any] = {
            "domain": self.domain,
            "npz_path": str(npz_path.resolve()),
            "n_train": int(X_tr.shape[0]),
            "n_val": int(X_val.shape[0]),
            "n_holdout": int(X_hold.shape[0]),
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
        from sklearn.metrics import average_precision_score

        data = np.load(str(oracle_state["npz_path"]))
        X_tr = np.asarray(data["X_train"], dtype=np.float64)
        X_val = np.asarray(data["X_val"], dtype=np.float64)
        y_val = np.asarray(data["y_val"], dtype=np.int64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_anomaly_detector", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_anomaly_detector(context)")

        det: Any = build_fn({"seed": int(seed), "n_features": int(X_tr.shape[1])})
        tracemalloc.start()
        t0 = time.perf_counter()
        det.fit(X_tr)
        train_time_s = max(1e-6, time.perf_counter() - t0)

        t_inf = time.perf_counter()
        scores = np.asarray(det.decision_score(X_val), dtype=np.float64).ravel()
        inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_val))
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        if scores.shape[0] != y_val.shape[0] or not np.all(np.isfinite(scores)):
            raise ValueError("Anomaly detector produced invalid shape or non-finite scores.")

        pr_auc = float(average_precision_score(y_val, scores))
        far90 = _far_at_recall(y_val, scores, target_recall=0.90)

        # Robustness stress test: sensor noise + slight scale perturbation
        rng_stress = np.random.default_rng(int(seed) + 7919)
        X_stress = X_val * 1.03 + rng_stress.normal(0.0, 0.12, size=X_val.shape)
        sc_stress = np.asarray(det.decision_score(X_stress), dtype=np.float64).ravel()
        if not np.all(np.isfinite(sc_stress)):
            rob_drop = 1.0
        else:
            pr_stress = float(average_precision_score(y_val, sc_stress))
            rob_drop = max(0.0, min(1.0, pr_auc - pr_stress))

        metrics = TrialMetrics(
            metric=pr_auc,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=inf_ms,
            risk_penalty=float(min(1.0, max(0.0, far90))),
            robustness_drop=float(rob_drop),
            metric_name=self.metric_name,
            higher_is_better=True,
            raw_metric=pr_auc,
            extra={"far_at_90_recall": far90},
        )
        return metrics, {"pr_auc": pr_auc, "far_at_90_recall": far90, "robustness_drop": rob_drop}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        from sklearn.metrics import average_precision_score

        data = np.load(str(oracle_state["npz_path"]))
        X_tr = np.asarray(data["X_train"], dtype=np.float64)
        X_hold = np.asarray(data["X_hold"], dtype=np.float64)
        y_hold = np.asarray(data["y_hold"], dtype=np.int64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        det: Any = getattr(mod, "build_anomaly_detector")({"seed": int(seed), "n_features": int(X_tr.shape[1])})
        det.fit(X_tr)
        scores = np.asarray(det.decision_score(X_hold), dtype=np.float64).ravel()
        hold_pr = float(average_precision_score(y_hold, scores))
        hold_far = _far_at_recall(y_hold, scores, target_recall=0.90)
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": hold_pr,
            "far_at_90_recall": hold_far,
            "n_holdout_rows": int(len(y_hold)),
        }
