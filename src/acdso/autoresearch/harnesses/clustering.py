"""Immutable unsupervised clustering oracle harness (`clustering`)."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_CLUSTERING_BASELINE = '''"""ACDSO Autoresearch Clustering Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class BaselineKMeansClusterer:
    def __init__(self, n_clusters: int = 3, seed: int = 42) -> None:
        self._scaler = StandardScaler()
        self._model = KMeans(n_clusters=int(n_clusters), n_init=10, random_state=int(seed))

    def fit_predict(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.fit_transform(np.asarray(X, dtype=np.float64))
        return np.asarray(self._model.fit_predict(Xs), dtype=np.int64)


def build_clusterer(context: Mapping[str, Any]) -> BaselineKMeansClusterer:
    return BaselineKMeansClusterer(n_clusters=3, seed=int(context.get("seed", 42)))
'''

_CLUSTERING_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "RobustScaler + GaussianMixture(n_components=4, covariance_type='full')",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler


class RobustGMMClusterer:
    def __init__(self, n_components: int = 4, seed: int = 42) -> None:
        self._scaler = RobustScaler()
        self._gmm = GaussianMixture(
            n_components=int(n_components),
            covariance_type="full",
            n_init=3,
            random_state=int(seed),
        )

    def fit_predict(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.fit_transform(np.asarray(X, dtype=np.float64))
        return np.asarray(self._gmm.fit_predict(Xs), dtype=np.int64)


def build_clusterer(context: Mapping[str, Any]) -> RobustGMMClusterer:
    return RobustGMMClusterer(n_components=4, seed=int(context.get("seed", 42)))
''',
    ),
    (
        "StandardScaler + KMeans(n_clusters=4, n_init=20)",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class TunedKMeans4Clusterer:
    def __init__(self, seed: int = 42) -> None:
        self._scaler = StandardScaler()
        self._model = KMeans(n_clusters=4, n_init=20, random_state=int(seed))

    def fit_predict(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.fit_transform(np.asarray(X, dtype=np.float64))
        return np.asarray(self._model.fit_predict(Xs), dtype=np.int64)


def build_clusterer(context: Mapping[str, Any]) -> TunedKMeans4Clusterer:
    return TunedKMeans4Clusterer(seed=int(context.get("seed", 42)))
''',
    ),
    (
        "StandardScaler + PCA(n_components=4) + AgglomerativeClustering(n_clusters=4, ward)",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class PCAWardClusterer:
    def fit_predict(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = StandardScaler().fit_transform(np.asarray(X, dtype=np.float64))
        k = max(2, min(4, Xs.shape[1]))
        Z = PCA(n_components=k).fit_transform(Xs)
        return np.asarray(AgglomerativeClustering(n_clusters=4, linkage="ward").fit_predict(Z), dtype=np.int64)


def build_clusterer(context: Mapping[str, Any]) -> PCAWardClusterer:
    return PCAWardClusterer()
''',
    ),
)


def _generate_multi_geometry_clusters(rng: np.random.Generator, n_per_cluster: int = 90) -> np.ndarray[Any, Any]:
    centers = np.asarray(
        [
            [-3.5, -2.5, 0.5, 0.0, 1.0, -0.5],
            [3.2, -2.0, -1.5, 1.2, -0.8, 0.4],
            [0.0, 3.6, 1.8, -1.4, 0.5, 1.1],
            [-2.8, 2.8, -2.2, 2.0, -1.5, -1.2],
        ],
        dtype=np.float64,
    )
    blocks = [
        rng.normal(loc=c, scale=[0.55, 0.65, 0.45, 0.5, 0.6, 0.5], size=(n_per_cluster, 6))
        for c in centers
    ]
    X = np.vstack(blocks)
    return X[rng.permutation(len(X))]


class ClusteringHarness(DomainHarness):
    """Immutable unsupervised clustering oracle harness."""

    domain = "clustering"
    metric_name = "silhouette_score"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _CLUSTERING_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _CLUSTERING_MUTATIONS

    def locked_signatures(self, oracle_state: Mapping[str, Any]) -> Tuple[str, ...]:
        return ("def build_clusterer(context):",)

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(config.seed))
        X_val = _generate_multi_geometry_clusters(rng, n_per_cluster=90)
        X_hold = _generate_multi_geometry_clusters(rng, n_per_cluster=90)

        npz_path = oracle_dir / "clustering_splits.npz"
        np.savez(npz_path, X_val=X_val, X_hold=X_hold)
        meta_path = oracle_dir / "oracle_state.json"
        meta: Dict[str, Any] = {
            "domain": self.domain,
            "npz_path": str(npz_path.resolve()),
            "n_val": int(X_val.shape[0]),
            "n_holdout": int(X_hold.shape[0]),
            "n_features": int(X_val.shape[1]),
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
        from sklearn.metrics import adjusted_rand_score, silhouette_score
        from sklearn.preprocessing import StandardScaler

        data = np.load(str(oracle_state["npz_path"]))
        X_val = np.asarray(data["X_val"], dtype=np.float64)
        X_eval = StandardScaler().fit_transform(X_val)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_clusterer", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_clusterer(context)")

        tracemalloc.start()
        t0 = time.perf_counter()
        est: Any = build_fn({"seed": int(seed), "n_features": int(X_val.shape[1])})
        labels = np.asarray(est.fit_predict(X_val), dtype=np.int64).ravel()
        elapsed = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        uniq, counts = np.unique(labels, return_counts=True)
        if labels.shape[0] != X_val.shape[0] or uniq.size < 2 or uniq.size >= X_val.shape[0]:
            raise ValueError(f"Clusterer must assign between 2 and N-1 clusters (got {uniq.size}).")

        sil = float(silhouette_score(X_eval, labels))
        tiny_frac = float(np.sum(counts < max(3, int(0.03 * len(labels)))) / max(1, uniq.size))

        # Bootstrap stability (ARI under mild noise perturbation)
        rng_b = np.random.default_rng(int(seed) + 313)
        X_pert = X_val + rng_b.normal(0.0, 0.10, size=X_val.shape)
        est2: Any = build_fn({"seed": int(seed) + 1, "n_features": int(X_val.shape[1])})
        labels2 = np.asarray(est2.fit_predict(X_pert), dtype=np.int64).ravel()
        ari = float(adjusted_rand_score(labels, labels2)) if labels2.shape == labels.shape else 0.0
        rob_drop = max(0.0, min(1.0, 1.0 - max(0.0, ari)))

        metrics = TrialMetrics(
            metric=sil,
            train_time_s=elapsed,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=(elapsed * 1000.0) / max(1, len(X_val)),
            risk_penalty=float(min(1.0, max(0.0, tiny_frac))),
            robustness_drop=float(rob_drop),
            metric_name=self.metric_name,
            higher_is_better=True,
            raw_metric=sil,
            extra={"n_clusters_found": int(uniq.size), "stability_ari": ari},
        )
        return metrics, {"silhouette_score": sil, "n_clusters_found": int(uniq.size), "stability_ari": ari}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        from sklearn.metrics import silhouette_score
        from sklearn.preprocessing import StandardScaler

        data = np.load(str(oracle_state["npz_path"]))
        X_hold = np.asarray(data["X_hold"], dtype=np.float64)
        X_eval = StandardScaler().fit_transform(X_hold)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        est: Any = getattr(mod, "build_clusterer")({"seed": int(seed), "n_features": int(X_hold.shape[1])})
        labels = np.asarray(est.fit_predict(X_hold), dtype=np.int64).ravel()
        sil = float(silhouette_score(X_eval, labels))
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": sil,
            "n_holdout_rows": int(len(X_hold)),
        }
