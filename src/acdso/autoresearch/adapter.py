"""Sklearn-native ``AutoresearchPipelineEstimator`` & ``AutoresearchAdapter`` for ``ACDSOMetaOptimizer``.

Guarantees 100% ``sklearn.base.clone()`` and ``pickle`` compatibility across subprocess
boundaries by parameterizing importable ``BaseEstimator`` classes on
``(experiment_code, ast_sha256, task, random_state)`` and re-verifying AST + SHA-256
before materializing the allowlisted sklearn Pipeline via ``importlib.util``.
"""

from __future__ import annotations

import importlib.util
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone

if TYPE_CHECKING:
    class _BaseEstimatorBase:
        def get_params(self, deep: bool = True) -> Dict[str, Any]: ...
        def set_params(self, **params: Any) -> Any: ...

    class _ClassifierMixinBase:
        def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float: ...

    class _RegressorMixinBase:
        def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float: ...
else:
    from sklearn.base import BaseEstimator as _BaseEstimatorBase
    from sklearn.base import ClassifierMixin as _ClassifierMixinBase
    from sklearn.base import RegressorMixin as _RegressorMixinBase

from acdso.autoresearch.ast_policy import validate_experiment_code_ast
from acdso.autoresearch.engine import AutoresearchEngine
from acdso.autoresearch.spec import AutoresearchConfig, BudgetLimits
from acdso.integrations.base import BaseAutoMLAdapter, CandidateSource


def _materialize_verified_pipeline(
    experiment_code: str,
    expected_sha256: str,
    *,
    task: str,
    n_samples: int,
    n_features: int,
    random_state: int,
) -> Any:
    """Re-verify AST + SHA-256 and materialize ``build_pipeline(context)`` via ``importlib.util``."""
    ast_res = validate_experiment_code_ast(experiment_code, domain="tabular")
    if not ast_res.valid:
        raise ValueError(
            "AutoresearchPipelineEstimator refused unverified code: " + "; ".join(ast_res.violations)
        )
    if expected_sha256 and ast_res.code_sha256 != expected_sha256:
        raise ValueError(
            f"AutoresearchPipelineEstimator SHA-256 mismatch: expected {expected_sha256[:12]}, got {ast_res.code_sha256[:12]}"
        )

    with tempfile.TemporaryDirectory(prefix="acdso_ar_est_") as td:
        mod_path = Path(td) / "experiment.py"
        mod_path.write_text(experiment_code, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(
            f"_acdso_ar_mat_{ast_res.code_sha256[:12]}",
            str(mod_path),
        )
        if spec is None or spec.loader is None:
            raise ImportError("Failed to create module spec for verified experiment.py")
        mod = importlib.util.module_from_spec(spec)
        loader: Any = spec.loader
        loader.exec_module(mod)
        build_fn = getattr(mod, "build_pipeline", None)
        if not callable(build_fn):
            raise ValueError("Verified experiment.py missing callable build_pipeline(context)")
        pipe = build_fn(
            {
                "task": task,
                "n_samples": int(n_samples),
                "n_features": int(n_features),
                "seed": int(random_state),
            }
        )
        return clone(pipe)


class AutoresearchPipelineEstimator(_BaseEstimatorBase):
    """Clone- and pickle-safe sklearn estimator backed by a verified autoresearch ``experiment.py``."""

    def __init__(
        self,
        experiment_code: str,
        ast_sha256: str,
        task: str = "classification",
        random_state: int = 42,
    ) -> None:
        self.experiment_code = experiment_code
        self.ast_sha256 = ast_sha256
        self.task = task
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "AutoresearchPipelineEstimator":
        X_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        n_samples = int(X_arr.shape[0])
        n_features = int(X_arr.shape[1]) if X_arr.ndim >= 2 else 1
        pipe = _materialize_verified_pipeline(
            self.experiment_code,
            self.ast_sha256,
            task=self.task,
            n_samples=n_samples,
            n_features=n_features,
            random_state=int(self.random_state),
        )
        pipe.fit(X_arr, y_arr)
        self.estimator_ = pipe
        if self.task == "classification":
            self.classes_ = getattr(pipe, "classes_", np.unique(y_arr))
        return self

    def predict(self, X: Any) -> np.ndarray[Any, Any]:
        X_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        return np.asarray(self.estimator_.predict(X_arr))

    def predict_proba(self, X: Any) -> np.ndarray[Any, Any]:
        if not hasattr(self.estimator_, "predict_proba"):
            raise AttributeError("Underlying autoresearch estimator does not implement predict_proba().")
        X_arr = X.to_numpy(dtype=np.float64) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        return np.asarray(self.estimator_.predict_proba(X_arr))


class AutoresearchClassifier(_ClassifierMixinBase, AutoresearchPipelineEstimator):
    """Sklearn ClassifierMixin subclass for ``ACDSOMetaOptimizer`` classification pipelines."""

    def __init__(
        self,
        experiment_code: str,
        ast_sha256: str,
        task: str = "classification",
        random_state: int = 42,
    ) -> None:
        super().__init__(
            experiment_code=experiment_code,
            ast_sha256=ast_sha256,
            task=task,
            random_state=random_state,
        )


class AutoresearchRegressor(_RegressorMixinBase, AutoresearchPipelineEstimator):
    """Sklearn RegressorMixin subclass for ``ACDSOMetaOptimizer`` regression pipelines."""

    def __init__(
        self,
        experiment_code: str,
        ast_sha256: str,
        task: str = "regression",
        random_state: int = 42,
    ) -> None:
        super().__init__(
            experiment_code=experiment_code,
            ast_sha256=ast_sha256,
            task=task,
            random_state=random_state,
        )


class AutoresearchAdapter(BaseAutoMLAdapter):
    """``ACDSOMetaOptimizer`` adapter powered by ACDSO's autonomous edit-sandbox-ratchet loop."""

    def __init__(
        self,
        *,
        max_trials: int = 3,
        time_budget_s: float = 30.0,
        ratchet_mode: str = "scalar_constrained",
        proposer_mode: str = "auto",
        sandbox_backend: str = "auto",
        scorer: str = "auto",
        cv: int = 3,
        cv_strategy: str = "auto",
        groups: Optional[Sequence[Any]] = None,
        max_peak_mem_mb: float = 1024.0,
        max_latency_ms_per_row: float = 50.0,
        local_root: Optional[Path] = None,
        top_k: int = 3,
        random_state: Optional[int] = 42,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            name="autoresearch",
            top_k=max(1, int(top_k)),
            random_state=random_state if random_state is not None else 42,
            verbose=verbose,
        )
        self.max_trials = max(1, int(max_trials))
        self.time_budget_s = float(time_budget_s)
        self.ratchet_mode = ratchet_mode
        self.proposer_mode = proposer_mode
        self.sandbox_backend = sandbox_backend
        self.scorer = scorer
        self.cv = max(2, int(cv))
        self.cv_strategy = cv_strategy
        self.groups = list(groups) if groups is not None else None
        self.max_peak_mem_mb = float(max_peak_mem_mb)
        self.max_latency_ms_per_row = float(max_latency_ms_per_row)
        self.local_root = Path(local_root).resolve() if local_root is not None else None

    def is_available(self) -> bool:
        return True

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        t0 = time.perf_counter()
        if isinstance(X, pd.DataFrame):
            X_df = X.select_dtypes(include=["number", "bool"]).copy()
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            X_df = pd.DataFrame(arr, columns=pd.Index([f"f{i}" for i in range(arr.shape[1])]))

        y_arr = np.asarray(y).ravel()
        ds_df = X_df.copy()
        ds_df["__acdso_target__"] = y_arr

        norm_task = "classification" if str(task).strip().lower() == "classification" else "regression"
        est_cls = AutoresearchClassifier if norm_task == "classification" else AutoresearchRegressor
        seed = int(self.random_state if self.random_state is not None else 42)

        temp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
        if self.local_root is not None:
            work_root = self.local_root
            work_root.mkdir(parents=True, exist_ok=True)
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="acdso_ar_adapter_", ignore_cleanup_errors=True)
            work_root = Path(temp_ctx.name)

        try:
            csv_path = work_root / f"adapter_dataset_{seed}.csv"
            ds_df.to_csv(csv_path, index=False)

            budget = BudgetLimits(
                time_budget_s=self.time_budget_s,
                max_train_time_s=self.time_budget_s,
                max_peak_mem_mb=self.max_peak_mem_mb,
                max_latency_ms_per_row=self.max_latency_ms_per_row,
            )
            cfg = AutoresearchConfig(
                domain="tabular",
                local_root=work_root,
                budget=budget,
                max_trials=self.max_trials,
                ratchet_mode=self.ratchet_mode,
                sandbox_backend=self.sandbox_backend,
                proposer_mode=self.proposer_mode,
                seed=seed,
                dataset_path=csv_path,
                target_col="__acdso_target__",
                task=norm_task,
                scorer=self.scorer,
                cv=self.cv,
            )
            engine = AutoresearchEngine(cfg)
            engine.init_session(run_baseline=True)

            kept_snapshots: List[Tuple[int, str, str, float, str]] = []
            # Record baseline snapshot
            base_code = engine.git_workspace.read_target()
            base_ast = validate_experiment_code_ast(base_code, domain="tabular")
            if engine.records and engine.records[0].metric is not None and base_ast.valid:
                kept_snapshots.append(
                    (
                        0,
                        base_code,
                        base_ast.code_sha256,
                        float(engine.records[0].metric),
                        engine.records[0].description,
                    )
                )

            def _capture(rec: Any) -> None:
                if rec.status == "keep" and rec.metric is not None:
                    c_code = engine.git_workspace.read_target()
                    c_ast = validate_experiment_code_ast(c_code, domain="tabular")
                    if c_ast.valid:
                        kept_snapshots.append(
                            (
                                int(rec.trial_id),
                                c_code,
                                c_ast.code_sha256,
                                float(rec.metric),
                                str(rec.description),
                            )
                        )

            summary = engine.run_loop(n_trials=self.max_trials, on_trial=_capture)
            kept_snapshots.sort(key=lambda item: item[3], reverse=True)

            sources: List[CandidateSource] = []
            seen_shas: set[str] = set()
            for rank, (tid, code, sha, score, desc) in enumerate(kept_snapshots, start=1):
                if sha in seen_shas:
                    continue
                seen_shas.add(sha)
                est = est_cls(
                    experiment_code=code,
                    ast_sha256=sha,
                    task=norm_task,
                    random_state=seed,
                )
                sources.append(
                    CandidateSource(
                        name=f"autoresearch_trial_{tid}_{sha[:8]}",
                        source=self.name,
                        estimator=est,
                        metadata={
                            "rank": rank,
                            "trial_id": tid,
                            "ast_sha256": sha,
                            "autoresearch_cv_score": score,
                            "description": desc,
                            "session_id": engine.session_id,
                            "oracle_sha256": engine.oracle_sha256,
                        },
                    )
                )
                if len(sources) >= self.top_k:
                    break

            self._generation_time = time.perf_counter() - t0
            self._generation_metadata = {
                "session_id": engine.session_id,
                "trials_run": summary["trials_run"],
                "keeps": summary["keeps"],
                "best_metric": summary["best_metric"],
            }
            return sources
        finally:
            if temp_ctx is not None:
                try:
                    temp_ctx.cleanup()
                except OSError:
                    pass
