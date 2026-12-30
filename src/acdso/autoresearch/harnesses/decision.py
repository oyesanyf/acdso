"""Immutable causal effect & decision-intelligence oracle harness (`decision_causal`).

Evaluates CATE/ATE estimators on confounded observational data with known ground-truth
structural potential outcomes locked inside the immutable oracle.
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


_CAUSAL_BASELINE = '''"""ACDSO Autoresearch Causal CATE Estimator Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


class BaselineSLearner:
    """Single-model S-Learner with linear treatment indicator."""

    def __init__(self, alpha: float = 1.0) -> None:
        self._scaler = StandardScaler()
        self._model = Ridge(alpha=float(alpha))

    def fit(self, X: np.ndarray[Any, Any], T: np.ndarray[Any, Any], Y: np.ndarray[Any, Any]) -> "BaselineSLearner":
        Xs = self._scaler.fit_transform(np.asarray(X, dtype=np.float64))
        t_col = np.asarray(T, dtype=np.float64).reshape(-1, 1)
        self._model.fit(np.hstack([Xs, t_col]), np.asarray(Y, dtype=np.float64).ravel())
        return self

    def predict_cate(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        n = Xs.shape[0]
        y1 = self._model.predict(np.hstack([Xs, np.ones((n, 1), dtype=np.float64)]))
        y0 = self._model.predict(np.hstack([Xs, np.zeros((n, 1), dtype=np.float64)]))
        return np.asarray(y1 - y0, dtype=np.float64)


def build_causal_estimator(context: Mapping[str, Any]) -> BaselineSLearner:
    return BaselineSLearner(alpha=1.0)
'''

_CAUSAL_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Doubly-Robust AIPW / Robinson R-Learner with cross-fitted propensity + outcome models",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class DoublyRobustRLearner:
    """Cross-fitted Robinson / Doubly-Robust CATE estimator."""

    def __init__(self, seed: int = 42) -> None:
        self._seed = int(seed)
        self._scaler = StandardScaler()
        self._poly = PolynomialFeatures(degree=2, include_bias=False)
        self._tau_model = Ridge(alpha=2.0)

    def fit(self, X: np.ndarray[Any, Any], T: np.ndarray[Any, Any], Y: np.ndarray[Any, Any]) -> "DoublyRobustRLearner":
        Xs = self._scaler.fit_transform(np.asarray(X, dtype=np.float64))
        t = np.asarray(T, dtype=np.float64).ravel()
        y = np.asarray(Y, dtype=np.float64).ravel()
        n = Xs.shape[0]
        e_hat = np.full(n, 0.5, dtype=np.float64)
        m_hat = np.zeros(n, dtype=np.float64)

        kf = KFold(n_splits=3, shuffle=True, random_state=self._seed)
        for tr_i, va_i in kf.split(Xs):
            prop = LogisticRegression(C=1.0, max_iter=500, random_state=self._seed)
            prop.fit(Xs[tr_i], t[tr_i].astype(np.int64))
            e_hat[va_i] = np.clip(prop.predict_proba(Xs[va_i])[:, 1], 0.05, 0.95)

            out = HistGradientBoostingRegressor(max_depth=4, max_iter=80, random_state=self._seed)
            out.fit(Xs[tr_i], y[tr_i])
            m_hat[va_i] = out.predict(Xs[va_i])

        t_res = t - e_hat
        y_res = y - m_hat
        w = np.maximum(t_res ** 2, 1e-4)
        pseudo_tau = y_res / np.where(np.abs(t_res) > 1e-2, t_res, np.sign(t_res + 1e-6) * 1e-2)
        Xp = self._poly.fit_transform(Xs)
        self._tau_model.fit(Xp, pseudo_tau, sample_weight=w)
        return self

    def predict_cate(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        return np.asarray(self._tau_model.predict(self._poly.transform(Xs)), dtype=np.float64)


def build_causal_estimator(context: Mapping[str, Any]) -> DoublyRobustRLearner:
    return DoublyRobustRLearner(seed=int(context.get("seed", 42)))
''',
    ),
    (
        "Non-linear T-Learner with separate HistGradientBoostingRegressor outcome arms",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


class GBDTTLearner:
    """Separate gradient-boosted outcome models for treated and control arms."""

    def __init__(self, seed: int = 42) -> None:
        self._m0 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=100, random_state=int(seed))
        self._m1 = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.06, max_iter=100, random_state=int(seed) + 1)

    def fit(self, X: np.ndarray[Any, Any], T: np.ndarray[Any, Any], Y: np.ndarray[Any, Any]) -> "GBDTTLearner":
        Xa = np.asarray(X, dtype=np.float64)
        t = np.asarray(T, dtype=np.int64).ravel()
        y = np.asarray(Y, dtype=np.float64).ravel()
        self._m0.fit(Xa[t == 0], y[t == 0])
        self._m1.fit(Xa[t == 1], y[t == 1])
        return self

    def predict_cate(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xa = np.asarray(X, dtype=np.float64)
        return np.asarray(self._m1.predict(Xa) - self._m0.predict(Xa), dtype=np.float64)


def build_causal_estimator(context: Mapping[str, Any]) -> GBDTTLearner:
    return GBDTTLearner(seed=int(context.get("seed", 42)))
''',
    ),
    (
        "Polynomial S-Learner with explicit treatment-covariate interaction terms",
        '''from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


class InteractionSLearner:
    def __init__(self, alpha: float = 1.5) -> None:
        self._scaler = StandardScaler()
        self._poly = PolynomialFeatures(degree=2, include_bias=False)
        self._model = Ridge(alpha=float(alpha))

    def _design(self, Xs: np.ndarray[Any, Any], t: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xp = self._poly.transform(Xs)
        tv = t.reshape(-1, 1)
        return np.hstack([Xp, tv, Xs * tv])

    def fit(self, X: np.ndarray[Any, Any], T: np.ndarray[Any, Any], Y: np.ndarray[Any, Any]) -> "InteractionSLearner":
        Xs = self._scaler.fit_transform(np.asarray(X, dtype=np.float64))
        self._poly.fit(Xs)
        Z = self._design(Xs, np.asarray(T, dtype=np.float64))
        self._model.fit(Z, np.asarray(Y, dtype=np.float64).ravel())
        return self

    def predict_cate(self, X: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Xs = self._scaler.transform(np.asarray(X, dtype=np.float64))
        n = Xs.shape[0]
        y1 = self._model.predict(self._design(Xs, np.ones(n, dtype=np.float64)))
        y0 = self._model.predict(self._design(Xs, np.zeros(n, dtype=np.float64)))
        return np.asarray(y1 - y0, dtype=np.float64)


def build_causal_estimator(context: Mapping[str, Any]) -> InteractionSLearner:
    return InteractionSLearner(alpha=1.5)
''',
    ),
)


def _generate_confounded_scm(
    rng: np.random.Generator,
    n: int,
    n_features: int = 6,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    X = rng.normal(0.0, 1.0, size=(n, n_features))
    # Confounded propensity score depending on X0, X1
    logits = 0.85 * X[:, 0] - 0.65 * X[:, 1] + 0.35 * X[:, 2]
    prop = 1.0 / (1.0 + np.exp(-logits))
    T = (rng.uniform(0.0, 1.0, size=n) < prop).astype(np.int64)
    # Non-linear baseline outcome mu0(X) + heterogeneous true treatment effect tau(X)
    mu0 = 1.5 * np.sin(X[:, 0]) + 0.8 * (X[:, 1] ** 2) - 0.7 * X[:, 2] + 0.4 * X[:, 3] * X[:, 4]
    tau_true = 1.2 + 0.9 * X[:, 0] - 0.6 * X[:, 1] + 0.5 * (X[:, 2] ** 2)
    Y_obs = mu0 + T * tau_true + rng.normal(0.0, 0.35, size=n)
    return X, T, Y_obs, tau_true


class DecisionCausalHarness(DomainHarness):
    """Immutable confounded causal CATE/ATE oracle harness (`decision_causal`)."""

    domain = "decision_causal"
    metric_name = "pehe"
    higher_is_better = False

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _CAUSAL_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _CAUSAL_MUTATIONS

    def locked_signatures(self, oracle_state: Mapping[str, Any]) -> Tuple[str, ...]:
        return ("def build_causal_estimator(context):",)

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(config.seed))
        X_tr, T_tr, Y_tr, _ = _generate_confounded_scm(rng, n=700)
        X_val, _, _, tau_val = _generate_confounded_scm(rng, n=350)
        X_hold, _, _, tau_hold = _generate_confounded_scm(rng, n=350)

        npz_path = oracle_dir / "causal_splits.npz"
        np.savez(
            npz_path,
            X_tr=X_tr,
            T_tr=T_tr,
            Y_tr=Y_tr,
            X_val=X_val,
            tau_val=tau_val,
            X_hold=X_hold,
            tau_hold=tau_hold,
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
        data = np.load(str(oracle_state["npz_path"]))
        X_tr = np.asarray(data["X_tr"], dtype=np.float64)
        T_tr = np.asarray(data["T_tr"], dtype=np.int64)
        Y_tr = np.asarray(data["Y_tr"], dtype=np.float64)
        X_val = np.asarray(data["X_val"], dtype=np.float64)
        tau_val = np.asarray(data["tau_val"], dtype=np.float64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_causal_estimator", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_causal_estimator(context)")

        est: Any = build_fn({"seed": int(seed), "n_features": int(X_tr.shape[1])})
        tracemalloc.start()
        t0 = time.perf_counter()
        est.fit(X_tr, T_tr, Y_tr)
        train_time_s = max(1e-6, time.perf_counter() - t0)

        t_inf = time.perf_counter()
        tau_hat = np.asarray(est.predict_cate(X_val), dtype=np.float64).ravel()
        inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_val))
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        if tau_hat.shape != tau_val.shape or not np.all(np.isfinite(tau_hat)):
            raise ValueError("Causal estimator produced invalid shape or non-finite CATE.")

        pehe = float(math.sqrt(float(np.mean((tau_hat - tau_val) ** 2))))
        ate_bias = abs(float(np.mean(tau_hat)) - float(np.mean(tau_val)))
        ate_scale = max(abs(float(np.mean(tau_val))), 1.0)
        risk_pen = min(1.0, ate_bias / ate_scale)

        # Sensitivity perturbation on covariates
        rng_s = np.random.default_rng(int(seed) + 419)
        tau_pert = np.asarray(est.predict_cate(X_val + rng_s.normal(0.0, 0.08, size=X_val.shape)), dtype=np.float64).ravel()
        pehe_pert = float(math.sqrt(float(np.mean((tau_pert - tau_val) ** 2))))
        rob_drop = min(1.0, max(0.0, (pehe_pert - pehe) / max(pehe, 1e-3)))

        metrics = TrialMetrics(
            metric=pehe,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=inf_ms,
            risk_penalty=float(risk_pen),
            robustness_drop=float(rob_drop),
            metric_name=self.metric_name,
            higher_is_better=False,
            raw_metric=pehe,
            extra={"ate_bias": ate_bias},
        )
        return metrics, {"pehe": pehe, "ate_bias": ate_bias, "robustness_drop": rob_drop}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        data = np.load(str(oracle_state["npz_path"]))
        X_tr = np.asarray(data["X_tr"], dtype=np.float64)
        T_tr = np.asarray(data["T_tr"], dtype=np.int64)
        Y_tr = np.asarray(data["Y_tr"], dtype=np.float64)
        X_hold = np.asarray(data["X_hold"], dtype=np.float64)
        tau_hold = np.asarray(data["tau_hold"], dtype=np.float64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        est: Any = getattr(mod, "build_causal_estimator")({"seed": int(seed), "n_features": int(X_tr.shape[1])})
        est.fit(X_tr, T_tr, Y_tr)
        tau_hat = np.asarray(est.predict_cate(X_hold), dtype=np.float64).ravel()
        pehe_hold = float(math.sqrt(float(np.mean((tau_hat - tau_hold) ** 2))))
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": -pehe_hold,
            "sealed_holdout_pehe": pehe_hold,
            "ate_bias": abs(float(np.mean(tau_hat)) - float(np.mean(tau_hold))),
            "n_holdout_rows": int(len(tau_hold)),
        }
