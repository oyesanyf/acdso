"""Immutable Physics-Informed (PINN) & Symbolic Physical Law Discovery autoresearch harnesses."""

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


_PINN_BASELINE = '''"""ACDSO Autoresearch Physics-Informed Regressor Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

from acdso.physics.pinn import ACDSOPhysicsInformedRegressor


def build_physics_model(context: Mapping[str, Any]) -> ACDSOPhysicsInformedRegressor:
    omega = float(context.get("omega", 2.0))
    seed = int(context.get("seed", 42))
    return ACDSOPhysicsInformedRegressor(
        law="harmonic_oscillator",
        law_params={"omega": omega},
        lambda_physics=5.0,
        alpha=1e-6,
        n_centers=24,
        n_collocation=96,
        random_state=seed,
    )
'''

_PINN_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Higher physics residual coupling (lambda_physics=25.0, n_centers=40, n_collocation=160)",
        '''from __future__ import annotations
from typing import Any, Mapping
from acdso.physics.pinn import ACDSOPhysicsInformedRegressor


def build_physics_model(context: Mapping[str, Any]) -> ACDSOPhysicsInformedRegressor:
    omega = float(context.get("omega", 2.0))
    seed = int(context.get("seed", 42))
    return ACDSOPhysicsInformedRegressor(
        law="harmonic_oscillator",
        law_params={"omega": omega},
        lambda_physics=25.0,
        alpha=1e-7,
        n_centers=40,
        n_collocation=160,
        random_state=seed,
    )
''',
    ),
    (
        "Tightly regularized RBF PINN (lambda_physics=50.0, n_centers=48, alpha=1e-8)",
        '''from __future__ import annotations
from typing import Any, Mapping
from acdso.physics.pinn import ACDSOPhysicsInformedRegressor


def build_physics_model(context: Mapping[str, Any]) -> ACDSOPhysicsInformedRegressor:
    omega = float(context.get("omega", 2.0))
    seed = int(context.get("seed", 42))
    return ACDSOPhysicsInformedRegressor(
        law="harmonic_oscillator",
        law_params={"omega": omega},
        lambda_physics=50.0,
        alpha=1e-8,
        n_centers=48,
        n_collocation=180,
        random_state=seed,
    )
''',
    ),
)

_SYMBOLIC_BASELINE = '''"""ACDSO Autoresearch Symbolic Physical Law Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Mapping

from acdso.physics.symbolic import ACDSOSymbolicRegressor


def build_physics_model(context: Mapping[str, Any]) -> ACDSOSymbolicRegressor:
    seed = int(context.get("seed", 42))
    return ACDSOSymbolicRegressor(
        max_terms=2,
        feature_units=context.get("feature_units"),
        target_unit=context.get("target_unit"),
        include_trig=False,
        include_exp_log=False,
        parsimony_weight=0.02,
        random_state=seed,
    )
'''

_SYMBOLIC_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Expand max_terms=3 with lower parsimony_weight=0.008 for kinetic + potential law recovery",
        '''from __future__ import annotations
from typing import Any, Mapping
from acdso.physics.symbolic import ACDSOSymbolicRegressor


def build_physics_model(context: Mapping[str, Any]) -> ACDSOSymbolicRegressor:
    seed = int(context.get("seed", 42))
    return ACDSOSymbolicRegressor(
        max_terms=3,
        feature_units=context.get("feature_units"),
        target_unit=context.get("target_unit"),
        include_trig=False,
        include_exp_log=False,
        parsimony_weight=0.008,
        random_state=seed,
    )
''',
    ),
    (
        "Allow trig basis + max_terms=4 + parsimony_weight=0.012",
        '''from __future__ import annotations
from typing import Any, Mapping
from acdso.physics.symbolic import ACDSOSymbolicRegressor


def build_physics_model(context: Mapping[str, Any]) -> ACDSOSymbolicRegressor:
    seed = int(context.get("seed", 42))
    return ACDSOSymbolicRegressor(
        max_terms=4,
        feature_units=context.get("feature_units"),
        target_unit=context.get("target_unit"),
        include_trig=True,
        include_exp_log=False,
        parsimony_weight=0.012,
        random_state=seed,
    )
''',
    ),
)


class PhysicsPinnHarness(DomainHarness):
    """Immutable harmonic-oscillator ODE PINN oracle (data RMSE + ODE residual + extrapolation holdout)."""

    domain = "physics_pinn"
    mutable_target_relpath = "experiment.py"
    metric_name = "physics_r2_score"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _PINN_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _PINN_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(config.seed))
        omega = 2.0
        # Training observations on [0, 3.2] with sparse noisy samples
        t_tr = np.linspace(0.0, 3.2, 48, dtype=np.float64).reshape(-1, 1)
        y_tr = np.cos(omega * t_tr[:, 0]) + rng.normal(0.0, 0.015, size=t_tr.shape[0])
        # Validation points across [0, 4.0]
        t_val = np.linspace(0.1, 4.0, 60, dtype=np.float64).reshape(-1, 1)
        y_val = np.cos(omega * t_val[:, 0])
        # Sealed holdout trajectory extending to [4.0, 4.8]
        t_hold = np.linspace(4.0, 4.8, 40, dtype=np.float64).reshape(-1, 1)
        y_hold = np.cos(omega * t_hold[:, 0])

        dev_path = oracle_dir / "pinn_dev.npz"
        hold_path = oracle_dir / "pinn_sealed_holdout.npz"
        meta_path = oracle_dir / "oracle_meta.json"
        np.savez(dev_path, t_tr=t_tr, y_tr=y_tr, t_val=t_val, y_val=y_val)
        np.savez(hold_path, t_hold=t_hold, y_hold=y_hold)
        meta = {
            "domain": self.domain,
            "omega": omega,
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
        arr = np.load(Path(str(oracle_state["dev_path"])))
        t_tr, y_tr = np.asarray(arr["t_tr"], dtype=np.float64), np.asarray(arr["y_tr"], dtype=np.float64)
        t_val, y_val = np.asarray(arr["t_val"], dtype=np.float64), np.asarray(arr["y_val"], dtype=np.float64)
        omega = float(oracle_state.get("omega", 2.0))

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_physics_model", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_physics_model(context)")

        model: Any = build_fn({"omega": omega, "seed": int(seed)})
        tracemalloc.start()
        t0 = time.perf_counter()
        model.fit(t_tr, y_tr)
        train_time_s = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        t_lat = time.perf_counter()
        y_pred = np.asarray(model.predict(t_val), dtype=np.float64).ravel()
        lat_ms = ((time.perf_counter() - t_lat) * 1000.0) / max(1, t_val.shape[0])
        if not bool(np.all(np.isfinite(y_pred))):
            raise ValueError("Non-finite PINN predictions (NaN fast-fail).")

        ss_res = float(np.sum((y_val - y_pred) ** 2))
        ss_tot = max(1e-12, float(np.sum((y_val - np.mean(y_val)) ** 2)))
        r2 = 1.0 - ss_res / ss_tot
        phys_res = float(getattr(model, "physics_residual_rms_", 0.0))
        if not math.isfinite(phys_res):
            phys_res = 1.0

        # Penalize physics ODE residual directly in composite score and risk
        score = float(r2 - 0.05 * min(phys_res, 10.0))
        risk_penalty = float(min(1.0, 0.1 * phys_res))
        # Boundary energy conservation drift check via finite difference velocity
        dt = float(t_val[1, 0] - t_val[0, 0])
        v_pred = np.gradient(y_pred, dt)
        energy = 0.5 * (v_pred**2 + (omega * y_pred) ** 2)
        energy_drift = float(np.std(energy) / max(float(np.mean(energy)), 1e-6))

        metrics = TrialMetrics(
            metric=score,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=lat_ms,
            risk_penalty=risk_penalty,
            robustness_drop=float(min(1.0, energy_drift)),
            metric_name=self.metric_name,
            higher_is_better=True,
            extra={"val_r2": r2, "physics_residual_rms": phys_res, "energy_drift": energy_drift},
        )
        return metrics, {"val_r2": r2, "physics_residual_rms": phys_res, "energy_drift": energy_drift}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        dev = np.load(Path(str(oracle_state["dev_path"])))
        hold = np.load(Path(str(oracle_state["sealed_holdout_path"])))
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath, "_acdso_ar_holdout_pinn")
        model = mod.build_physics_model({"omega": float(oracle_state.get("omega", 2.0)), "seed": int(seed)})
        model.fit(dev["t_tr"], dev["y_tr"])
        y_pred = np.asarray(model.predict(hold["t_hold"]), dtype=np.float64).ravel()
        y_true = np.asarray(hold["y_hold"], dtype=np.float64).ravel()
        rmse_h = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
        ss_tot = max(1e-12, float(np.sum((y_true - np.mean(y_true)) ** 2)))
        r2_h = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)
        return {"metric_name": self.metric_name, "sealed_holdout_score": r2_h, "holdout_rmse": rmse_h}


class PhysicsSymbolicHarness(DomainHarness):
    """Immutable dimensionally-aware symbolic physical law discovery oracle."""

    domain = "physics_symbolic"
    mutable_target_relpath = "experiment.py"
    metric_name = "symbolic_parsimony_r2"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _SYMBOLIC_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _SYMBOLIC_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(int(config.seed))

        # True dimensional law: E = 0.5 * m * v^2 + 9.81 * m * h (all Joules: kg*m^2/s^2)
        def _sample(n: int, scale: float) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
            m = rng.uniform(0.5, 4.0 * scale, size=n)
            v = rng.uniform(0.5, 5.0 * scale, size=n)
            h = rng.uniform(0.2, 3.0 * scale, size=n)
            X = np.column_stack([m, v, h]).astype(np.float64)
            y = (0.5 * m * (v**2) + 9.81 * m * h).astype(np.float64)
            return X, y

        X_tr, y_tr_clean = _sample(90, 1.0)
        y_tr = y_tr_clean + rng.normal(0.0, 0.05, size=y_tr_clean.size)
        X_val, y_val = _sample(45, 1.15)
        X_hold, y_hold = _sample(45, 1.45)  # Extrapolation holdout

        dev_path = oracle_dir / "sym_dev.npz"
        hold_path = oracle_dir / "sym_sealed_holdout.npz"
        meta_path = oracle_dir / "oracle_meta.json"
        np.savez(dev_path, X_tr=X_tr, y_tr=y_tr, X_val=X_val, y_val=y_val)
        np.savez(hold_path, X_hold=X_hold, y_hold=y_hold)
        meta = {
            "domain": self.domain,
            "columns": ["m", "v", "h"],
            "feature_units": {"m": "kg", "v": "m/s", "h": "m"},
            "target_unit": "J",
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
        import pandas as pd

        arr = np.load(Path(str(oracle_state["dev_path"])))
        cols = [str(c) for c in oracle_state.get("columns", ["m", "v", "h"])]
        X_tr = pd.DataFrame(arr["X_tr"], columns=pd.Index(cols))
        y_tr = np.asarray(arr["y_tr"], dtype=np.float64)
        X_val = pd.DataFrame(arr["X_val"], columns=pd.Index(cols))
        y_val = np.asarray(arr["y_val"], dtype=np.float64)

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_physics_model", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_physics_model(context)")

        model: Any = build_fn(
            {
                "feature_units": dict(oracle_state.get("feature_units", {})),
                "target_unit": oracle_state.get("target_unit"),
                "seed": int(seed),
            }
        )
        tracemalloc.start()
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        train_time_s = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        t_lat = time.perf_counter()
        y_pred = np.asarray(model.predict(X_val), dtype=np.float64).ravel()
        lat_ms = ((time.perf_counter() - t_lat) * 1000.0) / max(1, len(X_val))
        if not bool(np.all(np.isfinite(y_pred))):
            raise ValueError("Non-finite symbolic regressor predictions.")

        ss_res = float(np.sum((y_val - y_pred) ** 2))
        ss_tot = max(1e-12, float(np.sum((y_val - np.mean(y_val)) ** 2)))
        r2 = float(1.0 - ss_res / ss_tot)
        expr = str(getattr(model, "best_expression_", ""))
        complexity = int(getattr(model, "best_complexity_", max(1, len(expr) // 10)))
        score = float(r2 - 0.002 * complexity)

        metrics = TrialMetrics(
            metric=score,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=lat_ms,
            risk_penalty=0.0,
            robustness_drop=float(min(1.0, max(0.0, 1.0 - r2))),
            metric_name=self.metric_name,
            higher_is_better=True,
            extra={"val_r2": r2, "best_expression": expr, "complexity": complexity},
        )
        return metrics, {"val_r2": r2, "best_expression": expr, "complexity": complexity}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        import pandas as pd

        dev = np.load(Path(str(oracle_state["dev_path"])))
        hold = np.load(Path(str(oracle_state["sealed_holdout_path"])))
        cols = [str(c) for c in oracle_state.get("columns", ["m", "v", "h"])]
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath, "_acdso_ar_holdout_sym")
        model: Any = mod.build_physics_model(
            {
                "feature_units": dict(oracle_state.get("feature_units", {})),
                "target_unit": oracle_state.get("target_unit"),
                "seed": int(seed),
            }
        )
        model.fit(pd.DataFrame(dev["X_tr"], columns=pd.Index(cols)), dev["y_tr"])
        y_pred = np.asarray(model.predict(pd.DataFrame(hold["X_hold"], columns=pd.Index(cols))), dtype=np.float64).ravel()
        y_true = np.asarray(hold["y_hold"], dtype=np.float64).ravel()
        ss_tot = max(1e-12, float(np.sum((y_true - np.mean(y_true)) ** 2)))
        r2_h = float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": r2_h,
            "best_expression": str(getattr(model, "best_expression_", "")),
        }
