"""Parity, fallback, and launcher tests for the Hybrid Rust + Python core (`acdso._rust_core` & `acdso-launcher`)."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import acdso._rust_accel as rust_accel
from acdso.pareto import CandidateResult, knee_point_selection, pareto_front
from acdso.ranking import ndcg_at_k
from acdso.risk import _vif_numeric
from acdso.scale import stream_profile_csv
from acdso.survival import concordance_index

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_candidates() -> list[CandidateResult]:
    raw = [
        ("balanced_mid", 0.90, 1.0, 10.0, 0.20, 0.15, 0.02),
        ("dominated_a", 0.84, 2.5, 22.0, 0.50, 0.25, 0.06),
        ("heavy_top", 0.95, 42.0, 320.0, 8.00, 0.45, 0.14),
        ("tiny_fast", 0.74, 0.05, 1.2, 0.01, 0.08, 0.01),
        ("safe_model", 0.88, 1.8, 12.0, 0.25, 0.04, 0.005),
        ("dominated_b", 0.70, 5.0, 40.0, 1.50, 0.30, 0.09),
    ]
    out: list[CandidateResult] = []
    for name, metric, t, mem, lat, risk, rob in raw:
        out.append(
            CandidateResult(
                name=name,
                pipeline=None,
                metric=metric,
                train_time_s=t,
                peak_mem_mb=mem,
                latency_ms_per_row=lat,
                risk_penalty=risk,
                objectives=(
                    metric,
                    math.log1p(t),
                    math.log1p(mem),
                    math.log1p(lat),
                    risk,
                    rob,
                ),
            )
        )
    return out


class TestRustBackendAndFallback:
    def test_rust_backend_info_schema_and_fallback(self, monkeypatch):
        info = rust_accel.rust_backend_info()
        assert isinstance(info, dict)
        assert "engine" in info and "available" in info and "rayon_threads" in info
        assert isinstance(info["available"], bool)

        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        fallback_info = rust_accel.rust_backend_info()
        assert fallback_info["available"] is False
        assert fallback_info["engine"] == "python-fallback"

    def test_pareto_and_knee_parity_rust_vs_python(self, monkeypatch):
        cands = _make_candidates()
        rs = rust_accel.get_rust_core()

        # Pure Python reference
        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_front = pareto_front(cands)
        py_knees = {
            pref: knee_point_selection(py_front, preference=pref).name
            for pref in ("balanced", "accuracy", "speed", "low_risk")
        }
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        assert [c.name for c in py_front] == ["balanced_mid", "heavy_top", "tiny_fast", "safe_model"]

        if rs is not None:
            rs_front = pareto_front(cands)
            assert [c.name for c in rs_front] == [c.name for c in py_front]
            for pref in ("balanced", "accuracy", "speed", "low_risk"):
                assert knee_point_selection(rs_front, preference=pref).name == py_knees[pref]

    def test_knee_point_resists_sub_ms_latency_jitter_parity(self, monkeypatch):
        """Sub-millisecond VM latency jitter must not flip Ridge to slower, less robust HuberRegressor."""
        jittered = [
            ("Ridge_alpha1.0", 0.983020, 0.080, 0.247, 1.002, 0.17487, 0.008328),
            ("Ridge_alpha0.1", 0.983101, 0.080, 0.247, 0.262, 0.17495, 0.010476),
            ("Ridge_alpha0.01", 0.983060, 0.080, 0.247, 0.849, 0.17498, 0.010774),
            ("Ridge_alpha10", 0.979353, 0.080, 0.247, 0.652, 0.17760, 0.004184),
            ("HuberRegressor", 0.982754, 0.501, 0.248, 0.177, 0.17475, 0.011431),
            ("StackingEnsemble", 0.982549, 2.500, 2.693, 0.746, 0.17455, 0.008213),
        ]
        cands = [
            CandidateResult(
                name=nm,
                pipeline=None,
                metric=m,
                train_time_s=t,
                peak_mem_mb=mem,
                latency_ms_per_row=lat,
                risk_penalty=rp,
                objectives=(m, math.log1p(t), math.log1p(mem), math.log1p(lat), rp, rob),
            )
            for nm, m, t, mem, lat, rp, rob in jittered
        ]

        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_front = pareto_front(cands)
        py_winner = knee_point_selection(py_front, preference="balanced").name
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        assert py_winner in ("Ridge_alpha1.0", "Ridge_alpha0.1", "Ridge_alpha0.01")
        assert py_winner != "HuberRegressor"

        if rust_accel.get_rust_core() is not None:
            rs_front = pareto_front(cands)
            rs_winner = knee_point_selection(rs_front, preference="balanced").name
            assert rs_winner == py_winner

    def test_vif_parity_rust_vs_python(self, monkeypatch):
        rng = np.random.RandomState(42)
        n = 150
        x0 = rng.normal(size=n)
        x1 = rng.normal(size=n)
        x2 = 2.0 * x0 + rng.normal(scale=1e-3, size=n)
        x3 = rng.normal(size=n)
        x3[5] = np.nan
        df = pd.DataFrame({"x0": x0, "x1": x1, "x2": x2, "x3": x3})

        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_max, py_high = _vif_numeric(df)
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        assert py_max > 100.0
        assert "x0" in py_high and "x2" in py_high

        if rust_accel.get_rust_core() is not None:
            rs_max, rs_high = _vif_numeric(df)
            assert math.isclose(rs_max, py_max, rel_tol=1e-6, abs_tol=1e-6)
            assert rs_high == py_high

    def test_concordance_and_ndcg_parity_rust_vs_python(self, monkeypatch):
        rng = np.random.RandomState(7)
        times = rng.exponential(scale=10.0, size=120)
        events = rng.binomial(1, 0.7, size=120)
        scores = -times + rng.normal(scale=1.5, size=120)

        rel = rng.randint(0, 4, size=120).astype(float)
        pred = rel * 0.6 + rng.normal(scale=0.5, size=120)
        # Include ties to verify tie-aware DCG parity
        pred[0] = pred[1] = 1.25
        groups = np.repeat(np.arange(12), 10)

        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_c = concordance_index(times, scores, events)
        py_ndcg = ndcg_at_k(rel, pred, groups=groups, k=5)
        py_ndcg_single = ndcg_at_k(rel[:10], pred[:10], groups=None, k=5)
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        if rust_accel.get_rust_core() is not None:
            rs_c = concordance_index(times, scores, events)
            rs_ndcg = ndcg_at_k(rel, pred, groups=groups, k=5)
            rs_ndcg_single = ndcg_at_k(rel[:10], pred[:10], groups=None, k=5)
            assert math.isclose(rs_c, py_c, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(rs_ndcg, py_ndcg, rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(rs_ndcg_single, py_ndcg_single, rel_tol=1e-12, abs_tol=1e-12)

    def test_clustering_metrics_parity_when_rust_loaded(self):
        rs = rust_accel.get_rust_core()
        if rs is None:
            return
        from sklearn.metrics import davies_bouldin_score, silhouette_score

        rng = np.random.RandomState(13)
        c1 = rng.normal(loc=0.0, scale=0.4, size=(40, 4))
        c2 = rng.normal(loc=5.0, scale=0.4, size=(40, 4))
        c3 = rng.normal(loc=-5.0, scale=0.4, size=(40, 4))
        X = np.ascontiguousarray(np.vstack([c1, c2, c3]), dtype=np.float64)
        labels = np.array([0] * 40 + [1] * 40 + [2] * 40, dtype=np.int64)

        assert math.isclose(rs.silhouette_score(X, labels), silhouette_score(X, labels), rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(
            rs.davies_bouldin_score(X, labels), davies_bouldin_score(X, labels), rel_tol=1e-9, abs_tol=1e-9
        )

    def test_stream_profile_csv_parity_rust_vs_python(self, tmp_path: Path, monkeypatch):
        csv_path = tmp_path / "stream_sample.csv"
        lines = ["val,cat,notes"]
        for i in range(1, 251):
            cat = "alpha" if i % 3 == 0 else "beta"
            val = "" if i % 25 == 0 else f"{i * 1.5:.2f}"
            lines.append(f"{val},{cat},item_{i % 7}")
        csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        monkeypatch.setenv("ACDSO_DISABLE_RUST", "1")
        py_prof = stream_profile_csv(csv_path)
        monkeypatch.delenv("ACDSO_DISABLE_RUST", raising=False)

        assert py_prof["rows"] == 250
        assert py_prof["cols"] == 3
        assert py_prof["columns"][0]["missing_count"] == 10
        assert py_prof["columns"][0]["inferred_numeric"] is True
        assert py_prof["columns"][1]["inferred_numeric"] is False
        assert py_prof["columns"][1]["n_unique_approx"] == 2

        if rust_accel.get_rust_core() is not None:
            rs_prof = stream_profile_csv(csv_path)
            assert rs_prof["rows"] == py_prof["rows"]
            assert rs_prof["cols"] == py_prof["cols"]
            for c_rs, c_py in zip(rs_prof["columns"], py_prof["columns"]):
                assert c_rs["name"] == c_py["name"]
                assert c_rs["missing_count"] == c_py["missing_count"]
                assert c_rs["inferred_numeric"] == c_py["inferred_numeric"]
                assert c_rs["n_unique_approx"] == c_py["n_unique_approx"]
                if c_py["mean"] is not None:
                    assert math.isclose(c_rs["mean"], c_py["mean"], rel_tol=1e-9, abs_tol=1e-9)
                    assert math.isclose(c_rs["std"], c_py["std"], rel_tol=1e-9, abs_tol=1e-9)


class TestRustLauncherBinary:
    def test_launcher_health_check_if_built(self):
        exe_name = "acdso-launcher.exe" if os.name == "nt" else "acdso-launcher"
        candidates = [
            REPO_ROOT / "target" / "release" / exe_name,
            REPO_ROOT / "target" / "debug" / exe_name,
        ]
        exe = next((p for p in candidates if p.is_file()), None)
        if exe is None:
            return
        try:
            proc = subprocess.run(
                [str(exe), "--health-check"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=str(REPO_ROOT),
                timeout=10,
                check=False,
            )
        except OSError as exc:
            # Windows Application Control / WDAC may block unsigned local target/*.exe
            if getattr(exc, "winerror", None) in (4551, 5):
                return
            raise
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["ok"] is True
        assert data["launcher"] == "acdso-launcher"
        assert data["zero_touch_path"] is True
        assert data["start_py_present"] is True
        assert data["runner_present"] is True
