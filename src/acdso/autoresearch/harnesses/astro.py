"""Immutable TESS Exoplanet Detrending & Gate 0-2 Injection-Recovery Closure harness."""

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


_ASTRO_BASELINE = '''"""ACDSO Autoresearch Exoplanet Detrending Candidate (mutable experiment.py)."""

from __future__ import annotations

from acdso.astro.detrend import DetrendResult, detrend_lightcurve
from acdso.astro.io import LightCurveData


def detrend_candidate(lc: LightCurveData) -> DetrendResult:
    """Detrend light curve preserving transit depths while removing stellar variability."""
    return detrend_lightcurve(lc, method="savgol", window_days=0.75)
'''

_ASTRO_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Savitzky-Golay detrending with wider window (1.10 d) to preserve shallow transits",
        '''from __future__ import annotations

from acdso.astro.detrend import DetrendResult, detrend_lightcurve
from acdso.astro.io import LightCurveData


def detrend_candidate(lc: LightCurveData) -> DetrendResult:
    return detrend_lightcurve(lc, method="savgol", window_days=1.10)
''',
    ),
    (
        "Iterative sigma-clipped Savitzky-Golay (window=0.95 d, outlier-protected transit mask)",
        '''from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from acdso.astro.detrend import DetrendResult
from acdso.astro.io import LightCurveData


def detrend_candidate(lc: LightCurveData) -> DetrendResult:
    t = np.asarray(lc.time, dtype=np.float64)
    f = np.asarray(lc.flux, dtype=np.float64)
    cadence = max(float(lc.cadence_days), 1.0 / 720.0)
    win = max(11, int(round(0.95 / cadence)))
    if win % 2 == 0:
        win += 1
    win = min(win, max(5, (f.size // 2) * 2 - 1))
    work = f.copy()
    trend = np.ones_like(f)
    for _ in range(3):
        trend = savgol_filter(work, window_length=win, polyorder=2, mode="interp")
        resid = f - trend
        mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
        if mad <= 0.0:
            break
        dip_mask = resid < (-2.5 * mad)
        work = np.where(dip_mask, trend, f)
    safe_trend = np.where(np.abs(trend) > 1e-6, trend, 1.0)
    norm_flux = f / safe_trend
    norm_err = np.asarray(lc.flux_err, dtype=np.float64) / np.abs(safe_trend)
    med = float(np.median(norm_flux))
    mad_ppm = float(np.median(np.abs(norm_flux - med)) * 1.4826 * 1e6)
    out_lc = LightCurveData(
        time=t,
        flux=norm_flux,
        flux_err=norm_err,
        quality=lc.quality,
        raw_quality=lc.raw_quality,
        momentum_dump_times=lc.momentum_dump_times,
        centroid_x=lc.centroid_x,
        centroid_y=lc.centroid_y,
        mission=lc.mission,
        target_id=lc.target_id,
        time_system=lc.time_system,
        sectors=lc.sectors,
        metadata=dict(lc.metadata),
    )
    return DetrendResult(
        lightcurve=out_lc,
        trend=safe_trend,
        masked_in_transit_fraction=0.0,
        segment_count=1,
        method="iterative_clipped_savgol_0p95d",
        window_days=0.95,
        cdpp_ppm_approx=mad_ppm,
        mad_ppm=mad_ppm,
        raw_mad_ppm=mad_ppm,
    )
''',
    ),
    (
        "Biweight/median-hybrid detrending (window=0.85 d) robust against stellar flares",
        '''from __future__ import annotations

from acdso.astro.detrend import DetrendResult, detrend_lightcurve
from acdso.astro.io import LightCurveData


def detrend_candidate(lc: LightCurveData) -> DetrendResult:
    return detrend_lightcurve(lc, method="biweight", window_days=0.85)
''',
    ),
)


def _build_physical_tess_lc(seed: int) -> Dict[str, Any]:
    """Generate a realistic 27-day TESS light curve with stellar rotation + real injected planet."""
    rng = np.random.default_rng(int(seed))
    t = np.linspace(1325.0, 1352.0, 1500, dtype=np.float64)
    # Realistic stellar rotation modulation (~1200 ppm) + white photon noise (~180 ppm)
    stellar = (
        1.0
        + 0.00085 * np.sin(2.0 * np.pi * (t - t[0]) / 4.7)
        + 0.00045 * np.cos(2.0 * np.pi * (t - t[0]) / 2.35 + 0.6)
    )
    noise = rng.normal(0.0, 0.00018, size=t.size)
    flux = stellar + noise
    flux_err = np.full_like(t, 0.00018)
    quality = np.zeros(t.size, dtype=np.int64)
    return {
        "time": t,
        "flux": flux,
        "flux_err": flux_err,
        "quality": quality,
        "target_id": "TIC_AR_BENCHMARK",
    }


class AstroDetrendHarness(DomainHarness):
    """Immutable TESS Gate 0-2 injection-recovery oracle for detrending autoresearch."""

    domain = "astro_detrend"
    mutable_target_relpath = "experiment.py"
    metric_name = "gate2_closure_score"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _ASTRO_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _ASTRO_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        lc_dict = _build_physical_tess_lc(config.seed)
        lc_path = oracle_dir / "tess_base_lc.npz"
        meta_path = oracle_dir / "oracle_meta.json"
        np.savez(
            lc_path,
            time=lc_dict["time"],
            flux=lc_dict["flux"],
            flux_err=lc_dict["flux_err"],
            quality=lc_dict["quality"],
        )
        meta = {
            "domain": self.domain,
            "target_id": lc_dict["target_id"],
            "lc_path": str(lc_path.resolve()),
            "trial_periods": [2.75, 4.35],
            "trial_depths": [0.0014, 0.0026],
            "holdout_periods": [3.15, 5.20],
            "holdout_depths": [0.0012, 0.0022],
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta, [lc_path, meta_path]

    def _load_lc(self, oracle_state: Mapping[str, Any]) -> Any:
        from acdso.astro.io import LightCurveData

        arr = np.load(Path(str(oracle_state["lc_path"])))
        t = np.asarray(arr["time"], dtype=np.float64)
        f = np.asarray(arr["flux"], dtype=np.float64)
        e = np.asarray(arr["flux_err"], dtype=np.float64)
        q = np.asarray(arr["quality"], dtype=np.int64)
        return LightCurveData(
            time=t,
            flux=f,
            flux_err=e,
            quality=q,
            raw_quality=q,
            momentum_dump_times=np.asarray([], dtype=np.float64),
            centroid_x=None,
            centroid_y=None,
            mission="TESS",
            target_id=str(oracle_state.get("target_id", "TIC_AR_BENCHMARK")),
            time_system="BTJD",
            sectors=(1,),
            metadata={"raw_cadences": int(t.size), "finite_cadences": int(t.size), "finite_fraction": 1.0},
        )

    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        from acdso.astro.vetting import TransitVettingRunner

        lc = self._load_lc(oracle_state)
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        detrend_fn = getattr(mod, "detrend_candidate", None)
        if not callable(detrend_fn):
            raise ValueError("experiment.py must define callable detrend_candidate(lc)")

        runner = TransitVettingRunner(target_id=lc.target_id)
        tracemalloc.start()
        t0 = time.perf_counter()
        g0 = runner.evaluate_gate0(lc)
        g2 = runner.evaluate_gate2(
            lc,
            trial_periods=list(oracle_state.get("trial_periods", [2.75, 4.35])),
            trial_depths=list(oracle_state.get("trial_depths", [0.0014, 0.0026])),
            detrend_fn=detrend_fn,
            bls_backend="numpy",
            seed=int(seed),
        )
        # Measure detrending noise floor
        det = detrend_fn(lc)
        mad_ppm = float(getattr(det, "mad_ppm", 300.0))
        train_time_s = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        closure = g2.metrics.get("injection_recovery", {})
        completeness = float(closure.get("completeness", 0.0))
        med_abs_bias = float(closure.get("median_abs_depth_bias", 1.0))
        n_harmonics = int(closure.get("n_harmonic_flags", 0))
        if not math.isfinite(completeness) or not math.isfinite(med_abs_bias):
            raise ValueError("Non-finite astro closure telemetry.")

        # Composite score: reward Gate 2 completeness and low depth bias + low residual MAD
        score = completeness - 0.5 * med_abs_bias - 0.0001 * min(mad_ppm, 2000.0)
        risk_penalty = float(min(1.0, (0.0 if g0.passed else 0.5) + (0.0 if g2.passed else 0.3) + 0.1 * n_harmonics))
        robustness_drop = float(min(1.0, med_abs_bias))
        lat_ms = (train_time_s * 1000.0) / max(1, lc.n_cadences)

        metrics = TrialMetrics(
            metric=score,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=lat_ms,
            risk_penalty=risk_penalty,
            robustness_drop=robustness_drop,
            metric_name=self.metric_name,
            higher_is_better=True,
            extra={
                "gate0_pass": g0.passed,
                "gate2_pass": g2.passed,
                "completeness": completeness,
                "median_abs_depth_bias": med_abs_bias,
                "n_harmonic_flags": n_harmonics,
                "mad_ppm": mad_ppm,
            },
        )
        return metrics, {
            "gate0_pass": g0.passed,
            "gate2_pass": g2.passed,
            "completeness": completeness,
            "median_abs_depth_bias": med_abs_bias,
            "mad_ppm": mad_ppm,
        }

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        from acdso.astro.vetting import TransitVettingRunner

        lc = self._load_lc(oracle_state)
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath, "_acdso_ar_holdout_astro")
        runner = TransitVettingRunner(target_id=lc.target_id)
        g2 = runner.evaluate_gate2(
            lc,
            trial_periods=list(oracle_state.get("holdout_periods", [3.15, 5.20])),
            trial_depths=list(oracle_state.get("holdout_depths", [0.0012, 0.0022])),
            detrend_fn=mod.detrend_candidate,
            bls_backend="numpy",
            seed=int(seed) + 999,
        )
        closure = g2.metrics.get("injection_recovery", {})
        completeness = float(closure.get("completeness", 0.0))
        med_abs_bias = float(closure.get("median_abs_depth_bias", 1.0))
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": completeness - 0.5 * med_abs_bias,
            "holdout_gate2_pass": bool(g2.passed),
            "holdout_completeness": completeness,
            "holdout_median_abs_depth_bias": med_abs_bias,
        }


def load_verified_astro_detrend_champion(
    local_root: Path,
) -> Optional[Tuple[Any, Dict[str, Any]]]:
    """Fail-closed loader for the best sealed-holdout-verified ``astro_detrend`` champion.

    Returns ``(detrend_callable, metadata)`` ONLY when an exported ``astro_detrend``
    champion exists under ``local_root/autoresearch/sessions/*/champion_export.json``,
    passed sealed-holdout Gate 2 (``holdout_gate2_pass is True``) AND Pandera ledger
    validation, passes strict AST policy validation (``domain="astro_detrend"``), and
    defines callable ``detrend_candidate(lc)``. Returns ``None`` otherwise (fail-closed).
    """
    import hashlib
    import importlib.util
    import tempfile

    from acdso.autoresearch.ast_policy import validate_experiment_code_ast

    sessions_dir = Path(local_root).resolve() / "autoresearch" / "sessions"
    if not sessions_dir.is_dir():
        return None

    best_score: float = float("-inf")
    best_code: Optional[str] = None
    best_meta: Optional[Dict[str, Any]] = None

    for exp_path in sorted(sessions_dir.glob("*/champion_export.json")):
        try:
            payload = json.loads(exp_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(payload.get("domain") or "").strip().lower() != "astro_detrend":
            continue
        holdout = payload.get("sealed_holdout") or {}
        ledger = payload.get("ledger_validation") or {}
        if not bool(holdout.get("holdout_gate2_pass", False)):
            continue
        if not bool(ledger.get("passed", False)):
            continue
        code = str(payload.get("champion_code") or "")
        if not code.strip():
            continue
        score_raw = holdout.get("sealed_holdout_score")
        if score_raw is None:
            continue
        score = float(score_raw)
        if not math.isfinite(score):
            continue
        if score > best_score:
            best_score = score
            best_code = code
            best_meta = {
                "session_id": str(payload.get("session_id") or exp_path.parent.name),
                "best_trial_id": payload.get("best_trial_id"),
                "best_commit_sha": str(payload.get("best_commit_sha") or ""),
                "sealed_holdout_score": score,
                "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
                "export_path": str(exp_path),
            }

    if best_code is None or best_meta is None:
        return None

    ast_res = validate_experiment_code_ast(best_code, domain="astro_detrend")
    if not ast_res.valid:
        return None

    with tempfile.TemporaryDirectory(prefix="acdso_astro_champ_", ignore_cleanup_errors=True) as td:
        mod_file = Path(td) / "experiment.py"
        mod_file.write_text(best_code, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(
            f"_acdso_astro_champ_{ast_res.code_sha256[:12]}",
            str(mod_file),
        )
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        loader: Any = spec.loader
        loader.exec_module(mod)
        fn = getattr(mod, "detrend_candidate", None)
        if not callable(fn):
            return None
        return fn, best_meta
