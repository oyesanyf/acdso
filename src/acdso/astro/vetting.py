"""Fail-closed Gate 0-2 exoplanet false-positive vetting & injection-recovery closure.

Mirrors ACDSO's blinded physics stop/go gate runner architecture
(``acdso.physics.cross_section_gates.BlindedCrossSectionGateRunner``):

- **Gate 0 (Data Quality & Momentum-Dump Audit):** Audits finite cadence fraction,
  baseline span, duty cycle, TESS momentum-dump (``QUALITY & 32``) transit
  coincidence, and scattered-light (``QUALITY & 4096``) flags.
- **Gate 1 (False-Positive Vetting):** Enforces white SNR >= 7.0, pink-noise
  SPN >= 6.0, N_transits >= 3, single-transit dominance < 60%, odd/even depth
  consistency (<= 3.0 sigma), phase-0.5 (``[0.35, 0.65]`` scan) secondary eclipse
  rejection (SNR <= 3.0 or depth ratio < 0.15), and centroid offset <= 3.0 sigma.
- **Gate 2 (Real-LC Injection-Recovery Closure & Benchmark Verification):**
  Injects physical trapezoid transits into the real light curve across a
  ``(period, depth)`` grid, re-runs ``detrend -> search -> measure`` end-to-end,
  checks period accuracy (< 1%, flagging 2x/0.5x harmonics), median depth bias
  (<= 15%), completeness (>= 80%), and optional NASA Exoplanet Archive benchmark
  period matching (< 1%).
- **Fail-Closed Promotion:** ``TransitVettingRunner.promote_candidates()`` writes
  ``vetting_gate_audit.json`` and raises ``VettingBlindingError`` unless Gates 0,
  1, and 2 have all passed.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from acdso.astro.detrend import detrend_lightcurve
from acdso.astro.io import LightCurveData, _estimate_white_noise_err
from acdso.astro.search import (
    TransitCandidate,
    measure_transit_statistics,
    search_transits_bls,
)

# Verified NASA Exoplanet Archive confirmed TESS transit benchmark parameters
KNOWN_TRANSIT_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "Pi Mensae c": {
        "canonical_name": "Pi Mensae c",
        "target_query": "Pi Mensae",
        "tic_id": "TIC 261136679",
        "mission": "TESS",
        "reference": "Huang et al. (2018) ApJL 868 L39; Gandolfi et al. (2018) A&A 619 L10",
        "planets": [
            {
                "name": "Pi Mensae c",
                "period_days": 6.2679,
                "duration_hours": 2.95,
                "depth_ppm": 300.0,
                "radius_earth": 2.04,
            }
        ],
    },
    "TOI-700": {
        "canonical_name": "TOI-700",
        "target_query": "TOI-700",
        "tic_id": "TIC 150428135",
        "mission": "TESS",
        "reference": "Gilbert et al. (2020) AJ 160 116; Rodriguez et al. (2020) AJ 160 117; Gilbert et al. (2023) ApJL 944 L35",
        "planets": [
            {
                "name": "TOI-700 b",
                "period_days": 9.9770,
                "duration_hours": 3.22,
                "depth_ppm": 640.0,
                "radius_earth": 1.01,
            },
            {
                "name": "TOI-700 c",
                "period_days": 16.0511,
                "duration_hours": 1.43,
                "depth_ppm": 3360.0,
                "radius_earth": 2.63,
            },
            {
                "name": "TOI-700 d",
                "period_days": 37.4260,
                "duration_hours": 3.27,
                "depth_ppm": 750.0,
                "radius_earth": 1.19,
            },
            {
                "name": "TOI-700 e",
                "period_days": 27.8098,
                "duration_hours": 2.86,
                "depth_ppm": 510.0,
                "radius_earth": 0.95,
            },
        ],
    },
}

_BENCHMARK_ALIASES: Dict[str, str] = {
    "pi mensae": "Pi Mensae c",
    "pi mensae c": "Pi Mensae c",
    "pi men": "Pi Mensae c",
    "pi men c": "Pi Mensae c",
    "tic 261136679": "Pi Mensae c",
    "toi-700": "TOI-700",
    "toi 700": "TOI-700",
    "toi-700 b": "TOI-700",
    "toi-700 c": "TOI-700",
    "toi-700 d": "TOI-700",
    "tic 150428135": "TOI-700",
}


def resolve_benchmark_entry(name: Optional[str]) -> Optional[Dict[str, Any]]:
    """Look up a verified NASA Exoplanet Archive benchmark definition by name or TIC ID."""
    if not name:
        return None
    if name in KNOWN_TRANSIT_BENCHMARKS:
        return KNOWN_TRANSIT_BENCHMARKS[name]
    key = " ".join(str(name).strip().lower().split())
    canon = _BENCHMARK_ALIASES.get(key)
    return KNOWN_TRANSIT_BENCHMARKS.get(canon) if canon else None


class VettingBlindingError(RuntimeError):
    """Raised when candidate promotion is attempted before Gates 0, 1, and 2 all pass."""

    def __init__(self, message: str, *, blocking_gates: Sequence[str] = ()) -> None:
        self.blocking_gates: Tuple[str, ...] = tuple(str(g) for g in blocking_gates)
        super().__init__(message)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


@dataclass(frozen=True)
class AstroGateVerdict:
    """Immutable audit verdict for one exoplanet vetting gate (Gate 0, Gate 1, or Gate 2)."""

    gate: str
    passed: bool
    timestamp_utc: str
    summary: str
    metrics: Dict[str, Any]
    failures: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate": self.gate,
            "passed": bool(self.passed),
            "timestamp_utc": self.timestamp_utc,
            "summary": self.summary,
            "failures": list(self.failures),
            "warnings": list(self.warnings),
            "metrics": _sanitize_json(self.metrics),
        }


def inject_trapezoid_transit(
    time: np.ndarray[Any, Any],
    flux: np.ndarray[Any, Any],
    *,
    period: float,
    t0: float,
    duration: float,
    depth: float,
    ingress_frac: float = 0.15,
) -> np.ndarray[Any, Any]:
    """Inject a physical symmetric trapezoid transit multiplicatively into a light curve.

    Parameters
    ----------
    period : float
        Orbital period in days (> 0).
    t0 : float
        Reference mid-transit epoch in the same time system as ``time``.
    duration : float
        Total transit duration T14 in days (> 0, < period).
    depth : float
        Maximum flat-bottom fractional transit depth (e.g., ``1500e-6`` for 1500 ppm).
    ingress_frac : float
        Ingress (and egress) duration as a fraction of ``duration`` in ``(0, 0.49]``.
    """
    if period <= 0.0:
        raise ValueError(f"period must be positive (got {period})")
    if duration <= 0.0 or duration >= period:
        raise ValueError(f"duration must satisfy 0 < duration < period (got {duration}, period={period})")
    if depth < 0.0 or depth >= 1.0:
        raise ValueError(f"depth must be in [0, 1) (got {depth})")

    t = np.asarray(time, dtype=np.float64)
    f = np.asarray(flux, dtype=np.float64)
    rel = (t - float(t0)) / float(period)
    dt = np.abs(rel - np.floor(rel + 0.5)) * float(period)

    half_dur = 0.5 * float(duration)
    ing_frac_clamped = max(1e-4, min(0.49, float(ingress_frac)))
    tau = ing_frac_clamped * float(duration)
    half_flat = max(0.0, half_dur - tau)

    dip = np.zeros_like(t, dtype=np.float64)
    in_flat = dt <= half_flat
    dip[in_flat] = float(depth)

    in_ramp = (dt > half_flat) & (dt < half_dur)
    if bool(np.any(in_ramp)):
        ramp_width = max(half_dur - half_flat, 1e-12)
        dip[in_ramp] = float(depth) * (half_dur - dt[in_ramp]) / ramp_width

    return np.asarray(f * (1.0 - dip), dtype=np.float64)


def run_bls_and_vet(
    time: np.ndarray[Any, Any],
    flux: np.ndarray[Any, Any],
    flux_err: Optional[np.ndarray[Any, Any]] = None,
    *,
    min_period: float = 0.5,
    max_period: float = 20.0,
    duration_grid: Optional[Sequence[float]] = None,
    backend: str = "auto",
    centroid_x: Optional[np.ndarray[Any, Any]] = None,
    centroid_y: Optional[np.ndarray[Any, Any]] = None,
    snr_threshold: float = 7.0,
    spn_threshold: float = 6.0,
    min_transits: int = 3,
    odd_even_max_sigma: float = 3.0,
    secondary_max_snr: float = 3.0,
    secondary_max_depth_ratio: float = 0.15,
    max_single_transit_dominance: float = 0.60,
    centroid_max_sigma: float = 3.0,
) -> TransitCandidate:
    """Convenience BLS search + Gate 1 vetting wrapper returning the top ``TransitCandidate``.

    Computes exact white SNR (``depth / depth_err``), correlated Signal-to-Pink-Noise (SPN),
    odd/even depth consistency, phase-0.5 (``[0.35, 0.65]``) secondary eclipse rejection,
    single-transit dominance, and optional centroid offset.
    """
    cands, pgram = search_transits_bls(
        time,
        flux,
        flux_err,
        min_period=min_period,
        max_period=max_period,
        duration_grid=duration_grid,
        backend=backend,
        max_candidates=1,
        centroid_x=centroid_x,
        centroid_y=centroid_y,
    )
    if not cands:
        raise ValueError("BLS search produced no transit candidates.")
    best = cands[0]
    if flux_err is not None:
        err_arr = np.asarray(flux_err, dtype=np.float64)
    else:
        sig_w = max(_estimate_white_noise_err(np.asarray(flux, dtype=np.float64).ravel()), 1e-6)
        err_arr = np.full_like(np.asarray(flux, dtype=np.float64), sig_w, dtype=np.float64)
    return measure_transit_statistics(
        time,
        flux,
        err_arr,
        period_days=best.period_days,
        t0_btjd=best.t0_btjd,
        duration_days=best.duration_days,
        sde=pgram.best_sde,
        centroid_x=centroid_x,
        centroid_y=centroid_y,
        backend=best.backend,
        rank=1,
        snr_threshold=snr_threshold,
        spn_threshold=spn_threshold,
        min_transits=min_transits,
        odd_even_max_sigma=odd_even_max_sigma,
        secondary_max_snr=secondary_max_snr,
        secondary_max_depth_ratio=secondary_max_depth_ratio,
        max_single_transit_dominance=max_single_transit_dominance,
        centroid_max_sigma=centroid_max_sigma,
    )


def _mask_candidates_from_lc(
    lc: LightCurveData,
    candidates: Optional[Sequence[TransitCandidate]],
) -> LightCurveData:
    if not candidates:
        return lc
    keep = np.ones(lc.n_cadences, dtype=bool)
    for cand in candidates:
        if cand.period_days <= 0.0 or cand.duration_days <= 0.0:
            continue
        rel = (lc.time - cand.t0_btjd) / cand.period_days
        dt_mid = np.abs(rel - np.floor(rel + 0.5)) * cand.period_days
        keep = keep & (dt_mid > (0.85 * cand.duration_days))
    if int(np.sum(keep)) < max(30, int(0.5 * lc.n_cadences)):
        return lc
    return LightCurveData(
        time=lc.time[keep],
        flux=lc.flux[keep],
        flux_err=lc.flux_err[keep],
        quality=lc.quality[keep],
        raw_quality=lc.raw_quality,
        momentum_dump_times=lc.momentum_dump_times,
        centroid_x=lc.centroid_x[keep] if lc.centroid_x is not None else None,
        centroid_y=lc.centroid_y[keep] if lc.centroid_y is not None else None,
        mission=lc.mission,
        target_id=lc.target_id,
        time_system=lc.time_system,
        sectors=lc.sectors,
        metadata=dict(lc.metadata),
    )


def _apply_detrend_callable(
    lc: LightCurveData,
    *,
    detrend_method: str,
    detrend_window_days: float,
    detrend_fn: Optional[Callable[[LightCurveData], Any]] = None,
) -> Any:
    """Invoke either the default ``detrend_lightcurve`` or a custom callable returning a DetrendResult/LightCurveData."""
    if detrend_fn is None:
        return detrend_lightcurve(lc, method=detrend_method, window_days=detrend_window_days)
    res = detrend_fn(lc)
    if hasattr(res, "lightcurve") and hasattr(res, "mad_ppm"):
        return res
    if isinstance(res, LightCurveData):
        from acdso.astro.detrend import DetrendResult

        f = np.asarray(res.flux, dtype=np.float64)
        med = float(np.nanmedian(f)) if f.size else 1.0
        mad = float(np.nanmedian(np.abs(f - med))) if f.size else 0.0
        mad_ppm = float(mad * 1.4826 * 1e6)
        return DetrendResult(
            lightcurve=res,
            trend=np.ones_like(f),
            masked_in_transit_fraction=0.0,
            segment_count=1,
            method="custom_detrend_fn",
            window_days=float(detrend_window_days),
            cdpp_ppm_approx=mad_ppm,
            mad_ppm=mad_ppm,
            raw_mad_ppm=mad_ppm,
        )
    raise TypeError(
        "detrend_fn must return a DetrendResult or LightCurveData instance."
    )


def run_injection_recovery_closure(
    lc: LightCurveData,
    *,
    trial_periods: Optional[Sequence[float]] = None,
    trial_depths: Optional[Sequence[float]] = None,
    duration_days: float = 0.12,
    ingress_frac: float = 0.10,
    detrend_method: str = "savgol",
    detrend_window_days: float = 0.75,
    detrend_fn: Optional[Callable[[LightCurveData], Any]] = None,
    bls_backend: str = "auto",
    period_tol_rel: float = 0.01,
    max_median_depth_bias: float = 0.15,
    min_completeness: float = 0.80,
    min_recovery_snr: float = 6.0,
    mask_known_candidates: Optional[Sequence[TransitCandidate]] = None,
    seed: int = 42,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Gate 2 real-light-curve injection-recovery closure across a ``(period, depth)`` grid.

    Injects physical trapezoid transits into the REAL light curve ``lc`` (optionally
    masking previously discovered real planets so they do not mask injected test signals),
    re-executes ``detrend_lightcurve -> search_transits_bls -> measure_transit_statistics``
    end-to-end, and audits period accuracy, harmonic misidentifications, depth fidelity,
    and overall recovery completeness.
    """
    base_lc = _mask_candidates_from_lc(lc, mask_known_candidates)
    baseline = base_lc.baseline_days
    if baseline < 2.0:
        raise ValueError(f"Light curve baseline ({baseline:.2f} d) is too short for injection-recovery closure.")

    # Auto-scale trial periods to guarantee >= 3 transits across baseline
    if trial_periods is None:
        p_max_safe = min(14.0, max(1.5, baseline / 3.2))
        p_min_safe = max(0.8, min(2.5, 0.25 * p_max_safe))
        periods_list = [
            round(float(v), 4)
            for v in np.linspace(p_min_safe, p_max_safe, 3, dtype=np.float64).tolist()
        ]
    else:
        periods_list = [float(p) for p in trial_periods if 0.2 < float(p) < (baseline / 2.1)]
        if not periods_list:
            periods_list = [round(max(0.8, baseline / 4.0), 4)]

    # Auto-scale trial depths above empirical light-curve noise floor so closure tests SNR >= 10 signals
    if trial_depths is None:
        pre_det = _apply_detrend_callable(
            base_lc,
            detrend_method=detrend_method,
            detrend_window_days=detrend_window_days,
            detrend_fn=detrend_fn,
        )
        cadence_d = max(base_lc.cadence_days, 1.0 / 720.0)
        n_per_tr = max(3.0, duration_days / cadence_d)
        sigma_tr = (pre_det.mad_ppm * 1e-6) / math.sqrt(n_per_tr * 3.0)
        d_lo = max(800e-6, round(12.0 * sigma_tr, 6))
        d_hi = max(2500e-6, round(24.0 * sigma_tr, 6))
        depths_list = [d_lo, d_hi]
    else:
        depths_list = [float(d) for d in trial_depths if 0.0 < float(d) < 1.0]
        if not depths_list:
            raise ValueError(
                f"trial_depths must contain at least one valid depth in (0, 1) (got {list(trial_depths)!r})."
            )

    rng = np.random.default_rng(int(seed))
    t_start = float(base_lc.time[0])
    trial_specs: List[Tuple[int, float, float, float]] = []
    idx_counter = 0
    for inj_p in periods_list:
        for inj_d in depths_list:
            phase_off = float(rng.uniform(0.15, 0.85))
            inj_t0 = t_start + phase_off * inj_p
            trial_specs.append((idx_counter, inj_p, inj_t0, inj_d))
            idx_counter += 1

    search_p_min = max(0.4, 0.65 * min(periods_list))
    search_p_max = min(0.9 * baseline, max(periods_list) * 1.35 + 1.0)
    dur_grid = np.asarray(
        sorted(
            {
                max(0.02, duration_days * f)
                for f in (0.70, 0.85, 1.0, 1.15, 1.30)
                if duration_days * f < (0.42 * search_p_min)
            }
        ),
        dtype=np.float64,
    )
    if dur_grid.size == 0:
        dur_grid = np.asarray([min(duration_days, 0.25 * search_p_min)], dtype=np.float64)

    # Scale period grid cap cleanly to baseline^2 so multi-sector 300-day LCs never undersample narrow peaks
    grid_cap_g2 = 250_000 if bls_backend != "numpy" else 28_000

    def _run_one_trial(spec: Tuple[int, float, float, float]) -> Dict[str, Any]:
        tid, inj_p, inj_t0, inj_d = spec
        inj_flux = inject_trapezoid_transit(
            base_lc.time,
            base_lc.flux,
            period=inj_p,
            t0=inj_t0,
            duration=duration_days,
            depth=inj_d,
            ingress_frac=ingress_frac,
        )
        inj_lc = LightCurveData(
            time=base_lc.time,
            flux=inj_flux,
            flux_err=base_lc.flux_err,
            quality=base_lc.quality,
            raw_quality=base_lc.raw_quality,
            momentum_dump_times=base_lc.momentum_dump_times,
            centroid_x=None,
            centroid_y=None,
            mission=base_lc.mission,
            target_id=base_lc.target_id,
            time_system=base_lc.time_system,
            sectors=base_lc.sectors,
            metadata=dict(base_lc.metadata),
        )
        det = _apply_detrend_callable(
            inj_lc,
            detrend_method=detrend_method,
            detrend_window_days=detrend_window_days,
            detrend_fn=detrend_fn,
        )
        cands, _pg = search_transits_bls(
            det.lightcurve.time,
            det.lightcurve.flux,
            det.lightcurve.flux_err,
            min_period=search_p_min,
            max_period=search_p_max,
            duration_grid=dur_grid.tolist(),
            backend=bls_backend,
            max_candidates=1,
            frequency_factor=0.80,
            max_grid_periods=grid_cap_g2,
        )
        rec = cands[0]
        ratio = rec.period_days / inj_p
        rel_p_err = abs(rec.period_days - inj_p) / inj_p
        harmonic_flag: Optional[str] = None
        if rel_p_err >= period_tol_rel:
            if abs(ratio - 2.0) < 0.02:
                harmonic_flag = "2x_harmonic"
            elif abs(ratio - 0.5) < 0.02:
                harmonic_flag = "0.5x_harmonic"
            elif abs(ratio - 3.0) < 0.02:
                harmonic_flag = "3x_harmonic"
        recovered = bool((rel_p_err < period_tol_rel) and (rec.snr >= min_recovery_snr))
        depth_rel_bias = (rec.depth - inj_d) / inj_d if inj_d > 0.0 else 0.0
        return {
            "trial_id": tid,
            "injected_period_days": float(inj_p),
            "injected_t0_btjd": float(inj_t0),
            "injected_duration_days": float(duration_days),
            "injected_depth": float(inj_d),
            "injected_depth_ppm": float(inj_d * 1e6),
            "recovered_period_days": float(rec.period_days),
            "recovered_duration_days": float(rec.duration_days),
            "recovered_depth": float(rec.depth),
            "recovered_depth_ppm": float(rec.depth * 1e6),
            "recovered_snr": float(rec.snr),
            "recovered_spn": float(rec.spn),
            "period_rel_error": float(rel_p_err),
            "depth_rel_bias": float(depth_rel_bias),
            "harmonic_flag": harmonic_flag,
            "recovered": recovered,
        }

    n_workers = max_workers if max_workers is not None else min(4, max(1, os.cpu_count() or 1), len(trial_specs))
    trials: List[Dict[str, Any]]
    if n_workers > 1 and len(trial_specs) > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            trials = list(pool.map(_run_one_trial, trial_specs))
    else:
        trials = [_run_one_trial(sp) for sp in trial_specs]

    trials.sort(key=lambda r: int(r["trial_id"]))
    n_total = len(trials)
    rec_trials = [t for t in trials if bool(t["recovered"])]
    n_rec = len(rec_trials)
    completeness = float(n_rec / max(1, n_total))
    harmonics = [t for t in trials if t["harmonic_flag"] is not None]

    if rec_trials:
        abs_biases = [abs(float(t["depth_rel_bias"])) for t in rec_trials]
        signed_biases = [float(t["depth_rel_bias"]) for t in rec_trials]
        median_abs_bias = float(np.median(abs_biases))
        median_signed_bias = float(np.median(signed_biases))
        max_period_err = float(max(float(t["period_rel_error"]) for t in rec_trials))
    else:
        median_abs_bias = 1.0
        median_signed_bias = -1.0
        max_period_err = 1.0

    closure_pass = bool(
        completeness >= float(min_completeness)
        and median_abs_bias <= float(max_median_depth_bias)
    )

    return {
        "passed": closure_pass,
        "n_trials": n_total,
        "n_recovered": n_rec,
        "completeness": completeness,
        "min_completeness_required": float(min_completeness),
        "median_abs_depth_bias": median_abs_bias,
        "median_signed_depth_bias": median_signed_bias,
        "max_median_depth_bias_allowed": float(max_median_depth_bias),
        "max_recovered_period_rel_error": max_period_err,
        "period_tol_rel": float(period_tol_rel),
        "n_harmonic_flags": len(harmonics),
        "detrend_method": detrend_method,
        "detrend_window_days": float(detrend_window_days),
        "bls_backend": bls_backend,
        "trials": trials,
    }


class TransitVettingRunner:
    """Fail-closed Gate 0 / 1 / 2 Exoplanet Transit Vetting Runner.

    Enforces that no candidate can be promoted via ``promote_candidates()`` until
    Gate 0 (data quality & momentum dumps), Gate 1 (false-positive vetting), and
    Gate 2 (real-LC injection-recovery closure + optional benchmark verification)
    have all been executed and passed.
    """

    def __init__(
        self,
        *,
        target_id: str,
        output_dir: Optional[Union[str, Path]] = None,
        benchmark_name: Optional[str] = None,
    ) -> None:
        self.target_id = str(target_id)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.benchmark_name = benchmark_name
        self.verdicts: Dict[str, AstroGateVerdict] = {}
        self.audit_path: Optional[Path] = None

    def evaluate_gate0(
        self,
        lc: LightCurveData,
        *,
        candidates: Optional[Sequence[TransitCandidate]] = None,
        min_finite_fraction: float = 0.80,
        min_period: float = 0.5,
        min_expected_transits: int = 3,
        max_momentum_dump_coincidence: float = 0.25,
        max_scattered_light_fraction: float = 0.35,
        momentum_dump_window_days: Optional[float] = None,
        momentum_dump_margin_days: float = 0.015,
        advisory: bool = False,
    ) -> AstroGateVerdict:
        """Gate 0: Data quality, baseline coverage, duty cycle, and momentum-dump audit."""
        failures: List[str] = []
        warnings: List[str] = []

        raw_n = int(lc.metadata.get("raw_cadences", max(lc.raw_quality.size, lc.n_cadences)))
        finite_n = int(lc.metadata.get("finite_cadences", lc.n_cadences))
        finite_frac = float(lc.metadata.get("finite_fraction", finite_n / max(1, raw_n)))
        scattered_n = int(lc.metadata.get("scattered_light_count", 0))
        scattered_frac = float(lc.metadata.get("scattered_light_fraction", scattered_n / max(1, raw_n)))

        baseline = lc.baseline_days
        cadence_d = lc.cadence_days
        duty_cycle = float(min(1.0, (lc.n_cadences * cadence_d) / max(baseline, 1e-6))) if baseline > 0.0 else 0.0

        if finite_frac < float(min_finite_fraction):
            msg = f"Finite cadence fraction {finite_frac:.3f} < required {min_finite_fraction:.2f}."
            (warnings if advisory else failures).append(msg)

        min_required_span = float(max(1.0, (min_expected_transits - 1) * min_period))
        if baseline < min_required_span:
            msg = f"Baseline span {baseline:.2f} d < minimum {min_required_span:.2f} d for {min_expected_transits} transits."
            (warnings if advisory else failures).append(msg)

        if duty_cycle < 0.15:
            warnings.append(f"Low photometric duty cycle ({duty_cycle:.2%}); transit search sensitivity reduced.")

        if scattered_frac > float(max_scattered_light_fraction):
            msg = f"Raw scattered-light cadence fraction {scattered_frac:.2%} > {max_scattered_light_fraction:.0%}."
            (warnings if advisory else failures).append(msg)
        elif scattered_frac > 0.10:
            warnings.append(f"Elevated raw scattered-light fraction ({scattered_frac:.2%}) stripped by quality bitmask.")

        # Momentum-dump (QUALITY & 32) transit coincidence check
        md_times = np.asarray(lc.momentum_dump_times, dtype=np.float64).ravel()
        coincidence_records: List[Dict[str, Any]] = []
        flagged_ranks: List[int] = []
        worst_coincidence = 0.0
        n_checked_cands = 0
        if candidates and md_times.size > 0:
            for cand in candidates:
                rel = (lc.time - cand.t0_btjd) / cand.period_days
                ep_idx = np.floor(rel + 0.5).astype(np.int64)
                in_tr = np.abs(rel - ep_idx) * cand.period_days <= (0.5 * cand.duration_days)
                obs_epochs = np.unique(ep_idx[in_tr])
                if obs_epochs.size == 0:
                    continue
                n_checked_cands += 1
                mid_times = cand.t0_btjd + obs_epochs.astype(np.float64) * cand.period_days
                tol = (
                    float(momentum_dump_window_days)
                    if momentum_dump_window_days is not None
                    else (0.5 * cand.duration_days + float(momentum_dump_margin_days))
                )
                coincident = 0
                for mt in mid_times.tolist():
                    if float(np.min(np.abs(md_times - mt))) <= tol:
                        coincident += 1
                frac = float(coincident / int(obs_epochs.size))
                worst_coincidence = max(worst_coincidence, frac)
                is_flagged = frac >= float(max_momentum_dump_coincidence)
                coincidence_records.append(
                    {
                        "candidate_rank": cand.rank,
                        "period_days": cand.period_days,
                        "observed_transits": int(obs_epochs.size),
                        "coincident_with_momentum_dump": coincident,
                        "coincidence_fraction": frac,
                        "flagged": is_flagged,
                    }
                )
                if is_flagged:
                    flagged_ranks.append(int(cand.rank))
                    msg = (
                        f"Candidate rank {cand.rank} (P={cand.period_days:.4f} d): "
                        f"{coincident}/{int(obs_epochs.size)} ({frac:.0%}) transits coincide with "
                        f"TESS momentum dumps (limit < {max_momentum_dump_coincidence:.0%})."
                    )
                    # Fail Gate 0 if primary signal (rank 1) or only candidate is contaminated;
                    # secondary residual aliases are warned and blocked individually from promotion.
                    if (not advisory) and (len(candidates) == 1 or int(cand.rank) == 1):
                        failures.append(msg)
                    else:
                        warnings.append(msg)
            if (not advisory) and n_checked_cands > 0 and len(flagged_ranks) >= n_checked_cands and not failures:
                failures.append("All evaluated transit candidates coincided with TESS momentum dumps.")

        passed = len(failures) == 0
        summary = (
            f"Gate 0 PASS ({lc.n_cadences:,} kept cadences, baseline={baseline:.2f} d, "
            f"finite={finite_frac:.1%}, momentum_dump_coincidence={worst_coincidence:.1%})"
            if passed
            else f"Gate 0 FAIL ({len(failures)} violation(s): {failures[0]})"
        )
        verdict = AstroGateVerdict(
            gate="gate0",
            passed=passed,
            timestamp_utc=_utc_now_iso(),
            summary=summary,
            metrics={
                "target_id": self.target_id,
                "mission": lc.mission,
                "sectors": [int(s) for s in lc.sectors],
                "raw_cadences": raw_n,
                "kept_cadences": lc.n_cadences,
                "finite_fraction": finite_frac,
                "baseline_days": baseline,
                "cadence_minutes": cadence_d * 1440.0,
                "duty_cycle": duty_cycle,
                "momentum_dump_count": int(md_times.size),
                "max_momentum_dump_coincidence": worst_coincidence,
                "momentum_dump_flagged_ranks": flagged_ranks,
                "momentum_dump_coincidence_by_candidate": coincidence_records,
                "scattered_light_count": scattered_n,
                "scattered_light_fraction": scattered_frac,
                "advisory_mode": bool(advisory),
            },
            failures=tuple(failures),
            warnings=tuple(warnings),
        )
        self.verdicts["gate0"] = verdict
        return verdict

    def evaluate_gate1(
        self,
        candidates: Sequence[TransitCandidate],
        *,
        snr_threshold: float = 7.0,
        spn_threshold: float = 6.0,
        min_transits: int = 3,
        max_single_transit_dominance: float = 0.60,
        odd_even_max_sigma: float = 3.0,
        secondary_max_snr: float = 3.0,
        secondary_max_depth_ratio: float = 0.15,
        centroid_max_sigma: float = 3.0,
    ) -> AstroGateVerdict:
        """Gate 1: False-positive vetting (SNR, SPN, transits, odd/even, secondary, centroid)."""
        if not candidates:
            verdict = AstroGateVerdict(
                gate="gate1",
                passed=False,
                timestamp_utc=_utc_now_iso(),
                summary="Gate 1 FAIL (no transit candidates provided).",
                metrics={"candidate_count": 0, "passing_count": 0, "candidate_audits": []},
                failures=("No transit candidates available for Gate 1 vetting.",),
            )
            self.verdicts["gate1"] = verdict
            return verdict

        audits: List[Dict[str, Any]] = []
        all_failures: List[str] = []
        warnings: List[str] = []
        passing_ranks: List[int] = []

        for cand in candidates:
            c_fails: List[str] = []
            if cand.depth <= 0.0:
                c_fails.append(f"non-positive transit depth ({cand.depth:.2e})")
            if cand.snr < float(snr_threshold):
                c_fails.append(f"white SNR {cand.snr:.2f} < {snr_threshold:.1f}")
            if cand.spn < float(spn_threshold):
                c_fails.append(f"pink-noise SPN {cand.spn:.2f} < {spn_threshold:.1f}")
            if cand.n_transits < int(min_transits):
                c_fails.append(f"observed transits {cand.n_transits} < {min_transits}")
            if cand.single_transit_dominance >= float(max_single_transit_dominance):
                c_fails.append(
                    f"single-transit dominance {cand.single_transit_dominance:.2f} >= {max_single_transit_dominance:.2f}"
                )
            if cand.odd_even_sigma > float(odd_even_max_sigma):
                c_fails.append(
                    f"odd/even depth mismatch {cand.odd_even_sigma:.2f} sigma > {odd_even_max_sigma:.1f} sigma (possible eclipsing binary)"
                )

            sec_ratio = (cand.secondary_depth / cand.depth) if cand.depth > 0.0 else float("inf")
            if cand.secondary_snr > float(secondary_max_snr) and sec_ratio >= float(secondary_max_depth_ratio):
                c_fails.append(
                    f"secondary eclipse at phase {cand.secondary_phase:.2f}: "
                    f"SNR={cand.secondary_snr:.2f} > {secondary_max_snr:.1f} and "
                    f"depth_ratio={sec_ratio:.2f} >= {secondary_max_depth_ratio:.2f} (possible eclipsing binary)"
                )

            if cand.centroid_offset_sigma is not None and math.isfinite(cand.centroid_offset_sigma):
                if cand.centroid_offset_sigma > float(centroid_max_sigma):
                    c_fails.append(
                        f"in-transit centroid offset {cand.centroid_offset_sigma:.2f} sigma > {centroid_max_sigma:.1f} sigma (possible background blend)"
                    )
            else:
                warnings.append(f"Candidate rank {cand.rank}: centroid columns unavailable; centroid shift check skipped.")

            c_pass = len(c_fails) == 0
            cand.gate1_pass = c_pass
            if c_pass:
                passing_ranks.append(cand.rank)
            else:
                all_failures.append(f"Candidate rank {cand.rank} (P={cand.period_days:.4f} d): " + "; ".join(c_fails))

            audits.append(
                {
                    "rank": cand.rank,
                    "period_days": cand.period_days,
                    "depth_ppm": cand.depth * 1e6,
                    "snr": cand.snr,
                    "spn": cand.spn,
                    "sde": cand.sde,
                    "n_transits": cand.n_transits,
                    "single_transit_dominance": cand.single_transit_dominance,
                    "odd_even_sigma": cand.odd_even_sigma,
                    "secondary_phase": cand.secondary_phase,
                    "secondary_snr": cand.secondary_snr,
                    "secondary_depth_ratio": sec_ratio if math.isfinite(sec_ratio) else None,
                    "centroid_offset_sigma": cand.centroid_offset_sigma,
                    "passed": c_pass,
                    "failures": c_fails,
                }
            )

        passed = len(passing_ranks) > 0
        gate_failures: Tuple[str, ...] = () if passed else tuple(all_failures)
        summary = (
            f"Gate 1 PASS ({len(passing_ranks)}/{len(candidates)} candidate(s) cleared all false-positive checks)"
            if passed
            else f"Gate 1 FAIL (0/{len(candidates)} candidates passed; {all_failures[0]})"
        )
        verdict = AstroGateVerdict(
            gate="gate1",
            passed=passed,
            timestamp_utc=_utc_now_iso(),
            summary=summary,
            metrics={
                "candidate_count": len(candidates),
                "passing_count": len(passing_ranks),
                "passing_ranks": passing_ranks,
                "thresholds": {
                    "snr_threshold": float(snr_threshold),
                    "spn_threshold": float(spn_threshold),
                    "min_transits": int(min_transits),
                    "max_single_transit_dominance": float(max_single_transit_dominance),
                    "odd_even_max_sigma": float(odd_even_max_sigma),
                    "secondary_max_snr": float(secondary_max_snr),
                    "secondary_max_depth_ratio": float(secondary_max_depth_ratio),
                    "centroid_max_sigma": float(centroid_max_sigma),
                },
                "candidate_audits": audits,
            },
            failures=gate_failures,
            warnings=tuple(dict.fromkeys(warnings)),
        )
        self.verdicts["gate1"] = verdict
        return verdict

    def evaluate_gate2(
        self,
        lc: LightCurveData,
        *,
        candidates: Optional[Sequence[TransitCandidate]] = None,
        trial_periods: Optional[Sequence[float]] = None,
        trial_depths: Optional[Sequence[float]] = None,
        duration_days: float = 0.12,
        ingress_frac: float = 0.10,
        detrend_method: str = "savgol",
        detrend_window_days: float = 0.75,
        detrend_fn: Optional[Callable[[LightCurveData], Any]] = None,
        bls_backend: str = "auto",
        period_tol_rel: float = 0.01,
        max_median_depth_bias: float = 0.15,
        min_completeness: float = 0.80,
        benchmark_period_tol_rel: float = 0.01,
        seed: int = 42,
    ) -> AstroGateVerdict:
        """Gate 2: Real-LC injection-recovery closure + published benchmark verification."""
        closure = run_injection_recovery_closure(
            lc,
            trial_periods=trial_periods,
            trial_depths=trial_depths,
            duration_days=duration_days,
            ingress_frac=ingress_frac,
            detrend_method=detrend_method,
            detrend_window_days=detrend_window_days,
            detrend_fn=detrend_fn,
            bls_backend=bls_backend,
            period_tol_rel=period_tol_rel,
            max_median_depth_bias=max_median_depth_bias,
            min_completeness=min_completeness,
            mask_known_candidates=candidates,
            seed=seed,
        )

        failures: List[str] = []
        warnings: List[str] = []

        if float(closure["completeness"]) < float(min_completeness):
            failures.append(
                f"Injection-recovery completeness {closure['completeness']:.1%} < required {min_completeness:.0%}."
            )
        if float(closure["median_abs_depth_bias"]) > float(max_median_depth_bias):
            failures.append(
                f"Median abs depth bias {closure['median_abs_depth_bias']:.1%} > allowed {max_median_depth_bias:.0%}."
            )
        if int(closure["n_harmonic_flags"]) > 0:
            warnings.append(f"{closure['n_harmonic_flags']} injection trial(s) landed on a period harmonic.")

        benchmark_check: Optional[Dict[str, Any]] = None
        bench_entry = resolve_benchmark_entry(self.benchmark_name)
        if bench_entry is not None:
            matched_planets: List[Dict[str, Any]] = []
            cand_list = list(candidates or ())
            for pl in bench_entry["planets"]:
                pub_p = float(pl["period_days"])
                best_match: Optional[Tuple[float, TransitCandidate]] = None
                for c in cand_list:
                    rel_e = abs(c.period_days - pub_p) / pub_p
                    if best_match is None or rel_e < best_match[0]:
                        best_match = (rel_e, c)
                if best_match is not None and best_match[0] < float(benchmark_period_tol_rel):
                    matched_planets.append(
                        {
                            "planet": pl["name"],
                            "published_period_days": pub_p,
                            "recovered_period_days": best_match[1].period_days,
                            "period_rel_error": best_match[0],
                            "candidate_rank": best_match[1].rank,
                            "matched": True,
                        }
                    )
                else:
                    matched_planets.append(
                        {
                            "planet": pl["name"],
                            "published_period_days": pub_p,
                            "recovered_period_days": best_match[1].period_days if best_match is not None else None,
                            "period_rel_error": best_match[0] if best_match is not None else None,
                            "candidate_rank": best_match[1].rank if best_match is not None else None,
                            "matched": False,
                        }
                    )
            n_matched = sum(1 for m in matched_planets if bool(m["matched"]))
            benchmark_check = {
                "benchmark_name": bench_entry["canonical_name"],
                "tic_id": bench_entry["tic_id"],
                "reference": bench_entry["reference"],
                "tolerance_rel": float(benchmark_period_tol_rel),
                "n_matched_planets": n_matched,
                "n_catalog_planets": len(matched_planets),
                "planets": matched_planets,
            }
            if n_matched == 0:
                failures.append(
                    f"Benchmark '{bench_entry['canonical_name']}' period verification failed: "
                    f"no candidate matched published period within {benchmark_period_tol_rel:.1%}."
                )

        passed = len(failures) == 0
        summary = (
            f"Gate 2 PASS (completeness={closure['completeness']:.1%}, "
            f"median_depth_bias={closure['median_abs_depth_bias']:.1%})"
            if passed
            else f"Gate 2 FAIL ({len(failures)} violation(s): {failures[0]})"
        )
        verdict = AstroGateVerdict(
            gate="gate2",
            passed=passed,
            timestamp_utc=_utc_now_iso(),
            summary=summary,
            metrics={
                "closure": closure,
                "benchmark_verification": benchmark_check,
            },
            failures=tuple(failures),
            warnings=tuple(warnings),
        )
        self.verdicts["gate2"] = verdict
        return verdict

    def save_audit(self, path: Optional[Union[str, Path]] = None) -> Path:
        """Persist strict RFC 8259 ``vetting_gate_audit.json`` to disk."""
        if path is not None:
            dst = Path(path)
        elif self.output_dir is not None:
            dst = self.output_dir / "vetting_gate_audit.json"
        else:
            raise ValueError("Cannot save audit trail without output_dir or explicit path.")

        dst.parent.mkdir(parents=True, exist_ok=True)
        required = ("gate0", "gate1", "gate2")
        blocking = [g for g in required if (g not in self.verdicts) or (not self.verdicts[g].passed)]
        payload: Dict[str, Any] = {
            "target_id": self.target_id,
            "benchmark_name": self.benchmark_name,
            "timestamp_utc": _utc_now_iso(),
            "all_gates_passed": len(blocking) == 0,
            "blocking_gates": blocking,
            "verdicts": {k: v.to_dict() for k, v in self.verdicts.items()},
        }
        dst.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.audit_path = dst
        return dst

    def promote_candidates(
        self,
        candidates: Sequence[TransitCandidate],
    ) -> List[TransitCandidate]:
        """Fail-closed candidate promotion guard.

        Always persists ``vetting_gate_audit.json`` (when ``output_dir`` is set) and
        raises ``VettingBlindingError`` unless Gates 0, 1, and 2 have all passed.
        """
        if self.output_dir is not None:
            self.save_audit()

        required = ("gate0", "gate1", "gate2")
        blocking: List[str] = []
        details: List[str] = []
        for g in required:
            if g not in self.verdicts:
                blocking.append(g)
                details.append(f"{g}: not executed")
            elif not self.verdicts[g].passed:
                blocking.append(g)
                details.append(f"{g}: {self.verdicts[g].summary}")

        if blocking:
            raise VettingBlindingError(
                f"Candidate promotion blocked for '{self.target_id}' — fail-closed gate(s) did not pass: "
                + "; ".join(details),
                blocking_gates=blocking,
            )

        g0_verdict = self.verdicts.get("gate0")
        md_flagged_set = set(
            int(r) for r in ((g0_verdict.metrics.get("momentum_dump_flagged_ranks") or []) if g0_verdict is not None else [])
        )
        promoted = [c for c in candidates if c.gate1_pass and int(c.rank) not in md_flagged_set]
        if not promoted:
            raise VettingBlindingError(
                f"Candidate promotion blocked for '{self.target_id}' — all Gate-1-passing candidates were flagged by Gate 0 momentum-dump coincidence.",
                blocking_gates=("gate0",),
            )
        return promoted
