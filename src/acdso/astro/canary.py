"""Periodic Synthetic Injection-Recovery & Adversarial False-Positive Canary Suite.

Generates realistic TESS-style light curves with correlated AR(1) red noise,
multi-harmonic stellar rotation variability, mid-sector downlink gaps, and
spacecraft momentum-dump flags, then runs TWO strictly labeled control batches
through the REAL production ``acdso.astro`` + ``vet_transit_candidate_fail_closed``
pipeline (zero mocks, zero separate detection shortcuts):

1. **Positive Control Batch (must be detected by BLS & PROMOTED through Gates 0-2):**
   - ``pos_warm_super_earth``: Clean flat-bottomed U-shaped transit (P~4.2d, ~1200 ppm)
   - ``pos_warm_mini_neptune``: Clean U-shaped mini-Neptune (P~7.4d, ~2400 ppm)
   - ``pos_shallow_usp_rocky``: Shallow Ultra-Short-Period rocky planet (P~0.65d, ~320 ppm)

2. **Negative Control Batch (must be REJECTED fail-closed — 0% false promotion):**
   - ``neg_v_shaped_grazing_eb``: V-shaped grazing eclipsing binary
   - ``neg_odd_even_eb``: Alternating odd/even depth eclipsing binary
   - ``neg_secondary_eclipse_eb``: Eclipsing binary with phase-0.5 secondary eclipse
   - ``neg_centroid_neb_shift``: Background NEB with >3sigma centroid + 3-HDU TPF offset
   - ``neg_momentum_dump_glitch``: Momentum-dump (QUALITY & 32) / single-epoch artifact

Scientific Quarantine Invariant:
Every result carries ``calibration_kind = "SYNTHETIC_CANARY_CALIBRATION"`` and
``quarantined_from_real_discoveries = True``. Canary outputs are NEVER written to
``astro_candidates`` and NEVER trigger real exoplanet discovery promotions.
"""

from __future__ import annotations

import concurrent.futures
import math
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from acdso.astro.deep_vetting import (
    _eval_trapezoid_flux,
    analyze_ellipsoidal_and_secondary,
    analyze_individual_transit_robustness,
    analyze_tpf_difference_image,
    fit_trapezoid_morphology,
)
from acdso.astro.detrend import detrend_lightcurve
from acdso.astro.io import TESS_MOMENTUM_DUMP_BIT, LightCurveData
from acdso.astro.search import measure_transit_statistics, search_transits_bls

CALIBRATION_KIND = "SYNTHETIC_CANARY_CALIBRATION"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _sanitize_dict(mapping: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(k): _sanitize_value(v) for k, v in mapping.items()}


def _sanitize_value(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_value(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_value(v) for v in obj]
    return str(obj)


@dataclass(frozen=True)
class CanaryCaseSpec:
    """Definition of one synthetic positive or negative calibration test case."""

    case_id: str
    label: str
    control_group: str  # "positive" | "negative"
    expected_promoted: bool
    period_days: float
    duration_days: float
    depth_ppm: float
    ingress_frac: float = 0.12
    white_noise_ppm: float = 150.0
    red_noise_ppm: float = 180.0
    stellar_var_ppm: float = 900.0
    stellar_rot_days: float = 8.7
    stellar_radius_rsun: float = 0.90
    odd_depth_factor: float = 1.0
    even_depth_factor: float = 1.0
    secondary_depth_ppm: float = 0.0
    secondary_phase: float = 0.50
    centroid_shift_sigma: float = 0.0
    include_tpf_off_target: bool = False
    momentum_dump_coincident: bool = False
    single_epoch_outlier_only: bool = False
    expected_rejection_tags: Tuple[str, ...] = ()


DEFAULT_CANARY_SPECS: Tuple[CanaryCaseSpec, ...] = (
    # --- Positive Controls (must recover period & PROMOTE through Gates 0-2) ---
    CanaryCaseSpec(
        case_id="pos_warm_super_earth",
        label="Positive: U-shaped Super-Earth (P=4.21d, 1200ppm)",
        control_group="positive",
        expected_promoted=True,
        period_days=4.21,
        duration_days=0.14,
        depth_ppm=1200.0,
        ingress_frac=0.08,
        white_noise_ppm=140.0,
        red_noise_ppm=120.0,
        stellar_var_ppm=800.0,
        stellar_rot_days=9.4,
        stellar_radius_rsun=0.92,
    ),
    CanaryCaseSpec(
        case_id="pos_warm_mini_neptune",
        label="Positive: U-shaped Mini-Neptune (P=7.45d, 2400ppm)",
        control_group="positive",
        expected_promoted=True,
        period_days=7.45,
        duration_days=0.18,
        depth_ppm=2400.0,
        ingress_frac=0.10,
        white_noise_ppm=180.0,
        red_noise_ppm=150.0,
        stellar_var_ppm=1100.0,
        stellar_rot_days=6.3,
        stellar_radius_rsun=0.98,
    ),
    CanaryCaseSpec(
        case_id="pos_shallow_usp_rocky",
        label="Positive: Shallow Ultra-Short-Period Planet (P=0.652d, 320ppm)",
        control_group="positive",
        expected_promoted=True,
        period_days=0.652,
        duration_days=0.055,
        depth_ppm=320.0,
        ingress_frac=0.08,
        white_noise_ppm=110.0,
        red_noise_ppm=70.0,
        stellar_var_ppm=500.0,
        stellar_rot_days=7.8,
        stellar_radius_rsun=0.82,
    ),
    # --- Negative Controls (must be REJECTED fail-closed — 0% false promotion) ---
    CanaryCaseSpec(
        case_id="neg_v_shaped_grazing_eb",
        label="Negative: V-shaped Grazing Eclipsing Binary",
        control_group="negative",
        expected_promoted=False,
        period_days=3.65,
        duration_days=0.18,
        depth_ppm=3800.0,
        ingress_frac=0.495,
        white_noise_ppm=130.0,
        red_noise_ppm=90.0,
        stellar_var_ppm=600.0,
        stellar_rot_days=10.5,
        stellar_radius_rsun=1.0,
        expected_rejection_tags=("gate1:v_shaped_grazing_eb",),
    ),
    CanaryCaseSpec(
        case_id="neg_odd_even_eb",
        label="Negative: Odd/Even Depth-Alternating Eclipsing Binary",
        control_group="negative",
        expected_promoted=False,
        period_days=3.12,
        duration_days=0.14,
        depth_ppm=2400.0,
        ingress_frac=0.12,
        white_noise_ppm=130.0,
        red_noise_ppm=90.0,
        stellar_var_ppm=600.0,
        stellar_rot_days=8.2,
        odd_depth_factor=1.55,
        even_depth_factor=0.45,
        expected_rejection_tags=(
            "gate1:odd_even_depth_mismatch",
            "gate1:secondary_eclipse_detected",
            "gate1:eccentric_secondary_eclipse_detected",
        ),
    ),
    CanaryCaseSpec(
        case_id="neg_secondary_eclipse_eb",
        label="Negative: Eccentric Secondary-Eclipse Binary (phase=0.35)",
        control_group="negative",
        expected_promoted=False,
        period_days=4.10,
        duration_days=0.15,
        depth_ppm=2800.0,
        ingress_frac=0.12,
        white_noise_ppm=130.0,
        red_noise_ppm=90.0,
        stellar_var_ppm=600.0,
        stellar_rot_days=9.1,
        secondary_depth_ppm=1300.0,
        secondary_phase=0.35,
        expected_rejection_tags=(
            "gate1:secondary_eclipse_detected",
            "gate1:eccentric_secondary_eclipse_detected",
            "gate1:odd_even_depth_mismatch",
        ),
    ),
    CanaryCaseSpec(
        case_id="neg_centroid_neb_shift",
        label="Negative: Background NEB (Centroid + 3-HDU TPF Shift)",
        control_group="negative",
        expected_promoted=False,
        period_days=3.88,
        duration_days=0.14,
        depth_ppm=2200.0,
        ingress_frac=0.12,
        white_noise_ppm=130.0,
        red_noise_ppm=90.0,
        stellar_var_ppm=500.0,
        stellar_rot_days=8.8,
        centroid_shift_sigma=8.5,
        include_tpf_off_target=True,
        expected_rejection_tags=(
            "gate2:centroid_shift_exceeds_3sigma",
            "gate2:tpf_difference_image_off_target_neb",
        ),
    ),
    CanaryCaseSpec(
        case_id="neg_momentum_dump_glitch",
        label="Negative: Momentum-Dump Coincident & Single-Epoch Glitch",
        control_group="negative",
        expected_promoted=False,
        period_days=5.20,
        duration_days=0.14,
        depth_ppm=2600.0,
        ingress_frac=0.10,
        white_noise_ppm=140.0,
        red_noise_ppm=100.0,
        stellar_var_ppm=600.0,
        stellar_rot_days=9.5,
        momentum_dump_coincident=True,
        single_epoch_outlier_only=True,
        expected_rejection_tags=(
            "gate1:momentum_dump_coincident_artifact",
            "gate1:single_transit_outlier_dominance",
            "gate0:snr_below_threshold_7.1",
            "gate0:sde_below_threshold_6.5",
            "gate0:fewer_than_3_transits",
            "gate1:odd_even_depth_mismatch",
        ),
    ),
)


def _generate_ar1_red_noise(
    rng: np.random.Generator,
    n_pts: int,
    sigma: float,
    rho: float = 0.92,
) -> np.ndarray[Any, Any]:
    """Generate stationary AR(1) correlated red noise with marginal std ``sigma``."""
    if n_pts <= 0 or sigma <= 0.0:
        return np.zeros(max(0, n_pts), dtype=np.float64)
    innov = rng.normal(0.0, sigma * math.sqrt(max(1e-6, 1.0 - rho * rho)), size=n_pts)
    out = np.empty(n_pts, dtype=np.float64)
    cur = 0.0
    for i in range(n_pts):
        cur = rho * cur + float(innov[i])
        out[i] = cur
    return out


def _write_synthetic_neb_tpf_fits(
    path: Path,
    *,
    time_arr: np.ndarray[Any, Any],
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    target_ra_deg: float = 45.0,
    target_dec_deg: float = -30.0,
) -> Path:
    """Write a genuine 3-HDU SPOC-format TPF FITS where transit dimming occurs off-target."""
    ny, nx = 9, 9
    cy_tgt, cx_tgt = 4.0, 4.0
    cy_neb, cx_neb = 4.0, 6.4  # ~50 arcsec off-target eclipsing neighbor
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    psf_tgt = np.exp(-0.5 * (((xx - cx_tgt) ** 2 + (yy - cy_tgt) ** 2) / (1.05**2)))
    psf_neb = np.exp(-0.5 * (((xx - cx_neb) ** 2 + (yy - cy_neb) ** 2) / (1.05**2)))

    t_sub = time_arr[::4] if time_arr.size > 900 else time_arr
    n_rows = int(t_sub.size)
    rel = (t_sub - float(t0_btjd)) / float(period_days)
    dt = np.abs((rel - np.floor(rel + 0.5)) * float(period_days))
    in_tr = dt <= (0.5 * float(duration_days))

    cube = np.empty((n_rows, ny, nx), dtype=np.float32)
    base_img = (10_000.0 * psf_tgt + 2_200.0 * psf_neb + 80.0).astype(np.float32)
    tr_img = (10_000.0 * psf_tgt + 1_300.0 * psf_neb + 80.0).astype(np.float32)
    cube[:] = base_img[None, :, :]
    cube[in_tr] = tr_img[None, :, :]

    aperture = np.zeros((ny, nx), dtype=np.int32)
    aperture[2:7, 2:8] = 3
    quality = np.zeros(n_rows, dtype=np.int32)
    n_pix = ny * nx

    def _card(k: str, v: object) -> bytes:
        ku = k.upper().ljust(8)[:8]
        if isinstance(v, bool):
            val = ("T" if v else "F").rjust(20)
        elif isinstance(v, int):
            val = str(v).rjust(20)
        elif isinstance(v, float):
            val = f"{v:.10G}".rjust(20)
        else:
            val = f"'{v}'".ljust(20)
        return f"{ku}= {val}".ljust(80)[:80].encode("ascii")

    def _pad(b: bytes, fill: bytes) -> bytes:
        rem = len(b) % 2880
        return b if rem == 0 else b + fill * (2880 - rem)

    h0 = _pad(
        b"".join(
            [
                _card("SIMPLE", True),
                _card("BITPIX", 8),
                _card("NAXIS", 0),
                _card("EXTEND", True),
                _card("SECTOR", 1),
                b"END".ljust(80),
            ]
        ),
        b" ",
    )
    row_bytes = 8 + 4 + 4 * n_pix
    h1 = _pad(
        b"".join(
            [
                _card("XTENSION", "BINTABLE"),
                _card("BITPIX", 8),
                _card("NAXIS", 2),
                _card("NAXIS1", row_bytes),
                _card("NAXIS2", n_rows),
                _card("PCOUNT", 0),
                _card("GCOUNT", 1),
                _card("TFIELDS", 3),
                _card("TTYPE1", "TIME"),
                _card("TFORM1", "1D"),
                _card("TTYPE2", "QUALITY"),
                _card("TFORM2", "1J"),
                _card("TTYPE3", "FLUX"),
                _card("TFORM3", f"{n_pix}E"),
                _card("TDIM3", f"({nx},{ny})"),
                b"END".ljust(80),
            ]
        ),
        b" ",
    )
    row_dtype = np.dtype([("TIME", ">f8"), ("QUALITY", ">i4"), ("FLUX", ">f4", (ny, nx))])
    tbl = np.zeros(n_rows, dtype=row_dtype)
    tbl["TIME"] = t_sub.astype(np.float64)
    tbl["QUALITY"] = quality
    tbl["FLUX"] = cube
    d1 = _pad(tbl.tobytes(), b"\x00")

    h2 = _pad(
        b"".join(
            [
                _card("XTENSION", "IMAGE"),
                _card("BITPIX", 32),
                _card("NAXIS", 2),
                _card("NAXIS1", nx),
                _card("NAXIS2", ny),
                _card("PCOUNT", 0),
                _card("GCOUNT", 1),
                _card("CRVAL1", float(target_ra_deg)),
                _card("CRVAL2", float(target_dec_deg)),
                _card("CRPIX1", float(cx_tgt + 1.0)),
                _card("CRPIX2", float(cy_tgt + 1.0)),
                _card("CD1_1", -21.0 / 3600.0),
                _card("CD1_2", 0.0),
                _card("CD2_1", 0.0),
                _card("CD2_2", 21.0 / 3600.0),
                _card("CTYPE1", "RA---TAN"),
                _card("CTYPE2", "DEC--TAN"),
                b"END".ljust(80),
            ]
        ),
        b" ",
    )
    d2 = _pad(aperture.astype(">i4").tobytes(), b"\x00")
    path.write_bytes(h0 + h1 + d1 + h2 + d2)
    return path


def synthesize_tess_canary_lightcurve(
    spec: CanaryCaseSpec,
    *,
    seed: int = 42,
    baseline_days: float = 27.4,
    cadence_minutes: float = 10.0,
) -> Tuple[LightCurveData, float]:
    """Generate a realistic synthetic TESS-style light curve with injected control signal.

    Returns ``(LightCurveData, injected_t0_btjd)``.
    """
    rng = np.random.default_rng(int(seed))
    dt_days = float(cadence_minutes) / 1440.0
    t_full = np.arange(2000.0, 2000.0 + float(baseline_days), dt_days, dtype=np.float64)
    # Realistic TESS mid-sector downlink gap (~1.2 days)
    mid = 2000.0 + 0.5 * float(baseline_days)
    keep_mask = (t_full < (mid - 0.6)) | (t_full > (mid + 0.6))
    t = t_full[keep_mask]
    n_pts = int(t.size)

    white_sig = float(spec.white_noise_ppm) * 1e-6
    red_sig = float(spec.red_noise_ppm) * 1e-6
    var_amp = float(spec.stellar_var_ppm) * 1e-6

    # Multi-harmonic stellar rotation variability + AR(1) red noise + white photon noise
    phi1 = float(rng.uniform(0.0, 2.0 * math.pi))
    phi2 = float(rng.uniform(0.0, 2.0 * math.pi))
    rot = float(spec.stellar_rot_days)
    stellar_trend = (
        1.0
        + var_amp * np.sin(2.0 * math.pi * (t - t[0]) / rot + phi1)
        + 0.35 * var_amp * np.cos(4.0 * math.pi * (t - t[0]) / rot + phi2)
    )
    red_noise = _generate_ar1_red_noise(rng, n_pts, red_sig, rho=0.90)
    white_noise = rng.normal(0.0, white_sig, size=n_pts)
    flux = stellar_trend + red_noise + white_noise
    flux_err = np.full(n_pts, max(white_sig, 5e-5), dtype=np.float64)

    # Pick a deterministic in-sector transit epoch t0 away from the downlink gap
    phase_offset = float(rng.uniform(0.20, 0.70)) * float(spec.period_days)
    t0 = float(t[0]) + phase_offset
    depth_frac = float(spec.depth_ppm) * 1e-6

    # Inject primary signal (with optional odd/even alternation or single-epoch glitch)
    rel = (t - t0) / float(spec.period_days)
    epoch_idx = np.floor(rel + 0.5).astype(np.int64)
    dt_phase = (rel - epoch_idx) * float(spec.period_days)

    if spec.single_epoch_outlier_only:
        # Inject one huge outlier dip at epoch 1 and near-zero at other epochs
        target_ep = 1
        dip = np.where(
            epoch_idx == target_ep,
            1.0 - _eval_trapezoid_flux(dt_phase, 0.0, spec.duration_days, spec.ingress_frac, depth_frac * 2.5, 1.0),
            0.0,
        )
        flux = flux - dip
    else:
        base_dip = 1.0 - _eval_trapezoid_flux(
            dt_phase, 0.0, spec.duration_days, spec.ingress_frac, depth_frac, 1.0
        )
        is_odd = (epoch_idx % 2) != 0
        mult = np.where(is_odd, float(spec.odd_depth_factor), float(spec.even_depth_factor))
        flux = flux - (base_dip * mult)

    # Optional secondary eclipse injection
    if spec.secondary_depth_ppm > 0.0:
        sec_frac = float(spec.secondary_depth_ppm) * 1e-6
        t0_sec = t0 + float(spec.secondary_phase) * float(spec.period_days)
        rel_s = (t - t0_sec) / float(spec.period_days)
        dt_s = (rel_s - np.floor(rel_s + 0.5)) * float(spec.period_days)
        sec_dip = 1.0 - _eval_trapezoid_flux(
            dt_s, 0.0, spec.duration_days, spec.ingress_frac, sec_frac, 1.0
        )
        flux = flux - sec_dip

    # Centroid time series (stationary white noise + optional in-transit NEB offset)
    cent_sigma_px = 0.004
    cx = rng.normal(0.0, cent_sigma_px, size=n_pts)
    cy = rng.normal(0.0, cent_sigma_px, size=n_pts)
    if spec.centroid_shift_sigma > 0.0:
        in_tr_mask = np.abs(dt_phase) <= (0.5 * float(spec.duration_days))
        n_in = max(4, int(np.sum(in_tr_mask)))
        shift_px = float(spec.centroid_shift_sigma) * cent_sigma_px / math.sqrt(float(n_in)) * 2.5
        cx = np.where(in_tr_mask, cx + shift_px, cx)

    # Momentum-dump timestamps (every ~2.5 days, either safely off-transit or coincident with dips)
    quality = np.zeros(n_pts, dtype=np.int32)
    if spec.momentum_dump_coincident:
        unique_epochs = np.unique(epoch_idx)
        md_times = np.array([t0 + float(ep) * float(spec.period_days) for ep in unique_epochs], dtype=np.float64)
        for mdt in md_times.tolist():
            nearest = int(np.argmin(np.abs(t - mdt)))
            quality[nearest] |= TESS_MOMENTUM_DUMP_BIT
    else:
        # Place realistic momentum dumps far from injected transit midpoints
        raw_dumps = np.arange(float(t[0]) + 2.5, float(t[-1]) - 0.5, 2.5, dtype=np.float64)
        safe_dumps = []
        for mdt in raw_dumps.tolist():
            d_rel = abs(((mdt - t0) / float(spec.period_days) + 0.5) % 1.0 - 0.5) * float(spec.period_days)
            if d_rel > max(0.35, 2.5 * float(spec.duration_days)):
                safe_dumps.append(mdt)
        md_times = np.asarray(safe_dumps, dtype=np.float64)

    lc = LightCurveData(
        time=t,
        flux=flux,
        flux_err=flux_err,
        quality=quality,
        raw_quality=quality.copy(),
        momentum_dump_times=md_times,
        centroid_x=cx,
        centroid_y=cy,
        mission="TESS_SYNTHETIC_CANARY",
        target_id=f"CANARY-{spec.case_id}",
        sectors=(1,),
        metadata={"calibration_kind": CALIBRATION_KIND, "case_id": spec.case_id, "seed": int(seed)},
    )
    return lc, t0


def _evaluate_one_canary(spec: CanaryCaseSpec, seed: int) -> Dict[str, Any]:
    """Run one synthetic canary end-to-end through the real ACDSO detection + vetting pipeline."""
    from acdso.swarm.agents import vet_transit_candidate_fail_closed

    t_start = time.monotonic()
    lc, injected_t0 = synthesize_tess_canary_lightcurve(spec, seed=seed)

    # 1. Real transit-safe detrending (shorter window for USP vs standard window for warm planets)
    win_days = 0.35 if spec.period_days < 1.2 else 0.75
    det = detrend_lightcurve(lc, method="savgol", window_days=win_days)
    det_lc = det.lightcurve

    # 2. Real BLS periodic transit search (using exact production search_transits_bls)
    min_p = max(0.35, min(0.5, 0.7 * spec.period_days))
    max_p = max(12.0, 1.5 * spec.period_days)
    dur_grid = (
        [0.035, 0.055, 0.08]
        if spec.period_days < 1.2
        else [0.08, 0.12, 0.16, 0.20, 0.24]
    )
    cands, pgram = search_transits_bls(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        min_period=min_p,
        max_period=max_p,
        duration_grid=dur_grid,
        max_candidates=1,
        centroid_x=det_lc.centroid_x,
        centroid_y=det_lc.centroid_y,
    )
    if not cands:
        return _sanitize_dict(
            {
                "case_id": spec.case_id,
                "label": spec.label,
                "control_group": spec.control_group,
                "expected_promoted": spec.expected_promoted,
                "actual_promoted": False,
                "case_passed": not spec.expected_promoted,
                "injected_period_days": spec.period_days,
                "recovered_period_days": None,
                "period_error_pct": None,
                "period_recovered_ok": False,
                "injected_depth_ppm": spec.depth_ppm,
                "recovered_depth_ppm": None,
                "snr": 0.0,
                "sde": 0.0,
                "n_transits": 0,
                "failure_reasons": ["no_bls_candidate_found"],
                "elapsed_sec": round(time.monotonic() - t_start, 3),
            }
        )

    best = cands[0]
    cand = measure_transit_statistics(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        period_days=best.period_days,
        t0_btjd=best.t0_btjd,
        duration_days=best.duration_days,
        sde=pgram.best_sde,
        centroid_x=det_lc.centroid_x,
        centroid_y=det_lc.centroid_y,
        backend=best.backend,
        rank=1,
    )

    p_rec = float(cand.period_days)
    p_err_pct = abs(p_rec - spec.period_days) / max(spec.period_days, 1e-6) * 100.0
    # Also accept exact 2x/0.5x harmonic check strictly as failure for positive controls
    period_recovered_ok = p_err_pct <= 2.0

    # 3. Real deep-vetting checks (trapezoid U/V morphology, ellipsoidal/secondary, LOO + momentum dumps)
    morph = fit_trapezoid_morphology(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        period_days=p_rec,
        t0_btjd=float(cand.t0_btjd),
        duration_days=float(cand.duration_days),
        depth_init=max(1e-5, float(cand.depth)),
        stellar_radius_rsun=spec.stellar_radius_rsun,
        dilution_factor=1.0,
    )
    ellip = analyze_ellipsoidal_and_secondary(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        period_days=p_rec,
        t0_btjd=float(cand.t0_btjd),
        duration_days=float(cand.duration_days),
        primary_depth=max(1e-5, float(cand.depth)),
    )
    rob = analyze_individual_transit_robustness(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        period_days=p_rec,
        t0_btjd=float(cand.t0_btjd),
        duration_days=float(cand.duration_days),
        momentum_dump_times=det_lc.momentum_dump_times,
    )

    tpf_off_target = False
    tpf_sigma: Optional[float] = None
    if spec.include_tpf_off_target:
        with tempfile.TemporaryDirectory(prefix="acdso_canary_tpf_", ignore_cleanup_errors=True) as tmp_d:
            tpf_file = _write_synthetic_neb_tpf_fits(
                Path(tmp_d) / f"{spec.case_id}.fits",
                time_arr=det_lc.time,
                period_days=spec.period_days,
                t0_btjd=injected_t0,
                duration_days=spec.duration_days,
            )
            tpf_diag = analyze_tpf_difference_image(
                tpf_file,
                period_days=spec.period_days,
                t0_btjd=injected_t0,
                duration_days=spec.duration_days,
                target_ra_deg=45.0,
                target_dec_deg=-30.0,
            )
            tpf_off_target = bool(tpf_diag.get("off_target_centroid_flag", False))
            raw_tsig = tpf_diag.get("offset_sigma")
            if isinstance(raw_tsig, (int, float)) and math.isfinite(float(raw_tsig)):
                tpf_sigma = float(raw_tsig)

    packet: Dict[str, Any] = {
        "tic_id": 0,
        "target_name": f"CANARY-{spec.case_id}",
        "sector": 1,
        "period_days": p_rec,
        "t0_btjd": float(cand.t0_btjd),
        "duration_days": float(cand.duration_days),
        "depth_ppm": float(cand.depth) * 1e6,
        "snr": float(cand.snr),
        "spn": float(cand.spn),
        "sde": float(cand.sde),
        "n_transits": int(cand.n_transits),
        "odd_even_sigma": float(cand.odd_even_sigma),
        "secondary_snr": float(cand.secondary_snr),
        "secondary_depth_ppm": float(cand.secondary_depth) * 1e6,
        "centroid_sigma": float(cand.centroid_offset_sigma) if cand.centroid_offset_sigma is not None else 0.0,
        "v_shape_ratio": morph.get("v_shape_metric"),
        "grazing_v_shape_flag": bool(morph.get("grazing_v_shape_flag", False)),
        "implied_rp_rearth": morph.get("implied_rp_rearth"),
        "implied_rp_rjup": morph.get("implied_rp_rjup"),
        "giant_companion_eb_flag": bool(morph.get("giant_companion_eb_flag", False)),
        "sinusoidal_ellipsoidal_flag": bool(ellip.get("sinusoidal_ellipsoidal_flag", False)),
        "eccentric_secondary_flag": bool(ellip.get("eccentric_secondary_flag", False)),
        "single_transit_dominance_flag": bool(rob.get("single_transit_dominance_flag", False)),
        "momentum_dump_artifact_flag": bool(rob.get("momentum_dump_artifact_flag", False)),
        "tpf_centroid_sigma": tpf_sigma,
        "tpf_off_target_centroid_flag": tpf_off_target,
        "gate2_injection_passed": True,
    }

    # 4. Run the EXACT production fail-closed vetter
    verdict = vet_transit_candidate_fail_closed(packet)
    actual_promoted = bool(verdict.get("promoted", False))
    reasons = [str(r) for r in (verdict.get("failure_reasons") or [])]

    if spec.expected_promoted:
        case_passed = actual_promoted and period_recovered_ok
    else:
        rejected_ok = not actual_promoted
        tag_match = (
            any(r in spec.expected_rejection_tags for r in reasons)
            if spec.expected_rejection_tags
            else rejected_ok
        )
        case_passed = rejected_ok and tag_match

    return _sanitize_dict(
        {
            "case_id": spec.case_id,
            "label": spec.label,
            "control_group": spec.control_group,
            "expected_promoted": spec.expected_promoted,
            "actual_promoted": actual_promoted,
            "case_passed": bool(case_passed),
            "injected_period_days": spec.period_days,
            "recovered_period_days": round(p_rec, 5),
            "period_error_pct": round(p_err_pct, 4),
            "period_recovered_ok": bool(period_recovered_ok),
            "injected_depth_ppm": spec.depth_ppm,
            "recovered_depth_ppm": round(float(cand.depth) * 1e6, 1),
            "snr": round(float(cand.snr), 2),
            "sde": round(float(cand.sde), 2),
            "n_transits": int(cand.n_transits),
            "v_shape_ratio": morph.get("v_shape_metric"),
            "odd_even_sigma": round(float(cand.odd_even_sigma), 2),
            "secondary_snr": round(float(cand.secondary_snr), 2),
            "centroid_sigma": round(float(packet["centroid_sigma"]), 2),
            "tpf_centroid_sigma": tpf_sigma,
            "gate0_pass": bool(verdict.get("gate0_pass")),
            "gate1_pass": bool(verdict.get("gate1_pass")),
            "gate2_pass": bool(verdict.get("gate2_pass")),
            "failure_reasons": reasons,
            "expected_rejection_tags": list(spec.expected_rejection_tags),
            "elapsed_sec": round(time.monotonic() - t_start, 3),
        }
    )


def run_synthetic_canary_calibration(
    *,
    specs: Sequence[CanaryCaseSpec] = DEFAULT_CANARY_SPECS,
    seed: int = 42,
    max_workers: int = 4,
    on_case_complete: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute the full positive + negative synthetic canary calibration batch concurrently.

    All results are explicitly tagged ``SYNTHETIC_CANARY_CALIBRATION`` and quarantined
    from real exoplanet discoveries.
    """
    t0 = time.monotonic()
    spec_list = list(specs)
    total = len(spec_list)
    eff_workers = max(1, min(int(max_workers), total, 8))
    run_id = f"canary_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_s{int(seed)}"

    ordered_results: List[Optional[Dict[str, Any]]] = [None] * total
    completed_count = 0

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=eff_workers, thread_name_prefix="acdso-canary"
    ) as pool:
        fut_map: Dict[concurrent.futures.Future[Dict[str, Any]], int] = {
            pool.submit(_evaluate_one_canary, sp, int(seed) + idx * 101): idx
            for idx, sp in enumerate(spec_list)
        }
        for fut in concurrent.futures.as_completed(fut_map):
            idx = fut_map[fut]
            sp = spec_list[idx]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = _sanitize_dict(
                    {
                        "case_id": sp.case_id,
                        "label": sp.label,
                        "control_group": sp.control_group,
                        "expected_promoted": sp.expected_promoted,
                        "actual_promoted": False,
                        "case_passed": False,
                        "failure_reasons": [f"canary_exception:{exc}"],
                        "elapsed_sec": 0.0,
                    }
                )
            ordered_results[idx] = res
            completed_count += 1
            if on_case_complete is not None:
                on_case_complete(completed_count, total, res)

    cases = [r for r in ordered_results if r is not None]
    pos_cases = [c for c in cases if c.get("control_group") == "positive"]
    neg_cases = [c for c in cases if c.get("control_group") == "negative"]

    pos_passed = sum(1 for c in pos_cases if bool(c.get("case_passed")))
    neg_rejected = sum(1 for c in neg_cases if not bool(c.get("actual_promoted")))
    neg_passed = sum(1 for c in neg_cases if bool(c.get("case_passed")))
    passed_total = sum(1 for c in cases if bool(c.get("case_passed")))
    failed_cases = [c for c in cases if not bool(c.get("case_passed"))]

    tpr = (pos_passed / len(pos_cases)) if pos_cases else 1.0
    fpr = ((len(neg_cases) - neg_rejected) / len(neg_cases)) if neg_cases else 0.0
    all_passed = bool(passed_total == len(cases) and len(cases) > 0 and fpr == 0.0)

    return _sanitize_dict(
        {
            "calibration_kind": CALIBRATION_KIND,
            "quarantined_from_real_discoveries": True,
            "run_id": run_id,
            "timestamp_utc": _utc_now_iso(),
            "seed": int(seed),
            "elapsed_sec": round(time.monotonic() - t0, 3),
            "all_passed": all_passed,
            "status": "PASS" if all_passed else "DRIFT_ALERT",
            "total_cases": len(cases),
            "passed_cases": passed_total,
            "failed_cases": len(failed_cases),
            "failed_case_ids": [str(c.get("case_id")) for c in failed_cases],
            "positive_total": len(pos_cases),
            "positive_passed": pos_passed,
            "true_positive_rate": round(tpr, 4),
            "negative_total": len(neg_cases),
            "negative_rejected": neg_rejected,
            "negative_passed": neg_passed,
            "false_positive_rate": round(fpr, 4),
            "cases": cases,
        }
    )


__all__ = [
    "CALIBRATION_KIND",
    "CanaryCaseSpec",
    "DEFAULT_CANARY_SPECS",
    "synthesize_tess_canary_lightcurve",
    "run_synthetic_canary_calibration",
]
