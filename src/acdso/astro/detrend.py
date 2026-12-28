"""Transit-preserving stellar variability and instrumental detrending.

Implements orbital-gap splitting and iterative asymmetric sigma-clipped
continuum estimation (Savitzky-Golay on uniform cadence grid, least-squares
B-spline, and Tukey's biweight location estimator) so deep planetary transits
are masked out of the baseline fit rather than eroded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import LSQUnivariateSpline, PchipInterpolator
from scipy.signal import savgol_filter

from acdso.astro.io import LightCurveData

VALID_DETREND_METHODS: Tuple[str, ...] = ("savgol", "spline", "biweight")


def split_lightcurve_segments(
    time: np.ndarray[Any, Any],
    max_gap_days: float = 0.5,
) -> List[Tuple[int, int]]:
    """Split a time-sorted light curve into contiguous segments across downlink/sector gaps."""
    t = np.asarray(time, dtype=np.float64).ravel()
    n = int(t.size)
    if n == 0:
        return []
    if n == 1:
        return [(0, 1)]
    if max_gap_days <= 0.0:
        raise ValueError(f"max_gap_days must be positive (got {max_gap_days})")

    diffs = np.diff(t)
    breaks = np.flatnonzero(diffs > float(max_gap_days)) + 1
    edges = [0] + [int(b) for b in breaks.tolist()] + [n]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1) if edges[i + 1] > edges[i]]


@dataclass
class DetrendResult:
    """Output of transit-safe light-curve detrending with scatter diagnostics."""

    lightcurve: LightCurveData
    trend: np.ndarray[Any, Any]
    masked_in_transit_fraction: float
    segment_count: int
    method: str
    window_days: float
    cdpp_ppm_approx: float
    mad_ppm: float
    raw_mad_ppm: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "window_days": float(self.window_days),
            "segment_count": int(self.segment_count),
            "masked_in_transit_fraction": float(self.masked_in_transit_fraction),
            "raw_mad_ppm": float(self.raw_mad_ppm),
            "mad_ppm": float(self.mad_ppm),
            "cdpp_ppm_approx": float(self.cdpp_ppm_approx),
            "rms_reduction_factor": float(self.raw_mad_ppm / self.mad_ppm) if self.mad_ppm > 0.0 else None,
        }


def _robust_mad_sigma(values: np.ndarray[Any, Any]) -> float:
    fin = values[np.isfinite(values)]
    if fin.size == 0:
        return 0.0
    med = float(np.median(fin))
    mad = float(np.median(np.abs(fin - med)))
    sigma = 1.4826 * mad
    if sigma <= 0.0:
        std_v = float(np.std(fin))
        sigma = std_v if math.isfinite(std_v) else 0.0
    return sigma


def _estimate_cdpp_1hr_ppm(time: np.ndarray[Any, Any], flux: np.ndarray[Any, Any]) -> float:
    """Estimate approximate 1-hour Combined Differential Photometric Precision (CDPP) in ppm."""
    t = np.asarray(time, dtype=np.float64).ravel()
    f = np.asarray(flux, dtype=np.float64).ravel()
    fin = np.isfinite(t) & np.isfinite(f)
    t = t[fin]
    f = f[fin]
    if t.size < 4:
        return _robust_mad_sigma(f) * 1e6

    # Bin into non-overlapping 1-hour (1/24 day) bins using fast integer bin indices
    bin_width_days = 1.0 / 24.0
    t0 = float(t[0])
    bin_idx = np.floor((t - t0) / bin_width_days).astype(np.int64)
    uniq_bins, inv, counts = np.unique(bin_idx, return_inverse=True, return_counts=True)
    if uniq_bins.size >= 8:
        sums = np.bincount(inv, weights=f)
        means = sums / np.maximum(counts, 1)
        # Keep bins with reasonable cadence occupancy
        min_pts = max(1, int(np.median(counts) * 0.5))
        valid_means = means[counts >= min_pts]
        if valid_means.size >= 6:
            return float(_robust_mad_sigma(valid_means) * 1e6)

    # Fallback: white-noise scaling from cadence MAD
    dt = float(np.median(np.diff(t)))
    n_per_hr = max(1.0, bin_width_days / max(dt, 1e-6))
    return float((_robust_mad_sigma(f) / math.sqrt(n_per_hr)) * 1e6)


def _fit_savgol_segment(
    t_seg: np.ndarray[Any, Any],
    f_seg: np.ndarray[Any, Any],
    good_mask: np.ndarray[Any, Any],
    window_days: float,
    polyorder: int,
) -> np.ndarray[Any, Any]:
    n = int(t_seg.size)
    t_good = t_seg[good_mask]
    f_good = f_seg[good_mask]
    if t_good.size < 4:
        med = float(np.median(f_good)) if f_good.size > 0 else float(np.median(f_seg))
        return np.full(n, med, dtype=np.float64)

    span = float(t_seg[-1] - t_seg[0])
    if span <= 0.0:
        return np.full(n, float(np.median(f_good)), dtype=np.float64)

    diffs = np.diff(t_seg)
    pos_diffs = diffs[diffs > 0.0]
    dt_med = float(np.median(pos_diffs)) if pos_diffs.size > 0 else (span / max(1, n - 1))
    # Cap uniform resampling grid so ultra-short cadences or long segments stay fast
    min_dt = max(dt_med, span / 25_000.0)
    n_grid = max(5, int(round(span / min_dt)) + 1)
    t_grid = np.linspace(float(t_seg[0]), float(t_seg[-1]), n_grid, dtype=np.float64)
    uniq_m = np.concatenate(([True], np.diff(t_good) > 1e-12))
    t_u = t_good[uniq_m]
    f_u = f_good[uniq_m]
    if t_u.size >= 4:
        # Shape-preserving monotone cubic bridge avoids linear chord sag across masked transits
        pchip = PchipInterpolator(t_u, f_u, extrapolate=True)
        f_grid = np.asarray(pchip(np.clip(t_grid, float(t_u[0]), float(t_u[-1]))), dtype=np.float64)
    else:
        f_grid = np.interp(t_grid, t_good, f_good)

    dt_grid = span / max(1, n_grid - 1)
    win_pts = int(round(window_days / max(dt_grid, 1e-9)))
    if win_pts % 2 == 0:
        win_pts += 1
    max_odd = n_grid if (n_grid % 2 == 1) else (n_grid - 1)
    win_pts = min(win_pts, max_odd)
    p_eff = min(int(polyorder), max(1, win_pts - 2))
    if win_pts < p_eff + 2:
        win_pts = p_eff + 2
        if win_pts % 2 == 0:
            win_pts += 1
    if win_pts > max_odd or win_pts < 3:
        deg = min(int(polyorder), max(0, int(t_good.size) - 1))
        t_c = t_good - float(np.mean(t_good))
        scale = max(float(np.std(t_c)), 1e-6)
        coeffs = np.polyfit(t_c / scale, f_good, deg=deg)
        return np.asarray(np.polyval(coeffs, (t_seg - float(np.mean(t_good))) / scale), dtype=np.float64)

    trend_grid = np.asarray(
        savgol_filter(f_grid, window_length=win_pts, polyorder=p_eff, mode="interp"),
        dtype=np.float64,
    )
    return np.asarray(np.interp(t_seg, t_grid, trend_grid), dtype=np.float64)


def _fit_spline_segment(
    t_seg: np.ndarray[Any, Any],
    f_seg: np.ndarray[Any, Any],
    good_mask: np.ndarray[Any, Any],
    window_days: float,
    polyorder: int,
) -> np.ndarray[Any, Any]:
    n = int(t_seg.size)
    t_good = t_seg[good_mask]
    f_good = f_seg[good_mask]
    if t_good.size < 4:
        med = float(np.median(f_good)) if f_good.size > 0 else float(np.median(f_seg))
        return np.full(n, med, dtype=np.float64)

    # Deduplicate strictly increasing timestamps for LSQUnivariateSpline
    uniq_mask = np.concatenate(([True], np.diff(t_good) > 1e-12))
    t_u = t_good[uniq_mask]
    f_u = f_good[uniq_mask]
    if t_u.size < 5:
        return np.full(n, float(np.median(f_u)), dtype=np.float64)

    t_min = float(t_u[0])
    t_max = float(t_u[-1])
    span = t_max - t_min
    k_eff = max(1, min(int(polyorder), 3, int(t_u.size) - 2))

    n_intervals = max(1, int(math.floor(span / max(window_days, 1e-6))))
    if n_intervals >= 2:
        raw_knots = np.linspace(t_min, t_max, n_intervals + 1, dtype=np.float64)[1:-1]
        # Keep only interior knots that leave >= k_eff+1 points in every interval (Schoenberg-Whitney)
        valid_knots: List[float] = []
        last_edge = t_min
        for kt in raw_knots.tolist():
            left_count = int(np.sum((t_u >= last_edge) & (t_u < kt)))
            right_rem = int(np.sum(t_u > kt))
            if left_count >= (k_eff + 2) and right_rem >= (k_eff + 2):
                valid_knots.append(float(kt))
                last_edge = float(kt)
        if valid_knots:
            try:
                spl = LSQUnivariateSpline(t_u, f_u, t=np.asarray(valid_knots, dtype=np.float64), k=k_eff)
                t_eval = np.clip(t_seg, t_min, t_max)
                out = np.asarray(spl(t_eval), dtype=np.float64)
                if bool(np.all(np.isfinite(out))):
                    return out
            except Exception:
                pass

    deg = min(k_eff, max(0, int(t_u.size) - 1))
    t_mid = 0.5 * (t_min + t_max)
    half = max(0.5 * span, 1e-6)
    coeffs = np.polyfit((t_u - t_mid) / half, f_u, deg=deg)
    return np.asarray(np.polyval(coeffs, (t_seg - t_mid) / half), dtype=np.float64)


def _local_quadratic_biweight(
    t_win: np.ndarray[Any, Any],
    y_win: np.ndarray[Any, Any],
    t_center: float,
    half_w: float,
    c: float = 5.0,
) -> float:
    """Evaluate local quadratic Tukey biweight IRLS at ``t_center`` (zero curvature lag + outlier-proof)."""
    n = int(y_win.size)
    if n == 0:
        return 1.0
    med = float(np.median(y_win))
    if n < 5 or half_w <= 0.0:
        return med

    u_pos = np.clip((t_win - t_center) / half_w, -1.0, 1.0)
    w_spatial = (1.0 - np.abs(u_pos) ** 3) ** 3
    w_spatial = np.maximum(w_spatial, 1e-6)
    design = np.column_stack((np.ones(n, dtype=np.float64), u_pos, u_pos * u_pos))

    w_rob = np.ones(n, dtype=np.float64)
    val = med
    for _ in range(3):
        w_tot = w_spatial * w_rob
        if float(np.sum(w_tot > 0.0)) < 4:
            break
        sw = np.sqrt(w_tot)
        a_w = design * sw[:, None]
        b_w = y_win * sw
        try:
            coeffs, *_ = np.linalg.lstsq(a_w, b_w, rcond=None)
        except np.linalg.LinAlgError:
            break
        pred = design @ coeffs
        if not bool(np.all(np.isfinite(pred))):
            break
        val = float(coeffs[0])
        resid = y_win - pred
        mad = float(np.median(np.abs(resid - np.median(resid))))
        scale = 1.4826 * mad
        if scale <= 1e-12:
            break
        u_r = resid / (c * scale)
        w_rob = np.where(np.abs(u_r) < 1.0, (1.0 - u_r * u_r) ** 2, 0.0)
    return val if math.isfinite(val) else med


def _fit_biweight_segment(
    t_seg: np.ndarray[Any, Any],
    f_seg: np.ndarray[Any, Any],
    good_mask: np.ndarray[Any, Any],
    window_days: float,
) -> np.ndarray[Any, Any]:
    n = int(t_seg.size)
    t_good = t_seg[good_mask]
    f_good = f_seg[good_mask]
    if t_good.size < 4:
        med = float(np.median(f_good)) if f_good.size > 0 else float(np.median(f_seg))
        return np.full(n, med, dtype=np.float64)

    t_min = float(t_seg[0])
    t_max = float(t_seg[-1])
    span = t_max - t_min
    if span <= 0.0:
        return np.full(n, float(np.median(f_good)), dtype=np.float64)

    half_w = 0.5 * float(window_days)
    step = max(float(window_days) / 10.0, span / 1500.0)
    n_knots = max(3, int(math.ceil(span / max(step, 1e-6))) + 1)
    t_knots = np.linspace(t_min, t_max, n_knots, dtype=np.float64)

    left_idx = np.searchsorted(t_good, t_knots - half_w, side="left")
    right_idx = np.searchsorted(t_good, t_knots + half_w, side="right")
    knot_vals = np.empty(n_knots, dtype=np.float64)
    fallback_med = float(np.median(f_good))
    for i in range(n_knots):
        lo = int(left_idx[i])
        hi = int(right_idx[i])
        if hi - lo >= 5:
            knot_vals[i] = _local_quadratic_biweight(t_good[lo:hi], f_good[lo:hi], float(t_knots[i]), half_w)
        elif hi > lo:
            knot_vals[i] = float(np.median(f_good[lo:hi]))
        else:
            knot_vals[i] = fallback_med

    if n_knots >= 4:
        pchip = PchipInterpolator(t_knots, knot_vals, extrapolate=True)
        return np.asarray(pchip(np.clip(t_seg, t_min, t_max)), dtype=np.float64)
    return np.asarray(np.interp(t_seg, t_knots, knot_vals), dtype=np.float64)


def detrend_lightcurve(
    lc: LightCurveData,
    *,
    method: str = "savgol",
    window_days: float = 0.75,
    polyorder: int = 3,
    sigma_lower: float = 2.5,
    sigma_upper: float = 3.5,
    n_iter: int = 3,
    max_gap_days: float = 0.5,
    mask_transits: Optional[np.ndarray[Any, Any]] = None,
) -> DetrendResult:
    """Remove stellar variability and instrumental drifts without eroding planetary transits.

    Splits the light curve across orbital downlink / sector gaps (``max_gap_days``) and
    iteratively clips downward dips (``sigma_lower``) and upward flares (``sigma_upper``)
    before fitting the continuum model.
    """
    method_norm = str(method).strip().lower()
    if method_norm not in VALID_DETREND_METHODS:
        raise ValueError(f"Unsupported detrend method {method!r}. Expected one of {VALID_DETREND_METHODS}.")
    if window_days <= 0.0:
        raise ValueError(f"window_days must be positive (got {window_days})")
    if polyorder < 0:
        raise ValueError(f"polyorder must be >= 0 (got {polyorder})")
    if sigma_lower <= 0.0 or sigma_upper <= 0.0:
        raise ValueError(f"sigma_lower and sigma_upper must be positive (got {sigma_lower}, {sigma_upper})")
    if n_iter < 1:
        raise ValueError(f"n_iter must be >= 1 (got {n_iter})")

    time = np.asarray(lc.time, dtype=np.float64).ravel()
    flux = np.asarray(lc.flux, dtype=np.float64).ravel()
    flux_err = np.asarray(lc.flux_err, dtype=np.float64).ravel()
    quality = np.asarray(lc.quality, dtype=np.int64).ravel()
    centroid_x = np.asarray(lc.centroid_x, dtype=np.float64).ravel() if lc.centroid_x is not None else None
    centroid_y = np.asarray(lc.centroid_y, dtype=np.float64).ravel() if lc.centroid_y is not None else None
    n = int(time.size)
    if n == 0:
        raise ValueError("Cannot detrend an empty LightCurveData.")

    explicit_mask = np.zeros(n, dtype=bool)
    if mask_transits is not None:
        m_arr = np.asarray(mask_transits, dtype=bool).ravel()
        if m_arr.size != n:
            raise ValueError(
                f"mask_transits length ({m_arr.size}) does not match light curve length ({n})."
            )
        explicit_mask = m_arr

    # Enforce monotonic time ordering so gap-splitting, PCHIP bridging, and searchsorted remain exact
    if n > 1 and bool(np.any(np.diff(time) < 0.0)):
        order = np.argsort(time, kind="mergesort")
        time = time[order]
        flux = flux[order]
        flux_err = flux_err[order]
        if quality.size == n:
            quality = quality[order]
        if centroid_x is not None and centroid_x.size == n:
            centroid_x = centroid_x[order]
        if centroid_y is not None and centroid_y.size == n:
            centroid_y = centroid_y[order]
        explicit_mask = explicit_mask[order]

    raw_mad_ppm = _robust_mad_sigma(flux) * 1e6
    segments = split_lightcurve_segments(time, max_gap_days=max_gap_days)
    trend = np.ones(n, dtype=np.float64)
    clipped_total = np.zeros(n, dtype=bool)

    for start, stop in segments:
        t_seg = time[start:stop]
        f_seg = flux[start:stop]
        m_seg = explicit_mask[start:stop]
        good = (~m_seg) & np.isfinite(t_seg) & np.isfinite(f_seg)
        if int(np.sum(good)) < 4:
            good = np.isfinite(t_seg) & np.isfinite(f_seg)

        seg_trend = np.full(stop - start, float(np.median(f_seg[good])) if np.any(good) else 1.0, dtype=np.float64)

        for _it in range(int(n_iter)):
            if method_norm == "savgol":
                seg_trend = _fit_savgol_segment(t_seg, f_seg, good, window_days=window_days, polyorder=polyorder)
            elif method_norm == "spline":
                seg_trend = _fit_spline_segment(t_seg, f_seg, good, window_days=window_days, polyorder=polyorder)
            else:
                seg_trend = _fit_biweight_segment(t_seg, f_seg, good, window_days=window_days)

            resid = f_seg - seg_trend
            sigma = _robust_mad_sigma(resid[good])
            if sigma <= 0.0:
                break

            # Asymmetric clipping: stricter downward threshold protects transits from biasing continuum
            down_outliers = resid < (-float(sigma_lower) * sigma)
            up_outliers = resid > (float(sigma_upper) * sigma)

            # Multi-cadence rolling-mean downward dip detector: protects faint-star transits
            # (e.g. M-dwarfs where single-cadence SNR < 2.5 sigma but 1-hour binned SNR >> 3 sigma)
            if t_seg.size > 12:
                diffs_s = np.diff(t_seg)
                pos_d = diffs_s[diffs_s > 0.0]
                dt_s = float(np.median(pos_d)) if pos_d.size > 0 else 0.01
                box_pts = max(3, min(45, int(round(0.045 / max(dt_s, 1e-5)))))
                if box_pts >= 5 and box_pts < int(t_seg.size // 4):
                    box_kernel = np.ones(box_pts, dtype=np.float64) / float(box_pts)
                    resid_smooth = np.convolve(np.nan_to_num(resid, nan=0.0), box_kernel, mode="same")
                    sigma_smooth = _robust_mad_sigma(resid_smooth[good])
                    if sigma_smooth > 0.0:
                        smooth_dips = resid_smooth < (-float(sigma_lower) * sigma_smooth)
                        down_outliers = down_outliers | smooth_dips

                # Dilate contiguous downward transit dips by ~35 min (ingress/egress shoulder protection)
                if bool(np.any(down_outliers)):
                    pad_pts = max(1, min(18, int(round(0.025 / max(dt_s, 1e-5)))))
                    run_kernel = np.ones(2, dtype=np.int64)
                    multi_dip = np.convolve(down_outliers.astype(np.int64), run_kernel, mode="same") >= 2
                    if bool(np.any(multi_dip)):
                        dil_kernel = np.ones(2 * pad_pts + 1, dtype=np.int64)
                        dilated = np.convolve(multi_dip.astype(np.int64), dil_kernel, mode="same") > 0
                        down_outliers = down_outliers | dilated

            inlier = (~down_outliers) & (~up_outliers)
            new_good = (~m_seg) & inlier & np.isfinite(f_seg)
            if int(np.sum(new_good)) < max(4, int(0.25 * (stop - start))):
                break
            if bool(np.array_equal(new_good, good)):
                break
            good = new_good

        # Final continuum fit using converged transit-masked continuum points
        if method_norm == "savgol":
            seg_trend = _fit_savgol_segment(t_seg, f_seg, good, window_days=window_days, polyorder=polyorder)
        elif method_norm == "spline":
            seg_trend = _fit_spline_segment(t_seg, f_seg, good, window_days=window_days, polyorder=polyorder)
        else:
            seg_trend = _fit_biweight_segment(t_seg, f_seg, good, window_days=window_days)

        # Guard positivity
        seg_med = float(np.median(f_seg[good])) if bool(np.any(good)) else 1.0
        bad_tr = (~np.isfinite(seg_trend)) | (seg_trend <= 0.0)
        if bool(np.any(bad_tr)):
            seg_trend = np.where(bad_tr, seg_med if seg_med > 0.0 else 1.0, seg_trend)

        trend[start:stop] = seg_trend
        clipped_total[start:stop] = ~good

    detrended_flux = flux / trend
    detrended_err = flux_err / trend

    mad_ppm = _robust_mad_sigma(detrended_flux) * 1e6
    cdpp_ppm_approx = _estimate_cdpp_1hr_ppm(time, detrended_flux)
    masked_frac = float(np.mean(clipped_total))

    meta = dict(lc.metadata)
    meta["detrend"] = {
        "method": method_norm,
        "window_days": float(window_days),
        "polyorder": int(polyorder),
        "sigma_lower": float(sigma_lower),
        "sigma_upper": float(sigma_upper),
        "n_iter": int(n_iter),
        "segment_count": len(segments),
        "masked_in_transit_fraction": masked_frac,
        "raw_mad_ppm": float(raw_mad_ppm),
        "mad_ppm": float(mad_ppm),
        "cdpp_ppm_approx": float(cdpp_ppm_approx),
    }

    detrended_lc = LightCurveData(
        time=time.copy(),
        flux=detrended_flux,
        flux_err=detrended_err,
        quality=quality.copy(),
        raw_quality=lc.raw_quality.copy(),
        momentum_dump_times=lc.momentum_dump_times.copy(),
        centroid_x=centroid_x.copy() if centroid_x is not None else None,
        centroid_y=centroid_y.copy() if centroid_y is not None else None,
        mission=lc.mission,
        target_id=lc.target_id,
        time_system=lc.time_system,
        sectors=lc.sectors,
        metadata=meta,
    )

    return DetrendResult(
        lightcurve=detrended_lc,
        trend=trend,
        masked_in_transit_fraction=masked_frac,
        segment_count=len(segments),
        method=method_norm,
        window_days=float(window_days),
        cdpp_ppm_approx=float(cdpp_ppm_approx),
        mad_ppm=float(mad_ppm),
        raw_mad_ppm=float(raw_mad_ppm),
    )
