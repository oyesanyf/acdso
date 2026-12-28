"""Publication-grade exoplanet transit reports, 4 Matplotlib figures, and CLI runner.

Generates strict RFC 8259 JSON (``allow_nan=False``), Markdown ``README.md``,
standalone base64-embedded ``report.html``, and 4 publication figures:
  1. ``fig1_raw_and_detrended_lightcurve.png``
  2. ``fig2_bls_periodogram_and_phase_fold.png``
  3. ``fig3_gate1_odd_even_and_secondary.png``
  4. ``fig4_gate2_injection_recovery_closure.png``
"""

from __future__ import annotations

import base64
import html as html_lib
import importlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from acdso.astro.detrend import DetrendResult, detrend_lightcurve
from acdso.astro.io import (
    LightCurveData,
    fetch_mast_lightcurve,
    iter_fits_lightcurve_chunks,
    load_fits_lightcurve,
    stitch_lightcurves,
)
from acdso.astro.search import (
    TransitCandidate,
    TransitPeriodogram,
    search_transits_bls,
    search_transits_tls,
)
from acdso.astro.vetting import (
    AstroGateVerdict,
    TransitVettingRunner,
    VettingBlindingError,
    resolve_benchmark_entry,
)

DEFAULT_REPO_URL: str = "https://github.com/oyesanyf/acdso"
DEFAULT_BENCHMARK_URL: str = "https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_stem(text: str, fallback: str = "astro") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(text)).strip("_-")
    return (cleaned[:40] or fallback).lower()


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


def _emit_progress(
    phase: int,
    total: int,
    name: str,
    status: str = "running",
    percent: Optional[int] = None,
    detail: str = "",
) -> None:
    pct = percent if percent is not None else int(round((phase / max(1, total)) * 100.0))
    payload = {
        "phase": int(phase),
        "total": int(total),
        "name": str(name),
        "status": str(status),
        "percent": max(0, min(100, int(pct))),
        "detail": str(detail),
    }
    print(f"[ACDSO_PROGRESS] {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _phase_bin(
    x: np.ndarray[Any, Any],
    y: np.ndarray[Any, Any],
    n_bins: int = 36,
    x_range: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    if x.size == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    lo = float(x_range[0]) if x_range is not None else float(np.min(x))
    hi = float(x_range[1]) if x_range is not None else float(np.max(x))
    if hi <= lo:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    centers: List[float] = []
    means: List[float] = []
    errs: List[float] = []
    for i in range(n_bins):
        mask = (x >= edges[i]) & (x < edges[i + 1])
        cnt = int(np.sum(mask))
        if cnt >= 1:
            vals = y[mask]
            centers.append(0.5 * (float(edges[i]) + float(edges[i + 1])))
            means.append(float(np.mean(vals)))
            errs.append(float(np.std(vals) / math.sqrt(cnt)) if cnt > 1 else 0.0)
    return (
        np.asarray(centers, dtype=np.float64),
        np.asarray(means, dtype=np.float64),
        np.asarray(errs, dtype=np.float64),
    )


def generate_astro_figures(
    raw_lc: LightCurveData,
    detrend_res: DetrendResult,
    periodogram: TransitPeriodogram,
    candidates: Sequence[TransitCandidate],
    verdicts: Mapping[str, AstroGateVerdict],
    figures_dir: Union[str, Path],
    *,
    benchmark_name: Optional[str] = None,
) -> Dict[str, str]:
    """Generate 4 publication-grade exoplanet diagnostic PNG figures.

    Returns an empty dict cleanly if ``matplotlib`` is not installed.
    """
    saved: Dict[str, str] = {}
    try:
        matplotlib: Any = importlib.import_module("matplotlib")
        matplotlib.use("Agg")
        plt: Any = importlib.import_module("matplotlib.pyplot")
    except ImportError:
        return saved

    fdir = Path(figures_dir)
    fdir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f8fafc",
            "grid.color": "#334155",
            "grid.alpha": 0.45,
            "font.size": 9.5,
        }
    )

    def _save(fig: Any, fname: str) -> str:
        dst = fdir / fname
        fig.savefig(str(dst), dpi=160, bbox_inches="tight")
        plt.close(fig)
        return str(dst)

    det_lc = detrend_res.lightcurve
    t = raw_lc.time
    # Decimate scatter plots gracefully when > 45,000 points for crisp, fast PNG rendering
    stride = max(1, int(t.size // 45_000))
    t_p = t[::stride]
    f_raw_p = raw_lc.flux[::stride]
    tr_p = detrend_res.trend[::stride]
    f_det_p = det_lc.flux[::stride]
    primary: Optional[TransitCandidate] = candidates[0] if candidates else None

    # ------------------------------------------------------------------
    # Figure 1: Raw + Trend & Detrended Light Curve with Momentum Dumps
    # ------------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(13.2, 6.8), sharex=True, gridspec_kw={"hspace": 0.12})
    ax0.plot(t_p, f_raw_p, ".", ms=1.8, color="#94a3b8", alpha=0.55, label="Normalized Raw Flux")
    ax0.plot(t_p, tr_p, "-", lw=1.6, color="#38bdf8", label=f"Detrend Continuum ({detrend_res.method}, w={detrend_res.window_days:.2f} d)")
    if raw_lc.momentum_dump_times.size > 0:
        for idx_md, md_t in enumerate(raw_lc.momentum_dump_times.tolist()[:40]):
            ax0.axvline(
                md_t,
                color="#f97316",
                ls=":",
                lw=0.8,
                alpha=0.55,
                label="Momentum Dump (QUALITY & 32)" if idx_md == 0 else None,
            )
    ax0.set_title(
        f"{raw_lc.target_id} ({raw_lc.mission}) — Raw & Transit-Safe Detrended Light Curve",
        fontsize=11,
        fontweight="bold",
    )
    ax0.set_ylabel("Relative Flux")
    ax0.grid(True)
    ax0.legend(fontsize=8, loc="upper right", facecolor="#0f172a", edgecolor="#475569")

    ax1.plot(t_p, (f_det_p - 1.0) * 1e6, ".", ms=1.8, color="#e2e8f0", alpha=0.55, label="Detrended Flux Residual")
    ax1.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    cand_colors = ("#34d399", "#fbbf24", "#f43f5e")
    t_lo, t_hi = float(np.min(t)), float(np.max(t))
    for ci, cand in enumerate(candidates[:3]):
        col = cand_colors[ci % len(cand_colors)]
        n_lo = int(math.floor((t_lo - cand.t0_btjd) / cand.period_days)) - 1
        n_hi = int(math.ceil((t_hi - cand.t0_btjd) / cand.period_days)) + 1
        tr_times = [cand.t0_btjd + k * cand.period_days for k in range(n_lo, n_hi + 1)]
        tr_times = [mt for mt in tr_times if t_lo <= mt <= t_hi]
        for ti, mt in enumerate(tr_times[:60]):
            ax1.axvline(
                mt,
                color=col,
                ls="--",
                lw=0.9,
                alpha=0.65,
                label=f"Cand #{cand.rank}: P={cand.period_days:.4f} d ({cand.depth * 1e6:.0f} ppm)" if ti == 0 else None,
            )
    ax1.set_xlabel(f"Time ({raw_lc.time_system}, days)")
    ax1.set_ylabel("Detrended Flux Offset (ppm)")
    ax1.grid(True)
    ax1.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax1.text(
        0.01,
        0.93,
        f"MAD = {detrend_res.mad_ppm:.0f} ppm | 1h CDPP ~ {detrend_res.cdpp_ppm_approx:.0f} ppm | Segments = {detrend_res.segment_count}",
        transform=ax1.transAxes,
        fontsize=8.5,
        bbox={"facecolor": "#0f172a", "edgecolor": "#475569", "alpha": 0.9},
    )
    saved["fig1_raw_and_detrended_lightcurve"] = _save(fig, "fig1_raw_and_detrended_lightcurve.png")

    # ------------------------------------------------------------------
    # Figure 2: BLS Periodogram & Primary Phase-Folded Transit
    # ------------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.24})
    ax0.plot(periodogram.periods, periodogram.power, "-", lw=1.0, color="#38bdf8", alpha=0.88, label=f"BLS ({periodogram.backend})")
    for ci, cand in enumerate(candidates[:3]):
        col = cand_colors[ci % len(cand_colors)]
        ax0.axvline(
            cand.period_days,
            color=col,
            ls="--",
            lw=1.3,
            label=f"Cand #{cand.rank}: P={cand.period_days:.4f} d (SNR={cand.snr:.1f})",
        )
    bench = resolve_benchmark_entry(benchmark_name)
    if bench is not None:
        for pi, pl in enumerate(bench["planets"]):
            pub_p = float(pl["period_days"])
            if float(np.min(periodogram.periods)) <= pub_p <= float(np.max(periodogram.periods)):
                ax0.axvline(
                    pub_p,
                    color="#a78bfa",
                    ls=":",
                    lw=1.3,
                    label=f"NASA Ref {pl['name']} ({pub_p:.4f} d)" if pi < 3 else None,
                )
    ax0.set_title(f"BLS Transit Periodogram (SDE = {periodogram.best_sde:.1f})", fontsize=10.5, fontweight="bold")
    ax0.set_xlabel("Orbital Period (days)")
    ax0.set_ylabel("BLS White SNR Power")
    ax0.grid(True)
    ax0.legend(fontsize=7.8, loc="upper right", facecolor="#0f172a", edgecolor="#475569")

    if primary is not None:
        rel = (det_lc.time - primary.t0_btjd) / primary.period_days
        dt_hr = (rel - np.floor(rel + 0.5)) * primary.period_days * 24.0
        half_win_hr = max(3.5 * primary.duration_days * 24.0, 4.0)
        win = np.abs(dt_hr) <= half_win_hr
        x_w = dt_hr[win]
        y_w = (det_lc.flux[win] - 1.0) * 1e6
        ax1.plot(x_w, y_w, ".", ms=2.2, color="#64748b", alpha=0.45, label="Unbinned Cadences")
        bx, by, be = _phase_bin(x_w, y_w, n_bins=34, x_range=(-half_win_hr, half_win_hr))
        if bx.size > 0:
            ax1.errorbar(bx, by, yerr=be, fmt="o", ms=4.2, color="#38bdf8", ecolor="#38bdf8", capsize=2.0, label="Phase-Binned Mean")
        # Box model overlay
        hd_hr = 0.5 * primary.duration_days * 24.0
        d_ppm = primary.depth * 1e6
        ax1.plot(
            [-half_win_hr, -hd_hr, -hd_hr, hd_hr, hd_hr, half_win_hr],
            [0.0, 0.0, -d_ppm, -d_ppm, 0.0, 0.0],
            "-",
            lw=2.0,
            color="#34d399",
            label=f"Box Depth = {d_ppm:.0f} +/- {primary.depth_err * 1e6:.0f} ppm",
        )
        ax1.set_title(
            f"Phase-Folded Primary Transit (P={primary.period_days:.5f} d, SNR={primary.snr:.1f}, SPN={primary.spn:.1f})",
            fontsize=10.0,
            fontweight="bold",
        )
        ax1.set_xlabel("Time from Mid-Transit (hours)")
        ax1.set_ylabel("Flux Residual (ppm)")
        ax1.grid(True)
        ax1.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    else:
        ax1.text(0.5, 0.5, "No candidate detected", ha="center", va="center", transform=ax1.transAxes)
    saved["fig2_bls_periodogram_and_phase_fold"] = _save(fig, "fig2_bls_periodogram_and_phase_fold.png")

    # ------------------------------------------------------------------
    # Figure 3: Gate 1 Odd/Even Depth Consistency & Phase-0.5 Secondary
    # ------------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.24})
    if primary is not None:
        rel = (det_lc.time - primary.t0_btjd) / primary.period_days
        ep_idx = np.floor(rel + 0.5).astype(np.int64)
        dt_hr = (rel - ep_idx) * primary.period_days * 24.0
        half_win_hr = max(3.0 * primary.duration_days * 24.0, 3.5)
        odd_m = ((ep_idx & 1) == 1) & (np.abs(dt_hr) <= half_win_hr)
        even_m = ((ep_idx & 1) == 0) & (np.abs(dt_hr) <= half_win_hr)

        bx_o, by_o, be_o = _phase_bin(dt_hr[odd_m], (det_lc.flux[odd_m] - 1.0) * 1e6, n_bins=24, x_range=(-half_win_hr, half_win_hr))
        bx_e, by_e, be_e = _phase_bin(dt_hr[even_m], (det_lc.flux[even_m] - 1.0) * 1e6, n_bins=24, x_range=(-half_win_hr, half_win_hr))
        if bx_o.size > 0:
            ax0.errorbar(bx_o, by_o, yerr=be_o, fmt="o-", ms=4.2, lw=1.3, color="#38bdf8", capsize=2.0, label=f"Odd Transits ({primary.odd_depth * 1e6:.0f} ppm)")
        if bx_e.size > 0:
            ax0.errorbar(bx_e, by_e, yerr=be_e, fmt="s--", ms=4.0, lw=1.3, color="#f97316", capsize=2.0, label=f"Even Transits ({primary.even_depth * 1e6:.0f} ppm)")
        ax0.axhline(-primary.odd_depth * 1e6, color="#38bdf8", ls=":", lw=1.0, alpha=0.8)
        ax0.axhline(-primary.even_depth * 1e6, color="#f97316", ls=":", lw=1.0, alpha=0.8)
        ax0.set_title(
            f"Gate 1 Odd vs. Even Consistency ($\\sigma_{{odd-even}}$ = {primary.odd_even_sigma:.2f})",
            fontsize=10.2,
            fontweight="bold",
        )
        ax0.set_xlabel("Time from Mid-Transit (hours)")
        ax0.set_ylabel("Flux Residual (ppm)")
        ax0.grid(True)
        ax0.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")

        phase_01 = rel - np.floor(rel)
        sec_win = (phase_01 >= 0.32) & (phase_01 <= 0.68)
        x_s = phase_01[sec_win]
        y_s = (det_lc.flux[sec_win] - 1.0) * 1e6
        ax1.plot(x_s, y_s, ".", ms=2.0, color="#64748b", alpha=0.35, label="Cadences (Phase 0.32-0.68)")
        bx_s, by_s, be_s = _phase_bin(x_s, y_s, n_bins=30, x_range=(0.35, 0.65))
        if bx_s.size > 0:
            ax1.errorbar(bx_s, by_s, yerr=be_s, fmt="o", ms=4.2, color="#fbbf24", ecolor="#fbbf24", capsize=2.0, label="Binned Secondary Scan")
        ax1.axvline(0.50, color="#94a3b8", ls="--", lw=1.1, label="Phase 0.50 (Circular Orbit)")
        ax1.axvline(primary.secondary_phase, color="#f43f5e", ls=":", lw=1.3, label=f"Peak Sec. Phase={primary.secondary_phase:.2f} (SNR={primary.secondary_snr:.2f})")
        ax1.axhline(0.0, color="#64748b", ls="-", lw=0.8)
        ax1.set_title(
            f"Gate 1 Secondary Eclipse Scan (Sec Depth = {primary.secondary_depth * 1e6:.0f} ppm, Gate 1={'PASS' if primary.gate1_pass else 'FAIL'})",
            fontsize=9.8,
            fontweight="bold",
        )
        ax1.set_xlabel("Orbital Phase [0.32, 0.68]")
        ax1.set_ylabel("Flux Residual (ppm)")
        ax1.grid(True)
        ax1.legend(fontsize=7.8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    else:
        ax0.text(0.5, 0.5, "No candidate", ha="center", va="center", transform=ax0.transAxes)
        ax1.text(0.5, 0.5, "No candidate", ha="center", va="center", transform=ax1.transAxes)
    saved["fig3_gate1_odd_even_and_secondary"] = _save(fig, "fig3_gate1_odd_even_and_secondary.png")

    # ------------------------------------------------------------------
    # Figure 4: Gate 2 Real-LC Injection-Recovery Closure
    # ------------------------------------------------------------------
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.24})
    g2 = verdicts.get("gate2")
    closure = (g2.metrics.get("closure") if g2 is not None else None) or {}
    trials: List[Dict[str, Any]] = list(closure.get("trials") or [])
    if trials:
        rec_p = [float(tr["injected_period_days"]) for tr in trials if bool(tr["recovered"])]
        rec_d = [float(tr["injected_depth_ppm"]) for tr in trials if bool(tr["recovered"])]
        rec_out_d = [float(tr["recovered_depth_ppm"]) for tr in trials if bool(tr["recovered"])]
        miss_p = [float(tr["injected_period_days"]) for tr in trials if not bool(tr["recovered"])]
        miss_d = [float(tr["injected_depth_ppm"]) for tr in trials if not bool(tr["recovered"])]

        if rec_p:
            ax0.scatter(rec_p, rec_d, s=110, c="#34d399", edgecolors="#f8fafc", linewidths=0.8, label=f"Recovered ({len(rec_p)}/{len(trials)})", zorder=4)
        if miss_p:
            ax0.scatter(miss_p, miss_d, s=110, marker="X", c="#f43f5e", edgecolors="#f8fafc", linewidths=0.8, label=f"Missed/Harmonic ({len(miss_p)}/{len(trials)})", zorder=5)
        for tr in trials:
            lbl = f"SNR={float(tr['recovered_snr']):.1f}"
            if tr.get("harmonic_flag"):
                lbl += f" ({tr['harmonic_flag']})"
            ax0.annotate(
                lbl,
                (float(tr["injected_period_days"]), float(tr["injected_depth_ppm"])),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=7.5,
                color="#e2e8f0",
            )
        ax0.set_title(
            f"Gate 2 Injection-Recovery Grid (Completeness = {float(closure.get('completeness', 0.0)):.0%})",
            fontsize=10.2,
            fontweight="bold",
        )
        ax0.set_xlabel("Injected Orbital Period (days)")
        ax0.set_ylabel("Injected Transit Depth (ppm)")
        ax0.grid(True)
        ax0.legend(fontsize=8, loc="lower right", facecolor="#0f172a", edgecolor="#475569")

        all_inj = [float(tr["injected_depth_ppm"]) for tr in trials]
        d_lo_line = min(all_inj) * 0.75
        d_hi_line = max(all_inj) * 1.25
        grid_x = np.linspace(d_lo_line, d_hi_line, 50)
        ax1.fill_between(grid_x, grid_x * 0.85, grid_x * 1.15, color="#34d399", alpha=0.16, label="+/- 15% Fidelity Band")
        ax1.plot(grid_x, grid_x, "--", lw=1.3, color="#94a3b8", label="1:1 Exact Depth Recovery")
        if rec_d:
            ax1.scatter(rec_d, rec_out_d, s=95, c="#38bdf8", edgecolors="#f8fafc", linewidths=0.8, label="Recovered Trials", zorder=4)
        ax1.set_title(
            f"Gate 2 Depth Fidelity (Median |Bias| = {float(closure.get('median_abs_depth_bias', 0.0)):.1%})",
            fontsize=10.2,
            fontweight="bold",
        )
        ax1.set_xlabel("Injected Transit Depth (ppm)")
        ax1.set_ylabel("Recovered Transit Depth (ppm)")
        ax1.grid(True)
        ax1.legend(fontsize=8, loc="upper left", facecolor="#0f172a", edgecolor="#475569")
    else:
        ax0.text(0.5, 0.5, "Gate 2 closure not executed", ha="center", va="center", transform=ax0.transAxes)
        ax1.text(0.5, 0.5, "Gate 2 closure not executed", ha="center", va="center", transform=ax1.transAxes)
    saved["fig4_gate2_injection_recovery_closure"] = _save(fig, "fig4_gate2_injection_recovery_closure.png")

    return saved


def _embed_png_b64(path: Union[str, Path]) -> Optional[str]:
    p = Path(path)
    if not p.is_file():
        return None
    raw = p.read_bytes()
    return base64.b64encode(raw).decode("ascii")


def _render_markdown_report(payload: Mapping[str, Any], figures: Mapping[str, str]) -> str:
    lines: List[str] = []
    title = str(payload.get("title") or f"ACDSO Astro Exoplanet Transit Vetting Report — {payload.get('target_id')}")
    repo_url = str(payload.get("repo_url") or DEFAULT_REPO_URL)
    bench_url = str(payload.get("benchmark_report_url") or DEFAULT_BENCHMARK_URL)
    lines.append(f"# {title}")
    lines.append("")
    lines.append(f"- **Repository:** [{repo_url}]({repo_url})")
    lines.append(f"- **Benchmark Report:** [{bench_url}]({bench_url})")
    lines.append(f"- **Generated (UTC):** `{payload.get('timestamp_utc')}`")
    lines.append(f"- **Target:** `{payload.get('target_id')}` ({payload.get('mission', 'TESS')})")
    lc_sum = payload.get("lightcurve_summary") or {}
    lines.append(
        f"- **Data Coverage:** `{lc_sum.get('n_cadences', 0):,}` kept cadences across "
        f"`{float(lc_sum.get('baseline_days', 0.0)):.2f} d` baseline "
        f"(sectors: `{lc_sum.get('sectors', [])}`, cadence ~ `{float(lc_sum.get('cadence_minutes', 0.0)):.2f} min`)"
    )
    det = payload.get("detrend") or {}
    lines.append(
        f"- **Detrending:** `{det.get('method')}` (window `{det.get('window_days')} d`, "
        f"segments `{det.get('segment_count')}`, MAD `{float(det.get('mad_ppm', 0.0)):.1f} ppm`, "
        f"1h CDPP ~ `{float(det.get('cdpp_ppm_approx', 0.0)):.1f} ppm`)"
    )
    promoted = bool(payload.get("promoted", False))
    lines.append(
        f"- **Fail-Closed Promotion Status:** `{'PROMOTED' if promoted else 'BLOCKED (BLINDED)'}`"
    )
    if payload.get("blocking_gates"):
        lines.append(f"- **Blocking Gate(s):** `{payload['blocking_gates']}`")
    lines.append("")

    # Gate 0-2 Table
    lines.append("## Stop/Go Vetting Gate Summary (Gates 0–2)")
    lines.append("")
    lines.append("| Gate | Status | Summary |")
    lines.append("| :--- | :---: | :--- |")
    verdicts = payload.get("verdicts") or {}
    for gname in ("gate0", "gate1", "gate2"):
        v = verdicts.get(gname)
        if v:
            st = "PASS" if v.get("passed") else "FAIL"
            lines.append(f"| `{gname.upper()}` | **{st}** | {v.get('summary', '')} |")
        else:
            lines.append(f"| `{gname.upper()}` | NOT RUN | — |")
    lines.append("")

    # Candidates Table
    cands = payload.get("candidates") or []
    lines.append("## Recovered Transit Candidates")
    lines.append("")
    if cands:
        lines.append(
            "| Rank | Period (d) | T0 | Dur (h) | Depth (ppm) | White SNR | SPN | SDE | N_tr | Odd/Even sigma | Sec SNR (phase) | Centroid sigma | Gate 1 |"
        )
        lines.append(
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
        )
        for c in cands:
            cent = f"{float(c['centroid_offset_sigma']):.2f}" if c.get("centroid_offset_sigma") is not None else "N/A"
            lines.append(
                f"| {c['rank']} | {float(c['period_days']):.5f} | {float(c['t0_btjd']):.4f} | "
                f"{float(c['duration_hours']):.2f} | {float(c['depth_ppm']):.1f} +/- {float(c['depth_err_ppm']):.1f} | "
                f"{float(c['snr']):.2f} | {float(c['spn']):.2f} | {float(c['sde']):.2f} | "
                f"{int(c['n_transits'])} | {float(c['odd_even_sigma']):.2f} | "
                f"{float(c['secondary_snr']):.2f} ({float(c['secondary_phase']):.2f}) | {cent} | "
                f"{'PASS' if c.get('gate1_pass') else 'FAIL'} |"
            )
    else:
        lines.append("No transit candidates were recovered.")
    lines.append("")

    # Gate 2 Closure Summary
    g2 = verdicts.get("gate2") or {}
    g2m = g2.get("metrics") or {}
    closure = g2m.get("closure") or {}
    if closure:
        lines.append("## Gate 2: Real-Light-Curve Injection-Recovery Closure")
        lines.append("")
        lines.append(
            f"- **Completeness:** `{int(closure.get('n_recovered', 0))}/{int(closure.get('n_trials', 0))}` "
            f"(`{float(closure.get('completeness', 0.0)):.1%}`)"
        )
        lines.append(
            f"- **Median |Depth Bias|:** `{float(closure.get('median_abs_depth_bias', 0.0)):.2%}` "
            f"(limit `<= {float(closure.get('max_median_depth_bias_allowed', 0.15)):.0%}`)"
        )
        lines.append(
            f"- **Harmonic Misidentifications:** `{int(closure.get('n_harmonic_flags', 0))}`"
        )
        lines.append("")

    bench = g2m.get("benchmark_verification")
    if bench:
        lines.append(f"### NASA Exoplanet Archive Benchmark Verification (`{bench.get('benchmark_name')}`)")
        lines.append("")
        lines.append(f"- Reference: {bench.get('reference')}")
        lines.append("| Planet | Published P (d) | Recovered P (d) | Rel. Error | Match (<1%) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for pl in bench.get("planets") or []:
            rp = f"{float(pl['recovered_period_days']):.5f}" if pl.get("recovered_period_days") is not None else "—"
            re_s = f"{float(pl['period_rel_error']) * 100.0:.3f}%" if pl.get("period_rel_error") is not None else "—"
            lines.append(
                f"| {pl['planet']} | {float(pl['published_period_days']):.4f} | {rp} | {re_s} | "
                f"{'MATCH' if pl.get('matched') else 'UNMATCHED'} |"
            )
        lines.append("")

    if figures:
        lines.append("## Diagnostic Figures")
        lines.append("")
        for key, fpath in figures.items():
            rel = f"figures/{Path(fpath).name}"
            lines.append(f"### `{key}`")
            lines.append(f"![{key}]({rel})")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def _render_html_report(payload: Mapping[str, Any], figures: Mapping[str, str]) -> str:
    esc = html_lib.escape
    title = str(payload.get("title") or f"ACDSO Astro Transit Report — {payload.get('target_id')}")
    repo_url = str(payload.get("repo_url") or DEFAULT_REPO_URL)
    bench_url = str(payload.get("benchmark_report_url") or DEFAULT_BENCHMARK_URL)
    promoted = bool(payload.get("promoted", False))
    badge_cls = "pass" if promoted else "fail"
    badge_txt = "ALL GATES PASSED — CANDIDATES PROMOTED" if promoted else "FAIL-CLOSED BLINDED — PROMOTION BLOCKED"

    verdicts = payload.get("verdicts") or {}
    gate_rows: List[str] = []
    for g in ("gate0", "gate1", "gate2"):
        v = verdicts.get(g)
        if v:
            ok = bool(v.get("passed"))
            gate_rows.append(
                f"<tr><td><code>{esc(g.upper())}</code></td>"
                f"<td><span class='pill {'pass' if ok else 'fail'}'>{'PASS' if ok else 'FAIL'}</span></td>"
                f"<td>{esc(str(v.get('summary', '')))}</td></tr>"
            )

    cand_rows: List[str] = []
    for c in payload.get("candidates") or []:
        ok = bool(c.get("gate1_pass"))
        cent = f"{float(c['centroid_offset_sigma']):.2f}" if c.get("centroid_offset_sigma") is not None else "N/A"
        cand_rows.append(
            "<tr>"
            f"<td>{int(c['rank'])}</td>"
            f"<td>{float(c['period_days']):.5f}</td>"
            f"<td>{float(c['duration_hours']):.2f}</td>"
            f"<td>{float(c['depth_ppm']):.1f} &plusmn; {float(c['depth_err_ppm']):.1f}</td>"
            f"<td>{float(c['snr']):.2f}</td>"
            f"<td>{float(c['spn']):.2f}</td>"
            f"<td>{float(c['sde']):.2f}</td>"
            f"<td>{int(c['n_transits'])}</td>"
            f"<td>{float(c['odd_even_sigma']):.2f}&sigma;</td>"
            f"<td>{float(c['secondary_snr']):.2f} (@{float(c['secondary_phase']):.2f})</td>"
            f"<td>{esc(cent)}</td>"
            f"<td><span class='pill {'pass' if ok else 'fail'}'>{'PASS' if ok else 'FAIL'}</span></td>"
            "</tr>"
        )

    fig_blocks: List[str] = []
    for key, fpath in figures.items():
        b64 = _embed_png_b64(fpath)
        if b64:
            fig_blocks.append(
                f"<div class='card'><h3>{esc(key)}</h3>"
                f"<img src='data:image/png;base64,{b64}' alt='{esc(key)}' /></div>"
            )

    lc_sum = payload.get("lightcurve_summary") or {}
    det = payload.get("detrend") or {}

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{esc(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 28px; line-height: 1.5; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; }}
  h1, h2, h3 {{ color: #f8fafc; }}
  .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: 0.85rem; margin-bottom: 16px; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-weight: 700; font-size: 0.78rem; }}
  .pass {{ background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }}
  .fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 16px 0; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .kv-label {{ font-size: 0.8rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
  .kv-val {{ font-size: 1.35rem; font-weight: 700; color: #38bdf8; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 0.9rem; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: left; }}
  th {{ color: #94a3b8; font-weight: 600; }}
  a {{ color: #38bdf8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .repo-links {{ font-size: 0.9rem; color: #cbd5e1; margin: 4px 0 14px 0; }}
  footer {{ margin-top: 28px; padding-top: 14px; border-top: 1px solid #334155; font-size: 0.85rem; color: #94a3b8; }}
  img {{ max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #334155; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{esc(title)}</h1>
  <div class="repo-links">
    <strong>Repository:</strong> <a href="{esc(repo_url)}" target="_blank" rel="noopener noreferrer">{esc(repo_url)}</a>
    &nbsp;|&nbsp;
    <strong>Benchmark Report:</strong> <a href="{esc(bench_url)}" target="_blank" rel="noopener noreferrer">{esc(bench_url)}</a>
  </div>
  <div class="badge {badge_cls}">{esc(badge_txt)}</div>
  <div class="grid">
    <div class="card"><div class="kv-label">Target / Mission</div><div class="kv-val">{esc(str(payload.get('target_id')))} ({esc(str(payload.get('mission', 'TESS')))})</div></div>
    <div class="card"><div class="kv-label">Kept Cadences</div><div class="kv-val">{int(lc_sum.get('n_cadences', 0)):,}</div></div>
    <div class="card"><div class="kv-label">Baseline</div><div class="kv-val">{float(lc_sum.get('baseline_days', 0.0)):.2f} d</div></div>
    <div class="card"><div class="kv-label">1h CDPP (approx)</div><div class="kv-val">{float(det.get('cdpp_ppm_approx', 0.0)):.0f} ppm</div></div>
  </div>
  <div class="card">
    <h2>Stop/Go Vetting Gates (Gates 0&ndash;2)</h2>
    <table><thead><tr><th>Gate</th><th>Status</th><th>Summary</th></tr></thead><tbody>{''.join(gate_rows)}</tbody></table>
  </div>
  <div class="card">
    <h2>Recovered Transit Candidates</h2>
    <table>
      <thead><tr><th>#</th><th>Period (d)</th><th>Dur (h)</th><th>Depth (ppm)</th><th>SNR</th><th>SPN</th><th>SDE</th><th>N<sub>tr</sub></th><th>Odd/Even</th><th>Secondary</th><th>Centroid</th><th>Gate 1</th></tr></thead>
      <tbody>{''.join(cand_rows) or '<tr><td colspan="12">No candidates</td></tr>'}</tbody>
    </table>
  </div>
  {''.join(fig_blocks)}
  <footer>
    Generated by <strong>ACDSO (<code>acdso.astro</code>)</strong> &mdash;
    Repository: <a href="{esc(repo_url)}" target="_blank" rel="noopener noreferrer">{esc(repo_url)}</a> |
    Live NASA TESS Benchmark Report: <a href="{esc(bench_url)}" target="_blank" rel="noopener noreferrer">{esc(bench_url)}</a>
  </footer>
</div>
</body>
</html>
"""


def generate_astro_report(
    raw_lc: LightCurveData,
    detrend_res: DetrendResult,
    periodogram: TransitPeriodogram,
    candidates: Sequence[TransitCandidate],
    runner: TransitVettingRunner,
    output_dir: Union[str, Path],
    *,
    promoted_candidates: Optional[Sequence[TransitCandidate]] = None,
    blocking_gates: Sequence[str] = (),
    generate_plots: bool = True,
    title: Optional[str] = None,
    repo_url: str = DEFAULT_REPO_URL,
    benchmark_report_url: str = DEFAULT_BENCHMARK_URL,
) -> Dict[str, Any]:
    """Emit strict RFC 8259 JSON, ``README.md``, standalone ``report.html``, and 4 figures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit_path = runner.save_audit(out / "vetting_gate_audit.json")

    figures: Dict[str, str] = {}
    if generate_plots:
        figures = generate_astro_figures(
            raw_lc,
            detrend_res,
            periodogram,
            candidates,
            runner.verdicts,
            out / "figures",
            benchmark_name=runner.benchmark_name,
        )

    promoted_list = list(promoted_candidates) if promoted_candidates is not None else []
    payload: Dict[str, Any] = {
        "title": title or f"ACDSO Exoplanet Transit Vetting — {raw_lc.target_id}",
        "repo_url": str(repo_url),
        "benchmark_report_url": str(benchmark_report_url),
        "timestamp_utc": _utc_now_iso(),
        "target_id": raw_lc.target_id,
        "mission": raw_lc.mission,
        "benchmark_name": runner.benchmark_name,
        "lightcurve_summary": raw_lc.to_summary_dict(),
        "detrend": detrend_res.to_dict(),
        "periodogram": periodogram.to_dict(),
        "candidates": [c.to_dict() for c in candidates],
        "promoted": bool(len(blocking_gates) == 0 and len(promoted_list) > 0),
        "promoted_candidates": [c.to_dict() for c in promoted_list],
        "blocking_gates": list(blocking_gates),
        "verdicts": {k: v.to_dict() for k, v in runner.verdicts.items()},
        "figures": {k: str(Path(v).name) for k, v in figures.items()},
        "audit_path": str(audit_path),
    }

    json_path = out / "astro_results.json"
    md_path = out / "README.md"
    html_path = out / "report.html"

    json_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_report(payload, figures), encoding="utf-8")
    html_path.write_text(_render_html_report(payload, figures), encoding="utf-8")

    payload["output_dir"] = str(out)
    payload["json_path"] = str(json_path)
    payload["markdown_path"] = str(md_path)
    payload["html_path"] = str(html_path)
    payload["figure_paths"] = dict(figures)
    return payload


def run_astro_cli(
    *,
    file_path: Optional[Union[str, Path]] = None,
    dataset_dir: Optional[Union[str, Path]] = None,
    target: Optional[str] = None,
    mission: str = "TESS",
    author: str = "SPOC",
    sector: Optional[Union[int, Sequence[int]]] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    flux_column: str = "PDCSAP_FLUX",
    quality_bitmask: Union[str, int] = "default",
    detrend_method: str = "savgol",
    detrend_window_days: float = 0.75,
    min_period: float = 0.5,
    max_period: float = 20.0,
    max_candidates: int = 3,
    search_backend: str = "auto",
    benchmark_name: Optional[str] = None,
    plots: bool = True,
    outdir: Optional[Union[str, Path]] = None,
    gate0_advisory: bool = False,
    run_gate2: bool = True,
    max_sectors: Optional[int] = None,
) -> Dict[str, Any]:
    """Unified ACDSO Exoplanet Transit Detection & Vetting CLI entry point."""
    total_phases = 6
    _emit_progress(1, total_phases, "Load Light Curve (FITS / MAST)", "running")

    raw_lc: LightCurveData
    stem_label: str
    if file_path is not None:
        fp = Path(file_path)
        raw_lc = load_fits_lightcurve(fp, flux_column=flux_column, quality_bitmask=quality_bitmask, normalize=True)
        stem_label = _safe_stem(fp.stem)
    elif dataset_dir is not None:
        dd = Path(dataset_dir)
        chunks = list(
            iter_fits_lightcurve_chunks(
                dd,
                max_cadences_per_chunk=50_000,
                flux_column=flux_column,
                quality_bitmask=quality_bitmask,
                normalize=True,
            )
        )
        raw_lc = stitch_lightcurves(chunks, normalize_each=False)
        stem_label = _safe_stem(dd.name)
    elif target is not None:
        raw_lc = fetch_mast_lightcurve(
            target,
            mission=mission,
            author=author,
            sector=sector,
            cache_dir=cache_dir,
            flux_column=flux_column,
            quality_bitmask=quality_bitmask,
            normalize=True,
            max_sectors=max_sectors,
        )
        stem_label = _safe_stem(target)
    else:
        raise ValueError("run_astro_cli requires one of file_path, dataset_dir, or target.")

    _emit_progress(1, total_phases, "Load Light Curve (FITS / MAST)", "done", detail=f"{raw_lc.n_cadences:,} cadences")

    _emit_progress(2, total_phases, "Transit-Safe Detrending", "running")
    det_res = detrend_lightcurve(raw_lc, method=detrend_method, window_days=detrend_window_days)
    _emit_progress(
        2,
        total_phases,
        "Transit-Safe Detrending",
        "done",
        detail=f"MAD={det_res.mad_ppm:.0f} ppm, 1h CDPP~{det_res.cdpp_ppm_approx:.0f} ppm",
    )

    _emit_progress(3, total_phases, "Periodic Transit Search (BLS/TLS)", "running")
    if str(search_backend).strip().lower() == "tls":
        candidates, periodogram = search_transits_tls(
            det_res.lightcurve.time,
            det_res.lightcurve.flux,
            det_res.lightcurve.flux_err,
            min_period=min_period,
            max_period=max_period,
            max_candidates=max_candidates,
            centroid_x=det_res.lightcurve.centroid_x,
            centroid_y=det_res.lightcurve.centroid_y,
        )
    else:
        candidates, periodogram = search_transits_bls(
            det_res.lightcurve.time,
            det_res.lightcurve.flux,
            det_res.lightcurve.flux_err,
            min_period=min_period,
            max_period=max_period,
            backend=search_backend,
            max_candidates=max_candidates,
            centroid_x=det_res.lightcurve.centroid_x,
            centroid_y=det_res.lightcurve.centroid_y,
        )
    _emit_progress(
        3,
        total_phases,
        "Periodic Transit Search (BLS/TLS)",
        "done",
        detail=f"{len(candidates)} candidate(s), best P={periodogram.best_period:.4f} d",
    )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = Path(outdir) if outdir is not None else (Path("reports") / "runs" / f"astro_{stem_label}_{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)

    runner = TransitVettingRunner(
        target_id=raw_lc.target_id,
        output_dir=run_dir,
        benchmark_name=benchmark_name,
    )

    _emit_progress(4, total_phases, "Gate 0 & Gate 1 Vetting", "running")
    g0 = runner.evaluate_gate0(raw_lc, candidates=candidates, min_period=min_period, advisory=gate0_advisory)
    g1 = runner.evaluate_gate1(candidates)
    _emit_progress(4, total_phases, "Gate 0 & Gate 1 Vetting", "done", detail=f"{g0.summary} | {g1.summary}")

    if run_gate2:
        _emit_progress(5, total_phases, "Gate 2 Real-LC Injection-Recovery Closure", "running")
        g2 = runner.evaluate_gate2(
            raw_lc,
            candidates=candidates,
            detrend_method=detrend_method,
            detrend_window_days=detrend_window_days,
            bls_backend="auto" if search_backend == "tls" else search_backend,
        )
        _emit_progress(5, total_phases, "Gate 2 Real-LC Injection-Recovery Closure", "done", detail=g2.summary)

    promoted: List[TransitCandidate] = []
    blocking_gates: Tuple[str, ...] = ()
    try:
        promoted = runner.promote_candidates(candidates)
    except VettingBlindingError as exc:
        blocking_gates = exc.blocking_gates

    _emit_progress(6, total_phases, "Generate Audit Trail, HTML Report & Figures", "running")
    report_payload = generate_astro_report(
        raw_lc,
        det_res,
        periodogram,
        candidates,
        runner,
        run_dir,
        promoted_candidates=promoted,
        blocking_gates=blocking_gates,
        generate_plots=plots,
    )
    _emit_progress(6, total_phases, "Generate Audit Trail, HTML Report & Figures", "done", detail=str(run_dir))

    print("\n" + "=" * 78)
    print(f"  ACDSO ASTRO EXOPLANET TRANSIT VETTING — {raw_lc.target_id}")
    print("=" * 78)
    for gname in ("gate0", "gate1", "gate2"):
        if gname in runner.verdicts:
            print(f"  [{gname.upper()}] {runner.verdicts[gname].summary}")
    if promoted:
        print(f"  [PROMOTED] {len(promoted)} candidate(s) cleared Gates 0-2:")
        for c in promoted:
            print(
                f"    - Rank #{c.rank}: P={c.period_days:.5f} d, depth={c.depth * 1e6:.1f} ppm, "
                f"SNR={c.snr:.2f}, SPN={c.spn:.2f}, odd/even={c.odd_even_sigma:.2f} sigma, "
                f"sec_SNR={c.secondary_snr:.2f}"
            )
    else:
        print(f"  [BLINDED] Candidate promotion blocked by gate(s): {list(blocking_gates)}")
    print(f"  Report Dir : {run_dir}")
    print(f"  HTML Report: {report_payload['html_path']}")
    print(f"  JSON Audit : {report_payload['json_path']}")
    print("=" * 78 + "\n")

    return report_payload
