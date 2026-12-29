#!/usr/bin/env python3
"""Deep-Vetting Runner & Diagnostic Report Generator for TIC 147131328 (and arbitrary TIC targets).

Executes full observatory-grade vetting across:
  1. ALL available NASA MAST TESS sectors (multi-sector stitching + per-sector persistence)
  2. STScI TIC v8.2 + ESA Gaia DR3 (R_*, M_*, Teff, RUWE, nearby stars <= 60", dilution/NEB)
  3. Target Pixel File (TPF) difference-image centroids with WCS Gaia DR3 overlay
  4. Physical trapezoid V-shape vs. U-shape morphology fit & implied companion radius
  5. Out-of-transit ellipsoidal/sinusoidal modulation & full-phase secondary eclipse scan
  6. Full Gate 2 real-light-curve injection-recovery closure
  7. Live cross-match against NASA Exoplanet Archive (TOI/Confirmed), ExoFOP-TESS (CTOI),
     Prsa et al. (2022) TESS Eclipsing Binary Catalog, AAVSO VSX, and Gaia DR3 VEB.

Emits strict RFC 8259 JSON, Markdown report, and 4 publication diagnostic PNG figures.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acdso.astro.deep_vetting import _eval_trapezoid_flux, run_deep_vetting_suite
from acdso.astro.detrend import detrend_lightcurve
from acdso.astro.io import fetch_mast_lightcurve

GITHUB_REPO_URL = "https://github.com/oyesanyf/acdso"


def _fmt(val: Any, fmt_str: str = ".4f", fallback: str = "N/A") -> str:
    if val is None:
        return fallback
    try:
        fv = float(val)
        if not math.isfinite(fv):
            return fallback
        return format(fv, fmt_str)
    except (TypeError, ValueError):
        return str(val)


def _generate_deep_vetting_figures(
    report: Dict[str, Any],
    cache_dir: Path,
    figures_dir: Path,
) -> Dict[str, str]:
    saved: Dict[str, str] = {}
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return saved

    figures_dir.mkdir(parents=True, exist_ok=True)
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

    tic_id = int(report["tic_id"])
    primary = report["primary_candidate"]
    morph = report["trapezoid_morphology"]
    gaia = report["gaia_dr3"]
    ellip = report["ellipsoidal_and_secondary"]
    tpfs = [r for r in (report.get("tpf_difference_images") or []) if r.get("valid")]
    sectors_data = [s for s in (report.get("per_sector_persistence") or []) if "snr" in s]

    # Reload stitched cached light curve for plotting
    lc_raw = fetch_mast_lightcurve(
        f"TIC {tic_id}",
        mission="TESS",
        author=str(report["lightcurve_summary"].get("author_used") or "SPOC"),
        sector=None,
        cache_dir=cache_dir,
        allow_rest_fallback=True,
        check_remote_sectors=False,
    )
    det = detrend_lightcurve(lc_raw, method="savgol", window_days=0.75)
    dlc = det.lightcurve

    p_days = float(primary["period_days"])
    t0 = float(primary["t0_btjd"])
    dur = float(primary["duration_days"])

    def _save(fig: Any, name: str) -> str:
        dst = figures_dir / name
        fig.savefig(str(dst), dpi=160, bbox_inches="tight")
        plt.close(fig)
        return str(dst)

    # Fig 1: Multi-sector detrended LC & per-sector depth/SNR persistence
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(13.2, 7.0), gridspec_kw={"hspace": 0.28})
    stride = max(1, dlc.n_cadences // 40_000)
    ax0.plot(dlc.time[::stride], (dlc.flux[::stride] - 1.0) * 1e6, ".", ms=1.6, color="#94a3b8", alpha=0.55)
    ax0.axhline(0.0, color="#64748b", ls="--", lw=0.9)
    ax0.set_title(
        f"TIC {tic_id} — Multi-Sector Detrended Light Curve ({len(lc_raw.sectors)} sector(s): {list(lc_raw.sectors)}) | Verdict: {report['disposition']}",
        fontsize=10.8,
        fontweight="bold",
    )
    ax0.set_xlabel("Time (BTJD, days)")
    ax0.set_ylabel("Detrended Flux Residual (ppm)")
    ax0.grid(True)

    if sectors_data:
        s_labels = [f"S{s.get('sector')}" for s in sectors_data]
        s_depths = [float(s["depth_ppm"]) for s in sectors_data]
        s_errs = [float(s["depth_err_ppm"]) for s in sectors_data]
        x_pos = np.arange(len(s_labels))
        ax1.errorbar(x_pos, s_depths, yerr=s_errs, fmt="o-", ms=6, lw=1.6, color="#38bdf8", capsize=4, label="Per-Sector Transit Depth")
        ax1.axhline(float(primary["depth_ppm"]), color="#34d399", ls="--", lw=1.3, label=f"Combined Depth ({primary['depth_ppm']:.0f} ppm)")
        ax1.axhline(0.0, color="#f43f5e", ls=":", lw=1.0)
        for xi, srow in zip(x_pos, sectors_data):
            ax1.annotate(f"SNR={srow['snr']:.1f}\nN={srow['n_transits']}", (xi, srow["depth_ppm"]), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(s_labels)
        ax1.set_ylabel("Transit Depth (ppm)")
        ax1.set_title("Per-Sector Ephemeris Persistence Check", fontsize=10.2, fontweight="bold")
        ax1.legend(fontsize=8.2, facecolor="#0f172a", edgecolor="#475569")
        ax1.grid(True)
    saved["fig1_multisector_lc_and_persistence"] = _save(fig, "fig1_multisector_lc_and_persistence.png")

    # Fig 2: Phase-folded trapezoid U/V morphology + Odd vs Even
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.5), gridspec_kw={"wspace": 0.24})
    rel = (dlc.time - t0) / p_days
    ep = np.floor(rel + 0.5).astype(np.int64)
    dt_d = (rel - ep) * p_days
    dt_hr = dt_d * 24.0
    hw_hr = max(3.0 * dur * 24.0, 4.0)
    win = np.abs(dt_hr) <= hw_hr

    ax0.plot(dt_hr[win], (dlc.flux[win] - 1.0) * 1e6, ".", ms=2.0, color="#64748b", alpha=0.4, label="Unbinned Cadences")
    bins = np.linspace(-hw_hr, hw_hr, 35)
    bc, bm, be = [], [], []
    for i in range(len(bins) - 1):
        m = win & (dt_hr >= bins[i]) & (dt_hr < bins[i + 1])
        if int(np.sum(m)) >= 1:
            vals = (dlc.flux[m] - 1.0) * 1e6
            bc.append(0.5 * (bins[i] + bins[i + 1]))
            bm.append(float(np.mean(vals)))
            be.append(float(np.std(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
    if bc:
        ax0.errorbar(bc, bm, yerr=be, fmt="o", ms=4.2, color="#38bdf8", capsize=2, label="Phase-Binned Mean")
    if morph.get("converged"):
        grid_d = np.linspace(-hw_hr / 24.0, hw_hr / 24.0, 400)
        trap_f = _eval_trapezoid_flux(
            grid_d,
            float(morph["dt0_days"]),
            float(morph["t14_days"]),
            float(morph["tau_frac"]),
            float(morph["fitted_depth"]),
            float(morph["baseline_flux"]),
        )
        ax0.plot(
            grid_d * 24.0,
            (trap_f - 1.0) * 1e6,
            "-",
            lw=2.2,
            color="#34d399",
            label=f"Trapezoid ({morph['morphology_class']}, T23/T14={morph['t23_over_t14']:.2f})",
        )
    rp_str = f"Rp={morph['implied_rp_rearth']:.1f} Re ({morph['implied_rp_rjup']:.2f} Rj)" if morph.get("implied_rp_rearth") else "Rp=N/A"
    ax0.set_title(f"Trapezoid U vs V Fit (P={p_days:.5f} d, {rp_str})", fontsize=10.0, fontweight="bold")
    ax0.set_xlabel("Time from Mid-Transit (hours)")
    ax0.set_ylabel("Flux Residual (ppm)")
    ax0.legend(fontsize=8.0, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax0.grid(True)

    for label, mask_oe, col, fmt_mk in (
        (f"Odd ({primary['odd_depth_ppm']:.0f} ppm)", ((ep & 1) == 1) & win, "#38bdf8", "o-"),
        (f"Even ({primary['even_depth_ppm']:.0f} ppm)", ((ep & 1) == 0) & win, "#f97316", "s--"),
    ):
        bx, by, berr = [], [], []
        ebins = np.linspace(-hw_hr, hw_hr, 25)
        for i in range(len(ebins) - 1):
            m = mask_oe & (dt_hr >= ebins[i]) & (dt_hr < ebins[i + 1])
            if int(np.sum(m)) >= 1:
                vals = (dlc.flux[m] - 1.0) * 1e6
                bx.append(0.5 * (ebins[i] + ebins[i + 1]))
                by.append(float(np.mean(vals)))
                berr.append(float(np.std(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
        if bx:
            ax1.errorbar(bx, by, yerr=berr, fmt=fmt_mk, ms=4.0, lw=1.3, color=col, capsize=2, label=label)
    ax1.set_title(f"Odd vs Even Consistency (sigma={primary['odd_even_sigma']:.2f})", fontsize=10.0, fontweight="bold")
    ax1.set_xlabel("Time from Mid-Transit (hours)")
    ax1.set_ylabel("Flux Residual (ppm)")
    ax1.legend(fontsize=8.2, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax1.grid(True)
    saved["fig2_phase_fold_trapezoid_uv_and_oddeven"] = _save(fig, "fig2_phase_fold_trapezoid_uv_and_oddeven.png")

    # Fig 3: TPF Mean OOT & Difference Image with Centroid + Gaia DR3 Neighbor Overlay
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"wspace": 0.25})
    if tpfs:
        tpf0 = tpfs[0]
        oot_img = np.asarray(tpf0["mean_oot_image"], dtype=np.float64)
        diff_img = np.asarray(tpf0["difference_image"], dtype=np.float64)
        ap_mask = np.asarray(tpf0["optimal_aperture_mask"], dtype=np.int64)
        im0 = ax0.imshow(np.log10(np.maximum(oot_img, 1.0)), origin="lower", cmap="viridis")
        fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="log10(OOT Flux e-/s)")
        im1 = ax1.imshow(diff_img, origin="lower", cmap="RdBu_r")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04, label="OOT - In-Transit Flux (e-/s)")
        for ax in (ax0, ax1):
            # Outline SPOC optimal aperture pixels
            yy_a, xx_a = np.where(ap_mask > 0)
            ax.scatter(xx_a, yy_a, marker="s", s=110, facecolors="none", edgecolors="#facc15", linewidths=1.1, label="SPOC Aperture")
            oc = tpf0["oot_centroid_pix"]
            dc = tpf0["diff_centroid_pix"]
            ax.plot(oc[0], oc[1], "o", ms=7, color="#38bdf8", mec="black", label="OOT Centroid")
            ax.plot(dc[0], dc[1], "X", ms=9, color="#f43f5e", mec="white", label="Diff-Image Centroid")
            if tpf0.get("target_wcs_pix"):
                tp = tpf0["target_wcs_pix"]
                ax.plot(tp[0], tp[1], "*", ms=10, color="#34d399", mec="black", label=f"TIC {tic_id} (WCS)")
            for idx_n, nb in enumerate((tpf0.get("projected_neighbors") or [])[:12]):
                px, py = nb["pixel_x"], nb["pixel_y"]
                if -0.5 <= px <= oot_img.shape[1] - 0.5 and -0.5 <= py <= oot_img.shape[0] - 0.5:
                    ax.plot(px, py, "^", ms=6, color="#fb923c", mec="black", label="Gaia DR3 Neighbor" if idx_n == 0 else None)
            ax.set_xlabel("TPF Column (pixels)")
            ax.set_ylabel("TPF Row (pixels)")
            ax.legend(fontsize=7.3, loc="upper right", facecolor="#0f172a", edgecolor="#475569")
        ax0.set_title(f"Sector {tpf0.get('sector')} Mean Out-of-Transit TPF", fontsize=10.2, fontweight="bold")
        ax1.set_title(
            f"Difference Image (Offset={tpf0['offset_arcsec']:.1f}\", {tpf0['offset_sigma']:.1f} sigma)",
            fontsize=10.2,
            fontweight="bold",
        )
    else:
        ax0.text(0.5, 0.5, "No SPOC TPF available for this target", ha="center", va="center", transform=ax0.transAxes)
        ax1.text(0.5, 0.5, f"Gaia DR3 RUWE = {gaia.get('ruwe')}\nNearby stars <=60\": {gaia.get('n_nearby_stars')}", ha="center", va="center", transform=ax1.transAxes)
    saved["fig3_tpf_difference_image_and_gaia_dr3"] = _save(fig, "fig3_tpf_difference_image_and_gaia_dr3.png")

    # Fig 4: Full-Phase Fold (Ellipsoidal & Secondary) + Gate 2 Injection-Recovery
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"wspace": 0.24})
    phase01 = rel - np.floor(rel)
    pb = np.linspace(0.0, 1.0, 51)
    pc, pm, pe = [], [], []
    for i in range(len(pb) - 1):
        m = (phase01 >= pb[i]) & (phase01 < pb[i + 1])
        if int(np.sum(m)) >= 1:
            vals = (dlc.flux[m] - 1.0) * 1e6
            pc.append(0.5 * (pb[i] + pb[i + 1]))
            pm.append(float(np.mean(vals)))
            pe.append(float(np.std(vals) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0)
    if pc:
        ax0.errorbar(pc, pm, yerr=pe, fmt="o", ms=3.8, color="#38bdf8", capsize=2, label="Full-Phase Binned LC")
    ax0.axvline(float(ellip["full_phase_secondary_phase"]), color="#f43f5e", ls="--", lw=1.2, label=f"Max Secondary Phase {ellip['full_phase_secondary_phase']:.2f} (SNR={ellip['full_phase_secondary_snr']:.1f})")
    ax0.axhline(0.0, color="#64748b", ls=":", lw=1.0)
    ax0.set_title(
        f"Full-Phase Secondary & Ellipsoidal Audit (Harm/Depth={ellip['max_harmonic_to_depth_ratio']:.2f})",
        fontsize=9.8,
        fontweight="bold",
    )
    ax0.set_xlabel("Orbital Phase [0, 1)")
    ax0.set_ylabel("Flux Residual (ppm)")
    ax0.legend(fontsize=8.0, loc="lower right", facecolor="#0f172a", edgecolor="#475569")
    ax0.grid(True)

    g2 = (report.get("gates") or {}).get("gate2") or {}
    closure = ((g2.get("metrics") or {}).get("closure") or {}) if isinstance(g2, dict) else {}
    trials = list(closure.get("trials") or [])
    if trials:
        inj_d = [float(tr["injected_depth_ppm"]) for tr in trials]
        rec_d = [float(tr["recovered_depth_ppm"]) for tr in trials]
        rec_ok = [bool(tr["recovered"]) for tr in trials]
        for ok_val, col, lbl in ((True, "#34d399", "Recovered"), (False, "#f43f5e", "Missed / Harmonic")):
            xs_p = [inj_d[i] for i in range(len(trials)) if rec_ok[i] == ok_val]
            ys_p = [rec_d[i] for i in range(len(trials)) if rec_ok[i] == ok_val]
            if xs_p:
                ax1.scatter(xs_p, ys_p, s=55, color=col, edgecolor="white", lw=0.6, label=lbl)
        dmax = max(max(inj_d + rec_d), 100.0) * 1.1
        ax1.plot([0.0, dmax], [0.0, dmax], "--", color="#94a3b8", lw=1.2, label="1:1 Exact Recovery")
        ax1.set_title(
            f"Gate 2 Real-LC Injection-Recovery (Comp={closure.get('completeness', 0.0):.0%}, Med Bias={closure.get('median_abs_depth_bias', 0.0):.1%})",
            fontsize=9.8,
            fontweight="bold",
        )
        ax1.set_xlabel("Injected Transit Depth (ppm)")
        ax1.set_ylabel("Recovered Transit Depth (ppm)")
        ax1.legend(fontsize=8.0, loc="upper left", facecolor="#0f172a", edgecolor="#475569")
        ax1.grid(True)
    else:
        ax1.text(0.5, 0.5, "Gate 2 Injection-Recovery not executed", ha="center", va="center", transform=ax1.transAxes)
    saved["fig4_secondary_ellipsoidal_and_gate2_closure"] = _save(fig, "fig4_secondary_ellipsoidal_and_gate2_closure.png")

    return saved


def _render_markdown_report(report: Dict[str, Any], rel_dir: str, figures: Dict[str, str]) -> str:
    tid = int(report["tic_id"])
    lc_s = report["lightcurve_summary"]
    pri = report["primary_candidate"]
    orig = report.get("original_ephemeris_check")
    gaia = report["gaia_dr3"]
    cat = report["external_catalogs"]
    morph = report["trapezoid_morphology"]
    ellip = report["ellipsoidal_and_secondary"]
    tpfs = [r for r in (report.get("tpf_difference_images") or []) if r.get("valid")]
    g0 = report["gates"]["gate0"]
    g1 = report["gates"]["gate1"]
    g2 = report["gates"].get("gate2") or {}
    g2_closure = (g2.get("metrics") or {}).get("closure") or {}

    lines: List[str] = [
        f"# Deep Vetting Report: TIC {tid}",
        "",
        f"- **Repository**: [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})",
        f"- **Report Folder**: [{GITHUB_REPO_URL}/tree/main/{rel_dir}]({GITHUB_REPO_URL}/tree/main/{rel_dir})",
        f"- **Vetted (UTC)**: `{report['vetted_at_utc']}`",
        f"- **Final Disposition**: **`{report['disposition']}`**",
        f"- **CTOI-Worthy Planet Candidate?**: **{'YES' if report['ctoi_worthy'] else 'NO'}**",
        "",
        "## 1. Executive Verdict",
        "",
    ]
    if report["false_positive_reasons"]:
        lines.append("**Blocking False-Positive / Vetting Findings:**")
        for r in report["false_positive_reasons"]:
            lines.append(f"- `{r}`")
    else:
        lines.append("- **Zero blocking false-positive flags triggered across all multi-sector, Gaia DR3, TPF centroid, morphology, catalog, and Gate 2 injection-recovery checks.**")
    if report["warnings"]:
        lines.append("")
        lines.append("**Advisory Follow-Up Warnings:**")
        for w in report["warnings"]:
            lines.append(f"- `{w}`")

    lines.extend(
        [
            "",
            "## 2. Multi-Sector TESS Light Curve & Ephemeris Persistence",
            "",
            f"- **Author / Product**: `{lc_s.get('author_used')}` ({lc_s.get('n_sectors')} sector(s): `{lc_s.get('sectors')}`)",
            f"- **Total Kept Cadences / Baseline**: `{lc_s.get('n_cadences'):,}` cadences over `{_fmt(lc_s.get('baseline_days'), '.2f')} d`",
            f"- **Detrended Photometric Precision**: MAD = `{_fmt(lc_s.get('detrend_mad_ppm'), '.1f')} ppm`, 1h CDPP ~ `{_fmt(lc_s.get('detrend_cdpp_ppm'), '.1f')} ppm`",
            f"- **Multi-Sector Primary BLS Signal**: `P = {_fmt(pri.get('period_days'), '.6f')} d`, `T0 = {_fmt(pri.get('t0_btjd'), '.5f')} BTJD`, `Duration = {_fmt(pri.get('duration_hours'), '.2f')} h`, `Depth = {_fmt(pri.get('depth_ppm'), '.1f')} +/- {_fmt(pri.get('depth_err_ppm'), '.1f')} ppm`, `SNR = {_fmt(pri.get('snr'), '.2f')}`, `SPN = {_fmt(pri.get('spn'), '.2f')}`, `SDE = {_fmt(pri.get('sde'), '.2f')}`, `N_transits = {pri.get('n_transits')}`",
        ]
    )
    if orig:
        lines.append(
            f"- **Original Single-Sector Ephemeris (`P = {_fmt(orig.get('period_days'), '.6f')} d`) on Full Multi-Sector Data**: `Depth = {_fmt(orig.get('depth_ppm'), '.1f')} +/- {_fmt(orig.get('depth_err_ppm'), '.1f')} ppm`, `SNR = {_fmt(orig.get('snr'), '.2f')}`, `SPN = {_fmt(orig.get('spn'), '.2f')}`, `Odd/Even = {_fmt(orig.get('odd_even_sigma'), '.2f')} sigma`"
        )

    lines.extend(["", "### Per-Sector Persistence Table", "", "| Sector | Author | Cadences | Baseline (d) | Transits | Depth (ppm) | Err (ppm) | White SNR | Pink SPN | Odd/Even (sigma) |", "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for srow in report.get("per_sector_persistence") or []:
        if "snr" in srow:
            lines.append(
                f"| {srow.get('sector')} | `{srow.get('author', 'SPOC')}` | {srow.get('n_cadences')} | {_fmt(srow.get('baseline_days'), '.2f')} | {srow.get('n_transits')} | {_fmt(srow.get('depth_ppm'), '.1f')} | {_fmt(srow.get('depth_err_ppm'), '.1f')} | {_fmt(srow.get('snr'), '.2f')} | {_fmt(srow.get('spn'), '.2f')} | {_fmt(srow.get('odd_even_sigma'), '.2f')} |"
            )

    lines.extend(
        [
            "",
            "## 3. TIC v8.2 & Gaia DR3 Stellar Parameters, RUWE & Crowding",
            "",
            "| Parameter | Value |",
            "|---|---|",
            f"| Catalog Sources | `{gaia.get('source_used')}` |",
            f"| ICRS Coordinates (RA, Dec) | `{_fmt(gaia.get('ra_deg'), '.6f')} deg, {_fmt(gaia.get('dec_deg'), '.6f')} deg` |",
            f"| Gaia DR3 Source ID | `{gaia.get('gaia_dr3_source_id')}` |",
            f"| TESS `Tmag` / Gaia `Gmag` (`BP-RP`) | `{_fmt(gaia.get('tmag'), '.3f')}` / `{_fmt(gaia.get('gaia_gmag'), '.3f')}` (`{_fmt(gaia.get('gaia_bp_rp'), '.3f')}`) |",
            f"| Stellar Radius `R_*` / Mass `M_*` | `{_fmt(gaia.get('stellar_radius_rsun'), '.3f')} R_sun` / `{_fmt(gaia.get('stellar_mass_msun'), '.3f')} M_sun` |",
            f"| `T_eff` / `log g` / Distance | `{_fmt(gaia.get('teff_k'), '.0f')} K` / `{_fmt(gaia.get('logg'), '.2f')}` / `{_fmt(gaia.get('distance_pc'), '.1f')} pc` |",
            f"| **Gaia DR3 `RUWE`** (binary flag > 1.4) | **`{_fmt(gaia.get('ruwe'), '.3f')}`** (`ruwe_binary_flag={gaia.get('ruwe_binary_flag')}`) |",
            f"| `ipd_frac_multi_peak` / `non_single_star` / `phot_variable_flag` | `{gaia.get('ipd_frac_multi_peak')}` / `{gaia.get('non_single_star')}` / `{gaia.get('phot_variable_flag')}` |",
            f"| TIC Contamination Ratio / Dilution Factor `(1 + C)` | `{_fmt(gaia.get('tic_contratio'), '.4f')}` / `{_fmt(gaia.get('dilution_factor'), '.4f')}` |",
            f"| Nearby Gaia DR3 Stars (`<= 60\"`) / Bright NEB-Capable | `{gaia.get('n_nearby_stars')}` / `{gaia.get('n_bright_neb_contaminants')}` |",
            "",
        ]
    )
    if gaia.get("bright_neb_contaminants"):
        lines.extend(["### Closest / Brightest Gaia DR3 Neighbors Capable of Diluted Blending", "", "| Gaia DR3 Source ID | Sep (\") | Gmag | Delta G | Flux Ratio | Max 100% EB Depth (ppm) | Can Explain Depth? |", "|---|---:|---:|---:|---:|---:|---|"])
        for nb in (gaia.get("bright_neb_contaminants") or [])[:10]:
            md_ppm = (float(nb["max_induced_depth_100pct_eb"]) * 1e6) if nb.get("max_induced_depth_100pct_eb") is not None else None
            lines.append(
                f"| `{nb.get('source_id')}` | {_fmt(nb.get('sep_arcsec'), '.2f')} | {_fmt(nb.get('gmag'), '.2f')} | {_fmt(nb.get('delta_gmag'), '+.2f')} | {_fmt(nb.get('flux_ratio_to_target'), '.4f')} | {_fmt(md_ppm, '.0f')} | `{nb.get('can_explain_observed_depth')}` |"
            )

    lines.extend(
        [
            "",
            "## 4. Trapezoid V-Shape vs. U-Shape Fit, Companion Radius & Ellipsoidal / Secondary Scan",
            "",
            f"- **Morphology Class**: `{morph.get('morphology_class')}` (`T23 / T14 = {_fmt(morph.get('t23_over_t14'), '.3f')}`, V-shape metric `1 - T23/T14 = {_fmt(morph.get('v_shape_metric'), '.3f')}`, `Delta chi2 (U - V) = {_fmt(morph.get('delta_chi2_u_minus_v'), '.2f')}`)",
            f"- **Transit Duration vs. Circular Physical Limit**: fitted `T14 = {_fmt(morph.get('t14_hours'), '.2f')} h` vs. max circular equatorial duration `T14_max = {_fmt(morph.get('max_circular_t14_hours'), '.2f')} h` (ratio = `{_fmt(morph.get('duration_ratio_to_circular_max'), '.2f')}x`, `unphysical_duration_flag={morph.get('unphysical_duration_flag')}`)",
            f"- **Dilution-Corrected Companion Radius**: `R_p / R_* = {_fmt(morph.get('rp_over_rstar'), '.4f')}` -> **`R_p = {_fmt(morph.get('implied_rp_rearth'), '.2f')} R_Earth` (`{_fmt(morph.get('implied_rp_rjup'), '.2f')} R_Jup`)** (`giant_companion_eb_flag={morph.get('giant_companion_eb_flag')}`, `grazing_v_shape_flag={morph.get('grazing_v_shape_flag')}`)",
            f"- **Out-of-Transit Harmonics**: `A(P) = {_fmt(ellip.get('harmonic_amp_P_ppm'), '.1f')} ppm`, `A(P/2) = {_fmt(ellip.get('harmonic_amp_halfP_ppm'), '.1f')} ppm`, `Max Harmonic / Depth = {_fmt(ellip.get('max_harmonic_to_depth_ratio'), '.3f')}` (`sinusoidal_ellipsoidal_flag={ellip.get('sinusoidal_ellipsoidal_flag')}`)",
            f"- **Full-Phase `[0.10, 0.90]` Secondary Eclipse Scan**: max at phase `{_fmt(ellip.get('full_phase_secondary_phase'), '.3f')}` (`depth = {_fmt(ellip.get('full_phase_secondary_depth_ppm'), '.1f')} ppm`, `SNR = {_fmt(ellip.get('full_phase_secondary_snr'), '.2f')}`, `depth_ratio = {_fmt(ellip.get('full_phase_secondary_depth_ratio'), '.3f')}`, `eccentric_secondary_flag={ellip.get('eccentric_secondary_flag')}`)",
            "",
            "## 5. Target Pixel File (TPF) Difference-Image Centroids",
            "",
        ]
    )
    if tpfs:
        lines.extend(["| Sector | Frames (In / OOT) | Transits | OOT Centroid (x, y) | Diff Centroid (x, y) | Offset (pix) | Offset (arcsec) | Significance (sigma) | Off-Target Flag | Closest NEB Match |", "|---:|---|---:|---|---|---:|---:|---:|---|---|"])
        for tpf in tpfs:
            oc = tpf["oot_centroid_pix"]
            dc = tpf["diff_centroid_pix"]
            neb = tpf.get("closest_neb_match")
            neb_str = f"`{neb['source_id']}` ({neb['sep_arcsec']}\")" if neb else "None"
            lines.append(
                f"| {tpf.get('sector')} | {tpf.get('n_in_transit_frames')} / {tpf.get('n_oot_frames')} | {tpf.get('n_transits_measured')} | ({oc[0]:.2f}, {oc[1]:.2f}) | ({dc[0]:.2f}, {dc[1]:.2f}) | {_fmt(tpf.get('offset_pix'), '.3f')} | {_fmt(tpf.get('offset_arcsec'), '.2f')}\" | {_fmt(tpf.get('offset_sigma'), '.2f')} | `{tpf.get('off_target_centroid_flag')}` | {neb_str} |"
            )
    else:
        lines.append("- No SPOC Target Pixel File (`_tp.fits`) was returned by MAST for this target.")

    lines.extend(
        [
            "",
            "## 6. External Catalog Cross-Match (ExoFOP / CTOI / NASA TAP / TESS-EB / VSX / Gaia VEB)",
            "",
            f"- **Catalog Status**: `{cat.get('catalog_status')}` | Flags: `{cat.get('catalog_flags')}`",
            f"- **NASA Confirmed / NASA TOI**: `{len(cat.get('nasa_confirmed') or [])}` / `{len(cat.get('nasa_toi') or [])}`",
            f"- **ExoFOP TOIs / CTOIs**: `{len(cat.get('exofop_tois') or [])}` / `{len(cat.get('exofop_ctois') or [])}`",
            f"- **Prsa et al. (2022) TESS EB Catalog Matches**: `{len(cat.get('tess_eb_catalog') or [])}`",
            f"- **AAVSO VSX Matches (`<= 60\"`)**: `{len(cat.get('vsx_matches') or [])}`",
            f"- **Gaia DR3 VEB Matches (`<= 60\"`)**: `{len(cat.get('gaia_dr3_veb_matches') or [])}`",
            "",
            "## 7. Fail-Closed Gates 0, 1, and 2 (Real-LC Injection-Recovery Closure)",
            "",
            f"- **Gate 0**: `{'PASS' if g0.get('passed') else 'FAIL'}` — {g0.get('summary')}",
            f"- **Gate 1**: `{'PASS' if g1.get('passed') else 'FAIL'}` — {g1.get('summary')}",
            f"- **Gate 2**: `{'PASS' if g2.get('passed') else 'FAIL'}` — {g2.get('summary', 'Not run')} (Completeness=`{_fmt(g2_closure.get('completeness'), '.1%')}`, Median Depth Bias=`{_fmt(g2_closure.get('median_abs_depth_bias'), '.1%')}`, Trials=`{g2_closure.get('n_recovered')}/{g2_closure.get('n_trials')}`)",
            "",
            "## 8. Diagnostic Figures",
            "",
        ]
    )
    for fk, fpath in figures.items():
        fname = Path(fpath).name
        lines.append(f"### `{fk}`")
        lines.append(f"![{fk}](figures/{fname})")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Deep-vet a TESS planet candidate across all sectors, Gaia DR3, TPF, and catalogs.")
    parser.add_argument("--tic", type=int, default=147131328, help="TESS Input Catalog ID (default: 147131328)")
    parser.add_argument("--known-period", type=float, default=4.191103458159684, help="Original candidate period in days")
    parser.add_argument("--cache-dir", type=str, default=r"C:\dataset\acdso_24x7\deep_vet_cache", help="FITS/TPF local cache dir")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "docs" / "astro_vetting" / "tic_147131328"), help="Output report directory")
    parser.add_argument("--max-tpf-sectors", type=int, default=3, help="Max TPF sectors to download")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ACDSO Deep Vetting] Starting full observatory deep-vet for TIC {args.tic}...", flush=True)
    report = run_deep_vetting_suite(
        args.tic,
        cache_dir=cache_dir,
        known_period_days=args.known_period,
        max_sectors=None,
        max_tpf_sectors=int(args.max_tpf_sectors),
        run_tpf=True,
        run_gate2_injection=True,
    )

    figures = _generate_deep_vetting_figures(report, cache_dir, out_dir / "figures")
    # Strip raw 2D TPF arrays from compact summary JSON while keeping full pixel stats
    json_report = dict(report)
    compact_tpfs: List[Dict[str, Any]] = []
    for tpf in report.get("tpf_difference_images") or []:
        if isinstance(tpf, dict):
            compact_tpfs.append({k: v for k, v in tpf.items() if k not in ("mean_oot_image", "difference_image", "optimal_aperture_mask")})
    json_report["tpf_difference_images"] = compact_tpfs
    json_report["figures"] = {k: Path(v).name for k, v in figures.items()}

    json_path = out_dir / f"tic_{args.tic}_deep_vetting.json"
    json_path.write_text(json.dumps(json_report, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    try:
        rel_dir = out_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        rel_dir = out_dir.name
    md_text = _render_markdown_report(report, rel_dir, figures)
    md_path = out_dir / "README.md"
    md_path.write_text(md_text, encoding="utf-8")

    print(f"[ACDSO Deep Vetting] COMPLETE for TIC {args.tic}:", flush=True)
    print(f"  Disposition : {report['disposition']}", flush=True)
    print(f"  CTOI-Worthy : {report['ctoi_worthy']}", flush=True)
    print(f"  Sectors     : {report['lightcurve_summary']['sectors']}", flush=True)
    print(f"  FP Reasons  : {report['false_positive_reasons']}", flush=True)
    print(f"  Warnings    : {report['warnings']}", flush=True)
    print(f"  Report      : {md_path}", flush=True)
    print(f"  JSON        : {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
