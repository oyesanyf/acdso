"""Live NASA TESS MAST Exoplanet Transit Benchmark (Pi Mensae c & TOI-700).

Downloads real NASA TESS SPOC 2-minute light-curve FITS files from MAST into an
external cache directory (default ``C:\\dataset\\astro`` — never committed to git),
executes the full ACDSO ``acdso.astro`` pipeline (transit-safe detrending, BLS
multi-planet search, fail-closed Gate 0-2 false-positive vetting, real-LC
injection-recovery closure, and NASA Exoplanet Archive benchmark verification),
and writes self-contained reports, strict RFC 8259 JSON, standalone HTML, and
publication figures to ``docs/astro_benchmark/`` and ``reports/runs/``.
"""

from __future__ import annotations

import argparse
import base64
import html as html_lib
import json
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

# Ensure local checkout src/ is importable when executed directly
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acdso.astro import (  # noqa: E402
    KNOWN_TRANSIT_BENCHMARKS,
    TransitCandidate,
    TransitVettingRunner,
    VettingBlindingError,
    detrend_lightcurve,
    fetch_mast_lightcurve,
    generate_astro_report,
    search_transits_bls,
)
from acdso.astro.report import (  # noqa: E402
    DEFAULT_BENCHMARK_URL,
    DEFAULT_REPO_URL,
    _render_html_report,
    _render_markdown_report,
)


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


TARGET_CONFIGS: Dict[str, Dict[str, Any]] = {
    "Pi Mensae": {
        "slug": "pi_mensae_c",
        "query": "TIC 261136679",
        "benchmark_name": "Pi Mensae c",
        "sectors": [11, 12, 13],
        "exptime": 120,
        "min_period": 2.0,
        "max_period": 15.0,
        "duration_grid": [0.06, 0.085, 0.115, 0.145, 0.18, 0.23],
        "max_candidates": 2,
        "detrend_method": "savgol",
        "detrend_window_days": 0.75,
        "max_grid_periods": 120_000,
        "frequency_factor": 0.75,
        "gate2_trial_periods": [3.3, 5.1, 8.7],
        "gate2_trial_depths": [500e-6, 1000e-6],
        "gate2_duration_days": 0.123,
    },
    "TOI-700": {
        "slug": "toi_700",
        "query": "TIC 150428135",
        "benchmark_name": "TOI-700",
        "sectors": [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13],
        "exptime": 120,
        "min_period": 5.0,
        "max_period": 45.0,
        "duration_grid": [0.055, 0.075, 0.10, 0.13, 0.165, 0.21],
        "max_candidates": 4,
        "detrend_method": "savgol",
        "detrend_window_days": 1.5,
        "max_grid_periods": 450_000,
        "frequency_factor": 0.85,
        "gate2_trial_periods": [7.3, 12.6, 22.4],
        "gate2_trial_depths": [1400e-6, 2600e-6],
        "gate2_duration_days": 0.12,
    },
}


def run_single_benchmark_target(
    target_key: str,
    *,
    cache_dir: Path,
    outdir: Path,
    backend: str = "auto",
) -> Dict[str, Any]:
    """Download real NASA TESS SPOC FITS for one benchmark target and run Gates 0-2."""
    cfg = TARGET_CONFIGS[target_key]
    slug = str(cfg["slug"])
    target_outdir = outdir / slug
    target_outdir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 78}", flush=True)
    print(f"  NASA TESS MAST LIVE BENCHMARK: {target_key} ({cfg['query']})", flush=True)
    print(f"{'=' * 78}", flush=True)
    print(f"  Cache dir: {cache_dir}", flush=True)
    print(f"  Requested SPOC sectors: {cfg['sectors']}", flush=True)
    t_t0 = time.perf_counter()

    raw_lc = fetch_mast_lightcurve(
        str(cfg["query"]),
        mission="TESS",
        author="SPOC",
        sector=list(cfg["sectors"]),
        exptime=int(cfg["exptime"]),
        cache_dir=cache_dir,
        flux_column="PDCSAP_FLUX",
        quality_bitmask="default",
        normalize=True,
    )
    print(
        f"  [LOAD {time.perf_counter() - t_t0:.1f}s] {raw_lc.n_cadences:,} kept cadences across {raw_lc.baseline_days:.2f} d "
        f"(sectors={list(raw_lc.sectors)}, cadence={raw_lc.cadence_days * 1440.0:.2f} min, "
        f"momentum_dumps={raw_lc.momentum_dump_times.size}, transport={raw_lc.metadata.get('mast_transport', 'cache/lk')})",
        flush=True,
    )

    det_res = detrend_lightcurve(
        raw_lc,
        method=str(cfg["detrend_method"]),
        window_days=float(cfg["detrend_window_days"]),
        polyorder=3,
        sigma_lower=2.5,
        sigma_upper=3.5,
        n_iter=3,
    )
    print(
        f"  [DETREND {time.perf_counter() - t_t0:.1f}s] method={det_res.method}, segments={det_res.segment_count}, "
        f"raw_MAD={det_res.raw_mad_ppm:.1f} ppm -> det_MAD={det_res.mad_ppm:.1f} ppm, "
        f"1h_CDPP~{det_res.cdpp_ppm_approx:.1f} ppm",
        flush=True,
    )

    candidates, periodogram = search_transits_bls(
        det_res.lightcurve.time,
        det_res.lightcurve.flux,
        det_res.lightcurve.flux_err,
        min_period=float(cfg["min_period"]),
        max_period=float(cfg["max_period"]),
        duration_grid=list(cfg["duration_grid"]),
        backend=backend,
        max_candidates=int(cfg["max_candidates"]),
        frequency_factor=float(cfg["frequency_factor"]),
        max_grid_periods=int(cfg["max_grid_periods"]),
        centroid_x=det_res.lightcurve.centroid_x,
        centroid_y=det_res.lightcurve.centroid_y,
    )
    for c in candidates:
        print(
            f"  [BLS #{c.rank} {time.perf_counter() - t_t0:.1f}s] P={c.period_days:.5f} d, T0={c.t0_btjd:.4f}, dur={c.duration_days * 24.0:.2f} h, "
            f"depth={c.depth * 1e6:.1f}+/-{c.depth_err * 1e6:.1f} ppm, SNR={c.snr:.2f}, SPN={c.spn:.2f}, "
            f"SDE={c.sde:.2f}, N_tr={c.n_transits}, odd/even={c.odd_even_sigma:.2f}s, "
            f"sec_SNR={c.secondary_snr:.2f} (@{c.secondary_phase:.2f}), cent={c.centroid_offset_sigma}",
            flush=True,
        )

    runner = TransitVettingRunner(
        target_id=raw_lc.target_id,
        output_dir=target_outdir,
        benchmark_name=str(cfg["benchmark_name"]),
    )
    g0 = runner.evaluate_gate0(raw_lc, candidates=candidates, min_period=float(cfg["min_period"]))
    g1 = runner.evaluate_gate1(candidates)
    print(f"  [GATE 0] {g0.summary}", flush=True)
    print(f"  [GATE 1] {g1.summary}", flush=True)
    g2 = runner.evaluate_gate2(
        raw_lc,
        candidates=candidates,
        trial_periods=list(cfg["gate2_trial_periods"]),
        trial_depths=list(cfg["gate2_trial_depths"]),
        duration_days=float(cfg["gate2_duration_days"]),
        detrend_method=str(cfg["detrend_method"]),
        detrend_window_days=float(cfg["detrend_window_days"]),
        bls_backend=backend,
        seed=42,
    )
    print(f"  [GATE 2 {time.perf_counter() - t_t0:.1f}s] {g2.summary}", flush=True)

    promoted: List[TransitCandidate] = []
    blocking_gates: List[str] = []
    try:
        promoted = runner.promote_candidates(candidates)
        print(f"  [PROMOTE] PASSED -> {len(promoted)} candidate(s) promoted.", flush=True)
    except VettingBlindingError as exc:
        blocking_gates = list(exc.blocking_gates)
        print(f"  [PROMOTE] BLOCKED -> blocking gates: {blocking_gates}", flush=True)

    report = generate_astro_report(
        raw_lc,
        det_res,
        periodogram,
        candidates,
        runner,
        target_outdir,
        promoted_candidates=promoted,
        blocking_gates=blocking_gates,
        generate_plots=True,
        title=f"NASA TESS Live Benchmark — {cfg['benchmark_name']} ({raw_lc.target_id})",
    )
    return {
        "target_key": target_key,
        "slug": slug,
        "benchmark_name": cfg["benchmark_name"],
        "report": report,
    }


def _build_combined_markdown(
    results: Sequence[Mapping[str, Any]],
    timestamp_utc: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    benchmark_report_url: str = DEFAULT_BENCHMARK_URL,
) -> str:
    lines: List[str] = [
        "# ACDSO `acdso.astro` Live NASA TESS MAST Exoplanet Benchmark",
        "",
        f"- **Repository:** [{repo_url}]({repo_url})",
        f"- **Benchmark Report:** [{benchmark_report_url}]({benchmark_report_url})",
        f"- **Generated (UTC):** `{timestamp_utc}`",
        "- **Data Source:** Live NASA TESS SPOC 2-minute FITS light curves retrieved from MAST (cached outside git in `C:\\dataset\\astro\\`).",
        "- **Vetting Protocol:** Fail-closed Gates 0–2 (`TransitVettingRunner`), exact white SNR (`depth / depth_err`), correlated Signal-to-Pink-Noise (SPN), odd/even consistency, phase `[0.35, 0.65]` secondary eclipse scan, centroid offset, and real-light-curve trapezoid injection-recovery closure.",
        "",
        "## Cross-Target Summary",
        "",
        "| Target | TIC ID | Sectors | Cadences | Baseline (d) | Gate 0 | Gate 1 | Gate 2 | Promoted |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in results:
        rep = item["report"]
        lcs = rep["lightcurve_summary"]
        vd = rep["verdicts"]
        g0s = "PASS" if vd.get("gate0", {}).get("passed") else "FAIL"
        g1s = "PASS" if vd.get("gate1", {}).get("passed") else "FAIL"
        g2s = "PASS" if vd.get("gate2", {}).get("passed") else "FAIL"
        prom = f"YES ({len(rep.get('promoted_candidates') or [])})" if rep.get("promoted") else "BLOCKED"
        lines.append(
            f"| **{item['benchmark_name']}** | `{rep['target_id']}` | `{lcs.get('sectors', [])}` | "
            f"{int(lcs.get('n_cadences', 0)):,} | {float(lcs.get('baseline_days', 0.0)):.2f} | "
            f"**{g0s}** | **{g1s}** | **{g2s}** | {prom} |"
        )
    lines.append("")

    for item in results:
        rep = item["report"]
        slug = str(item["slug"])
        bname = str(item["benchmark_name"])
        lines.append(f"## {bname} (`{rep['target_id']}`)")
        lines.append("")
        det = rep["detrend"]
        lines.append(
            f"- **Detrending:** `{det['method']}` (`window={det['window_days']} d`, `segments={det['segment_count']}`, "
            f"`raw_MAD={float(det['raw_mad_ppm']):.1f} ppm -> det_MAD={float(det['mad_ppm']):.1f} ppm`, "
            f"`1h CDPP~{float(det['cdpp_ppm_approx']):.1f} ppm`)"
        )
        g2_m = rep["verdicts"].get("gate2", {}).get("metrics", {})
        closure = g2_m.get("closure", {})
        if closure:
            lines.append(
                f"- **Gate 2 Real-LC Injection-Recovery:** `{closure.get('n_recovered')}/{closure.get('n_trials')}` "
                f"(`{float(closure.get('completeness', 0.0)):.1%}`), median `|depth bias| = {float(closure.get('median_abs_depth_bias', 0.0)):.2%}`, "
                f"harmonics = `{closure.get('n_harmonic_flags', 0)}`"
            )
        lines.append("")
        lines.append("### Recovered Candidates")
        lines.append("")
        lines.append(
            "| Rank | Period (d) | Dur (h) | Depth (ppm) | White SNR | SPN | SDE | N_tr | Odd/Even sigma | Sec SNR (phase) | Centroid sigma | Gate 1 |"
        )
        lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for c in rep.get("candidates") or []:
            cent = f"{float(c['centroid_offset_sigma']):.2f}" if c.get("centroid_offset_sigma") is not None else "N/A"
            lines.append(
                f"| {c['rank']} | {float(c['period_days']):.5f} | {float(c['duration_hours']):.2f} | "
                f"{float(c['depth_ppm']):.1f} +/- {float(c['depth_err_ppm']):.1f} | {float(c['snr']):.2f} | "
                f"{float(c['spn']):.2f} | {float(c['sde']):.2f} | {int(c['n_transits'])} | "
                f"{float(c['odd_even_sigma']):.2f} | {float(c['secondary_snr']):.2f} ({float(c['secondary_phase']):.2f}) | "
                f"{cent} | {'PASS' if c.get('gate1_pass') else 'FAIL'} |"
            )
        lines.append("")
        bver = g2_m.get("benchmark_verification")
        if bver:
            lines.append("### NASA Exoplanet Archive Comparison")
            lines.append("")
            lines.append(f"- Reference: {bver.get('reference')}")
            lines.append("| Planet | Published P (d) | Recovered P (d) | Rel. Error | Match (<1%) |")
            lines.append("| :--- | :---: | :---: | :---: | :---: |")
            for pl in bver.get("planets") or []:
                rp = f"{float(pl['recovered_period_days']):.5f}" if pl.get("recovered_period_days") is not None else "—"
                re_s = f"{float(pl['period_rel_error']) * 100.0:.3f}%" if pl.get("period_rel_error") is not None else "—"
                lines.append(
                    f"| {pl['planet']} | {float(pl['published_period_days']):.4f} | {rp} | {re_s} | "
                    f"{'MATCH' if pl.get('matched') else 'UNMATCHED'} |"
                )
            lines.append("")
        lines.append("### Figures")
        lines.append("")
        for fig_key, fig_fname in (rep.get("figures") or {}).items():
            lines.append(f"![{bname} — {fig_key}]({slug}/figures/{fig_fname})")
        lines.append("")
        lines.append(f"- Full target report: [`{slug}/README.md`]({slug}/README.md) | [`{slug}/report.html`]({slug}/report.html) | [`{slug}/astro_results.json`]({slug}/astro_results.json)")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def _build_combined_html(
    results: Sequence[Mapping[str, Any]],
    timestamp_utc: str,
    *,
    repo_url: str = DEFAULT_REPO_URL,
    benchmark_report_url: str = DEFAULT_BENCHMARK_URL,
) -> str:
    esc = html_lib.escape
    sections: List[str] = []
    for item in results:
        rep = item["report"]
        bname = str(item["benchmark_name"])
        vd = rep["verdicts"]
        lcs = rep["lightcurve_summary"]
        cand_rows = []
        for c in rep.get("candidates") or []:
            ok = bool(c.get("gate1_pass"))
            cent = f"{float(c['centroid_offset_sigma']):.2f}" if c.get("centroid_offset_sigma") is not None else "N/A"
            cand_rows.append(
                "<tr>"
                f"<td>{int(c['rank'])}</td><td>{float(c['period_days']):.5f}</td><td>{float(c['duration_hours']):.2f}</td>"
                f"<td>{float(c['depth_ppm']):.1f} &plusmn; {float(c['depth_err_ppm']):.1f}</td>"
                f"<td>{float(c['snr']):.2f}</td><td>{float(c['spn']):.2f}</td><td>{float(c['sde']):.2f}</td>"
                f"<td>{int(c['n_transits'])}</td><td>{float(c['odd_even_sigma']):.2f}&sigma;</td>"
                f"<td>{float(c['secondary_snr']):.2f} (@{float(c['secondary_phase']):.2f})</td>"
                f"<td>{esc(cent)}</td><td><span class='pill {'pass' if ok else 'fail'}'>{'PASS' if ok else 'FAIL'}</span></td>"
                "</tr>"
            )
        fig_html = []
        for fig_key, fig_path_str in (rep.get("figure_paths") or {}).items():
            fp = Path(fig_path_str)
            if fp.is_file():
                b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                fig_html.append(
                    f"<div class='fig'><h4>{esc(fig_key)}</h4><img src='data:image/png;base64,{b64}' alt='{esc(fig_key)}' /></div>"
                )
        g_pills = " ".join(
            f"<span class='pill {'pass' if vd.get(g, {}).get('passed') else 'fail'}'>{g.upper()}: {'PASS' if vd.get(g, {}).get('passed') else 'FAIL'}</span>"
            for g in ("gate0", "gate1", "gate2")
        )
        sections.append(
            f"<div class='card'><h2>{esc(bname)} ({esc(str(rep['target_id']))})</h2>"
            f"<p>{g_pills} &nbsp; Sectors: <code>{esc(str(lcs.get('sectors', [])))}</code> | "
            f"Cadences: <strong>{int(lcs.get('n_cadences', 0)):,}</strong> | "
            f"Baseline: <strong>{float(lcs.get('baseline_days', 0.0)):.2f} d</strong></p>"
            "<table><thead><tr><th>#</th><th>P (d)</th><th>Dur (h)</th><th>Depth (ppm)</th><th>SNR</th><th>SPN</th><th>SDE</th><th>N<sub>tr</sub></th><th>Odd/Even</th><th>Secondary</th><th>Centroid</th><th>Gate 1</th></tr></thead>"
            f"<tbody>{''.join(cand_rows)}</tbody></table>"
            f"<div class='fig-grid'>{''.join(fig_html)}</div></div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>ACDSO Astro — Live NASA TESS MAST Exoplanet Benchmark</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0b1120; color: #e2e8f0; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1280px; margin: 0 auto; }}
  h1, h2, h4 {{ color: #f8fafc; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 22px; }}
  .pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem; margin-right: 4px; }}
  .pass {{ background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }}
  .fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 0.88rem; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid #334155; text-align: left; }}
  th {{ color: #94a3b8; }}
  a {{ color: #38bdf8; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .repo-links {{ font-size: 0.92rem; color: #cbd5e1; margin: 6px 0 18px 0; }}
  footer {{ margin-top: 28px; padding-top: 14px; border-top: 1px solid #334155; font-size: 0.85rem; color: #94a3b8; }}
  .fig-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 16px; margin-top: 14px; }}
  img {{ max-width: 100%; height: auto; border-radius: 6px; border: 1px solid #334155; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>ACDSO <code>acdso.astro</code> — Live NASA TESS MAST Benchmark</h1>
  <div class="repo-links">
    <strong>Repository:</strong> <a href="{esc(repo_url)}" target="_blank" rel="noopener noreferrer">{esc(repo_url)}</a>
    &nbsp;|&nbsp;
    <strong>Benchmark Report:</strong> <a href="{esc(benchmark_report_url)}" target="_blank" rel="noopener noreferrer">{esc(benchmark_report_url)}</a>
  </div>
  <p>Generated UTC: <code>{esc(timestamp_utc)}</code> | Confirmed Benchmarks: Pi Mensae c (TIC 261136679) &amp; TOI-700 (TIC 150428135)</p>
  {''.join(sections)}
  <footer>
    Generated by <strong>ACDSO (<code>acdso.astro</code>)</strong> &mdash;
    Repository: <a href="{esc(repo_url)}" target="_blank" rel="noopener noreferrer">{esc(repo_url)}</a> |
    Benchmark Report: <a href="{esc(benchmark_report_url)}" target="_blank" rel="noopener noreferrer">{esc(benchmark_report_url)}</a>
  </footer>
</div>
</body>
</html>
"""


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run live NASA TESS MAST benchmark for acdso.astro.")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["Pi Mensae", "TOI-700"],
        choices=list(TARGET_CONFIGS.keys()),
        help="Confirmed TESS benchmark target(s) to download and vet.",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=r"C:\dataset\astro",
        help="External local directory to cache downloaded NASA TESS FITS files (kept outside git).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(_REPO_ROOT / "docs" / "astro_benchmark"),
        help="Primary self-contained benchmark output directory.",
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=str(_REPO_ROOT / "reports" / "runs" / "astro_tess_benchmark_2026-12-28"),
        help="Mirror report output directory under reports/runs/.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["auto", "astropy", "numpy"],
        default="auto",
        help="BLS backend (default: auto).",
    )
    parser.add_argument(
        "--render-only",
        action="store_true",
        help="Re-render Markdown and standalone HTML reports from existing astro_results.json + figures without re-running BLS.",
    )
    args = parser.parse_args(argv)

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ts_utc = datetime.now(timezone.utc).isoformat()
    results: List[Dict[str, Any]] = []
    if args.render_only:
        for tkey in args.targets:
            cfg = TARGET_CONFIGS[tkey]
            slug = str(cfg["slug"])
            target_outdir = outdir / slug
            json_path = target_outdir / "astro_results.json"
            rep = json.loads(json_path.read_text(encoding="utf-8"))
            rep["repo_url"] = DEFAULT_REPO_URL
            rep["benchmark_report_url"] = DEFAULT_BENCHMARK_URL
            fig_dir = target_outdir / "figures"
            fig_paths = {k: str(fig_dir / fname) for k, fname in (rep.get("figures") or {}).items()}
            json_path.write_text(json.dumps(_sanitize_json(rep), indent=2, allow_nan=False) + "\n", encoding="utf-8")
            (target_outdir / "README.md").write_text(_render_markdown_report(rep, fig_paths), encoding="utf-8")
            (target_outdir / "report.html").write_text(_render_html_report(rep, fig_paths), encoding="utf-8")
            rep["figure_paths"] = fig_paths
            if rep.get("timestamp_utc"):
                ts_utc = str(rep["timestamp_utc"])
            results.append(
                {
                    "target_key": tkey,
                    "slug": slug,
                    "benchmark_name": cfg["benchmark_name"],
                    "report": rep,
                }
            )
    else:
        for tkey in args.targets:
            res = run_single_benchmark_target(tkey, cache_dir=cache_dir, outdir=outdir, backend=str(args.backend))
            results.append(res)

    summary_payload: Dict[str, Any] = {
        "timestamp_utc": ts_utc,
        "repo_url": DEFAULT_REPO_URL,
        "benchmark_report_url": DEFAULT_BENCHMARK_URL,
        "targets": [r["benchmark_name"] for r in results],
        "cache_dir": str(cache_dir),
        "known_benchmarks_catalog": KNOWN_TRANSIT_BENCHMARKS,
        "results": {
            r["slug"]: {
                "target_id": r["report"]["target_id"],
                "benchmark_name": r["benchmark_name"],
                "lightcurve_summary": r["report"]["lightcurve_summary"],
                "detrend": r["report"]["detrend"],
                "candidates": r["report"]["candidates"],
                "promoted": r["report"]["promoted"],
                "promoted_candidates": r["report"]["promoted_candidates"],
                "blocking_gates": r["report"]["blocking_gates"],
                "verdicts": r["report"]["verdicts"],
                "figures": r["report"]["figures"],
            }
            for r in results
        },
    }

    (outdir / "benchmark_summary.json").write_text(
        json.dumps(_sanitize_json(summary_payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (outdir / "README.md").write_text(_build_combined_markdown(results, ts_utc), encoding="utf-8")
    (outdir / "report.html").write_text(_build_combined_html(results, ts_utc), encoding="utf-8")

    if args.runs_dir:
        runs_dst = Path(args.runs_dir)
        if runs_dst.resolve() != outdir.resolve():
            if runs_dst.exists():
                shutil.rmtree(runs_dst)
            shutil.copytree(outdir, runs_dst)

    print(f"\n[DONE] Live NASA TESS benchmark reports written to:\n  - {outdir}\n  - {args.runs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
