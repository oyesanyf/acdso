"""Publication-grade printable HTML5 report generators for every ACDSO Physics & Observatory menu.

Design invariants:
- ZERO eager imports of ``numpy``, ``pandas``, ``sklearn``, ``scipy``, ``acdso.swarm``, or
  ``acdso.astro`` at module import time (preserves sub-500ms WebUI cold startup).
- Strict HTML escaping (``html.escape``) on every dynamic value (zero XSS).
- Clean light-paper print layout (``@page`` + ``@media print``) so dark-mode dashboards
  always print crisply on white paper with zero ink waste, zero clipped scrollbars,
  and clean page-break boundaries.
- Supports ``?autoprint=1`` to open the browser's Print / Save as PDF dialog automatically
  once figures finish loading.
"""

from __future__ import annotations

import csv
import html
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote


def _esc(val: Any) -> str:
    if val is None:
        return ""
    return html.escape(str(val), quote=True)


def _as_map(val: Any) -> dict[str, Any]:
    return dict(val) if isinstance(val, Mapping) else {}


def _as_list(val: Any) -> list[Any]:
    return list(val) if isinstance(val, list) else []


def _fmt_num(val: Any, digits: int = 3, suffix: str = "") -> str:
    if val is None or isinstance(val, bool):
        return "-"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return _esc(val)
    if not math.isfinite(num):
        return "-"
    return f"{num:.{digits}f}{suffix}"


def _fmt_int(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return "-"
    try:
        num = float(val)
    except (TypeError, ValueError):
        return _esc(val)
    if not math.isfinite(num):
        return "-"
    return f"{int(round(num)):,}"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


_PRINT_BASE_CSS = """
:root {
  color-scheme: light;
  --ink: #0f172a;
  --muted: #475569;
  --border: #cbd5e1;
  --border-strong: #94a3b8;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --accent: #0369a1;
  --accent-soft: #e0f2fe;
  --ok-bg: #dcfce7;
  --ok-ink: #166534;
  --warn-bg: #fef3c7;
  --warn-ink: #92400e;
  --err-bg: #ffe4e6;
  --err-ink: #9f1239;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: #f1f5f9;
  color: var(--ink);
  font: 13px/1.5 "Segoe UI", "Inter", system-ui, -apple-system, sans-serif;
}
.print-toolbar {
  position: sticky;
  top: 0;
  z-index: 50;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 20px;
  background: #0f172a;
  color: #f8fafc;
  border-bottom: 2px solid #38bdf8;
  box-shadow: 0 4px 16px rgba(15, 23, 42, .25);
}
.print-toolbar-title {
  font-weight: 700;
  font-size: 13.5px;
  letter-spacing: .02em;
}
.print-toolbar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.tb-btn {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 6px 13px;
  border-radius: 7px;
  border: 1px solid #475569;
  background: #1e293b;
  color: #f8fafc;
  font: 600 12.5px/1.2 inherit;
  cursor: pointer;
  text-decoration: none;
}
.tb-btn:hover { background: #334155; border-color: #38bdf8; }
.tb-btn.primary {
  background: #0284c7;
  border-color: #38bdf8;
  color: #ffffff;
}
.tb-btn.primary:hover { background: #0369a1; }
.report-sheet {
  max-width: 1060px;
  margin: 20px auto 40px;
  padding: 28px 34px 36px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
  box-shadow: 0 8px 28px rgba(15, 23, 42, .08);
}
.report-sheet.landscape {
  max-width: 1360px;
}
.report-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 16px;
  border-bottom: 2px solid var(--ink);
  padding-bottom: 12px;
  margin-bottom: 18px;
}
.report-kicker {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .09em;
  color: var(--accent);
  margin-bottom: 4px;
}
.report-header h1 {
  margin: 0;
  font-size: 21px;
  line-height: 1.25;
  color: var(--ink);
}
.report-subtitle {
  margin: 4px 0 0;
  color: var(--muted);
  font-size: 12.5px;
}
.report-meta {
  text-align: right;
  font-size: 11.5px;
  color: var(--muted);
  white-space: nowrap;
}
.section {
  margin: 18px 0;
}
.section h2 {
  margin: 0 0 10px;
  padding-bottom: 4px;
  border-bottom: 1px solid var(--border);
  font-size: 13.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .06em;
  color: var(--accent);
  break-after: avoid;
  page-break-after: avoid;
}
.section h3 {
  margin: 12px 0 6px;
  font-size: 13px;
  color: var(--ink);
  break-after: avoid;
}
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 10px;
  margin: 12px 0 16px;
}
.kpi-card {
  border: 1px solid var(--border);
  border-radius: 7px;
  padding: 9px 11px;
  background: var(--surface-alt);
  break-inside: avoid;
  page-break-inside: avoid;
}
.kpi-label {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .05em;
  color: var(--muted);
}
.kpi-val {
  margin-top: 3px;
  font-size: 15px;
  font-weight: 700;
  color: var(--ink);
  word-break: break-word;
}
.kpi-sub {
  margin-top: 2px;
  font-size: 11px;
  color: var(--muted);
}
.callout {
  padding: 10px 12px;
  border: 1px solid var(--border);
  border-left: 4px solid var(--accent);
  border-radius: 6px;
  background: var(--surface-alt);
  margin: 10px 0;
  break-inside: avoid;
}
.callout.ok { border-left-color: #16a34a; background: #f0fdf4; }
.callout.warn { border-left-color: #d97706; background: #fffbeb; }
.callout.err { border-left-color: #e11d48; background: #fff1f2; }
.badge {
  display: inline-block;
  padding: 2px 7px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  border: 1px solid var(--border-strong);
  background: var(--surface-alt);
  color: var(--ink);
  white-space: nowrap;
}
.badge.ok { background: var(--ok-bg); color: var(--ok-ink); border-color: #86efac; }
.badge.warn { background: var(--warn-bg); color: var(--warn-ink); border-color: #fcd34d; }
.badge.err { background: var(--err-bg); color: var(--err-ink); border-color: #fda4af; }
.badge.info { background: var(--accent-soft); color: var(--accent); border-color: #7dd3fc; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11.8px;
  margin: 8px 0 12px;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border: 1px solid var(--border);
  padding: 5px 7px;
  text-align: left;
  vertical-align: top;
}
th {
  background: #f1f5f9;
  font-weight: 700;
  color: var(--ink);
}
tbody tr:nth-child(even) {
  background: #fafcff;
}
tbody tr.row-promoted {
  background: #ecfdf5;
}
.num {
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.mono, code {
  font-family: ui-monospace, "Cascadia Mono", Consolas, monospace;
  font-size: 11.5px;
}
code {
  background: #f1f5f9;
  padding: 1px 4px;
  border-radius: 4px;
}
pre {
  background: #f8fafc;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 10px 12px;
  overflow-x: auto;
  white-space: pre-wrap;
  word-break: break-word;
  font: 11.5px/1.45 ui-monospace, Consolas, monospace;
}
.fig-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 14px;
  margin: 12px 0;
}
.fig-card {
  margin: 0;
  padding: 8px;
  border: 1px solid var(--border);
  border-radius: 7px;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
}
.fig-card figcaption {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--muted);
  margin-bottom: 6px;
}
.fig-card img {
  display: block;
  width: 100%;
  height: auto;
  max-height: 360px;
  object-fit: contain;
}
.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 6px 0;
}
.bar-track {
  height: 9px;
  width: 140px;
  background: #e2e8f0;
  border-radius: 4px;
  overflow: hidden;
  display: inline-block;
  vertical-align: middle;
}
.bar-fill {
  height: 100%;
  background: #0284c7;
}
.report-footer {
  margin-top: 24px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: var(--muted);
}
.toc-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
  gap: 8px;
  margin: 10px 0 16px;
}
.toc-card {
  display: block;
  padding: 8px 11px;
  border: 1px solid var(--border);
  border-left: 3px solid var(--accent);
  border-radius: 6px;
  background: var(--surface-alt);
  color: var(--ink);
  text-decoration: none;
  break-inside: avoid;
}
.toc-card:hover { border-color: var(--accent); background: var(--accent-soft); }
.toc-card strong { display: block; font-size: 12px; color: var(--accent); }
.toc-card span { display: block; font-size: 11px; color: var(--muted); margin-top: 2px; }
.chapter-break {
  margin-top: 26px;
  padding-top: 14px;
  border-top: 2px solid var(--ink);
}
.chapter-banner {
  margin: 0 0 12px;
  padding: 9px 12px;
  border-radius: 7px;
  background: #f1f5f9;
  border-left: 4px solid var(--accent);
  break-after: avoid;
  page-break-after: avoid;
}
.chapter-banner .chapter-kicker {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: .08em;
  color: var(--accent);
}
.chapter-banner h2 {
  margin: 2px 0 0;
  font-size: 16px;
  color: var(--ink);
  border: 0;
  padding: 0;
  text-transform: none;
  letter-spacing: 0;
}
.chapter-banner p {
  margin: 2px 0 0;
  font-size: 11.5px;
  color: var(--muted);
}
@media print {
  html, body {
    background: #ffffff !important;
    color: #000000 !important;
    font-size: 11pt;
  }
  .no-print, .print-toolbar {
    display: none !important;
  }
  .report-sheet {
    max-width: none !important;
    margin: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
  }
  .chapter-break {
    break-before: page;
    page-break-before: always;
    margin-top: 0 !important;
    padding-top: 0 !important;
    border-top: 0 !important;
  }
  .badge, .callout, .bar-fill, .chapter-banner, tbody tr.row-promoted {
    print-color-adjust: exact;
    -webkit-print-color-adjust: exact;
  }
  a { color: #0f172a; text-decoration: none; }
}
"""


def _wrap_print_document(
    *,
    title: str,
    kicker: str,
    subtitle: str,
    body_html: str,
    meta_lines: Sequence[str] = (),
    download_href: str | None = None,
    download_label: str = "Download Source",
    landscape: bool = False,
    autoprint: bool = False,
) -> str:
    page_rule = (
        "@page { size: landscape; margin: 10mm 11mm 12mm 11mm; }"
        if landscape
        else "@page { size: auto; margin: 13mm 14mm 15mm 14mm; }"
    )
    sheet_cls = "report-sheet landscape" if landscape else "report-sheet"
    meta_html = "<br>".join(_esc(m) for m in (list(meta_lines) + [f"Generated: {_utc_stamp()}"]))
    dl_btn = (
        f'<a class="tb-btn" href="{_esc(download_href)}">{_esc(download_label)}</a>'
        if download_href
        else ""
    )
    autoprint_script = (
        "<script>window.addEventListener('load',function(){setTimeout(function(){window.print();},260);});</script>"
        if autoprint
        else ""
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)} &mdash; ACDSO Print Report</title>\n"
        f"<style>{page_rule}\n{_PRINT_BASE_CSS}</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="print-toolbar no-print" role="region" aria-label="Print controls">\n'
        f'  <span class="print-toolbar-title">ACDSO Printable Report &middot; {_esc(title)}</span>\n'
        '  <div class="print-toolbar-actions">\n'
        '    <button type="button" class="tb-btn primary" onclick="window.print()">Print / Save as PDF</button>\n'
        f"    {dl_btn}\n"
        '    <button type="button" class="tb-btn" onclick="window.close()">Close</button>\n'
        "  </div>\n"
        "</div>\n"
        f'<article class="{sheet_cls}">\n'
        '  <header class="report-header">\n'
        "    <div>\n"
        f'      <div class="report-kicker">{_esc(kicker)}</div>\n'
        f"      <h1>{_esc(title)}</h1>\n"
        f'      <p class="report-subtitle">{_esc(subtitle)}</p>\n'
        "    </div>\n"
        f'    <div class="report-meta">{meta_html}</div>\n'
        "  </header>\n"
        f"  {body_html}\n"
        '  <footer class="report-footer">\n'
        "    <span>ACDSO &mdash; Physics, Exoplanet Observatory &amp; Risk-Aware AutoML Workbench</span>\n"
        f"    <span>Printed {_esc(_utc_stamp())}</span>\n"
        "  </footer>\n"
        "</article>\n"
        f"{autoprint_script}\n"
        "</body>\n"
        "</html>\n"
    )


def _kpi_cards_html(items: Sequence[tuple[str, str, str | None]]) -> str:
    cards: list[str] = []
    for label, val, sub in items:
        sub_html = f'<div class="kpi-sub">{_esc(sub)}</div>' if sub else ""
        cards.append(
            '<div class="kpi-card">'
            f'<div class="kpi-label">{_esc(label)}</div>'
            f'<div class="kpi-val">{_esc(val)}</div>'
            f"{sub_html}</div>"
        )
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"


def _simple_markdown_to_html(md_text: str) -> str:
    """Convert Markdown reports (headings, tables, lists, code fences, inline code) safely to HTML."""
    lines = md_text.splitlines()
    out: list[str] = []
    in_code = False
    in_list = False
    table_buf: list[str] = []

    def _inline_fmt(text: str) -> str:
        s = _esc(text)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        return s

    def _flush_table() -> None:
        nonlocal table_buf
        if not table_buf:
            return
        rows = [
            [cell.strip() for cell in row.strip().strip("|").split("|")]
            for row in table_buf
        ]
        table_buf = []
        if not rows:
            return
        out.append("<table><thead><tr>")
        for cell in rows[0]:
            out.append(f"<th>{_inline_fmt(cell)}</th>")
        out.append("</tr></thead><tbody>")
        start_idx = 2 if len(rows) > 1 and all(set(c.replace(":", "").replace("-", "").strip()) == set() for c in rows[1]) else 1
        for r in rows[start_idx:]:
            out.append("<tr>" + "".join(f"<td>{_inline_fmt(c)}</td>" for c in r) + "</tr>")
        out.append("</tbody></table>")

    def _close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("```"):
            _flush_table()
            _close_list()
            if not in_code:
                out.append("<pre>")
                in_code = True
            else:
                out.append("</pre>")
                in_code = False
            continue
        if in_code:
            out.append(_esc(raw) + "\n")
            continue
        if stripped.startswith("|") and "|" in stripped[1:]:
            _close_list()
            table_buf.append(stripped)
            continue
        _flush_table()
        if not stripped:
            _close_list()
            continue
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            _close_list()
            lvl = min(4, len(m_h.group(1)) + 1)
            out.append(f"<h{lvl}>{_inline_fmt(m_h.group(2))}</h{lvl}>")
            continue
        if re.match(r"^[-*]\s+", stripped):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{_inline_fmt(stripped[2:])}</li>")
            continue
        _close_list()
        out.append(f"<p>{_inline_fmt(stripped)}</p>")

    _flush_table()
    _close_list()
    if in_code:
        out.append("</pre>")
    return "\n".join(out)


def _inject_print_toolbar_into_html(raw_html: str, rel_path: str, *, autoprint: bool = False) -> str:
    """Wrap an existing ACDSO HTML report with print-friendly toolbar + @media print safety."""
    inject_css = (
        "<style>"
        "@page { size: auto; margin: 12mm; }"
        ".acdso-print-bar{position:sticky;top:0;z-index:9999;display:flex;justify-content:space-between;"
        "align-items:center;gap:12px;padding:10px 18px;background:#0f172a;color:#f8fafc;"
        "border-bottom:2px solid #38bdf8;font:600 13px/1.3 'Segoe UI',system-ui,sans-serif;}"
        ".acdso-print-bar button,.acdso-print-bar a{padding:6px 12px;border-radius:6px;"
        "border:1px solid #475569;background:#1e293b;color:#f8fafc;font:600 12.5px/1.2 inherit;"
        "cursor:pointer;text-decoration:none;margin-left:6px;}"
        ".acdso-print-bar button.primary{background:#0284c7;border-color:#38bdf8;}"
        "@media print{.acdso-print-bar{display:none!important;}"
        "html,body{background:#fff!important;color:#0f172a!important;}"
        "pre,table,figure{break-inside:avoid;page-break-inside:avoid;}}"
        "</style>"
    )
    bar_html = (
        '<div class="acdso-print-bar">'
        f"<span>ACDSO Printable HTML Report &middot; {_esc(rel_path)}</span>"
        "<div>"
        '<button type="button" class="primary" onclick="window.print()">Print / Save as PDF</button>'
        f'<a href="/api/artifact?path={quote(rel_path, safe="")}">Download HTML</a>'
        '<button type="button" onclick="window.close()">Close</button>'
        "</div></div>"
    )
    auto_js = (
        "<script>window.addEventListener('load',function(){setTimeout(function(){window.print();},260);});</script>"
        if autoprint
        else ""
    )
    html_out = raw_html
    if re.search(r"</head>", html_out, re.IGNORECASE):
        html_out = re.sub(r"</head>", inject_css + "\n</head>", html_out, count=1, flags=re.IGNORECASE)
    else:
        html_out = inject_css + "\n" + html_out
    if re.search(r"<body\b[^>]*>", html_out, re.IGNORECASE):
        html_out = re.sub(r"(<body\b[^>]*>)", r"\1\n" + bar_html, html_out, count=1, flags=re.IGNORECASE)
    else:
        html_out = bar_html + "\n" + html_out
    if auto_js:
        if re.search(r"</body>", html_out, re.IGNORECASE):
            html_out = re.sub(r"</body>", auto_js + "\n</body>", html_out, count=1, flags=re.IGNORECASE)
        else:
            html_out += auto_js
    return html_out


def _render_physics_json_body(rel_path: str, raw_data: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    phys_raw = summary.get("physics")
    phys: dict[str, Any] = _as_map(phys_raw) if isinstance(phys_raw, Mapping) else _as_map(raw_data)
    inv = _as_map(phys.get("inventory"))
    root_audit = _as_map(phys.get("root_opendata_audit"))
    p1a = _as_map(root_audit.get("playlist1a_event_analysis"))
    cf = _as_map(p1a.get("cutflow"))
    wr = _as_map(p1a.get("w_exp_regions"))
    chans = _as_map(phys.get("channels_analysis"))
    wbench = _as_map(phys.get("wiener_svd_benchmark"))
    w24 = _as_map(wbench.get("grid_24cell_wiener_svd_benchmark"))
    gate_runner = _as_map(phys.get("gate_runner"))
    gates = _as_map(gate_runner.get("audit"))
    lean_raw = phys.get("lean_formal_audit")
    lean: dict[str, Any] | None = _as_map(lean_raw) if isinstance(lean_raw, Mapping) else None
    sfr = _as_map(phys.get("single_file_results"))
    figs = _as_map(phys.get("figures"))

    kpis: list[tuple[str, str, str | None]] = [
        ("Physics Mode", str(phys.get("physics_mode") or raw_data.get("physics_mode") or "physics"), None),
        ("Unfolding", str(phys.get("unfolding") or raw_data.get("unfolding") or "wiener_svd"), None),
    ]
    if inv.get("total_files") is not None:
        kpis.append(("Files Analyzed", _fmt_int(inv.get("total_files")), str(phys.get("dataset_dir") or "") or None))
    if cf.get("after_muon_pz_1p5_to_60gev") is not None:
        kpis.append(("Inclusive Events", _fmt_int(cf.get("after_muon_pz_1p5_to_60gev")), "MINERvA-101 cutflow"))
    cov_audits = _as_list(chans.get("published_covariance_audits"))
    if cov_audits:
        kpis.append(("Covariance Audits", str(len(cov_audits)), "Published channels"))
    if w24.get("wiener_effective_dof") is not None:
        kpis.append(("Wiener-SVD Eff. DOF", f"{_fmt_num(w24.get('wiener_effective_dof'), 2)} / 24", None))
    if "blinded" in gates:
        kpis.append(("Blinding Gate", "BLINDED (Fail-Closed)" if gates.get("blinded") else "UNBLINDED", None))
    if lean is not None:
        thms = _as_list(lean.get("physics_theorems"))
        kpis.append(("Lean 4 Formal Audit", f"PASS ({len(thms)} thms)" if lean.get("passed") else "ADVISORY", None))
    unc = _as_map(sfr.get("uncertainty"))
    if unc and unc.get("reduced_chi2") is not None:
        kpis.append(("Reduced chi2", _fmt_num(unc.get("reduced_chi2"), 3), None))
    sym = _as_map(sfr.get("symbolic"))
    if sym and sym.get("best_equation"):
        kpis.append(("Symbolic Law", str(sym.get("best_equation")), None))

    parts: list[str] = ['<section class="section"><h2>Physics &amp; HEP Executive Summary</h2>', _kpi_cards_html(kpis)]

    if wr.get("n_valid_w_events"):
        frac = float(wr.get("frac_higher_res_1p4_to_1p8") or 0.0) * 100.0
        parts.append(
            '<div class="callout ok">'
            f"<strong>Higher-Order Resonance Regime (1.4 &le; W &lt; 1.8 GeV):</strong> "
            f"{_fmt_int(wr.get('higher_res_region_1p4_to_1p8_gev'))} events ({frac:.1f}%) &middot; "
            f"Delta(1232) W &lt; 1.4 GeV: {_fmt_int(wr.get('delta_region_lt_1p4_gev'))} &middot; "
            f"SIS/DIS W &ge; 1.8 GeV: {_fmt_int(wr.get('sis_dis_region_ge_1p8_gev'))}"
            "</div>"
        )

    if gate_runner.get("blinding_enforcement_check"):
        parts.append(
            '<div class="callout"><strong>Blinding &amp; Gate Verification:</strong> '
            f"{_esc(gate_runner.get('blinding_enforcement_check'))}</div>"
        )
    parts.append("</section>")

    if cf.get("total_events"):
        tot = float(cf.get("total_events") or 0)
        cut_rows = [
            ("Total AnaTuple events", cf.get("total_events")),
            ("Fiducial Z (5980..8422 mm)", cf.get("after_fiducial_z")),
            ("Hexagonal Apothem (<= 850 mm)", cf.get("after_hex_apothem")),
            ("MINOS Track Match", cf.get("after_minos_match")),
            ("Negative Muon Charge", cf.get("after_negative_charge_numu")),
            ("Dead Time (<= 1)", cf.get("after_deadtime_le_1")),
            ("Muon Angle (< 20 deg)", cf.get("after_muon_theta_lt_20deg")),
            ("Muon p_z (1.5..60 GeV/c)", cf.get("after_muon_pz_1p5_to_60gev")),
        ]
        trs = []
        for lbl, cnt in cut_rows:
            pct = f"{(float(cnt or 0) / tot) * 100.0:.2f}%" if tot > 0 else "-"
            trs.append(
                f"<tr><td>{_esc(lbl)}</td><td class=\"num\"><strong>{_fmt_int(cnt)}</strong></td><td class=\"num\">{pct}</td></tr>"
            )
        parts.append(
            '<section class="section"><h2>MINERvA-101 Event Selection Cutflow</h2>'
            "<table><thead><tr><th>Selection Cut</th><th class=\"num\">Passing Events</th><th class=\"num\">Retention</th></tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table></section>"
        )

    if isinstance(cov_audits, list) and cov_audits:
        cov_trs = []
        for ca in cov_audits[:30]:
            if not isinstance(ca, Mapping):
                continue
            cov_trs.append(
                "<tr>"
                f"<td>{_esc(ca.get('channel') or ca.get('name') or ca.get('file') or '-')}</td>"
                f"<td class=\"num\">{_fmt_int(ca.get('n_bins') or ca.get('bins'))}</td>"
                f"<td class=\"num\">{_fmt_num(ca.get('condition_number'), 2)}</td>"
                f"<td>{_esc(ca.get('psd_status') or ca.get('status') or 'OK')}</td>"
                "</tr>"
            )
        if cov_trs:
            parts.append(
                '<section class="section"><h2>Published Covariance Matrix Audits</h2>'
                "<table><thead><tr><th>Channel / Dataset</th><th class=\"num\">Bins</th><th class=\"num\">Cond. #</th><th>Status</th></tr></thead>"
                f"<tbody>{''.join(cov_trs)}</tbody></table></section>"
            )

    if figs:
        fig_cards = []
        for k, rel_fig in figs.items():
            if not isinstance(rel_fig, str) or not rel_fig.strip():
                continue
            img_url = f"/api/artifact?path={quote(rel_fig, safe='')}&inline=1"
            fig_cards.append(
                '<figure class="fig-card">'
                f"<figcaption>{_esc(k)}</figcaption>"
                f'<img src="{img_url}" alt="{_esc(k)}">'
                "</figure>"
            )
        if fig_cards:
            parts.append(
                '<section class="section"><h2>Physics Diagnostic Figures</h2>'
                f'<div class="fig-grid">{"".join(fig_cards)}</div></section>'
            )

    if sfr:
        sfr_rows = []
        for mod_name, mod_val in sfr.items():
            if isinstance(mod_val, Mapping):
                summary_str = ", ".join(
                    f"{k}={v}" for k, v in list(mod_val.items())[:8] if not isinstance(v, (dict, list))
                )
            else:
                summary_str = str(mod_val)
            sfr_rows.append(f"<tr><td><strong>{_esc(mod_name)}</strong></td><td>{_esc(summary_str[:400])}</td></tr>")
        if sfr_rows:
            parts.append(
                '<section class="section"><h2>Single-File Scientific ML Results</h2>'
                "<table><thead><tr><th>Module</th><th>Key Metrics &amp; Equations</th></tr></thead>"
                f"<tbody>{''.join(sfr_rows)}</tbody></table></section>"
            )

    if lean is not None:
        thms = _as_list(lean.get("physics_theorems"))
        parts.append(
            '<section class="section"><h2>Lean 4 Formal Proof Audit</h2>'
            f'<div class="callout {"ok" if lean.get("passed") else "warn"}">'
            f"<strong>Status:</strong> {'PASSED' if lean.get('passed') else 'ADVISORY'} &middot; "
            f"Theorems checked: {len(thms)}"
            "</div>"
            + (
                "<div class=\"pill-row\">"
                + "".join(f'<span class="badge ok">{_esc(t)}</span>' for t in thms[:40])
                + "</div>"
                if thms
                else ""
            )
            + "</section>"
        )

    return "\n".join(parts)


def _render_astro_deep_vet_json_body(data: Mapping[str, Any]) -> str:
    prim_raw = data.get("primary_candidate")
    prim = _as_map(prim_raw) if isinstance(prim_raw, Mapping) else _as_map(data)
    gaia = _as_map(data.get("gaia_dr3"))
    trap = _as_map(data.get("trapezoid_morphology"))
    rob = _as_map(data.get("transit_robustness"))
    disp = str(data.get("disposition") or data.get("novelty_status") or "AUDITED")
    tic = data.get("tic_id") or prim.get("tic_id") or "-"

    kpis = [
        ("TIC ID", f"TIC {tic}", str(data.get("target_name") or "") or None),
        ("Disposition", disp, str(data.get("catalog_status") or "") or None),
        ("Period (days)", _fmt_num(prim.get("period_days"), 5), None),
        ("Depth (ppm)", _fmt_num(prim.get("depth_ppm"), 1), None),
        ("SNR / SDE", f"{_fmt_num(prim.get('snr'), 2)} / {_fmt_num(prim.get('sde'), 2)}", None),
        ("Transits", _fmt_int(prim.get("n_transits")), None),
        ("Gaia RUWE", _fmt_num(data.get("gaia_ruwe") or gaia.get("ruwe"), 3), None),
        ("Tmag / R*", f"{_fmt_num(gaia.get('tmag') or data.get('tmag'), 2)} / {_fmt_num(gaia.get('stellar_radius_rsun') or data.get('stellar_radius_rsun'), 2)} Rsun", None),
    ]
    parts = ['<section class="section"><h2>Exoplanet Deep-Vetting Summary</h2>', _kpi_cards_html(kpis), "</section>"]

    if trap:
        trap_rows = "".join(
            f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>"
            for k, v in trap.items()
            if not isinstance(v, (dict, list))
        )
        if trap_rows:
            parts.append(
                '<section class="section"><h2>Trapezoid V/U Morphology</h2>'
                f"<table><thead><tr><th>Metric</th><th>Value</th></tr></thead><tbody>{trap_rows}</tbody></table></section>"
            )

    epochs = _as_list(rob.get("epochs"))
    if epochs:
        ep_rows = []
        for ep in epochs[:40]:
            if not isinstance(ep, Mapping):
                continue
            ep_rows.append(
                "<tr>"
                f"<td class=\"num\">{_esc(ep.get('epoch'))}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('tc_btjd'), 4)}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('depth_ppm'), 1)}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('err_ppm'), 1)}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('snr'), 2)}</td>"
                f"<td>{'YES' if ep.get('near_momentum_dump') else 'No'}</td>"
                "</tr>"
            )
        parts.append(
            '<section class="section"><h2>Per-Epoch Transit Robustness</h2>'
            "<table><thead><tr><th class=\"num\">Epoch</th><th class=\"num\">Tc (BTJD)</th><th class=\"num\">Depth (ppm)</th>"
            "<th class=\"num\">Err (ppm)</th><th class=\"num\">SNR</th><th>Near Mom. Dump</th></tr></thead>"
            f"<tbody>{''.join(ep_rows)}</tbody></table></section>"
        )

    return "\n".join(parts)


def _render_automl_json_body(summary: Mapping[str, Any]) -> str:
    sel = _as_map(summary.get("selected_model"))
    metrics = _as_map(sel.get("metrics"))
    ds = _as_map(summary.get("dataset_info"))
    sum_obj = _as_map(summary.get("summary"))
    meta = _as_map(summary.get("meta"))
    phases = _as_list(summary.get("phases"))
    cands = _as_list(summary.get("candidates_evaluated"))
    pareto_raw = _as_list(summary.get("pareto_front"))
    pareto_names = {
        (p if isinstance(p, str) else str(p.get("model_name") or p.get("name") or ""))
        for p in pareto_raw
        if isinstance(p, (str, Mapping))
    }
    rr = _as_map(summary.get("risk_report"))
    eda = _as_map(summary.get("eda_report"))
    fi = summary.get("feature_importance")

    sel_name = str(sel.get("name") or sel.get("model_name") or "None")
    primary_score = metrics.get("metric") if metrics.get("metric") is not None else sel.get("metric")
    kpis = [
        ("Task", str(summary.get("task") or meta.get("task") or summary.get("kind") or "auto"), str(meta.get("target") or "") or None),
        ("Selected Model", sel_name, None),
        ("Primary Score", _fmt_num(primary_score, 4), None),
        ("Train Time", _fmt_num(metrics.get("train_time_s") or sum_obj.get("total_time"), 2, "s"), None),
        ("Peak Memory", _fmt_num(metrics.get("peak_mem_mb"), 1, " MB"), None),
        ("Dataset", f"{_fmt_int(ds.get('rows'))} x {_esc(ds.get('columns') or '?')}" if ds.get("rows") is not None else "-", str(meta.get("file") or "") or None),
    ]
    parts = ['<section class="section"><h2>Overview &amp; KPIs</h2>', _kpi_cards_html(kpis), "</section>"]

    if cands:
        cand_rows = []
        for c in cands[:40]:
            if not isinstance(c, Mapping):
                continue
            cname = str(c.get("model_name") or c.get("name") or c.get("algorithm") or "-")
            flags = []
            if cname == sel_name:
                flags.append('<span class="badge ok">SELECTED</span>')
            if cname in pareto_names:
                flags.append('<span class="badge info">PARETO</span>')
            cand_rows.append(
                "<tr>"
                f"<td><strong>{_esc(cname)}</strong></td>"
                f"<td class=\"num\">{_fmt_num(c.get('metric') if c.get('metric') is not None else c.get('score'), 4)}</td>"
                f"<td class=\"num\">{_fmt_num(c.get('train_time_s'), 2)}</td>"
                f"<td class=\"num\">{_fmt_num(c.get('peak_mem_mb'), 1)}</td>"
                f"<td class=\"num\">{_fmt_num(c.get('risk_penalty'), 3)}</td>"
                f"<td>{' '.join(flags) or '-'}</td>"
                "</tr>"
            )
        parts.append(
            '<section class="section"><h2>Candidate Models &amp; Pareto Frontier</h2>'
            "<table><thead><tr><th>Model</th><th class=\"num\">Score</th><th class=\"num\">Train (s)</th>"
            "<th class=\"num\">Mem (MB)</th><th class=\"num\">Risk</th><th>Flags</th></tr></thead>"
            f"<tbody>{''.join(cand_rows)}</tbody></table></section>"
        )

    if rr:
        miss = rr.get("missing_ratio")
        miss_s = f"{float(miss) * 100.0:.1f}%" if isinstance(miss, (int, float)) and math.isfinite(miss) else "-"
        notes = _as_list(rr.get("notes"))
        parts.append(
            '<section class="section"><h2>Risk Analysis &amp; Data Quality</h2>'
            + _kpi_cards_html(
                [
                    ("Quality Score", _fmt_num(eda.get("quality_score"), 1, "/100") if eda.get("quality_score") is not None else "-", None),
                    ("Missing Ratio", miss_s, None),
                    ("Max VIF", _fmt_num(rr.get("vif_max"), 2), None),
                    ("Leakage Proxy", _fmt_num(rr.get("leakage_proxy_score_max"), 3), None),
                ]
            )
            + (
                "<ul>" + "".join(f"<li>{_esc(n)}</li>" for n in notes[:30]) + "</ul>"
                if notes
                else '<p class="report-subtitle">No risk warnings recorded.</p>'
            )
            + "</section>"
        )

    fi_pairs: list[tuple[str, float]] = []
    if isinstance(fi, Mapping):
        for k, v in fi.items():
            if isinstance(v, (int, float)) and math.isfinite(v):
                fi_pairs.append((str(k), float(v)))
    elif isinstance(fi, list):
        for item in fi:
            if isinstance(item, Mapping):
                fn = item.get("feature") or item.get("name")
                fv = item.get("importance") if item.get("importance") is not None else item.get("score")
                if fn is not None and isinstance(fv, (int, float)) and math.isfinite(fv):
                    fi_pairs.append((str(fn), float(fv)))
    if fi_pairs:
        fi_pairs.sort(key=lambda x: abs(x[1]), reverse=True)
        top_fi = fi_pairs[:20]
        max_abs = max((abs(v) for _, v in top_fi), default=1.0) or 1.0
        fi_rows = "".join(
            "<tr>"
            f"<td>{_esc(fn)}</td>"
            f"<td class=\"num\">{fv:.5f}</td>"
            f'<td><span class="bar-track"><span class="bar-fill" style="width:{min(100, round(abs(fv) / max_abs * 100))}%"></span></span></td>'
            "</tr>"
            for fn, fv in top_fi
        )
        parts.append(
            '<section class="section"><h2>Top Feature Importances</h2>'
            "<table><thead><tr><th>Feature</th><th class=\"num\">Importance</th><th>Relative Weight</th></tr></thead>"
            f"<tbody>{fi_rows}</tbody></table></section>"
        )

    if phases:
        p_rows = "".join(
            "<tr>"
            f"<td>{_esc(p.get('name'))}</td>"
            f"<td>{_esc(p.get('status'))}</td>"
            f"<td class=\"num\">{_fmt_num(p.get('time'), 2)}</td>"
            "</tr>"
            for p in phases[:30]
            if isinstance(p, Mapping)
        )
        if p_rows:
            parts.append(
                '<section class="section"><h2>Pipeline Execution Phases</h2>'
                "<table><thead><tr><th>Phase</th><th>Status</th><th class=\"num\">Time (s)</th></tr></thead>"
                f"<tbody>{p_rows}</tbody></table></section>"
            )

    return "\n".join(parts)


def render_json_report_section(
    rel_path: str,
    raw_data: Any,
    summary_data: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Dispatch a parsed JSON report into ``(kicker, body_html)`` for standalone or bundled printing."""
    if not isinstance(raw_data, Mapping):
        body_html = (
            '<section class="section"><h2>JSON Content</h2>'
            f"<pre>{_esc(json.dumps(raw_data, indent=2))}</pre></section>"
        )
        return "ACDSO JSON Report", body_html
    if (
        (isinstance(summary_data, Mapping) and summary_data.get("kind") == "physics")
        or raw_data.get("kind") == "physics"
        or raw_data.get("task") == "physics"
        or "wiener_svd_benchmark" in raw_data
        or "gate_runner" in raw_data
        or "root_opendata_audit" in raw_data
    ):
        return "ACDSO Physics & HEP Report", _render_physics_json_body(rel_path, raw_data, summary_data or {})
    if "tic_id" in raw_data and (
        "primary_candidate" in raw_data or "trapezoid_morphology" in raw_data or "disposition" in raw_data
    ):
        return "ACDSO Exoplanet Deep-Vetting Report", _render_astro_deep_vet_json_body(raw_data)
    return "ACDSO AutoML & Scientific Report", _render_automl_json_body(
        summary_data if isinstance(summary_data, Mapping) else raw_data
    )


def render_printable_artifact(
    rel_path: str,
    target: Path,
    summary_data: Mapping[str, Any] | None = None,
    *,
    autoprint: bool = False,
) -> str:
    """Render any report artifact inside ``reports/`` (.html, .json, .csv, .md, .txt, .png/.svg) for printing."""
    suffix = target.suffix.lower()
    dl_href = f"/api/artifact?path={quote(rel_path, safe='')}"

    if suffix in (".html", ".htm"):
        raw_html = target.read_text(encoding="utf-8", errors="replace")
        return _inject_print_toolbar_into_html(raw_html, rel_path, autoprint=autoprint)

    if suffix == ".json":
        raw_data = json.loads(target.read_text(encoding="utf-8", errors="replace"))
        kicker, body_html = render_json_report_section(rel_path, raw_data, summary_data)
        subtitle = rel_path if not isinstance(raw_data, Mapping) else f"Artifact: {rel_path}"

        return _wrap_print_document(
            title=Path(rel_path).name,
            kicker=kicker,
            subtitle=subtitle,
            body_html=body_html,
            meta_lines=[f"Source: reports/{rel_path}"],
            download_href=dl_href,
            download_label="Download JSON",
            autoprint=autoprint,
        )

    if suffix == ".csv":
        max_rows = 400
        columns: list[str] = []
        rows: list[list[str]] = []
        total_rows = 0
        with target.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header:
                columns = [str(c) for c in header]
            for row in reader:
                total_rows += 1
                if len(rows) < max_rows:
                    rows.append([str(v) for v in row])
        thead = "<thead><tr>" + "".join(f"<th>{_esc(c)}</th>" for c in columns) + "</tr></thead>"
        tbody_rows = []
        for r in rows:
            padded = r + [""] * max(0, len(columns) - len(r))
            tbody_rows.append("<tr>" + "".join(f"<td>{_esc(v)}</td>" for v in padded[: len(columns) or len(r)]) + "</tr>")
        note = (
            f'<div class="callout">Showing first {len(rows):,} of {total_rows:,} rows for clean printing. Download CSV for full dataset.</div>'
            if total_rows > len(rows)
            else f'<p class="report-subtitle">Total rows: {total_rows:,} &middot; Columns: {len(columns)}</p>'
        )
        body_html = f'<section class="section"><h2>Tabular Data Preview</h2>{note}<table>{thead}<tbody>{"".join(tbody_rows)}</tbody></table></section>'
        return _wrap_print_document(
            title=Path(rel_path).name,
            kicker="ACDSO Tabular / Predictions Report",
            subtitle=f"Artifact: {rel_path}",
            body_html=body_html,
            meta_lines=[f"Rows: {total_rows:,}", f"Columns: {len(columns)}"],
            download_href=dl_href,
            download_label="Download CSV",
            landscape=len(columns) >= 7,
            autoprint=autoprint,
        )

    if suffix in (".md", ".markdown"):
        md_text = target.read_text(encoding="utf-8", errors="replace")
        body_html = f'<section class="section">{_simple_markdown_to_html(md_text)}</section>'
        return _wrap_print_document(
            title=Path(rel_path).name,
            kicker="ACDSO Markdown Technical Report",
            subtitle=f"Artifact: {rel_path}",
            body_html=body_html,
            meta_lines=[f"Source: reports/{rel_path}"],
            download_href=dl_href,
            download_label="Download Markdown",
            autoprint=autoprint,
        )

    if suffix in (".png", ".jpg", ".jpeg", ".webp", ".svg"):
        img_src = f"/api/artifact?path={quote(rel_path, safe='')}&inline=1"
        body_html = (
            '<section class="section"><h2>Diagnostic Figure</h2>'
            f'<figure class="fig-card"><figcaption>{_esc(rel_path)}</figcaption>'
            f'<img src="{img_src}" alt="{_esc(rel_path)}" style="max-height:760px"></figure></section>'
        )
        return _wrap_print_document(
            title=Path(rel_path).name,
            kicker="ACDSO Scientific Figure",
            subtitle=f"Artifact: {rel_path}",
            body_html=body_html,
            meta_lines=[f"Source: reports/{rel_path}"],
            download_href=dl_href,
            download_label="Download Figure",
            landscape=True,
            autoprint=autoprint,
        )

    raw_txt = target.read_text(encoding="utf-8", errors="replace")[:200_000]
    body_html = f'<section class="section"><h2>Report Text</h2><pre>{_esc(raw_txt)}</pre></section>'
    return _wrap_print_document(
        title=Path(rel_path).name,
        kicker="ACDSO Report",
        subtitle=f"Artifact: {rel_path}",
        body_html=body_html,
        meta_lines=[f"Source: reports/{rel_path}"],
        download_href=dl_href,
        autoprint=autoprint,
    )


def render_printable_candidates_table(
    candidates: Sequence[Mapping[str, Any]],
    *,
    filter_label: str = "all",
    query: str = "",
    autoprint: bool = False,
) -> str:
    """Render the Audited Exoplanet Candidates table as a crisp landscape catalog."""
    n_total = len(candidates)
    n_prom = sum(1 for c in candidates if c.get("promoted"))
    n_novel = sum(1 for c in candidates if c.get("promoted") and str(c.get("novelty_status") or "") == "NOVEL_CANDIDATE")
    n_rej = n_total - n_prom

    kpis = [
        ("Candidates Listed", _fmt_int(n_total), f"Filter: {filter_label}" + (f" | q={query}" if query else "")),
        ("Promoted", _fmt_int(n_prom), "Passed Gates 0-2"),
        ("Novel Leads", _fmt_int(n_novel), "Not in ExoFOP / TOI"),
        ("Rejected", _fmt_int(n_rej), "Adversarial EB/NEB filters"),
    ]
    rows_html: list[str] = []
    for c in candidates:
        prom = bool(c.get("promoted"))
        secs = c.get("sectors_stitched")
        sec_str = ",".join(str(s) for s in secs) if isinstance(secs, list) and secs else str(c.get("sector") or "-")
        rp_rj = c.get("implied_rp_rjup")
        rp_re = c.get("implied_rp_rearth")
        if rp_rj is not None and isinstance(rp_rj, (int, float)) and rp_rj >= 0.9:
            rp_s = f"{_fmt_num(rp_rj, 2)} Rj"
        elif rp_re is not None:
            rp_s = f"{_fmt_num(rp_re, 2)} Re"
        else:
            rp_s = "-"
        lc_s = _fmt_num(c.get("centroid_sigma"), 2)
        tpf_val = c.get("tpf_centroid_sigma")
        tpf_s = _fmt_num(tpf_val, 2) if tpf_val is not None else ("skip" if c.get("tpf_skipped_pre_gate_failed") else "missing")
        g_str = (
            ("G0:" + ("OK" if c.get("gate0_pass") else "NO"))
            + " "
            + ("G1:" + ("OK" if c.get("gate1_pass") else "NO"))
            + " "
            + ("G2:" + ("OK" if c.get("gate2_pass") else "NO"))
        )
        status_badge = (
            f'<span class="badge ok">PROMOTED ({_esc(c.get("novelty_status") or "PASS")})</span>'
            if prom
            else '<span class="badge err">REJECTED</span>'
        )
        reasons = c.get("display_reasons") or c.get("failure_reasons") or []
        reason_str = (
            str(c.get("exofop_match") or c.get("novelty_status") or "PASS")
            if prom
            else ", ".join(str(r) for r in reasons[:3]) or "-"
        )
        row_cls = ' class="row-promoted"' if prom else ""
        rows_html.append(
            f"<tr{row_cls}>"
            f"<td class=\"mono\"><strong>{_esc(c.get('tic_id'))}</strong></td>"
            f"<td>{_esc(c.get('target_name') or '-')}</td>"
            f"<td>{_esc(sec_str)}</td>"
            f"<td class=\"num\">{_fmt_num(c.get('period_days'), 4)}</td>"
            f"<td class=\"num\">{_fmt_num(c.get('depth_ppm'), 0)}</td>"
            f"<td class=\"num\">{_fmt_num(c.get('snr'), 1)}</td>"
            f"<td class=\"num\">{_esc(c.get('n_transits') if c.get('n_transits') is not None else '-')}</td>"
            f"<td class=\"num\">{_fmt_num(c.get('tmag'), 2)}</td>"
            f"<td class=\"num\">{_fmt_num(c.get('stellar_radius_rsun'), 2)}</td>"
            f"<td class=\"num\">{_fmt_num(c.get('gaia_ruwe'), 2)}</td>"
            f"<td class=\"num\">{_esc(rp_s)}</td>"
            f"<td class=\"num\">{_esc(lc_s)} / {_esc(tpf_s)}</td>"
            f"<td class=\"mono\">{_esc(g_str)}</td>"
            f"<td>{status_badge}</td>"
            f"<td>{_esc(reason_str)}</td>"
            "</tr>"
        )

    table_html = (
        "<table><thead><tr>"
        "<th>TIC ID</th><th>Target</th><th>Sectors</th><th class=\"num\">Period (d)</th>"
        "<th class=\"num\">Depth (ppm)</th><th class=\"num\">SNR</th><th class=\"num\">Tr</th>"
        "<th class=\"num\">Tmag</th><th class=\"num\">R* (Rsun)</th><th class=\"num\">RUWE</th>"
        "<th class=\"num\">Rp</th><th class=\"num\">Centroid LC/TPF</th><th>Gates</th>"
        "<th>Status</th><th>Reason / Match</th>"
        "</tr></thead><tbody>"
        + ("".join(rows_html) or '<tr><td colspan="15">No candidates match the current filter.</td></tr>')
        + "</tbody></table>"
    )
    body_html = (
        '<section class="section"><h2>Catalog Summary</h2>'
        + _kpi_cards_html(kpis)
        + "</section>"
        + '<section class="section"><h2>Audited Exoplanet Candidates</h2>'
        + table_html
        + "</section>"
    )
    return _wrap_print_document(
        title="Audited Exoplanet Candidates Catalog",
        kicker="ACDSO TESS Exoplanet Observatory",
        subtitle=f"Filter: {filter_label}" + (f" · Search: {query}" if query else ""),
        body_html=body_html,
        meta_lines=[f"Rows: {n_total}", f"Promoted: {n_prom} (Novel: {n_novel})"],
        landscape=True,
        autoprint=autoprint,
    )


def render_printable_candidate_audit(
    candidate: Mapping[str, Any],
    *,
    autoprint: bool = False,
) -> str:
    """Render a full single-star Observatory Audit Dossier for printing / PDF export."""
    audit = _as_map(candidate.get("audit"))
    pkt = _as_map(audit.get("packet"))
    vet = _as_map(audit.get("vetting"))
    gaia = _as_map(pkt.get("gaia_dr3"))
    rob = _as_map(pkt.get("transit_robustness"))
    oos = _as_map(pkt.get("out_of_sample_persistence"))
    lean_cert = _as_map(vet.get("lean_formal_certificate"))

    tic_id = candidate.get("tic_id")
    tname = str(candidate.get("target_name") or f"TIC {tic_id}")
    prom = bool(candidate.get("promoted"))
    novelty = str(candidate.get("novelty_status") or ("PROMOTED" if prom else "REJECTED"))
    secs = pkt.get("sectors_stitched")
    sec_str = ", ".join(str(s) for s in secs) if isinstance(secs, list) and secs else str(candidate.get("sector") or "-")

    status_callout = (
        f'<div class="callout ok"><strong>PROMOTED &middot; {_esc(novelty)}</strong>'
        + (f" &middot; Match: {_esc(candidate.get('exofop_match'))}" if candidate.get("exofop_match") else "")
        + "</div>"
        if prom
        else '<div class="callout err"><strong>REJECTED</strong> &middot; Reasons: '
        + _esc(", ".join(str(r) for r in (vet.get("failure_reasons") or [])) or novelty)
        + "</div>"
    )

    transit_kpis = [
        ("TIC ID", f"TIC {tic_id}", f"Candidate ID #{candidate.get('id')}"),
        ("Sectors Stitched", sec_str, None),
        ("Orbital Period", _fmt_num(candidate.get("period_days"), 5, " d"), f"T0={_fmt_num(candidate.get('t0_btjd'), 4)} BTJD"),
        ("Transit Depth", _fmt_num(candidate.get("depth_ppm"), 1, " ppm"), f"Dur={_fmt_num(candidate.get('duration_days'), 4)} d"),
        ("SNR / SDE", f"{_fmt_num(candidate.get('snr'), 2)} / {_fmt_num(candidate.get('sde'), 2)}", f"Transits={_esc(candidate.get('n_transits'))}"),
        ("Odd-Even / Sec.", f"{_fmt_num(candidate.get('odd_even_sigma'), 2)}σ / {_fmt_num(candidate.get('secondary_snr'), 2)}σ", None),
        ("LC / TPF Centroid", f"{_fmt_num(candidate.get('centroid_sigma'), 2)}σ / {_fmt_num(pkt.get('tpf_centroid_sigma'), 2)}σ", None),
        ("Implied Radius", f"{_fmt_num(pkt.get('implied_rp_rearth'), 2)} Re", f"{_fmt_num(pkt.get('implied_rp_rjup'), 2)} Rj"),
    ]

    stellar_kpis = [
        ("TESS Mag (Tmag)", _fmt_num(gaia.get("tmag") if gaia.get("tmag") is not None else pkt.get("tmag"), 2), f"Gmag={_fmt_num(gaia.get('gaia_gmag'), 2)}"),
        ("Stellar Radius", _fmt_num(gaia.get("stellar_radius_rsun") if gaia.get("stellar_radius_rsun") is not None else pkt.get("stellar_radius_rsun"), 3, " Rsun"), f"Mass={_fmt_num(gaia.get('stellar_mass_msun'), 2)} Msun"),
        ("Effective Temp", _fmt_int(gaia.get("teff_k")) + " K" if gaia.get("teff_k") else "-", f"logg={_fmt_num(gaia.get('logg'), 2)}"),
        ("Gaia DR3 RUWE", _fmt_num(gaia.get("ruwe") if gaia.get("ruwe") is not None else pkt.get("gaia_ruwe"), 3), f"Dist={_fmt_num(gaia.get('distance_pc'), 1)} pc"),
        ("TIC Contratio", _fmt_num(gaia.get("tic_contratio"), 4), f"Nearby (<60\"): {_esc(gaia.get('n_nearby_stars') if gaia.get('n_nearby_stars') is not None else '-')}"),
        ("RA / Dec", f"{_fmt_num(gaia.get('ra_deg'), 4)}° / {_fmt_num(gaia.get('dec_deg'), 4)}°", str(gaia.get("gaia_dr3_source_id") or "") or None),
    ]

    gate_badges = (
        '<div class="pill-row">'
        f'<span class="badge {"ok" if candidate.get("gate0_pass") else "err"}">Gate 0 (Signal): {"PASS" if candidate.get("gate0_pass") else "FAIL"}</span>'
        f'<span class="badge {"ok" if candidate.get("gate1_pass") else "err"}">Gate 1 (Morphology/EB): {"PASS" if candidate.get("gate1_pass") else "FAIL"}</span>'
        f'<span class="badge {"ok" if candidate.get("gate2_pass") else "err"}">Gate 2 (Centroid/TPF/IR): {"PASS" if candidate.get("gate2_pass") else "FAIL"}</span>'
        + (
            f'<span class="badge {"ok" if lean_cert.get("lean_certified") else "warn"}">Lean 4: '
            f'{"CERTIFIED" if lean_cert.get("lean_certified") else "UNVERIFIED"} ({_esc(lean_cert.get("verification_mode") or "n/a")})</span>'
            if lean_cert
            else ""
        )
        + "</div>"
    )

    parts = [
        '<section class="section"><h2>Vetting Disposition &amp; Gate Verification</h2>',
        status_callout,
        gate_badges,
        _kpi_cards_html(transit_kpis),
        "</section>",
        '<section class="section"><h2>Host Star Properties (TIC &amp; Gaia DR3)</h2>',
        _kpi_cards_html(stellar_kpis),
        "</section>",
    ]

    epochs = _as_list(rob.get("epochs"))
    if epochs:
        ep_rows = []
        for ep in epochs[:40]:
            if not isinstance(ep, Mapping):
                continue
            ep_rows.append(
                "<tr>"
                f"<td class=\"num\">{_esc(ep.get('epoch'))}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('tc_btjd'), 4)}</td>"
                f"<td class=\"num\">{_esc(ep.get('n_in'))} / {_esc(ep.get('n_oot'))}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('depth_ppm'), 1)} &plusmn; {_fmt_num(ep.get('err_ppm'), 1)}</td>"
                f"<td class=\"num\">{_fmt_num(ep.get('snr'), 2)}</td>"
                f"<td>{'YES' if ep.get('near_momentum_dump') else 'No'} ({_fmt_num(ep.get('nearest_momentum_dump_days'), 2)} d)</td>"
                "</tr>"
            )
        parts.append(
            '<section class="section"><h2>Leave-One-Out &amp; Per-Epoch Transit Robustness</h2>'
            f'<p class="report-subtitle">LOO SNR: {_fmt_num(rob.get("leave_one_out_snr"), 2)} &middot; '
            f'Positive Epochs: {_fmt_num(float(rob.get("positive_epoch_fraction") or 0) * 100.0, 0)}% &middot; '
            f'Max/Median Depth Ratio: {_fmt_num(rob.get("max_to_median_depth_ratio"), 2)}</p>'
            "<table><thead><tr><th class=\"num\">Epoch</th><th class=\"num\">Tc (BTJD)</th><th class=\"num\">N_in / N_oot</th>"
            "<th class=\"num\">Depth &plusmn; Err (ppm)</th><th class=\"num\">SNR</th><th>Momentum Dump Proximity</th></tr></thead>"
            f"<tbody>{''.join(ep_rows)}</tbody></table></section>"
        )

    nearby = _as_list(gaia.get("nearby_stars"))
    if nearby:
        nb_rows = []
        for st in nearby[:15]:
            if not isinstance(st, Mapping):
                continue
            can_exp = bool(st.get("can_explain_observed_depth"))
            can_exp_badge = (
                '<span class="badge err">CAN EXPLAIN</span>'
                if can_exp
                else '<span class="badge ok">Ruled out</span>'
            )
            nb_rows.append(
                "<tr>"
                f"<td class=\"mono\">{_esc(st.get('source_id'))}</td>"
                f"<td class=\"num\">{_fmt_num(st.get('sep_arcsec'), 2)}\"</td>"
                f"<td class=\"num\">{_fmt_num(st.get('gmag'), 2)}</td>"
                f"<td class=\"num\">{_fmt_num(st.get('delta_gmag'), 2)}</td>"
                f"<td class=\"num\">{_fmt_num(st.get('ruwe'), 2)}</td>"
                f"<td>{can_exp_badge}</td>"
                "</tr>"
            )
        parts.append(
            '<section class="section"><h2>Gaia DR3 Nearby Blend / Dilution Audit (Top 15 Nearest)</h2>'
            "<table><thead><tr><th>Gaia Source ID</th><th class=\"num\">Sep</th><th class=\"num\">Gmag</th>"
            "<th class=\"num\">&Delta;G</th><th class=\"num\">RUWE</th><th>Depth Dilution</th></tr></thead>"
            f"<tbody>{''.join(nb_rows)}</tbody></table></section>"
        )

    if oos:
        parts.append(
            '<section class="section"><h2>Out-of-Sample Sector Persistence</h2>'
            f'<div class="callout">Status: <strong>{_esc(oos.get("status") or "-")}</strong> &middot; '
            f'OOS Sectors Checked: {_esc(oos.get("oos_sectors_checked") or [])} &middot; '
            f'OOS Transits: {_esc(oos.get("oos_n_transits"))} &middot; OOS SNR: {_fmt_num(oos.get("oos_snr"), 2)}</div></section>'
        )

    return _wrap_print_document(
        title=f"Observatory Audit: {tname} (TIC {tic_id})",
        kicker="ACDSO Exoplanet Candidate Observatory Dossier",
        subtitle=f"Discovered: {candidate.get('discovered_at') or '-'} · Engine: {pkt.get('source_engine') or 'acdso.astro'}",
        body_html="\n".join(parts),
        meta_lines=[f"Candidate ID: #{candidate.get('id')}", f"Status: {novelty}"],
        autoprint=autoprint,
    )


def render_printable_minerva_report(
    milestones: Sequence[Mapping[str, Any]],
    queue_counts: Mapping[str, Any],
    strategic_focus: Any,
    physics_reports: Sequence[Mapping[str, Any]],
    *,
    autoprint: bool = False,
) -> str:
    """Render the MINERvA HEP Track, Milestones & Available Physics Reports sheet."""
    focus_map = strategic_focus if isinstance(strategic_focus, Mapping) else {}
    kpis = [
        ("Completed Subruns", _fmt_int(queue_counts.get("completed") or 0), None),
        ("Queued Subruns", _fmt_int(queue_counts.get("queued") or 0), None),
        ("Milestones Recorded", _fmt_int(len(milestones)), None),
        ("Strategic Playlist", str(focus_map.get("playlist") or "-"), str(focus_map.get("focus") or "") or None),
        ("Physics Reports on Disk", _fmt_int(len(physics_reports)), "Under reports/"),
    ]
    ms_rows = []
    for m in milestones:
        subruns = f"{m.get('data_subruns') or 0} / {m.get('mc_subruns') or 0}"
        blind = "Unblinded" if m.get("unblinded") else "Blinded (Fail-Closed)"
        ts = str(m.get("recorded_at") or m.get("created_at") or "-").replace("T", " ")[:19]
        ms_rows.append(
            "<tr>"
            f"<td><strong>{_esc(m.get('playlist') or m.get('run_id') or '-')}</strong></td>"
            f"<td class=\"num\">{_esc(subruns)}</td>"
            f"<td class=\"num\">{_fmt_int(m.get('w_window_events'))}</td>"
            f"<td><span class=\"badge {'warn' if m.get('unblinded') else 'ok'}\">{_esc(blind)}</span></td>"
            f"<td class=\"mono\">{_esc(ts)}</td>"
            "</tr>"
        )
    rep_rows = []
    for r in physics_reports[:40]:
        rp = str(r.get("path") or "")
        rep_rows.append(
            "<tr>"
            f"<td class=\"mono\">{_esc(rp)}</td>"
            f"<td>{_esc(r.get('kind') or '-')}</td>"
            f"<td class=\"num\">{_fmt_num((float(r.get('size') or 0) / 1024.0), 1, ' KB')}</td>"
            f'<td class="no-print"><a href="/api/print/artifact?path={quote(rp, safe="")}" target="_blank">Open Printable Report</a></td>'
            "</tr>"
        )
    body_html = (
        '<section class="section"><h2>MINERvA HEP Status Summary</h2>'
        + _kpi_cards_html(kpis)
        + "</section>"
        + '<section class="section"><h2>MINERvA Milestones Ledger</h2>'
        + "<table><thead><tr><th>Playlist</th><th class=\"num\">Subruns (Data/MC)</th>"
        + "<th class=\"num\">W [1.4, 1.8) Events</th><th>Blinding State</th><th>Recorded (UTC)</th></tr></thead><tbody>"
        + ("".join(ms_rows) or '<tr><td colspan="5">No MINERvA milestones recorded in local blackboard yet.</td></tr>')
        + "</tbody></table></section>"
        + '<section class="section"><h2>Generated Physics &amp; MINERvA Reports</h2>'
        + "<table><thead><tr><th>Report Path</th><th>Type</th><th class=\"num\">Size</th><th class=\"no-print\">Action</th></tr></thead><tbody>"
        + ("".join(rep_rows) or '<tr><td colspan="4">No physics/MINERvA artifacts found under reports/ yet.</td></tr>')
        + "</tbody></table></section>"
    )
    return _wrap_print_document(
        title="MINERvA HEP Track & Physics Reports Summary",
        kicker="ACDSO High-Energy Physics Observatory",
        subtitle="Neutrino-Nucleus Higher-Order Resonance Regime (1.4 <= W < 1.8 GeV) · Wiener-SVD & Blinded Gates",
        body_html=body_html,
        meta_lines=[f"Milestones: {len(milestones)}", f"Artifacts: {len(physics_reports)}"],
        autoprint=autoprint,
    )


def render_printable_swarm_report(
    status_payload: Mapping[str, Any],
    *,
    autoprint: bool = False,
) -> str:
    """Render the 24/7 Planet Hunter & Observatory Swarm Executive Report."""
    daemon = _as_map(status_payload.get("daemon"))
    d_state = _as_map(daemon.get("state"))
    bb = _as_map(status_payload.get("blackboard"))
    astro = _as_map(bb.get("astro_summary"))
    queues = _as_map(bb.get("queues"))
    astro_q = _as_map(queues.get("astro"))
    kv = _as_map(bb.get("kv")) or _as_map(bb.get("kv_state"))
    disk = _as_map(kv.get("sentinel_disk_status"))
    canary = _as_map(status_payload.get("canary"))
    sync = _as_map(status_payload.get("findings_sync"))
    lean = _as_map(status_payload.get("lean_astro_certifier"))
    latest_prom = _as_list(status_payload.get("latest_promoted"))
    heartbeats = _as_list(bb.get("heartbeats"))

    kpis = [
        ("24/7 Daemon", f"LIVE (PID {daemon.get('pid')})" if daemon.get("running") else "STOPPED", f"Cycles: {d_state.get('cycles_completed', 0)}"),
        ("Stars Audited", _fmt_int(astro.get("candidates_audited") or 0), f"Next Sector: {astro.get('next_tess_sector', '?')}"),
        ("Promoted Planets", _fmt_int(astro.get("candidates_promoted") or 0), f"Novel: {astro.get('novel_promoted', 0)}"),
        ("Astro Queue", _fmt_int(astro_q.get("queued") or 0), f"Completed: {astro_q.get('completed', 0)}"),
        ("Disk Headroom", _fmt_num(disk.get("free_disk_gb"), 1, " GB"), None),
        ("Lean 4 Certifier", "CERTIFIED" if (lean.get("fresh") and lean.get("binary_available")) else ("MIRROR" if lean.get("blocked_by_os_policy") else "READY/UNBUILT"), str(lean.get("pinned_toolchain") or "") or None),
    ]

    prom_rows = "".join(
        "<tr class=\"row-promoted\">"
        f"<td class=\"mono\"><strong>{_esc(p.get('tic_id'))}</strong></td>"
        f"<td>{_esc(p.get('target_name') or '-')}</td>"
        f"<td class=\"num\">{_fmt_num(p.get('period_days'), 4)}</td>"
        f"<td class=\"num\">{_fmt_num(p.get('depth_ppm'), 0)}</td>"
        f"<td class=\"num\">{_fmt_num(p.get('snr'), 1)}</td>"
        f"<td><span class=\"badge ok\">{_esc(p.get('novelty_status') or 'PROMOTED')}</span></td>"
        "</tr>"
        for p in latest_prom
        if isinstance(p, Mapping)
    )

    canary_cases = _as_list(canary.get("cases"))
    canary_html = (
        f'<div class="callout {"ok" if canary.get("all_passed") else "warn"}">'
        f"<strong>Canary Calibration:</strong> {canary.get('passed_cases', 0)}/{canary.get('total_cases', 0)} passed "
        f"&middot; TPR {round(float(canary.get('true_positive_rate') or 0) * 100)}% "
        f"&middot; FPR {round(float(canary.get('false_positive_rate') or 0) * 100)}% "
        f"&middot; Timestamp: {_esc(canary.get('timestamp_utc') or '-')}"
        "</div>"
        + (
            '<div class="pill-row">'
            + "".join(
                f'<span class="badge {"ok" if cs.get("case_passed") else "err"}">'
                f'{_esc(cs.get("case_id"))}: {"PASS" if cs.get("case_passed") else "FAIL"}</span>'
                for cs in canary_cases
                if isinstance(cs, Mapping)
            )
            + "</div>"
            if canary_cases
            else ""
        )
        if canary
        else '<p class="report-subtitle">No synthetic canary run recorded yet.</p>'
    )

    hb_rows = "".join(
        "<tr>"
        f"<td><strong>{_esc(h.get('agent_name'))}</strong></td>"
        f"<td>{_esc(h.get('status'))}</td>"
        f"<td class=\"num\">{_esc(h.get('cycle_count'))}</td>"
        f"<td class=\"num\">{_esc(h.get('items_processed'))}</td>"
        f"<td class=\"mono\">{_esc(str(h.get('updated_at') or '-').replace('T', ' ')[:19])}</td>"
        f"<td>{_esc(h.get('last_error') or '-')}</td>"
        "</tr>"
        for h in heartbeats
        if isinstance(h, Mapping)
    )

    sync_html = (
        '<div class="callout ok">'
        f"<strong>Multi-PC Fleet Sync:</strong> Node <code>{_esc(sync.get('node_id') or '-')}</code> &middot; "
        f"Last Sync: {_esc(sync.get('synced_at_utc') or '-')} &middot; "
        f"Commit: <code>{_esc(str(sync.get('commit_sha') or '-')[:7])}</code>"
        "</div>"
        if sync
        else '<p class="report-subtitle">No fleet sync recorded yet.</p>'
    )

    body_html = (
        '<section class="section"><h2>Observatory Executive KPIs</h2>'
        + _kpi_cards_html(kpis)
        + "</section>"
        + '<section class="section"><h2>Latest Promoted Exoplanet Discoveries</h2>'
        + "<table><thead><tr><th>TIC ID</th><th>Target</th><th class=\"num\">Period (d)</th>"
        + "<th class=\"num\">Depth (ppm)</th><th class=\"num\">SNR</th><th>Status</th></tr></thead><tbody>"
        + (prom_rows or '<tr><td colspan="6">No promoted candidates recorded yet.</td></tr>')
        + "</tbody></table></section>"
        + '<section class="section"><h2>Synthetic Canary Calibration &amp; Multi-PC Fleet Sync</h2>'
        + canary_html
        + sync_html
        + "</section>"
        + '<section class="section"><h2>Swarm Agent Heartbeats</h2>'
        + "<table><thead><tr><th>Agent</th><th>Status</th><th class=\"num\">Cycles</th>"
        + "<th class=\"num\">Items</th><th>Updated (UTC)</th><th>Last Error</th></tr></thead><tbody>"
        + (hb_rows or '<tr><td colspan="6">No agent heartbeats recorded yet.</td></tr>')
        + "</tbody></table></section>"
    )
    return _wrap_print_document(
        title="24/7 Planet Hunter & Observatory Swarm Report",
        kicker="ACDSO Autonomous Discovery Swarm",
        subtitle=f"Archive Root: {status_payload.get('local_root') or '-'}",
        body_html=body_html,
        meta_lines=[
            f"Audited: {astro.get('candidates_audited', 0)}",
            f"Promoted: {astro.get('candidates_promoted', 0)}",
        ],
        autoprint=autoprint,
    )


def render_printable_fusion_report(
    ollama: Mapping[str, Any],
    briefing: Any,
    *,
    autoprint: bool = False,
) -> str:
    """Render Local AI Fusion & Ollama Scientific Briefing for printing."""
    models = _as_list(ollama.get("models"))
    model_names = [
        (m if isinstance(m, str) else str(m.get("name") or m.get("model") or ""))
        for m in models
        if isinstance(m, (str, Mapping))
    ]
    kpis = [
        ("Ollama Status", "REACHABLE" if ollama.get("reachable") else "OFFLINE", None),
        ("Selected Model", str(ollama.get("selected_model") or "-"), None),
        ("Installed Models", str(len(model_names)), None),
        ("Free RAM", _fmt_num(ollama.get("free_ram_gb"), 1, " GB"), None),
        ("Free VRAM", _fmt_num(ollama.get("free_vram_mb"), 0, " MB"), None),
    ]
    brief_html = '<p class="report-subtitle">No strategic scientific briefing recorded yet.</p>'
    if isinstance(briefing, Mapping):
        fo_raw = briefing.get("fusion_output")
        fo = _as_map(fo_raw) if isinstance(fo_raw, Mapping) else _as_map(briefing)
        plain = fo.get("plain_language_briefing") or briefing.get("plain_language_briefing")
        questions = fo.get("next_questions") or fo.get("scientific_questions") or []
        parts_b: list[str] = []
        if plain:
            parts_b.append(f'<div class="callout">{_esc(plain)}</div>')
        if isinstance(questions, list) and questions:
            q_items = []
            for q in questions[:15]:
                if isinstance(q, Mapping):
                    q_items.append(f"<li><strong>{_esc(q.get('question') or q.get('title') or q)}</strong>" + (f" — {_esc(q.get('rationale'))}" if q.get("rationale") else "") + "</li>")
                else:
                    q_items.append(f"<li>{_esc(q)}</li>")
            parts_b.append("<h3>Proposed Next Scientific Questions</h3><ul>" + "".join(q_items) + "</ul>")
        if not parts_b:
            parts_b.append(f"<pre>{_esc(json.dumps(briefing, indent=2, default=str)[:8000])}</pre>")
        brief_html = "\n".join(parts_b)

    models_html = (
        '<div class="pill-row">' + "".join(f'<span class="badge">{_esc(m)}</span>' for m in model_names[:40]) + "</div>"
        if model_names
        else '<p class="report-subtitle">No local models listed.</p>'
    )
    body_html = (
        '<section class="section"><h2>Local Ollama Runtime Telemetry</h2>'
        + _kpi_cards_html(kpis)
        + models_html
        + "</section>"
        + '<section class="section"><h2>Latest Local AI Scientific Briefing</h2>'
        + brief_html
        + "</section>"
    )
    return _wrap_print_document(
        title="Local AI Fusion & Scientific Briefing",
        kicker="ACDSO Local Multi-Model Fusion",
        subtitle="Zero-cloud local Ollama consensus briefing & runtime sizing telemetry",
        body_html=body_html,
        meta_lines=[f"Models: {len(model_names)}"],
        autoprint=autoprint,
    )


def _render_autoresearch_svg(trials: Sequence[Mapping[str, Any]], metric_name: str) -> str:
    pts = []
    for idx, t in enumerate(trials):
        m = t.get("metric")
        if isinstance(m, (int, float)) and math.isfinite(m):
            pts.append((idx, float(m), str(t.get("status") or "")))
    if len(pts) < 2:
        return ""
    w, h, pad_l, pad_r, pad_t, pad_b = 760, 210, 66, 20, 18, 28
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    vals = [p[1] for p in pts]
    min_v, max_v = min(vals), max(vals)
    if max_v == min_v:
        max_v += 0.1
        min_v -= 0.1

    def x_at(i: int) -> float:
        return pad_l + (i / max(1, len(pts) - 1)) * pw

    def y_at(v: float) -> float:
        return pad_t + (1.0 - (v - min_v) / (max_v - min_v)) * ph

    poly = " ".join(f"{x_at(i):.1f},{y_at(v):.1f}" for i, (_, v, _) in enumerate(pts))
    dots = "".join(
        f'<circle cx="{x_at(i):.1f}" cy="{y_at(v):.1f}" r="4.2" fill="{"#16a34a" if st in ("baseline", "keep") else "#94a3b8"}" stroke="#fff" stroke-width="1"/>'
        for i, (_, v, st) in enumerate(pts)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;max-width:760px;height:auto;border:1px solid #cbd5e1;border-radius:6px;background:#fff">'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{w - pad_r}" y2="{pad_t}" stroke="#e2e8f0" stroke-dasharray="3,3"/>'
        f'<line x1="{pad_l}" y1="{pad_t + ph}" x2="{w - pad_r}" y2="{pad_t + ph}" stroke="#94a3b8"/>'
        f'<text x="{pad_l - 6}" y="{pad_t + 4}" fill="#475569" font-size="10" text-anchor="end">{max_v:.4f}</text>'
        f'<text x="{pad_l - 6}" y="{pad_t + ph + 4}" fill="#475569" font-size="10" text-anchor="end">{min_v:.4f}</text>'
        f'<text x="{pad_l + pw / 2:.1f}" y="{h - 7}" fill="#475569" font-size="10" text-anchor="middle">Trial Progression ({_esc(metric_name or "metric")})</text>'
        f'<polyline fill="none" stroke="#0284c7" stroke-width="2" points="{poly}"/>'
        f"{dots}</svg>"
    )


def render_printable_autoresearch_report(
    session: Mapping[str, Any] | None,
    trials: Sequence[Mapping[str, Any]],
    *,
    session_id: str,
    autoprint: bool = False,
) -> str:
    """Render an Autoresearch Ratchet session report with stepped chart & results.tsv ledger."""
    s = session or {}
    kpis = [
        ("Session ID", session_id, None),
        ("Domain", str(s.get("domain") or "-"), None),
        ("Ratchet Mode", str(s.get("ratchet_mode") or "-"), None),
        ("Best Metric", _fmt_num(s.get("best_metric"), 5), str(s.get("metric_name") or "") or None),
        ("Trials / Keeps", f"{s.get('trials_completed', len(trials))} / {s.get('keeps_count', 0)}", None),
        ("Status", str(s.get("status") or "-"), None),
    ]
    svg_html = _render_autoresearch_svg(trials, str(s.get("metric_name") or "metric"))
    t_rows = []
    for t in trials:
        st = str(t.get("status") or "-")
        b_cls = "ok" if st in ("baseline", "keep") else "err"
        t_rows.append(
            "<tr>"
            f"<td class=\"num\"><strong>{_esc(t.get('trial_id'))}</strong></td>"
            f'<td><span class="badge {b_cls}">{_esc(st)}</span></td>'
            f"<td class=\"num\">{_fmt_num(t.get('metric'), 5)}</td>"
            f"<td class=\"num\">{_fmt_num(t.get('train_time_s'), 3)}</td>"
            f"<td class=\"num\">{_fmt_num(t.get('peak_mem_mb'), 1)}</td>"
            f"<td>{_esc(t.get('proposer_backend') or '-')}</td>"
            f"<td>{_esc(t.get('description') or t.get('error') or '-')}</td>"
            "</tr>"
        )
    body_html = (
        '<section class="section"><h2>Autoresearch Session Summary</h2>'
        + _kpi_cards_html(kpis)
        + (f'<div style="margin:12px 0">{svg_html}</div>' if svg_html else "")
        + "</section>"
        + '<section class="section"><h2>Trial Ledger (<code>results.tsv</code>)</h2>'
        + "<table><thead><tr><th class=\"num\">#</th><th>Status</th><th class=\"num\">Metric</th>"
        + "<th class=\"num\">Time (s)</th><th class=\"num\">Mem (MB)</th><th>Proposer</th><th>Description</th></tr></thead><tbody>"
        + ("".join(t_rows) or '<tr><td colspan="7">No trials recorded for this session yet.</td></tr>')
        + "</tbody></table></section>"
    )
    return _wrap_print_document(
        title=f"Autoresearch Session: {session_id}",
        kicker="ACDSO Formally Verified Autoresearch Ratchet",
        subtitle=f"Domain: {s.get('domain') or '-'} · Ratchet: {s.get('ratchet_mode') or '-'}",
        body_html=body_html,
        meta_lines=[f"Trials: {len(trials)}", f"Keeps: {s.get('keeps_count', 0)}"],
        autoprint=autoprint,
    )


def render_printable_comparison_report(
    comparison: Mapping[str, Any],
    *,
    autoprint: bool = False,
) -> str:
    """Render a side-by-side Experiment Run Comparison report for printing."""
    reports = _as_list(comparison.get("reports"))
    first_rep = _as_map(reports[0]) if reports else {}
    baseline = str(comparison.get("baseline") or first_rep.get("path") or "-")
    rows_html: list[str] = []
    for idx, item in enumerate(reports):
        if not isinstance(item, Mapping):
            continue
        deltas = _as_map(item.get("deltas"))
        d_metric = deltas.get("metric")
        d_str = "baseline" if idx == 0 else (f"{float(d_metric):+.5f}" if isinstance(d_metric, (int, float)) and math.isfinite(d_metric) else "-")
        rows_html.append(
            "<tr>"
            f"<td class=\"mono\"><strong>{_esc(item.get('path'))}</strong></td>"
            f"<td>{_esc(item.get('task') or '-')}</td>"
            f"<td>{_esc(item.get('selected_model') or '-')}</td>"
            f"<td class=\"num\">{_fmt_num(item.get('metric'), 5)}</td>"
            f"<td class=\"num\">{_esc(d_str)}</td>"
            f"<td class=\"num\">{_fmt_num(item.get('train_time_s'), 2)}</td>"
            f"<td class=\"num\">{_fmt_num(item.get('peak_mem_mb'), 1)}</td>"
            f"<td class=\"num\">{_fmt_num(item.get('risk_penalty'), 3)}</td>"
            f"<td class=\"num\">{_fmt_int(item.get('pareto_count'))} / {_fmt_int(item.get('candidates_count'))}</td>"
            "</tr>"
        )
    body_html = (
        '<section class="section"><h2>Side-by-Side Experiment Comparison</h2>'
        f'<div class="callout">Baseline Run: <code>{_esc(baseline)}</code> &middot; Runs Compared: {len(reports)}</div>'
        "<table><thead><tr>"
        "<th>Report File</th><th>Task</th><th>Selected Model</th><th class=\"num\">Primary Score</th>"
        "<th class=\"num\">&Delta; Score</th><th class=\"num\">Train (s)</th><th class=\"num\">Mem (MB)</th>"
        "<th class=\"num\">Risk</th><th class=\"num\">Pareto / Cands</th>"
        "</tr></thead><tbody>"
        + ("".join(rows_html) or '<tr><td colspan="9">No runs compared.</td></tr>')
        + "</tbody></table></section>"
    )
    return _wrap_print_document(
        title="Experiment Run Comparison",
        kicker="ACDSO Multi-Run Benchmark Comparison",
        subtitle=f"Comparing {len(reports)} experiment reports against baseline {baseline}",
        body_html=body_html,
        meta_lines=[f"Runs: {len(reports)}"],
        landscape=True,
        autoprint=autoprint,
    )


def _extract_document_body(full_html: str) -> str:
    """Extract the inner report body between ``</header>`` and ``<footer class=\"report-footer\">``."""
    start_tag = "</header>"
    end_tag = '<footer class="report-footer">'
    s_idx = full_html.find(start_tag)
    e_idx = full_html.find(end_tag)
    if s_idx != -1 and e_idx != -1 and e_idx > s_idx:
        return full_html[s_idx + len(start_tag) : e_idx].strip()
    return full_html


def _chapter_block(
    *,
    chapter_id: str,
    number: str,
    kicker: str,
    title: str,
    subtitle: str,
    inner_html: str,
) -> str:
    return (
        f'<div id="{_esc(chapter_id)}" class="chapter-break">'
        '<div class="chapter-banner">'
        f'<div class="chapter-kicker">Chapter {_esc(number)} &middot; {_esc(kicker)}</div>'
        f"<h2>{_esc(title)}</h2>"
        f"<p>{_esc(subtitle)}</p>"
        "</div>"
        f"{inner_html}"
        "</div>"
    )


def render_printable_all_reports(
    *,
    swarm_status: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    promoted_dossiers: Sequence[Mapping[str, Any]],
    minerva_milestones: Sequence[Mapping[str, Any]],
    minerva_queue: Mapping[str, Any],
    minerva_focus: Any,
    physics_reports: Sequence[Mapping[str, Any]],
    workbench_reports: Sequence[Mapping[str, Any]],
    autoresearch_sessions: Sequence[Mapping[str, Any]],
    ollama: Mapping[str, Any],
    briefing: Any,
    filter_label: str = "all",
    autoprint: bool = False,
) -> str:
    """Render one unified, page-broken compendium covering ALL 5 ACDSO Physics & Observatory menus."""
    bb = _as_map(swarm_status.get("blackboard"))
    astro = _as_map(bb.get("astro_summary"))
    daemon = _as_map(swarm_status.get("daemon"))
    models_list = _as_list(ollama.get("models"))

    n_audited = int(astro.get("candidates_audited") or 0)
    n_prom = int(astro.get("candidates_promoted") or 0)
    n_novel = int(astro.get("novel_promoted") or 0)
    daemon_lbl = f"LIVE (PID {daemon.get('pid')})" if daemon.get("running") else "STOPPED"

    summary_kpis = [
        ("24/7 Observatory", daemon_lbl, f"Archive: {swarm_status.get('local_root') or '-'}"),
        ("Stars Audited", _fmt_int(n_audited), f"Next Sector: {astro.get('next_tess_sector', '?')}"),
        ("Promoted Planets", _fmt_int(n_prom), f"Novel: {n_novel} · Dossiers: {len(promoted_dossiers)}"),
        ("MINERvA Milestones", _fmt_int(len(minerva_milestones)), f"Physics Files: {len(physics_reports)}"),
        ("Workbench Reports", _fmt_int(len(workbench_reports)), "Rendered Full Summaries"),
        ("Autoresearch Sessions", _fmt_int(len(autoresearch_sessions)), f"Local AI Models: {len(models_list)}"),
    ]

    toc_entries = [
        ("ch-swarm", "1. 24/7 Planet Hunter & Swarm", f"Daemon {daemon_lbl} · {n_audited:,} stars audited · canary & fleet sync"),
        ("ch-candidates", "2. Exoplanet Candidates Catalog", f"{len(candidates)} catalog rows ({n_prom} promoted, {n_novel} novel)"),
        ("ch-dossiers", "3. Promoted Exoplanet Deep-Vet Dossiers", f"{len(promoted_dossiers)} full Gate 0–2, Lean 4 & Gaia DR3 dossiers"),
        ("ch-minerva", "4. MINERvA HEP Track & Physics Index", f"{len(minerva_milestones)} milestones · {len(physics_reports)} physics/HEP artifacts"),
        ("ch-workbench", "5. AutoML & Physics Workbench Reports", f"{len(workbench_reports)} structured JSON physics/AutoML summaries"),
        ("ch-autoresearch", "6. Autoresearch Ratchet Sessions", f"{len(autoresearch_sessions)} formal ratchet sessions & trial ledgers"),
        ("ch-fusion", "7. Local Multi-Model AI Fusion", f"Ollama {'REACHABLE' if ollama.get('reachable') else 'OFFLINE'} · {len(models_list)} local models"),
    ]
    toc_html = (
        '<section class="section"><h2>Compendium Overview &amp; Table of Contents</h2>'
        + _kpi_cards_html(summary_kpis)
        + '<div class="toc-grid">'
        + "".join(
            f'<a class="toc-card" href="#{_esc(cid)}"><strong>{_esc(lbl)}</strong><span>{_esc(desc)}</span></a>'
            for cid, lbl, desc in toc_entries
        )
        + "</div></section>"
    )

    # Chapter 1: 24/7 Swarm Observatory
    ch1_body = _extract_document_body(render_printable_swarm_report(swarm_status, autoprint=False))
    ch1_html = _chapter_block(
        chapter_id="ch-swarm",
        number="1",
        kicker="24/7 Planet Hunter & Observatory Swarm",
        title="Autonomous Discovery Swarm Executive Status",
        subtitle=f"Archive Root: {swarm_status.get('local_root') or '-'} · Synthetic Canary & Multi-PC Fleet Sync",
        inner_html=ch1_body,
    )

    # Chapter 2: Audited Exoplanet Candidates Table
    ch2_body = _extract_document_body(
        render_printable_candidates_table(candidates, filter_label=filter_label, autoprint=False)
    )
    ch2_html = _chapter_block(
        chapter_id="ch-candidates",
        number="2",
        kicker="TESS Exoplanet Observatory",
        title="Audited Exoplanet Candidates Catalog",
        subtitle=f"Filter: {filter_label} · {len(candidates)} candidate rows",
        inner_html=ch2_body,
    )

    # Chapter 3: Promoted Candidate Deep-Vet Dossiers
    if promoted_dossiers:
        dossier_blocks: list[str] = []
        for idx, cand in enumerate(promoted_dossiers, start=1):
            d_body = _extract_document_body(render_printable_candidate_audit(cand, autoprint=False))
            d_tname = str(cand.get("target_name") or f"TIC {cand.get('tic_id')}")
            d_tic = cand.get("tic_id")
            d_nov = str(cand.get("novelty_status") or "PROMOTED")
            dossier_blocks.append(
                _chapter_block(
                    chapter_id=f"ch-dossier-{idx}",
                    number=f"3.{idx}",
                    kicker="Promoted Candidate Deep-Vet Dossier",
                    title=f"{d_tname} (TIC {d_tic})",
                    subtitle=f"Candidate #{cand.get('id')} · Status: {d_nov} · Discovered: {cand.get('discovered_at') or '-'}",
                    inner_html=d_body,
                )
            )
        ch3_html = (
            '<div id="ch-dossiers">'
            + "\n".join(dossier_blocks)
            + "</div>"
        )
    else:
        ch3_html = _chapter_block(
            chapter_id="ch-dossiers",
            number="3",
            kicker="Promoted Candidate Deep-Vet Dossiers",
            title="Promoted Exoplanet Observatory Dossiers",
            subtitle="Detailed Gate 0–2, Lean 4 certificate, Gaia DR3 & TPF dossiers",
            inner_html='<section class="section"><div class="callout">No promoted exoplanet candidates are currently stored in the local blackboard.</div></section>',
        )

    # Chapter 4: MINERvA HEP Track & Physics Reports Index
    ch4_body = _extract_document_body(
        render_printable_minerva_report(
            minerva_milestones,
            minerva_queue,
            minerva_focus,
            physics_reports,
            autoprint=False,
        )
    )
    ch4_html = _chapter_block(
        chapter_id="ch-minerva",
        number="4",
        kicker="MINERvA High-Energy Physics Observatory",
        title="MINERvA HEP Track, Milestones & Physics Artifacts",
        subtitle="Higher-Order Resonance Regime (1.4 <= W < 1.8 GeV) · Wiener-SVD Unfolding & Blinded Gates",
        inner_html=ch4_body,
    )

    # Chapter 5: AutoML & Physics Workbench Structured Reports
    if workbench_reports:
        wb_blocks: list[str] = []
        for idx, item in enumerate(workbench_reports, start=1):
            rp = str(item.get("path") or f"report_{idx}.json")
            kicker_lbl = str(item.get("kicker") or "ACDSO Report")
            inner_b = str(item.get("body_html") or "")
            wb_blocks.append(
                _chapter_block(
                    chapter_id=f"ch-wb-{idx}",
                    number=f"5.{idx}",
                    kicker=kicker_lbl,
                    title=Path(rp).name,
                    subtitle=f"Source: reports/{rp}",
                    inner_html=inner_b,
                )
            )
        ch5_html = '<div id="ch-workbench">' + "\n".join(wb_blocks) + "</div>"
    else:
        ch5_html = _chapter_block(
            chapter_id="ch-workbench",
            number="5",
            kicker="AutoML & Physics Workbench",
            title="AutoML & Physics Workbench Reports",
            subtitle="Structured summaries of recent JSON reports under reports/",
            inner_html='<section class="section"><div class="callout">No JSON AutoML or Physics summary reports found under <code>reports/</code> yet.</div></section>',
        )

    # Chapter 6: Autoresearch Ratchet Sessions
    if autoresearch_sessions:
        ar_blocks: list[str] = []
        for idx, item in enumerate(autoresearch_sessions, start=1):
            sess_obj = _as_map(item.get("session"))
            trials_seq = [t for t in _as_list(item.get("trials")) if isinstance(t, Mapping)]
            sid = str(sess_obj.get("session_id") or item.get("session_id") or f"session_{idx}")
            ar_body = _extract_document_body(
                render_printable_autoresearch_report(sess_obj, trials_seq, session_id=sid, autoprint=False)
            )
            ar_blocks.append(
                _chapter_block(
                    chapter_id=f"ch-ar-{idx}",
                    number=f"6.{idx}",
                    kicker="Formally Verified Autoresearch Ratchet",
                    title=f"Autoresearch Session: {sid}",
                    subtitle=f"Domain: {sess_obj.get('domain') or '-'} · Ratchet: {sess_obj.get('ratchet_mode') or '-'}",
                    inner_html=ar_body,
                )
            )
        ch6_html = '<div id="ch-autoresearch">' + "\n".join(ar_blocks) + "</div>"
    else:
        ch6_html = _chapter_block(
            chapter_id="ch-autoresearch",
            number="6",
            kicker="Formally Verified Autoresearch Ratchet",
            title="Autoresearch Ratchet Sessions",
            subtitle="Bounded OS-contained trial ledgers & Pareto incumbent curves",
            inner_html='<section class="section"><div class="callout">No Autoresearch Ratchet sessions recorded in the local blackboard yet.</div></section>',
        )

    # Chapter 7: Local Multi-Model AI Fusion & Scientific Briefing
    ch7_body = _extract_document_body(render_printable_fusion_report(ollama, briefing, autoprint=False))
    ch7_html = _chapter_block(
        chapter_id="ch-fusion",
        number="7",
        kicker="Local Multi-Model AI Fusion",
        title="Local Ollama Telemetry & Strategic Scientific Briefing",
        subtitle="Zero-cloud local consensus deliberation & dynamic runtime sizing",
        inner_html=ch7_body,
    )

    all_body = "\n".join([toc_html, ch1_html, ch2_html, ch3_html, ch4_html, ch5_html, ch6_html, ch7_html])
    return _wrap_print_document(
        title="Complete ACDSO Physics & Observatory Compendium",
        kicker="ACDSO All-Menus Master Publication Report",
        subtitle="Unified printable edition covering Swarm Observatory, Exoplanet Catalog & Deep-Vet Dossiers, MINERvA HEP, AutoML/Physics Reports, Autoresearch Ratchet & Local AI Fusion",
        body_html=all_body,
        meta_lines=[
            "Chapters: 7 (All Menus)",
            f"Audited: {n_audited:,} · Promoted: {n_prom}",
            f"Reports Included: {len(workbench_reports)} · Dossiers: {len(promoted_dossiers)}",
        ],
        landscape=True,
        autoprint=autoprint,
    )

