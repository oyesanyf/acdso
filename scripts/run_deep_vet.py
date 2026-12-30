#!/usr/bin/env python3
"""Run full multi-sector observatory deep-vetting on any TESS TIC star.

Streams structured ``[ACDSO_PROGRESS]`` lines for live WebUI/CLI progress bars
and writes a complete JSON audit report into ``--output`` (default: ``reports/``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _emit_progress(phase: int, total: int, name: str, status: str, detail: str = "") -> None:
    payload = {
        "phase": phase,
        "total": total,
        "name": name,
        "status": status,
        "detail": detail,
    }
    sys.stdout.write(f"[ACDSO_PROGRESS] {json.dumps(payload, ensure_ascii=False)}\n")
    sys.stdout.flush()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Deep-vet a TESS TIC star across multi-sector SPOC lightcurves, Gaia DR3, TPF centroids, and Gate 2 injection-recovery."
    )
    parser.add_argument("--tic-id", type=int, required=True, help="TESS Input Catalog (TIC) integer ID.")
    parser.add_argument(
        "--max-sectors",
        type=int,
        default=6,
        help="Maximum number of SPOC sectors to stitch (1..24, default: 6).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(r"C:\dataset\acdso_24x7\fits_cache"),
        help="Local FITS/TPF cache directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to reports/deep_vet_tic_<id>_<ts>.json).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    tic_id = int(args.tic_id)
    if tic_id <= 0:
        sys.stderr.write("Error: --tic-id must be a positive integer.\n")
        return 2
    max_sectors = max(1, min(24, int(args.max_sectors)))
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    _emit_progress(1, 3, "Deep-Vetting Init", "running", f"TIC {tic_id} (up to {max_sectors} SPOC sectors)")
    from acdso.astro.deep_vetting import run_deep_vetting_suite

    t0 = time.monotonic()
    _emit_progress(2, 3, "Multi-Sector Observatory Audit", "running", "Fetching MAST lightcurves, Gaia DR3, TPF, Gate 2...")
    result: dict[str, Any] = run_deep_vetting_suite(
        tic_id,
        cache_dir=cache_dir,
        max_sectors=max_sectors,
    )
    elapsed = round(time.monotonic() - t0, 2)

    if args.output is not None:
        out_path = Path(args.output)
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_dir = _REPO_ROOT / "reports"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"deep_vet_tic_{tic_id}_{ts}.json"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")

    disp = str(result.get("disposition") or "UNKNOWN")
    _emit_progress(3, 3, "Deep-Vetting Complete", "done", f"TIC {tic_id} -> {disp} ({elapsed:.1f}s)")

    summary = {
        "tic_id": tic_id,
        "disposition": disp,
        "elapsed_sec": elapsed,
        "output_json": str(out_path),
        "sectors_stitched": result.get("sectors_stitched"),
        "primary_candidate": result.get("primary_candidate"),
        "catalog_status": result.get("catalog_status"),
        "gaia_ruwe": result.get("gaia_ruwe"),
        "trapezoid_morphology": result.get("trapezoid_morphology"),
        "transit_robustness": result.get("transit_robustness"),
        "out_of_sample_persistence": result.get("out_of_sample_persistence"),
        "tpf_centroid": result.get("tpf_centroid"),
        "gate2_injection": result.get("gate2_injection"),
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
