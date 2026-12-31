#!/usr/bin/env python3
"""Run ACDSO's quarantined Positive + Negative Synthetic Canary Calibration Suite.

Executes all 8 synthetic TESS-style controls (3 positive planetary transits
including a shallow USP rocky planet + 5 adversarial false-positive controls)
through the real ``acdso.astro`` + ``vet_transit_candidate_fail_closed``
pipeline, writes a quarantined JSON report under ``<local_root>/canary_calibration/``,
and updates ``sentinel_canary_status`` in the swarm blackboard without ever
touching the real ``astro_candidates`` discovery table.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"


def _has_canary_pkg() -> bool:
    try:
        spec = importlib.util.find_spec("acdso.astro.canary")
    except (ModuleNotFoundError, ValueError):
        return False
    return spec is not None


if not _has_canary_pkg() and _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acdso.astro.canary import run_synthetic_canary_calibration  # noqa: E402
from acdso.swarm.blackboard import (  # noqa: E402
    DEFAULT_LOCAL_SWARM_ROOT,
    SwarmBlackboard,
    strict_json_dumps,
)


def _emit_progress(phase: int, total: int, name: str, status: str, detail: str = "") -> None:
    payload = {
        "phase": int(phase),
        "total": int(total),
        "name": str(name),
        "status": str(status),
        "detail": str(detail),
    }
    sys.stderr.write("[ACDSO_PROGRESS] " + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stderr.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run ACDSO's quarantined synthetic exoplanet canary calibration suite."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent worker threads (default: 4).")
    parser.add_argument(
        "--local-root",
        type=Path,
        default=DEFAULT_LOCAL_SWARM_ROOT,
        help="Swarm local root for quarantined calibration archive & blackboard KV.",
    )
    parser.add_argument(
        "--no-blackboard",
        action="store_true",
        help="Skip recording canary status into swarm_blackboard.sqlite3.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress stderr progress output.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if not args.quiet:
        _emit_progress(0, 8, "Synthetic Canary Calibration", "running", f"Starting 8 controls (seed={args.seed})")

    def _on_case(done_n: int, total_n: int, res: Dict[str, Any]) -> None:
        if args.quiet:
            return
        verdict_txt = "PASS" if res.get("case_passed") else "FAIL"
        sys.stderr.write(
            f"[CANARY {done_n}/{total_n}] {res.get('case_id')} -> {verdict_txt} "
            f"(expected_promoted={res.get('expected_promoted')}, actual={res.get('actual_promoted')}, "
            f"P={res.get('recovered_period_days')}d, SNR={res.get('snr')})\n"
        )
        sys.stderr.flush()
        _emit_progress(
            done_n,
            total_n,
            f"Canary {done_n}/{total_n}: {res.get('case_id')}",
            "running",
            f"{verdict_txt} (TPR/FPR calibration)",
        )

    report = run_synthetic_canary_calibration(
        seed=int(args.seed),
        max_workers=max(1, int(args.workers)),
        on_case_complete=_on_case,
    )

    local_root = Path(args.local_root)
    cal_dir = local_root / "canary_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    out_path = cal_dir / f"{report['run_id']}.json"
    out_path.write_text(strict_json_dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(out_path)

    if not args.no_blackboard:
        bb_path = local_root / "swarm_blackboard.sqlite3"
        with SwarmBlackboard(bb_path) as bb:
            bb.set_kv("sentinel_canary_status", report)
            prev_raw = bb.get_kv("sentinel_canary_history", [])
            prev_hist = list(prev_raw) if isinstance(prev_raw, list) else []
            compact = {
                "run_id": report["run_id"],
                "timestamp_utc": report["timestamp_utc"],
                "seed": report["seed"],
                "status": report["status"],
                "all_passed": report["all_passed"],
                "passed_cases": report["passed_cases"],
                "total_cases": report["total_cases"],
                "true_positive_rate": report["true_positive_rate"],
                "false_positive_rate": report["false_positive_rate"],
                "elapsed_sec": report["elapsed_sec"],
            }
            bb.set_kv("sentinel_canary_history", ([compact] + prev_hist)[:20])

    if not args.quiet:
        _emit_progress(
            int(report["total_cases"]),
            int(report["total_cases"]),
            "Synthetic Canary Calibration Complete",
            "done" if report["all_passed"] else "error",
            f"{report['status']}: {report['passed_cases']}/{report['total_cases']} "
            f"(TPR={report['true_positive_rate']*100:.0f}%, FPR={report['false_positive_rate']*100:.0f}%)",
        )

    print(strict_json_dumps(report, indent=2), flush=True)
    return 0 if bool(report["all_passed"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
