"""Sandboxed trial worker entrypoint (executed inside Win32 Job Object / POSIX rlimit / Docker).

Invoked as:
    python -m acdso.autoresearch._worker --domain <d> --workspace <dir> --oracle-state <json>
           --result-json <out.json> --time-budget <sec> --seed <int>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from acdso.autoresearch.harnesses import get_domain_harness
from acdso.autoresearch.spec import strict_json_dumps


def _write_payload(out_path: Path, payload: Dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(strict_json_dumps(payload, indent=2), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="ACDSO Autoresearch sandboxed trial worker")
    parser.add_argument("--domain", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--oracle-state", required=True)
    parser.add_argument("--result-json", required=True)
    parser.add_argument("--time-budget", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_path = Path(args.result_json)
    try:
        oracle_state = json.loads(Path(args.oracle_state).read_text(encoding="utf-8"))
        harness = get_domain_harness(args.domain)
        metrics, details = harness.evaluate_in_worker(
            workspace_dir=Path(args.workspace),
            oracle_state=oracle_state,
            time_budget_s=float(args.time_budget),
            seed=int(args.seed),
        )
        if not metrics.is_finite():
            raise ValueError("TrialMetrics contained non-finite NaN/Inf values (fast-fail).")

        payload: Dict[str, Any] = {
            "ok": True,
            "status": "ok",
            "metrics": {
                "metric": float(metrics.metric),
                "train_time_s": float(metrics.train_time_s),
                "peak_mem_mb": float(metrics.peak_mem_mb),
                "latency_ms_per_row": float(metrics.latency_ms_per_row),
                "risk_penalty": float(metrics.risk_penalty),
                "robustness_drop": float(metrics.robustness_drop),
                "metric_name": metrics.metric_name,
                "higher_is_better": bool(metrics.higher_is_better),
                "raw_metric": float(metrics.raw_metric) if metrics.raw_metric is not None and math.isfinite(float(metrics.raw_metric)) else None,
                "extra": metrics.extra,
            },
            "details": details,
            "error": None,
        }
        _write_payload(out_path, payload)
        return 0
    except TimeoutError as exc:
        _write_payload(
            out_path,
            {
                "ok": False,
                "status": "timeout",
                "metrics": None,
                "details": {},
                "error": str(exc),
            },
        )
        return 124
    except Exception as exc:  # noqa: BLE001
        _write_payload(
            out_path,
            {
                "ok": False,
                "status": "crash",
                "metrics": None,
                "details": {"traceback": traceback.format_exc()[-1500:]},
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
