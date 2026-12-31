"""Package console entrypoint (`acdso-autoresearch`) for the ACDSO Autoresearch Engine.

Supports all 12 ACDSO scientific & ML domain tracks:
  tabular | timeseries | physics_pinn | physics_symbolic | astro_detrend |
  minerva_mc_unfolding | formal_lean | llm_nano | anomaly | clustering |
  ranking | decision_causal
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from acdso.autoresearch.engine import AutoresearchEngine
from acdso.autoresearch.spec import (
    DOMAIN_NAMES,
    PROPOSER_MODES,
    RATCHET_MODES,
    SANDBOX_BACKENDS,
    AutoresearchConfig,
    BudgetLimits,
    TrialRecord,
    default_autoresearch_root,
    strict_json_dumps,
)


def _default_repo_root() -> Optional[Path]:
    cand = Path(__file__).resolve().parents[3]
    return cand if (cand / "pyproject.toml").is_file() else None


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``acdso-autoresearch``."""
    parser = argparse.ArgumentParser(
        prog="acdso-autoresearch",
        description="Run the formally verified, OS-contained ACDSO Autoresearch Engine.",
    )
    parser.add_argument(
        "--domain",
        type=str,
        default="tabular",
        choices=DOMAIN_NAMES,
        help="Target autoresearch domain track (default: tabular).",
    )
    parser.add_argument("--session-id", type=str, default=None, help="Optional explicit session identifier.")
    parser.add_argument("--trials", type=int, default=3, help="Number of autonomous mutation trials (default: 3).")
    parser.add_argument(
        "--time-budget",
        type=float,
        default=30.0,
        help="Fixed per-trial inner training/evaluation budget in seconds (default: 30).",
    )
    parser.add_argument(
        "--max-peak-mem-mb",
        type=float,
        default=1024.0,
        help="Hard ML peak RSS memory budget in MB (default: 1024).",
    )
    parser.add_argument(
        "--max-latency-ms",
        type=float,
        default=50.0,
        help="Hard inference latency budget in ms/row (default: 50).",
    )
    parser.add_argument(
        "--ratchet-mode",
        type=str,
        default="pareto_dominance",
        choices=RATCHET_MODES,
        help="Formally verified Lean 4 ratchet mode (default: pareto_dominance).",
    )
    parser.add_argument(
        "--sandbox",
        type=str,
        default="auto",
        choices=SANDBOX_BACKENDS,
        help="Fail-closed OS containment backend (default: auto).",
    )
    parser.add_argument(
        "--proposer",
        type=str,
        default="auto",
        choices=PROPOSER_MODES,
        help="Candidate proposal driver: auto (local LLM Fusion -> deterministic mutator), llm_fusion, or deterministic_mutator.",
    )
    parser.add_argument(
        "--tier",
        type=str,
        default="fast_gpu",
        choices=("fast_gpu", "deep"),
        help="Local Ollama fusion model tier (default: fast_gpu).",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://127.0.0.1:11434",
        help="Local Ollama API base URL (default: http://127.0.0.1:11434).",
    )
    parser.add_argument("--dataset", type=Path, default=None, help="Optional CSV/text dataset path.")
    parser.add_argument("--target", type=str, default=None, help="Optional target column name.")
    parser.add_argument("--task", type=str, default="auto", choices=("auto", "classification", "regression"))
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument(
        "--local-root",
        type=Path,
        default=default_autoresearch_root(),
        help="Local session archive & WAL SQLite blackboard root.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_default_repo_root(),
        help="ACDSO repo root for optional export.",
    )
    parser.add_argument(
        "--worktree-mode",
        action="store_true",
        help="Opt-in git worktree mode instead of standalone per-session local Git repo.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Skip final sealed-holdout champion export.",
    )
    parser.add_argument(
        "--publish-repo",
        action="store_true",
        help="Publish champion report to repository via SwarmReportPublisher.",
    )
    parser.add_argument(
        "--no-git-push",
        action="store_true",
        help="Never push published commits to git remote.",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress per-trial console status lines.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute one ACDSO Autoresearch session from CLI arguments."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    budget = BudgetLimits(
        time_budget_s=float(args.time_budget),
        max_train_time_s=float(args.time_budget),
        max_peak_mem_mb=float(args.max_peak_mem_mb),
        max_latency_ms_per_row=float(args.max_latency_ms),
    )
    cfg = AutoresearchConfig(
        domain=args.domain,
        session_id=args.session_id,
        local_root=args.local_root,
        repo_root=args.repo_root,
        budget=budget,
        max_trials=max(1, int(args.trials)),
        ratchet_mode=args.ratchet_mode,
        sandbox_backend=args.sandbox,
        proposer_mode=args.proposer,
        tier=args.tier,
        ollama_base_url=args.ollama_url,
        use_worktree_mode=bool(args.worktree_mode),
        auto_git_commit=not bool(args.no_git_push),
        auto_git_push=not bool(args.no_git_push),
        seed=int(args.seed),
        dataset_path=args.dataset,
        target_col=args.target,
        task=args.task,
    )

    def _emit_progress(phase: int, total: int, name: str, status: str, detail: str = "") -> None:
        if args.quiet:
            return
        payload = {
            "phase": int(phase),
            "total": int(total),
            "name": str(name),
            "status": str(status),
            "detail": str(detail),
        }
        sys.stderr.write("[ACDSO_PROGRESS] " + json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stderr.flush()

    total_phases = cfg.max_trials + 2
    engine = AutoresearchEngine(cfg)
    if not args.quiet:
        print(
            f"[ACDSO-Autoresearch] Starting session={engine.session_id} | domain={cfg.domain} "
            f"| ratchet={cfg.ratchet_mode} | sandbox={cfg.sandbox_backend} | proposer={cfg.proposer_mode} "
            f"| budget={budget.time_budget_s:.0f}s",
            flush=True,
        )
    _emit_progress(
        0,
        total_phases,
        f"Autoresearch ({cfg.domain}) Baseline",
        "running",
        f"session={engine.session_id}, trials={cfg.max_trials}",
    )

    init_out = engine.init_session(run_baseline=True)
    if not args.quiet and init_out.get("baseline_trial"):
        b = init_out["baseline_trial"]
        print(
            f"  [trial 0 | {b['status']}] {b['metric_name']}={b['metric']} | "
            f"time={b['train_time_s']:.3f}s | mem={b['peak_mem_mb']:.1f}MB | sha={b['commit_sha'][:10]}",
            flush=True,
        )
        _emit_progress(
            1,
            total_phases,
            f"Autoresearch ({cfg.domain}) Baseline Done",
            "running",
            f"{b['metric_name']}={b['metric']} | starting {cfg.max_trials} mutation trials",
        )

    def _on_trial(rec: TrialRecord) -> None:
        if not args.quiet:
            print(
                f"  [trial {rec.trial_id} | {rec.status}] {rec.metric_name}={rec.metric} | "
                f"time={rec.train_time_s:.3f}s | mem={rec.peak_mem_mb:.1f}MB | "
                f"proposer={rec.proposer_backend} | {rec.description}",
                flush=True,
            )
            _emit_progress(
                min(total_phases - 1, int(rec.trial_id) + 1),
                total_phases,
                f"Autoresearch Trial {rec.trial_id}/{cfg.max_trials}",
                "running",
                f"{rec.status} | {rec.metric_name}={rec.metric} ({rec.proposer_backend})",
            )

    loop_out = engine.run_loop(n_trials=cfg.max_trials, on_trial=_on_trial)

    export_out = None
    if not args.no_export:
        _emit_progress(
            total_phases - 1,
            total_phases,
            "Autoresearch Sealed Holdout Export",
            "running",
            f"session={engine.session_id}",
        )
        export_out = engine.export_champion(
            publish_to_repo=bool(args.publish_repo),
            auto_git_commit=not bool(args.no_git_push),
            auto_git_push=not bool(args.no_git_push),
        )
    _emit_progress(
        total_phases,
        total_phases,
        f"Autoresearch ({cfg.domain}) Complete",
        "done",
        f"best={loop_out.get('best_metric')} | keeps={loop_out.get('keeps_count', 0)}",
    )

    final_summary = {
        "session_id": engine.session_id,
        "domain": cfg.domain,
        "ratchet_mode": cfg.ratchet_mode,
        "sandbox_backend": cfg.sandbox_backend,
        "proposer_mode": cfg.proposer_mode,
        "oracle_sha256": engine.oracle_sha256,
        "workspace_dir": str(engine.workspace_dir),
        "results_tsv_path": str(engine.results_tsv_path),
        "loop": loop_out,
        "export": export_out,
    }
    print(strict_json_dumps(final_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
