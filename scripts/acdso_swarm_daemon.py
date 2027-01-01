#!/usr/bin/env python3
"""CLI supervisor for the ACDSO Non-Sleeping 24/7 Autonomous Scientific Discovery Swarm."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"


def _has_installed_swarm_pkg() -> bool:
    """Return True iff an installed ``acdso`` package already provides ``swarm`` and ``mcp``."""
    try:
        spec = importlib.util.find_spec("acdso")
    except (ModuleNotFoundError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    return any(
        (Path(loc) / "swarm").is_dir() and (Path(loc) / "mcp").is_dir()
        for loc in spec.submodule_search_locations
    )


if not _has_installed_swarm_pkg() and _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acdso.swarm.blackboard import (  # noqa: E402
    DEFAULT_LOCAL_SWARM_ROOT,
    SwarmBlackboard,
    strict_json_dumps,
)
from acdso.swarm.coordinator import (  # noqa: E402
    DEFAULT_AUTOSTART_TASK_NAME,
    SwarmConfig,
    SwarmCoordinator,
    calibrate_swarm_compute_defaults,
    get_daemon_status,
    install_windows_autostart,
    normalize_tracks,
    remove_windows_autostart,
    request_daemon_stop,
    spawn_daemon_process,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Control and run the ACDSO non-sleeping 24/7 autonomous discovery swarm."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-forever", action="store_true", help="Run the non-sleeping 24/7 loop in foreground.")
    mode.add_argument("--start", action="store_true", help="Spawn the 24/7 daemon as a detached background process.")
    mode.add_argument("--stop", action="store_true", help="Gracefully stop the running 24/7 swarm daemon.")
    mode.add_argument("--status", action="store_true", help="Print live daemon status and blackboard summary JSON.")
    mode.add_argument("--once", action="store_true", help="Run one bounded concurrent multi-agent discovery cycle.")
    mode.add_argument(
        "--install-autostart",
        action="store_true",
        help="Install Windows AtLogOn Scheduled Task (ACDSO-24x7-Discovery-Swarm).",
    )
    mode.add_argument(
        "--remove-autostart",
        action="store_true",
        help="Remove Windows AtLogOn Scheduled Task (ACDSO-24x7-Discovery-Swarm).",
    )

    parser.add_argument(
        "--tracks",
        type=str,
        default="both",
        help="Discovery tracks to execute: both, all, astro, minerva, literature, strategist, autoresearch, or comma-separated list (default: both).",
    )
    parser.add_argument(
        "--local-root",
        type=Path,
        default=DEFAULT_LOCAL_SWARM_ROOT,
        help="Local persistent archive & SQLite WAL blackboard root.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="ACDSO Git repository root for dual local+repo publishing.",
    )
    parser.add_argument(
        "--no-keep-awake",
        action="store_true",
        help="Disable Windows SetThreadExecutionState keep-awake guard.",
    )
    parser.add_argument(
        "--no-git-push",
        action="store_true",
        help="Write reports locally and into the repo without auto-committing/pushing to git.",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=25.0,
        help="Minimum free disk space floor (GB) before evicting raw FITS cache.",
    )
    parser.add_argument(
        "--astro-batch",
        type=int,
        default=0,
        help="Number of TESS stars processed per astro cycle (1..16; 0 = auto-calibrate from free RAM & CPUs).",
    )
    parser.add_argument(
        "--astro-workers",
        type=int,
        default=0,
        help="Concurrent semaphore-bounded astro worker threads per cycle (1..8; 0 = auto-calibrate from free RAM & CPUs).",
    )
    parser.add_argument(
        "--max-cycles",
        type=int,
        default=None,
        help="Optional cycle cap for bounded smoke testing with --run-forever.",
    )
    parser.add_argument(
        "--max-duration-sec",
        type=float,
        default=None,
        help="Optional duration cap (seconds) for bounded smoke testing with --run-forever.",
    )
    parser.add_argument(
        "--task-name",
        type=str,
        default=DEFAULT_AUTOSTART_TASK_NAME,
        help="Windows Scheduled Task name for --install-autostart / --remove-autostart.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live console progress lines and tqdm bars on stderr during --once / --run-forever.",
    )
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bars while keeping timestamped status lines on stderr.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="With --status, print a concise human-readable dashboard instead of full raw JSON.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print autostart command without modifying Windows Task Scheduler.",
    )
    return parser


def _safe_print_json(payload: object) -> None:
    """Print JSON to stdout without crashing if stdout is closed/detached."""
    try:
        if sys.stdout is not None and not getattr(sys.stdout, "closed", False):
            print(strict_json_dumps(payload, indent=2), flush=True)
    except (OSError, ValueError):
        pass


def _ensure_windowless_log_streams(local_root: Path) -> None:
    """When launched under ``pythonw.exe`` without redirected stdio (e.g. Task Scheduler),
    bind ``sys.stdout`` and ``sys.stderr`` to ``<local_root>/logs/swarm_daemon.log``."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log_dir = local_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_fh = (log_dir / "swarm_daemon.log").open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_fh
        if sys.stderr is None:
            sys.stderr = log_fh
    except OSError:
        devnull = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    local_root = Path(args.local_root)
    _ensure_windowless_log_streams(local_root)
    repo_root = Path(args.repo_root).resolve()
    keep_awake = not bool(args.no_keep_awake)
    git_push = not bool(args.no_git_push)
    tracks = normalize_tracks(str(args.tracks))

    if args.status:
        daemon = get_daemon_status(local_root)
        bb_path = local_root / "swarm_blackboard.sqlite3"
        snap = None
        if bb_path.is_file():
            with SwarmBlackboard(bb_path) as bb:
                snap = bb.snapshot(recent_limit=10)
        if bool(args.summary):
            state = daemon.get("state") or {}
            astro_s = (snap or {}).get("astro_summary", {})
            astro_q = (snap or {}).get("queues", {}).get("astro", {})
            print("=== ACDSO 24/7 Planet Hunter Status ===")
            print(
                f"Daemon: running={daemon.get('running')} | PID={daemon.get('pid')} | "
                f"tracks={state.get('tracks')} | keep_awake={state.get('keep_awake_active')}"
            )
            print(
                f"Astro:  audited={astro_s.get('candidates_audited', 0)} | "
                f"promoted={astro_s.get('candidates_promoted', 0)} | "
                f"novel={astro_s.get('novel_promoted', 0)} | "
                f"next_sector={astro_s.get('next_tess_sector', '?')} | "
                f"queue={astro_q}"
            )
            for hb in (snap or {}).get("heartbeats", []):
                if hb.get("agent_name") in ("astro_hunter", "astro_vetter", "swarm_sentinel"):
                    print(
                        f"  {hb['agent_name']:16s} status={hb['status']:7s} "
                        f"items={hb['items_processed']} updated={hb['updated_at']} err={hb.get('last_error')}"
                    )
            return 0
        print(strict_json_dumps({"daemon": daemon, "blackboard": snap}, indent=2))
        return 0

    eff_astro_batch = int(args.astro_batch)
    eff_astro_workers = int(args.astro_workers)
    if eff_astro_batch <= 0 or eff_astro_workers <= 0:
        cal = calibrate_swarm_compute_defaults()
        if eff_astro_batch <= 0:
            eff_astro_batch = int(cal["recommended_astro_batch"])
        if eff_astro_workers <= 0:
            eff_astro_workers = int(cal["recommended_astro_workers"])
    eff_astro_batch = max(1, min(16, eff_astro_batch))
    eff_astro_workers = max(1, min(8, eff_astro_workers))

    if args.start:
        res = spawn_daemon_process(
            local_root=local_root,
            repo_root=repo_root,
            tracks=str(args.tracks),
            keep_awake=keep_awake,
            git_push=git_push,
            astro_batch=eff_astro_batch,
            astro_workers=eff_astro_workers,
        )
        print(strict_json_dumps(res, indent=2))
        return 0

    if args.stop:
        res = request_daemon_stop(local_root)
        print(strict_json_dumps(res, indent=2))
        return 0 if bool(res.get("stopped")) else 1

    if args.install_autostart:
        res = install_windows_autostart(
            repo_root=repo_root,
            local_root=local_root,
            task_name=str(args.task_name),
            tracks=str(args.tracks),
            keep_awake=keep_awake,
            git_push=git_push,
            dry_run=bool(args.dry_run),
        )
        print(strict_json_dumps(res, indent=2))
        return 0 if (bool(res.get("installed")) or bool(args.dry_run)) else 1

    if args.remove_autostart:
        res = remove_windows_autostart(
            task_name=str(args.task_name),
            dry_run=bool(args.dry_run),
        )
        print(strict_json_dumps(res, indent=2))
        return 0 if (bool(res.get("removed")) or bool(args.dry_run)) else 1

    show_console = not bool(args.quiet)
    use_tqdm = show_console and (not bool(args.no_tqdm))
    cfg = SwarmConfig(
        local_root=local_root,
        repo_root=repo_root,
        tracks=tracks,
        min_free_disk_gb=float(args.min_free_disk_gb),
        astro_batch=eff_astro_batch,
        astro_workers=eff_astro_workers,
        console_progress=show_console,
        use_tqdm=use_tqdm,
        keep_awake=keep_awake,
        auto_git_commit=git_push,
        auto_git_push=git_push,
    )
    if show_console and sys.stderr is not None and not getattr(sys.stderr, "closed", False):
        sys.stderr.write(
            f"[ACDSO] Starting {'single cycle (--once)' if args.once else '24/7 loop (--run-forever)'} | "
            f"tracks={','.join(tracks)} | astro_batch={cfg.astro_batch} | astro_workers={cfg.astro_workers} | "
            f"local_root={local_root}\n"
        )
        sys.stderr.flush()
    with SwarmCoordinator(cfg) as coord:
        if args.once:
            res = coord.run_once(tracks=tracks)
            if show_console and sys.stderr is not None and not getattr(sys.stderr, "closed", False):
                snap_done = coord.blackboard.snapshot(recent_limit=1)
                astro_s = snap_done.get("astro_summary", {})
                sys.stderr.write(
                    f"[ACDSO] Cycle finished in {res['elapsed_sec']:.1f}s | "
                    f"items={res['total_items_processed']} | "
                    f"audited={astro_s.get('candidates_audited', 0)} | "
                    f"promoted={astro_s.get('candidates_promoted', 0)} "
                    f"(novel={astro_s.get('novel_promoted', 0)})\n"
                )
                sys.stderr.flush()
            _safe_print_json(res)
            return 0
        res = coord.run_forever(
            max_cycles=args.max_cycles,
            max_duration_sec=args.max_duration_sec,
        )
        _safe_print_json(res)
        return 0


def _flush_streams_best_effort() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not getattr(stream, "closed", False):
                stream.flush()
        except (OSError, ValueError):
            pass


if __name__ == "__main__":
    _rc = main()
    _flush_streams_best_effort()
    if "--run-forever" in sys.argv:
        # SwarmCoordinator.__exit__ has already closed SQLite, deleted the PID file,
        # and persisted daemon_state.json="stopped". Exit immediately so orphaned
        # non-daemon HTTP/FITS worker threads from timed-out tracks cannot wedge
        # Python's concurrent.futures atexit handler as an immortal zombie process.
        os._exit(_rc)
    raise SystemExit(_rc)
