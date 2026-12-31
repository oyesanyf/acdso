#!/usr/bin/env python3
"""ACDSO Multi-Computer SQLite Findings Clean, Dedupe & GitHub Sync CLI.

Persists, cleans (fail-closed re-vetting), and deduplicates all findings in the
local SQLite blackboard (``swarm_blackboard.sqlite3``), exports this computer's
per-node shard, merges findings across all participating computers with fail-closed
refutation dominance, imports peer discoveries & audited TICs back into local SQLite,
and updates ``docs/autonomous_discoveries/`` on GitHub branch ``autonomous/discoveries``.

Usage:
    python scripts/sync_swarm_findings.py
    python scripts/sync_swarm_findings.py --clean-only
    python scripts/sync_swarm_findings.py --no-push --node-id workstation-a
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acdso.swarm.blackboard import SwarmBlackboard, resolve_default_swarm_root, strict_json_dumps
from acdso.swarm.findings_sync import (
    clean_and_dedupe_blackboard,
    resolve_node_id,
    sync_findings_with_github,
)
from acdso.swarm.publisher import DEFAULT_EXPECTED_REMOTE_SLUG, DEFAULT_PUBLISH_BRANCH


def _emit_progress(phase: int, total: int, name: str, status: str, detail: str = "") -> None:
    payload = {
        "phase": phase,
        "total": total,
        "name": name,
        "status": status,
        "detail": detail,
    }
    sys.stdout.write("[ACDSO_PROGRESS] " + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Clean, deduplicate, and sync multi-computer SQLite exoplanet findings to GitHub."
    )
    p.add_argument(
        "--local-root",
        type=Path,
        default=None,
        help="Local swarm archive root containing swarm_blackboard.sqlite3 (default: auto-resolved).",
    )
    p.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="ACDSO Git repository root (verified against expected remote slug).",
    )
    p.add_argument(
        "--node-id",
        type=str,
        default=None,
        help="Optional explicit node ID for this computer (default: deterministic hostname+hash).",
    )
    p.add_argument(
        "--branch",
        type=str,
        default=DEFAULT_PUBLISH_BRANCH,
        help=f"GitHub findings publish branch (default: {DEFAULT_PUBLISH_BRANCH}).",
    )
    p.add_argument(
        "--clean-only",
        action="store_true",
        help="Only clean & deduplicate local SQLite on disk without committing/pushing to GitHub.",
    )
    p.add_argument(
        "--no-push",
        action="store_true",
        help="Merge and commit locally on publish branch without pushing to GitHub.",
    )
    p.add_argument(
        "--no-requeue-tpf",
        action="store_true",
        help="Do not automatically re-enqueue missing-TPF candidates at priority 950.",
    )
    p.add_argument(
        "--no-import-remote",
        action="store_true",
        help="Do not import peer computer findings/audited TICs back into local SQLite.",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    local_root = Path(args.local_root).resolve() if args.local_root else resolve_default_swarm_root()
    repo_root = Path(args.repo_root).resolve()
    bb_path = local_root / "swarm_blackboard.sqlite3"
    node_id = resolve_node_id(local_root, args.node_id)

    local_root.mkdir(parents=True, exist_ok=True)
    total_steps = 2 if args.clean_only else 4
    _emit_progress(
        1,
        total_steps,
        "Cleaning & Deduping Local SQLite",
        "running",
        f"node={node_id} db={bb_path}",
    )

    result: Dict[str, Any]
    with SwarmBlackboard(bb_path) as bb:
        if args.clean_only:
            clean_res = clean_and_dedupe_blackboard(
                bb,
                requeue_missing_tpf=not args.no_requeue_tpf,
                prune_duplicate_rows=True,
            )
            result = {
                "ok": True,
                "mode": "clean_only",
                "node_id": node_id,
                "db_path": str(bb_path),
                "clean_summary": clean_res,
            }
            _emit_progress(
                2,
                total_steps,
                "SQLite Clean & Dedupe Complete",
                "done",
                f"rows={clean_res['final_rows']} pruned={clean_res['duplicate_rows_pruned']} promoted={clean_res['promoted_after_clean']}",
            )
        else:
            _emit_progress(
                2,
                total_steps,
                "Merging Multi-Computer Shards & Syncing GitHub",
                "running",
                f"branch={args.branch} push={not args.no_push}",
            )
            result = sync_findings_with_github(
                bb,
                local_root=local_root,
                repo_root=repo_root,
                node_id=node_id,
                publish_branch=args.branch,
                expected_remote_slug=DEFAULT_EXPECTED_REMOTE_SLUG,
                push=not args.no_push,
                clean_local=True,
                requeue_missing_tpf=not args.no_requeue_tpf,
                import_remote=not args.no_import_remote,
            )
            fleet = result.get("fleet") or {}
            _emit_progress(
                4,
                total_steps,
                "Multi-Computer Findings Sync Complete",
                "done",
                f"nodes={fleet.get('node_count', 1)} verified={fleet.get('verified_promoted_count', 0)} audited={fleet.get('global_audited_tic_count', 0)} pushed={result.get('pushed')}",
            )

    sys.stdout.write(strict_json_dumps(result, indent=2) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
