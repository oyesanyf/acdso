#!/usr/bin/env python3
"""Stdio MCP entrypoint for the ACDSO 24/7 Scientific Discovery Swarm (``acdso-discovery``)."""

from __future__ import annotations

import argparse
import importlib.util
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

from acdso.mcp.server import (  # noqa: E402
    MCP_SERVER_NAME,
    MCP_TOOL_NAMES,
    detect_mcp_backend,
    run_stdio_server,
)
from acdso.swarm.blackboard import strict_json_dumps  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the ACDSO Global MCP Server (acdso-discovery) over stdio."
    )
    parser.add_argument(
        "--local-root",
        type=Path,
        default=None,
        help="Override local swarm directory (default: C:\\dataset\\acdso_24x7 on Windows).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_REPO_ROOT,
        help="Repository root for dual report publishing (default: this ACDSO checkout).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print MCP backend availability and registered tool names as strict JSON, then exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.check:
        payload = {
            "server": MCP_SERVER_NAME,
            "repo_root": str(Path(args.repo_root).resolve()),
            "local_root": str(args.local_root) if args.local_root is not None else None,
            "mcp_backend": detect_mcp_backend(),
            "tool_count": len(MCP_TOOL_NAMES),
            "tools": list(MCP_TOOL_NAMES),
        }
        print(strict_json_dumps(payload, indent=2))
        return 0

    run_stdio_server(local_root=args.local_root, repo_root=args.repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
