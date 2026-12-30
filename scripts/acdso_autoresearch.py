#!/usr/bin/env python3
"""Standalone CLI launcher for the ACDSO Autoresearch Engine.

Delegates to ``acdso.autoresearch.cli:main`` (also installed as the
``acdso-autoresearch`` console script). Supports all 12 domain tracks:
  tabular | timeseries | physics_pinn | physics_symbolic | astro_detrend |
  minerva_mc_unfolding | formal_lean | llm_nano | anomaly | clustering |
  ranking | decision_causal
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"


def _has_installed_autoresearch_pkg() -> bool:
    try:
        spec = importlib.util.find_spec("acdso")
    except (ModuleNotFoundError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    return any((Path(loc) / "autoresearch").is_dir() for loc in spec.submodule_search_locations)


if not _has_installed_autoresearch_pkg() and _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acdso.autoresearch.cli import main as _pkg_main  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    return int(_pkg_main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
