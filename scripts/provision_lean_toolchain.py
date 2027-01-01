#!/usr/bin/env python3
"""Zero-Touch PATH CLI to detect, provision Lean 4 / lake.exe, and build acdso_astro_cert."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acdso.formal.lean_provisioner import (  # noqa: E402
    detect_lean_astro_certifier,
    ensure_astro_certifier_binary,
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Provision Lean 4 + lake.exe (Zero-Touch --no-modify-path) and build acdso_astro_cert."
    )
    parser.add_argument("--check-only", action="store_true", help="Inspect Lean/Lake status without downloading or building.")
    parser.add_argument("--no-download", action="store_true", help="Build only if Lean/Lake are already installed.")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if cached receipt matches.")
    parser.add_argument("--lean-dir", type=Path, default=None, help="Override path to ACDSO lean/ workspace.")
    args = parser.parse_args(argv)

    if args.check_only:
        res = detect_lean_astro_certifier(args.lean_dir)
        print(json.dumps(res, indent=2))
        return 0

    res = ensure_astro_certifier_binary(
        lean_dir=args.lean_dir,
        auto_provision=not bool(args.no_download),
        run_axiom_audit=True,
        force_rebuild=bool(args.force),
        quiet=False,
    )
    print(json.dumps(res, indent=2))
    return 0 if bool(res.get("ok")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
