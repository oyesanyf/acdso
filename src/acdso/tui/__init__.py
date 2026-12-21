"""Interactive ACDSO UI entry point — unified browser WebUI by default with terminal TUI fallback.

By default, ``acdso-tui`` / ``run_acdso.py --tui`` launches the keyboard-driven
ACDSO WebUI in your default browser (complete with TUI shortcuts: ``r`` Run,
``x`` Stop, ``s`` Suggest Target, ``/`` Search columns, ``1``–``5`` Inspector
tabs, ``?`` Shortcuts modal, and Dense Mode).

Pass ``--terminal`` (or ``--fallback``, or set ``ACDSO_TUI_TERMINAL=1``) on
headless SSH/CI environments to run the full-screen Textual / zero-dependency
terminal UI instead so zero terminal capabilities are lost.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

__all__ = ["launch_tui", "main"]


def _is_headless_ssh() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return False
    return bool(os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY")) and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )


def launch_tui(
    initial_file: str | None = None,
    force_fallback: bool = False,
    terminal: bool = False,
    host: str = "127.0.0.1",
    port: int = 5000,
    no_browser: bool = False,
) -> int:
    """Launch the unified ACDSO WebUI in the browser (default) or terminal TUI fallback."""
    use_terminal = (
        bool(terminal)
        or bool(force_fallback)
        or os.environ.get("ACDSO_TUI_TERMINAL", "").strip().lower() in ("1", "true", "yes")
        or _is_headless_ssh()
    )

    if use_terminal:
        from .app import FallbackTerminalUI, has_textual, run_textual_tui

        if not force_fallback and has_textual():
            return run_textual_tui(initial_file=initial_file)
        return FallbackTerminalUI(initial_file=initial_file).run()

    from acdso.webui import run as run_webui

    argv = ["--host", str(host), "--port", str(int(port))]
    if no_browser:
        argv.append("--no-browser")
    return int(run_webui(argv))


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for ``acdso-tui``."""
    parser = argparse.ArgumentParser(
        prog="acdso-tui",
        description=(
            "Launch the ACDSO keyboard-driven WebUI in your default browser "
            "(pass --terminal for the Textual/stdlib terminal fallback)."
        ),
    )
    parser.add_argument(
        "--file",
        "-f",
        type=str,
        default=None,
        help="Optional dataset file (.csv, .xlsx, .parquet, .json) to pre-load in terminal mode.",
    )
    parser.add_argument(
        "--terminal",
        action="store_true",
        help="Run the interactive terminal TUI (Textual with stdlib fallback) instead of WebUI.",
    )
    parser.add_argument(
        "--fallback",
        action="store_true",
        help="Force the zero-dependency interactive terminal fallback (implies --terminal).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind interface for WebUI mode (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Bind port for WebUI mode (default: 5000).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Start WebUI server without automatically opening a browser window.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    return launch_tui(
        initial_file=args.file,
        force_fallback=bool(args.fallback),
        terminal=bool(args.terminal),
        host=args.host,
        port=args.port,
        no_browser=bool(args.no_browser),
    )


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
