#!/usr/bin/env python
"""Launch the ACDSO web GUI.

    python start.py                     # http://127.0.0.1:5000, opens a browser
    python start.py --port 8000         # different port
    python start.py --no-browser        # don't open a browser
    python start.py --host 0.0.0.0      # listen on all interfaces (see warning)
    python start.py --debug             # Flask's dev server + auto-reload, for editing the GUI itself

The GUI is a front-end over ``run_acdso.py``: upload a data file, choose a
target column, toggle any CLI flag, run, and collect the reports and
predictions the pipeline writes to ``reports/``.

Serving: by default this runs under `waitress <https://docs.pylonsproject.org/projects/waitress/>`_,
a production-grade pure-Python WSGI server (no C build step, works on
Windows unlike gunicorn). Flask's own dev server is used only for --debug,
since that's what gives you the auto-reloader and debugger while editing
the GUI's own code.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
SRC = REPO_ROOT / "src"

# Run straight from a checkout without needing `pip install -e .` first.
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _ensure_windowless_stdio() -> None:
    """When launched via ``pythonw.exe`` without a console, bind stdio to a log file."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        log_dir = REPO_ROOT / "reports" / "webui_logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        fh = (log_dir / "webui_server.log").open("a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = fh
        if sys.stderr is None:
            sys.stderr = fh
    except OSError:
        devnull = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull


def _no_window_kwargs() -> dict[str, object]:
    if sys.platform != "win32":
        return {}
    try:
        from acdso._subprocess import no_window_subprocess_kwargs

        return no_window_subprocess_kwargs()
    except Exception:
        return {"creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))}


def _check_dependencies(auto_install: bool = True) -> None:
    hard_required = (
        ("flask", "flask"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("sklearn", "scikit-learn"),
        ("scipy", "scipy"),
    )
    auto_recommended = hard_required + (("waitress", "waitress"),)
    missing = [pip_name for module, pip_name in auto_recommended if importlib.util.find_spec(module) is None]
    if not missing:
        return

    skip_env = os.environ.get("ACDSO_SKIP_AUTO_INSTALL", "").strip().lower() in ("1", "true", "yes")
    if auto_install and not skip_env:
        req_file = REPO_ROOT / "docs" / "requirements.txt"
        if not req_file.is_file():
            req_file = REPO_ROOT / "requirements.txt"
        print("Missing dependencies for ACDSO: " + ", ".join(missing))
        if req_file.is_file():
            print(f"Auto-installing packages from {req_file} ...")
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--prefer-binary", "-r", str(req_file)],
                cwd=str(REPO_ROOT),
                check=False,
                **_no_window_kwargs(),
            )
        else:
            print("Auto-installing packages: " + " ".join(missing))
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--prefer-binary", *missing],
                cwd=str(REPO_ROOT),
                check=False,
                **_no_window_kwargs(),
            )
        if proc.returncode == 0:
            missing = [pip_name for module, pip_name in hard_required if importlib.util.find_spec(module) is None]
            if not missing:
                return

    hard_missing = [pip_name for module, pip_name in hard_required if importlib.util.find_spec(module) is None]
    if not hard_missing:
        return

    print("Missing dependencies for the web GUI: " + ", ".join(hard_missing))
    print("Install them with:\n")
    print(f"    {Path(sys.executable).name} -m pip install -r docs/requirements.txt")
    sys.exit(1)


def _serve(app, host: str, port: int, debug: bool) -> None:
    """Run the Flask app: waitress (production) by default, Flask's dev
    server + reloader only under --debug."""
    if debug:
        # threaded=True keeps log polling responsive while a run streams output.
        app.run(host=host, port=port, debug=True, threaded=True, use_reloader=True)
        return

    try:
        from waitress import serve
    except ImportError:
        print("  [WARN] waitress not installed -- falling back to Flask's development")
        print("         server, which is NOT recommended outside local use.")
        print(f"         Install it with: {Path(sys.executable).name} -m pip install waitress\n")
        app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)
        return

    # threads>1: a run in progress + open SSE streams must not block API
    # requests or a second tab.
    serve(app, host=host, port=port, threads=16)


def main(argv: list[str] | None = None) -> int:
    _ensure_windowless_stdio()
    parser = argparse.ArgumentParser(
        description="Start the ACDSO web GUI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--host", default="127.0.0.1",
                        help="Interface to bind (default: 127.0.0.1, localhost only)")
    parser.add_argument("--port", type=int, default=5000, help="Port (default: 5000)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not open a browser window on startup")
    parser.add_argument("--debug", action="store_true",
                        help="Flask debug mode with auto-reload")
    parser.add_argument("--no-auto-install", action="store_true",
                        help="Disable automatic pip install of missing packages from docs/requirements.txt")
    args = parser.parse_args(argv)

    _check_dependencies(auto_install=not args.no_auto_install)

    runner = REPO_ROOT / "run_acdso.py"
    if not runner.is_file():
        print(f"Cannot find {runner}. Run start.py from the ACDSO repository root.")
        return 1

    from acdso.webui import create_app

    app = create_app()
    shown_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown_host}:{args.port}/"

    print("=" * 72)
    print("  ACDSO web GUI")
    print("=" * 72)
    print(f"  repo      : {REPO_ROOT}")
    print(f"  runner    : {runner.name}")
    print(f"  uploads   : {REPO_ROOT / 'uploads'}")
    print(f"  reports   : {REPO_ROOT / 'reports'}")
    print(f"  serving   : {url}")
    if args.host not in ("127.0.0.1", "localhost"):
        print("  WARNING   : bound beyond localhost. Anyone who can reach this port")
        print("              can upload data and start training runs on this machine.")
    print("=" * 72)
    print("  Ctrl+C to stop.\n")

    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    _serve(app, args.host, args.port, args.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
