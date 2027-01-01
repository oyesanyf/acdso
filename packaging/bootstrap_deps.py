#!/usr/bin/env python3
"""Automatic isolated dependency bootstrapper for ACDSO installers & launcher.

Design invariants:
- Pure Python standard library (zero third-party dependencies to execute).
- Strict Zero-Touch PATH invariant: NEVER mutates Windows Registry (`HKCU`/`HKLM`)
  or global shell profiles; installs exclusively into an isolated app-local or
  user-local virtual environment (`<app_root>/.venv`, `%LOCALAPPDATA%/ACDSO/venv`,
  or `~/.acdso/venv`).
- Uses `<python> -m pip` (never bare `pip.exe`) so Windows Application Control
  policies remain satisfied.
- Fast idempotent receipt check (`< 5 ms`) when `docs/requirements.txt` hash
  already matches an installed environment.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import venv
from pathlib import Path
from typing import Any

# Core import names corresponding to docs/requirements.txt
REQUIRED_MODULES: tuple[str, ...] = (
    "numpy",
    "pandas",
    "sklearn",
    "scipy",
    "joblib",
    "flask",
    "waitress",
)

OPTIONAL_RUNTIME_MODULES: tuple[str, ...] = (
    "textual",
    "rich",
    "pyarrow",
    "openpyxl",
    "psutil",
)

RECEIPT_FILENAME = ".acdso_deps_installed.json"


def _no_window_subprocess_kwargs() -> dict[str, Any]:
    """Stdlib-only zero-console-window kwargs for Windows subprocesses."""
    if os.name != "nt":
        return {}
    kwargs: dict[str, Any] = {
        "creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    }
    si_cls = getattr(subprocess, "STARTUPINFO", None)
    if si_cls is not None:
        si = si_cls()
        si.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001))
        si.wShowWindow = int(getattr(subprocess, "SW_HIDE", 0))
        kwargs["startupinfo"] = si
    return kwargs


def resolve_app_root(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    here = Path(__file__).resolve()
    # When inside <app_root>/packaging/bootstrap_deps.py
    if (here.parents[1] / "start.py").is_file() or (here.parents[1] / "docs" / "requirements.txt").is_file():
        return here.parents[1]
    if (here.parent / "start.py").is_file():
        return here.parent
    return Path.cwd().resolve()


def resolve_requirements_file(app_root: Path, explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Requirements file not found: {p}")
        return p
    for rel in ("docs/requirements.txt", "requirements-runtime.txt", "requirements.txt"):
        cand = app_root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No requirements.txt found under {app_root}")


def requirements_sha256(req_file: Path) -> str:
    return hashlib.sha256(req_file.read_bytes()).hexdigest()


def _is_writable_dir(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / f".acdso_write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


def resolve_target_venv(app_root: Path, explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    env_venv = os.environ.get("ACDSO_VENV_DIR", "").strip()
    if env_venv:
        return Path(env_venv).resolve()

    local_venv = app_root / ".venv"
    if local_venv.is_dir() and _is_writable_dir(local_venv):
        return local_venv
    if _is_writable_dir(app_root):
        return local_venv

    # Fallback for read-only system install locations (/opt/acdso, /Applications/ACDSO.app)
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "ACDSO" / "venv"
    return Path.home() / ".acdso" / "venv"


def venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python3"


def check_missing_modules(python_exe: Path | None = None) -> list[str]:
    """Return missing core modules in ``python_exe`` (or current interpreter if None)."""
    if python_exe is None or Path(python_exe).resolve() == Path(sys.executable).resolve():
        return [mod for mod in REQUIRED_MODULES if importlib.util.find_spec(mod) is None]

    if not python_exe.is_file():
        return list(REQUIRED_MODULES)

    probe_code = (
        "import importlib.util, json; "
        f"mods = {list(REQUIRED_MODULES)!r}; "
        "print(json.dumps([m for m in mods if importlib.util.find_spec(m) is None]))"
    )
    try:
        proc = subprocess.run(
            [str(python_exe), "-B", "-c", probe_code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=15,
            check=False,
            **_no_window_subprocess_kwargs(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            if isinstance(parsed, list):
                return [str(m) for m in parsed]
    except Exception:
        pass
    return list(REQUIRED_MODULES)


def _read_receipt(venv_dir: Path) -> dict[str, Any] | None:
    receipt_path = venv_dir / RECEIPT_FILENAME
    if not receipt_path.is_file():
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_receipt(venv_dir: Path, req_file: Path, req_hash: str, python_exe: Path) -> None:
    receipt_path = venv_dir / RECEIPT_FILENAME
    payload = {
        "requirements_file": str(req_file),
        "requirements_sha256": req_hash,
        "python": str(python_exe),
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    receipt_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def bootstrap_dependencies(
    app_root: Path,
    requirements_file: Path | None = None,
    target_venv: Path | None = None,
    in_place: bool = False,
    wheelhouse: Path | None = None,
    check_only: bool = False,
    quiet: bool = False,
) -> dict[str, Any]:
    """Ensure all packages in ``docs/requirements.txt`` are installed.

    Returns a JSON-serializable summary dict with ``ok``, ``action``, ``python``,
    ``missing_before``, and ``missing_after``.
    """
    req_file = requirements_file or resolve_requirements_file(app_root)
    req_hash = requirements_sha256(req_file)

    if os.environ.get("ACDSO_SKIP_AUTO_INSTALL", "").strip().lower() in ("1", "true", "yes"):
        missing = check_missing_modules(Path(sys.executable))
        return {
            "ok": True,
            "action": "skipped_by_env",
            "python": sys.executable,
            "requirements": str(req_file),
            "missing_before": missing,
            "missing_after": missing,
        }

    # Fast-path 1: current interpreter already has every required package
    current_missing = check_missing_modules(Path(sys.executable))
    if not current_missing and target_venv is None:
        return {
            "ok": True,
            "action": "already_satisfied",
            "python": sys.executable,
            "requirements": str(req_file),
            "missing_before": [],
            "missing_after": [],
        }

    if in_place:
        target_py = Path(sys.executable)
        missing_before = current_missing
        venv_dir = None
    else:
        venv_dir = target_venv or resolve_target_venv(app_root)
        target_py = venv_python_path(venv_dir)
        # Fast-path 2: existing venv receipt matches current requirements hash & imports cleanly
        receipt = _read_receipt(venv_dir)
        if receipt and receipt.get("requirements_sha256") == req_hash and target_py.is_file():
            venv_missing = check_missing_modules(target_py)
            if not venv_missing:
                return {
                    "ok": True,
                    "action": "venv_cached",
                    "python": str(target_py),
                    "venv": str(venv_dir),
                    "requirements": str(req_file),
                    "missing_before": [],
                    "missing_after": [],
                }
        missing_before = check_missing_modules(target_py) if target_py.is_file() else list(REQUIRED_MODULES)
        if not missing_before and target_py.is_file():
            _write_receipt(venv_dir, req_file, req_hash, target_py)
            return {
                "ok": True,
                "action": "venv_already_satisfied",
                "python": str(target_py),
                "venv": str(venv_dir),
                "requirements": str(req_file),
                "missing_before": [],
                "missing_after": [],
            }

    if check_only:
        return {
            "ok": len(missing_before) == 0,
            "action": "check_only",
            "python": str(target_py),
            "venv": str(venv_dir) if venv_dir else None,
            "requirements": str(req_file),
            "missing_before": missing_before,
            "missing_after": missing_before,
        }

    # Create isolated venv when not installing in-place.
    # Use with_pip=False and run ensurepip ourselves with CREATE_NO_WINDOW + SW_HIDE so
    # Python's stdlib venv.EnvBuilder._setup_pip never flashes a visible console on Windows.
    if venv_dir is not None and not target_py.is_file():
        if not quiet:
            print(f"[acdso-bootstrap] Creating isolated virtual environment at {venv_dir} ...")
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        builder = venv.EnvBuilder(with_pip=False, clear=False, symlinks=(os.name != "nt"))
        builder.create(str(venv_dir))
        if not target_py.is_file():
            # Fallback name `python` on some Unix builds
            alt_py = venv_dir / "bin" / "python"
            if alt_py.is_file():
                target_py = alt_py
            else:
                raise RuntimeError(f"Virtual environment created without Python binary: {target_py}")
        subprocess.run(
            [str(target_py), "-Im", "ensurepip", "--upgrade", "--default-pip"],
            cwd=str(app_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **_no_window_subprocess_kwargs(),
        )

    # Install requirements strictly via `<python> -m pip` (never bare pip.exe, never mutates PATH)
    pip_cmd = [
        str(target_py),
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--prefer-binary",
        "-r",
        str(req_file),
    ]
    if wheelhouse is not None and wheelhouse.is_dir():
        pip_cmd += ["--no-index", "--find-links", str(wheelhouse)]
    if quiet:
        pip_cmd.append("--quiet")

    if not quiet:
        print(f"[acdso-bootstrap] Installing ACDSO packages from {req_file} ...")

    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"

    proc = subprocess.run(
        pip_cmd,
        cwd=str(app_root),
        env=env,
        capture_output=quiet,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        **_no_window_subprocess_kwargs(),
    )
    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:] if quiet else ""
        return {
            "ok": False,
            "action": "pip_install_failed",
            "returncode": proc.returncode,
            "python": str(target_py),
            "venv": str(venv_dir) if venv_dir else None,
            "requirements": str(req_file),
            "missing_before": missing_before,
            "missing_after": check_missing_modules(target_py),
            "error": err_tail or f"pip exited with code {proc.returncode}",
        }

    missing_after = check_missing_modules(target_py)
    if venv_dir is not None and not missing_after:
        _write_receipt(venv_dir, req_file, req_hash, target_py)

    return {
        "ok": len(missing_after) == 0,
        "action": "installed",
        "python": str(target_py),
        "venv": str(venv_dir) if venv_dir else None,
        "requirements": str(req_file),
        "missing_before": missing_before,
        "missing_after": missing_after,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Auto-install ACDSO runtime packages from docs/requirements.txt into an isolated venv."
    )
    parser.add_argument("--app-root", default=None, help="ACDSO installation root directory.")
    parser.add_argument("--requirements", "-r", default=None, help="Explicit requirements.txt path.")
    parser.add_argument("--target-venv", default=None, help="Explicit isolated venv directory.")
    parser.add_argument("--in-place", action="store_true", help="Install into the currently active Python interpreter.")
    parser.add_argument("--wheelhouse", default=None, help="Optional offline wheelhouse directory.")
    parser.add_argument("--check-only", action="store_true", help="Inspect missing packages without installing.")
    parser.add_argument("--with-lean", action="store_true", help="Also auto-provision Lean 4 / lake.exe (--no-modify-path) and build acdso_astro_cert.")
    parser.add_argument("--json", action="store_true", help="Emit JSON status summary to stdout.")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress pip progress output.")
    args = parser.parse_args(argv)

    app_root = resolve_app_root(args.app_root)
    req_file = resolve_requirements_file(app_root, args.requirements)
    target_venv = Path(args.target_venv).resolve() if args.target_venv else None
    wheelhouse = Path(args.wheelhouse).resolve() if args.wheelhouse else None

    result = bootstrap_dependencies(
        app_root=app_root,
        requirements_file=req_file,
        target_venv=target_venv,
        in_place=bool(args.in_place),
        wheelhouse=wheelhouse,
        check_only=bool(args.check_only),
        quiet=bool(args.quiet or args.json),
    )
    if args.with_lean and (app_root / "lean" / "lakefile.lean").is_file():
        src_dir = app_root / "src"
        if src_dir.is_dir() and str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        try:
            from acdso.formal.lean_provisioner import (
                detect_lean_astro_certifier,
                ensure_astro_certifier_binary,
            )

            if args.check_only:
                result["lean_astro_certifier"] = detect_lean_astro_certifier(app_root / "lean")
            else:
                result["lean_astro_certifier"] = ensure_astro_certifier_binary(
                    lean_dir=app_root / "lean",
                    auto_provision=True,
                    run_axiom_audit=True,
                    quiet=bool(args.quiet or args.json),
                )
        except Exception as exc:  # noqa: BLE001
            result["lean_astro_certifier"] = {"ok": False, "error": str(exc)}
    if args.json:
        print(json.dumps(result))
    elif not args.quiet:
        print(f"[acdso-bootstrap] {result['action']}: ok={result['ok']} python={result['python']}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
