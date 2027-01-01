"""Static AST and unit regression guards ensuring ACDSO never spawns visible Windows DOS windows."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path
from typing import List

import pytest

from acdso._subprocess import (
    no_window_creationflags,
    no_window_startupinfo,
    no_window_subprocess_kwargs,
    resolve_windowless_python,
)
from acdso.swarm.coordinator import install_windows_autostart

REPO_ROOT = Path(__file__).resolve().parents[1]

_SUBPROCESS_FUNCS = frozenset({"run", "Popen", "call", "check_call", "check_output"})
_ASYNCIO_FUNCS = frozenset({"create_subprocess_exec", "create_subprocess_shell"})
_FORBIDDEN_OS_FUNCS = frozenset({"system", "popen"})


def _production_python_files() -> List[Path]:
    files: List[Path] = []
    for root_name in ("src", "scripts", "packaging"):
        root = REPO_ROOT / root_name
        if root.is_dir():
            files.extend(
                p
                for p in sorted(root.rglob("*.py"))
                if "__pycache__" not in p.parts
            )
    for top in ("start.py", "run_acdso.py"):
        p = REPO_ROOT / top
        if p.is_file():
            files.append(p)
    return files


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _call_has_no_window_guard(call: ast.Call, src_text: str) -> bool:
    for kw in call.keywords:
        if kw.arg == "creationflags":
            seg = ast.get_source_segment(src_text, kw.value) or ""
            if any(
                tok in seg
                for tok in (
                    "no_window_creationflags",
                    "CREATE_NO_WINDOW",
                    "creationflags",
                )
            ):
                return True
        if kw.arg is None:
            seg = ast.get_source_segment(src_text, kw.value) or ""
            if "no_window" in seg:
                return True
    return False


def test_all_production_python_subprocesses_suppress_windows_console() -> None:
    """Every subprocess spawn across src/, scripts/, packaging/, start.py, and run_acdso.py
    must pass CREATE_NO_WINDOW / no_window_* helpers, never use os.system/os.popen, and
    never combine DETACHED_PROCESS with CREATE_NO_WINDOW."""
    violations: List[str] = []
    total_checked = 0

    for py_file in _production_python_files():
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        src_text = py_file.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src_text, filename=rel)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            full_name = _dotted_name(node.func)
            leaf = full_name.rsplit(".", 1)[-1] if full_name else ""

            if full_name in {"os.system", "os.popen"} or (
                full_name.endswith(".system") and full_name.startswith("os.")
            ):
                violations.append(f"{rel}:{node.lineno}: forbidden console call `{full_name}`")
                continue

            if full_name.startswith("subprocess.") and leaf in _SUBPROCESS_FUNCS:
                total_checked += 1
                if not _call_has_no_window_guard(node, src_text):
                    violations.append(
                        f"{rel}:{node.lineno}: `{full_name}` missing no_window_creationflags() / **no_window_subprocess_kwargs()"
                    )
                call_src = ast.get_source_segment(src_text, node) or ""
                if "DETACHED_PROCESS" in call_src and "CREATE_NO_WINDOW" in call_src:
                    violations.append(
                        f"{rel}:{node.lineno}: forbidden DETACHED_PROCESS | CREATE_NO_WINDOW combination"
                    )
                continue

            if full_name.startswith("asyncio.") and leaf in _ASYNCIO_FUNCS:
                total_checked += 1
                if not _call_has_no_window_guard(node, src_text):
                    violations.append(
                        f"{rel}:{node.lineno}: `{full_name}` missing **no_window_subprocess_kwargs()"
                    )
                continue

            if rel.startswith("packaging/") and full_name.endswith("EnvBuilder"):
                for kw in node.keywords:
                    if kw.arg == "with_pip" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append(
                            f"{rel}:{node.lineno}: venv.EnvBuilder(with_pip=True) spawns unguarded ensurepip console; use with_pip=False + hidden ensurepip"
                        )

    assert total_checked >= 50, f"Expected >= 50 production subprocess calls audited, found {total_checked}"
    assert not violations, "Unguarded Windows console spawns detected:\n" + "\n".join(violations)


def test_subprocess_helpers_strip_detached_process_and_set_sw_hide(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """no_window_creationflags must always include CREATE_NO_WINDOW and strip DETACHED_PROCESS on win32."""
    monkeypatch.setattr("acdso._subprocess._is_win32", lambda: True)
    no_win = int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    detached = int(getattr(subprocess, "DETACHED_PROCESS", 0x00000008))
    new_group = int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))

    flags = no_window_creationflags(detached | new_group)
    assert flags & no_win == no_win
    assert flags & new_group == new_group
    assert flags & detached == 0

    kw = no_window_subprocess_kwargs(new_group)
    assert kw["creationflags"] == (no_win | new_group)
    if sys.platform == "win32":
        si = no_window_startupinfo()
        assert si is not None
        assert si.wShowWindow == int(getattr(subprocess, "SW_HIDE", 0))
        assert si.dwFlags & int(getattr(subprocess, "STARTF_USESHOWWINDOW", 0x00000001))
        assert "startupinfo" in kw

    monkeypatch.setattr("acdso._subprocess._is_win32", lambda: False)
    assert no_window_creationflags(new_group) == 0
    assert no_window_startupinfo() is None
    assert no_window_subprocess_kwargs(new_group) == {}


def test_resolve_windowless_python_prefers_sibling_pythonw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    py = tmp_path / "python.exe"
    pyw = tmp_path / "pythonw.exe"
    py.write_bytes(b"")
    pyw.write_bytes(b"")

    monkeypatch.setattr("acdso._subprocess._is_win32", lambda: True)
    assert Path(resolve_windowless_python(str(py))) == pyw

    pyw.unlink()
    assert Path(resolve_windowless_python(str(py))) == py

    monkeypatch.setattr("acdso._subprocess._is_win32", lambda: False)
    pyw.write_bytes(b"")
    assert Path(resolve_windowless_python(str(py))) == py


def test_windows_autostart_dry_run_uses_hidden_powershell_and_pythonw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    py = tmp_path / "python.exe"
    pyw = tmp_path / "pythonw.exe"
    py.write_bytes(b"")
    pyw.write_bytes(b"")

    monkeypatch.setattr("acdso._subprocess._is_win32", lambda: True)
    res = install_windows_autostart(
        repo_root=REPO_ROOT,
        local_root=tmp_path / "swarm",
        python_exe=str(py),
        dry_run=True,
    )
    cmd = res["command"]
    assert "-WindowStyle" in cmd
    assert "Hidden" in cmd
    ps_script = cmd[-1]
    assert "pythonw.exe" in ps_script.lower()
    assert "--no-tqdm" in ps_script


def test_rust_launcher_and_wix_msi_enforce_zero_console_popups() -> None:
    lib_rs = (REPO_ROOT / "crates" / "acdso-launcher" / "src" / "lib.rs").read_text(encoding="utf-8")
    gui_rs = (REPO_ROOT / "crates" / "acdso-launcher" / "src" / "bin" / "acdso_gui.rs").read_text(
        encoding="utf-8"
    )
    wxs = (REPO_ROOT / "packaging" / "windows" / "acdso.wxs").read_text(encoding="utf-8")

    # Never combine CREATE_NO_WINDOW | DETACHED_PROCESS in Rust launcher
    assert "CREATE_NO_WINDOW | DETACHED_PROCESS" not in lib_rs
    assert "DETACHED_PROCESS | CREATE_NO_WINDOW" not in lib_rs
    assert "CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP" in lib_rs
    assert "resolve_windowless_python" in lib_rs

    # Pure Windows GUI subsystem binary for zero console flash
    assert 'windows_subsystem = "windows"' in gui_rs

    # MSI shortcuts and custom actions invoke zero-console acdso-gui.exe (Zero-Touch PATH preserved)
    assert 'Id="AcdsoGuiExe"' in wxs
    assert 'Target="[#AcdsoGuiExe]"' in wxs
    assert 'FileRef="AcdsoGuiExe"' in wxs
    assert "<Environment" not in wxs
