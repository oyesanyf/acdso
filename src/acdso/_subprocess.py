"""Cross-platform subprocess helpers enforcing zero visible Windows console popups.

Design invariants:
- Never combines ``CREATE_NO_WINDOW`` (0x08000000) with ``DETACHED_PROCESS`` (0x00000008):
  Win32 ``CreateProcess`` treats those flags as mutually exclusive, which can cause
  Windows to ignore ``CREATE_NO_WINDOW`` and flash a console window.
- Pairs ``CREATE_NO_WINDOW`` with ``STARTUPINFO(dwFlags |= STARTF_USESHOWWINDOW,
  wShowWindow = SW_HIDE)`` on Windows (clean no-op on POSIX).
- Provides ``resolve_windowless_python()`` so background daemons and Windows AtLogOn
  Scheduled Tasks prefer sibling ``pythonw.exe`` (``SUBSYSTEM:WINDOWS``) over
  console-subsystem ``python.exe``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

_WIN_CREATE_NO_WINDOW: int = 0x08000000
_WIN_DETACHED_PROCESS: int = 0x00000008
_WIN_STARTF_USESHOWWINDOW: int = 0x00000001
_WIN_SW_HIDE: int = 0


def _is_win32() -> bool:
    return sys.platform == "win32"


def no_window_creationflags(extra_flags: int = 0) -> int:
    """Return ``CREATE_NO_WINDOW`` safely combined with ``extra_flags`` on Windows, else ``0``.

    Explicitly strips ``DETACHED_PROCESS`` (0x00000008) because Win32 ``CreateProcess``
    forbids combining ``DETACHED_PROCESS`` with ``CREATE_NO_WINDOW``.
    """
    if not _is_win32():
        return 0
    no_win = int(getattr(subprocess, "CREATE_NO_WINDOW", _WIN_CREATE_NO_WINDOW))
    detached = int(getattr(subprocess, "DETACHED_PROCESS", _WIN_DETACHED_PROCESS))
    safe_extra = int(extra_flags) & ~detached
    return no_win | safe_extra


def no_window_startupinfo() -> Any:
    """Return a Win32 ``STARTUPINFO`` forcing ``SW_HIDE`` on Windows, else ``None``."""
    if not _is_win32():
        return None
    si_cls = getattr(subprocess, "STARTUPINFO", None)
    if si_cls is None:
        return None
    si: Any = si_cls()
    si.dwFlags |= int(getattr(subprocess, "STARTF_USESHOWWINDOW", _WIN_STARTF_USESHOWWINDOW))
    si.wShowWindow = int(getattr(subprocess, "SW_HIDE", _WIN_SW_HIDE))
    return si


def no_window_subprocess_kwargs(extra_flags: int = 0) -> Dict[str, Any]:
    """Return ``subprocess`` / ``asyncio.create_subprocess_*`` kwargs suppressing console windows."""
    if not _is_win32():
        return {}
    kwargs: Dict[str, Any] = {"creationflags": no_window_creationflags(extra_flags)}
    si = no_window_startupinfo()
    if si is not None:
        kwargs["startupinfo"] = si
    return kwargs


def resolve_windowless_python(python_exe: Optional[str] = None) -> str:
    """On Windows, prefer sibling ``pythonw.exe`` over ``python.exe`` for headless daemons/tasks."""
    candidate = str(python_exe or sys.executable)
    if not _is_win32():
        return candidate
    p = Path(candidate)
    if p.name.lower() == "python.exe":
        pythonw = p.with_name("pythonw.exe")
        if pythonw.is_file():
            return str(pythonw)
    return candidate


__all__ = [
    "no_window_creationflags",
    "no_window_startupinfo",
    "no_window_subprocess_kwargs",
    "resolve_windowless_python",
]
