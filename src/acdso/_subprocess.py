"""Cross-platform subprocess helpers enforcing zero visible Windows console popups."""

from __future__ import annotations

import subprocess
import sys


def no_window_creationflags(extra_flags: int = 0) -> int:
    """Return ``CREATE_NO_WINDOW`` combined with ``extra_flags`` on Windows, else ``0``."""
    if sys.platform != "win32":
        return 0
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)) | int(extra_flags)
