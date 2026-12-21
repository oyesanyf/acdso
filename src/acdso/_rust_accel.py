"""Fail-safe loader for the native Rust extension (`acdso._rust_core`).

All Rust kernels are optional at runtime: if the compiled extension is not
present in the active Python environment, ACDSO transparently falls back to its
pure-Python / NumPy / SciPy implementations with zero feature loss.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

_RUST_CORE: Any = None
_LOADED = False


def get_rust_core() -> Optional[Any]:
    """Return the compiled ``acdso._rust_core`` module when available, else ``None``."""
    global _RUST_CORE, _LOADED
    if os.environ.get("ACDSO_DISABLE_RUST", "").strip().lower() in ("1", "true", "yes"):
        return None
    if not _LOADED:
        try:
            from acdso import _rust_core as _rs  # type: ignore[attr-defined]

            _RUST_CORE = _rs
        except Exception:
            _RUST_CORE = None
        _LOADED = True
    return _RUST_CORE


def rust_backend_info() -> Dict[str, Any]:
    """Return diagnostic metadata describing the active numerical backend."""
    rs = get_rust_core()
    if rs is None:
        return {
            "engine": "python-fallback",
            "version": None,
            "rayon_threads": 0,
            "available": False,
        }
    try:
        info = dict(rs.rust_backend_info())
        info["available"] = True
        return info
    except Exception:
        return {
            "engine": "python-fallback",
            "version": None,
            "rayon_threads": 0,
            "available": False,
        }
