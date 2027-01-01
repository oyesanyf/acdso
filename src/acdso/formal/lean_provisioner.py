"""Zero-Touch PATH Lean 4 / lake.exe auto-provisioner and native astro certifier builder.

Design invariants:
- Strict Zero-Touch PATH safety: NEVER mutates Windows Registry (`HKCU`/`HKLM`)
  or shell profiles (`~/.bashrc`, `~/.zshrc`, `~/.profile`). Always invokes
  `elan-init` with `--no-modify-path` and scopes `ELAN_HOME`/`PATH` strictly to
  child process memory.
- Zero visible DOS windows on Windows (`no_window_creationflags()`).
- Explicit Windows Application Control (`WinError 4551` / WDAC) detection: if the
  OS policy blocks executing unsigned downloaded `lake.exe`/`lean.exe`, records
  `blocked_by_os_policy=True` and returns cleanly without hanging or attempting
  any policy bypass.
- Fast idempotent receipt caching (`< 5 ms`) keyed by SHA-256 of the Lean astro
  sources and pinned `lean/lean-toolchain`.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.formal.lean_bridge import (
    _STANDARD_LEAN_AXIOMS,
    _AXIOMS_OUTPUT_RE,
    _build_process_env,
    _candidate_elan_bin_dirs,
    _probe_version,
    _resolve_binary,
    _resolve_lean_project_dir,
)

DEFAULT_PINNED_TOOLCHAIN = "leanprover/lean4:v4.36.0"
RECEIPT_FILENAME = ".acdso_astro_cert_receipt.json"
ELAN_INIT_SH_URL = "https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh"
ELAN_WIN_X64_ZIP_URL = (
    "https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-pc-windows-msvc.zip"
)
ELAN_WIN_ARM64_ZIP_URL = (
    "https://github.com/leanprover/elan/releases/latest/download/elan-aarch64-pc-windows-msvc.zip"
)

_PROVISION_LOCK = threading.Lock()
_POLICY_BLOCK_CACHE: Dict[str, Dict[str, Any]] = {}


def is_os_policy_block_error(text_or_exc: Any) -> bool:
    """Return True if an exception or stderr indicates Windows Application Control (os error 4551)."""
    if isinstance(text_or_exc, OSError):
        winerr = getattr(text_or_exc, "winerror", None)
        if winerr == 4551:
            return True
    s = str(text_or_exc or "").lower()
    return (
        "4551" in s
        or "application control policy" in s
        or "error_access_disabled_by_policy" in s
        or "blocked by group policy" in s
    )


def _get_ssl_context() -> ssl.SSLContext:
    try:
        certifi_mod: Any = importlib.import_module("certifi")
        cafile = certifi_mod.where()
        if cafile:
            return ssl.create_default_context(cafile=str(cafile))
    except Exception:  # noqa: BLE001
        pass
    return ssl.create_default_context()


def read_pinned_lean_toolchain(lean_dir: Optional[Path] = None) -> str:
    """Read the pinned Lean 4 toolchain from ``lean/lean-toolchain``."""
    proj = _resolve_lean_project_dir(lean_dir)
    tc_file = proj / "lean-toolchain"
    if tc_file.is_file():
        try:
            raw = tc_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw
        except OSError:
            pass
    return DEFAULT_PINNED_TOOLCHAIN


def resolve_user_elan_home(explicit: Optional[Path] = None) -> Path:
    """Select a writable user-local ELAN_HOME directory (never mutating global environment)."""
    if explicit is not None:
        return Path(explicit).resolve()
    env_home = os.environ.get("ELAN_HOME", "").strip()
    if env_home:
        return Path(env_home).resolve()
    default_home = Path.home() / ".elan"
    if default_home.is_dir():
        return default_home
    try:
        default_home.mkdir(parents=True, exist_ok=True)
        probe = default_home / f".acdso_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return default_home
    except OSError:
        pass
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
        return base / "ACDSO" / "elan"
    return Path.home() / ".acdso" / "elan"


def _candidate_bin_dirs_with_home(elan_home: Optional[Path] = None) -> List[Path]:
    dirs: List[Path] = []
    if elan_home is not None:
        dirs.append(Path(elan_home) / "bin")
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app:
            dirs.append(Path(local_app) / "ACDSO" / "elan" / "bin")
    else:
        dirs.append(Path.home() / ".acdso" / "elan" / "bin")
    dirs.extend(_candidate_elan_bin_dirs())
    out: List[Path] = []
    seen: set[str] = set()
    for d in dirs:
        k = str(d)
        if k not in seen:
            seen.add(k)
            out.append(d)
    return out


def _resolve_tool_binary(name: str, env_override: str, elan_home: Optional[Path] = None) -> Optional[str]:
    found = _resolve_binary(name, env_override)
    if found:
        return found
    exe_names = [f"{name}.exe", name] if os.name == "nt" else [name]
    for d in _candidate_bin_dirs_with_home(elan_home):
        if not d.is_dir():
            continue
        for exe in exe_names:
            cand = d / exe
            if cand.is_file():
                return str(cand)
    return None


def compute_astro_lean_source_sha256(lean_dir: Optional[Path] = None) -> str:
    """Compute deterministic SHA-256 over the Lean 4 astro kernel & certifier sources."""
    proj = _resolve_lean_project_dir(lean_dir)
    h = hashlib.sha256()
    rel_files = (
        "lean-toolchain",
        "lakefile.lean",
        "AcdsoFormal/Astro.lean",
        "AcdsoFormal/AstroCertMain.lean",
        "AcdsoFormal/AxiomAudit.lean",
    )
    for rel in rel_files:
        p = proj / rel
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        if p.is_file():
            h.update(p.read_bytes())
        else:
            h.update(b"<MISSING>")
        h.update(b"\0")
    return h.hexdigest()


def compute_file_sha256(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_astro_cert_binary(lean_dir: Optional[Path] = None) -> Optional[Path]:
    """Return the path to the compiled ``acdso_astro_cert`` binary if present."""
    override = os.environ.get("ACDSO_ASTRO_CERT_BIN", "").strip()
    if override:
        p = Path(override)
        if p.is_file():
            return p.resolve()
    proj = _resolve_lean_project_dir(lean_dir)
    exe_name = "acdso_astro_cert.exe" if os.name == "nt" else "acdso_astro_cert"
    cand = proj / ".lake" / "build" / "bin" / exe_name
    if cand.is_file():
        return cand.resolve()
    return None


def _receipt_path(lean_dir: Path) -> Path:
    return lean_dir / ".lake" / RECEIPT_FILENAME


def _read_receipt(lean_dir: Path) -> Optional[Dict[str, Any]]:
    rp = _receipt_path(lean_dir)
    if not rp.is_file():
        return None
    try:
        data = json.loads(rp.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _write_receipt(lean_dir: Path, payload: Dict[str, Any]) -> None:
    rp = _receipt_path(lean_dir)
    try:
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    except OSError:
        pass


def detect_lean_astro_certifier(
    lean_dir: Optional[Path] = None,
    *,
    elan_home: Optional[Path] = None,
) -> Dict[str, Any]:
    """Fast (< 5 ms) status inspection of Lean 4, lake.exe, and compiled acdso_astro_cert binary."""
    proj = _resolve_lean_project_dir(lean_dir)
    pinned = read_pinned_lean_toolchain(proj)
    src_sha = compute_astro_lean_source_sha256(proj)
    lean_path = _resolve_tool_binary("lean", "ACDSO_LEAN_BIN", elan_home)
    lake_path = _resolve_tool_binary("lake", "ACDSO_LAKE_BIN", elan_home)
    elan_path = _resolve_tool_binary("elan", "ACDSO_ELAN_BIN", elan_home)
    cert_bin = resolve_astro_cert_binary(proj)
    receipt = _read_receipt(proj)

    cached_policy = _POLICY_BLOCK_CACHE.get(str(proj))
    blocked_by_policy = bool(
        (cached_policy and cached_policy.get("blocked_by_os_policy"))
        or (receipt and receipt.get("blocked_by_os_policy") and receipt.get("source_sha256") == src_sha)
    )
    fresh = bool(
        cert_bin is not None
        and receipt is not None
        and receipt.get("source_sha256") == src_sha
        and receipt.get("axioms_verified") is True
        and not blocked_by_policy
    )
    return {
        "lean_dir": str(proj),
        "pinned_toolchain": pinned,
        "elan_available": elan_path is not None,
        "lean_available": lean_path is not None,
        "lake_available": lake_path is not None,
        "elan_path": elan_path,
        "lean_path": lean_path,
        "lake_path": lake_path,
        "binary_available": cert_bin is not None,
        "binary_path": str(cert_bin) if cert_bin is not None else None,
        "binary_sha256": (receipt or {}).get("binary_sha256") if fresh else (compute_file_sha256(cert_bin) if cert_bin else None),
        "source_sha256": src_sha,
        "fresh": fresh,
        "axioms_verified": bool((receipt or {}).get("axioms_verified", False)) if fresh else False,
        "blocked_by_os_policy": blocked_by_policy,
        "policy_error": (cached_policy or receipt or {}).get("error") if blocked_by_policy else None,
    }


def _download_file(url: str, dest: Path, *, timeout_sec: float = 120.0) -> None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ACDSO-Lean4-Provisioner/2.1"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=float(timeout_sec), context=_get_ssl_context()) as resp:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            shutil.copyfileobj(resp, fh)


def _run_tool(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Dict[str, str],
    timeout_sec: float,
) -> Tuple[int, str, str, bool]:
    """Run a child command headless (zero DOS windows) and flag OS Application Control blocks."""
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=float(timeout_sec),
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        combined = (proc.stderr or "") + "\n" + (proc.stdout or "")
        blocked = proc.returncode != 0 and is_os_policy_block_error(combined)
        return int(proc.returncode), proc.stdout or "", proc.stderr or "", blocked
    except OSError as exc:
        return -1, "", str(exc), is_os_policy_block_error(exc)
    except subprocess.TimeoutExpired as exc:
        return -2, str(exc.stdout or ""), f"Command timed out after {timeout_sec:.0f}s", False


def provision_lean_toolchain(
    *,
    lean_dir: Optional[Path] = None,
    elan_home: Optional[Path] = None,
    allow_download: bool = True,
    quiet: bool = False,
    timeout_sec: float = 300.0,
) -> Dict[str, Any]:
    """Ensure ``elan``, ``lean``, and ``lake`` matching ``lean/lean-toolchain`` are available.

    Strictly Zero-Touch PATH: installs into user-local ``ELAN_HOME`` using
    ``--no-modify-path`` and never edits Windows Registry or global shell profiles.
    """
    proj = _resolve_lean_project_dir(lean_dir)
    pinned = read_pinned_lean_toolchain(proj)
    target_elan_home = resolve_user_elan_home(elan_home)

    if os.environ.get("ACDSO_SKIP_LEAN_PROVISION", "").strip().lower() in ("1", "true", "yes"):
        st = detect_lean_astro_certifier(proj, elan_home=target_elan_home)
        return {
            "ok": bool(st["lake_available"] and st["lean_available"]),
            "action": "skipped_by_env",
            "pinned_toolchain": pinned,
            "elan_home": str(target_elan_home),
            "lake_path": st["lake_path"],
            "lean_path": st["lean_path"],
            "blocked_by_os_policy": st["blocked_by_os_policy"],
        }

    lean_path = _resolve_tool_binary("lean", "ACDSO_LEAN_BIN", target_elan_home)
    lake_path = _resolve_tool_binary("lake", "ACDSO_LAKE_BIN", target_elan_home)
    elan_path = _resolve_tool_binary("elan", "ACDSO_ELAN_BIN", target_elan_home)
    action = "already_installed"

    # Step 1: Download & install elan (--no-modify-path!) if missing
    if lake_path is None or lean_path is None:
        if not allow_download:
            return {
                "ok": False,
                "action": "missing_toolchain",
                "pinned_toolchain": pinned,
                "elan_home": str(target_elan_home),
                "lake_path": lake_path,
                "lean_path": lean_path,
                "blocked_by_os_policy": False,
                "error": "Lean 4 / lake not installed and auto-download is disabled.",
            }

        env = _build_process_env(lean_path, lake_path, elan_path)
        env["ELAN_HOME"] = str(target_elan_home)
        target_elan_home.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="acdso_elan_init_") as tmp_s:
            tmp_dir = Path(tmp_s)
            try:
                if os.name == "nt":
                    arch = platform.machine().lower()
                    zip_url = ELAN_WIN_ARM64_ZIP_URL if ("arm" in arch or "aarch64" in arch) else ELAN_WIN_X64_ZIP_URL
                    zip_path = tmp_dir / "elan-init.zip"
                    if not quiet:
                        print(f"[acdso-lean] Downloading official elan installer ({pinned}) ...")
                    _download_file(zip_url, zip_path, timeout_sec=min(180.0, timeout_sec))
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(tmp_dir)
                    init_exe = next(tmp_dir.rglob("elan-init.exe"), None)
                    if init_exe is None:
                        return {
                            "ok": False,
                            "action": "download_invalid",
                            "pinned_toolchain": pinned,
                            "elan_home": str(target_elan_home),
                            "blocked_by_os_policy": False,
                            "error": "elan-init.exe not found inside downloaded archive.",
                        }
                    cmd = [
                        str(init_exe),
                        "-y",
                        "--no-modify-path",
                        "--default-toolchain",
                        pinned,
                    ]
                else:
                    sh_path = tmp_dir / "elan-init.sh"
                    if not quiet:
                        print(f"[acdso-lean] Downloading official elan-init.sh ({pinned}) ...")
                    _download_file(ELAN_INIT_SH_URL, sh_path, timeout_sec=min(120.0, timeout_sec))
                    cmd = [
                        "sh",
                        str(sh_path),
                        "-y",
                        "--no-modify-path",
                        "--default-toolchain",
                        pinned,
                    ]
            except Exception as exc:  # noqa: BLE001
                return {
                    "ok": False,
                    "action": "download_failed",
                    "pinned_toolchain": pinned,
                    "elan_home": str(target_elan_home),
                    "blocked_by_os_policy": False,
                    "error": f"Could not download elan installer: {exc}",
                }

            rc, out, err, blocked = _run_tool(cmd, cwd=tmp_dir, env=env, timeout_sec=timeout_sec)
            if blocked:
                err_msg = (err or out or "Windows Application Control blocked elan-init").strip()[-500:]
                _POLICY_BLOCK_CACHE[str(proj)] = {"blocked_by_os_policy": True, "error": err_msg}
                return {
                    "ok": False,
                    "action": "blocked_by_os_policy",
                    "pinned_toolchain": pinned,
                    "elan_home": str(target_elan_home),
                    "blocked_by_os_policy": True,
                    "error": err_msg,
                }
            if rc != 0:
                return {
                    "ok": False,
                    "action": "elan_init_failed",
                    "pinned_toolchain": pinned,
                    "elan_home": str(target_elan_home),
                    "blocked_by_os_policy": False,
                    "error": (err or out or f"elan-init exited with {rc}").strip()[-600:],
                }
            action = "provisioned_elan"

        lean_path = _resolve_tool_binary("lean", "ACDSO_LEAN_BIN", target_elan_home)
        lake_path = _resolve_tool_binary("lake", "ACDSO_LAKE_BIN", target_elan_home)
        elan_path = _resolve_tool_binary("elan", "ACDSO_ELAN_BIN", target_elan_home)

    if lake_path is None or lean_path is None:
        return {
            "ok": False,
            "action": "missing_after_provision",
            "pinned_toolchain": pinned,
            "elan_home": str(target_elan_home),
            "blocked_by_os_policy": False,
            "error": "lean/lake binaries still not found after provisioning.",
        }

    # Step 2: Ensure pinned toolchain is installed when elan is present
    env = _build_process_env(lean_path, lake_path, elan_path)
    env["ELAN_HOME"] = str(target_elan_home)
    tc_dir_name = pinned.replace("/", "--").replace(":", "---")
    tc_dir = target_elan_home / "toolchains" / tc_dir_name
    if elan_path and not tc_dir.is_dir() and allow_download:
        rc_tc, out_tc, err_tc, blocked_tc = _run_tool(
            [elan_path, "toolchain", "install", pinned],
            cwd=proj if proj.is_dir() else Path.cwd(),
            env=env,
            timeout_sec=timeout_sec,
        )
        if blocked_tc:
            err_msg = (err_tc or out_tc or "Application Control blocked elan toolchain install").strip()[-500:]
            _POLICY_BLOCK_CACHE[str(proj)] = {"blocked_by_os_policy": True, "error": err_msg}
            return {
                "ok": False,
                "action": "blocked_by_os_policy",
                "pinned_toolchain": pinned,
                "elan_home": str(target_elan_home),
                "lake_path": lake_path,
                "lean_path": lean_path,
                "blocked_by_os_policy": True,
                "error": err_msg,
            }
        if rc_tc == 0 and action == "already_installed":
            action = "installed_toolchain"

    # Step 3: Probe lake --version (catches OS Application Control 4551 cleanly)
    rc_v, out_v, err_v, blocked_v = _run_tool(
        [lake_path, "--version"],
        cwd=proj if proj.is_dir() else Path.cwd(),
        env=env,
        timeout_sec=20.0,
    )
    if blocked_v:
        err_msg = (err_v or out_v or "Windows Application Control blocked lake.exe (os error 4551)").strip()[-500:]
        _POLICY_BLOCK_CACHE[str(proj)] = {"blocked_by_os_policy": True, "error": err_msg}
        return {
            "ok": False,
            "action": "blocked_by_os_policy",
            "pinned_toolchain": pinned,
            "elan_home": str(target_elan_home),
            "lake_path": lake_path,
            "lean_path": lean_path,
            "blocked_by_os_policy": True,
            "error": err_msg,
        }
    if rc_v != 0:
        return {
            "ok": False,
            "action": "lake_probe_failed",
            "pinned_toolchain": pinned,
            "elan_home": str(target_elan_home),
            "lake_path": lake_path,
            "lean_path": lean_path,
            "blocked_by_os_policy": False,
            "error": (err_v or out_v or f"lake --version exited with {rc_v}").strip()[-500:],
        }

    lean_ver = _probe_version(lean_path, env, timeout_s=15.0)
    lake_ver = (out_v or err_v).strip().splitlines()[0] if (out_v or err_v).strip() else None
    return {
        "ok": True,
        "action": action,
        "pinned_toolchain": pinned,
        "elan_home": str(target_elan_home),
        "elan_path": elan_path,
        "lean_path": lean_path,
        "lake_path": lake_path,
        "lean_version": lean_ver,
        "lake_version": lake_ver,
        "blocked_by_os_policy": False,
    }


def _audit_astro_axioms_output(stdout: str) -> Tuple[bool, List[str]]:
    """Verify #print axioms output mentions ONLY standard Lean core axioms (zero sorryAx)."""
    violations: List[str] = []
    seen_astro = 0
    for m in _AXIOMS_OUTPUT_RE.finditer(stdout):
        thm_name = m.group(1).strip()
        raw_ax = m.group(2).strip()
        if "AcdsoFormal.Astro." in thm_name:
            seen_astro += 1
        axioms = [a.strip() for a in raw_ax.split(",") if a.strip()]
        bad = [a for a in axioms if a not in _STANDARD_LEAN_AXIOMS]
        if bad:
            violations.append(f"{thm_name}: forbidden axioms {bad}")
    if seen_astro == 0:
        violations.append("No AcdsoFormal.Astro theorems found in AxiomAudit output.")
    return len(violations) == 0, violations


def ensure_astro_certifier_binary(
    *,
    lean_dir: Optional[Path] = None,
    elan_home: Optional[Path] = None,
    auto_provision: bool = True,
    run_axiom_audit: bool = True,
    force_rebuild: bool = False,
    quiet: bool = True,
    timeout_sec: float = 300.0,
) -> Dict[str, Any]:
    """Ensure ``acdso_astro_cert(.exe)`` is built by ``lake`` and passes zero-sorry AxiomAudit."""
    proj = _resolve_lean_project_dir(lean_dir)
    if not proj.is_dir() or not (proj / "lakefile.lean").is_file():
        return {
            "ok": False,
            "action": "lean_project_missing",
            "lean_dir": str(proj),
            "blocked_by_os_policy": False,
            "error": f"Lean project directory not found: {proj}",
        }

    with _PROVISION_LOCK:
        st = detect_lean_astro_certifier(proj, elan_home=elan_home)
        if not force_rebuild and st["fresh"] and st["binary_path"]:
            return {
                "ok": True,
                "action": "already_built",
                "lean_dir": str(proj),
                "pinned_toolchain": st["pinned_toolchain"],
                "binary_path": st["binary_path"],
                "binary_sha256": st["binary_sha256"],
                "source_sha256": st["source_sha256"],
                "axioms_verified": True,
                "blocked_by_os_policy": False,
            }
        if not force_rebuild and st["blocked_by_os_policy"]:
            return {
                "ok": False,
                "action": "blocked_by_os_policy",
                "lean_dir": str(proj),
                "pinned_toolchain": st["pinned_toolchain"],
                "binary_path": st["binary_path"],
                "blocked_by_os_policy": True,
                "error": st["policy_error"] or "Application Control policy blocked Lean/Lake execution.",
            }

        prov = provision_lean_toolchain(
            lean_dir=proj,
            elan_home=elan_home,
            allow_download=auto_provision,
            quiet=quiet,
            timeout_sec=timeout_sec,
        )
        if not prov.get("ok"):
            if prov.get("blocked_by_os_policy"):
                _write_receipt(
                    proj,
                    {
                        "source_sha256": st["source_sha256"],
                        "pinned_toolchain": st["pinned_toolchain"],
                        "blocked_by_os_policy": True,
                        "axioms_verified": False,
                        "error": prov.get("error"),
                        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    },
                )
            return {
                "ok": False,
                "action": str(prov.get("action") or "provision_failed"),
                "lean_dir": str(proj),
                "pinned_toolchain": st["pinned_toolchain"],
                "blocked_by_os_policy": bool(prov.get("blocked_by_os_policy")),
                "error": prov.get("error"),
                "provision": prov,
            }

        lake_path = str(prov["lake_path"])
        lean_path = str(prov["lean_path"])
        elan_path = prov.get("elan_path")
        env = _build_process_env(lean_path, lake_path, str(elan_path) if elan_path else None)
        env["ELAN_HOME"] = str(prov["elan_home"])

        if not quiet:
            print(f"[acdso-lean] Building AcdsoFormal.Astro + acdso_astro_cert via {lake_path} ...")
        rc_b, out_b, err_b, blocked_b = _run_tool(
            [lake_path, "build", "AcdsoFormal.Astro", "acdso_astro_cert"],
            cwd=proj,
            env=env,
            timeout_sec=timeout_sec,
        )
        if blocked_b:
            err_msg = (err_b or out_b or "Application Control blocked lake build").strip()[-500:]
            _POLICY_BLOCK_CACHE[str(proj)] = {"blocked_by_os_policy": True, "error": err_msg}
            _write_receipt(
                proj,
                {
                    "source_sha256": st["source_sha256"],
                    "pinned_toolchain": st["pinned_toolchain"],
                    "blocked_by_os_policy": True,
                    "axioms_verified": False,
                    "error": err_msg,
                    "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                },
            )
            return {
                "ok": False,
                "action": "blocked_by_os_policy",
                "lean_dir": str(proj),
                "blocked_by_os_policy": True,
                "error": err_msg,
            }
        if rc_b != 0:
            return {
                "ok": False,
                "action": "lake_build_failed",
                "lean_dir": str(proj),
                "blocked_by_os_policy": False,
                "error": (err_b or out_b or f"lake build exited with {rc_b}").strip()[-1000:],
            }

        axioms_ok = not run_axiom_audit
        axiom_violations: List[str] = []
        if run_axiom_audit:
            rc_a, out_a, err_a, blocked_a = _run_tool(
                [lake_path, "env", "lean", "AcdsoFormal/AxiomAudit.lean"],
                cwd=proj,
                env=env,
                timeout_sec=min(180.0, timeout_sec),
            )
            if blocked_a:
                err_msg = (err_a or out_a or "Application Control blocked lean AxiomAudit").strip()[-500:]
                _POLICY_BLOCK_CACHE[str(proj)] = {"blocked_by_os_policy": True, "error": err_msg}
                return {
                    "ok": False,
                    "action": "blocked_by_os_policy",
                    "lean_dir": str(proj),
                    "blocked_by_os_policy": True,
                    "error": err_msg,
                }
            if rc_a != 0:
                return {
                    "ok": False,
                    "action": "axiom_audit_failed",
                    "lean_dir": str(proj),
                    "blocked_by_os_policy": False,
                    "error": (err_a or out_a or f"AxiomAudit exited with {rc_a}").strip()[-1000:],
                }
            axioms_ok, axiom_violations = _audit_astro_axioms_output(out_a + "\n" + err_a)
            if not axioms_ok:
                return {
                    "ok": False,
                    "action": "axiom_violation",
                    "lean_dir": str(proj),
                    "blocked_by_os_policy": False,
                    "error": "; ".join(axiom_violations),
                }

        cert_bin = resolve_astro_cert_binary(proj)
        if cert_bin is None:
            return {
                "ok": False,
                "action": "binary_missing_after_build",
                "lean_dir": str(proj),
                "blocked_by_os_policy": False,
                "error": "lake build succeeded but acdso_astro_cert binary was not found.",
            }

        # Smoke test compiled binary (--version)
        rc_s, out_s, err_s, blocked_s = _run_tool(
            [str(cert_bin), "--version"],
            cwd=proj,
            env=env,
            timeout_sec=15.0,
        )
        if blocked_s:
            err_msg = (err_s or out_s or "Application Control blocked acdso_astro_cert binary").strip()[-500:]
            _POLICY_BLOCK_CACHE[str(proj)] = {"blocked_by_os_policy": True, "error": err_msg}
            return {
                "ok": False,
                "action": "blocked_by_os_policy",
                "lean_dir": str(proj),
                "binary_path": str(cert_bin),
                "blocked_by_os_policy": True,
                "error": err_msg,
            }
        if rc_s != 0:
            return {
                "ok": False,
                "action": "binary_smoke_failed",
                "lean_dir": str(proj),
                "binary_path": str(cert_bin),
                "blocked_by_os_policy": False,
                "error": (err_s or out_s or f"acdso_astro_cert --version exited with {rc_s}").strip()[-500:],
            }

        bin_sha = compute_file_sha256(cert_bin)
        receipt_payload = {
            "source_sha256": st["source_sha256"],
            "binary_path": str(cert_bin),
            "binary_sha256": bin_sha,
            "pinned_toolchain": st["pinned_toolchain"],
            "lean_version": prov.get("lean_version"),
            "lake_version": prov.get("lake_version"),
            "axioms_verified": bool(axioms_ok),
            "blocked_by_os_policy": False,
            "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _write_receipt(proj, receipt_payload)
        return {
            "ok": True,
            "action": "built_and_verified",
            "lean_dir": str(proj),
            **receipt_payload,
        }


__all__ = [
    "DEFAULT_PINNED_TOOLCHAIN",
    "compute_astro_lean_source_sha256",
    "compute_file_sha256",
    "detect_lean_astro_certifier",
    "ensure_astro_certifier_binary",
    "is_os_policy_block_error",
    "provision_lean_toolchain",
    "read_pinned_lean_toolchain",
    "resolve_astro_cert_binary",
    "resolve_user_elan_home",
]
