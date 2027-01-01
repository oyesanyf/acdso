"""Non-Sleeping 24/7 Swarm Supervisor, Keep-Awake Guard & Daemon Lifecycle Controller.

Architecture:
- ``KeepAwakeGuard`` uses Win32 ``SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)``
  so Windows stays awake while the discovery swarm is active, cleanly restoring
  ``ES_CONTINUOUS`` on shutdown (graceful no-op on Linux/macOS).
- ``SwarmCoordinator`` runs all enabled discovery tracks concurrently across a bounded
  ``ThreadPoolExecutor`` with per-track ``threading.Semaphore`` concurrency limits.
- **No Idle Sleeping**: default ``cycle_sleep_sec = 0.0``. As soon as a work unit finishes,
  the next begins immediately while the computer is on. Only applies short interruptible
  backoff when every active track reports rate-limit/breaker/empty-queue backoff, and
  re-tries automatically once cooldown expires without ever exiting.
- Clean PID lockfile (``swarm_daemon.pid``), ``daemon_state.json``, and graceful shutdown
  via ``SIGTERM`` / ``SIGINT`` / ``stop.flag``.
- Windows ``AtLogOn`` Scheduled Task registration (``ACDSO-24x7-Discovery-Swarm``) with
  ZERO Registry ``Environment`` or ``PATH`` mutations.
"""

from __future__ import annotations

import ctypes
import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from acdso._subprocess import (
    no_window_creationflags,
    no_window_startupinfo,
    resolve_windowless_python,
)
from acdso.swarm.agents import (
    AstroHunterAgent,
    AstroVetterAgent,
    LiteratureSynthesizerAgent,
    MinervaHarvesterAgent,
    MinervaPhysicistAgent,
    ScientificStrategistAgent,
    SwarmAgentConfig,
    SwarmProgressBar,
    SwarmSentinelAgent,
    _console_log,
)
from acdso.swarm.blackboard import (
    DEFAULT_LOCAL_SWARM_ROOT,
    SwarmBlackboard,
    sanitize_clean_text,
    strict_json_dumps,
    utc_now_iso,
)
from acdso.swarm.publisher import (
    DEFAULT_EXPECTED_REMOTE_SLUG,
    DEFAULT_PUBLISH_BRANCH,
    SwarmReportPublisher,
    resolve_default_repo_root,
)

ES_CONTINUOUS: int = 0x80000000
ES_SYSTEM_REQUIRED: int = 0x00000001
DEFAULT_AUTOSTART_TASK_NAME: str = "ACDSO-24x7-Discovery-Swarm"


def _is_windows() -> bool:
    return sys.platform.startswith("win")


class KeepAwakeGuard:
    """Context manager preventing Windows idle sleep while the 24/7 swarm is active."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled: bool = bool(enabled)
        self.platform_supported: bool = _is_windows()
        self.active: bool = False
        self.last_state_code: Optional[int] = None

    def _set_execution_state(self, flags: int) -> Optional[int]:
        if not self.platform_supported:
            return None
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        kernel32 = getattr(windll, "kernel32", None)
        if kernel32 is None:
            return None
        setter = getattr(kernel32, "SetThreadExecutionState", None)
        if setter is None:
            return None
        try:
            res = int(setter(ctypes.c_uint(flags)))
            return res
        except Exception:
            return None

    def acquire(self) -> bool:
        if not self.enabled or not self.platform_supported:
            self.active = False
            return False
        code = self._set_execution_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        self.last_state_code = code
        self.active = code is not None and code != 0
        return self.active

    def release(self) -> None:
        if self.active and self.platform_supported:
            self.last_state_code = self._set_execution_state(ES_CONTINUOUS)
        self.active = False

    def __enter__(self) -> KeepAwakeGuard:
        self.acquire()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


def normalize_tracks(tracks: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    """Normalize track selectors (``both``, ``all``, ``astro``, ``minerva``, etc.)."""
    if isinstance(tracks, str):
        raw = [t.strip().lower() for t in tracks.split(",") if t.strip()]
    else:
        raw = [str(t).strip().lower() for t in tracks if str(t).strip()]
    out: List[str] = []
    for tok in raw:
        if tok in ("both", "all"):
            for item in ("astro", "minerva", "literature", "sentinel"):
                if item not in out:
                    out.append(item)
        elif tok in ("astro", "minerva", "literature", "strategist", "autoresearch", "sentinel"):
            if tok not in out:
                out.append(tok)
    if not out:
        return ("astro", "minerva", "literature", "sentinel")
    if "sentinel" not in out:
        out.append("sentinel")
    return tuple(out)


@dataclass
class SwarmConfig:
    """Configuration for the non-sleeping ACDSO 24/7 autonomous discovery swarm."""

    local_root: Path = DEFAULT_LOCAL_SWARM_ROOT
    repo_root: Optional[Path] = None
    blackboard_path: Optional[Path] = None
    tracks: Tuple[str, ...] = ("astro", "minerva", "literature", "sentinel")
    cycle_sleep_sec: float = 0.0  # Non-sleeping invariant: 0.0 idle sleep
    backoff_base_sec: float = 2.0
    backoff_max_sec: float = 60.0
    min_free_disk_gb: float = 25.0
    max_workers: int = 0
    astro_batch: int = 1
    astro_workers: int = 1
    track_timeout_sec: float = 600.0
    console_progress: bool = False
    use_tqdm: bool = True
    keep_awake: bool = True
    auto_git_commit: bool = True
    auto_git_push: bool = True
    publish_branch: str = DEFAULT_PUBLISH_BRANCH
    expected_remote_slug: str = DEFAULT_EXPECTED_REMOTE_SLUG
    use_publish_worktree: bool = True
    literature_interval_sec: float = 1800.0
    sentinel_interval_sec: float = 60.0
    enable_periodic_canary: bool = True
    canary_interval_sec: float = 1800.0
    canary_initial_delay_sec: float = 120.0
    agent_config: Optional[SwarmAgentConfig] = None

    def resolved_repo_root(self) -> Path:
        return self.repo_root.resolve() if self.repo_root is not None else resolve_default_repo_root()

    def resolved_blackboard_path(self) -> Path:
        if self.blackboard_path is not None:
            return Path(self.blackboard_path)
        return Path(self.local_root) / "swarm_blackboard.sqlite3"

    def resolved_max_workers(self) -> int:
        if self.max_workers > 0:
            return int(self.max_workers)
        cpus = os.cpu_count() or 4
        return max(4, min(8, cpus))


def _read_available_ram_gb() -> Tuple[float, float]:
    """Return ``(free_ram_gb, total_ram_gb)`` using runtime available memory (never total-only)."""
    try:
        psutil_mod = importlib.import_module("psutil")
        vm = psutil_mod.virtual_memory()
        return (
            max(0.5, float(vm.available) / (1024.0**3)),
            max(0.5, float(vm.total) / (1024.0**3)),
        )
    except Exception:
        pass

    if _is_windows():
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            windll = getattr(ctypes, "windll", None)
            if windll is not None and windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    max(0.5, float(stat.ullAvailPhys) / (1024.0**3)),
                    max(0.5, float(stat.ullTotalPhys) / (1024.0**3)),
                )
        except Exception:
            pass
    else:
        try:
            meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            avail_kb: Optional[float] = None
            tot_kb: Optional[float] = None
            for ln in meminfo.splitlines():
                if ln.startswith("MemAvailable:"):
                    avail_kb = float(ln.split()[1])
                elif ln.startswith("MemTotal:"):
                    tot_kb = float(ln.split()[1])
            if avail_kb is not None and tot_kb is not None:
                return (max(0.5, avail_kb / (1024.0**2)), max(0.5, tot_kb / (1024.0**2)))
        except Exception:
            pass

    return (8.0, 16.0)


def calibrate_swarm_compute_defaults(
    *,
    free_ram_gb: Optional[float] = None,
    total_ram_gb: Optional[float] = None,
    cpu_count: Optional[int] = None,
) -> Dict[str, Any]:
    """Calibrate recommended ``astro_batch`` & ``astro_workers`` from runtime free RAM and CPUs.

    Strictly sizes against **runtime available RAM** (never total physical RAM) and caps
    concurrent astro threads safely so NASA MAST / ESA Gaia TAP services stay responsive.
    """
    detected_free, detected_total = _read_available_ram_gb()
    free_gb = max(0.5, float(free_ram_gb) if free_ram_gb is not None else detected_free)
    tot_gb = max(free_gb, float(total_ram_gb) if total_ram_gb is not None else detected_total)
    cpus = max(1, int(cpu_count) if cpu_count is not None else int(os.cpu_count() or 4))

    if free_gb >= 48.0 and cpus >= 8:
        tier = "workstation_high_ram"
        workers = 6
        batch = 6
        max_safe = 8
        note = "capped at 6 default (max 8) for MAST/Gaia rate limits"
    elif free_gb >= 16.0 and cpus >= 4:
        tier = "desktop_standard"
        workers = 4
        batch = 4
        max_safe = 6
        note = "balanced desktop throughput"
    elif free_gb >= 8.0 and cpus >= 2:
        tier = "laptop_balanced"
        workers = 2
        batch = 2
        max_safe = 4
        note = "memory-conscious concurrency"
    else:
        tier = "low_memory_safe"
        workers = 1
        batch = 1
        max_safe = 2
        note = "anti-OOM low-free-RAM guard"

    return {
        "free_ram_gb": round(free_gb, 2),
        "total_ram_gb": round(tot_gb, 2),
        "cpu_count": cpus,
        "tier": tier,
        "recommended_astro_batch": batch,
        "recommended_astro_workers": workers,
        "max_safe_workers": max_safe,
        "reason": f"{free_gb:.1f} GB free / {tot_gb:.0f} GB RAM · {cpus} CPUs -> {batch} stars/cycle x {workers} workers ({note})",
    }


def pid_is_alive(pid: int) -> bool:
    """Check whether OS process ``pid`` is currently alive (cross-platform)."""
    if pid <= 0:
        return False
    try:
        psutil_mod = importlib.import_module("psutil")
        if not bool(psutil_mod.pid_exists(pid)):
            return False
        proc = psutil_mod.Process(pid)
        return str(proc.status()) != str(getattr(psutil_mod, "STATUS_ZOMBIE", "zombie"))
    except Exception:
        pass

    if _is_windows():
        windll = getattr(ctypes, "windll", None)
        if windll is not None:
            try:
                # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
                handle = windll.kernel32.OpenProcess(0x1000, False, int(pid))
                if not handle:
                    return False
                try:
                    exit_code = ctypes.c_ulong(0)
                    ok = windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                    # STILL_ACTIVE = 259
                    return bool(ok) and int(exit_code.value) == 259
                finally:
                    windll.kernel32.CloseHandle(handle)
            except Exception:
                return False
        return False

    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _pid_file(local_root: Path) -> Path:
    return local_root / "swarm_daemon.pid"


def _state_file(local_root: Path) -> Path:
    return local_root / "daemon_state.json"


def _stop_flag_file(local_root: Path) -> Path:
    return local_root / "stop.flag"


def _write_daemon_state(local_root: Path, state: Mapping[str, Any]) -> None:
    """Atomically write ``daemon_state.json`` with Windows lock-retry safety.

    On Windows, concurrent readers (such as the WebUI polling ``/api/swarm/status``
    or antivirus scanners) can transiently hold a read handle on ``daemon_state.json``,
    causing ``os.replace`` to raise ``PermissionError`` (WinError 5). Retry with a
    unique temp file and fall back cleanly so a transient lock never kills a 24/7 loop.
    """
    local_root.mkdir(parents=True, exist_ok=True)
    sf = _state_file(local_root)
    payload = strict_json_dumps(dict(state), indent=2) + "\n"
    tmp = local_root / f"daemon_state.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        tmp.write_text(payload, encoding="utf-8")
        replaced = False
        for attempt in range(10):
            try:
                os.replace(tmp, sf)
                replaced = True
                break
            except (PermissionError, OSError):
                if attempt < 9:
                    time.sleep(0.03 * float(attempt + 1))
        if not replaced:
            try:
                sf.write_text(payload, encoding="utf-8")
            except OSError:
                pass
    except OSError:
        pass
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def get_daemon_status(local_root: Optional[Path] = None) -> Dict[str, Any]:
    """Return live daemon PID status, state JSON, and stop-flag status."""
    root = Path(local_root) if local_root is not None else DEFAULT_LOCAL_SWARM_ROOT
    pf = _pid_file(root)
    sf = _state_file(root)
    stop_flag = _stop_flag_file(root)

    pid: Optional[int] = None
    if pf.is_file():
        try:
            pid = int(pf.read_text(encoding="utf-8").strip())
        except (ValueError, OSError):
            pid = None

    running = pid is not None and pid_is_alive(pid)
    state_data: Dict[str, Any] = {}
    if sf.is_file():
        try:
            loaded = json.loads(sf.read_text(encoding="utf-8"))
            if isinstance(loaded, Mapping):
                state_data = dict(loaded)
        except (json.JSONDecodeError, OSError):
            state_data = {}

    return {
        "local_root": str(root),
        "running": running,
        "pid": pid,
        "pid_file": str(pf),
        "state_file": str(sf),
        "stop_flag_present": stop_flag.exists(),
        "state": state_data,
    }


def request_daemon_stop(
    local_root: Optional[Path] = None,
    *,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """Gracefully signal a running 24/7 swarm daemon to stop via ``stop.flag`` and wait."""
    root = Path(local_root) if local_root is not None else DEFAULT_LOCAL_SWARM_ROOT
    root.mkdir(parents=True, exist_ok=True)
    status = get_daemon_status(root)
    pid = status.get("pid")

    sf_stop = _stop_flag_file(root)
    sf_stop.write_text(utc_now_iso() + "\n", encoding="utf-8")

    if not status["running"] or pid is None:
        pf = _pid_file(root)
        if pf.exists():
            try:
                pf.unlink()
            except OSError:
                pass
        return {
            "stopped": True,
            "was_running": False,
            "pid": pid,
            "message": "Daemon was not running; cleaned up stale PID file if present.",
        }

    deadline = time.monotonic() + max(0.5, float(timeout_sec))
    while time.monotonic() < deadline:
        if not pid_is_alive(int(pid)):
            return {
                "stopped": True,
                "was_running": True,
                "pid": int(pid),
                "message": "Daemon stopped gracefully via stop.flag.",
            }
        time.sleep(0.2)

    # Graceful timeout expired: send SIGTERM / terminate
    try:
        os.kill(int(pid), signal.SIGTERM)
    except OSError:
        pass
    time.sleep(0.5)
    still_alive = pid_is_alive(int(pid))
    return {
        "stopped": not still_alive,
        "was_running": True,
        "pid": int(pid),
        "message": (
            "Daemon terminated after SIGTERM."
            if not still_alive
            else "Stop signal sent; process still shutting down."
        ),
    }


def spawn_daemon_process(
    *,
    local_root: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    tracks: str = "both",
    keep_awake: bool = True,
    git_push: bool = True,
    astro_batch: Optional[int] = None,
    astro_workers: Optional[int] = None,
    python_exe: Optional[str] = None,
) -> Dict[str, Any]:
    """Launch ``scripts/acdso_swarm_daemon.py --run-forever`` as a detached background process."""
    root = Path(local_root) if local_root is not None else DEFAULT_LOCAL_SWARM_ROOT
    repo = Path(repo_root).resolve() if repo_root is not None else resolve_default_repo_root()
    root.mkdir(parents=True, exist_ok=True)

    current = get_daemon_status(root)
    if current["running"]:
        return {
            "started": False,
            "already_running": True,
            "pid": current["pid"],
            "message": f"ACDSO 24/7 swarm daemon is already running (PID {current['pid']}).",
        }

    daemon_script = repo / "scripts" / "acdso_swarm_daemon.py"
    if not daemon_script.is_file():
        raise FileNotFoundError(f"Swarm daemon script not found: {daemon_script}")

    py = resolve_windowless_python(python_exe or sys.executable)
    cmd: List[str] = [
        py,
        str(daemon_script),
        "--run-forever",
        "--no-tqdm",
        "--local-root",
        str(root),
        "--repo-root",
        str(repo),
        "--tracks",
        str(tracks),
    ]
    eff_batch = int(astro_batch) if astro_batch is not None and int(astro_batch) >= 1 else 0
    eff_workers = int(astro_workers) if astro_workers is not None and int(astro_workers) >= 1 else 0
    if eff_batch <= 0 or eff_workers <= 0:
        cal = calibrate_swarm_compute_defaults()
        if eff_batch <= 0:
            eff_batch = int(cal["recommended_astro_batch"])
        if eff_workers <= 0:
            eff_workers = int(cal["recommended_astro_workers"])
    cmd.extend(["--astro-batch", str(max(1, min(16, eff_batch)))])
    cmd.extend(["--astro-workers", str(max(1, min(8, eff_workers)))])
    if not keep_awake:
        cmd.append("--no-keep-awake")
    if not git_push:
        cmd.append("--no-git-push")

    log_dir = root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "swarm_daemon.log"

    # Remove stale stop flag prior to launch
    sf_stop = _stop_flag_file(root)
    if sf_stop.exists():
        try:
            sf_stop.unlink()
        except OSError:
            pass

    creationflags = (
        no_window_creationflags(int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)))
        if _is_windows()
        else 0
    )
    startupinfo = no_window_startupinfo() if _is_windows() else None
    start_new_session = not _is_windows()

    with log_file.open("a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=log_fh,
            creationflags=creationflags,
            startupinfo=startupinfo,
            start_new_session=start_new_session,
        )

    return {
        "started": True,
        "already_running": False,
        "pid": int(proc.pid),
        "command": cmd,
        "log_file": str(log_file),
        "message": f"Spawned detached ACDSO 24/7 swarm daemon (PID {proc.pid}).",
    }


def _ps_single_quote(value: str) -> str:
    """Safely escape a string for embedding inside PowerShell single quotes."""
    return sanitize_clean_text(str(value)).replace("'", "''")


def install_windows_autostart(
    *,
    repo_root: Optional[Path] = None,
    local_root: Optional[Path] = None,
    task_name: str = DEFAULT_AUTOSTART_TASK_NAME,
    tracks: str = "both",
    keep_awake: bool = True,
    git_push: bool = True,
    python_exe: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Register a Windows ``AtLogOn`` Scheduled Task with restart-on-failure (zero PATH/Registry edits)."""
    repo = Path(repo_root).resolve() if repo_root is not None else resolve_default_repo_root()
    root = Path(local_root) if local_root is not None else DEFAULT_LOCAL_SWARM_ROOT
    daemon_script = repo / "scripts" / "acdso_swarm_daemon.py"
    py = resolve_windowless_python(python_exe or sys.executable)
    clean_task_name = sanitize_clean_text(str(task_name)).strip() or DEFAULT_AUTOSTART_TASK_NAME

    arg_parts: List[str] = [
        f'"{daemon_script}"',
        "--run-forever",
        "--no-tqdm",
        "--local-root",
        f'"{root}"',
        "--repo-root",
        f'"{repo}"',
        "--tracks",
        str(tracks),
    ]
    if not keep_awake:
        arg_parts.append("--no-keep-awake")
    if not git_push:
        arg_parts.append("--no-git-push")
    arguments = " ".join(arg_parts)

    # PowerShell Register-ScheduledTask snippet (single-quoted safe, zero Registry Environment mutations)
    ps_script = (
        f"$action = New-ScheduledTaskAction -Execute '{_ps_single_quote(py)}' "
        f"-Argument '{_ps_single_quote(arguments)}' -WorkingDirectory '{_ps_single_quote(str(repo))}'; "
        "$trigger = New-ScheduledTaskTrigger -AtLogOn; "
        "$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries "
        "-ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) "
        "-StartWhenAvailable; "
        f"Register-ScheduledTask -TaskName '{_ps_single_quote(clean_task_name)}' -Action $action -Trigger $trigger "
        "-Settings $settings -Description 'ACDSO Non-Sleeping 24/7 Autonomous Scientific Discovery Swarm' -Force | Out-Null"
    )

    if dry_run or not _is_windows():
        return {
            "installed": False,
            "dry_run": bool(dry_run),
            "platform": sys.platform,
            "task_name": clean_task_name,
            "command": [
                "powershell.exe",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-ExecutionPolicy",
                "Bypass",
                "-Command",
                ps_script,
            ],
            "message": (
                "Dry-run autostart command generated."
                if dry_run
                else "Windows Scheduled Task autostart is only supported on Windows."
            ),
        }

    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-Command",
            ps_script,
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        creationflags=no_window_creationflags(),
        startupinfo=no_window_startupinfo(),
    )
    ok = proc.returncode == 0
    return {
        "installed": ok,
        "dry_run": False,
        "platform": sys.platform,
        "task_name": clean_task_name,
        "returncode": int(proc.returncode),
        "stdout": sanitize_clean_text(proc.stdout.strip()),
        "stderr": sanitize_clean_text(proc.stderr.strip()),
        "message": (
            f"Installed Windows AtLogOn Scheduled Task '{clean_task_name}'."
            if ok
            else f"Failed to install Scheduled Task '{clean_task_name}': {proc.stderr.strip()}"
        ),
    }


def remove_windows_autostart(
    *,
    task_name: str = DEFAULT_AUTOSTART_TASK_NAME,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Remove the Windows ``ACDSO-24x7-Discovery-Swarm`` Scheduled Task cleanly."""
    cmd = ["schtasks", "/Delete", "/TN", task_name, "/F"]
    if dry_run or not _is_windows():
        return {
            "removed": False,
            "dry_run": bool(dry_run),
            "platform": sys.platform,
            "task_name": task_name,
            "command": cmd,
            "message": (
                "Dry-run remove-autostart command generated."
                if dry_run
                else "Windows Scheduled Task removal is only supported on Windows."
            ),
        }

    proc = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30.0,
        creationflags=no_window_creationflags(),
        startupinfo=no_window_startupinfo(),
    )
    ok = proc.returncode == 0
    return {
        "removed": ok,
        "dry_run": False,
        "platform": sys.platform,
        "task_name": task_name,
        "returncode": int(proc.returncode),
        "stdout": sanitize_clean_text(proc.stdout.strip()),
        "stderr": sanitize_clean_text(proc.stderr.strip()),
        "message": (
            f"Removed Windows Scheduled Task '{task_name}'."
            if ok
            else f"Could not remove Scheduled Task '{task_name}': {proc.stderr.strip()}"
        ),
    }


class SwarmCoordinator:
    """Non-sleeping, semaphore-bounded concurrent supervisor for all 6 ACDSO swarm agents."""

    def __init__(
        self,
        config: Optional[SwarmConfig] = None,
        *,
        blackboard: Optional[SwarmBlackboard] = None,
        publisher: Optional[SwarmReportPublisher] = None,
    ) -> None:
        self.config: SwarmConfig = config or SwarmConfig()
        self.local_root: Path = Path(self.config.local_root)
        self.repo_root: Path = self.config.resolved_repo_root()
        self.local_root.mkdir(parents=True, exist_ok=True)

        self._owns_blackboard: bool = blackboard is None
        self.blackboard: SwarmBlackboard = (
            blackboard if blackboard is not None else SwarmBlackboard(self.config.resolved_blackboard_path())
        )
        self.publisher: SwarmReportPublisher = (
            publisher
            if publisher is not None
            else SwarmReportPublisher(
                local_root=self.local_root,
                repo_root=self.repo_root,
                expected_remote_slug=self.config.expected_remote_slug,
                publish_branch=self.config.publish_branch,
                auto_git_commit=self.config.auto_git_commit,
                auto_git_push=self.config.auto_git_push,
                use_publish_worktree=self.config.use_publish_worktree,
            )
        )

        agent_cfg = self.config.agent_config or SwarmAgentConfig(
            local_root=self.local_root,
            repo_root=self.repo_root,
            min_free_disk_gb=self.config.min_free_disk_gb,
            max_astro_batch=max(1, int(self.config.astro_batch)),
            astro_workers=max(1, int(self.config.astro_workers)),
            enable_periodic_canary=bool(self.config.enable_periodic_canary),
            canary_interval_sec=float(self.config.canary_interval_sec),
            canary_initial_delay_sec=float(self.config.canary_initial_delay_sec),
            console_progress=bool(self.config.console_progress),
            use_tqdm=bool(self.config.use_tqdm),
        )
        self.agent_config: SwarmAgentConfig = agent_cfg

        # Instantiate all 7 specialist agents (6 core discovery + cognitive LLM Fusion strategist)
        self.astro_hunter = AstroHunterAgent(self.blackboard, self.publisher, agent_cfg)
        self.astro_vetter = AstroVetterAgent(self.blackboard, self.publisher, agent_cfg)
        self.minerva_harvester = MinervaHarvesterAgent(self.blackboard, self.publisher, agent_cfg)
        self.minerva_physicist = MinervaPhysicistAgent(self.blackboard, self.publisher, agent_cfg)
        self.literature_synthesizer = LiteratureSynthesizerAgent(self.blackboard, self.publisher, agent_cfg)
        self.scientific_strategist = ScientificStrategistAgent(self.blackboard, self.publisher, agent_cfg)
        self.swarm_sentinel = SwarmSentinelAgent(self.blackboard, self.publisher, agent_cfg)

        self._track_semaphores: Dict[str, threading.Semaphore] = {
            "astro": threading.Semaphore(1),
            "minerva": threading.Semaphore(1),
            "literature": threading.Semaphore(1),
            "strategist": threading.Semaphore(1),
            "autoresearch": threading.Semaphore(1),
            "sentinel": threading.Semaphore(1),
        }

        # Non-blocking one-shot Lean 4 / lake.exe auto-provisioning for fresh computers when
        # hunting planets (strictly Zero-Touch --no-modify-path; skips under pytest or opt-out).
        if (
            "astro" in normalize_tracks(self.config.tracks)
            and "PYTEST_CURRENT_TEST" not in os.environ
            and os.environ.get("ACDSO_SKIP_LEAN_PROVISION", "").strip().lower() not in ("1", "true", "yes")
            and (self.repo_root / "lean" / "lakefile.lean").is_file()
        ):
            def _bg_provision_lean() -> None:
                try:
                    from acdso.formal.lean_provisioner import ensure_astro_certifier_binary

                    ensure_astro_certifier_binary(
                        lean_dir=self.repo_root / "lean",
                        auto_provision=True,
                        run_axiom_audit=True,
                        quiet=True,
                    )
                except Exception:  # noqa: BLE001
                    pass

            threading.Thread(
                target=_bg_provision_lean,
                name="acdso_lean_provisioner",
                daemon=True,
            ).start()
        self._autoresearch_agent: Any = None
        self._stop_event = threading.Event()
        self._last_track_run: Dict[str, float] = {}

    def close(self) -> None:
        if self._owns_blackboard:
            self.blackboard.close()

    def __enter__(self) -> SwarmCoordinator:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def request_stop(self) -> None:
        self._stop_event.set()

    def _run_track(self, track: str) -> Dict[str, Any]:
        sem = self._track_semaphores.get(track)
        if sem is None:
            return {"track": track, "status": "unknown_track", "items_processed": 0, "needs_backoff": True}
        if not sem.acquire(blocking=False):
            return {"track": track, "status": "busy_prev_cycle", "items_processed": 0, "needs_backoff": True}
        try:
            if track == "astro":
                hunt = self.astro_hunter.run_cycle()
                vet = self.astro_vetter.run_cycle()
                items = int(hunt.get("items_processed") or 0) + int(vet.get("items_processed") or 0)
                needs_backoff = bool(hunt.get("needs_backoff")) and bool(vet.get("needs_backoff"))
                return {
                    "track": "astro",
                    "status": "ok",
                    "items_processed": items,
                    "needs_backoff": needs_backoff,
                    "hunter": hunt,
                    "vetter": vet,
                }
            if track == "minerva":
                harv = self.minerva_harvester.run_cycle()
                phys = self.minerva_physicist.run_cycle()
                items = int(harv.get("items_processed") or 0) + int(phys.get("items_processed") or 0)
                needs_backoff = bool(harv.get("needs_backoff")) and bool(phys.get("needs_backoff"))
                return {
                    "track": "minerva",
                    "status": "ok",
                    "items_processed": items,
                    "needs_backoff": needs_backoff,
                    "harvester": harv,
                    "physicist": phys,
                }
            if track == "literature":
                # Run cognitive strategist FIRST so LiteratureSynthesizerAgent embeds the fresh
                # fused plain-language briefing in the combined digest and writes latest_digest last
                strat = self.scientific_strategist.run_cycle()
                lit = self.literature_synthesizer.run_cycle()
                items = int(lit.get("items_processed") or 0) + int(strat.get("items_processed") or 0)
                return {
                    "track": "literature",
                    "status": str(lit.get("status") or "ok"),
                    "items_processed": items,
                    "needs_backoff": bool(lit.get("needs_backoff")) and bool(strat.get("needs_backoff")),
                    "synthesizer": lit,
                    "strategist": strat,
                }
            if track == "strategist":
                strat = self.scientific_strategist.run_cycle()
                return {
                    "track": "strategist",
                    "status": str(strat.get("status") or "ok"),
                    "items_processed": int(strat.get("items_processed") or 0),
                    "needs_backoff": bool(strat.get("needs_backoff")),
                    "strategist": strat,
                }
            if track == "autoresearch":
                if self._autoresearch_agent is None:
                    from acdso.autoresearch.agent import AutoresearchAgent

                    self._autoresearch_agent = AutoresearchAgent(
                        blackboard=self.blackboard,
                        local_root=self.local_root,
                        repo_root=self.repo_root,
                        ollama_base_url=self.agent_config.ollama_base_url,
                    )
                ar_out = self._autoresearch_agent.run_cycle()
                return {
                    "track": "autoresearch",
                    "status": str(ar_out.get("status") or "ok"),
                    "items_processed": int(ar_out.get("items_processed") or 0),
                    "needs_backoff": bool(ar_out.get("needs_backoff")),
                    "autoresearch": ar_out,
                }
            if track == "sentinel":
                sent = self.swarm_sentinel.run_cycle()
                return {
                    "track": "sentinel",
                    "status": str(sent.get("status") or "ok"),
                    "items_processed": int(sent.get("items_processed") or 0),
                    "needs_backoff": False,
                    "sentinel": sent,
                }
            return {"track": track, "status": "unknown_track", "items_processed": 0, "needs_backoff": True}
        finally:
            sem.release()

    def run_once(self, *, tracks: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        """Execute one concurrent multi-agent discovery cycle across ``tracks`` with bounded timeouts."""
        selected = normalize_tracks(tracks if tracks is not None else self.config.tracks)
        t0 = time.monotonic()
        results: Dict[str, Dict[str, Any]] = {}
        max_w = max(1, min(self.config.resolved_max_workers(), len(selected)))
        track_to = float(self.config.track_timeout_sec)
        wait_limit: Optional[float] = track_to if track_to > 0.0 else None

        pool = ThreadPoolExecutor(max_workers=max_w, thread_name_prefix="acdso_swarm")
        try:
            futures: Dict[Future[Dict[str, Any]], str] = {
                pool.submit(self._run_track, tr): tr for tr in selected
            }
            done, not_done = futures_wait(futures.keys(), timeout=wait_limit)
            for fut in done:
                tr = futures[fut]
                try:
                    results[tr] = fut.result()
                except Exception as exc:  # noqa: BLE001
                    results[tr] = {
                        "track": tr,
                        "status": "error",
                        "items_processed": 0,
                        "needs_backoff": True,
                        "error": sanitize_clean_text(str(exc)),
                    }
                self._last_track_run[tr] = time.monotonic()
            for fut in not_done:
                fut.cancel()
                tr = futures[fut]
                results[tr] = {
                    "track": tr,
                    "status": "timeout",
                    "items_processed": 0,
                    "needs_backoff": True,
                    "error": f"Track '{tr}' exceeded safety timeout ({track_to:.1f}s)",
                }
                self._last_track_run[tr] = time.monotonic()
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        total_items = sum(int(r.get("items_processed") or 0) for r in results.values())
        return {
            "timestamp_utc": utc_now_iso(),
            "tracks": list(selected),
            "elapsed_sec": round(time.monotonic() - t0, 4),
            "total_items_processed": total_items,
            "results": results,
        }

    def _interruptible_wait(self, seconds: float) -> bool:
        """Sleep up to ``seconds``, waking immediately on stop event or stop.flag. Returns True if stopped."""
        if seconds <= 0.0:
            return self._stop_event.is_set() or _stop_flag_file(self.local_root).exists()
        deadline = time.monotonic() + float(seconds)
        while time.monotonic() < deadline:
            if self._stop_event.is_set() or _stop_flag_file(self.local_root).exists():
                self._stop_event.set()
                return True
            step = min(0.1, max(0.0, deadline - time.monotonic()))
            if step > 0.0:
                self._stop_event.wait(timeout=step)
        return self._stop_event.is_set() or _stop_flag_file(self.local_root).exists()

    def run_forever(
        self,
        *,
        max_cycles: Optional[int] = None,
        max_duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run the non-sleeping 24/7 swarm loop until stopped or optional test bounds expire."""
        self._stop_event.clear()
        sf_stop = _stop_flag_file(self.local_root)
        if sf_stop.exists():
            try:
                sf_stop.unlink()
            except OSError:
                pass

        pf = _pid_file(self.local_root)
        pf.write_text(f"{os.getpid()}\n", encoding="utf-8")

        selected = normalize_tracks(self.config.tracks)
        started_at = utc_now_iso()
        t_start = time.monotonic()
        cycles_completed = 0
        total_items = 0
        consecutive_backoff_cycles = 0

        # Install graceful SIGINT / SIGTERM handlers when executing on main thread
        prev_handlers: Dict[int, Any] = {}
        is_main = threading.current_thread() is threading.main_thread()
        if is_main:
            def _handle_signal(_signum: int, _frame: Any) -> None:
                self._stop_event.set()

            for sig_name in ("SIGINT", "SIGTERM"):
                sig_val = getattr(signal, sig_name, None)
                if sig_val is not None:
                    try:
                        prev_handlers[int(sig_val)] = signal.getsignal(sig_val)
                        signal.signal(sig_val, _handle_signal)
                    except (ValueError, OSError):
                        pass

        keep_awake = KeepAwakeGuard(enabled=self.config.keep_awake)
        try:
            with keep_awake, SwarmProgressBar(
                total=int(max_cycles) if max_cycles is not None else None,
                desc="ACDSO Swarm",
                unit="cycle",
                enabled=bool(self.config.console_progress and self.config.use_tqdm),
                leave=True,
            ) as cycle_bar:
                _write_daemon_state(
                    self.local_root,
                    {
                        "status": "running",
                        "pid": os.getpid(),
                        "started_at_utc": started_at,
                        "updated_at_utc": started_at,
                        "tracks": list(selected),
                        "cycle_sleep_sec": float(self.config.cycle_sleep_sec),
                        "keep_awake_requested": bool(self.config.keep_awake),
                        "keep_awake_active": bool(keep_awake.active),
                        "cycles_completed": 0,
                        "total_items_processed": 0,
                    },
                )

                while not self._stop_event.is_set():
                    if sf_stop.exists():
                        self._stop_event.set()
                        break
                    if max_cycles is not None and cycles_completed >= int(max_cycles):
                        break
                    if max_duration_sec is not None and (time.monotonic() - t_start) >= float(max_duration_sec):
                        break

                    now_mono = time.monotonic()
                    due_tracks: List[str] = []
                    for tr in selected:
                        if tr == "literature":
                            last_lit = self._last_track_run.get("literature")
                            if last_lit is None or (now_mono - last_lit) >= self.config.literature_interval_sec:
                                due_tracks.append(tr)
                        elif tr == "sentinel":
                            last_sent = self._last_track_run.get("sentinel")
                            if last_sent is None or (now_mono - last_sent) >= self.config.sentinel_interval_sec:
                                due_tracks.append(tr)
                        else:
                            # Primary science tracks (astro & minerva) run every single cycle with NO idle sleep!
                            due_tracks.append(tr)

                    if not due_tracks:
                        due_tracks = list(selected)

                    # Proactively trigger ScientificStrategistAgent on pending detector_quirk messages
                    # ONLY when the user enabled cognitive/literature tracks — never hijack a pure
                    # `--tracks astro` planet-hunting daemon with a blocking multi-model LLM cycle.
                    if (
                        ("literature" in selected or "strategist" in selected)
                        and "literature" not in due_tracks
                        and "strategist" not in due_tracks
                        and self.blackboard.pending_message_count("scientific_strategist") > 0
                    ):
                        due_tracks.append("strategist")

                    cycle_res = self.run_once(tracks=due_tracks)
                    cycles_completed += 1
                    total_items += int(cycle_res["total_items_processed"])

                    if self.config.console_progress:
                        snap_live = self.blackboard.snapshot(recent_limit=1)
                        astro_s = snap_live.get("astro_summary", {})
                        astro_q = snap_live.get("queues", {}).get("astro", {})
                        audited_n = int(astro_s.get("candidates_audited", 0) or 0)
                        promoted_n = int(astro_s.get("candidates_promoted", 0) or 0)
                        novel_n = int(astro_s.get("novel_promoted", 0) or 0)
                        queued_n = int(astro_q.get("queued", 0) or 0)
                        next_sec = astro_s.get("next_tess_sector", "?")
                        cycle_bar.update(1)
                        cycle_bar.set_postfix_str(
                            f"audited={audited_n}, promoted={promoted_n}, novel={novel_n}, "
                            f"queued={queued_n}, sector={next_sec}"
                        )
                        _console_log(
                            True,
                            f"[CYCLE {cycles_completed}] Done in {cycle_res['elapsed_sec']:.1f}s | "
                            f"Audited={audited_n} | Promoted={promoted_n} (novel={novel_n}) | "
                            f"Queued={queued_n} | Next Sector={next_sec}",
                        )

                    _write_daemon_state(
                        self.local_root,
                        {
                            "status": "running",
                            "pid": os.getpid(),
                            "started_at_utc": started_at,
                            "updated_at_utc": utc_now_iso(),
                            "tracks": list(selected),
                            "cycle_sleep_sec": float(self.config.cycle_sleep_sec),
                            "keep_awake_requested": bool(self.config.keep_awake),
                            "keep_awake_active": bool(keep_awake.active),
                            "cycles_completed": cycles_completed,
                            "total_items_processed": total_items,
                            "last_cycle_elapsed_sec": cycle_res["elapsed_sec"],
                        },
                    )

                    if max_cycles is not None and cycles_completed >= int(max_cycles):
                        break
                    if max_duration_sec is not None and (time.monotonic() - t_start) >= float(max_duration_sec):
                        break

                    # Check whether primary science tracks all reported backoff (e.g. rate-limit / open breaker)
                    science_results = [
                        cycle_res["results"][tr]
                        for tr in due_tracks
                        if tr in ("astro", "minerva") and tr in cycle_res["results"]
                    ]
                    all_backed_off = bool(science_results) and all(
                        bool(r.get("needs_backoff")) for r in science_results
                    )
                    if all_backed_off:
                        consecutive_backoff_cycles += 1
                        wait_s = min(
                            float(self.config.backoff_max_sec),
                            float(self.config.backoff_base_sec) * (2.0 ** min(6, consecutive_backoff_cycles - 1)),
                        )
                        if self._interruptible_wait(wait_s):
                            break
                    else:
                        consecutive_backoff_cycles = 0
                        # Default cycle_sleep_sec == 0.0 -> immediately begins next work unit!
                        if self.config.cycle_sleep_sec > 0.0:
                            if self._interruptible_wait(self.config.cycle_sleep_sec):
                                break
        finally:
            for sig_val, prev in prev_handlers.items():
                try:
                    signal.signal(sig_val, prev)
                except (ValueError, OSError):
                    pass
            try:
                if pf.exists():
                    pf.unlink()
            except OSError:
                pass
            _write_daemon_state(
                self.local_root,
                {
                    "status": "stopped",
                    "pid": os.getpid(),
                    "started_at_utc": started_at,
                    "stopped_at_utc": utc_now_iso(),
                    "tracks": list(selected),
                    "keep_awake_active": False,
                    "cycles_completed": cycles_completed,
                    "total_items_processed": total_items,
                },
            )

        return {
            "status": "stopped",
            "cycles_completed": cycles_completed,
            "total_items_processed": total_items,
            "elapsed_sec": round(time.monotonic() - t_start, 4),
            "keep_awake_supported": keep_awake.platform_supported,
            "cycle_sleep_sec": float(self.config.cycle_sleep_sec),
        }
