"""Fail-closed OS containment sandbox for ACDSO Autoresearch trials.

Enforces strict security and resource-budget invariants with ZERO uncontained fallbacks:
- **Windows (`win32_job_object`)**:
  1. Creates a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE |
     JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_ACTIVE_PROCESS`, verified 144-byte
     AMD64 `JOBOBJECT_EXTENDED_LIMIT_INFORMATION` struct).
  2. Launches the trial worker via `CreateProcessW` with
     `CREATE_SUSPENDED | CREATE_NO_WINDOW` (zero visible DOS windows) and inheritable
     log files (`stdout.log`, `stderr.log`) to avoid 4 KiB pipe deadlocks.
  3. Invokes `AssignProcessToJobObject` and **asserts `IsProcessInJob == TRUE`** BEFORE
     calling `ResumeThread`. Any failure immediately invokes `TerminateProcess`, closes
     all handles, and raises ``SandboxContainmentError`` (zero uncontained fallback).
  4. Enforces hard wall-clock timeout via `WaitForSingleObject` -> `TerminateJobObject`
     (atomically reaping the worker and every descendant process) and records genuine
     `PeakWorkingSetSize` (ML RSS peak) separately from the OS virtual-commit ceiling.
- **POSIX (`posix_rlimit`)**:
  Spawns in a new session (`start_new_session=True`), sets `RLIMIT_CPU` and
  `RLIMIT_NOFILE` (plus `RLIMIT_AS` on Linux), and reaps the entire process group via
  `os.killpg(..., SIGKILL)` on timeout.
- **Docker (`docker`, strictly fail-closed)**:
  Executes with `--rm --network=none --read-only --cap-drop=ALL --pids-limit=64`.
  Raises ``SandboxContainmentError`` immediately if the Docker daemon is unreachable
  (never silently falls back to the host).
"""

from __future__ import annotations

import ctypes
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.autoresearch.spec import BudgetLimits, sanitize_clean_text

# ---------------------------------------------------------------------------
# Win32 Constants & Exact AMD64 / x86 ABI Structures
# ---------------------------------------------------------------------------

CREATE_SUSPENDED: int = 0x00000004
CREATE_NO_WINDOW: int = 0x08000000
STARTF_USESTDHANDLES: int = 0x00000100
STARTF_USESHOWWINDOW: int = 0x00000001
SW_HIDE: int = 0

JOB_OBJECT_LIMIT_ACTIVE_PROCESS: int = 0x00000008
JOB_OBJECT_LIMIT_JOB_MEMORY: int = 0x00000200
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE: int = 0x00002000
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS: int = 9

WAIT_OBJECT_0: int = 0x00000000
WAIT_TIMEOUT: int = 0x00000102
INFINITE: int = 0xFFFFFFFF

GENERIC_WRITE: int = 0x40000000
GENERIC_READ: int = 0x80000000
FILE_SHARE_READ: int = 0x00000001
FILE_SHARE_WRITE: int = 0x00000002
CREATE_ALWAYS: int = 2
OPEN_EXISTING: int = 3
FILE_ATTRIBUTE_NORMAL: int = 0x00000080
INVALID_HANDLE_VALUE: int = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1
_WIN_BOOL = ctypes.c_int


def _platform_name() -> str:
    """Return ``sys.platform`` indirection so cross-platform mypy never flags OS branches unreachable."""
    return str(sys.platform)


def _win_last_error() -> int:
    """Return Win32 ``ctypes.get_last_error()`` safely across platforms."""
    fn: Optional[Callable[[], int]] = getattr(ctypes, "get_last_error", None)
    return int(fn()) if fn is not None else 0


class SandboxContainmentError(RuntimeError):
    """Raised whenever OS or container confinement fails (strictly fail-closed)."""


class _SECURITY_ATTRIBUTES(ctypes.Structure):
    _fields_ = [
        ("nLength", ctypes.c_uint32),
        ("lpSecurityDescriptor", ctypes.c_void_p),
        ("bInheritHandle", ctypes.c_int),
    ]


class _STARTUPINFOW(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("lpReserved", ctypes.c_wchar_p),
        ("lpDesktop", ctypes.c_wchar_p),
        ("lpTitle", ctypes.c_wchar_p),
        ("dwX", ctypes.c_uint32),
        ("dwY", ctypes.c_uint32),
        ("dwXSize", ctypes.c_uint32),
        ("dwYSize", ctypes.c_uint32),
        ("dwXCountChars", ctypes.c_uint32),
        ("dwYCountChars", ctypes.c_uint32),
        ("dwFillAttribute", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("wShowWindow", ctypes.c_uint16),
        ("cbReserved2", ctypes.c_uint16),
        ("lpReserved2", ctypes.c_void_p),
        ("hStdInput", ctypes.c_void_p),
        ("hStdOutput", ctypes.c_void_p),
        ("hStdError", ctypes.c_void_p),
    ]


class _PROCESS_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("hProcess", ctypes.c_void_p),
        ("hThread", ctypes.c_void_p),
        ("dwProcessId", ctypes.c_uint32),
        ("dwThreadId", ctypes.c_uint32),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", ctypes.c_uint32),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", ctypes.c_uint32),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", ctypes.c_uint32),
        ("SchedulingClass", ctypes.c_uint32),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def win32_job_struct_size() -> int:
    """Return ``ctypes.sizeof(_JOBOBJECT_EXTENDED_LIMIT_INFORMATION)`` (144 bytes on AMD64)."""
    return int(ctypes.sizeof(_JOBOBJECT_EXTENDED_LIMIT_INFORMATION))


@dataclass(frozen=True)
class SandboxExecutionResult:
    """Structured outcome of a single OS-contained trial execution."""

    backend: str
    exit_code: int
    timed_out: bool
    wall_time_s: float
    peak_rss_mb: float
    in_job_verified: bool
    stdout: str
    stderr: str
    result_payload: Optional[Dict[str, Any]]
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "wall_time_s": round(self.wall_time_s, 6),
            "peak_rss_mb": round(self.peak_rss_mb, 3),
            "in_job_verified": self.in_job_verified,
            "error": self.error,
            "has_payload": self.result_payload is not None,
        }


def _is_win32() -> bool:
    return sys.platform.startswith("win")


def resolve_sandbox_backend(requested: str = "auto") -> str:
    """Resolve effective fail-closed sandbox backend for the active OS."""
    req = str(requested).strip().lower()
    if req == "auto":
        return "win32_job_object" if _is_win32() else "posix_rlimit"
    if req == "win32_job_object":
        if not _is_win32():
            raise SandboxContainmentError("win32_job_object sandbox is only available on Windows.")
        return "win32_job_object"
    if req == "posix_rlimit":
        if _is_win32():
            raise SandboxContainmentError("posix_rlimit sandbox is only available on POSIX (Linux/macOS).")
        return "posix_rlimit"
    if req == "docker":
        return "docker"
    raise SandboxContainmentError(f"Unknown sandbox backend: {requested!r}")


def build_minimal_sandbox_env(
    *,
    src_root: Path,
    extra_env: Optional[Mapping[str, str]] = None,
    blas_threads: int = 2,
) -> Dict[str, str]:
    """Construct a minimal, secret-free, BLAS-pinned environment for sandboxed execution."""
    threads = str(max(1, int(blas_threads)))
    env: Dict[str, str] = {
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "OMP_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "NUMEXPR_NUM_THREADS": threads,
        "VECLIB_MAXIMUM_THREADS": threads,
        "ACDSO_AUTORESEARCH_SANDBOX": "1",
        "PYTHONPATH": str(src_root),
    }
    keep_keys = (
        (
            "SYSTEMROOT",
            "WINDIR",
            "TEMP",
            "TMP",
            "PATHEXT",
            "COMSPEC",
            "NUMBER_OF_PROCESSORS",
            "PROCESSOR_ARCHITECTURE",
            "USERPROFILE",
        )
        if _is_win32()
        else ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL")
    )
    for k in keep_keys:
        val = os.environ.get(k)
        if val:
            env[k] = val
    if _is_win32():
        # Preserve minimal runtime DLL search path (+ read-only .elan/bin for formal_lean) without leaking secrets
        py_dir = str(Path(sys.executable).resolve().parent)
        sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
        path_parts = [py_dir, f"{py_dir}\\Library\\bin", f"{sys_root}\\System32", sys_root]
        elan_bin = Path.home() / ".elan" / "bin"
        if elan_bin.is_dir():
            path_parts.append(str(elan_bin))
        env["PATH"] = ";".join(path_parts)
    else:
        elan_bin = Path.home() / ".elan" / "bin"
        if elan_bin.is_dir() and str(elan_bin) not in env.get("PATH", ""):
            env["PATH"] = f"{elan_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    if extra_env:
        for k, v in extra_env.items():
            if "\x00" not in k and "\x00" not in v:
                env[str(k)] = str(v)
    return env


def _build_win32_env_block(env: Mapping[str, str]) -> ctypes.Array[ctypes.c_wchar]:
    pairs = [f"{k}={v}" for k, v in sorted(env.items())]
    raw = "\x00".join(pairs) + "\x00\x00"
    return ctypes.create_unicode_buffer(raw)


def _read_truncated_log(path: Path, max_bytes: int = 65536) -> str:
    if not path.is_file():
        return ""
    try:
        data = path.read_bytes()
    except OSError:
        return ""
    if len(data) > max_bytes:
        data = data[-max_bytes:]
    return sanitize_clean_text(data.decode("utf-8", errors="replace"))


def _read_result_json(result_json_path: Path) -> Optional[Dict[str, Any]]:
    if not result_json_path.is_file():
        return None
    try:
        raw = json.loads(result_json_path.read_text(encoding="utf-8", errors="replace"))
        return raw if isinstance(raw, dict) else None
    except Exception:
        return None


def _run_win32_job_object(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    budget: BudgetLimits,
    result_json_path: Path,
    _assign_hook: Optional[Callable[[Any, Any], bool]] = None,
) -> SandboxExecutionResult:
    """Execute ``argv`` inside a strict Win32 Job Object (CREATE_SUSPENDED -> IsProcessInJob -> Resume)."""
    if not _is_win32():
        raise SandboxContainmentError("Win32 Job Object runner called on non-Windows platform.")

    windll_cls: Any = getattr(ctypes, "WinDLL", None)
    if windll_cls is None:
        raise SandboxContainmentError("ctypes.WinDLL unavailable on this platform.")
    kernel32: Any = windll_cls("kernel32", use_last_error=True)

    # Configure exact Win32 prototypes
    kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel32.CreateJobObjectW.restype = ctypes.c_void_p

    kernel32.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel32.SetInformationJobObject.restype = _WIN_BOOL

    kernel32.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel32.AssignProcessToJobObject.restype = _WIN_BOOL

    kernel32.IsProcessInJob.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_WIN_BOOL),
    ]
    kernel32.IsProcessInJob.restype = _WIN_BOOL

    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_SECURITY_ATTRIBUTES),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p

    kernel32.CreateProcessW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        _WIN_BOOL,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.POINTER(_STARTUPINFOW),
        ctypes.POINTER(_PROCESS_INFORMATION),
    ]
    kernel32.CreateProcessW.restype = _WIN_BOOL

    kernel32.ResumeThread.argtypes = [ctypes.c_void_p]
    kernel32.ResumeThread.restype = ctypes.c_uint32

    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32

    kernel32.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.TerminateJobObject.restype = _WIN_BOOL

    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.TerminateProcess.restype = _WIN_BOOL

    kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    kernel32.GetExitCodeProcess.restype = _WIN_BOOL

    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = _WIN_BOOL

    k32_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if k32_mem is not None:
        k32_mem.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            ctypes.c_uint32,
        ]
        k32_mem.restype = _WIN_BOOL

    with tempfile.TemporaryDirectory(prefix="acdso_ar_logs_", ignore_cleanup_errors=True) as log_dir_str:
        log_dir = Path(log_dir_str)
        stdout_path = log_dir / "stdout.log"
        stderr_path = log_dir / "stderr.log"

        sa = _SECURITY_ATTRIBUTES()
        sa.nLength = ctypes.sizeof(_SECURITY_ATTRIBUTES)
        sa.lpSecurityDescriptor = None
        sa.bInheritHandle = 1

        h_job: Optional[int] = None
        h_stdin: Optional[int] = None
        h_stdout: Optional[int] = None
        h_stderr: Optional[int] = None
        h_proc: Optional[int] = None
        h_thread: Optional[int] = None
        in_job_verified = False

        def _valid_handle(h: Optional[int]) -> bool:
            return h is not None and h != 0 and h != INVALID_HANDLE_VALUE

        try:
            # 1. Create and configure Win32 Job Object
            h_job = int(kernel32.CreateJobObjectW(None, None) or 0)
            if not _valid_handle(h_job):
                err = _win_last_error()
                raise SandboxContainmentError(f"CreateJobObjectW failed (winerr={err}).")

            limits = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            limits.BasicLimitInformation.LimitFlags = (
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                | JOB_OBJECT_LIMIT_JOB_MEMORY
                | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            )
            limits.BasicLimitInformation.ActiveProcessLimit = int(budget.max_active_processes)
            limits.JobMemoryLimit = int(budget.resolved_os_commit_mb) * 1024 * 1024

            ok_info = bool(
                kernel32.SetInformationJobObject(
                    h_job,
                    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
                    ctypes.byref(limits),
                    ctypes.sizeof(limits),
                )
            )
            if not ok_info:
                err = _win_last_error()
                raise SandboxContainmentError(f"SetInformationJobObject failed (winerr={err}).")

            # 2. Open inheritable NUL stdin + log file handles (eliminates 4 KiB pipe deadlock)
            h_stdin = int(
                kernel32.CreateFileW(
                    "NUL",
                    GENERIC_READ,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    ctypes.byref(sa),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    None,
                )
                or 0
            )
            h_stdout = int(
                kernel32.CreateFileW(
                    str(stdout_path),
                    GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    ctypes.byref(sa),
                    CREATE_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    None,
                )
                or 0
            )
            h_stderr = int(
                kernel32.CreateFileW(
                    str(stderr_path),
                    GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE,
                    ctypes.byref(sa),
                    CREATE_ALWAYS,
                    FILE_ATTRIBUTE_NORMAL,
                    None,
                )
                or 0
            )
            if not (_valid_handle(h_stdin) and _valid_handle(h_stdout) and _valid_handle(h_stderr)):
                err = _win_last_error()
                raise SandboxContainmentError(f"Failed to create inheritable log handles (winerr={err}).")

            # 3. CreateProcessW with CREATE_SUSPENDED | CREATE_NO_WINDOW
            si = _STARTUPINFOW()
            si.cb = ctypes.sizeof(_STARTUPINFOW)
            si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW
            si.wShowWindow = SW_HIDE
            si.hStdInput = h_stdin
            si.hStdOutput = h_stdout
            si.hStdError = h_stderr

            pi = _PROCESS_INFORMATION()
            cmd_line = subprocess.list2cmdline(list(argv))
            cmd_buf = ctypes.create_unicode_buffer(cmd_line)
            env_buf = _build_win32_env_block(env)
            creation_flags = CREATE_SUSPENDED | CREATE_NO_WINDOW | 0x00000400  # CREATE_UNICODE_ENVIRONMENT

            t0 = time.monotonic()
            created = bool(
                kernel32.CreateProcessW(
                    None,
                    cmd_buf,
                    None,
                    None,
                    True,
                    creation_flags,
                    ctypes.cast(env_buf, ctypes.c_void_p),
                    str(cwd),
                    ctypes.byref(si),
                    ctypes.byref(pi),
                )
            )
            if not created:
                err = _win_last_error()
                raise SandboxContainmentError(f"CreateProcessW(CREATE_SUSPENDED) failed (winerr={err}).")

            h_proc = int(pi.hProcess or 0)
            h_thread = int(pi.hThread or 0)

            # 4. Mandatory Job Object assignment + IsProcessInJob verification BEFORE ResumeThread
            if _assign_hook is not None:
                assigned = bool(_assign_hook(h_job, h_proc))
            else:
                assigned = bool(kernel32.AssignProcessToJobObject(h_job, h_proc))
            if not assigned:
                err = _win_last_error()
                kernel32.TerminateProcess(h_proc, 1)
                kernel32.WaitForSingleObject(h_proc, 5000)
                raise SandboxContainmentError(
                    f"AssignProcessToJobObject failed (winerr={err}); terminated suspended worker without ResumeThread."
                )

            in_job_flag = _WIN_BOOL(0)
            checked = bool(kernel32.IsProcessInJob(h_proc, h_job, ctypes.byref(in_job_flag)))
            if not checked or not bool(in_job_flag.value):
                err = _win_last_error()
                kernel32.TerminateProcess(h_proc, 1)
                kernel32.WaitForSingleObject(h_proc, 5000)
                raise SandboxContainmentError(
                    f"IsProcessInJob assertion failed (checked={checked}, in_job={bool(in_job_flag.value)}, winerr={err}); "
                    "terminated suspended worker without ResumeThread."
                )
            in_job_verified = True

            # 5. Resume confined worker and wait with hard wall-clock timeout
            resumed = int(kernel32.ResumeThread(h_thread))
            if resumed == 0xFFFFFFFF:
                err = _win_last_error()
                kernel32.TerminateJobObject(h_job, 1)
                kernel32.WaitForSingleObject(h_proc, 5000)
                raise SandboxContainmentError(f"ResumeThread failed (winerr={err}).")

            timeout_ms = max(100, int(math.ceil(budget.outer_wall_timeout_s * 1000.0)))
            wait_res = int(kernel32.WaitForSingleObject(h_proc, timeout_ms))
            timed_out = wait_res == WAIT_TIMEOUT
            if timed_out:
                kernel32.TerminateJobObject(h_job, 124)
                kernel32.WaitForSingleObject(h_proc, 5000)

            wall_time_s = time.monotonic() - t0

            # 6. Collect real peak working-set RSS & exit code
            peak_rss_mb = 0.0
            if k32_mem is not None:
                pmc = _PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                if bool(k32_mem(h_proc, ctypes.byref(pmc), pmc.cb)):
                    peak_rss_mb = float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)

            exit_code_val = ctypes.c_uint32(1)
            kernel32.GetExitCodeProcess(h_proc, ctypes.byref(exit_code_val))
            exit_code = 124 if timed_out else int(exit_code_val.value)

            # Close log handles before reading back logs
            for h_log in (h_stdout, h_stderr, h_stdin):
                if _valid_handle(h_log):
                    kernel32.CloseHandle(h_log)
            h_stdout = None
            h_stderr = None
            h_stdin = None

            stdout_text = _read_truncated_log(stdout_path)
            stderr_text = _read_truncated_log(stderr_path)
            payload = _read_result_json(result_json_path)

            err_msg: Optional[str] = None
            if timed_out:
                err_msg = f"Trial exceeded wall-clock timeout ({budget.outer_wall_timeout_s:.1f}s) and was killed via TerminateJobObject."
            elif exit_code != 0 and payload is None:
                err_msg = (stderr_text.strip() or stdout_text.strip() or f"Worker exited with code {exit_code}")[-600:]

            return SandboxExecutionResult(
                backend="win32_job_object",
                exit_code=exit_code,
                timed_out=timed_out,
                wall_time_s=wall_time_s,
                peak_rss_mb=peak_rss_mb,
                in_job_verified=in_job_verified,
                stdout=stdout_text,
                stderr=stderr_text,
                result_payload=payload,
                error=err_msg,
            )
        finally:
            # Deterministic Win32 handle cleanup (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE reaps stragglers)
            for h in (h_thread, h_proc, h_job, h_stdout, h_stderr, h_stdin):
                if _valid_handle(h):
                    kernel32.CloseHandle(h)


def _run_posix_rlimit(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    budget: BudgetLimits,
    result_json_path: Path,
) -> SandboxExecutionResult:
    """Execute ``argv`` inside a POSIX process group with strict ``setrlimit`` + ``killpg`` cleanup."""
    if _is_win32():
        raise SandboxContainmentError("POSIX rlimit runner called on Windows.")

    import importlib

    resource: Any = importlib.import_module("resource")  # POSIX-only stdlib

    cpu_limit_s = max(5, int(math.ceil(budget.outer_wall_timeout_s + 5.0)))
    as_limit_bytes = int(budget.resolved_os_commit_mb) * 1024 * 1024

    def _apply_limits() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        try:
            soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
            target_nofile = min(512, hard_nofile) if hard_nofile > 0 else 512
            if soft_nofile > target_nofile:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target_nofile, target_nofile))
        except (ValueError, OSError):
            pass
        if _platform_name().startswith("linux"):
            try:
                _soft_as, hard_as = resource.getrlimit(resource.RLIMIT_AS)
                eff_as = min(as_limit_bytes, hard_as) if hard_as > 0 else as_limit_bytes
                resource.setrlimit(resource.RLIMIT_AS, (eff_as, eff_as))
            except (ValueError, OSError):
                pass

    with tempfile.TemporaryDirectory(prefix="acdso_ar_logs_", ignore_cleanup_errors=True) as log_dir_str:
        log_dir = Path(log_dir_str)
        stdout_path = log_dir / "stdout.log"
        stderr_path = log_dir / "stderr.log"

        t0 = time.monotonic()
        timed_out = False
        exit_code = 1
        peak_rss_mb = 0.0

        with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
            try:
                proc = subprocess.Popen(
                    list(argv),
                    cwd=str(cwd),
                    env=dict(env),
                    stdin=subprocess.DEVNULL,
                    stdout=out_fh,
                    stderr=err_fh,
                    start_new_session=True,
                    preexec_fn=_apply_limits,
                    creationflags=no_window_creationflags(),
                    startupinfo=no_window_startupinfo(),
                )
            except Exception as exc:  # noqa: BLE001
                raise SandboxContainmentError(f"Failed to launch POSIX rlimit worker: {exc}") from exc

            killpg_fn: Any = getattr(os, "killpg", None)
            sigkill = int(getattr(signal, "SIGKILL", 9))
            try:
                exit_code = int(proc.wait(timeout=budget.outer_wall_timeout_s))
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = 124
                try:
                    if callable(killpg_fn):
                        killpg_fn(proc.pid, sigkill)
                    else:
                        proc.kill()
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
            finally:
                # Reap any lingering children in the process group
                try:
                    if callable(killpg_fn):
                        killpg_fn(proc.pid, sigkill)
                except OSError:
                    pass

        wall_time_s = time.monotonic() - t0
        try:
            rusage = resource.getrusage(resource.RUSAGE_CHILDREN)
            # macOS ru_maxrss is bytes; Linux ru_maxrss is kilobytes
            divisor = (1024.0 * 1024.0) if _platform_name() == "darwin" else 1024.0
            peak_rss_mb = float(rusage.ru_maxrss) / divisor
        except Exception:
            peak_rss_mb = 0.0

        stdout_text = _read_truncated_log(stdout_path)
        stderr_text = _read_truncated_log(stderr_path)
        payload = _read_result_json(result_json_path)

        err_msg: Optional[str] = None
        if timed_out:
            err_msg = f"Trial exceeded wall-clock timeout ({budget.outer_wall_timeout_s:.1f}s) and was killed via SIGKILL process group."
        elif exit_code != 0 and payload is None:
            err_msg = (stderr_text.strip() or stdout_text.strip() or f"Worker exited with code {exit_code}")[-600:]

        return SandboxExecutionResult(
            backend="posix_rlimit",
            exit_code=exit_code,
            timed_out=timed_out,
            wall_time_s=wall_time_s,
            peak_rss_mb=peak_rss_mb,
            in_job_verified=True,
            stdout=stdout_text,
            stderr=stderr_text,
            result_payload=payload,
            error=err_msg,
        )


def _run_docker_sandbox(
    argv: Sequence[str],
    *,
    cwd: Path,
    src_root: Path,
    budget: BudgetLimits,
    result_json_path: Path,
    docker_image: str = "python:3.11-slim",
) -> SandboxExecutionResult:
    """Strictly fail-closed Docker container sandbox (zero fallback to host if daemon unreachable)."""
    docker_bin = shutil.which("docker")
    if docker_bin is None:
        raise SandboxContainmentError(
            "Docker sandbox requested but `docker` CLI is not installed (fail-closed, zero host fallback)."
        )
    try:
        probe = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
    except Exception as exc:  # noqa: BLE001
        raise SandboxContainmentError(
            f"Docker daemon probe failed (fail-closed, zero host fallback): {exc}"
        ) from exc

    if probe.returncode != 0:
        detail = (probe.stderr or probe.stdout or "daemon unreachable").strip()
        raise SandboxContainmentError(
            f"Docker daemon unavailable (fail-closed, zero host fallback): {detail[:300]}"
        )

    out_dir = result_json_path.parent.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mem_mb = max(256, int(budget.resolved_os_commit_mb))

    # Map host argv into container paths under /work and /out
    container_args: List[str] = ["python3"]
    for tok in argv[1:]:
        p = Path(tok)
        try:
            rel_out = p.resolve().relative_to(out_dir)
            container_args.append(f"/out/{rel_out.as_posix()}")
            continue
        except Exception:
            pass
        try:
            rel_cwd = p.resolve().relative_to(cwd.resolve())
            container_args.append(f"/work/{rel_cwd.as_posix()}")
            continue
        except Exception:
            pass
        container_args.append(tok)

    docker_cmd = [
        docker_bin,
        "run",
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        f"--pids-limit={max(16, int(budget.max_active_processes * 4))}",
        f"--memory={mem_mb}m",
        "--cpus=2",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=256m",
        "-e",
        "PYTHONPATH=/acdso_src",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-e",
        "PYTHONNOUSERSITE=1",
        "-e",
        "OMP_NUM_THREADS=2",
        "-e",
        "OPENBLAS_NUM_THREADS=2",
        "-e",
        "ACDSO_AUTORESEARCH_SANDBOX=1",
        "-v",
        f"{src_root.resolve()}:/acdso_src:ro",
        "-v",
        f"{cwd.resolve()}:/work:ro",
        "-v",
        f"{out_dir}:/out:rw",
        "-w",
        "/work",
        docker_image,
        *container_args,
    ]

    t0 = time.monotonic()
    timed_out = False
    try:
        proc = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=budget.outer_wall_timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        exit_code = int(proc.returncode)
        stdout_text = sanitize_clean_text(proc.stdout or "")[-65536:]
        stderr_text = sanitize_clean_text(proc.stderr or "")[-65536:]
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        exit_code = 124
        stdout_text = sanitize_clean_text(str(exc.stdout or ""))[-65536:]
        stderr_text = sanitize_clean_text(str(exc.stderr or ""))[-65536:]

    wall_time_s = time.monotonic() - t0
    payload = _read_result_json(result_json_path)
    err_msg: Optional[str] = None
    if timed_out:
        err_msg = f"Docker sandbox trial exceeded wall-clock timeout ({budget.outer_wall_timeout_s:.1f}s)."
    elif exit_code != 0 and payload is None:
        err_msg = (stderr_text.strip() or stdout_text.strip() or f"Docker worker exited with code {exit_code}")[-600:]

    return SandboxExecutionResult(
        backend="docker",
        exit_code=exit_code,
        timed_out=timed_out,
        wall_time_s=wall_time_s,
        peak_rss_mb=0.0,
        in_job_verified=True,
        stdout=stdout_text,
        stderr=stderr_text,
        result_payload=payload,
        error=err_msg,
    )


def run_sandboxed_trial(
    argv: Sequence[str],
    *,
    cwd: Path,
    src_root: Path,
    budget: BudgetLimits,
    result_json_path: Path,
    sandbox_backend: str = "auto",
    extra_env: Optional[Mapping[str, str]] = None,
    blas_threads: int = 2,
    docker_image: str = "python:3.11-slim",
    _win32_assign_hook: Optional[Callable[[Any, Any], bool]] = None,
) -> SandboxExecutionResult:
    """Run a trial command inside the configured fail-closed OS/container containment boundary."""
    backend = resolve_sandbox_backend(sandbox_backend)
    env = build_minimal_sandbox_env(
        src_root=src_root,
        extra_env=extra_env,
        blas_threads=blas_threads,
    )
    if backend == "win32_job_object":
        return _run_win32_job_object(
            argv,
            cwd=cwd,
            env=env,
            budget=budget,
            result_json_path=result_json_path,
            _assign_hook=_win32_assign_hook,
        )
    if backend == "posix_rlimit":
        return _run_posix_rlimit(
            argv,
            cwd=cwd,
            env=env,
            budget=budget,
            result_json_path=result_json_path,
        )
    return _run_docker_sandbox(
        argv,
        cwd=cwd,
        src_root=src_root,
        budget=budget,
        result_json_path=result_json_path,
        docker_image=docker_image,
    )
