"""Full CLI-parity WebUI routes: 24/7 Discovery Swarm, Planet Hunter, Deep-Vetting, MINERvA, Fusion & CLI Runner.

Design invariants:
- ZERO eager imports of ``numpy``, ``pandas``, ``sklearn``, ``scipy``, ``acdso.swarm``, or
  ``acdso.astro`` at module import time (preserves sub-500ms WebUI cold startup).
- Strict allowlist for CLI entrypoints with ``shell=False`` (never executes arbitrary shell commands).
- Strictly process-scoped environment (zero Windows Registry or PATH mutations).
- Clean RFC 8259 JSON hygiene (NaN/Inf sanitized to null).
"""

from __future__ import annotations

import json
import math
import os
import re
import shlex
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

_SWARM_IMPORT_LOCK = threading.Lock()
_SWARM_IMPORTED = False


def _ensure_swarm_loaded() -> None:
    """Serialize lazy import of acdso.swarm across Waitress threads to prevent _ModuleLock deadlocks."""
    global _SWARM_IMPORTED
    if _SWARM_IMPORTED:
        return
    with _SWARM_IMPORT_LOCK:
        if _SWARM_IMPORTED:
            return
        import acdso.swarm.blackboard  # noqa: F401
        import acdso.swarm.coordinator  # noqa: F401
        _SWARM_IMPORTED = True

from flask import Flask, Response, jsonify, request, send_file

REPO_ROOT = Path(__file__).resolve().parents[3]
STATIC_DIR = Path(__file__).resolve().parent / "static"

ALLOWED_CLI_ENTRYPOINTS: tuple[dict[str, str], ...] = (
    {
        "id": "run_acdso.py",
        "rel_path": "run_acdso.py",
        "label": "ACDSO Main Pipeline (run_acdso.py)",
        "category": "Core AutoML / Physics / Astro",
        "example_args": "--help",
    },
    {
        "id": "scripts/acdso_swarm_daemon.py",
        "rel_path": "scripts/acdso_swarm_daemon.py",
        "label": "24/7 Discovery Swarm CLI (acdso_swarm_daemon.py)",
        "category": "Swarm & Planet Hunter",
        "example_args": "--once --tracks astro --astro-batch 4 --astro-workers 4 --no-git-push",
    },
    {
        "id": "scripts/run_deep_vet.py",
        "rel_path": "scripts/run_deep_vet.py",
        "label": "Exoplanet Deep-Vetting Suite (run_deep_vet.py)",
        "category": "Swarm & Planet Hunter",
        "example_args": "--tic-id 150428135 --max-sectors 4",
    },
    {
        "id": "scripts/run_astro_canary.py",
        "rel_path": "scripts/run_astro_canary.py",
        "label": "Synthetic Canary Calibration Suite (run_astro_canary.py)",
        "category": "Swarm & Planet Hunter",
        "example_args": "--seed 42 --workers 4",
    },
    {
        "id": "scripts/sync_swarm_findings.py",
        "rel_path": "scripts/sync_swarm_findings.py",
        "label": "Multi-PC SQLite Clean, Dedupe & GitHub Sync (sync_swarm_findings.py)",
        "category": "Swarm & Planet Hunter",
        "example_args": "--clean-only",
    },
    {
        "id": "scripts/provision_lean_toolchain.py",
        "rel_path": "scripts/provision_lean_toolchain.py",
        "label": "Lean 4 / lake.exe Provisioner & Astro Certifier Builder",
        "category": "Formal Verification",
        "example_args": "--check-only",
    },
    {
        "id": "scripts/astro_transit_benchmark.py",
        "rel_path": "scripts/astro_transit_benchmark.py",
        "label": "TESS Transit Benchmark (astro_transit_benchmark.py)",
        "category": "Swarm & Planet Hunter",
        "example_args": "--help",
    },
    {
        "id": "scripts/minerva_multiplicity_report.py",
        "rel_path": "scripts/minerva_multiplicity_report.py",
        "label": "MINERvA Phase 1 Multiplicity Audit",
        "category": "MINERvA HEP",
        "example_args": "--help",
    },
    {
        "id": "scripts/minerva_phase2_mc_check.py",
        "rel_path": "scripts/minerva_phase2_mc_check.py",
        "label": "MINERvA Data vs GENIE 2.12 MC Cross-Check",
        "category": "MINERvA HEP",
        "example_args": "--help",
    },
    {
        "id": "scripts/run_minerva_technote_crosschecks.py",
        "rel_path": "scripts/run_minerva_technote_crosschecks.py",
        "label": "MINERvA Tech Note Cross-Checks",
        "category": "MINERvA HEP",
        "example_args": "--help",
    },
    {
        "id": "scripts/run_root6_mat_parity_and_nuisance.py",
        "rel_path": "scripts/run_root6_mat_parity_and_nuisance.py",
        "label": "ROOT6 / MAT Parity & NUISANCE Bridge",
        "category": "MINERvA HEP",
        "example_args": "--help",
    },
    {
        "id": "scripts/acdso_autoresearch.py",
        "rel_path": "scripts/acdso_autoresearch.py",
        "label": "ACDSO Autoresearch Engine (acdso_autoresearch.py)",
        "category": "Autoresearch Ratchet",
        "example_args": "--domain tabular --trials 3 --time-budget 30 --no-git-push",
    },
    {
        "id": "scripts/verify_root6_harvester_docker.py",
        "rel_path": "scripts/verify_root6_harvester_docker.py",
        "label": "Verify C++17 ROOT6 Harvester (Docker)",
        "category": "MINERvA HEP",
        "example_args": "--help",
    },
)

CLI_PRESETS: tuple[dict[str, str], ...] = (
    {
        "label": "Hunt 4 TESS Stars (--once)",
        "entrypoint": "scripts/acdso_swarm_daemon.py",
        "args": "--once --tracks astro --astro-batch 4 --astro-workers 4 --no-git-push --no-tqdm",
    },
    {
        "label": "Swarm Status Summary",
        "entrypoint": "scripts/acdso_swarm_daemon.py",
        "args": "--status --summary",
    },
    {
        "label": "Run Synthetic Canary Calibration (Pos+Neg)",
        "entrypoint": "scripts/run_astro_canary.py",
        "args": "--seed 42 --workers 4",
    },
    {
        "label": "Provision & Build Lean 4 Astro Certifier",
        "entrypoint": "scripts/provision_lean_toolchain.py",
        "args": "",
    },
    {
        "label": "Deep-Vet TOI-700 (Benchmark)",
        "entrypoint": "scripts/run_deep_vet.py",
        "args": "--tic-id 150428135 --max-sectors 4",
    },
    {
        "label": "Deep-Vet Pi Mensae (Benchmark)",
        "entrypoint": "scripts/run_deep_vet.py",
        "args": "--tic-id 261136679 --max-sectors 4",
    },
    {
        "label": "Run MINERvA All-Tracks Cycle",
        "entrypoint": "scripts/acdso_swarm_daemon.py",
        "args": "--once --tracks minerva --no-git-push --no-tqdm",
    },
    {
        "label": "Autoresearch Tabular (3 Trials)",
        "entrypoint": "scripts/acdso_autoresearch.py",
        "args": "--domain tabular --trials 3 --time-budget 30 --no-git-push",
    },
    {
        "label": "Autoresearch Blinded MINERvA MC",
        "entrypoint": "scripts/acdso_autoresearch.py",
        "args": "--domain minerva_mc_unfolding --trials 3 --time-budget 30 --no-git-push",
    },
    {
        "label": "run_acdso.py --help",
        "entrypoint": "run_acdso.py",
        "args": "--help",
    },
)


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _default_swarm_root() -> Path:
    env_root = os.environ.get("ACDSO_SWARM_ROOT", "").strip()
    if env_root and "\x00" not in env_root:
        return Path(env_root).expanduser().resolve()
    if sys.platform == "win32":
        return Path(r"C:\dataset\acdso_24x7")
    return Path.home() / "acdso_24x7"


def _resolve_swarm_root(raw: Any) -> Path:
    if isinstance(raw, str) and raw.strip():
        if "\x00" in raw:
            raise ValueError("local_root contains invalid NUL byte.")
        return Path(raw.strip()).expanduser().resolve()
    return _default_swarm_root()


def _tail_text_file(path: Path, max_lines: int = 120) -> list[str]:
    """Read the last ``max_lines`` lines of a UTF-8 log file efficiently without loading gigabytes."""
    if not path.is_file():
        return []
    n = max(1, min(int(max_lines), 1000))
    chunk_size = 65536
    data = b""
    try:
        size = path.stat().st_size
        with path.open("rb") as fh:
            pos = size
            while pos > 0 and data.count(b"\n") <= n + 2:
                step = min(chunk_size, pos)
                pos -= step
                fh.seek(pos)
                data = fh.read(step) + data
                if len(data) >= 2 * 1024 * 1024:
                    break
    except OSError:
        return []
    lines = data.decode("utf-8", errors="replace").splitlines()
    return lines[-n:]


_CYCLE_DONE_RE = re.compile(r"\[CYCLE\s+(\d+)\]\s+Done\b", re.IGNORECASE)
_ASTRO_SCAN_RE = re.compile(r"\[ASTRO\]\s+Scanning\s+.*?\bTIC\s+(\d+)(?:.*?Sector\s+(\d+))?", re.IGNORECASE)
_ASTRO_DEEP_RE = re.compile(r"\[ASTRO\]\s+Deep-vetting\s+TIC\s+(\d+)", re.IGNORECASE)
_ASTRO_DONE_RE = re.compile(r"\[ASTRO\]\s+Done\s+TIC\s+(\d+)", re.IGNORECASE)
_ASTRO_VET_RE = re.compile(r"\[VET\]\s+TIC\s+(\d+)(.*)", re.IGNORECASE)


def _parse_iso_epoch(raw: Any) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    except ValueError:
        return None


def _summarize_live_daemon_activity(
    daemon: Mapping[str, Any],
    lines: list[str],
    log_path: Path,
) -> dict[str, Any]:
    """Derive live running phase, active TICs, progress %, and timers from daemon state + log tail."""
    now = time.time()
    running = bool(daemon.get("running"))
    pid = daemon.get("pid")
    state_raw = daemon.get("state")
    state: Mapping[str, Any] = state_raw if isinstance(state_raw, Mapping) else {}
    tracks_raw = state.get("tracks")
    tracks: list[str] = [str(t) for t in tracks_raw] if isinstance(tracks_raw, list) else []
    cycles_completed = int(state.get("cycles_completed") or 0)
    current_cycle = (cycles_completed + 1) if running else cycles_completed

    mtime_epoch: float | None = None
    log_age_sec: float | None = None
    log_size_bytes = 0
    if log_path.is_file():
        try:
            st = log_path.stat()
            mtime_epoch = float(st.st_mtime)
            log_age_sec = max(0.0, round(now - mtime_epoch, 1))
            log_size_bytes = int(st.st_size)
        except OSError:
            pass

    cycle_start_epoch = _parse_iso_epoch(state.get("updated_at_utc")) or _parse_iso_epoch(state.get("started_at_utc"))
    cycle_elapsed_sec = (
        max(0.0, round(now - cycle_start_epoch, 1))
        if (running and cycle_start_epoch is not None)
        else 0.0
    )

    # Slice lines belonging to the active cycle (after the most recent [CYCLE N] Done)
    last_cycle_idx = -1
    for idx, ln in enumerate(lines):
        if _CYCLE_DONE_RE.search(ln):
            last_cycle_idx = idx
    tail = lines[last_cycle_idx + 1 :] if last_cycle_idx >= 0 else list(lines)

    scanned_order: list[int] = []
    scanned_sector: dict[int, int] = {}
    deep_set: set[int] = set()
    done_set: set[int] = set()
    vet_set: set[int] = set()
    promoted_set: set[int] = set()
    last_line = ""
    for ln in lines:
        s = ln.strip()
        if s:
            last_line = s

    for ln in tail:
        m_sc = _ASTRO_SCAN_RE.search(ln)
        if m_sc:
            tid = int(m_sc.group(1))
            if tid not in scanned_order:
                scanned_order.append(tid)
            if m_sc.group(2):
                scanned_sector[tid] = int(m_sc.group(2))
            continue
        m_dv = _ASTRO_DEEP_RE.search(ln)
        if m_dv:
            deep_set.add(int(m_dv.group(1)))
            continue
        m_dn = _ASTRO_DONE_RE.search(ln)
        if m_dn:
            tid = int(m_dn.group(1))
            done_set.add(tid)
            deep_set.discard(tid)
            continue
        m_vt = _ASTRO_VET_RE.search(ln)
        if m_vt:
            tid = int(m_vt.group(1))
            vet_set.add(tid)
            if "PROMOTED" in m_vt.group(2).upper():
                promoted_set.add(tid)
            continue

    active_targets: list[dict[str, Any]] = []
    for tid in scanned_order:
        if tid in promoted_set:
            st_lbl = "promoted"
        elif tid in vet_set:
            st_lbl = "vetted"
        elif tid in done_set:
            st_lbl = "done"
        elif tid in deep_set:
            st_lbl = "deep_vetting"
        else:
            st_lbl = "scanning"
        active_targets.append(
            {
                "tic_id": tid,
                "sector": scanned_sector.get(tid),
                "stage": st_lbl,
            }
        )

    in_flight = [t for t in active_targets if t["stage"] in ("scanning", "deep_vetting")]
    deep_list = [t["tic_id"] for t in active_targets if t["stage"] == "deep_vetting"]
    scan_count = len(scanned_order)
    done_count = len(done_set)
    vet_count = len(vet_set)

    if not running:
        phase = "Stopped"
        phase_pct = 0
    elif scan_count > 0:
        sectors_seen = sorted({int(s) for s in scanned_sector.values() if s})
        sec_hint = f" (Sector {','.join(str(s) for s in sectors_seen[:2])})" if sectors_seen else ""
        if deep_list:
            phase = f"Deep-vetting {len(deep_list)} star{'s' if len(deep_list) != 1 else ''}{sec_hint}"
        elif in_flight:
            phase = f"Scanning {len(in_flight)}/{scan_count} star{'s' if scan_count != 1 else ''}{sec_hint}"
        elif vet_count < done_count:
            phase = f"Adversarial Vetting ({vet_count}/{done_count})"
        else:
            phase = f"Finalizing Cycle #{current_cycle} ({vet_count} vetted)"
        # Smooth progress: 12% start + up to 84% across scan -> deep_vet -> done -> vet
        denom = max(1, scan_count * 2)
        weighted = done_count + vet_count + (0.45 * len(deep_list))
        phase_pct = max(12, min(96, round(12 + (weighted / denom) * 84)))
    elif "autoresearch" in tracks:
        phase = f"Running Autoresearch / Swarm Cycle #{current_cycle}"
        phase_pct = 25
    else:
        phase = f"Running Cycle #{current_cycle} ({', '.join(tracks) or 'astro'})"
        phase_pct = 18

    return {
        "running": running,
        "pid": pid,
        "tracks": tracks,
        "cycles_completed": cycles_completed,
        "current_cycle": current_cycle,
        "cycle_started_epoch": cycle_start_epoch,
        "cycle_elapsed_sec": cycle_elapsed_sec,
        "last_cycle_elapsed_sec": state.get("last_cycle_elapsed_sec"),
        "log_mtime_epoch": mtime_epoch,
        "log_age_sec": log_age_sec,
        "log_size_bytes": log_size_bytes,
        "current_phase": phase,
        "phase_percent": phase_pct,
        "scanning_in_cycle": scan_count,
        "deep_vetting_in_cycle": len(deep_list),
        "done_in_cycle": done_count,
        "vetted_in_cycle": vet_count,
        "promoted_in_cycle": len(promoted_set),
        "active_targets": active_targets[:16],
        "last_line": last_line[:240],
        "server_time_epoch": round(now, 3),
    }


def _json_body() -> tuple[dict[str, Any] | None, tuple[Any, int] | None]:
    raw = request.get_json(silent=True)
    if raw is None:
        return {}, None
    if not isinstance(raw, dict):
        return None, (jsonify(error="JSON request body must be an object."), 400)
    return raw, None


def register_cli_parity_routes(
    app: Flask,
    manager: Any,
    invalidate_reports_cache: Callable[[], None],
) -> None:
    """Register icon, security-header, 24/7 Swarm, Planet Hunter, Deep-Vet, MINERvA, Fusion & CLI routes."""

    @app.after_request
    def _apply_security_headers(resp: Any) -> Any:
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        return resp

    @app.get("/favicon.ico")
    def favicon() -> Any:
        ico = STATIC_DIR / "acdso.ico"
        if ico.is_file():
            return send_file(ico, mimetype="image/x-icon")
        return ("", 204)

    # ------------------------------------------------------------------
    # 24/7 Swarm Daemon & Blackboard Control
    # ------------------------------------------------------------------
    def _collect_swarm_status_payload(local_root: Path) -> dict[str, Any]:
        _ensure_swarm_loaded()
        from acdso.formal.lean_provisioner import detect_lean_astro_certifier
        from acdso.swarm.blackboard import SwarmBlackboard
        from acdso.swarm.coordinator import calibrate_swarm_compute_defaults, get_daemon_status

        daemon = get_daemon_status(local_root)
        bb_path = local_root / "swarm_blackboard.sqlite3"
        snap: dict[str, Any] | None = None
        latest_promoted: list[dict[str, Any]] = []
        if bb_path.is_file():
            with SwarmBlackboard(bb_path) as bb:
                snap = bb.snapshot(recent_limit=15)
                prom_rows = bb.list_planet_candidates(limit=10, promoted_only=True)
                for pr in prom_rows:
                    latest_promoted.append(
                        {
                            "id": pr.get("id"),
                            "tic_id": pr.get("tic_id"),
                            "target_name": pr.get("target_name"),
                            "sector": pr.get("sector"),
                            "period_days": pr.get("period_days"),
                            "depth_ppm": pr.get("depth_ppm"),
                            "snr": pr.get("snr"),
                            "novelty_status": pr.get("novelty_status"),
                            "exofop_match": pr.get("exofop_match"),
                            "discovered_at": pr.get("discovered_at"),
                        }
                    )

        log_path = local_root / "logs" / "swarm_daemon.log"
        tail_lines = _tail_text_file(log_path, max_lines=80)
        activity = _summarize_live_daemon_activity(daemon, tail_lines, log_path)
        kv_map = snap.get("kv", snap.get("kv_state", {})) if isinstance(snap, Mapping) else {}
        canary_status = kv_map.get("sentinel_canary_status") if isinstance(kv_map, Mapping) else None
        canary_history = kv_map.get("sentinel_canary_history") if isinstance(kv_map, Mapping) else []
        findings_sync_status = kv_map.get("last_findings_sync_status") if isinstance(kv_map, Mapping) else None
        findings_clean_summary = kv_map.get("last_findings_clean_summary") if isinstance(kv_map, Mapping) else None
        compute_profile = calibrate_swarm_compute_defaults()
        lean_certifier = detect_lean_astro_certifier(REPO_ROOT / "lean")
        return {
            "ok": True,
            "local_root": str(local_root),
            "log_file": str(log_path),
            "log_exists": log_path.is_file(),
            "daemon": daemon,
            "activity": activity,
            "compute_profile": compute_profile,
            "lean_astro_certifier": lean_certifier,
            "latest_promoted": latest_promoted[:5],
            "latest_promoted_all": latest_promoted,
            "canary": canary_status,
            "canary_history": canary_history if isinstance(canary_history, list) else [],
            "findings_sync": findings_sync_status,
            "findings_clean": findings_clean_summary,
            "blackboard": snap,
        }

    @app.get("/api/swarm/status")
    def swarm_status() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        payload = _collect_swarm_status_payload(local_root)
        payload.pop("latest_promoted_all", None)
        return jsonify(_sanitize_json(payload))

    @app.post("/api/formal/provision-lean")
    def formal_provision_lean() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        script_path = REPO_ROOT / "scripts" / "provision_lean_toolchain.py"
        if not script_path.is_file():
            return jsonify(error=f"Lean provisioner script not found: {script_path}"), 404
        cmd = [sys.executable, "-u", str(script_path)]
        if bool(payload.get("check_only", False)):
            cmd.append("--check-only")
        if bool(payload.get("no_download", False)):
            cmd.append("--no-download")
        if bool(payload.get("force", False)):
            cmd.append("--force")
        want_queue = bool(payload.get("queue", False))
        if want_queue:
            job, qpos = manager.enqueue(cmd)
            invalidate_reports_cache()
            return (
                jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=qpos),
                202 if qpos > 0 else 200,
            )
        try:
            job = manager.start(cmd)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    @app.post("/api/swarm/start")
    def swarm_start() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        _ensure_swarm_loaded()
        from acdso.swarm.coordinator import calibrate_swarm_compute_defaults, spawn_daemon_process

        cal = calibrate_swarm_compute_defaults()
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
            tracks = str(payload.get("tracks") or "astro").strip() or "astro"
            raw_b = int(payload.get("astro_batch") or 0)
            raw_w = int(payload.get("astro_workers") or 0)
            astro_batch = max(1, min(16, raw_b if raw_b > 0 else int(cal["recommended_astro_batch"])))
            astro_workers = max(1, min(8, raw_w if raw_w > 0 else int(cal["recommended_astro_workers"])))
            keep_awake = bool(payload.get("keep_awake", True))
            git_push = bool(payload.get("git_push", True))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid swarm start parameter: {exc}"), 400

        try:
            res = spawn_daemon_process(
                local_root=local_root,
                repo_root=REPO_ROOT,
                tracks=tracks,
                keep_awake=keep_awake,
                git_push=git_push,
                astro_batch=astro_batch,
                astro_workers=astro_workers,
                python_exe=sys.executable,
            )
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Failed to start 24/7 swarm daemon: {exc}"), 500
        return jsonify(_sanitize_json(res))

    @app.post("/api/swarm/stop")
    def swarm_stop() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        _ensure_swarm_loaded()
        from acdso.swarm.coordinator import request_daemon_stop

        res = request_daemon_stop(local_root)
        return jsonify(_sanitize_json(res))

    @app.post("/api/swarm/run-once")
    def swarm_run_once() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        daemon_script = REPO_ROOT / "scripts" / "acdso_swarm_daemon.py"
        if not daemon_script.is_file():
            return jsonify(error=f"Swarm CLI script not found: {daemon_script}"), 404

        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
            tracks = str(payload.get("tracks") or "astro").strip() or "astro"
            allowed_track_tokens = {
                "both",
                "all",
                "astro",
                "minerva",
                "literature",
                "strategist",
                "autoresearch",
                "sentinel",
            }
            tokens = [tok.strip().lower() for tok in tracks.split(",") if tok.strip()]
            if not tokens or any(tok not in allowed_track_tokens for tok in tokens):
                return jsonify(error=f"Unsupported tracks value: {tracks}"), 400
            tracks = ",".join(tokens)
            _ensure_swarm_loaded()
            from acdso.swarm.coordinator import calibrate_swarm_compute_defaults

            cal = calibrate_swarm_compute_defaults()
            raw_b = int(payload.get("astro_batch") or 0)
            raw_w = int(payload.get("astro_workers") or 0)
            astro_batch = max(1, min(16, raw_b if raw_b > 0 else int(cal["recommended_astro_batch"])))
            astro_workers = max(1, min(8, raw_w if raw_w > 0 else int(cal["recommended_astro_workers"])))
            min_free_gb = max(1.0, float(payload.get("min_free_disk_gb", 25.0)))
            keep_awake = bool(payload.get("keep_awake", True))
            git_push = bool(payload.get("git_push", False))
            want_queue = bool(payload.get("queue", False))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid run-once parameter: {exc}"), 400

        argv = [
            sys.executable,
            str(daemon_script),
            "--once",
            "--no-tqdm",
            "--tracks",
            tracks,
            "--astro-batch",
            str(astro_batch),
            "--astro-workers",
            str(astro_workers),
            "--min-free-disk-gb",
            f"{min_free_gb:g}",
            "--local-root",
            str(local_root),
            "--repo-root",
            str(REPO_ROOT),
        ]
        if not keep_awake:
            argv.append("--no-keep-awake")
        if not git_push:
            argv.append("--no-git-push")

        if want_queue:
            job, qpos = manager.enqueue(argv)
            invalidate_reports_cache()
            return (
                jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=qpos),
                202 if qpos > 0 else 200,
            )
        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    @app.post("/api/swarm/autostart")
    def swarm_autostart() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        action = str(payload.get("action") or "install").strip().lower()
        if action not in ("install", "remove"):
            return jsonify(error="action must be 'install' or 'remove'."), 400
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        _ensure_swarm_loaded()
        from acdso.swarm.coordinator import install_windows_autostart, remove_windows_autostart

        if action == "install":
            res = install_windows_autostart(
                repo_root=REPO_ROOT,
                local_root=local_root,
                tracks=str(payload.get("tracks") or "astro"),
                keep_awake=bool(payload.get("keep_awake", True)),
                git_push=bool(payload.get("git_push", True)),
                python_exe=sys.executable,
                dry_run=bool(payload.get("dry_run", False)),
            )
        else:
            res = remove_windows_autostart(dry_run=bool(payload.get("dry_run", False)))
        return jsonify(_sanitize_json(res))

    @app.post("/api/swarm/directive")
    def swarm_directive() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        target_agent = str(payload.get("target_agent") or "astro_hunter").strip()
        directive = str(payload.get("directive") or "").strip().lower()
        raw_body = payload.get("payload")
        body: dict[str, Any] = dict(raw_body) if isinstance(raw_body, Mapping) else {}
        if not directive:
            return jsonify(error="Missing required 'directive' field."), 400

        _ensure_swarm_loaded()
        from acdso.swarm.blackboard import SwarmBlackboard

        local_root.mkdir(parents=True, exist_ok=True)
        bb_path = local_root / "swarm_blackboard.sqlite3"
        applied: dict[str, Any] = {}
        with SwarmBlackboard(bb_path) as bb:
            dir_id = bb.enqueue_directive(target_agent, directive, body)
            if directive == "focus_sector":
                if body.get("sector_min") is not None:
                    s_min = max(1, min(150, int(body["sector_min"])))
                    bb.set_kv("focus_sector_min", s_min)
                    applied["focus_sector_min"] = s_min
                if body.get("sector_max") is not None:
                    s_max = max(1, min(150, int(body["sector_max"])))
                    bb.set_kv("focus_sector_max", s_max)
                    applied["focus_sector_max"] = s_max
                if body.get("sector") is not None:
                    sec = max(1, min(150, int(body["sector"])))
                    bb.set_kv("next_tess_sector", sec)
                    applied["next_tess_sector"] = sec
                if body.get("tmag_max") is not None:
                    tm = max(6.0, min(16.0, float(body["tmag_max"])))
                    bb.set_kv("focus_tmag_max", tm)
                    applied["focus_tmag_max"] = tm
                if body.get("max_rstar_rsun") is not None:
                    rs = max(0.2, min(10.0, float(body["max_rstar_rsun"])))
                    bb.set_kv("focus_max_rstar_rsun", rs)
                    applied["focus_max_rstar_rsun"] = rs
                if "skip_known_planets" in body:
                    sk = bool(body["skip_known_planets"])
                    bb.set_kv("focus_skip_known_planets", sk)
                    applied["focus_skip_known_planets"] = sk
                if body.get("astro_batch") is not None:
                    ab = max(1, min(16, int(body["astro_batch"])))
                    bb.set_kv("astro_batch_size", ab)
                    applied["astro_batch_size"] = ab
                if body.get("astro_workers") is not None:
                    aw = max(1, min(8, int(body["astro_workers"])))
                    bb.set_kv("astro_workers", aw)
                    applied["astro_workers"] = aw
                if bool(body.get("purge_known_toi_queued", False)) or bool(body.get("clear_old_queued", False)):
                    purged = bb.purge_queued_astro_targets(
                        max_sector_below=applied.get("focus_sector_min") if bool(body.get("clear_old_queued", False)) else None,
                        purge_known_toi_names=bool(body.get("purge_known_toi_queued", False)),
                    )
                    applied["purged_queued"] = purged
            elif directive in ("vet_star", "prioritize_tic") and body.get("tic_id") is not None:
                tid = int(body["tic_id"])
                enq = bb.enqueue_astro_target(
                    tic_id=tid,
                    target_name=str(body.get("target_name") or f"TIC {tid}"),
                    mission=str(body.get("mission") or "TESS"),
                    sector=int(body.get("sector") or 0),
                    priority=int(body.get("priority") or 1000),
                    requeue_if_exists=True,
                )
                applied["enqueued_tic"] = tid
                applied["queued"] = bool(enq)

        return jsonify(_sanitize_json({"ok": True, "directive_id": dir_id, "applied": applied}))

    @app.post("/api/swarm/reset-breaker")
    def swarm_reset_breaker() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        track = str(payload.get("track") or "all").strip().lower()
        tracks_to_reset = (
            ("astro", "minerva", "literature", "strategist", "sentinel")
            if track == "all"
            else (track,)
        )

        _ensure_swarm_loaded()
        from acdso.swarm.blackboard import SwarmBlackboard

        bb_path = local_root / "swarm_blackboard.sqlite3"
        if not bb_path.is_file():
            return jsonify(ok=True, reset=[])
        with SwarmBlackboard(bb_path) as bb:
            for tr in tracks_to_reset:
                bb.record_breaker_success(tr)
        return jsonify(ok=True, reset=list(tracks_to_reset))

    @app.get("/api/swarm/logs")
    def swarm_logs() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        max_lines = request.args.get("lines", type=int, default=120)
        log_path = local_root / "logs" / "swarm_daemon.log"
        lines = _tail_text_file(log_path, max_lines=max_lines)
        _ensure_swarm_loaded()
        from acdso.swarm.coordinator import get_daemon_status

        daemon = get_daemon_status(local_root)
        activity = _summarize_live_daemon_activity(daemon, lines, log_path)
        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "log_file": str(log_path),
                    "exists": log_path.is_file(),
                    "lines": lines,
                    "count": len(lines),
                    "daemon": daemon,
                    "activity": activity,
                }
            )
        )

    # ------------------------------------------------------------------
    # Planet Hunter Candidates & One-Click Deep-Vetting
    # ------------------------------------------------------------------
    def _query_enriched_candidates(
        local_root: Path,
        *,
        filt: str = "all",
        query: str = "",
        limit: int = 60,
    ) -> list[dict[str, Any]]:
        bb_path = local_root / "swarm_blackboard.sqlite3"
        if not bb_path.is_file():
            return []

        _ensure_swarm_loaded()
        from acdso.swarm.agents import format_rejection_reasons_for_display
        from acdso.swarm.blackboard import SwarmBlackboard

        promoted_only = filt in ("promoted", "novel")
        novelty_filter = "NOVEL_CANDIDATE" if filt == "novel" else None
        with SwarmBlackboard(bb_path) as bb:
            raw_rows = bb.list_planet_candidates(
                limit=limit if not query else min(500, limit * 3),
                promoted_only=promoted_only,
                novelty_status=novelty_filter,
            )

        out: list[dict[str, Any]] = []
        for row in raw_rows:
            if filt == "rejected" and bool(row.get("promoted")):
                continue
            if query:
                hay = f"{row.get('tic_id', '')} {row.get('target_name', '')} {row.get('novelty_status', '')} {row.get('exofop_match', '')}".lower()
                if query not in hay:
                    continue
            audit_raw = row.get("audit")
            audit_obj: dict[str, Any] = dict(audit_raw) if isinstance(audit_raw, Mapping) else {}
            pkt_raw = audit_obj.get("packet")
            pkt: dict[str, Any] = dict(pkt_raw) if isinstance(pkt_raw, Mapping) else {}
            vet_raw = audit_obj.get("vetting")
            vet: dict[str, Any] = dict(vet_raw) if isinstance(vet_raw, Mapping) else {}
            lean_raw = vet.get("lean_formal_certificate")
            lean_cert: dict[str, Any] = dict(lean_raw) if isinstance(lean_raw, Mapping) else {}
            g0_ok = bool(row.get("gate0_pass"))
            g1_ok = bool(row.get("gate1_pass"))
            tpf_skipped = bool(pkt.get("tpf_skipped_pre_gate_failed", False)) or (
                pkt.get("tpf_centroid_sigma") is None
                and (not g0_ok or not g1_ok)
                and not pkt.get("deep_vetting_warning")
            )
            raw_reasons = [str(r) for r in (vet.get("failure_reasons") or [])]
            display_reasons = format_rejection_reasons_for_display(
                raw_reasons,
                gate0_pass=g0_ok,
                gate1_pass=g1_ok,
                tpf_skipped_pre_gate_failed=tpf_skipped,
            )
            out.append(
                {
                    "id": row.get("id"),
                    "tic_id": row.get("tic_id"),
                    "target_name": row.get("target_name"),
                    "sector": row.get("sector"),
                    "sectors_stitched": pkt.get("sectors_stitched"),
                    "period_days": row.get("period_days"),
                    "depth_ppm": row.get("depth_ppm"),
                    "snr": row.get("snr"),
                    "sde": row.get("sde"),
                    "n_transits": row.get("n_transits"),
                    "odd_even_sigma": row.get("odd_even_sigma"),
                    "secondary_snr": row.get("secondary_snr"),
                    "centroid_sigma": row.get("centroid_sigma"),
                    "tpf_centroid_sigma": pkt.get("tpf_centroid_sigma"),
                    "tpf_centroid_arcsec": pkt.get("tpf_centroid_arcsec"),
                    "tpf_off_target_centroid_flag": pkt.get("tpf_off_target_centroid_flag"),
                    "tpf_skipped_pre_gate_failed": tpf_skipped,
                    "gaia_ruwe": pkt.get("gaia_ruwe"),
                    "ruwe_binary_flag": pkt.get("ruwe_binary_flag"),
                    "tmag": pkt.get("tmag"),
                    "stellar_radius_rsun": pkt.get("stellar_radius_rsun"),
                    "implied_rp_rearth": pkt.get("implied_rp_rearth"),
                    "implied_rp_rjup": pkt.get("implied_rp_rjup"),
                    "v_shape_ratio": pkt.get("v_shape_ratio"),
                    "deep_vetting_warning": pkt.get("deep_vetting_warning"),
                    "external_catalog_status": pkt.get("external_catalog_status"),
                    "non_persistent_oos_flag": pkt.get("non_persistent_oos_flag"),
                    "gate0_pass": g0_ok,
                    "gate1_pass": g1_ok,
                    "gate2_pass": bool(row.get("gate2_pass")),
                    "promoted": bool(row.get("promoted")),
                    "lean_certified": bool(lean_cert.get("lean_certified", False)),
                    "lean_verification_mode": lean_cert.get("verification_mode"),
                    "novelty_status": row.get("novelty_status"),
                    "exofop_match": row.get("exofop_match"),
                    "failure_reasons": raw_reasons,
                    "display_reasons": display_reasons,
                    "discovered_at": row.get("discovered_at"),
                }
            )
            if len(out) >= limit:
                break
        return out

    @app.get("/api/swarm/candidates")
    def swarm_candidates() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        filt = str(request.args.get("filter") or "all").strip().lower()
        query = str(request.args.get("q") or "").strip().lower()
        limit = max(1, min(request.args.get("limit", type=int, default=60), 300))
        out = _query_enriched_candidates(local_root, filt=filt, query=query, limit=limit)
        return jsonify(_sanitize_json({"ok": True, "count": len(out), "candidates": out}))

    @app.get("/api/swarm/candidates/<int:candidate_id>")
    def swarm_candidate_detail(candidate_id: int) -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        bb_path = local_root / "swarm_blackboard.sqlite3"
        if not bb_path.is_file():
            return jsonify(error="Swarm blackboard database not found."), 404

        _ensure_swarm_loaded()
        from acdso.swarm.blackboard import SwarmBlackboard

        with SwarmBlackboard(bb_path) as bb:
            rows = bb.list_planet_candidates(limit=500)
        match = next((r for r in rows if int(r.get("id") or -1) == candidate_id), None)
        if match is None:
            return jsonify(error=f"Candidate {candidate_id} not found."), 404
        # Drop duplicate audit_json string since parsed `audit` dict is already present
        detail = {k: v for k, v in match.items() if k != "audit_json"}
        return jsonify(_sanitize_json({"ok": True, "candidate": detail}))

    @app.post("/api/astro/deep-vet")
    def astro_deep_vet() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        script = REPO_ROOT / "scripts" / "run_deep_vet.py"
        if not script.is_file():
            return jsonify(error=f"Deep-vetting script not found: {script}"), 404
        try:
            raw_tic = str(payload.get("tic_id") or "").strip().upper().replace("TIC", "").strip()
            tic_id = int(raw_tic)
            if tic_id <= 0 or tic_id > 9_999_999_999:
                raise ValueError("TIC ID must be a positive integer.")
            max_sectors = max(1, min(24, int(payload.get("max_sectors", 6))))
            local_root = _resolve_swarm_root(payload.get("local_root"))
            want_queue = bool(payload.get("queue", False))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid deep-vet parameter: {exc}"), 400

        cache_dir = local_root / "fits_cache"
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_json = REPO_ROOT / "reports" / f"deep_vet_tic_{tic_id}_{ts}.json"
        argv = [
            sys.executable,
            str(script),
            "--tic-id",
            str(tic_id),
            "--max-sectors",
            str(max_sectors),
            "--cache-dir",
            str(cache_dir),
            "--output",
            str(out_json),
        ]
        if want_queue:
            job, qpos = manager.enqueue(argv)
            invalidate_reports_cache()
            return (
                jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=qpos),
                202 if qpos > 0 else 200,
            )
        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    @app.post("/api/astro/canary/run")
    def astro_canary_run() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        script = REPO_ROOT / "scripts" / "run_astro_canary.py"
        if not script.is_file():
            return jsonify(error=f"Canary calibration script not found: {script}"), 404
        try:
            seed = int(payload.get("seed", 42))
            workers = max(1, min(8, int(payload.get("workers", 4))))
            local_root = _resolve_swarm_root(payload.get("local_root"))
            want_queue = bool(payload.get("queue", False))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid canary parameter: {exc}"), 400

        argv = [
            sys.executable,
            str(script),
            "--seed",
            str(seed),
            "--workers",
            str(workers),
            "--local-root",
            str(local_root),
        ]
        if want_queue:
            job, qpos = manager.enqueue(argv)
            invalidate_reports_cache()
            return (
                jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=qpos),
                202 if qpos > 0 else 200,
            )
        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    @app.post("/api/swarm/sync-findings")
    def swarm_sync_findings() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        script = REPO_ROOT / "scripts" / "sync_swarm_findings.py"
        if not script.is_file():
            return jsonify(error=f"Findings sync script not found: {script}"), 404
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
            clean_only = bool(payload.get("clean_only", False))
            push = bool(payload.get("push", True))
            requeue_tpf = bool(payload.get("requeue_missing_tpf", True))
            node_id = str(payload.get("node_id") or "").strip()
            want_queue = bool(payload.get("queue", False))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid sync-findings parameter: {exc}"), 400

        argv = [
            sys.executable,
            str(script),
            "--local-root",
            str(local_root),
            "--repo-root",
            str(REPO_ROOT),
        ]
        if node_id:
            argv.extend(["--node-id", node_id])
        if clean_only:
            argv.append("--clean-only")
        elif not push:
            argv.append("--no-push")
        if not requeue_tpf:
            argv.append("--no-requeue-tpf")

        if want_queue:
            job, qpos = manager.enqueue(argv)
            invalidate_reports_cache()
            return (
                jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=qpos),
                202 if qpos > 0 else 200,
            )
        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    # ------------------------------------------------------------------
    # MINERvA HEP & Local AI Fusion Status
    # ------------------------------------------------------------------
    @app.get("/api/swarm/minerva")
    def swarm_minerva() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        bb_path = local_root / "swarm_blackboard.sqlite3"
        milestones: list[dict[str, Any]] = []
        queue_counts: dict[str, int] = {}
        strategic_focus: Any = None
        if bb_path.is_file():
            _ensure_swarm_loaded()
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                milestones = bb.list_minerva_milestones(limit=25)
                snap = bb.snapshot(recent_limit=5)
                queue_counts = dict(snap.get("queues", {}).get("minerva", {}))
                strategic_focus = snap.get("kv_state", {}).get("minerva_strategic_focus")

        minerva_scripts = [
            e for e in ALLOWED_CLI_ENTRYPOINTS
            if e["category"] == "MINERvA HEP" and (REPO_ROOT / e["rel_path"]).is_file()
        ]
        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "milestones": milestones,
                    "queue": queue_counts,
                    "strategic_focus": strategic_focus,
                    "scripts": minerva_scripts,
                }
            )
        )

    @app.get("/api/swarm/fusion")
    def swarm_fusion() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        _ensure_swarm_loaded()
        from acdso.swarm.llm_fusion import probe_ollama_detailed

        ollama_info = probe_ollama_detailed(timeout_sec=0.4)
        briefing: Any = None
        bb_path = local_root / "swarm_blackboard.sqlite3"
        if bb_path.is_file():
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                briefing = bb.get_kv("fusion_strategic_briefing")

        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "ollama": ollama_info,
                    "latest_briefing": briefing,
                }
            )
        )

    # ------------------------------------------------------------------
    # Allowlisted Full CLI Command Runner
    # ------------------------------------------------------------------
    @app.get("/api/cli/entrypoints")
    def cli_entrypoints() -> Any:
        entries = []
        for entry in ALLOWED_CLI_ENTRYPOINTS:
            fp = REPO_ROOT / entry["rel_path"]
            entries.append({**entry, "available": fp.is_file()})
        return jsonify(ok=True, entrypoints=entries, presets=list(CLI_PRESETS))

    @app.post("/api/cli/run")
    def cli_run() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None

        ep_id = str(payload.get("entrypoint") or "").strip()
        allowed_map = {e["id"]: e for e in ALLOWED_CLI_ENTRYPOINTS}
        if ep_id not in allowed_map:
            return jsonify(
                error=f"Unsupported CLI entrypoint '{ep_id}'. Choose from allowed ACDSO scripts."
            ), 400

        script_path = (REPO_ROOT / allowed_map[ep_id]["rel_path"]).resolve()
        if not script_path.is_file():
            return jsonify(error=f"Entrypoint file not found on disk: {allowed_map[ep_id]['rel_path']}"), 404

        raw_args = payload.get("args", "")
        if isinstance(raw_args, list):
            arg_list = [str(a) for a in raw_args]
        elif isinstance(raw_args, str):
            if "\x00" in raw_args:
                return jsonify(error="Arguments contain invalid NUL byte."), 400
            try:
                arg_list = shlex.split(raw_args, posix=(os.name != "nt"))
                # Strip surrounding matched quotes left by Windows non-posix shlex
                arg_list = [
                    (a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ("'", '"') else a)
                    for a in arg_list
                ]
            except ValueError as exc:
                return jsonify(error=f"Could not parse CLI arguments: {exc}"), 400
        else:
            return jsonify(error="'args' must be a string or list of strings."), 400

        # For swarm daemon runs inside the WebUI log stream, auto-append --no-tqdm if not already present
        if ep_id == "scripts/acdso_swarm_daemon.py" and "--no-tqdm" not in arg_list and any(
            flag in arg_list for flag in ("--once", "--run-forever")
        ):
            arg_list.append("--no-tqdm")

        argv = [sys.executable, str(script_path), *arg_list]
        want_queue = bool(payload.get("queue", False))
        if want_queue:
            job, qpos = manager.enqueue(argv)
            invalidate_reports_cache()
            return (
                jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=qpos),
                202 if qpos > 0 else 200,
            )
        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    # ------------------------------------------------------------------
    # ACDSO Autoresearch Engine (Sessions, Trials, Leaderboard & Launch)
    # ------------------------------------------------------------------
    @app.get("/api/autoresearch/sessions")
    def autoresearch_sessions() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        domain = (request.args.get("domain") or "").strip().lower() or None
        try:
            limit = max(1, min(int(request.args.get("limit", "50")), 200))
        except ValueError:
            limit = 50
        bb_path = local_root / "swarm_blackboard.sqlite3"
        sessions: list[dict[str, Any]] = []
        if bb_path.is_file():
            _ensure_swarm_loaded()
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                sessions = bb.list_autoresearch_sessions(domain=domain, limit=limit)
        from acdso.autoresearch.spec import DOMAIN_NAMES, PROPOSER_MODES, RATCHET_MODES, SANDBOX_BACKENDS

        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "local_root": str(local_root),
                    "domains": list(DOMAIN_NAMES),
                    "ratchet_modes": list(RATCHET_MODES),
                    "sandbox_backends": list(SANDBOX_BACKENDS),
                    "proposer_modes": list(PROPOSER_MODES),
                    "sessions": sessions,
                }
            )
        )

    @app.get("/api/autoresearch/sessions/<session_id>")
    def autoresearch_session_detail(session_id: str) -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if not session_id or "/" in session_id or "\\" in session_id or ".." in session_id:
            return jsonify(error="Invalid session_id."), 400
        bb_path = local_root / "swarm_blackboard.sqlite3"
        session_row: dict[str, Any] | None = None
        trials: list[dict[str, Any]] = []
        if bb_path.is_file():
            _ensure_swarm_loaded()
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                session_row = bb.get_autoresearch_session(session_id)
                trials = bb.list_autoresearch_trials(session_id, limit=500)
        tsv_path = local_root / "autoresearch" / "sessions" / session_id / "results.tsv"
        from acdso.autoresearch.spec import read_results_tsv

        tsv_rows = read_results_tsv(tsv_path) if tsv_path.is_file() else []
        if session_row is None and not trials and not tsv_rows:
            return jsonify(error=f"Autoresearch session '{session_id}' not found."), 404
        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "session": session_row,
                    "trials": trials,
                    "results_tsv": tsv_rows,
                }
            )
        )

    @app.post("/api/autoresearch/run")
    def autoresearch_run() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        from acdso.autoresearch.spec import DOMAIN_NAMES, PROPOSER_MODES, RATCHET_MODES, SANDBOX_BACKENDS

        domain = str(payload.get("domain") or "tabular").strip().lower()
        if domain not in DOMAIN_NAMES:
            return jsonify(error=f"Unsupported autoresearch domain '{domain}'."), 400
        ratchet_mode = str(payload.get("ratchet_mode") or "pareto_dominance").strip().lower()
        if ratchet_mode not in RATCHET_MODES:
            return jsonify(error=f"Unsupported ratchet_mode '{ratchet_mode}'."), 400
        sandbox = str(payload.get("sandbox_backend") or "auto").strip().lower()
        if sandbox not in SANDBOX_BACKENDS:
            return jsonify(error=f"Unsupported sandbox_backend '{sandbox}'."), 400
        proposer = str(payload.get("proposer_mode") or "auto").strip().lower()
        if proposer not in PROPOSER_MODES:
            return jsonify(error=f"Unsupported proposer_mode '{proposer}'."), 400
        try:
            trials = max(1, min(int(payload.get("trials", 3)), 50))
            time_budget = max(5.0, min(float(payload.get("time_budget_s", 30.0)), 600.0))
            local_root = _resolve_swarm_root(payload.get("local_root"))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid numeric/path parameter: {exc}"), 400

        script_path = (REPO_ROOT / "scripts" / "acdso_autoresearch.py").resolve()
        if not script_path.is_file():
            return jsonify(error="scripts/acdso_autoresearch.py not found on disk."), 404

        argv = [
            sys.executable,
            str(script_path),
            "--domain",
            domain,
            "--trials",
            str(trials),
            "--time-budget",
            f"{time_budget:.1f}",
            "--ratchet-mode",
            ratchet_mode,
            "--sandbox",
            sandbox,
            "--proposer",
            proposer,
            "--local-root",
            str(local_root),
            "--no-git-push",
        ]
        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409
        invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, domain=domain)

    @app.post("/api/autoresearch/enqueue")
    def autoresearch_enqueue() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        _ensure_swarm_loaded()
        from acdso.autoresearch.spec import DOMAIN_NAMES, PROPOSER_MODES, RATCHET_MODES, SANDBOX_BACKENDS
        from acdso.swarm.blackboard import SwarmBlackboard

        domain = str(payload.get("domain") or "tabular").strip().lower()
        if domain not in DOMAIN_NAMES:
            return jsonify(error=f"Unsupported autoresearch domain '{domain}'."), 400
        ratchet_mode = str(payload.get("ratchet_mode") or "pareto_dominance").strip().lower()
        if ratchet_mode not in RATCHET_MODES:
            return jsonify(error=f"Unsupported ratchet_mode '{ratchet_mode}'."), 400
        sandbox = str(payload.get("sandbox_backend") or "auto").strip().lower()
        if sandbox not in SANDBOX_BACKENDS:
            return jsonify(error=f"Unsupported sandbox_backend '{sandbox}'."), 400
        proposer = str(payload.get("proposer_mode") or "auto").strip().lower()
        if proposer not in PROPOSER_MODES:
            return jsonify(error=f"Unsupported proposer_mode '{proposer}'."), 400
        try:
            trials = max(1, min(int(payload.get("trials", 3)), 10))
            time_budget = max(5.0, min(float(payload.get("time_budget_s", 30.0)), 300.0))
            local_root = _resolve_swarm_root(payload.get("local_root"))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid parameter: {exc}"), 400

        bb_path = local_root / "swarm_blackboard.sqlite3"
        with SwarmBlackboard(bb_path) as bb:
            dir_id = bb.enqueue_directive(
                "autoresearch_agent",
                "run_session",
                {
                    "domain": domain,
                    "n_trials": trials,
                    "time_budget_s": time_budget,
                    "ratchet_mode": ratchet_mode,
                    "sandbox_backend": sandbox,
                    "proposer_mode": proposer,
                    "source": "webui_autoresearch_tab",
                },
            )
        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "directive_id": dir_id,
                    "target_agent": "autoresearch_agent",
                    "domain": domain,
                    "n_trials": trials,
                    "time_budget_s": time_budget,
                }
            )
        )

    # ------------------------------------------------------------------
    # Printable Observatory & Physics Menu Reports (All 5 Tabs)
    # ------------------------------------------------------------------
    @app.get("/api/print/swarm")
    def print_swarm() -> Any:
        from .print_reports import render_printable_swarm_report

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        payload = _collect_swarm_status_payload(local_root)
        payload["latest_promoted"] = payload.pop("latest_promoted_all", payload.get("latest_promoted", []))
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_swarm_report(payload, autoprint=autoprint)
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.get("/api/print/candidates")
    def print_candidates() -> Any:
        from .print_reports import render_printable_candidates_table

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        filt = str(request.args.get("filter") or "all").strip().lower()
        query = str(request.args.get("q") or "").strip().lower()
        limit = max(1, min(request.args.get("limit", type=int, default=200), 500))
        rows = _query_enriched_candidates(local_root, filt=filt, query=query, limit=limit)
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_candidates_table(rows, filter_label=filt, query=query, autoprint=autoprint)
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.get("/api/print/candidate/<int:candidate_id>")
    def print_candidate_audit(candidate_id: int) -> Any:
        from .print_reports import render_printable_candidate_audit

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        bb_path = local_root / "swarm_blackboard.sqlite3"
        if not bb_path.is_file():
            return jsonify(error="Swarm blackboard database not found."), 404
        _ensure_swarm_loaded()
        from acdso.swarm.blackboard import SwarmBlackboard

        with SwarmBlackboard(bb_path) as bb:
            rows = bb.list_planet_candidates(limit=1000)
        match = next((r for r in rows if int(r.get("id") or -1) == candidate_id), None)
        if match is None:
            return jsonify(error=f"Candidate {candidate_id} not found."), 404
        detail = {k: v for k, v in match.items() if k != "audit_json"}
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_candidate_audit(detail, autoprint=autoprint)
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.get("/api/print/minerva")
    def print_minerva() -> Any:
        from .print_reports import render_printable_minerva_report

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        bb_path = local_root / "swarm_blackboard.sqlite3"
        milestones: list[dict[str, Any]] = []
        queue_counts: dict[str, int] = {}
        strategic_focus: Any = None
        if bb_path.is_file():
            _ensure_swarm_loaded()
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                milestones = bb.list_minerva_milestones(limit=50)
                snap = bb.snapshot(recent_limit=5)
                queue_counts = dict(snap.get("queues", {}).get("minerva", {}))
                strategic_focus = snap.get("kv_state", {}).get("minerva_strategic_focus")

        from . import app as _webui_app

        reports_dir = Path(getattr(_webui_app, "REPORTS_DIR", REPO_ROOT / "reports"))
        physics_reports: list[dict[str, Any]] = []
        if reports_dir.is_dir():
            def _safe_mtime(p: Path) -> float:
                try:
                    return p.stat().st_mtime if p.is_file() else 0.0
                except OSError:
                    return 0.0

            for fp in sorted(reports_dir.rglob("*"), key=_safe_mtime, reverse=True):
                try:
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(reports_dir).as_posix()
                    size_bytes = int(fp.stat().st_size)
                except OSError:
                    continue
                if "webui_logs" in rel.split("/") or any(part.startswith(".") for part in rel.split("/")):
                    continue
                low = rel.lower()
                if any(tok in low for tok in ("minerva", "physics", "hep", "wiener", "unfold", "technote", "root6")):
                    if fp.suffix.lower() in (".html", ".json", ".md", ".csv", ".png", ".svg"):
                        physics_reports.append(
                            {
                                "path": rel,
                                "kind": fp.suffix.lower().lstrip("."),
                                "size": size_bytes,
                            }
                        )
                        if len(physics_reports) >= 40:
                            break
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_minerva_report(
            milestones,
            queue_counts,
            strategic_focus,
            physics_reports,
            autoprint=autoprint,
        )
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.get("/api/print/fusion")
    def print_fusion() -> Any:
        from .print_reports import render_printable_fusion_report

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        _ensure_swarm_loaded()
        from acdso.swarm.llm_fusion import probe_ollama_detailed

        ollama_info = probe_ollama_detailed(timeout_sec=0.4)
        briefing: Any = None
        bb_path = local_root / "swarm_blackboard.sqlite3"
        if bb_path.is_file():
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                briefing = bb.get_kv("fusion_strategic_briefing")
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_fusion_report(ollama_info, briefing, autoprint=autoprint)
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.get("/api/print/autoresearch/<session_id>")
    def print_autoresearch(session_id: str) -> Any:
        from .print_reports import render_printable_autoresearch_report

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if not session_id or "/" in session_id or "\\" in session_id or ".." in session_id:
            return jsonify(error="Invalid session_id."), 400
        bb_path = local_root / "swarm_blackboard.sqlite3"
        session_row: dict[str, Any] | None = None
        trials: list[dict[str, Any]] = []
        if bb_path.is_file():
            _ensure_swarm_loaded()
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                session_row = bb.get_autoresearch_session(session_id)
                trials = bb.list_autoresearch_trials(session_id, limit=500)
        tsv_path = local_root / "autoresearch" / "sessions" / session_id / "results.tsv"
        from acdso.autoresearch.spec import read_results_tsv

        tsv_rows = read_results_tsv(tsv_path) if tsv_path.is_file() else []
        if session_row is None and not trials and not tsv_rows:
            return jsonify(error=f"Autoresearch session '{session_id}' not found."), 404
        merged_trials = trials if trials else tsv_rows
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_autoresearch_report(
            session_row,
            merged_trials,
            session_id=session_id,
            autoprint=autoprint,
        )
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.get("/api/print/all")
    def print_all_compendium() -> Any:
        from .print_reports import render_json_report_section, render_printable_all_reports

        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        autoprint = request.args.get("autoprint") == "1"
        include_rejected = request.args.get("include_rejected") == "1"
        max_dossiers = max(0, min(request.args.get("max_dossiers", type=int, default=25), 50))
        max_reports = max(0, min(request.args.get("max_reports", type=int, default=8), 20))
        max_sessions = max(0, min(request.args.get("max_sessions", type=int, default=6), 15))

        # 1. Swarm Observatory status
        swarm_payload = _collect_swarm_status_payload(local_root)
        swarm_payload["latest_promoted"] = swarm_payload.pop(
            "latest_promoted_all", swarm_payload.get("latest_promoted", [])
        )

        # 2. Candidates table (all promoted first, plus recent audited rows)
        cand_filter = "all" if include_rejected else "promoted"
        candidates = _query_enriched_candidates(
            local_root,
            filt=cand_filter,
            limit=200 if include_rejected else 100,
        )
        if not candidates and not include_rejected:
            cand_filter = "all"
            candidates = _query_enriched_candidates(local_root, filt="all", limit=60)

        # 3. Full dossiers, MINERvA milestones, Autoresearch sessions & Fusion briefing from SQLite
        bb_path = local_root / "swarm_blackboard.sqlite3"
        promoted_dossiers: list[dict[str, Any]] = []
        milestones: list[dict[str, Any]] = []
        minerva_queue: dict[str, int] = {}
        minerva_focus: Any = None
        ar_bundles: list[dict[str, Any]] = []
        briefing: Any = None

        if bb_path.is_file():
            _ensure_swarm_loaded()
            from acdso.swarm.blackboard import SwarmBlackboard

            with SwarmBlackboard(bb_path) as bb:
                if max_dossiers > 0:
                    raw_prom = bb.list_planet_candidates(limit=max_dossiers, promoted_only=True)
                    promoted_dossiers = [{k: v for k, v in r.items() if k != "audit_json"} for r in raw_prom]
                milestones = bb.list_minerva_milestones(limit=50)
                snap = bb.snapshot(recent_limit=5)
                minerva_queue = dict(snap.get("queues", {}).get("minerva", {}))
                minerva_focus = snap.get("kv_state", {}).get("minerva_strategic_focus")
                briefing = bb.get_kv("fusion_strategic_briefing")
                if max_sessions > 0:
                    sessions = bb.list_autoresearch_sessions(limit=max_sessions)
                    for sess in sessions:
                        sid = str(sess.get("session_id") or "")
                        if not sid:
                            continue
                        trials = bb.list_autoresearch_trials(sid, limit=250)
                        if not trials:
                            tsv_path = local_root / "autoresearch" / "sessions" / sid / "results.tsv"
                            if tsv_path.is_file():
                                from acdso.autoresearch.spec import read_results_tsv

                                trials = list(read_results_tsv(tsv_path))
                        ar_bundles.append({"session_id": sid, "session": sess, "trials": trials})

        # 4. Physics report index + latest structured JSON reports from reports/
        from . import app as _webui_app

        reports_dir = Path(getattr(_webui_app, "REPORTS_DIR", REPO_ROOT / "reports"))
        physics_reports: list[dict[str, Any]] = []
        workbench_reports: list[dict[str, Any]] = []
        if reports_dir.is_dir():
            def _safe_mtime_all(p: Path) -> float:
                try:
                    return p.stat().st_mtime if p.is_file() else 0.0
                except OSError:
                    return 0.0

            all_files = sorted(reports_dir.rglob("*"), key=_safe_mtime_all, reverse=True)
            for fp in all_files:
                try:
                    if not fp.is_file():
                        continue
                    rel = fp.relative_to(reports_dir).as_posix()
                    size_bytes = int(fp.stat().st_size)
                except OSError:
                    continue
                parts_rel = rel.split("/")
                if "webui_logs" in parts_rel or any(part.startswith(".") for part in parts_rel):
                    continue
                low = rel.lower()
                suf = fp.suffix.lower()
                if (
                    len(physics_reports) < 40
                    and suf in (".html", ".json", ".md", ".csv", ".png", ".svg")
                    and any(tok in low for tok in ("minerva", "physics", "hep", "wiener", "unfold", "technote", "root6"))
                ):
                    physics_reports.append({"path": rel, "kind": suf.lstrip("."), "size": size_bytes})

                if len(workbench_reports) < max_reports and suf == ".json" and size_bytes <= 4 * 1024 * 1024:
                    try:
                        parsed = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
                        kicker_lbl, body_snip = render_json_report_section(rel, parsed, None)
                        workbench_reports.append({"path": rel, "kicker": kicker_lbl, "body_html": body_snip})
                    except Exception:  # noqa: BLE001
                        continue

        # 5. Local Ollama probe (strict 400ms cap)
        _ensure_swarm_loaded()
        from acdso.swarm.llm_fusion import probe_ollama_detailed

        ollama_info = probe_ollama_detailed(timeout_sec=0.4)

        html_doc = render_printable_all_reports(
            swarm_status=swarm_payload,
            candidates=candidates,
            promoted_dossiers=promoted_dossiers,
            minerva_milestones=milestones,
            minerva_queue=minerva_queue,
            minerva_focus=minerva_focus,
            physics_reports=physics_reports,
            workbench_reports=workbench_reports,
            autoresearch_sessions=ar_bundles,
            ollama=ollama_info,
            briefing=briefing,
            filter_label=cand_filter,
            autoprint=autoprint,
        )
        return Response(
            html_doc,
            mimetype="text/html; charset=utf-8",
            headers={"Cache-Control": "no-store"},
        )
