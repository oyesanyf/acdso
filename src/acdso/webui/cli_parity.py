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
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping

from flask import Flask, jsonify, request, send_file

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
    @app.get("/api/swarm/status")
    def swarm_status() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        from acdso.swarm.blackboard import SwarmBlackboard
        from acdso.swarm.coordinator import get_daemon_status

        daemon = get_daemon_status(local_root)
        bb_path = local_root / "swarm_blackboard.sqlite3"
        snap: dict[str, Any] | None = None
        if bb_path.is_file():
            with SwarmBlackboard(bb_path) as bb:
                snap = bb.snapshot(recent_limit=15)

        log_path = local_root / "logs" / "swarm_daemon.log"
        return jsonify(
            _sanitize_json(
                {
                    "ok": True,
                    "local_root": str(local_root),
                    "log_file": str(log_path),
                    "log_exists": log_path.is_file(),
                    "daemon": daemon,
                    "blackboard": snap,
                }
            )
        )

    @app.post("/api/swarm/start")
    def swarm_start() -> Any:
        payload, err = _json_body()
        if err is not None:
            return err
        assert payload is not None
        try:
            local_root = _resolve_swarm_root(payload.get("local_root"))
            tracks = str(payload.get("tracks") or "astro").strip() or "astro"
            astro_batch = max(1, min(16, int(payload.get("astro_batch", 4))))
            astro_workers = max(1, min(8, int(payload.get("astro_workers", 4))))
            keep_awake = bool(payload.get("keep_awake", True))
            git_push = bool(payload.get("git_push", True))
        except (TypeError, ValueError) as exc:
            return jsonify(error=f"Invalid swarm start parameter: {exc}"), 400

        from acdso.swarm.coordinator import spawn_daemon_process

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
            if tracks not in ("both", "all", "astro", "minerva", "literature", "strategist"):
                return jsonify(error=f"Unsupported tracks value: {tracks}"), 400
            astro_batch = max(1, min(16, int(payload.get("astro_batch", 4))))
            astro_workers = max(1, min(8, int(payload.get("astro_workers", 4))))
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

        from acdso.swarm.blackboard import SwarmBlackboard

        local_root.mkdir(parents=True, exist_ok=True)
        bb_path = local_root / "swarm_blackboard.sqlite3"
        applied: dict[str, Any] = {}
        with SwarmBlackboard(bb_path) as bb:
            dir_id = bb.enqueue_directive(target_agent, directive, body)
            if directive == "focus_sector":
                if body.get("sector_min") is not None:
                    s_min = max(1, min(99, int(body["sector_min"])))
                    bb.set_kv("focus_sector_min", s_min)
                    applied["focus_sector_min"] = s_min
                if body.get("sector_max") is not None:
                    s_max = max(1, min(99, int(body["sector_max"])))
                    bb.set_kv("focus_sector_max", s_max)
                    applied["focus_sector_max"] = s_max
                if body.get("sector") is not None:
                    sec = max(1, min(99, int(body["sector"])))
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
        return jsonify(
            ok=True,
            log_file=str(log_path),
            exists=log_path.is_file(),
            lines=lines,
            count=len(lines),
        )

    # ------------------------------------------------------------------
    # Planet Hunter Candidates & One-Click Deep-Vetting
    # ------------------------------------------------------------------
    @app.get("/api/swarm/candidates")
    def swarm_candidates() -> Any:
        try:
            local_root = _resolve_swarm_root(request.args.get("local_root"))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        filt = str(request.args.get("filter") or "all").strip().lower()
        query = str(request.args.get("q") or "").strip().lower()
        limit = max(1, min(request.args.get("limit", type=int, default=60), 300))
        bb_path = local_root / "swarm_blackboard.sqlite3"
        if not bb_path.is_file():
            return jsonify(ok=True, count=0, candidates=[])

        from acdso.swarm.blackboard import SwarmBlackboard

        promoted_only = filt in ("promoted", "novel")
        novelty_filter = "NOVEL_CANDIDATE" if filt == "novel" else None
        with SwarmBlackboard(bb_path) as bb:
            raw_rows = bb.list_planet_candidates(
                limit=limit if not query else min(300, limit * 3),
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
                    "gaia_ruwe": pkt.get("gaia_ruwe"),
                    "tmag": pkt.get("tmag"),
                    "stellar_radius_rsun": pkt.get("stellar_radius_rsun"),
                    "implied_rp_rearth": pkt.get("implied_rp_rearth"),
                    "non_persistent_oos_flag": pkt.get("non_persistent_oos_flag"),
                    "gate0_pass": bool(row.get("gate0_pass")),
                    "gate1_pass": bool(row.get("gate1_pass")),
                    "gate2_pass": bool(row.get("gate2_pass")),
                    "promoted": bool(row.get("promoted")),
                    "novelty_status": row.get("novelty_status"),
                    "exofop_match": row.get("exofop_match"),
                    "failure_reasons": vet.get("failure_reasons") or [],
                    "discovered_at": row.get("discovered_at"),
                }
            )
            if len(out) >= limit:
                break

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
