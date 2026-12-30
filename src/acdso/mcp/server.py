"""ACDSO Global MCP Server (``acdso-discovery``) for the 24/7 Scientific Discovery Swarm.

Supports ``mcp.server.mcpserver.MCPServer`` (primary) with automatic fallback to
``mcp.server.fastmcp.FastMCP``, while keeping all 22 underlying tool handlers (16 core
swarm control + 6 multi-model local LLM Fusion cognitive tools) as directly-testable,
strictly-typed Python methods returning strict RFC 8259 JSON.
"""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from acdso.swarm.agents import (
    DEFAULT_ARXIV_API_URL,
    DEFAULT_NASA_TAP_URL,
    DEFAULT_OLLAMA_BASE_URL,
    MINERVA_ME_NU_PLAYLISTS,
    LiteratureSynthesizerAgent,
    SwarmAgentConfig,
)
from acdso.swarm.blackboard import (
    DEFAULT_LOCAL_SWARM_ROOT,
    SwarmBlackboard,
    strict_json_dumps,
    utc_now_iso,
)
from acdso.swarm.coordinator import (
    DEFAULT_AUTOSTART_TASK_NAME,
    SwarmConfig,
    SwarmCoordinator,
    get_daemon_status,
    install_windows_autostart,
    normalize_tracks,
    remove_windows_autostart,
    request_daemon_stop,
    spawn_daemon_process,
)
from acdso.swarm.llm_fusion import (
    FORBIDDEN_AUTONOMOUS_DIRECTIVES,
    FusionConfig,
    LocalLLMFusionEngine,
)
from acdso.swarm.publisher import (
    DEFAULT_EXPECTED_REMOTE_SLUG,
    DEFAULT_PUBLISH_BRANCH,
    SwarmReportPublisher,
    build_github_urls,
    resolve_default_repo_root,
)

MCP_SERVER_NAME: str = "acdso-discovery"

MCP_TOOL_NAMES: Tuple[str, ...] = (
    "acdso_swarm_status",
    "start_acdso_swarm",
    "stop_acdso_swarm",
    "install_swarm_autostart",
    "remove_swarm_autostart",
    "run_acdso_swarm_cycle",
    "reset_acdso_swarm_breaker",
    "read_swarm_blackboard",
    "post_swarm_directive",
    "list_planet_candidates",
    "inspect_planet_candidate",
    "vet_specific_star",
    "minerva_research_status",
    "queue_minerva_playlist",
    "minerva_arxiv_watch",
    "export_swarm_digest",
    "acdso_fusion_status",
    "fusion_next_scientific_questions",
    "fusion_read_papers_and_emails",
    "fusion_diagnose_detector_quirk",
    "fusion_generate_schema_adapter",
    "fusion_draft_plain_language_slides",
    "autoresearch_init_session",
    "autoresearch_status",
    "autoresearch_run_trial",
    "autoresearch_step_autonomous",
    "autoresearch_leaderboard",
    "autoresearch_export_champion",
)


def detect_mcp_backend() -> Dict[str, Any]:
    """Detect whether ``MCPServer`` or ``FastMCP`` is importable from the ``mcp`` SDK."""
    for mod_path, cls_name in (
        ("mcp.server.mcpserver", "MCPServer"),
        ("mcp.server.fastmcp", "FastMCP"),
    ):
        try:
            mod = importlib.import_module(mod_path)
            cls = getattr(mod, cls_name, None)
            if cls is not None:
                return {"available": True, "module": mod_path, "class_name": cls_name}
        except Exception:
            continue
    return {"available": False, "module": None, "class_name": None}


class AcdsoDiscoveryTools:
    """Directly callable, strictly-typed implementation of all 22 ``acdso-discovery`` MCP tools."""

    def __init__(
        self,
        *,
        local_root: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        blackboard_path: Optional[Path] = None,
        expected_remote_slug: str = DEFAULT_EXPECTED_REMOTE_SLUG,
        publish_branch: str = DEFAULT_PUBLISH_BRANCH,
        tap_url: str = DEFAULT_NASA_TAP_URL,
        arxiv_url: str = DEFAULT_ARXIV_API_URL,
        ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL,
        allow_remote_astro: bool = True,
        allow_remote_minerva: bool = True,
        allow_remote_arxiv: bool = True,
        allow_ollama: bool = True,
        auto_git_commit: bool = True,
        auto_git_push: bool = True,
        use_publish_worktree: bool = True,
        fusion_openai_base_url: Optional[str] = None,
        fusion_openai_models: Tuple[str, ...] = (),
        fusion_openai_api_key: Optional[str] = None,
        fusion_parallel: bool = False,
        fusion_engine: Optional[LocalLLMFusionEngine] = None,
    ) -> None:
        self.local_root: Path = Path(local_root) if local_root is not None else DEFAULT_LOCAL_SWARM_ROOT
        self.repo_root: Path = Path(repo_root).resolve() if repo_root is not None else resolve_default_repo_root()
        self.blackboard_path: Path = (
            Path(blackboard_path) if blackboard_path is not None else (self.local_root / "swarm_blackboard.sqlite3")
        )
        self.expected_remote_slug: str = str(expected_remote_slug)
        self.publish_branch: str = str(publish_branch)
        self.tap_url: str = str(tap_url)
        self.arxiv_url: str = str(arxiv_url)
        self.ollama_base_url: str = str(ollama_base_url)
        self.allow_remote_astro: bool = bool(allow_remote_astro)
        self.allow_remote_minerva: bool = bool(allow_remote_minerva)
        self.allow_remote_arxiv: bool = bool(allow_remote_arxiv)
        self.allow_ollama: bool = bool(allow_ollama)
        self.auto_git_commit: bool = bool(auto_git_commit)
        self.auto_git_push: bool = bool(auto_git_push)
        self.use_publish_worktree: bool = bool(use_publish_worktree)
        self.fusion_openai_base_url: Optional[str] = fusion_openai_base_url
        self.fusion_openai_models: Tuple[str, ...] = tuple(fusion_openai_models)
        self.fusion_openai_api_key: Optional[str] = fusion_openai_api_key
        self.fusion_parallel: bool = bool(fusion_parallel)
        self._injected_fusion_engine: Optional[LocalLLMFusionEngine] = fusion_engine

    def _build_fusion_engine(self) -> LocalLLMFusionEngine:
        if self._injected_fusion_engine is not None:
            return self._injected_fusion_engine
        cfg = FusionConfig(
            ollama_base_url=self.ollama_base_url,
            allow_ollama=self.allow_ollama,
            openai_base_url=self.fusion_openai_base_url,
            openai_models=self.fusion_openai_models,
            openai_api_key=self.fusion_openai_api_key,
            workspace_root=self.repo_root,
            parallel=self.fusion_parallel,
        )
        return LocalLLMFusionEngine(cfg)

    def _open_blackboard(self) -> SwarmBlackboard:
        return SwarmBlackboard(self.blackboard_path)

    def _build_publisher(self, *, auto_commit: Optional[bool] = None, auto_push: Optional[bool] = None) -> SwarmReportPublisher:
        return SwarmReportPublisher(
            local_root=self.local_root,
            repo_root=self.repo_root,
            expected_remote_slug=self.expected_remote_slug,
            publish_branch=self.publish_branch,
            auto_git_commit=self.auto_git_commit if auto_commit is None else bool(auto_commit),
            auto_git_push=self.auto_git_push if auto_push is None else bool(auto_push),
            use_publish_worktree=self.use_publish_worktree,
        )

    def _build_agent_config(self, *, auto_publish: bool = True) -> SwarmAgentConfig:
        return SwarmAgentConfig(
            local_root=self.local_root,
            repo_root=self.repo_root,
            tap_url=self.tap_url,
            arxiv_url=self.arxiv_url,
            ollama_base_url=self.ollama_base_url,
            allow_remote_astro=self.allow_remote_astro,
            allow_remote_minerva=self.allow_remote_minerva,
            allow_remote_arxiv=self.allow_remote_arxiv,
            allow_ollama=self.allow_ollama,
            auto_publish_reports=auto_publish,
            fusion_openai_base_url=self.fusion_openai_base_url,
            fusion_openai_models=self.fusion_openai_models,
            fusion_parallel=self.fusion_parallel,
        )

    def _build_coordinator(
        self,
        *,
        tracks: Tuple[str, ...] = ("astro", "minerva", "literature", "sentinel"),
        auto_git_commit: Optional[bool] = None,
        auto_git_push: Optional[bool] = None,
    ) -> SwarmCoordinator:
        cfg = SwarmConfig(
            local_root=self.local_root,
            repo_root=self.repo_root,
            blackboard_path=self.blackboard_path,
            tracks=tracks,
            auto_git_commit=self.auto_git_commit if auto_git_commit is None else bool(auto_git_commit),
            auto_git_push=self.auto_git_push if auto_git_push is None else bool(auto_git_push),
            publish_branch=self.publish_branch,
            expected_remote_slug=self.expected_remote_slug,
            use_publish_worktree=self.use_publish_worktree,
            agent_config=self._build_agent_config(auto_publish=True),
        )
        return SwarmCoordinator(cfg)

    # 1. acdso_swarm_status
    def acdso_swarm_status(self, recent_limit: int = 10) -> str:
        """Return daemon health, heartbeats, queue counts, circuit breakers, and discovery counters."""
        daemon = get_daemon_status(self.local_root)
        with self._open_blackboard() as bb:
            snap = bb.snapshot(recent_limit=recent_limit)
        payload = {
            "ok": True,
            "server": MCP_SERVER_NAME,
            "mcp_backend": detect_mcp_backend(),
            "daemon": daemon,
            "blackboard": snap,
        }
        return strict_json_dumps(payload, indent=2)

    # 2. start_acdso_swarm
    def start_acdso_swarm(
        self,
        tracks: str = "both",
        keep_awake: bool = True,
        git_push: bool = True,
    ) -> str:
        """Spawn the detached non-sleeping 24/7 ACDSO discovery swarm daemon."""
        try:
            res = spawn_daemon_process(
                local_root=self.local_root,
                repo_root=self.repo_root,
                tracks=tracks,
                keep_awake=keep_awake,
                git_push=git_push,
            )
            return strict_json_dumps({"ok": True, **res}, indent=2)
        except Exception as exc:  # noqa: BLE001
            return strict_json_dumps({"ok": False, "error": str(exc)}, indent=2)

    # 3. stop_acdso_swarm
    def stop_acdso_swarm(self, timeout_sec: float = 15.0) -> str:
        """Gracefully stop the running 24/7 swarm daemon via stop.flag and wait for clean exit."""
        res = request_daemon_stop(self.local_root, timeout_sec=timeout_sec)
        return strict_json_dumps({"ok": True, **res}, indent=2)

    # 4. install_swarm_autostart
    def install_swarm_autostart(
        self,
        task_name: str = DEFAULT_AUTOSTART_TASK_NAME,
        tracks: str = "both",
        keep_awake: bool = True,
        git_push: bool = True,
        dry_run: bool = False,
    ) -> str:
        """Register the Windows AtLogOn Scheduled Task (ACDSO-24x7-Discovery-Swarm) cleanly."""
        res = install_windows_autostart(
            repo_root=self.repo_root,
            local_root=self.local_root,
            task_name=task_name,
            tracks=tracks,
            keep_awake=keep_awake,
            git_push=git_push,
            dry_run=dry_run,
        )
        return strict_json_dumps({"ok": bool(res.get("installed") or dry_run), **res}, indent=2)

    # 5. remove_swarm_autostart
    def remove_swarm_autostart(
        self,
        task_name: str = DEFAULT_AUTOSTART_TASK_NAME,
        dry_run: bool = False,
    ) -> str:
        """Remove the Windows AtLogOn Scheduled Task for the ACDSO discovery swarm."""
        res = remove_windows_autostart(task_name=task_name, dry_run=dry_run)
        return strict_json_dumps({"ok": bool(res.get("removed") or dry_run), **res}, indent=2)

    # 6. run_acdso_swarm_cycle
    def run_acdso_swarm_cycle(
        self,
        tracks: str = "both",
        commit_and_push: bool = False,
    ) -> str:
        """Execute one bounded concurrent multi-agent discovery cycle immediately."""
        norm = normalize_tracks(tracks)
        with self._build_coordinator(
            tracks=norm,
            auto_git_commit=commit_and_push,
            auto_git_push=commit_and_push,
        ) as coord:
            res = coord.run_once(tracks=norm)
        return strict_json_dumps({"ok": True, **res}, indent=2)

    # 7. reset_acdso_swarm_breaker
    def reset_acdso_swarm_breaker(self, track: Optional[str] = None) -> str:
        """Reset circuit breaker state for one track (or all tracks when omitted)."""
        with self._open_blackboard() as bb:
            rows = bb.reset_breaker(track=track)
        return strict_json_dumps(
            {
                "ok": True,
                "track": track or "all",
                "breakers_reset": rows,
                "timestamp_utc": utc_now_iso(),
            },
            indent=2,
        )

    # 8. read_swarm_blackboard
    def read_swarm_blackboard(self, recent_limit: int = 20) -> str:
        """Read a complete strict-JSON snapshot of the WAL SQLite swarm blackboard."""
        with self._open_blackboard() as bb:
            snap = bb.snapshot(recent_limit=recent_limit)
        return strict_json_dumps({"ok": True, **snap}, indent=2)

    # 9. post_swarm_directive
    def post_swarm_directive(
        self,
        target_agent: str,
        directive: str,
        payload_json: str = "{}",
    ) -> str:
        """Enqueue a structured directive for a specialist agent (or ``all``)."""
        try:
            parsed = json.loads(payload_json) if payload_json.strip() else {}
            if not isinstance(parsed, dict):
                return strict_json_dumps(
                    {"ok": False, "error": "payload_json must decode to a JSON object."},
                    indent=2,
                )
        except json.JSONDecodeError as exc:
            return strict_json_dumps({"ok": False, "error": f"Invalid payload_json: {exc}"}, indent=2)

        with self._open_blackboard() as bb:
            dir_id = bb.enqueue_directive(target_agent, directive, parsed)
        return strict_json_dumps(
            {
                "ok": True,
                "directive_id": dir_id,
                "target_agent": target_agent,
                "directive": directive,
                "payload": parsed,
            },
            indent=2,
        )

    # 10. list_planet_candidates
    def list_planet_candidates(
        self,
        promoted_only: bool = False,
        novelty_status: Optional[str] = None,
        limit: int = 50,
    ) -> str:
        """List audited exoplanet candidates recorded in ``planet_candidates``."""
        with self._open_blackboard() as bb:
            rows = bb.list_planet_candidates(
                promoted_only=promoted_only,
                novelty_status=novelty_status,
                limit=limit,
            )
        return strict_json_dumps(
            {"ok": True, "count": len(rows), "candidates": rows},
            indent=2,
        )

    # 11. inspect_planet_candidate
    def inspect_planet_candidate(
        self,
        candidate_id: Optional[int] = None,
        tic_id: Optional[int] = None,
    ) -> str:
        """Inspect full audit JSON, vetting metrics, and report paths for one planet candidate."""
        if candidate_id is None and tic_id is None:
            return strict_json_dumps(
                {"ok": False, "error": "Provide either candidate_id or tic_id."},
                indent=2,
            )
        with self._open_blackboard() as bb:
            row = bb.get_planet_candidate(candidate_id=candidate_id, tic_id=tic_id)
        if row is None:
            return strict_json_dumps(
                {"ok": False, "error": "No matching planet candidate found.", "candidate_id": candidate_id, "tic_id": tic_id},
                indent=2,
            )
        return strict_json_dumps({"ok": True, "candidate": row}, indent=2)

    # 12. vet_specific_star
    def vet_specific_star(
        self,
        tic_id: int,
        target_name: str = "",
        sector: int = 0,
        raw_fits_path: Optional[str] = None,
        run_now: bool = False,
    ) -> str:
        """Prioritize a specific TIC star for immediate transit search & adversarial vetting."""
        tname = target_name.strip() or f"TIC {int(tic_id)}"
        with self._open_blackboard() as bb:
            enqueued = bb.enqueue_astro_target(
                tic_id=int(tic_id),
                target_name=tname,
                mission="TESS",
                sector=int(sector),
                priority=1000,
                raw_fits_path=raw_fits_path,
                requeue_if_exists=True,
            )
            dir_id = bb.enqueue_directive(
                "astro_hunter",
                "prioritize_tic",
                {
                    "tic_id": int(tic_id),
                    "target_name": tname,
                    "sector": int(sector),
                    "priority": 1000,
                    "raw_fits_path": raw_fits_path,
                },
            )

        cycle_result: Optional[Dict[str, Any]] = None
        latest_candidate: Optional[Dict[str, Any]] = None
        if run_now:
            with self._build_coordinator(tracks=("astro",), auto_git_commit=False, auto_git_push=False) as coord:
                cycle_result = coord.run_once(tracks=("astro",))
                latest_candidate = coord.blackboard.get_planet_candidate(tic_id=int(tic_id))

        return strict_json_dumps(
            {
                "ok": True,
                "tic_id": int(tic_id),
                "target_name": tname,
                "sector": int(sector),
                "enqueued": enqueued,
                "directive_id": dir_id,
                "cycle_result": cycle_result,
                "candidate": latest_candidate,
            },
            indent=2,
        )

    # 13. minerva_research_status
    def minerva_research_status(
        self,
        playlist: Optional[str] = None,
        limit: int = 20,
    ) -> str:
        """Summarize MINERvA ME nu-mode progress, POT, Gate 0-2 blinding state, and milestones."""
        with self._open_blackboard() as bb:
            milestones = bb.list_minerva_milestones(playlist=playlist, limit=limit)
            snap = bb.snapshot(recent_limit=limit)
            pl_progress = (
                bb.summarize_minerva_playlist_progress(playlist)
                if playlist is not None
                else bb.summarize_minerva_playlist_progress("minervame1A")
            )
        return strict_json_dumps(
            {
                "ok": True,
                "supported_playlists": list(MINERVA_ME_NU_PLAYLISTS),
                "focused_playlist_progress": pl_progress,
                "queue_counts": snap["queues"]["minerva"],
                "totals": {
                    "total_pot_data": snap["minerva_summary"]["total_pot_data"],
                    "total_pot_mc": snap["minerva_summary"]["total_pot_mc"],
                    "events_selected_total": snap["minerva_summary"]["events_selected_total"],
                },
                "milestones": milestones,
            },
            indent=2,
        )

    # 14. queue_minerva_playlist
    def queue_minerva_playlist(
        self,
        playlist: str = "minervame1A",
        stream_type: str = "MC",
        urls: Optional[Sequence[str]] = None,
        playlist_file: Optional[str] = None,
        max_subruns: int = 20,
        priority: int = 600,
    ) -> str:
        """Queue MINERvA ME playlist subruns (from URLs, playlist file, or auto-discovered catalog)."""
        url_list: List[str] = []
        discovered_file: Optional[str] = None
        if urls:
            url_list.extend(str(u).strip() for u in urls if str(u).strip())
        if playlist_file:
            pf = Path(playlist_file)
            if not pf.is_file():
                return strict_json_dumps(
                    {"ok": False, "error": f"Playlist file not found: {pf}"},
                    indent=2,
                )
            discovered_file = str(pf)
            for raw in pf.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if line and not line.startswith("#"):
                    url_list.append(line)
        elif not url_list:
            # Auto-discover official MINERvA playlist file for (playlist, stream_type) if available
            pl_low = str(playlist).strip().lower()
            st_tag = f"_{str(stream_type).strip().lower()}"
            for pdir in self._build_agent_config(auto_publish=False).minerva_playlist_dirs:
                if not pdir.is_dir():
                    continue
                for candidate in sorted(pdir.glob("*.txt")):
                    cname = candidate.name.lower()
                    if pl_low in cname and st_tag in cname and "1file" not in cname:
                        discovered_file = str(candidate)
                        for raw in candidate.read_text(encoding="utf-8", errors="replace").splitlines():
                            line = raw.strip()
                            if line and not line.startswith("#"):
                                url_list.append(line)
                        break
                if url_list:
                    break

        items = [
            {
                "playlist": str(playlist),
                "stream_type": str(stream_type).upper(),
                "subrun_index": idx,
                "xrootd_url": uri,
                "priority": int(priority),
            }
            for idx, uri in enumerate(url_list[: max(1, int(max_subruns))])
        ]
        with self._open_blackboard() as bb:
            inserted = bb.enqueue_minerva_subruns_bulk(items)
            dir_id = bb.enqueue_directive(
                "minerva_harvester",
                "queue_playlist",
                {
                    "playlist": str(playlist),
                    "stream_type": str(stream_type).upper(),
                    "count": len(items),
                    "playlist_file": discovered_file,
                },
            )
        return strict_json_dumps(
            {
                "ok": True,
                "playlist": str(playlist),
                "stream_type": str(stream_type).upper(),
                "playlist_file": discovered_file,
                "submitted": len(items),
                "newly_queued": inserted,
                "directive_id": dir_id,
            },
            indent=2,
        )

    # 15. minerva_arxiv_watch
    def minerva_arxiv_watch(
        self,
        relevance_track: Optional[str] = "minerva",
        refresh: bool = False,
        limit: int = 25,
    ) -> str:
        """List (and optionally refresh) arXiv papers relevant to MINERvA and exoplanet discovery."""
        refresh_result: Optional[Dict[str, Any]] = None
        with self._open_blackboard() as bb:
            if refresh:
                agent = LiteratureSynthesizerAgent(
                    bb,
                    publisher=self._build_publisher(auto_commit=False, auto_push=False),
                    config=self._build_agent_config(auto_publish=False),
                )
                refresh_result = agent.run_cycle()
            papers = bb.list_arxiv_papers(relevance_track=relevance_track, limit=limit)
        return strict_json_dumps(
            {
                "ok": True,
                "relevance_track": relevance_track or "all",
                "count": len(papers),
                "papers": papers,
                "refresh_result": refresh_result,
            },
            indent=2,
        )

    # 16. export_swarm_digest
    def export_swarm_digest(
        self,
        executive_summary: str = "",
        commit_and_push: bool = False,
    ) -> str:
        """Export combined swarm digest (strict JSON + Markdown + standalone HTML) locally & to repo."""
        with self._open_blackboard() as bb:
            snap = bb.snapshot(recent_limit=25)
        pub = self._build_publisher(auto_commit=commit_and_push, auto_push=commit_and_push)
        try:
            res = pub.publish_digest(
                snap,
                executive_summary=executive_summary,
                commit_and_push=commit_and_push,
            )
            return strict_json_dumps({"ok": True, "published": res.to_dict()}, indent=2)
        except Exception as exc:  # noqa: BLE001
            return strict_json_dumps({"ok": False, "error": str(exc)}, indent=2)

    # 17. acdso_fusion_status
    def acdso_fusion_status(self, tier: str = "fast_gpu") -> str:
        """Probe live Ollama & optional self-hosted open-weight models, free RAM/VRAM, and diverse fusion panel."""
        engine = self._build_fusion_engine()
        status = engine.get_status(tier=tier)
        return strict_json_dumps({"ok": True, **status}, indent=2)

    # 18. fusion_next_scientific_questions
    def fusion_next_scientific_questions(
        self,
        domain: str = "both",
        tier: str = "fast_gpu",
        auto_post_directives: bool = False,
    ) -> str:
        """Propose prioritized next scientific questions via 3-stage local multi-model fusion."""
        engine = self._build_fusion_engine()
        with self._open_blackboard() as bb:
            snap = bb.snapshot(recent_limit=15)
            papers = bb.list_arxiv_papers(limit=10)
            fusion_res = engine.propose_next_scientific_questions(
                snap,
                papers,
                domain=domain,
                tier=tier,
            )
            bb.set_kv("latest_fusion_strategy", fusion_res)
            posted: List[Dict[str, Any]] = []
            if auto_post_directives:
                allowed_targets = {
                    "astro_hunter",
                    "astro_vetter",
                    "minerva_harvester",
                    "minerva_physicist",
                    "literature_synthesizer",
                    "swarm_sentinel",
                }
                raw_qs = fusion_res.get("result", {}).get("questions", [])
                if isinstance(raw_qs, list):
                    for q in raw_qs[:5]:
                        if not isinstance(q, dict):
                            continue
                        rec = q.get("recommended_directive")
                        if not isinstance(rec, dict):
                            continue
                        target = str(rec.get("target_agent") or "").strip().lower()
                        dname = str(rec.get("directive") or "").strip().lower()
                        if (
                            target not in allowed_targets
                            or not dname
                            or dname in FORBIDDEN_AUTONOMOUS_DIRECTIVES
                            or "unblind" in dname
                            or "bypass" in dname
                        ):
                            continue
                        payload = dict(rec.get("payload") or {}) if isinstance(rec.get("payload"), dict) else {}
                        payload["source"] = "mcp_fusion_next_scientific_questions"
                        dir_id = bb.enqueue_directive(target, dname, payload)
                        posted.append({"directive_id": dir_id, "target_agent": target, "directive": dname})
        return strict_json_dumps(
            {"ok": True, "posted_directives": posted, **fusion_res},
            indent=2,
        )

    # 19. fusion_read_papers_and_emails
    def fusion_read_papers_and_emails(
        self,
        content: str = "",
        file_paths: str = "",
        context_goal: str = "",
        tier: str = "fast_gpu",
    ) -> str:
        """Analyze papers and collaborator emails/notes via local multi-model LLM fusion."""
        inputs: List[Union[str, Path]] = []
        missing_files: List[str] = []
        if content.strip():
            inputs.append(content)
        if file_paths.strip():
            for raw_tok in file_paths.replace("\r", "\n").splitlines():
                for tok in raw_tok.split(","):
                    cleaned = tok.strip()
                    if not cleaned:
                        continue
                    p = Path(cleaned)
                    if not p.is_file():
                        missing_files.append(str(p))
                    inputs.append(p)
        if not inputs:
            return strict_json_dumps(
                {"ok": False, "error": "Provide non-empty content or file_paths."},
                indent=2,
            )
        if missing_files and len(missing_files) == len(inputs):
            return strict_json_dumps(
                {
                    "ok": False,
                    "error": f"Requested file(s) not found: {', '.join(missing_files)}",
                    "missing_files": missing_files,
                },
                indent=2,
            )
        engine = self._build_fusion_engine()
        fusion_res = engine.analyze_papers_and_emails(
            inputs,
            context_goal=context_goal,
            tier=tier,
        )
        return strict_json_dumps({"ok": True, **fusion_res}, indent=2)

    # 20. fusion_diagnose_detector_quirk
    def fusion_diagnose_detector_quirk(
        self,
        anomaly_summary: str,
        diagnostics_json: str = "{}",
        domain: str = "minerva",
        tier: str = "fast_gpu",
    ) -> str:
        """Diagnose an unexpected detector or data-quality quirk (never overrides Gates 0-2 or blinding)."""
        if not anomaly_summary.strip():
            return strict_json_dumps({"ok": False, "error": "anomaly_summary must be non-empty."}, indent=2)
        try:
            diag_parsed = json.loads(diagnostics_json) if diagnostics_json.strip() else {}
            if not isinstance(diag_parsed, dict):
                return strict_json_dumps(
                    {"ok": False, "error": "diagnostics_json must decode to a JSON object."},
                    indent=2,
                )
        except json.JSONDecodeError as exc:
            return strict_json_dumps({"ok": False, "error": f"Invalid diagnostics_json: {exc}"}, indent=2)

        engine = self._build_fusion_engine()
        fusion_res = engine.diagnose_detector_quirk(
            anomaly_summary,
            diagnostics_json=diag_parsed,
            domain=domain,
            tier=tier,
        )
        with self._open_blackboard() as bb:
            prev_raw = bb.get_kv("latest_fusion_quirk_diagnoses", [])
            prev_list = list(prev_raw) if isinstance(prev_raw, list) else []
            bb.set_kv("latest_fusion_quirk_diagnoses", ([fusion_res] + prev_list)[:20])
        return strict_json_dumps({"ok": True, **fusion_res}, indent=2)

    # 21. fusion_generate_schema_adapter
    def fusion_generate_schema_adapter(
        self,
        schema_json: str,
        target_contract: str = "tabular",
        tier: str = "fast_gpu",
        verify_sandbox: bool = False,
        sample_rows_json: str = "[]",
        use_docker: bool = False,
    ) -> str:
        """Synthesize an AST-validated (& optionally sandbox-verified) Python adapter for a new file schema."""
        try:
            schema_parsed = json.loads(schema_json) if schema_json.strip() else {}
            if not isinstance(schema_parsed, dict):
                return strict_json_dumps(
                    {"ok": False, "error": "schema_json must decode to a JSON object."},
                    indent=2,
                )
        except json.JSONDecodeError as exc:
            return strict_json_dumps({"ok": False, "error": f"Invalid schema_json: {exc}"}, indent=2)

        sample_rows: Optional[List[Dict[str, Any]]] = None
        if sample_rows_json.strip():
            try:
                parsed_rows = json.loads(sample_rows_json)
                if not isinstance(parsed_rows, list):
                    return strict_json_dumps(
                        {"ok": False, "error": "sample_rows_json must decode to a JSON array."},
                        indent=2,
                    )
                sample_rows = [dict(r) for r in parsed_rows if isinstance(r, dict)]
            except json.JSONDecodeError as exc:
                return strict_json_dumps({"ok": False, "error": f"Invalid sample_rows_json: {exc}"}, indent=2)

        engine = self._build_fusion_engine()
        fusion_res = engine.generate_schema_adapter(
            schema_parsed,
            target_contract=target_contract,
            tier=tier,
            verify_sandbox=verify_sandbox,
            sample_rows=sample_rows,
            use_docker=use_docker,
        )
        return strict_json_dumps({"ok": True, **fusion_res}, indent=2)

    # 22. fusion_draft_plain_language_slides
    def fusion_draft_plain_language_slides(
        self,
        results_path: str,
        n_slides: int = 12,
        audience: str = "experimental physicists",
        tier: str = "fast_gpu",
    ) -> str:
        """Draft a plain-language slide deck with critic-verified numeric grounding from results JSON."""
        raw_arg = str(results_path).strip()
        if not raw_arg:
            return strict_json_dumps({"ok": False, "error": "results_path must be non-empty."}, indent=2)

        results_obj: Optional[Dict[str, Any]] = None
        # Support either a JSON file path or an inline JSON object string
        if raw_arg.startswith("{"):
            try:
                parsed = json.loads(raw_arg)
                if isinstance(parsed, dict):
                    results_obj = parsed
            except json.JSONDecodeError as exc:
                return strict_json_dumps({"ok": False, "error": f"Invalid inline results JSON: {exc}"}, indent=2)
        else:
            p = Path(raw_arg)
            if not p.is_file():
                return strict_json_dumps({"ok": False, "error": f"Results JSON file not found: {p}"}, indent=2)
            try:
                parsed = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                if not isinstance(parsed, dict):
                    return strict_json_dumps(
                        {"ok": False, "error": "Results JSON file must contain a top-level JSON object."},
                        indent=2,
                    )
                results_obj = parsed
            except (OSError, json.JSONDecodeError) as exc:
                return strict_json_dumps({"ok": False, "error": f"Failed reading results JSON: {exc}"}, indent=2)

        if results_obj is None:
            return strict_json_dumps({"ok": False, "error": "Could not load results JSON object."}, indent=2)

        gh_base = build_github_urls(self.expected_remote_slug, self.publish_branch)
        github_report_url: Optional[str] = None
        if not raw_arg.startswith("{"):
            try:
                rel_p = Path(raw_arg).resolve().relative_to(self.repo_root.resolve())
                rel_parent = rel_p.parent.as_posix().strip(".")
                if rel_parent:
                    branch_for_path = (
                        self.publish_branch
                        if rel_parent.startswith(("reports/runs/autonomous_24x7", "docs/autonomous_discoveries"))
                        else "main"
                    )
                    github_report_url = f"{gh_base['repository']}/tree/{branch_for_path}/{rel_parent}"
                else:
                    github_report_url = f"{gh_base['repository']}/blob/main/{rel_p.as_posix()}"
            except ValueError:
                github_report_url = None

        engine = self._build_fusion_engine()
        fusion_res = engine.draft_plain_language_slides(
            results_obj,
            n_slides=n_slides,
            audience=audience,
            tier=tier,
            github_repo_url=gh_base["repository"],
            github_report_url=github_report_url,
            publish_branch=self.publish_branch,
        )
        return strict_json_dumps({"ok": True, **fusion_res}, indent=2)

    # ------------------------------------------------------------------
    # ACDSO Autoresearch Engine Tools (6 tools -> 28 total MCP tools)
    # ------------------------------------------------------------------

    def _build_autoresearch_engine(
        self,
        *,
        domain: str = "tabular",
        session_id: Optional[str] = None,
        time_budget_s: float = 30.0,
        max_trials: int = 3,
        ratchet_mode: str = "pareto_dominance",
        sandbox_backend: str = "auto",
        proposer_mode: str = "auto",
        tier: str = "fast_gpu",
        dataset_path: Optional[str] = None,
        target_col: Optional[str] = None,
        task: str = "auto",
        program_md_override: Optional[str] = None,
    ) -> Any:
        from acdso.autoresearch.engine import AutoresearchEngine
        from acdso.autoresearch.spec import AutoresearchConfig, BudgetLimits

        budget = BudgetLimits(
            time_budget_s=max(5.0, float(time_budget_s)),
            max_train_time_s=max(5.0, float(time_budget_s)),
        )
        cfg = AutoresearchConfig(
            domain=str(domain).strip().lower(),
            session_id=session_id,
            local_root=self.local_root,
            repo_root=self.repo_root,
            blackboard_path=self.blackboard_path,
            budget=budget,
            max_trials=max(1, int(max_trials)),
            ratchet_mode=str(ratchet_mode).strip().lower(),
            sandbox_backend=str(sandbox_backend).strip().lower(),
            proposer_mode=str(proposer_mode).strip().lower(),
            tier=str(tier).strip().lower(),
            ollama_base_url=self.ollama_base_url,
            openai_base_url=self.fusion_openai_base_url,
            expected_remote_slug=self.expected_remote_slug,
            publish_branch=self.publish_branch,
            auto_git_commit=self.auto_git_commit,
            auto_git_push=self.auto_git_push,
            dataset_path=Path(dataset_path) if dataset_path else None,
            target_col=target_col,
            task=task,
            program_md_override=program_md_override,
        )
        return AutoresearchEngine(cfg)

    def autoresearch_init_session(
        self,
        domain: str = "tabular",
        session_id: Optional[str] = None,
        time_budget_s: float = 30.0,
        ratchet_mode: str = "pareto_dominance",
        sandbox_backend: str = "auto",
        proposer_mode: str = "auto",
        dataset_path: Optional[str] = None,
        target_col: Optional[str] = None,
        task: str = "auto",
        run_baseline: bool = True,
    ) -> str:
        """Initialize a formally verified, OS-contained ACDSO Autoresearch session."""
        try:
            eng = self._build_autoresearch_engine(
                domain=domain,
                session_id=session_id,
                time_budget_s=time_budget_s,
                ratchet_mode=ratchet_mode,
                sandbox_backend=sandbox_backend,
                proposer_mode=proposer_mode,
                dataset_path=dataset_path,
                target_col=target_col,
                task=task,
            )
            res = eng.init_session(run_baseline=bool(run_baseline))
            return strict_json_dumps({"ok": True, **res}, indent=2)
        except Exception as exc:  # noqa: BLE001
            return strict_json_dumps({"ok": False, "error": str(exc)}, indent=2)

    def autoresearch_status(
        self,
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
        limit: int = 20,
    ) -> str:
        """Inspect status of one ACDSO Autoresearch session or list recent sessions."""
        with self._open_blackboard() as bb:
            if session_id:
                row = bb.get_autoresearch_session(session_id)
                trials = bb.list_autoresearch_trials(session_id, limit=200)
                if row is None and not trials:
                    return strict_json_dumps(
                        {"ok": False, "error": f"Autoresearch session {session_id!r} not found."},
                        indent=2,
                    )
                return strict_json_dumps(
                    {"ok": True, "session": row, "trials": trials, "trial_count": len(trials)},
                    indent=2,
                )
            sessions = bb.list_autoresearch_sessions(domain=domain, limit=limit)
            return strict_json_dumps(
                {"ok": True, "count": len(sessions), "sessions": sessions},
                indent=2,
            )

    def autoresearch_run_trial(
        self,
        session_id: str,
        candidate_code: str,
        description: str = "mcp manual trial",
    ) -> str:
        """Run one AST-validated, OS-sandboxed trial against an existing autoresearch session."""
        from acdso.autoresearch.engine import load_session_summary
        from acdso.autoresearch.spec import TrialMetrics, TrialRecord

        try:
            summary = load_session_summary(self.local_root, session_id)
            cfg_dict = summary.get("config") or {}
            bud_dict = cfg_dict.get("budget") or {}
            eng = self._build_autoresearch_engine(
                domain=str(summary["domain"]),
                session_id=session_id,
                time_budget_s=float(bud_dict.get("time_budget_s", 30.0)),
                ratchet_mode=str(summary.get("ratchet_mode", "pareto_dominance")),
                sandbox_backend=str(summary.get("sandbox_backend", "auto")),
                proposer_mode=str(cfg_dict.get("proposer_mode", "auto")),
                dataset_path=cfg_dict.get("dataset_path"),
                target_col=cfg_dict.get("target_col"),
                task=str(cfg_dict.get("task", "auto")),
            )
            eng.oracle_manifest = dict(summary.get("oracle_manifest") or {})
            eng.oracle_sha256 = str(summary.get("oracle_sha256") or "")
            if eng.oracle_state_path.is_file():
                eng.oracle_state = json.loads(eng.oracle_state_path.read_text(encoding="utf-8"))
            with self._open_blackboard() as bb:
                prior = bb.list_autoresearch_trials(session_id, limit=500)
            for row in prior:
                rec_prev = TrialRecord(
                    trial_id=int(row["trial_id"]),
                    session_id=session_id,
                    domain=str(row["domain"]),
                    commit_sha=str(row.get("commit_sha") or ""),
                    status=str(row.get("status") or "discard"),
                    metric=float(row["metric"]) if row.get("metric") is not None else None,
                    metric_name=str(row.get("metric_name") or eng.harness.metric_name),
                    train_time_s=float(row.get("train_time_s") or 0.0),
                    peak_mem_mb=float(row.get("peak_mem_mb") or 0.0),
                    latency_ms_per_row=float(row.get("latency_ms_per_row") or 0.0),
                    risk_penalty=float(row.get("risk_penalty") or 0.0),
                    robustness_drop=float(row.get("robustness_drop") or 0.0),
                    wall_time_s=float(row.get("wall_time_s") or 0.0),
                    description=str(row.get("description") or ""),
                    proposer_backend=str(row.get("proposer_backend") or ""),
                    sandbox_backend=str(row.get("sandbox_backend") or ""),
                    ast_sha256=str(row.get("ast_sha256") or ""),
                    oracle_sha256=str(row.get("oracle_sha256") or eng.oracle_sha256),
                )
                eng.records.append(rec_prev)
                if rec_prev.status in ("baseline", "keep") and rec_prev.metric is not None:
                    eng.best_trial_id = rec_prev.trial_id
                    eng.best_commit_sha = rec_prev.commit_sha
                    eng.ratchet.seed_incumbent(
                        f"trial_{rec_prev.trial_id}",
                        TrialMetrics(
                            metric=rec_prev.metric,
                            train_time_s=rec_prev.train_time_s,
                            peak_mem_mb=rec_prev.peak_mem_mb,
                            latency_ms_per_row=rec_prev.latency_ms_per_row,
                            risk_penalty=rec_prev.risk_penalty,
                            robustness_drop=rec_prev.robustness_drop,
                            metric_name=rec_prev.metric_name,
                            higher_is_better=eng.harness.higher_is_better,
                        ),
                    )
            rec = eng.run_single_trial(
                candidate_code=candidate_code,
                description=description,
                proposer_backend="mcp_client",
                is_baseline=False,
            )
            return strict_json_dumps({"ok": True, "trial": rec.to_dict()}, indent=2)
        except Exception as exc:  # noqa: BLE001
            return strict_json_dumps({"ok": False, "error": str(exc)}, indent=2)

    def autoresearch_step_autonomous(
        self,
        domain: str = "tabular",
        n_trials: int = 2,
        time_budget_s: float = 30.0,
        ratchet_mode: str = "pareto_dominance",
        sandbox_backend: str = "auto",
        proposer_mode: str = "auto",
        tier: str = "fast_gpu",
        session_id: Optional[str] = None,
    ) -> str:
        """Run ``n_trials`` autonomous propose -> AST -> OS sandbox -> Lean ratchet iterations."""
        try:
            eng = self._build_autoresearch_engine(
                domain=domain,
                session_id=session_id,
                time_budget_s=time_budget_s,
                max_trials=n_trials,
                ratchet_mode=ratchet_mode,
                sandbox_backend=sandbox_backend,
                proposer_mode=proposer_mode,
                tier=tier,
            )
            eng.init_session(run_baseline=True)
            out = eng.run_loop(n_trials=max(1, min(20, int(n_trials))))
            return strict_json_dumps({"ok": True, **out}, indent=2)
        except Exception as exc:  # noqa: BLE001
            return strict_json_dumps({"ok": False, "error": str(exc)}, indent=2)

    def autoresearch_leaderboard(
        self,
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
        limit: int = 25,
    ) -> str:
        """Return ranked autoresearch sessions or kept trials from WAL SQLite + results.tsv."""
        with self._open_blackboard() as bb:
            if session_id:
                trials = bb.list_autoresearch_trials(session_id, limit=limit)
                kept = [t for t in trials if t.get("status") in ("baseline", "keep")]
                return strict_json_dumps(
                    {
                        "ok": True,
                        "session_id": session_id,
                        "total_trials": len(trials),
                        "kept_trials": kept,
                        "all_trials": trials,
                    },
                    indent=2,
                )
            sessions = bb.list_autoresearch_sessions(domain=domain, limit=limit)
            return strict_json_dumps(
                {"ok": True, "count": len(sessions), "leaderboard": sessions},
                indent=2,
            )

    def autoresearch_export_champion(
        self,
        session_id: str,
        publish_to_repo: bool = False,
        commit_and_push: bool = False,
    ) -> str:
        """Evaluate the sealed holdout split, validate Pandera ledger, and export champion."""
        from acdso.autoresearch.engine import load_session_summary
        from acdso.autoresearch.spec import TrialMetrics, TrialRecord

        try:
            summary = load_session_summary(self.local_root, session_id)
            cfg_dict = summary.get("config") or {}
            bud_dict = cfg_dict.get("budget") or {}
            eng = self._build_autoresearch_engine(
                domain=str(summary["domain"]),
                session_id=session_id,
                time_budget_s=float(bud_dict.get("time_budget_s", 30.0)),
                ratchet_mode=str(summary.get("ratchet_mode", "pareto_dominance")),
                sandbox_backend=str(summary.get("sandbox_backend", "auto")),
                proposer_mode=str(cfg_dict.get("proposer_mode", "auto")),
                dataset_path=cfg_dict.get("dataset_path"),
                target_col=cfg_dict.get("target_col"),
                task=str(cfg_dict.get("task", "auto")),
            )
            eng.oracle_manifest = dict(summary.get("oracle_manifest") or {})
            eng.oracle_sha256 = str(summary.get("oracle_sha256") or "")
            if eng.oracle_state_path.is_file():
                eng.oracle_state = json.loads(eng.oracle_state_path.read_text(encoding="utf-8"))
            with self._open_blackboard() as bb:
                prior = bb.list_autoresearch_trials(session_id, limit=500)
            for row in prior:
                rec = TrialRecord(
                    trial_id=int(row["trial_id"]),
                    session_id=session_id,
                    domain=str(row["domain"]),
                    commit_sha=str(row.get("commit_sha") or ""),
                    status=str(row.get("status") or "discard"),
                    metric=float(row["metric"]) if row.get("metric") is not None else None,
                    metric_name=str(row.get("metric_name") or eng.harness.metric_name),
                    train_time_s=float(row.get("train_time_s") or 0.0),
                    peak_mem_mb=float(row.get("peak_mem_mb") or 0.0),
                    latency_ms_per_row=float(row.get("latency_ms_per_row") or 0.0),
                    risk_penalty=float(row.get("risk_penalty") or 0.0),
                    robustness_drop=float(row.get("robustness_drop") or 0.0),
                    wall_time_s=float(row.get("wall_time_s") or 0.0),
                    description=str(row.get("description") or ""),
                    proposer_backend=str(row.get("proposer_backend") or ""),
                    sandbox_backend=str(row.get("sandbox_backend") or ""),
                    ast_sha256=str(row.get("ast_sha256") or ""),
                    oracle_sha256=str(row.get("oracle_sha256") or eng.oracle_sha256),
                )
                eng.records.append(rec)
                if rec.status in ("baseline", "keep") and rec.metric is not None:
                    eng.best_trial_id = rec.trial_id
                    eng.best_commit_sha = rec.commit_sha
                    eng.ratchet.seed_incumbent(
                        f"trial_{rec.trial_id}",
                        TrialMetrics(
                            metric=rec.metric,
                            train_time_s=rec.train_time_s,
                            peak_mem_mb=rec.peak_mem_mb,
                            latency_ms_per_row=rec.latency_ms_per_row,
                            risk_penalty=rec.risk_penalty,
                            robustness_drop=rec.robustness_drop,
                            metric_name=rec.metric_name,
                            higher_is_better=eng.harness.higher_is_better,
                        ),
                    )
            exported = eng.export_champion(
                publish_to_repo=bool(publish_to_repo),
                auto_git_commit=bool(commit_and_push),
                auto_git_push=bool(commit_and_push),
            )
            return strict_json_dumps({"ok": True, **exported}, indent=2)
        except Exception as exc:  # noqa: BLE001
            return strict_json_dumps({"ok": False, "error": str(exc)}, indent=2)


def create_mcp_server(
    *,
    local_root: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    tools: Optional[AcdsoDiscoveryTools] = None,
) -> Any:
    """Create and configure the ``acdso-discovery`` MCP server with all 22 tools registered."""
    backend = detect_mcp_backend()
    if not backend["available"]:
        raise ImportError(
            "The optional 'mcp' package is not installed. Install with: pip install 'acdso[mcp]' or pip install 'mcp>=1.2.0'."
        )
    mod = importlib.import_module(str(backend["module"]))
    server_cls = getattr(mod, str(backend["class_name"]))
    server: Any = server_cls(MCP_SERVER_NAME)

    t = tools if tools is not None else AcdsoDiscoveryTools(local_root=local_root, repo_root=repo_root)

    def _register(fn: Callable[..., str], name: str) -> None:
        tool_dec = server.tool(name=name)
        tool_dec(fn)

    def acdso_swarm_status(recent_limit: int = 10) -> str:
        """Return daemon health, heartbeats, queue counts, circuit breakers, and discovery counters."""
        return t.acdso_swarm_status(recent_limit=recent_limit)

    def start_acdso_swarm(tracks: str = "both", keep_awake: bool = True, git_push: bool = True) -> str:
        """Spawn the detached non-sleeping 24/7 ACDSO discovery swarm daemon."""
        return t.start_acdso_swarm(tracks=tracks, keep_awake=keep_awake, git_push=git_push)

    def stop_acdso_swarm(timeout_sec: float = 15.0) -> str:
        """Gracefully stop the running 24/7 swarm daemon via stop.flag."""
        return t.stop_acdso_swarm(timeout_sec=timeout_sec)

    def install_swarm_autostart(
        task_name: str = DEFAULT_AUTOSTART_TASK_NAME,
        tracks: str = "both",
        keep_awake: bool = True,
        git_push: bool = True,
        dry_run: bool = False,
    ) -> str:
        """Register the Windows AtLogOn Scheduled Task (ACDSO-24x7-Discovery-Swarm)."""
        return t.install_swarm_autostart(
            task_name=task_name,
            tracks=tracks,
            keep_awake=keep_awake,
            git_push=git_push,
            dry_run=dry_run,
        )

    def remove_swarm_autostart(
        task_name: str = DEFAULT_AUTOSTART_TASK_NAME,
        dry_run: bool = False,
    ) -> str:
        """Remove the Windows AtLogOn Scheduled Task for the ACDSO discovery swarm."""
        return t.remove_swarm_autostart(task_name=task_name, dry_run=dry_run)

    def run_acdso_swarm_cycle(tracks: str = "both", commit_and_push: bool = False) -> str:
        """Execute one bounded concurrent multi-agent discovery cycle immediately."""
        return t.run_acdso_swarm_cycle(tracks=tracks, commit_and_push=commit_and_push)

    def reset_acdso_swarm_breaker(track: Optional[str] = None) -> str:
        """Reset circuit breaker state for one track (or all tracks)."""
        return t.reset_acdso_swarm_breaker(track=track)

    def read_swarm_blackboard(recent_limit: int = 20) -> str:
        """Read a complete strict-JSON snapshot of the WAL SQLite swarm blackboard."""
        return t.read_swarm_blackboard(recent_limit=recent_limit)

    def post_swarm_directive(target_agent: str, directive: str, payload_json: str = "{}") -> str:
        """Enqueue a structured directive for a specialist agent (or all)."""
        return t.post_swarm_directive(
            target_agent=target_agent,
            directive=directive,
            payload_json=payload_json,
        )

    def list_planet_candidates(
        promoted_only: bool = False,
        novelty_status: Optional[str] = None,
        limit: int = 50,
    ) -> str:
        """List audited exoplanet candidates recorded in planet_candidates."""
        return t.list_planet_candidates(
            promoted_only=promoted_only,
            novelty_status=novelty_status,
            limit=limit,
        )

    def inspect_planet_candidate(
        candidate_id: Optional[int] = None,
        tic_id: Optional[int] = None,
    ) -> str:
        """Inspect full audit JSON, vetting metrics, and report paths for one planet candidate."""
        return t.inspect_planet_candidate(candidate_id=candidate_id, tic_id=tic_id)

    def vet_specific_star(
        tic_id: int,
        target_name: str = "",
        sector: int = 0,
        raw_fits_path: Optional[str] = None,
        run_now: bool = False,
    ) -> str:
        """Prioritize a specific TIC star for immediate transit search & adversarial vetting."""
        return t.vet_specific_star(
            tic_id=tic_id,
            target_name=target_name,
            sector=sector,
            raw_fits_path=raw_fits_path,
            run_now=run_now,
        )

    def minerva_research_status(playlist: Optional[str] = None, limit: int = 20) -> str:
        """Summarize MINERvA ME nu-mode progress, POT, Gate 0-2 blinding state, and milestones."""
        return t.minerva_research_status(playlist=playlist, limit=limit)

    def queue_minerva_playlist(
        playlist: str = "minervame1A",
        stream_type: str = "MC",
        urls: Optional[List[str]] = None,
        playlist_file: Optional[str] = None,
        max_subruns: int = 20,
        priority: int = 600,
    ) -> str:
        """Queue MINERvA ME playlist subruns for harvesting."""
        return t.queue_minerva_playlist(
            playlist=playlist,
            stream_type=stream_type,
            urls=urls,
            playlist_file=playlist_file,
            max_subruns=max_subruns,
            priority=priority,
        )

    def minerva_arxiv_watch(
        relevance_track: Optional[str] = "minerva",
        refresh: bool = False,
        limit: int = 25,
    ) -> str:
        """List (and optionally refresh) arXiv papers relevant to MINERvA and exoplanet discovery."""
        return t.minerva_arxiv_watch(relevance_track=relevance_track, refresh=refresh, limit=limit)

    def export_swarm_digest(executive_summary: str = "", commit_and_push: bool = False) -> str:
        """Export combined swarm digest locally and to the repository."""
        return t.export_swarm_digest(executive_summary=executive_summary, commit_and_push=commit_and_push)

    def acdso_fusion_status(tier: str = "fast_gpu") -> str:
        """Probe live Ollama models, optional self-hosted open-weight models, free RAM/VRAM, and fusion panel."""
        return t.acdso_fusion_status(tier=tier)

    def fusion_next_scientific_questions(
        domain: str = "both",
        tier: str = "fast_gpu",
        auto_post_directives: bool = False,
    ) -> str:
        """Propose prioritized next scientific questions via 3-stage local multi-model fusion."""
        return t.fusion_next_scientific_questions(
            domain=domain,
            tier=tier,
            auto_post_directives=auto_post_directives,
        )

    def fusion_read_papers_and_emails(
        content: str = "",
        file_paths: str = "",
        context_goal: str = "",
        tier: str = "fast_gpu",
    ) -> str:
        """Read papers & collaborator emails/notes and extract physics requirements & action checklists."""
        return t.fusion_read_papers_and_emails(
            content=content,
            file_paths=file_paths,
            context_goal=context_goal,
            tier=tier,
        )

    def fusion_diagnose_detector_quirk(
        anomaly_summary: str,
        diagnostics_json: str = "{}",
        domain: str = "minerva",
        tier: str = "fast_gpu",
    ) -> str:
        """Diagnose unexpected detector or data-quality quirks without ever overriding Gates 0-2 or blinding."""
        return t.fusion_diagnose_detector_quirk(
            anomaly_summary=anomaly_summary,
            diagnostics_json=diagnostics_json,
            domain=domain,
            tier=tier,
        )

    def fusion_generate_schema_adapter(
        schema_json: str,
        target_contract: str = "tabular",
        tier: str = "fast_gpu",
        verify_sandbox: bool = False,
        sample_rows_json: str = "[]",
        use_docker: bool = False,
    ) -> str:
        """Synthesize an AST-validated (& optionally sandbox-verified) Python adapter for a new file schema."""
        return t.fusion_generate_schema_adapter(
            schema_json=schema_json,
            target_contract=target_contract,
            tier=tier,
            verify_sandbox=verify_sandbox,
            sample_rows_json=sample_rows_json,
            use_docker=use_docker,
        )

    def fusion_draft_plain_language_slides(
        results_path: str,
        n_slides: int = 12,
        audience: str = "experimental physicists",
        tier: str = "fast_gpu",
    ) -> str:
        """Draft a plain-language slide deck with critic-verified numeric grounding from results JSON."""
        return t.fusion_draft_plain_language_slides(
            results_path=results_path,
            n_slides=n_slides,
            audience=audience,
            tier=tier,
        )

    def autoresearch_init_session(
        domain: str = "tabular",
        session_id: Optional[str] = None,
        time_budget_s: float = 30.0,
        ratchet_mode: str = "pareto_dominance",
        sandbox_backend: str = "auto",
        proposer_mode: str = "auto",
        dataset_path: Optional[str] = None,
        target_col: Optional[str] = None,
        task: str = "auto",
        run_baseline: bool = True,
    ) -> str:
        """Initialize an immutable-oracle, OS-contained ACDSO Autoresearch session."""
        return t.autoresearch_init_session(
            domain=domain,
            session_id=session_id,
            time_budget_s=time_budget_s,
            ratchet_mode=ratchet_mode,
            sandbox_backend=sandbox_backend,
            proposer_mode=proposer_mode,
            dataset_path=dataset_path,
            target_col=target_col,
            task=task,
            run_baseline=run_baseline,
        )

    def autoresearch_status(
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
        limit: int = 20,
    ) -> str:
        """Inspect status of one ACDSO Autoresearch session or list recent sessions."""
        return t.autoresearch_status(session_id=session_id, domain=domain, limit=limit)

    def autoresearch_run_trial(
        session_id: str,
        candidate_code: str,
        description: str = "mcp manual trial",
    ) -> str:
        """Run one AST-validated, OS-sandboxed trial against an existing autoresearch session."""
        return t.autoresearch_run_trial(
            session_id=session_id,
            candidate_code=candidate_code,
            description=description,
        )

    def autoresearch_step_autonomous(
        domain: str = "tabular",
        n_trials: int = 2,
        time_budget_s: float = 30.0,
        ratchet_mode: str = "pareto_dominance",
        sandbox_backend: str = "auto",
        proposer_mode: str = "auto",
        tier: str = "fast_gpu",
        session_id: Optional[str] = None,
    ) -> str:
        """Run N autonomous propose -> AST -> OS sandbox -> Lean ratchet iterations."""
        return t.autoresearch_step_autonomous(
            domain=domain,
            n_trials=n_trials,
            time_budget_s=time_budget_s,
            ratchet_mode=ratchet_mode,
            sandbox_backend=sandbox_backend,
            proposer_mode=proposer_mode,
            tier=tier,
            session_id=session_id,
        )

    def autoresearch_leaderboard(
        session_id: Optional[str] = None,
        domain: Optional[str] = None,
        limit: int = 25,
    ) -> str:
        """Return ranked autoresearch sessions or kept trials from WAL SQLite + results.tsv."""
        return t.autoresearch_leaderboard(session_id=session_id, domain=domain, limit=limit)

    def autoresearch_export_champion(
        session_id: str,
        publish_to_repo: bool = False,
        commit_and_push: bool = False,
    ) -> str:
        """Evaluate sealed holdout, validate Pandera ledger, and export the autoresearch champion."""
        return t.autoresearch_export_champion(
            session_id=session_id,
            publish_to_repo=publish_to_repo,
            commit_and_push=commit_and_push,
        )

    registered_handlers: Tuple[Tuple[str, Callable[..., str]], ...] = (
        ("acdso_swarm_status", acdso_swarm_status),
        ("start_acdso_swarm", start_acdso_swarm),
        ("stop_acdso_swarm", stop_acdso_swarm),
        ("install_swarm_autostart", install_swarm_autostart),
        ("remove_swarm_autostart", remove_swarm_autostart),
        ("run_acdso_swarm_cycle", run_acdso_swarm_cycle),
        ("reset_acdso_swarm_breaker", reset_acdso_swarm_breaker),
        ("read_swarm_blackboard", read_swarm_blackboard),
        ("post_swarm_directive", post_swarm_directive),
        ("list_planet_candidates", list_planet_candidates),
        ("inspect_planet_candidate", inspect_planet_candidate),
        ("vet_specific_star", vet_specific_star),
        ("minerva_research_status", minerva_research_status),
        ("queue_minerva_playlist", queue_minerva_playlist),
        ("minerva_arxiv_watch", minerva_arxiv_watch),
        ("export_swarm_digest", export_swarm_digest),
        ("acdso_fusion_status", acdso_fusion_status),
        ("fusion_next_scientific_questions", fusion_next_scientific_questions),
        ("fusion_read_papers_and_emails", fusion_read_papers_and_emails),
        ("fusion_diagnose_detector_quirk", fusion_diagnose_detector_quirk),
        ("fusion_generate_schema_adapter", fusion_generate_schema_adapter),
        ("fusion_draft_plain_language_slides", fusion_draft_plain_language_slides),
        ("autoresearch_init_session", autoresearch_init_session),
        ("autoresearch_status", autoresearch_status),
        ("autoresearch_run_trial", autoresearch_run_trial),
        ("autoresearch_step_autonomous", autoresearch_step_autonomous),
        ("autoresearch_leaderboard", autoresearch_leaderboard),
        ("autoresearch_export_champion", autoresearch_export_champion),
    )
    for name, fn in registered_handlers:
        _register(fn, name)

    return server


def run_stdio_server(
    *,
    local_root: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> None:
    """Launch the ``acdso-discovery`` MCP server over stdio transport."""
    server = create_mcp_server(local_root=local_root, repo_root=repo_root)
    run_fn = server.run
    try:
        sig = inspect.signature(run_fn)
        if "transport" in sig.parameters:
            run_fn(transport="stdio")
            return
    except (TypeError, ValueError):
        pass
    run_fn()
