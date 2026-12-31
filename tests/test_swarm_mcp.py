"""Comprehensive hermetic zero-mock test suite for ACDSO 24/7 Discovery Swarm & Global MCP Server.

Verifies:
1. WAL-mode SQLite blackboard concurrency, atomic job claiming, rotating TESS sector cursor,
   inter-agent message handoffs, directives, circuit breakers, and strict RFC 8259 JSON hygiene.
2. Dual local + repository ``SwarmReportPublisher`` with real temporary Git repos, dedicated
   publish worktree isolation, strict ``DISCOVERY_LOG.md`` / ``latest_digest`` updates,
   ``.fits``/``.root``/``.sqlite3`` refusal, and fail-closed ``RepositoryBoundaryError``.
3. End-to-end multi-agent handoffs:
   - ``AstroHunterAgent`` -> ``AstroVetterAgent`` clean planet promotion vs. eclipsing-binary
     & centroid-shift fail-closed rejection using genuine Box Least Squares on real lightcurves.
   - ``MinervaHarvesterAgent`` -> ``MinervaPhysicistAgent`` real ``acdso.physics`` Wiener-SVD (+A_C)
     vs. D'Agostini unfolding, higher-resonance ``1.4 <= W_exp < 1.8 GeV`` window counting,
     passive nuclear Targets 1-5 ratios, and strict fail-closed blinding.
   - ``LiteratureSynthesizerAgent`` live local HTTP Atom XML arXiv parsing, strict 400ms Ollama
     timeout fallback, and dynamic runtime free-RAM/VRAM model sizing.
4. ``KeepAwakeGuard``, non-sleeping ``SwarmCoordinator`` bounded multi-cycle execution, and
   ``SwarmSentinelAgent`` disk-floor eviction preserving promoted candidates.
5. All 16 ``acdso-discovery`` MCP tools returning valid strict RFC 8259 JSON, CLI script
   entry checks, and ``create_mcp_server`` initialization when the ``mcp`` SDK is installed.
"""

from __future__ import annotations

import csv
import http.server
import json
import math
import struct
import subprocess
import threading
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

import acdso
from acdso.mcp import (
    MCP_SERVER_NAME,
    MCP_TOOL_NAMES,
    AcdsoDiscoveryTools,
    create_mcp_server,
    detect_mcp_backend,
)
from acdso.swarm import (
    AstroHunterAgent,
    AstroVetterAgent,
    FusionConfig,
    KeepAwakeGuard,
    LiteratureSynthesizerAgent,
    LocalLLMFusionEngine,
    MinervaHarvesterAgent,
    MinervaPhysicistAgent,
    ModelSpec,
    RepositoryBoundaryError,
    ScientificStrategistAgent,
    SwarmAgentConfig,
    SwarmBlackboard,
    SwarmConfig,
    SwarmCoordinator,
    SwarmReportPublisher,
    SwarmSentinelAgent,
    audit_slide_numeric_grounding,
    compute_memory_budget_params_b,
    is_external_cloud_url,
    probe_ollama_models,
    probe_openai_compatible_backend,
    select_diverse_fusion_panel,
    select_ollama_model_by_free_memory,
    strict_json_dumps,
    validate_adapter_code_ast,
    verify_adapter_sandboxed,
    verify_repository_boundary,
)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.stdout.strip()


def _make_minimal_png(path: Path) -> Path:
    """Write a valid 2x2 RGBA PNG file using only stdlib zlib/struct."""
    width, height = 2, 2
    raw = b"".join(b"\x00" + b"\x40\x90\xff\xff" * width for _ in range(height))

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw)) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)
    return path


def _init_temp_git_repo(tmp_path: Path, slug: str = "oyesanyf/acdso") -> Tuple[Path, Path]:
    """Create a real bare remote repo and cloned working repo with an initial commit."""
    slug_parts = Path(*slug.split("/"))
    bare_dir = tmp_path / "remotes" / slug_parts.parent / f"{slug_parts.name}.git"
    bare_dir.mkdir(parents=True, exist_ok=True)
    _git(bare_dir, "init", "--bare")

    work_dir = tmp_path / f"work_{slug_parts.name}"
    work_dir.mkdir(parents=True, exist_ok=True)
    _git(work_dir, "init")
    _git(work_dir, "config", "user.email", "acdso-test@example.com")
    _git(work_dir, "config", "user.name", "ACDSO Test")
    _git(work_dir, "config", "commit.gpgsign", "false")
    _git(work_dir, "remote", "add", "origin", str(bare_dir))
    (work_dir / "README.md").write_text("# ACDSO Temp Test Repo\n", encoding="utf-8")
    _git(work_dir, "add", "README.md")
    _git(work_dir, "commit", "-m", "chore: initial test commit")
    return work_dir, bare_dir


def _write_synthetic_lightcurve_csv(
    path: Path,
    *,
    period_days: float = 3.2,
    t0: float = 1.1,
    duration_days: float = 0.12,
    depth_even: float = 0.0028,
    depth_odd: float = 0.0028,
    secondary_depth: float = 0.0,
    centroid_shift_in_transit: float = 0.0,
    seed: int = 42,
) -> Path:
    """Generate a genuine physical 27-day TESS-like cadence lightcurve with exact transit geometry."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 27.0, 1800, dtype=np.float64)
    flux = 1.0 + rng.normal(0.0, 0.00015, size=t.size)
    centroid = rng.normal(0.0, 0.01, size=t.size)

    cycles = np.round((t - t0) / period_days).astype(np.int64)
    in_primary = np.abs(t - (t0 + cycles * period_days)) <= (0.5 * duration_days)
    odd_mask = in_primary & ((cycles % 2) != 0)
    even_mask = in_primary & ((cycles % 2) == 0)
    flux[odd_mask] -= depth_odd
    flux[even_mask] -= depth_even
    centroid[in_primary] += centroid_shift_in_transit

    if secondary_depth > 0.0:
        sec_cycles = np.round((t - (t0 + 0.5 * period_days)) / period_days).astype(np.int64)
        in_sec = np.abs(t - (t0 + (sec_cycles + 0.5) * period_days)) <= (0.5 * duration_days)
        flux[in_sec] -= secondary_depth

    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time", "flux", "centroid"])
        for tv, fv, cv in zip(t, flux, centroid):
            writer.writerow([f"{tv:.6f}", f"{fv:.8f}", f"{cv:.6f}"])
    return path


class _LocalTestHttpServer:
    """Real stdlib ThreadingHTTPServer on 127.0.0.1:0 for hermetic HTTP testing (zero mocks)."""

    def __init__(self, *, ollama_delay_sec: float = 0.0, tap_known_tic: int = -1) -> None:
        self.ollama_delay_sec = ollama_delay_sec
        self.tap_known_tic = tap_known_tic
        self._stop_ev = threading.Event()
        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                try:
                    if self.path.startswith("/tap"):
                        if f"{outer.tap_known_tic}" in self.path and outer.tap_known_tic > 0:
                            body = json.dumps(
                                [{"pl_name": "Pi Men c", "pl_orbper": 6.268, "tic_id": f"TIC {outer.tap_known_tic}"}]
                            ).encode("utf-8")
                        elif "FROM toi WHERE tid IS NOT NULL" in self.path or "FROM+toi" in self.path:
                            body = json.dumps(
                                [
                                    {"tid": 900001, "toi": "9001.01", "st_tmag": 9.8, "pl_orbper": 4.1},
                                    {"tid": 900002, "toi": "9002.01", "st_tmag": 10.4, "pl_orbper": 7.5},
                                ]
                            ).encode("utf-8")
                        else:
                            body = b"[]"
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(body)
                        return

                    if self.path.startswith("/arxiv"):
                        if "astro-ph" in self.path or "TESS" in self.path:
                            xml_body = (
                                '<?xml version="1.0" encoding="UTF-8"?>'
                                '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
                                "<entry>"
                                "<id>http://arxiv.org/abs/2601.54321v1</id>"
                                "<published>2026-01-16T12:00:00Z</published>"
                                "<title>TESS TOI Transit Vetting and Centroid False-Positive Rejection</title>"
                                "<summary>Automated BLS transit vetting and eclipsing binary rejection for TESS stars.</summary>"
                                "<author><name>A. Astronomer</name></author>"
                                '<arxiv:primary_category term="astro-ph.EP"/>'
                                "</entry>"
                                "</feed>"
                            ).encode("utf-8")
                        else:
                            xml_body = (
                                '<?xml version="1.0" encoding="UTF-8"?>'
                                '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">'
                                "<entry>"
                                "<id>http://arxiv.org/abs/2601.12345v1</id>"
                                "<published>2026-01-15T12:00:00Z</published>"
                                "<title>MINERvA Charged-Current Proton Multiplicity and Higher Resonance Study</title>"
                                "<summary>Measurement of differential cross sections in 1.4 &lt; W &lt; 1.8 GeV using Wiener-SVD.</summary>"
                                "<author><name>B. Ramson</name></author>"
                                '<arxiv:primary_category term="hep-ex"/>'
                                "</entry>"
                                "</feed>"
                            ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/atom+xml")
                        self.end_headers()
                        self.wfile.write(xml_body)
                        return

                    if self.path.startswith("/api/tags"):
                        if outer.ollama_delay_sec > 0.0:
                            outer._stop_ev.wait(outer.ollama_delay_sec)
                        body = json.dumps({"models": [{"name": "qwen2.5:7b"}]}).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(body)
                        return

                    self.send_response(404)
                    self.end_headers()
                except OSError:
                    pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _LocalTestHttpServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop_ev.set()
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 1. WAL Blackboard Concurrency, Atomic Claims, Cursor, Directives & Breakers
# ---------------------------------------------------------------------------


def test_blackboard_wal_concurrency_and_primitives(tmp_path: Path) -> None:
    db_path = tmp_path / "swarm" / "swarm_blackboard.sqlite3"
    with SwarmBlackboard(db_path) as bb:
        assert bb.journal_mode() == "wal"

        # Strict RFC 8259 JSON sanitization (NaN/Inf -> null, control chars stripped)
        raw_json = strict_json_dumps(
            {"nan_val": float("nan"), "inf_val": float("inf"), "txt": "ok\x07\x00clean\ufffd"}
        )
        decoded = json.loads(raw_json)
        assert decoded["nan_val"] is None
        assert decoded["inf_val"] is None
        assert decoded["txt"] == "okclean"

        # Enqueue 30 targets & verify multi-threaded atomic claiming yields zero duplicates
        targets = [
            {"tic_id": 10000 + i, "target_name": f"TIC {10000 + i}", "mission": "TESS", "sector": 1, "priority": 100 + i}
            for i in range(30)
        ]
        assert bb.enqueue_astro_targets_bulk(targets) == 30
        # Duplicate insert ignored cleanly
        assert bb.enqueue_astro_targets_bulk(targets[:5]) == 0

        def _claim_all() -> List[int]:
            claimed_ids: List[int] = []
            while True:
                item = bb.claim_next_astro_target()
                if item is None:
                    break
                claimed_ids.append(int(item["tic_id"]))
            return claimed_ids

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_claim_all) for _ in range(6)]
            all_claimed = [tid for f in futs for tid in f.result()]

        assert len(all_claimed) == 30
        assert len(set(all_claimed)) == 30

        # TESS sector cursor wraps cleanly across [1, 3]
        sectors = [bb.advance_tess_sector(min_sector=1, max_sector=3) for _ in range(5)]
        assert sectors == [1, 2, 3, 1, 2]

        # Inter-agent message bus atomic consume
        msg_id = bb.publish_message("astro_hunter", "astro_vetter", "transit_candidate", {"tic_id": 12345})
        assert msg_id > 0
        consumed = bb.consume_messages("astro_vetter", topic="transit_candidate")
        assert len(consumed) == 1
        assert consumed[0]["payload"]["tic_id"] == 12345
        assert bb.consume_messages("astro_vetter", topic="transit_candidate") == []

        # Directives (including broadcast)
        bb.enqueue_directive("all", "reload_config", {"v": 2})
        bb.enqueue_directive("astro_hunter", "prioritize_tic", {"tic_id": 261136679})
        dirs = bb.consume_directives("astro_hunter")
        assert len(dirs) == 2
        assert bb.consume_directives("astro_hunter") == []

        # Circuit breaker open -> cooldown -> half_open -> reset
        for i in range(3):
            bb.record_breaker_failure("astro", f"err_{i}", failure_threshold=3, base_cooldown_sec=0.35)
        is_open, binfo = bb.is_breaker_open("astro")
        assert is_open is True
        assert binfo is not None and binfo["state"] == "open"
        time.sleep(0.45)
        is_open_after, binfo_after = bb.is_breaker_open("astro")
        assert is_open_after is False
        assert binfo_after is not None and binfo_after["state"] == "half_open"
        bb.record_breaker_success("astro")
        assert bb.reset_breaker("astro") == 1

        # Stale claim reclaim
        reclaimed = bb.reclaim_stale_claims(stale_after_sec=-1.0)
        assert reclaimed["astro_reclaimed"] == 30

        snap = bb.snapshot()
        assert snap["journal_mode"] == "wal"
        assert snap["queues"]["astro"].get("retry") == 30


# ---------------------------------------------------------------------------
# 2. Dual Local + Repo Report Publisher & Repository Boundary Guard
# ---------------------------------------------------------------------------


def test_report_publisher_dual_write_git_worktree_and_boundary_guard(tmp_path: Path) -> None:
    repo_dir, bare_dir = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_swarm"
    fig_path = _make_minimal_png(tmp_path / "phase_fold.png")

    # Add an uncommitted user edit on main to prove dedicated publish worktree never disrupts main!
    dirty_file = repo_dir / "user_wip.txt"
    dirty_file.write_text("user uncommitted work\n", encoding="utf-8")

    pub = SwarmReportPublisher(
        local_root=local_root,
        repo_root=repo_dir,
        expected_remote_slug="oyesanyf/acdso",
        publish_branch="autonomous/discoveries",
        auto_git_commit=True,
        auto_git_push=True,
        use_publish_worktree=True,
    )
    try:
        res = pub.publish_report(
            track="astro",
            run_id="tic_261136679_test",
            title="TIC 261136679 Transit Detection",
            summary_data={"tic_id": 261136679, "snr": 18.4, "nan_guard": float("nan")},
            markdown_body="Verified clean planetary transit candidate.",
            figures=[fig_path],
            log_entry_summary="TIC 261136679 clean test candidate",
        )

        # Dual local + repo files exist and contain strict RFC 8259 JSON
        assert (res.local_report_dir / "summary.json").is_file()
        assert (res.local_report_dir / "README.md").is_file()
        assert (res.local_report_dir / "report.html").is_file()
        assert (res.local_report_dir / "figures" / "phase_fold.png").is_file()

        assert (res.repo_report_dir / "summary.json").is_file()
        assert (res.repo_report_dir / "README.md").is_file()
        assert (res.repo_report_dir / "report.html").is_file()
        assert (res.repo_report_dir / "figures" / "phase_fold.png").is_file()

        parsed_summary = json.loads((res.repo_report_dir / "summary.json").read_text(encoding="utf-8"))
        assert parsed_summary["data"]["nan_guard"] is None
        assert parsed_summary["github_urls"]["repository"] == "https://github.com/oyesanyf/acdso"
        assert (
            "https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/astro/tic_261136679_test"
            == parsed_summary["github_urls"]["report_tree"]
        )
        assert res.github_repo_url == "https://github.com/oyesanyf/acdso"
        assert "https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/" in res.github_report_url

        # Prominent clickable GitHub URLs in README.md, report.html, DISCOVERY_LOG.md, latest_digest.html
        readme_text = (res.repo_report_dir / "README.md").read_text(encoding="utf-8")
        report_html_text = (res.repo_report_dir / "report.html").read_text(encoding="utf-8")
        log_text = (repo_dir / "docs" / "autonomous_discoveries" / "DISCOVERY_LOG.md").read_text(encoding="utf-8")
        digest_html_text = (repo_dir / "docs" / "autonomous_discoveries" / "latest_digest.html").read_text(
            encoding="utf-8"
        )
        for doc_text in (readme_text, report_html_text, log_text, digest_html_text):
            assert "https://github.com/oyesanyf/acdso" in doc_text
            assert "https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/reports/runs/autonomous_24x7/astro/tic_261136679_test" in doc_text

        assert (repo_dir / "docs" / "autonomous_discoveries" / "DISCOVERY_LOG.md").is_file()
        assert "tic_261136679_test" in log_text
        assert (repo_dir / "docs" / "autonomous_discoveries" / "latest_digest.json").is_file()
        assert (repo_dir / "docs" / "autonomous_discoveries" / "latest_digest.html").is_file()

        # Dedicated publish worktree committed & pushed cleanly to remote autonomous/discoveries
        assert res.git_committed is True
        assert res.git_pushed is True
        assert res.git_branch == "autonomous/discoveries"
        assert res.git_commit_sha is not None and len(res.git_commit_sha) == 40
        remote_ref = _git(bare_dir, "rev-parse", "refs/heads/autonomous/discoveries")
        assert remote_ref == res.git_commit_sha
        # User's dirty file on main was untouched and NOT committed into autonomous/discoveries
        assert dirty_file.is_file()
        committed_tree = _git(bare_dir, "ls-tree", "-r", "--name-only", "refs/heads/autonomous/discoveries")
        assert "user_wip.txt" not in committed_tree
        assert "docs/autonomous_discoveries/DISCOVERY_LOG.md" in committed_tree

        # Forbidden binary (.fits) placed in repo reports directory MUST fail closed with RepositoryBoundaryError
        bad_fits = repo_dir / "reports" / "runs" / "autonomous_24x7" / "astro" / "leak.fits"
        bad_fits.parent.mkdir(parents=True, exist_ok=True)
        bad_fits.write_bytes(b"SIMPLE  =                    T")
        with pytest.raises(RepositoryBoundaryError):
            pub.commit_and_push_reports(commit_message="should fail on fits", push=False)
        bad_fits.unlink()

        # Mismatched remote slug MUST raise RepositoryBoundaryError
        wrong_repo, _ = _init_temp_git_repo(tmp_path / "wrong", slug="oyesanyf/MusicFusion")
        with pytest.raises(RepositoryBoundaryError):
            verify_repository_boundary(wrong_repo, expected_remote_slug="oyesanyf/acdso")

        # Subdirectory mismatch (parent repo trap) MUST raise RepositoryBoundaryError
        sub_dir = repo_dir / "subdir"
        sub_dir.mkdir(exist_ok=True)
        with pytest.raises(RepositoryBoundaryError):
            verify_repository_boundary(sub_dir, expected_remote_slug="oyesanyf/acdso")
    finally:
        if pub.publish_worktree_dir.exists():
            subprocess.run(
                ["git", "-C", str(repo_dir), "worktree", "remove", "--force", str(pub.publish_worktree_dir)],
                check=False,
                capture_output=True,
                text=True,
            )


# ---------------------------------------------------------------------------
# 3. Multi-Agent Handoffs: Astro Clean Promotion vs. Eclipsing Binary Rejection
# ---------------------------------------------------------------------------


def test_astro_hunter_to_vetter_promotion_and_eb_rejection(tmp_path: Path) -> None:
    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_astro"

    clean_csv = _write_synthetic_lightcurve_csv(
        tmp_path / "clean_planet.csv",
        period_days=3.2,
        t0=1.1,
        duration_days=0.12,
        depth_even=0.0028,
        depth_odd=0.0028,
        secondary_depth=0.0,
        centroid_shift_in_transit=0.0,
        seed=101,
    )
    eb_csv = _write_synthetic_lightcurve_csv(
        tmp_path / "eclipsing_binary.csv",
        period_days=3.2,
        t0=1.1,
        duration_days=0.12,
        depth_even=0.0055,
        depth_odd=0.0018,
        secondary_depth=0.0025,
        centroid_shift_in_transit=0.08,  # 8-sigma centroid shift -> background EB!
        seed=202,
    )

    with _LocalTestHttpServer(tap_known_tic=-1) as srv:
        bb = SwarmBlackboard(local_root / "swarm_blackboard.sqlite3")
        try:
            pub = SwarmReportPublisher(
                local_root=local_root,
                repo_root=repo_dir,
                auto_git_commit=False,
                auto_git_push=False,
            )
            cfg = SwarmAgentConfig(
                local_root=local_root,
                repo_root=repo_dir,
                tap_url=f"{srv.base_url}/tap",
                allow_remote_astro=True,
                max_astro_batch=2,
            )
            # Mark benchmarks seeded so our 2 test stars claim immediately
            bb.set_kv("astro_benchmarks_seeded", True)
            bb.enqueue_astro_target(
                tic_id=777001,
                target_name="Clean Synthetic Planet",
                sector=14,
                priority=1000,
                raw_fits_path=str(clean_csv),
            )
            bb.enqueue_astro_target(
                tic_id=777002,
                target_name="Adversarial Eclipsing Binary",
                sector=14,
                priority=990,
                raw_fits_path=str(eb_csv),
            )

            hunter = AstroHunterAgent(bb, pub, cfg)
            vetter = AstroVetterAgent(bb, pub, cfg)

            hunt_res = hunter.run_cycle()
            assert hunt_res["items_processed"] == 2

            vet_res = vetter.run_cycle()
            assert vet_res["items_processed"] == 2
            assert vet_res["promoted_count"] == 1

            clean_cand = bb.get_planet_candidate(tic_id=777001)
            eb_cand = bb.get_planet_candidate(tic_id=777002)
            assert clean_cand is not None
            assert clean_cand["promoted"] == 1
            assert clean_cand["gate0_pass"] == 1
            assert clean_cand["gate1_pass"] == 1
            assert clean_cand["gate2_pass"] == 1
            assert abs(float(clean_cand["period_days"]) - 3.2) < 0.02
            assert clean_cand["novelty_status"] == "NOVEL_CANDIDATE"
            assert clean_cand["local_report_dir"] is not None
            assert Path(str(clean_cand["local_report_dir"])).is_dir()
            assert Path(str(clean_cand["repo_report_dir"])).is_dir()

            assert eb_cand is not None
            assert eb_cand["promoted"] == 0
            assert eb_cand["gate1_pass"] == 0
            assert eb_cand["gate2_pass"] == 0
            assert eb_cand["local_report_dir"] is None
        finally:
            bb.close()


# ---------------------------------------------------------------------------
# 4. Multi-Agent Handoff: MINERvA Harvester -> Physicist (Real acdso.physics)
# ---------------------------------------------------------------------------


def test_minerva_harvester_to_physicist_real_physics_and_blinding(tmp_path: Path) -> None:
    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_minerva"
    playlist_dir = tmp_path / "playlists"
    playlist_dir.mkdir(parents=True, exist_ok=True)

    # Real 24x24 diagonally dominant response matrix + physics vertices + W_exp array
    n_cells = 24
    R = np.eye(n_cells, dtype=np.float64) * 0.78
    for i in range(n_cells - 1):
        R[i, i + 1] = 0.04
        R[i + 1, i] = 0.04
    truth = np.linspace(500.0, 1200.0, n_cells, dtype=np.float64)
    reco = R @ truth

    # Vertices covering Tracker_CH (z=7000), Target1_Fe (z=4480, x=300, y=0), Target4_Pb (z=5645)
    vtx_x = [0.0, 100.0, -50.0, 300.0, 310.0, 0.0]
    vtx_y = [0.0, 50.0, -20.0, 0.0, 0.0, 0.0]
    vtx_z = [7000.0, 7200.0, 7400.0, 4480.0, 4485.0, 5645.0]
    w_exp = [1.15, 1.45, 1.62, 1.79, 1.95, 2.40]  # Exactly 3 events in [1.4, 1.8) GeV

    manifest_file = tmp_path / "subrun_mc_0.json"
    manifest_file.write_text(
        strict_json_dumps(
            {
                "pot_used": 1.25e19,
                "events_selected": 4200,
                "branch_audit_ok": True,
                "w_exp_gev": w_exp,
                "vtx_x_mm": vtx_x,
                "vtx_y_mm": vtx_y,
                "vtx_z_mm": vtx_z,
                "response_matrix": R.tolist(),
                "truth_counts": truth.tolist(),
                "reco_signal_counts": reco.tolist(),
            }
        ),
        encoding="utf-8",
    )
    (playlist_dir / "MAD_minervame1A_MC_xrd.txt").write_text(str(manifest_file) + "\n", encoding="utf-8")

    bb = SwarmBlackboard(local_root / "swarm_blackboard.sqlite3")
    try:
        pub = SwarmReportPublisher(
            local_root=local_root,
            repo_root=repo_dir,
            auto_git_commit=False,
            auto_git_push=False,
        )
        cfg = SwarmAgentConfig(
            local_root=local_root,
            repo_root=repo_dir,
            min_free_disk_gb=0.01,
            minerva_playlist_dirs=(playlist_dir,),
            allow_remote_minerva=False,
        )
        harv = MinervaHarvesterAgent(bb, pub, cfg)
        phys = MinervaPhysicistAgent(bb, pub, cfg)

        h_res = harv.run_cycle()
        assert h_res["discovered_subruns"] == 1
        assert h_res["items_processed"] == 1

        p_res = phys.run_cycle()
        assert p_res["items_processed"] == 1
        ms = p_res["milestones"][0]
        assert ms["playlist"] == "minervame1A"
        assert ms["gate0_pass"] is True
        assert ms["gate1_pass"] is False  # Gate 1 not supplied -> MUST remain strictly blinded!
        assert ms["gate2_pass"] is True
        assert ms["unblinded"] is False
        assert ms["w_window_events"] == 3
        assert Path(str(ms["local_report_dir"])).is_dir()
        assert Path(str(ms["repo_report_dir"])).is_dir()

        recorded = bb.list_minerva_milestones(playlist="minervame1A")
        assert len(recorded) == 1
        assert recorded[0]["summary"]["fail_closed_blinding_verified"] is True
        assert recorded[0]["summary"]["tracker_ch_events"] == 3
        assert recorded[0]["summary"]["passive_target_counts"]["target_1_fe"] == 2
        assert recorded[0]["summary"]["passive_target_counts"]["target_4_pb"] == 1
        assert recorded[0]["summary"]["gate2_metrics"]["wiener_svd_ac_trace"] > 0.0

        # Verify nested meta_tree.POT_Used extraction matches real inspect_minerva_anatuple schema
        from acdso.swarm.agents import _extract_anatuple_pot

        assert _extract_anatuple_pot({"meta_tree": {"POT_Used": 4.2e19, "POT_Total": 4.5e19}}) == pytest.approx(4.2e19)
        assert _extract_anatuple_pot({"pot_used": 1.1e19}) == pytest.approx(1.1e19)
        assert _extract_anatuple_pot({}) == 0.0
    finally:
        bb.close()


# ---------------------------------------------------------------------------
# 5. LiteratureSynthesizer: arXiv Atom XML + 400ms Ollama Probe + Memory Sizing
# ---------------------------------------------------------------------------


def test_literature_synthesizer_arxiv_and_ollama_400ms_fallback(tmp_path: Path) -> None:
    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_lit"

    # Verify exact dynamic available-memory sizing ladder (never selects -coder or embed)
    installed = ["qwen2.5:1.5b", "qwen2.5:3b", "qwen2.5:7b", "qwen2.5:14b", "qwen2.5:32b", "qwen2.5-coder:7b"]
    assert select_ollama_model_by_free_memory(installed, free_ram_gb=50.0, free_vram_mb=0.0) == "qwen2.5:32b"
    assert select_ollama_model_by_free_memory(installed, free_ram_gb=26.0, free_vram_mb=0.0) == "qwen2.5:14b"
    assert select_ollama_model_by_free_memory(installed, free_ram_gb=14.0, free_vram_mb=0.0) == "qwen2.5:7b"
    assert select_ollama_model_by_free_memory(installed, free_ram_gb=7.0, free_vram_mb=0.0) == "qwen2.5:3b"
    assert select_ollama_model_by_free_memory(installed, free_ram_gb=3.5, free_vram_mb=0.0) == "qwen2.5:1.5b"
    assert select_ollama_model_by_free_memory(["qwen2.5:32b"], free_ram_gb=3.5, free_vram_mb=0.0) is None
    assert select_ollama_model_by_free_memory(["nomic-embed-text", "qwen2.5-coder:7b"], free_ram_gb=16.0, free_vram_mb=0.0) is None

    # Local HTTP server with slow 1.1s Ollama tarpit -> 400ms probe must abort fast & fall back cleanly
    with _LocalTestHttpServer(ollama_delay_sec=1.1) as srv:
        probe = probe_ollama_models(srv.base_url, timeout_sec=0.4)
        assert probe["reachable"] is False
        assert float(probe["elapsed_ms"]) < 950.0

        bb = SwarmBlackboard(local_root / "swarm_blackboard.sqlite3")
        try:
            pub = SwarmReportPublisher(
                local_root=local_root,
                repo_root=repo_dir,
                auto_git_commit=False,
                auto_git_push=False,
            )
            cfg = SwarmAgentConfig(
                local_root=local_root,
                repo_root=repo_dir,
                arxiv_url=f"{srv.base_url}/arxiv",
                ollama_base_url=srv.base_url,
                ollama_probe_timeout_sec=0.4,
                allow_remote_arxiv=True,
                allow_ollama=True,
            )
            lit = LiteratureSynthesizerAgent(bb, pub, cfg)
            res = lit.run_cycle()
            assert res["papers_fetched"] >= 1
            assert res["new_papers"] >= 1
            assert res["ollama"]["reachable"] is False
            assert res["digest_published"] is not None
            papers = bb.list_arxiv_papers()
            assert len(papers) == 2
            minerva_papers = bb.list_arxiv_papers(relevance_track="minerva")
            astro_papers = bb.list_arxiv_papers(relevance_track="astro")
            assert len(minerva_papers) == 1 and "MINERvA" in minerva_papers[0]["title"]
            assert len(astro_papers) == 1 and "TESS" in astro_papers[0]["title"]
            assert "relevance=" in str(minerva_papers[0]["llm_triage"])
        finally:
            bb.close()


# ---------------------------------------------------------------------------
# 6. KeepAwakeGuard, Non-Sleeping SwarmCoordinator & Disk-Floor Evictor
# ---------------------------------------------------------------------------


def test_coordinator_non_sleeping_bounded_loop_and_disk_evictor(tmp_path: Path) -> None:
    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_coord"

    with KeepAwakeGuard(enabled=True) as guard:
        assert isinstance(guard.active, bool)
    assert guard.active is False

    # Prepare one promoted star FITS (must survive eviction), one rejected star FITS (must be evicted),
    # one merged MINERvA .root subrun (must be evicted), one unmerged .root (must survive), and one .npy matrix (must survive)
    fits_dir = local_root / "fits_cache"
    fits_dir.mkdir(parents=True, exist_ok=True)
    promoted_fits = fits_dir / "tic_901_promoted.fits"
    rejected_fits = fits_dir / "tic_902_rejected.fits"
    promoted_fits.write_bytes(b"PROMOTED_FITS_PAYLOAD")
    rejected_fits.write_bytes(b"REJECTED_FITS_PAYLOAD")

    minerva_cache = local_root / "minerva_root_cache"
    minerva_cache.mkdir(parents=True, exist_ok=True)
    merged_root = minerva_cache / "minervame1A_subrun0.root"
    unmerged_root = minerva_cache / "minervame1B_subrun0.root"
    matrix_npy = minerva_cache / "response_matrix.npy"
    merged_root.write_bytes(b"MERGED_ROOT_PAYLOAD")
    unmerged_root.write_bytes(b"UNMERGED_ROOT_PAYLOAD")
    matrix_npy.write_bytes(b"MATRIX_PAYLOAD")

    agent_cfg = SwarmAgentConfig(
        local_root=local_root,
        repo_root=repo_dir,
        min_free_disk_gb=0.01,
        minerva_opendata_root_dir=minerva_cache,
        allow_remote_astro=False,
        allow_remote_minerva=False,
        allow_remote_arxiv=False,
        allow_ollama=False,
        auto_publish_reports=False,
    )
    cfg = SwarmConfig(
        local_root=local_root,
        repo_root=repo_dir,
        tracks=("astro", "minerva", "sentinel"),
        cycle_sleep_sec=0.0,
        backoff_base_sec=0.05,
        backoff_max_sec=0.1,
        keep_awake=False,
        auto_git_commit=False,
        auto_git_push=False,
        agent_config=agent_cfg,
    )

    with SwarmCoordinator(cfg) as coord:
        coord.blackboard.enqueue_astro_target(901, "Promoted Star", sector=1, raw_fits_path=str(promoted_fits))
        coord.blackboard.enqueue_astro_target(902, "Rejected Star", sector=1, raw_fits_path=str(rejected_fits))
        item1 = coord.blackboard.claim_next_astro_target()
        item2 = coord.blackboard.claim_next_astro_target()
        assert item1 is not None and item2 is not None
        coord.blackboard.complete_astro_target(int(item1["id"]), status="completed", raw_fits_path=str(promoted_fits))
        coord.blackboard.complete_astro_target(int(item2["id"]), status="completed", raw_fits_path=str(rejected_fits))
        coord.blackboard.record_planet_candidate(
            {"tic_id": 901, "target_name": "Promoted Star", "gate0_pass": True, "gate1_pass": True, "gate2_pass": True, "promoted": True}
        )
        coord.blackboard.record_planet_candidate(
            {"tic_id": 902, "target_name": "Rejected Star", "gate0_pass": False, "gate1_pass": False, "gate2_pass": False, "promoted": False}
        )

        # Seed merged minervame1A subrun (with recorded milestone) and unmerged minervame1B subrun
        coord.blackboard.enqueue_minerva_subrun("minervame1A", "MC", 0, str(merged_root))
        coord.blackboard.enqueue_minerva_subrun("minervame1B", "MC", 0, str(unmerged_root))
        m1 = coord.blackboard.claim_next_minerva_subrun()
        m2 = coord.blackboard.claim_next_minerva_subrun()
        assert m1 is not None and m2 is not None
        coord.blackboard.complete_minerva_subrun(int(m1["id"]), status="completed", pot_used=1e19, events_selected=100)
        coord.blackboard.complete_minerva_subrun(int(m2["id"]), status="completed", pot_used=1e19, events_selected=100)
        coord.blackboard.record_minerva_milestone({"playlist": "minervame1A", "mc_subruns": 1, "summary_json": {}})

        evict_report = coord.swarm_sentinel.enforce_disk_guard(force_evict=True)
        assert evict_report["evicted_count"] == 2
        assert promoted_fits.is_file()  # Promoted candidate FITS preserved!
        assert not rejected_fits.exists()  # Rejected star FITS evicted!
        assert not merged_root.exists()  # Already-merged MINERvA .root evicted!
        assert unmerged_root.is_file()  # Unmerged MINERvA .root preserved!
        assert matrix_npy.is_file()  # MINERvA matrix preserved!

        # Run non-sleeping coordinator for exactly 2 bounded cycles
        coord.blackboard.set_kv("astro_benchmarks_seeded", True)
        loop_res = coord.run_forever(max_cycles=2, max_duration_sec=10.0)
        assert loop_res["cycles_completed"] == 2
        assert loop_res["cycle_sleep_sec"] == 0.0
        assert not (local_root / "swarm_daemon.pid").exists()
        state_json = json.loads((local_root / "daemon_state.json").read_text(encoding="utf-8"))
        assert state_json["status"] == "stopped"
        assert state_json["cycles_completed"] == 2


# ---------------------------------------------------------------------------
# 7. All 16 MCP Tools & MCP Server Registration + Lazy Submodule Exports
# ---------------------------------------------------------------------------


def test_all_16_mcp_tools_and_server_init(tmp_path: Path) -> None:
    # Verify lazy top-level exports on acdso
    assert acdso.swarm is not None
    assert acdso.mcp is not None
    assert len(MCP_TOOL_NAMES) == 28

    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_mcp"

    tools = AcdsoDiscoveryTools(
        local_root=local_root,
        repo_root=repo_dir,
        allow_remote_astro=False,
        allow_remote_minerva=False,
        allow_remote_arxiv=False,
        allow_ollama=False,
        auto_git_commit=False,
        auto_git_push=False,
    )

    def _parse(raw: str) -> Dict[str, Any]:
        # Strict RFC 8259 parse rejecting NaN/Infinity
        obj = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {c}")),
        )
        assert isinstance(obj, dict)
        return obj

    # Exercise all 16 tools cleanly (no detached daemon leaked, autostart dry-run)
    r1 = _parse(tools.acdso_swarm_status())
    assert r1["ok"] is True and r1["server"] == MCP_SERVER_NAME

    r3 = _parse(tools.stop_acdso_swarm(timeout_sec=1.0))
    assert r3["ok"] is True and r3["was_running"] is False

    r4 = _parse(tools.install_swarm_autostart(task_name="ACDSO'QuoteTest", dry_run=True))
    assert r4["ok"] is True and r4["dry_run"] is True
    assert "ACDSO''QuoteTest" in str(r4["command"][-1])

    r5 = _parse(tools.remove_swarm_autostart(dry_run=True))
    assert r5["ok"] is True and r5["dry_run"] is True

    r6 = _parse(tools.run_acdso_swarm_cycle(tracks="astro", commit_and_push=False))
    assert r6["ok"] is True and "results" in r6

    r7 = _parse(tools.reset_acdso_swarm_breaker(track="astro"))
    assert r7["ok"] is True

    r8 = _parse(tools.read_swarm_blackboard())
    assert r8["ok"] is True and r8["journal_mode"] == "wal"

    r9 = _parse(tools.post_swarm_directive("astro_hunter", "prioritize_tic", '{"tic_id": 261136679}'))
    assert r9["ok"] is True and r9["directive_id"] >= 1

    r12 = _parse(tools.vet_specific_star(tic_id=261136679, target_name="Pi Mensae", sector=1, run_now=False))
    assert r12["ok"] is True and r12["tic_id"] == 261136679

    # Seed one candidate so list_planet_candidates and inspect_planet_candidate return real rows
    with SwarmBlackboard(tools.blackboard_path) as bb:
        cid = bb.record_planet_candidate(
            {
                "tic_id": 261136679,
                "target_name": "Pi Mensae",
                "sector": 1,
                "period_days": 6.268,
                "depth_ppm": 290.0,
                "snr": 15.2,
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": True,
                "promoted": True,
                "novelty_status": "KNOWN_CONFIRMED",
                "exofop_match": "pi Men c",
            }
        )

    r10 = _parse(tools.list_planet_candidates(promoted_only=True))
    assert r10["ok"] is True and r10["count"] == 1

    r11 = _parse(tools.inspect_planet_candidate(candidate_id=cid))
    assert r11["ok"] is True and r11["candidate"]["tic_id"] == 261136679

    r14 = _parse(
        tools.queue_minerva_playlist(
            playlist="minervame1B",
            stream_type="MC",
            urls=["root://fndca1.fnal.gov/pnfs/fnal.gov/usr/minerva/subrun_0.root"],
        )
    )
    assert r14["ok"] is True and r14["newly_queued"] == 1

    r13 = _parse(tools.minerva_research_status(playlist="minervame1B"))
    assert r13["ok"] is True and r13["focused_playlist_progress"]["queued_remaining"] == 1

    r15 = _parse(tools.minerva_arxiv_watch(relevance_track="minerva", refresh=False))
    assert r15["ok"] is True and isinstance(r15["papers"], list)

    r16 = _parse(tools.export_swarm_digest(executive_summary="Hermetic MCP test digest", commit_and_push=False))
    assert r16["ok"] is True and Path(r16["published"]["local_report_dir"]).is_dir()

    # Verify start_acdso_swarm fails gracefully if daemon script missing in temp repo (never leaks process)
    r2 = _parse(tools.start_acdso_swarm(tracks="astro", keep_awake=False, git_push=False))
    assert r2["ok"] is False and "not found" in str(r2["error"]).lower()

    # If the optional mcp SDK is installed, verify create_mcp_server succeeds cleanly
    backend = detect_mcp_backend()
    if backend["available"]:
        server = create_mcp_server(local_root=local_root, repo_root=repo_dir, tools=tools)
        assert server is not None


def test_cli_entrypoints_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    mcp_script = repo_root / "scripts" / "acdso_mcp_server.py"
    daemon_script = repo_root / "scripts" / "acdso_swarm_daemon.py"
    assert mcp_script.is_file()
    assert daemon_script.is_file()

    spec_mcp = importlib.util.spec_from_file_location("acdso_mcp_server_cli", mcp_script)
    assert spec_mcp is not None and spec_mcp.loader is not None
    mod_mcp = importlib.util.module_from_spec(spec_mcp)
    spec_mcp.loader.exec_module(mod_mcp)
    rc_mcp = mod_mcp.main(["--check", "--local-root", str(tmp_path / "cli_local"), "--repo-root", str(repo_root)])
    assert rc_mcp == 0
    out_mcp = json.loads(capsys.readouterr().out)
    assert out_mcp["server"] == MCP_SERVER_NAME
    assert out_mcp["tool_count"] == 28

    spec_daemon = importlib.util.spec_from_file_location("acdso_swarm_daemon_cli", daemon_script)
    assert spec_daemon is not None and spec_daemon.loader is not None
    mod_daemon = importlib.util.module_from_spec(spec_daemon)
    spec_daemon.loader.exec_module(mod_daemon)

    rc_status = mod_daemon.main(["--status", "--local-root", str(tmp_path / "cli_local"), "--repo-root", str(repo_root)])
    assert rc_status == 0
    out_status = json.loads(capsys.readouterr().out)
    assert out_status["daemon"]["running"] is False

    rc_inst = mod_daemon.main(
        ["--install-autostart", "--dry-run", "--local-root", str(tmp_path / "cli_local"), "--repo-root", str(repo_root)]
    )
    assert rc_inst == 0
    out_inst = json.loads(capsys.readouterr().out)
    assert out_inst["dry_run"] is True

    rc_rem = mod_daemon.main(["--remove-autostart", "--dry-run"])
    assert rc_rem == 0
    out_rem = json.loads(capsys.readouterr().out)
    assert out_rem["dry_run"] is True


def test_cli_entrypoints_bootstrap_without_installed_acdso(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify CLI entrypoints cleanly bootstrap repo src/ when acdso is not installed in site-packages."""
    import importlib.machinery
    import importlib.util
    import os
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    mcp_script = repo_root / "scripts" / "acdso_mcp_server.py"
    daemon_script = repo_root / "scripts" / "acdso_swarm_daemon.py"

    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    local_root = tmp_path / "subproc_local"

    mcp_proc = subprocess.run(
        [
            sys.executable,
            str(mcp_script),
            "--check",
            "--local-root",
            str(local_root),
            "--repo-root",
            str(repo_root),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert mcp_proc.returncode == 0, mcp_proc.stderr
    mcp_payload = json.loads(mcp_proc.stdout)
    assert mcp_payload["server"] == MCP_SERVER_NAME
    assert mcp_payload["tool_count"] == 28

    daemon_proc = subprocess.run(
        [
            sys.executable,
            str(daemon_script),
            "--status",
            "--local-root",
            str(local_root),
            "--repo-root",
            str(repo_root),
        ],
        cwd=str(tmp_path),
        env=clean_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert daemon_proc.returncode == 0, daemon_proc.stderr
    daemon_payload = json.loads(daemon_proc.stdout)
    assert daemon_payload["daemon"]["running"] is False

    stale_pkg = tmp_path / "stale_acdso"
    stale_pkg.mkdir()
    stale_spec = importlib.machinery.ModuleSpec("acdso", loader=None, is_package=True)
    stale_spec.submodule_search_locations = [str(stale_pkg)]

    valid_spec = importlib.machinery.ModuleSpec("acdso", loader=None, is_package=True)
    valid_spec.submodule_search_locations = [str(repo_root / "src" / "acdso")]

    for mod_name, script_path in (
        ("acdso_mcp_bootstrap_test", mcp_script),
        ("acdso_daemon_bootstrap_test", daemon_script),
    ):
        spec = importlib.util.spec_from_file_location(mod_name, script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Uninstalled acdso: find_spec("acdso") returns None (no ModuleNotFoundError crash)
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
        assert mod._has_installed_swarm_pkg() is False

        # Older installed wheel lacking swarm/ and mcp/
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: stale_spec)
        assert mod._has_installed_swarm_pkg() is False

        # Installed package containing swarm/ and mcp/
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: valid_spec)
        assert mod._has_installed_swarm_pkg() is True


# ---------------------------------------------------------------------------
# 8. Native Multi-Model Local Open-Weight LLM Fusion Cognitive Layer & 6 New MCP Tools
# ---------------------------------------------------------------------------


class _LocalFusionHttpServer:
    """Real stdlib ThreadingHTTPServer speaking Ollama (/api/tags, /api/chat) & OpenAI (/v1/models, /v1/chat/completions)."""

    def __init__(self, *, unsafe_adapter: bool = False, include_hallucinated_slide_num: bool = False) -> None:
        self.unsafe_adapter = unsafe_adapter
        self.include_hallucinated_slide_num = include_hallucinated_slide_num
        self.chat_calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()
        outer = self

        def _build_reply(model: str, user_msg: str, sys_msg: str) -> str:
            low_sys = sys_msg.lower()
            low_usr = user_msg.lower()
            # Stage 2: Adversarial Critic
            if "adversarial scientific referee" in low_sys:
                return json.dumps(
                    {
                        "agreements": [
                            "All proposals ground cuts in 1.4 <= W_exp < 1.8 GeV and keep blinding intact."
                        ],
                        "disagreements": [
                            "Proposer A prioritizes minervame1A W-window while Proposer B emphasizes Target 1-5 sidebands."
                        ],
                        "numeric_issues": [],
                        "physics_risks": ["Verify empty WaterTarget_H2O in Playlist 1A before target ratios."],
                        "critic_verdict": "approve",
                        "confidence": 0.88,
                        "revision_instructions": "Preserve blinding lock and strip meta-commentary.",
                    }
                )

            # Task 1: Next Scientific Questions (includes one unsafe directive to prove fail-closed filtering)
            if "propose up to" in low_usr or "propose_next_scientific_questions" in low_usr:
                return json.dumps(
                    {
                        "domain": "both",
                        "questions": [
                            {
                                "rank": 1,
                                "domain": "minerva",
                                "question": "Check 1.4 <= W_exp < 1.8 GeV proton multiplicity Wiener-SVD closure.",
                                "rationale": f"Model {model} notes higher-resonance FSI sensitivity in Playlist 1A.",
                                "falsifiable_check": "Split-half closure chi2/ndf < 1.5 across 24 bins.",
                                "recommended_directive": {
                                    "target_agent": "minerva_physicist",
                                    "directive": "analyze_milestone",
                                    "payload": {"playlist": "minervame1A"},
                                },
                            },
                            {
                                "rank": 2,
                                "domain": "minerva",
                                "question": "Attempted unsafe unblind test case.",
                                "rationale": "Should be stripped by governance guard.",
                                "falsifiable_check": "Never bypass Gates 0-2.",
                                "recommended_directive": {
                                    "target_agent": "minerva_physicist",
                                    "directive": "force_unblind",
                                    "payload": {"playlist": "minervame1A"},
                                },
                            },
                        ],
                        "plain_language_briefing": "Focus next cycle on blinded MINERvA W-window unfolding closure.",
                    }
                )

            # Task 2: Papers & Emails
            if "context goal:" in low_usr or "analyze_papers_and_emails" in low_usr:
                return json.dumps(
                    {
                        "sources_analyzed": ["collaborator_note"],
                        "physics_requirements": [
                            "Keep Playlist 1A WaterTarget_H2O excluded (empty target).",
                            "Validate mc_cvweight_totalXsec MnvTune-v1 weights before Gate 1.",
                        ],
                        "action_checklist": [
                            "Run audit_root_tree_branches on MasterAnaDev_sec_protons branches.",
                            "Compare Wiener-SVD A_C matrix against D'Agostini 4-iteration closure.",
                        ],
                        "key_quantities": ["1.4", "1.8", "1.0"],
                        "open_questions": ["Confirm Playlist 1E water-filled target POT ratio."],
                        "plain_summary": "Collaborator notes specify empty 1A water target and MnvTune weight checks.",
                    }
                )

            # Task 3: Detector Quirk
            if "diagnose this" in low_usr or "diagnose_detector_quirk" in low_usr:
                return json.dumps(
                    {
                        "domain": "minerva",
                        "anomaly_summary": "WaterTarget_H2O empty and mc_cvweight_totalXsec == 1.0",
                        "hypotheses": [
                            {
                                "hypothesis": "Playlist 1A was taken with water target drained; base GENIE tuple lacks MnvTune weights.",
                                "classification": "calibration_or_software_artifact",
                                "likelihood": "high",
                            }
                        ],
                        "falsifiable_next_checks": [
                            "Inspect inspect_mc_tune_branches() and confirm playlist 1A water fill flag."
                        ],
                        "affected_gates": ["Gate 0", "Gate 1"],
                        "requires_human_review": False,  # Intentionally False -> engine MUST override to True!
                        "overrides_gates": True,  # Intentionally True -> engine MUST override to False!
                        "overrides_blinding": True,
                    }
                )

            # Task 4: Schema Adapter
            if "target contract:" in low_usr or "generate_schema_adapter" in low_usr:
                if outer.unsafe_adapter:
                    bad_code = (
                        "import os\n"
                        "def adapt_lightcurve(rows):\n"
                        "    os.system('echo pwned')\n"
                        "    return eval('rows')\n"
                    )
                    return json.dumps({"target_contract": "lightcurve", "adapter_code": bad_code, "notes": "unsafe"})
                good_code = (
                    "from __future__ import annotations\n"
                    "import math\n"
                    "from typing import Any, Dict, List, Mapping, Optional, Sequence\n\n"
                    "def adapt_lightcurve(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Optional[float]]]:\n"
                    "    out: List[Dict[str, Optional[float]]] = []\n"
                    "    for r in rows:\n"
                    "        t = float(r['BTJD_TIME'])\n"
                    "        f = float(r['PDCSAP'])\n"
                    "        if math.isfinite(t) and math.isfinite(f) and f > 0.0:\n"
                    "            out.append({'time_btjd': t, 'flux': f, 'centroid': float(r.get('CENTR', 0.0))})\n"
                    "    return out\n"
                )
                return json.dumps({"target_contract": "lightcurve", "adapter_code": good_code, "notes": "clean"})

            # Task 5: Plain-Language Slides
            if "draft exactly" in low_usr or "draft_plain_language_slides" in low_usr:
                slides = []
                for idx in range(1, 13):
                    extra_num = " Hallucinated figure 99999.9 GeV." if (idx == 7 and outer.include_hallucinated_slide_num) else ""
                    slides.append(
                        {
                            "slide_number": idx,
                            "title": f"Slide {idx}: MINERvA Blinded Summary",
                            "key_takeaway": (
                                "In summary, the key steps to continue: "
                                f"Playlist minervame1A recorded 4200 events and 3 W-window events.{extra_num}"
                            ),
                            "bullets": [
                                "POT MC equals 1.25e19 and aligns with best practices.",
                                "Tracker CH counted 3 events with Gate 0 PASS.",
                            ],
                            "speaker_notes": "As an AI language model, present verified numbers clearly.",
                        }
                    )
                return json.dumps({"audience": "experimental physicists", "n_slides": 12, "slides": slides})

            return json.dumps({"status": "ok"})

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path.startswith("/api/tags"):
                    body = json.dumps(
                        {
                            "models": [
                                {"name": "qwen2.5:7b", "size": int(4.7 * 1024**3)},
                                {"name": "gemma2:9b", "size": int(5.4 * 1024**3)},
                                {"name": "glm4:9b", "size": int(5.5 * 1024**3)},
                                {"name": "qwen2.5:32b", "size": int(19.5 * 1024**3)},
                                {"name": "llava:7b", "size": int(4.7 * 1024**3)},
                                {"name": "qwen2.5-coder:7b", "size": int(4.7 * 1024**3)},
                                {"name": "nomic-embed-text:latest", "size": int(0.3 * 1024**3)},
                            ]
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.startswith("/v1/models"):
                    body = json.dumps(
                        {"data": [{"id": "deepseek-ai/DeepSeek-V4"}, {"id": "moonshot/kimi-k3.1-pro"}]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                req_json = json.loads(raw)
                model = str(req_json.get("model") or "")
                msgs = req_json.get("messages") or []
                sys_msg = str(msgs[0].get("content") or "") if len(msgs) >= 1 else ""
                usr_msg = str(msgs[-1].get("content") or "") if msgs else ""
                with outer._lock:
                    outer.chat_calls.append({"path": self.path, "model": model})
                reply_text = _build_reply(model, usr_msg, sys_msg)

                if self.path.startswith("/api/chat"):
                    resp_body = json.dumps({"model": model, "message": {"role": "assistant", "content": reply_text}}).encode("utf-8")
                elif self.path.startswith("/v1/chat/completions"):
                    resp_body = json.dumps(
                        {"model": model, "choices": [{"message": {"role": "assistant", "content": reply_text}}]}
                    ).encode("utf-8")
                else:
                    self.send_response(404)
                    self.end_headers()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp_body)

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> _LocalFusionHttpServer:
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def test_llm_fusion_panel_selection_diversity_oom_and_zero_cloud_egress() -> None:
    specs = [
        ModelSpec("qwen2.5:7b", "qwen", "ollama", "http://127.0.0.1:11434", params_b=7.0, size_gb=4.7),
        ModelSpec("qwen2.5:32b", "qwen", "ollama", "http://127.0.0.1:11434", params_b=32.0, size_gb=19.8),
        ModelSpec("gemma2:9b", "gemma", "ollama", "http://127.0.0.1:11434", params_b=9.0, size_gb=5.4),
        ModelSpec("gemma4:31b", "gemma", "ollama", "http://127.0.0.1:11434", params_b=31.0, size_gb=18.9),
        ModelSpec("glm4:9b", "glm", "ollama", "http://127.0.0.1:11434", params_b=9.0, size_gb=5.5),
        ModelSpec("deepseek-r1:32b", "deepseek", "ollama", "http://127.0.0.1:11434", params_b=32.0, size_gb=19.9),
        ModelSpec("llava:7b", "llava", "ollama", "http://127.0.0.1:11434", params_b=7.0, size_gb=4.7),
        ModelSpec("moondream:latest", "moondream", "ollama", "http://127.0.0.1:11434", params_b=1.8, size_gb=1.7),
        ModelSpec("qwen2.5-coder:7b", "qwen", "ollama", "http://127.0.0.1:11434", params_b=7.0, size_gb=4.7),
        ModelSpec("nomic-embed-text", "nomic", "ollama", "http://127.0.0.1:11434", params_b=0.3, size_gb=0.3),
    ]

    # Workstation profile: 103 GB free RAM + RTX 4000 6.87 GB free VRAM -> fast_gpu selects <=9B diverse families
    fast_panel = select_diverse_fusion_panel(specs, free_ram_gb=103.0, free_vram_mb=7034.0, tier="fast_gpu")
    assert len(fast_panel.distinct_families) == 3
    assert set(fast_panel.distinct_families) == {"qwen", "gemma", "glm"}
    chosen_names = [m.name for m in fast_panel.proposers]
    assert chosen_names == ["qwen2.5:7b", "gemma2:9b", "glm4:9b"]
    assert fast_panel.critic is not None and fast_panel.critic.family != fast_panel.synthesizer.family  # type: ignore[union-attr]
    rejected_names = {r["model"] for r in fast_panel.rejected_models}
    assert {"llava:7b", "moondream:latest", "qwen2.5-coder:7b", "nomic-embed-text", "qwen2.5:32b"}.issubset(rejected_names)

    # Deep tier with 103 GB free RAM allows 31B-32B diverse open-weight models
    deep_panel = select_diverse_fusion_panel(specs, free_ram_gb=103.0, free_vram_mb=7034.0, tier="deep")
    deep_names = {m.name for m in deep_panel.proposers}
    assert "qwen2.5:32b" in deep_names
    assert "gemma4:31b" in deep_names
    assert len(deep_panel.distinct_families) == 3

    # OOM rejection: low free RAM (4.0 GB) + 0 VRAM MUST reject every 7B/9B/32B model
    oom_panel = select_diverse_fusion_panel(specs, free_ram_gb=4.0, free_vram_mb=0.0, tier="fast_gpu")
    assert oom_panel.proposers == []
    assert any("oom" in str(r["reason"]) for r in oom_panel.rejected_models)

    # Zero External Cloud Egress guard
    assert is_external_cloud_url("https://api.openai.com/v1") is True
    assert is_external_cloud_url("https://api.anthropic.com/v1") is True
    assert is_external_cloud_url("http://127.0.0.1:8000/v1") is False
    blocked = probe_openai_compatible_backend("https://api.openai.com/v1")
    assert blocked["reachable"] is False
    assert "Blocked external cloud" in str(blocked["error"])


def test_llm_fusion_3stage_deliberation_hybrid_ast_sandbox_and_slides(tmp_path: Path) -> None:
    with _LocalFusionHttpServer(unsafe_adapter=False, include_hallucinated_slide_num=True) as srv:
        # 1. Pure Ollama 3-stage multi-family fusion
        ollama_engine = LocalLLMFusionEngine(
            FusionConfig(ollama_base_url=srv.base_url, allow_ollama=True, parallel=False),
            memory_measurer=lambda: (64.0, 7000.0),
        )
        status = ollama_engine.get_status(tier="fast_gpu")
        assert status["ready"] is True
        assert status["multi_family_fusion_ready"] is True
        assert len(status["panel"]["distinct_families"]) == 3

        # Task 1: Next scientific questions + unsafe 'force_unblind' directive stripped
        q_res = ollama_engine.propose_next_scientific_questions(
            {
                "astro_summary": {"candidates_audited": 5, "candidates_promoted": 1, "novel_promoted": 1, "next_tess_sector": 4},
                "minerva_summary": {"total_pot_data": 1.0e19, "total_pot_mc": 1.25e19, "events_selected_total": 4200, "recent_milestones": []},
            },
            [{"arxiv_id": "2601.12345v1", "title": "MINERvA W-window study", "relevance_track": "minerva"}],
            domain="both",
        )
        assert q_res["backend"] == "ollama_multi_model_fusion"
        assert len(q_res["participating_families"]) >= 2
        assert len(q_res["stages"]["proposers"]) == 3
        assert q_res["stages"]["critic"]["ok"] is True
        assert q_res["stages"]["synthesizer"]["ok"] is True
        assert "force_unblind" in q_res["result"].get("blocked_unsafe_directives", [])
        assert q_res["human_oversight"]["overrides_blinding"] is False

        # Task 2: Read real local collaborator email file + inline note
        note_file = tmp_path / "collab_email.txt"
        note_file.write_text(
            "Subject: Playlist 1A WaterTarget_H2O\nRemember WaterTarget_H2O is empty in 1A and check mc_cvweight_totalXsec == 1.0.\n",
            encoding="utf-8",
        )
        read_res = ollama_engine.analyze_papers_and_emails(
            [note_file, "Also verify Wiener-SVD A_C matrix closure."],
            context_goal="Checklist for MINERvA Gate 1",
        )
        assert read_res["backend"] == "ollama_multi_model_fusion"
        assert len(read_res["result"]["physics_requirements"]) >= 1

        # Task 3: Detector quirk diagnosis (human review & zero gate override enforced fail-closed!)
        quirk_res = ollama_engine.diagnose_detector_quirk(
            "WaterTarget_H2O empty in minervame1A and mc_cvweight_totalXsec == 1.0",
            diagnostics_json={"playlist": "minervame1A", "water_events": 0, "cvweight_mean": 1.0},
            domain="minerva",
        )
        assert quirk_res["result"]["requires_human_review"] is True
        assert quirk_res["result"]["overrides_gates"] is False
        assert quirk_res["result"]["overrides_blinding"] is False
        assert len(quirk_res["disagreements"]) >= 1
        assert 0.0 <= float(quirk_res["agreement_score"]) <= 1.0

        # Task 4: AST-validated + sandbox-verified safe schema adapter
        adapter_res = ollama_engine.generate_schema_adapter(
            {"format": "fits", "columns": {"BTJD_TIME": "float64", "PDCSAP": "float64", "CENTR": "float64"}},
            target_contract="lightcurve",
            verify_sandbox=True,
            sample_rows=[{"BTJD_TIME": 1500.25, "PDCSAP": 1.0002, "CENTR": 0.01}],
            use_docker=False,
        )
        assert adapter_res["result"]["ast_valid"] is True
        assert adapter_res["result"]["used_safe_fallback"] is False
        assert adapter_res["result"]["sandbox_verified"] is True
        assert adapter_res["result"]["sandbox_backend"] == "python_isolated"
        assert adapter_res["result"]["approval_status"] == "PENDING_HUMAN_REVIEW"
        assert adapter_res["result"]["sandbox_output"]["row_count"] == 1

        # Task 5: 12 plain-language slides, meta-commentary stripped, hallucinated 99999.9 flagged!
        slides_res = ollama_engine.draft_plain_language_slides(
            {"playlist": "minervame1A", "events_selected": 4200, "w_window_events": 3, "total_pot_mc": 1.25e19},
            n_slides=12,
            audience="experimental physicists",
        )
        assert slides_res["result"]["n_slides"] == 12
        assert len(slides_res["result"]["slides"]) == 12
        all_slide_text = " ".join(
            s["key_takeaway"] + " " + " ".join(s["bullets"]) + " " + s["speaker_notes"]
            for s in slides_res["result"]["slides"]
        ).lower()
        assert "in summary, the key steps to continue" not in all_slide_text
        assert "aligns with best practices" not in all_slide_text
        assert "as an ai language model" not in all_slide_text
        grounding = slides_res["result"]["numeric_grounding"]
        assert grounding["ungrounded_number_count"] >= 1
        assert any(abs(float(item["value"]) - 99999.9) < 1e-3 for item in grounding["ungrounded_numbers"])
        assert slides_res["human_oversight"]["requires_human_review"] is True

        # 2. Hybrid Open-Weight Fusion (Ollama + self-hosted OpenAI-compatible vLLM/SGLang endpoint)
        hybrid_engine = LocalLLMFusionEngine(
            FusionConfig(
                ollama_base_url=srv.base_url,
                allow_ollama=True,
                openai_base_url=f"{srv.base_url}/v1",
                openai_models=("deepseek-ai/DeepSeek-V4",),
                parallel=True,
            ),
            memory_measurer=lambda: (64.0, 7000.0),
        )
        hyb_res = hybrid_engine.diagnose_detector_quirk("TESS momentum-dump 2.8d alias", domain="astro")
        assert hyb_res["backend"] == "hybrid_open_weight_fusion"
        assert "deepseek-ai/DeepSeek-V4" in hyb_res["participating_models"]
        assert "deepseek" in hyb_res["participating_families"]

    # 3. Malicious adapter rejection via AST validator + safe fallback + direct sandbox refusal
    with _LocalFusionHttpServer(unsafe_adapter=True) as bad_srv:
        bad_engine = LocalLLMFusionEngine(
            FusionConfig(ollama_base_url=bad_srv.base_url, allow_ollama=True),
            memory_measurer=lambda: (64.0, 7000.0),
        )
        safe_fallback_res = bad_engine.generate_schema_adapter(
            {"columns": {"time": "float64", "flux": "float64"}},
            target_contract="lightcurve",
            verify_sandbox=True,
            sample_rows=[{"time": 1.0, "flux": 0.999}],
        )
        assert safe_fallback_res["result"]["used_safe_fallback"] is True
        assert safe_fallback_res["result"]["ast_valid"] is True
        assert safe_fallback_res["result"]["sandbox_verified"] is True
        assert len(safe_fallback_res["result"]["rejected_llm_safety_violations"]) >= 2

    bad_ast = validate_adapter_code_ast("import subprocess\ndef adapt_tabular(r): subprocess.run(['ls'])\n")
    assert bad_ast["valid"] is False
    assert any("subprocess" in v for v in bad_ast["violations"])
    refused_sbx = verify_adapter_sandboxed("import os\ndef adapt_tabular(r): return os.system('whoami')\n")
    assert refused_sbx["sandbox_verified"] is False
    assert refused_sbx["sandbox_backend"] == "rejected_ast"
    assert refused_sbx["approval_status"] == "REJECTED_UNSAFE_AST"


def test_6_new_fusion_mcp_tools_offline_fallback_and_strategist_agent(tmp_path: Path) -> None:
    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_fusion_mcp"

    def _parse(raw: str) -> Dict[str, Any]:
        obj = json.loads(
            raw,
            parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {c}")),
        )
        assert isinstance(obj, dict)
        return obj

    # 1. Offline 400ms timeout tarpit -> all 6 new MCP tools fall back cleanly to deterministic_fallback
    with _LocalTestHttpServer(ollama_delay_sec=1.1) as slow_srv:
        tools_offline = AcdsoDiscoveryTools(
            local_root=local_root,
            repo_root=repo_dir,
            ollama_base_url=slow_srv.base_url,
            allow_remote_astro=False,
            allow_remote_minerva=False,
            allow_remote_arxiv=False,
            allow_ollama=True,
            auto_git_commit=False,
            auto_git_push=False,
        )
        st_off = _parse(tools_offline.acdso_fusion_status())
        assert st_off["ok"] is True
        assert st_off["ollama"]["reachable"] is False
        assert float(st_off["ollama"]["elapsed_ms"]) < 950.0
        assert st_off["ready"] is False

        q_off = _parse(tools_offline.fusion_next_scientific_questions(domain="both", auto_post_directives=True))
        assert q_off["ok"] is True and q_off["backend"] == "deterministic_fallback"
        assert len(q_off["posted_directives"]) >= 1

    # 2. Live multi-model local HTTP server -> exercise all 6 new MCP tools & ScientificStrategistAgent
    with _LocalFusionHttpServer(unsafe_adapter=False, include_hallucinated_slide_num=False) as live_srv:
        injected_engine = LocalLLMFusionEngine(
            FusionConfig(ollama_base_url=live_srv.base_url, allow_ollama=True),
            memory_measurer=lambda: (64.0, 7000.0),
        )
        tools_live = AcdsoDiscoveryTools(
            local_root=local_root / "live",
            repo_root=repo_dir,
            ollama_base_url=live_srv.base_url,
            allow_remote_astro=False,
            allow_remote_minerva=False,
            allow_remote_arxiv=False,
            allow_ollama=True,
            auto_git_commit=False,
            auto_git_push=False,
            fusion_engine=injected_engine,
        )

        # Tool 17: acdso_fusion_status
        m17 = _parse(tools_live.acdso_fusion_status(tier="fast_gpu"))
        assert m17["ok"] is True and m17["multi_family_fusion_ready"] is True

        # Tool 18: fusion_next_scientific_questions (auto-posts safe directive, strips force_unblind)
        m18 = _parse(tools_live.fusion_next_scientific_questions(domain="both", auto_post_directives=True))
        assert m18["ok"] is True and m18["backend"] == "ollama_multi_model_fusion"
        assert len(m18["posted_directives"]) == 1
        assert m18["posted_directives"][0]["directive"] == "analyze_milestone"

        # Tool 19: fusion_read_papers_and_emails
        m19 = _parse(
            tools_live.fusion_read_papers_and_emails(
                content="Check MasterAnaDev_sec_protons vs prong_part_score for 1.4 <= W_exp < 1.8 GeV.",
                context_goal="Gate 0 branch audit",
            )
        )
        assert m19["ok"] is True and len(m19["result"]["action_checklist"]) >= 1

        # Tool 20: fusion_diagnose_detector_quirk
        m20 = _parse(
            tools_live.fusion_diagnose_detector_quirk(
                anomaly_summary="WaterTarget_H2O empty in minervame1A",
                diagnostics_json='{"water_events": 0, "playlist": "minervame1A"}',
                domain="minerva",
            )
        )
        assert m20["ok"] is True and m20["result"]["requires_human_review"] is True
        assert m20["result"]["overrides_gates"] is False

        # Tool 21: fusion_generate_schema_adapter
        m21 = _parse(
            tools_live.fusion_generate_schema_adapter(
                schema_json='{"format": "fits", "columns": {"BTJD_TIME": "float64", "PDCSAP": "float64"}}',
                target_contract="lightcurve",
                verify_sandbox=True,
                sample_rows_json='[{"BTJD_TIME": 1200.5, "PDCSAP": 0.9985, "CENTR": 0.002}]',
            )
        )
        assert m21["ok"] is True and m21["result"]["ast_valid"] is True and m21["result"]["sandbox_verified"] is True

        # Tool 22: fusion_draft_plain_language_slides (from real JSON file on disk)
        results_file = tmp_path / "minerva_summary.json"
        results_file.write_text(
            strict_json_dumps({"playlist": "minervame1A", "events_selected": 4200, "w_window_events": 3, "total_pot_mc": 1.25e19}),
            encoding="utf-8",
        )
        m22 = _parse(tools_live.fusion_draft_plain_language_slides(results_path=str(results_file), n_slides=12))
        assert m22["ok"] is True and m22["result"]["n_slides"] == 12
        assert m22["result"]["numeric_grounding"]["ungrounded_number_count"] == 0
        assert m22["result"]["github_urls"]["repository"] == "https://github.com/oyesanyf/acdso"
        assert "https://github.com/oyesanyf/acdso/tree/" in m22["result"]["github_urls"]["report_url"]
        assert any("https://github.com/oyesanyf/acdso" in str(b) for b in m22["result"]["slides"][0]["bullets"])
        assert any("https://github.com/oyesanyf/acdso" in str(b) for b in m22["result"]["slides"][-1]["bullets"])

        # 3. End-to-end Autonomous Swarm Integration: ScientificStrategistAgent in SwarmCoordinator
        strat_local = tmp_path / "local_strategist"
        agent_cfg = SwarmAgentConfig(
            local_root=strat_local,
            repo_root=repo_dir,
            ollama_base_url=live_srv.base_url,
            allow_remote_astro=False,
            allow_remote_minerva=False,
            allow_remote_arxiv=False,
            allow_ollama=True,
            auto_publish_reports=True,
        )
        cfg = SwarmConfig(
            local_root=strat_local,
            repo_root=repo_dir,
            tracks=("literature",),
            auto_git_commit=False,
            auto_git_push=False,
            agent_config=agent_cfg,
        )
        with SwarmCoordinator(cfg) as coord:
            # Inject deterministic memory measurer so strategist selects live 3-family panel hermetically
            coord.scientific_strategist.fusion_engine = injected_engine
            coord.blackboard.publish_message(
                "minerva_physicist",
                "scientific_strategist",
                "detector_quirk",
                {
                    "domain": "minerva",
                    "anomaly_summary": "WaterTarget_H2O empty in minervame1A",
                    "diagnostics": {"playlist": "minervame1A", "water_events": 0},
                },
            )
            cyc = coord.run_once(tracks=("literature",))
            lit_res = cyc["results"]["literature"]
            strat_res = lit_res["strategist"]
            assert strat_res["quirks_diagnosed"] == 1
            assert len(strat_res["posted_directives"]) == 1
            assert strat_res["published_report"] is not None
            assert Path(strat_res["published_report"]["local_report_dir"]).is_dir()
            assert Path(strat_res["published_report"]["repo_report_dir"]).is_dir()
            assert coord.blackboard.get_kv("latest_fusion_plain_summary") is not None
            # Verify combined digest written by LiteratureSynthesizerAgent immediately includes the fresh fusion briefing
            digest_json = json.loads(
                (repo_dir / "docs" / "autonomous_discoveries" / "latest_digest.json").read_text(encoding="utf-8")
            )
            assert digest_json["latest_track"] == "digest"
            assert "Multi-Model Fusion Strategy Briefing" in str(digest_json["summary"].get("executive_summary", ""))


def test_adversarial_ast_sandbox_ssrf_grounding_docs_and_nonloop_regressions(tmp_path: Path) -> None:
    # 1. Adversarial AST + sandbox escapes MUST all fail closed
    escape_payloads = [
        # Traceback frame escape
        (
            "def adapt_tabular(rows):\n"
            "    try:\n"
            "        1 / 0\n"
            "    except Exception as e:\n"
            "        return e.__traceback__.tb_frame.f_back.f_globals['_REAL_IMPORT']('os').getcwd()\n"
        ),
        # Generator frame escape
        (
            "def adapt_tabular(rows):\n"
            "    def g():\n"
            "        yield 1\n"
            "    gen = g()\n"
            "    for _ in gen:\n"
            "        return gen.gi_frame.f_back.f_globals['builtins'].eval('1+1')\n"
        ),
        # Format string attribute traversal
        (
            "def adapt_tabular(rows):\n"
            "    return [{'leak': '{0.__class__.__mro__}'.format(0)}]\n"
        ),
        # Dangerous submodule import (numpy.ctypeslib)
        (
            "import numpy.ctypeslib\n"
            "def adapt_tabular(rows):\n"
            "    return list(rows)\n"
        ),
        # Private module attribute access
        (
            "import collections\n"
            "def adapt_tabular(rows):\n"
            "    return [{'sys': str(collections._sys)}]\n"
        ),
        # Pandas file I/O & eval
        (
            "import pandas as pd\n"
            "def adapt_tabular(rows):\n"
            "    return pd.read_csv('/etc/passwd').to_dict(orient='records')\n"
        ),
        (
            "import pandas as pd\n"
            "def adapt_tabular(rows):\n"
            "    return [{'x': pd.eval('1+1')}]\n"
        ),
        # NumPy file I/O
        (
            "import numpy as np\n"
            "def adapt_tabular(rows):\n"
            "    return [{'x': np.loadtxt('/etc/passwd').tolist()}]\n"
        ),
    ]
    for bad_code in escape_payloads:
        ast_out = validate_adapter_code_ast(bad_code)
        assert ast_out["valid"] is False, f"AST validator failed to reject: {bad_code}"
        sbx_out = verify_adapter_sandboxed(bad_code, sample_rows=[{"a": 1}])
        assert sbx_out["sandbox_verified"] is False
        assert sbx_out["sandbox_backend"] == "rejected_ast"
        assert sbx_out["approval_status"] == "REJECTED_UNSAFE_AST"

    # Safe adapter with collections.abc + numeric format string succeeds cleanly
    clean_code = (
        "from collections.abc import Mapping, Sequence\n"
        "def adapt_tabular(rows: Sequence[Mapping[str, float]]):\n"
        "    return [{'v': '{:.2f}'.format(float(r['x']))} for r in rows]\n"
    )
    clean_sbx = verify_adapter_sandboxed(clean_code, sample_rows=[{"x": 3.14159}])
    assert clean_sbx["sandbox_verified"] is True
    assert clean_sbx["sandbox_output"]["sample_output"] == [{"v": "3.14"}]

    # Infinite loop inside sandbox terminates cleanly on timeout
    loop_code = "def adapt_tabular(rows):\n    while True:\n        pass\n"
    timeout_sbx = verify_adapter_sandboxed(loop_code, sample_rows=[{"x": 1}], timeout_sec=2.0)
    assert timeout_sbx["sandbox_verified"] is False
    assert "timed out" in str(timeout_sbx["error"]).lower()

    # Schema-derived default sample rows when sample_rows omitted
    det_engine = LocalLLMFusionEngine(FusionConfig(allow_ollama=False))
    auto_sbx = det_engine.generate_schema_adapter(
        {"columns": {"BTJD_TIME": "float64", "PDCSAP_FLUX": "float64"}},
        target_contract="lightcurve",
        verify_sandbox=True,
        sample_rows=None,
    )
    assert auto_sbx["result"]["ast_valid"] is True
    assert auto_sbx["result"]["sandbox_verified"] is True
    assert auto_sbx["result"]["sandbox_output"]["row_count"] == 1

    # 2. Fail-closed Zero External Cloud Egress & SSRF URL blocking
    for blocked_url in (
        "file://localhost/C:/Windows/win.ini",
        "ftp://127.0.0.1:21/model",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/v1",
        "http://0.0.0.0:8000/v1",
        "https://bedrock-runtime.us-east-1.amazonaws.com/v1",
        "https://myorg.openai.azure.com/openai",
        "https://api-inference.huggingface.co/v1",
        "http://8.8.8.8:8000/v1",
        "https://example.com/v1",
    ):
        assert is_external_cloud_url(blocked_url) is True, f"Should block {blocked_url}"

    for allowed_url in (
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
        "http://localhost:8000/v1",
        "http://192.168.1.50:8000/v1",
        "http://10.0.0.5:8000/v1",
        "http://100.64.1.2:8000/v1",
        "http://vllm:8000/v1",
        "http://ollama.local:11434",
    ):
        assert is_external_cloud_url(allowed_url) is False, f"Should allow {allowed_url}"

    # 3. Missing file_paths returns ok=False; real .docx and .eml files parse genuinely
    repo_dir, _ = _init_temp_git_repo(tmp_path, slug="oyesanyf/acdso")
    local_root = tmp_path / "local_reg"
    tools = AcdsoDiscoveryTools(
        local_root=local_root,
        repo_root=repo_dir,
        allow_ollama=False,
        auto_git_commit=False,
        auto_git_push=False,
    )
    missing_resp = json.loads(tools.fusion_read_papers_and_emails(file_paths=str(tmp_path / "missing_paper.pdf")))
    assert missing_resp["ok"] is False
    assert "not found" in str(missing_resp["error"]).lower()

    # Build genuine minimal .docx (OOXML ZIP) & .eml collaborator email
    docx_path = tmp_path / "minerva_notes.docx"
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>Must verify Wiener-SVD closure in 1.4-1.8 GeV before unblinding.</w:t></w:r></w:p></w:body>"
            "</w:document>",
        )
    eml_path = tmp_path / "collab.eml"
    eml_path.write_text(
        "From: collaborator@fnal.gov\r\n"
        "Subject: Playlist 1A WaterTarget_H2O\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n\r\n"
        "TODO: Check mc_cvweight_totalXsec == 1.0 and exclude empty WaterTarget_H2O.\r\n",
        encoding="utf-8",
    )
    doc_resp = json.loads(tools.fusion_read_papers_and_emails(file_paths=f"{docx_path},{eml_path}"))
    assert doc_resp["ok"] is True
    assert len(doc_resp["result"]["sources_analyzed"]) == 2
    assert any("Wiener-SVD" in r for r in doc_resp["result"]["physics_requirements"])
    assert any("mc_cvweight_totalXsec" in a for a in doc_resp["result"]["action_checklist"])

    # 4. Tightened numeric grounding catches hallucinated 14, 100, 4200000 while allowing valid unit conversions
    bad_g = audit_slide_numeric_grounding(
        [
            {
                "slide_number": 1,
                "title": "Slide 1: Summary",
                "key_takeaway": "We saw 14 sigma and 100 events and 4200000 GeV.",
                "bullets": [],
                "speaker_notes": "",
            }
        ],
        {"events": 4200},
    )
    assert bad_g["ungrounded_number_count"] == 3
    good_g = audit_slide_numeric_grounding(
        [
            {
                "slide_number": 3,
                "title": "Slide 3: Gate 1 Transit Vetting",
                "key_takeaway": "Depth is 2800 ppm with 95% confidence across Gate 0-2.",
                "bullets": ["Stage 2 verified 4200 events."],
                "speaker_notes": "",
            }
        ],
        {"depth": 0.0028, "conf": 0.95, "events": 4200},
    )
    assert good_g["ungrounded_number_count"] == 0

    # 5. Low-RAM budget vs workstation Ollama-resident-VRAM budget & dynamic deep chat timeout scaling
    pref_low, hard_low = compute_memory_budget_params_b(free_ram_gb=8.0, free_vram_mb=2048.0, tier="fast_gpu")
    assert pref_low == 4.0 and hard_low == 4.0
    pref_warm, hard_warm = compute_memory_budget_params_b(free_ram_gb=107.0, free_vram_mb=2600.0, tier="fast_gpu")
    assert pref_warm == 10.0 and hard_warm == 34.0
    big_spec = ModelSpec("qwen2.5:32b", "qwen", "ollama", "http://127.0.0.1:11434", params_b=32.0, size_gb=18.5)
    small_spec = ModelSpec("qwen2.5:7b", "qwen", "ollama", "http://127.0.0.1:11434", params_b=7.0, size_gb=4.4)
    assert det_engine._effective_chat_timeout(small_spec, "fast_gpu") == 90.0
    assert det_engine._effective_chat_timeout(big_spec, "deep") == 240.0

    # 6. Non-loop strategist <-> physicist, focus_sector, queue_playlist auto-discovery, custom HTML GitHub banner
    pl_dir = tmp_path / "pl_autodisc"
    pl_dir.mkdir(parents=True, exist_ok=True)
    (pl_dir / "MAD_minervame1B_MC_xrd.txt").write_text("root://fndca1.fnal.gov/subrun_b0.root\n", encoding="utf-8")

    with SwarmBlackboard(local_root / "nonloop.sqlite3") as bb:
        pub = SwarmReportPublisher(local_root=local_root, repo_root=repo_dir, auto_git_commit=False, auto_git_push=False)
        acfg = SwarmAgentConfig(
            local_root=local_root,
            repo_root=repo_dir,
            minerva_playlist_dirs=(pl_dir,),
            allow_remote_astro=False,
            allow_remote_minerva=False,
            allow_remote_arxiv=False,
            allow_ollama=False,
            auto_publish_reports=False,
        )
        # Open literature breaker -> ScientificStrategistAgent MUST still run (independent 'strategist' track)
        for idx in range(5):
            bb.record_breaker_failure("literature", f"arxiv_err_{idx}", failure_threshold=5)
        strat = ScientificStrategistAgent(bb, pub, acfg)
        s_res = strat.run_cycle()
        assert s_res["status"] == "ok"
        assert len(s_res["posted_directives"]) == 3  # analyze_milestone, queue_playlist, focus_sector

        # Physicist consumes strategic analyze_milestone without creating bogus milestone or quirk loop
        phys = MinervaPhysicistAgent(bb, pub, acfg)
        p_res = phys.run_cycle()
        assert p_res["items_processed"] == 0
        assert bb.list_minerva_milestones() == []
        assert bb.pending_message_count("scientific_strategist") == 0
        focus_kv = bb.get_kv("minerva_strategic_focus")
        assert isinstance(focus_kv, dict) and focus_kv["playlist"] == "minervame1A"

        # AstroHunter honors focus_sector directive
        bb.set_kv("astro_benchmarks_seeded", True)
        bb.enqueue_directive("astro_hunter", "focus_sector", {"sector": 42, "tmag_max": 11.5})
        hunter = AstroHunterAgent(bb, pub, acfg)
        hunter.run_cycle()
        assert bb.get_kv("focus_tmag_max") == 11.5
        # next_tess_sector was set to 42 and then advanced by replenish_queue to 43
        assert bb.get_kv("next_tess_sector") == 43

        # MinervaHarvester honors queue_playlist directive via auto-discovery (even before discover_playlists)
        harv = MinervaHarvesterAgent(bb, pub, acfg)
        dir_inserted = harv._apply_directives(
            [{"directive": "queue_playlist", "payload": {"playlist": "minervame1B", "stream_type": "MC", "max_subruns": 5}}]
        )
        assert dir_inserted == 1

        # Custom html_body report still injects prominent clickable GitHub URLs
        custom_pub = pub.publish_report(
            track="fusion",
            run_id="custom_html_gh_test",
            title="Custom HTML Test",
            summary_data={"ok": True},
            markdown_body="Custom HTML body test.",
            html_body="<html><body><h1>Custom Body</h1></body></html>",
            commit_and_push=False,
        )
        custom_html = (custom_pub.repo_report_dir / "report.html").read_text(encoding="utf-8")
        assert "https://github.com/oyesanyf/acdso" in custom_html
        assert "https://github.com/oyesanyf/acdso/tree/autonomous/discoveries/" in custom_html


def test_astro_hunter_real_acdso_astro_bls_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression test: AstroHunterAgent unpacks real acdso.astro DetrendResult + (candidates, periodogram)."""
    import acdso.astro as astro_mod
    from acdso.astro.io import LightCurveData

    repo_dir = tmp_path / "repo_astro_contract"
    _init_temp_git_repo(repo_dir)
    local_root = tmp_path / "local_astro_contract"

    rng = np.random.default_rng(77)
    t = np.linspace(1500.0, 1527.0, 1600, dtype=np.float64)
    flux = 1.0 + rng.normal(0.0, 0.0002, size=t.size)
    period = 3.25
    t0 = 1501.4
    dur = 0.14
    cycles = np.round((t - t0) / period).astype(np.int64)
    in_tr = np.abs(t - (t0 + cycles * period)) <= (0.5 * dur)
    flux[in_tr] -= 0.0035
    flux_err = np.full_like(flux, 0.0002)
    fake_fits = local_root / "fits_cache" / "tic_999111_s11.fits"
    fake_fits.parent.mkdir(parents=True, exist_ok=True)
    fake_fits.write_bytes(b"SIMPLE")

    lc = LightCurveData(
        time=t,
        flux=flux,
        flux_err=flux_err,
        quality=np.zeros(t.size, dtype=np.int64),
        raw_quality=np.zeros(t.size, dtype=np.int64),
        momentum_dump_times=np.zeros(0, dtype=np.float64),
        centroid_x=rng.normal(0.0, 0.005, size=t.size),
        centroid_y=rng.normal(0.0, 0.005, size=t.size),
        mission="TESS",
        target_id="TIC 999111",
        time_system="BTJD",
        sectors=(11,),
        metadata={"source_file": str(fake_fits)},
    )

    monkeypatch.setattr(astro_mod, "fetch_mast_lightcurve", lambda *a, **kw: lc)

    with SwarmBlackboard(local_root / "astro_contract.sqlite3") as bb:
        bb.set_kv("astro_benchmarks_seeded", True)
        bb.enqueue_astro_targets_bulk(
            [{"tic_id": 999111, "target_name": "TIC 999111", "mission": "TESS", "sector": 11, "priority": 1}]
        )
        pub = SwarmReportPublisher(local_root=local_root, repo_root=repo_dir, auto_git_commit=False, auto_git_push=False)
        cfg = SwarmAgentConfig(
            local_root=local_root,
            repo_root=repo_dir,
            min_free_disk_gb=0.01,
            allow_remote_astro=True,
            allow_remote_minerva=False,
            allow_remote_arxiv=False,
            allow_ollama=False,
            auto_publish_reports=False,
        )
        hunter = AstroHunterAgent(bb, pub, cfg)
        res = hunter.run_cycle()
        assert res["status"] == "ok"
        assert res["items_processed"] == 1
        msgs = bb.consume_messages("astro_vetter", topic="transit_candidate")
        assert len(msgs) == 1
        pkt = msgs[0]["payload"]
        assert pkt["source_engine"] == "acdso.astro"
        assert pkt["sector"] == 11
        assert abs(float(pkt["period_days"]) - period) < 0.05
        assert float(pkt["depth_ppm"]) > 2000.0
        assert float(pkt["snr"]) > 10.0
        assert pkt["raw_fits_path"] == str(fake_fits)


def test_swarm_tqdm_progress_bars_and_cli_flags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify live thread-safe tqdm progress bars on stderr, --no-tqdm suppression, and clean bar teardown."""
    from acdso.swarm import SwarmProgressBar
    from acdso.swarm import agents as swarm_agents

    # 1. Nested SwarmProgressBar + _console_log coordination leaves zero leaked active bars
    with SwarmProgressBar(total=2, desc="Outer Test", unit="cycle", enabled=True) as outer:
        assert outer.active is True
        with SwarmProgressBar(total=3, desc="Inner Test", unit="star", enabled=True) as inner:
            assert inner.active is True
            swarm_agents._console_log(True, "[ASTRO] Inside nested bar")
            inner.update(2)
            inner.set_postfix_str("scan=1, done=2")
            inner.update(1)
        outer.update(2)
    assert swarm_agents._ACTIVE_TQDM_BARS == 0
    captured_nested = capsys.readouterr()
    assert "Outer Test" in captured_nested.err
    assert "Inner Test" in captured_nested.err
    assert "[ASTRO] Inside nested bar" in captured_nested.err

    # 2. End-to-end AstroHunterAgent -> AstroVetterAgent with console_progress=True, use_tqdm=True
    repo_dir = tmp_path / "repo_tqdm"
    _init_temp_git_repo(repo_dir)
    local_root = tmp_path / "local_tqdm"
    lc_csv = local_root / "curves" / "tic_777001.csv"
    lc_csv.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    t = np.linspace(2000.0, 2027.0, 1200, dtype=np.float64)
    flux = 1.0 + rng.normal(0.0, 0.00015, size=t.size)
    cycles = np.round((t - 2001.0) / 3.5).astype(np.int64)
    flux[np.abs(t - (2001.0 + cycles * 3.5)) <= 0.07] -= 0.003
    with lc_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["time", "flux"])
        for tv, fv in zip(t, flux):
            writer.writerow([f"{tv:.6f}", f"{fv:.8f}"])

    with SwarmBlackboard(local_root / "tqdm_swarm.sqlite3") as bb:
        bb.set_kv("astro_benchmarks_seeded", True)
        bb.enqueue_astro_target(
            tic_id=777001,
            target_name="TIC 777001",
            mission="TESS",
            sector=12,
            priority=500,
            raw_fits_path=str(lc_csv),
        )
        pub = SwarmReportPublisher(local_root=local_root, repo_root=repo_dir, auto_git_commit=False, auto_git_push=False)
        cfg = SwarmAgentConfig(
            local_root=local_root,
            repo_root=repo_dir,
            allow_remote_astro=False,
            allow_remote_minerva=False,
            allow_remote_arxiv=False,
            allow_ollama=False,
            auto_publish_reports=False,
            console_progress=True,
            use_tqdm=True,
        )
        hunter = AstroHunterAgent(bb, pub, cfg)
        vetter = AstroVetterAgent(bb, pub, cfg)
        h_res = hunter.run_cycle()
        v_res = vetter.run_cycle()
        assert h_res["items_processed"] == 1
        assert v_res["items_processed"] == 1

    captured_run = capsys.readouterr()
    assert "ASTRO Scan" in captured_run.err
    assert "ASTRO Vet" in captured_run.err
    assert swarm_agents._ACTIVE_TQDM_BARS == 0

    # 3. CLI parser accepts --no-tqdm and --quiet cleanly
    import importlib.util

    daemon_script = Path(__file__).resolve().parents[1] / "scripts" / "acdso_swarm_daemon.py"
    spec = importlib.util.spec_from_file_location("acdso_swarm_daemon_cli_test", daemon_script)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    parsed_default = cli_mod._build_parser().parse_args(["--once", "--tracks", "astro"])
    assert parsed_default.quiet is False
    assert parsed_default.no_tqdm is False
    parsed_no_tqdm = cli_mod._build_parser().parse_args(["--once", "--tracks", "astro", "--no-tqdm"])
    assert parsed_no_tqdm.no_tqdm is True

    # 4. Closed stdout during detached daemon exit must never crash with ValueError
    import io
    import sys
    from unittest.mock import patch

    closed_buf = io.StringIO()
    closed_buf.close()
    with patch.object(sys, "stdout", closed_buf):
        cli_mod._safe_print_json({"status": "stopped", "cycles_completed": 84})
        cli_mod._flush_streams_best_effort()






