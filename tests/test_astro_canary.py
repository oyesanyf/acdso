"""Tests for ACDSO's quarantined Periodic Synthetic Canary Calibration Suite."""

from __future__ import annotations

import json
import time
from pathlib import Path

from acdso.astro.canary import (
    CALIBRATION_KIND,
    DEFAULT_CANARY_SPECS,
    run_synthetic_canary_calibration,
)
from acdso.swarm.agents import SwarmAgentConfig, SwarmSentinelAgent
from acdso.swarm.blackboard import SwarmBlackboard


def test_synthetic_canary_calibration_promotes_positives_and_rejects_all_negatives() -> None:
    report = run_synthetic_canary_calibration(seed=42, max_workers=4)

    assert report["calibration_kind"] == CALIBRATION_KIND
    assert report["quarantined_from_real_discoveries"] is True
    assert report["total_cases"] == len(DEFAULT_CANARY_SPECS) == 8
    assert report["positive_total"] == 3
    assert report["negative_total"] == 5

    by_id = {c["case_id"]: c for c in report["cases"]}
    for cid in ("pos_warm_super_earth", "pos_warm_mini_neptune", "pos_shallow_usp_rocky"):
        c = by_id[cid]
        assert c["actual_promoted"] is True, f"Positive canary {cid} failed: {c}"
        assert c["period_recovered_ok"] is True, f"Positive canary {cid} period drift: {c}"
        assert c["case_passed"] is True, f"Positive canary {cid} did not pass: {c}"

    for cid in (
        "neg_v_shaped_grazing_eb",
        "neg_odd_even_eb",
        "neg_secondary_eclipse_eb",
        "neg_centroid_neb_shift",
        "neg_momentum_dump_glitch",
    ):
        c = by_id[cid]
        assert c["actual_promoted"] is False, f"Negative canary {cid} falsely promoted: {c}"
        assert c["case_passed"] is True, f"Negative canary {cid} wrong rejection reason: {c}"

    assert report["true_positive_rate"] == 1.0
    assert report["false_positive_rate"] == 0.0
    assert report["all_passed"] is True
    assert report["status"] == "PASS"


def test_sentinel_periodic_canary_runs_quarantined_and_throttles_by_interval(tmp_path: Path) -> None:
    local_root = tmp_path / "swarm_canary_root"
    local_root.mkdir(parents=True, exist_ok=True)
    bb_path = local_root / "swarm_blackboard.sqlite3"

    cfg = SwarmAgentConfig(
        local_root=local_root,
        enable_periodic_canary=True,
        canary_interval_sec=3600.0,
        canary_initial_delay_sec=0.0,
        astro_workers=4,
        console_progress=False,
    )

    with SwarmBlackboard(bb_path) as bb:
        sentinel = SwarmSentinelAgent(bb, None, cfg)

        # 1st cycle: due immediately -> runs quarantined canary calibration
        r1 = sentinel.run_cycle()
        assert r1["status"] == "ok"
        assert r1["canary"] is not None
        assert r1["canary"]["all_passed"] is True
        assert r1["canary"]["calibration_kind"] == CALIBRATION_KIND
        assert Path(r1["canary"]["report_path"]).is_file()

        # Strictly quarantined: zero synthetic records ever written into real astro_candidates!
        assert bb.list_planet_candidates(limit=50) == []
        stored = bb.get_kv("sentinel_canary_status")
        assert isinstance(stored, dict) and stored["all_passed"] is True
        hist = bb.get_kv("sentinel_canary_history")
        assert isinstance(hist, list) and len(hist) == 1

        # 2nd immediate cycle: within canary_interval_sec -> skipped (throttled)
        r2 = sentinel.run_cycle()
        assert r2["status"] == "ok"
        assert r2["canary"] is None

        # Forced via directive: runs immediately with rotated seed
        bb.enqueue_directive("swarm_sentinel", "run_canary", {"source": "test"})
        r3 = sentinel.run_cycle()
        assert r3["status"] == "ok"
        assert r3["canary"] is not None
        assert r3["canary"]["all_passed"] is True
        assert r3["canary"]["seed"] != r1["canary"]["seed"]
        assert bb.list_planet_candidates(limit=50) == []


def test_webui_canary_endpoint_and_status_payload(tmp_path: Path, monkeypatch) -> None:
    from acdso.webui import create_app

    swarm_root = tmp_path / "webui_canary_root"
    swarm_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ACDSO_SWARM_ROOT", str(swarm_root))

    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    html = client.get("/").get_data(as_text=True)
    assert 'id="swarmCanaryBadge"' in html
    assert 'id="swarmRunCanaryBtn"' in html

    # Launch canary via WebUI endpoint and wait for completion
    resp = client.post("/api/astro/canary/run", json={"seed": 42, "workers": 4, "local_root": str(swarm_root)})
    assert resp.status_code == 200, resp.get_data(as_text=True)
    jid = resp.get_json()["job_id"]

    deadline = time.monotonic() + 60.0
    final = None
    while time.monotonic() < deadline:
        jr = client.get(f"/api/job/{jid}").get_json()
        if jr["status"] in ("finished", "failed", "cancelled"):
            final = jr
            break
        time.sleep(0.25)

    assert final is not None
    assert final["status"] == "finished", final
    assert final["returncode"] == 0

    # /api/swarm/status exposes quarantined canary report while real candidates stay empty
    st = client.get(f"/api/swarm/status?local_root={swarm_root}").get_json()
    assert st["ok"] is True
    assert st["canary"]["all_passed"] is True
    assert st["canary"]["passed_cases"] == 8
    assert st["blackboard"]["astro_summary"]["candidates_audited"] == 0
    assert json.loads((Path(st["canary"]["report_path"])).read_text(encoding="utf-8"))["all_passed"] is True

    # Focus sector directive supports 2026+ TESS sectors up to 150 (not clamped at 99)
    assert 'id="focusSectorMax" min="1" max="150"' in html
    assert 'id="swarmControlStatePill"' in html
    assert 'id="swarmActionStatus"' in html
    assert 'id="swarmAutoCalibrateBtn"' in html
    assert isinstance(st.get("compute_profile"), dict)
    assert 1 <= int(st["compute_profile"]["recommended_astro_workers"]) <= 8
    assert 1 <= int(st["compute_profile"]["recommended_astro_batch"]) <= 16
    focus_resp = client.post(
        "/api/swarm/directive",
        json={
            "local_root": str(swarm_root),
            "target_agent": "astro_hunter",
            "directive": "focus_sector",
            "payload": {"sector_min": 100, "sector_max": 120, "sector": 104},
        },
    )
    assert focus_resp.status_code == 200
    applied = focus_resp.get_json()["applied"]
    assert applied["focus_sector_min"] == 100
    assert applied["focus_sector_max"] == 120
    assert applied["next_tess_sector"] == 104


def test_calibrate_swarm_compute_defaults_scales_by_free_ram_and_cpus() -> None:
    from acdso.swarm.coordinator import calibrate_swarm_compute_defaults

    hi = calibrate_swarm_compute_defaults(free_ram_gb=180.0, total_ram_gb=220.0, cpu_count=24)
    assert hi["tier"] == "workstation_high_ram"
    assert hi["recommended_astro_batch"] == 6
    assert hi["recommended_astro_workers"] == 6
    assert hi["max_safe_workers"] == 8

    mid = calibrate_swarm_compute_defaults(free_ram_gb=24.0, total_ram_gb=32.0, cpu_count=8)
    assert mid["tier"] == "desktop_standard"
    assert mid["recommended_astro_batch"] == 4
    assert mid["recommended_astro_workers"] == 4

    lap = calibrate_swarm_compute_defaults(free_ram_gb=10.0, total_ram_gb=16.0, cpu_count=4)
    assert lap["tier"] == "laptop_balanced"
    assert lap["recommended_astro_batch"] == 2
    assert lap["recommended_astro_workers"] == 2

    low = calibrate_swarm_compute_defaults(free_ram_gb=4.0, total_ram_gb=8.0, cpu_count=4)
    assert low["tier"] == "low_memory_safe"
    assert low["recommended_astro_batch"] == 1
    assert low["recommended_astro_workers"] == 1


def test_canary_passes_overnight_edge_seeds_178_and_212() -> None:
    for seed in (178, 212):
        rep = run_synthetic_canary_calibration(seed=seed, max_workers=4)
        assert rep["all_passed"] is True, f"Seed {seed} failed: {rep['failed_case_ids']}"
        assert rep["true_positive_rate"] == 1.0
        assert rep["false_positive_rate"] == 0.0


def test_write_daemon_state_retries_transient_winerror5_lock(tmp_path: Path, monkeypatch) -> None:
    import os
    from acdso.swarm import coordinator as coord_mod

    real_replace = os.replace
    attempts = {"count": 0}

    def flaky_replace(src, dst):
        attempts["count"] += 1
        if attempts["count"] <= 3:
            raise PermissionError(13, "Access is denied", str(dst))
        return real_replace(src, dst)

    monkeypatch.setattr(coord_mod.os, "replace", flaky_replace)
    coord_mod._write_daemon_state(tmp_path, {"status": "running", "pid": 12345, "cycles_completed": 86})

    assert attempts["count"] == 4
    saved = json.loads((tmp_path / "daemon_state.json").read_text(encoding="utf-8"))
    assert saved["status"] == "running"
    assert saved["cycles_completed"] == 86
    assert list(tmp_path.glob("*.tmp")) == []


def test_astro_only_run_forever_never_hijacked_by_pending_strategist_messages(tmp_path: Path) -> None:
    from acdso.swarm.agents import SwarmAgentConfig
    from acdso.swarm.coordinator import SwarmConfig, SwarmCoordinator

    bb = SwarmBlackboard(tmp_path / "no_hijack.sqlite3")
    try:
        bb.publish_message("astro_vetter", "scientific_strategist", "detector_quirk", {"tic_id": 1})
        cfg = SwarmConfig(
            local_root=tmp_path,
            repo_root=tmp_path,
            tracks=("astro",),
            keep_awake=False,
            auto_git_commit=False,
            auto_git_push=False,
            agent_config=SwarmAgentConfig(
                local_root=tmp_path,
                repo_root=tmp_path,
                allow_remote_astro=False,
                allow_remote_minerva=False,
                allow_remote_arxiv=False,
                allow_ollama=False,
                auto_publish_reports=False,
                enable_periodic_canary=False,
            ),
        )
        coord = SwarmCoordinator(cfg, blackboard=bb)
        called = {"strategist": False}

        def fail_if_called():
            called["strategist"] = True
            raise AssertionError("strategist must not run during astro-only run_forever")

        coord.scientific_strategist.run_cycle = fail_if_called  # type: ignore[method-assign]
        coord.astro_hunter.run_cycle = lambda: {"items_processed": 0, "needs_backoff": False}  # type: ignore[method-assign]
        coord.astro_vetter.run_cycle = lambda: {"items_processed": 0, "needs_backoff": False}  # type: ignore[method-assign]
        res = coord.run_forever(max_cycles=1)
        assert res["cycles_completed"] == 1
        assert called["strategist"] is False
    finally:
        bb.close()


def test_fail_closed_vetter_blocks_eb_depth_missing_tpf_missing_inj_and_high_ruwe() -> None:
    from acdso.swarm.agents import vet_transit_candidate_fail_closed

    base = {
        "period_days": 14.65,
        "duration_days": 0.16,
        "depth_ppm": 1200.0,
        "snr": 15.0,
        "sde": 10.5,
        "n_transits": 6,
        "odd_even_sigma": 0.6,
        "secondary_snr": 1.1,
        "secondary_depth_ppm": 120.0,
        "centroid_sigma": 0.5,
        "stellar_radius_rsun": 0.9,
        "gaia_ruwe": 1.05,
        "tpf_centroid_sigma": 0.8,
        "gate2_injection_passed": True,
        "deep_vetting_enabled": True,
    }
    assert vet_transit_candidate_fail_closed(base)["promoted"] is True

    # 1. 104,433 ppm eclipsing binary (like TIC 321545682) MUST fail Gate 0 & Gate 1
    eb_104k = dict(base, depth_ppm=104433.0, stellar_radius_rsun=None)
    v_eb = vet_transit_candidate_fail_closed(eb_104k)
    assert v_eb["promoted"] is False
    assert "gate0:depth_outside_planetary_bounds" in v_eb["failure_reasons"]
    assert "gate1:deep_transit_unverified_stellar_radius" in v_eb["failure_reasons"]

    # 2. Missing TPF centroid (like timed-out TIC 379163992) MUST fail Gate 2 closed
    no_tpf = dict(base, tpf_centroid_sigma=None)
    v_tpf = vet_transit_candidate_fail_closed(no_tpf)
    assert v_tpf["promoted"] is False
    assert "gate2:tpf_difference_image_missing" in v_tpf["failure_reasons"]

    # 3. TPF sigma >= 3.0 MUST fail Gate 2 even if off-target bool wasn't set
    bad_tpf = dict(base, tpf_centroid_sigma=4.2, tpf_off_target_centroid_flag=False)
    v_bad_tpf = vet_transit_candidate_fail_closed(bad_tpf)
    assert v_bad_tpf["promoted"] is False
    assert "gate2:tpf_difference_image_off_target_neb" in v_bad_tpf["failure_reasons"]

    # 4. Missing Gate 2 injection-recovery (e.g. skipped after timeout) MUST fail Gate 2 closed
    no_inj = dict(base, gate2_injection_passed=None)
    v_inj = vet_transit_candidate_fail_closed(no_inj)
    assert v_inj["promoted"] is False
    assert "gate2:injection_recovery_missing" in v_inj["failure_reasons"]

    # 5. Severe Gaia RUWE astrometric binary (> 2.5) MUST fail Gate 1 closed
    hi_ruwe = dict(base, gaia_ruwe=3.4)
    v_ruwe = vet_transit_candidate_fail_closed(hi_ruwe)
    assert v_ruwe["promoted"] is False
    assert "gate1:gaia_ruwe_astrometric_binary" in v_ruwe["failure_reasons"]
