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
