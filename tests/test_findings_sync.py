"""Tests for multi-computer SQLite persistence, cleaning, deduplication & GitHub sync."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

from acdso.swarm.blackboard import SwarmBlackboard
from acdso.swarm.findings_sync import (
    AUDITED_TICS_JSON_NAME,
    FINDINGS_CATALOG_JSON_NAME,
    FINDINGS_CATALOG_MD_NAME,
    NODES_SUBDIR_NAME,
    clean_and_dedupe_blackboard,
    merge_multi_node_shards,
    sync_findings_with_github,
)
from acdso.swarm.publisher import REPO_DOCS_REL


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return proc.stdout.strip()


def _make_verified_packet(
    tic_id: int,
    *,
    period_days: float = 11.4,
    depth_ppm: float = 850.0,
    snr: float = 18.5,
    tpf_sigma: float | None = 0.65,
    gate2_inj: bool | None = True,
    sectors: list[int] | None = None,
    ruwe: float = 1.02,
    rstar: float | None = 0.92,
) -> Dict[str, Any]:
    return {
        "tic_id": tic_id,
        "target_name": f"TIC {tic_id}",
        "sector": (sectors[0] if sectors else 72),
        "sectors_stitched": sectors or [72, 73],
        "period_days": period_days,
        "t0_btjd": 3200.5,
        "duration_days": 0.14,
        "depth_ppm": depth_ppm,
        "snr": snr,
        "spn": snr,
        "sde": 11.2,
        "n_transits": 5,
        "odd_even_sigma": 0.4,
        "secondary_snr": 1.1,
        "secondary_depth_ppm": 90.0,
        "centroid_sigma": 0.5,
        "tpf_centroid_sigma": tpf_sigma,
        "tpf_centroid_arcsec": (1.2 if tpf_sigma is not None and tpf_sigma < 3.0 else 14.5)
        if tpf_sigma is not None
        else None,
        "tpf_off_target_centroid_flag": bool(tpf_sigma is not None and tpf_sigma >= 3.0),
        "tmag": 9.8,
        "stellar_radius_rsun": rstar,
        "gaia_ruwe": ruwe,
        "implied_rp_rearth": 2.9,
        "implied_rp_rjup": 0.26,
        "v_shape_ratio": 0.22,
        "gate2_injection_passed": gate2_inj,
        "deep_vetting_enabled": True,
    }


def _record_candidate(
    bb: SwarmBlackboard,
    pkt: Dict[str, Any],
    *,
    promoted: bool,
    novelty_status: str,
    exofop_match: str | None = None,
    failure_reasons: list[str] | None = None,
) -> int:
    return bb.record_planet_candidate(
        {
            "tic_id": pkt["tic_id"],
            "target_name": pkt["target_name"],
            "sector": pkt["sector"],
            "period_days": pkt["period_days"],
            "t0_btjd": pkt["t0_btjd"],
            "duration_days": pkt["duration_days"],
            "depth_ppm": pkt["depth_ppm"],
            "snr": pkt["snr"],
            "spn": pkt["spn"],
            "sde": pkt["sde"],
            "n_transits": pkt["n_transits"],
            "odd_even_sigma": pkt["odd_even_sigma"],
            "secondary_snr": pkt["secondary_snr"],
            "centroid_sigma": pkt["centroid_sigma"],
            "gate0_pass": True,
            "gate1_pass": True,
            "gate2_pass": promoted,
            "promoted": promoted,
            "novelty_status": novelty_status,
            "exofop_match": exofop_match,
            "audit_json": {
                "packet": pkt,
                "vetting": {
                    "gate0_pass": True,
                    "gate1_pass": True,
                    "gate2_pass": promoted,
                    "promoted": promoted,
                    "failure_reasons": list(failure_reasons or []),
                },
            },
        }
    )


def test_clean_and_dedupe_blackboard_demotes_stale_ebs_and_collapses_duplicates(tmp_path: Path) -> None:
    bb_path = tmp_path / "swarm_blackboard.sqlite3"
    with SwarmBlackboard(bb_path) as bb:
        # 1. Valid TPF-verified novel planet (with a stale lower-SNR duplicate at 2x alias period!)
        _record_candidate(
            bb,
            _make_verified_packet(111000111, period_days=22.8, snr=12.0, tpf_sigma=None, sectors=[58]),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )
        _record_candidate(
            bb,
            _make_verified_packet(111000111, period_days=11.4, snr=21.5, tpf_sigma=0.55, sectors=[58, 78, 85]),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )
        # 2. Stale 104,433 ppm eclipsing binary (like TIC 321545682) -> MUST be demoted permanently
        _record_candidate(
            bb,
            _make_verified_packet(321545682, depth_ppm=104433.0, rstar=None, tpf_sigma=None, gate2_inj=None),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )
        # 3. Stale un-TPF-verified lead -> MUST be demoted to NEEDS_TPF_REVET and re-enqueued
        _record_candidate(
            bb,
            _make_verified_packet(241120092, period_days=9.46, depth_ppm=210.0, tpf_sigma=None, gate2_inj=None),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )
        # 4. Known confirmed planet benchmark -> MUST remain promoted
        _record_candidate(
            bb,
            _make_verified_packet(307210830, period_days=3.69, depth_ppm=1689.0, tpf_sigma=None, gate2_inj=None),
            promoted=True,
            novelty_status="KNOWN_CONFIRMED",
            exofop_match="L 98-59 c",
        )

        summary = clean_and_dedupe_blackboard(bb, requeue_missing_tpf=True, prune_duplicate_rows=True)
        assert summary["initial_rows"] == 5
        assert summary["duplicate_clusters_merged"] == 1
        assert summary["duplicate_rows_pruned"] == 1
        assert summary["final_rows"] == 4
        assert summary["demoted_false_positives"] == 1
        assert summary["demoted_needs_tpf_revet"] == 2  # alias duplicate + TIC 241120092
        assert 241120092 in summary["requeued_for_tpf_revet"]
        assert summary["promoted_after_clean"] == 2
        assert summary["novel_promoted_after_clean"] == 1

        promoted = bb.list_planet_candidates(promoted_only=True, limit=20)
        promoted_tics = {int(r["tic_id"]) for r in promoted}
        assert promoted_tics == {111000111, 307210830}

        eb_row = bb.get_planet_candidate(tic_id=321545682)
        assert eb_row is not None
        assert eb_row["promoted"] == 0
        assert eb_row["novelty_status"] == "FALSE_POSITIVE_DEPTH_GT_50000PPM"


def test_merge_multi_node_shards_enforces_fail_closed_refutation_dominance() -> None:
    shard_a = {
        "node_id": "pc-alpha",
        "hostname": "alpha",
        "exported_at_utc": "2026-12-31T19:00:00+00:00",
        "total_candidates_in_sqlite": 20,
        "promoted_count": 2,
        "novel_promoted_count": 2,
        "refutations_count": 0,
        "audited_tic_count": 3,
        "audited_tic_ids": [111000111, 379163992, 500000001],
        "promoted_findings": [
            {
                **_make_verified_packet(111000111, period_days=11.4, snr=18.0, tpf_sigma=0.7, sectors=[58]),
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": True,
                "promoted": True,
                "novelty_status": "NOVEL_CANDIDATE",
                "source_nodes": ["pc-alpha"],
            },
            {
                # Stale PC-A promotion of TIC 379163992
                **_make_verified_packet(379163992, period_days=17.37, snr=12.0, tpf_sigma=0.9, sectors=[58]),
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": True,
                "promoted": True,
                "novelty_status": "NOVEL_CANDIDATE",
                "source_nodes": ["pc-alpha"],
            },
        ],
        "refutations": [],
    }
    shard_b = {
        "node_id": "pc-beta",
        "hostname": "beta",
        "exported_at_utc": "2026-12-31T19:05:00+00:00",
        "total_candidates_in_sqlite": 15,
        "promoted_count": 1,
        "novel_promoted_count": 1,
        "refutations_count": 1,
        "audited_tic_count": 3,
        "audited_tic_ids": [111000111, 379163992, 500000002],
        "promoted_findings": [
            {
                # Same planet on PC-B with additional sector 85 and higher SNR
                **_make_verified_packet(111000111, period_days=11.42, snr=24.0, tpf_sigma=0.5, sectors=[85]),
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": True,
                "promoted": True,
                "novelty_status": "NOVEL_CANDIDATE",
                "source_nodes": ["pc-beta"],
            },
        ],
        "refutations": [
            {
                # PC-B proved TIC 379163992 is an off-target NEB via TPF difference image!
                **_make_verified_packet(379163992, period_days=17.37, snr=12.0, tpf_sigma=13.31, sectors=[58, 85]),
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": False,
                "promoted": False,
                "novelty_status": "FALSE_POSITIVE_TPF_OFF_TARGET_NEB",
                "failure_reasons": ["gate2:tpf_difference_image_off_target_neb"],
                "source_nodes": ["pc-beta"],
            },
        ],
    }

    catalog = merge_multi_node_shards([shard_a, shard_b])
    assert catalog["node_count"] == 2
    assert catalog["global_audited_tic_count"] == 4  # {111000111, 379163992, 500000001, 500000002}
    assert catalog["verified_promoted_count"] == 1
    assert catalog["verified_novel_count"] == 1
    assert len(catalog["suppressed_stale_promotions"]) == 1
    assert catalog["suppressed_stale_promotions"][0]["tic_id"] == 379163992

    winner = catalog["verified_findings"][0]
    assert winner["tic_id"] == 111000111
    assert winner["source_nodes"] == ["pc-alpha", "pc-beta"]
    assert winner["sectors_stitched"] == [58, 85]
    assert winner["snr"] == 24.0


def test_two_computer_end_to_end_git_sync_dedupes_and_partitions_work(tmp_path: Path) -> None:
    """Simulate 2 independent computers syncing their SQLite DBs through a shared GitHub remote."""
    # Create a bare git remote matching slug 'oyesanyf/acdso' with default branch main
    bare_remote = tmp_path / "remotes" / "oyesanyf" / "acdso.git"
    bare_remote.parent.mkdir(parents=True, exist_ok=True)
    _git(bare_remote.parent, "init", "--bare", "-b", "main", str(bare_remote))

    # Initialize seed repo on main and push to bare remote
    seed_repo = tmp_path / "seed"
    seed_repo.mkdir()
    _git(seed_repo, "init", "-b", "main")
    _git(seed_repo, "config", "user.email", "test@acdso.local")
    _git(seed_repo, "config", "user.name", "ACDSO Test")
    (seed_repo / "README.md").write_text("# ACDSO test repo\n", encoding="utf-8")
    _git(seed_repo, "add", "README.md")
    _git(seed_repo, "commit", "-m", "initial commit")
    _git(seed_repo, "remote", "add", "origin", str(bare_remote))
    _git(seed_repo, "push", "-u", "origin", "main")

    # Clone 2 independent computer checkouts: PC-A and PC-B
    repo_a = tmp_path / "pc_a_repo"
    repo_b = tmp_path / "pc_b_repo"
    _git(tmp_path, "clone", str(bare_remote), str(repo_a))
    _git(tmp_path, "clone", str(bare_remote), str(repo_b))
    for rp in (repo_a, repo_b):
        _git(rp, "config", "user.email", "test@acdso.local")
        _git(rp, "config", "user.name", "ACDSO Test")

    root_a = tmp_path / "pc_a_data"
    root_b = tmp_path / "pc_b_data"
    root_a.mkdir()
    root_b.mkdir()

    # PC-A discovers TIC 900000001 (verified TPF) and refutes TIC 379163992 (off-target TPF 13.3s)
    with SwarmBlackboard(root_a / "swarm_blackboard.sqlite3") as bb_a:
        _record_candidate(
            bb_a,
            _make_verified_packet(900000001, period_days=8.25, snr=19.2, tpf_sigma=0.45, sectors=[72, 73]),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )
        _record_candidate(
            bb_a,
            _make_verified_packet(379163992, period_days=17.37, snr=12.0, tpf_sigma=13.31, sectors=[58, 85]),
            promoted=False,
            novelty_status="FALSE_POSITIVE_TPF_OFF_TARGET_NEB",
            failure_reasons=["gate2:tpf_difference_image_off_target_neb"],
        )
        bb_a.enqueue_astro_targets_bulk([{"tic_id": 777000111, "target_name": "TIC 777000111", "sector": 72}])
        claimed_a = bb_a.claim_next_astro_target()
        assert claimed_a is not None
        bb_a.complete_astro_target(int(claimed_a["id"]), status="completed")

        res_a = sync_findings_with_github(
            bb_a,
            local_root=root_a,
            repo_root=repo_a,
            node_id="pc-alpha",
            push=True,
        )
        assert res_a["ok"] is True
        assert res_a["pushed"] is True
        assert res_a["fleet"]["verified_promoted_count"] == 1

    # PC-B discovers TIC 900000002 (verified TPF) AND has a stale promoted row for TIC 379163992
    with SwarmBlackboard(root_b / "swarm_blackboard.sqlite3") as bb_b:
        _record_candidate(
            bb_b,
            _make_verified_packet(900000002, period_days=5.12, snr=22.4, tpf_sigma=0.61, sectors=[88, 89]),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )
        _record_candidate(
            bb_b,
            _make_verified_packet(379163992, period_days=17.37, snr=12.0, tpf_sigma=0.80, sectors=[58]),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )

        res_b = sync_findings_with_github(
            bb_b,
            local_root=root_b,
            repo_root=repo_b,
            node_id="pc-beta",
            push=True,
        )
        assert res_b["ok"] is True
        assert res_b["pushed"] is True
        assert res_b["fleet"]["node_count"] == 2
        assert res_b["fleet"]["verified_promoted_count"] == 2
        # PC-B imported PC-A's verified planet AND demoted TIC 379163992 via PC-A's refutation!
        assert res_b["import_summary"]["imported_findings"] == 1
        assert res_b["import_summary"]["demoted_by_peer_refutation"] == 1
        assert res_b["import_summary"]["peer_audited_tics_marked"] >= 1

        # Verify local SQLite on PC-B now holds both planets and refuted TIC 379163992
        prom_b = {int(r["tic_id"]) for r in bb_b.list_planet_candidates(promoted_only=True, limit=20)}
        assert prom_b == {900000001, 900000002}
        ref_b = bb_b.get_planet_candidate(tic_id=379163992)
        assert ref_b is not None and ref_b["promoted"] == 0
        # PC-B also knows TIC 777000111 was already audited by PC-A
        assert 777000111 in set(bb_b.list_completed_astro_tic_ids())

    # Verify remote branch autonomous/discoveries has ZERO .sqlite3 binaries and clean canonical files
    tree_files = _git(bare_remote, "ls-tree", "-r", "--name-only", "autonomous/discoveries").splitlines()
    assert not any(f.endswith((".sqlite3", ".sqlite", ".db", ".fits")) for f in tree_files)
    docs_prefix = REPO_DOCS_REL.as_posix()
    assert f"{docs_prefix}/{NODES_SUBDIR_NAME}/pc-alpha.json" in tree_files
    assert f"{docs_prefix}/{NODES_SUBDIR_NAME}/pc-beta.json" in tree_files
    assert f"{docs_prefix}/{FINDINGS_CATALOG_JSON_NAME}" in tree_files
    assert f"{docs_prefix}/{FINDINGS_CATALOG_MD_NAME}" in tree_files
    assert f"{docs_prefix}/{AUDITED_TICS_JSON_NAME}" in tree_files

    remote_cat = json.loads(
        _git(bare_remote, "show", f"autonomous/discoveries:{docs_prefix}/{FINDINGS_CATALOG_JSON_NAME}")
    )
    assert remote_cat["node_count"] == 2
    assert {int(f["tic_id"]) for f in remote_cat["verified_findings"]} == {900000001, 900000002}


def test_webui_sync_findings_endpoint_and_canary_seed_94284(tmp_path: Path, monkeypatch) -> None:
    from acdso.astro.canary import run_synthetic_canary_calibration
    from acdso.webui import create_app

    # 1. Regression check: seed=94284 (pos_warm_mini_neptune Savitzky-Golay curvature) now passes 8/8!
    rep = run_synthetic_canary_calibration(seed=94284, max_workers=4)
    assert rep["all_passed"] is True, rep["failed_case_ids"]
    assert rep["passed_cases"] == 8
    assert rep["false_positive_rate"] == 0.0

    # 2. WebUI /api/swarm/sync-findings clean-only end-to-end check
    swarm_root = tmp_path / "webui_sync_root"
    swarm_root.mkdir(parents=True, exist_ok=True)
    with SwarmBlackboard(swarm_root / "swarm_blackboard.sqlite3") as bb:
        _record_candidate(
            bb,
            _make_verified_packet(321545682, depth_ppm=104433.0, rstar=None, tpf_sigma=None, gate2_inj=None),
            promoted=True,
            novelty_status="NOVEL_CANDIDATE",
        )

    monkeypatch.setenv("ACDSO_SWARM_ROOT", str(swarm_root))
    app = create_app()
    app.config["TESTING"] = True
    client = app.test_client()

    html = client.get("/").get_data(as_text=True)
    assert 'id="swarmSyncBadge"' in html
    assert 'id="swarmCleanOnlyBtn"' in html
    assert 'id="swarmSyncGithubBtn"' in html

    resp = client.post(
        "/api/swarm/sync-findings",
        json={"local_root": str(swarm_root), "clean_only": True},
    )
    assert resp.status_code == 200, resp.get_data(as_text=True)
    jid = resp.get_json()["job_id"]

    deadline = time.monotonic() + 30.0
    final = None
    while time.monotonic() < deadline:
        jr = client.get(f"/api/job/{jid}").get_json()
        if jr["status"] in ("finished", "failed", "cancelled"):
            final = jr
            break
        time.sleep(0.2)
    assert final is not None
    assert final["status"] == "finished", final
    assert final["returncode"] == 0

    st = client.get(f"/api/swarm/status?local_root={swarm_root}").get_json()
    assert st["ok"] is True
    assert st["findings_clean"]["demoted_false_positives"] == 1
    assert st["findings_clean"]["promoted_after_clean"] == 0
