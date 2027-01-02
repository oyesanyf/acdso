"""Tests for ACDSO publication-grade printable reports across all Physics & Observatory menus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import acdso.webui.app as webui_app
from acdso.swarm.blackboard import SwarmBlackboard


@pytest.fixture()
def print_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_dir = reports_dir / "webui_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(webui_app, "REPORTS_DIR", reports_dir)
    monkeypatch.setattr(webui_app, "LOG_DIR", log_dir)
    monkeypatch.setattr(webui_app, "UPLOAD_DIR", uploads_dir)
    webui_app._invalidate_reports_cache()

    swarm_root = tmp_path / "swarm_root"
    swarm_root.mkdir(parents=True, exist_ok=True)
    bb_path = swarm_root / "swarm_blackboard.sqlite3"
    with SwarmBlackboard(bb_path) as bb:
        bb.record_planet_candidate(
            {
                "tic_id": 379163992,
                "target_name": "TIC 379163992",
                "sector": 58,
                "period_days": 17.3694,
                "t0_btjd": 2891.711,
                "duration_days": 0.174,
                "depth_ppm": 461.8,
                "snr": 12.05,
                "spn": 12.2,
                "sde": 9.6,
                "n_transits": 4,
                "odd_even_sigma": 0.10,
                "secondary_snr": 1.86,
                "centroid_sigma": 0.39,
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": True,
                "promoted": True,
                "novelty_status": "NOVEL_CANDIDATE",
                "exofop_match": None,
                "audit_json": {
                    "packet": {
                        "sectors_stitched": [58, 78, 85, 86],
                        "tmag": 9.51,
                        "stellar_radius_rsun": 0.873,
                        "gaia_ruwe": 1.063,
                        "implied_rp_rearth": 2.04,
                        "implied_rp_rjup": 0.18,
                        "tpf_centroid_sigma": 0.42,
                        "gaia_dr3": {
                            "tmag": 9.51,
                            "stellar_radius_rsun": 0.873,
                            "teff_k": 5372,
                            "ruwe": 1.063,
                            "distance_pc": 86.1,
                            "nearby_stars": [
                                {
                                    "source_id": "526622334060770944",
                                    "sep_arcsec": 4.34,
                                    "gmag": 18.99,
                                    "delta_gmag": 8.99,
                                    "ruwe": 1.12,
                                    "can_explain_observed_depth": False,
                                }
                            ],
                        },
                        "transit_robustness": {
                            "leave_one_out_snr": 7.04,
                            "positive_epoch_fraction": 1.0,
                            "max_to_median_depth_ratio": 1.99,
                            "epochs": [
                                {
                                    "epoch": 0,
                                    "tc_btjd": 2891.711,
                                    "n_in": 125,
                                    "n_oot": 689,
                                    "depth_ppm": 461.6,
                                    "err_ppm": 81.9,
                                    "snr": 5.64,
                                    "near_momentum_dump": False,
                                    "nearest_momentum_dump_days": 4.56,
                                }
                            ],
                        },
                    },
                    "vetting": {
                        "failure_reasons": [],
                        "lean_formal_certificate": {
                            "lean_certified": True,
                            "verification_mode": "lean4_compiled_binary",
                        },
                    },
                },
            }
        )
        bb.record_minerva_milestone(
            {
                "playlist": "minervame1A",
                "data_subruns": 12,
                "mc_subruns": 10,
                "w_window_events": 45210,
                "unblinded": False,
                "summary_json": {"note": "W [1.4, 1.8) closure"},
            }
        )
        bb.set_kv("minerva_strategic_focus", {"playlist": "minervame1A", "focus": "w_window_1p4_1p8_closure"})
        bb.set_kv(
            "fusion_strategic_briefing",
            {
                "fusion_output": {
                    "plain_language_briefing": "Prioritize multi-sector TESS verification and MINERvA W_exp closure.",
                    "next_questions": ["Verify TPF centroid shift on TIC 379163992"],
                }
            },
        )
        bb.upsert_autoresearch_session(
            session_id="ar_phys_001",
            domain="minerva_mc_unfolding",
            status="completed",
            ratchet_mode="pareto_dominance",
            sandbox_backend="win32_job_object",
            workspace_dir=str(swarm_root / "ar_phys_001"),
            results_tsv_path=str(swarm_root / "ar_phys_001" / "results.tsv"),
            oracle_sha256="a" * 64,
            best_commit_sha="b" * 40,
            best_metric=0.0142,
            metric_name="wiener_closure_err",
            trials_completed=2,
            keeps_count=1,
            config_json="{}",
        )
        bb.record_autoresearch_trial(
            {
                "session_id": "ar_phys_001",
                "trial_id": 0,
                "domain": "minerva_mc_unfolding",
                "status": "baseline",
                "metric": 0.0210,
                "metric_name": "wiener_closure_err",
                "train_time_s": 4.2,
                "peak_mem_mb": 120.5,
                "proposer_backend": "baseline",
                "description": "Initial baseline",
            }
        )
        bb.record_autoresearch_trial(
            {
                "session_id": "ar_phys_001",
                "trial_id": 1,
                "domain": "minerva_mc_unfolding",
                "status": "keep",
                "metric": 0.0142,
                "metric_name": "wiener_closure_err",
                "train_time_s": 4.5,
                "peak_mem_mb": 122.0,
                "proposer_backend": "deterministic_mutator",
                "description": "Tuned Wiener-SVD regularization",
            }
        )

    app = webui_app.create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client, reports_dir, swarm_root


def test_print_physics_json_and_all_artifact_types(print_client) -> None:
    client, reports_dir, _ = print_client

    # 1. Physics / HEP JSON report
    phys_json = reports_dir / "minerva_physics_report.json"
    phys_json.write_text(
        json.dumps(
            {
                "kind": "physics",
                "physics_mode": "minerva_hep",
                "unfolding": "wiener_svd",
                "inventory": {"total_files": 42},
                "root_opendata_audit": {
                    "playlist1a_event_analysis": {
                        "cutflow": {
                            "total_events": 100000,
                            "after_fiducial_z": 80000,
                            "after_hex_apothem": 76000,
                            "after_minos_match": 60000,
                            "after_negative_charge_numu": 54000,
                            "after_deadtime_le_1": 52000,
                            "after_muon_theta_lt_20deg": 48000,
                            "after_muon_pz_1p5_to_60gev": 45210,
                        },
                        "w_exp_regions": {
                            "n_valid_w_events": 45210,
                            "higher_res_region_1p4_to_1p8_gev": 12450,
                            "frac_higher_res_1p4_to_1p8": 0.275,
                            "delta_region_lt_1p4_gev": 22000,
                            "sis_dis_region_ge_1p8_gev": 10760,
                        },
                    }
                },
                "wiener_svd_benchmark": {
                    "grid_24cell_wiener_svd_benchmark": {"wiener_effective_dof": 18.42}
                },
                "gate_runner": {
                    "audit": {"blinded": True},
                    "blinding_enforcement_check": "PASS (fail-closed)",
                },
                "lean_formal_audit": {"passed": True, "physics_theorems": ["wiener_psd_preserved"]},
            }
        ),
        encoding="utf-8",
    )
    resp = client.get("/api/print/artifact?path=minerva_physics_report.json&autoprint=1")
    assert resp.status_code == 200
    body = resp.get_data(as_text=True)
    assert "ACDSO Physics &amp; HEP Report" in body
    assert "MINERvA-101 Event Selection Cutflow" in body
    assert "45,210" in body
    assert "BLINDED (Fail-Closed)" in body
    assert "wiener_psd_preserved" in body
    assert "window.print()" in body

    # 2. CSV artifact
    csv_file = reports_dir / "predictions_demo.csv"
    csv_file.write_text("id,y_true,y_predicted\n1,10.5,10.4\n2,20.0,19.8\n", encoding="utf-8")
    resp_csv = client.get("/api/print/artifact?path=predictions_demo.csv")
    assert resp_csv.status_code == 200
    assert "y_predicted" in resp_csv.get_data(as_text=True)

    # 3. Markdown artifact
    md_file = reports_dir / "minerva_summary.md"
    md_file.write_text("# MINERvA Summary\n\n| Cut | Events |\n|---|---|\n| Total | 100000 |\n", encoding="utf-8")
    resp_md = client.get("/api/print/artifact?path=minerva_summary.md")
    assert resp_md.status_code == 200
    assert "<table>" in resp_md.get_data(as_text=True)

    # 4. Existing HTML report gets print toolbar injected safely
    html_file = reports_dir / "existing_hep.html"
    html_file.write_text("<html><head><title>HEP</title></head><body><h1>HEP Report</h1></body></html>", encoding="utf-8")
    resp_html = client.get("/api/print/artifact?path=existing_hep.html&autoprint=1")
    assert resp_html.status_code == 200
    html_out = resp_html.get_data(as_text=True)
    assert "acdso-print-bar" in html_out
    assert "HEP Report" in html_out
    assert "window.print()" in html_out

    # 5. Path traversal strictly blocked (fail-closed 403)
    resp_bad = client.get("/api/print/artifact?path=../../etc/passwd")
    assert resp_bad.status_code == 403


def test_print_comparison_report(print_client) -> None:
    client, reports_dir, _ = print_client
    for idx, score in enumerate((0.912, 0.945), start=1):
        (reports_dir / f"run_{idx}_combined.json").write_text(
            json.dumps(
                {
                    "task": "classification",
                    "selected_model": {"name": f"Model_{idx}", "metrics": {"metric": score, "train_time_s": 1.2 * idx}},
                    "candidates_evaluated": [{"name": f"Model_{idx}", "metric": score}],
                    "pareto_front": [f"Model_{idx}"],
                }
            ),
            encoding="utf-8",
        )
    resp = client.get("/api/print/comparison?path=run_1_combined.json&path=run_2_combined.json")
    assert resp.status_code == 200
    text = resp.get_data(as_text=True)
    assert "Experiment Run Comparison" in text
    assert "Model_1" in text and "Model_2" in text
    assert "+0.03300" in text


def test_print_all_observatory_menus(print_client) -> None:
    client, _, swarm_root = print_client
    lr = str(swarm_root)

    # 1. Swarm Observatory Summary
    r_swarm = client.get(f"/api/print/swarm?local_root={lr}")
    assert r_swarm.status_code == 200
    assert "24/7 Planet Hunter &amp; Observatory Swarm Report" in r_swarm.get_data(as_text=True)

    # 2. Exoplanet Candidates Table (landscape)
    r_cands = client.get(f"/api/print/candidates?filter=promoted&local_root={lr}")
    assert r_cands.status_code == 200
    t_cands = r_cands.get_data(as_text=True)
    assert "Audited Exoplanet Candidates Catalog" in t_cands
    assert "379163992" in t_cands
    assert "@page { size: landscape;" in t_cands

    # 3. Single Candidate Observatory Audit Dossier (O(1) PK lookup even with older IDs)
    r_cand = client.get(f"/api/print/candidate/1?local_root={lr}")
    assert r_cand.status_code == 200
    t_cand = r_cand.get_data(as_text=True)
    assert "Observatory Audit: TIC 379163992" in t_cand
    assert "Gaia DR3 Nearby Blend" in t_cand
    assert "CERTIFIED" in t_cand

    # 3b. Verify JSON candidate detail + print routes use O(1) PK lookup (never capped by list limit)
    r_detail = client.get(f"/api/swarm/candidates/1?local_root={lr}")
    assert r_detail.status_code == 200
    assert r_detail.get_json()["candidate"]["tic_id"] == 379163992
    r_missing = client.get(f"/api/print/candidate/999999?local_root={lr}")
    assert r_missing.status_code == 404

    # 4. MINERvA HEP Track & Milestones Report
    r_min = client.get(f"/api/print/minerva?local_root={lr}")
    assert r_min.status_code == 200
    t_min = r_min.get_data(as_text=True)
    assert "MINERvA HEP Track" in t_min
    assert "minervame1A" in t_min
    assert "45,210" in t_min

    # 5. Local AI Fusion Briefing Report
    r_fus = client.get(f"/api/print/fusion?local_root={lr}")
    assert r_fus.status_code == 200
    t_fus = r_fus.get_data(as_text=True)
    assert "Local AI Fusion" in t_fus
    assert "Prioritize multi-sector TESS verification" in t_fus

    # 6. Autoresearch Ratchet Session Report
    r_ar = client.get(f"/api/print/autoresearch/ar_phys_001?local_root={lr}")
    assert r_ar.status_code == 200
    t_ar = r_ar.get_data(as_text=True)
    assert "Autoresearch Session: ar_phys_001" in t_ar
    assert "minerva_mc_unfolding" in t_ar
    assert "Tuned Wiener-SVD regularization" in t_ar

    # 7. Path traversal in session_id rejected
    r_bad_ar = client.get(f"/api/print/autoresearch/..bad?local_root={lr}")
    assert r_bad_ar.status_code == 400


def test_print_all_compendium_route_and_ui_button(print_client) -> None:
    client, reports_dir, swarm_root = print_client
    lr = str(swarm_root)

    # Add a real physics report JSON under reports/ so Chapter 5 renders it inside the compendium
    (reports_dir / "minerva_compendium_physics.json").write_text(
        json.dumps(
            {
                "kind": "physics",
                "task": "physics",
                "root_opendata_audit": {
                    "playlist1a_event_analysis": {
                        "cutflow": {"total_events": 10000, "after_fiducial_z": 8000},
                        "w_exp_regions": {
                            "n_valid_w_events": 7500,
                            "higher_res_region_1p4_to_1p8_gev": 2400,
                            "frac_higher_res_1p4_to_1p8": 0.32,
                        },
                    }
                },
                "lean_formal_audit": {"passed": True, "physics_theorems": ["wiener_svd_psd_bound"]},
            }
        ),
        encoding="utf-8",
    )

    resp = client.get(f"/api/print/all?local_root={lr}&autoprint=1")
    assert resp.status_code == 200
    assert resp.headers.get("Cache-Control") == "no-store"
    html_text = resp.get_data(as_text=True)

    # Verify master header, TOC, page-break CSS, autoprint, and all 7 chapters
    assert "Complete ACDSO Physics &amp; Observatory Compendium" in html_text
    assert "Compendium Overview &amp; Table of Contents" in html_text
    assert "break-before: page" in html_text
    assert "window.print()" in html_text
    assert "Chapter 1" in html_text  # 24/7 Swarm Observatory
    assert "Chapter 2" in html_text  # Exoplanet Candidates Catalog
    assert "Chapter 3.1" in html_text  # Promoted Candidate Deep-Vet Dossier
    assert "TIC 379163992" in html_text
    assert "Chapter 4" in html_text  # MINERvA HEP
    assert "minervame1A" in html_text
    assert "Chapter 5.1" in html_text  # Workbench Physics JSON
    assert "wiener_svd_psd_bound" in html_text
    assert "Chapter 6.1" in html_text  # Autoresearch Ratchet
    assert "ar_phys_001" in html_text
    assert "Chapter 7" in html_text  # Local Multi-Model AI Fusion
    assert "Prioritize multi-sector TESS verification" in html_text


def test_webui_html_and_css_expose_print_controls_across_all_menus(print_client) -> None:
    client, _, _ = print_client
    html_text = client.get("/").get_data(as_text=True)
    for btn_id in (
        "globalPrintBtn",
        "globalPrintAllBtn",
        "workbenchPrintAllBtn",
        "printInspectorBtn",
        "printCompareBtn",
        "swarmPrintBtn",
        "candPrintTableBtn",
        "candidateDetailPrintBtn",
        "arPrintSessionBtn",
        "minervaPrintBtn",
        "fusionPrintBtn",
    ):
        assert f'id="{btn_id}"' in html_text, f"Missing print button {btn_id} in index.html"

    css_text = client.get("/static/workbench.css").get_data(as_text=True)
    assert "@media print" in css_text
    assert "@page" in css_text
    assert "display: table-header-group" in css_text
