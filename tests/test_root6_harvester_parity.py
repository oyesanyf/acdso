"""Offline unit tests and guarded live Docker parity tests for C++17 ROOT6 harvester."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from acdso.physics.targets import CANONICAL_DETECTOR_REGIONS

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_verifier_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "verify_root6_harvester_docker.py"
    spec = importlib.util.spec_from_file_location("verify_root6_harvester_docker", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    loader: Any = spec.loader
    loader.exec_module(mod)
    return mod


vmod: Any = _load_verifier_module()


def _make_sample_summary(*, is_mc: bool) -> Dict[str, Any]:
    region_census = {
        r: {"all_events": 10 if r == "Tracker_CH" else 1, "selected_events": 8 if r == "Tracker_CH" else 0}
        for r in CANONICAL_DETECTOR_REGIONS
    }
    region_census["PlasticSideband_US_DS"] = {"all_events": 2, "selected_events": 0}
    return {
        "harvester_backend": "root6_cpp",
        "root_version": "6.32/04",
        "plotutils_mat_enabled": False,
        "sample_kind": "MC" if is_mc else "DATA",
        "genie_base_mc_present": is_mc,
        "blinded": not is_mc,
        "meta_pot": {"POT_Used": 1.25e17, "POT_Total": 1.30e17},
        "cutflow": {
            "total_events": 25,
            "after_fiducial_z": 12,
            "after_hex_apothem": 10,
            "after_minos_match": 9,
            "after_negative_charge_numu": 9,
            "after_deadtime_le_1": 8,
            "after_muon_theta_lt_20deg": 8,
            "after_muon_pz_1p5_to_60gev": 8,
        },
        "detector_region_census": region_census,
        "inclusive_pt_counts": {
            "edges_gev_c": [0.0, 0.25, 0.4, 0.55, 0.85, 1.25, 2.5],
            "counts": [1, 2, 2, 1, 1, 1],
        },
        "enu_spectrum_gev": {
            "edges_gev": [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0, 50.0],
            "reco_counts": [0, 1, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0],
            "true_counts_mc_only": [0, 1, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0] if is_mc else [0] * 12,
        },
        "w_exp_regions": {
            "n_valid_w_events": 8,
            "delta_region_lt_1p4_gev": 3,
            "higher_res_region_1p4_to_1p8_gev": 2,
            "sis_dis_region_ge_1p8_gev": 3,
        },
        "michel_diagnostics": {
            "events_with_michel_ge_1": 2,
        },
    }


def test_cli_parse_args_defaults_and_overrides(tmp_path: Path) -> None:
    default_args = vmod.parse_args([])
    assert default_args.docker_image == vmod.DEFAULT_DOCKER_IMAGE
    assert default_args.region == "tracker_ch"
    assert default_args.max_events == -1
    assert default_args.build_mode == "cmake"
    assert default_args.no_mt is False
    assert default_args.output == vmod.DEFAULT_OUTPUT_PATH

    out_custom = tmp_path / "custom.json"
    custom = vmod.parse_args(
        [
            "--docker-image",
            "rootproject/root:latest",
            "--region",
            "all",
            "--max-events",
            "500",
            "--build-mode",
            "gxx",
            "--no-mt",
            "--output",
            str(out_custom),
        ]
    )
    assert custom.docker_image == "rootproject/root:latest"
    assert custom.region == "all"
    assert custom.max_events == 500
    assert custom.build_mode == "gxx"
    assert custom.no_mt is True
    assert custom.output == out_custom


def test_zero_pyroot_in_cpp_and_python_sources() -> None:
    audit = vmod.assert_zero_pyroot_in_sources(REPO_ROOT)
    assert audit["zero_pyroot_verified"] is True, audit
    assert audit["cpp_violations"] == []
    assert audit["python_import_violations"] == []
    assert audit["checked_python_files"] >= 1


def test_cpp_harvester_source_preserves_optional_plotutils_and_blinding() -> None:
    cpp_src = (REPO_ROOT / "cpp" / "root6_minerva_harvester" / "minerva_multiplicity_harvester.cpp").read_text(
        encoding="utf-8"
    )
    cmake_src = (REPO_ROOT / "cpp" / "root6_minerva_harvester" / "CMakeLists.txt").read_text(
        encoding="utf-8"
    )
    assert "#ifdef HAVE_PLOTUTILS" in cpp_src
    assert "HAVE_PLOTUTILS=1" in cmake_src
    assert "--unblind-multiplicity" in cpp_src
    assert "--gates-verified" in cpp_src
    assert "BLINDING_VIOLATION" in cpp_src


def test_compare_harvester_parity_exact_match_and_mismatch_detection() -> None:
    cpp_data = _make_sample_summary(is_mc=False)
    py_data = _make_sample_summary(is_mc=False)
    res_ok = vmod.compare_harvester_parity(cpp_data, py_data, abs_tol=0, rel_tol=1e-6)
    assert res_ok["all_passed"] is True
    assert res_ok["max_abs_diff"] == 0
    for sec in vmod.PARITY_SECTIONS:
        assert res_ok["sections"][sec]["passed"] is True

    # Perturb Enu bin and W_exp count -> must fail parity
    cpp_bad = copy.deepcopy(cpp_data)
    cpp_bad["enu_spectrum_gev"]["reco_counts"][2] += 1
    cpp_bad["w_exp_regions"]["higher_res_region_1p4_to_1p8_gev"] -= 1
    res_bad = vmod.compare_harvester_parity(cpp_bad, py_data, abs_tol=0, rel_tol=1e-6)
    assert res_bad["all_passed"] is False
    assert res_bad["sections"]["enu_spectrum_gev"]["passed"] is False
    assert res_bad["sections"]["w_exp_regions"]["passed"] is False
    assert len(res_bad["mismatches"]) == 2

    # Unblinded DATA without flags must fail governance check
    cpp_unblind = copy.deepcopy(cpp_data)
    cpp_unblind["blinded"] = False
    res_gov = vmod.compare_harvester_parity(cpp_unblind, py_data)
    assert res_gov["all_passed"] is False
    assert res_gov["governance_passed"] is False


def test_compute_python_reference_summary_synthetic_root_file(tmp_path: Path) -> None:
    uproot = pytest.importorskip("uproot")
    root_path = tmp_path / "synthetic_data.root"

    # 3 events: 2 in Tracker_CH passing all cuts, 1 in Target4_Pb failing Tracker_CH cut
    vtx = np.array(
        [
            [0.0, 0.0, 7000.0],
            [50.0, -50.0, 7500.0],
            [0.0, 0.0, 5640.0],
        ],
        dtype=np.float64,
    )
    lep = np.array(
        [
            [100.0, 0.0, 4000.0, 4003.0],
            [200.0, 50.0, 5000.0, 5006.0],
            [150.0, 0.0, 3500.0, 3505.0],
        ],
        dtype=np.float64,
    )
    with uproot.recreate(str(root_path)) as out:
        out.mktree(
            "MasterAnaDev",
            {
                "vtx": vtx,
                "MasterAnaDev_leptonE": lep,
                "isMinosMatchTrack": np.array([1, 1, 1], dtype=np.int32),
                "MasterAnaDev_minos_trk_qp": np.array([-0.2, -0.15, -0.25], dtype=np.float64),
                "phys_n_dead_discr_pair_upstream_prim_track_proj": np.array([0, 1, 0], dtype=np.int32),
                "muon_theta": np.array([0.10, 0.12, 0.08], dtype=np.float64),
                "MasterAnaDev_recoil_E": np.array([500.0, 1500.0, 400.0], dtype=np.float64),
                "MasterAnaDev_W": np.array([1200.0, 1650.0, 1100.0], dtype=np.float64),
                "improved_nmichel": np.array([0, 1, 0], dtype=np.int32),
            },
        )
        out.mktree(
            "Meta",
            {
                "POT_Used": np.array([1.5e16], dtype=np.float64),
                "POT_Total": np.array([1.6e16], dtype=np.float64),
            },
        )

    summary = vmod.compute_python_reference_summary(root_path, is_mc=False, region="tracker_ch")
    assert summary["cutflow"]["total_events"] == 3
    assert summary["cutflow"]["after_muon_pz_1p5_to_60gev"] == 2
    assert summary["detector_region_census"]["Tracker_CH"]["selected_events"] == 2
    assert summary["detector_region_census"]["Target4_Pb"]["all_events"] == 1
    assert summary["w_exp_regions"]["delta_region_lt_1p4_gev"] == 1
    assert summary["w_exp_regions"]["higher_res_region_1p4_to_1p8_gev"] == 1
    assert summary["michel_diagnostics"]["events_with_michel_ge_1"] == 1
    assert sum(summary["inclusive_pt_counts"]["counts"]) == 2
    assert sum(summary["enu_spectrum_gev"]["reco_counts"]) == 2

    # Strict JSON check (no NaN/Inf)
    encoded = json.dumps(vmod.sanitize_json(summary), allow_nan=False)
    assert "NaN" not in encoded


_HAS_DOCKER_AND_OPENDATA = (
    shutil.which("docker") is not None
    and vmod.DEFAULT_DATA_FILE.is_file()
    and vmod.DEFAULT_MC_FILE.is_file()
)


@pytest.mark.skipif(
    not _HAS_DOCKER_AND_OPENDATA,
    reason="Requires Docker CLI and local MINERvA Open Data ROOT files.",
)
def test_live_docker_root6_cpp17_parity_on_playlist1a_subset(tmp_path: Path) -> None:
    out_json = tmp_path / "cpp_root6_parity_test.json"
    report = vmod.run_docker_harvester_verification(
        max_events=5000,
        output_path=out_json,
        timeout_seconds=240,
    )
    assert out_json.is_file()
    assert report["all_passed"] is True
    assert report["docker_build"]["have_plotutils"] == 0
    assert report["docker_build"]["plotutils_mat_enabled"] is False
    assert report["docker_build"]["zero_pyroot_audit"]["zero_pyroot_verified"] is True
    assert report["data_parity"]["parity"]["all_passed"] is True
    assert report["mc_parity"]["parity"]["all_passed"] is True
    for sec in vmod.PARITY_SECTIONS:
        assert report["data_parity"]["parity"]["sections"][sec]["passed"] is True
        assert report["mc_parity"]["parity"]["sections"][sec]["passed"] is True
