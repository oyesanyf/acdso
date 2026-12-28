"""Offline + optional real-dataset tests for MINERvA passive nuclear targets,
CH plastic sideband subtraction, bleed-through diagnostics, C++ ROOT6 harvester
synchronization, and two-tree AnaTuple I/O.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from acdso.physics.io import (
    _classify_mc_tune_branches,
    _is_remote_root_uri,
    inspect_minerva_anatuple,
    iter_minerva_two_tree,
    read_root_meta_pot,
)
from acdso.physics.root6_bridge import (
    detect_root6_environment,
    load_harvested_root6_outputs,
)
from acdso.physics.targets import (
    CANONICAL_DETECTOR_REGIONS,
    MINERVA_APOTHEM_MM,
    MINERVA_SEAM_BUFFER_MM,
    MINERVA_TARGET_REGIONS,
    TargetRegion,
    classify_detector_region,
    classify_detector_regions,
    compute_hexagonal_apothem,
    compute_mc_plastic_sideband_scales,
    compute_target_bleed_through,
    plastic_sideband_masks,
    region_passes_mode,
    regions_pass_mode,
    subtract_plastic_sideband,
    target_region_mask,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_RUN10066 = Path(
    r"C:\dataset\minerva\opendata_root\MasterAnaDev_data_AnaTuple_run00010066_Playlist.root"
)
REAL_RUN110040 = Path(
    r"C:\dataset\minerva\opendata_root\MasterAnaDev_mc_AnaTuple_run00110040_Playlist.root"
)
HAS_UPROOT = importlib.util.find_spec("uproot") is not None
HAS_AWKWARD = importlib.util.find_spec("awkward") is not None


class TestHexagonalApothemAndTargetRegions:
    """Verify official MINERvA hexagonal apothem and TargetRegion definitions."""

    def test_target_region_registry_completeness_and_immutability(self):
        required_keys = {
            "tracker_ch",
            "target_1",
            "target_1_fe",
            "target_1_pb",
            "target_2",
            "target_2_fe",
            "target_2_pb",
            "target_3",
            "target_3_c",
            "target_3_fe",
            "target_3_pb",
            "water_target",
            "target_4",
            "target_4_pb",
            "target_5",
            "target_5_fe",
            "target_5_pb",
            "plastic_sideband_us",
            "plastic_sideband_ds",
        }
        assert required_keys.issubset(set(MINERVA_TARGET_REGIONS.keys()))

        trk = MINERVA_TARGET_REGIONS["tracker_ch"]
        assert isinstance(trk, TargetRegion)
        assert trk.z_min_mm == 5980.0
        assert trk.z_max_mm == 8422.0
        assert trk.apothem_mm == 850.0
        assert trk.material == "CH"
        with pytest.raises(AttributeError):
            trk.z_min_mm = 0.0  # type: ignore[misc]

        for name in ("target_1", "target_2", "target_3", "water_target", "target_4", "target_5"):
            reg = MINERVA_TARGET_REGIONS[name]
            assert reg.is_passive_target is True
            assert reg.us_sideband_z_bounds is not None
            assert reg.ds_sideband_z_bounds is not None
            assert reg.us_sideband_z_bounds[1] <= reg.z_min_mm
            assert reg.ds_sideband_z_bounds[0] >= reg.z_max_mm
            json.dumps(reg.to_dict(), allow_nan=False)

    def test_hexagonal_apothem_sixfold_symmetry_and_boundary(self):
        # Points on flat faces at x = +-850 or rotated by +-60 deg have apothem == 850.0 mm
        vx = np.array([0.0, 850.0, -850.0, 425.0, -425.0, 850.1, 425.0])
        vy = np.array([0.0, 0.0, 0.0, 850.0 * math.sqrt(3.0) / 2.0 - 1e-6, 0.0, 0.0, 851.0])
        ap = compute_hexagonal_apothem(vx, vy)
        assert math.isclose(ap[0], 0.0, abs_tol=1e-12)
        assert math.isclose(ap[1], 850.0, rel_tol=1e-12)
        assert math.isclose(ap[2], 850.0, rel_tol=1e-12)
        assert ap[3] <= MINERVA_APOTHEM_MM
        assert ap[4] < MINERVA_APOTHEM_MM
        assert ap[5] > MINERVA_APOTHEM_MM
        assert ap[6] > MINERVA_APOTHEM_MM

    def test_passive_targets_seam_buffers_and_composite_sectors(self):
        # Construct vertices covering every target sector, 25 mm seams, tracker, and out-of-fiducial
        pts = [
            (120.0, 50.0, 7000.0),     # 0: Tracker_CH
            (900.0, 0.0, 7000.0),      # 1: OutOfFiducial (apothem > 850)
            (150.0, 20.0, 4480.0),     # 2: Target1_Fe (u150 = -119.9 <= 180)
            (-300.0, 100.0, 4480.0),   # 3: Target1_Pb (u150 = +309.8 >= 230)
            (-200.0, 64.0, 4480.0),    # 4: OutOfFiducial (Target1 25mm seam at u150=205)
            (-150.0, -30.0, 4700.0),   # 5: Target2_Fe (u30 = -144.9 <= 180)
            (300.0, 100.0, 4700.0),    # 6: Target2_Pb (u30 = +309.8 >= 230)
            (150.0, 100.0, 4983.8),    # 7: Target3_C (u60 >= +25, extends up to ~4984 mm)
            (-150.0, -100.0, 4920.0),  # 8: Target3_Fe (u60 <= -25, x <= -25)
            (150.0, -200.0, 4920.0),   # 9: Target3_Pb (u60 <= -25, x >= +25)
            (5.0, -200.0, 4920.0),     # 10: OutOfFiducial (Target3 x-seam for u60 < 0)
            (0.0, 0.0, 5250.0),        # 11: WaterTarget_H2O
            (0.0, 0.0, 5645.0),        # 12: Target4_Pb
            (100.0, 10.0, 5780.0),     # 13: Target5_Fe (u150 = -81.6 <= 180)
            (-300.0, 100.0, 5780.0),   # 14: Target5_Pb (u150 = +309.8 >= 230)
            (100.0, 0.0, 4380.0),      # 15: PlasticSideband_US (upstream of T1)
            (100.0, 0.0, 4560.0),      # 16: PlasticSideband_DS (downstream of T1)
            (100.0, 0.0, 5020.0),      # 17: PlasticSideband_DS (downstream of T3, 4990..5080)
            (100.0, 0.0, 5120.0),      # 18: PlasticSideband_US (upstream of Water, 5080..5170)
        ]
        vx = np.array([p[0] for p in pts], dtype=np.float64)
        vy = np.array([p[1] for p in pts], dtype=np.float64)
        vz = np.array([p[2] for p in pts], dtype=np.float64)

        expected = [
            "Tracker_CH",
            "OutOfFiducial",
            "Target1_Fe",
            "Target1_Pb",
            "OutOfFiducial",
            "Target2_Fe",
            "Target2_Pb",
            "Target3_C",
            "Target3_Fe",
            "Target3_Pb",
            "OutOfFiducial",
            "WaterTarget_H2O",
            "Target4_Pb",
            "Target5_Fe",
            "Target5_Pb",
            "PlasticSideband_US",
            "PlasticSideband_DS",
            "PlasticSideband_DS",
            "PlasticSideband_US",
        ]
        got_vec = classify_detector_regions(vx, vy, vz).tolist()
        assert got_vec == expected
        for i, exp in enumerate(expected):
            assert classify_detector_region(float(vx[i]), float(vy[i]), float(vz[i])) == exp

        # Composite union invariants
        m_t1 = target_region_mask(vx, vy, vz, "target_1")
        assert np.array_equal(
            m_t1,
            target_region_mask(vx, vy, vz, "target_1_fe") | target_region_mask(vx, vy, vz, "target_1_pb"),
        )
        m_t3 = target_region_mask(vx, vy, vz, "target_3")
        assert np.array_equal(
            m_t3,
            target_region_mask(vx, vy, vz, "target_3_c")
            | target_region_mask(vx, vy, vz, "target_3_fe")
            | target_region_mask(vx, vy, vz, "target_3_pb"),
        )

        # US and DS plastic sidebands must be strictly disjoint from each other & from targets
        m_us = target_region_mask(vx, vy, vz, "plastic_sideband_us")
        m_ds = target_region_mask(vx, vy, vz, "plastic_sideband_ds")
        m_trk = target_region_mask(vx, vy, vz, "tracker_ch")
        assert not bool(np.any(m_us & m_ds))
        assert not bool(np.any(m_us & m_t1))
        assert not bool(np.any(m_ds & m_t1))
        assert not bool(np.any(m_trk & (m_us | m_ds | m_t1 | m_t3)))

        # Shared event-loop region_passes_mode / regions_pass_mode
        assert np.array_equal(regions_pass_mode(vx, vy, vz, "tracker_ch"), m_trk)
        nuke_pass = regions_pass_mode(vx, vy, vz, "nuclear_targets")
        assert bool(nuke_pass[2]) and bool(nuke_pass[11]) and bool(nuke_pass[15])
        assert not bool(nuke_pass[0]) and not bool(nuke_pass[1]) and not bool(nuke_pass[4])
        for i, lbl in enumerate(got_vec):
            assert region_passes_mode(lbl, "all") == (lbl != "OutOfFiducial")


class TestSidebandSubtractionAndBleedThrough:
    """Verify US/DS CH sideband masks, background subtraction, and MC bleed-through matrix."""

    def test_plastic_sideband_masks_and_subtraction_uncertainty(self):
        # Events in Target 1 Fe (u150 <= 180), its US/DS CH sidebands, and Target 1 Pb sector (u150 >= 230)
        vx = np.array([150.0, 150.0, 150.0, -300.0, -300.0, 150.0])
        vy = np.array([0.0, 0.0, 0.0, 100.0, 100.0, 0.0])
        vz = np.array([4480.0, 4380.0, 4560.0, 4380.0, 4560.0, 7000.0])

        t1_fe_mask = target_region_mask(vx, vy, vz, "target_1_fe")
        us_fe, ds_fe = plastic_sideband_masks(vx, vy, vz, "target_1_fe", apply_transverse_sector=True)
        assert t1_fe_mask.tolist() == [True, False, False, False, False, False]
        assert us_fe.tolist() == [False, True, False, False, False, False]
        assert ds_fe.tolist() == [False, False, True, False, False, False]

        # Full-plane sidebands ignore transverse sector cut while preserving apothem
        us_all, ds_all = plastic_sideband_masks(vx, vy, vz, "target_1_fe", apply_transverse_sector=False)
        assert us_all.tolist() == [False, True, False, True, False, False]
        assert ds_all.tolist() == [False, False, True, False, True, False]

        # Binned sideband subtraction with propagated statistical + scale uncertainty
        raw = np.array([200.0, 150.0])
        us_c = np.array([40.0, 20.0])
        ds_c = np.array([60.0, 40.0])
        sub = subtract_plastic_sideband(
            raw,
            us_c,
            ds_c,
            us_scale=0.5,
            ds_scale=0.5,
            us_scale_err=0.05,
            ds_scale_err=0.05,
            region_name="Target1_Fe",
        )
        assert np.allclose(sub["net_counts"], [150.0, 120.0])
        expected_var0 = 200.0 + 0.25 * 40.0 + 0.25 * 60.0 + (40.0 * 0.05) ** 2 + (60.0 * 0.05) ** 2
        assert math.isclose(sub["total_uncertainty"][0], math.sqrt(expected_var0), rel_tol=1e-12)
        assert math.isclose(sub["total_net"], 270.0, rel_tol=1e-12)
        json.dumps(sub, allow_nan=False)

    def test_mc_plastic_sideband_scales_calibration_and_fallback(self):
        # Water target (5170..5420 mm) surrounded by thick US (5080..5170) and DS (5420..5515) CH
        # 20 true H2O events + 6 CH bleed-through inside water; 30 CH in US; 60 CH in DS
        n_w_sig = 20
        n_w_ch = 6
        n_us_ch = 30
        n_ds_ch = 60

        vx = np.zeros(n_w_sig + n_w_ch + n_us_ch + n_ds_ch, dtype=np.float64)
        vy = np.zeros_like(vx)
        vz = np.concatenate(
            [
                np.full(n_w_sig + n_w_ch, 5300.0),
                np.full(n_us_ch, 5120.0),
                np.full(n_ds_ch, 5460.0),
            ]
        )
        mc_z = np.concatenate(
            [
                np.full(n_w_sig, 8, dtype=np.int64),
                np.full(n_w_ch, 6, dtype=np.int64),
                np.full(n_us_ch + n_ds_ch, 6, dtype=np.int64),
            ]
        )

        scales = compute_mc_plastic_sideband_scales(vx, vy, vz, mc_z, "water_target")
        assert scales["region"] == "water_target"
        assert scales["us_fallback_used"] is False
        assert scales["ds_fallback_used"] is False
        assert math.isclose(scales["n_ch_in_target"], 6.0)
        assert math.isclose(scales["n_ch_in_us"], 30.0)
        assert math.isclose(scales["n_ch_in_ds"], 60.0)
        assert math.isclose(scales["us_scale"], 0.5 * (6.0 / 30.0), rel_tol=1e-12)
        assert math.isclose(scales["ds_scale"], 0.5 * (6.0 / 60.0), rel_tol=1e-12)
        assert scales["us_scale_err"] > 0.0 and scales["ds_scale_err"] > 0.0

        # Calibrated subtraction recovers exact 20 signal events (vs -19 with naive 0.5/0.5!)
        sub_cal = subtract_plastic_sideband(
            n_w_sig + n_w_ch,
            n_us_ch,
            n_ds_ch,
            us_scale=scales["us_scale"],
            ds_scale=scales["ds_scale"],
            us_scale_err=scales["us_scale_err"],
            ds_scale_err=scales["ds_scale_err"],
            region_name="water_target",
        )
        assert math.isclose(sub_cal["total_net"], 20.0, rel_tol=1e-12)
        json.dumps(scales, allow_nan=False)

        # Zero-sideband fallback safety
        empty_scales = compute_mc_plastic_sideband_scales(
            np.array([0.0]), np.array([0.0]), np.array([5300.0]), np.array([8]), "water_target"
        )
        assert empty_scales["us_fallback_used"] is True
        assert empty_scales["ds_fallback_used"] is True
        assert math.isclose(empty_scales["us_scale"], 0.5)
        assert math.isclose(empty_scales["ds_scale"], 0.5)

        # Target 3 Carbon up to 4990 mm with true_vtx_z isolation of CH bleed-through
        t3_vx = np.array([150.0, 150.0, 150.0, 150.0])
        t3_vy = np.array([100.0, 100.0, 100.0, 100.0])
        t3_vz = np.array([4983.8, 4910.0, 4850.0, 5030.0])
        t3_tvz = np.array([4983.8, 4880.0, 4850.0, 5030.0])
        t3_z = np.array([6, 6, 6, 6])
        t3_scales = compute_mc_plastic_sideband_scales(
            t3_vx, t3_vy, t3_vz, t3_z, "target_3_c", true_vtx_z=t3_tvz
        )
        assert math.isclose(t3_scales["n_total_in_target"], 2.0)
        assert math.isclose(t3_scales["n_ch_in_target"], 1.0)
        assert math.isclose(t3_scales["us_scale"], 0.5)
        assert math.isclose(t3_scales["ds_scale"], 0.5)

    def test_target_bleed_through_migration_and_mc_target_z(self):
        # 4 events reconstructed in Target1_Fe (u150 <= 180):
        # 2 true Target1_Fe (Z=26), 1 CH bleed-through from PlasticSideband_US (Z=6),
        # 1 wrong-target from Target1_Pb (u150 >= 230, Z=82)
        vx = np.array([120.0, 140.0, 110.0, 40.0, 0.0, 0.0])
        vy = np.array([10.0, -20.0, 5.0, 15.0, 0.0, 0.0])
        vz = np.array([4485.0, 4490.0, 4455.0, 4480.0, 5250.0, 7000.0])
        mc_z = np.array([26, 26, 6, 82, 8, 6])

        tvx = np.array([120.0, 140.0, 110.0, -300.0, 0.0, 0.0])
        tvy = np.array([10.0, -20.0, 5.0, 100.0, 0.0, 0.0])
        tvz = np.array([4485.0, 4490.0, 4420.0, 4480.0, 5250.0, 7000.0])

        diag = compute_target_bleed_through(
            vx,
            vy,
            vz,
            mc_z,
            true_vtx_x=tvx,
            true_vtx_y=tvy,
            true_vtx_z=tvz,
        )
        assert diag["true_vertex_used"] is True
        assert diag["region_order"] == list(CANONICAL_DETECTOR_REGIONS)

        t1fe = diag["per_region"]["Target1_Fe"]
        assert math.isclose(t1fe["total_weighted_events"], 4.0)
        assert math.isclose(t1fe["region_purity"], 0.50)
        assert math.isclose(t1fe["material_z_purity"], 0.50)
        assert math.isclose(t1fe["ch_bleed_through_fraction"], 0.25)
        assert math.isclose(t1fe["wrong_target_fraction"], 0.25)
        assert t1fe["mc_target_z_counts"]["Fe_Z26"] == 2.0
        assert t1fe["mc_target_z_counts"]["C_Z6"] == 1.0
        assert t1fe["mc_target_z_counts"]["Pb_Z82"] == 1.0

        # Also works without true_vtx_* using mc_targetZ diagnostics
        diag_noz = compute_target_bleed_through(vx, vy, vz, mc_z)
        assert diag_noz["true_vertex_used"] is False
        assert math.isclose(diag_noz["per_region"]["Target1_Fe"]["ch_bleed_through_fraction"], 0.25)
        assert math.isclose(diag_noz["per_region"]["Target1_Fe"]["wrong_target_fraction"], 0.25)
        json.dumps(diag, allow_nan=False)
        json.dumps(diag_noz, allow_nan=False)


class TestCppHarvesterAlignmentAndBridge:
    """Verify 1:1 geometry sync with C++17 harvester and updated root6_bridge parsing."""

    def test_cpp_harvester_geometry_and_new_histograms_aligned(self):
        env = detect_root6_environment(repo_root=REPO_ROOT)
        assert env["cpp_source_present"] is True
        assert "detected_platforms" in env
        for plat in ("conda", "msys2", "windows_native", "wsl", "docker"):
            assert plat in env["detected_platforms"]

        cpp_text = Path(env["cpp_source_path"]).read_text(encoding="utf-8")
        # Synchronized geometry constants & labels
        assert f"{MINERVA_APOTHEM_MM:.1f}" in cpp_text
        assert f"{MINERVA_SEAM_BUFFER_MM:.1f}" in cpp_text
        assert "205.0" in cpp_text
        assert "4990.0" in cpp_text
        assert "5080.0" in cpp_text
        assert "PlasticSideband_US" in cpp_text
        assert "PlasticSideband_DS" in cpp_text
        assert "PlasticSideband_US_DS" in cpp_text
        assert "h_recoil_e" in cpp_text
        assert "h_target_bleedthrough" in cpp_text
        assert "h_truth_eff_denom_24" in cpp_text
        assert "h_response_24x24" in cpp_text
        assert "truth_chain" in cpp_text

    def test_load_harvested_root6_outputs_parses_phase2_tables(self, tmp_path):
        out_json = tmp_path / "harvest_summary.json"
        out_json.write_text(
            json.dumps(
                {
                    "harvester_backend": "root6_cpp",
                    "sample_kind": "MC",
                    "detector_region_census": {
                        "Tracker_CH": {"all_events": 1000, "selected_events": 500},
                        "PlasticSideband_US": {"all_events": 120, "selected_events": 45},
                        "PlasticSideband_DS": {"all_events": 130, "selected_events": 55},
                        "PlasticSideband_US_DS": {"all_events": 250, "selected_events": 100},
                    },
                    "recoil_e_spectrum_gev": {
                        "edges_gev": [0.0, 0.5, 1.0],
                        "n_valid_events": 500,
                        "mean_gev": 0.42,
                        "counts": [310, 190],
                    },
                    "target_bleedthrough": {
                        "region_names": ["Tracker_CH", "Target1_Fe"],
                        "matrix_reco_x_true": [[500, 1], [0, 40]],
                    },
                    "truth_tree_summary": {
                        "truth_tree_present": True,
                        "n_truth_entries": 2000,
                        "n_truth_processed": 2000,
                        "n_truth_signal": 800,
                        "truth_eff_denom_24": [30] * 24,
                    },
                    "response_24x24": {
                        "n_migration_entries": 500,
                        "matrix_24x24": np.eye(24, dtype=int).tolist(),
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded = load_harvested_root6_outputs(out_json)
        tables = loaded["parsed_tables"]
        assert tables["plastic_sideband_counts"]["PlasticSideband_US"]["selected_events"] == 45
        assert tables["plastic_sideband_counts"]["PlasticSideband_DS"]["selected_events"] == 55
        assert tables["plastic_sideband_counts"]["PlasticSideband_US_DS"]["selected_events"] == 100
        assert tables["h_recoil_e"]["counts"] == [310, 190]
        assert tables["h_target_bleedthrough"]["matrix_reco_x_true"][0][0] == 500
        assert tables["truth_counts"]["n_truth_signal"] == 800
        assert len(tables["truth_counts"]["truth_eff_denom_24"]) == 24
        assert tables["h_response_24x24"]["n_migration_entries"] == 500

    def test_remote_uri_detection_helper(self):
        assert _is_remote_root_uri("root://fndcadoor.fnal.gov:1095/pnfs/test.root") is True
        assert _is_remote_root_uri("https://fndcadoor.fnal.gov:2880/test.root") is True
        assert _is_remote_root_uri("C:/dataset/minerva/run.root") is False

    def test_mc_tune_branch_classification_distinguishes_sys_and_flux_from_mnvtune(self):
        base_mc_branches = [
            "mc_incomingE",
            "mc_intType",
            "mc_targetZ",
            "truth_genie_wgt_MaCCQE",
            "truth_genie_wgt_NormCCRES",
            "mc_cvweight_totalFlux",
            "mc_ppfx1_cvweight",
            "mc_cvweight_totalXsec",
        ]
        res = _classify_mc_tune_branches(base_mc_branches)
        assert res["genie_base_mc_present"] is True
        assert res["mnvtune_v1_weights_present"] is False
        assert res["mnvtune_v1_weight_branches"] == []
        assert res["genie_sys_weight_branches"] == [
            "truth_genie_wgt_MaCCQE",
            "truth_genie_wgt_NormCCRES",
        ]
        assert res["cv_flux_weight_branches"] == [
            "mc_cvweight_totalFlux",
            "mc_ppfx1_cvweight",
        ]
        assert res["cv_xsec_weight_branches"] == ["mc_cvweight_totalXsec"]

        tuned_branches = [*base_mc_branches, "wgt_flux_and_cv", "rpa_wgt"]
        res_tuned = _classify_mc_tune_branches(tuned_branches)
        assert res_tuned["mnvtune_v1_weights_present"] is True
        assert res_tuned["mnvtune_v1_weight_branches"] == ["rpa_wgt", "wgt_flux_and_cv"]


@pytest.mark.skipif(
    not (REAL_RUN10066.is_file() and HAS_UPROOT and HAS_AWKWARD),
    reason="Real MINERvA run00010066 ROOT file and uproot/awkward required",
)
def test_real_run00010066_tracker_ch_cutflow_and_two_tree_io():
    """Verify exact Tracker_CH cutflow (6,304 -> 2,658 -> 1,656 -> 843) on real DATA."""
    import awkward as ak

    info = inspect_minerva_anatuple(REAL_RUN10066)
    assert info["is_mc"] is False
    assert info["genie_base_mc_present"] is False
    assert info["reco_tree"]["name"] == "MasterAnaDev"
    assert info["reco_tree"]["num_entries"] == 6304
    assert info["truth_tree"]["present"] is False
    assert math.isclose(info["meta_tree"]["POT_Used"], 2.049772e17, rel_tol=1e-4)

    pot = read_root_meta_pot(REAL_RUN10066)
    assert math.isclose(pot["POT_Used"], 2.049772e17, rel_tol=1e-4)

    branches = [
        "vtx",
        "isMinosMatchTrack",
        "MasterAnaDev_minos_trk_qp",
        "phys_n_dead_discr_pair_upstream_prim_track_proj",
        "MasterAnaDev_leptonE",
        "muon_theta",
    ]
    bundle = iter_minerva_two_tree(REAL_RUN10066, reco_branches=branches, step_size=2500)
    assert bundle["truth_stream"] is None

    n_total = 0
    n_z = 0
    n_ap = 0
    n_selected = 0
    n_upstream_targets = 0
    for chunk in bundle["reco_stream"]:
        n_ev = int(len(chunk))
        n_total += n_ev
        vtx = np.asarray(ak.to_numpy(chunk["vtx"]), dtype=np.float64)
        vx, vy, vz = vtx[:, 0], vtx[:, 1], vtx[:, 2]

        in_z = np.isfinite(vz) & (vz >= 5980.0) & (vz <= 8422.0)
        n_z += int(np.sum(in_z))

        in_trk = target_region_mask(vx, vy, vz, "tracker_ch")
        assert np.array_equal(in_trk, regions_pass_mode(vx, vy, vz, "tracker_ch"))
        n_ap += int(np.sum(in_trk))

        n_upstream_targets += int(np.sum(regions_pass_mode(vx, vy, vz, "nuclear_targets")))

        minos = np.asarray(ak.to_numpy(chunk["isMinosMatchTrack"]), dtype=np.float64).ravel() == 1.0
        qp = np.asarray(ak.to_numpy(chunk["MasterAnaDev_minos_trk_qp"]), dtype=np.float64).ravel() < 0.0
        tdead = (
            np.asarray(ak.to_numpy(chunk["phys_n_dead_discr_pair_upstream_prim_track_proj"]), dtype=np.float64).ravel()
            <= 1.0
        )

        lep = np.asarray(ak.to_numpy(chunk["MasterAnaDev_leptonE"]), dtype=np.float64)
        scale_e = 1e-3 if float(np.nanmedian(np.abs(lep[:, 3]))) > 100.0 else 1.0
        emu = lep[:, 3] * scale_e
        th_rad = np.asarray(ak.to_numpy(chunk["muon_theta"]), dtype=np.float64).ravel()
        th_deg = np.degrees(th_rad)
        pmu = np.sqrt(np.maximum(emu * emu - 0.1056583755 ** 2, 0.0))
        pz = pmu * np.cos(th_rad)

        sel = in_trk & minos & qp & tdead & (th_deg < 20.0) & (pz > 1.5) & (pz < 60.0)
        n_selected += int(np.sum(sel))

    assert n_total == 6304
    assert n_z == 2658
    assert n_ap == 1656
    assert n_selected == 843
    assert n_upstream_targets > 0


@pytest.mark.skipif(
    not (REAL_RUN110040.is_file() and HAS_UPROOT and HAS_AWKWARD),
    reason="Real MINERvA Playlist 1A MC run00110040 ROOT file and uproot/awkward required",
)
def test_real_run00110040_passive_target_sector_purities():
    """Verify real GEANT4 mc_targetZ purities across Targets 1-5 on run00110040 MC."""
    import uproot

    with uproot.open(str(REAL_RUN110040)) as rf:
        arrs = rf["MasterAnaDev"].arrays(["vtx", "mc_vtx", "mc_targetZ"], library="np")
    vtx = np.asarray(arrs["vtx"], dtype=np.float64)
    mc_vtx = np.asarray(arrs["mc_vtx"], dtype=np.float64)
    mc_z = np.asarray(arrs["mc_targetZ"], dtype=np.int64)

    diag = compute_target_bleed_through(
        vtx[:, 0],
        vtx[:, 1],
        vtx[:, 2],
        mc_z,
        true_vtx_x=mc_vtx[:, 0],
        true_vtx_y=mc_vtx[:, 1],
        true_vtx_z=mc_vtx[:, 2],
    )
    per = diag["per_region"]
    assert per["Target1_Fe"]["material_z_purity"] >= 0.80
    assert per["Target1_Pb"]["material_z_purity"] >= 0.85
    assert per["Target2_Fe"]["material_z_purity"] >= 0.80
    assert per["Target2_Pb"]["material_z_purity"] >= 0.85
    assert per["Target3_C"]["material_z_purity"] >= 0.90
    assert per["Target3_Fe"]["material_z_purity"] >= 0.80
    assert per["Target3_Pb"]["material_z_purity"] >= 0.80
    assert per["Target4_Pb"]["material_z_purity"] >= 0.65
    assert per["Target5_Fe"]["material_z_purity"] >= 0.60
    assert per["Target5_Pb"]["material_z_purity"] >= 0.70
