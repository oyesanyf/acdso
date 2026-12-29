"""Offline synthetic + CI-guarded real-data tests for acdso.physics.minerva_partb."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from acdso.physics.minerva_partb import (
    compute_passive_nuclear_target_xsec_prep,
    evaluate_external_generator_suite,
    gate0_collaboration_overlap_record,
    probe_playlist_coverage_and_water_playlists,
    run_data_driven_michel_and_highw_sideband,
    run_two_proton_merging_control_sample,
)

MINERVA_DATA_DIR = Path(r"C:\dataset\minerva")
REAL_DATA_SAMPLE = MINERVA_DATA_DIR / "opendata_root" / "MasterAnaDev_data_AnaTuple_run00006038_Playlist.root"
REAL_MC_SAMPLE = MINERVA_DATA_DIR / "opendata_root" / "MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root"
REAL_FLUX_FILE = MINERVA_DATA_DIR / "flux" / "MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root"
REAL_CHANNELS_DIR = MINERVA_DATA_DIR / "channels"
HAS_REAL_MINERVA = (
    REAL_DATA_SAMPLE.is_file()
    and REAL_MC_SAMPLE.is_file()
    and REAL_FLUX_FILE.is_file()
    and REAL_CHANNELS_DIR.is_dir()
)


def _write_partb_synthetic_dataset(tmp_path: Path, *, n_events: int = 400) -> Dict[str, Path]:
    uproot = pytest.importorskip("uproot")
    rng = np.random.default_rng(777)

    # 1. Multi-target NuMI flux ROOT
    flux_path = tmp_path / "flux_targets.root"
    edges = np.linspace(0.0, 20.0, 21)
    centers = 0.5 * (edges[:-1] + edges[1:])
    base_flux = np.exp(-0.5 * ((centers - 5.5) / 2.0) ** 2) * 1e-6
    with uproot.recreate(str(flux_path)) as rf:
        rf["flux_ch"] = (base_flux, edges)
        rf["flux_carbon"] = (base_flux * 1.02, edges)
        rf["flux_iron"] = (base_flux * 0.97, edges)
        rf["flux_lead"] = (base_flux * 0.99, edges)
        rf["flux_water"] = (base_flux * 1.01, edges)

    # 2. Channels dir with NukeCC1pip + CCinc + CCDIS
    channels_dir = tmp_path / "channels"
    (channels_dir / "NukeCC1pip").mkdir(parents=True, exist_ok=True)
    pt_edges = np.array([0.0, 0.15, 0.25, 0.40, 0.70, 1.00, 1.50, 2.50, 4.50])
    (channels_dir / "NukeCC1pip" / "NukeCC1pip_CH_ptmu.txt").write_text(
        "\n".join(f"{pt_edges[i]} {pt_edges[i + 1]} 1e-40 2e-41" for i in range(8)) + "\n",
        encoding="utf-8",
    )
    (channels_dir / "CCinc").mkdir(parents=True, exist_ok=True)
    (channels_dir / "CCinc" / "CCinc_Fe56_CH_ratio_x_data.csv").write_text(
        "0.0 0.1 1.05 0.04\n0.1 0.3 0.95 0.03\n0.3 0.7 0.88 0.05\n",
        encoding="utf-8",
    )

    # 3. Synthetic MC + DATA AnaTuples with Michel, pion_score1, W_exp, 2-proton tracks, VertexTrackMultiplicity
    pt = rng.uniform(0.10, 2.10, size=n_events)
    pz = rng.uniform(3.5, 14.0, size=n_events)
    e_mu = np.sqrt(pt ** 2 + pz ** 2 + 0.105658 ** 2)
    theta_mu = np.arctan2(pt, pz)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_events)
    px_b = pt * np.cos(phi)
    py_b = pt * np.sin(phi)
    c_t, s_t = np.cos(0.05887), np.sin(0.05887)
    py_d = c_t * py_b - s_t * pz
    pz_d = s_t * py_b + c_t * pz
    lep_mev = np.column_stack([px_b, py_d, pz_d, e_mu]) * 1000.0
    vtx = np.column_stack(
        [
            rng.uniform(-350.0, 350.0, size=n_events),
            rng.uniform(-350.0, 350.0, size=n_events),
            rng.uniform(6100.0, 8200.0, size=n_events),
            np.zeros(n_events),
        ]
    )
    w_exp_mev = rng.choice([1150.0, 1550.0, 2100.0], size=n_events, p=[0.45, 0.30, 0.25])
    recoil_mev = rng.uniform(250.0, 1800.0, size=n_events)
    enu_mev = e_mu * 1000.0 + recoil_mev
    int_type = np.where(w_exp_mev < 1400.0, 1, np.where(w_exp_mev < 1800.0, 2, 3)).astype(np.int32)
    n_michel = np.where(w_exp_mev < 1400.0, rng.choice([0, 1], size=n_events, p=[0.85, 0.15]), rng.choice([0, 1, 2], size=n_events, p=[0.50, 0.38, 0.12])).astype(np.int32)
    pi_sc1 = np.where(n_michel >= 1, rng.uniform(0.45, 0.95, size=n_events), -9999.0)

    # Primary & secondary protons (many 2-proton events in W<1.4, 0-Michel)
    p_t = rng.uniform(140.0, 480.0, size=n_events)
    p_sc = np.full(n_events, 0.65, dtype=np.float64)
    p_px = rng.uniform(-120.0, 120.0, size=n_events)
    p_py = rng.uniform(-120.0, 120.0, size=n_events)
    p_pz = rng.uniform(450.0, 850.0, size=n_events)
    p_th = np.arccos(p_pz / np.sqrt(p_px ** 2 + p_py ** 2 + p_pz ** 2))

    has_sec = rng.random(n_events) < 0.45
    sec_t = [[float(rng.uniform(140.0, 340.0))] if has_sec[i] else [] for i in range(n_events)]
    sec_sc = [[0.55] if has_sec[i] else [] for i in range(n_events)]
    sec_px = [[float(rng.uniform(-180.0, 180.0))] if has_sec[i] else [] for i in range(n_events)]
    sec_py = [[float(rng.uniform(-180.0, 180.0))] if has_sec[i] else [] for i in range(n_events)]
    sec_pz = [[float(rng.uniform(350.0, 700.0))] if has_sec[i] else [] for i in range(n_events)]
    sec_th = [[0.35] if has_sec[i] else [] for i in range(n_events)]

    fs_pdg = [[13, 2212, 2212] if has_sec[i] else ([13, 2212, 211] if n_michel[i] >= 1 else [13, 2212]) for i in range(n_events)]
    fs_e = [[float(e_mu[i] * 1000.0), 1200.0, 1150.0] if len(r) == 3 else [float(e_mu[i] * 1000.0), 1200.0] for i, r in enumerate(fs_pdg)]
    fs_px = [[float(px_b[i] * 1000.0), 100.0, -80.0] if len(r) == 3 else [float(px_b[i] * 1000.0), 100.0] for i, r in enumerate(fs_pdg)]
    fs_py = [[float(py_d[i] * 1000.0), 50.0, 110.0] if len(r) == 3 else [float(py_d[i] * 1000.0), 50.0] for i, r in enumerate(fs_pdg)]
    fs_pz = [[float(pz_d[i] * 1000.0), 700.0, 620.0] if len(r) == 3 else [float(pz_d[i] * 1000.0), 700.0] for i, r in enumerate(fs_pdg)]

    genie_7 = np.ones((n_events, 7), dtype=np.float64)
    genie_7[:, 2] = 0.90
    genie_7[:, 4] = 1.12

    reco_mc: Dict[str, Any] = {
        "eventID": np.arange(n_events, dtype=np.int64),
        "vtx": vtx,
        "isMinosMatchTrack": np.ones(n_events, dtype=np.int32),
        "MasterAnaDev_minos_trk_qp": np.full(n_events, -0.2, dtype=np.float64),
        "phys_n_dead_discr_pair_upstream_prim_track_proj": np.zeros(n_events, dtype=np.int32),
        "MasterAnaDev_leptonE": lep_mev,
        "muon_theta": theta_mu,
        "recoilE_SplineCorrected": recoil_mev,
        "qsquared_recoil": rng.uniform(0.1e6, 1.5e6, size=n_events),
        "MasterAnaDev_W": w_exp_mev,
        "improved_nmichel": n_michel,
        "MasterAnaDev_pion_score1": pi_sc1,
        "MasterAnaDev_proton_T_fromdEdx": p_t,
        "MasterAnaDev_proton_score1": p_sc,
        "MasterAnaDev_proton_theta_fromdEdx": p_th,
        "MasterAnaDev_proton_Px_fromdEdx": p_px,
        "MasterAnaDev_proton_Py_fromdEdx": p_py,
        "MasterAnaDev_proton_Pz_fromdEdx": p_pz,
        "MasterAnaDev_sec_protons_T_fromdEdx": sec_t,
        "MasterAnaDev_sec_protons_proton_scores1": sec_sc,
        "MasterAnaDev_sec_protons_theta_fromdEdx": sec_th,
        "MasterAnaDev_sec_protons_Px_fromdEdx": sec_px,
        "MasterAnaDev_sec_protons_Py_fromdEdx": sec_py,
        "MasterAnaDev_sec_protons_Pz_fromdEdx": sec_pz,
        "VertexTrackMultiplicity": np.where(has_sec, 3, 2).astype(np.int32),
        "n_anchored_short_trk_prongs": np.where(has_sec, 1, 0).astype(np.int32),
        "mc_incomingE": enu_mev,
        "mc_intType": int_type,
        "mc_targetZ": np.full(n_events, 6, dtype=np.int32),
        "mc_current": np.ones(n_events, dtype=np.int32),
        "mc_incoming": np.full(n_events, 14, dtype=np.int32),
        "mc_vtx": vtx,
        "mc_primFSLepton": lep_mev,
        "mc_FSPartPDG": fs_pdg,
        "mc_FSPartE": fs_e,
        "mc_FSPartPx": fs_px,
        "mc_FSPartPy": fs_py,
        "mc_FSPartPz": fs_pz,
        "mc_cvweight_total": np.ones(n_events, dtype=np.float64),
        "truth_genie_wgt_MaRES": genie_7,
        "truth_genie_wgt_NormDISCC": genie_7,
    }

    mc_file = tmp_path / "MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root"
    with uproot.recreate(str(mc_file)) as rf:
        rf["Meta"] = {"POT_Used": np.array([2.0e18]), "POT_Total": np.array([2.0e18])}
        rf["MasterAnaDev"] = reco_mc

    data_only = {k: v for k, v in reco_mc.items() if not k.startswith("mc_") and not k.startswith("truth_")}
    data_file = tmp_path / "MasterAnaDev_data_AnaTuple_run00006038_Playlist.root"
    with uproot.recreate(str(data_file)) as rf:
        rf["Meta"] = {"POT_Used": np.array([2.0e18]), "POT_Total": np.array([2.0e18])}
        rf["MasterAnaDev"] = data_only

    return {
        "flux_path": flux_path,
        "channels_dir": channels_dir,
        "mc_file": mc_file,
        "data_file": data_file,
    }


def test_probe_playlist_coverage_and_water_playlists_offline(tmp_path: Path) -> None:
    odir = tmp_path / "opendata_root"
    odir.mkdir()
    (odir / "MasterAnaDev_data_AnaTuple_run00006038_Playlist.root").write_bytes(b"stub")
    (odir / "MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root").write_bytes(b"stub")
    (odir / "playlist1a_data_manifest.json").write_text(
        json.dumps({"n_files_pulled": 33, "n_empty_subruns": 2, "aggregate_pot_used": 1.383e19}),
        encoding="utf-8",
    )
    (odir / "playlist1a_mc_manifest.json").write_text(
        json.dumps({"n_files_pulled": 10, "aggregate_pot_used": 9.977e19}),
        encoding="utf-8",
    )
    d_pl = tmp_path / "MAD_DATA.txt"
    m_pl = tmp_path / "MAD_MC.txt"
    d_pl.write_text("\n".join(f"root://fnal/d_{i}.root" for i in range(253)) + "\n", encoding="utf-8")
    m_pl.write_text("\n".join(f"root://fnal/m_{i}.root" for i in range(41)) + "\n", encoding="utf-8")

    res = probe_playlist_coverage_and_water_playlists(
        odir,
        d_pl,
        m_pl,
        probe_remote=False,
    )
    assert res["local_coverage"]["data_files_on_disk"] == 1
    assert res["local_coverage"]["mc_files_on_disk"] == 1
    assert res["playlist_totals"]["total_data_uris"] == 253
    assert res["playlist_totals"]["total_mc_uris"] == 41
    assert res["water_playlist_assessment"]["playlist_1a_water_filled"] is False
    assert json.dumps(res, allow_nan=False)


def test_evaluate_external_generator_suite_with_matrix_and_mismatches(tmp_path: Path) -> None:
    ds = _write_partb_synthetic_dataset(tmp_path, n_events=200)
    resp = np.eye(6, dtype=np.float64) * 0.80
    ac = np.eye(6, dtype=np.float64) * 0.92
    obs_summary: Dict[str, Any] = {
        "pot": {"pot_scale": 1.0},
        "sample_provenance": {"mc_tune_provenance": {"mnvtune_v1_weights_present": False}},
        "channels": {
            "N_p": {
                "response_matrix_24x24": resp.tolist(),
                "folded_spectrum": {
                    "folded_signal": [80.0, 80.0, 80.0, 80.0, 80.0, 80.0],
                    "total_std": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
                },
                "model_truth_xsec": {"GENIE_2_12_base": [100.0] * 6},
                "unblinded_result": {
                    "cross_section": [92.0] * 6,
                    "covariance_summary": {"total_std": [10.0] * 6},
                },
            }
        },
    }
    res = evaluate_external_generator_suite(
        ds["channels_dir"],
        ds["flux_path"],
        obs_summary,
        response_matrix=resp,
        smearing_matrix_ac=ac,
        external_truth_predictions={"test_truth": [100.0] * 6, "bad_len": [1.0, 2.0]},
    )
    assert res["status"] == "computed_public_tools"
    assert res["public_matrix_evaluation"]["response_matrix_applied"] is True
    assert res["public_matrix_evaluation"]["smearing_matrix_ac_applied"] is True
    assert "test_truth" in res["public_matrix_evaluation"]["compatible_models_evaluated"]
    compat_names = {c["dataset"] for c in res["observable_grid_compatibility"]}
    assert "NukeCC1pip/NukeCC1pip_CH_ptmu.txt" in compat_names
    assert "external_truth_predictions[bad_len]" in compat_names
    assert res["generator_availability"]["GENIE_3"]["available"] is False
    assert res["generator_availability"]["MnvTune_v1"]["available"] is False
    assert json.dumps(res, allow_nan=False)


def test_michel_highw_sideband_and_two_proton_control_offline(tmp_path: Path) -> None:
    ds = _write_partb_synthetic_dataset(tmp_path, n_events=500)
    mic_res = run_data_driven_michel_and_highw_sideband(
        [ds["data_file"]],
        [ds["mc_file"]],
    )
    assert mic_res["status"] == "computed_real_data"
    assert mic_res["michel_study"]["categories"]["0_michel"]["data_counts"] > 0
    assert mic_res["high_w_sideband"]["alpha_high_W"] == pytest.approx(1.0, rel=1e-6)
    assert mic_res["high_w_sideband"]["alpha_high_W_genie_syst_err"] > 0.0
    assert mic_res["high_w_sideband"]["signal_region_projection"]["data_w_lt_1p4_events"] > 0
    assert json.dumps(mic_res, allow_nan=False)

    tp_res = run_two_proton_merging_control_sample(
        [ds["data_file"]],
        [ds["mc_file"]],
    )
    assert tp_res["status"] == "computed_real_data"
    assert sum(tp_res["two_proton_pair_control"]["data_counts"]) > 0
    assert tp_res["mc_truth_two_proton_merging"]["n_true_two_proton_events"] > 0
    assert len(tp_res["collaboration_gaps"]) >= 2
    assert json.dumps(tp_res, allow_nan=False)


def test_compute_passive_nuclear_target_xsec_prep_and_gate0(tmp_path: Path) -> None:
    ds = _write_partb_synthetic_dataset(tmp_path, n_events=100)
    nt_payload: Dict[str, Any] = {
        "data_region_counts": {"tracker_ch": 20000.0},
        "mc_region_counts_pot_scaled": {"tracker_ch": 19500.0},
        "sideband_subtraction_data": {
            "target_1_fe": {"total_net": 320.0, "total_uncertainty_sum": 25.0},
            "target_3_c": {"total_net": 280.0, "total_uncertainty_sum": 22.0},
            "target_4_pb": {"total_net": 360.0, "total_uncertainty_sum": 28.0},
        },
        "sideband_subtraction_mc": {
            "target_1_fe": {"total_net": 300.0},
            "target_3_c": {"total_net": 270.0},
            "target_4_pb": {"total_net": 350.0},
        },
        "material_aggregates_and_double_ratios": {
            "C": {"data_net": 280.0, "data_net_err": 22.0, "mc_net_pot_scaled": 270.0, "double_ratio_data_over_mc": 1.01, "double_ratio_err": 0.08},
            "Fe": {"data_net": 320.0, "data_net_err": 25.0, "mc_net_pot_scaled": 300.0, "double_ratio_data_over_mc": 1.04, "double_ratio_err": 0.08},
            "Pb": {"data_net": 360.0, "data_net_err": 28.0, "mc_net_pot_scaled": 350.0, "double_ratio_data_over_mc": 1.00, "double_ratio_err": 0.08},
        },
        "bleed_through_diagnostics": {
            "region_order": ["Target1_Fe", "Target3_C", "Target4_Pb", "Tracker_CH"],
            "matrix_reco_x_true": [
                [280.0, 5.0, 2.0, 20.0],
                [4.0, 260.0, 3.0, 15.0],
                [2.0, 3.0, 340.0, 18.0],
                [5.0, 5.0, 5.0, 19500.0],
            ],
            "per_region": {
                "Target1_Fe": {"region_purity": 0.91, "ch_bleed_through_fraction": 0.06},
                "Target3_C": {"region_purity": 0.92, "ch_bleed_through_fraction": 0.05},
                "Target4_Pb": {"region_purity": 0.94, "ch_bleed_through_fraction": 0.05},
            },
        },
    }
    prep = compute_passive_nuclear_target_xsec_prep(nt_payload, ds["flux_path"])
    assert prep["status"] == "computed_real_data"
    t_c = prep["per_target_geometry_and_T_A"]["target_3_c"]["fiducial_nucleons_T_A"]
    assert 5e28 < t_c < 2e29
    assert prep["per_target_flux_reweighting"]["Fe"]["ratio_to_ch_integrated"] == pytest.approx(0.97, rel=1e-4)
    assert prep["vertex_migration_unfolding_prep"]["condition_number_passive_submatrix"] is not None
    assert json.dumps(prep, allow_nan=False)

    g0 = gate0_collaboration_overlap_record()
    assert g0["human_action_required"] is True
    assert g0["status"] == "PENDING_HUMAN_CONFIRMATION"
    assert json.dumps(g0, allow_nan=False)


@pytest.mark.skipif(not HAS_REAL_MINERVA, reason="Real MINERvA dataset not present on disk")
def test_real_minerva_partb_subset_integration() -> None:
    d_pl = MINERVA_DATA_DIR / "catalog" / "tutorial_ref" / "playlists" / "MAD_minervame1A_DATA_xrd.txt"
    m_pl = MINERVA_DATA_DIR / "catalog" / "tutorial_ref" / "playlists" / "MAD_minervame1A_MC_xrd.txt"
    cov = probe_playlist_coverage_and_water_playlists(
        MINERVA_DATA_DIR / "opendata_root",
        d_pl,
        m_pl,
        probe_remote=False,
    )
    assert cov["local_coverage"]["data_files_on_disk"] >= 33
    assert cov["local_coverage"]["mc_files_on_disk"] >= 10

    mic = run_data_driven_michel_and_highw_sideband(
        [REAL_DATA_SAMPLE],
        [REAL_MC_SAMPLE],
        entry_stop_data=8000,
        entry_stop_mc=20000,
    )
    assert mic["michel_study"]["categories"]["0_michel"]["data_counts"] > 0
    assert mic["high_w_sideband"]["alpha_high_W"] is not None

    tp = run_two_proton_merging_control_sample(
        [REAL_DATA_SAMPLE],
        [REAL_MC_SAMPLE],
        entry_stop_data=8000,
        entry_stop_mc=20000,
    )
    assert tp["evidence"]["data_2p_pairs"] >= 0.0
    assert json.dumps(mic, allow_nan=False)
    assert json.dumps(tp, allow_nan=False)
