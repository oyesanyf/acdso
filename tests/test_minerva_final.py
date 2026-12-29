"""Offline unit & integration tests for the MINERvA Playlist 1A Final streaming engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from acdso.physics.minerva_final import (
    ALL_GENIE_KNOBS,
    StreamingEfficiencyAndPidAccumulator,
    StreamingHigherResonanceAccumulator,
    StreamingMultiUniverseChannel,
    StreamingNuclearTargetAccumulator,
    StreamingObservableAccumulator,
    _split_half_parity,
    extract_genie_knob_pm1,
    extract_ppfx_universe_ratios,
    extract_reco_tracks_masteranadev,
    run_minerva_final_analysis,
)
from acdso.physics.unfolding import MultiplicityGridSpec


def test_extract_genie_knob_pm1_handles_7shift_sentinels_and_3shift() -> None:
    ak = pytest.importorskip("awkward")
    chunk = ak.Array(
        {
            "truth_genie_wgt_FrAbs_N": [
                [-9999999.0, -9999999.0, 0.85, 1.0, 1.15, -9999999.0, -9999999.0],
                [-9999999.0, -9999999.0, -9999999.0, 1.0, 1.22, -9999999.0, -9999999.0],
            ],
            "truth_genie_wgt_MaRES": [
                [0.90, 1.0, 1.10],
                [0.80, 1.0, 1.25],
            ],
        }
    )
    fields = {"truth_genie_wgt_FrAbs_N", "truth_genie_wgt_MaRES"}
    dn_f, up_f, pres_f = extract_genie_knob_pm1(chunk, fields, "FrAbs_N", 2)
    assert pres_f is True
    assert dn_f[0] == pytest.approx(0.85)
    assert dn_f[1] == pytest.approx(1.0)  # sentinel neutralized
    assert up_f[0] == pytest.approx(1.15)
    assert up_f[1] == pytest.approx(1.22)

    dn_m, up_m, pres_m = extract_genie_knob_pm1(chunk, fields, "MaRES", 2)
    assert pres_m is True
    assert np.allclose(dn_m, [0.90, 0.80])
    assert np.allclose(up_m, [1.10, 1.25])

    dn_x, up_x, pres_x = extract_genie_knob_pm1(chunk, fields, "MissingKnob", 2)
    assert pres_x is False
    assert np.allclose(dn_x, [1.0, 1.0])
    assert np.allclose(up_x, [1.0, 1.0])


def test_extract_ppfx_universe_ratios_and_sentinel_guard() -> None:
    ak = pytest.importorskip("awkward")
    chunk = ak.Array(
        {
            "mc_ppfx1_cvweight": [1.0, 2.0, -999.0],
            "mc_wgt_ppfx1_Total": [
                [1.1, 0.9, 1.05],
                [2.2, 1.8, -5.0],
                [1.0, 1.0, 1.0],
            ],
        }
    )
    ratios, n_u = extract_ppfx_universe_ratios(chunk, {"mc_ppfx1_cvweight", "mc_wgt_ppfx1_Total"}, 3, max_universes=10)
    assert ratios is not None
    assert n_u == 3
    assert ratios.shape == (3, 3)
    assert np.allclose(ratios[0], [1.1, 0.9, 1.05])
    assert np.allclose(ratios[1], [1.1, 0.9, 1.0])  # negative entry neutralized to 1.0
    assert np.allclose(ratios[2], [1.0, 1.0, 1.0])  # invalid cvweight neutralized to 1.0

    # Also verify MINERvA fixed-point 1e7-scaled PPFX universe decoding (real Playlist 1A format)
    chunk_1e7 = ak.Array(
        {
            "mc_ppfx1_cvweight": [0.95, 1.05],
            "mc_wgt_ppfx1_Total": [
                [9.5e6 * 1.07, 9.5e6 * 0.93, 9.5e6 * 1.02],
                [1.05e7 * 0.96, 1.05e7 * 1.08, 1.05e7 * 1.00],
            ],
        }
    )
    r7, n7 = extract_ppfx_universe_ratios(chunk_1e7, {"mc_ppfx1_cvweight", "mc_wgt_ppfx1_Total"}, 2, max_universes=10)
    assert r7 is not None and n7 == 3
    assert np.allclose(r7[0], [1.07, 0.93, 1.02], rtol=1e-5)
    assert np.allclose(r7[1], [0.96, 1.08, 1.00], rtol=1e-5)

def test_split_half_parity_bit_synchronized_across_trees() -> None:
    e_vals = np.array([3.51234, 6.24567, 4.90123, 8.11111], dtype=np.float64)
    vtx_vals = np.array(
        [
            [10.0, -20.0, 6100.123, 0.0],
            [50.0, 30.0, 7250.456, 0.0],
            [-15.0, 5.0, 6800.789, 0.0],
            [0.0, 0.0, 8100.321, 0.0],
        ],
        dtype=np.float64,
    )
    truth_chunk = {"mc_incomingE": e_vals, "mc_vtx": vtx_vals}
    # Reco tree holds a subset in a different order (simulating reco selection)
    reco_chunk = {"mc_incomingE": e_vals[[2, 0]], "mc_vtx": vtx_vals[[2, 0]]}
    p_truth = _split_half_parity(truth_chunk, {"mc_incomingE", "mc_vtx"}, 4, 0)
    p_reco = _split_half_parity(reco_chunk, {"mc_incomingE", "mc_vtx"}, 2, 999)
    assert p_reco[0] == p_truth[2]
    assert p_reco[1] == p_truth[0]


def test_extract_reco_tracks_masteranadev_primary_secondary_blind_and_birks() -> None:
    ak = pytest.importorskip("awkward")
    chunk = ak.Array(
        {
            # Event 0: primary proton (T=200, score=0.40, theta=25 deg) + 1 sec proton (T=150, score=0.35, theta=30 deg)
            # Event 1: primary in blind zone (theta=85 deg -> rejected!) + 1 sec pion-like (T=120, score=0.05, theta=20 deg -> N_p=0, N_ch=1)
            # Event 2: primary low T=105 MeV with Birks bias -20 MeV -> drops below 100 MeV on birks shift!
            "MasterAnaDev_proton_T_fromdEdx": [200.0, 250.0, 105.0],
            "MasterAnaDev_proton_score1": [0.40, 0.60, 0.50],
            "MasterAnaDev_proton_theta_fromdEdx": [np.radians(25.0), np.radians(85.0), np.radians(20.0)],
            "MasterAnaDev_proton_E_Birks_bias": [-5.0, 0.0, -20.0],
            "MasterAnaDev_proton_score1_Birks_bias": [0.0, 0.0, -0.05],
            "MasterAnaDev_sec_protons_T_fromdEdx": [[150.0], [120.0], []],
            "MasterAnaDev_sec_protons_proton_scores1": [[0.35], [0.05], []],
            "MasterAnaDev_sec_protons_theta_fromdEdx": [[np.radians(30.0)], [np.radians(20.0)], []],
            "MasterAnaDev_sec_protons_E_Birks_bias": [[0.0], [0.0], []],
            "MasterAnaDev_sec_protons_score1_Birks_bias": [[0.0], [0.0], []],
        }
    )
    nom = extract_reco_tracks_masteranadev(
        chunk, proton_ke_min_mev=100.0, pion_ke_min_mev=65.0, proton_score_cut=0.20, shift_mode="nominal", return_vectors=True
    )
    assert nom["backend"] == "masteranadev_dedicated_tracks"
    assert nom["n_reco_protons"].tolist() == [2, 0, 1]
    assert nom["n_reco_charged_hadrons"].tolist() == [2, 1, 1]
    # Unit vectors derived from theta_fromdEdx when Px/Py/Pz_fromdEdx are absent
    assert np.allclose(nom["prong_unit_vec"][:, 2], np.cos(np.radians([25.0, 20.0, 30.0, 20.0])))

    birks = extract_reco_tracks_masteranadev(
        chunk, proton_ke_min_mev=100.0, pion_ke_min_mev=65.0, proton_score_cut=0.20, shift_mode="birks", return_vectors=False
    )
    assert birks["n_reco_protons"].tolist() == [2, 0, 0]  # Event 2 dropped below 100 MeV


def _write_synthetic_minerva_final_dataset(
    tmp_path: Path,
    *,
    n_events: int = 2400,
    high_diag: bool = True,
) -> Dict[str, Any]:
    uproot = pytest.importorskip("uproot")
    rng = np.random.default_rng(12345)

    flux_path = tmp_path / "flux.root"
    flux_edges = np.linspace(0.0, 20.0, 21)
    flux_vals = np.exp(-0.5 * ((0.5 * (flux_edges[:-1] + flux_edges[1:]) - 5.5) / 2.0) ** 2) * 1e-6
    with uproot.recreate(str(flux_path)) as rf:
        rf["flux_ch"] = (flux_vals, flux_edges)

    channels_dir = tmp_path / "channels"
    nuke_dir = channels_dir / "NukeCC1pip"
    nuke_dir.mkdir(parents=True, exist_ok=True)
    pt_edges_ref = np.array([0.0, 0.15, 0.25, 0.40, 0.70, 1.00, 1.50, 2.50, 4.50])
    # Match NukeCC1pip schema used by load_gate1_reference_table
    (nuke_dir / "NukeCC1pip_CH_ptmu.txt").write_text(
        "\n".join(f"{pt_edges_ref[i]} {pt_edges_ref[i + 1]} 1e-40 2e-41" for i in range(8)) + "\n",
        encoding="utf-8",
    )
    cov_lines = [" ".join(f"{(4e-82 if i == j else 0.0):.3e}" for j in range(8)) for i in range(8)]
    (nuke_dir / "NukeCC1pip_CH_ptmu_cov_total.txt").write_text("\n".join(cov_lines) + "\n", encoding="utf-8")

    # Build coherent MC (Truth + MasterAnaDev) & DATA files
    pt_bins = np.array([0.0, 0.25, 0.40, 0.55, 0.75, 1.00, 2.50])
    mc_file = tmp_path / "MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root"
    data_file = tmp_path / "MasterAnaDev_data_AnaTuple_run00006038_Playlist.root"

    # Generate balanced population across 24 cells (4 multiplicities x 6 p_T bins),
    # plus a 4% high-p_T tail [2.6, 4.2] GeV/c so all 8 Gate 1 reference bins are populated.
    cell_t = rng.integers(0, 24, size=n_events)
    true_mult = cell_t // 6  # 0, 1, 2, 3
    pt_idx = cell_t % 6
    pt_true = rng.uniform(pt_bins[pt_idx] + 0.02, pt_bins[pt_idx + 1] - 0.02)
    n_tail = max(16, n_events // 25)
    pt_true[-n_tail:] = rng.uniform(2.6, 4.2, size=n_tail)
    # Ensure every generated muon satisfies theta_mu < 20 deg cleanly across all 24 cells + [2.5, 4.5] tail
    pz_min = np.maximum(3.0, pt_true / np.tan(np.radians(17.5)))
    pz_true = rng.uniform(pz_min, pz_min + 6.0)
    e_mu_true = np.sqrt(pt_true ** 2 + pz_true ** 2 + 0.105658 ** 2)
    theta_mu_rad = np.arctan2(pt_true, pz_true)
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n_events)
    px_b = pt_true * np.cos(phi)
    py_b = pt_true * np.sin(phi)
    # Exact inverse of _rotate_detector_to_beam_frame (py_b = c*py_d + s*pz_d, pz_b = -s*py_d + c*pz_d)
    c_t, s_t = np.cos(0.05887), np.sin(0.05887)
    py_d = c_t * py_b - s_t * pz_true
    pz_d = s_t * py_b + c_t * pz_true
    lep_mev = np.column_stack([px_b, py_d, pz_d, e_mu_true]) * 1000.0

    # Place 85% in Tracker_CH, 15% in Target 1 Fe / Target 2 Pb for nuclear target test
    vx = rng.uniform(-300.0, 300.0, size=n_events)
    vy = rng.uniform(-300.0, 300.0, size=n_events)
    vz = rng.uniform(6100.0, 8200.0, size=n_events)
    tgt_z = np.full(n_events, 6, dtype=np.int32)
    n_t1 = n_events // 10
    vz[:n_t1] = rng.uniform(4470.0, 4492.0, size=n_t1)
    vx[:n_t1] = rng.uniform(250.0, 500.0, size=n_t1)
    tgt_z[:n_t1] = 26
    vtx = np.column_stack([vx, vy, vz, np.zeros(n_events)])

    enu_mev = (e_mu_true + rng.uniform(0.4, 2.5, size=n_events)) * 1000.0
    int_type = rng.choice([1, 2, 3, 8], size=n_events, p=[0.30, 0.35, 0.25, 0.10]).astype(np.int32)
    w_exp_mev = rng.choice([1150.0, 1550.0, 2200.0], size=n_events, p=[0.45, 0.25, 0.30])
    recoil_mev = np.maximum(enu_mev - e_mu_true * 1000.0, 200.0)

    # Build true FS protons matching true_mult
    fs_pdg = []
    fs_e = []
    fs_px = []
    fs_py = []
    fs_pz = []
    # Reconstructed primary + secondary protons
    p_t_dedx = np.full(n_events, -999.0, dtype=np.float64)
    p_sc1 = np.full(n_events, -1.0, dtype=np.float64)
    p_th = np.full(n_events, -1.0, dtype=np.float64)
    p_birks_e = np.zeros(n_events, dtype=np.float64)
    p_birks_s = np.zeros(n_events, dtype=np.float64)
    sec_t = []
    sec_sc = []
    sec_th = []
    sec_be = []
    sec_bs = []

    mp_mev = 938.272
    for i in range(n_events):
        m = int(true_mult[i])
        # Truth particles
        pdgs = [13]
        es = [float(e_mu_true[i] * 1000.0)]
        pxs = [float(px_b[i] * 1000.0)]
        pys = [float(py_d[i] * 1000.0)]
        pzs = [float(pz_d[i] * 1000.0)]
        ke_list = [float(rng.uniform(140.0, 460.0)) for _ in range(m)]
        for k in range(m):
            ke = ke_list[k]
            p_tot = float(np.sqrt((ke + mp_mev) ** 2 - mp_mev ** 2))
            th_r = np.radians(18.0 + 12.0 * k)
            pdgs.append(2212)
            es.append(ke + mp_mev)
            pxs.append(p_tot * np.sin(th_r))
            pys.append(0.0)
            pzs.append(p_tot * np.cos(th_r))
        fs_pdg.append(pdgs)
        fs_e.append(es)
        fs_px.append(pxs)
        fs_py.append(pys)
        fs_pz.append(pzs)

        # Reco multiplicity: high_diag -> ~88% diagonal retention; low_diag -> collapses N>=2 to 1
        if high_diag:
            r_m = m if rng.random() < 0.88 else max(0, m - 1)
        else:
            r_m = min(m, 1) if (m >= 2 and rng.random() < 0.85) else m

        if r_m >= 1:
            p_t_dedx[i] = ke_list[0] if ke_list else 260.0
            p_sc1[i] = 0.65
            p_th[i] = np.radians(18.0)
            p_birks_e[i] = -6.0
            p_birks_s[i] = -0.03
        st_i = [ke_list[k + 1] if (k + 1) < len(ke_list) else 260.0 for k in range(max(0, r_m - 1))]
        sec_t.append(st_i)
        sec_sc.append([0.68] * len(st_i))
        sec_th.append([np.radians(30.0 + 10.0 * k) for k in range(len(st_i))])
        sec_be.append([-4.0] * len(st_i))
        sec_bs.append([-0.02] * len(st_i))

    ppfx_u = rng.normal(1.0, 0.04, size=(n_events, 10)).clip(0.5, 1.5)
    genie_7 = np.ones((n_events, 7), dtype=np.float64)
    genie_7[:, 2] = 0.92
    genie_7[:, 4] = 1.08

    truth_dict: Dict[str, Any] = {
        "eventID": np.arange(n_events, dtype=np.int64),
        "mc_incomingE": enu_mev,
        "mc_intType": int_type,
        "mc_targetZ": tgt_z,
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
        "mc_cvweight_totalFlux": np.ones(n_events, dtype=np.float64),
        "mc_cvweight_totalXsec": np.ones(n_events, dtype=np.float64),
        "mc_ppfx1_cvweight": np.ones(n_events, dtype=np.float64),
        "mc_wgt_ppfx1_Total": ppfx_u,
    }
    for kn in ("MaCCQE", "MaRES", "FrAbs_N", "MFP_N", "NormDISCC"):
        truth_dict[f"truth_genie_wgt_{kn}"] = genie_7

    # Reco tree keeps 80% of Truth events
    keep_r = rng.random(n_events) < 0.80
    reco_dict: Dict[str, Any] = {
        k: (v[keep_r] if isinstance(v, np.ndarray) else [v[i] for i in range(n_events) if keep_r[i]])
        for k, v in truth_dict.items()
    }
    n_r = int(np.sum(keep_r))
    reco_dict.update(
        {
            "vtx": vtx[keep_r],
            "isMinosMatchTrack": np.ones(n_r, dtype=np.int32),
            "MasterAnaDev_minos_trk_qp": np.full(n_r, -0.2, dtype=np.float64),
            "phys_n_dead_discr_pair_upstream_prim_track_proj": np.zeros(n_r, dtype=np.int32),
            "MasterAnaDev_leptonE": lep_mev[keep_r],
            "muon_theta": theta_mu_rad[keep_r],
            "recoilE_SplineCorrected": recoil_mev[keep_r],
            "MasterAnaDev_W": w_exp_mev[keep_r],
            "improved_nmichel": rng.binomial(1, 0.25, size=n_r).astype(np.int32),
            "MasterAnaDev_proton_T_fromdEdx": p_t_dedx[keep_r],
            "MasterAnaDev_proton_score1": p_sc1[keep_r],
            "MasterAnaDev_proton_theta": p_th[keep_r],
            "MasterAnaDev_proton_theta_fromdEdx": p_th[keep_r],
            "MasterAnaDev_proton_E_Birks_bias": p_birks_e[keep_r],
            "MasterAnaDev_proton_score1_Birks_bias": p_birks_s[keep_r],
            "MasterAnaDev_sec_protons_T_fromdEdx": [sec_t[i] for i in range(n_events) if keep_r[i]],
            "MasterAnaDev_sec_protons_proton_scores1": [sec_sc[i] for i in range(n_events) if keep_r[i]],
            "MasterAnaDev_sec_protons_theta_fromdEdx": [sec_th[i] for i in range(n_events) if keep_r[i]],
            "MasterAnaDev_sec_protons_E_Birks_bias": [sec_be[i] for i in range(n_events) if keep_r[i]],
            "MasterAnaDev_sec_protons_score1_Birks_bias": [sec_bs[i] for i in range(n_events) if keep_r[i]],
            "prong_part_E": [[100.0] for _ in range(n_r)],
            "prong_part_score": [[0.6] for _ in range(n_r)],
            "FailContainedProng": np.zeros(n_r, dtype=np.int32),
        }
    )

    with uproot.recreate(str(mc_file)) as rf:
        rf["Meta"] = {"POT_Used": np.array([2.0e18]), "POT_Total": np.array([2.0e18])}
        rf["Truth"] = truth_dict
        rf["MasterAnaDev"] = reco_dict

    # Data file has only reco branches (no MC truth/weights)
    data_only = {k: v for k, v in reco_dict.items() if not k.startswith("mc_") and not k.startswith("truth_")}
    with uproot.recreate(str(data_file)) as rf:
        rf["Meta"] = {"POT_Used": np.array([2.0e18]), "POT_Total": np.array([2.0e18])}
        rf["MasterAnaDev"] = data_only

    return {
        "mc_file": mc_file,
        "data_file": data_file,
        "flux_path": flux_path,
        "channels_dir": channels_dir,
    }


def test_run_minerva_final_analysis_unblinded_end_to_end(tmp_path: Path) -> None:
    ds = _write_synthetic_minerva_final_dataset(tmp_path, n_events=2400, high_diag=True)
    out_dir = tmp_path / "out_unblinded"
    res = run_minerva_final_analysis(
        data_files=[ds["data_file"]],
        mc_files=[ds["mc_file"]],
        flux_path=ds["flux_path"],
        channels_dir=ds["channels_dir"],
        output_dir=out_dir,
        generate_plots=True,
    )
    assert len(res["figures"]) == 8
    for fpath in res["figures"].values():
        assert Path(fpath).is_file() and Path(fpath).stat().st_size > 1000
    assert res["gate0"]["passed"] is True
    assert res["gate1"]["reference_comparison"]["gate1_verdict"]["passed"] is True
    c_np = res["channels"]["N_p"]
    assert c_np["is_unblinded"] is True
    assert c_np["mode"] == "unblinded_differential_cross_section"
    assert c_np["unblinded_result"]["sum_rule_check"] is not None
    assert "GENIE_2_12_base" in c_np["unblinded_result"]["model_comparisons"]
    assert res["higher_resonance_w14_18"]["regimes"]["higher_res_1p4_to_1p8_gev"]["data_events"] > 0
    assert res["nuclear_targets"]["water_target_empty_in_mc"] is True
    assert (out_dir / "minerva_final_results.json").is_file()
    parsed = json.loads((out_dir / "minerva_final_results.json").read_text(encoding="utf-8"))
    assert parsed["sample_provenance"]["n_ppfx_flux_universes"] == 10


def test_run_minerva_final_analysis_strictly_fail_closed_folded_fallback(tmp_path: Path) -> None:
    ds = _write_synthetic_minerva_final_dataset(tmp_path, n_events=1800, high_diag=False)
    out_dir = tmp_path / "out_fallback"
    res = run_minerva_final_analysis(
        data_files=[ds["data_file"]],
        mc_files=[ds["mc_file"]],
        flux_path=ds["flux_path"],
        channels_dir=ds["channels_dir"],
        output_dir=out_dir,
        generate_plots=True,
    )
    assert len(res["figures"]) == 8
    for fpath in res["figures"].values():
        assert Path(fpath).is_file() and Path(fpath).stat().st_size > 1000
    assert res["gate1"]["reference_comparison"]["gate1_verdict"]["passed"] is True
    c_np = res["channels"]["N_p"]
    assert c_np["is_unblinded"] is False
    assert c_np["mode"] == "folded_spectrum_with_public_response_fallback"
    assert "VERIFIED FAIL-CLOSED" in c_np["fail_closed_verification"]
    assert "forward_folded_model_comparisons" in c_np["folded_spectrum"]
    assert "GENIE_2_12_base" in c_np["folded_spectrum"]["forward_folded_model_comparisons"]
    assert len(c_np["response_matrix_24x24"]) == 24
    assert len(c_np["response_matrix_18x18"]) == 18


def test_streaming_accumulators_empty_and_zero_weight_edge_cases() -> None:
    obs = StreamingObservableAccumulator("pt", [0.0, 0.5, 1.0], "GeV/c")
    obs.add_data(np.array([], dtype=np.float64))
    obs.add_mc(np.array([np.nan]), np.array([1.0]))
    fin = obs.finalize(1.0)
    assert fin["data_counts"] == [0.0, 0.0]

    eff = StreamingEfficiencyAndPidAccumulator()
    eff = StreamingEfficiencyAndPidAccumulator()
    assert float(eff.pid_edges[24]) == 0.6
    eff_fin = eff.finalize()
    assert eff_fin["two_proton_vertex_merging"]["n_true_two_proton_events"] == 0.0

    tgt = StreamingNuclearTargetAccumulator()
    tgt_fin = tgt.finalize(1.0)
    assert tgt_fin["data_region_counts"]["tracker_ch"] == 0.0

    hr = StreamingHigherResonanceAccumulator()
    hr_fin = hr.finalize(1.0)
    assert hr_fin["regimes"]["higher_res_1p4_to_1p8_gev"]["data_events"] == 0.0

    ch = StreamingMultiUniverseChannel(MultiplicityGridSpec.minerva_default())
    assert ch.n_cells == 24
    assert len(ALL_GENIE_KNOBS) == 17


def test_final_slides_deck_has_exactly_12_declarative_slides(tmp_path: Path) -> None:
    import importlib.util

    exp_path = Path(__file__).resolve().parents[1] / "scripts" / "export_bryan_slides.py"
    spec = importlib.util.spec_from_file_location("export_bryan_slides", exp_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    dummy_fin = {
        "sample_provenance": {
            "n_data_subruns": 33,
            "n_mc_subruns": 10,
            "data_reco_entries": 429836,
            "data_tracker_ch_selected": 55426,
            "mc_reco_entries": 1864934,
            "mc_truth_entries": 5441363,
            "mc_tracker_ch_selected": 437720,
            "n_ppfx_flux_universes": 100,
            "genie_xsec_knobs_active": ["MaCCQE", "MaRES"],
            "genie_fsi_knobs_active": ["FrAbs_N"],
        },
        "pot": {"data_POT_Used": 1.6e19, "mc_POT_Used": 1.0e20},
        "frozen_selection_thresholds": {"proton_ke_min_mev": 150.0, "pion_ke_min_mev": 150.0, "proton_score_cut": 0.23},
        "gate0": {"passed": True},
        "gate1": {
            "observables": {"enu_reco": {"data_counts": [100.0], "mc_base_pot_scaled": [100.0], "reduced_chi2": 1.0}},
            "reference_comparison": {"gate1_verdict": {"passed": True, "details": {"chi2_summary": {"absolute": {"reduced_chi2": 0.8}, "shape_only": {"reduced_chi2": 0.7}}}}},
        },
        "efficiency_pid_and_merging": {
            "proton_score_optimization": {"optimal_threshold": 0.18, "optimal_eff_times_purity": 0.381, "optimal_efficiency": 0.719, "optimal_purity": 0.530},
            "two_proton_vertex_merging": {"n_true_two_proton_events": 1000.0, "merged_to_1_fraction": 0.3, "resolved_to_2_fraction": 0.5},
        },
        "channels": {
            "N_p": {"is_unblinded": False, "gate2_verdict": {"passed": False, "summary": "fallback", "details": {"stability_diagnostics": {"min_diagonal_fraction": 0.1}}}, "folded_spectrum": {"covariance_summary": {"source_summary": {"total": {"rms_frac_err": 0.12}}}, "forward_folded_model_comparisons": {"GENIE_2_12_base": {"absolute": {"reduced_chi2": 1.2}, "shape_only": {"reduced_chi2": 1.0}}}}},
            "N_ch": {"is_unblinded": False, "gate2_verdict": {"passed": False, "summary": "fallback", "details": {"stability_diagnostics": {"min_diagonal_fraction": 0.2}}}, "folded_spectrum": {"covariance_summary": {"source_summary": {"total": {"rms_frac_err": 0.10}}}, "forward_folded_model_comparisons": {"GENIE_2_12_base": {"absolute": {"reduced_chi2": 1.1}, "shape_only": {"reduced_chi2": 0.9}}}}},
        },
        "higher_resonance_w14_18": {"regimes": {"higher_res_1p4_to_1p8_gev": {"data_events": 6000.0, "data_share": 0.2, "mc_pot_scaled_events": 5900.0, "data_over_mc": 1.02, "genie_channel_composition": {"RES": {"fraction": 0.5}, "DIS": {"fraction": 0.35}, "QE": {"fraction": 0.05}, "2p2h": {"fraction": 0.1}}}}},
        "nuclear_targets": {
            "bleed_through_diagnostics": {"per_region": {"Tracker_CH": {"region_purity": 0.97}}},
            "material_aggregates_and_double_ratios": {
                "C": {"data_net": 500.0, "data_net_err": 30.0, "mc_net_pot_scaled": 510.0, "double_ratio_data_over_mc": 0.98, "double_ratio_err": 0.06},
                "Fe": {"data_net": 2000.0, "data_net_err": 60.0, "mc_net_pot_scaled": 1950.0, "double_ratio_data_over_mc": 1.03, "double_ratio_err": 0.04},
                "Pb": {"data_net": 2500.0, "data_net_err": 70.0, "mc_net_pot_scaled": 2400.0, "double_ratio_data_over_mc": 1.04, "double_ratio_err": 0.04},
            },
        },
        "published_nuclear_suite": {
            "channels_dir": "C:/dataset/minerva/channels",
            "mc_predictions": {},
            "mc_target_summary": {},
            "cc0pi": {},
            "cccoh": {},
            "ccdis": {},
            "ccinc": {},
            "nukecc0pi_2d": {},
            "nukecc1pip": {},
        },
    }
    slides = mod._final_slides_spec(tmp_path, dummy_fin)
    assert len(slides) == 12
    md_path, html_path = mod.write_final_slides_files(tmp_path, dummy_fin)
    md_text = md_path.read_text(encoding="utf-8")
    html_text = html_path.read_text(encoding="utf-8")
    assert "## Slide 1." in md_text and "## Slide 12." in md_text and "## Slide 13." not in md_text
    assert "Slide 1 / 12" in html_text and "Slide 12 / 12" in html_text
    assert "0.23" in md_text and "0.18" in md_text
    assert "https://github.com/oyesanyf/acdso" in md_text
    assert '<a href="https://github.com/oyesanyf/acdso"' in html_text
    assert "https://github.com/oyesanyf/acdso/blob/main/docs/minerva_final/README.md" in html_text
    assert "https://github.com/oyesanyf/acdso/tree/main/cpp/root6_minerva_harvester" in html_text
    assert "?" not in md_text  # Strictly declarative, zero questions asking Bryan for directions

    # Also verify build_final_readme cleanly handles Nit #1 (0.23 vs 0.18), Nit #2 (filtered baseline keys), and Section 8 Roadmap
    run_path = Path(__file__).resolve().parents[1] / "scripts" / "run_minerva_final_analysis.py"
    run_spec = importlib.util.spec_from_file_location("run_minerva_final_analysis", run_path)
    assert run_spec is not None and run_spec.loader is not None
    run_mod = importlib.util.module_from_spec(run_spec)
    run_spec.loader.exec_module(run_mod)
    readme_text = run_mod.build_final_readme(dummy_fin)
    assert "0.23" in readme_text and "0.18" in readme_text
    assert "`cc0pi, cccoh, ccdis, ccinc, nukecc0pi_2d, nukecc1pip`" in readme_text
    assert "channels_dir" not in readme_text and "mc_predictions" not in readme_text
    assert "## 8. Pilot Scope & Publication Roadmap" in readme_text

    # Verify Slide 5 has no self-contradictory phrasing when Gate 1 fails vs untuned GENIE 2.12.6
    import copy

    dummy_fail_g1 = copy.deepcopy(dummy_fin)
    dummy_fail_g1["gate1"]["reference_comparison"]["gate1_verdict"]["passed"] = False  # type: ignore[index]
    slides_fail = mod._final_slides_spec(tmp_path, dummy_fail_g1)
    slide5_text = slides_fail[4][0] + "\n" + "\n".join(slides_fail[4][1])
    assert "FAIL vs. untuned GENIE" in slide5_text
    assert "FAIL — Inclusive Data" not in slide5_text and "reproduces GENIE" not in slide5_text


def test_truth_hadrons_rotate_detector_to_beam_frame() -> None:
    """Verify mc_FSPartPx/Py/Pz are rotated by +0.05887 rad into the NuMI beam frame."""
    import math
    from acdso.physics.minerva_phase2 import NUMI_BEAM_TILT_RAD, extract_truth_hadrons

    # Construct a proton at theta_beam = 69.0 deg along +Y_beam -> outside [70, 110] deg blind zone,
    # whereas in detector coordinates theta_det ~ 72.37 deg -> would wrongly be rejected if unrotated!
    th_beam = math.radians(69.0)
    pmag = 800.0
    px_b = 0.0
    py_b = pmag * math.sin(th_beam)
    pz_b = pmag * math.cos(th_beam)
    c, s = math.cos(NUMI_BEAM_TILT_RAD), math.sin(NUMI_BEAM_TILT_RAD)
    # Inverse rotation (beam -> detector)
    py_d = c * py_b - s * pz_b
    pz_d = s * py_b + c * pz_b
    e_p = math.sqrt(pmag * pmag + 938.272013 ** 2)

    # Test Python list fallback path
    py_chunk = {
        "mc_FSPartPDG": [[2212]],
        "mc_FSPartE": [[e_p]],
        "mc_FSPartPx": [[px_b]],
        "mc_FSPartPy": [[py_d]],
        "mc_FSPartPz": [[pz_d]],
    }
    res_py = extract_truth_hadrons(py_chunk, proton_ke_min_mev=150.0)
    assert res_py["part_theta_deg"][0] == pytest.approx(69.0, abs=1e-4)
    assert res_py["n_true_protons"].tolist() == [1]

    # Test vectorized Awkward path
    ak = pytest.importorskip("awkward")
    ak_chunk = {k: ak.Array(v) for k, v in py_chunk.items()}
    res_ak = extract_truth_hadrons(ak_chunk, proton_ke_min_mev=150.0)
    assert res_ak["part_theta_deg"][0] == pytest.approx(69.0, abs=1e-4)
    assert res_ak["n_true_protons"].tolist() == [1]


def test_secondary_proton_primary_referenced_bias_decoding() -> None:
    """Verify Fermilab MasterAnaDev primary-referenced sec_protons_*_bias encoding decodes cleanly."""
    ak = pytest.importorskip("awkward")
    # Primary: T=500, s=0.10 (below 0.23 score cut -> not counted as proton)
    # Secondary: ev0 (T=220, s=0.28), ev1 (T=152, s=0.80) — both above 0.23 score cut!
    # Fermilab encoding stores (T_sec_shifted - T_prim_nom) and (s_sec_shifted - s_prim_nom):
    #   Birks:      ev1 T_sec=145 -> eb = 145 - 500 = -355 (< 150 MeV); s_sec=0.29 / 0.81 -> sb = +0.19 / +0.71
    #   BetheBloch: ev0 s_sec=0.26 / ev1 0.77 -> sb = +0.16 / +0.67
    #   BetheDown:  ev0 s_sec=0.18 (drops -0.10 below 0.23 cut!) -> sb = 0.18 - 0.10 = +0.08
    chunk = ak.Array(
        {
            "MasterAnaDev_proton_T_fromdEdx": [500.0, 500.0],
            "MasterAnaDev_proton_score1": [0.10, 0.10],
            "MasterAnaDev_proton_theta_fromdEdx": [np.radians(20.0), np.radians(20.0)],
            "MasterAnaDev_proton_E_Birks_bias": [0.0, 0.0],
            "MasterAnaDev_proton_score1_Birks_bias": [0.0, 0.0],
            "MasterAnaDev_proton_E_BetheBloch_biasUp": [0.0, 0.0],
            "MasterAnaDev_proton_score1_BetheBloch_biasUp": [0.0, 0.0],
            "MasterAnaDev_proton_E_BetheBloch_biasDown": [0.0, 0.0],
            "MasterAnaDev_proton_score1_BetheBloch_biasDown": [0.0, 0.0],
            "MasterAnaDev_sec_protons_T_fromdEdx": [[220.0], [152.0]],
            "MasterAnaDev_sec_protons_proton_scores1": [[0.28], [0.80]],
            "MasterAnaDev_sec_protons_theta_fromdEdx": [[np.radians(25.0)], [np.radians(25.0)]],
            "MasterAnaDev_sec_protons_E_Birks_bias": [[-282.0], [-355.0]],  # ev1: 500-355=145 < 150 MeV!
            "MasterAnaDev_sec_protons_score1_Birks_bias": [[0.19], [0.71]],
            "MasterAnaDev_sec_protons_E_BetheBloch_biasUp": [[-278.0], [-346.0]],
            "MasterAnaDev_sec_protons_score1_BetheBloch_biasUp": [[0.16], [0.67]],
            "MasterAnaDev_sec_protons_E_BetheBloch_biasDown": [[-280.0], [-348.0]],
            "MasterAnaDev_sec_protons_score1_BetheBloch_biasDown": [[0.08], [0.67]],  # ev0: 0.10+0.08=0.18 < 0.23!
        }
    )
    nom = extract_reco_tracks_masteranadev(chunk, proton_ke_min_mev=150.0, proton_score_cut=0.23, shift_mode="nominal")
    birks = extract_reco_tracks_masteranadev(chunk, proton_ke_min_mev=150.0, proton_score_cut=0.23, shift_mode="birks")
    bb_up = extract_reco_tracks_masteranadev(chunk, proton_ke_min_mev=150.0, proton_score_cut=0.23, shift_mode="bethe_up")
    bb_dn = extract_reco_tracks_masteranadev(chunk, proton_ke_min_mev=150.0, proton_score_cut=0.23, shift_mode="bethe_down")

    assert nom["n_reco_protons"].tolist() == [1, 1]
    assert birks["n_reco_protons"].tolist() == [1, 0]  # ev1 Birks drops 152 -> 145 MeV (< 150)
    assert bb_up["n_reco_protons"].tolist() == [1, 1]  # NO bogus score collapse!
    assert bb_dn["n_reco_protons"].tolist() == [0, 1]  # ev0 score drops 0.80 -> 0.18 (< 0.23)


def test_folded_covariance_signal_plus_background_same_sign_and_unity_genie_skipped() -> None:
    """Verify folded covariance adds dM + dB with the same sign and excludes unity GENIE knobs from Gate 2."""
    from acdso.physics.minerva_final import _build_channel_systematics_and_results

    grid = MultiplicityGridSpec.minerva_default(max_multiplicity=3, multiplicity_name="N_p")
    ch = StreamingMultiUniverseChannel(grid, max_ppfx_universes=2)

    # Populate minimal 24-cell response with heavy off-diagonal migration (diag_frac = 0.20 < 0.40 even after
    # 18-cell merge) so it stays strictly fail-closed in folded fallback mode, with uniform row sum M_nom=20
    # and background B_nom=50 in every cell. A +10% muon shift raises BOTH M -> 22 (+2) and B -> 55 (+5).
    # Correct residual shift in (D-B)-M is -(2+5) = -7 (frac=7/20=0.35), whereas buggy (dM-dB) gives |2-5|/20=0.15!
    t_ones = np.full(24, 100.0)
    mig = np.zeros((24, 24), dtype=np.float64)
    for c in range(24):
        mig[c, c] = 4.0  # 20% diagonal retention -> fails Gate 2 at both 24-cell and 18-cell!
        mig[(c + 6) % 24, c] = 16.0  # 80% off-diagonal across multiplicity slices, uniform row sum = 20.0!
    ch.acc.truth_counts[:] = t_ones
    ch.acc.migration_counts[:] = mig
    ch.acc.background_counts[:] = 50.0
    ch.acc.background_sumw2[:] = 50.0
    ch.truth_a[:] = t_ones * 0.5
    ch.truth_b[:] = t_ones * 0.5
    ch.mig_a[:] = mig * 0.5
    ch.mig_b[:] = mig * 0.5

    # Muon scale up: +10% on both signal (20 -> 22) and background (50 -> 55); dn: -10% (20 -> 18, 50 -> 45)
    ch.mu_mig_up[:] = mig * 1.10
    ch.mu_bkg_up[:] = 55.0
    ch.mu_mig_dn[:] = mig * 0.90
    ch.mu_bkg_dn[:] = 45.0

    # Unity NormDISCC knob must be skipped from Gate 2 alternate models & model comparisons
    ch.genie_present["NormDISCC"] = True
    ch.genie_truth_up["NormDISCC"][:] = t_ones
    ch.genie_truth_dn["NormDISCC"][:] = t_ones
    ch.genie_mig_up["NormDISCC"][:] = mig
    ch.genie_mig_dn["NormDISCC"][:] = mig
    ch.genie_bkg_up["NormDISCC"][:] = 50.0
    ch.genie_bkg_dn["NormDISCC"][:] = 50.0

    data_24 = np.full(24, 70.0)  # D - B = 70 - 50 = 20 = M_nom
    res = _build_channel_systematics_and_results(
        ch,
        data_counts_24=data_24,
        data_cov_24=np.diag(data_24),
        pot_scale=1.0,
        data_pot=1.0e19,
        flux_info={"integrated_flux_cm2_per_pot": 1.0e-10},
        ppfx_flux_scale_per_u=None,
        n_targets=1.0e30,
        gate1_verdict_passed=True,
        gate1_published_xsec_6=None,
        gate1_published_cov_6=None,
        gate0_verdict_dict={"passed": True, "details": {"branch_audit": {"passed": True}}},
        gate_dir=None,
    )
    assert res["is_unblinded"] is False
    # Muon shift on M_nom=20 (+2) + B_nom=50 (+5) => delta = 7.0 => frac err on folded=20 is 7/20 = 0.35 (NOT |2-5|/20 = 0.15!)
    mu_rms = res["folded_spectrum"]["covariance_summary"]["source_summary"]["muon_energy_scale"]["rms_frac_err"]
    assert mu_rms == pytest.approx(0.35, rel=1e-6)
    # Unity NormDISCC must NOT appear as a fake duplicate comparison model
    assert "GENIE_NormDISCC_plus1sig" not in res["folded_spectrum"]["forward_folded_model_comparisons"]

