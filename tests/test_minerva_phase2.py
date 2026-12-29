"""Offline/CI-safe + optional real-dataset integration tests for MINERvA Phase 2."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

import acdso
from acdso.physics import (
    DEFAULT_TRACKER_CH_N_NUCLEONS,
    PHASE2_OBSERVABLE_BINS,
    BlindedCrossSectionGateRunner,
    BlindingViolationError,
    MultiplicityGridSpec,
    ResponseMatrixAccumulator,
    build_real_geant4_response_from_chunks,
    compile_published_nuclear_target_suite,
    compute_data_vs_mc_observable_comparison,
    compute_inclusive_selection_mask,
    extract_masteranadev_kinematics,
    extract_reco_prongs,
    extract_truth_hadrons,
    generate_phase2_figures,
    inspect_mc_tune_branches,
    load_constrained_me_flux,
    load_gate1_reference_table,
    map_genie_int_type_to_channels,
    match_truth_reco_hadrons,
    run_gate1_data_vs_mc_suite,
    run_gate2_on_geant4_response,
    run_minerva_phase2_pipeline,
    run_shared_nuclear_target_loop,
)
from acdso.physics.cli_runner import _run_wiener_svd_real_spectrum_benchmark

HAS_UPROOT = importlib.util.find_spec("uproot") is not None
HAS_AWKWARD = importlib.util.find_spec("awkward") is not None
try:
    import matplotlib as _mpl

    _mpl.use("Agg")
    import matplotlib.pyplot as _plt  # noqa: F401

    HAS_MATPLOTLIB = True
except Exception:  # noqa: BLE001
    HAS_MATPLOTLIB = False

MINERVA_DATA_DIR = Path(r"C:\dataset\minerva")
REAL_DATA_RUN10066 = MINERVA_DATA_DIR / "opendata_root" / "MasterAnaDev_data_AnaTuple_run00010066_Playlist.root"
REAL_FLUX_FILE = MINERVA_DATA_DIR / "flux" / "MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root"
REAL_CHANNELS_DIR = MINERVA_DATA_DIR / "channels"
MC_FILES_ON_DISK = (
    sorted((MINERVA_DATA_DIR / "opendata_root").glob("MasterAnaDev_mc_*.root"))
    if (MINERVA_DATA_DIR / "opendata_root").is_dir()
    else []
)


def _make_synthetic_two_tree_mc(
    n_truth: int = 1200,
    seed: int = 2026,
    *,
    with_tune_weights: bool = False,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Build deterministic in-memory Truth and MasterAnaDev MC chunks following real MINERvA schemas."""
    rng = np.random.RandomState(seed)

    # Generate true CC nu_mu signal events inside Tracker_CH + small upstream passive targets
    in_tracker = rng.uniform(0.0, 1.0, size=n_truth) < 0.85
    tvx = rng.uniform(-450.0, 450.0, size=n_truth)
    tvy = rng.uniform(-450.0, 450.0, size=n_truth)
    tvz = np.where(in_tracker, rng.uniform(6050.0, 8350.0, size=n_truth), rng.uniform(4460.0, 4510.0, size=n_truth))
    # Ensure passive target events stay clear of 25mm x-seam
    tvx = np.where((~in_tracker) & (np.abs(tvx) < 40.0), 120.0, tvx)
    mc_tz = np.where(in_tracker, 6, np.where(tvx > 0.0, 26, 82))

    # True muon kinematics in NuMI beam frame (GeV), stored in detector frame in mc_primFSLepton / MasterAnaDev_leptonE
    true_pt = rng.uniform(0.08, 1.80, size=n_truth)
    true_pz = rng.uniform(2.0, 15.0, size=n_truth)
    true_phi = rng.uniform(0.0, 2.0 * math.pi, size=n_truth)
    mpx_b = true_pt * np.cos(true_phi)
    mpy_b = true_pt * np.sin(true_phi)
    mpz_b = true_pz
    c_tilt = math.cos(0.05887)
    s_tilt = math.sin(0.05887)
    mpx = mpx_b
    mpy = c_tilt * mpy_b - s_tilt * mpz_b
    mpz = s_tilt * mpy_b + c_tilt * mpz_b
    mpmag = np.sqrt(mpx * mpx + mpy * mpy + mpz * mpz)
    me = np.sqrt(mpmag * mpmag + 0.1056583755 ** 2)
    mc_lep = np.column_stack([mpx, mpy, mpz, me]) * 1000.0  # MeV (detector frame)

    mc_int = rng.choice([1, 2, 3, 4, 8], size=n_truth, p=[0.32, 0.30, 0.24, 0.04, 0.10])
    mc_cur = np.ones(n_truth, dtype=np.int32)
    mc_inc = np.full(n_truth, 14, dtype=np.int32)

    # Final-state protons & pions in MeV
    pdg_rows = []
    e_rows = []
    px_rows = []
    py_rows = []
    pz_rows = []
    recoil_mev = np.zeros(n_truth, dtype=np.float64)

    for i in range(n_truth):
        n_p = int(rng.choice([0, 1, 2, 3], p=[0.30, 0.42, 0.20, 0.08]))
        n_pi = int(rng.choice([0, 1], p=[0.65, 0.35]))
        pdgs = []
        es = []
        pxs = []
        pys = []
        pzs = []
        e_had_tot = 150.0
        for _ in range(n_p):
            ke_mev = float(rng.uniform(160.0, 550.0))
            e_tot = ke_mev + 938.272013
            pmag = math.sqrt(e_tot * e_tot - 938.272013 ** 2)
            th = float(rng.uniform(0.15, 0.95))  # active forward cone (<55 deg)
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            pdgs.append(2212)
            es.append(e_tot)
            pxs.append(pmag * math.sin(th) * math.cos(ph))
            pys.append(pmag * math.sin(th) * math.sin(ph))
            pzs.append(pmag * math.cos(th))
            e_had_tot += ke_mev
        for _ in range(n_pi):
            ke_mev = float(rng.uniform(60.0, 400.0))
            e_tot = ke_mev + 139.57039
            pmag = math.sqrt(e_tot * e_tot - 139.57039 ** 2)
            th = float(rng.uniform(0.10, 0.85))
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            pdgs.append(211)
            es.append(e_tot)
            pxs.append(pmag * math.sin(th) * math.cos(ph))
            pys.append(pmag * math.sin(th) * math.sin(ph))
            pzs.append(pmag * math.cos(th))
            e_had_tot += ke_mev
        recoil_mev[i] = e_had_tot
        pdg_rows.append(pdgs)
        e_rows.append(es)
        px_rows.append(pxs)
        py_rows.append(pys)
        pz_rows.append(pzs)

    enu_true_mev = me * 1000.0 + recoil_mev
    truth_chunk: Dict[str, Any] = {
        "mc_incomingE": enu_true_mev,
        "mc_intType": mc_int,
        "mc_targetZ": mc_tz,
        "mc_current": mc_cur,
        "mc_incoming": mc_inc,
        "mc_vtx": np.column_stack([tvx, tvy, tvz]),
        "mc_primFSLepton": mc_lep,
        "mc_FSPartPDG": pdg_rows,
        "mc_FSPartE": e_rows,
        "mc_FSPartPx": px_rows,
        "mc_FSPartPy": py_rows,
        "mc_FSPartPz": pz_rows,
    }

    # Reconstructed subset (~72% selected in MasterAnaDev reco tree)
    keep = rng.uniform(0.0, 1.0, size=n_truth) < 0.72
    idx_k = np.flatnonzero(keep)
    n_rec = int(idx_k.size)

    lep_rec = mc_lep[idx_k].copy()
    lep_rec[:, :3] += rng.normal(0.0, 25.0, size=(n_rec, 3))
    lep_rec[:, 3] = np.sqrt(np.sum(lep_rec[:, :3] ** 2, axis=1) + 105.6583755 ** 2)
    lep_py_b = c_tilt * lep_rec[:, 1] + s_tilt * lep_rec[:, 2]
    lep_pz_b = -s_tilt * lep_rec[:, 1] + c_tilt * lep_rec[:, 2]
    pmag_r = np.sqrt(lep_rec[:, 0] ** 2 + lep_py_b ** 2 + lep_pz_b ** 2)
    mu_th_r = np.arccos(np.clip(lep_pz_b / np.maximum(pmag_r, 1e-6), -1.0, 1.0))

    prong_e_rows = []
    prong_axis_rows = []
    prong_score_rows = []
    ps1_arr = np.zeros(n_rec, dtype=np.float64)

    for r_i, t_i in enumerate(idx_k):
        pe_r = []
        pax_r = []
        psc_r = []
        for pdg_v, e_v, px_v, py_v, pz_v in zip(
            pdg_rows[t_i], e_rows[t_i], px_rows[t_i], py_rows[t_i], pz_rows[t_i]
        ):
            # 85% prong reconstruction efficiency
            if rng.uniform(0.0, 1.0) > 0.85:
                continue
            mass_v = 938.272013 if pdg_v == 2212 else 139.57039
            ke_v = max(10.0, e_v - mass_v + float(rng.normal(0.0, 10.0)))
            vmag = math.sqrt(px_v * px_v + py_v * py_v + pz_v * pz_v)
            ux = px_v / vmag + float(rng.normal(0.0, 0.03))
            uy = py_v / vmag + float(rng.normal(0.0, 0.03))
            uz = pz_v / vmag + float(rng.normal(0.0, 0.03))
            un = math.sqrt(ux * ux + uy * uy + uz * uz)
            pe_r.append(ke_v)
            pax_r.append([ux / un, uy / un, uz / un])
            sc = float(np.clip(rng.normal(0.80, 0.10) if pdg_v == 2212 else rng.normal(0.22, 0.10), 0.0, 1.0))
            psc_r.append(sc)
        ps1_arr[r_i] = psc_r[0] if psc_r else 0.15
        prong_e_rows.append(pe_r)
        prong_axis_rows.append(pax_r)
        prong_score_rows.append(psc_r)

    reco_chunk: Dict[str, Any] = {
        "vtx": np.column_stack([tvx[idx_k], tvy[idx_k], tvz[idx_k]]),
        "isMinosMatchTrack": np.ones(n_rec, dtype=np.int32),
        "MasterAnaDev_minos_trk_qp": np.full(n_rec, -0.15, dtype=np.float64),
        "phys_n_dead_discr_pair_upstream_prim_track_proj": np.zeros(n_rec, dtype=np.int32),
        "MasterAnaDev_leptonE": lep_rec,
        "muon_theta": mu_th_r,
        "recoilE_SplineCorrected": recoil_mev[idx_k],
        "qsquared_recoil": np.full(n_rec, 4.0e5, dtype=np.float64),
        "MasterAnaDev_W": rng.uniform(1.05, 2.40, size=n_rec),
        "MasterAnaDev_proton_score1": ps1_arr,
        "prong_part_E": prong_e_rows,
        "prong_axis_vector": prong_axis_rows,
        "prong_proton_score": prong_score_rows,
        "mc_incomingE": enu_true_mev[idx_k],
        "mc_intType": mc_int[idx_k],
        "mc_targetZ": mc_tz[idx_k],
        "mc_current": mc_cur[idx_k],
        "mc_incoming": mc_inc[idx_k],
        "mc_vtx": np.column_stack([tvx[idx_k], tvy[idx_k], tvz[idx_k]]),
        "mc_primFSLepton": mc_lep[idx_k],
        "mc_FSPartPDG": [pdg_rows[t_i] for t_i in idx_k],
        "mc_FSPartE": [e_rows[t_i] for t_i in idx_k],
        "mc_FSPartPx": [px_rows[t_i] for t_i in idx_k],
        "mc_FSPartPy": [py_rows[t_i] for t_i in idx_k],
        "mc_FSPartPz": [pz_rows[t_i] for t_i in idx_k],
    }
    if with_tune_weights:
        reco_chunk["wgt_flux_and_cv"] = rng.uniform(0.92, 1.08, size=n_rec)
        reco_chunk["truth_genie_wgt_MaCCQE"] = rng.uniform(0.95, 1.05, size=n_rec)

    return truth_chunk, reco_chunk


class TestTwoTreeAccumulatorContract:
    """Verify Truth vs MasterAnaDev two-tree efficiency denominator contract in unfolding.py."""

    def test_two_tree_populate_truth_prevents_double_counting(self):
        grid = MultiplicityGridSpec.minerva_default()
        acc = ResponseMatrixAccumulator(grid)

        # Truth tree has 100 signal events across cells
        rng = np.random.RandomState(42)
        true_m_all = rng.choice([0, 1, 2, 3], size=100, p=[0.35, 0.35, 0.20, 0.10])
        true_pt_all = rng.uniform(0.05, 2.40, size=100)
        acc.add_truth_chunk(true_m_all, true_pt_all)
        truth_snapshot = acc.truth_counts.copy()

        # MasterAnaDev reco tree has subset of 70 events -> populate_truth=False must NOT alter truth_counts
        reco_m = np.maximum(0, true_m_all[:70] - rng.choice([0, 1], size=70, p=[0.85, 0.15]))
        reco_pt = np.clip(true_pt_all[:70] + rng.normal(0.0, 0.03, size=70), 0.01, 2.45)
        acc.add_reco_migration_chunk(true_m_all[:70], true_pt_all[:70], reco_m, reco_pt)

        assert np.allclose(acc.truth_counts, truth_snapshot, atol=1e-12)
        built = acc.build(strict_two_tree=True)
        eff = built["efficiency"]
        mig = built["migration_counts"]
        assert bool(np.all((eff >= 0.0) & (eff <= 1.0)))
        assert bool(np.all(np.sum(mig, axis=0) <= built["truth_counts"] + 1e-9))
        assert built["efficiency_contract"]["valid"] is True
        assert built["n_truth_events_processed"] == 100
        assert built["n_reco_mc_events_processed"] == 70

    def test_two_tree_contract_catches_double_counting_violation(self):
        grid = MultiplicityGridSpec.minerva_default()
        acc = ResponseMatrixAccumulator(grid)
        # Accidentally call add_reco_migration_chunk WITHOUT add_truth_chunk -> migration > truth (0)
        acc.add_reco_migration_chunk([0, 1], [0.2, 0.5], [0, 1], [0.2, 0.5])
        with pytest.raises(ValueError, match="Two-tree efficiency contract violated"):
            acc.build(strict_two_tree=True)


class TestMasterAnaDevExtractionAndEnergyFormula:
    """Verify real MasterAnaDev branches, fallback aliases, E_nu = E_mu + E_recoil, and tune provenance."""

    def test_enu_reco_uses_emu_plus_erecoil_not_wexp_placeholder(self):
        # Construct event where E_mu = 4.0 GeV, recoil = 1.2 GeV => E_nu_reco = 5.2 GeV
        # while MasterAnaDev_W = 1.3 GeV (so W_exp - 0.938 would be 0.362 GeV — wrong!)
        chunk = {
            "vtx": np.array([[100.0, 50.0, 7000.0], [-100.0, 20.0, 7500.0]]),
            "isMinosMatchTrack": np.array([1, 1]),
            "MasterAnaDev_minos_trk_qp": np.array([-0.2, -0.1]),
            "phys_n_dead_discr_pair_upstream_prim_track_proj": np.array([0, 1]),
            "MasterAnaDev_leptonE": np.array([[200.0, 100.0, 3992.2, 4000.0], [150.0, -50.0, 2994.4, 3000.0]]),
            "muon_theta": np.array([0.056, 0.053]),
            "recoilE_SplineCorrected": np.array([1200.0, 800.0]),  # MeV
            "qsquared_recoil": np.array([3.5e5, 2.5e5]),
            "MasterAnaDev_W": np.array([1300.0, 1150.0]),  # MeV
            "mc_incomingE": np.array([5300.0, 3900.0]),
            "mc_intType": np.array([1, 8]),
            "mc_targetZ": np.array([6, 6]),
        }
        kin = extract_masteranadev_kinematics(chunk, is_mc=True)
        assert np.allclose(kin["e_mu_gev"], [4.0, 3.0], rtol=1e-6)
        assert np.allclose(kin["e_recoil_gev"], [1.2, 0.8], rtol=1e-6)
        assert np.allclose(kin["e_nu_reco_gev"], [5.2, 3.8], rtol=1e-6)
        assert np.allclose(kin["w_exp_gev"], [1.3, 1.15], rtol=1e-6)
        assert kin["tune_info"]["genie_base_mc_present"] is True
        # No tune weights present -> must NEVER alias base GENIE 2.12 as MnvTune v1
        assert kin["tune_info"]["mnvtune_v1_weights_present"] is False
        assert kin["mnvtune_v1_weight"] is None
        assert kin["mc_channel_label"].tolist() == ["QE", "2p2h"]

    def test_fallback_aliases_and_genie_channel_mapping(self):
        # Fallback scalar aliases (vtx_x/y/z, qp, tdead, muon_pT, muon_pz, recoil_summed_energy)
        chunk = {
            "vtx_x": np.array([100.0, 120.0]),
            "vtx_y": np.array([50.0, -40.0]),
            "vtx_z": np.array([6500.0, 7200.0]),
            "qp": np.array([-0.12, -0.25]),
            "tdead": np.array([0, 0]),
            "muon_pT": np.array([0.45, 0.70]),
            "muon_pz": np.array([4.5, 6.0]),
            "recoil_summed_energy": np.array([0.65, 1.10]),
        }
        kin = extract_masteranadev_kinematics(chunk, is_mc=False)
        sel = compute_inclusive_selection_mask(kin, region="tracker_ch")
        assert int(np.sum(sel["mask"])) == 2
        assert np.all(kin["e_nu_reco_gev"] > 5.0)

        ch_labels = map_genie_int_type_to_channels(np.array([1, 2, 3, 4, 8, 99]))
        assert ch_labels.tolist() == ["QE", "RES", "DIS", "COH", "2p2h", "Other"]

        t_info = inspect_mc_tune_branches(["mc_incomingE", "mc_intType", "mc_targetZ", "wgt_flux_and_cv"])
        assert t_info["genie_base_mc_present"] is True
        assert t_info["mnvtune_v1_weights_present"] is True
        assert t_info["mnvtune_v1_weight_branches"] == ["wgt_flux_and_cv"]

        # Playlist 1A GENIE 2.12 has systematic truth_genie_wgt_* + flux CV weights + totalXsec==1.0, NOT MnvTune v1
        p1a_info = inspect_mc_tune_branches(
            [
                "mc_incomingE",
                "mc_intType",
                "mc_targetZ",
                "mc_cvweight_totalFlux",
                "mc_cvweight_totalXsec",
                "mc_ppfx1_cvweight",
                "truth_genie_wgt_MaCCQE",
                "truth_genie_wgt_NormCCQE",
            ]
        )
        assert p1a_info["genie_base_mc_present"] is True
        assert p1a_info["mnvtune_v1_weights_present"] is False
        assert p1a_info["mnvtune_v1_weight_branches"] == []
        assert "mc_cvweight_totalFlux" in p1a_info["cv_flux_weight_branches"]
        assert "truth_genie_wgt_MaCCQE" in p1a_info["genie_sys_wgt_branches"]

    def test_real_masteranadev_3d_prongs_recoil_q2_and_masked_awkward_truth(self):
        # Verify MasterAnaDev_recoil_E & MasterAnaDev_Q2_Inclusive + 3D prong_part_E[ev][prong][4]
        chunk = {
            "vtx": np.array([[50.0, 20.0, 6800.0], [100.0, -30.0, 7400.0]]),
            "isMinosMatchTrack": np.array([1, 1]),
            "MasterAnaDev_minos_trk_qp": np.array([-0.15, -0.20]),
            "phys_n_dead_discr_pair_upstream_prim_track_proj": np.array([0, 0]),
            "MasterAnaDev_leptonE": np.array([[100.0, 50.0, 3998.0, 4000.0], [120.0, -40.0, 4998.0, 5000.0]]),
            "muon_theta": np.array([0.028, 0.025]),
            "MasterAnaDev_recoil_E": np.array([1500.0, 2200.0]),  # MeV
            "MasterAnaDev_Q2_Inclusive": np.array([450000.0, 820000.0]),  # MeV^2 -> 0.45, 0.82 GeV^2
            "MasterAnaDev_W": np.array([1650.0, 1950.0]),
            "MasterAnaDev_proton_score1": np.array([-9999.0, 0.85]),
            "prong_part_pid": [[13, 2212, -999], [13, 2212, 211]],
            "prong_part_E": [
                [[100.0, 50.0, 3998.0, 4000.0], [-38.07, 56.11, 936.79, 1327.60], [0.0, 0.0, 0.0, 0.0]],
                [[120.0, -40.0, 4998.0, 5000.0], [40.0, 30.0, 800.0, 1235.0], [10.0, -20.0, 400.0, 424.0]],
            ],
            "prong_TotalVisE": [[700.0, 350.0, -999.0], [800.0, 280.0, 190.0]],
            "prong_axis_vector": [
                [[0.025, 0.012], [-999.0, -999.0], [-999.0, -999.0, -999.0, -999.0]],
                [[0.024, -0.008], [0.05, 0.037], [0.025, -0.05]],
            ],
            "prong_dEdXMeanFrontTracker": [[20.0, 4.5, -999.0], [18.0, 5.2, 2.0]],
        }
        kin = extract_masteranadev_kinematics(chunk, is_mc=False)
        assert np.allclose(kin["e_recoil_gev"], [1.5, 2.2], rtol=1e-6)
        assert np.allclose(kin["e_nu_reco_gev"], [5.5, 7.2], rtol=1e-6)
        assert np.allclose(kin["q2_gev2"], [0.45, 0.82], rtol=1e-6)

        # Primary muon (pid=13) & empty [0,0,0,0] sentinel prong must be excluded
        rpr = extract_reco_prongs(chunk, proton_score_cut=0.5)
        assert rpr["n_reco_charged_hadrons"].tolist() == [1, 2]
        assert rpr["n_reco_protons"].tolist() == [1, 1]

        # Event mask filtering must match full unmasked extraction on masked events
        rpr_masked = extract_reco_prongs(chunk, proton_score_cut=0.5, event_mask=np.array([False, True]))
        assert rpr_masked["n_reco_charged_hadrons"].tolist() == [0, 2]
        assert rpr_masked["n_reco_protons"].tolist() == [0, 1]
        assert rpr_masked["prong_event_idx"].tolist() == [1, 1]

        # prong_part_score takes priority over prong_dEdXMeanFrontTracker; -1.0/-999.0 fallback is 0.0
        chunk_ps = {
            "prong_part_E": [
                [[100.0, 50.0, 3998.0, 4000.0], [30.0, 20.0, 800.0, 1235.0], [10.0, -10.0, 400.0, 424.0]]
            ],
            "prong_part_pid": [[13, -999, -999]],
            "prong_part_score": [[0.90, 0.82, -1.0]],
            "prong_dEdXMeanFrontTracker": [[20.0, -999.0, -999.0]],
        }
        rpr_ps = extract_reco_prongs(chunk_ps, proton_score_cut=0.5)
        assert rpr_ps["n_reco_charged_hadrons"].tolist() == [2]
        assert rpr_ps["n_reco_protons"].tolist() == [1]
        assert np.allclose(rpr_ps["prong_proton_score"], [0.82, 0.0], atol=1e-9)

        if HAS_AWKWARD:
            import awkward as ak

            truth_ak = {
                "mc_FSPartPDG": ak.Array([[13, 2212, 2212], [14, 211], [13, 2212]]),
                "mc_FSPartE": ak.Array([[4000.0, 1200.0, 1300.0], [2000.0, 450.0], [3000.0, 1150.0]]),
                "mc_FSPartPx": ak.Array([[100.0, 150.0, -120.0], [0.0, 40.0], [50.0, 80.0]]),
                "mc_FSPartPy": ak.Array([[50.0, 80.0, -90.0], [0.0, -20.0], [30.0, -60.0]]),
                "mc_FSPartPz": ak.Array([[3998.0, 740.0, 870.0], [2000.0, 420.0], [2999.0, 660.0]]),
            }
            full_t = extract_truth_hadrons(truth_ak)
            mask_t = np.array([True, False, True])
            masked_t = extract_truth_hadrons(truth_ak, event_mask=mask_t)
            assert full_t["n_true_protons"].tolist() == [2, 0, 1]
            assert full_t["n_true_charged_pions"].tolist() == [0, 1, 0]
            assert masked_t["n_true_protons"].tolist() == [2, 0, 1]
            assert masked_t["n_true_charged_pions"].tolist() == [0, 0, 0]
            assert np.isfinite(masked_t["two_proton_opening_deg"][0])

    def test_numi_beam_tilt_rotation_muon_prong_exclusion_and_cv_weights(self):
        from acdso.physics.minerva_phase2 import NUMI_BEAM_TILT_RAD, _evaluate_truth_signal_chunk

        # Construct pure beam-frame muon (pt_beam=0.5 GeV along +Y_beam, pz_beam=4.0 GeV)
        # and store detector-frame 4-vector in mc_primFSLepton and MasterAnaDev_leptonE
        px_b, py_b, pz_b = 0.0, 0.50, 4.00
        c, s = math.cos(NUMI_BEAM_TILT_RAD), math.sin(NUMI_BEAM_TILT_RAD)
        py_d = c * py_b - s * pz_b
        pz_d = s * py_b + c * pz_b
        e_mu = math.sqrt(px_b * px_b + py_b * py_b + pz_b * pz_b + 0.1056583755 ** 2)
        beam_th_rad = math.acos(pz_b / math.sqrt(px_b * px_b + py_b * py_b + pz_b * pz_b))

        chunk = {
            "vtx": np.array([[50.0, 20.0, 7000.0], [80.0, -30.0, 7200.0]]),
            "isMinosMatchTrack": np.array([1, 1]),
            "MasterAnaDev_minos_trk_qp": np.array([-0.15, -0.20]),
            "phys_n_dead_discr_pair_upstream_prim_track_proj": np.array([0, 0]),
            "MasterAnaDev_leptonE": np.array([[px_b, py_d, pz_d, e_mu], [px_b, py_d, pz_d, e_mu]]) * 1000.0,
            "muon_theta": np.array([beam_th_rad, beam_th_rad]),
            "MasterAnaDev_recoil_E": np.array([800.0, 900.0]),
            "mc_incomingE": np.array([5000.0, 5100.0]),
            "mc_intType": np.array([1, 1]),
            "mc_targetZ": np.array([6, 6]),
            "mc_current": np.array([1, 1]),
            "mc_incoming": np.array([14, 14]),
            "mc_vtx": np.array([[50.0, 20.0, 7000.0], [80.0, -30.0, 7200.0]]),
            "mc_primFSLepton": np.array([[px_b, py_d, pz_d, e_mu], [px_b, py_d, pz_d, e_mu]]) * 1000.0,
            "mc_cvweight_total": np.array([0.85, 1.15]),
            "mc_cvweight_totalFlux": np.array([0.85, 1.15]),
            # Real MasterAnaDev uses internal prong_part_pid (3, 8, -999), NOT PDG 13!
            "prong_part_pid": [[3], [3, 8]],
            "prong_part_E": [
                [[px_b * 1000.0, py_d * 1000.0, pz_d * 1000.0, e_mu * 1000.0]],
                [
                    [px_b * 1000.0, py_d * 1000.0, pz_d * 1000.0, e_mu * 1000.0],
                    [20.0, -15.0, 500.0, 520.0],
                ],
            ],
            "prong_part_score": [[0.95], [0.95, 0.20]],
        }
        kin = extract_masteranadev_kinematics(chunk, is_mc=True)
        assert np.allclose(kin["true_p_t_gev"], [0.50, 0.50], atol=1e-6)
        assert np.allclose(kin["true_p_z_gev"], [4.00, 4.00], atol=1e-6)
        assert np.allclose(kin["true_theta_mu_deg"], [math.degrees(beam_th_rad)] * 2, atol=1e-5)
        assert np.allclose(kin["p_t_gev"], kin["true_p_t_gev"], atol=1e-6)
        assert np.allclose(kin["base_weight"], [0.85, 1.15], atol=1e-9)

        is_sig, true_pt, w_cv = _evaluate_truth_signal_chunk(chunk)
        assert is_sig.tolist() == [True, True]
        assert np.allclose(true_pt, [0.50, 0.50], atol=1e-6)
        assert np.allclose(w_cv, [0.85, 1.15], atol=1e-9)

        # Primary muon prong must be excluded even though prong_part_pid is 3 (not 13) -> N_ch == [0, 1]
        rpr = extract_reco_prongs(chunk, proton_score_cut=0.5)
        assert rpr["n_reco_charged_hadrons"].tolist() == [0, 1]
        assert rpr["n_reco_protons"].tolist() == [0, 0]


class TestGate1NuclearBaselinesAndGate2Closure:
    """Verify Gate 1 alignment, nuclear target shared loop, published baselines, GEANT4 24x24 & blinding."""

    def test_gate1_reference_alignment_and_six_observables(self, tmp_path: Path):
        # Create NUISANCE-like NukeCC1pip_CH_ptmu.txt (8 bins) + cov (1e-38 units)
        nuke_dir = tmp_path / "channels" / "NukeCC1pip"
        nuke_dir.mkdir(parents=True)
        (nuke_dir / "NukeCC1pip_CH_ptmu.txt").write_text(
            "0.00 600e-42 50e-42\n"
            "0.15 2000e-42 150e-42\n"
            "0.30 3200e-42 250e-42\n"
            "0.45 3400e-42 300e-42\n"
            "0.60 2600e-42 260e-42\n"
            "0.75 1600e-42 200e-42\n"
            "0.90 500e-42 90e-42\n"
            "1.25 20e-42 6e-42\n"
            "2.50 0. 0.\n",
            encoding="utf-8",
        )
        cov_raw = np.diag([50e-38, 150e-38, 250e-38, 300e-38, 260e-38, 200e-38, 90e-38, 6e-38]) ** 2
        np.savetxt(nuke_dir / "NukeCC1pip_CH_ptmu_cov_total.txt", cov_raw)

        ref = load_gate1_reference_table(tmp_path / "channels")
        assert ref["reference_name"] == "NukeCC1pip_CH_ptmu"
        assert len(ref["pt_edges_gev_c"]) == 9
        assert ref["w_exp_max_gev"] == 1.4
        # Covariance unit alignment: sqrt(diag(cov)) must match published_err (1e-42 scale, NOT 1e-38!)
        assert np.allclose(np.sqrt(np.diag(ref["published_cov"])), ref["published_err"], rtol=1e-6)

        truth_mc, reco_mc = _make_synthetic_two_tree_mc(800, seed=11, with_tune_weights=True)
        _, data_sim = _make_synthetic_two_tree_mc(800, seed=22, with_tune_weights=False)
        d_kin = extract_masteranadev_kinematics(data_sim, is_mc=False)
        m_kin = extract_masteranadev_kinematics(reco_mc, is_mc=True)
        assert m_kin["mnvtune_v1_weight"] is not None

        flux_info = {
            "integrated_flux_cm2_per_pot": 6.25e-8,
            "centers_gev": [2.0, 6.0, 10.0],
            "flux_raw_values": [0.2, 1.0, 0.3],
        }
        g1 = run_gate1_data_vs_mc_suite(
            [d_kin],
            [m_kin],
            data_pot_used=2.0e17,
            mc_pot_used=2.0e17,
            flux_info=flux_info,
            ref_table=ref,
            n_targets=DEFAULT_TRACKER_CH_N_NUCLEONS,
        )
        assert set(g1["observables"].keys()) == set(PHASE2_OBSERVABLE_BINS.keys())
        for obs_res in g1["observables"].values():
            assert obs_res["mc_mnvtune_v1_pot_scaled"] is not None
            assert set(obs_res["genie_channels_pot_scaled"].keys()) == {"QE", "RES", "DIS", "COH", "2p2h", "Other"}
        assert len(g1["reference_comparison"]["measured_inclusive_xsec"]) == 8
        assert g1["reference_comparison"]["comparison_mode"] == "inclusive_data_vs_mc_with_exclusive_1pip_crosscheck"
        assert g1["reference_comparison"]["exclusive_1pip_crosscheck"]["reference_name"] == "NukeCC1pip_CH_ptmu"
        assert len(g1["reference_comparison"]["exclusive_1pip_crosscheck"]["measured_1pip_xsec"]) == 8
        json.dumps(g1, allow_nan=False)

    def test_shared_nuclear_loop_and_published_suite_including_cccoh(self, tmp_path: Path):
        # Populate synthetic CCinc, CCDIS, CC0pi, NukeCC1pip, CCcoh tables
        ch_dir = tmp_path / "channels"
        for sub in ("CCinc", "CCDIS", "CC0pi", "NukeCC1pip", "CCcoh", "NukeCC0pi_2D"):
            (ch_dir / sub).mkdir(parents=True)
        (ch_dir / "NukeCC0pi_2D" / "nuke_cc0pi_2d.root").write_bytes(b"root")
        (ch_dir / "CCinc" / "CCinc_C12_CH_ratio_x_data.csv").write_text(
            "0.0 1.05 0.04\n0.5 0.98 0.05\n1.0 0.0 0.0\n", encoding="utf-8"
        )
        (ch_dir / "CCcoh" / "Enu_nu_data.csv").write_text(
            "1.5 2.1e-39 0.3e-39\n3.0 3.4e-39 0.4e-39\n6.0 0.0 0.0\n", encoding="utf-8"
        )
        (ch_dir / "NukeCC1pip" / "NukeCC1pip_C_Wexp.txt").write_text(
            "1.0 1.0e-39 0.1e-39\n1.2 2.5e-39 0.2e-39\n1.4 0.0 0.0\n", encoding="utf-8"
        )
        (ch_dir / "NukeCC1pip" / "NukeCC1pip_Fe_Wexp.txt").write_text(
            "1.0 0.8e-39 0.1e-39\n1.2 1.9e-39 0.2e-39\n1.4 0.0 0.0\n", encoding="utf-8"
        )
        (ch_dir / "NukeCC1pip" / "NukeCC1pip_Pb_Wexp.txt").write_text(
            "1.0 0.6e-39 0.1e-39\n1.2 1.3e-39 0.2e-39\n1.4 0.0 0.0\n", encoding="utf-8"
        )

        suite = compile_published_nuclear_target_suite(ch_dir)
        assert "C12" in suite["ccinc"]["vs_x"]
        assert "Enu_nu_data" in suite["cccoh"]["tables"]
        assert suite["nukecc1pip"]["a_scaling_fit"]["alpha"] < 0.0
        assert suite["nukecc0pi_2d"]["present"] is True

        # Shared nuclear target loop with plastic sideband subtraction & bleed-through
        _truth, reco_mc = _make_synthetic_two_tree_mc(600, seed=7)
        m_kin = extract_masteranadev_kinematics(reco_mc, is_mc=True)
        d_kin = extract_masteranadev_kinematics(reco_mc, is_mc=False)
        shared = run_shared_nuclear_target_loop([d_kin], [m_kin], pot_scale=1.0, region_mode="all")
        assert shared["data_region_counts"]["tracker_ch"] > 0.0
        assert shared["data_region_counts"]["target_1_fe"] > 0.0
        assert "target_1_fe" in shared["sideband_subtraction_data"]
        assert "target_1_fe" in shared["mc_sideband_scales"]
        assert "water_target_empty_in_mc" in shared
        assert shared["bleed_through_diagnostics"] is not None
        json.dumps(shared, allow_nan=False)

    def test_water_target_distinguishes_trace_bleed_through_from_filled_h2o(self):
        # Empty-water Playlist 1A configuration: trace Z=8 originates outside [5170, 5420] mm
        # (e.g. tank skin / Mylar at 5162 and 5448 mm) and smears into reco [5170, 5420] mm.
        n_ev = 40
        base_kin = {
            "n_events": n_ev,
            "is_minos_match": np.ones(n_ev, dtype=bool),
            "muon_qp": np.full(n_ev, -0.2, dtype=np.float64),
            "deadtime": np.zeros(n_ev, dtype=np.float64),
            "theta_mu_deg": np.full(n_ev, 8.0, dtype=np.float64),
            "p_z_gev": np.full(n_ev, 4.0, dtype=np.float64),
            "vx": np.zeros(n_ev, dtype=np.float64),
            "vy": np.zeros(n_ev, dtype=np.float64),
            "vz": np.concatenate([np.full(38, 6500.0), np.array([5250.0, 5350.0])]),
            "mc_vtx_x": np.zeros(n_ev, dtype=np.float64),
            "mc_vtx_y": np.zeros(n_ev, dtype=np.float64),
            "mc_vtx_z": np.concatenate([np.full(38, 6500.0), np.array([5162.2, 5447.8])]),
            "has_true_vtx": True,
            "mc_target_z": np.concatenate([np.full(38, 6.0), np.array([8.0, 8.0])]),
            "base_weight": np.ones(n_ev, dtype=np.float64),
        }
        res_empty = run_shared_nuclear_target_loop([], [base_kin], pot_scale=1.0, region_mode="all")
        assert res_empty["water_target_reco_z8_mc_events"] == pytest.approx(2.0)
        assert res_empty["water_target_z8_bleed_through_mc_events"] == pytest.approx(2.0)
        assert res_empty["water_target_true_h2o_mc_events"] == pytest.approx(0.0)
        assert res_empty["water_target_o8_fraction"] > 0.0
        assert res_empty["water_target_o8_fraction"] == pytest.approx(
            2.0 / res_empty["water_target_reco_total_mc_events"]
        )
        assert res_empty["water_target_empty_in_mc"] is True

        # Filled-water 1C-1P configuration: genuine Z=8 interactions inside true [5170, 5420] mm.
        filled_kin = dict(base_kin)
        filled_kin["vz"] = np.concatenate([np.full(20, 6500.0), np.full(20, 5300.0)])
        filled_kin["mc_vtx_z"] = np.concatenate([np.full(20, 6500.0), np.full(20, 5300.0)])
        filled_kin["mc_target_z"] = np.concatenate([np.full(20, 6.0), np.full(20, 8.0)])
        res_filled = run_shared_nuclear_target_loop([], [filled_kin], pot_scale=1.0, region_mode="all")
        assert res_filled["water_target_true_h2o_mc_events"] == pytest.approx(20.0)
        assert res_filled["water_target_empty_in_mc"] is False

    def test_real_geant4_24x24_gate2_closure_and_fail_closed_blinding(self, tmp_path: Path):
        truth_mc, reco_mc = _make_synthetic_two_tree_mc(1600, seed=101)
        g4 = build_real_geant4_response_from_chunks([truth_mc], [reco_mc])
        assert g4["matrix_source"] == "real_geant4_24x24"
        np_built = g4["N_p"]
        nch_built = g4["N_ch"]
        assert np_built["response_matrix"].shape == (24, 24)
        assert nch_built["response_matrix"].shape == (24, 24)
        assert np_built["efficiency_contract"]["valid"] is True
        assert nch_built["efficiency_contract"]["valid"] is True
        assert g4["proton_threshold_freeze"] is not None
        assert g4["proton_score_optimization"] is not None
        assert g4["wiener_svd_24x24_crosscheck"] is not None
        assert g4["wiener_svd_24x24_crosscheck_N_ch"] is not None
        assert g4["wiener_svd_24x24_crosscheck"]["ac_operator_identity_max_err"] < 1e-10
        assert g4["wiener_svd_24x24_crosscheck_N_ch"]["ac_operator_identity_max_err"] < 1e-10

        # Blinded runner enforces fail-closed blinding until BOTH Gate 1 and Gate 2 pass
        grid = MultiplicityGridSpec.minerva_default()
        runner = BlindedCrossSectionGateRunner(grid, output_dir=tmp_path / "gates", gate0_advisory=True)
        runner.run_gate0(topic_cleared=True, notes="synthetic phase2 test")

        # Run Gate 2 first (passes), Gate 1 still missing -> MUST stay blinded!
        v2 = run_gate2_on_geant4_response(
            g4, gate_runner=runner, min_diagonal_fraction=0.10, max_condition_number=1e6
        )
        assert v2["passed"] is True
        assert v2["n_ch_gate2"]["passed"] is True
        assert runner.is_unblinded is False
        with pytest.raises(BlindingViolationError):
            runner.extract_unblinded_multiplicity(
                np.ones(24), np.zeros(24), np_built["response_matrix"], 1.0, 1.0
            )

        # Now fail Gate 1 -> MUST stay blinded!
        pub = np.array([1.0, 2.0, 3.0, 2.5, 1.5, 0.5]) * 1e-39
        runner.run_gate1(pub * 2.0, pub, np.diag((0.05 * pub) ** 2))
        assert runner.is_unblinded is False
        with pytest.raises(BlindingViolationError):
            runner.extract_unblinded_multiplicity(
                np.ones(24), np.zeros(24), np_built["response_matrix"], 1.0, 1.0
            )

        # Pass Gate 1 -> NOW unblinds cleanly!
        runner.run_gate1(pub * 1.01, pub, np.diag((0.05 * pub) ** 2))
        assert runner.is_unblinded is True
        unb = runner.extract_unblinded_multiplicity(
            np_built["reco_signal_counts"],
            np_built["background_counts"],
            np_built["response_matrix"],
            3.0e11,
            DEFAULT_TRACKER_CH_N_NUCLEONS,
            efficiency=np_built["efficiency"],
            truth_prior=np_built["truth_counts"],
        )
        assert unb.cross_section.shape == (grid.n_cells,)

    def test_blind_polar_exclusion_70_to_110_deg_and_angle_matching(self):
        # Particle at theta=90 deg (in 70..110 blind band) MUST be excluded even if KE > 125 MeV
        t_chunk = {
            "mc_FSPartPDG": [[2212, 2212]],
            "mc_FSPartE": [[1200.0, 1200.0]],
            "mc_FSPartPx": [[0.0, 650.0]],  # second proton has pz=0 -> theta=90 deg (blind!)
            "mc_FSPartPy": [[0.0, 0.0]],
            "mc_FSPartPz": [[650.0, 0.0]],
        }
        thad = extract_truth_hadrons(t_chunk)
        assert thad["n_true_protons"].tolist() == [1]

        r_chunk = {
            "prong_part_E": [[250.0, 250.0]],
            "prong_axis_vector": [[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]],  # second prong at 90 deg (blind!)
            "prong_proton_score": [[0.85, 0.90]],
        }
        rpr = extract_reco_prongs(r_chunk)
        assert rpr["n_reco_protons"].tolist() == [1]

        matched = match_truth_reco_hadrons(thad, rpr, max_delta_theta_deg=20.0)
        assert matched["n_matched_protons"] == 1

    def test_cli_parameterized_disclaimer_lazy_exports_and_figures(self, tmp_path: Path):
        # Without MC, cli_runner benchmark explicitly annotates phase1_parameterized_fallback
        bench = _run_wiener_svd_real_spectrum_benchmark({}, None)
        gb = bench["grid_24cell_wiener_svd_benchmark"]
        assert gb["matrix_source"] == "phase1_parameterized_fallback"
        assert "parameterized" in gb["parameterized_matrix_disclaimer"].lower()

        # Lazy exports on acdso and acdso.physics
        assert acdso.run_minerva_phase2_pipeline is run_minerva_phase2_pipeline
        assert acdso.extract_masteranadev_kinematics is extract_masteranadev_kinematics
        assert acdso.compute_data_vs_mc_observable_comparison is compute_data_vs_mc_observable_comparison

        # Figure builder (skipped cleanly if matplotlib absent)
        if HAS_MATPLOTLIB:
            fig_dir = tmp_path / "figs"
            dummy_comp = compute_data_vs_mc_observable_comparison(
                np.array([1.0, 3.0, 5.0]),
                np.array([1.2, 2.8, 5.1]),
                [0.0, 2.0, 4.0, 6.0],
                pot_scale=1.0,
            )
            figs = generate_phase2_figures(
                {
                    "gate1": {"observables": {"enu_reco": dummy_comp, "muon_pt": dummy_comp}},
                    "flux_info": {"centers_gev": [1.0, 3.0, 5.0], "flux_raw_values": [0.4, 1.0, 0.5]},
                },
                fig_dir,
            )
            assert "fig1_data_vs_genie_enu_and_flux" in figs
            assert Path(figs["fig1_data_vs_genie_enu_and_flux"]).is_file()


def _load_script_module(script_name: str, module_name: str) -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestPhase2CliAndSlidesAcceptance:
    """Offline black-box acceptance checks for minerva_phase2_mc_check.py and export_bryan_slides.py."""

    def test_mc_check_cli_flags_and_fail_loud_on_missing_mc(self, tmp_path: Path) -> None:
        mod = _load_script_module("minerva_phase2_mc_check.py", "minerva_phase2_mc_check")
        data_file = tmp_path / "data.root"
        data_file.write_bytes(b"root")
        flux_file = tmp_path / "flux.root"
        flux_file.write_bytes(b"root")
        ch_dir = tmp_path / "channels"
        ch_dir.mkdir()
        out_dir = tmp_path / "outdir"
        mc_file = tmp_path / "mc.root"
        mc_file.write_bytes(b"root")

        args = mod.build_arg_parser().parse_args(
            [
                "--data",
                str(data_file),
                "--mc",
                str(mc_file),
                "--region",
                "target_1_fe",
                "--outdir",
                str(out_dir),
            ]
        )
        assert args.data == data_file
        assert args.mc == [str(mc_file)]
        assert args.region == "target_1_fe"
        assert args.outdir == out_dir

        # Fail-loud when MC is missing on auto-discovery or explicit --mc
        empty_dir = tmp_path / "empty_opendata"
        empty_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="refuses to fabricate synthetic MC"):
            mod.discover_mc_inputs(None, empty_dir)

        missing_mc = tmp_path / "does_not_exist_mc.root"
        with pytest.raises(FileNotFoundError, match="MC file not found"):
            mod.discover_mc_inputs([str(missing_mc)], empty_dir)

        # True CLI black-box invocation fails loudly (non-zero exit) when MC is missing
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "minerva_phase2_mc_check.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script_path),
                "--data",
                str(data_file),
                "--mc",
                str(missing_mc),
                "--flux",
                str(flux_file),
                "--channels-dir",
                str(ch_dir),
                "--region",
                "tracker_ch",
                "--outdir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "MC file not found" in proc.stderr

        # Verify manifest discovery and Phase 2 README matrix-provenance disclaimer
        manifest = tmp_path / "playlist1a_mc_manifest.json"
        manifest.write_text(json.dumps({"mc_files": [{"local_path": str(mc_file)}]}), encoding="utf-8")
        assert mod.discover_mc_inputs([str(manifest)], empty_dir) == [str(mc_file)]

        readme = mod.render_phase2_readme(
            {
                "matrix_source": "real_geant4_24x24",
                "blinding_status": {"blinded": True, "blocking_gates": ["gate2"]},
                "gate0": {"passed": True, "summary": "ok"},
                "gate1": {"observables": {}, "reference_comparison": {"gate1_verdict": {"passed": True, "summary": "ok"}}},
                "gate2": {"passed": False, "summary": "blocked"},
            },
            region="tracker_ch",
            region_mode="all",
        )
        assert "parameterized migration matrix placeholder" in readme.lower()
        assert "real geant4 24x24 response matrix" in readme.lower()
        assert "BLINDED (FAIL-CLOSED)" in readme

    def test_export_bryan_slides_run_dir_and_disclaimers(self, tmp_path: Path) -> None:
        mod = _load_script_module("export_bryan_slides.py", "export_bryan_slides")

        # Phase 1 slides spec must carry explicit parameterized-vs-GEANT4 disclaimers
        p1_specs = mod._phase1_slides_spec(tmp_path)
        p1_text = "\n".join(title + "\n" + "\n".join(bullets) for title, bullets, _ in p1_specs).lower()
        assert "parameterized migration matrix placeholder" in p1_text
        assert "real geant4 24x24 response matrix" in p1_text

        # Phase 2 --run-dir execution builds MD, HTML, and standalone base64 HTML with disclaimers
        run_dir = tmp_path / "minerva_multiplicity_phase2_test"
        figs_dir = run_dir / "figures"
        figs_dir.mkdir(parents=True)
        # 1x1 transparent PNG bytes so standalone base64 embedding works offline without matplotlib
        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        (figs_dir / "fig1_enu.png").write_bytes(tiny_png)

        p2_payload = {
            "pot": {"data_POT_Used": 2.0e17, "mc_POT_Used": 5.0e18, "pot_scale": 0.04},
            "gate0": {"passed": True},
            "gate1": {
                "observables": {
                    "enu_reco": {"data_counts": [10.0], "mc_base_pot_scaled": [10.5], "reduced_chi2": 1.1},
                },
                "reference_comparison": {"gate1_verdict": {"passed": True, "details": {"chi2_summary": {}}}},
            },
            "gate2": {"passed": False, "details": {"recommended_action": "fallback", "stability_diagnostics": {"min_diagonal_fraction": 0.0}}},
            "blinding_status": {"blinded": True},
            "geant4_diagnostics": {},
            "shared_nuclear_targets": {"water_target_empty_in_mc": True},
            "figures": {"fig1_enu": str(figs_dir / "fig1_enu.png")},
        }
        (run_dir / "minerva_phase2_results.json").write_text(json.dumps(p2_payload), encoding="utf-8")

        rc = mod.main(["--run-dir", str(run_dir), "--skip-pptx"])
        assert rc == 0
        md_file = run_dir / "slides_for_bryan.md"
        html_file = run_dir / "slides_for_bryan.html"
        standalone_file = run_dir / "slides_for_bryan_standalone.html"
        assert md_file.is_file()
        assert html_file.is_file()
        assert standalone_file.is_file()

        md_text = md_file.read_text(encoding="utf-8").lower()
        assert "parameterized 24x24 migration matrix placeholder" in md_text
        assert "real geant4 24x24 response matrix" in md_text
        assert "blinded (fail-closed" in md_text
        assert "data:image/png;base64," in standalone_file.read_text(encoding="utf-8")


@pytest.mark.skipif(
    not (
        REAL_DATA_RUN10066.is_file()
        and REAL_FLUX_FILE.is_file()
        and REAL_CHANNELS_DIR.is_dir()
        and bool(MC_FILES_ON_DISK)
        and HAS_UPROOT
        and HAS_AWKWARD
    ),
    reason="Real MINERvA Playlist 1A Data + MC AnaTuples and uproot/awkward required",
)
def test_real_minerva_phase2_integration_when_mc_present(tmp_path: Path):
    """End-to-end integration test on real Playlist 1A Data + MC AnaTuples (skipped until MC is pulled)."""
    flux_info = load_constrained_me_flux(REAL_FLUX_FILE)
    assert flux_info["integrated_flux_cm2_per_pot"] > 0.0
    assert 4.0 < flux_info["mean_energy_gev"] < 8.0

    res = run_minerva_phase2_pipeline(
        data_files=[REAL_DATA_RUN10066],
        mc_files=MC_FILES_ON_DISK[:1],
        flux_path=REAL_FLUX_FILE,
        channels_dir=REAL_CHANNELS_DIR,
        output_dir=tmp_path / "phase2_out",
        generate_plots=False,
    )
    assert res["mc_meta"]["genie_base_mc_present"] is True
    assert res["tune_provenance"]["mnvtune_v1_weights_present"] is False
    assert len(res["tune_provenance"]["genie_sys_wgt_branches"]) > 0
    assert res["gate0"]["details"]["branch_audit"]["tree"] == "MasterAnaDev"
    assert res["gate1"]["reference_comparison"]["exclusive_1pip_crosscheck"]["michel_tag_applied"] is True
    assert res["gate2_N_ch"] is not None
    nch_diag = res["gate2_N_ch"]["details"]["stability_diagnostics"]
    assert nch_diag["by_multiplicity"]["0"]["min_diagonal_fraction"] > 0.40
    assert nch_diag["condition_number_stable"] is True
    assert math.isfinite(float(nch_diag["condition_number"]))
    np_diag = res["gate2"]["details"]["stability_diagnostics"]
    assert np_diag["by_multiplicity"]["0"]["min_diagonal_fraction"] > 0.40
    assert res["gate2"]["details"]["merged_report"]["stability_diagnostics"]["condition_number"] < 1e4
    assert res["shared_nuclear_targets"]["water_target_empty_in_mc"] is True
    assert res["shared_nuclear_targets"]["water_target_true_h2o_mc_events"] == 0.0
    assert res["shared_nuclear_targets"]["water_target_reco_z8_mc_events"] >= 0.0
    assert res["geant4_diagnostics"]["efficiency_contract_N_p"]["valid"] is True
    assert res["geant4_diagnostics"]["wiener_svd_24x24_crosscheck_N_ch"] is not None
    assert len(res["gate1"]["observables"]) == 6
    assert (tmp_path / "phase2_out" / "minerva_phase2_results.json").is_file()
