#!/usr/bin/env python3
"""High-Performance Multiprocess MINERvA Internal Technical Note Cross-Check Suite.

Executes all quantitative physics batteries addressing MINERvA collaboration review
feedback directly on real Fermilab MINERvA ODP minervame1A (238 Data + 12 MC subruns),
real Fermilab constrained/unconstrained ME NuMI fluxes, and live 100k-event NUISANCE
flat trees — with ZERO mocks, ZERO shortcuts, and ZERO mutations to v1 paper files:

- Battery 1: Event-by-event nu-e flux constraint reweighting (solving Fig. 1(a)),
  mc_wgt_Flux_BeamFocus + 100 PPFX universes + +/-1% muon + +/-2% recoil + 1.4% mass +
  17 GENIE knobs across all 7 inclusive observables with Data/MC ratio bands & full-cov
  chi^2/dof, PLUS diagnostic Gaussian nuisance-parameter pull fits (Exp-only & Exp+GENIE).
- Battery 2: Two-tree differential efficiency & purity across all 7 inclusive variables,
  proton/pion track variables (T_p, theta_p with 70-110 deg blind zone, score1, T_pi,
  true N_p & N_ch), cumulative cut waterfall, 3 explicit PID FOM curves, and 4-point
  unfolding-stability FOM (T_p >= 125, 150, 200, 250 MeV).
- Battery 3: Real 2D double-differential inclusive d^2 sigma / (dp_T dp_||) (6x6 = 36 cells,
  full 36x36 covariance, 7 models including 5 live 100k NUISANCE flat trees), real 2D
  higher-resonance (p_T, W_exp) in 1.4 <= W < 1.8 GeV (6x4 = 24 cells with sideband),
  and quantitative 3D triple-differential occupancy & full-ME 10.61e20 POT precision.
- Battery 4: Clean MINERvA collaboration terminology & ODP provenance alignment, plus
  carry-forward of verified multiplicity, Michel/2p, passive nuclear target (+ water 1P),
  and live C++17 ROOT6/MAT exact parity results from v1 (read-only).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from acdso.physics.covariance import (  # noqa: E402
    correlated_chi2_summary,
    lateral_shift_covariance,
    multi_universe_covariance,
)
from acdso.physics.io import iter_minerva_two_tree  # noqa: E402
from acdso.physics.minerva_final import (  # noqa: E402
    ALL_GENIE_KNOBS,
    CONSTRAINED_ME_FLUX_FRAC_ERR,
    GENIE_FSI_KNOBS,
    GENIE_XSEC_KNOBS,
    MUON_ENERGY_SCALE_FRAC_SHIFT,
    TARGET_MASS_FRAC_ERR,
    extract_genie_knob_pm1,
    extract_ppfx_universe_ratios,
    extract_reco_tracks_masteranadev,
)
from acdso.physics.minerva_full_paper import extract_mnvtune_v1_weights_from_chunk  # noqa: E402
from acdso.physics.minerva_phase2 import (  # noqa: E402
    DEFAULT_TRACKER_CH_N_NUCLEONS,
    M_NUCLEON_GEV,
    MAX_MUON_PZ_GEV,
    MAX_MUON_THETA_DEG,
    MIN_MUON_PZ_GEV,
    _evaluate_truth_signal_chunk,
    _get_chunk_fields,
    _rotate_detector_to_beam_frame,
    _sanitize_json,
    _to_numpy_safe,
    compute_inclusive_selection_mask,
    extract_masteranadev_kinematics,
    extract_truth_hadrons,
    match_truth_reco_hadrons,
)
from acdso.physics.minerva_technote import (  # noqa: E402
    COLLABORATION_TERMINOLOGY_MAP,
    DEFAULT_CONSTRAINED_FLUX_PATH,
    DEFAULT_UNCONSTRAINED_FLUX_PATH,
    FULL_ME_EXPOSURE_POT,
    LEADING_GENIE_PULL_KNOBS,
    RECOIL_ENERGY_SCALE_FRAC_SHIFT,
    TECHNOTE_2D_HIGHRES_W_EDGES,
    TECHNOTE_2D_PT_EDGES,
    TECHNOTE_2D_PZ_EDGES,
    TECHNOTE_3D_PT_EDGES,
    TECHNOTE_3D_PZ_EDGES,
    TECHNOTE_3D_RECOIL_EDGES,
    TECHNOTE_7OBS_BINS,
    TECHNOTE_7OBS_UNITS,
    build_constrained_ppfx_covariance,
    compute_3d_feasibility_metrics,
    compute_differential_eff_purity_1d,
    compute_nue_flux_constraint_weights,
    compute_pid_fom_curves,
    compute_unfolding_stability_fom_table,
    extract_beam_focus_universe_ratios,
    extract_nuisance_2d_predictions,
    fit_experimental_nuisance_pulls,
    load_nue_flux_constraint_curve,
    normalize_chi2_summary,
    summarize_observable_with_full_cov,
)
from acdso.physics.targets import target_region_mask  # noqa: E402
from acdso.physics.unfolding import (  # noqa: E402
    MultiplicityGridSpec,
    build_response_matrix,
    diagnose_response_stability,
    merge_multiplicity_bins,
)

OBS_ORDER: Tuple[str, ...] = (
    "enu_reco",
    "muon_pt",
    "muon_pz",
    "muon_theta",
    "recoil_e",
    "w_exp",
    "q2_reco",
)

OBS_KIN_KEY: Dict[str, str] = {
    "enu_reco": "e_nu_reco_gev",
    "muon_pt": "p_t_gev",
    "muon_pz": "p_z_gev",
    "muon_theta": "theta_mu_deg",
    "recoil_e": "e_recoil_gev",
    "w_exp": "w_exp_gev",
    "q2_reco": "q2_gev2",
}

CUTFLOW_KEYS: Tuple[str, ...] = (
    "total_events",
    "after_fiducial_z",
    "after_hex_apothem",
    "after_minos_match",
    "after_negative_charge_numu",
    "after_deadtime_le_1",
    "after_muon_theta_lt_20deg",
    "after_muon_pz_1p5_to_60gev",
)

PROTON_KE_EDGES: Tuple[float, ...] = (0.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0, 500.0, 1000.0)
PROTON_THETA_EDGES: Tuple[float, ...] = (0.0, 20.0, 40.0, 55.0, 70.0, 90.0, 110.0, 130.0, 150.0, 180.0)
PION_KE_EDGES: Tuple[float, ...] = (0.0, 35.0, 75.0, 100.0, 150.0, 250.0, 500.0, 1000.0)
PID_SCORE_EDGES: np.ndarray[Any, Any] = np.round(np.linspace(0.0, 1.0, 41), 6)
TP_STABILITY_THRESHOLDS_MEV: Tuple[float, ...] = (125.0, 150.0, 200.0, 250.0)

GENIE_CHANNELS: Tuple[str, ...] = ("QE", "2p2h", "RES", "DIS", "COH", "Other")
N_PPFX_UNIV: int = 100
N_BF_UNIV: int = 100
FROZEN_TP_MEV: float = 150.0
FROZEN_TPI_MEV: float = 150.0
FROZEN_PSCORE: float = 0.23

DATA_BRANCHES: Tuple[str, ...] = (
    "vtx",
    "isMinosMatchTrack",
    "MasterAnaDev_minos_trk_qp",
    "phys_n_dead_discr_pair_upstream_prim_track_proj",
    "MasterAnaDev_leptonE",
    "muon_theta",
    "muon_theta_allNodes",
    "recoilE_SplineCorrected",
    "MasterAnaDev_recoil_E",
    "MasterAnaDev_hadron_recoil_CCInc",
    "MasterAnaDev_hadron_recoil",
    "recoil_summed_energy",
    "qsquared_recoil",
    "MasterAnaDev_Q2_Inclusive",
    "MasterAnaDev_Q2",
    "MasterAnaDev_W",
    "W_exp",
    "MasterAnaDev_proton_T_fromdEdx",
    "MasterAnaDev_proton_score1",
    "MasterAnaDev_proton_theta",
    "MasterAnaDev_proton_theta_fromdEdx",
    "MasterAnaDev_sec_protons_T_fromdEdx",
    "MasterAnaDev_sec_protons_proton_scores1",
    "MasterAnaDev_sec_protons_theta_fromdEdx",
)

MC_RECO_BRANCHES: Tuple[str, ...] = (
    *DATA_BRANCHES,
    "MasterAnaDev_proton_Px_fromdEdx",
    "MasterAnaDev_proton_Py_fromdEdx",
    "MasterAnaDev_proton_Pz_fromdEdx",
    "MasterAnaDev_sec_protons_Px_fromdEdx",
    "MasterAnaDev_sec_protons_Py_fromdEdx",
    "MasterAnaDev_sec_protons_Pz_fromdEdx",
    "MasterAnaDev_pion_T",
    "MasterAnaDev_pion_theta",
    "n_anchored_long_trk_prongs",
    "n_anchored_short_trk_prongs",
    "n_prongs",
    "mc_incomingE",
    "mc_intType",
    "mc_targetZ",
    "mc_current",
    "mc_incoming",
    "mc_vtx",
    "mc_Q2",
    "mc_w",
    "mc_primFSLepton",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
    "mc_cvweight_total",
    "mc_cvweight_totalFlux",
    "mc_ppfx1_cvweight",
    "mc_wgt_ppfx1_Total",
    "mc_wgt_Flux_BeamFocus",
    *(f"truth_genie_wgt_{k}" for k in ALL_GENIE_KNOBS),
)

MC_TRUTH_BRANCHES: Tuple[str, ...] = (
    "mc_incomingE",
    "mc_intType",
    "mc_targetZ",
    "mc_current",
    "mc_incoming",
    "mc_vtx",
    "mc_Q2",
    "mc_w",
    "mc_primFSLepton",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
    "mc_cvweight_total",
    "mc_cvweight_totalFlux",
    "mc_ppfx1_cvweight",
    "truth_genie_wgt_Rvn1pi",
)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(_sanitize_json(dict(payload)), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(part, path)
    return path


def _load_manifest_paths(manifest_path: Path) -> Tuple[List[str], float]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = [
        str(rec["local_path"])
        for rec in (data.get("files") or [])
        if int(rec.get("masteranadev_entries") or 0) > 0 and Path(str(rec["local_path"])).is_file()
    ]
    pot_used = float(data.get("aggregate_pot_used") or 0.0)
    return files, pot_used


def _hist_1d(vals: np.ndarray[Any, Any], edges: np.ndarray[Any, Any], weights: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    ok = np.isfinite(vals) & np.isfinite(weights)
    if not bool(np.any(ok)):
        return np.zeros(int(edges.size) - 1, dtype=np.float64)
    return np.asarray(np.histogram(vals[ok], bins=edges, weights=weights[ok])[0], dtype=np.float64)


def _hist_1d_multi_univ(
    vals: np.ndarray[Any, Any],
    edges: np.ndarray[Any, Any],
    w_mat: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Vectorized multi-universe 1D histogramming of shape ``(n_univ, n_bins)``."""
    n_bins = int(edges.size) - 1
    n_u = int(w_mat.shape[1])
    out = np.zeros((n_u, n_bins), dtype=np.float64)
    idx = np.searchsorted(edges, vals, side="right") - 1
    ok = np.isfinite(vals) & (idx >= 0) & (idx < n_bins)
    if not bool(np.any(ok)):
        return out
    idx_ok = idx[ok]
    w_ok = w_mat[ok, :]
    for b in range(n_bins):
        bm = idx_ok == b
        if bool(np.any(bm)):
            out[:, b] = np.sum(w_ok[bm, :], axis=0)
    return out


def _hist_2d_multi_univ(
    v_row: np.ndarray[Any, Any],
    v_col: np.ndarray[Any, Any],
    row_edges: np.ndarray[Any, Any],
    col_edges: np.ndarray[Any, Any],
    w_mat: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Vectorized multi-universe 2D histogramming flattened row-major to ``(n_univ, n_r * n_c)``."""
    n_r = int(row_edges.size) - 1
    n_c = int(col_edges.size) - 1
    n_cells = n_r * n_c
    n_u = int(w_mat.shape[1])
    out = np.zeros((n_u, n_cells), dtype=np.float64)
    ir = np.searchsorted(row_edges, v_row, side="right") - 1
    ic = np.searchsorted(col_edges, v_col, side="right") - 1
    ok = np.isfinite(v_row) & np.isfinite(v_col) & (ir >= 0) & (ir < n_r) & (ic >= 0) & (ic < n_c)
    if not bool(np.any(ok)):
        return out
    cell = ir[ok] * n_c + ic[ok]
    w_ok = w_mat[ok, :]
    for c in range(n_cells):
        cm = cell == c
        if bool(np.any(cm)):
            out[:, c] = np.sum(w_ok[cm, :], axis=0)
    return out


def _extract_true_event_kinematics(chunk: Any, n_ev: int) -> Dict[str, np.ndarray[Any, Any]]:
    """Extract true muon & hadronic kinematics from either ``Truth`` or ``MasterAnaDev``."""
    fields = _get_chunk_fields(chunk)
    nan_v = np.full(n_ev, np.nan, dtype=np.float64)

    # True E_nu
    enu_true = nan_v.copy()
    if "mc_incomingE" in fields:
        raw = _to_numpy_safe(chunk["mc_incomingE"], dtype=np.float64).ravel()
        pos = raw[np.isfinite(raw) & (raw > 0.0)]
        sc = 1e-3 if (pos.size > 0 and float(np.median(pos)) > 50.0) else 1.0
        enu_true = raw * sc

    # True muon kinematics in NuMI beam frame
    true_pt = nan_v.copy()
    true_pz = nan_v.copy()
    true_th = nan_v.copy()
    true_emu = nan_v.copy()
    if "mc_primFSLepton" in fields:
        mlep = _to_numpy_safe(chunk["mc_primFSLepton"], dtype=np.float64)
        if mlep.ndim == 2 and mlep.shape[1] >= 4:
            pos_m = mlep[:, 3][np.isfinite(mlep[:, 3]) & (np.abs(mlep[:, 3]) > 0.0)]
            ms = 1e-3 if (pos_m.size > 0 and float(np.median(np.abs(pos_m))) > 50.0) else 1.0
            mpx, mpy, mpz = _rotate_detector_to_beam_frame(mlep[:, 0] * ms, mlep[:, 1] * ms, mlep[:, 2] * ms)
            mpmag = np.sqrt(np.maximum(mpx * mpx + mpy * mpy + mpz * mpz, 0.0))
            true_pt = np.sqrt(np.maximum(mpx * mpx + mpy * mpy, 0.0))
            true_pz = mpz
            true_emu = mlep[:, 3] * ms
            cos_m = np.clip(np.where(mpmag > 0.0, mpz / np.where(mpmag > 0.0, mpmag, 1.0), 1.0), -1.0, 1.0)
            true_th = np.degrees(np.arccos(cos_m))

    # True q0 = E_nu - E_mu
    true_q0 = np.where(np.isfinite(enu_true) & np.isfinite(true_emu), np.maximum(enu_true - true_emu, 0.0), np.nan)

    # True Q^2
    if "mc_Q2" in fields:
        q2_raw = _to_numpy_safe(chunk["mc_Q2"], dtype=np.float64).ravel()
        pos_q = q2_raw[np.isfinite(q2_raw) & (q2_raw > 0.0)]
        qsc = 1e-6 if (pos_q.size > 0 and float(np.median(pos_q)) > 500.0) else 1.0
        true_q2 = np.where(np.isfinite(q2_raw) & (q2_raw >= 0.0), q2_raw * qsc, np.nan)
    else:
        th_rad = np.radians(np.where(np.isfinite(true_th), true_th, 0.0))
        true_q2 = 4.0 * enu_true * true_emu * (np.sin(0.5 * th_rad) ** 2)

    # True W
    if "mc_w" in fields:
        w_raw = _to_numpy_safe(chunk["mc_w"], dtype=np.float64).ravel()
        pos_w = w_raw[np.isfinite(w_raw) & (w_raw > 0.0)]
        wsc = 1e-3 if (pos_w.size > 0 and float(np.median(pos_w)) > 50.0) else 1.0
        true_w = np.where(np.isfinite(w_raw) & (w_raw > 0.0), w_raw * wsc, np.nan)
    else:
        w2 = (M_NUCLEON_GEV ** 2) + 2.0 * M_NUCLEON_GEV * true_q0 - true_q2
        true_w = np.where(np.isfinite(w2) & (w2 > 0.0), np.sqrt(np.maximum(w2, 0.0)), np.nan)

    return {
        "enu_reco": enu_true,
        "muon_pt": true_pt,
        "muon_pz": true_pz,
        "muon_theta": true_th,
        "recoil_e": true_q0,
        "w_exp": true_w,
        "q2_reco": true_q2,
    }


def _recompute_shifted_kinematics(
    kin: Mapping[str, Any],
    *,
    muon_scale: float = 1.0,
    recoil_scale: float = 1.0,
) -> Dict[str, Any]:
    """Recompute all 7 observables & selection mask under muon or recoil energy-scale shifts."""
    e_mu = np.asarray(kin["e_mu_gev"], dtype=np.float64) * float(muon_scale)
    p_t = np.asarray(kin["p_t_gev"], dtype=np.float64) * float(muon_scale)
    p_z = np.asarray(kin["p_z_gev"], dtype=np.float64) * float(muon_scale)
    theta = np.asarray(kin["theta_mu_deg"], dtype=np.float64)
    e_rec = np.asarray(kin["e_recoil_gev"], dtype=np.float64) * float(recoil_scale)
    e_nu = np.where(np.isfinite(e_mu) & np.isfinite(e_rec), e_mu + np.maximum(e_rec, 0.0), np.nan)

    # Consistent Q^2 shift: Q^2 = 4 E_nu E_mu sin^2(theta/2) scaled smoothly from nominal q2_reco
    e_nu_nom = np.asarray(kin["e_nu_reco_gev"], dtype=np.float64)
    e_mu_nom = np.asarray(kin["e_mu_gev"], dtype=np.float64)
    q2_nom = np.asarray(kin["q2_gev2"], dtype=np.float64)
    denom = e_nu_nom * e_mu_nom
    q2_ratio = np.where(np.isfinite(denom) & (denom > 0.0), (e_nu * e_mu) / np.where(denom > 0.0, denom, 1.0), 1.0)
    q2_sh = np.where(np.isfinite(q2_nom), np.maximum(q2_nom * q2_ratio, 0.0), np.nan)

    # Consistent W_exp shift using kinematic delta from nominal
    w_nom = np.asarray(kin["w_exp_gev"], dtype=np.float64)
    e_rec_nom = np.asarray(kin["e_recoil_gev"], dtype=np.float64)
    dw2 = 2.0 * M_NUCLEON_GEV * (np.maximum(e_rec, 0.0) - np.maximum(e_rec_nom, 0.0)) - (q2_sh - q2_nom)
    w2_sh = np.where(np.isfinite(w_nom) & (w_nom > 0.0), w_nom * w_nom + dw2, np.nan)
    w_sh = np.where(np.isfinite(w2_sh) & (w2_sh > 0.0), np.sqrt(np.maximum(w2_sh, 0.0)), np.nan)

    # Re-evaluate selection mask with shifted p_z_gev
    in_reg = target_region_mask(kin["vx"], kin["vy"], kin["vz"], "tracker_ch")
    sel = (
        in_reg
        & kin["is_minos_match"]
        & np.isfinite(kin["muon_qp"]) & (kin["muon_qp"] < 0.0)
        & np.isfinite(kin["deadtime"]) & (kin["deadtime"] <= 1.0)
        & np.isfinite(theta) & (theta < MAX_MUON_THETA_DEG)
        & np.isfinite(p_z) & (p_z > MIN_MUON_PZ_GEV) & (p_z < MAX_MUON_PZ_GEV)
    )
    return {
        "mask": sel,
        "enu_reco": e_nu,
        "muon_pt": p_t,
        "muon_pz": p_z,
        "muon_theta": theta,
        "recoil_e": e_rec,
        "w_exp": w_sh,
        "q2_reco": q2_sh,
    }


def _process_data_batch(args: Tuple[List[str], str]) -> Dict[str, Any]:
    """Worker processing a batch of Playlist 1A Data ROOT files."""
    files, step_size = args
    obs_edges = {k: np.asarray(TECHNOTE_7OBS_BINS[k], dtype=np.float64) for k in OBS_ORDER}
    obs_cnt = {k: np.zeros(len(e) - 1, dtype=np.float64) for k, e in obs_edges.items()}
    cutflow = {k: 0 for k in CUTFLOW_KEYS}

    pt2_e = np.asarray(TECHNOTE_2D_PT_EDGES, dtype=np.float64)
    pz2_e = np.asarray(TECHNOTE_2D_PZ_EDGES, dtype=np.float64)
    hrw_e = np.asarray(TECHNOTE_2D_HIGHRES_W_EDGES, dtype=np.float64)
    pt3_e = np.asarray(TECHNOTE_3D_PT_EDGES, dtype=np.float64)
    pz3_e = np.asarray(TECHNOTE_3D_PZ_EDGES, dtype=np.float64)
    rec3_e = np.asarray(TECHNOTE_3D_RECOIL_EDGES, dtype=np.float64)

    d_2d_ptpz = np.zeros((len(pz2_e) - 1, len(pt2_e) - 1), dtype=np.float64)
    d_2d_hr = np.zeros((len(hrw_e) - 1, len(pt2_e) - 1), dtype=np.float64)
    d_sb18 = 0.0
    d_sb19 = 0.0
    d_sb18_pt = np.zeros(len(pt2_e) - 1, dtype=np.float64)
    d_3d_pz = np.zeros((3, len(pz3_e) - 1, len(pt3_e) - 1), dtype=np.float64)
    d_3d_rec = np.zeros((3, len(rec3_e) - 1, len(pt3_e) - 1), dtype=np.float64)

    bundle = iter_minerva_two_tree(files, reco_branches=DATA_BRANCHES, step_size=step_size)
    pot_used = float(bundle["meta_pot"].get("POT_Used") or 0.0)

    for chunk in bundle["reco_stream"]:
        kin = extract_masteranadev_kinematics(chunk, is_mc=False)
        sel_res = compute_inclusive_selection_mask(kin, region="tracker_ch")
        for ck in CUTFLOW_KEYS:
            cutflow[ck] += int(sel_res["cutflow"][ck])
        sel = sel_res["mask"]
        if not bool(np.any(sel)):
            continue

        ones = np.ones(int(np.sum(sel)), dtype=np.float64)
        for ok_name in OBS_ORDER:
            obs_cnt[ok_name] += _hist_1d(np.asarray(kin[OBS_KIN_KEY[ok_name]][sel], dtype=np.float64), obs_edges[ok_name], ones)

        pt_s = np.asarray(kin["p_t_gev"][sel], dtype=np.float64)
        pz_s = np.asarray(kin["p_z_gev"][sel], dtype=np.float64)
        w_s = np.asarray(kin["w_exp_gev"][sel], dtype=np.float64)
        rec_s = np.asarray(kin["e_recoil_gev"][sel], dtype=np.float64)

        ok2 = np.isfinite(pt_s) & np.isfinite(pz_s)
        if bool(np.any(ok2)):
            d_2d_ptpz += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e])[0]

        in_hr = np.isfinite(pt_s) & np.isfinite(w_s) & (w_s >= float(hrw_e[0])) & (w_s < float(hrw_e[-1]))
        if bool(np.any(in_hr)):
            d_2d_hr += np.histogram2d(w_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e])[0]

        sb18_m = np.isfinite(w_s) & (w_s > 1.8)
        if bool(np.any(sb18_m)):
            d_sb18 += float(np.sum(sb18_m))
            d_sb18_pt += np.histogram(pt_s[sb18_m & np.isfinite(pt_s)], bins=pt2_e)[0]
        d_sb19 += float(np.sum(np.isfinite(w_s) & (w_s > 1.9)))

        # Reconstructed proton multiplicity N_p in {0, 1, >=2} for 3D occupancy
        rtrk = extract_reco_tracks_masteranadev(
            chunk,
            proton_ke_min_mev=FROZEN_TP_MEV,
            pion_ke_min_mev=FROZEN_TPI_MEV,
            proton_score_cut=FROZEN_PSCORE,
            event_mask=sel,
        )
        np_c = np.minimum(rtrk["n_reco_protons"][sel], 2)
        for mi in (0, 1, 2):
            mm = np_c == mi
            if not bool(np.any(mm)):
                continue
            ok_p = mm & np.isfinite(pt_s) & np.isfinite(pz_s)
            if bool(np.any(ok_p)):
                d_3d_pz[mi] += np.histogram2d(pz_s[ok_p], pt_s[ok_p], bins=[pz3_e, pt3_e])[0]
            ok_r = mm & np.isfinite(pt_s) & np.isfinite(rec_s)
            if bool(np.any(ok_r)):
                d_3d_rec[mi] += np.histogram2d(rec_s[ok_r], pt_s[ok_r], bins=[rec3_e, pt3_e])[0]

    return {
        "pot_used": pot_used,
        "cutflow": cutflow,
        "obs_cnt": obs_cnt,
        "d_2d_ptpz": d_2d_ptpz,
        "d_2d_hr": d_2d_hr,
        "d_sb18": d_sb18,
        "d_sb19": d_sb19,
        "d_sb18_pt": d_sb18_pt,
        "d_3d_pz": d_3d_pz,
        "d_3d_rec": d_3d_rec,
    }


def _process_mc_file(args: Tuple[str, Dict[str, Any], str]) -> Dict[str, Any]:
    """Worker processing one full Playlist 1A MC ROOT subrun (both Truth & MasterAnaDev trees)."""
    mc_file, flux_curve, step_size = args
    obs_edges = {k: np.asarray(TECHNOTE_7OBS_BINS[k], dtype=np.float64) for k in OBS_ORDER}
    n_obs_bins = {k: len(e) - 1 for k, e in obs_edges.items()}

    pt2_e = np.asarray(TECHNOTE_2D_PT_EDGES, dtype=np.float64)
    pz2_e = np.asarray(TECHNOTE_2D_PZ_EDGES, dtype=np.float64)
    hrw_e = np.asarray(TECHNOTE_2D_HIGHRES_W_EDGES, dtype=np.float64)
    n_2d = (len(pz2_e) - 1) * (len(pt2_e) - 1)
    n_hr = (len(hrw_e) - 1) * (len(pt2_e) - 1)

    p_ke_e = np.asarray(PROTON_KE_EDGES, dtype=np.float64)
    p_th_e = np.asarray(PROTON_THETA_EDGES, dtype=np.float64)
    pi_ke_e = np.asarray(PION_KE_EDGES, dtype=np.float64)

    # Cutflow accumulators (all reco events + true CH numu CC signal events)
    mc_cf_all = {k: 0.0 for k in CUTFLOW_KEYS}
    mc_cf_sig = {k: 0.0 for k in CUTFLOW_KEYS}
    truth_sig_total_con = 0.0
    truth_sig_total_unc = 0.0

    # 7-observable accumulators (Unconstrained base, Constrained base, Constrained MnvTune v1)
    mc_unc = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    mc_unc_w2 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    mc_con = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    mc_con_w2 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    mc_mnv = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    mc_mnv_w2 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}

    mc_channels = {
        k: {c: np.zeros(n_obs_bins[k], dtype=np.float64) for c in GENIE_CHANNELS}
        for k in OBS_ORDER
    }

    # Systematic variations for all 7 observables (under constrained base + unconstrained PPFX)
    obs_ppfx_unc = {k: np.zeros((N_PPFX_UNIV, n_obs_bins[k]), dtype=np.float64) for k in OBS_ORDER}
    obs_ppfx_con = {k: np.zeros((N_PPFX_UNIV, n_obs_bins[k]), dtype=np.float64) for k in OBS_ORDER}
    obs_bf_con = {k: np.zeros((N_BF_UNIV, n_obs_bins[k]), dtype=np.float64) for k in OBS_ORDER}
    obs_mu_up = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    obs_mu_dn = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    obs_rec_up = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    obs_rec_dn = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    obs_genie_up = {k: {g: np.zeros(n_obs_bins[k], dtype=np.float64) for g in ALL_GENIE_KNOBS} for k in OBS_ORDER}
    obs_genie_dn = {k: {g: np.zeros(n_obs_bins[k], dtype=np.float64) for g in ALL_GENIE_KNOBS} for k in OBS_ORDER}

    # Differential efficiency & purity accumulators for all 7 inclusive variables
    eff_den_7 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    eff_den_7_w2 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    eff_num_7 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    pur_num_7 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    pur_den_7 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}
    pur_den_7_w2 = {k: np.zeros(n_obs_bins[k], dtype=np.float64) for k in OBS_ORDER}

    # Hadron/proton cut-variable differential efficiency, purity, FOM & track waterfall
    p_ke_eff_num = np.zeros(len(p_ke_e) - 1, dtype=np.float64)
    p_ke_eff_den = np.zeros(len(p_ke_e) - 1, dtype=np.float64)
    p_ke_eff_den_w2 = np.zeros(len(p_ke_e) - 1, dtype=np.float64)
    p_ke_pur_num = np.zeros(len(p_ke_e) - 1, dtype=np.float64)
    p_ke_pur_den = np.zeros(len(p_ke_e) - 1, dtype=np.float64)

    p_th_eff_num = np.zeros(len(p_th_e) - 1, dtype=np.float64)
    p_th_eff_den = np.zeros(len(p_th_e) - 1, dtype=np.float64)
    p_th_eff_den_w2 = np.zeros(len(p_th_e) - 1, dtype=np.float64)
    p_th_pur_num = np.zeros(len(p_th_e) - 1, dtype=np.float64)
    p_th_pur_den = np.zeros(len(p_th_e) - 1, dtype=np.float64)

    pi_ke_eff_num = np.zeros(len(pi_ke_e) - 1, dtype=np.float64)
    pi_ke_eff_den = np.zeros(len(pi_ke_e) - 1, dtype=np.float64)
    pi_ke_eff_den_w2 = np.zeros(len(pi_ke_e) - 1, dtype=np.float64)
    pi_ke_pur_num = np.zeros(len(pi_ke_e) - 1, dtype=np.float64)
    pi_ke_pur_den = np.zeros(len(pi_ke_e) - 1, dtype=np.float64)

    pid_true_p = np.zeros(len(PID_SCORE_EDGES) - 1, dtype=np.float64)
    pid_non_p = np.zeros(len(PID_SCORE_EDGES) - 1, dtype=np.float64)

    # Track cut waterfall (weighted): [all_cand_trks, outside_blind_zone, ke>=150, score>=0.23]
    trk_wf_all = np.zeros(4, dtype=np.float64)
    trk_wf_true_p = np.zeros(4, dtype=np.float64)
    true_protons_gt150_active = 0.0

    # Multiplicity differential eff & purity (N_p and N_ch in {0, 1, 2, >=3})
    np_eff_den = np.zeros(4, dtype=np.float64)
    np_eff_den_w2 = np.zeros(4, dtype=np.float64)
    np_eff_num = np.zeros(4, dtype=np.float64)
    np_pur_num = np.zeros(4, dtype=np.float64)
    np_pur_den = np.zeros(4, dtype=np.float64)

    nch_eff_den = np.zeros(4, dtype=np.float64)
    nch_eff_den_w2 = np.zeros(4, dtype=np.float64)
    nch_eff_num = np.zeros(4, dtype=np.float64)
    nch_pur_num = np.zeros(4, dtype=np.float64)
    nch_pur_den = np.zeros(4, dtype=np.float64)

    # 4-point T_p unfolding stability FOM (18-cell = 3 mult x 6 p_T)
    spec18 = MultiplicityGridSpec.minerva_default(max_multiplicity=2, multiplicity_name="N_p")
    tp_truth_18 = {tp: np.zeros(18, dtype=np.float64) for tp in TP_STABILITY_THRESHOLDS_MEV}
    tp_mig_18 = {tp: np.zeros((18, 18), dtype=np.float64) for tp in TP_STABILITY_THRESHOLDS_MEV}
    tp_reco_ge2_sig = {tp: 0.0 for tp in TP_STABILITY_THRESHOLDS_MEV}
    tp_reco_ge2_bg = {tp: 0.0 for tp in TP_STABILITY_THRESHOLDS_MEV}

    # 2D (p_||, p_T) 36-cell accumulators
    t_2d_base = np.zeros(n_2d, dtype=np.float64)
    t_2d_mnv = np.zeros(n_2d, dtype=np.float64)
    r_2d_tot = np.zeros(n_2d, dtype=np.float64)
    r_2d_tot_w2 = np.zeros(n_2d, dtype=np.float64)
    r_2d_sig = np.zeros(n_2d, dtype=np.float64)
    r_2d_bg = np.zeros(n_2d, dtype=np.float64)
    r_2d_eff_num = np.zeros(n_2d, dtype=np.float64)
    r_2d_ppfx = np.zeros((N_PPFX_UNIV, n_2d), dtype=np.float64)
    r_2d_bf = np.zeros((N_BF_UNIV, n_2d), dtype=np.float64)
    r_2d_mu_up = np.zeros(n_2d, dtype=np.float64)
    r_2d_mu_dn = np.zeros(n_2d, dtype=np.float64)
    r_2d_rec_up = np.zeros(n_2d, dtype=np.float64)
    r_2d_rec_dn = np.zeros(n_2d, dtype=np.float64)
    r_2d_genie_up = {g: np.zeros(n_2d, dtype=np.float64) for g in ALL_GENIE_KNOBS}
    r_2d_genie_dn = {g: np.zeros(n_2d, dtype=np.float64) for g in ALL_GENIE_KNOBS}

    # 2D Higher-Resonance (W, p_T) 24-cell accumulators (1.40 <= W < 1.80)
    t_hr_base = np.zeros(n_hr, dtype=np.float64)
    t_hr_mnv = np.zeros(n_hr, dtype=np.float64)
    r_hr_tot = np.zeros(n_hr, dtype=np.float64)
    r_hr_tot_w2 = np.zeros(n_hr, dtype=np.float64)
    r_hr_sig_in = np.zeros(n_hr, dtype=np.float64)
    r_hr_out_lo = np.zeros(n_hr, dtype=np.float64)
    r_hr_out_hi = np.zeros(n_hr, dtype=np.float64)
    r_hr_eff_num = np.zeros(n_hr, dtype=np.float64)
    r_hr_ppfx = np.zeros((N_PPFX_UNIV, n_hr), dtype=np.float64)
    r_hr_mu_up = np.zeros(n_hr, dtype=np.float64)
    r_hr_mu_dn = np.zeros(n_hr, dtype=np.float64)
    r_hr_rec_up = np.zeros(n_hr, dtype=np.float64)
    r_hr_rec_dn = np.zeros(n_hr, dtype=np.float64)
    r_hr_genie_up = {g: np.zeros(n_hr, dtype=np.float64) for g in ALL_GENIE_KNOBS}
    r_hr_genie_dn = {g: np.zeros(n_hr, dtype=np.float64) for g in ALL_GENIE_KNOBS}

    # High-W sideband under constrained flux
    m_sb18_con = 0.0
    m_sb18_con_w2 = 0.0
    m_sb19_con = 0.0
    m_sb18_con_pt = np.zeros(len(pt2_e) - 1, dtype=np.float64)

    bf_diag_sample: Dict[str, Any] = {}

    bundle = iter_minerva_two_tree(
        [mc_file],
        reco_branches=MC_RECO_BRANCHES,
        truth_branches=MC_TRUTH_BRANCHES,
        step_size=step_size,
    )
    pot_used = float(bundle["meta_pot"].get("POT_Used") or 0.0)

    # --- 1. Truth tree stream ---
    if bundle["truth_stream"] is not None:
        for tc in bundle["truth_stream"]:
            n_t = int(len(tc))
            if n_t == 0:
                continue
            is_sig, true_pt, w_unc = _evaluate_truth_signal_chunk(tc, region="tracker_ch")
            if not bool(np.any(is_sig)):
                continue
            tkin = _extract_true_event_kinematics(tc, n_t)
            w_nue = compute_nue_flux_constraint_weights(tkin["enu_reco"], curve=flux_curve)
            w_con = w_unc * w_nue
            kin_for_mnv = {
                "p_t_gev": true_pt,
                "q2_gev2": np.where(np.isfinite(tkin["q2_reco"]), tkin["q2_reco"], 0.0),
                "e_recoil_gev": np.where(np.isfinite(tkin["recoil_e"]), tkin["recoil_e"], 0.0),
                "w_exp_gev": np.where(np.isfinite(tkin["w_exp"]), tkin["w_exp"], 0.0),
            }
            w_mnv = w_con * extract_mnvtune_v1_weights_from_chunk(tc, kin_for_mnv)["w_total"]

            truth_sig_total_unc += float(np.sum(w_unc[is_sig]))
            truth_sig_total_con += float(np.sum(w_con[is_sig]))

            w_s = w_con[is_sig]
            w_s2 = w_s * w_s
            for ok_name in OBS_ORDER:
                vals = tkin[ok_name][is_sig]
                eff_den_7[ok_name] += _hist_1d(vals, obs_edges[ok_name], w_s)
                eff_den_7_w2[ok_name] += _hist_1d(vals, obs_edges[ok_name], w_s2)

            # 2D (p_||, p_T) truth
            pt_s = tkin["muon_pt"][is_sig]
            pz_s = tkin["muon_pz"][is_sig]
            ok2 = np.isfinite(pt_s) & np.isfinite(pz_s)
            if bool(np.any(ok2)):
                t_2d_base += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e], weights=w_s[ok2])[0].ravel()
                t_2d_mnv += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e], weights=w_mnv[is_sig][ok2])[0].ravel()

            # 2D Higher-Resonance (W, p_T) truth
            w_t_s = tkin["w_exp"][is_sig]
            in_hr = np.isfinite(pt_s) & np.isfinite(w_t_s) & (w_t_s >= float(hrw_e[0])) & (w_t_s < float(hrw_e[-1]))
            if bool(np.any(in_hr)):
                t_hr_base += np.histogram2d(w_t_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e], weights=w_s[in_hr])[0].ravel()
                t_hr_mnv += np.histogram2d(w_t_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e], weights=w_mnv[is_sig][in_hr])[0].ravel()

            # True multiplicity denominators (frozen 150 MeV + 4-point T_p thresholds)
            thad_150 = extract_truth_hadrons(
                tc,
                proton_ke_min_mev=FROZEN_TP_MEV,
                pion_ke_min_mev=FROZEN_TPI_MEV,
                event_mask=is_sig,
            )
            np_t_c = np.minimum(thad_150["n_true_protons"][is_sig], 3)
            nch_t_c = np.minimum(thad_150["n_true_charged_hadrons"][is_sig], 3)
            for m_i in range(4):
                mm = np_t_c == m_i
                if bool(np.any(mm)):
                    np_eff_den[m_i] += float(np.sum(w_s[mm]))
                    np_eff_den_w2[m_i] += float(np.sum(w_s2[mm]))
                mm_c = nch_t_c == m_i
                if bool(np.any(mm_c)):
                    nch_eff_den[m_i] += float(np.sum(w_s[mm_c]))
                    nch_eff_den_w2[m_i] += float(np.sum(w_s2[mm_c]))

            # 4-point T_p truth denominators on 18-cell grid
            p_ev = thad_150["part_event_idx"]
            p_ke = thad_150["part_ke_mev"]
            p_th = thad_150["part_theta_deg"]
            p_isp = thad_150["part_is_proton"]
            not_blind_p = p_isp & ((p_th < 70.0) | (p_th > 110.0))
            for tp_thr in TP_STABILITY_THRESHOLDS_MEV:
                pass_p = not_blind_p & (p_ke > float(tp_thr))
                n_p_thr = np.bincount(p_ev[pass_p], minlength=n_t).astype(np.int64) if bool(np.any(pass_p)) else np.zeros(n_t, dtype=np.int64)
                c18 = spec18.cell_index(n_p_thr[is_sig], pt_s)
                ok_c = c18 >= 0
                if bool(np.any(ok_c)):
                    np.add.at(tp_truth_18[tp_thr], c18[ok_c], w_s[ok_c])

    # --- 2. MasterAnaDev Reco tree stream ---
    for rc in bundle["reco_stream"]:
        fields = _get_chunk_fields(rc)
        n_ev = int(len(rc))
        if n_ev == 0:
            continue
        kin = extract_masteranadev_kinematics(rc, is_mc=True)
        tkin = _extract_true_event_kinematics(rc, n_ev)
        is_sig, _, _ = _evaluate_truth_signal_chunk(rc, region="tracker_ch")

        w_unc = np.asarray(kin["base_weight"], dtype=np.float64)
        w_nue = compute_nue_flux_constraint_weights(tkin["enu_reco"], curve=flux_curve)
        w_con = w_unc * w_nue
        w_mnv = w_con * extract_mnvtune_v1_weights_from_chunk(rc, kin)["w_total"]

        # Exact cumulative weighted cutflow (all reco vs true CH signal)
        in_z = np.isfinite(kin["vz"]) & (kin["vz"] >= 5980.0) & (kin["vz"] <= 8422.0)
        in_reg = target_region_mask(kin["vx"], kin["vy"], kin["vz"], "tracker_ch")
        m_minos = in_reg & kin["is_minos_match"]
        m_qp = m_minos & np.isfinite(kin["muon_qp"]) & (kin["muon_qp"] < 0.0)
        m_tdead = m_qp & np.isfinite(kin["deadtime"]) & (kin["deadtime"] <= 1.0)
        m_theta = m_tdead & np.isfinite(kin["theta_mu_deg"]) & (kin["theta_mu_deg"] < MAX_MUON_THETA_DEG)
        m_pz = m_theta & np.isfinite(kin["p_z_gev"]) & (kin["p_z_gev"] > MIN_MUON_PZ_GEV) & (kin["p_z_gev"] < MAX_MUON_PZ_GEV)
        step_masks = (
            np.ones(n_ev, dtype=bool),
            in_z,
            in_reg,
            m_minos,
            m_qp,
            m_tdead,
            m_theta,
            m_pz,
        )
        for ck, sm in zip(CUTFLOW_KEYS, step_masks):
            mc_cf_all[ck] += float(np.sum(w_con[sm]))
            mc_cf_sig[ck] += float(np.sum(w_con[sm & is_sig]))

        sel = m_pz
        # Muon & recoil energy-scale shifted kinematics (evaluated across full chunk because p_z cut shifts!)
        sh_mu_up = _recompute_shifted_kinematics(kin, muon_scale=1.0 + MUON_ENERGY_SCALE_FRAC_SHIFT, recoil_scale=1.0)
        sh_mu_dn = _recompute_shifted_kinematics(kin, muon_scale=1.0 - MUON_ENERGY_SCALE_FRAC_SHIFT, recoil_scale=1.0)
        sh_rec_up = _recompute_shifted_kinematics(kin, muon_scale=1.0, recoil_scale=1.0 + RECOIL_ENERGY_SCALE_FRAC_SHIFT)
        sh_rec_dn = _recompute_shifted_kinematics(kin, muon_scale=1.0, recoil_scale=1.0 - RECOIL_ENERGY_SCALE_FRAC_SHIFT)

        for ok_name in OBS_ORDER:
            ed = obs_edges[ok_name]
            if bool(np.any(sh_mu_up["mask"])):
                m_u = sh_mu_up["mask"]
                obs_mu_up[ok_name] += _hist_1d(sh_mu_up[ok_name][m_u], ed, w_con[m_u])
            if bool(np.any(sh_mu_dn["mask"])):
                m_d = sh_mu_dn["mask"]
                obs_mu_dn[ok_name] += _hist_1d(sh_mu_dn[ok_name][m_d], ed, w_con[m_d])
            if bool(np.any(sh_rec_up["mask"])):
                m_ru = sh_rec_up["mask"]
                obs_rec_up[ok_name] += _hist_1d(sh_rec_up[ok_name][m_ru], ed, w_con[m_ru])
            if bool(np.any(sh_rec_dn["mask"])):
                m_rd = sh_rec_dn["mask"]
                obs_rec_dn[ok_name] += _hist_1d(sh_rec_dn[ok_name][m_rd], ed, w_con[m_rd])

        # 2D muon/recoil scale shifts
        for sh_obj, target_2d, target_hr in (
            (sh_mu_up, r_2d_mu_up, r_hr_mu_up),
            (sh_mu_dn, r_2d_mu_dn, r_hr_mu_dn),
            (sh_rec_up, r_2d_rec_up, r_hr_rec_up),
            (sh_rec_dn, r_2d_rec_dn, r_hr_rec_dn),
        ):
            ms = sh_obj["mask"]
            if bool(np.any(ms)):
                pt_sh = sh_obj["muon_pt"][ms]
                pz_sh = sh_obj["muon_pz"][ms]
                w_sh = sh_obj["w_exp"][ms]
                wc_sh = w_con[ms]
                ok2 = np.isfinite(pt_sh) & np.isfinite(pz_sh)
                if bool(np.any(ok2)):
                    target_2d += np.histogram2d(pz_sh[ok2], pt_sh[ok2], bins=[pz2_e, pt2_e], weights=wc_sh[ok2])[0].ravel()
                in_h = np.isfinite(pt_sh) & np.isfinite(w_sh) & (w_sh >= float(hrw_e[0])) & (w_sh < float(hrw_e[-1]))
                if bool(np.any(in_h)):
                    target_hr += np.histogram2d(w_sh[in_h], pt_sh[in_h], bins=[hrw_e, pt2_e], weights=wc_sh[in_h])[0].ravel()

        if not bool(np.any(sel)):
            continue

        sel_sig = sel & is_sig
        w_unc_s = w_unc[sel]
        w_con_s = w_con[sel]
        w_mnv_s = w_mnv[sel]
        ch_s = kin["mc_channel_label"][sel]

        # Extract real PPFX & BeamFocus universe matrices on selected events ONLY (super fast!)
        ppfx_mat, n_p_u = extract_ppfx_universe_ratios(rc, fields, n_ev, max_universes=N_PPFX_UNIV)
        bf_mat, n_bf_u, bf_diag = extract_beam_focus_universe_ratios(rc, fields, n_ev, max_universes=N_BF_UNIV)
        if not bf_diag_sample and bf_diag.get("present"):
            bf_diag_sample = bf_diag

        w_ppfx_unc_s = (w_unc_s[:, None] * ppfx_mat[sel, :n_p_u]) if (ppfx_mat is not None and n_p_u == N_PPFX_UNIV) else None
        w_ppfx_con_s = (w_con_s[:, None] * ppfx_mat[sel, :n_p_u]) if (ppfx_mat is not None and n_p_u == N_PPFX_UNIV) else None
        w_bf_con_s = (w_con_s[:, None] * bf_mat[sel, :n_bf_u]) if (bf_mat is not None and n_bf_u == N_BF_UNIV) else None

        # Pre-extract 17 GENIE knob +/-1 sigma arrays on selected events
        genie_pm1_s: Dict[str, Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
        for g in ALL_GENIE_KNOBS:
            g_dn, g_up, g_ok = extract_genie_knob_pm1(rc, fields, g, n_ev)
            if g_ok:
                genie_pm1_s[g] = (w_con_s * g_dn[sel], w_con_s * g_up[sel])

        # Accumulate all 7 inclusive observables
        for ok_name in OBS_ORDER:
            ed = obs_edges[ok_name]
            rv = np.asarray(kin[OBS_KIN_KEY[ok_name]][sel], dtype=np.float64)
            mc_unc[ok_name] += _hist_1d(rv, ed, w_unc_s)
            mc_unc_w2[ok_name] += _hist_1d(rv, ed, w_unc_s * w_unc_s)
            mc_con[ok_name] += _hist_1d(rv, ed, w_con_s)
            mc_con_w2[ok_name] += _hist_1d(rv, ed, w_con_s * w_con_s)
            mc_mnv[ok_name] += _hist_1d(rv, ed, w_mnv_s)
            mc_mnv_w2[ok_name] += _hist_1d(rv, ed, w_mnv_s * w_mnv_s)

            for cname in GENIE_CHANNELS:
                cm = ch_s == cname
                if bool(np.any(cm)):
                    mc_channels[ok_name][cname] += _hist_1d(rv[cm], ed, w_con_s[cm])

            if w_ppfx_unc_s is not None and w_ppfx_con_s is not None:
                obs_ppfx_unc[ok_name] += _hist_1d_multi_univ(rv, ed, w_ppfx_unc_s)
                obs_ppfx_con[ok_name] += _hist_1d_multi_univ(rv, ed, w_ppfx_con_s)
            if w_bf_con_s is not None:
                obs_bf_con[ok_name] += _hist_1d_multi_univ(rv, ed, w_bf_con_s)

            for g, (wg_dn, wg_up) in genie_pm1_s.items():
                obs_genie_dn[ok_name][g] += _hist_1d(rv, ed, wg_dn)
                obs_genie_up[ok_name][g] += _hist_1d(rv, ed, wg_up)

            # Differential efficiency numerator (true var) & differential purity (reco var)
            pur_den_7[ok_name] += _hist_1d(rv, ed, w_con_s)
            pur_den_7_w2[ok_name] += _hist_1d(rv, ed, w_con_s * w_con_s)
            if bool(np.any(sel_sig)):
                pur_num_7[ok_name] += _hist_1d(np.asarray(kin[OBS_KIN_KEY[ok_name]][sel_sig], dtype=np.float64), ed, w_con[sel_sig])
                eff_num_7[ok_name] += _hist_1d(tkin[ok_name][sel_sig], ed, w_con[sel_sig])

        # Accumulate 2D (p_||, p_T) reco & systematics
        pt_s = np.asarray(kin["p_t_gev"][sel], dtype=np.float64)
        pz_s = np.asarray(kin["p_z_gev"][sel], dtype=np.float64)
        w_s = np.asarray(kin["w_exp_gev"][sel], dtype=np.float64)
        is_sig_s = is_sig[sel]
        ok2 = np.isfinite(pt_s) & np.isfinite(pz_s)
        if bool(np.any(ok2)):
            r_2d_tot += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e], weights=w_con_s[ok2])[0].ravel()
            r_2d_tot_w2 += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e], weights=(w_con_s[ok2] ** 2))[0].ravel()
            ok2_sig = ok2 & is_sig_s
            ok2_bg = ok2 & (~is_sig_s)
            if bool(np.any(ok2_sig)):
                r_2d_sig += np.histogram2d(pz_s[ok2_sig], pt_s[ok2_sig], bins=[pz2_e, pt2_e], weights=w_con_s[ok2_sig])[0].ravel()
            if bool(np.any(ok2_bg)):
                r_2d_bg += np.histogram2d(pz_s[ok2_bg], pt_s[ok2_bg], bins=[pz2_e, pt2_e], weights=w_con_s[ok2_bg])[0].ravel()
            if w_ppfx_con_s is not None:
                r_2d_ppfx += _hist_2d_multi_univ(pz_s, pt_s, pz2_e, pt2_e, w_ppfx_con_s)
            if w_bf_con_s is not None:
                r_2d_bf += _hist_2d_multi_univ(pz_s, pt_s, pz2_e, pt2_e, w_bf_con_s)
            for g, (wg_dn, wg_up) in genie_pm1_s.items():
                r_2d_genie_dn[g] += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e], weights=wg_dn[ok2])[0].ravel()
                r_2d_genie_up[g] += np.histogram2d(pz_s[ok2], pt_s[ok2], bins=[pz2_e, pt2_e], weights=wg_up[ok2])[0].ravel()

        if bool(np.any(sel_sig)):
            tpt_ss = tkin["muon_pt"][sel_sig]
            tpz_ss = tkin["muon_pz"][sel_sig]
            ok2_t = np.isfinite(tpt_ss) & np.isfinite(tpz_ss)
            if bool(np.any(ok2_t)):
                r_2d_eff_num += np.histogram2d(tpz_ss[ok2_t], tpt_ss[ok2_t], bins=[pz2_e, pt2_e], weights=w_con[sel_sig][ok2_t])[0].ravel()

        # Accumulate 2D Higher-Resonance (W_exp, p_T) & constrained high-W sideband
        wt_s = tkin["w_exp"][sel]
        in_hr = np.isfinite(pt_s) & np.isfinite(w_s) & (w_s >= float(hrw_e[0])) & (w_s < float(hrw_e[-1]))
        if bool(np.any(in_hr)):
            r_hr_tot += np.histogram2d(w_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e], weights=w_con_s[in_hr])[0].ravel()
            r_hr_tot_w2 += np.histogram2d(w_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e], weights=(w_con_s[in_hr] ** 2))[0].ravel()
            sig_in_m = in_hr & is_sig_s & np.isfinite(wt_s) & (wt_s >= float(hrw_e[0])) & (wt_s < float(hrw_e[-1]))
            out_lo_m = in_hr & ((~is_sig_s) | (~np.isfinite(wt_s)) | (wt_s < float(hrw_e[0])))
            out_hi_m = in_hr & is_sig_s & np.isfinite(wt_s) & (wt_s >= float(hrw_e[-1]))
            if bool(np.any(sig_in_m)):
                r_hr_sig_in += np.histogram2d(w_s[sig_in_m], pt_s[sig_in_m], bins=[hrw_e, pt2_e], weights=w_con_s[sig_in_m])[0].ravel()
            if bool(np.any(out_lo_m)):
                r_hr_out_lo += np.histogram2d(w_s[out_lo_m], pt_s[out_lo_m], bins=[hrw_e, pt2_e], weights=w_con_s[out_lo_m])[0].ravel()
            if bool(np.any(out_hi_m)):
                r_hr_out_hi += np.histogram2d(w_s[out_hi_m], pt_s[out_hi_m], bins=[hrw_e, pt2_e], weights=w_con_s[out_hi_m])[0].ravel()
            if w_ppfx_con_s is not None:
                r_hr_ppfx += _hist_2d_multi_univ(w_s, pt_s, hrw_e, pt2_e, w_ppfx_con_s)
            for g, (wg_dn, wg_up) in genie_pm1_s.items():
                r_hr_genie_dn[g] += np.histogram2d(w_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e], weights=wg_dn[in_hr])[0].ravel()
                r_hr_genie_up[g] += np.histogram2d(w_s[in_hr], pt_s[in_hr], bins=[hrw_e, pt2_e], weights=wg_up[in_hr])[0].ravel()

        if bool(np.any(sel_sig)):
            tw_ss = tkin["w_exp"][sel_sig]
            tpt_ss = tkin["muon_pt"][sel_sig]
            in_hr_t = np.isfinite(tw_ss) & np.isfinite(tpt_ss) & (tw_ss >= float(hrw_e[0])) & (tw_ss < float(hrw_e[-1]))
            if bool(np.any(in_hr_t)):
                r_hr_eff_num += np.histogram2d(tw_ss[in_hr_t], tpt_ss[in_hr_t], bins=[hrw_e, pt2_e], weights=w_con[sel_sig][in_hr_t])[0].ravel()

        sb18_m = np.isfinite(w_s) & (w_s > 1.8)
        if bool(np.any(sb18_m)):
            m_sb18_con += float(np.sum(w_con_s[sb18_m]))
            m_sb18_con_w2 += float(np.sum(w_con_s[sb18_m] ** 2))
            m_sb18_con_pt += np.histogram(pt_s[sb18_m & np.isfinite(pt_s)], bins=pt2_e, weights=w_con_s[sb18_m & np.isfinite(pt_s)])[0]
        sb19_m = np.isfinite(w_s) & (w_s > 1.9)
        if bool(np.any(sb19_m)):
            m_sb19_con += float(np.sum(w_con_s[sb19_m]))

        # --- Hadron track differential efficiency, purity, FOMs, and 4-point T_p stability ---
        thad = extract_truth_hadrons(
            rc,
            proton_ke_min_mev=FROZEN_TP_MEV,
            pion_ke_min_mev=FROZEN_TPI_MEV,
            event_mask=sel,
        )
        # Extract reco tracks with zero blind exclusion first? No, extract_reco_tracks_masteranadev
        # uses (70, 110) by default; to measure theta_p INSIDE 70-110 deg explicitly, pass (181, 182)!
        rtrk_full_th = extract_reco_tracks_masteranadev(
            rc,
            proton_ke_min_mev=FROZEN_TP_MEV,
            pion_ke_min_mev=FROZEN_TPI_MEV,
            proton_score_cut=FROZEN_PSCORE,
            blind_theta_range=(181.0, 182.0),
            event_mask=sel,
            return_vectors=True,
        )
        rtrk_std = extract_reco_tracks_masteranadev(
            rc,
            proton_ke_min_mev=FROZEN_TP_MEV,
            pion_ke_min_mev=FROZEN_TPI_MEV,
            proton_score_cut=FROZEN_PSCORE,
            event_mask=sel,
            return_vectors=True,
        )

        # Matched truth-reco hadrons (with full theta range to see 70-110 deg blind zone directly!)
        matched_full = match_truth_reco_hadrons(
            thad,
            rtrk_full_th,
            max_delta_theta_deg=20.0,
            selected_mask=sel_sig,
            event_weights=w_con,
        )
        # Proton T_p efficiency (outside 70-110 deg blind zone) & theta_p efficiency (all angles, T_p >= 150 MeV)
        tp_ke = matched_full["proton_ke_mev"]
        tp_th = matched_full["proton_theta_deg"]
        tp_m = matched_full["proton_matched"]
        tp_w = matched_full["proton_weights"]
        if tp_ke.size > 0:
            act_th = (tp_th < 70.0) | (tp_th > 110.0)
            p_ke_eff_den += _hist_1d(tp_ke[act_th], p_ke_e, tp_w[act_th])
            p_ke_eff_den_w2 += _hist_1d(tp_ke[act_th], p_ke_e, tp_w[act_th] ** 2)
            p_ke_eff_num += _hist_1d(tp_ke[act_th & tp_m], p_ke_e, tp_w[act_th & tp_m])

            gt150 = tp_ke >= FROZEN_TP_MEV
            true_protons_gt150_active += float(np.sum(tp_w[gt150 & act_th]))
            p_th_eff_den += _hist_1d(tp_th[gt150], p_th_e, tp_w[gt150])
            p_th_eff_den_w2 += _hist_1d(tp_th[gt150], p_th_e, tp_w[gt150] ** 2)
            p_th_eff_num += _hist_1d(tp_th[gt150 & tp_m], p_th_e, tp_w[gt150 & tp_m])

        # Pion T_pi efficiency (outside 70-110 deg)
        tpi_ke = matched_full["pion_ke_mev"]
        tpi_th = matched_full["pion_theta_deg"]
        tpi_m = matched_full["pion_matched"]
        tpi_w = matched_full["pion_weights"]
        if tpi_ke.size > 0:
            act_pi = (tpi_th < 70.0) | (tpi_th > 110.0)
            pi_ke_eff_den += _hist_1d(tpi_ke[act_pi], pi_ke_e, tpi_w[act_pi])
            pi_ke_eff_den_w2 += _hist_1d(tpi_ke[act_pi], pi_ke_e, tpi_w[act_pi] ** 2)
            pi_ke_eff_num += _hist_1d(tpi_ke[act_pi & tpi_m], pi_ke_e, tpi_w[act_pi & tpi_m])

        # Reco track purity vs T_p, theta_p, score1, T_pi, and track cut waterfall!
        r_ev = rtrk_full_th["prong_event_idx"]
        r_ke = rtrk_full_th["prong_ke_mev"]
        r_th = rtrk_full_th["prong_theta_deg"]
        r_sc = rtrk_full_th["prong_proton_score"]
        r_isp = matched_full["reco_is_true_proton"]
        r_w = matched_full["reco_weights"]
        if r_ev.size > 0:
            in_sig_r = is_sig[r_ev]
            r_act_th = (r_th < 70.0) | (r_th > 110.0)
            r_gt150 = r_ke >= FROZEN_TP_MEV
            r_pass_sc = r_sc >= FROZEN_PSCORE

            # Track waterfall on selected signal events
            m_w0 = in_sig_r
            m_w1 = m_w0 & r_act_th
            m_w2 = m_w1 & r_gt150
            m_w3 = m_w2 & r_pass_sc
            for wi, wm in enumerate((m_w0, m_w1, m_w2, m_w3)):
                trk_wf_all[wi] += float(np.sum(r_w[wm]))
                trk_wf_true_p[wi] += float(np.sum(r_w[wm & r_isp]))

            # Proton purity vs T_p (for active-angle score-passing tracks)
            m_pke = in_sig_r & r_act_th & r_pass_sc
            p_ke_pur_den += _hist_1d(r_ke[m_pke], p_ke_e, r_w[m_pke])
            p_ke_pur_num += _hist_1d(r_ke[m_pke & r_isp], p_ke_e, r_w[m_pke & r_isp])

            # Proton purity vs theta_p (for T_p >= 150, score >= 0.23)
            m_pth = in_sig_r & r_gt150 & r_pass_sc
            p_th_pur_den += _hist_1d(r_th[m_pth], p_th_e, r_w[m_pth])
            p_th_pur_num += _hist_1d(r_th[m_pth & r_isp], p_th_e, r_w[m_pth & r_isp])

            # Pion-like purity vs T_pi (tracks below proton score cut: non-proton fraction!)
            m_pike = in_sig_r & r_act_th & (~r_pass_sc)
            pi_ke_pur_den += _hist_1d(r_ke[m_pike], pi_ke_e, r_w[m_pike])
            pi_ke_pur_num += _hist_1d(r_ke[m_pike & (~r_isp)], pi_ke_e, r_w[m_pike & (~r_isp)])

            # PID score FOM histograms (active angle, T >= 150 MeV)
            m_pid = in_sig_r & r_act_th & r_gt150
            if bool(np.any(m_pid)):
                sc_c = np.clip(r_sc[m_pid], 0.0, 1.0 - 1e-12)
                isp_c = r_isp[m_pid]
                w_c = r_w[m_pid]
                if bool(np.any(isp_c)):
                    pid_true_p += np.histogram(sc_c[isp_c], bins=PID_SCORE_EDGES, weights=w_c[isp_c])[0]
                if bool(np.any(~isp_c)):
                    pid_non_p += np.histogram(sc_c[~isp_c], bins=PID_SCORE_EDGES, weights=w_c[~isp_c])[0]

        # Multiplicity differential efficiency (diagonal retention) & purity (N_p and N_ch in {0,1,2,>=3})
        r_np_c = np.minimum(rtrk_std["n_reco_protons"][sel], 3)
        r_nch_c = np.minimum(rtrk_std["n_reco_charged_hadrons"][sel], 3)
        t_np_c = np.minimum(thad["n_true_protons"][sel], 3)
        t_nch_c = np.minimum(thad["n_true_charged_hadrons"][sel], 3)
        for m_i in range(4):
            # Purity of reco bin m_i: fraction that are true signal AND have matching true multiplicity m_i
            rm_p = r_np_c == m_i
            np_pur_den[m_i] += float(np.sum(w_con_s[rm_p]))
            np_pur_num[m_i] += float(np.sum(w_con_s[rm_p & is_sig_s & (t_np_c == m_i)]))
            # Efficiency of true bin m_i: selected signal with true==m_i AND reco==m_i
            np_eff_num[m_i] += float(np.sum(w_con_s[is_sig_s & (t_np_c == m_i) & (r_np_c == m_i)]))

            rm_c = r_nch_c == m_i
            nch_pur_den[m_i] += float(np.sum(w_con_s[rm_c]))
            nch_pur_num[m_i] += float(np.sum(w_con_s[rm_c & is_sig_s & (t_nch_c == m_i)]))
            nch_eff_num[m_i] += float(np.sum(w_con_s[is_sig_s & (t_nch_c == m_i) & (r_nch_c == m_i)]))

        # 4-point T_p unfolding stability migration matrices on 18-cell grid
        p_ev_t = thad["part_event_idx"]
        p_ke_t = thad["part_ke_mev"]
        p_th_t = thad["part_theta_deg"]
        p_isp_t = thad["part_is_proton"]
        not_bl_t = p_isp_t & ((p_th_t < 70.0) | (p_th_t > 110.0))

        r_ev_s = rtrk_std["prong_event_idx"]
        r_ke_s = rtrk_std["prong_ke_mev"]
        r_sc_s = rtrk_std["prong_proton_score"]
        r_pass_s = r_sc_s >= FROZEN_PSCORE
        tpt_sel_sig = tkin["muon_pt"][sel_sig]
        rpt_sel_sig = np.asarray(kin["p_t_gev"][sel_sig], dtype=np.float64)
        w_sel_sig = w_con[sel_sig]

        for tp_thr in TP_STABILITY_THRESHOLDS_MEV:
            pt_pass = not_bl_t & (p_ke_t > float(tp_thr))
            nt_thr = np.bincount(p_ev_t[pt_pass], minlength=n_ev).astype(np.int64) if bool(np.any(pt_pass)) else np.zeros(n_ev, dtype=np.int64)
            pr_pass = r_pass_s & (r_ke_s > float(tp_thr))
            nr_thr = np.bincount(r_ev_s[pr_pass], minlength=n_ev).astype(np.int64) if bool(np.any(pr_pass)) else np.zeros(n_ev, dtype=np.int64)

            if bool(np.any(sel_sig)):
                ci = spec18.cell_index(nr_thr[sel_sig], rpt_sel_sig)
                cj = spec18.cell_index(nt_thr[sel_sig], tpt_sel_sig)
                ok_m = (ci >= 0) & (cj >= 0)
                if bool(np.any(ok_m)):
                    np.add.at(tp_mig_18[tp_thr], (ci[ok_m], cj[ok_m]), w_sel_sig[ok_m])

            # High-N statistical power S / sqrt(S + B) for reco N_p >= 2
            reco_ge2 = nr_thr[sel] >= 2
            true_ge2 = is_sig_s & (nt_thr[sel] >= 2)
            tp_reco_ge2_sig[tp_thr] += float(np.sum(w_con_s[reco_ge2 & true_ge2]))
            tp_reco_ge2_bg[tp_thr] += float(np.sum(w_con_s[reco_ge2 & (~true_ge2)]))

    return {
        "pot_used": pot_used,
        "mc_cf_all": mc_cf_all,
        "mc_cf_sig": mc_cf_sig,
        "truth_sig_total_con": truth_sig_total_con,
        "truth_sig_total_unc": truth_sig_total_unc,
        "mc_unc": mc_unc,
        "mc_unc_w2": mc_unc_w2,
        "mc_con": mc_con,
        "mc_con_w2": mc_con_w2,
        "mc_mnv": mc_mnv,
        "mc_mnv_w2": mc_mnv_w2,
        "mc_channels": mc_channels,
        "obs_ppfx_unc": obs_ppfx_unc,
        "obs_ppfx_con": obs_ppfx_con,
        "obs_bf_con": obs_bf_con,
        "obs_mu_up": obs_mu_up,
        "obs_mu_dn": obs_mu_dn,
        "obs_rec_up": obs_rec_up,
        "obs_rec_dn": obs_rec_dn,
        "obs_genie_up": obs_genie_up,
        "obs_genie_dn": obs_genie_dn,
        "eff_den_7": eff_den_7,
        "eff_den_7_w2": eff_den_7_w2,
        "eff_num_7": eff_num_7,
        "pur_num_7": pur_num_7,
        "pur_den_7": pur_den_7,
        "pur_den_7_w2": pur_den_7_w2,
        "p_ke_eff_num": p_ke_eff_num,
        "p_ke_eff_den": p_ke_eff_den,
        "p_ke_eff_den_w2": p_ke_eff_den_w2,
        "p_ke_pur_num": p_ke_pur_num,
        "p_ke_pur_den": p_ke_pur_den,
        "p_th_eff_num": p_th_eff_num,
        "p_th_eff_den": p_th_eff_den,
        "p_th_eff_den_w2": p_th_eff_den_w2,
        "p_th_pur_num": p_th_pur_num,
        "p_th_pur_den": p_th_pur_den,
        "pi_ke_eff_num": pi_ke_eff_num,
        "pi_ke_eff_den": pi_ke_eff_den,
        "pi_ke_eff_den_w2": pi_ke_eff_den_w2,
        "pi_ke_pur_num": pi_ke_pur_num,
        "pi_ke_pur_den": pi_ke_pur_den,
        "pid_true_p": pid_true_p,
        "pid_non_p": pid_non_p,
        "trk_wf_all": trk_wf_all,
        "trk_wf_true_p": trk_wf_true_p,
        "true_protons_gt150_active": true_protons_gt150_active,
        "np_eff_den": np_eff_den,
        "np_eff_den_w2": np_eff_den_w2,
        "np_eff_num": np_eff_num,
        "np_pur_num": np_pur_num,
        "np_pur_den": np_pur_den,
        "nch_eff_den": nch_eff_den,
        "nch_eff_den_w2": nch_eff_den_w2,
        "nch_eff_num": nch_eff_num,
        "nch_pur_num": nch_pur_num,
        "nch_pur_den": nch_pur_den,
        "tp_truth_18": tp_truth_18,
        "tp_mig_18": tp_mig_18,
        "tp_reco_ge2_sig": tp_reco_ge2_sig,
        "tp_reco_ge2_bg": tp_reco_ge2_bg,
        "t_2d_base": t_2d_base,
        "t_2d_mnv": t_2d_mnv,
        "r_2d_tot": r_2d_tot,
        "r_2d_tot_w2": r_2d_tot_w2,
        "r_2d_sig": r_2d_sig,
        "r_2d_bg": r_2d_bg,
        "r_2d_eff_num": r_2d_eff_num,
        "r_2d_ppfx": r_2d_ppfx,
        "r_2d_bf": r_2d_bf,
        "r_2d_mu_up": r_2d_mu_up,
        "r_2d_mu_dn": r_2d_mu_dn,
        "r_2d_rec_up": r_2d_rec_up,
        "r_2d_rec_dn": r_2d_rec_dn,
        "r_2d_genie_up": r_2d_genie_up,
        "r_2d_genie_dn": r_2d_genie_dn,
        "t_hr_base": t_hr_base,
        "t_hr_mnv": t_hr_mnv,
        "r_hr_tot": r_hr_tot,
        "r_hr_tot_w2": r_hr_tot_w2,
        "r_hr_sig_in": r_hr_sig_in,
        "r_hr_out_lo": r_hr_out_lo,
        "r_hr_out_hi": r_hr_out_hi,
        "r_hr_eff_num": r_hr_eff_num,
        "r_hr_ppfx": r_hr_ppfx,
        "r_hr_mu_up": r_hr_mu_up,
        "r_hr_mu_dn": r_hr_mu_dn,
        "r_hr_rec_up": r_hr_rec_up,
        "r_hr_rec_dn": r_hr_rec_dn,
        "r_hr_genie_up": r_hr_genie_up,
        "r_hr_genie_dn": r_hr_genie_dn,
        "m_sb18_con": m_sb18_con,
        "m_sb18_con_w2": m_sb18_con_w2,
        "m_sb19_con": m_sb19_con,
        "m_sb18_con_pt": m_sb18_con_pt,
        "bf_diag_sample": bf_diag_sample,
    }


def _merge_nested(acc: Any, item: Any) -> Any:
    if isinstance(acc, dict) and isinstance(item, dict):
        return {k: _merge_nested(acc[k], item[k]) for k in acc}
    if isinstance(acc, np.ndarray):
        return acc + item
    if isinstance(acc, (int, float)):
        return acc + item
    return acc


def _build_syst_cov_bundle(
    cv: np.ndarray[Any, Any],
    *,
    ppfx_univs: np.ndarray[Any, Any],
    bf_univs: Optional[np.ndarray[Any, Any]],
    mu_up: np.ndarray[Any, Any],
    mu_dn: np.ndarray[Any, Any],
    rec_up: np.ndarray[Any, Any],
    rec_dn: np.ndarray[Any, Any],
    genie_up: Mapping[str, np.ndarray[Any, Any]],
    genie_dn: Mapping[str, np.ndarray[Any, Any]],
    use_constrained_flux: bool = True,
) -> Tuple[np.ndarray[Any, Any], Dict[str, np.ndarray[Any, Any]], Dict[str, Any]]:
    """Assemble full systematic covariance & per-source std breakdown for any observable."""
    flux_info = build_constrained_ppfx_covariance(
        cv,
        ppfx_univs,
        constrained_norm_frac_err=CONSTRAINED_ME_FLUX_FRAC_ERR,
        beam_focus_universes=bf_univs,
        n_shape_modes=3,
    )
    cov_flux = flux_info["cov_constrained"] if use_constrained_flux else flux_info["cov_unconstrained"]
    cov_mu = lateral_shift_covariance(cv, mu_up, mu_dn, mode="two_universe")
    cov_rec = lateral_shift_covariance(cv, rec_up, rec_dn, mode="two_universe")
    mass_vec = TARGET_MASS_FRAC_ERR * cv
    cov_mass = np.outer(mass_vec, mass_vec)

    cov_xsec = np.zeros_like(cov_flux)
    for g in GENIE_XSEC_KNOBS:
        if g in genie_up and g in genie_dn:
            cov_xsec += lateral_shift_covariance(cv, genie_up[g], genie_dn[g], mode="two_universe")
    cov_fsi = np.zeros_like(cov_flux)
    for g in GENIE_FSI_KNOBS:
        if g in genie_up and g in genie_dn:
            cov_fsi += lateral_shift_covariance(cv, genie_up[g], genie_dn[g], mode="two_universe")

    cov_tot = cov_flux + cov_mu + cov_rec + cov_mass + cov_xsec + cov_fsi
    cov_tot = 0.5 * (cov_tot + cov_tot.T)
    breakdown_std = {
        "flux": np.sqrt(np.maximum(np.diag(cov_flux), 0.0)),
        "muon_scale": np.sqrt(np.maximum(np.diag(cov_mu), 0.0)),
        "recoil_scale": np.sqrt(np.maximum(np.diag(cov_rec), 0.0)),
        "target_mass": np.sqrt(np.maximum(np.diag(cov_mass), 0.0)),
        "genie_xsec": np.sqrt(np.maximum(np.diag(cov_xsec), 0.0)),
        "genie_fsi": np.sqrt(np.maximum(np.diag(cov_fsi), 0.0)),
    }
    return cov_tot, breakdown_std, flux_info


def _run_nuisance_2d_extraction(nuisance_dir: Path) -> Dict[str, Any]:
    """Extract live 100k-event NUISANCE 2D (p_T, p_||) & (p_T, W_hr) predictions from flat trees."""
    summary_p = nuisance_dir / "highstat_nuisance_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    ch_gens = summary.get("ch_generators") or {}

    models = ("GENIE_3_AR23", "GENIE_3_G18_10a", "GENIE_3_G21_11a", "NuWro_21_09", "NEUT_5")
    out: Dict[str, Any] = {}
    for mid in models:
        flat_p = nuisance_dir / "CH" / mid / f"{mid}_CH_flat.root"
        if not flat_p.is_file():
            continue
        tp = (ch_gens.get(mid) or {}).get("truth_predictions") or {}
        norm_sc = float(tp.get("exact_xml_norm_scale_applied") or 1.0)
        out[mid] = extract_nuisance_2d_predictions(flat_p, exact_xml_norm_scale=norm_sc)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MINERvA Internal Tech Note cross-check batteries.")
    parser.add_argument("--data-workers", type=int, default=min(os.cpu_count() or 8, 8))
    parser.add_argument("--mc-workers", type=int, default=min(os.cpu_count() or 6, 6))
    parser.add_argument("--step-size", type=str, default="40 MB")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "docs" / "minerva_technote" / "minerva_technote_results.json",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=REPO_ROOT / "reports" / "runs" / "minerva_technote_2026-12-29",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("[technote] Loading official Fermilab ME NuMI constrained & unconstrained flux curves...", flush=True)
    flux_curve = load_nue_flux_constraint_curve(DEFAULT_CONSTRAINED_FLUX_PATH, DEFAULT_UNCONSTRAINED_FLUX_PATH)
    print(
        f"[technote] Flux ratio con/unc: global={flux_curve['global_ratio_con_over_unc']:.4f}, "
        f"2-8 GeV peak={flux_curve['peak_2_to_8_gev_ratio']:.4f}, "
        f"conservation diff={flux_curve['flux_conservation_rel_diff']:.2e}",
        flush=True,
    )

    data_manifest = REPO_ROOT / "docs" / "minerva_full_paper" / "manifests" / "playlist1a_data_expanded_manifest.json"
    mc_manifest = REPO_ROOT / "docs" / "minerva_full_paper" / "manifests" / "playlist1a_mc_expanded_manifest.json"
    data_files, data_pot_manifest = _load_manifest_paths(data_manifest)
    mc_files, mc_pot_manifest = _load_manifest_paths(mc_manifest)
    print(
        f"[technote] Discovered {len(data_files)} Playlist 1A Data subruns & {len(mc_files)} MC subruns.",
        flush=True,
    )

    # 1. Parallel Data Pass
    t_d0 = time.perf_counter()
    n_dw = max(1, min(int(args.data_workers), len(data_files)))
    batches: List[List[str]] = [[] for _ in range(n_dw)]
    for i, fp in enumerate(data_files):
        batches[i % n_dw].append(fp)
    print(f"[technote] Running parallel Data pass ({len(data_files)} files across {n_dw} workers)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_dw) as ex:
        d_parts = list(ex.map(_process_data_batch, [(b, args.step_size) for b in batches if b]))
    d_merged = d_parts[0]
    for p in d_parts[1:]:
        d_merged = _merge_nested(d_merged, p)
    data_pot = float(d_merged["pot_used"]) or data_pot_manifest
    print(
        f"[technote] Data pass done in {time.perf_counter() - t_d0:.1f}s: "
        f"{d_merged['cutflow']['after_muon_pz_1p5_to_60gev']:,} selected CH events, POT={data_pot:.4e}",
        flush=True,
    )

    # 2. Parallel MC Pass (12 full MC subruns, Truth + MasterAnaDev)
    t_m0 = time.perf_counter()
    n_mw = max(1, min(int(args.mc_workers), len(mc_files)))
    print(f"[technote] Running parallel MC pass ({len(mc_files)} full subruns across {n_mw} workers)...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_mw) as ex:
        m_parts = list(ex.map(_process_mc_file, [(fp, flux_curve, args.step_size) for fp in mc_files]))
    bf_diag = next((p["bf_diag_sample"] for p in m_parts if p.get("bf_diag_sample")), {})
    m_clean = [{k: v for k, v in p.items() if k != "bf_diag_sample"} for p in m_parts]
    m_merged = m_clean[0]
    for p in m_clean[1:]:
        m_merged = _merge_nested(m_merged, p)
    mc_pot = float(m_merged["pot_used"]) or mc_pot_manifest
    pot_scale = data_pot / mc_pot
    print(
        f"[technote] MC pass done in {time.perf_counter() - t_m0:.1f}s: "
        f"MC POT={mc_pot:.4e}, pot_scale={pot_scale:.6f}, BeamFocus non_unity={bf_diag.get('non_unity')}",
        flush=True,
    )

    # 3. Live 100k-event NUISANCE 2D flat-tree extraction
    nuisance_2d = _run_nuisance_2d_extraction(Path(r"C:\dataset\minerva\nuisance_highstat"))
    print(f"[technote] Extracted live 2D NUISANCE predictions for {sorted(nuisance_2d.keys())}", flush=True)

    # 4. Assemble Battery 1: All 7 inclusive kinematics (Unconstrained, Constrained Base, Constrained MnvTune v1)
    ps = pot_scale
    ps2 = ps * ps
    obs_results: Dict[str, Any] = {}
    enu_fit_inputs: Dict[str, Any] = {}
    pt_fit_inputs: Dict[str, Any] = {}

    for ok_name in OBS_ORDER:
        ed = TECHNOTE_7OBS_BINS[ok_name]
        unit = TECHNOTE_7OBS_UNITS[ok_name]
        d_c = np.asarray(d_merged["obs_cnt"][ok_name], dtype=np.float64)
        d_w2 = np.maximum(d_c, 0.0)

        # (a) Unconstrained PPFX (v1 baseline)
        m_u = m_merged["mc_unc"][ok_name] * ps
        m_u_v = m_merged["mc_unc_w2"][ok_name] * ps2
        # Scale lateral shifts gently to unconstrained norm ratio for apples-to-apples v1 cov
        u_scale_bin = np.where(m_merged["mc_con"][ok_name] > 0.0, m_merged["mc_unc"][ok_name] / np.where(m_merged["mc_con"][ok_name] > 0.0, m_merged["mc_con"][ok_name], 1.0), 1.0)
        cov_u, bd_u, _ = _build_syst_cov_bundle(
            m_u,
            ppfx_univs=m_merged["obs_ppfx_unc"][ok_name] * ps,
            bf_univs=None,
            mu_up=m_merged["obs_mu_up"][ok_name] * ps * u_scale_bin,
            mu_dn=m_merged["obs_mu_dn"][ok_name] * ps * u_scale_bin,
            rec_up=m_merged["obs_rec_up"][ok_name] * ps * u_scale_bin,
            rec_dn=m_merged["obs_rec_dn"][ok_name] * ps * u_scale_bin,
            genie_up={g: m_merged["obs_genie_up"][ok_name][g] * ps * u_scale_bin for g in ALL_GENIE_KNOBS},
            genie_dn={g: m_merged["obs_genie_dn"][ok_name][g] * ps * u_scale_bin for g in ALL_GENIE_KNOBS},
            use_constrained_flux=False,
        )
        sum_unc = summarize_observable_with_full_cov(
            name=ok_name,
            unit=unit,
            edges=ed,
            data_counts=d_c,
            data_sumw2=d_w2,
            mc_counts=m_u,
            mc_stat_var=m_u_v,
            syst_cov=cov_u,
            syst_breakdown_std=bd_u,
        )

        # (b) nu-e Constrained GENIE 2.12.6 base
        m_c = m_merged["mc_con"][ok_name] * ps
        m_c_v = m_merged["mc_con_w2"][ok_name] * ps2
        cov_c, bd_c, flux_c_info = _build_syst_cov_bundle(
            m_c,
            ppfx_univs=m_merged["obs_ppfx_con"][ok_name] * ps,
            bf_univs=m_merged["obs_bf_con"][ok_name] * ps,
            mu_up=m_merged["obs_mu_up"][ok_name] * ps,
            mu_dn=m_merged["obs_mu_dn"][ok_name] * ps,
            rec_up=m_merged["obs_rec_up"][ok_name] * ps,
            rec_dn=m_merged["obs_rec_dn"][ok_name] * ps,
            genie_up={g: m_merged["obs_genie_up"][ok_name][g] * ps for g in ALL_GENIE_KNOBS},
            genie_dn={g: m_merged["obs_genie_dn"][ok_name][g] * ps for g in ALL_GENIE_KNOBS},
            use_constrained_flux=True,
        )
        sum_con = summarize_observable_with_full_cov(
            name=ok_name,
            unit=unit,
            edges=ed,
            data_counts=d_c,
            data_sumw2=d_w2,
            mc_counts=m_c,
            mc_stat_var=m_c_v,
            syst_cov=cov_c,
            syst_breakdown_std=bd_c,
        )

        # (c) nu-e Constrained GENIE 2.12.6 + MnvTune v1 (reweighted)
        m_mv = m_merged["mc_mnv"][ok_name] * ps
        m_mv_v = m_merged["mc_mnv_w2"][ok_name] * ps2
        mv_scale_bin = np.where(m_c > 0.0, m_mv / np.where(m_c > 0.0, m_c, 1.0), 1.0)
        cov_mv = cov_c * np.outer(mv_scale_bin, mv_scale_bin)
        bd_mv = {sk: sv * mv_scale_bin for sk, sv in bd_c.items()}
        sum_mv = summarize_observable_with_full_cov(
            name=ok_name,
            unit=unit,
            edges=ed,
            data_counts=d_c,
            data_sumw2=d_w2,
            mc_counts=m_mv,
            mc_stat_var=m_mv_v,
            syst_cov=cov_mv,
            syst_breakdown_std=bd_mv,
        )

        obs_results[ok_name] = {
            "unconstrained_genie212_base": sum_unc,
            "constrained_genie212_base": sum_con,
            "constrained_genie212_mnvtune_v1": sum_mv,
            "genie_channels_constrained_pot": {
                cname: [float(v) for v in (m_merged["mc_channels"][ok_name][cname] * ps).tolist()]
                for cname in GENIE_CHANNELS
            },
            "flux_uncertainty_comparison": {
                "unconstrained_ppfx_frac_err": [float(v) for v in flux_c_info["unconstrained_frac_err_by_bin"].tolist()],
                "constrained_ppfx_frac_err": [float(v) for v in flux_c_info["constrained_frac_err_by_bin"].tolist()],
                "beam_focus_shape_frac_err": [float(v) for v in flux_c_info["beam_focus_shape_frac_err_by_bin"].tolist()],
                "shape_mode_explained_variance": flux_c_info["shape_mode_explained_variance"],
            },
        }

        if ok_name in ("enu_reco", "muon_pt"):
            # Prepare linearized 1-sigma shift templates for the diagnostic pull fit
            exp_names = [
                "Flux_norm_nue_3.3pct",
                "PPFX_shape_PC1",
                "PPFX_shape_PC2",
                "PPFX_shape_PC3",
                "Muon_E_scale_1pct",
                "CH_target_mass_1.4pct",
                "Recoil_E_scale_2pct",
            ]
            exp_templates_base = [
                flux_c_info["norm_template"],
                flux_c_info["shape_templates"][0],
                flux_c_info["shape_templates"][1],
                flux_c_info["shape_templates"][2],
                0.5 * (m_merged["obs_mu_up"][ok_name] - m_merged["obs_mu_dn"][ok_name]) * ps,
                TARGET_MASS_FRAC_ERR * m_c,
                0.5 * (m_merged["obs_rec_up"][ok_name] - m_merged["obs_rec_dn"][ok_name]) * ps,
            ]
            genie_names = [f"GENIE_{g}" for g in LEADING_GENIE_PULL_KNOBS]
            genie_templates_base = [
                0.5 * (m_merged["obs_genie_up"][ok_name][g] - m_merged["obs_genie_dn"][ok_name][g]) * ps
                for g in LEADING_GENIE_PULL_KNOBS
            ]
            pack = {
                "d": d_c,
                "d_var": d_w2,
                "m_base": m_c,
                "m_base_var": m_c_v,
                "m_mnv": m_mv,
                "m_mnv_var": m_mv_v,
                "mv_scale": mv_scale_bin,
                "exp_names": exp_names,
                "exp_templates": exp_templates_base,
                "genie_names": genie_names,
                "genie_templates": genie_templates_base,
            }
            if ok_name == "enu_reco":
                enu_fit_inputs = pack
            else:
                pt_fit_inputs = pack

    # 5. Battery 1B: Diagnostic Linearized Gaussian Nuisance-Parameter Pull Fits
    def _run_pull_suite(pack: Mapping[str, Any], label_obs: str) -> Dict[str, Any]:
        s_exp_base = np.column_stack(pack["exp_templates"])
        s_all_base = np.column_stack(pack["exp_templates"] + pack["genie_templates"])
        mv_sc = pack["mv_scale"]
        s_exp_mnv = s_exp_base * mv_sc[:, None]
        s_all_mnv = s_all_base * mv_sc[:, None]
        all_names = list(pack["exp_names"]) + list(pack["genie_names"])
        all_groups = ["experimental"] * len(pack["exp_names"]) + ["genie_interaction"] * len(pack["genie_names"])

        return {
            "observable": label_obs,
            "exp_only_genie212_base": fit_experimental_nuisance_pulls(
                pack["d"], pack["m_base"], pack["d_var"], pack["m_base_var"],
                s_exp_base, pack["exp_names"], parameter_groups=["experimental"] * len(pack["exp_names"]),
            ),
            "exp_plus_genie_genie212_base": fit_experimental_nuisance_pulls(
                pack["d"], pack["m_base"], pack["d_var"], pack["m_base_var"],
                s_all_base, all_names, parameter_groups=all_groups,
            ),
            "exp_only_mnvtune_v1": fit_experimental_nuisance_pulls(
                pack["d"], pack["m_mnv"], pack["d_var"], pack["m_mnv_var"],
                s_exp_mnv, pack["exp_names"], parameter_groups=["experimental"] * len(pack["exp_names"]),
            ),
            "exp_plus_genie_mnvtune_v1": fit_experimental_nuisance_pulls(
                pack["d"], pack["m_mnv"], pack["d_var"], pack["m_mnv_var"],
                s_all_mnv, all_names, parameter_groups=all_groups,
            ),
        }

    pull_fits = {
        "enu_reco": _run_pull_suite(enu_fit_inputs, "enu_reco"),
        "muon_pt": _run_pull_suite(pt_fit_inputs, "muon_pt"),
        "joint_enu_and_pt": {
            "exp_only_mnvtune_v1": fit_experimental_nuisance_pulls(
                np.concatenate([enu_fit_inputs["d"], pt_fit_inputs["d"]]),
                np.concatenate([enu_fit_inputs["m_mnv"], pt_fit_inputs["m_mnv"]]),
                np.concatenate([enu_fit_inputs["d_var"], pt_fit_inputs["d_var"]]),
                np.concatenate([enu_fit_inputs["m_mnv_var"], pt_fit_inputs["m_mnv_var"]]),
                np.vstack([
                    np.column_stack(enu_fit_inputs["exp_templates"]) * enu_fit_inputs["mv_scale"][:, None],
                    np.column_stack(pt_fit_inputs["exp_templates"]) * pt_fit_inputs["mv_scale"][:, None],
                ]),
                enu_fit_inputs["exp_names"],
                parameter_groups=["experimental"] * len(enu_fit_inputs["exp_names"]),
            ),
        },
    }

    # 6. Battery 2: Differential Efficiency, Purity, Cut Waterfall, PID FOMs, and T_p Stability FOM
    diff_eff_pur_inclusive: Dict[str, Any] = {}
    for ok_name in OBS_ORDER:
        diff_eff_pur_inclusive[ok_name] = compute_differential_eff_purity_1d(
            m_merged["eff_num_7"][ok_name],
            m_merged["eff_den_7"][ok_name],
            m_merged["pur_num_7"][ok_name],
            m_merged["pur_den_7"][ok_name],
            TECHNOTE_7OBS_BINS[ok_name],
            eff_den_w2=m_merged["eff_den_7_w2"][ok_name],
            pur_den_w2=m_merged["pur_den_7_w2"][ok_name],
            variable_name=ok_name,
            unit=TECHNOTE_7OBS_UNITS[ok_name],
        )

    diff_eff_pur_hadrons: Dict[str, Any] = {
        "proton_ke_mev": compute_differential_eff_purity_1d(
            m_merged["p_ke_eff_num"],
            m_merged["p_ke_eff_den"],
            m_merged["p_ke_pur_num"],
            m_merged["p_ke_pur_den"],
            PROTON_KE_EDGES,
            eff_den_w2=m_merged["p_ke_eff_den_w2"],
            variable_name="T_p",
            unit="MeV",
        ),
        "proton_theta_deg": compute_differential_eff_purity_1d(
            m_merged["p_th_eff_num"],
            m_merged["p_th_eff_den"],
            m_merged["p_th_pur_num"],
            m_merged["p_th_pur_den"],
            PROTON_THETA_EDGES,
            eff_den_w2=m_merged["p_th_eff_den_w2"],
            variable_name="theta_p",
            unit="deg",
        ),
        "pion_ke_mev": compute_differential_eff_purity_1d(
            m_merged["pi_ke_eff_num"],
            m_merged["pi_ke_eff_den"],
            m_merged["pi_ke_pur_num"],
            m_merged["pi_ke_pur_den"],
            PION_KE_EDGES,
            eff_den_w2=m_merged["pi_ke_eff_den_w2"],
            variable_name="T_pi",
            unit="MeV",
        ),
        "multiplicity_N_p": compute_differential_eff_purity_1d(
            m_merged["np_eff_num"],
            m_merged["np_eff_den"],
            m_merged["np_pur_num"],
            m_merged["np_pur_den"],
            (-0.5, 0.5, 1.5, 2.5, 3.5),
            eff_den_w2=m_merged["np_eff_den_w2"],
            variable_name="N_p",
            unit="protons",
        ),
        "multiplicity_N_ch": compute_differential_eff_purity_1d(
            m_merged["nch_eff_num"],
            m_merged["nch_eff_den"],
            m_merged["nch_pur_num"],
            m_merged["nch_pur_den"],
            (-0.5, 0.5, 1.5, 2.5, 3.5),
            eff_den_w2=m_merged["nch_eff_den_w2"],
            variable_name="N_ch",
            unit="charged_hadrons",
        ),
    }

    # Cumulative cut-by-cut waterfall
    t_sig_tot = max(float(m_merged["truth_sig_total_con"]), 1.0)
    cut_labels = (
        "All MasterAnaDev Reco Events",
        "Fiducial Z [5980, 8422] mm",
        "Hexagonal Apothem <= 850 mm",
        "MINOS Track Match",
        "Negative Charge (q/p < 0)",
        "Dead Time <= 1 Discr. Pair",
        "Muon Angle theta_mu < 20 deg",
        "1.5 < p_||,mu < 60 GeV/c",
    )
    inc_waterfall: List[Dict[str, Any]] = []
    for ck, clbl in zip(CUTFLOW_KEYS, cut_labels):
        d_n = int(d_merged["cutflow"][ck])
        m_all = float(m_merged["mc_cf_all"][ck]) * ps
        m_sig = float(m_merged["mc_cf_sig"][ck]) * ps
        eff_c = float(m_merged["mc_cf_sig"][ck] / t_sig_tot)
        pur_c = float(m_merged["mc_cf_sig"][ck] / max(float(m_merged["mc_cf_all"][ck]), 1e-12))
        inc_waterfall.append(
            {
                "cut_key": ck,
                "label": clbl,
                "data_events": d_n,
                "mc_total_pot_scaled": m_all,
                "mc_signal_pot_scaled": m_sig,
                "cumulative_efficiency": min(max(eff_c, 0.0), 1.0),
                "sample_purity": min(max(pur_c, 0.0), 1.0),
                "eff_times_purity": min(max(eff_c, 0.0), 1.0) * min(max(pur_c, 0.0), 1.0),
            }
        )

    trk_wf_labels = (
        "All Reco Hadronic Tracks (in Selected CH Signal)",
        "Outside 70-110 deg Blind Zone",
        "Proton Kinetic Energy T_p >= 150 MeV",
        "Proton PID Score >= 0.23",
    )
    t_p_den_act = max(float(m_merged["true_protons_gt150_active"]), 1.0)
    trk_waterfall: List[Dict[str, Any]] = []
    for wi, wlbl in enumerate(trk_wf_labels):
        tot_t = float(m_merged["trk_wf_all"][wi])
        tp_t = float(m_merged["trk_wf_true_p"][wi])
        pur_t = tp_t / tot_t if tot_t > 0.0 else 0.0
        eff_t = min(tp_t / t_p_den_act, 1.0)
        trk_waterfall.append(
            {
                "step": wi + 1,
                "label": wlbl,
                "mc_tracks_pot_scaled": tot_t * ps,
                "mc_true_protons_pot_scaled": tp_t * ps,
                "proton_efficiency_vs_gt150_active": eff_t,
                "proton_purity": pur_t,
                "eff_times_purity": eff_t * pur_t,
            }
        )

    pid_foms = compute_pid_fom_curves(
        PID_SCORE_EDGES,
        m_merged["pid_true_p"],
        m_merged["pid_non_p"],
        pot_scale=ps,
        frozen_cut=FROZEN_PSCORE,
    )

    # 4-point T_p unfolding stability FOM table
    spec18_main = MultiplicityGridSpec.minerva_default(max_multiplicity=2, multiplicity_name="N_p")
    tp_records: List[Dict[str, Any]] = []
    for tp_thr in TP_STABILITY_THRESHOLDS_MEV:
        mig18 = m_merged["tp_mig_18"][tp_thr]
        tr18 = np.maximum(m_merged["tp_truth_18"][tp_thr], np.sum(mig18, axis=0))
        rmat, _eff_v = build_response_matrix(mig18, tr18)
        col_s = np.sum(rmat, axis=0)
        diag_v = np.where(col_s > 0.0, np.diag(rmat) / np.where(col_s > 0.0, col_s, 1.0), 0.0)
        diag_info = diagnose_response_stability(rmat, spec18_main)
        tp_records.append(
            {
                "proton_ke_min_mev": float(tp_thr),
                "grid_18": {
                    "mean_diag_np0": float(np.mean(diag_v[0:6])),
                    "mean_diag_np1": float(np.mean(diag_v[6:12])),
                    "mean_diag_np2p": float(np.mean(diag_v[12:18])),
                    "min_diag_np2p": float(np.min(diag_v[12:18])),
                    "condition_number": float(diag_info.get("condition_number") or 0.0),
                },
                "reco_np_ge2_signal_pot": float(m_merged["tp_reco_ge2_sig"][tp_thr]) * ps,
                "reco_np_ge2_bg_pot": float(m_merged["tp_reco_ge2_bg"][tp_thr]) * ps,
            }
        )
    tp_fom_table = compute_unfolding_stability_fom_table(tp_records)

    # 7. Battery 3A: Real 2D Double-Differential Inclusive d^2 sigma / (dp_T dp_||) (36 cells)
    phi_ch_con = float(flux_curve["integrated_con_cm2_per_pot"])
    n_nuc = DEFAULT_TRACKER_CH_N_NUCLEONS
    pt2_e = np.asarray(TECHNOTE_2D_PT_EDGES, dtype=np.float64)
    pz2_e = np.asarray(TECHNOTE_2D_PZ_EDGES, dtype=np.float64)
    cell_area_2d = np.outer(np.diff(pz2_e), np.diff(pt2_e)).ravel()

    d_2d = d_merged["d_2d_ptpz"].ravel()
    r_tot_2d = m_merged["r_2d_tot"] * ps
    r_bg_2d = m_merged["r_2d_bg"] * ps
    r_sig_2d = m_merged["r_2d_sig"] * ps
    t_base_2d = m_merged["t_2d_base"]
    t_mnv_2d = m_merged["t_2d_mnv"]
    eff_2d = np.where(t_base_2d > 0.0, m_merged["r_2d_eff_num"] / np.where(t_base_2d > 0.0, t_base_2d, 1.0), 0.0)
    eff_2d = np.clip(eff_2d, 0.0, 1.0)
    pur_2d = np.where(r_tot_2d > 0.0, r_sig_2d / np.where(r_tot_2d > 0.0, r_tot_2d, 1.0), 0.0)

    denom_2d = np.where(eff_2d > 1e-4, eff_2d * cell_area_2d * phi_ch_con * n_nuc * data_pot, 1.0)
    data_sig_2d = np.maximum(d_2d - r_bg_2d, 0.0)
    xsec_2d_data = np.where(eff_2d > 1e-4, data_sig_2d / denom_2d, 0.0)
    xsec_2d_stat_var = np.where(eff_2d > 1e-4, (np.maximum(d_2d, 0.0) + m_merged["r_2d_tot_w2"] * ps2) / (denom_2d ** 2), 0.0)

    # Full 36x36 systematic covariance propagated directly into d^2 sigma / (dp_T dp_||)
    cov_2d_yield, bd_2d_y, _ = _build_syst_cov_bundle(
        r_tot_2d,
        ppfx_univs=m_merged["r_2d_ppfx"] * ps,
        bf_univs=m_merged["r_2d_bf"] * ps,
        mu_up=m_merged["r_2d_mu_up"] * ps,
        mu_dn=m_merged["r_2d_mu_dn"] * ps,
        rec_up=m_merged["r_2d_rec_up"] * ps,
        rec_dn=m_merged["r_2d_rec_dn"] * ps,
        genie_up={g: m_merged["r_2d_genie_up"][g] * ps for g in ALL_GENIE_KNOBS},
        genie_dn={g: m_merged["r_2d_genie_dn"][g] * ps for g in ALL_GENIE_KNOBS},
        use_constrained_flux=True,
    )
    # Fractional systematic covariance scaled onto data_xsec_2d (matching MINERvA standard fractional propagation)
    safe_r2 = np.where(r_tot_2d > 0.0, r_tot_2d, 1.0)
    frac_cov_2d = (cov_2d_yield / safe_r2[:, None]) / safe_r2[None, :]
    cov_2d_syst = frac_cov_2d * np.outer(xsec_2d_data, xsec_2d_data)
    cov_2d_tot = np.diag(xsec_2d_stat_var) + cov_2d_syst
    cov_2d_tot = 0.5 * (cov_2d_tot + cov_2d_tot.T)

    # All 7 truth models on the exact 36-cell 2D (p_T, p_||) grid!
    mc_truth_denom_2d = cell_area_2d * phi_ch_con * n_nuc * mc_pot
    models_2d_ptpz: Dict[str, np.ndarray[Any, Any]] = {
        "GENIE_2_12_6_base": t_base_2d / mc_truth_denom_2d,
        "GENIE_2_12_6_MnvTune_v1_reweighted": t_mnv_2d / mc_truth_denom_2d,
    }
    for mid, nd in nuisance_2d.items():
        models_2d_ptpz[mid] = np.asarray(nd["d2sigma_dpt_dpz_flat"], dtype=np.float64)

    active_2d = (eff_2d > 0.05) & (xsec_2d_data > 0.0) & (np.diag(cov_2d_tot) > 0.0)
    idx_2d = np.flatnonzero(active_2d)
    chi2_2d_models: Dict[str, Any] = {}
    for mk, mvec in models_2d_ptpz.items():
        chi2_2d_models[mk] = normalize_chi2_summary(
            correlated_chi2_summary(
                xsec_2d_data[idx_2d],
                mvec[idx_2d],
                cov_2d_tot[np.ix_(idx_2d, idx_2d)],
                bin_widths=cell_area_2d[idx_2d],
            )
        )

    # 8. Battery 3B: Real 2D Higher-Resonance (p_T, W_exp) in 1.4 <= W < 1.8 GeV (24 cells)
    hrw_e = np.asarray(TECHNOTE_2D_HIGHRES_W_EDGES, dtype=np.float64)
    cell_area_hr = np.outer(np.diff(hrw_e), np.diff(pt2_e)).ravel()
    d_sb18 = float(d_merged["d_sb18"])
    m_sb18_pot = float(m_merged["m_sb18_con"]) * ps
    alpha_w18_con = float(d_sb18 / m_sb18_pot) if m_sb18_pot > 0.0 else 1.0
    alpha_w18_stat = float(alpha_w18_con * math.sqrt(1.0 / max(d_sb18, 1.0) + (float(m_merged["m_sb18_con_w2"]) * ps2) / max(m_sb18_pot ** 2, 1.0)))
    alpha_w19_con = float(float(d_merged["d_sb19"]) / max(float(m_merged["m_sb19_con"]) * ps, 1.0))

    d_hr = d_merged["d_2d_hr"].ravel()
    r_hr_tot = m_merged["r_hr_tot"] * ps
    r_hr_sig = m_merged["r_hr_sig_in"] * ps
    r_hr_lo = m_merged["r_hr_out_lo"] * ps
    r_hr_hi = m_merged["r_hr_out_hi"] * ps
    t_hr_base = m_merged["t_hr_base"]
    t_hr_mnv = m_merged["t_hr_mnv"]
    eff_hr = np.where(t_hr_base > 0.0, m_merged["r_hr_eff_num"] / np.where(t_hr_base > 0.0, t_hr_base, 1.0), 0.0)
    eff_hr = np.clip(eff_hr, 0.0, 1.0)
    pur_hr = np.where(r_hr_tot > 0.0, r_hr_sig / np.where(r_hr_tot > 0.0, r_hr_tot, 1.0), 0.0)

    data_hr_net = np.maximum(d_hr - r_hr_lo - alpha_w18_con * r_hr_hi, 0.0)
    denom_hr = np.where(eff_hr > 1e-4, eff_hr * cell_area_hr * phi_ch_con * n_nuc * data_pot, 1.0)
    xsec_hr_data = np.where(eff_hr > 1e-4, data_hr_net / denom_hr, 0.0)
    xsec_hr_stat_var = np.where(eff_hr > 1e-4, (np.maximum(d_hr, 0.0) + m_merged["r_hr_tot_w2"] * ps2) / (denom_hr ** 2), 0.0)

    cov_hr_yield, _, _ = _build_syst_cov_bundle(
        r_hr_tot,
        ppfx_univs=m_merged["r_hr_ppfx"] * ps,
        bf_univs=None,
        mu_up=m_merged["r_hr_mu_up"] * ps,
        mu_dn=m_merged["r_hr_mu_dn"] * ps,
        rec_up=m_merged["r_hr_rec_up"] * ps,
        rec_dn=m_merged["r_hr_rec_dn"] * ps,
        genie_up={g: m_merged["r_hr_genie_up"][g] * ps for g in ALL_GENIE_KNOBS},
        genie_dn={g: m_merged["r_hr_genie_dn"][g] * ps for g in ALL_GENIE_KNOBS},
        use_constrained_flux=True,
    )
    safe_rhr = np.where(r_hr_tot > 0.0, r_hr_tot, 1.0)
    frac_cov_hr = (cov_hr_yield / safe_rhr[:, None]) / safe_rhr[None, :]
    # Include 5% high-W sideband scale uncertainty on subtracted high-W feed-in
    sb_shift = np.where(eff_hr > 1e-4, (0.05 * alpha_w18_con * r_hr_hi) / denom_hr, 0.0)
    cov_hr_syst = frac_cov_hr * np.outer(xsec_hr_data, xsec_hr_data) + np.outer(sb_shift, sb_shift)
    cov_hr_tot = np.diag(xsec_hr_stat_var) + cov_hr_syst
    cov_hr_tot = 0.5 * (cov_hr_tot + cov_hr_tot.T)

    mc_truth_denom_hr = cell_area_hr * phi_ch_con * n_nuc * mc_pot
    models_2d_hr: Dict[str, np.ndarray[Any, Any]] = {
        "GENIE_2_12_6_base": t_hr_base / mc_truth_denom_hr,
        "GENIE_2_12_6_MnvTune_v1_reweighted": t_hr_mnv / mc_truth_denom_hr,
    }
    for mid, nd in nuisance_2d.items():
        models_2d_hr[mid] = np.asarray(nd["d2sigma_dpt_dw_hr_flat"], dtype=np.float64)

    active_hr = (eff_hr > 0.05) & (xsec_hr_data > 0.0) & (np.diag(cov_hr_tot) > 0.0)
    idx_hr = np.flatnonzero(active_hr)
    chi2_hr_models: Dict[str, Any] = {}
    for mk, mvec in models_2d_hr.items():
        chi2_hr_models[mk] = normalize_chi2_summary(
            correlated_chi2_summary(
                xsec_hr_data[idx_hr],
                mvec[idx_hr],
                cov_hr_tot[np.ix_(idx_hr, idx_hr)],
                bin_widths=cell_area_hr[idx_hr],
            )
        )

    # 9. Battery 3C: Triple-Differential 3D Feasibility Roadmap
    feas_3d_pz = compute_3d_feasibility_metrics(
        d_merged["d_3d_pz"],
        pt_edges=TECHNOTE_3D_PT_EDGES,
        second_edges=TECHNOTE_3D_PZ_EDGES,
        second_name="p_parallel_mu",
        second_unit="GeV/c",
        data_pot_1a=data_pot,
        full_me_pot=FULL_ME_EXPOSURE_POT,
    )
    feas_3d_rec = compute_3d_feasibility_metrics(
        d_merged["d_3d_rec"],
        pt_edges=TECHNOTE_3D_PT_EDGES,
        second_edges=TECHNOTE_3D_RECOIL_EDGES,
        second_name="E_recoil",
        second_unit="GeV",
        data_pot_1a=data_pot,
        full_me_pot=FULL_ME_EXPOSURE_POT,
    )

    # 10. Read-only carry-forward of verified v1 full-paper results (multiplicity, nuclear targets, ROOT6/MAT)
    v1_json_path = REPO_ROOT / "docs" / "minerva_full_paper" / "minerva_full_paper_results.json"
    v1_data = json.loads(v1_json_path.read_text(encoding="utf-8")) if v1_json_path.is_file() else {}

    elapsed = time.perf_counter() - t0
    payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(elapsed, 2),
        "repository_url": "https://github.com/oyesanyf/acdso",
        "author": "Femi Oyesanya",
        "document_role": "MINERvA Internal Technical Note & Collaboration Review Package",
        "synthetic_or_mock": False,
        "odp_provenance": {
            "playlist_1a_label": "Fermilab MINERvA ODP ME FHC minervame1A (MAD_minervame1A_*)",
            "playlist_1p_label": "Fermilab MINERvA ODP ME FHC minervame1P (MAD_minervame1P_*, water-filled)",
            "n_data_subruns_1a": len(data_files),
            "n_mc_subruns_1a": len(mc_files),
            "data_pot_used_1a": data_pot,
            "mc_pot_used_1a": mc_pot,
            "pot_scale_1a": pot_scale,
            "data_selected_ch_1a": int(d_merged["cutflow"]["after_muon_pz_1p5_to_60gev"]),
            "mc_truth_signal_ch_1a_con": float(m_merged["truth_sig_total_con"]),
            "full_me_exposure_pot": FULL_ME_EXPOSURE_POT,
            "full_me_exposure_scale": float(FULL_ME_EXPOSURE_POT / data_pot),
            "v1_full_paper_preserved_untouched": True,
        },
        "terminology_alignment": list(COLLABORATION_TERMINOLOGY_MAP),
        "flux_constraint_audit": {
            "nue_flux_curve": flux_curve,
            "beam_focus_branch_diagnostic": bf_diag,
        },
        "battery1_inclusive_7obs": obs_results,
        "battery1_nuisance_pull_fits": pull_fits,
        "battery2_eff_purity_and_foms": {
            "inclusive_cut_waterfall": inc_waterfall,
            "proton_track_cut_waterfall": trk_waterfall,
            "differential_inclusive_7vars": diff_eff_pur_inclusive,
            "differential_hadron_track_vars": diff_eff_pur_hadrons,
            "proton_pid_foms": pid_foms,
            "unfolding_stability_fom_tp_scan": tp_fom_table,
        },
        "battery3_2d_and_3d": {
            "inclusive_2d_pt_pz": {
                "n_cells": int(len(xsec_2d_data)),
                "n_active_cells": int(idx_2d.size),
                "pt_edges_gev_c": [float(v) for v in pt2_e.tolist()],
                "pz_edges_gev_c": [float(v) for v in pz2_e.tolist()],
                "cell_areas": [float(v) for v in cell_area_2d.tolist()],
                "data_counts": [float(v) for v in d_2d.tolist()],
                "mc_bg_pot_scaled": [float(v) for v in r_bg_2d.tolist()],
                "efficiency_2d": [float(v) for v in eff_2d.tolist()],
                "purity_2d": [float(v) for v in pur_2d.tolist()],
                "data_d2sigma_dpt_dpz": [float(v) for v in xsec_2d_data.tolist()],
                "data_stat_err": [float(v) for v in np.sqrt(xsec_2d_stat_var).tolist()],
                "data_syst_err": [float(v) for v in np.sqrt(np.maximum(np.diag(cov_2d_syst), 0.0)).tolist()],
                "data_total_err": [float(v) for v in np.sqrt(np.maximum(np.diag(cov_2d_tot), 0.0)).tolist()],
                "models_d2sigma_dpt_dpz": {mk: [float(v) for v in mv.tolist()] for mk, mv in models_2d_ptpz.items()},
                "chi2_by_model": chi2_2d_models,
                "total_covariance_36x36": cov_2d_tot.tolist(),
            },
            "higher_res_2d_pt_w": {
                "n_cells": int(len(xsec_hr_data)),
                "n_active_cells": int(idx_hr.size),
                "pt_edges_gev_c": [float(v) for v in pt2_e.tolist()],
                "w_edges_gev": [float(v) for v in hrw_e.tolist()],
                "alpha_high_W_gt_1p8_constrained": alpha_w18_con,
                "alpha_high_W_gt_1p8_stat_err": alpha_w18_stat,
                "alpha_high_W_gt_1p9_constrained": alpha_w19_con,
                "mean_window_purity": float(np.sum(r_hr_sig) / max(float(np.sum(r_hr_tot)), 1.0)),
                "data_counts": [float(v) for v in d_hr.tolist()],
                "efficiency_2d": [float(v) for v in eff_hr.tolist()],
                "purity_2d": [float(v) for v in pur_hr.tolist()],
                "data_d2sigma_dpt_dw": [float(v) for v in xsec_hr_data.tolist()],
                "data_stat_err": [float(v) for v in np.sqrt(xsec_hr_stat_var).tolist()],
                "data_syst_err": [float(v) for v in np.sqrt(np.maximum(np.diag(cov_hr_syst), 0.0)).tolist()],
                "data_total_err": [float(v) for v in np.sqrt(np.maximum(np.diag(cov_hr_tot), 0.0)).tolist()],
                "models_d2sigma_dpt_dw": {mk: [float(v) for v in mv.tolist()] for mk, mv in models_2d_hr.items()},
                "chi2_by_model": chi2_hr_models,
            },
            "feasibility_3d_pt_pz_np": feas_3d_pz,
            "feasibility_3d_pt_recoil_np": feas_3d_rec,
        },
        "carried_forward_verified_v1": {
            "source_json": "docs/minerva_full_paper/minerva_full_paper_results.json",
            "flux_cm2_per_pot": v1_data.get("flux_cm2_per_pot"),
            "gate1_inclusive_summary": {
                "pt_edges_gev_c": (v1_data.get("gate1_inclusive") or {}).get("pt_edges_gev_c"),
                "data_dsigma_dpt": (v1_data.get("gate1_inclusive") or {}).get("data_dsigma_dpt"),
                "data_stat_err": (v1_data.get("gate1_inclusive") or {}).get("data_stat_err"),
                "data_total_err": (v1_data.get("gate1_inclusive") or {}).get("data_total_err"),
                "model_predictions_dsigma_dpt": (v1_data.get("gate1_inclusive") or {}).get("model_predictions_dsigma_dpt"),
                "chi2_by_model": (v1_data.get("gate1_inclusive") or {}).get("chi2_by_model"),
            },
            "michel_pion_misid_calibration": v1_data.get("michel_pion_misid_calibration"),
            "data_driven_two_proton_merging_control": (v1_data.get("efficiency_pid_and_merging") or {}).get("data_driven_two_proton_merging_control"),
            "multiplicity_channels": v1_data.get("multiplicity_channels"),
            "higher_resonance_w14_18": v1_data.get("higher_resonance_w14_18"),
            "nuclear_targets_absolute": v1_data.get("nuclear_targets_absolute"),
            "published_nuclear_suite": v1_data.get("published_nuclear_suite"),
            "root6_mat_cpp_parity": v1_data.get("root6_mat_cpp_parity"),
            "hepdata_release": v1_data.get("hepdata_release"),
        },
    }

    _write_json_atomic(args.out_json, payload)
    _write_json_atomic(args.run_dir / "minerva_technote_results.json", payload)

    # Print crisp console verification summary
    enu_u = obs_results["enu_reco"]["unconstrained_genie212_base"]
    enu_c = obs_results["enu_reco"]["constrained_genie212_base"]
    enu_m = obs_results["enu_reco"]["constrained_genie212_mnvtune_v1"]
    pf_exp = pull_fits["enu_reco"]["exp_only_mnvtune_v1"]
    pf_all = pull_fits["enu_reco"]["exp_plus_genie_mnvtune_v1"]
    print("\n================ MINERvA TECH NOTE SUMMARY ================")
    print(f"Elapsed: {elapsed:.1f}s")
    print(f"E_nu integral Data/MC: unc_base={enu_u['integral_data_over_mc']:.4f} -> con_base={enu_c['integral_data_over_mc']:.4f} -> con_mnv={enu_m['integral_data_over_mc']:.4f}")
    print(f"E_nu full-cov abs chi2/dof: unc={enu_u['chi2_summary']['abs_reduced_chi2']:.2f} -> con_base={enu_c['chi2_summary']['abs_reduced_chi2']:.2f} -> con_mnv={enu_m['chi2_summary']['abs_reduced_chi2']:.2f}")
    print(f"Pull fit E_nu (Exp-only, MnvTune): pre fullcov={pf_exp['reduced_chi2_prefit_fullcov']:.2f}, post_data={pf_exp['reduced_chi2_postfit_data_stat']:.2f}, penalty={pf_exp['chi2_postfit_penalty']:.2f}, max|pull|={pf_exp['max_abs_pull_sigma']:.2f}sig")
    print(f"Pull fit E_nu (Exp+GENIE, MnvTune): pre fullcov={pf_all['reduced_chi2_prefit_fullcov']:.2f}, post_data={pf_all['reduced_chi2_postfit_data_stat']:.2f}, penalty={pf_all['chi2_postfit_penalty']:.2f}, max|pull|={pf_all['max_abs_pull_sigma']:.2f}sig")
    print(f"2D (p_T, p_||) active cells={idx_2d.size}/36; chi2/dof by model:")
    for mk, cv in chi2_2d_models.items():
        print(f"  {mk:35s}: abs={cv['abs_reduced_chi2']:.2f}, shape={cv['shape_reduced_chi2']:.2f}")
    print(f"3D (p_T, p_||, N_p) cells >50 / >200 / >1000: 1A={feas_3d_pz['playlist_1a_summary']['cells_gt_50']}/{feas_3d_pz['playlist_1a_summary']['cells_gt_200']}/{feas_3d_pz['playlist_1a_summary']['cells_gt_1000']} -> FullME={feas_3d_pz['full_me_projected_summary']['cells_gt_50']}/{feas_3d_pz['full_me_projected_summary']['cells_gt_200']}/{feas_3d_pz['full_me_projected_summary']['cells_gt_1000']}")
    print(f"Wrote: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
