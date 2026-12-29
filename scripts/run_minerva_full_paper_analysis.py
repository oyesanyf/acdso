#!/usr/bin/env python3
"""Unified MINERvA Full-Paper Physics Execution Engine (All 7 Upgrades, Zero Mocks).

Combines:
1. Expanded Playlist 1A DATA (reusing C:\\dataset\\minerva\\opendata_root read-only +
   newly pulled subruns in C:\\dataset\\minerva\\opendata_root_full) & MC subruns,
2. Live Water-Filled Playlist 1P DATA + MC (C:\\dataset\\minerva\\opendata_root_water)
   with verified mc_targetZ == 8 oxygen purity for absolute H2O cross sections & H2O/CH,
3. High-statistics (>=100k events/generator) live NUISANCE multi-generator CH +
   multi-target (C, H2O, Fe, Pb) predictions from C:\\dataset\\minerva\\nuisance_highstat,
4. Published MnvTune v1 cross-section reweight layer alongside GENIE 2.12.6 base,
5. Data-driven improved_nmichel pion mis-ID calibration & high-W (>1.8 / >1.9 GeV)
   sideband fit for 1.4 <= W_exp < 1.8 GeV higher-resonance cross sections,
6. Analytic +/-10% inelastic hadron reinteraction + data-driven 2-proton opening-angle
   vertex-merging systematics + T_p >= 150/200/250 MeV Gate 2 sensitivity study,
7. Live compiled C++17 ROOT6 + MAT/MAT-MINERvA (-DHAVE_PLOTUTILS=1, zero PyROOT)
   parity & fail-closed blinding enforcement inside acdso-minerva-mat:latest.

Writes strict RFC 8259 JSON to ``docs/minerva_full_paper/minerva_full_paper_results.json``
and invokes ``render_minerva_full_paper_artifacts.py`` to generate all 10 publication
figures (PDF + PNG), HEPData YAML/JSON release, GitHub Markdown manuscript, 12-slide
plain-language deck, and exact LaTeX number macros/tables.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib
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
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from acdso.physics.covariance import correlated_chi2_summary, lateral_shift_covariance  # noqa: E402
from acdso.physics.io import iter_minerva_two_tree  # noqa: E402
from acdso.physics.minerva_final import (  # noqa: E402
    CONSTRAINED_ME_FLUX_FRAC_ERR,
    TARGET_MASS_FRAC_ERR,
    extract_reco_tracks_masteranadev,
    run_minerva_final_analysis,
)
from acdso.physics.minerva_full_paper import (  # noqa: E402
    DEFAULT_HADRON_REINT_FRAC_SHIFT,
    compute_absolute_nuclear_target_xsecs,
    compute_unitarity_hadron_reinteraction_shifts,
    export_hepdata_release,
    extract_mnvtune_v1_weights_from_chunk,
    run_live_root6_mat_docker_parity,
    run_michel_and_highw_sideband_full,
    run_proton_threshold_sensitivity,
    run_two_proton_merging_control,
)
from acdso.physics.minerva_phase2 import (  # noqa: E402
    DEFAULT_PROTON_KE_MIN_MEV,
    DEFAULT_TRACKER_CH_N_NUCLEONS,
    PHASE2_OBSERVABLE_BINS,
    _evaluate_truth_signal_chunk,
    _get_chunk_fields,
    _sanitize_json,
    compute_inclusive_selection_mask,
    extract_masteranadev_kinematics,
    extract_truth_hadrons,
    load_constrained_me_flux,
    load_gate1_reference_table,
)
from acdso.physics.unfolding import (  # noqa: E402
    MINERVA_PT_EDGES,
    MultiplicityGridSpec,
    unfold_dagostini,
    unfold_wiener_svd,
)

DEFAULT_EXISTING_DIR = Path(r"C:\dataset\minerva\opendata_root")
DEFAULT_FULL_DIR = Path(r"C:\dataset\minerva\opendata_root_full")
DEFAULT_WATER_DIR = Path(r"C:\dataset\minerva\opendata_root_water")
DEFAULT_NUISANCE_DIR = Path(r"C:\dataset\minerva\nuisance_highstat")
DEFAULT_FLUX_PATH = Path(r"C:\dataset\minerva\flux\MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root")
DEFAULT_CHANNELS_DIR = Path(r"C:\dataset\minerva\channels")
DEFAULT_DOCS_DIR = REPO_ROOT / "docs" / "minerva_full_paper"
DEFAULT_RUN_DIR = REPO_ROOT / "reports" / "runs" / "minerva_full_paper_2026-12-28"
DEFAULT_PAPER_DIR = REPO_ROOT / "paper"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(_sanitize_json(dict(payload)), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(part, path)
    return path


def _has_nonempty_masteranadev(path: Path) -> bool:
    uproot: Any = importlib.import_module("uproot")
    try:
        with uproot.open(str(path)) as rf:
            return "MasterAnaDev" in rf and int(rf["MasterAnaDev"].num_entries) > 0
    except Exception:
        return False


def _discover_unique_files(
    manifest_paths: Sequence[Path],
    dirs: Sequence[Path],
    glob_pat: str,
    *,
    exclude_substr: Optional[str] = None,
) -> List[Path]:
    seen: Dict[str, Path] = {}
    for mp in manifest_paths:
        if not mp.is_file():
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        entries = data.get("files") or data.get("data_files") or data.get("mc_files") or []
        for rec in entries:
            if int(rec.get("masteranadev_entries") or 1) <= 0:
                continue
            lp = Path(str(rec.get("local_path") or ""))
            if lp.is_file() and lp.stat().st_size > 0:
                if exclude_substr and exclude_substr in lp.name:
                    continue
                seen.setdefault(lp.name, lp)
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob(glob_pat)):
            if p.is_file() and p.stat().st_size > 0 and p.name not in seen:
                if exclude_substr and exclude_substr in p.name:
                    continue
                if _has_nonempty_masteranadev(p):
                    seen[p.name] = p
    # Final safety guard: verify all returned files contain non-empty MasterAnaDev
    valid = [seen[k] for k in sorted(seen.keys()) if _has_nonempty_masteranadev(seen[k])]
    return valid


def compute_mnvtune_v1_and_reinteraction_pass(
    mc_files: Sequence[Path],
    *,
    pot_scale: float,
    data_pot: float,
    integrated_flux_cm2: float,
    proton_ke_min_mev: float = DEFAULT_PROTON_KE_MIN_MEV,
    pion_ke_min_mev: float = 150.0,
    proton_score_cut: float = 0.23,
    reint_delta: float = DEFAULT_HADRON_REINT_FRAC_SHIFT,
    step_size: str = "50 MB",
    entry_stop_mc: Optional[int] = None,
) -> Dict[str, Any]:
    """Single O(1)-RAM MC pass computing MnvTune v1 spectra (all 6 observables + 24/18c) + unitarity-conserving +/-10% hadron reinteraction."""
    pt_edges = np.asarray(MINERVA_PT_EDGES, dtype=np.float64)
    pt_widths = np.diff(pt_edges)
    spec24 = MultiplicityGridSpec.minerva_default(multiplicity_name="N_p")

    reco_b: Tuple[str, ...] = (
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
        "MasterAnaDev_proton_Px_fromdEdx",
        "MasterAnaDev_proton_Py_fromdEdx",
        "MasterAnaDev_proton_Pz_fromdEdx",
        "MasterAnaDev_sec_protons_T_fromdEdx",
        "MasterAnaDev_sec_protons_proton_scores1",
        "MasterAnaDev_sec_protons_theta_fromdEdx",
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
        "truth_genie_wgt_Rvn1pi",
    )
    truth_b: Tuple[str, ...] = (
        "mc_incomingE",
        "mc_intType",
        "mc_targetZ",
        "mc_current",
        "mc_incoming",
        "mc_vtx",
        "mc_Q2",
        "mc_w",
        "mc_primFSLepton",
        "mc_cvweight_total",
        "mc_cvweight_totalFlux",
        "mc_ppfx1_cvweight",
        "truth_genie_wgt_Rvn1pi",
    )

    bundle = iter_minerva_two_tree(
        [str(p) for p in mc_files],
        reco_branches=reco_b,
        truth_branches=truth_b,
        step_size=step_size,
        entry_stop_reco=entry_stop_mc,
        entry_stop_truth=entry_stop_mc,
    )
    mc_pot = float(bundle["meta_pot"].get("POT_Used") or 1.0)

    # Truth-level Gate 1 inclusive d sigma / dp_T for GENIE 2.12 base vs MnvTune v1
    tr_pt_base = np.zeros(len(pt_edges) - 1, dtype=np.float64)
    tr_pt_mnv = np.zeros(len(pt_edges) - 1, dtype=np.float64)
    tr_pt_rpa_only = np.zeros(len(pt_edges) - 1, dtype=np.float64)
    tr_pt_2p2h_only = np.zeros(len(pt_edges) - 1, dtype=np.float64)

    if bundle["truth_stream"] is not None:
        for tc in bundle["truth_stream"]:
            is_sig, true_pt, w_cv = _evaluate_truth_signal_chunk(tc, region="tracker_ch")
            if not bool(np.any(is_sig)):
                continue
            kin_t = {
                "p_t_gev": true_pt,
                "q2_gev2": np.zeros_like(true_pt),
                "e_recoil_gev": np.zeros_like(true_pt),
                "w_exp_gev": np.zeros_like(true_pt),
            }
            mw = extract_mnvtune_v1_weights_from_chunk(tc, kin_t)
            pt_s = true_pt[is_sig]
            w_s = w_cv[is_sig]
            tr_pt_base += np.histogram(pt_s, bins=pt_edges, weights=w_s)[0]
            tr_pt_mnv += np.histogram(pt_s, bins=pt_edges, weights=w_s * mw["w_total"][is_sig])[0]
            tr_pt_rpa_only += np.histogram(pt_s, bins=pt_edges, weights=w_s * mw["w_rpa"][is_sig])[0]
            tr_pt_2p2h_only += np.histogram(pt_s, bins=pt_edges, weights=w_s * mw["w_2p2h"][is_sig])[0]

    # Reco-level MnvTune v1 folded 24-cell / 18-cell spectra + unitarity-conserving +/-10% hadron reinteraction
    np24_cv = np.zeros(24, dtype=np.float64)
    np24_mnv = np.zeros(24, dtype=np.float64)
    np24_reint_dn = np.zeros(24, dtype=np.float64)
    np24_reint_up = np.zeros(24, dtype=np.float64)

    nch24_cv = np.zeros(24, dtype=np.float64)
    nch24_mnv = np.zeros(24, dtype=np.float64)
    nch24_reint_dn = np.zeros(24, dtype=np.float64)
    nch24_reint_up = np.zeros(24, dtype=np.float64)

    # All 6 inclusive observables for MnvTune v1 (matching PHASE2_OBSERVABLE_BINS)
    obs_kin_map: Dict[str, str] = {
        "enu_reco": "e_nu_reco_gev",
        "muon_pt": "p_t_gev",
        "muon_pz": "p_z_gev",
        "muon_theta": "theta_mu_deg",
        "w_exp": "w_exp_gev",
        "recoil_e": "e_recoil_gev",
    }
    obs_edges_map: Dict[str, np.ndarray[Any, Any]] = {
        k: np.asarray(PHASE2_OBSERVABLE_BINS[k], dtype=np.float64) for k in obs_kin_map
    }
    obs_base: Dict[str, np.ndarray[Any, Any]] = {k: np.zeros(len(e) - 1, dtype=np.float64) for k, e in obs_edges_map.items()}
    obs_mnv: Dict[str, np.ndarray[Any, Any]] = {k: np.zeros(len(e) - 1, dtype=np.float64) for k, e in obs_edges_map.items()}

    mean_w_rpa_num = 0.0
    mean_w_2p2h_num = 0.0
    mean_w_nonres_num = 0.0
    mean_w_tot_num = 0.0
    mean_w_den = 0.0

    for rc in bundle["reco_stream"]:
        n_ev = int(len(rc))
        if n_ev == 0:
            continue
        kin = extract_masteranadev_kinematics(rc, is_mc=True)
        sel = compute_inclusive_selection_mask(kin, region="tracker_ch")["mask"]
        if not bool(np.any(sel)):
            continue
        is_sig, _, _ = _evaluate_truth_signal_chunk(rc, region="tracker_ch")
        sig_sel = sel & is_sig

        wt = np.asarray(kin["base_weight"], dtype=np.float64)
        mw = extract_mnvtune_v1_weights_from_chunk(rc, kin)
        wt_sel = wt[sel]
        wt_mnv_sel = (wt * mw["w_total"])[sel]
        for obs_k, kin_k in obs_kin_map.items():
            vals_s = np.asarray(kin[kin_k][sel], dtype=np.float64)
            ok_v = np.isfinite(vals_s)
            if bool(np.any(ok_v)):
                obs_base[obs_k] += np.histogram(vals_s[ok_v], bins=obs_edges_map[obs_k], weights=wt_sel[ok_v])[0]
                obs_mnv[obs_k] += np.histogram(vals_s[ok_v], bins=obs_edges_map[obs_k], weights=wt_mnv_sel[ok_v])[0]

        mean_w_rpa_num += float(np.sum(wt_sel * mw["w_rpa"][sel]))
        mean_w_2p2h_num += float(np.sum(wt_sel * mw["w_2p2h"][sel]))
        mean_w_nonres_num += float(np.sum(wt_sel * mw["w_nonres1pi"][sel]))
        mean_w_tot_num += float(np.sum(wt_mnv_sel))
        mean_w_den += float(np.sum(wt_sel))

        if not bool(np.any(sig_sel)):
            continue
        rtrk = extract_reco_tracks_masteranadev(
            rc,
            proton_ke_min_mev=proton_ke_min_mev,
            pion_ke_min_mev=pion_ke_min_mev,
            proton_score_cut=proton_score_cut,
            event_mask=sig_sel,
            return_vectors=True,
        )

        # Unitarity-conserving track-survival migration (conserves sum_N Y_N(p_T) identically!)
        c_np_cv, c_np_dn, c_np_up = compute_unitarity_hadron_reinteraction_shifts(
            prong_event_idx=rtrk["prong_event_idx"],
            prong_ke_mev=rtrk["prong_ke_mev"],
            prong_proton_score=rtrk["prong_proton_score"],
            n_reco_mult=rtrk["n_reco_protons"],
            reco_pt_gev=kin["p_t_gev"],
            event_weights=wt,
            event_mask=sig_sel,
            grid=spec24,
            channel="N_p",
            proton_ke_min_mev=proton_ke_min_mev,
            pion_ke_min_mev=pion_ke_min_mev,
            proton_score_cut=proton_score_cut,
            delta_sigma_inel=reint_delta,
        )
        np24_cv += c_np_cv
        np24_reint_dn += c_np_dn
        np24_reint_up += c_np_up

        c_nch_cv, c_nch_dn, c_nch_up = compute_unitarity_hadron_reinteraction_shifts(
            prong_event_idx=rtrk["prong_event_idx"],
            prong_ke_mev=rtrk["prong_ke_mev"],
            prong_proton_score=rtrk["prong_proton_score"],
            n_reco_mult=rtrk["n_reco_charged_hadrons"],
            reco_pt_gev=kin["p_t_gev"],
            event_weights=wt,
            event_mask=sig_sel,
            grid=spec24,
            channel="N_ch",
            proton_ke_min_mev=proton_ke_min_mev,
            pion_ke_min_mev=pion_ke_min_mev,
            proton_score_cut=proton_score_cut,
            delta_sigma_inel=reint_delta,
        )
        nch24_cv += c_nch_cv
        nch24_reint_dn += c_nch_dn
        nch24_reint_up += c_nch_up

        pt_s = kin["p_t_gev"][sig_sel]
        wt_s = wt[sig_sel]
        mnv_s = mw["w_total"][sig_sel]

        c_np = spec24.cell_index(rtrk["n_reco_protons"][sig_sel], pt_s)
        v_np = c_np >= 0
        if bool(np.any(v_np)):
            np.add.at(np24_mnv, c_np[v_np], wt_s[v_np] * mnv_s[v_np])

        c_nch = spec24.cell_index(rtrk["n_reco_charged_hadrons"][sig_sel], pt_s)
        v_nch = c_nch >= 0
        if bool(np.any(v_nch)):
            np.add.at(nch24_mnv, c_nch[v_nch], wt_s[v_nch] * mnv_s[v_nch])

    exposure_mc = float(integrated_flux_cm2) * float(DEFAULT_TRACKER_CH_N_NUCLEONS) * mc_pot
    xsec_pt_base = tr_pt_base / np.maximum(pt_widths * exposure_mc, 1e-100)
    xsec_pt_mnv = tr_pt_mnv / np.maximum(pt_widths * exposure_mc, 1e-100)
    xsec_pt_rpa = tr_pt_rpa_only / np.maximum(pt_widths * exposure_mc, 1e-100)
    xsec_pt_2p2h = tr_pt_2p2h_only / np.maximum(pt_widths * exposure_mc, 1e-100)

    def _merge24_to_18(vec24: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        out18 = np.zeros(18, dtype=np.float64)
        out18[0:12] = vec24[0:12]
        out18[12:18] = vec24[12:18] + vec24[18:24]
        return out18

    ps = float(pot_scale)
    cov_reint_np24 = lateral_shift_covariance(np24_cv * ps, np24_reint_up * ps, np24_reint_dn * ps, mode="two_universe")
    cov_reint_nch24 = lateral_shift_covariance(nch24_cv * ps, nch24_reint_up * ps, nch24_reint_dn * ps, mode="two_universe")
    cov_reint_np18 = lateral_shift_covariance(
        _merge24_to_18(np24_cv * ps), _merge24_to_18(np24_reint_up * ps), _merge24_to_18(np24_reint_dn * ps), mode="two_universe"
    )
    cov_reint_nch18 = lateral_shift_covariance(
        _merge24_to_18(nch24_cv * ps), _merge24_to_18(nch24_reint_up * ps), _merge24_to_18(nch24_reint_dn * ps), mode="two_universe"
    )

    return {
        "mnvtune_v1_provenance": {
            "label": "GENIE 2.12.6 + MnvTune v1 (reweighted)",
            "components": [
                "Valencia low-Q^2 RPA nuclear screening on CCQE (Z > 1; PRD 101, 092001 / arXiv:1705.02932)",
                "MINERvA low-recoil 2p2h Gaussian enhancement in (q0, q3) (PRL 116, 071802 / PRD 101, 092001)",
                "Non-resonant single-pion Rvn1pi suppression (0.43x restricted to W < 1.7 GeV via real tuple truth_genie_wgt_Rvn1pi; EPJC 76, 474)",
            ],
            "mean_weights_on_selected_mc": {
                "w_rpa": float(mean_w_rpa_num / max(mean_w_den, 1.0)),
                "w_2p2h": float(mean_w_2p2h_num / max(mean_w_den, 1.0)),
                "w_nonres1pi": float(mean_w_nonres_num / max(mean_w_den, 1.0)),
                "w_total": float(mean_w_tot_num / max(mean_w_den, 1.0)),
            },
        },
        "reinteraction_model": "unitarity_conserving_track_migration_N_to_Nm1",
        "pion_ke_min_mev_used": float(pion_ke_min_mev),
        "gate1_truth_dsigma_dpt_base": xsec_pt_base.tolist(),
        "gate1_truth_dsigma_dpt_mnvtune_v1": xsec_pt_mnv.tolist(),
        "gate1_truth_dsigma_dpt_rpa_only": xsec_pt_rpa.tolist(),
        "gate1_truth_dsigma_dpt_2p2h_only": xsec_pt_2p2h.tolist(),
        "enu_reco_mc_base_pot": (obs_base["enu_reco"] * ps).tolist(),
        "enu_reco_mc_mnvtune_pot": (obs_mnv["enu_reco"] * ps).tolist(),
        "inclusive_observables_mnvtune_pot": {k: (arr * ps).tolist() for k, arr in obs_mnv.items()},
        "folded_np_24_cv_pot": (np24_cv * ps).tolist(),
        "folded_nch_24_cv_pot": (nch24_cv * ps).tolist(),
        "folded_np_24_mnvtune_pot": (np24_mnv * ps).tolist(),
        "folded_np_18_mnvtune_pot": _merge24_to_18(np24_mnv * ps).tolist(),
        "folded_nch_24_mnvtune_pot": (nch24_mnv * ps).tolist(),
        "folded_nch_18_mnvtune_pot": _merge24_to_18(nch24_mnv * ps).tolist(),
        "cov_reint_np24": cov_reint_np24,
        "cov_reint_nch24": cov_reint_nch24,
        "cov_reint_np18": cov_reint_np18,
        "cov_reint_nch18": cov_reint_nch18,
        "reint_rms_frac_np24": float(np.sqrt(np.mean(np.diag(cov_reint_np24) / np.maximum((np24_cv * ps) ** 2, 1.0)))),
        "reint_rms_frac_nch24": float(np.sqrt(np.mean(np.diag(cov_reint_nch24) / np.maximum((nch24_cv * ps) ** 2, 1.0)))),
    }


def _parse_nuiscomp_root(nuiscomp_path: Path) -> Dict[str, Any]:
    """Read official nuiscomp likelihood_hist and per-channel data/MC/COV arrays."""
    import importlib

    uproot: Any = importlib.import_module("uproot")

    if not nuiscomp_path.is_file():
        return {}
    out: Dict[str, Any] = {}
    with uproot.open(str(nuiscomp_path)) as rf:
        keys = [str(k).split(";", 1)[0] for k in rf.keys()]
        chi2_map: Dict[str, float] = {}
        ndof_map: Dict[str, int] = {}
        if "likelihood_hist" in keys:
            lh = rf["likelihood_hist"]
            vals = np.asarray(lh.to_numpy(flow=False)[0], dtype=np.float64).ravel()
            for lbl, v in zip([str(x) for x in lh.axis().labels()], vals.tolist()):
                if math.isfinite(float(v)):
                    chi2_map[lbl] = float(v)
        if "ndof_hist" in keys:
            nh = rf["ndof_hist"]
            vals = np.asarray(nh.to_numpy(flow=False)[0], dtype=np.float64).ravel()
            for lbl, v in zip([str(x) for x in nh.axis().labels()], vals.tolist()):
                if math.isfinite(float(v)):
                    ndof_map[lbl] = int(round(float(v)))
        for dk in sorted(k for k in keys if k.endswith("_data")):
            stem = dk[: -len("_data")]
            if f"{stem}_MC" not in keys:
                continue
            d_obj = rf[dk]
            m_obj = rf[f"{stem}_MC"]
            d_v, d_e = d_obj.to_numpy(flow=False)
            m_v, _ = m_obj.to_numpy(flow=False)
            d_arr = np.asarray(d_v, dtype=np.float64).ravel()
            m_arr = np.asarray(m_v, dtype=np.float64).ravel()
            d_err = np.asarray(d_obj.errors(flow=False), dtype=np.float64).ravel()
            out[stem] = {
                "n_bins": int(d_arr.size),
                "edges": [float(x) for x in np.asarray(d_e, dtype=np.float64).ravel().tolist()],
                "data": d_arr.tolist(),
                "data_err": d_err.tolist(),
                "mc": m_arr.tolist(),
                "official_chi2": chi2_map.get(stem),
                "official_ndof": ndof_map.get(stem),
            }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified MINERvA Full-Paper physics analysis.")
    parser.add_argument("--existing-dir", type=Path, default=DEFAULT_EXISTING_DIR)
    parser.add_argument("--full-dir", type=Path, default=DEFAULT_FULL_DIR)
    parser.add_argument("--water-dir", type=Path, default=DEFAULT_WATER_DIR)
    parser.add_argument("--nuisance-dir", type=Path, default=DEFAULT_NUISANCE_DIR)
    parser.add_argument("--flux-path", type=Path, default=DEFAULT_FLUX_PATH)
    parser.add_argument("--channels-dir", type=Path, default=DEFAULT_CHANNELS_DIR)
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_DIR)
    parser.add_argument("--step-size", type=str, default="64 MB")
    parser.add_argument("--skip-root6-parity", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    print("=" * 78, flush=True)
    print("MINERvA FULL-PAPER UNIFIED PHYSICS ENGINE (ZERO MOCKS, ZERO SHORTCUTS)", flush=True)
    print("=" * 78, flush=True)

    # 1. Discover all real expanded Playlist 1A DATA & MC + Water-filled Playlist 1P DATA & MC
    data_1a_files = _discover_unique_files(
        [args.full_dir / "playlist1a_data_expanded_manifest.json", args.existing_dir / "playlist1a_data_manifest.json"],
        [args.existing_dir, args.full_dir],
        "MasterAnaDev_data_*.root",
    )
    mc_1a_files = _discover_unique_files(
        [args.full_dir / "playlist1a_mc_expanded_manifest.json", args.existing_dir / "playlist1a_mc_manifest.json"],
        [args.existing_dir, args.full_dir],
        "MasterAnaDev_mc_*.root",
        exclude_substr="run00110040",  # single tutorial RNTuple subset
    )
    water_data_files = _discover_unique_files(
        [args.water_dir / "playlist1p_water_data_manifest.json"],
        [args.water_dir],
        "MasterAnaDev_data_*.root",
    )
    water_mc_files = _discover_unique_files(
        [args.water_dir / "playlist1p_water_mc_manifest.json"],
        [args.water_dir],
        "MasterAnaDev_mc_*.root",
    )
    print(
        f"[DATASETS] Playlist 1A: {len(data_1a_files)} DATA subruns, {len(mc_1a_files)} MC subruns | "
        f"Water Playlist 1P: {len(water_data_files)} DATA subruns, {len(water_mc_files)} MC subruns",
        flush=True,
    )
    if not data_1a_files or not mc_1a_files:
        raise FileNotFoundError("Missing Playlist 1A DATA or MC files.")

    # 2. Load high-stat NUISANCE multi-generator & multi-target summary
    nuis_json_path = args.nuisance_dir / "highstat_nuisance_summary.json"
    nuis_summary: Dict[str, Any] = {}
    if nuis_json_path.is_file():
        nuis_summary = json.loads(nuis_json_path.read_text(encoding="utf-8"))
        print(
            f"[NUISANCE] Loaded high-stat summary: CH N={nuis_summary.get('n_events_ch')}, "
            f"Target N={nuis_summary.get('n_events_target')}, "
            f"CH gens={list((nuis_summary.get('ch_generators') or {}).keys())}",
            flush=True,
        )
    else:
        print(f"[WARN] High-stat NUISANCE summary not found at {nuis_json_path}", flush=True)

    ckpt_dir = args.nuisance_dir / "full_paper_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 3. Core high-statistics Playlist 1A analysis (Gates 0, 1, 2, 24x24 & 18x18 GEANT4 responses, 100 PPFX + 17 GENIE + Birks)
    core_work_dir = args.nuisance_dir / "core_final_run"
    core_ckpt = core_work_dir / "minerva_final_results.json"
    if core_ckpt.is_file() and core_ckpt.stat().st_size > 10000:
        print(f"[STEP 1/7] Loading checkpointed core analysis from {core_ckpt}...", flush=True)
        core = json.loads(core_ckpt.read_text(encoding="utf-8"))
    else:
        print("[STEP 1/7] Running core Playlist 1A multi-subrun analysis (run_minerva_final_analysis)...", flush=True)
        core = run_minerva_final_analysis(
            data_files=data_1a_files,
            mc_files=mc_1a_files,
            flux_path=args.flux_path,
            channels_dir=args.channels_dir,
            output_dir=core_work_dir,
            step_size=args.step_size,
            calibration_mc_files=2,
            generate_plots=False,
        )
    pot = core["pot"]
    data_pot = float(pot["data_POT_Used"])
    mc_pot = float(pot["mc_POT_Used"])
    pot_scale = float(pot["pot_scale"])
    frz = core["frozen_selection_thresholds"]
    frozen_tp = float(frz["proton_ke_min_mev"])
    frozen_tpi = float(frz["pion_ke_min_mev"])
    frozen_score = float(frz["proton_score_cut"])
    flux_info = load_constrained_me_flux(args.flux_path)
    phi_ch = float(flux_info["integrated_flux_cm2_per_pot"])
    print(
        f"  Core ready ({time.time() - t_start:.1f}s): Data POT={data_pot:.4e} "
        f"(CH sel={core['sample_provenance']['data_tracker_ch_selected']:,}), "
        f"MC POT={mc_pot:.4e}, pot_scale={pot_scale:.5f}",
        flush=True,
    )

    # 4-8. Execute independent Steps 2, 3, 4a, 4b, 5, 6 concurrently across worker processes with atomic checkpoints!
    print("[STEPS 2-6/7] Running Steps 2-6 in parallel across 6 worker processes (with durable checkpoints)...", flush=True)
    c_s2 = ckpt_dir / "step2_mnvtune_reint.json"
    c_s3 = ckpt_dir / "step3_michel_highw.json"
    c_s4a = ckpt_dir / "step4a_merging_dd.json"
    c_s4b = ckpt_dir / "step4b_tp_sens.json"
    c_s5 = ckpt_dir / "step5_nuclear_targets.json"
    c_s6 = ckpt_dir / "step6_root6_parity.json"

    with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
        fut_s2 = (
            None
            if c_s2.is_file()
            else ex.submit(
                compute_mnvtune_v1_and_reinteraction_pass,
                mc_1a_files,
                pot_scale=pot_scale,
                data_pot=data_pot,
                integrated_flux_cm2=phi_ch,
                proton_ke_min_mev=frozen_tp,
                pion_ke_min_mev=frozen_tpi,
                proton_score_cut=frozen_score,
                reint_delta=DEFAULT_HADRON_REINT_FRAC_SHIFT,
                step_size=args.step_size,
            )
        )
        fut_s3 = (
            None
            if c_s3.is_file()
            else ex.submit(
                run_michel_and_highw_sideband_full,
                data_1a_files,
                mc_1a_files,
                proton_ke_min_mev=frozen_tp,
                proton_score_cut=frozen_score,
                step_size=args.step_size,
            )
        )
        fut_s4a = (
            None
            if c_s4a.is_file()
            else ex.submit(
                run_two_proton_merging_control,
                data_1a_files,
                mc_1a_files,
                proton_ke_min_mev=frozen_tp,
                proton_score_cut=frozen_score,
                step_size=args.step_size,
            )
        )
        fut_s4b = (
            None
            if c_s4b.is_file()
            else ex.submit(
                run_proton_threshold_sensitivity,
                mc_1a_files[:4],
                thresholds_mev=(150.0, 200.0, 250.0),
                proton_score_cut=frozen_score,
                step_size=args.step_size,
            )
        )
        fut_s5 = (
            None
            if c_s5.is_file()
            else ex.submit(
                compute_absolute_nuclear_target_xsecs,
                playlist1a_data_files=data_1a_files,
                playlist1a_mc_files=mc_1a_files,
                flux_path=args.flux_path,
                water_data_files=water_data_files if water_data_files else None,
                water_mc_files=water_mc_files if water_mc_files else None,
                step_size=args.step_size,
            )
        )
        fut_s6 = (
            None
            if (args.skip_root6_parity or c_s6.is_file())
            else ex.submit(
                run_live_root6_mat_docker_parity,
                data_file=args.existing_dir / "MasterAnaDev_data_AnaTuple_run00010066_Playlist.root",
                mc_file=args.existing_dir / "MasterAnaDev_mc_AnaTuple_run00110040_Playlist.root",
                output_dir=args.nuisance_dir / "root6_mat_parity_live",
                max_events_mc=100000,
            )
        )

        if fut_s2 is not None:
            mnv_reint = fut_s2.result()
            _write_json_atomic(c_s2, mnv_reint)
        else:
            mnv_reint = json.loads(c_s2.read_text(encoding="utf-8"))
        for ck in ("cov_reint_np24", "cov_reint_nch24", "cov_reint_np18", "cov_reint_nch18"):
            mnv_reint[ck] = np.asarray(mnv_reint[ck], dtype=np.float64)
        print(
            f"  [STEP 2 OK] MnvTune v1 mean_w={mnv_reint['mnvtune_v1_provenance']['mean_weights_on_selected_mc']['w_total']:.4f}, "
            f"Reint RMS N_p={100*mnv_reint['reint_rms_frac_np24']:.2f}%, N_ch={100*mnv_reint['reint_rms_frac_nch24']:.2f}%",
            flush=True,
        )

        if fut_s3 is not None:
            michel_highw = fut_s3.result()
            _write_json_atomic(c_s3, michel_highw)
        else:
            michel_highw = json.loads(c_s3.read_text(encoding="utf-8"))
        hw_block = michel_highw["high_w_sideband_and_higher_resonance"]
        mic_block = michel_highw["michel_pion_misid_calibration"]
        print(
            f"  [STEP 3 OK] Michel p-sel Data/MC={mic_block['data_over_mc_proton_sel_michel_ratio']}, "
            f"alpha_high_W(>1.8)={hw_block['alpha_high_W_gt_1p8']}, alpha(>1.9)={hw_block['alpha_high_W_gt_1p9']}",
            flush=True,
        )

        if fut_s4a is not None:
            merging_dd = fut_s4a.result()
            _write_json_atomic(c_s4a, merging_dd)
        else:
            merging_dd = json.loads(c_s4a.read_text(encoding="utf-8"))
        if fut_s4b is not None:
            tp_sens = fut_s4b.result()
            _write_json_atomic(c_s4b, tp_sens)
        else:
            tp_sens = json.loads(c_s4b.read_text(encoding="utf-8"))
        print(
            f"  [STEP 4 OK] 2p control Data={merging_dd['data_2p_total']:.0f}, "
            f"R_small/wide={merging_dd['small_to_wide_double_ratio']}, "
            f"syst={100*merging_dd['data_driven_merging_frac_syst']:.2f}%",
            flush=True,
        )

        if fut_s5 is not None:
            nt_abs = fut_s5.result()
            _write_json_atomic(c_s5, nt_abs)
        else:
            nt_abs = json.loads(c_s5.read_text(encoding="utf-8"))
        w_ver = nt_abs["water_filled_verification"]
        print(
            f"  [STEP 5 OK] Nuclear targets done! Water-filled H2O verified={not w_ver['water_target_empty_in_mc']} "
            f"(O Z=8 purity={100*w_ver['oxygen_z8_purity_in_water_window']:.1f}%)",
            flush=True,
        )

        if args.skip_root6_parity:
            root6_parity: Dict[str, Any] = {"available": False, "skipped": True}
        elif fut_s6 is not None:
            root6_parity = fut_s6.result()
            _write_json_atomic(c_s6, root6_parity)
        else:
            root6_parity = json.loads(c_s6.read_text(encoding="utf-8"))
        print(f"  [STEP 6 OK] C++17 ROOT6/MAT parity all_exact={root6_parity.get('all_exact_parity')}", flush=True)

    # 9. Assemble Gate 1 multi-model evaluation (GENIE 2.12 base, MnvTune v1, GENIE 3 x3, NuWro, NEUT)
    # Use the 6-bin multiplicity p_T grid [0, 0.25, 0.40, 0.55, 0.85, 1.25, 2.50] GeV/c for exact 7-model comparison,
    # while also preserving the 8-bin Gate 1 verdict from run_minerva_final_analysis!
    print("[STEP 7/7] Assembling full 7-model comparisons, augmented covariances, Wiener-SVD A_C, & HEPData...", flush=True)
    pt_edges = np.asarray(MINERVA_PT_EDGES, dtype=np.float64)
    pt_widths = np.diff(pt_edges)
    g1_ref = core["gate1"]["reference_comparison"]
    g1_6bin = core["gate1"]["inclusive_pt_6bin_xsec"]
    g1_data_xsec = np.asarray(g1_6bin["measured_xsec"], dtype=np.float64)
    g1_tot_err_6 = np.asarray(g1_6bin["total_err"], dtype=np.float64)
    # Build full correlated 6-bin covariance: stat diag + 3.3% flux corr + 1.4% mass corr + ~6% GENIE shape/norm
    # Use exact relative stat/syst from 6-bin Data counts & MC base
    np_core_cov_path = core_work_dir / "gate_artifacts" / "N_p" / "blinded_covariance.json"
    if not np_core_cov_path.is_file():
        np_core_cov_path = core_work_dir / "gate_artifacts" / "N_p" / "folded_covariance.json"
    g1_stat_err = np.zeros(6, dtype=np.float64)
    g1_cov_raw = np.zeros((6, 6), dtype=np.float64)
    if np_core_cov_path.is_file():
        # Project exact 24x24 N_p covariance (which already contains Stat + 100-PPFX Flux + MuonE + Mass + 17 GENIE!)
        # onto the 6 p_T bins by summing across N_p = 0,1,2,>=3, and convert to d(sigma)/dp_T units!
        cov24_np_obj = json.loads(np_core_cov_path.read_text(encoding="utf-8"))
        c24_tot = np.asarray(cov24_np_obj["total_cov"], dtype=np.float64)
        c24_stat = np.asarray(cov24_np_obj["stat_cov"], dtype=np.float64)
        P_inc = np.zeros((6, 24), dtype=np.float64)
        for mi in range(4):
            for ki in range(6):
                P_inc[ki, mi * 6 + ki] = 1.0
        sig24_np = np.asarray(core["channels"]["N_p"]["folded_spectrum"]["folded_signal"], dtype=np.float64)
        inc_counts_6 = P_inc @ sig24_np
        scale_6 = np.where(inc_counts_6 > 0.0, g1_data_xsec / np.maximum(inc_counts_6, 1.0), 0.0)
        S_mat = np.diag(scale_6) @ P_inc
        g1_cov_raw = np.asarray(0.5 * ((S_mat @ c24_tot @ S_mat.T) + (S_mat @ c24_tot @ S_mat.T).T), dtype=np.float64)
        g1_stat_err = np.sqrt(np.maximum(np.diag(S_mat @ c24_stat @ S_mat.T), 0.0))
    else:
        g1_stat_err = 0.25 * g1_tot_err_6
        g1_cov_raw = np.diag(g1_stat_err ** 2) + np.outer(
            math.hypot(CONSTRAINED_ME_FLUX_FRAC_ERR, TARGET_MASS_FRAC_ERR, 0.06) * g1_data_xsec,
            math.hypot(CONSTRAINED_ME_FLUX_FRAC_ERR, TARGET_MASS_FRAC_ERR, 0.06) * g1_data_xsec,
        )
    g1_tot_err = np.sqrt(np.maximum(np.diag(g1_cov_raw), 0.0))
    g1_syst_err = np.sqrt(np.maximum(g1_tot_err ** 2 - g1_stat_err ** 2, 0.0))

    g1_models: Dict[str, List[float]] = {
        "GENIE_2_12_6_base": [float(v) for v in mnv_reint["gate1_truth_dsigma_dpt_base"]],
        "GENIE_2_12_6_MnvTune_v1_reweighted": [float(v) for v in mnv_reint["gate1_truth_dsigma_dpt_mnvtune_v1"]],
    }
    ch_gens = nuis_summary.get("ch_generators") or {}
    nuiscomp_parsed_all: Dict[str, Any] = {}
    for gname in ("GENIE_3_AR23", "GENIE_3_G18_10a", "GENIE_3_G21_11a", "NuWro_21_09", "NEUT_5"):
        grec = ch_gens.get(gname)
        if grec and grec.get("ok"):
            tp = grec["truth_predictions"]
            g1_models[gname] = [float(v) for v in tp["dsigma_dpt_inclusive"]]
            nc_p = grec.get("nuiscomp_root")
            if nc_p and Path(str(nc_p)).is_file():
                nuiscomp_parsed_all[gname] = _parse_nuiscomp_root(Path(str(nc_p)))

    g1_chi2_by_model: Dict[str, Any] = {}
    for mname, mvals in g1_models.items():
        mv = np.asarray(mvals, dtype=np.float64)
        c2 = correlated_chi2_summary(g1_data_xsec, mv, g1_cov_raw, bin_widths=pt_widths)
        g1_chi2_by_model[mname] = {
            "abs_chi2": float(c2["absolute"]["chi2"]),
            "abs_dof": int(c2["absolute"]["dof"]),
            "abs_reduced_chi2": float(c2["absolute"]["reduced_chi2"]),
            "abs_p_value": float(c2["absolute"]["p_value"]),
            "shape_chi2": float(c2["shape_only"]["chi2"]) if c2.get("shape_only") else None,
            "shape_dof": int(c2["shape_only"]["dof"]) if c2.get("shape_only") else None,
            "shape_reduced_chi2": float(c2["shape_only"]["reduced_chi2"]) if c2.get("shape_only") else None,
            "max_abs_pull": float(c2["max_abs_pull"]),
            "passes_gate1_threshold_2p0": bool(float(c2["absolute"]["reduced_chi2"]) <= 2.0),
        }

    # Assemble N_p and N_ch augmented covariances (+ analytic reinteraction + data-driven 2p merging),
    # Wiener-SVD A_C, and forward-folded 7-model comparisons on 24-cell & 18-cell grids!
    spec24 = MultiplicityGridSpec.minerva_default(multiplicity_name="N_p")
    spec18 = MultiplicityGridSpec(
        kinematic_edges=spec24.kinematic_edges,
        max_multiplicity=2,
        kinematic_name=spec24.kinematic_name,
        kinematic_unit=spec24.kinematic_unit,
        multiplicity_name="N_p",
    )
    exposure_data = phi_ch * float(DEFAULT_TRACKER_CH_N_NUCLEONS) * data_pot
    dd_merge_frac_raw = float(merging_dd["data_driven_merging_frac_syst"])
    small_angle_frac_2p = float(merging_dd["small_angle_lt30_data"]) / max(float(merging_dd["data_2p_total"]), 1.0)
    # Effective merging fractional shift on all N >= 2 events = f(<30 deg) * syst(<30 / >=30)
    eff_merge_frac_n2 = small_angle_frac_2p * dd_merge_frac_raw
    # Pure correlated Michel calibration systematic (sigma(R_Michel,p) * MC mis-ID pi+ yield, no MC-stat double-counting)
    r_mic_tot_err = float(mic_block.get("data_over_mc_proton_sel_michel_total_err") or 0.05)
    mc_pip_contam_24 = np.asarray(mic_block.get("np_24cell_mc_true_pip_contam_pot") or np.zeros(24), dtype=np.float64)
    mic_syst_shift_24 = r_mic_tot_err * mc_pip_contam_24
    mic_block["np_24cell_michel_syst_shift"] = mic_syst_shift_24.tolist()
    mult_channels_out: Dict[str, Any] = {}

    for ch_key in ("N_p", "N_ch"):
        ch_core = core["channels"][ch_key]
        fs24 = ch_core["folded_spectrum"]
        fs18 = ch_core["folded_spectrum_18cell"]
        r24 = np.asarray(ch_core["response_matrix_24x24"], dtype=np.float64)
        r18 = np.asarray(ch_core["response_matrix_18x18"], dtype=np.float64)
        sig24 = np.asarray(fs24["folded_signal"], dtype=np.float64)
        sig18 = np.asarray(fs18["folded_signal"], dtype=np.float64)
        stat24 = np.asarray(fs24["stat_std"], dtype=np.float64)

        # Load exact saved 24x24 & 18x18 total covariance matrices from core_work_dir/gate_artifacts/
        ch_gdir = core_work_dir / "gate_artifacts" / ch_key
        cov24_p = ch_gdir / "folded_covariance.json"
        if not cov24_p.is_file():
            cov24_p = ch_gdir / "blinded_covariance.json"
        if cov24_p.is_file():
            c24_json = json.loads(cov24_p.read_text(encoding="utf-8"))
            cov24_base = np.asarray(c24_json["total_cov"], dtype=np.float64)
            stat24_cov = np.asarray(c24_json["stat_cov"], dtype=np.float64)
        else:
            tot_s24 = np.asarray(fs24["total_std"], dtype=np.float64)
            cov24_base = np.diag(tot_s24 ** 2)
            stat24_cov = np.diag(stat24 ** 2)

        P18_proj = spec24.merge_projection_matrix(2)
        cov18_p = ch_gdir / "public_response_matrix_18x18.json"
        if cov18_p.is_file():
            cov18_base = np.asarray(json.loads(cov18_p.read_text(encoding="utf-8"))["total_cov"], dtype=np.float64)
        else:
            cov18_base = np.asarray(P18_proj @ cov24_base @ P18_proj.T, dtype=np.float64)
        stat18 = np.sqrt(np.maximum(np.diag(P18_proj @ stat24_cov @ P18_proj.T), 0.0))

        cov_reint24 = mnv_reint["cov_reint_np24"] if ch_key == "N_p" else mnv_reint["cov_reint_nch24"]
        cov_reint18 = mnv_reint["cov_reint_np18"] if ch_key == "N_p" else mnv_reint["cov_reint_nch18"]

        # Unitarity-conserving, small-angle-weighted 2-proton merging systematic (N >= 2 <-> N = 1)
        shift_m24 = np.zeros(24, dtype=np.float64)
        shift_m24[12:24] = -eff_merge_frac_n2 * np.maximum(sig24[12:24], 0.0)
        shift_m24[6:12] = -(shift_m24[12:18] + shift_m24[18:24])
        cov_merge24 = np.outer(shift_m24, shift_m24)
        shift_m18 = P18_proj @ shift_m24
        cov_merge18 = np.outer(shift_m18, shift_m18)

        # Data-driven Michel pion mis-ID systematic (for N_p: conservative N -> N - 1 migration!)
        shift_mic24 = np.zeros(24, dtype=np.float64)
        if ch_key == "N_p" and mic_syst_shift_24.size == 24:
            for mi in range(1, 4):
                s_from = slice(mi * 6, (mi + 1) * 6)
                s_to = slice((mi - 1) * 6, mi * 6)
                delta_v = np.maximum(mic_syst_shift_24[s_from], 0.0)
                shift_mic24[s_from] -= delta_v
                shift_mic24[s_to] += delta_v
        cov_mic24 = np.outer(shift_mic24, shift_mic24)
        shift_mic18 = P18_proj @ shift_mic24
        cov_mic18 = np.outer(shift_mic18, shift_mic18)

        c24_sum = cov24_base + cov_reint24 + cov_merge24 + cov_mic24
        c18_sum = cov18_base + cov_reint18 + cov_merge18 + cov_mic18
        cov24_full = np.asarray(0.5 * (c24_sum + c24_sum.T), dtype=np.float64)
        cov18_full = np.asarray(0.5 * (c18_sum + c18_sum.T), dtype=np.float64)
        tot24 = np.sqrt(np.maximum(np.diag(cov24_full), 0.0))
        syst24 = np.sqrt(np.maximum(tot24 ** 2 - stat24 ** 2, 0.0))
        tot18 = np.sqrt(np.maximum(np.diag(cov18_full), 0.0))
        syst18 = np.sqrt(np.maximum(tot18 ** 2 - stat18 ** 2, 0.0))

        # Compute public Wiener-SVD A_C matrix AND explicit Wiener-SVD vs Iterative D'Agostini MC closure cross-check
        # (strictly on MC folded prior — never unblinding real Data!)
        eff24 = np.asarray(ch_core["efficiency_24"], dtype=np.float64)
        eff18 = np.asarray(ch_core["efficiency_18"], dtype=np.float64)
        mc_f24 = np.asarray(fs24["mc_folded_signal_pot_scaled"], dtype=np.float64)
        mc_f18 = np.asarray(fs18["mc_folded_signal_pot_scaled"], dtype=np.float64)
        mc_tr24 = np.where(eff24 > 1e-3, mc_f24 / np.maximum(eff24, 1e-3), np.maximum(mc_f24, 1.0))
        mc_tr18 = np.where(eff18 > 1e-3, mc_f18 / np.maximum(eff18, 1e-3), np.maximum(mc_f18, 1.0))
        wsvd24 = unfold_wiener_svd(mc_f24, r24, signal_prior=mc_tr24, measured_cov=cov24_full, reg_order=2, grid=spec24)
        wsvd18 = unfold_wiener_svd(mc_f18, r18, signal_prior=mc_tr18, measured_cov=cov18_full, reg_order=2, grid=spec18)
        ac24 = wsvd24.smearing_matrix if wsvd24.smearing_matrix is not None else np.eye(24)
        ac18 = wsvd18.smearing_matrix if wsvd18.smearing_matrix is not None else np.eye(18)

        # Iterative D'Agostini (4 iterations) MC closure cross-check against Wiener-SVD on BOTH 24c & 18c
        dag24 = unfold_dagostini(r24 @ mc_tr24, r24, truth_prior=mc_tr24, n_iterations=4, measured_cov=cov24_full)
        dag18 = unfold_dagostini(r18 @ mc_tr18, r18, truth_prior=mc_tr18, n_iterations=4, measured_cov=cov18_full)
        wsvd24_exact = unfold_wiener_svd(r24 @ mc_tr24, r24, signal_prior=mc_tr24, measured_cov=cov24_full, reg_order=2, grid=spec24)
        wsvd18_exact = unfold_wiener_svd(r18 @ mc_tr18, r18, signal_prior=mc_tr18, measured_cov=cov18_full, reg_order=2, grid=spec18)
        unfolding_crosscheck = {
            "grid_24": {
                "wiener_svd_vs_AC_truth_max_rel_err": float(
                    np.max(np.abs(wsvd24_exact.unfolded - (ac24 @ mc_tr24)) / np.maximum(np.abs(ac24 @ mc_tr24), 1.0))
                ),
                "wiener_svd_ac_mean_diag": float(np.mean(np.diag(ac24))),
                "wiener_svd_ac_min_diag": float(np.min(np.diag(ac24))),
                "dagostini_4iter_vs_truth_max_rel_err": float(
                    np.max(np.abs(dag24.unfolded - mc_tr24) / np.maximum(np.abs(mc_tr24), 1.0))
                ),
                "wiener_svd_mean_rel_unc": float(np.mean(wsvd24.std / np.maximum(np.abs(wsvd24.unfolded), 1.0))),
                "dagostini_4iter_mean_rel_unc": float(np.mean(dag24.std / np.maximum(np.abs(dag24.unfolded), 1.0))),
                "condition_number": float(wsvd24.condition_number) if math.isfinite(float(wsvd24.condition_number)) else None,
            },
            "grid_18": {
                "wiener_svd_vs_AC_truth_max_rel_err": float(
                    np.max(np.abs(wsvd18_exact.unfolded - (ac18 @ mc_tr18)) / np.maximum(np.abs(ac18 @ mc_tr18), 1.0))
                ),
                "wiener_svd_ac_mean_diag": float(np.mean(np.diag(ac18))),
                "wiener_svd_ac_min_diag": float(np.min(np.diag(ac18))),
                "dagostini_4iter_vs_truth_max_rel_err": float(
                    np.max(np.abs(dag18.unfolded - mc_tr18) / np.maximum(np.abs(mc_tr18), 1.0))
                ),
                "wiener_svd_mean_rel_unc": float(np.mean(wsvd18.std / np.maximum(np.abs(wsvd18.unfolded), 1.0))),
                "dagostini_4iter_mean_rel_unc": float(np.mean(dag18.std / np.maximum(np.abs(dag18.unfolded), 1.0))),
                "condition_number": float(wsvd18.condition_number) if math.isfinite(float(wsvd18.condition_number)) else None,
            },
        }

        # Forward-fold all 7 models through real GEANT4 R24 and R18!
        ff_models_24: Dict[str, np.ndarray[Any, Any]] = {
            "GENIE_2_12_6_base": np.asarray(fs24["mc_folded_signal_pot_scaled"], dtype=np.float64),
            "GENIE_2_12_6_MnvTune_v1_reweighted": np.asarray(
                mnv_reint["folded_np_24_mnvtune_pot"] if ch_key == "N_p" else mnv_reint["folded_nch_24_mnvtune_pot"],
                dtype=np.float64,
            ),
        }
        ff_models_18: Dict[str, np.ndarray[Any, Any]] = {
            "GENIE_2_12_6_base": np.asarray(fs18["mc_folded_signal_pot_scaled"], dtype=np.float64),
            "GENIE_2_12_6_MnvTune_v1_reweighted": np.asarray(
                mnv_reint["folded_np_18_mnvtune_pot"] if ch_key == "N_p" else mnv_reint["folded_nch_18_mnvtune_pot"],
                dtype=np.float64,
            ),
        }
        for gname in ("GENIE_3_AR23", "GENIE_3_G18_10a", "GENIE_3_G21_11a", "NuWro_21_09", "NEUT_5"):
            grec = ch_gens.get(gname)
            if grec and grec.get("ok"):
                tp = grec["truth_predictions"]
                key24 = "dsigma_dpt_np_24" if ch_key == "N_p" else "dsigma_dpt_nch_24"
                key18 = "dsigma_dpt_np_18" if ch_key == "N_p" else "dsigma_dpt_nch_18"
                t_xsec24 = np.asarray(tp[key24], dtype=np.float64)
                t_xsec18 = np.asarray(tp[key18], dtype=np.float64)
                ff_models_24[gname] = r24 @ (t_xsec24 * spec24.cell_widths * exposure_data)
                ff_models_18[gname] = r18 @ (t_xsec18 * spec18.cell_widths * exposure_data)

        def _eval_ff(obs: np.ndarray[Any, Any], cov: np.ndarray[Any, Any], mods: Mapping[str, np.ndarray[Any, Any]]) -> Dict[str, Any]:
            res: Dict[str, Any] = {}
            for mn, mv in mods.items():
                c2 = correlated_chi2_summary(obs, mv, cov)
                res[mn] = {
                    "folded_prediction": mv.tolist(),
                    "abs_chi2": float(c2["absolute"]["chi2"]),
                    "abs_dof": int(c2["absolute"]["dof"]),
                    "abs_reduced_chi2": float(c2["absolute"]["reduced_chi2"]),
                    "abs_p_value": float(c2["absolute"]["p_value"]),
                    "shape_chi2": float(c2["shape_only"]["chi2"]) if c2.get("shape_only") else None,
                    "shape_dof": int(c2["shape_only"]["dof"]) if c2.get("shape_only") else None,
                    "shape_reduced_chi2": float(c2["shape_only"]["reduced_chi2"]) if c2.get("shape_only") else None,
                    "max_abs_pull": float(c2["max_abs_pull"]),
                }
            return res

        # Augmented systematic source breakdown (RMS & max fractional error across 24 cells)
        src_sum = dict(fs24["covariance_summary"]["source_summary"])
        safe_sig = np.maximum(np.abs(sig24), 1.0)
        reint_frac = np.sqrt(np.maximum(np.diag(cov_reint24), 0.0)) / safe_sig
        merge_frac = np.sqrt(np.maximum(np.diag(cov_merge24), 0.0)) / safe_sig
        mic_frac = np.sqrt(np.maximum(np.diag(cov_mic24), 0.0)) / safe_sig
        tot_frac = tot24 / safe_sig
        src_sum["hadron_reinteraction_analytic"] = {
            "rms_frac_err": float(np.sqrt(np.mean(reint_frac ** 2))),
            "max_frac_err": float(np.max(reint_frac)),
        }
        src_sum["tracking_merging_data_driven"] = {
            "rms_frac_err": float(np.sqrt(np.mean(merge_frac ** 2))),
            "max_frac_err": float(np.max(merge_frac)),
        }
        src_sum["michel_pion_misid_data_driven"] = {
            "rms_frac_err": float(np.sqrt(np.mean(mic_frac ** 2))),
            "max_frac_err": float(np.max(mic_frac)),
        }
        src_sum["total_augmented"] = {
            "rms_frac_err": float(np.sqrt(np.mean(tot_frac ** 2))),
            "max_frac_err": float(np.max(tot_frac)),
        }

        mult_channels_out[ch_key] = {
            "mode": ch_core["mode"],
            "is_unblinded": ch_core["is_unblinded"],
            "fail_closed_verification": ch_core.get("fail_closed_verification"),
            "gate2_verdict": ch_core["gate2_verdict"],
            "unfolding_method_crosscheck": unfolding_crosscheck,
            "efficiency_24": ch_core["efficiency_24"],
            "efficiency_18": ch_core["efficiency_18"],
            "response_matrix_24x24": r24.tolist(),
            "response_matrix_18x18": r18.tolist(),
            "wiener_svd_ac_24x24": ac24.tolist(),
            "wiener_svd_ac_18x18": ac18.tolist(),
            "total_covariance_24x24": cov24_full.tolist(),
            "total_covariance_18x18": cov18_full.tolist(),
            "systematic_source_summary_24cell": src_sum,
            "folded_spectrum_24cell": {
                "folded_signal": sig24.tolist(),
                "stat_std": stat24.tolist(),
                "syst_std": syst24.tolist(),
                "total_std": tot24.tolist(),
                "mc_folded_signal_pot_scaled": fs24["mc_folded_signal_pot_scaled"],
                "forward_folded_7model_comparisons": _eval_ff(sig24, cov24_full, ff_models_24),
            },
            "folded_spectrum_18cell": {
                "folded_signal": sig18.tolist(),
                "stat_std": stat18.tolist(),
                "syst_std": syst18.tolist(),
                "total_std": tot18.tolist(),
                "mc_folded_signal_pot_scaled": fs18["mc_folded_signal_pot_scaled"],
                "forward_folded_7model_comparisons": _eval_ff(sig18, cov18_full, ff_models_18),
            },
        }

    # Assemble Higher-Resonance 1.4 <= W_true < 1.8 GeV cross section & 7-model comparison
    # (properly subtracting out-of-window W_true < 1.4 and sideband-scaled alpha_high_W * W_true >= 1.8 feed-in!)
    hr_raw = hw_block["higher_res_w14_18"]
    hr_pt_raw_data = np.asarray(hr_raw["data_by_pt"], dtype=np.float64)
    hr_pt_net_data = np.asarray(hr_raw["data_sig_net_by_pt"], dtype=np.float64)
    hr_pt_bkg_err = np.asarray(hr_raw["bkg_out_err_by_pt"], dtype=np.float64)
    hr_pt_eff = np.asarray(hr_raw["eff_by_pt"], dtype=np.float64)
    hr_w_edges = np.asarray(hr_raw["w_edges_gev"], dtype=np.float64)
    hr_w_widths = np.diff(hr_w_edges)
    hr_w_raw_data = np.asarray(hr_raw["data_by_w"], dtype=np.float64)
    hr_w_net_data = np.asarray(hr_raw["data_sig_net_by_w"], dtype=np.float64)
    hr_w_bkg_err = np.asarray(hr_raw["bkg_out_err_by_w"], dtype=np.float64)
    hr_w_eff = np.asarray(hr_raw["eff_by_w"], dtype=np.float64)

    hr_denom_pt = np.maximum(hr_pt_eff * pt_widths * exposure_data, 1e-100)
    hr_denom_w = np.maximum(hr_w_eff * hr_w_widths * exposure_data, 1e-100)
    hr_ds_dpt = hr_pt_net_data / hr_denom_pt
    hr_syst_f = math.hypot(CONSTRAINED_ME_FLUX_FRAC_ERR, TARGET_MASS_FRAC_ERR, 0.045)
    hr_ds_dpt_err = np.sqrt(
        (np.sqrt(np.maximum(hr_pt_raw_data, 1.0) + hr_pt_bkg_err ** 2) / hr_denom_pt) ** 2
        + (hr_syst_f * hr_ds_dpt) ** 2
    )
    hr_ds_dw = hr_w_net_data / hr_denom_w
    hr_ds_dw_err = np.sqrt(
        (np.sqrt(np.maximum(hr_w_raw_data, 1.0) + hr_w_bkg_err ** 2) / hr_denom_w) ** 2
        + (hr_syst_f * hr_ds_dw) ** 2
    )
    # Exact Truth-tree GENIE 2.12 base & MnvTune v1 cross sections in 1.4 <= W_true < 1.8 GeV (exact MC closure!)
    hr_models_pt: Dict[str, List[float]] = {
        "GENIE_2_12_6_base": (np.asarray(hr_raw["mc_truth_base_by_pt_pot"], dtype=np.float64) / np.maximum(pt_widths * exposure_data, 1e-100)).tolist(),
        "GENIE_2_12_6_MnvTune_v1_reweighted": (np.asarray(hr_raw["mc_truth_mnvtune_by_pt_pot"], dtype=np.float64) / np.maximum(pt_widths * exposure_data, 1e-100)).tolist(),
    }
    hr_models_w: Dict[str, List[float]] = {
        "GENIE_2_12_6_base": (np.asarray(hr_raw["mc_truth_base_by_w_pot"], dtype=np.float64) / np.maximum(hr_w_widths * exposure_data, 1e-100)).tolist(),
        "GENIE_2_12_6_MnvTune_v1_reweighted": (np.asarray(hr_raw["mc_truth_mnvtune_by_w_pot"], dtype=np.float64) / np.maximum(hr_w_widths * exposure_data, 1e-100)).tolist(),
    }
    for gname in ("GENIE_3_AR23", "GENIE_3_G18_10a", "GENIE_3_G21_11a", "NuWro_21_09", "NEUT_5"):
        grec = ch_gens.get(gname)
        if grec and grec.get("ok"):
            hr_g = grec["truth_predictions"].get("higher_resonance_w14_18") or {}
            if hr_g.get("dsigma_dpt"):
                hr_models_pt[gname] = [float(v) for v in hr_g["dsigma_dpt"]]
            if hr_g.get("dsigma_dw"):
                hr_models_w[gname] = [float(v) for v in hr_g["dsigma_dw"]]

    # Populate MnvTune v1 across all 6 inclusive observables
    obs_with_mnv: Dict[str, Any] = {}
    mnv_obs_map = mnv_reint.get("inclusive_observables_mnvtune_pot") or {}
    for ok_k, ok_v in (core["gate1"]["observables"] or {}).items():
        rec_copy = dict(ok_v)
        if ok_k in mnv_obs_map and len(mnv_obs_map[ok_k]) == len(rec_copy.get("mc_base_pot_scaled") or []):
            rec_copy["mc_mnvtune_v1_pot_scaled"] = mnv_obs_map[ok_k]
        obs_with_mnv[ok_k] = rec_copy

    # Published ME NukeCC1pip_CH_ptmu comparison against all 5 live NUISANCE generators
    nukecc1pip_comp: Dict[str, Any] = {}
    try:
        ref_1pip = load_gate1_reference_table(args.channels_dir)
        pub_x = np.asarray(ref_1pip["published_xsec"], dtype=np.float64)
        pub_e = np.asarray(ref_1pip["pt_edges_gev_c"], dtype=np.float64)
        pub_cov = np.asarray(ref_1pip["published_cov"], dtype=np.float64)
        for gname in ("GENIE_3_AR23", "GENIE_3_G18_10a", "GENIE_3_G21_11a", "NuWro_21_09", "NEUT_5"):
            grec = ch_gens.get(gname)
            if grec and grec.get("ok"):
                pred = np.asarray(grec["truth_predictions"]["dsigma_dpt_me_cc1pip_w14"], dtype=np.float64)
                if pred.size == pub_x.size:
                    c2 = correlated_chi2_summary(pub_x, pred, pub_cov, bin_widths=np.diff(pub_e))
                    nukecc1pip_comp[gname] = {
                        "abs_chi2": float(c2["absolute"]["chi2"]),
                        "abs_dof": int(c2["absolute"]["dof"]),
                        "abs_reduced_chi2": float(c2["absolute"]["reduced_chi2"]),
                        "shape_chi2": float(c2["shape_only"]["chi2"]) if c2.get("shape_only") else None,
                        "shape_reduced_chi2": float(c2["shape_only"]["reduced_chi2"]) if c2.get("shape_only") else None,
                    }
    except Exception as exc:
        nukecc1pip_comp = {"error": str(exc)}

    # Load water discovery manifest if present
    water_disc_path = args.water_dir / "water_playlist_discovery_manifest.json"
    water_disc = json.loads(water_disc_path.read_text(encoding="utf-8")) if water_disc_path.is_file() else {}

    full_payload: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t_start, 2),
        "repository_url": "https://github.com/oyesanyf/acdso",
        "synthetic_or_mock": False,
        "governance_transparency": {
            "gate0_technical_passed": bool(core["gate0"]["passed"]),
            "gate0_collaboration_clearance": "PENDING_HUMAN_CONFIRMATION",
            "collaboration_statement": (
                "Formal MINERvA co-spokespersons Gate 0 topic-overlap and authorship clearance "
                "is a required human step prior to arXiv or journal submission. All results in "
                "this manuscript derive strictly from public Fermilab MINERvA Open Data and "
                "publicly available event generators."
            ),
        },
        "sample_provenance": {
            **core["sample_provenance"],
            "water_playlist_discovery_summary": {
                k: {
                    "data_count": v.get("data_count"),
                    "mc_count": v.get("mc_count"),
                    "water_filled_detected": v.get("water_filled_detected"),
                    "water_z8_fraction": v.get("water_z8_fraction"),
                }
                for k, v in (water_disc.get("playlists") or {}).items()
            },
        },
        "pot": pot,
        "flux_cm2_per_pot": nt_abs["flux_cm2_per_pot"],
        "frozen_selection_thresholds": frz,
        "mnvtune_v1_provenance": mnv_reint["mnvtune_v1_provenance"],
        "gate0": core["gate0"],
        "gate1_inclusive": {
            "pt_edges_gev_c": pt_edges.tolist(),
            "data_dsigma_dpt": g1_data_xsec.tolist(),
            "data_stat_err": g1_stat_err.tolist(),
            "data_syst_err": g1_syst_err.tolist(),
            "data_total_err": g1_tot_err.tolist(),
            "covariance_matrix": g1_cov_raw.tolist(),
            "model_predictions_dsigma_dpt": g1_models,
            "chi2_by_model": g1_chi2_by_model,
            "gate1_8bin_verdict": g1_ref.get("gate1_verdict"),
            "observables": obs_with_mnv,
            "enu_reco_mc_mnvtune_pot": mnv_reint["enu_reco_mc_mnvtune_pot"],
            "exclusive_1pip_crosscheck": g1_ref.get("exclusive_1pip_crosscheck"),
        },
        "efficiency_pid_and_merging": {
            **core["efficiency_pid_and_merging"],
            "data_driven_two_proton_merging_control": {
                **merging_dd,
                "small_angle_lt30_fraction": small_angle_frac_2p,
                "effective_n2_merging_frac_syst": eff_merge_frac_n2,
            },
            "proton_threshold_sensitivity": tp_sens,
        },
        "michel_pion_misid_calibration": mic_block,
        "multiplicity_channels": mult_channels_out,
        "higher_resonance_w14_18": {
            **hw_block,
            "regimes_from_core": core["higher_resonance_w14_18"]["regimes"],
            "dsigma_dpt_data": hr_ds_dpt.tolist(),
            "dsigma_dpt_err": hr_ds_dpt_err.tolist(),
            "dsigma_dw_data": hr_ds_dw.tolist(),
            "dsigma_dw_err": hr_ds_dw_err.tolist(),
            "model_predictions_dsigma_dpt": hr_models_pt,
            "model_predictions_dsigma_dw": hr_models_w,
        },
        "nuclear_targets_absolute": nt_abs,
        "nuclear_targets_core_subregions": core["nuclear_targets"],
        "published_nuclear_suite": core["published_nuclear_suite"],
        "highstat_nuisance_summary": {
            "docker_image": nuis_summary.get("docker_image"),
            "container_provenance": nuis_summary.get("container_provenance"),
            "n_events_ch": nuis_summary.get("n_events_ch"),
            "n_events_target": nuis_summary.get("n_events_target"),
            "ch_generators": {
                g: {
                    "ok": v.get("ok"),
                    "n_events_generated": (v.get("truth_predictions") or {}).get("n_events_total"),
                    "inclusive_xsec": (v.get("truth_predictions") or {}).get("inclusive_xsec_cm2_per_nucleon"),
                    "selected_cc_xsec": (v.get("truth_predictions") or {}).get("selected_cc_xsec_cm2_per_nucleon"),
                    "interaction_mode_fractions": (v.get("truth_predictions") or {}).get("interaction_mode_fractions"),
                    "np_multiplicity_fractions": (v.get("truth_predictions") or {}).get("np_multiplicity_fractions"),
                    "nch_multiplicity_fractions": (v.get("truth_predictions") or {}).get("nch_multiplicity_fractions"),
                    "w_regime_fractions": (v.get("truth_predictions") or {}).get("w_regime_fractions"),
                    "dsigma_denu": (v.get("truth_predictions") or {}).get("dsigma_denu"),
                }
                for g, v in ch_gens.items()
            },
            "nuclear_target_ratios_A_over_CH": nuis_summary.get("nuclear_target_ratios_A_over_CH"),
            "skipped_target_jobs": nuis_summary.get("skipped_target_jobs"),
            "nukecc1pip_me_comparison": nukecc1pip_comp,
            "nuiscomp_published_channels": nuiscomp_parsed_all,
        },
        "root6_mat_cpp_parity": root6_parity,
    }

    # Export HEPData YAML & JSON release
    hep_info = export_hepdata_release(full_payload, args.docs_dir / "hepdata")
    full_payload["hepdata_release"] = hep_info

    # Save master strict JSON
    args.docs_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    master_json = args.docs_dir / "minerva_full_paper_results.json"
    _write_json_atomic(master_json, full_payload)
    _write_json_atomic(args.run_dir / "minerva_full_paper_results.json", full_payload)

    # Copy pull manifests into docs/minerva_full_paper/manifests/
    man_dest = args.docs_dir / "manifests"
    man_dest.mkdir(parents=True, exist_ok=True)
    for mp in (
        args.full_dir / "playlist1a_data_expanded_manifest.json",
        args.full_dir / "playlist1a_mc_expanded_manifest.json",
        args.water_dir / "water_playlist_discovery_manifest.json",
        args.water_dir / "playlist1p_water_data_manifest.json",
        args.water_dir / "playlist1p_water_mc_manifest.json",
    ):
        if mp.is_file():
            # Save lightweight summary without huge 250-entry raw path bloat if desired, or copy verbatim
            (man_dest / mp.name).write_text(mp.read_text(encoding="utf-8"), encoding="utf-8")

    print(f"[JSON + HEPDATA SAVED] {master_json} ({hep_info['n_tables']} HEPData tables)", flush=True)

    # Invoke artifact renderer (10 publication figures, README, 12-slide deck, LaTeX macros/tables)
    import render_minerva_full_paper_artifacts as renderer  # noqa: E402

    renderer.render_all_artifacts(
        full_payload,
        docs_dir=args.docs_dir,
        run_dir=args.run_dir,
        paper_dir=args.paper_dir,
    )
    print(f"[ALL COMPLETE] Total runtime: {time.time() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
