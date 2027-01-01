"""Standalone C++17 ROOT6 Docker Build & Python Numerical Parity Verifier.

Compiles ``cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp``
natively with C++17 (zero PyROOT) inside a stock Linux ``rootproject/root``
Docker container, executes the compiled binary against real MINERvA Playlist 1A
Data and MC ROOT files mounted read-only, runs the ACDSO Python reference
pipeline on the exact same files, and writes a strict-JSON parity report to
``reports/runs/cpp_root6_parity.json``.

Note on complementarity with sibling branch ``feat/root6-mat-nuisance-docker``:
This standalone verifier intentionally compiles under stock ``rootproject/root``
with ``HAVE_PLOTUTILS=0`` (``plotutils_mat_enabled=False``). The full
``-DHAVE_PLOTUTILS=1`` Fermilab MAT / MAT-MINERvA build and NUISANCE Docker
bridges live in ``docker/Dockerfile.minerva-mat``,
``src/acdso/physics/root6_bridge.py``, and ``src/acdso/physics/nuisance_bridge.py``
on that sibling branch.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from acdso._subprocess import no_window_creationflags, no_window_startupinfo  # noqa: E402
from acdso.physics.minerva_phase2 import (  # noqa: E402
    MAX_MUON_PZ_GEV,
    MAX_MUON_THETA_DEG,
    MIN_MUON_PZ_GEV,
    PHASE2_OBSERVABLE_BINS,
    compute_inclusive_selection_mask,
    extract_masteranadev_kinematics,
)
from acdso.physics.targets import (  # noqa: E402
    CANONICAL_DETECTOR_REGIONS,
    classify_detector_regions,
    regions_pass_mode,
)
from acdso.physics.unfolding import MINERVA_PT_EDGES  # noqa: E402

DEFAULT_DOCKER_IMAGE = "rootproject/root:6.32.04-ubuntu24.04"
DEFAULT_OPENDATA_DIR = Path(r"C:\dataset\minerva\opendata_root")
DEFAULT_DATA_FILE = DEFAULT_OPENDATA_DIR / "MasterAnaDev_data_AnaTuple_run00010066_Playlist.root"
DEFAULT_MC_FILE = DEFAULT_OPENDATA_DIR / "MasterAnaDev_mc_AnaTuple_run00110040_Playlist.root"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "reports" / "runs" / "cpp_root6_parity.json"

PARITY_SECTIONS: Tuple[str, ...] = (
    "cutflow",
    "inclusive_pt_counts",
    "enu_spectrum_gev",
    "detector_region_census",
    "w_exp_regions",
    "michel_diagnostics",
)

_HARVESTER_STAGING_RECO_BRANCHES: Tuple[str, ...] = (
    "eventID",
    "vtx",
    "isMinosMatchTrack",
    "MasterAnaDev_minos_trk_qp",
    "phys_n_dead_discr_pair_upstream_prim_track_proj",
    "MasterAnaDev_leptonE",
    "muon_theta",
    "muon_theta_allNodes",
    "MasterAnaDev_W",
    "W_exp",
    "recoilE_SplineCorrected",
    "MasterAnaDev_recoil_E",
    "MasterAnaDev_hadron_recoil_CCInc",
    "MasterAnaDev_hadron_recoil",
    "recoil_summed_energy",
    "qsquared_recoil",
    "MasterAnaDev_Q2_Inclusive",
    "MasterAnaDev_Q2",
    "MasterAnaDev_proton_score1",
    "MasterAnaDev_proton_T_fromdEdx",
    "MasterAnaDev_proton_theta_fromdEdx",
    "MasterAnaDev_proton_E_Birks_bias",
    "MasterAnaDev_proton_score1_Birks_bias",
    "MasterAnaDev_sec_protons_T_fromdEdx",
    "MasterAnaDev_sec_protons_theta_fromdEdx",
    "MasterAnaDev_sec_protons_proton_scores1",
    "MasterAnaDev_pion_score1",
    "improved_nmichel",
    "n_anchored_short_trk_prongs",
    "mc_incomingE",
    "mc_intType",
    "mc_targetZ",
    "mc_current",
    "mc_incoming",
    "mc_vtx",
    "mc_primFSLepton",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
)

_HARVESTER_STAGING_TRUTH_BRANCHES: Tuple[str, ...] = (
    "mc_vtx",
    "mc_current",
    "mc_incoming",
    "mc_primFSLepton",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
)


def sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy/Path types into strict JSON-serializable values (no NaN/Inf)."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        return fval if math.isfinite(fval) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return str(obj)


def assert_zero_pyroot_in_sources(repo_root: Path = REPO_ROOT) -> Dict[str, Any]:
    """Verify zero PyROOT usage in ``cpp/root6_minerva_harvester/`` and Python physics/verifier modules."""
    cpp_dir = repo_root / "cpp" / "root6_minerva_harvester"
    py_physics_dir = repo_root / "src" / "acdso" / "physics"
    verifier_path = repo_root / "scripts" / "verify_root6_harvester_docker.py"

    pyroot_cpp_tokens: List[str] = []
    forbidden_cpp_re = re.compile(r"\b(TPython|Py_Initialize|PyImport_ImportModule|libPyROOT|PyROOT)\b")
    for cpath in sorted(cpp_dir.glob("*")):
        if cpath.suffix.lower() not in (".cpp", ".cc", ".cxx", ".h", ".hpp", ".txt"):
            continue
        text = cpath.read_text(encoding="utf-8")
        for lineno, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if stripped.startswith("//") or stripped.startswith("#"):
                # Allow explanatory comment mentioning "zero PyROOT" or CMake comment
                if "zero pyroot" in stripped.lower() or "no pyroot" in stripped.lower():
                    continue
            if cpath.name == "CMakeLists.txt" and "no pyroot" in stripped.lower():
                continue
            m = forbidden_cpp_re.search(raw_line)
            if m:
                pyroot_cpp_tokens.append(f"{cpath.name}:{lineno}:{m.group(1)}")

    pyroot_py_imports: List[str] = []
    py_files = sorted(py_physics_dir.glob("*.py"))
    if verifier_path.is_file():
        py_files.append(verifier_path)
    for ppath in py_files:
        tree = ast.parse(ppath.read_text(encoding="utf-8"), filename=str(ppath))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ROOT" or alias.name.startswith("ROOT.") or "pyroot" in alias.name.lower():
                        pyroot_py_imports.append(f"{ppath.name}:{node.lineno}:import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "ROOT" or mod.startswith("ROOT.") or "pyroot" in mod.lower():
                    pyroot_py_imports.append(f"{ppath.name}:{node.lineno}:from {mod}")

    passed = len(pyroot_cpp_tokens) == 0 and len(pyroot_py_imports) == 0
    return {
        "zero_pyroot_verified": passed,
        "cpp_violations": pyroot_cpp_tokens,
        "python_import_violations": pyroot_py_imports,
        "checked_cpp_dir": str(cpp_dir),
        "checked_python_files": len(py_files),
    }


def _selection_mask_for_region(
    kin: Mapping[str, Any],
    *,
    region: str,
) -> Tuple[np.ndarray[Any, Any], Dict[str, int]]:
    """Compute inclusive selection mask and cutflow matching C++ ``minerva_multiplicity_harvester.cpp``."""
    if region == "tracker_ch":
        res = compute_inclusive_selection_mask(kin, region="tracker_ch")
        return np.asarray(res["mask"], dtype=bool), {k: int(v) for k, v in res["cutflow"].items()}

    n_ev = int(kin["n_events"])
    if n_ev == 0:
        return np.zeros(0, dtype=bool), {
            "total_events": 0,
            "after_fiducial_z": 0,
            "after_hex_apothem": 0,
            "after_minos_match": 0,
            "after_negative_charge_numu": 0,
            "after_deadtime_le_1": 0,
            "after_muon_theta_lt_20deg": 0,
            "after_muon_pz_1p5_to_60gev": 0,
        }
    m_reg = regions_pass_mode(kin["vx"], kin["vy"], kin["vz"], mode=region)
    m_minos = m_reg & kin["is_minos_match"]
    m_qp = m_minos & np.isfinite(kin["muon_qp"]) & (kin["muon_qp"] < 0.0)
    m_tdead = m_qp & np.isfinite(kin["deadtime"]) & (kin["deadtime"] <= 1.0)
    m_theta = m_tdead & np.isfinite(kin["theta_mu_deg"]) & (kin["theta_mu_deg"] < MAX_MUON_THETA_DEG)
    m_pz = (
        m_theta
        & np.isfinite(kin["p_z_gev"])
        & (kin["p_z_gev"] > MIN_MUON_PZ_GEV)
        & (kin["p_z_gev"] < MAX_MUON_PZ_GEV)
    )
    return np.asarray(m_pz, dtype=bool), {
        "total_events": n_ev,
        "after_fiducial_z": int(np.sum(m_reg)),
        "after_hex_apothem": int(np.sum(m_reg)),
        "after_minos_match": int(np.sum(m_minos)),
        "after_negative_charge_numu": int(np.sum(m_qp)),
        "after_deadtime_le_1": int(np.sum(m_tdead)),
        "after_muon_theta_lt_20deg": int(np.sum(m_theta)),
        "after_muon_pz_1p5_to_60gev": int(np.sum(m_pz)),
    }


def compute_python_reference_summary(
    root_path: Path,
    *,
    is_mc: bool,
    region: str = "tracker_ch",
    max_events: int = -1,
    tree_name: str = "MasterAnaDev",
    step_size: int = 100_000,
) -> Dict[str, Any]:
    """Compute the ACDSO Python reference summary on ``root_path`` for parity comparison."""
    uproot: Any = importlib.import_module("uproot")
    rf = uproot.open(str(root_path))

    pot_used = 0.0
    pot_total = 0.0
    if "Meta" in rf:
        meta_obj = rf["Meta"]
        meta_keys = set(meta_obj.keys())
        req_meta = [k for k in ("POT_Used", "POT_Total") if k in meta_keys]
        if req_meta:
            m_arr = meta_obj.arrays(req_meta, library="np")
            if "POT_Used" in m_arr:
                vals = np.asarray(m_arr["POT_Used"], dtype=np.float64)
                pot_used = float(np.sum(vals[np.isfinite(vals)]))
            if "POT_Total" in m_arr:
                vals = np.asarray(m_arr["POT_Total"], dtype=np.float64)
                pot_total = float(np.sum(vals[np.isfinite(vals)]))

    tree_obj = rf[tree_name]
    avail_branches = {str(b) for b in tree_obj.keys()}
    read_branches = [b for b in _HARVESTER_STAGING_RECO_BRANCHES if b in avail_branches]

    pt_edges = np.asarray(MINERVA_PT_EDGES, dtype=np.float64)
    enu_edges = np.asarray(PHASE2_OBSERVABLE_BINS["enu_reco"], dtype=np.float64)

    cutflow_tot: Dict[str, int] = {
        "total_events": 0,
        "after_fiducial_z": 0,
        "after_hex_apothem": 0,
        "after_minos_match": 0,
        "after_negative_charge_numu": 0,
        "after_deadtime_le_1": 0,
        "after_muon_theta_lt_20deg": 0,
        "after_muon_pz_1p5_to_60gev": 0,
    }
    pt_counts = np.zeros(len(MINERVA_PT_EDGES) - 1, dtype=np.int64)
    enu_reco_counts = np.zeros(len(PHASE2_OBSERVABLE_BINS["enu_reco"]) - 1, dtype=np.int64)
    enu_true_counts = np.zeros(len(PHASE2_OBSERVABLE_BINS["enu_reco"]) - 1, dtype=np.int64)
    region_all: Dict[str, int] = {r: 0 for r in CANONICAL_DETECTOR_REGIONS}
    region_sel: Dict[str, int] = {r: 0 for r in CANONICAL_DETECTOR_REGIONS}
    w_valid = 0
    w_delta = 0
    w_highres = 0
    w_dis = 0
    michel_ge1 = 0

    total_entries = int(tree_obj.num_entries)
    entry_stop: Optional[int] = int(max_events) if max_events >= 0 else None
    n_target = min(total_entries, entry_stop) if entry_stop is not None else total_entries

    for start in range(0, n_target, step_size):
        stop = min(start + step_size, n_target)
        chunk = tree_obj.arrays(read_branches, entry_start=start, entry_stop=stop, library="ak")
        kin = extract_masteranadev_kinematics(chunk, is_mc=is_mc)
        sel_mask, cf_chunk = _selection_mask_for_region(kin, region=region)
        for k, v in cf_chunk.items():
            cutflow_tot[k] += int(v)

        regs = classify_detector_regions(kin["vx"], kin["vy"], kin["vz"])
        for rname in CANONICAL_DETECTOR_REGIONS:
            rm = regs == rname
            region_all[rname] += int(np.sum(rm))
            region_sel[rname] += int(np.sum(rm & sel_mask))

        if bool(np.any(sel_mask)):
            pt_v = kin["p_t_gev"][sel_mask]
            ok_pt = np.isfinite(pt_v) & (pt_v >= pt_edges[0]) & (pt_v < pt_edges[-1])
            if bool(np.any(ok_pt)):
                pt_counts += np.histogram(pt_v[ok_pt], bins=pt_edges)[0].astype(np.int64)

            enu_v = kin["e_nu_reco_gev"][sel_mask]
            ok_enu = np.isfinite(enu_v) & (enu_v >= enu_edges[0]) & (enu_v < enu_edges[-1])
            if bool(np.any(ok_enu)):
                enu_reco_counts += np.histogram(enu_v[ok_enu], bins=enu_edges)[0].astype(np.int64)

            if is_mc and "mc_incoming_e_gev" in kin:
                et_v = kin["mc_incoming_e_gev"][sel_mask]
                ok_et = np.isfinite(et_v) & (et_v > 0.0) & (et_v < enu_edges[-1])
                if bool(np.any(ok_et)):
                    enu_true_counts += np.histogram(et_v[ok_et], bins=enu_edges)[0].astype(np.int64)

            w_v = kin["w_exp_gev"][sel_mask]
            ok_w = np.isfinite(w_v) & (w_v > 0.5) & (w_v < 6.0)
            w_valid += int(np.sum(ok_w))
            w_delta += int(np.sum(ok_w & (w_v < 1.4)))
            w_highres += int(np.sum(ok_w & (w_v >= 1.4) & (w_v < 1.8)))
            w_dis += int(np.sum(ok_w & (w_v >= 1.8)))

            mic_v = kin["n_michel"][sel_mask]
            michel_ge1 += int(np.sum(np.isfinite(mic_v) & (mic_v >= 1.0)))

    region_census: Dict[str, Dict[str, int]] = {
        r: {"all_events": int(region_all[r]), "selected_events": int(region_sel[r])}
        for r in CANONICAL_DETECTOR_REGIONS
    }
    region_census["PlasticSideband_US_DS"] = {
        "all_events": int(region_all["PlasticSideband_US"] + region_all["PlasticSideband_DS"]),
        "selected_events": int(region_sel["PlasticSideband_US"] + region_sel["PlasticSideband_DS"]),
    }

    return {
        "harvester_backend": "python_reference",
        "sample_kind": "MC" if is_mc else "DATA",
        "genie_base_mc_present": bool(
            is_mc and {"mc_incomingE", "mc_intType", "mc_targetZ"}.issubset(avail_branches)
        ),
        "blinded": not is_mc,
        "detector_region_mode": region,
        "tree": tree_name,
        "meta_pot": {
            "POT_Used": pot_used,
            "POT_Total": pot_total,
        },
        "cutflow": cutflow_tot,
        "detector_region_census": region_census,
        "inclusive_pt_counts": {
            "edges_gev_c": [float(v) for v in MINERVA_PT_EDGES],
            "counts": [int(v) for v in pt_counts.tolist()],
        },
        "enu_spectrum_gev": {
            "edges_gev": [float(v) for v in PHASE2_OBSERVABLE_BINS["enu_reco"]],
            "reco_counts": [int(v) for v in enu_reco_counts.tolist()],
            "true_counts_mc_only": [int(v) for v in enu_true_counts.tolist()],
        },
        "w_exp_regions": {
            "n_valid_w_events": int(w_valid),
            "delta_region_lt_1p4_gev": int(w_delta),
            "higher_res_region_1p4_to_1p8_gev": int(w_highres),
            "sis_dis_region_ge_1p8_gev": int(w_dis),
        },
        "michel_diagnostics": {
            "events_with_michel_ge_1": int(michel_ge1),
        },
    }


def _compare_int_dicts(
    cpp_map: Mapping[str, Any],
    py_map: Mapping[str, Any],
    keys: Sequence[str],
    *,
    abs_tol: int,
    section: str,
) -> Dict[str, Any]:
    diffs: Dict[str, int] = {}
    mismatches: List[str] = []
    max_abs = 0
    for k in keys:
        cv = int(cpp_map[k])
        pv = int(py_map[k])
        d = abs(cv - pv)
        diffs[k] = cv - pv
        if d > max_abs:
            max_abs = d
        if d > abs_tol:
            mismatches.append(f"{section}.{k}: cpp={cv} vs py={pv} (diff={cv - pv})")
    return {
        "passed": len(mismatches) == 0,
        "max_abs_diff": int(max_abs),
        "diffs": diffs,
        "mismatches": mismatches,
    }


def _compare_int_arrays(
    cpp_arr: Sequence[Any],
    py_arr: Sequence[Any],
    *,
    abs_tol: int,
    label: str,
) -> Dict[str, Any]:
    if len(cpp_arr) != len(py_arr):
        return {
            "passed": False,
            "max_abs_diff": -1,
            "diffs": [],
            "mismatches": [f"{label}: length mismatch cpp={len(cpp_arr)} vs py={len(py_arr)}"],
        }
    diffs: List[int] = []
    mismatches: List[str] = []
    max_abs = 0
    for i, (cv_raw, pv_raw) in enumerate(zip(cpp_arr, py_arr)):
        cv = int(cv_raw)
        pv = int(pv_raw)
        d = abs(cv - pv)
        diffs.append(cv - pv)
        if d > max_abs:
            max_abs = d
        if d > abs_tol:
            mismatches.append(f"{label}[{i}]: cpp={cv} vs py={pv} (diff={cv - pv})")
    return {
        "passed": len(mismatches) == 0,
        "max_abs_diff": int(max_abs),
        "diffs": diffs,
        "mismatches": mismatches,
    }


def compare_harvester_parity(
    cpp_summary: Mapping[str, Any],
    py_summary: Mapping[str, Any],
    *,
    abs_tol: int = 0,
    rel_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Verify numerical parity between C++17 ROOT6 harvester JSON and Python reference."""
    mismatches: List[str] = []
    sections: Dict[str, Any] = {}
    max_abs_diff = 0

    # 1. cutflow
    cf_keys = tuple(py_summary["cutflow"].keys())
    cf_res = _compare_int_dicts(
        cpp_summary["cutflow"],
        py_summary["cutflow"],
        cf_keys,
        abs_tol=abs_tol,
        section="cutflow",
    )
    sections["cutflow"] = cf_res
    mismatches.extend(cf_res["mismatches"])
    max_abs_diff = max(max_abs_diff, int(cf_res["max_abs_diff"]))

    # 2. inclusive_pt_counts
    pt_res = _compare_int_arrays(
        cpp_summary["inclusive_pt_counts"]["counts"],
        py_summary["inclusive_pt_counts"]["counts"],
        abs_tol=abs_tol,
        label="inclusive_pt_counts.counts",
    )
    sections["inclusive_pt_counts"] = pt_res
    mismatches.extend(pt_res["mismatches"])
    if pt_res["max_abs_diff"] >= 0:
        max_abs_diff = max(max_abs_diff, int(pt_res["max_abs_diff"]))

    # 3. enu_spectrum_gev (reco_counts + true_counts_mc_only)
    enu_reco_res = _compare_int_arrays(
        cpp_summary["enu_spectrum_gev"]["reco_counts"],
        py_summary["enu_spectrum_gev"]["reco_counts"],
        abs_tol=abs_tol,
        label="enu_spectrum_gev.reco_counts",
    )
    enu_true_res = _compare_int_arrays(
        cpp_summary["enu_spectrum_gev"]["true_counts_mc_only"],
        py_summary["enu_spectrum_gev"]["true_counts_mc_only"],
        abs_tol=abs_tol,
        label="enu_spectrum_gev.true_counts_mc_only",
    )
    enu_max = max(
        0,
        int(enu_reco_res["max_abs_diff"]),
        int(enu_true_res["max_abs_diff"]),
    )
    sections["enu_spectrum_gev"] = {
        "passed": bool(enu_reco_res["passed"] and enu_true_res["passed"]),
        "max_abs_diff": enu_max,
        "reco_counts": enu_reco_res,
        "true_counts_mc_only": enu_true_res,
    }
    mismatches.extend(enu_reco_res["mismatches"])
    mismatches.extend(enu_true_res["mismatches"])
    max_abs_diff = max(max_abs_diff, enu_max)

    # 4. detector_region_census
    reg_mismatches: List[str] = []
    reg_max = 0
    reg_diffs: Dict[str, Dict[str, int]] = {}
    for rname in tuple(CANONICAL_DETECTOR_REGIONS) + ("PlasticSideband_US_DS",):
        c_reg = cpp_summary["detector_region_census"][rname]
        p_reg = py_summary["detector_region_census"][rname]
        d_all = int(c_reg["all_events"]) - int(p_reg["all_events"])
        d_sel = int(c_reg["selected_events"]) - int(p_reg["selected_events"])
        reg_diffs[rname] = {"all_events_diff": d_all, "selected_events_diff": d_sel}
        reg_max = max(reg_max, abs(d_all), abs(d_sel))
        if abs(d_all) > abs_tol:
            reg_mismatches.append(
                f"detector_region_census.{rname}.all_events: cpp={c_reg['all_events']} vs py={p_reg['all_events']}"
            )
        if abs(d_sel) > abs_tol:
            reg_mismatches.append(
                f"detector_region_census.{rname}.selected_events: cpp={c_reg['selected_events']} vs py={p_reg['selected_events']}"
            )
    sections["detector_region_census"] = {
        "passed": len(reg_mismatches) == 0,
        "max_abs_diff": int(reg_max),
        "diffs": reg_diffs,
        "mismatches": reg_mismatches,
    }
    mismatches.extend(reg_mismatches)
    max_abs_diff = max(max_abs_diff, reg_max)

    # 5. w_exp_regions
    w_keys = (
        "n_valid_w_events",
        "delta_region_lt_1p4_gev",
        "higher_res_region_1p4_to_1p8_gev",
        "sis_dis_region_ge_1p8_gev",
    )
    w_res = _compare_int_dicts(
        cpp_summary["w_exp_regions"],
        py_summary["w_exp_regions"],
        w_keys,
        abs_tol=abs_tol,
        section="w_exp_regions",
    )
    sections["w_exp_regions"] = w_res
    mismatches.extend(w_res["mismatches"])
    max_abs_diff = max(max_abs_diff, int(w_res["max_abs_diff"]))

    # 6. michel_diagnostics
    mic_res = _compare_int_dicts(
        cpp_summary["michel_diagnostics"],
        py_summary["michel_diagnostics"],
        ("events_with_michel_ge_1",),
        abs_tol=abs_tol,
        section="michel_diagnostics",
    )
    sections["michel_diagnostics"] = mic_res
    mismatches.extend(mic_res["mismatches"])
    max_abs_diff = max(max_abs_diff, int(mic_res["max_abs_diff"]))

    # 7. Meta POT check
    pot_mismatches: List[str] = []
    for pkey in ("POT_Used", "POT_Total"):
        cpot = float(cpp_summary["meta_pot"][pkey])
        ppot = float(py_summary["meta_pot"][pkey])
        denom = max(abs(ppot), 1.0)
        if abs(cpot - ppot) / denom > rel_tol:
            pot_mismatches.append(f"meta_pot.{pkey}: cpp={cpot} vs py={ppot}")
    mismatches.extend(pot_mismatches)

    # 8. Governance / blinding check
    is_mc = str(py_summary["sample_kind"]) == "MC"
    governance_ok = True
    if not is_mc and not bool(cpp_summary.get("blinded", False)):
        governance_ok = False
        mismatches.append("blinding: DATA run reported blinded=false without unblinding flags")
    if is_mc and not bool(cpp_summary.get("genie_base_mc_present", False)):
        governance_ok = False
        mismatches.append("mc_provenance: MC run reported genie_base_mc_present=false")

    return {
        "all_passed": len(mismatches) == 0 and governance_ok,
        "abs_tol": int(abs_tol),
        "rel_tol": float(rel_tol),
        "max_abs_diff": int(max_abs_diff),
        "meta_pot_passed": len(pot_mismatches) == 0,
        "governance_passed": governance_ok,
        "sections": sections,
        "mismatches": mismatches,
    }


def _to_uproot_tree_dict(arr: Any) -> Dict[str, Any]:
    ak: Any = importlib.import_module("awkward")
    out: Dict[str, Any] = {}
    for field in arr.fields:
        col = arr[field]
        try:
            np_col = ak.to_numpy(col)
            out[field] = np.ascontiguousarray(np_col)
        except Exception:
            out[field] = col
    return out


def prepare_ttree_staging_if_needed(
    src_path: Path,
    staging_dir: Path,
    *,
    max_events: int = -1,
    tree_name: str = "MasterAnaDev",
) -> Tuple[Path, Dict[str, Any]]:
    """Return a ROOT6 TChain-compatible ``TTree`` path for ``src_path``.

    If ``src_path`` already stores ``MasterAnaDev`` as a ``TTree`` (e.g.
    ``run00010066``), returns ``src_path`` untouched so Docker reads directly
    from the read-only ``/data`` mount. If ``src_path`` was cached by ``uproot``
    as ``ROOT::RNTuple`` v1.0 (which stock ROOT 6.32 cannot read via ``TChain``),
    writes a lossless ``TTree`` copy of the exact branches/entries into
    ``staging_dir`` (mounted read-only into Docker).
    """
    uproot: Any = importlib.import_module("uproot")
    rf = uproot.open(str(src_path))
    if tree_name not in rf:
        raise ValueError(f"Missing '{tree_name}' in {src_path} (keys={list(rf.keys())})")
    classname = str(rf[tree_name].classname)
    if classname == "TTree":
        return src_path, {
            "source_file": str(src_path),
            "source_classname": classname,
            "staged_to_ttree": False,
            "docker_mount": "data",
            "docker_path": f"/data/{src_path.name}",
        }

    staging_dir.mkdir(parents=True, exist_ok=True)
    dst_path = staging_dir / f"{src_path.stem}_ttree.root"
    mad_obj = rf[tree_name]
    avail_reco = {str(b) for b in mad_obj.keys()}
    req_reco = [b for b in _HARVESTER_STAGING_RECO_BRANCHES if b in avail_reco]
    entry_stop = int(max_events) if max_events >= 0 else None

    with uproot.recreate(str(dst_path)) as out:
        step = 100_000
        n_total = int(mad_obj.num_entries)
        n_target = min(n_total, entry_stop) if entry_stop is not None else n_total
        first_reco = True
        for start in range(0, n_target, step):
            stop = min(start + step, n_target)
            chunk = mad_obj.arrays(req_reco, entry_start=start, entry_stop=stop)
            td = _to_uproot_tree_dict(chunk)
            if first_reco:
                out.mktree(tree_name, td)
                first_reco = False
            else:
                out[tree_name].extend(td)

        if "Truth" in rf:
            truth_obj = rf["Truth"]
            avail_t = {str(b) for b in truth_obj.keys()}
            req_t = [b for b in _HARVESTER_STAGING_TRUTH_BRANCHES if b in avail_t]
            t_total = int(truth_obj.num_entries)
            t_target = min(t_total, entry_stop) if entry_stop is not None else t_total
            first_t = True
            for start in range(0, t_target, step):
                stop = min(start + step, t_target)
                t_chunk = truth_obj.arrays(req_t, entry_start=start, entry_stop=stop)
                td_t = _to_uproot_tree_dict(t_chunk)
                if first_t:
                    out.mktree("Truth", td_t)
                    first_t = False
                else:
                    out["Truth"].extend(td_t)

        if "Meta" in rf:
            meta_obj = rf["Meta"]
            avail_m = {str(b) for b in meta_obj.keys()}
            req_m = [b for b in ("POT_Used", "POT_Total") if b in avail_m]
            if req_m:
                m_chunk = meta_obj.arrays(req_m)
                out.mktree("Meta", _to_uproot_tree_dict(m_chunk))

    return dst_path, {
        "source_file": str(src_path),
        "source_classname": classname,
        "staged_to_ttree": True,
        "staged_file": str(dst_path),
        "docker_mount": "staging",
        "docker_path": f"/staging/{dst_path.name}",
        "reason": "Input ROOT file uses uproot ROOT::RNTuple v1.0; staged losslessly to TTree for ROOT 6.32 TChain",
    }


def run_docker_harvester_verification(
    *,
    docker_image: str = DEFAULT_DOCKER_IMAGE,
    data_file: Path = DEFAULT_DATA_FILE,
    mc_file: Path = DEFAULT_MC_FILE,
    region: str = "tracker_ch",
    max_events: int = -1,
    build_mode: str = "cmake",
    enable_mt: bool = True,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    timeout_seconds: int = 300,
) -> Dict[str, Any]:
    """Compile and run ``minerva_multiplicity_harvester.cpp`` in stock ROOT6 Docker and verify Python parity."""
    docker_exe = shutil.which("docker")
    if not docker_exe:
        raise RuntimeError("Docker CLI not found on PATH.")
    if not data_file.is_file():
        raise FileNotFoundError(f"Data ROOT file not found: {data_file}")
    if not mc_file.is_file():
        raise FileNotFoundError(f"MC ROOT file not found: {mc_file}")

    zero_pyroot = assert_zero_pyroot_in_sources(REPO_ROOT)
    if not zero_pyroot["zero_pyroot_verified"]:
        raise RuntimeError(f"Zero-PyROOT invariant failed: {zero_pyroot}")

    t_start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="acdso_root6_parity_") as tmp_str:
        tmp_dir = Path(tmp_str)
        staging_dir = tmp_dir / "staging"
        out_dir = tmp_dir / "out"
        staging_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        data_tree_path, data_stage_info = prepare_ttree_staging_if_needed(
            data_file, staging_dir, max_events=max_events
        )
        mc_tree_path, mc_stage_info = prepare_ttree_staging_if_needed(
            mc_file, staging_dir, max_events=max_events
        )

        if build_mode == "cmake":
            build_cmd = (
                "cmake -S /workspace/cpp/root6_minerva_harvester -B /tmp/build "
                "&& cmake --build /tmp/build -j$(nproc) "
                "&& BIN=/tmp/build/minerva_multiplicity_harvester"
            )
        elif build_mode == "gxx":
            build_cmd = (
                "g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic "
                "/workspace/cpp/root6_minerva_harvester/minerva_multiplicity_harvester.cpp "
                "$(root-config --cflags --libs) -o /tmp/harvester "
                "&& BIN=/tmp/harvester"
            )
        else:
            raise ValueError(f"Unsupported build_mode: {build_mode!r}")

        mt_flag = "" if enable_mt else " --no-mt"
        max_flag = f" --max-events {int(max_events)}" if max_events >= 0 else ""

        data_container_in = str(data_stage_info["docker_path"])
        mc_container_in = str(mc_stage_info["docker_path"])
        bash_script = (
            f"{build_cmd} "
            f'&& "$BIN" --input "{data_container_in}" --region {region}{mt_flag}{max_flag} '
            f'--output-root /out/data_harvester.root --output-json /out/data_harvester.json '
            f'&& "$BIN" --input "{mc_container_in}" --region {region}{mt_flag}{max_flag} '
            f'--output-root /out/mc_harvester.root --output-json /out/mc_harvester.json'
        )

        docker_cmd = [
            docker_exe,
            "run",
            "--rm",
            "-v",
            f"{REPO_ROOT}:/workspace:ro",
            "-v",
            f"{data_file.parent}:/data:ro",
            "-v",
            f"{staging_dir}:/staging:ro",
            "-v",
            f"{out_dir}:/out",
            docker_image,
            "bash",
            "-lc",
            bash_script,
        ]
        # If MC file lives in a different folder than data_file.parent, also mount mc_file.parent if not staged
        if not mc_stage_info["staged_to_ttree"] and mc_file.parent != data_file.parent:
            docker_cmd.insert(-3, "-v")
            docker_cmd.insert(-3, f"{mc_file.parent}:/mcdata:ro")
            mc_container_in = f"/mcdata/{mc_file.name}"
            mc_stage_info["docker_path"] = mc_container_in
            bash_script = (
                f"{build_cmd} "
                f'&& "$BIN" --input "{data_container_in}" --region {region}{mt_flag}{max_flag} '
                f'--output-root /out/data_harvester.root --output-json /out/data_harvester.json '
                f'&& "$BIN" --input "{mc_container_in}" --region {region}{mt_flag}{max_flag} '
                f'--output-root /out/mc_harvester.root --output-json /out/mc_harvester.json'
            )
            docker_cmd[-1] = bash_script

        proc = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Docker C++17 ROOT6 build/run failed (exit={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )

        cpp_data = json.loads((out_dir / "data_harvester.json").read_text(encoding="utf-8"))
        cpp_mc = json.loads((out_dir / "mc_harvester.json").read_text(encoding="utf-8"))

        py_data = compute_python_reference_summary(
            data_file, is_mc=False, region=region, max_events=max_events
        )
        py_mc = compute_python_reference_summary(
            mc_file, is_mc=True, region=region, max_events=max_events
        )
        # Also verify Python reference on staged TTree matches original RNTuple when staged
        if mc_stage_info["staged_to_ttree"]:
            py_mc_staged = compute_python_reference_summary(
                mc_tree_path, is_mc=True, region=region, max_events=max_events
            )
            staging_check = compare_harvester_parity(py_mc_staged, py_mc, abs_tol=0, rel_tol=1e-9)
            if not staging_check["all_passed"]:
                raise RuntimeError(f"RNTuple->TTree staging loss detected: {staging_check['mismatches']}")

        data_parity = compare_harvester_parity(cpp_data, py_data, abs_tol=0, rel_tol=1e-6)
        mc_parity = compare_harvester_parity(cpp_mc, py_mc, abs_tol=0, rel_tol=1e-6)

        all_passed = bool(data_parity["all_passed"] and mc_parity["all_passed"])
        report: Dict[str, Any] = {
            "schema_version": "1.0",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.monotonic() - t_start, 3),
            "all_passed": all_passed,
            "docker_build": {
                "docker_image": docker_image,
                "build_mode": build_mode,
                "cxx_standard": "C++17",
                "implicit_mt_enabled": bool(enable_mt),
                "root_version": cpp_data.get("root_version"),
                "have_plotutils": 0,
                "plotutils_mat_enabled": False,
                "plotutils_note": (
                    "HAVE_PLOTUTILS=0 under stock Linux rootproject/root container (standalone C++17 ROOT6 parity mode). "
                    "Full -DHAVE_PLOTUTILS=1 MAT/MAT-MINERvA MnvH1D/MnvH2D and NUISANCE Docker integration are handled "
                    "on sibling branch feat/root6-mat-nuisance-docker (docker/Dockerfile.minerva-mat, "
                    "src/acdso/physics/root6_bridge.py, src/acdso/physics/nuisance_bridge.py)."
                ),
                "zero_pyroot_audit": zero_pyroot,
                "stdout_tail": proc.stdout.splitlines()[-12:],
            },
            "inputs": {
                "region_mode": region,
                "max_events": int(max_events),
                "data": data_stage_info,
                "mc": mc_stage_info,
            },
            "data_parity": {
                "file": data_file.name,
                "sample_kind": "DATA",
                "parity": data_parity,
                "cpp_summary": cpp_data,
                "python_summary": py_data,
            },
            "mc_parity": {
                "file": mc_file.name,
                "sample_kind": "MC",
                "parity": mc_parity,
                "cpp_summary": cpp_mc,
                "python_summary": py_mc,
            },
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(sanitize_json(report), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if not all_passed:
        raise RuntimeError(
            f"C++17 ROOT6 vs Python parity failed: "
            f"data_mismatches={data_parity['mismatches']}, mc_mismatches={mc_parity['mismatches']}"
        )
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile & run C++17 ROOT6 MINERvA harvester in Docker and verify Python parity."
    )
    parser.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE, help="Stock ROOT6 Docker image")
    parser.add_argument("--data-file", type=Path, default=DEFAULT_DATA_FILE, help="Playlist 1A DATA .root file")
    parser.add_argument("--mc-file", type=Path, default=DEFAULT_MC_FILE, help="Playlist 1A MC .root file")
    parser.add_argument(
        "--region",
        default="tracker_ch",
        choices=("tracker_ch", "nuclear_targets", "all"),
        help="Detector region mode (default: tracker_ch)",
    )
    parser.add_argument("--max-events", type=int, default=-1, help="Optional max events (-1 = all)")
    parser.add_argument("--build-mode", default="cmake", choices=("cmake", "gxx"), help="C++17 build mode")
    parser.add_argument("--no-mt", action="store_true", help="Disable ROOT::EnableImplicitMT()")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output strict JSON parity report")
    parser.add_argument("--timeout", type=int, default=300, help="Docker command timeout in seconds")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report = run_docker_harvester_verification(
        docker_image=str(args.docker_image),
        data_file=Path(args.data_file),
        mc_file=Path(args.mc_file),
        region=str(args.region),
        max_events=int(args.max_events),
        build_mode=str(args.build_mode),
        enable_mt=not bool(args.no_mt),
        output_path=Path(args.output),
        timeout_seconds=int(args.timeout),
    )
    print(
        f"[ROOT6 C++17 PARITY] all_passed={report['all_passed']} "
        f"root={report['docker_build']['root_version']} "
        f"HAVE_PLOTUTILS={report['docker_build']['have_plotutils']} "
        f"data_sel={report['data_parity']['cpp_summary']['cutflow']['after_muon_pz_1p5_to_60gev']} "
        f"mc_sel={report['mc_parity']['cpp_summary']['cutflow']['after_muon_pz_1p5_to_60gev']} "
        f"elapsed={report['elapsed_seconds']}s -> {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
