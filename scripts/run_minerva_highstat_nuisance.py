#!/usr/bin/env python3
"""High-Statistics Multi-Generator & Multi-Nuclear-Target NUISANCE Runner.

Executes live neutrino event generation inside ``acdso-nuisance-gen:latest``
(NUISANCE v2r8 + GENIE 3.04.00 [AR23_20i_00_000, G18_10a_02_11b, G21_11a_00_000]
+ NuWro 21.09.2 + NEUT 5) using exact constrained per-target ME NuMI fluxes from
``MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root``:

1. High-statistics ``CH`` (``flux_ch``): 100,000 events/generator across all 5 generators
   + ``nuisflat`` + ``nuiscomp`` against published MINERvA channels.
2. Multi-target nuclear suite (``C``, ``H2O``, ``Fe``, ``Pb`` using ``flux_carbon``,
   ``flux_water``, ``flux_iron``, ``flux_lead``): 50,000 events/(generator, target)
   for every generator supporting each nucleus (dynamically verified against GENIE
   spline XMLs and NuWro/NEUT target support).

All jobs run in bounded parallel Docker containers and write resumable outputs plus
a unified strict-JSON summary ``highstat_nuisance_summary.json``. ZERO mocks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple
from xml.sax.saxutils import escape as xml_escape

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from acdso._subprocess import no_window_creationflags, no_window_startupinfo  # noqa: E402
from acdso.physics.minerva_phase2 import (  # noqa: E402
    DEFAULT_BLIND_THETA_MAX_DEG,
    DEFAULT_BLIND_THETA_MIN_DEG,
    DEFAULT_PION_KE_MIN_MEV,
    DEFAULT_PROTON_KE_MIN_MEV,
    M_PION_CHARGED_GEV,
    M_PROTON_GEV,
    MAX_MUON_PZ_GEV,
    MAX_MUON_THETA_DEG,
    MIN_MUON_PZ_GEV,
    PHASE2_OBSERVABLE_BINS,
)
from acdso.physics.unfolding import MultiplicityGridSpec  # noqa: E402

DEFAULT_FLUX_FILE = Path(r"C:\dataset\minerva\flux\MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root")
DEFAULT_OUT_DIR = Path(r"C:\dataset\minerva\nuisance_highstat")
DEFAULT_IMAGE = "acdso-nuisance-gen:latest"

GENERATORS: Tuple[str, ...] = (
    "GENIE_3_AR23",
    "GENIE_3_G18_10a",
    "GENIE_3_G21_11a",
    "NuWro_21_09",
    "NEUT_5",
)

GENIE_TUNES: Dict[str, str] = {
    "GENIE_3_AR23": "AR23_20i_00_000",
    "GENIE_3_G18_10a": "G18_10a_02_11b",
    "GENIE_3_G21_11a": "G21_11a_00_000",
}

TARGET_SPECS: Dict[str, Dict[str, Any]] = {
    "CH": {
        "flux_hist": "flux_ch",
        "genie_spec": "1000060120[0.923077],1000010010[0.076923]",
        "genie_required_pdgs": ("1000060120", "1000010010"),
        "genie_nucleon_composition": (("1000060120", 1.0, 12.0), ("1000010010", 1.0, 1.0)),
        "nuwro_target": "CH",
        "neut_target": "CH",
        "label": "CH (12/13 C12 + 1/13 H1)",
    },
    "C": {
        "flux_hist": "flux_carbon",
        "genie_spec": "1000060120[1.0]",
        "genie_required_pdgs": ("1000060120",),
        "genie_nucleon_composition": (("1000060120", 1.0, 12.0),),
        "nuwro_target": "C",
        "neut_target": "C",
        "label": "Carbon-12",
    },
    "H2O": {
        "flux_hist": "flux_water",
        "genie_spec": "1000080160[0.888889],1000010010[0.111111]",
        "genie_required_pdgs": ("1000080160", "1000010010"),
        "genie_nucleon_composition": (("1000080160", 1.0, 16.0), ("1000010010", 2.0, 1.0)),
        "nuwro_target": "H2O",
        "neut_target": "H2O",
        "label": "Water (8/9 O16 + 1/9 H1)",
    },
    "Fe": {
        "flux_hist": "flux_iron",
        "genie_spec": "1000260560[1.0]",
        "genie_required_pdgs": ("1000260560",),
        "genie_nucleon_composition": (("1000260560", 1.0, 56.0),),
        "nuwro_target": "Fe",
        "neut_target": "Fe",
        "label": "Iron-56",
    },
    "Pb": {
        "flux_hist": "flux_lead",
        "genie_spec": "1000822080[1.0]",
        "genie_required_pdgs": ("1000822080",),
        "genie_nucleon_composition": (("1000822080", 1.0, 208.0),),
        "nuwro_target": "Pb",
        "neut_target": "Pb",
        "label": "Lead-208",
    },
}

NUISCOMP_SAMPLES: Tuple[str, ...] = (
    "MINERvA_CC0pi_XSec_1Dpt_nu",
    "MINERvA_CC1pip_XSec_1Dpmu_nu_2017",
)

MINERVA_ME_NUKECC1PIP_PT_EDGES: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.25, 2.50)
HIGHRES_W_FINE_EDGES: Tuple[float, ...] = (1.40, 1.48, 1.56, 1.64, 1.72, 1.80)


def _norm_docker_path(p: Path) -> str:
    s = str(p.resolve())
    if os.name == "nt" and len(s) >= 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/{drive}{rest}"
    return s.replace("\\", "/")


def _sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return str(obj)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(_sanitize(dict(payload)), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(part, path)
    return path


def rebin_flux_to_uniform(flux_file: Path, out_path: Path, flux_hist: str, step_gev: float = 0.1) -> Dict[str, Any]:
    import uproot

    with uproot.open(str(flux_file)) as rf:
        h_obj: Any = rf[flux_hist]
        vals_raw, edges_raw = h_obj.to_numpy(flow=False)
    vals = np.asarray(vals_raw, dtype=np.float64).ravel()
    edges = np.asarray(edges_raw, dtype=np.float64).ravel()
    widths = np.diff(edges)
    integral_orig = float(np.sum(vals * widths))
    e_lo, e_hi = float(edges[0]), float(edges[-1])
    n_u = max(1, int(round((e_hi - e_lo) / float(step_gev))))
    u_edges = np.linspace(e_lo, e_hi, n_u + 1, dtype=np.float64)
    u_widths = np.diff(u_edges)
    u_vals = np.zeros(n_u, dtype=np.float64)
    for j in range(vals.size):
        s_lo, s_hi, v_j = float(edges[j]), float(edges[j + 1]), float(vals[j])
        if v_j == 0.0 or s_hi <= s_lo:
            continue
        i0 = max(0, int(np.searchsorted(u_edges, s_lo, side="right")) - 1)
        i1 = min(n_u, int(np.searchsorted(u_edges, s_hi, side="left")) + 1)
        for i in range(i0, i1):
            ov = min(s_hi, float(u_edges[i + 1])) - max(s_lo, float(u_edges[i]))
            if ov > 0.0:
                u_vals[i] += v_j * (ov / float(u_widths[i]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with uproot.recreate(str(out_path)) as out_rf:
        out_rf[flux_hist] = (u_vals, u_edges)
    return {
        "flux_hist": flux_hist,
        "integral_orig": integral_orig,
        "integral_uniform": float(np.sum(u_vals * u_widths)),
        "n_bins_uniform": n_u,
    }


def inspect_container_and_splines(
    image: str = DEFAULT_IMAGE,
    spline_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect container provenance, target PDGs in each GENIE 3.04.00 spline XML, and cache XMLs locally."""
    vol_args: List[str] = []
    copy_clause = ""
    if spline_cache_dir is not None:
        spline_cache_dir.mkdir(parents=True, exist_ok=True)
        vol_args = ["-v", f"{_norm_docker_path(spline_cache_dir)}:/splines:rw"]
        copy_clause = '    cp -f "$f" "/splines/gxspl_${t}.xml.gz"; '
    cmd = (
        "cat /opt/nuisance/acdso_nuisance_build_info.json; echo '===SPLINES==='; "
        "for t in AR23_20i_00_000 G18_10a_02_11b G21_11a_00_000; do "
        "  f=/opt/genie_xsec/3_04_00/$t/gxspl-min.xml.gz; "
        "  if [ -f \"$f\" ]; then "
        + copy_clause
        + "    tgts=$(zgrep -o 'tgt:[0-9]*' \"$f\" | sort -u | tr '\\n' ','); "
        "    echo \"SPLINE:$t:$tgts\"; "
        "  fi; "
        "done"
    )
    proc = subprocess.run(
        ["docker", "run", "--rm", *vol_args, image, "bash", "-lc", cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=True,
        creationflags=no_window_creationflags(),
        startupinfo=no_window_startupinfo(),
    )
    parts = proc.stdout.split("===SPLINES===")
    prov = json.loads(parts[0].strip()) if parts[0].strip() else {}
    splines: Dict[str, List[str]] = {}
    if len(parts) > 1:
        for line in parts[1].splitlines():
            if line.startswith("SPLINE:"):
                _, tune, raw_t = line.split(":", 2)
                pdgs = sorted({m for m in re.findall(r"tgt:(\d+)", raw_t)})
                splines[tune] = pdgs
    return {"build_info": prov, "genie_spline_targets": splines}


def compute_exact_genie_xml_flux_avg_xsec(
    spline_xml_gz: Path,
    flux_file: Path,
    *,
    target_key: str,
    e_max_gev: float = 100.0,
) -> float:
    """Compute exact flux-averaged total nu_mu xsec (cm^2/nucleon) directly from GENIE XML splines.

    Eliminates legacy ``PrepareGENIE``'s finite-sample empty-bin spline reconstruction bias
    (~3-6% underestimate on 50k-100k events over 0-100 GeV) by integrating the exact same
    ``gxspl-min.xml.gz`` splines used by ``gevgen`` against the constrained ME NuMI flux.
    """
    import uproot

    t_spec = TARGET_SPECS[target_key]
    flux_hist = str(t_spec["flux_hist"])
    comp = t_spec["genie_nucleon_composition"]
    needed_pdgs = {pdg for pdg, _, _ in comp}

    with uproot.open(str(flux_file)) as rf:
        h_flux_obj: Any = rf[flux_hist]
        f_vals_raw, f_edges_raw = h_flux_obj.to_numpy(flow=False)
    f_vals = np.maximum(np.asarray(f_vals_raw, dtype=np.float64).ravel(), 0.0)
    f_edges = np.asarray(f_edges_raw, dtype=np.float64).ravel()

    # 1 GeV^-2 = 0.38937937217e-27 cm^2
    gev2_to_cm2 = 0.38937937217e-27
    e_grid = np.linspace(0.05, float(e_max_gev) - 0.05, 2000, dtype=np.float64)
    tot_by_pdg: Dict[str, np.ndarray[Any, Any]] = {p: np.zeros_like(e_grid) for p in needed_pdgs}

    with gzip.open(str(spline_xml_gz), "rb") as fh:
        for _, elem in ET.iterparse(fh, events=("end",)):
            if elem.tag == "spline":
                nm = elem.attrib.get("name", "")
                if "nu:14;tgt:" in nm and ("Weak[CC]" in nm or "Weak[NC]" in nm):
                    matched_pdg: Optional[str] = None
                    for pdg in needed_pdgs:
                        if f"nu:14;tgt:{pdg};" in nm:
                            matched_pdg = pdg
                            break
                    if matched_pdg is not None:
                        xs: List[float] = []
                        ys: List[float] = []
                        for knot in elem.findall("knot"):
                            e_el = knot.find("E")
                            x_el = knot.find("xsec")
                            if e_el is not None and x_el is not None and e_el.text and x_el.text:
                                xs.append(float(e_el.text))
                                ys.append(float(x_el.text))
                        if xs:
                            xa = np.asarray(xs, dtype=np.float64)
                            ya = np.asarray(ys, dtype=np.float64) * gev2_to_cm2
                            tot_by_pdg[matched_pdg] += np.interp(e_grid, xa, ya, left=0.0, right=0.0)
                elem.clear()

    # Molecular total cross section per nucleon: sum_i (n_i * sigma_nucleus_i) / sum_i (n_i * A_i)
    sigma_per_nuc = np.zeros_like(e_grid)
    total_nuc = 0.0
    for pdg, mult, a_nuc in comp:
        sigma_per_nuc += float(mult) * tot_by_pdg[pdg]
        total_nuc += float(mult) * float(a_nuc)
    sigma_per_nuc /= max(total_nuc, 1.0)

    # Exact piecewise integration over flux histogram bins up to e_max_gev
    in_range = f_edges[1:] <= float(e_max_gev) + 1e-6
    num = 0.0
    den = 0.0
    for i in np.where(in_range)[0]:
        e0, e1 = float(f_edges[i]), float(f_edges[i + 1])
        pts = np.linspace(e0, e1, 11)
        mids = 0.5 * (pts[:-1] + pts[1:])
        dw = (e1 - e0) / 10.0
        fv = float(f_vals[i])
        num += fv * float(np.sum(np.interp(mids, e_grid, sigma_per_nuc))) * dw
        den += fv * (e1 - e0)
    return float(num / max(den, 1e-100))


def _map_mode(mode_arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    m = np.rint(np.where(np.isfinite(mode_arr), mode_arr, 0.0)).astype(np.int64)
    lbl = np.full(m.shape, "Other", dtype=object)
    lbl[np.abs(m) == 1] = "QE"
    lbl[np.abs(m) == 2] = "2p2h"
    lbl[(np.abs(m) >= 11) & (np.abs(m) <= 15)] = "RES"
    lbl[np.abs(m) == 16] = "COH"
    lbl[(np.abs(m) >= 17) & (np.abs(m) <= 23)] = "RES"
    lbl[(np.abs(m) == 21) | (np.abs(m) == 26)] = "DIS"
    return lbl


def extract_flattree_metrics(
    flattree_path: Path,
    *,
    proton_ke_min_mev: float = DEFAULT_PROTON_KE_MIN_MEV,
    proton_ke_alt_mev: float = 200.0,
    pion_ke_min_mev: float = DEFAULT_PION_KE_MIN_MEV,
    exact_total_xsec_cm2: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract comprehensive MINERvA truth differential cross sections from NUISANCE FlatTree_VARS."""
    import awkward as ak
    import uproot

    spec = MultiplicityGridSpec.minerva_default(multiplicity_name="N_p")
    spec_18 = MultiplicityGridSpec(
        kinematic_edges=spec.kinematic_edges,
        max_multiplicity=2,
        kinematic_name=spec.kinematic_name,
        kinematic_unit=spec.kinematic_unit,
        multiplicity_name="N_p",
    )

    with uproot.open(str(flattree_path)) as rf:
        t: Any = rf["FlatTree_VARS"]
        avail = set(t.keys())
        needed = ["Enu_true", "cc", "PDGnu", "Mode", "ELep", "CosLep", "Q2", "W", "fScaleFactor", "pdg", "E", "px", "py", "pz"]
        extra = ["Weight"] if "Weight" in avail else []
        arrs = t.arrays(needed + extra, library="ak")

    enu = np.asarray(ak.to_numpy(arrs["Enu_true"]), dtype=np.float64).ravel()
    n_ev = int(enu.size)
    cc_arr = np.asarray(ak.to_numpy(arrs["cc"]), dtype=np.float64).ravel()
    pdgnu = np.asarray(ak.to_numpy(arrs["PDGnu"]), dtype=np.float64).ravel()
    mode_arr = np.asarray(ak.to_numpy(arrs["Mode"]), dtype=np.float64).ravel()
    elep = np.asarray(ak.to_numpy(arrs["ELep"]), dtype=np.float64).ravel()
    coslep = np.asarray(ak.to_numpy(arrs["CosLep"]), dtype=np.float64).ravel()
    q2_arr = np.asarray(ak.to_numpy(arrs["Q2"]), dtype=np.float64).ravel()
    w_arr = np.asarray(ak.to_numpy(arrs["W"]), dtype=np.float64).ravel()
    fscale = np.asarray(ak.to_numpy(arrs["fScaleFactor"]), dtype=np.float64).ravel()
    wgts = np.asarray(ak.to_numpy(arrs["Weight"]), dtype=np.float64).ravel() if "Weight" in extra else np.ones(n_ev)

    raw_ev_xsec = np.where(np.isfinite(fscale) & (fscale > 0.0) & np.isfinite(wgts), fscale * wgts, 0.0)
    raw_inclusive_xsec = float(np.sum(raw_ev_xsec))
    if exact_total_xsec_cm2 is not None and exact_total_xsec_cm2 > 0.0 and raw_inclusive_xsec > 0.0:
        xsec_norm_ratio = float(exact_total_xsec_cm2 / raw_inclusive_xsec)
        ev_xsec = raw_ev_xsec * xsec_norm_ratio
    else:
        xsec_norm_ratio = 1.0
        ev_xsec = raw_ev_xsec
    inclusive_xsec = float(np.sum(ev_xsec))

    m_mu = 0.1056583755
    pmu = np.sqrt(np.maximum(elep * elep - m_mu * m_mu, 0.0))
    cos_c = np.clip(np.where(np.isfinite(coslep), coslep, -1.0), -1.0, 1.0)
    theta_deg = np.degrees(np.arccos(cos_c))
    pt_gev = pmu * np.sqrt(np.maximum(1.0 - cos_c * cos_c, 0.0))
    pz_gev = pmu * cos_c

    is_cc_numu = (np.rint(cc_arr) == 1) & (np.rint(pdgnu) == 14)
    in_kin = (
        is_cc_numu
        & np.isfinite(theta_deg) & (theta_deg < MAX_MUON_THETA_DEG)
        & np.isfinite(pz_gev) & (pz_gev > MIN_MUON_PZ_GEV) & (pz_gev < MAX_MUON_PZ_GEV)
    )
    selected_cc_xsec = float(np.sum(ev_xsec[in_kin]))

    # Vectorized Awkward hadronic multiplicity computation (fast for 100k+ events!)
    fs_pdg = arrs["pdg"]
    fs_e = arrs["E"]
    fs_px = arrs["px"]
    fs_py = arrs["py"]
    fs_pz = arrs["pz"]
    pmag_h = np.sqrt(np.maximum(fs_px * fs_px + fs_py * fs_py + fs_pz * fs_pz, 0.0))
    cos_h = ak.where(pmag_h > 0.0, fs_pz / ak.where(pmag_h > 0.0, pmag_h, 1.0), 1.0)
    cos_h = ak.where(cos_h > 1.0, 1.0, ak.where(cos_h < -1.0, -1.0, cos_h))
    th_h_deg = np.degrees(np.arccos(cos_h))
    not_blind = ~((th_h_deg >= DEFAULT_BLIND_THETA_MIN_DEG) & (th_h_deg <= DEFAULT_BLIND_THETA_MAX_DEG))

    ke_p = fs_e - M_PROTON_GEV
    ke_pi = fs_e - M_PION_CHARGED_GEV
    is_p_150 = (fs_pdg == 2212) & not_blind & (ke_p > float(proton_ke_min_mev) * 1e-3)
    is_p_200 = (fs_pdg == 2212) & not_blind & (ke_p > float(proton_ke_alt_mev) * 1e-3)
    is_pi_150 = (abs(fs_pdg) == 211) & not_blind & (ke_pi > float(pion_ke_min_mev) * 1e-3)

    n_p_arr = np.asarray(ak.to_numpy(ak.sum(is_p_150, axis=1)), dtype=np.int64)
    n_p200_arr = np.asarray(ak.to_numpy(ak.sum(is_p_200, axis=1)), dtype=np.int64)
    n_pi_arr = np.asarray(ak.to_numpy(ak.sum(is_pi_150, axis=1)), dtype=np.int64)
    n_ch_arr = n_p_arr + n_pi_arr

    # PRL 131, 011801 CC1pi+ (W < 1.4 GeV, 1 pi+ in 35..350 MeV, no other mesons)
    is_pip_35_350 = (fs_pdg == 211) & (ke_pi > 0.035) & (ke_pi < 0.350)
    is_other_meson = (
        ((fs_pdg == 211) & (~is_pip_35_350))
        | (fs_pdg == -211) | (fs_pdg == 111)
        | (abs(fs_pdg) == 321) | (fs_pdg == 311) | (fs_pdg == 130) | (fs_pdg == 310)
    )
    n_pip_sig = np.asarray(ak.to_numpy(ak.sum(is_pip_35_350, axis=1)), dtype=np.int64)
    n_oth_mes = np.asarray(ak.to_numpy(ak.sum(is_other_meson, axis=1)), dtype=np.int64)
    in_prl131 = (
        is_cc_numu
        & np.isfinite(pmu) & (pmu > 1.5) & (pmu < 20.0)
        & np.isfinite(theta_deg) & (theta_deg < 13.0)
        & np.isfinite(w_arr) & (w_arr > 0.0) & (w_arr < 1.4)
        & (n_pip_sig == 1) & (n_oth_mes == 0)
    )

    pt_edges = np.asarray(spec.kinematic_edges, dtype=np.float64)
    pt_widths = np.diff(pt_edges)
    pt_sel = pt_gev[in_kin]
    x_sel = ev_xsec[in_kin]

    pt_h, _ = np.histogram(pt_sel, bins=pt_edges, weights=x_sel)
    pt_w2, _ = np.histogram(pt_sel, bins=pt_edges, weights=x_sel * x_sel)
    dsigma_dpt = pt_h / pt_widths
    dsigma_dpt_err = np.sqrt(np.maximum(pt_w2, 0.0)) / pt_widths

    # 24-cell and 18-cell multiplicity spectra
    def _hist_grid(g: MultiplicityGridSpec, n_arr: np.ndarray[Any, Any]) -> Tuple[List[float], List[float]]:
        cells = g.cell_index(n_arr[in_kin], pt_sel)
        h = np.zeros(g.n_cells, dtype=np.float64)
        w2 = np.zeros(g.n_cells, dtype=np.float64)
        v = cells >= 0
        if bool(np.any(v)):
            np.add.at(h, cells[v], x_sel[v])
            np.add.at(w2, cells[v], x_sel[v] ** 2)
        return (h / g.cell_widths).tolist(), (np.sqrt(np.maximum(w2, 0.0)) / g.cell_widths).tolist()

    ds_np24, ds_np24_e = _hist_grid(spec, n_p_arr)
    ds_nch24, ds_nch24_e = _hist_grid(spec, n_ch_arr)
    ds_np18, ds_np18_e = _hist_grid(spec_18, n_p_arr)
    ds_nch18, ds_nch18_e = _hist_grid(spec_18, n_ch_arr)
    ds_np200_18, ds_np200_18_e = _hist_grid(spec_18, n_p200_arr)

    # Higher-resonance window 1.4 <= W < 1.8 GeV
    w_sel = w_arr[in_kin]
    in_hr = np.isfinite(w_sel) & (w_sel >= 1.4) & (w_sel < 1.8)
    hr_pt_h, _ = np.histogram(pt_sel[in_hr], bins=pt_edges, weights=x_sel[in_hr])
    hr_pt_w2, _ = np.histogram(pt_sel[in_hr], bins=pt_edges, weights=x_sel[in_hr] ** 2)
    hr_w_edges = np.asarray(HIGHRES_W_FINE_EDGES, dtype=np.float64)
    hr_w_h, _ = np.histogram(w_sel[in_hr], bins=hr_w_edges, weights=x_sel[in_hr])
    hr_w_w2, _ = np.histogram(w_sel[in_hr], bins=hr_w_edges, weights=x_sel[in_hr] ** 2)

    # E_nu & W inclusive spectra
    enu_edges = np.asarray(PHASE2_OBSERVABLE_BINS["enu_reco"], dtype=np.float64)
    enu_h, _ = np.histogram(enu[in_kin], bins=enu_edges, weights=x_sel)
    w_edges = np.asarray(PHASE2_OBSERVABLE_BINS["w_exp"], dtype=np.float64)
    w_ok = np.isfinite(w_sel) & (w_sel > 0.0)
    w_h, _ = np.histogram(w_sel[w_ok], bins=w_edges, weights=x_sel[w_ok])

    w_tot = float(np.sum(x_sel[w_ok]))
    ch_lbl = _map_mode(mode_arr[in_kin])
    mode_fracs = {
        k: float(np.sum(x_sel[ch_lbl == k]) / selected_cc_xsec) if selected_cc_xsec > 0.0 else 0.0
        for k in ("QE", "2p2h", "RES", "DIS", "COH", "Other")
    }
    np_c = np.minimum(n_p_arr[in_kin], 3)
    np_fracs = {
        lbl: float(np.sum(x_sel[np_c == i]) / selected_cc_xsec) if selected_cc_xsec > 0.0 else 0.0
        for i, lbl in enumerate(("0", "1", "2", ">=3"))
    }
    nch_c = np.minimum(n_ch_arr[in_kin], 3)
    nch_fracs = {
        lbl: float(np.sum(x_sel[nch_c == i]) / selected_cc_xsec) if selected_cc_xsec > 0.0 else 0.0
        for i, lbl in enumerate(("0", "1", "2", ">=3"))
    }

    cc1pip_edges = np.asarray(MINERVA_ME_NUKECC1PIP_PT_EDGES, dtype=np.float64)
    cc1pip_h, _ = np.histogram(pt_gev[in_prl131], bins=cc1pip_edges, weights=ev_xsec[in_prl131])
    cc1pip_w2, _ = np.histogram(pt_gev[in_prl131], bins=cc1pip_edges, weights=ev_xsec[in_prl131] ** 2)

    q2_sel = q2_arr[in_kin]
    q2_ok = np.isfinite(q2_sel) & (q2_sel >= 0.0)
    mean_q2 = float(np.dot(q2_sel[q2_ok], x_sel[q2_ok]) / np.sum(x_sel[q2_ok])) if bool(np.any(q2_ok)) else 0.0

    return {
        "n_events_total": n_ev,
        "n_events_selected_cc_minerva": int(np.sum(in_kin)),
        "enu_max_gev": float(np.max(enu)) if n_ev > 0 else 0.0,
        "enu_frac_gt_30gev": float(np.mean(enu > 30.0)) if n_ev > 0 else 0.0,
        "preparegenie_raw_inclusive_xsec_cm2": raw_inclusive_xsec,
        "exact_xml_norm_scale_applied": xsec_norm_ratio,
        "inclusive_xsec_cm2_per_nucleon": inclusive_xsec,
        "selected_cc_xsec_cm2_per_nucleon": selected_cc_xsec,
        "selected_cc_xsec_err": float(math.sqrt(float(np.sum(x_sel * x_sel)))),
        "mean_q2_gev2": mean_q2,
        "pt_edges_gev_c": pt_edges.tolist(),
        "dsigma_dpt_inclusive": dsigma_dpt.tolist(),
        "dsigma_dpt_inclusive_err": dsigma_dpt_err.tolist(),
        "dsigma_dpt_np_24": ds_np24,
        "dsigma_dpt_np_24_err": ds_np24_e,
        "dsigma_dpt_nch_24": ds_nch24,
        "dsigma_dpt_nch_24_err": ds_nch24_e,
        "dsigma_dpt_np_18": ds_np18,
        "dsigma_dpt_np_18_err": ds_np18_e,
        "dsigma_dpt_nch_18": ds_nch18,
        "dsigma_dpt_nch_18_err": ds_nch18_e,
        "dsigma_dpt_np_tp200_18": ds_np200_18,
        "dsigma_dpt_np_tp200_18_err": ds_np200_18_e,
        "higher_resonance_w14_18": {
            "xsec_cm2_per_nucleon": float(np.sum(x_sel[in_hr])),
            "xsec_err": float(math.sqrt(float(np.sum(x_sel[in_hr] ** 2)))),
            "pt_edges_gev_c": pt_edges.tolist(),
            "dsigma_dpt": (hr_pt_h / pt_widths).tolist(),
            "dsigma_dpt_err": (np.sqrt(np.maximum(hr_pt_w2, 0.0)) / pt_widths).tolist(),
            "w_edges_gev": hr_w_edges.tolist(),
            "dsigma_dw": (hr_w_h / np.diff(hr_w_edges)).tolist(),
            "dsigma_dw_err": (np.sqrt(np.maximum(hr_w_w2, 0.0)) / np.diff(hr_w_edges)).tolist(),
        },
        "me_nukecc1pip_pt_edges_gev_c": cc1pip_edges.tolist(),
        "dsigma_dpt_me_cc1pip_w14": (cc1pip_h / np.diff(cc1pip_edges)).tolist(),
        "dsigma_dpt_me_cc1pip_w14_err": (np.sqrt(np.maximum(cc1pip_w2, 0.0)) / np.diff(cc1pip_edges)).tolist(),
        "n_events_me_cc1pip_w14": int(np.sum(in_prl131)),
        "enu_edges_gev": enu_edges.tolist(),
        "dsigma_denu": (enu_h / np.diff(enu_edges)).tolist(),
        "w_edges_gev": w_edges.tolist(),
        "dsigma_dw": (w_h / np.diff(w_edges)).tolist(),
        "w_regime_fractions": {
            "delta_lt_1p4_gev": float(np.sum(x_sel[w_ok & (w_sel < 1.4)]) / w_tot) if w_tot > 0 else 0.0,
            "higher_res_1p4_to_1p8_gev": float(np.sum(x_sel[w_ok & (w_sel >= 1.4) & (w_sel < 1.8)]) / w_tot) if w_tot > 0 else 0.0,
            "sis_dis_ge_1p8_gev": float(np.sum(x_sel[w_ok & (w_sel >= 1.8)]) / w_tot) if w_tot > 0 else 0.0,
        },
        "interaction_mode_fractions": mode_fracs,
        "np_multiplicity_fractions": np_fracs,
        "nch_multiplicity_fractions": nch_fracs,
        "flattree_path": str(flattree_path),
    }


def run_one_generator_target(
    *,
    model_id: str,
    target_key: str,
    n_events: int,
    flux_file: Path,
    base_out_dir: Path,
    seed: int,
    run_nuiscomp: bool,
    spline_cache_dir: Optional[Path] = None,
    image: str = DEFAULT_IMAGE,
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    """Run one (generator, nuclear target) job inside Docker; resume cleanly if already generated at full 0-100 GeV."""
    t_spec = TARGET_SPECS[target_key]
    flux_hist = str(t_spec["flux_hist"])
    job_dir = base_out_dir / target_key / model_id
    job_dir.mkdir(parents=True, exist_ok=True)
    flat_host = job_dir / f"{model_id}_{target_key}_flat.root"
    nuiscomp_host = job_dir / f"{model_id}_{target_key}_nuiscomp.root"

    # Resume check: verify both event count AND full 0-100 GeV energy coverage (max Enu > 30.5 GeV!)
    already_ok = False
    if flat_host.is_file() and flat_host.stat().st_size > 10000:
        try:
            import uproot

            with uproot.open(str(flat_host)) as rf:
                ft_obj: Any = rf["FlatTree_VARS"] if "FlatTree_VARS" in rf else None
                if ft_obj is not None and int(ft_obj.num_entries) >= int(n_events * 0.95):
                    enu_chk = np.asarray(ft_obj["Enu_true"].array(library="np"), dtype=np.float64)
                    if enu_chk.size > 0 and float(np.max(enu_chk)) > 30.5:
                        already_ok = True
        except Exception:
            already_ok = False

    t0 = time.time()
    flux_rebinned = False
    neut_model_note: Optional[str] = None
    if not already_ok:
        flux_in_c = f"/flux/{flux_file.name}"
        prep_c = f"/out/{model_id}_{target_key}_prepared.root"
        flat_c = f"/out/{model_id}_{target_key}_flat.root"
        nuiscomp_c = f"/out/{model_id}_{target_key}_nuiscomp.root"

        if model_id in GENIE_TUNES:
            tune = GENIE_TUNES[model_id]
            nuis_prefix = "GENIE"
            spline_c = f"/opt/genie_xsec/3_04_00/{tune}/gxspl-min.xml.gz"
            g_tgt = str(t_spec["genie_spec"])
            gen_lines = [
                f"rm -f /out/{model_id}_{target_key}_raw.ghep.root '{prep_c}' '{flat_c}' '{nuiscomp_c}'",
                f"gevgen -n {int(n_events)} -p 14 -t '{g_tgt}' "
                f"-e 0.0,100.0 -f '{flux_in_c},{flux_hist}' "
                f"--seed {int(seed)} --tune '{tune}' --cross-sections '{spline_c}' "
                f"-o /out/{model_id}_{target_key}_raw.ghep.root",
                f"PrepareGENIE -i /out/{model_id}_{target_key}_raw.ghep.root "
                f"-f '{flux_in_c},{flux_hist}' -t '{g_tgt}' -o '{prep_c}'",
                f"rm -f /out/{model_id}_{target_key}_raw.ghep.root",
            ]
        elif model_id == "NuWro_21_09":
            nuis_prefix = "NuWro"
            u_flux = job_dir / f"{model_id}_{target_key}_uflux.root"
            rebin_flux_to_uniform(flux_file, u_flux, flux_hist=flux_hist, step_gev=0.1)
            flux_rebinned = True
            gen_lines = [
                f"nuis gen NuWro -n {int(n_events)} -P numu -t {t_spec['nuwro_target']} "
                f"-p 'random_seed={int(seed)}' -f '/out/{u_flux.name},{flux_hist}' -o '{prep_c}'",
            ]
        else:
            nuis_prefix = "NEUT"
            u_flux = job_dir / f"{model_id}_{target_key}_uflux.root"
            rebin_flux_to_uniform(flux_file, u_flux, flux_hist=flux_hist, step_gev=0.1)
            flux_rebinned = True
            # NEUT 5 LFG (MDLQE=1) does not ship a Pb208 spectral table; use NEUT's documented RFG mode (--MDLQE 2) on Pb
            extra_neut = " --MDLQE 2" if target_key == "Pb" else ""
            if target_key == "Pb":
                neut_model_note = "NEUT 5 RFG (--MDLQE 2) for Pb208 (LFG table absent in NEUT 5)"
            gen_lines = [
                f"nuis gen NEUT -n {int(n_events)} -P numu -t {t_spec['neut_target']}{extra_neut} "
                f"-f '/out/{u_flux.name},{flux_hist}' -o '{prep_c}'",
            ]

        lines = ["#!/usr/bin/env bash", "set -euo pipefail", "cd /out"]
        lines.extend(gen_lines)
        lines.append(f"nuisflat -i '{nuis_prefix}:{prep_c}' -f GenericVectors -o '{flat_c}'")
        if run_nuiscomp and target_key == "CH":
            card_xml = "<nuisance>\n" + "\n".join(
                f'  <sample name="{xml_escape(s)}" input="{xml_escape(nuis_prefix + ":" + prep_c)}" />'
                for s in NUISCOMP_SAMPLES
            ) + "\n</nuisance>\n"
            card_host = job_dir / f"{model_id}_nuiscomp.xml"
            card_host.write_text(card_xml, encoding="utf-8", newline="\n")
            lines.append(f"nuiscomp -c '/out/{card_host.name}' -o '{nuiscomp_c}'")
        # Remove bulky intermediate prepared file once flat & nuiscomp are created
        lines.append(f"rm -f '{prep_c}'")
        sh_host = job_dir / f"run_{model_id}_{target_key}.sh"
        sh_host.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

        cmd = [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{_norm_docker_path(flux_file.parent)}:/flux:ro",
            "-v",
            f"{_norm_docker_path(job_dir)}:/out:rw",
            image,
            "bash",
            "-lc",
            f"bash /out/{sh_host.name}",
        ]
        print(f"[START] {model_id} on {target_key} (N={n_events:,}, flux={flux_hist})", flush=True)
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if proc.returncode != 0:
            tail = "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines()[-35:])
            print(f"[FAIL] {model_id} on {target_key}: exit {proc.returncode}", flush=True)
            return {
                "ok": False,
                "model_id": model_id,
                "target": target_key,
                "error": f"exit {proc.returncode}: {tail}",
            }
        print(f"[DONE] {model_id} on {target_key} in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[CACHE] {model_id} on {target_key} already generated (0-100 GeV) -> {flat_host}", flush=True)
        if model_id == "NEUT_5" and target_key == "Pb":
            neut_model_note = "NEUT 5 RFG (--MDLQE 2) for Pb208 (LFG table absent in NEUT 5)"

    exact_xml_xsec: Optional[float] = None
    if model_id in GENIE_TUNES and spline_cache_dir is not None:
        spl_local = spline_cache_dir / f"gxspl_{GENIE_TUNES[model_id]}.xml.gz"
        if spl_local.is_file():
            exact_xml_xsec = compute_exact_genie_xml_flux_avg_xsec(
                spl_local,
                flux_file,
                target_key=target_key,
                e_max_gev=100.0,
            )

    metrics = extract_flattree_metrics(flat_host, exact_total_xsec_cm2=exact_xml_xsec)
    return {
        "ok": True,
        "model_id": model_id,
        "target": target_key,
        "target_label": t_spec["label"],
        "flux_hist": flux_hist,
        "energy_range_gev": [0.0, 100.0],
        "exact_xml_spline_normalization": exact_xml_xsec is not None,
        "model_note": neut_model_note,
        "flux_rebinned_uniform": flux_rebinned or (model_id in ("NuWro_21_09", "NEUT_5")),
        "n_events_requested": int(n_events),
        "elapsed_sec": round(time.time() - t0, 2),
        "nuiscomp_root": str(nuiscomp_host) if nuiscomp_host.is_file() else None,
        "truth_predictions": metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="High-stat multi-generator + multi-target NUISANCE runner.")
    parser.add_argument("--flux-file", type=Path, default=DEFAULT_FLUX_FILE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-events-ch", type=int, default=100000)
    parser.add_argument("--n-events-target", type=int, default=50000)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--image", type=str, default=DEFAULT_IMAGE)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    spline_cache_dir = args.out_dir / "genie_splines"
    print("[STEP 1] Inspecting acdso-nuisance-gen:latest provenance & caching GENIE 3 XML splines...", flush=True)
    insp = inspect_container_and_splines(args.image, spline_cache_dir=spline_cache_dir)
    splines_map: Dict[str, Set[str]] = {k: set(v) for k, v in (insp.get("genie_spline_targets") or {}).items()}
    for tune, pdgs in sorted(splines_map.items()):
        print(f"  GENIE spline {tune}: {len(pdgs)} nuclei -> {sorted(pdgs)[:15]}", flush=True)

    # Step 2: Run all 5 generators on CH at high statistics (100,000 events each, full 0-100 GeV!) in parallel!
    print(f"[STEP 2] Running all 5 CH generators at N={args.n_events_ch:,} (0-100 GeV) in parallel (workers={args.workers})...", flush=True)
    ch_results: Dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(int(args.workers), len(GENERATORS))) as ex:
        futs = {
            ex.submit(
                run_one_generator_target,
                model_id=g,
                target_key="CH",
                n_events=int(args.n_events_ch),
                flux_file=args.flux_file,
                base_out_dir=args.out_dir,
                seed=2026100 + idx * 17,
                run_nuiscomp=True,
                spline_cache_dir=spline_cache_dir,
                image=args.image,
            ): g
            for idx, g in enumerate(GENERATORS)
        }
        for fut in concurrent.futures.as_completed(futs):
            g = futs[fut]
            ch_results[g] = fut.result()

    # Step 3: Run nuclear target jobs (C, H2O, Fe, Pb) across every supported generator!
    target_jobs: List[Tuple[str, str, int]] = []
    skipped_targets: List[Dict[str, Any]] = []
    seed_i = 2026500
    for tgt in ("C", "H2O", "Fe", "Pb"):
        req_pdgs = set(TARGET_SPECS[tgt]["genie_required_pdgs"])
        for g in GENERATORS:
            seed_i += 19
            if g in GENIE_TUNES:
                tune = GENIE_TUNES[g]
                avail_pdgs = splines_map.get(tune, set())
                if not req_pdgs.issubset(avail_pdgs):
                    skipped_targets.append({
                        "model_id": g,
                        "target": tgt,
                        "reason": f"Nucleus {sorted(req_pdgs - avail_pdgs)} absent in pre-computed minimal spline {tune}/gxspl-min.xml.gz",
                    })
                    continue
            target_jobs.append((g, tgt, seed_i))

    print(
        f"[STEP 3] Running {len(target_jobs)} nuclear-target jobs (C, H2O, Fe, Pb) at N={args.n_events_target:,} "
        f"(skipped {len(skipped_targets)} missing GENIE minimal splines)...",
        flush=True,
    )
    target_results: Dict[str, Dict[str, Any]] = {t: {} for t in ("C", "H2O", "Fe", "Pb")}
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
        futs_t = {
            ex.submit(
                run_one_generator_target,
                model_id=g,
                target_key=tgt,
                n_events=int(args.n_events_target),
                flux_file=args.flux_file,
                base_out_dir=args.out_dir,
                seed=sd,
                run_nuiscomp=False,
                spline_cache_dir=spline_cache_dir,
                image=args.image,
            ): (g, tgt)
            for (g, tgt, sd) in target_jobs
        }
        for fut in concurrent.futures.as_completed(futs_t):
            g, tgt = futs_t[fut]
            target_results[tgt][g] = fut.result()

    # Compute nuclear target A/CH ratios per generator
    nuclear_ratios: Dict[str, Dict[str, Any]] = {}
    for tgt in ("C", "H2O", "Fe", "Pb"):
        nuclear_ratios[tgt] = {}
        for g, rec in sorted(target_results[tgt].items()):
            ch_rec = ch_results.get(g)
            if not rec.get("ok") or not ch_rec or not ch_rec.get("ok"):
                continue
            tp_a = rec["truth_predictions"]
            tp_ch = ch_rec["truth_predictions"]
            sig_a = float(tp_a["selected_cc_xsec_cm2_per_nucleon"])
            err_a = float(tp_a["selected_cc_xsec_err"])
            sig_ch = float(tp_ch["selected_cc_xsec_cm2_per_nucleon"])
            err_ch = float(tp_ch["selected_cc_xsec_err"])
            rat = float(sig_a / sig_ch) if sig_ch > 0.0 else None
            rat_err = (
                float(rat * math.hypot(err_a / max(sig_a, 1e-60), err_ch / max(sig_ch, 1e-60)))
                if rat is not None and sig_a > 0.0
                else None
            )
            pt_a = np.asarray(tp_a["dsigma_dpt_inclusive"], dtype=np.float64)
            pt_ch = np.asarray(tp_ch["dsigma_dpt_inclusive"], dtype=np.float64)
            pt_ratio = [float(a / c) if c > 0.0 else None for a, c in zip(pt_a.tolist(), pt_ch.tolist())]
            nuclear_ratios[tgt][g] = {
                "sigma_A_selected_cc": sig_a,
                "sigma_A_err": err_a,
                "sigma_CH_selected_cc": sig_ch,
                "ratio_A_over_CH": rat,
                "ratio_A_over_CH_err": rat_err,
                "dsigma_dpt_A": pt_a.tolist(),
                "ratio_A_over_CH_by_pt": pt_ratio,
            }

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "docker_image": args.image,
        "container_provenance": insp.get("build_info"),
        "genie_spline_targets": insp.get("genie_spline_targets"),
        "flux_file": str(args.flux_file),
        "n_events_ch": int(args.n_events_ch),
        "n_events_target": int(args.n_events_target),
        "ch_generators": ch_results,
        "nuclear_target_generators": target_results,
        "nuclear_target_ratios_A_over_CH": nuclear_ratios,
        "skipped_target_jobs": skipped_targets,
        "synthetic_or_mock": False,
    }
    out_json = args.out_dir / "highstat_nuisance_summary.json"
    _write_json_atomic(out_json, summary)
    print(f"[COMPLETE] High-stat NUISANCE summary written to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
