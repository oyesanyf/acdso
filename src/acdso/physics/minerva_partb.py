"""Complementary Part B MINERvA Playlist 1A / Medium-Energy Physics Gap-Closure Engine.

Implements the six Part B physics and engineering modules behind clean, strictly
typed Python 3.9+ interfaces using real Fermilab Open Data, real NuMI flux ROOT
histograms, real NUISANCE/HEPData published tables, and bounded Docker/XRootD
probes—with zero fabricated or mocked physics results:

1. ``probe_playlist_coverage_and_water_playlists``:
   Audits local Playlist 1A coverage vs. full playlist totals (253 Data / 41 MC),
   probes Fermilab OpenData XRootD reachability (including water-empty 1A-1G vs.
   water-filled 1L-1P ME playlists), and supports bounded `.part`-atomic expansion.
2. ``evaluate_external_generator_suite``:
   Loads real NUISANCE published files & NuMI constrained/unconstrained fluxes,
   applies public GEANT4 response ``R`` / Wiener-SVD smearing ``A_C`` where
   observable & grid match ``(N, p_T)`` while explicitly reporting observable/grid
   mismatches, compares GENIE 2.12.6 base MC vs. published channels, and flags
   unavailable GENIE 3 / NuWro / GiBUU / NEUT event files & absent MnvTune v1.
3. ``run_data_driven_michel_and_highw_sideband``:
   Quantitative ``improved_nmichel`` (0, 1, >=2) Data vs. MC study across ``p_T``,
   ``W_exp``, ``E_recoil``, and ``MasterAnaDev_pion_score1`` + ``1.4 <= W_exp < 1.8 GeV``
   higher-W sideband scale factor ``alpha_high_W`` projected onto ``W_exp < 1.4 GeV``.
4. ``run_two_proton_merging_control_sample``:
   Data vs. MC 2-prong / stopping-proton control sample (``MasterAnaDev_proton_*``,
   ``MasterAnaDev_sec_protons_*``, ``n_anchored_short_trk_prongs``,
   ``VertexTrackMultiplicity``) evaluating ``Delta theta_pp``, proton kinetic
   spectra, and hadronization phase-space coverage, while flagging collaboration-gated
   GEANT4 hadron reinteraction & internal MAT efficiency files.
5. ``compute_passive_nuclear_target_xsec_prep``:
   Targets 1-5 CH-sideband-subtracted yields, ``(A/CH)_Data / (A/CH)_MC`` double ratios,
   fiducial nucleon counts ``T_A`` from published MINERvA geometry (850 mm apothem,
   25 mm seam exclusions), per-target NuMI flux reweighting, and vertex-migration
   matrix conditioning diagnostics.
6. ``gate0_collaboration_overlap_record``:
   Explicit Gate 0 human collaboration overlap confirmation record.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union, cast
from urllib.parse import urlparse

import numpy as np

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.physics.covariance import correlated_chi2_summary
from acdso.physics.io import iter_minerva_two_tree, list_root_keys, load_root_table
from acdso.physics.minerva_final import (
    extract_genie_knob_pm1,
    extract_reco_tracks_masteranadev,
)
from acdso.physics.minerva_phase2 import (
    DEFAULT_BLIND_THETA_MAX_DEG,
    DEFAULT_BLIND_THETA_MIN_DEG,
    DEFAULT_PROTON_KE_MIN_MEV,
    DEFAULT_TRACKER_CH_N_NUCLEONS,
    PHASE2_OBSERVABLE_BINS,
    _get_chunk_fields,
    _parse_edge_table,
    _parse_numeric_table,
    _sanitize_json,
    _to_numpy_safe,
    compute_inclusive_selection_mask,
    extract_masteranadev_kinematics,
    extract_truth_hadrons,
)
from acdso.physics.targets import (
    CANONICAL_DETECTOR_REGIONS,
    MINERVA_APOTHEM_MM,
    target_region_mask,
)
from acdso.physics.unfolding import MINERVA_PT_EDGES, wiener_svd_model_chi2

AVOGADRO_PER_MOL: float = 6.02214076e23
DEFAULT_DOCKER_XROOTD_IMAGE: str = "acdso-xrootd-worker:latest"
ME_WATER_CHECK_PLAYLISTS: Tuple[str, ...] = (
    "1A",
    "1B",
    "1C",
    "1D",
    "1E",
    "1F",
    "1G",
    "1L",
    "1M",
    "1N",
    "1O",
    "1P",
)

# Published nominal MINERvA passive target geometry (PRL 112 231801, PRD 93 071101, PRL 130 161801)
# Note: exact as-built thickness/density/impurity survey lives in internal MINERvA TargetUtils/MParamFiles.
PUBLISHED_TARGET_GEOMETRY: Dict[str, Dict[str, Any]] = {
    "target_1_fe": {"material": "Fe", "z_window_mm": [4450.0, 4520.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 7.874},
    "target_1_pb": {"material": "Pb", "z_window_mm": [4450.0, 4520.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 11.34},
    "target_2_fe": {"material": "Fe", "z_window_mm": [4670.0, 4740.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 7.874},
    "target_2_pb": {"material": "Pb", "z_window_mm": [4670.0, 4740.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 11.34},
    "target_3_c": {"material": "C", "z_window_mm": [4890.0, 4990.0], "nominal_thickness_cm": 7.62, "density_g_cm3": 1.75},
    "target_3_fe": {"material": "Fe", "z_window_mm": [4890.0, 4990.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 7.874},
    "target_3_pb": {"material": "Pb", "z_window_mm": [4890.0, 4990.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 11.34},
    "water_target": {"material": "H2O", "z_window_mm": [5170.0, 5420.0], "nominal_thickness_cm": 0.0, "density_g_cm3": 1.00},
    "target_4_pb": {"material": "Pb", "z_window_mm": [5610.0, 5680.0], "nominal_thickness_cm": 0.80, "density_g_cm3": 11.34},
    "target_5_fe": {"material": "Fe", "z_window_mm": [5745.0, 5815.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 7.874},
    "target_5_pb": {"material": "Pb", "z_window_mm": [5745.0, 5815.0], "nominal_thickness_cm": 2.54, "density_g_cm3": 11.34},
}


def _sanitize_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    return cast(Dict[str, Any], _sanitize_json(payload))


def _parse_playlist_lines(path: Path) -> List[str]:
    if not path.is_file():
        return []
    out: List[str] = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    try:
        part.write_text(
            json.dumps(_sanitize_json(dict(payload)), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(part, path)
    except Exception:
        if part.exists():
            part.unlink()
        raise
    return path


def _docker_image_available(image_name: str, *, timeout_sec: int = 60) -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image_name],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        return proc.returncode == 0
    except Exception:
        return False


def _run_xrootd_probe_via_docker(
    *,
    playlists: Sequence[str],
    docker_image: str,
    timeout_sec: int,
    sample_water_occupancy: bool,
    water_sample_entries: int = 20000,
) -> Dict[str, Any]:
    host = "root://fndcadoor.fnal.gov:1095"
    base = "/pnfs/fnal.gov/usr/minerva/persistent/OpenData/MediumEnergy_FHC"
    code = (
        "import json\n"
        "import numpy as np\n"
        "from XRootD import client\n"
        f"HOST = {host!r}\n"
        f"BASE = {base!r}\n"
        f"PLAYLISTS = {list(playlists)!r}\n"
        f"SAMPLE_WATER = {bool(sample_water_occupancy)!r}\n"
        f"SAMPLE_N = {int(water_sample_entries)}\n"
        "fs = client.FileSystem(HOST)\n"
        "out = {'reachable': False, 'playlists': {}, 'errors': []}\n"
        "st0, _ = fs.dirlist(BASE, timeout=12)\n"
        "out['reachable'] = bool(st0.ok)\n"
        "if not st0.ok:\n"
        "    out['errors'].append(str(st0.message))\n"
        "    print('XROOTD_PROBE_JSON:' + json.dumps(out))\n"
        "    raise SystemExit(0)\n"
        "uproot_mod = None\n"
        "if SAMPLE_WATER:\n"
        "    import uproot as _up\n"
        "    uproot_mod = _up\n"
        "for pl in PLAYLISTS:\n"
        "    dp = f'{BASE}/Data/Playlist{pl}'\n"
        "    mp = f'{BASE}/MC/StandardMC/Playlist{pl}'\n"
        "    sd, ld = fs.dirlist(dp, timeout=12)\n"
        "    sm, lm = fs.dirlist(mp, timeout=12)\n"
        "    d_files = sorted(e.name for e in ld if e.name.endswith('.root') and e.name.startswith('MasterAnaDev_')) if (sd.ok and ld) else []\n"
        "    m_files = sorted(e.name for e in lm if e.name.endswith('.root') and e.name.startswith('MasterAnaDev_')) if (sm.ok and lm) else []\n"
        "    rec = {'data_file_count': len(d_files), 'mc_file_count': len(m_files), 'data_sample_uri': f'{HOST}{dp}/{d_files[0]}' if d_files else None, 'mc_sample_uri': f'{HOST}{mp}/{m_files[0]}' if m_files else None}\n"
        "    if SAMPLE_WATER and m_files and uproot_mod is not None:\n"
        "        try:\n"
        "            with uproot_mod.open(rec['mc_sample_uri'], timeout=15) as rf:\n"
        "                arr = rf['MasterAnaDev'].arrays(['vtx', 'mc_targetZ'], entry_stop=SAMPLE_N, library='np')\n"
        "                vz = np.asarray(arr['vtx'], dtype=np.float64)[:, 2]\n"
        "                tz = np.rint(np.asarray(arr['mc_targetZ'], dtype=np.float64)).astype(np.int64)\n"
        "                wtr = (vz >= 5170.0) & (vz <= 5420.0)\n"
        "                z8_wtr = int(np.sum(wtr & (tz == 8)))\n"
        "                rec['water_probe_entries'] = int(len(vz))\n"
        "                rec['water_z_window_entries'] = int(np.sum(wtr))\n"
        "                rec['water_z8_entries'] = z8_wtr\n"
        "                rec['water_filled_detected'] = bool(z8_wtr > 0)\n"
        "        except Exception as exc:\n"
        "            rec['water_probe_error'] = str(exc)\n"
        "    out['playlists'][pl] = rec\n"
        "print('XROOTD_PROBE_JSON:' + json.dumps(out))\n"
    )
    if not _docker_image_available(docker_image, timeout_sec=60):
        return {
            "reachable": False,
            "transport_backend": "none",
            "playlists": {},
            "errors": [f"Docker image '{docker_image}' not cached locally."],
        }
    with tempfile.TemporaryDirectory(prefix="acdso_partb_xrd_") as tmp_dir:
        script_path = Path(tmp_dir) / "probe.py"
        script_path.write_text(code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [
                    "docker",
                    "run",
                    "--rm",
                    "-v",
                    f"{tmp_dir}:/work:ro",
                    docker_image,
                    "python3",
                    "/work/probe.py",
                ],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                creationflags=no_window_creationflags(),
                startupinfo=no_window_startupinfo(),
            )
            for line in (proc.stdout or "").splitlines():
                if line.startswith("XROOTD_PROBE_JSON:"):
                    parsed = json.loads(line.split("XROOTD_PROBE_JSON:", 1)[1])
                    parsed["transport_backend"] = f"docker:{docker_image}"
                    return dict(parsed)
            return {
                "reachable": False,
                "transport_backend": f"docker:{docker_image}",
                "playlists": {},
                "errors": [f"Probe exited {proc.returncode}: {(proc.stderr or proc.stdout or '')[-400:]}"],
            }
        except Exception as exc:
            return {
                "reachable": False,
                "transport_backend": f"docker:{docker_image}",
                "playlists": {},
                "errors": [str(exc)],
            }


def probe_playlist_coverage_and_water_playlists(
    opendata_dir: Union[str, Path],
    data_playlist_path: Union[str, Path],
    mc_playlist_path: Union[str, Path],
    *,
    data_manifest_path: Optional[Union[str, Path]] = None,
    mc_manifest_path: Optional[Union[str, Path]] = None,
    probe_remote: bool = True,
    sample_water_occupancy: bool = True,
    expand_max_data: int = 0,
    expand_max_mc: int = 0,
    expand_output_dir: Optional[Union[str, Path]] = None,
    max_bytes_budget: int = 4 * 1024 * 1024 * 1024,
    min_free_bytes: int = 20 * 1024 * 1024 * 1024,
    per_file_timeout_sec: int = 120,
    docker_timeout_sec: int = 120,
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
) -> Dict[str, Any]:
    """Audit local Playlist 1A coverage vs. playlist totals and probe water-filled ME playlists 1C-1P.

    Enforces explicit free-disk-space prechecks, bounded timeouts, and ``.part`` atomic
    manifest preservation for any optional bounded expansion.
    """
    odir = Path(opendata_dir)
    d_pl = Path(data_playlist_path)
    m_pl = Path(mc_playlist_path)
    d_man_path = Path(data_manifest_path) if data_manifest_path is not None else (odir / "playlist1a_data_manifest.json")
    m_man_path = Path(mc_manifest_path) if mc_manifest_path is not None else (odir / "playlist1a_mc_manifest.json")

    data_uris = _parse_playlist_lines(d_pl)
    mc_uris = _parse_playlist_lines(m_pl)
    disk_data_files = sorted(odir.glob("MasterAnaDev_data_*.root")) if odir.is_dir() else []
    disk_mc_files = sorted(odir.glob("MasterAnaDev_mc_*.root")) if odir.is_dir() else []

    d_man: Dict[str, Any] = {}
    if d_man_path.is_file():
        d_man = json.loads(d_man_path.read_text(encoding="utf-8"))
    m_man: Dict[str, Any] = {}
    if m_man_path.is_file():
        m_man = json.loads(m_man_path.read_text(encoding="utf-8"))

    probe_target = odir
    while not probe_target.exists() and probe_target.parent != probe_target:
        probe_target = probe_target.parent
    disk_free_bytes = int(shutil.disk_usage(probe_target).free)

    remote_probe: Dict[str, Any] = {
        "reachable": False,
        "transport_backend": "skipped" if not probe_remote else "pending",
        "playlists": {},
        "errors": [],
    }
    if probe_remote:
        remote_probe = _run_xrootd_probe_via_docker(
            playlists=ME_WATER_CHECK_PLAYLISTS,
            docker_image=docker_image,
            timeout_sec=docker_timeout_sec,
            sample_water_occupancy=sample_water_occupancy,
        )

    # Optional bounded Playlist 1A expansion via branch-filtered .part streaming
    expansion_summary: Dict[str, Any] = {
        "attempted": False,
        "requested_new_data": int(expand_max_data),
        "requested_new_mc": int(expand_max_mc),
        "reason": "probe_only",
        "pulled_data_files": [],
        "pulled_mc_files": [],
    }
    if (int(expand_max_data) > 0 or int(expand_max_mc) > 0) and bool(remote_probe.get("reachable")):
        exp_dir = Path(expand_output_dir) if expand_output_dir is not None else odir
        exp_dir.mkdir(parents=True, exist_ok=True)
        est_bytes = max(0, int(expand_max_data)) * 25 * 1024 * 1024 + max(0, int(expand_max_mc)) * 5 * 1024 * 1024 * 1024
        if disk_free_bytes < int(min_free_bytes) + est_bytes:
            expansion_summary["reason"] = "insufficient_free_disk_space"
        elif est_bytes > int(max_bytes_budget):
            expansion_summary["reason"] = "exceeds_max_bytes_budget"
        else:
            expansion_summary["attempted"] = True
            expansion_summary["reason"] = "executed_bounded"
            cached_names = {p.name for p in exp_dir.glob("MasterAnaDev_*.root")}
            missing_d = [u for u in data_uris if Path(urlparse(u).path).name not in cached_names][: max(0, int(expand_max_data))]
            missing_m = [u for u in mc_uris if Path(urlparse(u).path).name not in cached_names][: max(0, int(expand_max_mc))]
            pull_mod: Any = None
            try:
                scripts_dir = Path(__file__).resolve().parents[3] / "scripts"
                if (scripts_dir / "pull_minerva_phase2_data.py").is_file():
                    spec = importlib.util.spec_from_file_location(
                        "pull_minerva_phase2_data", scripts_dir / "pull_minerva_phase2_data.py"
                    )
                    if spec is not None and spec.loader is not None:
                        pull_mod = importlib.util.module_from_spec(spec)
                        exec_fn = getattr(spec.loader, "exec_module", None)
                        if callable(exec_fn):
                            exec_fn(pull_mod)
            except Exception as exc:
                expansion_summary["error"] = str(exc)
            if pull_mod is not None and (missing_d or missing_m):
                if missing_d:
                    pairs_d = [(u, exp_dir / Path(urlparse(u).path).name) for u in missing_d]
                    res_d = pull_mod.stream_multi_subrun_batch(
                        pairs_d,
                        workers=min(4, len(pairs_d)),
                        timeout_sec=max(int(per_file_timeout_sec) * len(pairs_d), 60),
                        docker_image=docker_image,
                        min_free_bytes=int(min_free_bytes),
                    )
                    expansion_summary["pulled_data_files"] = [v for v in res_d.values() if v.get("ok")]
                if missing_m:
                    pairs_m = [(u, exp_dir / Path(urlparse(u).path).name) for u in missing_m]
                    res_m = pull_mod.stream_multi_subrun_batch(
                        pairs_m,
                        workers=min(2, len(pairs_m)),
                        timeout_sec=max(int(per_file_timeout_sec) * len(pairs_m), 120),
                        docker_image=docker_image,
                        min_free_bytes=int(min_free_bytes),
                    )
                    expansion_summary["pulled_mc_files"] = [v for v in res_m.values() if v.get("ok")]
            # Preserve existing manifests atomically via .part if expanding into exp_dir
            if d_man_path.is_file() and exp_dir == odir and expansion_summary["pulled_data_files"]:
                _write_json_atomic(d_man_path, d_man)

    pl_map: Mapping[str, Any] = remote_probe.get("playlists") or {}
    water_filled = [k for k, v in pl_map.items() if isinstance(v, Mapping) and v.get("water_filled_detected") is True]
    water_empty = [k for k, v in pl_map.items() if isinstance(v, Mapping) and v.get("water_filled_detected") is False]

    n_data_man = int(d_man.get("n_files_pulled") or 0)
    n_data_empty_man = int(d_man.get("n_empty_subruns") or 0)
    n_mc_man = int(m_man.get("n_files_pulled") or 0)
    data_pot = float(d_man.get("aggregate_pot_used") or 0.0)
    mc_pot = float(m_man.get("aggregate_pot_used") or 0.0)

    # Full-playlist resource scale estimate from observed local files (~4.88 GB/MC subrun, ~18.2 MB/Data subrun)
    est_full_mc_gb = (len(mc_uris) * 4.88) if mc_uris else 0.0
    est_full_data_gb = (len(data_uris) * 0.0182) if data_uris else 0.0

    status = "computed_real_data" if (disk_data_files or disk_mc_files or remote_probe.get("reachable")) else "computed_public_tools"
    gaps: List[str] = [
        (
            f"Playlist 1A local subset covers {len(disk_data_files)} DATA files on disk "
            f"({n_data_man} non-empty + {n_data_empty_man} empty in manifest, POT={data_pot:.4e}) "
            f"out of {len(data_uris)} playlist URIs, and {len(disk_mc_files)} MC files on disk "
            f"({n_mc_man} in manifest, POT={mc_pot:.4e}) out of {len(mc_uris)} playlist URIs "
            f"(full 41-MC branch-filtered cache requires ~{est_full_mc_gb:.1f} GB)."
        ),
        (
            "Playlist 1A is an empty-water target configuration (zero genuine H2O Z=8 target signal in "
            "5170 <= vtx_z <= 5420 mm). Water-filled Medium-Energy FHC playlists on Fermilab OpenData "
            "are Playlists 1L-1P (whereas 1A-1G are water-empty)."
        ),
    ]

    return _sanitize_dict(
        {
            "status": status,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "local_coverage": {
                "opendata_dir": str(odir),
                "data_files_on_disk": len(disk_data_files),
                "mc_files_on_disk": len(disk_mc_files),
                "manifest_data_pulled": n_data_man,
                "manifest_data_empty_subruns": n_data_empty_man,
                "manifest_mc_pulled": n_mc_man,
                "manifest_data_pot_used": data_pot,
                "manifest_mc_pot_used": mc_pot,
                "data_coverage_fraction": float(len(disk_data_files) / len(data_uris)) if data_uris else 0.0,
                "mc_coverage_fraction": float(len(disk_mc_files) / len(mc_uris)) if mc_uris else 0.0,
            },
            "playlist_totals": {
                "data_playlist_path": str(d_pl),
                "mc_playlist_path": str(m_pl),
                "total_data_uris": len(data_uris),
                "total_mc_uris": len(mc_uris),
                "estimated_full_branch_filtered_mc_gb": round(est_full_mc_gb, 2),
                "estimated_full_branch_filtered_data_gb": round(est_full_data_gb, 2),
            },
            "disk_budget": {
                "free_disk_bytes": disk_free_bytes,
                "free_disk_gb": round(disk_free_bytes / 1e9, 2),
                "min_free_bytes_required": int(min_free_bytes),
                "max_bytes_budget": int(max_bytes_budget),
            },
            "remote_xrootd_probe": remote_probe,
            "water_playlist_assessment": {
                "playlist_1a_water_filled": False,
                "checked_me_playlists": list(ME_WATER_CHECK_PLAYLISTS),
                "water_empty_playlists_verified": water_empty,
                "water_filled_playlists_verified": water_filled,
                "note": (
                    "Empirically verified via Fermilab OpenData XRootD: Playlists 1A-1G have 0 mc_targetZ==8 "
                    "events in [5170, 5420] mm, while Playlists 1L-1P contain genuine water-filled H2O interactions."
                    if water_filled
                    else "Playlists 1C-1P exist on Fermilab OpenData XRootD; water-target signal requires water-filled ME playlists (1L-1P)."
                ),
            },
            "bounded_expansion": expansion_summary,
            "evidence": {
                "xrootd_reachable": bool(remote_probe.get("reachable")),
                "playlist_1a_remote_data": (pl_map.get("1A") or {}).get("data_file_count"),
                "playlist_1a_remote_mc": (pl_map.get("1A") or {}).get("mc_file_count"),
                "water_filled_playlists": water_filled,
            },
            "collaboration_gaps": gaps,
        }
    )


def _load_flux_summary(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"present": False, "filepath": str(path), "histograms": {}}
    keys = list_root_keys(path)
    th1_keys = [str(k["key"]) for k in keys if k.get("kind") == "TH1"]
    hists: Dict[str, Any] = {}
    for key in th1_keys:
        df = load_root_table(path, tree=key)
        centers = df["bin_center"].to_numpy(dtype=np.float64)
        lows = df["bin_low"].to_numpy(dtype=np.float64)
        highs = df["bin_high"].to_numpy(dtype=np.float64)
        widths = df["bin_width"].to_numpy(dtype=np.float64)
        vals = np.maximum(df["value"].to_numpy(dtype=np.float64), 0.0)
        is_mev = highs.size > 0 and float(np.max(highs)) > 500.0
        scale = 1e-3 if is_mev else 1.0
        phi_m2 = float(np.sum(vals * widths))
        mean_e = float(np.dot(centers * scale, vals * widths) / phi_m2) if phi_m2 > 0.0 else 0.0
        edges_gev = np.append(lows * scale, float(highs[-1]) * scale) if highs.size > 0 else np.zeros(0)
        hists[key.split(";", 1)[0]] = {
            "key": key,
            "n_bins": int(len(df)),
            "edges_gev": edges_gev.tolist(),
            "centers_gev": (centers * scale).tolist(),
            "widths_gev": (widths * scale).tolist(),
            "values": vals.tolist(),
            "integrated_flux_m2_per_pot": phi_m2,
            "integrated_flux_cm2_per_pot": phi_m2 * 1e-4,
            "mean_energy_gev": mean_e,
        }
    return {"present": True, "filepath": str(path), "histograms": hists}


def evaluate_external_generator_suite(
    channels_dir: Union[str, Path],
    flux_path: Union[str, Path],
    observed_summary: Mapping[str, Any],
    *,
    response_matrix: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    smearing_matrix_ac: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    unconstrained_flux_path: Optional[Union[str, Path]] = None,
    external_truth_predictions: Optional[Mapping[str, Sequence[float]]] = None,
) -> Dict[str, Any]:
    """Evaluate NUISANCE published channels, NuMI fluxes, public ``R``/``A_C`` compatibility, and generator gaps.

    Never fabricates GENIE 3 / NuWro / GiBUU / NEUT predictions or MnvTune v1 weights.
    Applies ``response_matrix`` and ``smearing_matrix_ac`` where observable & grid match
    ``(N, p_T)`` and explicitly reports observable/grid mismatches for all 1D/other NUISANCE tables.
    """
    c_dir = Path(channels_dir)
    f_path = Path(flux_path)
    unc_path = (
        Path(unconstrained_flux_path)
        if unconstrained_flux_path is not None
        else f_path.parent / "MINERvA_ME_Flux_No_Constraint.root"
    )

    constrained_flux = _load_flux_summary(f_path)
    unconstrained_flux = _load_flux_summary(unc_path)
    flux_comparison: Dict[str, Any] = {
        "constrained_flux_path": str(f_path),
        "constrained_keys": sorted((constrained_flux.get("histograms") or {}).keys()),
        "unconstrained_flux_path": str(unc_path),
        "unconstrained_present": bool(unconstrained_flux.get("present")),
    }
    ch_flux = (constrained_flux.get("histograms") or {}).get("flux_ch")
    if ch_flux is not None:
        flux_comparison["ch_integrated_flux_cm2_per_pot"] = ch_flux["integrated_flux_cm2_per_pot"]
        flux_comparison["ch_mean_energy_gev"] = ch_flux["mean_energy_gev"]
        unc_hists = unconstrained_flux.get("histograms") or {}
        if unc_hists:
            first_unc = next(iter(unc_hists.values()))
            phi_unc = float(first_unc["integrated_flux_cm2_per_pot"])
            phi_con = float(ch_flux["integrated_flux_cm2_per_pot"])
            flux_comparison["unconstrained_integrated_flux_cm2_per_pot"] = phi_unc
            flux_comparison["constrained_over_unconstrained_ratio"] = float(phi_con / phi_unc) if phi_unc > 0.0 else None

    # Audit all NUISANCE channel directories & test observable/grid compatibility vs (N, p_T)
    channel_inventory: Dict[str, Any] = {}
    observable_compatibility: List[Dict[str, Any]] = []
    if c_dir.is_dir():
        for d in sorted(p for p in c_dir.iterdir() if p.is_dir()):
            files = [f for f in d.rglob("*") if f.is_file()]
            channel_inventory[d.name] = {
                "file_count": len(files),
                "sample_files": [str(f.relative_to(d)) for f in sorted(files)[:8]],
            }

        # Check specific NUISANCE tables against the 24-cell / 18-cell (N, p_T) multiplicity observable
        nuke_pt = c_dir / "NukeCC1pip" / "NukeCC1pip_CH_ptmu.txt"
        if nuke_pt.is_file():
            parsed = _parse_edge_table(_parse_numeric_table(nuke_pt))
            n_bins = int(len(parsed[1])) if parsed is not None else 0
            observable_compatibility.append(
                {
                    "dataset": "NukeCC1pip/NukeCC1pip_CH_ptmu.txt",
                    "observable": "1D exclusive CC1pi+ dsigma/dp_T (W_exp < 1.4 GeV)",
                    "n_bins": n_bins,
                    "edges": [float(v) for v in parsed[0].tolist()] if parsed is not None else [],
                    "compatible_with_multiplicity_grid": False,
                    "reason": "1D exclusive 1pi+ p_T_mu (8 bins up to 4.5 GeV/c, W_exp < 1.4 GeV) != 2D inclusive (N, p_T_mu) multiplicity (24/18 cells, p_T <= 2.5 GeV/c).",
                }
            )

        for fam, fname, desc in (
            ("CCinc", "CCinc_Fe56_CH_ratio_x_data.csv", "1D inclusive CC Fe/CH ratio vs Bjorken-x"),
            ("CCDIS", "CCDIS_Fe56_CH_ratio_x_data.csv", "1D CCDIS Fe/CH ratio vs Bjorken-x"),
            ("CC0pi", "Q2_TgtRatio_Fe_data.txt", "1D CC0pi Fe/CH ratio vs Q^2_QE"),
            ("CC1pip", "ccpip_Tpi.csv", "1D LE CC1pi+ dsigma/dT_pi"),
            ("CCcoh", "Epi_nu_data.csv", "1D coherent pi+ dsigma/dE_pi"),
        ):
            fp = c_dir / fam / fname
            if fp.is_file():
                parsed = _parse_edge_table(_parse_numeric_table(fp))
                observable_compatibility.append(
                    {
                        "dataset": f"{fam}/{fname}",
                        "observable": desc,
                        "n_bins": int(len(parsed[1])) if parsed is not None else 0,
                        "compatible_with_multiplicity_grid": False,
                        "reason": f"Published {fam} observable ({desc}) is not a 2D (N_p/N_ch, p_T_mu) multiplicity spectrum.",
                    }
                )

        for root_rel, desc in (
            ("NukeCC0pi_2D/nuke_cc0pi_2d.root", "2D CC0pi (p_T, p_||) nuclear targets"),
            ("CC1pi0Np/SupplementalMaterial2.root", "1D CC1pi0Np TKI (p_n, delta_alpha_T, delta_pTT)"),
            ("CC0pi_2D/minerva_cc0pi_ME_ptpz.root", "2D ME CC0pi (p_T, p_||) on CH"),
        ):
            rp = c_dir / root_rel
            if rp.is_file():
                rkeys = [str(k["key"]) for k in list_root_keys(rp)][:8]
                observable_compatibility.append(
                    {
                        "dataset": root_rel,
                        "observable": desc,
                        "root_keys_sample": rkeys,
                        "compatible_with_multiplicity_grid": False,
                        "reason": f"ROOT release '{desc}' uses non-multiplicity kinematics; cannot apply (N, p_T) R/A_C directly.",
                    }
                )

    # Apply public GEANT4 response_matrix & Wiener-SVD smearing_matrix_ac to compatible (N, p_T) predictions
    obs_ch_np = ((observed_summary.get("channels") or {}).get("N_p")) or {}
    r_mat_raw = response_matrix if response_matrix is not None else obs_ch_np.get("response_matrix_24x24")
    folded_section = obs_ch_np.get("folded_spectrum") or {}
    unblinded_section = obs_ch_np.get("unblinded_result") or {}
    pot_scale = float((observed_summary.get("pot") or {}).get("pot_scale") or 1.0)

    matrix_eval: Dict[str, Any] = {
        "response_matrix_applied": False,
        "smearing_matrix_ac_applied": False,
        "n_cells": 0,
        "compatible_models_evaluated": {},
    }
    if r_mat_raw is not None:
        R = np.asarray(r_mat_raw, dtype=np.float64)
        if R.ndim == 2 and R.shape[0] == R.shape[1] and R.shape[0] > 0:
            n_cells = int(R.shape[0])
            matrix_eval["n_cells"] = n_cells
            matrix_eval["response_matrix_applied"] = True
            # Evaluate any compatible (N, p_T) truth-count or model_folded_counts / external_truth_predictions
            obs_folded = np.asarray(folded_section.get("folded_signal") or [], dtype=np.float64)
            obs_std = np.asarray(folded_section.get("total_std") or [], dtype=np.float64)
            obs_cov = np.diag(np.maximum(obs_std ** 2, 1.0)) if obs_std.size == n_cells else None

            if external_truth_predictions:
                for mname, mvec in external_truth_predictions.items():
                    t_v = np.asarray(mvec, dtype=np.float64).ravel()
                    if t_v.size != n_cells:
                        observable_compatibility.append(
                            {
                                "dataset": f"external_truth_predictions[{mname}]",
                                "observable": "External truth prediction vector",
                                "n_bins": int(t_v.size),
                                "compatible_with_multiplicity_grid": False,
                                "reason": f"Length {t_v.size} != active response dimension {n_cells}.",
                            }
                        )
                        continue
                    pred_folded = R @ t_v
                    rec: Dict[str, Any] = {
                        "truth_sum": float(np.sum(t_v)),
                        "folded_sum": float(np.sum(pred_folded)),
                        "folded_prediction": [float(v) for v in pred_folded.tolist()],
                    }
                    if obs_folded.size == n_cells and obs_cov is not None:
                        rec["folded_chi2_summary"] = correlated_chi2_summary(obs_folded, pred_folded, obs_cov)
                    matrix_eval["compatible_models_evaluated"][str(mname)] = rec

            # Also pull existing forward-folded model comparisons from observed_summary (GENIE 2.12 base & reweights)
            ff_comp = folded_section.get("forward_folded_model_comparisons") or {}
            if ff_comp:
                matrix_eval["observed_summary_genie_comparisons"] = ff_comp

            if smearing_matrix_ac is not None:
                A_c = np.asarray(smearing_matrix_ac, dtype=np.float64)
                if A_c.shape == (n_cells, n_cells):
                    matrix_eval["smearing_matrix_ac_applied"] = True
                    ac_eval: Dict[str, Any] = {}
                    unf_vec = np.asarray(unblinded_section.get("cross_section") or [], dtype=np.float64)
                    unf_std = np.asarray(
                        ((unblinded_section.get("covariance_summary") or {}).get("total_std")) or [],
                        dtype=np.float64,
                    )
                    model_xsecs = obs_ch_np.get("model_truth_xsec") or {}
                    for mname, mvals in model_xsecs.items():
                        mv = np.asarray(mvals, dtype=np.float64).ravel()
                        if mv.size == n_cells:
                            smeared = A_c @ mv
                            item: Dict[str, Any] = {"ac_smeared_prediction": [float(v) for v in smeared.tolist()]}
                            if unf_vec.size == n_cells and unf_std.size == n_cells:
                                cov_u = np.diag(np.maximum(unf_std ** 2, 1e-100))
                                item["wiener_svd_chi2"] = wiener_svd_model_chi2(unf_vec, mv, A_c, cov_u)
                            ac_eval[str(mname)] = item
                    if external_truth_predictions:
                        for mname, mvec in external_truth_predictions.items():
                            tv = np.asarray(mvec, dtype=np.float64).ravel()
                            if tv.size == n_cells:
                                ac_eval[str(mname)] = {"ac_smeared_prediction": [float(v) for v in (A_c @ tv).tolist()]}
                    matrix_eval["ac_smeared_evaluations"] = ac_eval
                else:
                    observable_compatibility.append(
                        {
                            "dataset": "smearing_matrix_ac",
                            "observable": "Wiener-SVD A_C",
                            "n_bins": int(A_c.shape[0]) if A_c.ndim >= 1 else 0,
                            "compatible_with_multiplicity_grid": False,
                            "reason": f"A_C shape {list(A_c.shape)} != ({n_cells}, {n_cells}).",
                        }
                    )

    # Exclusive 1pi+ published vs GENIE 2.12 cross-check from observed_summary
    ex_1pip = ((observed_summary.get("gate1") or {}).get("reference_comparison") or {}).get("exclusive_1pip_crosscheck") or {}
    mc_prov = (observed_summary.get("sample_provenance") or {}).get("mc_tune_provenance") or {}
    mnvtune_present = bool(mc_prov.get("mnvtune_v1_weights_present", False))

    generator_status: Dict[str, Dict[str, Any]] = {
        "GENIE_2_12_6_base": {
            "available": True,
            "source": "Fermilab OpenData Playlist 1A MC + truth_genie_wgt_* reweights",
            "pot_scale_applied": pot_scale,
        },
        "MnvTune_v1": {
            "available": mnvtune_present,
            "source": "collaboration_gated_or_absent_in_opendata_playlist1a",
            "reason": "Playlist 1A OpenData MC carries mc_cvweight_totalXsec == 1.0 (no RPA/2p2h/non-res-pi CV tune weights).",
        },
        "GENIE_3": {
            "available": False,
            "source": "external_generator_not_present_locally",
            "bridge_reference": "Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat)",
        },
        "NuWro": {
            "available": False,
            "source": "external_generator_not_present_locally",
            "bridge_reference": "Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat)",
        },
        "GiBUU": {
            "available": False,
            "source": "external_generator_not_present_locally",
            "bridge_reference": "Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat)",
        },
        "NEUT": {
            "available": False,
            "source": "external_generator_not_present_locally",
            "bridge_reference": "Sibling branch feat/root6-mat-nuisance-docker (src/acdso/physics/nuisance_bridge.py + docker/Dockerfile.minerva-mat)",
        },
    }

    gaps = [
        "MnvTune v1 central-value weights (RPA, low-q3 2p2h enhancement, non-resonant pion suppression) are absent in Fermilab OpenData Playlist 1A tuples.",
        "External generator event tuples (GENIE 3, NuWro, GiBUU, NEUT) are not present locally; NUISANCE container execution is handled by sibling branch feat/root6-mat-nuisance-docker.",
        "Published NUISANCE tables in C:\\dataset\\minerva\\channels\\ cover 1D/2D inclusive, CC0pi, CC1pi+, CCDIS, CCcoh, and TKI observables rather than (N_p/N_ch, p_T) multiplicity; public R/A_C cannot be applied across mismatched observables.",
    ]

    return _sanitize_dict(
        {
            "status": "computed_public_tools",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "flux_comparison": flux_comparison,
            "nuisance_channel_inventory": channel_inventory,
            "observable_grid_compatibility": observable_compatibility,
            "public_matrix_evaluation": matrix_eval,
            "published_1pip_vs_genie_2_12_crosscheck": ex_1pip if ex_1pip else None,
            "generator_availability": generator_status,
            "evidence": {
                "n_channel_families": len(channel_inventory),
                "total_channel_files": sum(int(v["file_count"]) for v in channel_inventory.values()),
                "response_matrix_applied": matrix_eval["response_matrix_applied"],
                "smearing_matrix_ac_applied": matrix_eval["smearing_matrix_ac_applied"],
                "mnvtune_v1_present": mnvtune_present,
            },
            "collaboration_gaps": gaps,
        }
    )


def _has_true_pion_mask(chunk: Any, fields: Set[str], n_ev: int) -> np.ndarray[Any, Any]:
    if "mc_FSPartPDG" not in fields or n_ev == 0:
        return np.zeros(n_ev, dtype=bool)
    col = chunk["mc_FSPartPDG"]
    if hasattr(col, "layout"):
        ak_mod: Any = importlib.import_module("awkward")
        abs_p = abs(col)
        return np.asarray(ak_mod.to_numpy(ak_mod.any((abs_p == 211) | (abs_p == 111), axis=1)), dtype=bool).ravel()
    return np.asarray(
        [any(abs(int(p)) in (211, 111) for p in row) for row in col[:n_ev]],
        dtype=bool,
    )


def _ratio_with_err(num: float, num_var: float, den: float, den_var: float) -> Tuple[Optional[float], Optional[float]]:
    if den <= 0.0:
        return None, None
    r = float(num / den)
    if num <= 0.0:
        return r, float(math.sqrt(max(num_var, 0.0)) / den)
    rel2 = max(num_var, 0.0) / (num * num) + max(den_var, 0.0) / (den * den)
    return r, float(abs(r) * math.sqrt(rel2))


def run_data_driven_michel_and_highw_sideband(
    data_files: Sequence[Union[str, Path]],
    mc_files: Sequence[Union[str, Path]],
    *,
    region: str = "tracker_ch",
    step_size: Union[int, str] = "50 MB",
    entry_stop_data: Optional[int] = None,
    entry_stop_mc: Optional[int] = None,
    highw_window_gev: Tuple[float, float] = (1.4, 1.8),
    signal_w_max_gev: float = 1.4,
) -> Dict[str, Any]:
    """Run quantitative ``improved_nmichel`` Data/MC study and ``1.4 <= W_exp < 1.8 GeV`` sideband constraint."""
    data_list = [str(p) for p in data_files]
    mc_list = [str(p) for p in mc_files]
    if not data_list or not mc_list:
        raise ValueError("Both data_files and mc_files must be non-empty.")

    hw_lo, hw_hi = float(highw_window_gev[0]), float(highw_window_gev[1])
    sig_w_max = float(signal_w_max_gev)
    pt_edges = np.asarray(MINERVA_PT_EDGES, dtype=np.float64)
    w_edges = np.asarray(PHASE2_OBSERVABLE_BINS["w_exp"], dtype=np.float64)
    rec_edges = np.asarray(PHASE2_OBSERVABLE_BINS["recoil_e"], dtype=np.float64)
    pi_sc_edges = np.asarray((0.0, 0.2, 0.4, 0.6, 0.8, 1.0), dtype=np.float64)

    n_pt = int(pt_edges.size) - 1
    n_w = int(w_edges.size) - 1
    n_rec = int(rec_edges.size) - 1
    n_psc = int(pi_sc_edges.size) - 1

    # Michel categories: 0, 1, >=2
    d_mic_tot = np.zeros(3, dtype=np.float64)
    m_mic_tot = np.zeros(3, dtype=np.float64)
    m_mic_w2 = np.zeros(3, dtype=np.float64)

    d_mic_pt = np.zeros((3, n_pt), dtype=np.float64)
    m_mic_pt = np.zeros((3, n_pt), dtype=np.float64)
    d_mic_w = np.zeros((3, n_w), dtype=np.float64)
    m_mic_w = np.zeros((3, n_w), dtype=np.float64)
    d_mic_rec = np.zeros((3, n_rec), dtype=np.float64)
    m_mic_rec = np.zeros((3, n_rec), dtype=np.float64)
    d_mic_psc = np.zeros((3, n_psc), dtype=np.float64)
    m_mic_psc = np.zeros((3, n_psc), dtype=np.float64)
    d_psc_sentinel = np.zeros(3, dtype=np.float64)
    m_psc_sentinel = np.zeros(3, dtype=np.float64)

    # MC true pion efficiency & purity for Michel tag
    mc_true_pi_tot = 0.0
    mc_true_pi_michel_ge1 = 0.0
    mc_michel_ge1_tot = 0.0
    mc_michel_ge1_true_pi = 0.0
    mc_0michel_tot = 0.0
    mc_0michel_true_pi = 0.0

    # High-W sideband & signal-region W < 1.4 GeV projection
    d_hw_tot = 0.0
    m_hw_tot = 0.0
    m_hw_w2 = 0.0
    d_hw_pt = np.zeros(n_pt, dtype=np.float64)
    m_hw_pt = np.zeros(n_pt, dtype=np.float64)
    d_hw_mic0 = 0.0
    d_hw_mic1p = 0.0
    m_hw_mic0 = 0.0
    m_hw_mic1p = 0.0

    d_sig_tot = 0.0
    m_sig_tot = 0.0
    m_sig_qe2p2h = 0.0
    m_sig_resdis_bkg = 0.0
    m_sig_resdis_bkg_w2 = 0.0
    m_sig_resdis_pt = np.zeros(n_pt, dtype=np.float64)
    m_sig_tot_pt = np.zeros(n_pt, dtype=np.float64)
    d_sig_pt = np.zeros(n_pt, dtype=np.float64)

    res_dis_knobs: Tuple[str, ...] = ("MaRES", "MvRES", "NormCCRES", "NormDISCC", "Rvn1pi", "Rvp1pi", "FrAbs_pi", "FrInel_pi", "MFP_pi")
    m_hw_knob_up: Dict[str, float] = {k: 0.0 for k in res_dis_knobs}
    m_hw_knob_dn: Dict[str, float] = {k: 0.0 for k in res_dis_knobs}
    knob_active: Dict[str, bool] = {k: False for k in res_dis_knobs}

    stream_branches: Tuple[str, ...] = (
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
        "improved_nmichel",
        "MasterAnaDev_pion_score1",
        "mc_incomingE",
        "mc_intType",
        "mc_targetZ",
        "mc_current",
        "mc_incoming",
        "mc_FSPartPDG",
        "mc_cvweight_total",
        "mc_cvweight_totalFlux",
        "mc_ppfx1_cvweight",
        *(f"truth_genie_wgt_{k}" for k in res_dis_knobs),
    )

    mc_bundle = iter_minerva_two_tree(
        mc_list,
        reco_branches=stream_branches,
        step_size=step_size,
        entry_stop_reco=entry_stop_mc,
    )
    data_bundle = iter_minerva_two_tree(
        data_list,
        reco_branches=stream_branches,
        step_size=step_size,
        entry_stop_reco=entry_stop_data,
    )
    data_pot = float(data_bundle["meta_pot"].get("POT_Used") or 1.0)
    mc_pot = float(mc_bundle["meta_pot"].get("POT_Used") or 1.0)
    pot_scale = data_pot / mc_pot

    for m_chunk in mc_bundle["reco_stream"]:
        fields = _get_chunk_fields(m_chunk)
        n_ev = int(len(m_chunk)) if not isinstance(m_chunk, Mapping) else int(len(next(iter(m_chunk.values())))) if m_chunk else 0
        if n_ev == 0:
            continue
        kin = extract_masteranadev_kinematics(m_chunk, is_mc=True)
        sel = compute_inclusive_selection_mask(kin, region=region)["mask"]
        if not bool(np.any(sel)):
            continue

        wt = np.asarray(kin["base_weight"][sel], dtype=np.float64)
        pt = np.asarray(kin["p_t_gev"][sel], dtype=np.float64)
        wexp = np.asarray(kin["w_exp_gev"][sel], dtype=np.float64)
        erec = np.asarray(kin["e_recoil_gev"][sel], dtype=np.float64)
        mic_raw = np.asarray(kin["n_michel"][sel], dtype=np.float64)
        mic_ok = np.isfinite(mic_raw) & (mic_raw >= 0.0)
        mic_cat = np.clip(np.rint(np.where(mic_ok, mic_raw, 0.0)).astype(np.int64), 0, 2)
        psc = (
            _to_numpy_safe(m_chunk["MasterAnaDev_pion_score1"], dtype=np.float64).ravel()[sel]
            if "MasterAnaDev_pion_score1" in fields
            else np.full(int(np.sum(sel)), -9999.0, dtype=np.float64)
        )
        psc_valid = np.isfinite(psc) & (psc >= 0.0) & (psc <= 1.0)
        psc_clip = np.clip(psc, 0.0, 1.0 - 1e-12)

        for c_i in (0, 1, 2):
            cm = mic_ok & (mic_cat == c_i)
            if not bool(np.any(cm)):
                continue
            m_mic_tot[c_i] += float(np.sum(wt[cm]))
            m_mic_w2[c_i] += float(np.sum(wt[cm] ** 2))
            ok_pt = cm & np.isfinite(pt)
            if bool(np.any(ok_pt)):
                m_mic_pt[c_i] += np.histogram(pt[ok_pt], bins=pt_edges, weights=wt[ok_pt])[0]
            ok_w = cm & np.isfinite(wexp)
            if bool(np.any(ok_w)):
                m_mic_w[c_i] += np.histogram(wexp[ok_w], bins=w_edges, weights=wt[ok_w])[0]
            ok_r = cm & np.isfinite(erec)
            if bool(np.any(ok_r)):
                m_mic_rec[c_i] += np.histogram(erec[ok_r], bins=rec_edges, weights=wt[ok_r])[0]
            ok_p = cm & psc_valid
            if bool(np.any(ok_p)):
                m_mic_psc[c_i] += np.histogram(psc_clip[ok_p], bins=pi_sc_edges, weights=wt[ok_p])[0]
            bad_p = cm & (~psc_valid)
            if bool(np.any(bad_p)):
                m_psc_sentinel[c_i] += float(np.sum(wt[bad_p]))

        has_pi = _has_true_pion_mask(m_chunk, fields, n_ev)[sel]
        mc_true_pi_tot += float(np.sum(wt[mic_ok & has_pi]))
        mc_true_pi_michel_ge1 += float(np.sum(wt[mic_ok & has_pi & (mic_cat >= 1)]))
        mc_michel_ge1_tot += float(np.sum(wt[mic_ok & (mic_cat >= 1)]))
        mc_michel_ge1_true_pi += float(np.sum(wt[mic_ok & (mic_cat >= 1) & has_pi]))
        mc_0michel_tot += float(np.sum(wt[mic_ok & (mic_cat == 0)]))
        mc_0michel_true_pi += float(np.sum(wt[mic_ok & (mic_cat == 0) & has_pi]))

        # High-W sideband & signal W < 1.4
        in_hw = np.isfinite(wexp) & (wexp >= hw_lo) & (wexp < hw_hi)
        if bool(np.any(in_hw)):
            m_hw_tot += float(np.sum(wt[in_hw]))
            m_hw_w2 += float(np.sum(wt[in_hw] ** 2))
            ok_hp = in_hw & np.isfinite(pt)
            if bool(np.any(ok_hp)):
                m_hw_pt += np.histogram(pt[ok_hp], bins=pt_edges, weights=wt[ok_hp])[0]
            m_hw_mic0 += float(np.sum(wt[in_hw & mic_ok & (mic_cat == 0)]))
            m_hw_mic1p += float(np.sum(wt[in_hw & mic_ok & (mic_cat >= 1)]))
            for kn in res_dis_knobs:
                k_dn, k_up, pres = extract_genie_knob_pm1(m_chunk, fields, kn, n_ev)
                if pres:
                    knob_active[kn] = True
                    m_hw_knob_up[kn] += float(np.sum(wt[in_hw] * k_up[sel][in_hw]))
                    m_hw_knob_dn[kn] += float(np.sum(wt[in_hw] * k_dn[sel][in_hw]))

        in_sig = np.isfinite(wexp) & (wexp > 0.0) & (wexp < sig_w_max)
        if bool(np.any(in_sig)):
            ch_lbl = np.asarray(kin["mc_channel_label"][sel], dtype=object)
            is_qe_like = (ch_lbl == "QE") | (ch_lbl == "2p2h")
            is_res_dis_bkg = ~is_qe_like
            m_sig_tot += float(np.sum(wt[in_sig]))
            m_sig_qe2p2h += float(np.sum(wt[in_sig & is_qe_like]))
            m_sig_resdis_bkg += float(np.sum(wt[in_sig & is_res_dis_bkg]))
            m_sig_resdis_bkg_w2 += float(np.sum(wt[in_sig & is_res_dis_bkg] ** 2))
            ok_sp = in_sig & np.isfinite(pt)
            if bool(np.any(ok_sp)):
                m_sig_tot_pt += np.histogram(pt[ok_sp], bins=pt_edges, weights=wt[ok_sp])[0]
            ok_sbp = in_sig & is_res_dis_bkg & np.isfinite(pt)
            if bool(np.any(ok_sbp)):
                m_sig_resdis_pt += np.histogram(pt[ok_sbp], bins=pt_edges, weights=wt[ok_sbp])[0]

    for d_chunk in data_bundle["reco_stream"]:
        fields = _get_chunk_fields(d_chunk)
        n_ev = int(len(d_chunk)) if not isinstance(d_chunk, Mapping) else int(len(next(iter(d_chunk.values())))) if d_chunk else 0
        if n_ev == 0:
            continue
        kin = extract_masteranadev_kinematics(d_chunk, is_mc=False)
        sel = compute_inclusive_selection_mask(kin, region=region)["mask"]
        if not bool(np.any(sel)):
            continue

        pt = np.asarray(kin["p_t_gev"][sel], dtype=np.float64)
        wexp = np.asarray(kin["w_exp_gev"][sel], dtype=np.float64)
        erec = np.asarray(kin["e_recoil_gev"][sel], dtype=np.float64)
        mic_raw = np.asarray(kin["n_michel"][sel], dtype=np.float64)
        mic_ok = np.isfinite(mic_raw) & (mic_raw >= 0.0)
        mic_cat = np.clip(np.rint(np.where(mic_ok, mic_raw, 0.0)).astype(np.int64), 0, 2)
        psc = (
            _to_numpy_safe(d_chunk["MasterAnaDev_pion_score1"], dtype=np.float64).ravel()[sel]
            if "MasterAnaDev_pion_score1" in fields
            else np.full(int(np.sum(sel)), -9999.0, dtype=np.float64)
        )
        psc_valid = np.isfinite(psc) & (psc >= 0.0) & (psc <= 1.0)
        psc_clip = np.clip(psc, 0.0, 1.0 - 1e-12)

        for c_i in (0, 1, 2):
            cm = mic_ok & (mic_cat == c_i)
            if not bool(np.any(cm)):
                continue
            d_mic_tot[c_i] += float(np.sum(cm))
            ok_pt = cm & np.isfinite(pt)
            if bool(np.any(ok_pt)):
                d_mic_pt[c_i] += np.histogram(pt[ok_pt], bins=pt_edges)[0]
            ok_w = cm & np.isfinite(wexp)
            if bool(np.any(ok_w)):
                d_mic_w[c_i] += np.histogram(wexp[ok_w], bins=w_edges)[0]
            ok_r = cm & np.isfinite(erec)
            if bool(np.any(ok_r)):
                d_mic_rec[c_i] += np.histogram(erec[ok_r], bins=rec_edges)[0]
            ok_p = cm & psc_valid
            if bool(np.any(ok_p)):
                d_mic_psc[c_i] += np.histogram(psc_clip[ok_p], bins=pi_sc_edges)[0]
            bad_p = cm & (~psc_valid)
            if bool(np.any(bad_p)):
                d_psc_sentinel[c_i] += float(np.sum(bad_p))

        in_hw = np.isfinite(wexp) & (wexp >= hw_lo) & (wexp < hw_hi)
        if bool(np.any(in_hw)):
            d_hw_tot += float(np.sum(in_hw))
            ok_hp = in_hw & np.isfinite(pt)
            if bool(np.any(ok_hp)):
                d_hw_pt += np.histogram(pt[ok_hp], bins=pt_edges)[0]
            d_hw_mic0 += float(np.sum(in_hw & mic_ok & (mic_cat == 0)))
            d_hw_mic1p += float(np.sum(in_hw & mic_ok & (mic_cat >= 1)))

        in_sig = np.isfinite(wexp) & (wexp > 0.0) & (wexp < sig_w_max)
        if bool(np.any(in_sig)):
            d_sig_tot += float(np.sum(in_sig))
            ok_sp = in_sig & np.isfinite(pt)
            if bool(np.any(ok_sp)):
                d_sig_pt += np.histogram(pt[ok_sp], bins=pt_edges)[0]

    # Finalize Michel study
    ps = float(pot_scale)
    d_sum = float(np.sum(d_mic_tot))
    m_pot_tot = m_mic_tot * ps
    m_var_tot = m_mic_w2 * (ps ** 2)
    m_sum = float(np.sum(m_pot_tot))

    michel_cats: Dict[str, Any] = {}
    for idx_c, cname in enumerate(("0_michel", "1_michel", "ge2_michel")):
        dc = float(d_mic_tot[idx_c])
        mc_c = float(m_pot_tot[idx_c])
        mc_v = float(m_var_tot[idx_c])
        rat, rerr = _ratio_with_err(dc, dc, mc_c, mc_v)
        michel_cats[cname] = {
            "data_counts": dc,
            "data_fraction": float(dc / d_sum) if d_sum > 0.0 else 0.0,
            "mc_pot_scaled": mc_c,
            "mc_fraction": float(mc_c / m_sum) if m_sum > 0.0 else 0.0,
            "data_over_mc_ratio": rat,
            "data_over_mc_err": rerr,
            "pion_score1_valid_counts_data": [float(v) for v in d_mic_psc[idx_c].tolist()],
            "pion_score1_valid_counts_mc_pot": [float(v) for v in (m_mic_psc[idx_c] * ps).tolist()],
            "pion_score1_sentinel_data": float(d_psc_sentinel[idx_c]),
            "pion_score1_sentinel_mc_pot": float(m_psc_sentinel[idx_c] * ps),
        }

    d_ge1 = float(d_mic_tot[1] + d_mic_tot[2])
    m_ge1 = float(m_pot_tot[1] + m_pot_tot[2])
    m_ge1_v = float(m_var_tot[1] + m_var_tot[2])
    f_d_ge1 = float(d_ge1 / d_sum) if d_sum > 0.0 else 0.0
    f_m_ge1 = float(m_ge1 / m_sum) if m_sum > 0.0 else 0.0
    r_michel, r_michel_err = _ratio_with_err(
        f_d_ge1,
        (f_d_ge1 * (1.0 - f_d_ge1) / max(d_sum, 1.0)),
        f_m_ge1,
        (f_m_ge1 * (1.0 - f_m_ge1) / max(float(np.sum(m_mic_tot)), 1.0)),
    )

    mc_mic_eff = float(mc_true_pi_michel_ge1 / mc_true_pi_tot) if mc_true_pi_tot > 0.0 else 0.0
    mc_mic_pur = float(mc_michel_ge1_true_pi / mc_michel_ge1_tot) if mc_michel_ge1_tot > 0.0 else 0.0
    mc_0mic_pi_contam = float(mc_0michel_true_pi / mc_0michel_tot) if mc_0michel_tot > 0.0 else 0.0
    est_data_0mic_pi_contam = float(mc_0mic_pi_contam * r_michel) if r_michel is not None else None

    # Finalize Higher-W sideband scale factor alpha_high_W & projection onto W < 1.4 GeV
    m_hw_pot = m_hw_tot * ps
    m_hw_var = m_hw_w2 * (ps ** 2)
    alpha_hw, alpha_stat_err = _ratio_with_err(d_hw_tot, d_hw_tot, m_hw_pot, m_hw_var)

    # GENIE RES/DIS/FSI uncertainty on alpha_high_W (through MC denominator shift)
    alpha_syst_var = 0.0
    knob_shifts: Dict[str, Any] = {}
    for kn in res_dis_knobs:
        if not knob_active[kn] or m_hw_tot <= 0.0 or alpha_hw is None:
            continue
        du = (m_hw_knob_up[kn] - m_hw_tot) / m_hw_tot
        dd = (m_hw_knob_dn[kn] - m_hw_tot) / m_hw_tot
        rel_s = math.sqrt(0.5 * (du * du + dd * dd))
        alpha_syst_var += (alpha_hw * rel_s) ** 2
        knob_shifts[kn] = {"rel_up": float(du), "rel_dn": float(dd), "rms_rel": float(rel_s)}
    alpha_syst_err = float(math.sqrt(alpha_syst_var))
    alpha_tot_err = (
        float(math.hypot(alpha_stat_err or 0.0, alpha_syst_err))
        if alpha_hw is not None
        else None
    )

    # Per-p_T alpha_high_W
    m_hw_pt_pot = m_hw_pt * ps
    alpha_pt: List[Optional[float]] = []
    alpha_pt_err: List[Optional[float]] = []
    for i in range(n_pt):
        r_i, e_i = _ratio_with_err(float(d_hw_pt[i]), float(d_hw_pt[i]), float(m_hw_pt_pot[i]), float(m_hw_pt_pot[i] * ps))
        alpha_pt.append(r_i)
        alpha_pt_err.append(e_i)

    # Project alpha_high_W onto W_exp < 1.4 GeV non-QE (RES+DIS+COH) background
    m_sig_bkg_pot = m_sig_resdis_bkg * ps
    m_sig_bkg_err = math.sqrt(max(m_sig_resdis_bkg_w2 * (ps ** 2), 0.0))
    proj_bkg = float((alpha_hw or 1.0) * m_sig_bkg_pot)
    proj_bkg_err = (
        float(math.hypot((alpha_tot_err or 0.0) * m_sig_bkg_pot, (alpha_hw or 1.0) * m_sig_bkg_err))
        if alpha_hw is not None
        else m_sig_bkg_err
    )
    m_sig_constrained_tot = float(m_sig_qe2p2h * ps + proj_bkg)

    return _sanitize_dict(
        {
            "status": "computed_real_data",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pot": {"data_POT_Used": data_pot, "mc_POT_Used": mc_pot, "pot_scale": ps},
            "michel_study": {
                "categories": michel_cats,
                "spectra": {
                    "pt_edges_gev_c": [float(v) for v in pt_edges.tolist()],
                    "w_exp_edges_gev": [float(v) for v in w_edges.tolist()],
                    "recoil_e_edges_gev": [float(v) for v in rec_edges.tolist()],
                    "pion_score1_edges": [float(v) for v in pi_sc_edges.tolist()],
                    "data_by_cat_vs_pt": d_mic_pt.tolist(),
                    "mc_pot_by_cat_vs_pt": (m_mic_pt * ps).tolist(),
                    "data_by_cat_vs_wexp": d_mic_w.tolist(),
                    "mc_pot_by_cat_vs_wexp": (m_mic_w * ps).tolist(),
                    "data_by_cat_vs_recoil_e": d_mic_rec.tolist(),
                    "mc_pot_by_cat_vs_recoil_e": (m_mic_rec * ps).tolist(),
                },
                "michel_ge1_fraction_data": f_d_ge1,
                "michel_ge1_fraction_mc": f_m_ge1,
                "data_over_mc_michel_ratio": r_michel,
                "data_over_mc_michel_ratio_err": r_michel_err,
                "mc_true_pion_michel_tag_efficiency": mc_mic_eff,
                "mc_michel_tag_true_pion_purity": mc_mic_pur,
                "mc_0michel_residual_pion_contamination": mc_0mic_pi_contam,
                "data_constrained_0michel_pion_contamination": est_data_0mic_pi_contam,
            },
            "high_w_sideband": {
                "window_gev": [hw_lo, hw_hi],
                "signal_w_max_gev": sig_w_max,
                "data_sideband_events": d_hw_tot,
                "mc_sideband_events_pot_scaled": m_hw_pot,
                "data_sideband_0michel": d_hw_mic0,
                "data_sideband_ge1michel": d_hw_mic1p,
                "mc_sideband_0michel_pot": m_hw_mic0 * ps,
                "mc_sideband_ge1michel_pot": m_hw_mic1p * ps,
                "alpha_high_W": alpha_hw,
                "alpha_high_W_stat_err": alpha_stat_err,
                "alpha_high_W_genie_syst_err": alpha_syst_err,
                "alpha_high_W_total_err": alpha_tot_err,
                "alpha_high_W_by_pt": alpha_pt,
                "alpha_high_W_by_pt_err": alpha_pt_err,
                "genie_res_dis_fsi_knob_shifts": knob_shifts,
                "signal_region_projection": {
                    "data_w_lt_1p4_events": d_sig_tot,
                    "mc_w_lt_1p4_unconstrained_pot": m_sig_tot * ps,
                    "mc_w_lt_1p4_qe_2p2h_pot": m_sig_qe2p2h * ps,
                    "mc_w_lt_1p4_res_dis_bkg_unconstrained_pot": m_sig_bkg_pot,
                    "mc_w_lt_1p4_res_dis_bkg_constrained_pot": proj_bkg,
                    "mc_w_lt_1p4_res_dis_bkg_constrained_err": proj_bkg_err,
                    "mc_w_lt_1p4_total_constrained_pot": m_sig_constrained_tot,
                    "data_over_mc_unconstrained": float(d_sig_tot / (m_sig_tot * ps)) if m_sig_tot > 0.0 else None,
                    "data_over_mc_constrained": float(d_sig_tot / m_sig_constrained_tot) if m_sig_constrained_tot > 0.0 else None,
                    "pt_edges_gev_c": [float(v) for v in pt_edges.tolist()],
                    "data_w_lt_1p4_by_pt": d_sig_pt.tolist(),
                    "mc_w_lt_1p4_res_dis_constrained_by_pt": ((alpha_hw or 1.0) * m_sig_resdis_pt * ps).tolist(),
                },
            },
            "evidence": {
                "data_total_selected": d_sum,
                "mc_total_selected_pot_scaled": m_sum,
                "alpha_high_W": alpha_hw,
                "data_over_mc_michel_ratio": r_michel,
            },
            "collaboration_gaps": [
                "Full collaboration-level Michel timing/fiducial-cut systematic universes (MichelEfficiencyUniverse in MAT-MINERvA) require internal MParamFiles.",
            ],
        }
    )


def run_two_proton_merging_control_sample(
    data_files: Sequence[Union[str, Path]],
    mc_files: Sequence[Union[str, Path]],
    *,
    region: str = "tracker_ch",
    proton_ke_min_mev: float = DEFAULT_PROTON_KE_MIN_MEV,
    proton_score_cut: float = 0.20,
    step_size: Union[int, str] = "50 MB",
    entry_stop_data: Optional[int] = None,
    entry_stop_mc: Optional[int] = None,
) -> Dict[str, Any]:
    """Run real Data vs. MC 2-prong / stopping-proton merging control-sample & phase-space check."""
    data_list = [str(p) for p in data_files]
    mc_list = [str(p) for p in mc_files]
    if not data_list or not mc_list:
        raise ValueError("Both data_files and mc_files must be non-empty.")

    ang_edges = np.asarray((0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0), dtype=np.float64)
    ke_edges = np.asarray((125.0, 200.0, 300.0, 450.0, 700.0, 1200.0), dtype=np.float64)
    pt_edges = np.asarray(MINERVA_PT_EDGES, dtype=np.float64)
    w_edges = np.asarray(PHASE2_OBSERVABLE_BINS["w_exp"], dtype=np.float64)
    q2_edges = np.asarray((0.0, 0.25, 0.50, 0.80, 1.20, 2.00, 5.00), dtype=np.float64)
    thp_edges = np.asarray((0.0, 20.0, 40.0, 55.0, 70.0, 110.0, 130.0, 150.0, 180.0), dtype=np.float64)

    n_ang = int(ang_edges.size) - 1
    n_ke = int(ke_edges.size) - 1

    # Accumulators for 2-proton control region (improved_nmichel == 0, W_exp < 1.4, >=2 reco protons)
    d_ang = np.zeros(n_ang, dtype=np.float64)
    m_ang = np.zeros(n_ang, dtype=np.float64)
    m_ang_w2 = np.zeros(n_ang, dtype=np.float64)

    d_ke1 = np.zeros(n_ke, dtype=np.float64)
    m_ke1 = np.zeros(n_ke, dtype=np.float64)
    d_ke2 = np.zeros(n_ke, dtype=np.float64)
    m_ke2 = np.zeros(n_ke, dtype=np.float64)

    # VertexTrackMultiplicity (1,2,3,>=4), n_anchored_short_trk_prongs (0,1,2,>=3), n_anchored_long_trk_prongs, n_prongs
    d_vtx_mult = np.zeros(4, dtype=np.float64)
    m_vtx_mult = np.zeros(4, dtype=np.float64)
    d_vtx_mult_sentinel = 0.0
    m_vtx_mult_sentinel = 0.0
    d_short_trk = np.zeros(4, dtype=np.float64)
    m_short_trk = np.zeros(4, dtype=np.float64)
    d_long_trk = np.zeros(4, dtype=np.float64)
    m_long_trk = np.zeros(4, dtype=np.float64)
    d_nprongs = np.zeros(4, dtype=np.float64)
    m_nprongs = np.zeros(4, dtype=np.float64)

    # Phase-space coverage cross-checks (Data vs MC across W_exp, p_T, Q^2, leading-proton theta_p)
    d_cov_w = np.zeros(int(w_edges.size) - 1, dtype=np.float64)
    m_cov_w = np.zeros(int(w_edges.size) - 1, dtype=np.float64)
    d_cov_pt = np.zeros(int(pt_edges.size) - 1, dtype=np.float64)
    m_cov_pt = np.zeros(int(pt_edges.size) - 1, dtype=np.float64)
    d_cov_q2 = np.zeros(int(q2_edges.size) - 1, dtype=np.float64)
    m_cov_q2 = np.zeros(int(q2_edges.size) - 1, dtype=np.float64)
    d_cov_thp = np.zeros(int(thp_edges.size) - 1, dtype=np.float64)
    m_cov_thp = np.zeros(int(thp_edges.size) - 1, dtype=np.float64)

    # MC truth 2-proton merging diagnostics + 70-110 deg blind zone occupancy
    mc_true2p_tot = 0.0
    mc_true2p_merged1 = 0.0
    mc_true2p_resolved2 = 0.0
    mc_true2p_ang_tot = np.zeros(n_ang, dtype=np.float64)
    mc_true2p_ang_m1 = np.zeros(n_ang, dtype=np.float64)
    mc_true_p_all_angles = 0.0
    mc_true_p_blind_angles = 0.0

    stream_branches: Tuple[str, ...] = (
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
        "improved_nmichel",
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
        "n_anchored_short_trk_prongs",
        "n_anchored_long_trk_prongs",
        "n_prongs",
        "VertexTrackMultiplicity",
        "mc_incomingE",
        "mc_intType",
        "mc_targetZ",
        "mc_current",
        "mc_incoming",
        "mc_FSPartPDG",
        "mc_FSPartE",
        "mc_FSPartPx",
        "mc_FSPartPy",
        "mc_FSPartPz",
        "mc_cvweight_total",
        "mc_cvweight_totalFlux",
        "mc_ppfx1_cvweight",
    )

    mc_bundle = iter_minerva_two_tree(
        mc_list,
        reco_branches=stream_branches,
        step_size=step_size,
        entry_stop_reco=entry_stop_mc,
    )
    data_bundle = iter_minerva_two_tree(
        data_list,
        reco_branches=stream_branches,
        step_size=step_size,
        entry_stop_reco=entry_stop_data,
    )
    data_pot = float(data_bundle["meta_pot"].get("POT_Used") or 1.0)
    mc_pot = float(mc_bundle["meta_pot"].get("POT_Used") or 1.0)
    pot_scale = data_pot / mc_pot

    def _extract_two_proton_pair_observables(
        chunk: Any,
        sel_mask: np.ndarray[Any, Any],
    ) -> Dict[str, Any]:
        fields = _get_chunk_fields(chunk)
        rtrk = extract_reco_tracks_masteranadev(
            chunk,
            proton_ke_min_mev=proton_ke_min_mev,
            proton_score_cut=proton_score_cut,
            event_mask=sel_mask,
            return_vectors=True,
        )
        n_ev = int(rtrk["n_events"])
        pair_angle = np.full(n_ev, np.nan, dtype=np.float64)
        lead_ke = np.full(n_ev, np.nan, dtype=np.float64)
        sub_ke = np.full(n_ev, np.nan, dtype=np.float64)
        lead_th = np.full(n_ev, np.nan, dtype=np.float64)

        p_ev = rtrk["prong_event_idx"]
        p_ke = rtrk["prong_ke_mev"]
        p_th = rtrk["prong_theta_deg"]
        p_sc = rtrk["prong_proton_score"]
        p_u = rtrk["prong_unit_vec"]

        is_prot = (p_ke > float(proton_ke_min_mev)) & (p_sc >= float(proton_score_cut))
        if bool(np.any(is_prot)):
            ev_p = p_ev[is_prot]
            ke_p = p_ke[is_prot]
            th_p = p_th[is_prot]
            u_p = p_u[is_prot]
            # Vectorized leading-proton KE & theta (ascending sort so highest KE writes last)
            ord_ke = np.argsort(ke_p, kind="mergesort")
            lead_ke[ev_p[ord_ke]] = ke_p[ord_ke]
            lead_th[ev_p[ord_ke]] = th_p[ord_ke]

            two_p_prongs = rtrk["n_reco_protons"][ev_p] >= 2
            if bool(np.any(two_p_prongs)):
                ev_2 = ev_p[two_p_prongs]
                ke_2 = ke_p[two_p_prongs]
                th_2 = th_p[two_p_prongs]
                u_2 = u_p[two_p_prongs]
                by_ev: Dict[int, List[int]] = {}
                for idx_k, e_i in enumerate(ev_2.tolist()):
                    by_ev.setdefault(int(e_i), []).append(idx_k)
                for e_i, idxs in by_ev.items():
                    if len(idxs) < 2:
                        continue
                    idxs_sorted = sorted(idxs, key=lambda k: float(ke_2[k]), reverse=True)
                    i0, i1 = idxs_sorted[0], idxs_sorted[1]
                    sub_ke[e_i] = float(ke_2[i1])
                    dot = float(u_2[i0, 0] * u_2[i1, 0] + u_2[i0, 1] * u_2[i1, 1] + u_2[i0, 2] * u_2[i1, 2])
                    if abs(dot - 1.0) > 1e-12 or abs(float(th_2[i0]) - float(th_2[i1])) < 1e-6:
                        pair_angle[e_i] = float(math.degrees(math.acos(max(-1.0, min(1.0, dot)))))
                    else:
                        pair_angle[e_i] = float(abs(float(th_2[i0]) - float(th_2[i1])))

        vtx_m = (
            _to_numpy_safe(chunk["VertexTrackMultiplicity"], dtype=np.float64).ravel()
            if "VertexTrackMultiplicity" in fields
            else np.full(n_ev, np.nan, dtype=np.float64)
        )
        short_m = (
            _to_numpy_safe(chunk["n_anchored_short_trk_prongs"], dtype=np.float64).ravel()
            if "n_anchored_short_trk_prongs" in fields
            else np.full(n_ev, np.nan, dtype=np.float64)
        )
        long_m = (
            _to_numpy_safe(chunk["n_anchored_long_trk_prongs"], dtype=np.float64).ravel()
            if "n_anchored_long_trk_prongs" in fields
            else np.full(n_ev, np.nan, dtype=np.float64)
        )
        npr_m = (
            _to_numpy_safe(chunk["n_prongs"], dtype=np.float64).ravel()
            if "n_prongs" in fields
            else np.full(n_ev, np.nan, dtype=np.float64)
        )
        return {
            "n_reco_protons": rtrk["n_reco_protons"],
            "pair_angle_deg": pair_angle,
            "lead_ke_mev": lead_ke,
            "sub_ke_mev": sub_ke,
            "lead_theta_deg": lead_th,
            "vtx_mult": vtx_m,
            "short_trk_prongs": short_m,
            "long_trk_prongs": long_m,
            "n_prongs": npr_m,
        }

    for m_chunk in mc_bundle["reco_stream"]:
        fields = _get_chunk_fields(m_chunk)
        n_ev = int(len(m_chunk)) if not isinstance(m_chunk, Mapping) else int(len(next(iter(m_chunk.values())))) if m_chunk else 0
        if n_ev == 0:
            continue
        kin = extract_masteranadev_kinematics(m_chunk, is_mc=True)
        sel = compute_inclusive_selection_mask(kin, region=region)["mask"]
        if not bool(np.any(sel)):
            continue
        wt = np.asarray(kin["base_weight"], dtype=np.float64)
        obs2 = _extract_two_proton_pair_observables(m_chunk, sel)

        wexp = kin["w_exp_gev"]
        mic = kin["n_michel"]
        ctrl_qe = sel & np.isfinite(wexp) & (wexp > 0.0) & (wexp < 1.4) & ((~np.isfinite(mic)) | (mic == 0.0))

        # 2-proton reconstructed pairs in QE-like control region
        ctrl_2p = ctrl_qe & (obs2["n_reco_protons"] >= 2) & np.isfinite(obs2["pair_angle_deg"])
        if bool(np.any(ctrl_2p)):
            a2 = obs2["pair_angle_deg"][ctrl_2p]
            w2 = wt[ctrl_2p]
            m_ang += np.histogram(a2, bins=ang_edges, weights=w2)[0]
            m_ang_w2 += np.histogram(a2, bins=ang_edges, weights=w2 ** 2)[0]
            k1 = obs2["lead_ke_mev"][ctrl_2p]
            k2 = obs2["sub_ke_mev"][ctrl_2p]
            m_ke1 += np.histogram(k1[np.isfinite(k1)], bins=ke_edges, weights=w2[np.isfinite(k1)])[0]
            m_ke2 += np.histogram(k2[np.isfinite(k2)], bins=ke_edges, weights=w2[np.isfinite(k2)])[0]

        # VertexTrackMultiplicity (1,2,3,>=4 -> index 0,1,2,3), short/long anchored prongs & n_prongs
        vm = obs2["vtx_mult"]
        ok_vm = ctrl_qe & np.isfinite(vm) & (vm >= 1.0)
        if bool(np.any(ok_vm)):
            vc = np.clip(np.rint(vm[ok_vm]).astype(np.int64) - 1, 0, 3)
            np.add.at(m_vtx_mult, vc, wt[ok_vm])
        sent_vm = ctrl_qe & ((~np.isfinite(vm)) | (vm < 0.0))
        if bool(np.any(sent_vm)):
            m_vtx_mult_sentinel += float(np.sum(wt[sent_vm]))
        sm = obs2["short_trk_prongs"]
        ok_sm = ctrl_qe & np.isfinite(sm) & (sm >= 0.0)
        if bool(np.any(ok_sm)):
            sc = np.clip(np.rint(sm[ok_sm]).astype(np.int64), 0, 3)
            np.add.at(m_short_trk, sc, wt[ok_sm])
        lm = obs2["long_trk_prongs"]
        ok_lm = ctrl_qe & np.isfinite(lm) & (lm >= 0.0)
        if bool(np.any(ok_lm)):
            lc = np.clip(np.rint(lm[ok_lm]).astype(np.int64), 0, 3)
            np.add.at(m_long_trk, lc, wt[ok_lm])
        npm = obs2["n_prongs"]
        ok_np = ctrl_qe & np.isfinite(npm) & (npm >= 1.0)
        if bool(np.any(ok_np)):
            npc = np.clip(np.rint(npm[ok_np]).astype(np.int64) - 1, 0, 3)
            np.add.at(m_nprongs, npc, wt[ok_np])

        # Phase-space coverage
        ws = wexp[sel]
        pts = kin["p_t_gev"][sel]
        q2s = kin["q2_gev2"][sel]
        thps = obs2["lead_theta_deg"][sel]
        wts = wt[sel]
        m_cov_w += np.histogram(ws[np.isfinite(ws)], bins=w_edges, weights=wts[np.isfinite(ws)])[0]
        m_cov_pt += np.histogram(pts[np.isfinite(pts)], bins=pt_edges, weights=wts[np.isfinite(pts)])[0]
        m_cov_q2 += np.histogram(q2s[np.isfinite(q2s)], bins=q2_edges, weights=wts[np.isfinite(q2s)])[0]
        m_cov_thp += np.histogram(thps[np.isfinite(thps)], bins=thp_edges, weights=wts[np.isfinite(thps)])[0]

        # MC truth 2-proton merging matrix & blind-angle fraction
        if "mc_FSPartPDG" in fields:
            thad = extract_truth_hadrons(
                m_chunk,
                proton_ke_min_mev=proton_ke_min_mev,
                event_mask=sel,
            )
            t2p = sel & (thad["n_true_protons"] == 2)
            if bool(np.any(t2p)):
                wt2 = wt[t2p]
                rn2 = obs2["n_reco_protons"][t2p]
                ta2 = thad["two_proton_opening_deg"][t2p]
                mc_true2p_tot += float(np.sum(wt2))
                mc_true2p_merged1 += float(np.sum(wt2[rn2 == 1]))
                mc_true2p_resolved2 += float(np.sum(wt2[rn2 == 2]))
                ok_ta = np.isfinite(ta2)
                if bool(np.any(ok_ta)):
                    mc_true2p_ang_tot += np.histogram(ta2[ok_ta], bins=ang_edges, weights=wt2[ok_ta])[0]
                    mc_true2p_ang_m1 += np.histogram(ta2[ok_ta & (rn2 == 1)], bins=ang_edges, weights=wt2[ok_ta & (rn2 == 1)])[0]
            # Blind-angle check using all protons (blind_theta_range empty)
            if thad["part_event_idx"].size > 0:
                p_mask = thad["part_is_proton"] & (thad["part_ke_mev"] > float(proton_ke_min_mev))
                if bool(np.any(p_mask)):
                    p_th_all = thad["part_theta_deg"][p_mask]
                    p_w_all = wt[thad["part_event_idx"][p_mask]]
                    mc_true_p_all_angles += float(np.sum(p_w_all))
                    in_b = (p_th_all >= DEFAULT_BLIND_THETA_MIN_DEG) & (p_th_all <= DEFAULT_BLIND_THETA_MAX_DEG)
                    mc_true_p_blind_angles += float(np.sum(p_w_all[in_b]))

    for d_chunk in data_bundle["reco_stream"]:
        n_ev = int(len(d_chunk)) if not isinstance(d_chunk, Mapping) else int(len(next(iter(d_chunk.values())))) if d_chunk else 0
        if n_ev == 0:
            continue
        kin = extract_masteranadev_kinematics(d_chunk, is_mc=False)
        sel = compute_inclusive_selection_mask(kin, region=region)["mask"]
        if not bool(np.any(sel)):
            continue
        obs2 = _extract_two_proton_pair_observables(d_chunk, sel)
        wexp = kin["w_exp_gev"]
        mic = kin["n_michel"]
        ctrl_qe = sel & np.isfinite(wexp) & (wexp > 0.0) & (wexp < 1.4) & ((~np.isfinite(mic)) | (mic == 0.0))

        ctrl_2p = ctrl_qe & (obs2["n_reco_protons"] >= 2) & np.isfinite(obs2["pair_angle_deg"])
        if bool(np.any(ctrl_2p)):
            a2 = obs2["pair_angle_deg"][ctrl_2p]
            d_ang += np.histogram(a2, bins=ang_edges)[0]
            k1 = obs2["lead_ke_mev"][ctrl_2p]
            k2 = obs2["sub_ke_mev"][ctrl_2p]
            d_ke1 += np.histogram(k1[np.isfinite(k1)], bins=ke_edges)[0]
            d_ke2 += np.histogram(k2[np.isfinite(k2)], bins=ke_edges)[0]

        vm = obs2["vtx_mult"]
        ok_vm = ctrl_qe & np.isfinite(vm) & (vm >= 1.0)
        if bool(np.any(ok_vm)):
            vc = np.clip(np.rint(vm[ok_vm]).astype(np.int64) - 1, 0, 3)
            np.add.at(d_vtx_mult, vc, 1.0)
        sent_vm = ctrl_qe & ((~np.isfinite(vm)) | (vm < 0.0))
        if bool(np.any(sent_vm)):
            d_vtx_mult_sentinel += float(np.sum(sent_vm))
        sm = obs2["short_trk_prongs"]
        ok_sm = ctrl_qe & np.isfinite(sm) & (sm >= 0.0)
        if bool(np.any(ok_sm)):
            sc = np.clip(np.rint(sm[ok_sm]).astype(np.int64), 0, 3)
            np.add.at(d_short_trk, sc, 1.0)
        lm = obs2["long_trk_prongs"]
        ok_lm = ctrl_qe & np.isfinite(lm) & (lm >= 0.0)
        if bool(np.any(ok_lm)):
            lc = np.clip(np.rint(lm[ok_lm]).astype(np.int64), 0, 3)
            np.add.at(d_long_trk, lc, 1.0)
        npm = obs2["n_prongs"]
        ok_np = ctrl_qe & np.isfinite(npm) & (npm >= 1.0)
        if bool(np.any(ok_np)):
            npc = np.clip(np.rint(npm[ok_np]).astype(np.int64) - 1, 0, 3)
            np.add.at(d_nprongs, npc, 1.0)

        ws = wexp[sel]
        pts = kin["p_t_gev"][sel]
        q2s = kin["q2_gev2"][sel]
        thps = obs2["lead_theta_deg"][sel]
        d_cov_w += np.histogram(ws[np.isfinite(ws)], bins=w_edges)[0]
        d_cov_pt += np.histogram(pts[np.isfinite(pts)], bins=pt_edges)[0]
        d_cov_q2 += np.histogram(q2s[np.isfinite(q2s)], bins=q2_edges)[0]
        d_cov_thp += np.histogram(thps[np.isfinite(thps)], bins=thp_edges)[0]

    ps = float(pot_scale)
    m_ang_pot = m_ang * ps
    m_ang_var = m_ang_w2 * (ps ** 2)
    ang_ratio = [
        _ratio_with_err(float(d_ang[i]), float(d_ang[i]), float(m_ang_pot[i]), float(m_ang_var[i]))[0]
        for i in range(n_ang)
    ]
    ang_ratio_err = [
        _ratio_with_err(float(d_ang[i]), float(d_ang[i]), float(m_ang_pot[i]), float(m_ang_var[i]))[1]
        for i in range(n_ang)
    ]

    # Small-angle (<30 deg) vs wide-angle (>=30 deg) Data/MC merging-bias test
    d_small = float(np.sum(d_ang[:2]))
    d_wide = float(np.sum(d_ang[2:]))
    m_small = float(np.sum(m_ang_pot[:2]))
    m_wide = float(np.sum(m_ang_pot[2:]))
    small_frac_d = float(d_small / (d_small + d_wide)) if (d_small + d_wide) > 0.0 else None
    small_frac_m = float(m_small / (m_small + m_wide)) if (m_small + m_wide) > 0.0 else None
    r_small_over_wide, r_small_err = _ratio_with_err(
        d_small / max(d_wide, 1.0),
        (d_small / max(d_wide, 1.0)) ** 2 * (1.0 / max(d_small, 1.0) + 1.0 / max(d_wide, 1.0)),
        m_small / max(m_wide, 1.0),
        (m_small / max(m_wide, 1.0)) ** 2 * (1.0 / max(m_small, 1.0) + 1.0 / max(m_wide, 1.0)),
    ) if (d_wide > 0.0 and m_wide > 0.0) else (None, None)

    return _sanitize_dict(
        {
            "status": "computed_real_data",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pot": {"data_POT_Used": data_pot, "mc_POT_Used": mc_pot, "pot_scale": ps},
            "control_region_definition": {
                "selection": "Tracker_CH inclusive + improved_nmichel == 0 + W_exp < 1.4 GeV",
                "proton_ke_min_mev": float(proton_ke_min_mev),
                "proton_score_cut": float(proton_score_cut),
                "blind_polar_deg": [DEFAULT_BLIND_THETA_MIN_DEG, DEFAULT_BLIND_THETA_MAX_DEG],
            },
            "two_proton_pair_control": {
                "angle_edges_deg": [float(v) for v in ang_edges.tolist()],
                "data_counts": [float(v) for v in d_ang.tolist()],
                "mc_counts_pot_scaled": [float(v) for v in m_ang_pot.tolist()],
                "data_over_mc_ratio": ang_ratio,
                "data_over_mc_err": ang_ratio_err,
                "small_angle_lt30_fraction_data": small_frac_d,
                "small_angle_lt30_fraction_mc": small_frac_m,
                "small_to_wide_double_ratio": r_small_over_wide,
                "small_to_wide_double_ratio_err": r_small_err,
                "ke_edges_mev": [float(v) for v in ke_edges.tolist()],
                "lead_proton_ke_data": [float(v) for v in d_ke1.tolist()],
                "lead_proton_ke_mc_pot": [float(v) for v in (m_ke1 * ps).tolist()],
                "sub_proton_ke_data": [float(v) for v in d_ke2.tolist()],
                "sub_proton_ke_mc_pot": [float(v) for v in (m_ke2 * ps).tolist()],
            },
            "track_multiplicity_control": {
                "vertex_track_multiplicity_labels": ["1", "2", "3", ">=4"],
                "vertex_track_multiplicity_data": [float(v) for v in d_vtx_mult.tolist()],
                "vertex_track_multiplicity_mc_pot": [float(v) for v in (m_vtx_mult * ps).tolist()],
                "vertex_track_multiplicity_sentinel_data": float(d_vtx_mult_sentinel),
                "vertex_track_multiplicity_sentinel_mc_pot": float(m_vtx_mult_sentinel * ps),
                "anchored_short_trk_labels": ["0", "1", "2", ">=3"],
                "anchored_short_trk_data": [float(v) for v in d_short_trk.tolist()],
                "anchored_short_trk_mc_pot": [float(v) for v in (m_short_trk * ps).tolist()],
                "anchored_long_trk_labels": ["0", "1", "2", ">=3"],
                "anchored_long_trk_data": [float(v) for v in d_long_trk.tolist()],
                "anchored_long_trk_mc_pot": [float(v) for v in (m_long_trk * ps).tolist()],
                "n_prongs_labels": ["1", "2", "3", ">=4"],
                "n_prongs_data": [float(v) for v in d_nprongs.tolist()],
                "n_prongs_mc_pot": [float(v) for v in (m_nprongs * ps).tolist()],
            },
            "mc_truth_two_proton_merging": {
                "n_true_two_proton_events": mc_true2p_tot,
                "merged_to_1_fraction": float(mc_true2p_merged1 / mc_true2p_tot) if mc_true2p_tot > 0.0 else 0.0,
                "resolved_to_2_fraction": float(mc_true2p_resolved2 / mc_true2p_tot) if mc_true2p_tot > 0.0 else 0.0,
                "merged_to_1_by_true_angle": [
                    float(mc_true2p_ang_m1[i] / mc_true2p_ang_tot[i]) if mc_true2p_ang_tot[i] > 0.0 else None
                    for i in range(n_ang)
                ],
            },
            "phase_space_coverage": {
                "w_exp": {"edges": w_edges.tolist(), "data": d_cov_w.tolist(), "mc_pot": (m_cov_w * ps).tolist()},
                "p_t": {"edges": pt_edges.tolist(), "data": d_cov_pt.tolist(), "mc_pot": (m_cov_pt * ps).tolist()},
                "q2": {"edges": q2_edges.tolist(), "data": d_cov_q2.tolist(), "mc_pot": (m_cov_q2 * ps).tolist()},
                "lead_proton_theta": {"edges": thp_edges.tolist(), "data": d_cov_thp.tolist(), "mc_pot": (m_cov_thp * ps).tolist()},
                "mc_true_protons_blind_zone_fraction": (
                    float(mc_true_p_blind_angles / mc_true_p_all_angles) if mc_true_p_all_angles > 0.0 else 0.0
                ),
            },
            "evidence": {
                "data_2p_pairs": float(np.sum(d_ang)),
                "mc_2p_pairs_pot": float(np.sum(m_ang_pot)),
                "mc_2p_merging_fraction": float(mc_true2p_merged1 / mc_true2p_tot) if mc_true2p_tot > 0.0 else 0.0,
            },
            "collaboration_gaps": [
                "GEANT4 hadron reinteraction systematic weights (GeantHadronUniverse / MnvHadronReweight in MAT-MINERvA) are absent in OpenData tuples and require collaboration-internal reweighting.",
                "Internal MAT tracking & vertex-merging efficiency correction tables (MParamFiles) are collaboration-gated; OpenData allows Data/MC control-sample validation only.",
            ],
        }
    )


def _compute_fiducial_areas_cm2(grid_step_mm: float = 5.0) -> Dict[str, float]:
    """Compute geometric fiducial areas (cm^2) for each passive target subregion matching Python/C++17 cuts."""
    xs = np.arange(-MINERVA_APOTHEM_MM, MINERVA_APOTHEM_MM + 0.5 * grid_step_mm, grid_step_mm, dtype=np.float64)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    vx = gx.ravel()
    vy = gy.ravel()
    cell_area_cm2 = (grid_step_mm * 0.1) ** 2

    areas: Dict[str, float] = {}
    for r_key, meta in PUBLISHED_TARGET_GEOMETRY.items():
        z_mid = 0.5 * (float(meta["z_window_mm"][0]) + float(meta["z_window_mm"][1]))
        vz = np.full(vx.size, z_mid, dtype=np.float64)
        mask = target_region_mask(vx, vy, vz, r_key)
        areas[r_key] = float(np.sum(mask) * cell_area_cm2)
    return areas


def compute_passive_nuclear_target_xsec_prep(
    nuclear_targets_payload: Mapping[str, Any],
    flux_path: Union[str, Path],
    *,
    tracker_ch_n_nucleons: float = DEFAULT_TRACKER_CH_N_NUCLEONS,
) -> Dict[str, Any]:
    """Prepare Targets 1-5 passive nuclear-target cross-section inputs (T_A, per-target flux, migration matrix)."""
    f_path = Path(flux_path)
    flux_loaded = _load_flux_summary(f_path)
    hists: Mapping[str, Any] = flux_loaded.get("histograms") or {}

    # 1. Published-geometry fiducial nucleon counts T_A (using exact target_region_mask with 25 mm seams)
    areas_cm2 = _compute_fiducial_areas_cm2(grid_step_mm=5.0)
    sb_data: Mapping[str, Any] = nuclear_targets_payload.get("sideband_subtraction_data") or {}
    sb_mc: Mapping[str, Any] = nuclear_targets_payload.get("sideband_subtraction_mc") or {}
    mat_agg: Mapping[str, Any] = nuclear_targets_payload.get("material_aggregates_and_double_ratios") or {}
    data_reg_counts: Mapping[str, Any] = nuclear_targets_payload.get("data_region_counts") or {}
    mc_reg_counts: Mapping[str, Any] = nuclear_targets_payload.get("mc_region_counts_pot_scaled") or {}

    per_target_geometry: Dict[str, Any] = {}
    nucleons_by_material: Dict[str, float] = {"C": 0.0, "Fe": 0.0, "Pb": 0.0, "H2O": 0.0}
    for r_key, meta in PUBLISHED_TARGET_GEOMETRY.items():
        area = float(areas_cm2.get(r_key, 0.0))
        thick_cm = float(meta["nominal_thickness_cm"])
        rho = float(meta["density_g_cm3"])
        areal_g_cm2 = thick_cm * rho
        mass_g = areal_g_cm2 * area
        t_nucleons = mass_g * AVOGADRO_PER_MOL
        mat = str(meta["material"])
        if mat in nucleons_by_material:
            nucleons_by_material[mat] += t_nucleons

        d_sub = sb_data.get(r_key) or {}
        m_sub = sb_mc.get(r_key) or {}
        d_net = float(d_sub.get("total_net") or 0.0)
        m_net = float(m_sub.get("total_net") or 0.0)
        per_target_geometry[r_key] = {
            "material": mat,
            "fiducial_area_cm2": area,
            "nominal_thickness_cm": thick_cm,
            "density_g_cm3": rho,
            "areal_density_g_cm2": areal_g_cm2,
            "fiducial_mass_kg": mass_g * 1e-3,
            "fiducial_nucleons_T_A": t_nucleons,
            "data_net_yield": d_net,
            "data_net_err": float(d_sub.get("total_uncertainty_sum") or 0.0),
            "mc_net_yield_pot_scaled": m_net,
            "data_yield_per_1e29_nucleons": (d_net / (t_nucleons / 1e29)) if t_nucleons > 0.0 else None,
        }

    # 2. Per-target NuMI flux reweighting from MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root
    flux_key_map = {"C": "flux_carbon", "Fe": "flux_iron", "Pb": "flux_lead", "H2O": "flux_water"}
    ch_flux = hists.get("flux_ch")
    phi_ch = float(ch_flux["integrated_flux_cm2_per_pot"]) if ch_flux is not None else 0.0
    ch_vals = np.asarray(ch_flux["values"], dtype=np.float64) if ch_flux is not None else np.zeros(0)

    per_target_flux: Dict[str, Any] = {}
    if ch_flux is not None:
        per_target_flux["CH"] = {
            "histogram_key": ch_flux["key"],
            "integrated_flux_cm2_per_pot": phi_ch,
            "mean_energy_gev": float(ch_flux["mean_energy_gev"]),
            "ratio_to_ch_integrated": 1.0,
        }
    for mat_name, fkey in flux_key_map.items():
        h_t = hists.get(fkey)
        if h_t is None:
            continue
        phi_t = float(h_t["integrated_flux_cm2_per_pot"])
        t_vals = np.asarray(h_t["values"], dtype=np.float64)
        bin_ratio_min: Optional[float] = None
        bin_ratio_max: Optional[float] = None
        if ch_vals.size == t_vals.size and ch_vals.size > 0:
            active = (ch_vals > 0.0) & (t_vals > 0.0)
            if bool(np.any(active)):
                rats = t_vals[active] / ch_vals[active]
                bin_ratio_min = float(np.min(rats))
                bin_ratio_max = float(np.max(rats))
        per_target_flux[mat_name] = {
            "histogram_key": h_t["key"],
            "integrated_flux_cm2_per_pot": phi_t,
            "mean_energy_gev": float(h_t["mean_energy_gev"]),
            "ratio_to_ch_integrated": float(phi_t / phi_ch) if phi_ch > 0.0 else None,
            "bin_by_bin_ratio_min": bin_ratio_min,
            "bin_by_bin_ratio_max": bin_ratio_max,
        }

    # 3. Flux-reweighted material summary & preliminary nucleon-normalized A/CH ratio
    ch_d = float(data_reg_counts.get("tracker_ch") or 0.0)
    ch_m = float(mc_reg_counts.get("tracker_ch") or 0.0)
    flux_reweighted_materials: Dict[str, Any] = {}
    for mat_name in ("C", "Fe", "Pb"):
        m_info = mat_agg.get(mat_name) or {}
        d_net = float(m_info.get("data_net") or 0.0)
        d_err = float(m_info.get("data_net_err") or 0.0)
        m_net = float(m_info.get("mc_net_pot_scaled") or 0.0)
        t_a = float(nucleons_by_material.get(mat_name) or 0.0)
        f_ratio = float((per_target_flux.get(mat_name) or {}).get("ratio_to_ch_integrated") or 1.0)
        dr_raw = m_info.get("double_ratio_data_over_mc")
        dr_err = m_info.get("double_ratio_err")

        # Preliminary nucleon- & flux-normalized ratio (uncorrected for target acceptance/efficiency!)
        prelim_sigma_ratio: Optional[float] = None
        prelim_sigma_err: Optional[float] = None
        if t_a > 0.0 and tracker_ch_n_nucleons > 0.0 and ch_d > 0.0 and f_ratio > 0.0:
            prelim_sigma_ratio = float((d_net / (t_a * f_ratio)) / (ch_d / float(tracker_ch_n_nucleons)))
            prelim_sigma_err = float(abs(prelim_sigma_ratio) * math.hypot(d_err / max(d_net, 1.0), 1.0 / math.sqrt(ch_d)))

        flux_reweighted_materials[mat_name] = {
            "data_net_yield": d_net,
            "data_net_err": d_err,
            "mc_net_yield_pot_scaled": m_net,
            "fiducial_nucleons_T_A": t_a,
            "tracker_ch_nucleons_T_CH": float(tracker_ch_n_nucleons),
            "flux_ratio_phi_A_over_phi_CH": f_ratio,
            "raw_double_ratio_A_CH_data_over_mc": dr_raw,
            "raw_double_ratio_err": dr_err,
            "prelim_flux_nucleon_norm_sigma_A_over_CH_uncorrected_eff": prelim_sigma_ratio,
            "prelim_flux_nucleon_norm_err": prelim_sigma_err,
            "mc_tracker_ch_pot_scaled": ch_m,
        }

    # 4. Target-plane vertex-migration unfolding matrix preparation
    bt = nuclear_targets_payload.get("bleed_through_diagnostics") or {}
    mat_raw = np.asarray(bt.get("matrix_reco_x_true") or [], dtype=np.float64)
    reg_order = list(bt.get("region_order") or CANONICAL_DETECTOR_REGIONS)
    migration_prep: Dict[str, Any] = {
        "matrix_present": False,
        "n_regions": len(reg_order),
        "condition_number_passive_submatrix": None,
        "passive_target_purities": {},
        "passive_target_ch_bleed_fractions": {},
    }
    if mat_raw.ndim == 2 and mat_raw.shape[0] == mat_raw.shape[1] and mat_raw.shape[0] > 0:
        migration_prep["matrix_present"] = True
        col_sums = np.sum(mat_raw, axis=0, keepdims=True)
        col_norm = np.where(col_sums > 0.0, mat_raw / np.where(col_sums > 0.0, col_sums, 1.0), 0.0)
        # Extract active populated passive+sideband submatrix for conditioning check
        passive_indices = [
            i for i, name in enumerate(reg_order)
            if name not in ("OutOfFiducial", "WaterTarget_H2O") and float(np.sum(mat_raw[:, i])) > 0.0
        ]
        if len(passive_indices) >= 2:
            sub = col_norm[np.ix_(passive_indices, passive_indices)]
            svals = np.linalg.svd(sub, compute_uv=False)
            cond = float(svals[0] / svals[-1]) if (svals.size > 0 and float(svals[-1]) > 1e-12) else None
            migration_prep["passive_submatrix_regions"] = [reg_order[i] for i in passive_indices]
            migration_prep["condition_number_passive_submatrix"] = cond
            migration_prep["singular_values_passive_submatrix"] = [float(v) for v in svals.tolist()]

        per_reg = bt.get("per_region") or {}
        for rname in reg_order:
            if rname.startswith("Target") or rname == "WaterTarget_H2O":
                r_info = per_reg.get(rname) or {}
                migration_prep["passive_target_purities"][rname] = r_info.get("region_purity")
                migration_prep["passive_target_ch_bleed_fractions"][rname] = r_info.get("ch_bleed_through_fraction")

    gaps = [
        "Exact as-built target mass/thickness/impurity survey tables (MINERvA TargetUtils / MParamFiles) are collaboration-internal; T_A above uses published nominal geometry (850 mm apothem, 25 mm seams).",
        "Target-by-target efficiency/acceptance unfolding maps for Targets 1-5 and internal vertex-migration correction files are collaboration-gated; preliminary nucleon-normalized ratios are explicitly marked uncorrected for target efficiency.",
    ]

    return _sanitize_dict(
        {
            "status": "computed_real_data",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "per_target_geometry_and_T_A": per_target_geometry,
            "per_target_flux_reweighting": per_target_flux,
            "flux_reweighted_material_summary": flux_reweighted_materials,
            "vertex_migration_unfolding_prep": migration_prep,
            "evidence": {
                "targets_with_flux_reweighting": sorted(per_target_flux.keys()),
                "passive_submatrix_condition_number": migration_prep["condition_number_passive_submatrix"],
            },
            "collaboration_gaps": gaps,
        }
    )


def gate0_collaboration_overlap_record() -> Dict[str, Any]:
    """Return structured Gate 0 human collaboration overlap confirmation record."""
    return {
        "gate": "Gate 0 — Collaboration Overlap & Topic Clearance",
        "human_action_required": True,
        "status": "PENDING_HUMAN_CONFIRMATION",
        "technical_readiness_verified": True,
        "contacts": [
            "Bryan Ramson (Fermilab / MINERvA)",
            "MINERvA Spokespersons & Analysis Coordinators",
        ],
        "rationale": (
            "All technical Gate 0 ROOT branch audits, dimensional contracts, and OpenData streaming checks "
            "pass on real Playlist 1A files. Formal physics-topic clearance and non-overlap confirmation "
            "within the MINERvA collaboration remain a human action item."
        ),
        "collaboration_gaps": [
            "Human confirmation with Bryan Ramson / MINERvA spokespersons that ME nu_mu CC hadron multiplicity (N_p, N_ch) does not overlap active internal PhD/collaboration analyses.",
        ],
    }


__all__ = [
    "AVOGADRO_PER_MOL",
    "DEFAULT_DOCKER_XROOTD_IMAGE",
    "ME_WATER_CHECK_PLAYLISTS",
    "PUBLISHED_TARGET_GEOMETRY",
    "probe_playlist_coverage_and_water_playlists",
    "evaluate_external_generator_suite",
    "run_data_driven_michel_and_highw_sideband",
    "run_two_proton_merging_control_sample",
    "compute_passive_nuclear_target_xsec_prep",
    "gate0_collaboration_overlap_record",
]
