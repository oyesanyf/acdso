"""Pull and verify MINERvA Phase 2 Playlist 1A GENIE 2.12 MC and nuclear-target reference tables.

Transport priority:
1. ``xrdcp`` (native XRootD CLI if installed)
2. ``pelican`` / OSDF HTTP
3. ``uproot`` + ``fsspec-xrootd`` remote streaming (or Docker-bridged XRootD streaming on Windows)
4. Fermilab dCache WebDAV (``https://fndcadoor.fnal.gov:2880/...`` / ``fndca1.fnal.gov:2880/...``)
   with verified TLS using ``certifi`` + InCommon RSA IGTF Server CA 3.

Safety & Provenance Invariants:
- Checks free disk space upfront and writes downloads/subsets atomically via ``<target>.part``.
- If downloading a full ~21.4 GB AnaTuple is disk- or bandwidth-constrained (or fails/times out),
  falls back cleanly to remote branch-filtered streaming / local ROOT subset caching via
  ``uproot`` + ``awkward``, recording exact provenance in ``playlist1a_mc_manifest.json``.
- Never fabricates MC or dummy data; fails loudly if no real MC can be reached.
- Never aliases unweighted GENIE 2.12.6 base MC as ``MnvTune v1`` when tune weights are absent.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

_SCRIPTS_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if _SCRIPTS_REPO_SRC.is_dir() and str(_SCRIPTS_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_REPO_SRC))

from acdso._subprocess import no_window_creationflags, no_window_startupinfo  # noqa: E402

DEFAULT_PLAYLIST_1A_MC_1FILE = Path(
    r"C:\dataset\minerva\catalog\tutorial_ref\playlists\MAD_minervame1A_MC_xrd_1File.txt"
)
DEFAULT_PLAYLIST_1A_MC_ALL = Path(
    r"C:\dataset\minerva\catalog\tutorial_ref\playlists\MAD_minervame1A_MC_xrd.txt"
)
DEFAULT_PLAYLIST_1A_DATA_ALL = Path(
    r"C:\dataset\minerva\catalog\tutorial_ref\playlists\MAD_minervame1A_DATA_xrd.txt"
)
DEFAULT_OUTPUT_DIR = Path(r"C:\dataset\minerva\opendata_root")
DEFAULT_CHANNELS_DIR = Path(r"C:\dataset\minerva\channels")
DEFAULT_MANIFEST_NAME = "playlist1a_mc_manifest.json"
DEFAULT_DATA_MANIFEST_NAME = "playlist1a_data_manifest.json"
DEFAULT_TABLES_MANIFEST_NAME = "nuclear_tables_manifest.json"
DEFAULT_DOCKER_XROOTD_IMAGE = "acdso-xrootd-worker:latest"

INCOMMON_IGTF_CA_AIA_URL = "http://crt.sectigo.com/InCommonRSAIGTFServerCA3.crt"

MINERVA_CORE_RECO_BRANCHES: Tuple[str, ...] = (
    "eventID",
    "vtx",
    "isMinosMatchTrack",
    "MasterAnaDev_minos_trk_qp",
    "MasterAnaDev_leptonE",
    "muon_theta",
    "muon_theta_allNodes",
    "MasterAnaDev_muon_P",
    "MasterAnaDev_muon_Px",
    "MasterAnaDev_muon_Py",
    "MasterAnaDev_muon_Pz",
    "MasterAnaDev_recoil_E",
    "MasterAnaDev_hadron_recoil",
    "MasterAnaDev_hadron_recoil_CCInc",
    "MasterAnaDev_hadron_recoil_default",
    "MasterAnaDev_recoil_passivecorrected",
    "MasterAnaDev_E",
    "MasterAnaDev_W",
    "MasterAnaDev_Q2",
    "MasterAnaDev_Q2_Inclusive",
    "MasterAnaDev_x",
    "MasterAnaDev_y",
    "recoil_summed_energy",
    "recoil_EInc",
    "recoilE_SplineCorrected",
    "qsquared_recoil",
    "W_exp",
    "phys_n_dead_discr_pair_upstream_prim_track_proj",
    # Primary proton & pion tracks + Birks / Bethe-Bloch / MEU / Mass systematic biases
    "MasterAnaDev_proton_score",
    "MasterAnaDev_proton_score1",
    "MasterAnaDev_proton_score2",
    "MasterAnaDev_proton_T_fromdEdx",
    "MasterAnaDev_proton_E_fromdEdx",
    "MasterAnaDev_proton_P_fromdEdx",
    "MasterAnaDev_proton_Px_fromdEdx",
    "MasterAnaDev_proton_Py_fromdEdx",
    "MasterAnaDev_proton_Pz_fromdEdx",
    "MasterAnaDev_proton_theta",
    "MasterAnaDev_proton_theta_fromdEdx",
    "MasterAnaDev_proton_prongType",
    "MasterAnaDev_proton_E_Birks_bias",
    "MasterAnaDev_proton_score1_Birks_bias",
    "MasterAnaDev_proton_E_BetheBloch_biasUp",
    "MasterAnaDev_proton_E_BetheBloch_biasDown",
    "MasterAnaDev_proton_score1_BetheBloch_biasUp",
    "MasterAnaDev_proton_score1_BetheBloch_biasDown",
    "MasterAnaDev_proton_E_MEU_biasUp",
    "MasterAnaDev_proton_E_MEU_biasDown",
    "MasterAnaDev_proton_score1_MEU_biasUp",
    "MasterAnaDev_proton_score1_MEU_biasDown",
    "MasterAnaDev_proton_E_Mass_biasUp",
    "MasterAnaDev_proton_E_Mass_biasDown",
    "MasterAnaDev_proton_score1_Mass_biasUp",
    "MasterAnaDev_proton_score1_Mass_biasDown",
    # Secondary proton/hadron tracks + systematic biases
    "MasterAnaDev_sec_protons_prongType",
    "MasterAnaDev_sec_protons_T_fromdEdx",
    "MasterAnaDev_sec_protons_T_fromCalo",
    "MasterAnaDev_sec_protons_E_fromdEdx",
    "MasterAnaDev_sec_protons_P_fromdEdx",
    "MasterAnaDev_sec_protons_Px_fromdEdx",
    "MasterAnaDev_sec_protons_Py_fromdEdx",
    "MasterAnaDev_sec_protons_Pz_fromdEdx",
    "MasterAnaDev_sec_protons_theta_fromdEdx",
    "MasterAnaDev_sec_protons_proton_scores",
    "MasterAnaDev_sec_protons_proton_scores1",
    "MasterAnaDev_sec_protons_proton_scores2",
    "MasterAnaDev_sec_protons_pion_scores",
    "MasterAnaDev_sec_protons_pion_scores1",
    "MasterAnaDev_sec_protons_E_Birks_bias",
    "MasterAnaDev_sec_protons_score1_Birks_bias",
    "MasterAnaDev_sec_protons_E_BetheBloch_biasUp",
    "MasterAnaDev_sec_protons_E_BetheBloch_biasDown",
    "MasterAnaDev_sec_protons_score1_BetheBloch_biasUp",
    "MasterAnaDev_sec_protons_score1_BetheBloch_biasDown",
    "MasterAnaDev_sec_protons_E_MEU_biasUp",
    "MasterAnaDev_sec_protons_E_MEU_biasDown",
    "MasterAnaDev_sec_protons_score1_MEU_biasUp",
    "MasterAnaDev_sec_protons_score1_MEU_biasDown",
    "MasterAnaDev_sec_protons_E_Mass_biasUp",
    "MasterAnaDev_sec_protons_E_Mass_biasDown",
    "MasterAnaDev_sec_protons_score1_Mass_biasUp",
    "MasterAnaDev_sec_protons_score1_Mass_biasDown",
    # Pion track branches
    "MasterAnaDev_pion_score",
    "MasterAnaDev_pion_score1",
    "MasterAnaDev_pion_score2",
    "MasterAnaDev_pion_T",
    "MasterAnaDev_pion_E",
    "MasterAnaDev_pion_P",
    "MasterAnaDev_pion_Px",
    "MasterAnaDev_pion_Py",
    "MasterAnaDev_pion_Pz",
    "MasterAnaDev_pion_theta",
    "MasterAnaDev_pion_E_Birks",
    # Detector / target / prong geometry
    "MasterAnaDev_targetID",
    "MasterAnaDev_targetZ",
    "MasterAnaDev_target_code",
    "MasterAnaDev_vtx_module",
    "MasterAnaDev_vtx_plane",
    "MasterAnaDev_in_fiducial_area",
    "n_prongs",
    "n_anchored_long_trk_prongs",
    "n_anchored_short_trk_prongs",
    "n_iso_trk_prongs",
    "prong_part_E",
    "prong_part_pid",
    "prong_part_score",
    "prong_axis_vector",
    "prong_dEdXMean",
    "prong_dEdXMeanFrontTracker",
    "prong_TotalVisE",
    "prong_CalCorrectedEnergy",
    "FailContainedProng",
    "HasNoBackExitingTracks",
    "VertexTrackMultiplicity",
    "improved_nmichel",
    # MC truth & GENIE kinematics
    "mc_incomingE",
    "mc_intType",
    "mc_targetZ",
    "mc_targetA",
    "mc_targetNucleus",
    "mc_current",
    "mc_incoming",
    "mc_vtx",
    "mc_Q2",
    "mc_w",
    "mc_Bjorkenx",
    "mc_Bjorkeny",
    "mc_primFSLepton",
    "mc_nFSPart",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
    # CV weights & real PPFX flux universe weights
    "wgt",
    "gen1_wgt",
    "mc_weight",
    "mc_cvweight_total",
    "mc_cvweight_totalFlux",
    "mc_cvweight_totalXsec",
    "mc_ppfx1_cvweight",
    "mc_hornCurrent_cvweight",
    "mc_wgt_ppfx1_Total",
    "mc_wgt_Flux_BeamFocus",
    # Real GENIE cross-section & FSI reweight universes
    "truth_genie_wgt_MaCCQE",
    "truth_genie_wgt_NormCCQE",
    "truth_genie_wgt_NormCCRES",
    "truth_genie_wgt_NormDISCC",
    "truth_genie_wgt_MaRES",
    "truth_genie_wgt_MvRES",
    "truth_genie_wgt_Rvn1pi",
    "truth_genie_wgt_Rvp1pi",
    "truth_genie_wgt_AGKYxF1pi",
    "truth_genie_wgt_FrAbs_N",
    "truth_genie_wgt_FrAbs_pi",
    "truth_genie_wgt_FrCEx_N",
    "truth_genie_wgt_FrCEx_pi",
    "truth_genie_wgt_FrInel_N",
    "truth_genie_wgt_FrInel_pi",
    "truth_genie_wgt_MFP_N",
    "truth_genie_wgt_MFP_pi",
)

MINERVA_CORE_TRUTH_BRANCHES: Tuple[str, ...] = (
    "eventID",
    "mc_incomingE",
    "mc_intType",
    "mc_targetZ",
    "mc_targetA",
    "mc_targetNucleus",
    "mc_current",
    "mc_incoming",
    "mc_vtx",
    "mc_Q2",
    "mc_w",
    "mc_Bjorkenx",
    "mc_Bjorkeny",
    "mc_primFSLepton",
    "mc_nFSPart",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
    "wgt",
    "gen1_wgt",
    "mc_weight",
    "mc_cvweight_total",
    "mc_cvweight_totalFlux",
    "mc_cvweight_totalXsec",
    "mc_ppfx1_cvweight",
    "mc_wgt_ppfx1_Total",
    "mc_wgt_Flux_BeamFocus",
    "truth_has_physics_event",
    "truth_pass_MasterAnaDev",
    "truth_is_fiducial",
    "truth_in_fiducial_area",
    "truth_targetID",
    "truth_targetZ",
    "truth_target_code",
    "truth_vtx_module",
    "truth_vtx_plane",
    "truth_muon_E",
    "truth_muon_px",
    "truth_muon_py",
    "truth_muon_pz",
    "truth_muon_theta",
    "truth_N_proton",
    "truth_N_pip",
    "truth_N_pim",
    "truth_N_pi0",
    "truth_reco_isMinosMatchTrack",
    "truth_reco_has_muon_charge",
    "truth_genie_wgt_MaCCQE",
    "truth_genie_wgt_NormCCQE",
    "truth_genie_wgt_NormCCRES",
    "truth_genie_wgt_NormDISCC",
    "truth_genie_wgt_MaRES",
    "truth_genie_wgt_MvRES",
    "truth_genie_wgt_Rvn1pi",
    "truth_genie_wgt_Rvp1pi",
    "truth_genie_wgt_AGKYxF1pi",
    "truth_genie_wgt_FrAbs_N",
    "truth_genie_wgt_FrAbs_pi",
    "truth_genie_wgt_FrCEx_N",
    "truth_genie_wgt_FrCEx_pi",
    "truth_genie_wgt_FrInel_N",
    "truth_genie_wgt_FrInel_pi",
    "truth_genie_wgt_MFP_N",
    "truth_genie_wgt_MFP_pi",
)

REQUIRED_CHANNEL_FAMILIES: Tuple[str, ...] = (
    "CCinc",
    "CCDIS",
    "CC0pi",
    "NukeCC0pi_2D",
    "NukeCC1pip",
    "CCcoh",
)


def parse_playlist_uris(playlist_path: Path) -> List[str]:
    """Read non-empty, non-comment URIs from a MINERvA playlist file."""
    if not playlist_path.is_file():
        raise FileNotFoundError(f"Playlist file not found: {playlist_path}")
    uris: List[str] = []
    for raw_line in playlist_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        uris.append(line)
    if not uris:
        raise ValueError(f"Playlist file contains no URIs: {playlist_path}")
    return uris


def xrootd_to_webdav_urls(uri: str) -> List[str]:
    """Translate a Fermilab ``root://...`` XRootD URI into candidate dCache WebDAV HTTPS URLs."""
    parsed = urlparse(uri)
    if parsed.scheme in ("http", "https"):
        return [uri]
    path = parsed.path if parsed.path.startswith("/") else f"/{parsed.path}"
    if not path or path == "/":
        return []
    hosts: List[str] = []
    if parsed.hostname:
        hosts.append(parsed.hostname)
    for fallback_host in ("fndcadoor.fnal.gov", "fndca1.fnal.gov"):
        if fallback_host not in hosts:
            hosts.append(fallback_host)
    return [f"https://{host}:2880{path}" for host in hosts]


def xrootd_to_osdf_urls(uri: str) -> List[str]:
    """Translate a Fermilab ``root://...`` URI into candidate Pelican / OSDF URLs."""
    parsed = urlparse(uri)
    path = parsed.path if parsed.path.startswith("/") else f"/{parsed.path}"
    if not path or path == "/":
        return []
    if parsed.scheme == "osdf":
        return [uri, f"https://osdf-director.osg-htc.org{path}"]
    candidates: List[str] = []
    if "/pnfs/fnal.gov/usr/" in path:
        rel = path.split("/pnfs/fnal.gov/usr/", 1)[1]
        candidates.append(f"osdf:///fermilab/{rel}")
        candidates.append(f"https://osdf-director.osg-htc.org/fermilab/{rel}")
    candidates.append(f"https://osdf-director.osg-htc.org{path}")
    return candidates


def ensure_free_disk_space(target_dir: Path, required_bytes: int) -> int:
    """Verify ``target_dir`` (or nearest existing ancestor) has at least ``required_bytes`` free."""
    if required_bytes < 0:
        raise ValueError(f"required_bytes must be non-negative, got {required_bytes}")
    probe = target_dir
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    if usage.free < required_bytes:
        raise RuntimeError(
            f"Insufficient free disk space at '{probe}': free={usage.free / 1e9:.2f} GB, "
            f"required={required_bytes / 1e9:.2f} GB."
        )
    return int(usage.free)


def build_fermilab_ssl_context(
    ca_bundle_path: Optional[Path] = None,
    *,
    allow_fetch_incommon_ca: bool = True,
    insecure: bool = False,
    timeout_sec: float = 10.0,
) -> ssl.SSLContext:
    """Build a verified TLS SSLContext for Fermilab dCache WebDAV (certifi + InCommon IGTF CA)."""
    if insecure:
        return ssl._create_unverified_context()

    if ca_bundle_path is not None and ca_bundle_path.is_file():
        return ssl.create_default_context(cafile=str(ca_bundle_path))

    base_ca_text = ""
    try:
        certifi = importlib.import_module("certifi")
        base_ca_text = Path(certifi.where()).read_text(encoding="utf-8")
    except Exception:
        base_ca_text = ""

    if allow_fetch_incommon_ca:
        try:
            req = urllib.request.Request(
                INCOMMON_IGTF_CA_AIA_URL,
                headers={"User-Agent": "acdso-minerva-phase2"},
            )
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                ca_der = resp.read()
            ca_pem = ssl.DER_cert_to_PEM_cert(ca_der)
            if ca_bundle_path is not None:
                ca_bundle_path.parent.mkdir(parents=True, exist_ok=True)
                ca_bundle_path.write_text(base_ca_text + "\n" + ca_pem, encoding="utf-8")
                return ssl.create_default_context(cafile=str(ca_bundle_path))
            ctx = ssl.create_default_context()
            if base_ca_text:
                ctx.load_verify_locations(cadata=base_ca_text)
            ctx.load_verify_locations(cadata=ca_pem)
            return ctx
        except Exception:
            pass

    if base_ca_text:
        return ssl.create_default_context(cadata=base_ca_text)
    return ssl.create_default_context()


def probe_available_backends() -> Dict[str, bool]:
    """Detect available local transport and ROOT streaming tools without mutating environment."""
    has_uproot = False
    has_awkward = False
    has_fsspec_xrootd = False
    try:
        importlib.import_module("uproot")
        has_uproot = True
    except Exception:
        pass
    try:
        importlib.import_module("awkward")
        has_awkward = True
    except Exception:
        pass
    try:
        importlib.import_module("fsspec_xrootd")
        has_fsspec_xrootd = True
    except Exception:
        pass
    return {
        "xrdcp": shutil.which("xrdcp") is not None,
        "pelican": shutil.which("pelican") is not None,
        "uproot": has_uproot,
        "awkward": has_awkward,
        "fsspec_xrootd": has_fsspec_xrootd,
        "docker": shutil.which("docker") is not None,
        "root": shutil.which("root") is not None,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_file_atomic(
    url: str,
    dest: Path,
    *,
    ssl_context: Optional[ssl.SSLContext] = None,
    timeout_sec: float = 30.0,
    min_free_bytes: int = 128 * 1024 * 1024,
) -> Path:
    """Download an HTTP/HTTPS file atomically via ``<dest>.part`` after checking free disk space."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "acdso-minerva-phase2"})

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_context) as resp:
            content_len_raw = resp.headers.get("Content-Length")
            content_len = int(content_len_raw) if content_len_raw and content_len_raw.isdigit() else 0
            required = max(min_free_bytes, content_len + 64 * 1024 * 1024)
            ensure_free_disk_space(dest.parent, required)

            with part_path.open("wb") as out_fh:
                while True:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    out_fh.write(buf)
        if part_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty payload from {url}")
        os.replace(part_path, dest)
        return dest
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise


def _probe_remote_http_size(
    url: str,
    *,
    ssl_context: Optional[ssl.SSLContext],
    timeout_sec: float = 15.0,
) -> Optional[int]:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "acdso-minerva-phase2"})
    with urllib.request.urlopen(req, timeout=timeout_sec, context=ssl_context) as resp:
        cl = resp.headers.get("Content-Length")
        return int(cl) if cl and cl.isdigit() else None


def _run_xrdcp_atomic(
    uri: str,
    dest: Path,
    *,
    timeout_sec: int = 1800,
    min_free_bytes: int = 24 * 1024 * 1024 * 1024,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(dest.parent, min_free_bytes)
    part_path = dest.with_name(dest.name + ".part")
    if part_path.exists():
        part_path.unlink()
    try:
        subprocess.run(
            ["xrdcp", "--force", "--nopbar", uri, str(part_path)],
            check=True,
            timeout=timeout_sec,
            capture_output=True,
            text=True,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if not part_path.is_file() or part_path.stat().st_size == 0:
            raise RuntimeError(f"xrdcp produced empty file at {part_path}")
        os.replace(part_path, dest)
        return dest
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise


def _run_pelican_atomic(
    osdf_url: str,
    dest: Path,
    *,
    timeout_sec: int = 1800,
    min_free_bytes: int = 24 * 1024 * 1024 * 1024,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(dest.parent, min_free_bytes)
    part_path = dest.with_name(dest.name + ".part")
    if part_path.exists():
        part_path.unlink()
    try:
        subprocess.run(
            ["pelican", "object", "get", osdf_url, str(part_path)],
            check=True,
            timeout=timeout_sec,
            capture_output=True,
            text=True,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if not part_path.is_file() or part_path.stat().st_size == 0:
            raise RuntimeError(f"pelican produced empty file at {part_path}")
        os.replace(part_path, dest)
        return dest
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise


def _build_subset_worker_script(
    uri: str,
    out_part_path_str: str,
    *,
    entry_stop: Optional[int],
    truth_entry_stop: Optional[int],
    reco_branches: Sequence[str],
    truth_branches: Sequence[str],
    timeout_sec: int,
) -> str:
    payload = {
        "uri": uri,
        "out_part": out_part_path_str,
        "entry_stop": entry_stop,
        "truth_entry_stop": truth_entry_stop,
        "reco_branches": list(reco_branches),
        "truth_branches": list(truth_branches),
        "timeout_sec": int(timeout_sec),
    }
    cfg_json = json.dumps(payload)
    return (
        "import json, os\n"
        "import numpy as np\n"
        "import uproot\n"
        f"cfg = json.loads({cfg_json!r})\n"
        "uri = cfg['uri']\n"
        "out_part = cfg['out_part']\n"
        "entry_stop = cfg['entry_stop']\n"
        "truth_entry_stop = cfg['truth_entry_stop']\n"
        "reco_req = cfg['reco_branches']\n"
        "truth_req = cfg['truth_branches']\n"
        "with uproot.open(uri, timeout=min(60, cfg['timeout_sec'])) as rf:\n"
        "    mad_tree = rf['MasterAnaDev']\n"
        "    remote_reco_total = int(mad_tree.num_entries)\n"
        "    mad_avail = [b for b in reco_req if b in mad_tree]\n"
        "    mad_missing = [b for b in reco_req if b not in mad_tree]\n"
        "    n_reco = remote_reco_total if entry_stop is None else min(int(entry_stop), remote_reco_total)\n"
        "    has_truth = 'Truth' in rf\n"
        "    remote_truth_total = int(rf['Truth'].num_entries) if has_truth else 0\n"
        "    tr_tree = rf['Truth'] if has_truth else None\n"
        "    tr_avail = [b for b in truth_req if b in tr_tree] if tr_tree is not None else []\n"
        "    if has_truth:\n"
        "        if truth_entry_stop is not None:\n"
        "            n_truth = min(int(truth_entry_stop), remote_truth_total)\n"
        "        elif entry_stop is not None and remote_reco_total > 0:\n"
        "            frac = float(n_reco) / float(remote_reco_total)\n"
        "            n_truth = max(1, min(remote_truth_total, int(round(remote_truth_total * frac))))\n"
        "        else:\n"
        "            n_truth = remote_truth_total\n"
        "    else:\n"
        "        n_truth = 0\n"
        "    meta_dict = {}\n"
        "    pot_used_full = None\n"
        "    pot_total_full = None\n"
        "    if 'Meta' in rf:\n"
        "        raw_meta = rf['Meta'].arrays(library='np')\n"
        "        scale = (float(n_reco) / float(remote_reco_total)) if remote_reco_total > 0 else 1.0\n"
        "        pot_used_full = float(np.asarray(raw_meta['POT_Used']).ravel()[0]) if 'POT_Used' in raw_meta else None\n"
        "        pot_total_full = float(np.asarray(raw_meta['POT_Total']).ravel()[0]) if 'POT_Total' in raw_meta else None\n"
        "        for mk, mv in raw_meta.items():\n"
        "            arr_m = np.asarray(mv, dtype=np.float64).copy()\n"
        "            if mk in ('POT_Used', 'POT_Total'):\n"
        "                arr_m = arr_m * scale\n"
        "            elif mk == 'Total_Reco_Entries':\n"
        "                arr_m = np.asarray([float(n_reco)], dtype=np.float64)\n"
        "            elif mk == 'Total_Truth_Entries':\n"
        "                arr_m = np.asarray([float(n_truth)], dtype=np.float64)\n"
        "            meta_dict[mk] = arr_m\n"
        "    with uproot.recreate(out_part) as out:\n"
        "        if meta_dict:\n"
        "            out['Meta'] = meta_dict\n"
        "        first_mad = True\n"
        "        for chunk in mad_tree.iterate(mad_avail, step_size=25000, entry_stop=n_reco, library='ak'):\n"
        "            d = {k: chunk[k] for k in chunk.fields}\n"
        "            if first_mad:\n"
        "                out['MasterAnaDev'] = d\n"
        "                first_mad = False\n"
        "            else:\n"
        "                out['MasterAnaDev'].extend(d)\n"
        "        if tr_tree is not None and n_truth > 0:\n"
        "            first_tr = True\n"
        "            for chunk in tr_tree.iterate(tr_avail, step_size=50000, entry_stop=n_truth, library='ak'):\n"
        "                d = {k: chunk[k] for k in chunk.fields}\n"
        "                if first_tr:\n"
        "                    out['Truth'] = d\n"
        "                    first_tr = False\n"
        "                else:\n"
        "                    out['Truth'].extend(d)\n"
        "print('SUBSET_META_JSON:' + json.dumps({\n"
        "    'remote_reco_entries': remote_reco_total,\n"
        "    'remote_truth_entries': remote_truth_total,\n"
        "    'cached_reco_entries': int(n_reco),\n"
        "    'cached_truth_entries': int(n_truth),\n"
        "    'pot_used_full': pot_used_full,\n"
        "    'pot_total_full': pot_total_full,\n"
        "    'missing_reco_branches': mad_missing,\n"
        "    'cached_reco_branches': len(mad_avail),\n"
        "    'cached_truth_branches': len(tr_avail),\n"
        "}))\n"
    )


def _docker_image_exists(image_name: str) -> bool:
    """Return True if a local Docker image tag is already cached."""
    if shutil.which("docker") is None:
        return False
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        return proc.returncode == 0
    except Exception:
        return False


def _build_batch_worker_script(
    jobs: Sequence[Mapping[str, Any]],
    *,
    entry_stop: Optional[int],
    truth_entry_stop: Optional[int],
    reco_branches: Sequence[str],
    truth_branches: Sequence[str],
    timeout_sec: int,
    workers: int,
    max_retries: int = 2,
) -> str:
    payload = {
        "jobs": [dict(j) for j in jobs],
        "entry_stop": entry_stop,
        "truth_entry_stop": truth_entry_stop,
        "reco_branches": list(reco_branches),
        "truth_branches": list(truth_branches),
        "timeout_sec": int(timeout_sec),
        "workers": max(1, int(workers)),
        "max_retries": max(1, int(max_retries)),
    }
    cfg_json = json.dumps(payload)
    return (
        "import concurrent.futures, json, os, time\n"
        "import numpy as np\n"
        "import uproot\n"
        f"CFG = json.loads({cfg_json!r})\n"
        "\n"
        "def _run_one(job):\n"
        "    uri = job['uri']\n"
        "    out_final = job['out_final']\n"
        "    out_part = out_final + '.part'\n"
        "    entry_stop = CFG['entry_stop']\n"
        "    truth_entry_stop = CFG['truth_entry_stop']\n"
        "    reco_req = CFG['reco_branches']\n"
        "    truth_req = CFG['truth_branches']\n"
        "    last_err = None\n"
        "    for attempt in range(1, CFG['max_retries'] + 1):\n"
        "        t0 = time.time()\n"
        "        try:\n"
        "            if os.path.exists(out_part):\n"
        "                os.remove(out_part)\n"
        "            with uproot.open(uri, timeout=min(90, CFG['timeout_sec'])) as rf:\n"
        "                mad_tree = rf['MasterAnaDev']\n"
        "                remote_reco_total = int(mad_tree.num_entries)\n"
        "                mad_avail = [b for b in reco_req if b in mad_tree]\n"
        "                mad_missing = [b for b in reco_req if b not in mad_tree]\n"
        "                n_reco = remote_reco_total if entry_stop is None else min(int(entry_stop), remote_reco_total)\n"
        "                has_truth = 'Truth' in rf\n"
        "                remote_truth_total = int(rf['Truth'].num_entries) if has_truth else 0\n"
        "                tr_tree = rf['Truth'] if has_truth else None\n"
        "                tr_avail = [b for b in truth_req if b in tr_tree] if tr_tree is not None else []\n"
        "                if has_truth:\n"
        "                    if truth_entry_stop is not None:\n"
        "                        n_truth = min(int(truth_entry_stop), remote_truth_total)\n"
        "                    elif entry_stop is not None and remote_reco_total > 0:\n"
        "                        frac = float(n_reco) / float(remote_reco_total)\n"
        "                        n_truth = max(1, min(remote_truth_total, int(round(remote_truth_total * frac))))\n"
        "                    else:\n"
        "                        n_truth = remote_truth_total\n"
        "                else:\n"
        "                    n_truth = 0\n"
        "                meta_dict = {}\n"
        "                pot_used_full = None\n"
        "                pot_total_full = None\n"
        "                if 'Meta' in rf:\n"
        "                    raw_meta = rf['Meta'].arrays(library='np')\n"
        "                    scale = (float(n_reco) / float(remote_reco_total)) if remote_reco_total > 0 else 1.0\n"
        "                    pot_used_full = float(np.asarray(raw_meta['POT_Used']).ravel()[0]) if 'POT_Used' in raw_meta else None\n"
        "                    pot_total_full = float(np.asarray(raw_meta['POT_Total']).ravel()[0]) if 'POT_Total' in raw_meta else None\n"
        "                    for mk, mv in raw_meta.items():\n"
        "                        arr_m = np.asarray(mv, dtype=np.float64).copy()\n"
        "                        if mk in ('POT_Used', 'POT_Total'):\n"
        "                            arr_m = arr_m * scale\n"
        "                        elif mk == 'Total_Reco_Entries':\n"
        "                            arr_m = np.asarray([float(n_reco)], dtype=np.float64)\n"
        "                        elif mk == 'Total_Truth_Entries':\n"
        "                            arr_m = np.asarray([float(n_truth)], dtype=np.float64)\n"
        "                        meta_dict[mk] = arr_m\n"
        "                with uproot.recreate(out_part) as out:\n"
        "                    if meta_dict:\n"
        "                        out['Meta'] = meta_dict\n"
        "                    first_mad = True\n"
        "                    for chunk in mad_tree.iterate(mad_avail, step_size=25000, entry_stop=n_reco, library='ak'):\n"
        "                        d = {k: chunk[k] for k in chunk.fields}\n"
        "                        if first_mad:\n"
        "                            out['MasterAnaDev'] = d\n"
        "                            first_mad = False\n"
        "                        else:\n"
        "                            out['MasterAnaDev'].extend(d)\n"
        "                    if tr_tree is not None and n_truth > 0:\n"
        "                        first_tr = True\n"
        "                        for chunk in tr_tree.iterate(tr_avail, step_size=50000, entry_stop=n_truth, library='ak'):\n"
        "                            d = {k: chunk[k] for k in chunk.fields}\n"
        "                            if first_tr:\n"
        "                                out['Truth'] = d\n"
        "                                first_tr = False\n"
        "                            else:\n"
        "                                out['Truth'].extend(d)\n"
        "            if not os.path.isfile(out_part) or os.path.getsize(out_part) == 0:\n"
        "                raise RuntimeError(f'Empty output for {uri}')\n"
        "            os.replace(out_part, out_final)\n"
        "            elapsed = time.time() - t0\n"
        "            size_mb = os.path.getsize(out_final) / (1024 * 1024)\n"
        "            print(f'[PULL OK] {os.path.basename(out_final)} reco={n_reco} truth={n_truth} size={size_mb:.1f}MB time={elapsed:.1f}s', flush=True)\n"
        "            return {\n"
        "                'ok': True,\n"
        "                'uri': uri,\n"
        "                'filename': os.path.basename(out_final),\n"
        "                'remote_reco_entries': remote_reco_total,\n"
        "                'remote_truth_entries': remote_truth_total,\n"
        "                'cached_reco_entries': int(n_reco),\n"
        "                'cached_truth_entries': int(n_truth),\n"
        "                'pot_used_full': pot_used_full,\n"
        "                'pot_total_full': pot_total_full,\n"
        "                'missing_reco_branches': mad_missing,\n"
        "                'cached_reco_branches': len(mad_avail),\n"
        "                'cached_truth_branches': len(tr_avail),\n"
        "                'elapsed_sec': round(elapsed, 2),\n"
        "            }\n"
        "        except Exception as exc:\n"
        "            last_err = str(exc)\n"
        "            if os.path.exists(out_part):\n"
        "                try:\n"
        "                    os.remove(out_part)\n"
        "                except OSError:\n"
        "                    pass\n"
        "            print(f'[PULL RETRY {attempt}] {os.path.basename(out_final)}: {last_err}', flush=True)\n"
        "            time.sleep(2.0 * attempt)\n"
        "    return {'ok': False, 'uri': uri, 'filename': os.path.basename(out_final), 'error': last_err}\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    jobs = CFG['jobs']\n"
        "    n_w = min(CFG['workers'], max(1, len(jobs)))\n"
        "    results = []\n"
        "    if n_w == 1:\n"
        "        results = [_run_one(j) for j in jobs]\n"
        "    else:\n"
        "        with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:\n"
        "            results = list(ex.map(_run_one, jobs))\n"
        "    print('BATCH_META_JSON:' + json.dumps(results), flush=True)\n"
    )


def stream_multi_subrun_batch(
    uri_dest_pairs: Sequence[Tuple[str, Path]],
    *,
    entry_stop: Optional[int] = None,
    truth_entry_stop: Optional[int] = None,
    reco_branches: Sequence[str] = MINERVA_CORE_RECO_BRANCHES,
    truth_branches: Sequence[str] = MINERVA_CORE_TRUTH_BRANCHES,
    workers: int = 4,
    timeout_sec: int = 3600,
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
    min_free_bytes: int = 4 * 1024 * 1024 * 1024,
) -> Dict[str, Dict[str, Any]]:
    """Concurrently stream a batch of remote ROOT subruns in a single Docker container or native pool."""
    if not uri_dest_pairs:
        return {}
    out_dir = uri_dest_pairs[0][1].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(out_dir, min_free_bytes)

    backends = probe_available_backends()
    all_remote = any(u.startswith("root://") for u, _ in uri_dest_pairs)
    use_native = ((not all_remote) or backends["fsspec_xrootd"]) and backends["uproot"] and backends["awkward"]

    batch_results: List[Dict[str, Any]] = []
    transport_used = ""

    if use_native:
        jobs = [{"uri": u, "out_final": str(d)} for u, d in uri_dest_pairs]
        with tempfile.TemporaryDirectory(prefix="acdso_xrootd_batch_") as tmp_dir:
            worker_file = Path(tmp_dir) / "batch_stream.py"
            worker_file.write_text(
                _build_batch_worker_script(
                    jobs,
                    entry_stop=entry_stop,
                    truth_entry_stop=truth_entry_stop,
                    reco_branches=reco_branches,
                    truth_branches=truth_branches,
                    timeout_sec=timeout_sec,
                    workers=workers,
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(worker_file)],
                check=True,
                timeout=timeout_sec,
                capture_output=True,
                text=True,
                creationflags=no_window_creationflags(),
                startupinfo=no_window_startupinfo(),
            )
            for line in proc.stdout.splitlines():
                if line.startswith("BATCH_META_JSON:"):
                    batch_results = json.loads(line.split("BATCH_META_JSON:", 1)[1])
        transport_used = "uproot_fsspec_xrootd_batch"
    elif backends["docker"]:
        use_cached = _docker_image_exists(docker_image)
        img_to_use = docker_image if use_cached else "python:3.12-slim"
        jobs = [{"uri": u, "out_final": f"/out/{d.name}"} for u, d in uri_dest_pairs]
        with tempfile.TemporaryDirectory(prefix="acdso_xrootd_batch_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            worker_file = tmp_path / "batch_stream.py"
            worker_file.write_text(
                _build_batch_worker_script(
                    jobs,
                    entry_stop=entry_stop,
                    truth_entry_stop=truth_entry_stop,
                    reco_branches=reco_branches,
                    truth_branches=truth_branches,
                    timeout_sec=timeout_sec,
                    workers=workers,
                ),
                encoding="utf-8",
            )
            if use_cached:
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "-v",
                    f"{tmp_path}:/work:ro",
                    "-v",
                    f"{out_dir}:/out",
                    img_to_use,
                    "python3",
                    "/work/batch_stream.py",
                ]
            else:
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "-v",
                    f"{tmp_path}:/work:ro",
                    "-v",
                    f"{out_dir}:/out",
                    img_to_use,
                    "bash",
                    "-c",
                    "pip install -q uproot awkward fsspec-xrootd numpy && python3 /work/batch_stream.py",
                ]
            proc = subprocess.run(
                cmd,
                check=False,
                timeout=timeout_sec,
                capture_output=True,
                text=True,
                creationflags=no_window_creationflags(),
                startupinfo=no_window_startupinfo(),
            )
            for line in (proc.stdout or "").splitlines():
                if line.startswith("BATCH_META_JSON:"):
                    batch_results = json.loads(line.split("BATCH_META_JSON:", 1)[1])
                elif line.startswith("[PULL"):
                    print(line, flush=True)
            if proc.returncode != 0 and not batch_results:
                tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-1500:]
                raise RuntimeError(f"Docker batch XRootD worker failed (exit {proc.returncode}): {tail}")
        transport_used = "docker_uproot_fsspec_xrootd_batch"
    else:
        raise RuntimeError("No native fsspec-xrootd or Docker backend available for batch XRootD streaming.")

    by_uri: Dict[str, Dict[str, Any]] = {}
    for item in batch_results:
        item_copy = dict(item)
        item_copy["transport_backend"] = transport_used
        by_uri[str(item_copy["uri"])] = item_copy
    return by_uri


def stream_branch_filtered_root_subset(
    uri: str,
    dest: Path,
    *,
    entry_stop: Optional[int] = None,
    truth_entry_stop: Optional[int] = None,
    reco_branches: Sequence[str] = MINERVA_CORE_RECO_BRANCHES,
    truth_branches: Sequence[str] = MINERVA_CORE_TRUTH_BRANCHES,
    timeout_sec: int = 600,
    use_docker_fallback: bool = True,
    min_free_bytes: int = 2 * 1024 * 1024 * 1024,
) -> Dict[str, Any]:
    """Stream required branches from ``uri`` via ``uproot``+XRootD and atomically write a local ROOT cache."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(dest.parent, min_free_bytes)
    part_path = dest.with_name(dest.name + ".part")
    if part_path.exists():
        part_path.unlink()

    backends = probe_available_backends()
    use_native = (
        (not uri.startswith("root://") or backends["fsspec_xrootd"])
        and backends["uproot"]
        and backends["awkward"]
    )

    meta_summary: Optional[Dict[str, Any]] = None
    transport_used = ""

    try:
        if use_native:
            worker_code = _build_subset_worker_script(
                uri,
                str(part_path),
                entry_stop=entry_stop,
                truth_entry_stop=truth_entry_stop,
                reco_branches=reco_branches,
                truth_branches=truth_branches,
                timeout_sec=timeout_sec,
            )
            ns: Dict[str, Any] = {}
            import io as _io
            import contextlib

            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(worker_code, "<subset_worker>", "exec"), ns)
            for line in buf.getvalue().splitlines():
                if line.startswith("SUBSET_META_JSON:"):
                    meta_summary = json.loads(line.split("SUBSET_META_JSON:", 1)[1])
            transport_used = "uproot_fsspec_xrootd" if uri.startswith("root://") else "uproot_http"
        elif use_docker_fallback and backends["docker"]:
            use_cached = _docker_image_exists(DEFAULT_DOCKER_XROOTD_IMAGE)
            with tempfile.TemporaryDirectory(prefix="acdso_xrootd_") as tmp_dir:
                tmp_path = Path(tmp_dir)
                worker_file = tmp_path / "stream_subset.py"
                container_part = f"/out/{part_path.name}"
                worker_code = _build_subset_worker_script(
                    uri,
                    container_part,
                    entry_stop=entry_stop,
                    truth_entry_stop=truth_entry_stop,
                    reco_branches=reco_branches,
                    truth_branches=truth_branches,
                    timeout_sec=timeout_sec,
                )
                worker_file.write_text(worker_code, encoding="utf-8")
                if use_cached:
                    cmd = [
                        "docker",
                        "run",
                        "--rm",
                        "-v",
                        f"{tmp_path}:/work:ro",
                        "-v",
                        f"{dest.parent}:/out",
                        DEFAULT_DOCKER_XROOTD_IMAGE,
                        "python3",
                        "/work/stream_subset.py",
                    ]
                else:
                    cmd = [
                        "docker",
                        "run",
                        "--rm",
                        "-v",
                        f"{tmp_path}:/work:ro",
                        "-v",
                        f"{dest.parent}:/out",
                        "python:3.12-slim",
                        "bash",
                        "-c",
                        "pip install -q uproot awkward fsspec-xrootd && python3 /work/stream_subset.py",
                    ]
                try:
                    proc = subprocess.run(
                        cmd,
                        check=True,
                        timeout=timeout_sec,
                        capture_output=True,
                        text=True,
                        creationflags=no_window_creationflags(),
                        startupinfo=no_window_startupinfo(),
                    )
                except subprocess.CalledProcessError as cpe:
                    err_tail = (cpe.stderr or cpe.stdout or "")[-1200:]
                    raise RuntimeError(
                        f"Docker XRootD worker failed (exit {cpe.returncode}): {err_tail}"
                    ) from cpe
                for line in proc.stdout.splitlines():
                    if line.startswith("SUBSET_META_JSON:"):
                        meta_summary = json.loads(line.split("SUBSET_META_JSON:", 1)[1])
                transport_used = "docker_uproot_fsspec_xrootd"
        else:
            raise RuntimeError(
                "No native uproot+fsspec-xrootd streaming backend or Docker fallback is available "
                f"for URI '{uri}'."
            )

        if not part_path.is_file() or part_path.stat().st_size == 0:
            raise RuntimeError(f"Subset streaming produced no output at '{part_path}'.")
        os.replace(part_path, dest)
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise

    result = dict(meta_summary or {})
    result["transport_backend"] = transport_used
    result["local_path"] = str(dest)
    return result


def inspect_mc_provenance(
    root_path: Path,
    *,
    source_uri: str,
    transport_backend: str,
    is_subset: bool,
    is_branch_filtered: bool,
    requested_entry_stop: Optional[int],
    remote_reco_entries: Optional[int] = None,
    remote_truth_entries: Optional[int] = None,
    pot_used_full: Optional[float] = None,
    pot_total_full: Optional[float] = None,
) -> Dict[str, Any]:
    """Verify real MC ROOT content, POT, GENIE 2.12 base branches, and MnvTune v1 weight presence."""
    if not root_path.is_file() or root_path.stat().st_size == 0:
        raise FileNotFoundError(f"Cached MC ROOT file missing or empty: {root_path}")

    uproot = importlib.import_module("uproot")
    np = importlib.import_module("numpy")

    with uproot.open(str(root_path)) as rf:
        keys = [str(k) for k in rf.keys()]
        if "MasterAnaDev" not in rf:
            raise ValueError(f"ROOT file '{root_path}' missing 'MasterAnaDev' TTree (keys={keys}).")
        mad = rf["MasterAnaDev"]
        mad_entries = int(getattr(mad, "num_entries", 0))
        if mad_entries <= 0:
            raise ValueError(f"MasterAnaDev TTree in '{root_path}' has 0 entries.")

        truth_entries = int(getattr(rf["Truth"], "num_entries", 0)) if "Truth" in rf else 0
        mad_branches = {str(b) for b in mad.keys()}

        pot_used: Optional[float] = None
        pot_total: Optional[float] = None
        if "Meta" in rf:
            meta_arr = rf["Meta"].arrays(library="np")
            if "POT_Used" in meta_arr and len(meta_arr["POT_Used"]) > 0:
                pot_used = float(np.asarray(meta_arr["POT_Used"]).ravel()[0])
            if "POT_Total" in meta_arr and len(meta_arr["POT_Total"]) > 0:
                pot_total = float(np.asarray(meta_arr["POT_Total"]).ravel()[0])

        genie_required = ("mc_incomingE", "mc_intType", "mc_targetZ")
        genie_base_mc_present = all(col in mad_branches for col in genie_required)
        if genie_base_mc_present:
            sample = mad.arrays(list(genie_required), entry_stop=min(32, mad_entries), library="np")
            genie_base_mc_present = all(
                bool(np.any(np.isfinite(np.asarray(sample[col], dtype=float)))) for col in genie_required
            )

        discovered_weight_branches = sorted(
            b
            for b in mad_branches
            if any(
                tok in b.lower()
                for tok in (
                    "wgt",
                    "weight",
                    "mnvtune",
                    "rpa",
                    "2p2h",
                    "nonres",
                    "ppfx",
                )
            )
            and not b.endswith("_sz")
        )

        cv_flux_candidates = ("wgt", "mc_cvweight_total", "mc_cvweight_totalFlux", "mc_ppfx1_cvweight")
        cv_flux_weights_present = any(c in mad_branches for c in cv_flux_candidates)

        # MnvTune v1 explicitly requires non-trivial cross-section / tune reweighting beyond GENIE base
        mnvtune_candidates = [
            b
            for b in discovered_weight_branches
            if any(
                tok in b.lower()
                for tok in (
                    "mnvtune",
                    "rpa",
                    "2p2h",
                    "nonres",
                    "wgt_flux_and_cv",
                    "mc_cvweight_totalxsec",
                )
            )
        ]
        mnvtune_v1_weights_present = False
        if mnvtune_candidates:
            sample_w = mad.arrays(mnvtune_candidates, entry_stop=min(64, mad_entries), library="np")
            for bname in mnvtune_candidates:
                vals = np.asarray(sample_w[bname], dtype=float).ravel()
                finite = vals[np.isfinite(vals)]
                if finite.size > 0 and bool(np.any(np.abs(finite - 1.0) > 1e-9)):
                    mnvtune_v1_weights_present = True
                    break

    return {
        "file_uri": source_uri,
        "local_path": str(root_path),
        "transport_backend": transport_backend,
        "is_subset": bool(is_subset),
        "is_branch_filtered": bool(is_branch_filtered),
        "entry_stop": requested_entry_stop,
        "masteranadev_entries": mad_entries,
        "truth_entries": truth_entries,
        "total_remote_reco_entries": remote_reco_entries or mad_entries,
        "total_remote_truth_entries": remote_truth_entries or truth_entries,
        "pot_used": pot_used,
        "pot_total": pot_total,
        "pot_used_full": pot_used_full if pot_used_full is not None else pot_used,
        "pot_total_full": pot_total_full if pot_total_full is not None else pot_total,
        "genie_base_mc_present": bool(genie_base_mc_present),
        "cv_flux_weights_present": bool(cv_flux_weights_present),
        "mnvtune_v1_weights_present": bool(mnvtune_v1_weights_present),
        "discovered_weight_branches": discovered_weight_branches,
        "bytes": int(root_path.stat().st_size),
        "sha256": _sha256_file(root_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }


def audit_and_fetch_nuclear_tables(
    channels_dir: Path = DEFAULT_CHANNELS_DIR,
    *,
    fetch_missing: bool = True,
    timeout_sec: float = 15.0,
) -> Dict[str, Any]:
    """Audit existing MINERvA/NUISANCE nuclear-target tables and fetch any missing official files."""
    if not channels_dir.exists():
        channels_dir.mkdir(parents=True, exist_ok=True)

    channel_status: Dict[str, Dict[str, Any]] = {}
    fetched_files: List[Dict[str, str]] = []
    errors: List[str] = []

    for family in REQUIRED_CHANNEL_FAMILIES:
        fam_dir = channels_dir / family
        existing = (
            sorted(str(p.relative_to(fam_dir)) for p in fam_dir.rglob("*") if p.is_file())
            if fam_dir.is_dir()
            else []
        )
        remote_names: List[str] = []
        missing_names: List[str] = []

        if fetch_missing:
            api_url = f"https://api.github.com/repos/NUISANCEMC/nuisance/contents/data/MINERvA/{family}"
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "acdso-minerva-phase2"})
                with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                    entries = json.loads(resp.read().decode("utf-8"))
                for item in entries:
                    if item.get("type") == "file" and item.get("name"):
                        fname = str(item["name"])
                        remote_names.append(fname)
                        local_target = fam_dir / fname
                        if not local_target.exists() and item.get("download_url"):
                            missing_names.append(fname)
                            download_file_atomic(
                                str(item["download_url"]),
                                local_target,
                                timeout_sec=timeout_sec,
                                min_free_bytes=16 * 1024 * 1024,
                            )
                            fetched_files.append(
                                {
                                    "family": family,
                                    "file": str(local_target),
                                    "source_url": str(item["download_url"]),
                                    "sha256": _sha256_file(local_target),
                                }
                            )
            except Exception as exc:
                errors.append(f"{family}: {exc}")

        channel_status[family] = {
            "local_file_count": len(existing) + sum(1 for f in fetched_files if f["family"] == family),
            "existing_sample": existing[:10],
            "remote_top_files_checked": len(remote_names),
            "fetched_missing": [f["file"] for f in fetched_files if f["family"] == family],
        }

    manifest = {
        "channels_dir": str(channels_dir),
        "required_families": list(REQUIRED_CHANNEL_FAMILIES),
        "all_families_present": all(
            channel_status[f]["local_file_count"] > 0 for f in REQUIRED_CHANNEL_FAMILIES
        ),
        "channel_status": channel_status,
        "fetched_files": fetched_files,
        "warnings": errors,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = channels_dir / DEFAULT_TABLES_MANIFEST_NAME
    _write_json_atomic(manifest_path, manifest)
    return manifest


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON atomically via ``<path>.part`` and ``os.replace`` so manifests are never corrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part_path = path.with_name(path.name + ".part")
    try:
        part_path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(part_path, path)
    except Exception:
        if part_path.exists():
            part_path.unlink()
        raise
    return path


def _is_meta_only_empty_subrun(root_path: Path) -> bool:
    """Return True if ``root_path`` is a valid 0-event ROOT cache containing only ``Meta``."""
    try:
        uproot = importlib.import_module("uproot")
        with uproot.open(str(root_path)) as rf:
            return "Meta" in rf and "MasterAnaDev" not in rf
    except Exception:
        return False


def _read_empty_subrun_record(root_path: Path, source_uri: str) -> Dict[str, Any]:
    uproot = importlib.import_module("uproot")
    np = importlib.import_module("numpy")
    pot_u: Optional[float] = None
    pot_t: Optional[float] = None
    with uproot.open(str(root_path)) as rf:
        if "Meta" in rf:
            m = rf["Meta"].arrays(library="np")
            if "POT_Used" in m:
                pot_u = float(np.asarray(m["POT_Used"]).ravel()[0])
            if "POT_Total" in m:
                pot_t = float(np.asarray(m["POT_Total"]).ravel()[0])
    return {
        "file_uri": source_uri,
        "local_path": str(root_path),
        "masteranadev_entries": 0,
        "pot_used": pot_u,
        "pot_total": pot_t,
        "bytes": int(root_path.stat().st_size),
        "reason": "zero_reco_entries_in_remote_subrun",
    }


def _cached_file_has_required_branches(root_path: Path, required_branches: Sequence[str]) -> bool:
    if _is_meta_only_empty_subrun(root_path):
        return True
    if not required_branches:
        return True
    try:
        uproot = importlib.import_module("uproot")
        with uproot.open(str(root_path)) as rf:
            if "MasterAnaDev" not in rf:
                return False
            avail = {str(b) for b in rf["MasterAnaDev"].keys()}
            return all(b in avail for b in required_branches)
    except Exception:
        return False


def pull_minerva_playlist_batch(
    *,
    playlist_path: Path,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    sample_type: str = "mc",
    max_files: int = 10,
    entry_stop: Optional[int] = None,
    workers: int = 4,
    force_refresh: bool = False,
    required_branches: Sequence[str] = (),
    manifest_name: Optional[str] = None,
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
    timeout_sec: int = 3600,
    preserve_existing_manifest: bool = True,
) -> Dict[str, Any]:
    """Pull a multi-subrun batch of real MINERvA Playlist 1A MC or DATA subruns concurrently."""
    stype = str(sample_type).strip().lower()
    if stype not in ("mc", "data"):
        raise ValueError(f"sample_type must be 'mc' or 'data', got {sample_type!r}")
    uris = parse_playlist_uris(playlist_path)[: max(1, int(max_files))]
    output_dir.mkdir(parents=True, exist_ok=True)
    backends = probe_available_backends()

    m_name = manifest_name or (DEFAULT_MANIFEST_NAME if stype == "mc" else DEFAULT_DATA_MANIFEST_NAME)
    manifest_path = output_dir / m_name
    key_name = "mc_files" if stype == "mc" else "data_files"
    existing_pulled_by_uri: Dict[str, Dict[str, Any]] = {}
    existing_empty_by_uri: Dict[str, Dict[str, Any]] = {}
    if preserve_existing_manifest and not force_refresh and manifest_path.is_file():
        try:
            old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old_m.get(key_name, []) or []:
                if isinstance(item, dict) and item.get("file_uri"):
                    lp = Path(str(item.get("local_path", "")))
                    if lp.is_file() and lp.stat().st_size > 0:
                        existing_pulled_by_uri[str(item["file_uri"])] = dict(item)
            for item in old_m.get("empty_subruns", []) or []:
                if isinstance(item, dict) and item.get("file_uri"):
                    existing_empty_by_uri[str(item["file_uri"])] = dict(item)
        except Exception:
            existing_pulled_by_uri = {}
            existing_empty_by_uri = {}

    to_pull: List[Tuple[str, Path]] = []
    cached_uris: Dict[str, Path] = {}
    for uri in uris:
        filename = Path(urlparse(uri).path).name or f"MasterAnaDev_{stype}_Playlist1A.root"
        dest = output_dir / filename
        if (
            dest.is_file()
            and dest.stat().st_size > 0
            and not force_refresh
            and _cached_file_has_required_branches(dest, required_branches)
        ):
            cached_uris[uri] = dest
        else:
            to_pull.append((uri, dest))

    batch_meta: Dict[str, Dict[str, Any]] = {}
    if to_pull:
        batch_meta = stream_multi_subrun_batch(
            to_pull,
            entry_stop=entry_stop,
            workers=workers,
            timeout_sec=timeout_sec,
            docker_image=docker_image,
        )

    pulled_files: List[Dict[str, Any]] = []
    empty_subruns: List[Dict[str, Any]] = []
    failed_files: List[Dict[str, Any]] = []
    for uri in uris:
        filename = Path(urlparse(uri).path).name or f"MasterAnaDev_{stype}_Playlist1A.root"
        dest = output_dir / filename
        if uri in cached_uris:
            if _is_meta_only_empty_subrun(dest):
                empty_subruns.append(_read_empty_subrun_record(dest, uri))
                continue
            prov = inspect_mc_provenance(
                dest,
                source_uri=uri,
                transport_backend="local_cache",
                is_subset=entry_stop is not None,
                is_branch_filtered=True,
                requested_entry_stop=entry_stop,
            )
            prov["sample_type"] = stype
            pulled_files.append(prov)
            continue

        meta = batch_meta.get(uri) or {}
        if not meta.get("ok") or not dest.is_file() or dest.stat().st_size == 0:
            failed_files.append({"file_uri": uri, "local_path": str(dest), "error": meta.get("error", "unknown")})
            continue

        remote_reco = int(meta.get("remote_reco_entries") or 0)
        cached_reco = int(meta.get("cached_reco_entries") or 0)
        if cached_reco == 0 or _is_meta_only_empty_subrun(dest):
            empty_subruns.append(_read_empty_subrun_record(dest, uri))
            continue

        is_subset = bool(entry_stop is not None and remote_reco > 0 and cached_reco < remote_reco)
        prov = inspect_mc_provenance(
            dest,
            source_uri=uri,
            transport_backend=str(meta.get("transport_backend", "docker_uproot_fsspec_xrootd_batch")),
            is_subset=is_subset,
            is_branch_filtered=True,
            requested_entry_stop=entry_stop,
            remote_reco_entries=meta.get("remote_reco_entries"),
            remote_truth_entries=meta.get("remote_truth_entries"),
            pot_used_full=meta.get("pot_used_full"),
            pot_total_full=meta.get("pot_total_full"),
        )
        prov["sample_type"] = stype
        pulled_files.append(prov)

    if not pulled_files and not existing_pulled_by_uri:
        raise RuntimeError(f"Failed to pull any real {stype.upper()} subruns from {playlist_path}. Failures: {failed_files}")

    if preserve_existing_manifest and not force_refresh:
        pulled_by_uri: Dict[str, Dict[str, Any]] = dict(existing_pulled_by_uri)
        for rec in pulled_files:
            pulled_by_uri[str(rec["file_uri"])] = rec
        pulled_files = list(pulled_by_uri.values())

        empty_by_uri: Dict[str, Dict[str, Any]] = dict(existing_empty_by_uri)
        for rec in empty_subruns:
            empty_by_uri[str(rec["file_uri"])] = rec
        empty_subruns = list(empty_by_uri.values())

    total_reco = sum(int(f["masteranadev_entries"]) for f in pulled_files)
    total_truth = sum(int(f["truth_entries"]) for f in pulled_files)
    total_pot_used = sum(float(f["pot_used"] or 0.0) for f in pulled_files)
    total_pot_total = sum(float(f["pot_total"] or 0.0) for f in pulled_files)
    total_bytes = sum(int(f["bytes"]) for f in pulled_files)

    manifest: Dict[str, Any] = {
        "sample_type": stype,
        "playlist_path": str(playlist_path),
        "output_dir": str(output_dir),
        "available_backends": backends,
        "n_files_requested": len(uris),
        "n_files_pulled": len(pulled_files),
        "n_empty_subruns": len(empty_subruns),
        "n_files_failed": len(failed_files),
        "aggregate_masteranadev_entries": total_reco,
        "aggregate_truth_entries": total_truth,
        "aggregate_pot_used": total_pot_used,
        "aggregate_pot_total": total_pot_total,
        "aggregate_bytes": total_bytes,
        key_name: pulled_files,
        "empty_subruns": empty_subruns,
        "failed_files": failed_files,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if stype == "mc" and pulled_files:
        manifest["primary_mc_file"] = pulled_files[0]
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


ME_OPENDATA_PLAYLISTS: Tuple[str, ...] = (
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


def probe_xrootd_opendata_playlists(
    *,
    playlists: Sequence[str] = ME_OPENDATA_PLAYLISTS,
    xrootd_host: str = "root://fndcadoor.fnal.gov:1095",
    base_path: str = "/pnfs/fnal.gov/usr/minerva/persistent/OpenData/MediumEnergy_FHC",
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
    timeout_sec: int = 45,
    sample_water_occupancy: bool = False,
    water_sample_entries: int = 20000,
) -> Dict[str, Any]:
    """Probe Fermilab OpenData XRootD availability for Playlist 1A and ME playlists 1B-1P.

    Strictly filters ``MasterAnaDev_*.root`` files (ignoring temporary ``.nfs*`` locks),
    uses bounded timeouts, and optionally samples ``mc_targetZ == 8`` inside ``[5170, 5420] mm``
    to distinguish water-empty vs water-filled playlists empirically.
    """
    backends = probe_available_backends()
    probe_code = (
        "import json\n"
        "import numpy as np\n"
        "from XRootD import client\n"
        f"HOST = {xrootd_host!r}\n"
        f"BASE = {base_path!r}\n"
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
        "uproot = None\n"
        "if SAMPLE_WATER:\n"
        "    import uproot as _up\n"
        "    uproot = _up\n"
        "for pl in PLAYLISTS:\n"
        "    dp = f'{BASE}/Data/Playlist{pl}'\n"
        "    mp = f'{BASE}/MC/StandardMC/Playlist{pl}'\n"
        "    sd, ld = fs.dirlist(dp, timeout=12)\n"
        "    sm, lm = fs.dirlist(mp, timeout=12)\n"
        "    d_files = sorted(e.name for e in ld if e.name.endswith('.root') and e.name.startswith('MasterAnaDev_')) if (sd.ok and ld) else []\n"
        "    m_files = sorted(e.name for e in lm if e.name.endswith('.root') and e.name.startswith('MasterAnaDev_')) if (sm.ok and lm) else []\n"
        "    rec = {\n"
        "        'data_dir_ok': bool(sd.ok),\n"
        "        'mc_dir_ok': bool(sm.ok),\n"
        "        'data_file_count': len(d_files),\n"
        "        'mc_file_count': len(m_files),\n"
        "        'data_sample_uri': f'{HOST}{dp}/{d_files[0]}' if d_files else None,\n"
        "        'mc_sample_uri': f'{HOST}{mp}/{m_files[0]}' if m_files else None,\n"
        "    }\n"
        "    if SAMPLE_WATER and m_files and uproot is not None:\n"
        "        try:\n"
        "            with uproot.open(rec['mc_sample_uri'], timeout=15) as rf:\n"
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

    if backends["docker"] and _docker_image_exists(docker_image):
        with tempfile.TemporaryDirectory(prefix="acdso_xrd_probe_") as tmp_dir:
            script_file = Path(tmp_dir) / "probe_xrd.py"
            script_file.write_text(probe_code, encoding="utf-8")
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
                        "/work/probe_xrd.py",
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
                    "errors": [f"Docker probe exit={proc.returncode}: {(proc.stderr or proc.stdout or '')[-400:]}"],
                }
            except Exception as exc:
                return {
                    "reachable": False,
                    "transport_backend": f"docker:{docker_image}",
                    "playlists": {},
                    "errors": [str(exc)],
                }

    return {
        "reachable": False,
        "transport_backend": "none_available",
        "playlists": {},
        "errors": [f"Docker image '{docker_image}' not available locally for XRootD probe."],
    }


def expand_playlist_1a_bounded(
    *,
    data_playlist_path: Path = DEFAULT_PLAYLIST_1A_DATA_ALL,
    mc_playlist_path: Path = DEFAULT_PLAYLIST_1A_MC_ALL,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    max_new_data: int = 0,
    max_new_mc: int = 0,
    max_bytes_budget: int = 8 * 1024 * 1024 * 1024,
    min_free_bytes: int = 20 * 1024 * 1024 * 1024,
    per_file_timeout_sec: int = 120,
    workers: int = 4,
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
) -> Dict[str, Any]:
    """Safely attempt bounded Playlist 1A expansion via branch-filtered ``.part`` writes and manifest preservation."""
    output_dir.mkdir(parents=True, exist_ok=True)
    free_bytes = ensure_free_disk_space(output_dir, int(min_free_bytes))

    data_uris = parse_playlist_uris(data_playlist_path) if data_playlist_path.is_file() else []
    mc_uris = parse_playlist_uris(mc_playlist_path) if mc_playlist_path.is_file() else []

    cached_data = [u for u in data_uris if (output_dir / Path(urlparse(u).path).name).is_file()]
    missing_data = [u for u in data_uris if (output_dir / Path(urlparse(u).path).name).is_file() is False]
    cached_mc = [u for u in mc_uris if (output_dir / Path(urlparse(u).path).name).is_file()]
    missing_mc = [u for u in mc_uris if (output_dir / Path(urlparse(u).path).name).is_file() is False]

    summary: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "free_disk_bytes": int(free_bytes),
        "max_bytes_budget": int(max_bytes_budget),
        "playlist_total_data": len(data_uris),
        "playlist_total_mc": len(mc_uris),
        "already_cached_data": len(cached_data),
        "already_cached_mc": len(cached_mc),
        "newly_pulled_data": [],
        "newly_pulled_mc": [],
        "skipped_reason": None,
        "errors": [],
    }

    req_data = max(0, int(max_new_data))
    req_mc = max(0, int(max_new_mc))
    if req_data == 0 and req_mc == 0:
        summary["skipped_reason"] = "probe_only_zero_new_files_requested"
        return summary

    # Rough conservative per-file byte estimates (~25 MB branch-filtered Data, ~5 GB branch-filtered MC)
    est_bytes = req_data * 30 * 1024 * 1024 + req_mc * 5 * 1024 * 1024 * 1024
    if est_bytes > int(max_bytes_budget):
        summary["skipped_reason"] = (
            f"Estimated expansion ({est_bytes / 1e9:.2f} GB) exceeds max_bytes_budget ({max_bytes_budget / 1e9:.2f} GB)."
        )
        return summary
    ensure_free_disk_space(output_dir, int(min_free_bytes) + est_bytes)

    if req_data > 0 and missing_data:
        targets_d = [(u, output_dir / Path(urlparse(u).path).name) for u in missing_data[:req_data]]
        try:
            res_d = stream_multi_subrun_batch(
                targets_d,
                workers=workers,
                timeout_sec=max(int(per_file_timeout_sec) * len(targets_d), 60),
                docker_image=docker_image,
                min_free_bytes=int(min_free_bytes),
            )
            summary["newly_pulled_data"] = [v for v in res_d.values() if v.get("ok")]
        except Exception as exc:
            summary["errors"].append(f"data_expansion: {exc}")

    if req_mc > 0 and missing_mc:
        targets_m = [(u, output_dir / Path(urlparse(u).path).name) for u in missing_mc[:req_mc]]
        try:
            res_m = stream_multi_subrun_batch(
                targets_m,
                workers=min(workers, 2),
                timeout_sec=max(int(per_file_timeout_sec) * len(targets_m), 120),
                docker_image=docker_image,
                min_free_bytes=int(min_free_bytes),
            )
            summary["newly_pulled_mc"] = [v for v in res_m.values() if v.get("ok")]
        except Exception as exc:
            summary["errors"].append(f"mc_expansion: {exc}")

    return summary


def pull_minerva_phase2_data(
    *,
    playlist_path: Path = DEFAULT_PLAYLIST_1A_MC_1FILE,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    channels_dir: Path = DEFAULT_CHANNELS_DIR,
    entry_stop: Optional[int] = None,
    full_download: bool = False,
    allow_docker_fallback: bool = True,
    fetch_missing_tables: bool = True,
    force_refresh: bool = False,
    max_files: int = 1,
    timeout_sec: int = 900,
) -> Dict[str, Any]:
    """Pull/stream Playlist 1A GENIE 2.12 MC and audit nuclear-target tables, returning manifest JSON."""
    uris = parse_playlist_uris(playlist_path)[: max(1, int(max_files))]
    output_dir.mkdir(parents=True, exist_ok=True)
    backends = probe_available_backends()
    ssl_ctx = build_fermilab_ssl_context(allow_fetch_incommon_ca=True)

    pulled_files: List[Dict[str, Any]] = []
    for uri in uris:
        filename = Path(urlparse(uri).path).name or "MasterAnaDev_mc_AnaTuple_Playlist1A.root"
        dest = output_dir / filename
        attempts: List[Dict[str, str]] = []

        if dest.is_file() and dest.stat().st_size > 0 and not force_refresh:
            try:
                prov = inspect_mc_provenance(
                    dest,
                    source_uri=uri,
                    transport_backend="local_cache",
                    is_subset=entry_stop is not None,
                    is_branch_filtered=True,
                    requested_entry_stop=entry_stop,
                )
                prov["attempts"] = [{"backend": "local_cache", "status": "reused"}]
                pulled_files.append(prov)
                continue
            except Exception as cache_exc:
                attempts.append({"backend": "local_cache", "status": f"invalid ({cache_exc})"})

        succeeded = False
        used_backend = ""
        subset_meta: Dict[str, Any] = {}
        is_subset = False
        is_branch_filtered = False

        # 1. Full file download via xrdcp / pelican / WebDAV only when explicitly requested
        if full_download:
            if backends["xrdcp"]:
                try:
                    _run_xrdcp_atomic(uri, dest, timeout_sec=timeout_sec)
                    used_backend = "xrdcp"
                    succeeded = True
                except Exception as exc:
                    attempts.append({"backend": "xrdcp", "status": f"failed ({exc})"})

            if not succeeded and backends["pelican"]:
                for osdf_url in xrootd_to_osdf_urls(uri):
                    if not osdf_url.startswith("osdf://"):
                        continue
                    try:
                        _run_pelican_atomic(osdf_url, dest, timeout_sec=timeout_sec)
                        used_backend = "pelican"
                        succeeded = True
                        break
                    except Exception as exc:
                        attempts.append({"backend": f"pelican:{osdf_url}", "status": f"failed ({exc})"})

            if not succeeded:
                for osdf_http in xrootd_to_osdf_urls(uri):
                    if not osdf_http.startswith("https://"):
                        continue
                    try:
                        download_file_atomic(osdf_http, dest, ssl_context=ssl_ctx, timeout_sec=30.0)
                        used_backend = "osdf_http"
                        succeeded = True
                        break
                    except Exception as exc:
                        attempts.append({"backend": f"osdf_http:{osdf_http}", "status": f"failed ({exc})"})

            if not succeeded:
                for wd_url in xrootd_to_webdav_urls(uri):
                    try:
                        download_file_atomic(wd_url, dest, ssl_context=ssl_ctx, timeout_sec=30.0)
                        used_backend = "webdav"
                        succeeded = True
                        break
                    except Exception as exc:
                        attempts.append({"backend": f"webdav:{wd_url}", "status": f"failed ({exc})"})

        # 2. Branch-filtered streaming / local ROOT subset caching fallback (default safe path for 21.6 GB tuple)
        if not succeeded:
            try:
                subset_meta = stream_branch_filtered_root_subset(
                    uri,
                    dest,
                    entry_stop=entry_stop,
                    timeout_sec=timeout_sec,
                    use_docker_fallback=allow_docker_fallback,
                )
                used_backend = str(subset_meta.get("transport_backend", "uproot_streaming"))
                remote_reco = int(subset_meta.get("remote_reco_entries") or 0)
                cached_reco = int(subset_meta.get("cached_reco_entries") or 0)
                is_subset = bool(entry_stop is not None and remote_reco > 0 and cached_reco < remote_reco)
                is_branch_filtered = True
                succeeded = True
                attempts.append({"backend": used_backend, "status": "ok"})
            except Exception as exc:
                attempts.append({"backend": "uproot_xrootd_stream", "status": f"failed ({exc})"})

        # 3. Last-resort WebDAV probe/streaming if XRootD streaming failed
        if not succeeded:
            for wd_url in xrootd_to_webdav_urls(uri):
                try:
                    _probe_remote_http_size(wd_url, ssl_context=ssl_ctx, timeout_sec=15.0)
                    download_file_atomic(wd_url, dest, ssl_context=ssl_ctx, timeout_sec=30.0)
                    used_backend = "webdav"
                    succeeded = True
                    attempts.append({"backend": f"webdav:{wd_url}", "status": "ok"})
                    break
                except Exception as exc:
                    attempts.append({"backend": f"webdav:{wd_url}", "status": f"failed ({exc})"})

        if not succeeded:
            raise RuntimeError(
                f"Failed to pull or stream real MINERvA MC from '{uri}'. Attempts: {attempts}"
            )

        prov = inspect_mc_provenance(
            dest,
            source_uri=uri,
            transport_backend=used_backend,
            is_subset=is_subset,
            is_branch_filtered=is_branch_filtered,
            requested_entry_stop=entry_stop,
            remote_reco_entries=subset_meta.get("remote_reco_entries"),
            remote_truth_entries=subset_meta.get("remote_truth_entries"),
            pot_used_full=subset_meta.get("pot_used_full"),
            pot_total_full=subset_meta.get("pot_total_full"),
        )
        prov["attempts"] = attempts
        pulled_files.append(prov)

    tables_manifest = audit_and_fetch_nuclear_tables(
        channels_dir,
        fetch_missing=fetch_missing_tables,
    )

    manifest = {
        "playlist_path": str(playlist_path),
        "output_dir": str(output_dir),
        "available_backends": backends,
        "mc_files": pulled_files,
        "primary_mc_file": pulled_files[0] if pulled_files else None,
        "nuclear_tables": tables_manifest,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = output_dir / DEFAULT_MANIFEST_NAME
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pull/cache real MINERvA Phase 2 Playlist 1A GENIE 2.12 MC and audit nuclear tables."
    )
    parser.add_argument(
        "--playlist",
        type=Path,
        default=DEFAULT_PLAYLIST_1A_MC_1FILE,
        help="Path to MINERvA MC playlist file (default: MAD_minervame1A_MC_xrd_1File.txt).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for cached MC ROOT file and manifest JSON.",
    )
    parser.add_argument(
        "--channels-dir",
        type=Path,
        default=DEFAULT_CHANNELS_DIR,
        help="Local MINERvA/NUISANCE nuclear-target channels directory.",
    )
    parser.add_argument(
        "--entry-stop",
        type=int,
        default=None,
        help="Optional max MasterAnaDev entries to cache (default: all entries in the file).",
    )
    parser.add_argument(
        "--full-download",
        action="store_true",
        help="Attempt full ~21.6 GB file download via xrdcp/pelican/WebDAV before branch-filtered streaming.",
    )
    parser.add_argument(
        "--no-docker",
        action="store_true",
        help="Disable Docker-bridged XRootD streaming fallback.",
    )
    parser.add_argument(
        "--no-fetch-tables",
        action="store_true",
        help="Skip fetching missing NUISANCE nuclear-target tables from GitHub.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-pull even if cached ROOT file already exists.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=1,
        help="Maximum MC playlist entries to pull (default: 1).",
    )
    parser.add_argument(
        "--data-playlist",
        type=Path,
        default=None,
        help="Optional MINERvA DATA playlist file (e.g. MAD_minervame1A_DATA_xrd.txt) for multi-subrun DATA pull.",
    )
    parser.add_argument(
        "--max-data-files",
        type=int,
        default=0,
        help="Number of DATA subruns to pull from --data-playlist (default: 0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent XRootD streaming workers for multi-subrun batch pulls (default: 4).",
    )
    parser.add_argument(
        "--docker-image",
        type=str,
        default=DEFAULT_DOCKER_XROOTD_IMAGE,
        help=f"Docker image with uproot/awkward/fsspec-xrootd pre-installed (default: {DEFAULT_DOCKER_XROOTD_IMAGE}).",
    )
    parser.add_argument(
        "--upgrade-branches",
        action="store_true",
        help="Re-pull cached subruns if they lack dedicated MasterAnaDev proton/Birks/PPFX/FSI branches.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=3600,
        help="Timeout in seconds for streaming/download operations.",
    )
    parser.add_argument(
        "--probe-coverage",
        action="store_true",
        help="Probe XRootD OpenData reachability across Playlist 1A and ME playlists 1B-1P.",
    )
    parser.add_argument(
        "--sample-water",
        action="store_true",
        help="During --probe-coverage, sample mc_targetZ==8 occupancy in [5170, 5420] mm.",
    )
    parser.add_argument(
        "--expand-bounded",
        action="store_true",
        help="Perform bounded Playlist 1A expansion respecting --max-new-data/--max-new-mc/--max-bytes-budget.",
    )
    parser.add_argument("--max-new-data", type=int, default=0, help="Max new DATA subruns for --expand-bounded.")
    parser.add_argument("--max-new-mc", type=int, default=0, help="Max new MC subruns for --expand-bounded.")
    parser.add_argument(
        "--max-bytes-budget",
        type=int,
        default=8 * 1024 * 1024 * 1024,
        help="Maximum estimated byte budget for --expand-bounded.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if bool(args.probe_coverage):
        probe_res = probe_xrootd_opendata_playlists(
            docker_image=str(args.docker_image),
            timeout_sec=min(int(args.timeout_sec), 120),
            sample_water_occupancy=bool(args.sample_water),
        )
        print(json.dumps(probe_res, indent=2))
        if not bool(args.expand_bounded):
            return 0
    if bool(args.expand_bounded):
        exp_res = expand_playlist_1a_bounded(
            data_playlist_path=args.data_playlist or DEFAULT_PLAYLIST_1A_DATA_ALL,
            mc_playlist_path=args.playlist if args.playlist != DEFAULT_PLAYLIST_1A_MC_1FILE else DEFAULT_PLAYLIST_1A_MC_ALL,
            output_dir=args.output_dir,
            max_new_data=int(args.max_new_data),
            max_new_mc=int(args.max_new_mc),
            max_bytes_budget=int(args.max_bytes_budget),
            per_file_timeout_sec=min(int(args.timeout_sec), 300),
            workers=int(args.workers),
            docker_image=str(args.docker_image),
        )
        print(json.dumps(exp_res, indent=2))
        return 0
    use_batch = int(args.max_files) > 1 or (args.data_playlist is not None and int(args.max_data_files) > 0)
    if use_batch:
        req_mc = (
            ("MasterAnaDev_proton_T_fromdEdx", "MasterAnaDev_sec_protons_T_fromdEdx", "mc_wgt_ppfx1_Total", "truth_genie_wgt_FrAbs_N")
            if bool(args.upgrade_branches)
            else ()
        )
        req_data = (
            ("MasterAnaDev_proton_T_fromdEdx", "MasterAnaDev_sec_protons_T_fromdEdx", "MasterAnaDev_proton_E_Birks_bias")
            if bool(args.upgrade_branches)
            else ()
        )
        if int(args.max_files) > 0:
            mc_manifest = pull_minerva_playlist_batch(
                playlist_path=args.playlist,
                output_dir=args.output_dir,
                sample_type="mc",
                max_files=int(args.max_files),
                entry_stop=args.entry_stop,
                workers=int(args.workers),
                force_refresh=bool(args.force_refresh),
                required_branches=req_mc,
                docker_image=str(args.docker_image),
                timeout_sec=int(args.timeout_sec),
            )
            print(
                f"[MC BATCH] pulled={mc_manifest['n_files_pulled']}/{mc_manifest['n_files_requested']} "
                f"reco={mc_manifest['aggregate_masteranadev_entries']:,} "
                f"truth={mc_manifest['aggregate_truth_entries']:,} "
                f"POT_Used={mc_manifest['aggregate_pot_used']:.4e} "
                f"manifest={mc_manifest['manifest_path']}"
            )
        if args.data_playlist is not None and int(args.max_data_files) > 0:
            data_manifest = pull_minerva_playlist_batch(
                playlist_path=args.data_playlist,
                output_dir=args.output_dir,
                sample_type="data",
                max_files=int(args.max_data_files),
                entry_stop=args.entry_stop,
                workers=max(int(args.workers), 6),
                force_refresh=bool(args.force_refresh),
                required_branches=req_data,
                docker_image=str(args.docker_image),
                timeout_sec=int(args.timeout_sec),
            )
            print(
                f"[DATA BATCH] pulled={data_manifest['n_files_pulled']}/{data_manifest['n_files_requested']} "
                f"reco={data_manifest['aggregate_masteranadev_entries']:,} "
                f"POT_Used={data_manifest['aggregate_pot_used']:.4e} "
                f"manifest={data_manifest['manifest_path']}"
            )
        if not bool(args.no_fetch_tables):
            audit_and_fetch_nuclear_tables(args.channels_dir, fetch_missing=True)
        return 0

    manifest = pull_minerva_phase2_data(
        playlist_path=args.playlist,
        output_dir=args.output_dir,
        channels_dir=args.channels_dir,
        entry_stop=args.entry_stop,
        full_download=bool(args.full_download),
        allow_docker_fallback=not bool(args.no_docker),
        fetch_missing_tables=not bool(args.no_fetch_tables),
        force_refresh=bool(args.force_refresh),
        max_files=int(args.max_files),
        timeout_sec=int(args.timeout_sec),
    )
    print(json.dumps(manifest["primary_mc_file"], indent=2))
    print(f"Manifest written to: {manifest['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
