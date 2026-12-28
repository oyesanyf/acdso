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

DEFAULT_PLAYLIST_1A_MC_1FILE = Path(
    r"C:\dataset\minerva\catalog\tutorial_ref\playlists\MAD_minervame1A_MC_xrd_1File.txt"
)
DEFAULT_PLAYLIST_1A_MC_ALL = Path(
    r"C:\dataset\minerva\catalog\tutorial_ref\playlists\MAD_minervame1A_MC_xrd.txt"
)
DEFAULT_OUTPUT_DIR = Path(r"C:\dataset\minerva\opendata_root")
DEFAULT_CHANNELS_DIR = Path(r"C:\dataset\minerva\channels")
DEFAULT_MANIFEST_NAME = "playlist1a_mc_manifest.json"
DEFAULT_TABLES_MANIFEST_NAME = "nuclear_tables_manifest.json"

INCOMMON_IGTF_CA_AIA_URL = "http://crt.sectigo.com/InCommonRSAIGTFServerCA3.crt"

MINERVA_CORE_RECO_BRANCHES: Tuple[str, ...] = (
    "eventID",
    "vtx",
    "isMinosMatchTrack",
    "MasterAnaDev_minos_trk_qp",
    "MasterAnaDev_leptonE",
    "muon_theta",
    "muon_theta_allNodes",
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
    "MasterAnaDev_proton_score1",
    "MasterAnaDev_pion_score1",
    "MasterAnaDev_proton_prongType",
    "MasterAnaDev_sec_protons_prongType",
    "MasterAnaDev_targetID",
    "MasterAnaDev_targetZ",
    "MasterAnaDev_target_code",
    "MasterAnaDev_vtx_module",
    "MasterAnaDev_vtx_plane",
    "MasterAnaDev_in_fiducial_area",
    "n_prongs",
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
    "mc_hornCurrent_cvweight",
    "truth_genie_wgt_MaCCQE",
    "truth_genie_wgt_NormCCQE",
    "truth_genie_wgt_NormCCRES",
    "truth_genie_wgt_NormDISCC",
    "truth_genie_wgt_MaRES",
    "truth_genie_wgt_MvRES",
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
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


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
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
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
        help="Maximum playlist entries to pull (default: 1).",
    )
    parser.add_argument(
        "--timeout-sec",
        type=int,
        default=900,
        help="Timeout in seconds for streaming/download operations.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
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
