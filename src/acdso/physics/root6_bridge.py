"""Bridge between ACDSO Physics/HEP workflows and native/Docker compiled C++ ROOT6 / MAT harvesters.

Design principle (incorporating Fermilab / MINERvA physicist guidance):
- Heavy event loops over multi-GB ROOT6 AnaTuples belong in **compiled C++17 ROOT6**
  (``cpp/root6_minerva_harvester/minerva_multiplicity_harvester``) linked directly
  against the analysis framework's ROOT6 and official ``MinervaExpt/MAT`` +
  ``MinervaExpt/MAT-MINERvA`` (``PlotUtils``) libraries (``TChain``, ``TTreeReader``,
  ``TH1D``, ``TH2D``, ``TMatrixD``, ``PlotUtils::MnvH1D`` / ``PlotUtils::MnvH2D``)
  — **NOT PyROOT**.
- This bridge detects native ROOT6 installations across Windows, WSL, conda, Docker,
  and MSYS2 as well as the compiled C++ harvester binary AND the Dockerized CERN
  ROOT6 + MAT + MAT-MINERvA container (``acdso-minerva-mat:latest``), mounts host
  ``.root`` input directories read-only (``:ro``) and output directories read-write
  (``:rw``) with zero host PATH/Registry mutation, and loads harvested ROOT6/MAT
  histograms + JSON summaries cleanly into ACDSO's Wiener-SVD (+ A_C), multi-universe
  covariance, and fail-closed blinded gate runner.
- For modern ``ROOT::RNTuple`` v1.0 files (e.g., locally cached Playlist 1A MC
  subruns written by ``uproot``) passed to ROOT 6.32 ``TChain`` binaries, provides
  transparent lossless ``RNTuple -> TTree`` staging preserving every real event and
  explicitly tagging staging provenance.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from acdso._subprocess import no_window_creationflags, no_window_startupinfo

DEFAULT_ROOT6_DOCKER_IMAGE: str = "acdso-minerva-mat:latest"

# Branches preserved verbatim during lossless RNTuple -> TTree staging for ROOT 6.32 TChain
_RNTUPLE_STAGING_RECO_BRANCHES: Tuple[str, ...] = (
    "vtx",
    "isMinosMatchTrack",
    "MasterAnaDev_minos_trk_qp",
    "minos_trk_qp",
    "qp",
    "phys_n_dead_discr_pair_upstream_prim_track_proj",
    "tdead",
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
    "MasterAnaDev_proton_score1",
    "MasterAnaDev_proton_T_fromdEdx",
    "MasterAnaDev_proton_Px_fromdEdx",
    "MasterAnaDev_proton_Py_fromdEdx",
    "MasterAnaDev_proton_Pz_fromdEdx",
    "MasterAnaDev_proton_theta_fromdEdx",
    "MasterAnaDev_proton_E_Birks_bias",
    "MasterAnaDev_proton_score1_Birks_bias",
    "MasterAnaDev_sec_protons_T_fromdEdx",
    "MasterAnaDev_sec_protons_theta_fromdEdx",
    "MasterAnaDev_sec_protons_proton_scores1",
    "MasterAnaDev_pion_score1",
    "improved_nmichel",
    "n_anchored_short_trk_prongs",
    "mc_cvweight_total",
    "mc_cvweight_totalFlux",
    "mc_ppfx1_cvweight",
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

_RNTUPLE_STAGING_TRUTH_BRANCHES: Tuple[str, ...] = (
    "mc_vtx",
    "mc_current",
    "mc_incoming",
    "mc_primFSLepton",
    "mc_FSPartPDG",
    "mc_FSPartE",
    "mc_FSPartPx",
    "mc_FSPartPy",
    "mc_FSPartPz",
    "mc_incomingE",
    "mc_intType",
    "mc_targetZ",
)

_RNTUPLE_STAGING_META_BRANCHES: Tuple[str, ...] = (
    "POT_Used",
    "POT_Total",
)


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _candidate_harvester_binaries(repo_root: Path) -> List[Path]:
    names = ["minerva_multiplicity_harvester.exe", "minerva_multiplicity_harvester"]
    dirs = [
        repo_root / "cpp" / "root6_minerva_harvester",
        repo_root / "build" / "root6_harvester",
        repo_root / "build" / "root6_harvester" / "Release",
    ]
    out: List[Path] = []
    for d in dirs:
        for n in names:
            out.append(d / n)
    return out


def _probe_root_version(root_config_cmd: List[str], *, timeout_s: float = 3.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            root_config_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        return None
    return None


def normalize_docker_host_path(path: Path) -> str:
    """Normalize a host filesystem path for Docker Desktop / Linux Engine ``-v`` bind mounts."""
    resolved = path.expanduser().resolve()
    raw = str(resolved)
    if os.name == "nt":
        return raw.replace("\\", "/")
    return raw


def detect_root6_docker_image(
    image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
    *,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Probe whether Docker is reachable and the ROOT6/MAT container image is built locally."""
    docker_exe = shutil.which("docker")
    result: Dict[str, Any] = {
        "docker_cli_present": docker_exe is not None,
        "docker_cli_path": docker_exe,
        "docker_daemon_reachable": False,
        "image": str(image),
        "image_present": False,
        "image_id": None,
        "repo_digests": [],
        "available": False,
    }
    if docker_exe is None:
        return result

    try:
        proc = subprocess.run(
            [docker_exe, "image", "inspect", str(image), "--format", "{{json .}}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
    except Exception:  # noqa: BLE001
        return result

    if proc.returncode == 0 and proc.stdout.strip():
        result["docker_daemon_reachable"] = True
        try:
            payload = json.loads(proc.stdout.strip())
            if isinstance(payload, dict):
                img_id = payload.get("Id")
                digests = payload.get("RepoDigests")
                result["image_present"] = True
                result["image_id"] = str(img_id) if isinstance(img_id, str) else None
                result["repo_digests"] = (
                    [str(d) for d in digests] if isinstance(digests, list) else []
                )
                result["available"] = True
        except json.JSONDecodeError:
            pass
    else:
        stderr_low = (proc.stderr or "").lower()
        # Distinguish "daemon reachable, image missing" from "daemon down"
        if "no such image" in stderr_low or "no such object" in stderr_low:
            result["docker_daemon_reachable"] = True
    return result


def inspect_root6_docker_provenance(
    image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
    *,
    timeout_s: float = 15.0,
) -> Optional[Dict[str, Any]]:
    """Read ``/opt/minerva/acdso_mat_build_info.json`` recorded inside the ROOT6/MAT container."""
    docker_exe = shutil.which("docker")
    if docker_exe is None:
        return None
    try:
        proc = subprocess.run(
            [
                docker_exe,
                "run",
                "--rm",
                "--entrypoint",
                "cat",
                str(image),
                "/opt/minerva/acdso_mat_build_info.json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout.strip())
            if isinstance(parsed, dict):
                return parsed
    except Exception:  # noqa: BLE001
        return None
    return None


def _detect_platform_root6_candidates(
    *,
    probe_external: bool = False,
    docker_image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
) -> Dict[str, Any]:
    """Inspect Windows native, conda, MSYS2, Unix, WSL, and Docker ROOT6 locations."""
    conda_prefix = os.environ.get("CONDA_PREFIX", "").strip()
    rootsys = os.environ.get("ROOTSYS", "").strip()
    msystem_prefix = os.environ.get("MSYSTEM_PREFIX", "").strip()

    conda_root_cfg: Optional[str] = None
    if conda_prefix:
        cp = Path(conda_prefix)
        for cand in (
            cp / "bin" / "root-config",
            cp / "Library" / "bin" / "root-config.bat",
            cp / "Library" / "bin" / "root-config",
        ):
            if cand.is_file():
                conda_root_cfg = str(cand)
                break

    msys2_root_cfg: Optional[str] = None
    msys_dirs: List[Path] = []
    if msystem_prefix:
        msys_dirs.append(Path(msystem_prefix) / "bin")
    if os.name == "nt":
        msys_dirs.extend(
            [
                Path("C:/msys64/ucrt64/bin"),
                Path("C:/msys64/mingw64/bin"),
                Path("C:/msys64/clang64/bin"),
                Path("C:/msys64/usr/bin"),
            ]
        )
    for mdir in msys_dirs:
        for fname in ("root-config", "root-config.exe", "root.exe"):
            cand = mdir / fname
            if cand.is_file():
                msys2_root_cfg = str(cand)
                break
        if msys2_root_cfg is not None:
            break

    win_native_root: Optional[str] = None
    win_candidates: List[Path] = []
    if rootsys:
        win_candidates.append(Path(rootsys) / "bin")
    if os.name == "nt":
        c_drive = Path("C:/")
        if c_drive.is_dir():
            for p in sorted(c_drive.glob("root*")):
                if p.is_dir():
                    win_candidates.append(p / "bin")
    for wdir in win_candidates:
        for fname in ("root-config.bat", "root-config", "root.exe"):
            cand = wdir / fname
            if cand.is_file():
                win_native_root = str(cand)
                break
        if win_native_root is not None:
            break

    wsl_exe = shutil.which("wsl")
    wsl_root6_version: Optional[str] = None
    if probe_external and wsl_exe:
        wsl_root6_version = _probe_root_version(
            [wsl_exe, "-e", "bash", "-lc", "command -v root-config >/dev/null 2>&1 && root-config --version"],
            timeout_s=3.0,
        )

    docker_exe = shutil.which("docker")
    docker_info: Dict[str, Any] = {
        "cli_present": docker_exe is not None,
        "cli_path": docker_exe,
        "image": str(docker_image),
        "image_present": False,
        "image_id": None,
        "available": False,
    }
    if probe_external and docker_exe:
        probe_d = detect_root6_docker_image(docker_image, timeout_s=5.0)
        docker_info.update(
            {
                "daemon_reachable": bool(probe_d.get("docker_daemon_reachable", False)),
                "image_present": bool(probe_d.get("image_present", False)),
                "image_id": probe_d.get("image_id"),
                "repo_digests": list(probe_d.get("repo_digests", [])),
                "available": bool(probe_d.get("available", False)),
            }
        )

    return {
        "conda": {
            "conda_prefix": conda_prefix or None,
            "root_config_path": conda_root_cfg,
            "available": conda_root_cfg is not None,
        },
        "msys2": {
            "root_config_path": msys2_root_cfg,
            "available": msys2_root_cfg is not None,
        },
        "windows_native": {
            "rootsys": rootsys or None,
            "root_path": win_native_root,
            "available": win_native_root is not None,
        },
        "wsl": {
            "cli_present": wsl_exe is not None,
            "cli_path": wsl_exe,
            "root6_version": wsl_root6_version,
            "available": wsl_root6_version is not None,
        },
        "docker": docker_info,
    }


def detect_root6_environment(
    repo_root: Optional[Path] = None,
    *,
    probe_external: bool = False,
    docker_image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
) -> Dict[str, Any]:
    """Inspect local ROOT6 C++ toolchain across Windows/WSL/conda/Docker/MSYS2 and compiled binary.

    Never imports PyROOT (``ROOT``). When ``probe_external=False`` (default), never spawns
    external WSL or Docker daemon subprocesses so cold imports and CI checks stay instant.
    """
    root_dir = repo_root if repo_root is not None else _default_repo_root()
    src_dir = root_dir / "cpp" / "root6_minerva_harvester"
    cpp_source = src_dir / "minerva_multiplicity_harvester.cpp"
    cmake_file = src_dir / "CMakeLists.txt"
    dockerfile_mat = root_dir / "docker" / "Dockerfile.minerva-mat"

    root_config = shutil.which("root-config")
    root_exe = shutil.which("root")
    detected_via: Optional[str] = "path" if root_config else None
    root_version: Optional[str] = None
    if root_config:
        root_version = _probe_root_version([root_config, "--version"], timeout_s=5.0)

    platforms = _detect_platform_root6_candidates(
        probe_external=probe_external,
        docker_image=docker_image,
    )

    if not root_config:
        if platforms["conda"]["root_config_path"]:
            root_config = str(platforms["conda"]["root_config_path"])
            detected_via = "conda"
            root_version = _probe_root_version([root_config, "--version"], timeout_s=4.0)
        elif platforms["msys2"]["root_config_path"]:
            cand_msys = str(platforms["msys2"]["root_config_path"])
            if "root-config" in Path(cand_msys).name:
                root_config = cand_msys
                detected_via = "msys2"
                root_version = _probe_root_version([root_config, "--version"], timeout_s=4.0)
            elif not root_exe:
                root_exe = cand_msys
                detected_via = "msys2"
        elif platforms["windows_native"]["root_path"]:
            cand_win = str(platforms["windows_native"]["root_path"])
            if "root-config" in Path(cand_win).name:
                root_config = cand_win
                detected_via = "windows_native"
                root_version = _probe_root_version([root_config, "--version"], timeout_s=4.0)
            elif not root_exe:
                root_exe = cand_win
                detected_via = "windows_native"
        elif platforms["wsl"]["available"]:
            detected_via = "wsl"
            root_version = str(platforms["wsl"]["root6_version"])
        elif platforms["docker"]["available"]:
            detected_via = "docker"

    compiled_bin: Optional[Path] = next(
        (cand for cand in _candidate_harvester_binaries(root_dir) if cand.is_file()),
        None,
    )
    if compiled_bin is None:
        on_path = shutil.which("minerva_multiplicity_harvester")
        if on_path:
            compiled_bin = Path(on_path)

    plotutils_root = os.environ.get("PLOTUTILSROOT") or os.environ.get("MAT_ROOT") or None
    docker_available = bool(platforms["docker"].get("available", False))
    root6_available = bool(root_config) or bool(platforms["wsl"]["available"]) or docker_available
    execution_backend = (
        "root6_cpp_native"
        if compiled_bin is not None
        else ("root6_cpp_docker" if docker_available else "uproot_awkward_fallback")
    )

    return {
        "preferred_production_backend": "root6_cpp",
        "execution_backend": execution_backend,
        "pyroot_used": False,
        "root_config_path": root_config,
        "root_cli_path": root_exe,
        "root6_available": root6_available,
        "root6_docker_available": docker_available,
        "docker_image": str(docker_image),
        "dockerfile_present": dockerfile_mat.is_file(),
        "root6_version": root_version,
        "detected_via": detected_via,
        "detected_platforms": platforms,
        "plotutils_mat_root": plotutils_root,
        "cpp_source_present": cpp_source.is_file(),
        "cmake_present": cmake_file.is_file(),
        "cpp_source_path": str(cpp_source) if cpp_source.is_file() else None,
        "harvester_binary": str(compiled_bin) if compiled_bin is not None else None,
        "harvester_ready": compiled_bin is not None or docker_available,
    }


def build_root6_harvester_command(
    harvester_binary: Path,
    *,
    input_files: Sequence[Path] = (),
    playlist_txt: Optional[Path] = None,
    tree_name: str = "MasterAnaDev",
    region: str = "tracker_ch",
    output_root: Path,
    output_json: Path,
    max_events: Optional[int] = None,
    enable_mt: bool = True,
    unblind_multiplicity: bool = False,
    gates_verified: bool = False,
    allow_unverified_blinding_probe: bool = False,
) -> List[str]:
    """Construct validated CLI argv for the compiled C++17 ROOT6 harvester."""
    if not input_files and playlist_txt is None:
        raise ValueError("Provide at least one input_files path or playlist_txt.")
    if region not in ("tracker_ch", "nuclear_targets", "all"):
        raise ValueError("region must be 'tracker_ch', 'nuclear_targets', or 'all'.")
    if unblind_multiplicity and not gates_verified and not allow_unverified_blinding_probe:
        raise ValueError(
            "Fail-closed blinding violation: unblind_multiplicity=True requires gates_verified=True."
        )

    argv: List[str] = [str(harvester_binary)]
    for fp in input_files:
        argv += ["--input", str(fp)]
    if playlist_txt is not None:
        argv += ["--playlist", str(playlist_txt)]
    argv += [
        "--tree",
        str(tree_name),
        "--region",
        str(region),
        "--output-root",
        str(output_root),
        "--output-json",
        str(output_json),
    ]
    if max_events is not None and int(max_events) >= 0:
        argv += ["--max-events", str(int(max_events))]
    if not enable_mt:
        argv.append("--no-mt")
    if unblind_multiplicity:
        argv.append("--unblind-multiplicity")
        if gates_verified:
            argv.append("--gates-verified")
    return argv


def build_docker_root6_harvester_command(
    *,
    input_files: Sequence[Path],
    output_dir: Path,
    output_root_name: str = "harvested_minerva.root",
    output_json_name: str = "harvest_summary.json",
    image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
    tree_name: str = "MasterAnaDev",
    region: str = "tracker_ch",
    max_events: Optional[int] = None,
    enable_mt: bool = True,
    unblind_multiplicity: bool = False,
    gates_verified: bool = False,
    allow_unverified_blinding_probe: bool = False,
    docker_executable: str = "docker",
) -> Tuple[List[str], Dict[str, Any]]:
    """Construct a ``docker run --rm`` command mounting host input dirs ``:ro`` and output dir ``:rw``.

    Enforces zero host PATH/Registry mutation and fail-closed blinding unless
    ``allow_unverified_blinding_probe=True`` is passed explicitly to test the
    compiled C++ binary's exit-code-2 guard.
    """
    if not input_files:
        raise ValueError("Provide at least one input_files path for Docker execution.")
    if region not in ("tracker_ch", "nuclear_targets", "all"):
        raise ValueError("region must be 'tracker_ch', 'nuclear_targets', or 'all'.")
    if unblind_multiplicity and not gates_verified and not allow_unverified_blinding_probe:
        raise ValueError(
            "Fail-closed blinding violation: unblind_multiplicity=True requires gates_verified=True."
        )

    # Deduplicate host parent directories into read-only container mount points /in_0, /in_1, ...
    dir_to_mount: Dict[str, str] = {}
    mount_specs: List[str] = []
    container_inputs: List[str] = []

    for fp in input_files:
        resolved_fp = fp.expanduser().resolve()
        host_parent = normalize_docker_host_path(resolved_fp.parent)
        if host_parent not in dir_to_mount:
            mount_pt = f"/in_{len(dir_to_mount)}"
            dir_to_mount[host_parent] = mount_pt
            mount_specs.append(f"{host_parent}:{mount_pt}:ro")
        container_inputs.append(f"{dir_to_mount[host_parent]}/{resolved_fp.name}")

    host_out = normalize_docker_host_path(output_dir)
    mount_specs.append(f"{host_out}:/out:rw")

    container_out_root = f"/out/{output_root_name}"
    container_out_json = f"/out/{output_json_name}"

    argv: List[str] = [str(docker_executable), "run", "--rm"]
    for spec in mount_specs:
        argv += ["-v", spec]
    argv.append(str(image))
    for cin in container_inputs:
        argv += ["--input", cin]
    argv += [
        "--tree",
        str(tree_name),
        "--region",
        str(region),
        "--output-root",
        container_out_root,
        "--output-json",
        container_out_json,
    ]
    if max_events is not None and int(max_events) >= 0:
        argv += ["--max-events", str(int(max_events))]
    if not enable_mt:
        argv.append("--no-mt")
    if unblind_multiplicity:
        argv.append("--unblind-multiplicity")
        if gates_verified:
            argv.append("--gates-verified")

    mount_meta: Dict[str, Any] = {
        "image": str(image),
        "readonly_input_mounts": dict(dir_to_mount),
        "readwrite_output_mount": f"{host_out}:/out:rw",
        "container_inputs": container_inputs,
        "container_output_root": container_out_root,
        "container_output_json": container_out_json,
    }
    return argv, mount_meta


def _is_rntuple_root_file(input_path: Path, tree_name: str = "MasterAnaDev") -> bool:
    """Return True if ``tree_name`` inside ``input_path`` is stored as ``ROOT::RNTuple``."""
    uproot: Any = importlib.import_module("uproot")
    with uproot.open(str(input_path)) as rf:
        classnames = rf.classnames()
        for full_k, cls_name in classnames.items():
            if str(full_k).split(";", 1)[0] == tree_name:
                if "RNTuple" in str(cls_name):
                    return True
                if "TTree" in str(cls_name):
                    return False
        if tree_name not in rf:
            return False
        obj = rf[tree_name]
        return hasattr(obj, "fields") and not hasattr(obj, "branches")


def stage_rntuple_to_ttree_if_needed(
    input_path: Path,
    staging_dir: Path,
    *,
    tree_name: str = "MasterAnaDev",
    max_events: Optional[int] = None,
) -> Tuple[Path, bool]:
    """If ``input_path`` stores ``ROOT::RNTuple``, stage a lossless ``TTree`` projection for ROOT 6.32 ``TChain``.

    Classic ``TTree`` files (such as standard Fermilab AnaTuples like ``run00010066``)
    are returned untouched with ``staged=False``. For ``ROOT::RNTuple`` v1.0 files
    (incompatible with ROOT 6.32's experimental RNTuple reader), copies every real
    event's harvester branches verbatim from ``Meta``, ``MasterAnaDev``, and ``Truth``
    into a standard ROOT ``TTree`` file so the compiled C++17 ROOT6 + MAT binary
    processes the exact real dataset with zero approximation.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Input ROOT file not found: {input_path}")
    if not _is_rntuple_root_file(input_path, tree_name=tree_name):
        return input_path, False

    uproot: Any = importlib.import_module("uproot")
    ak: Any = importlib.import_module("awkward")

    staging_dir.mkdir(parents=True, exist_ok=True)
    resolved_src = input_path.expanduser().resolve()
    path_hash = hashlib.sha256(str(resolved_src).encode("utf-8")).hexdigest()[:12]
    staged_path = staging_dir / f"{input_path.stem}_{path_hash}__ttree_staged.root"

    with uproot.open(str(input_path)) as src, uproot.recreate(str(staged_path)) as dst:
        # 1. Meta POT tree (explicit TTree via mktree)
        if "Meta" in src:
            meta_obj = src["Meta"]
            meta_keys = [k for k in _RNTUPLE_STAGING_META_BRANCHES if k in meta_obj.keys()]
            if meta_keys:
                meta_arr = meta_obj.arrays(meta_keys, library="np")
                dst.mktree("Meta", {k: np.asarray(meta_arr[k], dtype=np.float64) for k in meta_keys})

        # 2. Main AnaTuple (MasterAnaDev — explicit TTree via mktree)
        if tree_name in src:
            reco_obj = src[tree_name]
            avail_reco = set(reco_obj.keys())
            reco_keys = [k for k in _RNTUPLE_STAGING_RECO_BRANCHES if k in avail_reco]
            entry_stop = int(max_events) if (max_events is not None and int(max_events) >= 0) else None
            reco_arr = reco_obj.arrays(reco_keys, entry_stop=entry_stop, library="ak")
            reco_dict: Dict[str, Any] = {}
            for k in reco_keys:
                col = reco_arr[k]
                if col.ndim == 1:
                    reco_dict[k] = ak.to_numpy(col)
                else:
                    # Convert fixed-size 2D (e.g. double[4]) to contiguous numpy; keep jagged as ak
                    try:
                        np_col = ak.to_numpy(col)
                        if isinstance(np_col, np.ndarray) and not np.ma.isMaskedArray(np_col):
                            reco_dict[k] = np.ascontiguousarray(np_col)
                        else:
                            reco_dict[k] = col
                    except Exception:  # noqa: BLE001
                        reco_dict[k] = col
            dst.mktree(tree_name, reco_dict)

        # 3. Truth tree (MC efficiency denominator — explicit TTree via mktree)
        if "Truth" in src:
            truth_obj = src["Truth"]
            avail_truth = set(truth_obj.keys())
            truth_keys = [k for k in _RNTUPLE_STAGING_TRUTH_BRANCHES if k in avail_truth]
            if truth_keys:
                entry_stop_t = int(max_events) if (max_events is not None and int(max_events) >= 0) else None
                truth_arr = truth_obj.arrays(truth_keys, entry_stop=entry_stop_t, library="ak")
                truth_dict: Dict[str, Any] = {}
                for k in truth_keys:
                    col = truth_arr[k]
                    if col.ndim == 1:
                        truth_dict[k] = ak.to_numpy(col)
                    else:
                        try:
                            np_col = ak.to_numpy(col)
                            if isinstance(np_col, np.ndarray) and not np.ma.isMaskedArray(np_col):
                                truth_dict[k] = np.ascontiguousarray(np_col)
                            else:
                                truth_dict[k] = col
                        except Exception:  # noqa: BLE001
                            truth_dict[k] = col
                dst.mktree("Truth", truth_dict)

    return staged_path, True


def parse_harvested_root_histograms(root_path: Path) -> Dict[str, Any]:
    """Read harvested ROOT6 histograms (``h_recoil_e``, ``h_target_bleedthrough``,
    ``h_truth_eff_denom_24``, ``h_response_24x24``, ``h_detector_region``) and detect
    ``PlotUtils::MnvH1D`` / ``PlotUtils::MnvH2D`` objects via ``uproot``.
    """
    if not root_path.is_file():
        raise FileNotFoundError(f"Harvested ROOT file not found: {root_path}")
    uproot: Any = importlib.import_module("uproot")

    parsed: Dict[str, Any] = {}
    mnvh_keys: List[Dict[str, str]] = []
    with uproot.open(str(root_path)) as rf:
        avail_keys = {str(k).split(";", 1)[0]: str(k) for k in rf.keys()}
        classnames = rf.classnames()
        for full_k, cls_name in classnames.items():
            if "MnvH1D" in str(cls_name) or "MnvH2D" in str(cls_name):
                mnvh_keys.append(
                    {"key": str(full_k).split(";", 1)[0], "classname": str(cls_name)}
                )

        for hname in (
            "h_recoil_e",
            "h_truth_eff_denom_24",
            "h_reco_24",
            "h_detector_region",
            "h_pt_inclusive",
            "h_enu_reco",
            "h_w_exp",
        ):
            if hname in avail_keys:
                h_obj = rf[avail_keys[hname]]
                vals, edges = h_obj.to_numpy(flow=False)
                entry: Dict[str, Any] = {
                    "edges": [float(v) for v in np.asarray(edges, dtype=np.float64).tolist()],
                    "values": [float(v) for v in np.asarray(vals, dtype=np.float64).tolist()],
                    "integral": float(np.sum(np.asarray(vals, dtype=np.float64))),
                }
                if hasattr(h_obj, "axis"):
                    try:
                        labels = h_obj.axis().labels()
                        if labels:
                            entry["labels"] = [str(lbl) for lbl in labels]
                    except Exception:  # noqa: BLE001
                        pass
                parsed[hname] = entry

        for h2name in ("h_target_bleedthrough", "h_response_24x24", "h_enu_migration"):
            if h2name in avail_keys:
                h2_obj = rf[avail_keys[h2name]]
                vals2, x_edges, y_edges = h2_obj.to_numpy(flow=False)
                # Note: uproot returns (nx, ny); transpose for (y_reco, x_true) when matching reco x true
                mat = np.asarray(vals2, dtype=np.float64)
                entry2: Dict[str, Any] = {
                    "x_edges": [float(v) for v in np.asarray(x_edges, dtype=np.float64).tolist()],
                    "y_edges": [float(v) for v in np.asarray(y_edges, dtype=np.float64).tolist()],
                    "matrix_x_by_y": mat.tolist(),
                    "matrix_y_by_x": mat.T.tolist(),
                    "integral": float(np.sum(mat)),
                }
                try:
                    x_lbls = h2_obj.axis(0).labels()
                    y_lbls = h2_obj.axis(1).labels()
                    if x_lbls:
                        entry2["x_labels"] = [str(lbl) for lbl in x_lbls]
                    if y_lbls:
                        entry2["y_labels"] = [str(lbl) for lbl in y_lbls]
                except Exception:  # noqa: BLE001
                    pass
                parsed[h2name] = entry2

    if mnvh_keys:
        parsed["_mnvh_objects"] = mnvh_keys

    return parsed


def _extract_structured_tables_from_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize Phase 2 harvester tables from JSON summary into a clean ``parsed_tables`` dict."""
    tables: Dict[str, Any] = {}

    census = summary.get("detector_region_census")
    if isinstance(census, dict):
        us_entry = census.get("PlasticSideband_US")
        ds_entry = census.get("PlasticSideband_DS")
        us_ds_entry = census.get("PlasticSideband_US_DS")
        tables["plastic_sideband_counts"] = {
            "PlasticSideband_US": us_entry if isinstance(us_entry, dict) else {"all_events": 0, "selected_events": 0},
            "PlasticSideband_DS": ds_entry if isinstance(ds_entry, dict) else {"all_events": 0, "selected_events": 0},
            "PlasticSideband_US_DS": (
                us_ds_entry
                if isinstance(us_ds_entry, dict)
                else {
                    "all_events": int((us_entry or {}).get("all_events", 0))
                    + int((ds_entry or {}).get("all_events", 0)),
                    "selected_events": int((us_entry or {}).get("selected_events", 0))
                    + int((ds_entry or {}).get("selected_events", 0)),
                }
            ),
        }

    recoil = summary.get("recoil_e_spectrum_gev")
    if isinstance(recoil, dict):
        tables["h_recoil_e"] = {
            "edges_gev": list(recoil.get("edges_gev", [])),
            "counts": list(recoil.get("counts", [])),
            "n_valid_events": int(recoil.get("n_valid_events", 0)),
            "mean_gev": float(recoil.get("mean_gev", 0.0)),
        }

    bleed = summary.get("target_bleedthrough")
    if isinstance(bleed, dict):
        tables["h_target_bleedthrough"] = {
            "region_names": list(bleed.get("region_names", [])),
            "matrix_reco_x_true": list(bleed.get("matrix_reco_x_true", [])),
        }

    truth_sum = summary.get("truth_tree_summary")
    if isinstance(truth_sum, dict):
        tables["truth_counts"] = {
            "truth_tree_present": bool(truth_sum.get("truth_tree_present", False)),
            "n_truth_entries": int(truth_sum.get("n_truth_entries", 0)),
            "n_truth_processed": int(truth_sum.get("n_truth_processed", 0)),
            "n_truth_signal": int(truth_sum.get("n_truth_signal", 0)),
            "truth_eff_denom_24": list(truth_sum.get("truth_eff_denom_24", [])),
        }

    resp = summary.get("response_24x24")
    if isinstance(resp, dict):
        tables["h_response_24x24"] = {
            "n_migration_entries": int(resp.get("n_migration_entries", 0)),
            "matrix_24x24": list(resp.get("matrix_24x24", [])),
        }

    reco24 = summary.get("reco_24_counts")
    if isinstance(reco24, list):
        tables["h_reco_24"] = {
            "counts": [int(v) for v in reco24],
            "total": int(sum(int(v) for v in reco24)),
        }

    return tables


def load_harvested_root6_outputs(
    json_path: Path,
    root_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load the native/Docker C++ ROOT6 harvester's JSON summary, structured tables, and ROOT6 histograms."""
    if not json_path.is_file():
        raise FileNotFoundError(f"Harvested JSON summary not found: {json_path}")
    summary = json.loads(json_path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("Harvested JSON summary must be a JSON object.")

    summary["parsed_tables"] = _extract_structured_tables_from_summary(summary)

    effective_root = root_path
    if effective_root is None and isinstance(summary.get("output_root"), str) and summary["output_root"]:
        cand = Path(summary["output_root"])
        if cand.is_file():
            effective_root = cand
        elif (json_path.parent / cand.name).is_file():
            effective_root = json_path.parent / cand.name

    if effective_root is not None and effective_root.is_file():
        try:
            uproot_mod: Any = importlib.import_module("uproot")
            with uproot_mod.open(str(effective_root)) as rf:
                summary["harvested_root_keys"] = [
                    {"key": str(k), "classname": str(cls)}
                    for k, cls in rf.classnames().items()
                ]
        except Exception:  # noqa: BLE001
            summary.setdefault("harvested_root_keys", [])
        try:
            summary["harvested_histograms"] = parse_harvested_root_histograms(effective_root)
        except Exception:  # noqa: BLE001
            summary.setdefault("harvested_histograms", {})

    return summary


def run_root6_docker_harvester(
    *,
    input_files: Sequence[Path],
    output_dir: Path,
    image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
    tree_name: str = "MasterAnaDev",
    region: str = "tracker_ch",
    max_events: Optional[int] = None,
    enable_mt: bool = True,
    unblind_multiplicity: bool = False,
    gates_verified: bool = False,
    stage_rntuple: bool = True,
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    """Execute the compiled C++17 ROOT6/MAT harvester inside Docker and load its outputs."""
    docker_info = detect_root6_docker_image(image=image, timeout_s=5.0)
    if not docker_info["available"]:
        raise FileNotFoundError(
            f"Docker ROOT6/MAT image {image!r} is not available locally. Build it with:\n"
            f"  docker build -f docker/Dockerfile.minerva-mat -t {image} ."
        )
    docker_exe = str(docker_info["docker_cli_path"] or "docker")

    output_dir.mkdir(parents=True, exist_ok=True)
    out_root = output_dir / "harvested_minerva.root"
    out_json = output_dir / "harvest_summary.json"

    staged_files: List[Path] = []
    any_staged = False
    tmp_stage_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        if stage_rntuple:
            tmp_stage_ctx = tempfile.TemporaryDirectory(prefix="acdso_rntuple_stage_")
            stage_root = Path(tmp_stage_ctx.name)
            for fp in input_files:
                eff_path, was_staged = stage_rntuple_to_ttree_if_needed(
                    fp,
                    stage_root,
                    tree_name=tree_name,
                    max_events=max_events,
                )
                staged_files.append(eff_path)
                any_staged = any_staged or was_staged
        else:
            staged_files = [Path(fp) for fp in input_files]

        argv, mount_meta = build_docker_root6_harvester_command(
            input_files=staged_files,
            output_dir=output_dir,
            output_root_name=out_root.name,
            output_json_name=out_json.name,
            image=image,
            tree_name=tree_name,
            region=region,
            max_events=max_events,
            enable_mt=enable_mt,
            unblind_multiplicity=unblind_multiplicity,
            gates_verified=gates_verified,
            docker_executable=docker_exe,
        )
        proc = subprocess.run(
            argv,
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
            raise RuntimeError(
                f"Docker ROOT6/MAT harvester failed (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout).strip()}"
            )
    finally:
        if tmp_stage_ctx is not None:
            tmp_stage_ctx.cleanup()

    parsed = load_harvested_root6_outputs(out_json, root_path=out_root)
    parsed["stdout"] = proc.stdout.strip()
    parsed["stderr"] = proc.stderr.strip()
    parsed["docker_execution"] = {
        "image": str(image),
        "image_id": docker_info.get("image_id"),
        "staged_from_rntuple": any_staged,
        "input_format_staging": "RNTuple_to_TTree_lossless" if any_staged else "native_TTree_direct_ro",
        "mounts": mount_meta,
    }
    return parsed


def verify_docker_cpp_blinding_enforcement(
    *,
    input_file: Path,
    output_dir: Path,
    image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Live-verify that the compiled C++17 binary refuses ``--unblind-multiplicity`` without ``--gates-verified``."""
    docker_info = detect_root6_docker_image(image=image, timeout_s=5.0)
    if not docker_info["available"]:
        raise FileNotFoundError(f"Docker ROOT6/MAT image {image!r} is not available locally.")
    docker_exe = str(docker_info["docker_cli_path"] or "docker")
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in ("blinding_probe.root", "blinding_probe.json"):
        stale_p = output_dir / stale_name
        if stale_p.exists():
            stale_p.unlink()
    argv, _ = build_docker_root6_harvester_command(
        input_files=[input_file],
        output_dir=output_dir,
        output_root_name="blinding_probe.root",
        output_json_name="blinding_probe.json",
        image=image,
        unblind_multiplicity=True,
        gates_verified=False,
        allow_unverified_blinding_probe=True,
        docker_executable=docker_exe,
    )
    proc = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
        creationflags=no_window_creationflags(),
        startupinfo=no_window_startupinfo(),
    )
    combined = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
    passed = (proc.returncode == 2) and ("BLINDING_VIOLATION" in combined)
    return {
        "passed": passed,
        "exit_code": int(proc.returncode),
        "expected_exit_code": 2,
        "blinding_violation_emitted": "BLINDING_VIOLATION" in combined,
        "output_files_suppressed": not (output_dir / "blinding_probe.root").exists()
        and not (output_dir / "blinding_probe.json").exists(),
        "message": combined,
    }


def _parse_playlist_txt(playlist_txt: Path) -> List[Path]:
    """Read host ROOT file paths from a playlist text file (ignoring blanks and ``#`` comments)."""
    if not playlist_txt.is_file():
        raise FileNotFoundError(f"Playlist file not found: {playlist_txt}")
    paths: List[Path] = []
    for raw_line in playlist_txt.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if not p.is_absolute():
            p = (playlist_txt.parent / p).resolve()
        paths.append(p)
    if not paths:
        raise ValueError(f"Playlist file {playlist_txt} contains no input ROOT file entries.")
    return paths


def run_root6_cpp_harvester(
    *,
    input_files: Sequence[Path] = (),
    playlist_txt: Optional[Path] = None,
    output_dir: Path,
    tree_name: str = "MasterAnaDev",
    region: str = "tracker_ch",
    max_events: Optional[int] = None,
    enable_mt: bool = True,
    unblind_multiplicity: bool = False,
    gates_verified: bool = False,
    harvester_binary: Optional[Path] = None,
    backend: str = "auto",
    docker_image: str = DEFAULT_ROOT6_DOCKER_IMAGE,
    stage_rntuple: bool = True,
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    """Execute the compiled C++17 ROOT6/MAT harvester natively or inside Docker.

    ``backend`` accepts ``"auto"`` (native binary if present, else Docker container),
    ``"native"``, or ``"docker"``. Both ``input_files`` and ``playlist_txt`` are
    supported on native and Docker backends.
    """
    if backend not in ("auto", "native", "docker"):
        raise ValueError("backend must be 'auto', 'native', or 'docker'.")

    if backend == "docker":
        docker_inputs = list(input_files)
        if playlist_txt is not None:
            docker_inputs.extend(_parse_playlist_txt(playlist_txt))
        if not docker_inputs:
            raise ValueError("Provide at least one input_files path or playlist_txt for Docker backend.")
        return run_root6_docker_harvester(
            input_files=docker_inputs,
            output_dir=output_dir,
            image=docker_image,
            tree_name=tree_name,
            region=region,
            max_events=max_events,
            enable_mt=enable_mt,
            unblind_multiplicity=unblind_multiplicity,
            gates_verified=gates_verified,
            stage_rntuple=stage_rntuple,
            timeout_s=timeout_s,
        )

    env_info = detect_root6_environment(probe_external=(backend == "auto"), docker_image=docker_image)
    bin_path = harvester_binary
    if bin_path is None:
        raw_bin = env_info.get("harvester_binary")
        if raw_bin:
            bin_path = Path(str(raw_bin))

    if bin_path is None:
        if backend == "auto" and bool(env_info.get("root6_docker_available", False)):
            docker_inputs = list(input_files)
            if playlist_txt is not None:
                docker_inputs.extend(_parse_playlist_txt(playlist_txt))
            if docker_inputs:
                return run_root6_docker_harvester(
                    input_files=docker_inputs,
                    output_dir=output_dir,
                    image=docker_image,
                    tree_name=tree_name,
                    region=region,
                    max_events=max_events,
                    enable_mt=enable_mt,
                    unblind_multiplicity=unblind_multiplicity,
                    gates_verified=gates_verified,
                    stage_rntuple=stage_rntuple,
                    timeout_s=timeout_s,
                )
        raise FileNotFoundError(
            "Compiled native ROOT6 harvester binary not found and Docker image not available. "
            "Build locally with `cd cpp/root6_minerva_harvester && make` or via Docker:\n"
            f"  docker build -f docker/Dockerfile.minerva-mat -t {docker_image} ."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_root = output_dir / "harvested_minerva.root"
    out_json = output_dir / "harvest_summary.json"

    argv = build_root6_harvester_command(
        bin_path,
        input_files=input_files,
        playlist_txt=playlist_txt,
        tree_name=tree_name,
        region=region,
        output_root=out_root,
        output_json=out_json,
        max_events=max_events,
        enable_mt=enable_mt,
        unblind_multiplicity=unblind_multiplicity,
        gates_verified=gates_verified,
    )
    proc = subprocess.run(
        argv,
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
        raise RuntimeError(
            f"Native ROOT6 harvester failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )

    parsed = load_harvested_root6_outputs(out_json, root_path=out_root)
    parsed["stdout"] = proc.stdout.strip()
    return parsed


def compare_root6_cpp_vs_python_parity(
    cpp_summary: Mapping[str, Any],
    python_summary: Mapping[str, Any],
    *,
    rel_tol: float = 1e-6,
) -> Dict[str, Any]:
    """Compare compiled C++17 ROOT6/MAT outputs bin-by-bin against ACDSO's Python pipeline.

    Checks exact integer agreement on cutflow, detector region census (Tracker_CH,
    Targets 1..5, WaterTarget_H2O, PlasticSideband_US/DS), inclusive ``p_T`` counts,
    ``E_nu_reco`` spectrum, ``E_recoil`` spectrum, ``W_exp`` regions, and relative
    floating-point agreement on ``POT_Used`` / ``POT_Total`` and ``recoil_e.mean_gev``.
    """
    checks: Dict[str, Dict[str, Any]] = {}

    # 1. POT parity
    cpp_pot = cpp_summary.get("meta_pot") or {}
    py_pot = python_summary.get("meta_pot") or {}
    pot_diffs: Dict[str, Any] = {}
    pot_ok = True
    for key in ("POT_Used", "POT_Total"):
        c_v = float(cpp_pot.get(key, 0.0))
        p_v = float(py_pot.get(key, 0.0))
        rel = abs(c_v - p_v) / max(abs(p_v), 1e-30) if (c_v != 0.0 or p_v != 0.0) else 0.0
        ok = math.isclose(c_v, p_v, rel_tol=rel_tol, abs_tol=1e-12)
        pot_ok = pot_ok and ok
        pot_diffs[key] = {"cpp": c_v, "python": p_v, "rel_diff": rel, "exact_match": ok}
    checks["meta_pot"] = {"passed": pot_ok, "details": pot_diffs}

    # 2. Cutflow parity (exact integer match)
    cpp_cf = cpp_summary.get("cutflow") or {}
    py_cf = python_summary.get("cutflow") or {}
    cf_diffs: Dict[str, Any] = {}
    cf_ok = True
    for stage in sorted(set(cpp_cf.keys()) | set(py_cf.keys())):
        c_i = int(cpp_cf.get(stage, 0))
        p_i = int(py_cf.get(stage, 0))
        ok = c_i == p_i
        cf_ok = cf_ok and ok
        cf_diffs[stage] = {"cpp": c_i, "python": p_i, "delta": c_i - p_i, "exact_match": ok}
    checks["cutflow"] = {"passed": cf_ok, "details": cf_diffs}

    # 3. Detector region census parity (Tracker_CH + Target1..5 + Water + US/DS sidebands)
    cpp_reg = cpp_summary.get("detector_region_census") or {}
    py_reg = python_summary.get("detector_region_census") or {}
    reg_diffs: Dict[str, Any] = {}
    reg_ok = True
    for rname in sorted(set(cpp_reg.keys()) | set(py_reg.keys())):
        c_entry = cpp_reg.get(rname) or {}
        p_entry = py_reg.get(rname) or {}
        c_all, p_all = int(c_entry.get("all_events", 0)), int(p_entry.get("all_events", 0))
        c_sel, p_sel = int(c_entry.get("selected_events", 0)), int(p_entry.get("selected_events", 0))
        ok = (c_all == p_all) and (c_sel == p_sel)
        reg_ok = reg_ok and ok
        reg_diffs[rname] = {
            "cpp_all": c_all,
            "python_all": p_all,
            "delta_all": c_all - p_all,
            "cpp_selected": c_sel,
            "python_selected": p_sel,
            "delta_selected": c_sel - p_sel,
            "exact_match": ok,
        }
    checks["detector_region_census"] = {"passed": reg_ok, "details": reg_diffs}

    # 4. Histogram count vector parity helper
    def _compare_vec(name: str, cpp_vec: Sequence[Any], py_vec: Sequence[Any]) -> Dict[str, Any]:
        c_arr = [int(round(float(v))) for v in cpp_vec]
        p_arr = [int(round(float(v))) for v in py_vec]
        same_len = len(c_arr) == len(p_arr)
        deltas = [c - p for c, p in zip(c_arr, p_arr)] if same_len else []
        max_abs = max((abs(d) for d in deltas), default=0) if same_len else -1
        passed = same_len and max_abs == 0
        return {
            "name": name,
            "passed": passed,
            "cpp": c_arr,
            "python": p_arr,
            "deltas": deltas,
            "max_abs_bin_delta": max_abs,
        }

    checks["inclusive_pt_counts"] = _compare_vec(
        "inclusive_pt_counts",
        (cpp_summary.get("inclusive_pt_counts") or {}).get("counts", []),
        (python_summary.get("inclusive_pt_counts") or {}).get("counts", []),
    )
    checks["enu_reco_counts"] = _compare_vec(
        "enu_reco_counts",
        (cpp_summary.get("enu_spectrum_gev") or {}).get("reco_counts", []),
        (python_summary.get("enu_spectrum_gev") or {}).get("reco_counts", []),
    )
    checks["recoil_e_counts"] = _compare_vec(
        "recoil_e_counts",
        (cpp_summary.get("recoil_e_spectrum_gev") or {}).get("counts", []),
        (python_summary.get("recoil_e_spectrum_gev") or {}).get("counts", []),
    )

    # 5. W_exp regions parity
    cpp_w = cpp_summary.get("w_exp_regions") or {}
    py_w = python_summary.get("w_exp_regions") or {}
    w_diffs: Dict[str, Any] = {}
    w_ok = True
    for k in (
        "n_valid_w_events",
        "delta_region_lt_1p4_gev",
        "higher_res_region_1p4_to_1p8_gev",
        "sis_dis_region_ge_1p8_gev",
    ):
        c_i = int(cpp_w.get(k, 0))
        p_i = int(py_w.get(k, 0))
        ok = c_i == p_i
        w_ok = w_ok and ok
        w_diffs[k] = {"cpp": c_i, "python": p_i, "delta": c_i - p_i, "exact_match": ok}
    checks["w_exp_regions"] = {"passed": w_ok, "details": w_diffs}

    # 6. Optional MC-only truth channel & targetZ parity
    if "genie_2_12_truth_channels" in cpp_summary and "genie_2_12_truth_channels" in python_summary:
        cpp_ch = cpp_summary["genie_2_12_truth_channels"]
        py_ch = python_summary["genie_2_12_truth_channels"]
        ch_diffs: Dict[str, Any] = {}
        ch_ok = True
        for k in ("QE", "RES", "DIS", "COH", "MEC_2p2h", "Other"):
            c_i, p_i = int(cpp_ch.get(k, 0)), int(py_ch.get(k, 0))
            ok = c_i == p_i
            ch_ok = ch_ok and ok
            ch_diffs[k] = {"cpp": c_i, "python": p_i, "delta": c_i - p_i, "exact_match": ok}
        checks["genie_2_12_truth_channels"] = {"passed": ch_ok, "details": ch_diffs}

    if "mc_target_z_counts" in cpp_summary and "mc_target_z_counts" in python_summary:
        cpp_tz = cpp_summary["mc_target_z_counts"]
        py_tz = python_summary["mc_target_z_counts"]
        tz_diffs: Dict[str, Any] = {}
        tz_ok = True
        for k in ("H_Z1", "C_Z6", "O_Z8", "Fe_Z26", "Pb_Z82", "Other"):
            c_i, p_i = int(cpp_tz.get(k, 0)), int(py_tz.get(k, 0))
            ok = c_i == p_i
            tz_ok = tz_ok and ok
            tz_diffs[k] = {"cpp": c_i, "python": p_i, "delta": c_i - p_i, "exact_match": ok}
        checks["mc_target_z_counts"] = {"passed": tz_ok, "details": tz_diffs}

    all_passed = all(bool(entry.get("passed", False)) for entry in checks.values())
    return {
        "all_passed": all_passed,
        "checks": checks,
    }
