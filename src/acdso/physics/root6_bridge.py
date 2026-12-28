"""Bridge between ACDSO Physics/HEP workflows and native compiled C++ ROOT6 / MAT harvesters.

Design principle (incorporating Fermilab / MINERvA physicist guidance):
- Heavy event loops over multi-GB ROOT6 AnaTuples belong in **compiled C++17 ROOT6**
  (``cpp/root6_minerva_harvester/minerva_multiplicity_harvester``) linked directly
  against the analysis framework's ROOT6 and optional ``MAT`` / ``PlotUtils`` libraries
  (``TChain``, ``TTreeReader``, ``TH1D``, ``TH2D``, ``TMatrixD``, ``MnvH1D`` / ``MnvH2D``)
  — **NOT PyROOT**.
- This bridge detects native ROOT6 installations across Windows, WSL, conda, Docker,
  and MSYS2 as well as the compiled C++ harvester binary, invokes it directly when
  present on a ROOT6 / Fermilab host, and loads its harvested ROOT6 histograms /
  JSON summaries (including ``h_recoil_e``, ``h_target_bleedthrough``,
  ``PlasticSideband_US`` / ``PlasticSideband_DS``, ``Truth`` tree counts, and
  ``h_response_24x24``) cleanly into ACDSO's Wiener-SVD (+ A_C), multi-universe
  covariance, and fail-closed blinded gate runner.
- On lightweight workstations without native ROOT6 C++ libraries installed, callers can
  transparently fall back to ``uproot`` + ``awkward`` portable binary reading while
  explicitly tagging the backend in every report.
"""

from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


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
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip().splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        return None
    return None


def _detect_platform_root6_candidates(*, probe_external: bool = False) -> Dict[str, Any]:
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
        "docker": {
            "cli_present": docker_exe is not None,
            "cli_path": docker_exe,
        },
    }


def detect_root6_environment(
    repo_root: Optional[Path] = None,
    *,
    probe_external: bool = False,
) -> Dict[str, Any]:
    """Inspect local ROOT6 C++ toolchain across Windows/WSL/conda/Docker/MSYS2 and compiled binary.

    Never imports PyROOT (``ROOT``).
    """
    root_dir = repo_root if repo_root is not None else _default_repo_root()
    src_dir = root_dir / "cpp" / "root6_minerva_harvester"
    cpp_source = src_dir / "minerva_multiplicity_harvester.cpp"
    cmake_file = src_dir / "CMakeLists.txt"

    root_config = shutil.which("root-config")
    root_exe = shutil.which("root")
    detected_via: Optional[str] = "path" if root_config else None
    root_version: Optional[str] = None
    if root_config:
        root_version = _probe_root_version([root_config, "--version"], timeout_s=5.0)

    platforms = _detect_platform_root6_candidates(probe_external=probe_external)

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

    compiled_bin: Optional[Path] = next(
        (cand for cand in _candidate_harvester_binaries(root_dir) if cand.is_file()),
        None,
    )
    if compiled_bin is None:
        on_path = shutil.which("minerva_multiplicity_harvester")
        if on_path:
            compiled_bin = Path(on_path)

    plotutils_root = os.environ.get("PLOTUTILSROOT") or os.environ.get("MAT_ROOT") or None
    root6_available = bool(root_config) or bool(platforms["wsl"]["available"])

    return {
        "preferred_production_backend": "root6_cpp",
        "pyroot_used": False,
        "root_config_path": root_config,
        "root_cli_path": root_exe,
        "root6_available": root6_available,
        "root6_version": root_version,
        "detected_via": detected_via,
        "detected_platforms": platforms,
        "plotutils_mat_root": plotutils_root,
        "cpp_source_present": cpp_source.is_file(),
        "cmake_present": cmake_file.is_file(),
        "cpp_source_path": str(cpp_source) if cpp_source.is_file() else None,
        "harvester_binary": str(compiled_bin) if compiled_bin is not None else None,
        "harvester_ready": compiled_bin is not None,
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
) -> List[str]:
    """Construct validated CLI argv for the compiled C++17 ROOT6 harvester."""
    if not input_files and playlist_txt is None:
        raise ValueError("Provide at least one input_files path or playlist_txt.")
    if region not in ("tracker_ch", "nuclear_targets", "all"):
        raise ValueError("region must be 'tracker_ch', 'nuclear_targets', or 'all'.")
    if unblind_multiplicity and not gates_verified:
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
    if unblind_multiplicity and gates_verified:
        argv += ["--unblind-multiplicity", "--gates-verified"]
    return argv


def parse_harvested_root_histograms(root_path: Path) -> Dict[str, Any]:
    """Read harvested ROOT6 histograms (``h_recoil_e``, ``h_target_bleedthrough``,
    ``h_truth_eff_denom_24``, ``h_response_24x24``, ``h_detector_region``) via ``uproot``.
    """
    if not root_path.is_file():
        raise FileNotFoundError(f"Harvested ROOT file not found: {root_path}")
    uproot: Any = importlib.import_module("uproot")

    parsed: Dict[str, Any] = {}
    with uproot.open(str(root_path)) as rf:
        avail_keys = {str(k).split(";", 1)[0]: str(k) for k in rf.keys()}

        for hname in ("h_recoil_e", "h_truth_eff_denom_24", "h_detector_region", "h_pt_inclusive", "h_enu_reco"):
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

    return tables


def load_harvested_root6_outputs(
    json_path: Path,
    root_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load the native C++ ROOT6 harvester's JSON summary, structured tables, and ROOT6 histograms."""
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
            from acdso.physics.io import list_root_keys

            summary["harvested_root_keys"] = list_root_keys(effective_root)
            summary["harvested_histograms"] = parse_harvested_root_histograms(effective_root)
        except Exception:  # noqa: BLE001
            summary.setdefault("harvested_root_keys", [])
            summary.setdefault("harvested_histograms", {})

    return summary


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
    timeout_s: int = 3600,
) -> Dict[str, Any]:
    """Execute the compiled C++17 ROOT6 harvester and return parsed harvest outputs."""
    env_info = detect_root6_environment()
    bin_path = harvester_binary
    if bin_path is None:
        raw_bin = env_info.get("harvester_binary")
        if not raw_bin:
            raise FileNotFoundError(
                "Compiled native ROOT6 harvester binary not found. Build it with:\n"
                "  cd cpp/root6_minerva_harvester && make   (or cmake -S . -B build && cmake --build build)"
            )
        bin_path = Path(str(raw_bin))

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
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Native ROOT6 harvester failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )

    parsed = load_harvested_root6_outputs(out_json, root_path=out_root)
    parsed["stdout"] = proc.stdout.strip()
    return parsed
