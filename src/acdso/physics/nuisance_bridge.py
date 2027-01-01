"""Dockerized NUISANCE + GENIE 3 + NuWro + NEUT Multi-Generator Bridge for ACDSO.

Integrates real neutrino event generators and the official NUISANCE comparison
framework (``nuiscomp``, ``nuisflat``, ``nuismin``, ``PrepareGENIE``,
``PrepareNuWroEvents``, ``PrepareNEUT``) inside the ``acdso-nuisance-gen:latest``
Docker container against MINERvA's real constrained Medium-Energy NuMI flux
(``MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root``, ``flux_ch;1``) and
published MINERvA channels.

Core capabilities (zero mocks, zero fabricated generator spectra):
- Detects ``acdso-nuisance-gen:latest`` (and inspects container provenance JSON:
  NUISANCE git SHA, ROOT version, GENIE 3.04.00 tunes, NuWro 21.09.2, NEUT).
- Generates & prepares real flux-averaged CH events across GENIE 3.04.00
  (``AR23_20i_00_000``, ``G18_10a_02_11b``, ``G21_11a_00_000``), NuWro 21.09.2,
  and NEUT 5, flattens them with ``nuisflat -f GenericVectors`` to ``FlatTree_VARS``,
  and runs ``nuiscomp`` against official NUISANCE MINERvA channels.
- Extracts exact truth-level differential cross sections (``d sigma / dp_T``,
  24-cell ``d^2 sigma / (dp_T dN_p)``, 24-cell ``d^2 sigma / (dp_T dN_ch)``,
  ``d sigma / dE_nu``, ``d sigma / dW``, and interaction-mode decomposition)
  directly from NUISANCE ``FlatTree_VARS`` using exact ``fScaleFactor`` units
  (``cm^2 / nucleon``).
- Forward-folds truth-level multi-generator cross-section predictions through
  ACDSO's exported GEANT4 24x24 response matrix AND folds them through the
  Wiener-SVD additional smearing matrix ``A_C`` into ACDSO's full-covariance
  ``correlated_chi2_summary`` and ``wiener_svd_model_chi2`` comparison engine.
"""

from __future__ import annotations

import importlib
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape as xml_escape

import numpy as np

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.physics.covariance import correlated_chi2_summary
from acdso.physics.minerva_phase2 import (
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
from acdso.physics.root6_bridge import normalize_docker_host_path
from acdso.physics.unfolding import (
    MultiplicityGridSpec,
    wiener_svd_model_chi2,
)

DEFAULT_NUISANCE_DOCKER_IMAGE: str = "acdso-nuisance-gen:latest"

# Exact polystyrene CH nucleon fraction: 12/13 Carbon-12 + 1/13 Hydrogen-1
CH_GENIE_TARGET_SPEC: str = "1000060120[0.923077],1000010010[0.076923]"

SUPPORTED_NUISANCE_GENERATORS: Tuple[str, ...] = (
    "GENIE_3_AR23",
    "GENIE_3_G18_10a",
    "GENIE_3_G21_11a",
    "NuWro_21_09",
    "NEUT_5",
)

GENIE_TUNE_BY_MODEL_ID: Dict[str, str] = {
    "GENIE_3_AR23": "AR23_20i_00_000",
    "GENIE_3_G18_10a": "G18_10a_02_11b",
    "GENIE_3_G21_11a": "G21_11a_00_000",
}

NUISANCE_MINERVA_CHANNELS: Tuple[str, ...] = (
    "MINERvA_CC0pi_XSec_1Dpt_nu",
    "MINERvA_CC0pi_XSec_1Dpz_nu",
    "MINERvA_CC0pi_XSec_2Dptpz_nu",
    "MINERvA_CC1pip_XSec_1Dpmu_nu_2017",
    "MINERvA_CCinc_XSec_2DEavq3_nu",
    "MINERvA_CC0pinp_STV_XSec_1Dpmu_nu",
)

# Published MINERvA ME NukeCC1pip CH p_T edges (PRL 131, 011801; arXiv:2209.07852)
MINERVA_ME_NUKECC1PIP_PT_EDGES: Tuple[float, ...] = (
    0.0,
    0.15,
    0.30,
    0.45,
    0.60,
    0.75,
    0.90,
    1.25,
    2.50,
)

# Standard NUISANCE / NEUT Mode codes mapped to canonical MINERvA physics channels
def _map_nuisance_mode_to_channel(mode_arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    m = np.rint(np.where(np.isfinite(mode_arr), mode_arr, 0.0)).astype(np.int64)
    labels = np.full(m.shape, "Other", dtype=object)
    labels[np.abs(m) == 1] = "QE"
    labels[np.abs(m) == 2] = "2p2h"
    labels[(np.abs(m) >= 11) & (np.abs(m) <= 15)] = "RES"
    labels[np.abs(m) == 16] = "COH"
    labels[(np.abs(m) >= 17) & (np.abs(m) <= 23)] = "RES"
    labels[(np.abs(m) == 21) | (np.abs(m) == 26)] = "DIS"
    return labels


@dataclass(frozen=True)
class GeneratorRunProvenance:
    """Strict provenance record for one real neutrino generator execution (zero mocks)."""

    model_id: str
    generator: str
    tune: str
    docker_image: str
    docker_image_id: Optional[str]
    nuisance_git_sha: Optional[str]
    root_version: Optional[str]
    flux_file: str
    flux_hist_key: str
    target_composition: str
    n_events_requested: int
    n_events_generated: int
    inclusive_xsec_cm2_per_nucleon: float
    selected_cc_xsec_cm2_per_nucleon: float
    flat_tree_path: Optional[str] = None
    nuiscomp_root_path: Optional[str] = None
    timestamp_utc: str = ""
    flux_rebinned_uniform: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "generator": self.generator,
            "tune": self.tune,
            "docker_image": self.docker_image,
            "docker_image_id": self.docker_image_id,
            "nuisance_git_sha": self.nuisance_git_sha,
            "root_version": self.root_version,
            "flux_file": self.flux_file,
            "flux_hist_key": self.flux_hist_key,
            "target_composition": self.target_composition,
            "n_events_requested": int(self.n_events_requested),
            "n_events_generated": int(self.n_events_generated),
            "inclusive_xsec_cm2_per_nucleon": float(self.inclusive_xsec_cm2_per_nucleon),
            "selected_cc_xsec_cm2_per_nucleon": float(self.selected_cc_xsec_cm2_per_nucleon),
            "flat_tree_path": self.flat_tree_path,
            "nuiscomp_root_path": self.nuiscomp_root_path,
            "timestamp_utc": self.timestamp_utc or datetime.now(timezone.utc).isoformat(),
            "flux_rebinned_uniform": bool(self.flux_rebinned_uniform),
            "synthetic_or_mock": False,
        }


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def detect_nuisance_environment(
    *,
    repo_root: Optional[Path] = None,
    docker_image: str = DEFAULT_NUISANCE_DOCKER_IMAGE,
    probe_external: bool = False,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Detect local or Dockerized NUISANCE + GENIE 3 + NuWro + NEUT toolchain.

    When ``probe_external=False`` (default), does not spawn Docker subprocesses so
    CI/unit tests and cold imports remain instantaneous.
    """
    root_dir = repo_root if repo_root is not None else _default_repo_root()
    dockerfile_path = root_dir / "docker" / "Dockerfile.nuisance-gen"
    native_nuiscomp = shutil.which("nuiscomp")
    native_nuisflat = shutil.which("nuisflat")
    docker_exe = shutil.which("docker")

    docker_info: Dict[str, Any] = {
        "cli_present": docker_exe is not None,
        "cli_path": docker_exe,
        "daemon_reachable": False,
        "image": str(docker_image),
        "image_present": False,
        "image_id": None,
        "available": False,
    }
    if probe_external and docker_exe is not None:
        try:
            proc = subprocess.run(
                [docker_exe, "image", "inspect", str(docker_image), "--format", "{{json .}}"],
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
                docker_info["daemon_reachable"] = True
                payload = json.loads(proc.stdout.strip())
                if isinstance(payload, dict):
                    docker_info["image_present"] = True
                    img_id = payload.get("Id")
                    docker_info["image_id"] = str(img_id) if isinstance(img_id, str) else None
                    docker_info["available"] = True
            else:
                err_l = (proc.stderr or "").lower()
                if "no such image" in err_l or "no such object" in err_l:
                    docker_info["daemon_reachable"] = True
        except Exception:  # noqa: BLE001
            pass

    native_available = native_nuiscomp is not None and native_nuisflat is not None
    docker_available = bool(docker_info["available"])

    return {
        "native_nuiscomp": native_nuiscomp,
        "native_nuisflat": native_nuisflat,
        "native_available": native_available,
        "docker": docker_info,
        "docker_available": docker_available,
        "nuisance_available": native_available or docker_available,
        "dockerfile_present": dockerfile_path.is_file(),
        "supported_generators": list(SUPPORTED_NUISANCE_GENERATORS),
        "minerva_channels": list(NUISANCE_MINERVA_CHANNELS),
    }


def inspect_nuisance_docker_provenance(
    image: str = DEFAULT_NUISANCE_DOCKER_IMAGE,
    *,
    timeout_s: float = 15.0,
) -> Optional[Dict[str, Any]]:
    """Read ``/opt/nuisance/acdso_nuisance_build_info.json`` recorded inside the NUISANCE container."""
    docker_exe = shutil.which("docker")
    if docker_exe is None:
        return None
    try:
        proc = subprocess.run(
            [docker_exe, "run", "--rm", str(image), "cat", "/opt/nuisance/acdso_nuisance_build_info.json"],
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


def build_nuisance_card_xml(
    samples: Sequence[Tuple[str, str]],
    *,
    config_overrides: Optional[Mapping[str, Any]] = None,
) -> str:
    """Build a valid NUISANCE XML card for ``nuiscomp`` / ``nuismin``."""
    if not samples:
        raise ValueError("Provide at least one (sample_name, input_spec) tuple.")
    lines: List[str] = ["<nuisance>"]
    if config_overrides:
        for key, val in sorted(config_overrides.items()):
            k_esc = xml_escape(str(key), {'"': "&quot;"})
            v_esc = xml_escape(str(val), {'"': "&quot;"})
            lines.append(f'  <config {k_esc}="{v_esc}" />')
    for sample_name, input_spec in samples:
        s_clean = str(sample_name).strip()
        i_clean = str(input_spec).strip()
        if not s_clean or not i_clean:
            raise ValueError("Sample name and input spec must be non-empty strings.")
        lines.append(
            f'  <sample name="{xml_escape(s_clean, {chr(34): "&quot;"})}" '
            f'input="{xml_escape(i_clean, {chr(34): "&quot;"})}" />'
        )
    lines.append("</nuisance>")
    return "\n".join(lines) + "\n"


def build_docker_nuisance_command(
    *,
    container_cmd: Sequence[str],
    readonly_mounts: Mapping[Path, str],
    readwrite_mounts: Mapping[Path, str],
    image: str = DEFAULT_NUISANCE_DOCKER_IMAGE,
    docker_executable: str = "docker",
) -> List[str]:
    """Build a ``docker run --rm`` argv for executing NUISANCE/GENIE/NuWro/NEUT tools."""
    if not container_cmd:
        raise ValueError("container_cmd must be non-empty.")
    argv: List[str] = [str(docker_executable), "run", "--rm"]
    for host_p, c_path in readonly_mounts.items():
        argv += ["-v", f"{normalize_docker_host_path(host_p)}:{c_path}:ro"]
    for host_p, c_path in readwrite_mounts.items():
        argv += ["-v", f"{normalize_docker_host_path(host_p)}:{c_path}:rw"]
    argv.append(str(image))
    argv.extend(str(tok) for tok in container_cmd)
    return argv


def extract_flattree_truth_predictions_from_arrays(
    *,
    enu_true: np.ndarray[Any, Any],
    cc: np.ndarray[Any, Any],
    pdg_nu: np.ndarray[Any, Any],
    mode: np.ndarray[Any, Any],
    e_lep: np.ndarray[Any, Any],
    cos_lep: np.ndarray[Any, Any],
    q2: np.ndarray[Any, Any],
    w_true: np.ndarray[Any, Any],
    f_scale_factor: np.ndarray[Any, Any],
    fs_pdg: Sequence[Sequence[int]],
    fs_e: Sequence[Sequence[float]],
    fs_px: Sequence[Sequence[float]],
    fs_py: Sequence[Sequence[float]],
    fs_pz: Sequence[Sequence[float]],
    weights: Optional[np.ndarray[Any, Any]] = None,
    grid: Optional[MultiplicityGridSpec] = None,
    proton_ke_min_mev: float = DEFAULT_PROTON_KE_MIN_MEV,
    pion_ke_min_mev: float = DEFAULT_PION_KE_MIN_MEV,
    max_muon_theta_deg: float = MAX_MUON_THETA_DEG,
    min_muon_pz_gev: float = MIN_MUON_PZ_GEV,
    max_muon_pz_gev: float = MAX_MUON_PZ_GEV,
    blind_theta_min_deg: float = DEFAULT_BLIND_THETA_MIN_DEG,
    blind_theta_max_deg: float = DEFAULT_BLIND_THETA_MAX_DEG,
) -> Dict[str, Any]:
    """Compute exact flux-averaged differential cross sections from NUISANCE ``FlatTree_VARS`` arrays.

    NUISANCE ``FlatTree_VARS`` stores ``fScaleFactor`` in ``cm^2 / nucleon / event``
    (or ``1e-38 cm^2 / nucleon`` scaled by ``1/N_events``). Specifically, in NUISANCE
    ``GenericFlux_Vectors``, summing ``Weight * fScaleFactor`` over all generated
    events yields the exact flux-averaged total cross section in ``cm^2 / nucleon``
    (e.g. ``~2.9e-38 cm^2 / nucleon`` for MINERvA ME ``numu`` on CH).
    """
    spec = grid if grid is not None else MultiplicityGridSpec.minerva_default(multiplicity_name="N_p")
    spec_nch = MultiplicityGridSpec(
        kinematic_edges=spec.kinematic_edges,
        max_multiplicity=spec.max_multiplicity,
        kinematic_name=spec.kinematic_name,
        kinematic_unit=spec.kinematic_unit,
        multiplicity_name="N_ch",
    )

    enu = np.asarray(enu_true, dtype=np.float64).ravel()
    n_ev = int(enu.size)
    if n_ev == 0:
        raise ValueError("FlatTree_VARS contains 0 events.")

    cc_arr = np.asarray(cc, dtype=np.float64).ravel()
    pdgnu_arr = np.asarray(pdg_nu, dtype=np.float64).ravel()
    mode_arr = np.asarray(mode, dtype=np.float64).ravel()
    elep_arr = np.asarray(e_lep, dtype=np.float64).ravel()
    coslep_arr = np.asarray(cos_lep, dtype=np.float64).ravel()
    q2_arr = np.asarray(q2, dtype=np.float64).ravel()
    w_arr = np.asarray(w_true, dtype=np.float64).ravel()
    fscale_arr = np.asarray(f_scale_factor, dtype=np.float64).ravel()
    wgt_arr = (
        np.ones(n_ev, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel()
    )

    # NUISANCE FlatTree_VARS stores fScaleFactor in cm^2/nucleon/event (usually ~1e-41 for 1000 events)
    valid_scale = np.isfinite(fscale_arr) & (fscale_arr > 0.0)
    ev_xsec = np.where(valid_scale & np.isfinite(wgt_arr), fscale_arr * wgt_arr, 0.0)
    inclusive_xsec_total = float(np.sum(ev_xsec))

    # Muon momentum kinematics in beam frame (NUISANCE FlatTree_VARS uses GeV)
    m_mu = 0.1056583755
    pmu = np.sqrt(np.maximum(elep_arr * elep_arr - m_mu * m_mu, 0.0))
    cos_clamped = np.clip(np.where(np.isfinite(coslep_arr), coslep_arr, -1.0), -1.0, 1.0)
    sin_th = np.sqrt(np.maximum(1.0 - cos_clamped * cos_clamped, 0.0))
    theta_deg = np.degrees(np.arccos(cos_clamped))
    pt_gev = pmu * sin_th
    pz_gev = pmu * cos_clamped

    # MINERvA ME CC numu fiducial phase-space selection
    is_cc_numu = (np.rint(cc_arr) == 1) & (np.rint(pdgnu_arr) == 14)
    in_kin = (
        is_cc_numu
        & np.isfinite(theta_deg)
        & (theta_deg < float(max_muon_theta_deg))
        & np.isfinite(pz_gev)
        & (pz_gev > float(min_muon_pz_gev))
        & (pz_gev < float(max_muon_pz_gev))
    )
    selected_cc_xsec = float(np.sum(ev_xsec[in_kin]))

    # Final-state proton (N_p), charged-hadron (N_ch), and PRL 131, 011801 ME CC1pi+ (W < 1.4 GeV)
    # Note: PRL 131, 011801 selects 1.5 < p_mu < 20 GeV/c, theta_mu < 13 deg, W < 1.4 GeV
    # independently of the inclusive pz > 1.5 GeV/c cut (so 1.5 < p_mu < 1.54 at theta ~ 13 deg is kept).
    p_ke_min_gev = float(proton_ke_min_mev) * 1e-3
    pi_ke_min_gev = float(pion_ke_min_mev) * 1e-3
    n_p_arr = np.zeros(n_ev, dtype=np.int64)
    n_ch_arr = np.zeros(n_ev, dtype=np.int64)
    is_me_cc1pip_w14 = np.zeros(n_ev, dtype=bool)

    in_prl131_mu = (
        is_cc_numu
        & np.isfinite(pmu)
        & (pmu > 1.5)
        & (pmu < 20.0)
        & np.isfinite(theta_deg)
        & (theta_deg < 13.0)
        & np.isfinite(w_arr)
        & (w_arr > 0.0)
        & (w_arr < 1.4)
    )
    eval_indices = np.flatnonzero(in_kin | in_prl131_mu)
    for idx in eval_indices.tolist():
        pdgs = fs_pdg[idx]
        es = fs_e[idx]
        pxs = fs_px[idx]
        pys = fs_py[idx]
        pzs = fs_pz[idx]
        n_fs = min(len(pdgs), len(es), len(pxs), len(pys), len(pzs))
        np_ev = 0
        npi_ev = 0
        n_pip_35_350 = 0
        n_other_meson = 0
        for j in range(n_fs):
            pdg = int(pdgs[j])
            e_v = float(es[j])
            if pdg == 211:
                ke_pi_full = e_v - M_PION_CHARGED_GEV
                if math.isfinite(ke_pi_full) and 0.035 < ke_pi_full < 0.350:
                    n_pip_35_350 += 1
                else:
                    n_other_meson += 1
            elif pdg in (-211, 111, 321, -321, 311, 130, 310):
                n_other_meson += 1
            if pdg != 2212 and abs(pdg) != 211:
                continue
            px_v = float(pxs[j])
            py_v = float(pys[j])
            pz_v = float(pzs[j])
            pmag_h = math.sqrt(max(0.0, px_v * px_v + py_v * py_v + pz_v * pz_v))
            if pmag_h > 0.0:
                th_h = math.degrees(math.acos(max(-1.0, min(1.0, pz_v / pmag_h))))
                if float(blind_theta_min_deg) <= th_h <= float(blind_theta_max_deg):
                    continue
            if pdg == 2212:
                ke_p = e_v - M_PROTON_GEV
                if math.isfinite(ke_p) and ke_p > p_ke_min_gev:
                    np_ev += 1
            else:
                ke_pi = e_v - M_PION_CHARGED_GEV
                if math.isfinite(ke_pi) and ke_pi > pi_ke_min_gev:
                    npi_ev += 1
        if bool(in_kin[idx]):
            n_p_arr[idx] = np_ev
            n_ch_arr[idx] = np_ev + npi_ev
        # PRL 131, 011801 (NukeCC1pip): 1.5 < p_mu < 20 GeV/c, theta_mu < 13 deg, W < 1.4 GeV, 1 pi+ (35..350 MeV)
        if bool(in_prl131_mu[idx]) and n_pip_35_350 == 1 and n_other_meson == 0:
            is_me_cc1pip_w14[idx] = True

    pt_edges = np.asarray(spec.kinematic_edges, dtype=np.float64)
    pt_widths = np.diff(pt_edges)

    # 1D inclusive d sigma / dp_T (cm^2 / (GeV/c) / nucleon)
    pt_sel = pt_gev[in_kin]
    x_sel = ev_xsec[in_kin]
    pt_hist, _ = np.histogram(pt_sel, bins=pt_edges, weights=x_sel)
    pt_w2, _ = np.histogram(pt_sel, bins=pt_edges, weights=x_sel * x_sel)
    dsigma_dpt = pt_hist / pt_widths
    dsigma_dpt_err = np.sqrt(np.maximum(pt_w2, 0.0)) / pt_widths

    # 24-cell joint (N_p, p_T) and (N_ch, p_T) d^2 sigma / (dp_T dN)
    cell_widths = spec.cell_widths
    cells_np = spec.cell_index(n_p_arr[in_kin], pt_sel)
    cells_nch = spec_nch.cell_index(n_ch_arr[in_kin], pt_sel)

    x_np_24 = np.zeros(spec.n_cells, dtype=np.float64)
    w2_np_24 = np.zeros(spec.n_cells, dtype=np.float64)
    valid_np = cells_np >= 0
    if bool(np.any(valid_np)):
        np.add.at(x_np_24, cells_np[valid_np], x_sel[valid_np])
        np.add.at(w2_np_24, cells_np[valid_np], (x_sel[valid_np] ** 2))
    dsigma_np_24 = x_np_24 / cell_widths
    dsigma_np_24_err = np.sqrt(np.maximum(w2_np_24, 0.0)) / cell_widths

    x_nch_24 = np.zeros(spec_nch.n_cells, dtype=np.float64)
    w2_nch_24 = np.zeros(spec_nch.n_cells, dtype=np.float64)
    valid_nch = cells_nch >= 0
    if bool(np.any(valid_nch)):
        np.add.at(x_nch_24, cells_nch[valid_nch], x_sel[valid_nch])
        np.add.at(w2_nch_24, cells_nch[valid_nch], (x_sel[valid_nch] ** 2))
    dsigma_nch_24 = x_nch_24 / cell_widths
    dsigma_nch_24_err = np.sqrt(np.maximum(w2_nch_24, 0.0)) / cell_widths

    # E_nu, W, and Q^2 differential spectra
    enu_edges = np.asarray(PHASE2_OBSERVABLE_BINS["enu_reco"], dtype=np.float64)
    enu_h, _ = np.histogram(enu[in_kin], bins=enu_edges, weights=x_sel)
    dsigma_denu = enu_h / np.diff(enu_edges)

    w_edges = np.asarray(PHASE2_OBSERVABLE_BINS["w_exp"], dtype=np.float64)
    w_sel = w_arr[in_kin]
    w_valid = np.isfinite(w_sel) & (w_sel > 0.0)
    w_h, _ = np.histogram(w_sel[w_valid], bins=w_edges, weights=x_sel[w_valid])
    dsigma_dw = w_h / np.diff(w_edges)

    w_tot_xsec = float(np.sum(x_sel[w_valid]))
    w_delta_frac = float(np.sum(x_sel[w_valid & (w_sel < 1.4)]) / w_tot_xsec) if w_tot_xsec > 0.0 else 0.0
    w_highres_frac = (
        float(np.sum(x_sel[w_valid & (w_sel >= 1.4) & (w_sel < 1.8)]) / w_tot_xsec)
        if w_tot_xsec > 0.0
        else 0.0
    )
    w_dis_frac = float(np.sum(x_sel[w_valid & (w_sel >= 1.8)]) / w_tot_xsec) if w_tot_xsec > 0.0 else 0.0

    # Interaction mode decomposition on selected CC events
    ch_labels = _map_nuisance_mode_to_channel(mode_arr[in_kin])
    mode_fractions: Dict[str, float] = {}
    for ch_name in ("QE", "2p2h", "RES", "DIS", "COH", "Other"):
        ch_x = float(np.sum(x_sel[ch_labels == ch_name]))
        mode_fractions[ch_name] = float(ch_x / selected_cc_xsec) if selected_cc_xsec > 0.0 else 0.0

    # Multiplicity bin fractions (N_p = 0, 1, 2, >=3)
    np_clipped = np.minimum(n_p_arr[in_kin], spec.max_multiplicity)
    np_fracs: Dict[str, float] = {}
    for m_i, m_lbl in enumerate(spec.multiplicity_labels):
        m_x = float(np.sum(x_sel[np_clipped == m_i]))
        np_fracs[m_lbl] = float(m_x / selected_cc_xsec) if selected_cc_xsec > 0.0 else 0.0

    nch_clipped = np.minimum(n_ch_arr[in_kin], spec_nch.max_multiplicity)
    nch_fracs: Dict[str, float] = {}
    for m_i, m_lbl in enumerate(spec_nch.multiplicity_labels):
        m_x = float(np.sum(x_sel[nch_clipped == m_i]))
        nch_fracs[m_lbl] = float(m_x / selected_cc_xsec) if selected_cc_xsec > 0.0 else 0.0

    # Q^2 mean on selected CC events
    q2_sel = q2_arr[in_kin]
    q2_valid = np.isfinite(q2_sel) & (q2_sel >= 0.0)
    mean_q2_gev2 = (
        float(np.dot(q2_sel[q2_valid], x_sel[q2_valid]) / np.sum(x_sel[q2_valid]))
        if bool(np.any(q2_valid)) and float(np.sum(x_sel[q2_valid])) > 0.0
        else 0.0
    )

    # ME NukeCC1pip CH d sigma / dp_T (PRL 131, 011801)
    cc1pip_edges = np.asarray(MINERVA_ME_NUKECC1PIP_PT_EDGES, dtype=np.float64)
    cc1pip_widths = np.diff(cc1pip_edges)
    cc1pip_pt = pt_gev[is_me_cc1pip_w14]
    cc1pip_x = ev_xsec[is_me_cc1pip_w14]
    cc1pip_h, _ = np.histogram(cc1pip_pt, bins=cc1pip_edges, weights=cc1pip_x)
    cc1pip_w2, _ = np.histogram(cc1pip_pt, bins=cc1pip_edges, weights=cc1pip_x * cc1pip_x)
    dsigma_dpt_cc1pip_w14 = cc1pip_h / cc1pip_widths
    dsigma_dpt_cc1pip_w14_err = np.sqrt(np.maximum(cc1pip_w2, 0.0)) / cc1pip_widths

    return {
        "n_events_total": n_ev,
        "n_events_selected_cc_minerva": int(np.sum(in_kin)),
        "selection_efficiency_truth_phase_space": float(np.sum(in_kin) / max(1, n_ev)),
        "inclusive_xsec_cm2_per_nucleon": inclusive_xsec_total,
        "selected_cc_xsec_cm2_per_nucleon": selected_cc_xsec,
        "mean_q2_gev2": mean_q2_gev2,
        "pt_edges_gev_c": [float(v) for v in pt_edges.tolist()],
        "dsigma_dpt_inclusive": [float(v) for v in dsigma_dpt.tolist()],
        "dsigma_dpt_inclusive_err": [float(v) for v in dsigma_dpt_err.tolist()],
        "me_nukecc1pip_pt_edges_gev_c": [float(v) for v in cc1pip_edges.tolist()],
        "dsigma_dpt_me_cc1pip_w14": [float(v) for v in dsigma_dpt_cc1pip_w14.tolist()],
        "dsigma_dpt_me_cc1pip_w14_err": [float(v) for v in dsigma_dpt_cc1pip_w14_err.tolist()],
        "n_events_me_cc1pip_w14": int(np.sum(is_me_cc1pip_w14)),
        "grid_np": spec.to_dict(),
        "dsigma_dpt_np_24": [float(v) for v in dsigma_np_24.tolist()],
        "dsigma_dpt_np_24_err": [float(v) for v in dsigma_np_24_err.tolist()],
        "dsigma_dpt_nch_24": [float(v) for v in dsigma_nch_24.tolist()],
        "dsigma_dpt_nch_24_err": [float(v) for v in dsigma_nch_24_err.tolist()],
        "enu_edges_gev": [float(v) for v in enu_edges.tolist()],
        "dsigma_denu": [float(v) for v in dsigma_denu.tolist()],
        "w_edges_gev": [float(v) for v in w_edges.tolist()],
        "dsigma_dw": [float(v) for v in dsigma_dw.tolist()],
        "w_regime_fractions": {
            "delta_lt_1p4_gev": w_delta_frac,
            "higher_res_1p4_to_1p8_gev": w_highres_frac,
            "sis_dis_ge_1p8_gev": w_dis_frac,
        },
        "interaction_mode_fractions": mode_fractions,
        "np_multiplicity_fractions": np_fracs,
        "nch_multiplicity_fractions": nch_fracs,
    }


def extract_flattree_truth_predictions(
    flattree_path: Path,
    *,
    tree_name: str = "FlatTree_VARS",
    grid: Optional[MultiplicityGridSpec] = None,
    proton_ke_min_mev: float = DEFAULT_PROTON_KE_MIN_MEV,
    pion_ke_min_mev: float = DEFAULT_PION_KE_MIN_MEV,
    max_muon_theta_deg: float = MAX_MUON_THETA_DEG,
    min_muon_pz_gev: float = MIN_MUON_PZ_GEV,
    max_muon_pz_gev: float = MAX_MUON_PZ_GEV,
    blind_theta_min_deg: float = DEFAULT_BLIND_THETA_MIN_DEG,
    blind_theta_max_deg: float = DEFAULT_BLIND_THETA_MAX_DEG,
) -> Dict[str, Any]:
    """Read a NUISANCE ``nuisflat`` ``FlatTree_VARS`` ROOT file and compute MINERvA truth cross sections."""
    if not flattree_path.is_file():
        raise FileNotFoundError(f"NUISANCE FlatTree ROOT file not found: {flattree_path}")
    uproot: Any = importlib.import_module("uproot")
    ak: Any = importlib.import_module("awkward")

    with uproot.open(str(flattree_path)) as rf:
        if tree_name not in rf:
            raise ValueError(f"TTree {tree_name!r} not found in {flattree_path}; keys={list(rf.keys())}")
        t = rf[tree_name]
        avail = set(t.keys())
        needed = [
            "Enu_true",
            "cc",
            "PDGnu",
            "Mode",
            "ELep",
            "CosLep",
            "Q2",
            "W",
            "fScaleFactor",
            "pdg",
            "E",
            "px",
            "py",
            "pz",
        ]
        missing = [b for b in needed if b not in avail]
        if missing:
            raise ValueError(f"FlatTree_VARS missing required branches {missing} in {flattree_path}")
        extra = ["Weight"] if "Weight" in avail else []
        arrs = t.arrays(needed + extra, library="ak")

        enu = np.asarray(ak.to_numpy(arrs["Enu_true"]), dtype=np.float64)
        cc_v = np.asarray(ak.to_numpy(arrs["cc"]), dtype=np.float64)
        pdgnu = np.asarray(ak.to_numpy(arrs["PDGnu"]), dtype=np.float64)
        mode_v = np.asarray(ak.to_numpy(arrs["Mode"]), dtype=np.float64)
        elep = np.asarray(ak.to_numpy(arrs["ELep"]), dtype=np.float64)
        coslep = np.asarray(ak.to_numpy(arrs["CosLep"]), dtype=np.float64)
        q2_v = np.asarray(ak.to_numpy(arrs["Q2"]), dtype=np.float64)
        w_v = np.asarray(ak.to_numpy(arrs["W"]), dtype=np.float64)
        fscale = np.asarray(ak.to_numpy(arrs["fScaleFactor"]), dtype=np.float64)
        wgts = (
            np.asarray(ak.to_numpy(arrs["Weight"]), dtype=np.float64)
            if "Weight" in extra
            else None
        )
        fs_pdg = ak.to_list(arrs["pdg"])
        fs_e = ak.to_list(arrs["E"])
        fs_px = ak.to_list(arrs["px"])
        fs_py = ak.to_list(arrs["py"])
        fs_pz = ak.to_list(arrs["pz"])

    res = extract_flattree_truth_predictions_from_arrays(
        enu_true=enu,
        cc=cc_v,
        pdg_nu=pdgnu,
        mode=mode_v,
        e_lep=elep,
        cos_lep=coslep,
        q2=q2_v,
        w_true=w_v,
        f_scale_factor=fscale,
        fs_pdg=fs_pdg,
        fs_e=fs_e,
        fs_px=fs_px,
        fs_py=fs_py,
        fs_pz=fs_pz,
        weights=wgts,
        grid=grid,
        proton_ke_min_mev=proton_ke_min_mev,
        pion_ke_min_mev=pion_ke_min_mev,
        max_muon_theta_deg=max_muon_theta_deg,
        min_muon_pz_gev=min_muon_pz_gev,
        max_muon_pz_gev=max_muon_pz_gev,
        blind_theta_min_deg=blind_theta_min_deg,
        blind_theta_max_deg=blind_theta_max_deg,
    )
    res["flattree_path"] = str(flattree_path)
    return res


def rebin_flux_to_uniform_grid(
    flux_file: Path,
    output_path: Path,
    *,
    flux_hist: str = "flux_ch",
    step_gev: float = 0.1,
) -> Dict[str, Any]:
    """Losslessly project a variable-bin-width density flux ``TH1`` onto a uniform-width grid.

    Variable-bin-width ``dPhi/dE`` histograms (such as MINERvA's ``flux_ch;1``, whose
    bin widths jump from ``0.1 GeV`` to ``0.5 / 1.0 / 5.0 / 10.0 GeV`` above 10 GeV)
    cause ``TH1::GetRandom()``-based generators (NuWro and NEUT) to severely under-sample
    wide high-energy bins while ``Prepare*`` integrates with ``Integral("width")``.
    Subdividing onto a uniform grid (exact overlap-weighted density average) preserves
    both ``int Phi(E) dE`` and ``<E_nu>`` identically under rate AND density conventions.
    """
    if not flux_file.is_file():
        raise FileNotFoundError(f"Flux ROOT file not found: {flux_file}")
    if float(step_gev) <= 0.0:
        raise ValueError("step_gev must be strictly positive.")

    uproot: Any = importlib.import_module("uproot")
    with uproot.open(str(flux_file)) as rf:
        if flux_hist not in rf:
            raise KeyError(f"Flux histogram {flux_hist!r} not found in {flux_file}; keys={list(rf.keys())}")
        vals_raw, edges_raw = rf[flux_hist].to_numpy(flow=False)

    vals = np.asarray(vals_raw, dtype=np.float64).ravel()
    edges = np.asarray(edges_raw, dtype=np.float64).ravel()
    widths = np.diff(edges)
    if vals.size == 0 or edges.size != vals.size + 1:
        raise ValueError(f"Invalid flux histogram {flux_hist!r} in {flux_file}.")

    integral_orig = float(np.sum(vals * widths))
    centers_orig = 0.5 * (edges[:-1] + edges[1:])
    mean_e_orig = float(np.sum(centers_orig * vals * widths) / integral_orig) if integral_orig > 0.0 else 0.0

    already_uniform = bool(np.allclose(widths, widths[0], rtol=1e-6, atol=1e-12))
    e_lo = float(edges[0])
    e_hi = float(edges[-1])
    n_u = max(1, int(round((e_hi - e_lo) / float(step_gev))))
    u_edges = np.linspace(e_lo, e_hi, n_u + 1, dtype=np.float64)
    u_widths = np.diff(u_edges)
    u_vals = np.zeros(n_u, dtype=np.float64)

    # Exact piecewise-constant overlap integral: preserves total flux integral to machine precision
    for j in range(vals.size):
        s_lo = float(edges[j])
        s_hi = float(edges[j + 1])
        v_j = float(vals[j])
        if v_j == 0.0 or s_hi <= s_lo:
            continue
        i_start = max(0, int(np.searchsorted(u_edges, s_lo, side="right")) - 1)
        i_end = min(n_u, int(np.searchsorted(u_edges, s_hi, side="left")) + 1)
        for i in range(i_start, i_end):
            ov = min(s_hi, float(u_edges[i + 1])) - max(s_lo, float(u_edges[i]))
            if ov > 0.0:
                u_vals[i] += v_j * (ov / float(u_widths[i]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with uproot.recreate(str(output_path)) as out_rf:
        out_rf[flux_hist] = (u_vals, u_edges)

    integral_u = float(np.sum(u_vals * u_widths))
    u_centers = 0.5 * (u_edges[:-1] + u_edges[1:])
    mean_e_u = float(np.sum(u_centers * u_vals * u_widths) / integral_u) if integral_u > 0.0 else 0.0
    mean_e_u_rate = float(np.sum(u_centers * u_vals) / np.sum(u_vals)) if float(np.sum(u_vals)) > 0.0 else 0.0

    return {
        "rebinned": not already_uniform,
        "output_path": str(output_path),
        "flux_hist": str(flux_hist),
        "n_bins_orig": int(vals.size),
        "n_bins_uniform": int(n_u),
        "step_gev": float(u_widths[0]),
        "integral_orig": integral_orig,
        "integral_uniform": integral_u,
        "mean_e_orig_gev": mean_e_orig,
        "mean_e_uniform_density_gev": mean_e_u,
        "mean_e_uniform_rate_gev": mean_e_u_rate,
    }


def _snap_covariance_unit_scale(med_ratio: float) -> float:
    """Snap a NUISANCE ``*_COV`` unit-scale mismatch to an exact power of 10 (e.g. ``1e-76``).

    Prevents slight rounding differences between ``*_data`` bin errors and
    ``sqrt(diag(*_COV))`` (or stat-only errors vs. total covariance) from corrupting
    the full covariance matrix with an arbitrary non-decade multiplier.
    """
    if not math.isfinite(med_ratio) or med_ratio <= 0.0:
        return 1.0
    log_r = math.log10(med_ratio)
    nearest_pow = int(round(log_r))
    if abs(nearest_pow) >= 2 and abs(log_r - float(nearest_pow)) <= 0.35:
        return float(10.0 ** nearest_pow)
    if abs(log_r) > 1.0:
        return float(med_ratio)
    return 1.0


def parse_nuiscomp_root_output(nuiscomp_root: Path) -> Dict[str, Any]:
    """Parse ``nuiscomp`` output ROOT file (1D ``TH1D`` and 2D ``TH2D`` ``*_data``, ``*_MC``, ``*_COV``)."""
    if not nuiscomp_root.is_file():
        raise FileNotFoundError(f"NUISANCE nuiscomp output ROOT file not found: {nuiscomp_root}")
    uproot: Any = importlib.import_module("uproot")

    channels: Dict[str, Any] = {}
    official_chi2_by_sample: Dict[str, float] = {}
    official_ndof_by_sample: Dict[str, int] = {}
    with uproot.open(str(nuiscomp_root)) as rf:
        raw_keys = [str(k).split(";", 1)[0] for k in rf.keys()]
        if "likelihood_hist" in raw_keys:
            try:
                lh_obj = rf["likelihood_hist"]
                lh_vals = np.asarray(lh_obj.to_numpy(flow=False)[0], dtype=np.float64).ravel()
                lh_lbls = [str(lbl) for lbl in lh_obj.axis().labels()]
                for lbl, val in zip(lh_lbls, lh_vals.tolist()):
                    if math.isfinite(float(val)):
                        official_chi2_by_sample[lbl] = float(val)
            except Exception:  # noqa: BLE001
                pass
        if "ndof_hist" in raw_keys:
            try:
                nd_obj = rf["ndof_hist"]
                nd_vals = np.asarray(nd_obj.to_numpy(flow=False)[0], dtype=np.float64).ravel()
                nd_lbls = [str(lbl) for lbl in nd_obj.axis().labels()]
                for lbl, val in zip(nd_lbls, nd_vals.tolist()):
                    if math.isfinite(float(val)):
                        official_ndof_by_sample[lbl] = int(round(float(val)))
            except Exception:  # noqa: BLE001
                pass

        data_keys = sorted(set(k for k in raw_keys if k.endswith("_data")))
        for dk in data_keys:
            stem = dk[: -len("_data")]
            mk = f"{stem}_MC"
            if mk not in raw_keys:
                continue
            d_obj = rf[dk]
            m_obj = rf[mk]
            try:
                d_tup = d_obj.to_numpy(flow=False)
                m_tup = m_obj.to_numpy(flow=False)
            except Exception:  # noqa: BLE001
                continue

            ndim = len(d_tup) - 1
            if ndim not in (1, 2) or len(m_tup) != len(d_tup):
                continue

            x_edges_list: List[float] = []
            y_edges_list: List[float] = []
            edges_list: List[float] = []
            shape_2d: Optional[List[int]] = None
            widths: Optional[np.ndarray[Any, Any]] = None
            cov_candidate_np: Optional[np.ndarray[Any, Any]] = None
            d_arr: np.ndarray[Any, Any] = np.zeros(0, dtype=np.float64)
            m_arr: np.ndarray[Any, Any] = np.zeros(0, dtype=np.float64)
            d_err: np.ndarray[Any, Any] = np.zeros(0, dtype=np.float64)

            for cov_cand in (f"{stem}_COV", f"{stem}_cov"):
                if cov_cand in raw_keys:
                    try:
                        c_raw, _, _ = rf[cov_cand].to_numpy(flow=False)
                        c_np = np.asarray(c_raw, dtype=np.float64)
                        if c_np.ndim == 2 and c_np.shape[0] == c_np.shape[1] and bool(np.isfinite(c_np).all()):
                            if float(np.max(np.abs(c_np))) > 0.0:
                                cov_candidate_np = 0.5 * (c_np + c_np.T)
                                break
                    except Exception:  # noqa: BLE001
                        pass

            if ndim == 1:
                d_vals_1d, d_edges = d_tup
                m_vals_1d, _ = m_tup
                d_arr = np.asarray(d_vals_1d, dtype=np.float64).ravel()
                m_arr = np.asarray(m_vals_1d, dtype=np.float64).ravel()
                if d_arr.size != m_arr.size or d_arr.size == 0:
                    continue
                d_err = (
                    np.asarray(d_obj.errors(flow=False), dtype=np.float64).ravel()
                    if hasattr(d_obj, "errors")
                    else np.maximum(0.1 * np.abs(d_arr), 1e-45)
                )
                if isinstance(d_edges, np.ndarray) and d_edges.ndim == 1 and d_edges.size == d_arr.size + 1:
                    widths = np.diff(np.asarray(d_edges, dtype=np.float64))
                    edges_list = [float(v) for v in d_edges.tolist()]
            else:
                # 2D TH2D channel (e.g. MINERvA_CC0pi_XSec_2Dptpz_nu, MINERvA_CCinc_XSec_2DEavq3_nu)
                d_2d_raw, x_edges_raw, y_edges_raw = d_tup
                m_2d_raw, _, _ = m_tup
                d_2d = np.asarray(d_2d_raw, dtype=np.float64)
                m_2d = np.asarray(m_2d_raw, dtype=np.float64)
                if d_2d.shape != m_2d.shape or d_2d.size == 0:
                    continue
                x_e = np.asarray(x_edges_raw, dtype=np.float64).ravel()
                y_e = np.asarray(y_edges_raw, dtype=np.float64).ravel()
                x_edges_list = [float(v) for v in x_e.tolist()]
                y_edges_list = [float(v) for v in y_e.tolist()]
                shape_2d = [int(d_2d.shape[0]), int(d_2d.shape[1])]

                # Prefer NUISANCE's active unmasked *_data_1D / *_MC_1D projection when present
                used_1d_proj = False
                if f"{stem}_data_1D" in raw_keys and f"{stem}_MC_1D" in raw_keys:
                    try:
                        d1_obj = rf[f"{stem}_data_1D"]
                        m1_obj = rf[f"{stem}_MC_1D"]
                        d1_v = np.asarray(d1_obj.to_numpy(flow=False)[0], dtype=np.float64).ravel()
                        m1_v = np.asarray(m1_obj.to_numpy(flow=False)[0], dtype=np.float64).ravel()
                        if d1_v.size == m1_v.size and d1_v.size > 0:
                            d_arr = d1_v
                            m_arr = m1_v
                            d_err = (
                                np.asarray(d1_obj.errors(flow=False), dtype=np.float64).ravel()
                                if hasattr(d1_obj, "errors")
                                else np.maximum(0.1 * np.abs(d_arr), 1e-45)
                            )
                            used_1d_proj = True
                    except Exception:  # noqa: BLE001
                        used_1d_proj = False

                if not used_1d_proj:
                    d_err_2d = (
                        np.asarray(d_obj.errors(flow=False), dtype=np.float64)
                        if hasattr(d_obj, "errors")
                        else np.maximum(0.1 * np.abs(d_2d), 1e-45)
                    )
                    # Determine whether *_COV uses C-order (x-major) or F-order (y-major) flattening
                    flat_order: Literal["C", "F"] = "C"
                    if cov_candidate_np is not None and cov_candidate_np.shape == (d_2d.size, d_2d.size):
                        diag_c = np.diag(cov_candidate_np)
                        e_c = d_err_2d.ravel(order="C") ** 2
                        e_f = d_err_2d.ravel(order="F") ** 2
                        if np.all(diag_c > 0.0) and np.all(e_c > 0.0) and np.all(e_f > 0.0):
                            r_c = e_c / diag_c
                            r_f = e_f / diag_c
                            rel_spread_c = float(np.std(r_c) / max(float(np.mean(r_c)), 1e-300))
                            rel_spread_f = float(np.std(r_f) / max(float(np.mean(r_f)), 1e-300))
                            if rel_spread_f < rel_spread_c:
                                flat_order = "F"
                    d_arr = d_2d.ravel(order=flat_order)
                    m_arr = m_2d.ravel(order=flat_order)
                    d_err = d_err_2d.ravel(order=flat_order)
                    if x_e.size == d_2d.shape[0] + 1 and y_e.size == d_2d.shape[1] + 1:
                        areas_2d = np.outer(np.diff(x_e), np.diff(y_e))
                        widths = areas_2d.ravel(order=flat_order)

            # Align full covariance TH2D (*_COV) using exact power-of-10 unit snapping (e.g. 1e-76)
            cov_mat: Optional[np.ndarray[Any, Any]] = None
            cov_unit_scale: float = 1.0
            if cov_candidate_np is not None and cov_candidate_np.shape == (d_arr.size, d_arr.size):
                sym = cov_candidate_np.copy()
                diag_c = np.diag(sym)
                pos_both = (diag_c > 0.0) & np.isfinite(d_err) & (d_err > 0.0)
                if bool(np.any(pos_both)):
                    ratios = (d_err[pos_both] ** 2) / diag_c[pos_both]
                    med_ratio = float(np.median(ratios))
                    snapped = _snap_covariance_unit_scale(med_ratio)
                    if snapped != 1.0:
                        cov_unit_scale = snapped
                        sym = sym * snapped
                cov_mat = sym

            cov_source = "nuiscomp_full_covariance"
            if cov_mat is None:
                cov_source = "diagonal_data_errors"
                safe_err = np.where(np.isfinite(d_err) & (d_err > 0.0), d_err, np.maximum(0.1 * np.abs(d_arr), 1e-45))
                cov_mat = np.diag(safe_err ** 2)

            chi2_info = correlated_chi2_summary(d_arr, m_arr, cov_mat, bin_widths=widths)
            ch_entry: Dict[str, Any] = {
                "ndim": int(ndim),
                "n_bins": int(d_arr.size),
                "edges": edges_list,
                "data": [float(v) for v in d_arr.tolist()],
                "data_err": [float(v) for v in d_err.tolist()],
                "mc_prediction": [float(v) for v in m_arr.tolist()],
                "covariance_source": cov_source,
                "covariance_unit_scale_applied": cov_unit_scale,
                "nuiscomp_official_chi2": official_chi2_by_sample.get(stem),
                "nuiscomp_official_ndof": official_ndof_by_sample.get(stem),
                "chi2_summary": chi2_info,
            }
            if ndim == 2:
                ch_entry["shape_2d"] = shape_2d
                ch_entry["x_edges"] = x_edges_list
                ch_entry["y_edges"] = y_edges_list
            channels[stem] = ch_entry

    return {
        "nuiscomp_root": str(nuiscomp_root),
        "n_channels": len(channels),
        "channels": channels,
    }


def run_nuisance_generator_pipeline(
    *,
    model_id: str,
    flux_file: Path,
    output_dir: Path,
    n_events: int = 10000,
    flux_hist: str = "flux_ch",
    seed: int = 202601,
    nuiscomp_samples: Sequence[str] = (
        "MINERvA_CC0pi_XSec_1Dpt_nu",
        "MINERvA_CC1pip_XSec_1Dpmu_nu_2017",
    ),
    docker_image: str = DEFAULT_NUISANCE_DOCKER_IMAGE,
    timeout_s: int = 1800,
) -> Dict[str, Any]:
    """Run a real neutrino event generator + NUISANCE ``nuisflat`` + ``nuiscomp`` inside Docker.

    Supported ``model_id`` values: ``GENIE_3_AR23``, ``GENIE_3_G18_10a``,
    ``GENIE_3_G21_11a``, ``NuWro_21_09``, ``NEUT_5``.
    """
    if model_id not in SUPPORTED_NUISANCE_GENERATORS:
        raise ValueError(
            f"Unsupported model_id {model_id!r}; expected one of {SUPPORTED_NUISANCE_GENERATORS}."
        )
    if not flux_file.is_file():
        raise FileNotFoundError(f"Flux ROOT file not found: {flux_file}")
    if int(n_events) < 100:
        raise ValueError("n_events must be >= 100 for physically meaningful generator runs.")

    env_info = detect_nuisance_environment(docker_image=docker_image, probe_external=True)
    if not env_info["docker_available"]:
        raise FileNotFoundError(
            f"Docker NUISANCE container {docker_image!r} is not available locally. Build it with:\n"
            f"  docker build -f docker/Dockerfile.nuisance-gen -t {docker_image} ."
        )
    docker_exe = str(env_info["docker"]["cli_path"] or "docker")
    img_prov = inspect_nuisance_docker_provenance(image=docker_image) or {}

    output_dir.mkdir(parents=True, exist_ok=True)
    flux_in_c = f"/flux/{flux_file.name}"
    prep_root_c = f"/out/{model_id}_prepared.root"
    flat_root_c = f"/out/{model_id}_flat.root"
    nuiscomp_root_c = f"/out/{model_id}_nuiscomp.root"
    flux_rebinned_uniform = False

    if model_id in GENIE_TUNE_BY_MODEL_ID:
        tune = GENIE_TUNE_BY_MODEL_ID[model_id]
        gen_name = "GENIE 3.04.00"
        nuis_prefix = "GENIE"
        spline_c = f"/opt/genie_xsec/3_04_00/{tune}/gxspl-min.xml.gz"
        gen_cmd_lines = [
            f"gevgen -n {int(n_events)} -p 14 -t '{CH_GENIE_TARGET_SPEC}' "
            f"-e 0.0,30.0 -f '{flux_in_c},{flux_hist}' "
            f"--seed {int(seed)} --tune '{tune}' --cross-sections '{spline_c}' "
            f"-o /out/{model_id}_raw.ghep.root",
            f"PrepareGENIE -i /out/{model_id}_raw.ghep.root "
            f"-f '{flux_in_c},{flux_hist}' -t '{CH_GENIE_TARGET_SPEC}' "
            f"-o '{prep_root_c}'",
        ]
    elif model_id == "NuWro_21_09":
        tune = "NuWro_21.09.2_LFG_MEC_CH"
        gen_name = "NuWro 21.09.2"
        nuis_prefix = "NuWro"
        # NuWro samples TH1 via GetRandom() (bin-content-as-rate) while PrepareNuWroEvents integrates
        # via Integral("width"); lossless uniform rebinning makes both conventions exact simultaneously.
        uniform_flux_host = output_dir / f"{model_id}_uniform_flux.root"
        rebin_meta = rebin_flux_to_uniform_grid(flux_file, uniform_flux_host, flux_hist=flux_hist, step_gev=0.1)
        flux_rebinned_uniform = bool(rebin_meta["rebinned"])
        flux_gen_c = f"/out/{uniform_flux_host.name}"
        gen_cmd_lines = [
            f"nuis gen NuWro -n {int(n_events)} -P numu -t CH "
            f"-p 'random_seed={int(seed)}' "
            f"-f '{flux_gen_c},{flux_hist}' -o '{prep_root_c}'",
        ]
    else:
        tune = "NEUT_5_LFG_Nieves2p2h_CH"
        gen_name = "NEUT"
        nuis_prefix = "NEUT"
        # NEUT samples TH1 via GetRandom() while PrepareNEUT integrates via Integral("width").
        uniform_flux_host = output_dir / f"{model_id}_uniform_flux.root"
        rebin_meta = rebin_flux_to_uniform_grid(flux_file, uniform_flux_host, flux_hist=flux_hist, step_gev=0.1)
        flux_rebinned_uniform = bool(rebin_meta["rebinned"])
        flux_gen_c = f"/out/{uniform_flux_host.name}"
        gen_cmd_lines = [
            f"nuis gen NEUT -n {int(n_events)} -P numu -t CH "
            f"-f '{flux_gen_c},{flux_hist}' -o '{prep_root_c}'",
        ]

    # Write NUISANCE comparison card (if samples requested)
    card_xml_path = output_dir / f"{model_id}_nuiscomp.xml"
    run_nuiscomp = len(nuiscomp_samples) > 0
    if run_nuiscomp:
        card_xml = build_nuisance_card_xml(
            [(str(s), f"{nuis_prefix}:{prep_root_c}") for s in nuiscomp_samples]
        )
        card_xml_path.write_text(card_xml, encoding="utf-8", newline="\n")

    script_lines: List[str] = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "cd /out",
    ]
    script_lines.extend(gen_cmd_lines)
    script_lines.append(
        f"nuisflat -i '{nuis_prefix}:{prep_root_c}' -f GenericVectors -o '{flat_root_c}'"
    )
    if run_nuiscomp:
        script_lines.append(
            f"nuiscomp -c '/out/{card_xml_path.name}' -o '{nuiscomp_root_c}'"
        )

    runner_sh = output_dir / f"run_{model_id}.sh"
    runner_sh.write_text("\n".join(script_lines) + "\n", encoding="utf-8", newline="\n")

    argv = build_docker_nuisance_command(
        container_cmd=["bash", f"/out/{runner_sh.name}"],
        readonly_mounts={flux_file.parent: "/flux"},
        readwrite_mounts={output_dir: "/out"},
        image=docker_image,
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
        tail_err = "\n".join(((proc.stderr or "") + "\n" + (proc.stdout or "")).splitlines()[-40:])
        raise RuntimeError(f"NUISANCE generator run {model_id!r} failed (exit {proc.returncode}):\n{tail_err}")

    flat_host = output_dir / f"{model_id}_flat.root"
    nuiscomp_host = output_dir / f"{model_id}_nuiscomp.root"
    truth_pred = extract_flattree_truth_predictions(flat_host)
    nuiscomp_parsed = parse_nuiscomp_root_output(nuiscomp_host) if (run_nuiscomp and nuiscomp_host.is_file()) else None

    prov = GeneratorRunProvenance(
        model_id=model_id,
        generator=gen_name,
        tune=tune,
        docker_image=str(docker_image),
        docker_image_id=str(env_info["docker"].get("image_id") or ""),
        nuisance_git_sha=str(img_prov.get("nuisance_git_sha") or ""),
        root_version=str(img_prov.get("root_version") or ""),
        flux_file=str(flux_file),
        flux_hist_key=str(flux_hist),
        target_composition="CH (12/13 C12 + 1/13 H1)",
        n_events_requested=int(n_events),
        n_events_generated=int(truth_pred["n_events_total"]),
        inclusive_xsec_cm2_per_nucleon=float(truth_pred["inclusive_xsec_cm2_per_nucleon"]),
        selected_cc_xsec_cm2_per_nucleon=float(truth_pred["selected_cc_xsec_cm2_per_nucleon"]),
        flat_tree_path=str(flat_host),
        nuiscomp_root_path=str(nuiscomp_host) if nuiscomp_host.is_file() else None,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        flux_rebinned_uniform=flux_rebinned_uniform,
    )

    return {
        "model_id": model_id,
        "provenance": prov.to_dict(),
        "truth_predictions": truth_pred,
        "nuiscomp_published_channels": nuiscomp_parsed,
    }


def fold_truth_predictions_with_response(
    truth_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    bin_widths: Union[Sequence[float], np.ndarray[Any, Any]],
    integrated_flux_cm2_per_pot: float,
    n_target_nucleons: float,
    pot_used: float,
    background_counts: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
) -> Dict[str, Any]:
    """Forward-fold a generator's truth differential cross section through GEANT4 detector response.

    Maps truth ``d sigma / dx`` (``cm^2 / unit / nucleon``) to expected truth yields
    ``N_true_j = (d sigma / dx)_j * dx_j * Phi * T * POT`` and detector-level
    reconstructed yields ``N_reco = R @ N_true + B``.
    """
    t_xsec = np.asarray(truth_xsec, dtype=np.float64).ravel()
    R = np.asarray(response_matrix, dtype=np.float64)
    dx = np.asarray(bin_widths, dtype=np.float64).ravel()
    n_true = int(t_xsec.size)
    if n_true == 0 or dx.size != n_true:
        raise ValueError(f"truth_xsec ({n_true}) and bin_widths ({dx.size}) must match and be non-empty.")
    if R.ndim != 2 or R.shape[1] != n_true:
        raise ValueError(f"response_matrix shape {R.shape} incompatible with n_true={n_true}.")
    if float(integrated_flux_cm2_per_pot) <= 0.0 or float(n_target_nucleons) <= 0.0 or float(pot_used) <= 0.0:
        raise ValueError("integrated_flux_cm2_per_pot, n_target_nucleons, and pot_used must be strictly positive.")

    exposure = float(integrated_flux_cm2_per_pot) * float(n_target_nucleons) * float(pot_used)
    n_true_expected = t_xsec * dx * exposure
    n_reco_signal = R @ n_true_expected
    if background_counts is not None:
        bkg = np.asarray(background_counts, dtype=np.float64).ravel()
        if bkg.size != R.shape[0]:
            raise ValueError(f"background_counts ({bkg.size}) must match response rows ({R.shape[0]}).")
    else:
        bkg = np.zeros(R.shape[0], dtype=np.float64)
    n_reco_total = n_reco_signal + bkg

    return {
        "exposure_nucleon_pot_cm2": exposure,
        "expected_truth_yields": [float(v) for v in n_true_expected.tolist()],
        "folded_reco_signal_yields": [float(v) for v in n_reco_signal.tolist()],
        "folded_reco_total_yields": [float(v) for v in n_reco_total.tolist()],
        "total_expected_truth_events": float(np.sum(n_true_expected)),
        "total_folded_reco_signal_events": float(np.sum(n_reco_signal)),
        "total_folded_reco_events": float(np.sum(n_reco_total)),
    }


def compare_generators_with_wiener_ac(
    *,
    measured_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
    measured_cov: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    ac_smearing_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    generator_truth_xsecs: Mapping[str, Union[Sequence[float], np.ndarray[Any, Any]]],
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    rcond: float = 1e-12,
) -> Dict[str, Any]:
    """Fold every generator's truth spectrum through Wiener-SVD ``A_C`` and compute full + shape-only ``chi^2``.

    Uses ACDSO's exact ``wiener_svd_model_chi2`` (which applies ``m_reg = A_C @ m_true``)
    and ``correlated_chi2_summary`` (absolute + Peelle-free shape-only covariance) so
    model comparisons have zero regularization bias.
    """
    data_arr = np.asarray(measured_xsec, dtype=np.float64).ravel()
    cov_arr = np.asarray(measured_cov, dtype=np.float64)
    A_C = np.asarray(ac_smearing_matrix, dtype=np.float64)
    n = int(data_arr.size)
    if n == 0 or cov_arr.shape != (n, n) or A_C.shape != (n, n):
        raise ValueError(
            f"Incompatible shapes: measured={data_arr.shape}, cov={cov_arr.shape}, A_C={A_C.shape}."
        )
    if not generator_truth_xsecs:
        raise ValueError("Provide at least one generator truth cross-section prediction.")

    widths_arr: Optional[np.ndarray[Any, Any]] = None
    if bin_widths is not None:
        widths_arr = np.asarray(bin_widths, dtype=np.float64).ravel()
        if widths_arr.size != n:
            raise ValueError(f"bin_widths length ({widths_arr.size}) must match measured_xsec ({n}).")

    per_generator: Dict[str, Any] = {}
    ranking: List[Dict[str, Any]] = []

    for gen_name, raw_truth in generator_truth_xsecs.items():
        m_true = np.asarray(raw_truth, dtype=np.float64).ravel()
        if m_true.size != n:
            raise ValueError(f"Generator {gen_name!r} length ({m_true.size}) != measured ({n}).")
        m_reg = np.asarray(A_C @ m_true, dtype=np.float64)

        wsvd_cmp = wiener_svd_model_chi2(
            data_arr, m_true, cov_arr, A_C, bin_widths=widths_arr, rcond=rcond
        )
        wsvd_abs = wsvd_cmp["absolute"]
        chi2_full = correlated_chi2_summary(
            data_arr, m_reg, cov_arr, bin_widths=widths_arr, rcond=rcond
        )

        abs_block = chi2_full["absolute"]
        sh_block = chi2_full.get("shape_only")
        per_generator[str(gen_name)] = {
            "truth_xsec": [float(v) for v in m_true.tolist()],
            "ac_smeared_xsec": [float(v) for v in m_reg.tolist()],
            "wiener_svd_abs_chi2": float(wsvd_abs["chi2"]),
            "wiener_svd_abs_dof": int(wsvd_abs["dof"]),
            "wiener_svd_abs_reduced_chi2": float(wsvd_abs["reduced_chi2"]),
            "wiener_svd_abs_p_value": float(wsvd_abs["p_value"]),
            "correlated_chi2_summary": chi2_full,
        }
        ranking.append(
            {
                "generator": str(gen_name),
                "abs_chi2": float(abs_block["chi2"]),
                "abs_dof": int(abs_block["dof"]),
                "abs_reduced_chi2": float(abs_block["reduced_chi2"]),
                "abs_p_value": float(abs_block["p_value"]),
                "shape_chi2": (
                    float(sh_block["chi2"])
                    if isinstance(sh_block, dict) and sh_block.get("chi2") is not None
                    else None
                ),
                "shape_dof": int(sh_block["dof"]) if isinstance(sh_block, dict) else None,
                "shape_reduced_chi2": (
                    float(sh_block["reduced_chi2"])
                    if isinstance(sh_block, dict) and sh_block.get("reduced_chi2") is not None
                    else None
                ),
                "shape_p_value": (
                    float(sh_block["p_value"])
                    if isinstance(sh_block, dict) and sh_block.get("p_value") is not None
                    else None
                ),
                "max_abs_pull": float(chi2_full["max_abs_pull"]),
            }
        )

    ranking.sort(key=lambda r: float(r["abs_chi2"]))
    return {
        "n_bins": n,
        "n_generators": len(per_generator),
        "ac_smearing_applied": True,
        "ranking_by_abs_chi2": ranking,
        "per_generator": per_generator,
    }


def compute_published_minerva_channel_chi2(
    *,
    channel_name: str,
    published_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
    published_cov: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    generator_predictions: Mapping[str, Union[Sequence[float], np.ndarray[Any, Any]]],
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    rcond: float = 1e-12,
) -> Dict[str, Any]:
    """Compare multiple real generator predictions against a published MINERvA channel with full covariance."""
    pub = np.asarray(published_xsec, dtype=np.float64).ravel()
    cov = np.asarray(published_cov, dtype=np.float64)
    ident = np.eye(pub.size, dtype=np.float64)
    comp = compare_generators_with_wiener_ac(
        measured_xsec=pub,
        measured_cov=cov,
        ac_smearing_matrix=ident,
        generator_truth_xsecs=generator_predictions,
        bin_widths=bin_widths,
        rcond=rcond,
    )
    comp["channel_name"] = str(channel_name)
    comp["ac_smearing_applied"] = False
    return comp


__all__ = [
    "DEFAULT_NUISANCE_DOCKER_IMAGE",
    "CH_GENIE_TARGET_SPEC",
    "SUPPORTED_NUISANCE_GENERATORS",
    "GENIE_TUNE_BY_MODEL_ID",
    "NUISANCE_MINERVA_CHANNELS",
    "GeneratorRunProvenance",
    "detect_nuisance_environment",
    "inspect_nuisance_docker_provenance",
    "build_nuisance_card_xml",
    "build_docker_nuisance_command",
    "extract_flattree_truth_predictions_from_arrays",
    "extract_flattree_truth_predictions",
    "rebin_flux_to_uniform_grid",
    "parse_nuiscomp_root_output",
    "run_nuisance_generator_pipeline",
    "fold_truth_predictions_with_response",
    "compare_generators_with_wiener_ac",
    "compute_published_minerva_channel_chi2",
]
