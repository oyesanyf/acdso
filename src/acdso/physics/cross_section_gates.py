"""Blinded HEP Cross-Section Stop/Go Gate Runner (Gates 0, 1, 2 & Multi-Universe Propagation).

Enforces strict fail-closed blinding discipline for neutrino scattering
multi-differential cross-section analyses (e.g., MINERvA ME nu_mu CC proton and
charged-hadron multiplicity d^2 sigma / (dp_T dN)):

- **Gate 0 (Topic & Branch/Contract Readiness)**: Verifies analysis topic clearance,
  ROOT branch existence & population (prong kinematics, proton score, Michel
  electrons, truth branches), and ACDSO `DataFrameContract` / `DimensionalContract`.
- **Gate 1 (Inclusive Benchmark Reproduction)**: Verifies that the measured
  inclusive ``d sigma / dp_T`` reproduces the published inclusive cross section
  within full covariance (absolute & shape-only ``chi^2``) BEFORE opening
  multiplicity in data.
- **Gate 2 (Fake-Data Unfolding Closure)**: Runs automated independent split-half
  and reweighted alternate-model fake-data closure tests, checks diagonal fractions
  and condition number, evaluates ``N>=3 -> N>=2`` merging if needed, and derives
  the fractional unfolding-bias covariance.
- **Fail-Closed Unblinding & Automatic Artifact Persistence**: Refuses to compute
  or expose unblinded data multiplicity (raising `BlindingViolationError`) until
  Gates 0, 1, and 2 ALL pass; automatically saves folded spectrum, response matrix,
  efficiency, covariance matrices, unfolded cross section, and gate audit trail.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from acdso.contracts.schema import DataFrameContract
from acdso.contracts.validator import ContractReport, validate_dataframe_contract
from acdso.physics.covariance import (
    MultiUniverseCovarianceResult,
    build_total_covariance,
    correlated_chi2_summary,
)
from acdso.physics.io import audit_root_tree_branches
from acdso.physics.unfolding import (
    MINERVA_PT_EDGES,
    Gate2ClosureReport,
    MultiplicityGridSpec,
    UnfoldingResult,
    check_multiplicity_sum_rule,
    extract_differential_cross_section,
    run_gate2_closure_suite,
    scale_smearing_matrix_for_xsec,
    unfold_dagostini,
    unfold_matrix_inversion,
    unfold_wiener_svd,
    wiener_svd_model_chi2,
)
from acdso.physics.units import DimensionalContract

MINERVA_KINEMATIC_CUTS: Dict[str, Any] = {
    "muon_theta_max_deg": 20.0,
    "muon_p_parallel_min_gev_c": 1.5,
    "muon_p_parallel_max_gev_c": 60.0,
    "proton_ke_min_mev": 125.0,
    "pion_ke_min_mev": 35.0,
    "hadron_polar_blind_min_deg": 70.0,
    "hadron_polar_blind_max_deg": 110.0,
    "pt_edges_gev_c": list(MINERVA_PT_EDGES),
    "multiplicity_bins": ["0", "1", "2", ">=3"],
}

MINERVA_SYSTEMATIC_FAMILIES: Tuple[Dict[str, str], ...] = (
    {"id": "flux", "treatment": "NuMI ME PPFX + nu-e constrained toolkit universes", "known_scale": "3.3% constrained"},
    {"id": "muon_energy_scale", "treatment": "Shifted MINOS + range muon momentum universes", "known_scale": "1.0% on scale"},
    {"id": "target_mass", "treatment": "Tracker hydrocarbon fiducial mass normalization", "known_scale": "1.4%"},
    {"id": "hadron_reinteraction", "treatment": "GEANT4 proton & pion inelastic cross-section reweights", "known_scale": "To measure"},
    {"id": "proton_score_birks_dedx", "treatment": "Birks constant, dE/dx, energy scale & material shifts", "known_scale": "To measure"},
    {"id": "tracking_prong_merging", "treatment": "Data/MC tracking & two-track prong-merging efficiency", "known_scale": "To measure"},
    {"id": "fsi_rescattering", "treatment": "GENIE nucleon/pion FSI mean free path, absorption & charge exchange", "known_scale": "To measure"},
    {"id": "2p2h_nucleon_pairing", "treatment": "2p2h normalization & pp/np final-state pairing mix", "known_scale": "To measure"},
    {"id": "res_dis_hadronization", "treatment": "Higher-order RES (1.4 < W < 1.8 GeV), non-res pion & DIS hadronization", "known_scale": "To measure"},
    {"id": "unfolding_spread", "treatment": "Wiener-SVD (+A_C) vs D'Agostini & alternate-model closure spread", "known_scale": "To measure"},
)

MINERVA_TRUTH_GENERATOR_MODELS: Tuple[str, ...] = (
    "GENIE_2_12_base",
    "GENIE_2_12_MINERvA_tune",
    "GENIE_3",
    "NuWro",
    "GiBUU",
    "NEUT",
)

MINERVA_REQUIRED_BRANCH_CANDIDATES: Dict[str, Tuple[str, ...]] = {
    "muon_pt": (
        "muon_pT",
        "MasterAnaDev_muon_pT",
        "ev_muon_pT",
        "ptmu",
        "reco_pT_mu",
        "MasterAnaDev_leptonE",
    ),
    "muon_pz": (
        "muon_pz",
        "MasterAnaDev_muon_pz",
        "pzmu",
        "reco_p_parallel_mu",
        "MasterAnaDev_leptonE",
    ),
    "muon_theta": (
        "muon_theta",
        "MasterAnaDev_muon_theta",
        "muon_theta_allNodes",
        "thetamu_deg",
        "reco_theta_mu",
    ),
    "prong_proton_score": (
        "prong_proton_score",
        "MasterAnaDev_proton_score1",
        "MasterAnaDev_proton_score",
        "MasterAnaDev_pion_score1",
        "proton_score",
        "prong_part_score",
        "prong_dEdXMeanFrontTracker",
    ),
    "prong_momentum": (
        "prong_momentum",
        "prong_KE",
        "prong_part_E",
        "MasterAnaDev_prong_P",
        "MasterAnaDev_proton_P",
        "MasterAnaDev_proton_KE",
        "MasterAnaDev_proton_E_Birks_bias",
        "MasterAnaDev_sec_protons_E_Birks_bias",
        "prong_TotalVisE",
    ),
    "prong_direction": (
        "prong_theta",
        "prong_axis_vector",
        "MasterAnaDev_prong_theta",
        "MasterAnaDev_proton_theta",
        "MasterAnaDev_proton_theta_beam",
        "prong_dir_z",
        "prong_axis_vector_sz",
        "VertexTrackMultiplicity",
    ),
    "prong_exiting": (
        "prong_exiting",
        "prong_is_exiting",
        "MasterAnaDev_prong_exiting",
        "FailContainedProng",
        "HasNoBackExitingTracks",
        "prong_ecalo_exit",
        "prong_stopped",
        "prong_length",
    ),
    "michel_electrons": (
        "improved_nmichel",
        "FittedMichel_michel_fitPass",
        "FittedMichel_reco_michel_index",
        "n_michel",
        "has_michel_category",
        "has_michel_ndigits",
        "has_michel_vertex_type",
        "improved_michel_match_vec",
        "n_improved_michel",
        "michel_count",
        "MasterAnaDev_has_michel",
    ),
    "truth_kinematics": (
        "mc_incomingE",
        "mc_primFSLepton",
        "mc_FSPartPDG",
        "mc_FSPartE",
        "true_pT_mu",
        "truth_muon_pT",
    ),
}


def build_minerva_dimensional_contract() -> DimensionalContract:
    """Return a ready-to-use ACDSO DimensionalContract for MINERvA ME nu_mu CC kinematics."""
    return DimensionalContract(
        column_units={
            "p_T_mu": "GeV/c",
            "p_parallel_mu": "GeV/c",
            "theta_mu": "deg",
            "proton_KE": "MeV",
            "pion_KE": "MeV",
        },
        expected_equations=[
            ("GeV/c", "kg*m/s"),
            ("MeV", "J"),
            ("cm^2/(GeV/c)/nucleon", "m^2/(kg*m/s)"),
        ],
        non_negative_columns=["p_T_mu", "p_parallel_mu", "theta_mu", "proton_KE", "pion_KE"],
        require_finite=True,
    )


class BlindingViolationError(RuntimeError):
    """Raised when an operation attempts to unblind data multiplicity before Stop/Go gates pass."""

    def __init__(self, message: str, *, blocking_gates: Sequence[str] = ()) -> None:
        self.blocking_gates: Tuple[str, ...] = tuple(str(g) for g in blocking_gates)
        super().__init__(message)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_json(obj: Any) -> Any:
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
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sanitize_json(payload), indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


@dataclass(frozen=True)
class GateVerdict:
    """Immutable audit verdict for one Stop/Go analysis gate (Gate 0, Gate 1, or Gate 2)."""

    gate: str
    passed: bool
    timestamp_utc: str
    summary: str
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gate": self.gate,
            "passed": bool(self.passed),
            "timestamp_utc": self.timestamp_utc,
            "summary": self.summary,
            "details": _sanitize_json(self.details),
        }


@dataclass(frozen=True)
class UnblindedCrossSectionResult:
    """Final unblinded differential cross-section measurement, covariance, and saved artifacts."""

    grid: MultiplicityGridSpec
    folded_signal: np.ndarray[Any, Any]
    response_matrix: np.ndarray[Any, Any]
    efficiency: np.ndarray[Any, Any]
    dagostini_unfolded: UnfoldingResult
    inversion_unfolded: UnfoldingResult
    cross_section: np.ndarray[Any, Any]
    cross_section_inversion: np.ndarray[Any, Any]
    covariance_result: MultiUniverseCovarianceResult
    sum_rule_check: Optional[Dict[str, Any]]
    model_comparisons: Dict[str, Dict[str, Any]]
    saved_artifacts: Dict[str, str]
    primary_method: str = "wiener_svd"
    wiener_svd_unfolded: Optional[UnfoldingResult] = None
    cross_section_wiener_svd: Optional[np.ndarray[Any, Any]] = None
    cross_section_dagostini: Optional[np.ndarray[Any, Any]] = None
    smearing_matrix_ac: Optional[np.ndarray[Any, Any]] = None

    def to_dataframe(self) -> pd.DataFrame:
        """Return a tidy per-cell summary DataFrame of the unblinded differential cross section."""
        n_kin = self.grid.n_kin_bins
        edges = self.grid.kinematic_edges
        rows: List[Dict[str, Any]] = []
        for m_idx, m_lbl in enumerate(self.grid.multiplicity_labels):
            for j in range(n_kin):
                c = m_idx * n_kin + j
                row: Dict[str, Any] = {
                    "cell_index": c,
                    "multiplicity_bin": m_lbl,
                    "kinematic_low": float(edges[j]),
                    "kinematic_high": float(edges[j + 1]),
                    "kinematic_width": float(edges[j + 1] - edges[j]),
                    "folded_signal": float(self.folded_signal[c]),
                    "efficiency": float(self.efficiency[c]),
                    "diagonal_fraction": float(self.dagostini_unfolded.diagonal_fraction[c]),
                    "primary_method": self.primary_method,
                    "xsec_primary": float(self.cross_section[c]),
                    "unfolded_counts_wiener_svd": (
                        float(self.wiener_svd_unfolded.unfolded[c])
                        if self.wiener_svd_unfolded is not None
                        else None
                    ),
                    "unfolded_counts_dagostini": float(self.dagostini_unfolded.unfolded[c]),
                    "unfolded_counts_inversion": float(self.inversion_unfolded.unfolded[c]),
                    "xsec_wiener_svd": (
                        float(self.cross_section_wiener_svd[c])
                        if self.cross_section_wiener_svd is not None
                        else None
                    ),
                    "xsec_dagostini": (
                        float(self.cross_section_dagostini[c])
                        if self.cross_section_dagostini is not None
                        else float(self.cross_section[c])
                    ),
                    "xsec_inversion": float(self.cross_section_inversion[c]),
                    "stat_err": float(self.covariance_result.stat_std[c]),
                    "syst_err": float(self.covariance_result.syst_std[c]),
                    "total_err": float(self.covariance_result.total_std[c]),
                }
                rows.append(row)
        return pd.DataFrame(rows)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "primary_method": self.primary_method,
            "grid": self.grid.to_dict(),
            "folded_signal": [float(v) for v in self.folded_signal.tolist()],
            "efficiency": [float(v) for v in self.efficiency.tolist()],
            "wiener_svd_unfolded": (
                self.wiener_svd_unfolded.to_dict() if self.wiener_svd_unfolded is not None else None
            ),
            "dagostini_unfolded": self.dagostini_unfolded.to_dict(),
            "inversion_unfolded": self.inversion_unfolded.to_dict(),
            "cross_section": [float(v) for v in self.cross_section.tolist()],
            "cross_section_wiener_svd": (
                [float(v) for v in self.cross_section_wiener_svd.tolist()]
                if self.cross_section_wiener_svd is not None
                else None
            ),
            "cross_section_dagostini": (
                [float(v) for v in self.cross_section_dagostini.tolist()]
                if self.cross_section_dagostini is not None
                else None
            ),
            "cross_section_inversion": [float(v) for v in self.cross_section_inversion.tolist()],
            "smearing_matrix_ac_diag": (
                [float(v) for v in np.diag(self.smearing_matrix_ac).tolist()]
                if self.smearing_matrix_ac is not None
                else None
            ),
            "covariance_summary": self.covariance_result.to_dict(include_matrices=False),
            "sum_rule_check": self.sum_rule_check,
            "model_comparisons": self.model_comparisons,
            "saved_artifacts": dict(self.saved_artifacts),
        }


def _prepare_response_for_unfolding(
    response_matrix: np.ndarray[Any, Any],
    efficiency: np.ndarray[Any, Any],
    *,
    already_efficiency_corrected: bool,
) -> np.ndarray[Any, Any]:
    """Ensure response matrix and efficiency are mutually consistent without double-correcting efficiency."""
    col_sums = np.sum(response_matrix, axis=0)
    nonzero = col_sums > 0.0
    if not already_efficiency_corrected:
        if bool(np.any(nonzero)) and not bool(np.allclose(col_sums[nonzero], 1.0, atol=1e-3, rtol=1e-3)):
            raise ValueError(
                "already_efficiency_corrected=False requires a unit-column smearing matrix "
                "(sum_m R[m, t] == 1 for populated columns). Set already_efficiency_corrected=True "
                "when response_matrix already includes detector efficiency."
            )
        return response_matrix

    if bool(np.any(nonzero)) and not bool(
        np.allclose(col_sums[nonzero], efficiency[nonzero], rtol=1e-9, atol=1e-12)
    ):
        scale = np.where(nonzero, efficiency / np.where(nonzero, col_sums, 1.0), 0.0)
        return np.asarray(response_matrix * scale[None, :], dtype=np.float64)
    return response_matrix


def propagate_universes_through_unfolding(
    data_counts: Union[Sequence[float], np.ndarray[Any, Any]],
    nominal_background: Union[Sequence[float], np.ndarray[Any, Any]],
    nominal_response: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    nominal_efficiency: Union[Sequence[float], np.ndarray[Any, Any]],
    nominal_flux: float,
    n_targets: float,
    bin_widths: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    truth_prior: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    n_iterations: int = 4,
    universe_specs: Mapping[str, Mapping[str, Any]],
    already_efficiency_corrected: bool = True,
    unfolding_method: str = "dagostini",
    measured_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    wiener_reg_order: int = 2,
    grid: Optional[MultiplicityGridSpec] = None,
) -> Dict[str, np.ndarray[Any, Any]]:
    """Propagate systematic universes (flux, background, response, efficiency, prior) through unfolding.

    Each entry in ``universe_specs[group_name]`` may contain any subset of:
    - ``"background"``: shape ``(n_univ, n_cells)`` shifted backgrounds ``B^(u)``
    - ``"response"``: shape ``(n_univ, n_cells, n_cells)`` shifted response matrices ``R^(u)``
    - ``"efficiency"``: shape ``(n_univ, n_cells)`` shifted efficiencies ``eps^(u)``
    - ``"flux"``: shape ``(n_univ,)`` shifted integrated fluxes ``Phi^(u)``
    - ``"prior"``: shape ``(n_univ, n_cells)`` shifted unfolding priors ``prior^(u)``
    - ``"n_iterations"``: optional sequence of per-universe iteration counts (unfolding variation)

    Returns ``{group_name: xsec_universes}`` with shape ``(n_univ, n_cells)`` ready
    for ``build_total_covariance(...)``.
    """
    d_arr = np.asarray(data_counts, dtype=np.float64).ravel()
    b_nom = np.asarray(nominal_background, dtype=np.float64).ravel()
    r_nom = np.asarray(nominal_response, dtype=np.float64)
    e_nom = np.asarray(nominal_efficiency, dtype=np.float64).ravel()
    w_arr = np.asarray(bin_widths, dtype=np.float64).ravel()
    n_cells = int(d_arr.size)
    if (
        b_nom.size != n_cells
        or r_nom.shape != (n_cells, n_cells)
        or e_nom.size != n_cells
        or w_arr.size != n_cells
    ):
        raise ValueError("Nominal arrays have incompatible dimensions for universe propagation.")

    r_nom_eff = _prepare_response_for_unfolding(
        r_nom, e_nom, already_efficiency_corrected=already_efficiency_corrected
    )

    prior_nom = (
        None
        if truth_prior is None
        else np.asarray(truth_prior, dtype=np.float64).ravel()
    )

    out_groups: Dict[str, np.ndarray[Any, Any]] = {}
    for group_name, spec in universe_specs.items():
        # Infer n_univ from whichever variation arrays are provided
        n_univ: Optional[int] = None
        for key in ("background", "response", "efficiency", "flux", "prior", "n_iterations"):
            if key in spec and spec[key] is not None:
                arr_len = int(len(spec[key]))
                if n_univ is None:
                    n_univ = arr_len
                elif arr_len != n_univ:
                    raise ValueError(
                        f"universe_specs[{group_name!r}][{key!r}] length {arr_len} != {n_univ}."
                    )
        if n_univ is None or n_univ < 1:
            raise ValueError(f"universe_specs[{group_name!r}] must provide at least one non-empty variation.")

        b_univs = np.asarray(spec["background"], dtype=np.float64) if spec.get("background") is not None else None
        r_univs = np.asarray(spec["response"], dtype=np.float64) if spec.get("response") is not None else None
        e_univs = np.asarray(spec["efficiency"], dtype=np.float64) if spec.get("efficiency") is not None else None
        f_univs = np.asarray(spec["flux"], dtype=np.float64).ravel() if spec.get("flux") is not None else None
        p_univs = np.asarray(spec["prior"], dtype=np.float64) if spec.get("prior") is not None else None
        it_univs: Optional[List[int]] = (
            [int(k) for k in spec["n_iterations"]] if spec.get("n_iterations") is not None else None
        )

        # Strictly validate shapes to prevent silent scalar/1D broadcasting
        if b_univs is not None and b_univs.shape != (n_univ, n_cells):
            raise ValueError(
                f"universe_specs[{group_name!r}]['background'] shape {b_univs.shape} must be ({n_univ}, {n_cells})."
            )
        if r_univs is not None and r_univs.shape != (n_univ, n_cells, n_cells):
            raise ValueError(
                f"universe_specs[{group_name!r}]['response'] shape {r_univs.shape} "
                f"must be ({n_univ}, {n_cells}, {n_cells})."
            )
        if e_univs is not None and e_univs.shape != (n_univ, n_cells):
            raise ValueError(
                f"universe_specs[{group_name!r}]['efficiency'] shape {e_univs.shape} must be ({n_univ}, {n_cells})."
            )
        if f_univs is not None and (f_univs.shape != (n_univ,) or bool(np.any(f_univs <= 0.0))):
            raise ValueError(
                f"universe_specs[{group_name!r}]['flux'] must have shape ({n_univ},) with strictly positive values."
            )
        if p_univs is not None and p_univs.shape != (n_univ, n_cells):
            raise ValueError(
                f"universe_specs[{group_name!r}]['prior'] shape {p_univs.shape} must be ({n_univ}, {n_cells})."
            )
        if it_univs is not None and (len(it_univs) != n_univ or any(k < 1 for k in it_univs)):
            raise ValueError(
                f"universe_specs[{group_name!r}]['n_iterations'] must have length {n_univ} with values >= 1."
            )

        xsec_mat = np.zeros((n_univ, n_cells), dtype=np.float64)
        for u in range(n_univ):
            b_u = b_univs[u] if b_univs is not None else b_nom
            r_raw_u = r_univs[u] if r_univs is not None else r_nom_eff
            if e_univs is not None:
                e_u = e_univs[u]
            elif r_univs is not None and already_efficiency_corrected:
                e_u = np.sum(r_raw_u, axis=0)
            else:
                e_u = e_nom
            r_u = _prepare_response_for_unfolding(
                r_raw_u, e_u, already_efficiency_corrected=already_efficiency_corrected
            )
            f_u = float(f_univs[u]) if f_univs is not None else float(nominal_flux)
            p_u = p_univs[u] if p_univs is not None else prior_nom
            it_u = it_univs[u] if it_univs is not None else int(n_iterations)

            y_u = d_arr - b_u
            meth_norm = str(unfolding_method).strip().lower()
            if meth_norm == "wiener_svd":
                unf_u = unfold_wiener_svd(
                    y_u,
                    r_u,
                    signal_prior=p_u,
                    measured_cov=measured_cov,
                    reg_order=wiener_reg_order,
                    grid=grid,
                )
            else:
                unf_u = unfold_dagostini(
                    y_u,
                    r_u,
                    truth_prior=p_u,
                    n_iterations=it_u,
                    efficiency=e_u if already_efficiency_corrected else None,
                )
            xsec_u, _ = extract_differential_cross_section(
                unf_u.unfolded,
                e_u,
                f_u,
                n_targets,
                w_arr,
                already_efficiency_corrected=already_efficiency_corrected,
            )
            xsec_mat[u] = xsec_u
        out_groups[str(group_name)] = xsec_mat
    return out_groups


class BlindedCrossSectionGateRunner:
    """Fail-closed Stop/Go Gate Runner (Gates 0, 1, 2) for differential cross-section extraction.

    Automatically persists folded spectra, response matrices, efficiencies,
    covariances, and gate audit trails, and refuses to unblind data multiplicity
    until Gates 0, 1, and 2 ALL pass.
    """

    def __init__(
        self,
        grid: Optional[MultiplicityGridSpec] = None,
        *,
        output_dir: Optional[Union[str, Path]] = None,
        require_topic_clearance: bool = True,
        gate0_advisory: bool = False,
        unfolding_method: str = "wiener_svd",
        wiener_svd_reg_order: int = 2,
        gate1_max_reduced_chi2: float = 2.0,
        gate2_max_bias_to_syst: float = 1.0,
        gate2_min_diagonal_fraction: float = 0.40,
        gate2_max_condition_number: float = 1e4,
        allow_merged_multiplicity_unblind: bool = True,
        require_gate2_split_half: bool = True,
        require_gate2_alternate_models: bool = True,
    ) -> None:
        self.grid: MultiplicityGridSpec = grid if grid is not None else MultiplicityGridSpec.minerva_default()
        self._active_grid: MultiplicityGridSpec = self.grid
        self.output_dir: Optional[Path] = Path(output_dir) if output_dir is not None else None
        self.require_topic_clearance: bool = bool(require_topic_clearance)
        self.gate0_advisory: bool = bool(gate0_advisory)
        meth = str(unfolding_method).strip().lower()
        if meth not in ("wiener_svd", "dagostini"):
            raise ValueError(f"unfolding_method must be 'wiener_svd' or 'dagostini', got {unfolding_method!r}.")
        self.unfolding_method: str = meth
        self.wiener_svd_reg_order: int = int(wiener_svd_reg_order)
        self.gate1_max_reduced_chi2: float = float(gate1_max_reduced_chi2)
        self.gate2_max_bias_to_syst: float = float(gate2_max_bias_to_syst)
        self.gate2_min_diagonal_fraction: float = float(gate2_min_diagonal_fraction)
        self.gate2_max_condition_number: float = float(gate2_max_condition_number)
        self.allow_merged_multiplicity_unblind: bool = bool(allow_merged_multiplicity_unblind)
        self.require_gate2_split_half: bool = bool(require_gate2_split_half)
        self.require_gate2_alternate_models: bool = bool(require_gate2_alternate_models)

        self._gate0: Optional[GateVerdict] = None
        self._gate1: Optional[GateVerdict] = None
        self._gate2: Optional[GateVerdict] = None
        self._gate1_published_xsec: Optional[np.ndarray[Any, Any]] = None
        self._gate1_published_cov: Optional[np.ndarray[Any, Any]] = None
        self._gate2_report: Optional[Gate2ClosureReport] = None
        self._active_closure_report: Optional[Gate2ClosureReport] = None

    @property
    def active_grid(self) -> MultiplicityGridSpec:
        return self._active_grid

    @property
    def gate0(self) -> Optional[GateVerdict]:
        return self._gate0

    @property
    def gate1(self) -> Optional[GateVerdict]:
        return self._gate1

    @property
    def gate2(self) -> Optional[GateVerdict]:
        return self._gate2

    @property
    def gate2_report(self) -> Optional[Gate2ClosureReport]:
        return self._gate2_report

    @property
    def is_unblinded(self) -> bool:
        """True strictly if and only if required gates have all run and passed (Gates 1 & 2, plus Gate 0 unless advisory)."""
        gate0_ok = self.gate0_advisory or (self._gate0 is not None and self._gate0.passed)
        return (
            gate0_ok
            and self._gate1 is not None
            and self._gate1.passed
            and self._gate2 is not None
            and self._gate2.passed
        )

    def blocking_gates(self) -> List[str]:
        """List every gate currently preventing unblinding of data multiplicity."""
        blockers: List[str] = []
        gate_list: List[Tuple[str, Optional[GateVerdict]]] = [
            ("gate1", self._gate1),
            ("gate2", self._gate2),
        ]
        if not self.gate0_advisory:
            gate_list.insert(0, ("gate0", self._gate0))
        for label, verdict in gate_list:
            if verdict is None:
                blockers.append(f"{label}: not run")
            elif not verdict.passed:
                blockers.append(f"{label}: FAILED ({verdict.summary})")
        return blockers

    def gate_audit_dict(self) -> Dict[str, Any]:
        return {
            "blinded": not self.is_unblinded,
            "is_unblinded": self.is_unblinded,
            "blocking_gates": self.blocking_gates(),
            "nominal_grid": self.grid.to_dict(),
            "active_grid": self._active_grid.to_dict(),
            "gate0": self._gate0.to_dict() if self._gate0 is not None else None,
            "gate1": self._gate1.to_dict() if self._gate1 is not None else None,
            "gate2": self._gate2.to_dict() if self._gate2 is not None else None,
        }

    def _persist_gate_audit(self, dst_dir: Optional[Path] = None) -> Optional[Path]:
        target = dst_dir if dst_dir is not None else self.output_dir
        if target is None:
            return None
        return _write_json(target / "gate_audit.json", self.gate_audit_dict())

    def run_gate0(
        self,
        *,
        topic_cleared: bool,
        root_filepath: Optional[Union[str, Path]] = None,
        root_tree: Optional[str] = None,
        required_branches: Optional[Union[Sequence[str], Mapping[str, Sequence[str]]]] = None,
        branch_audit_sample_entries: int = 1000,
        branch_audit_report: Optional[Mapping[str, Any]] = None,
        sample_df: Optional[pd.DataFrame] = None,
        dataframe_contract: Optional[DataFrameContract] = None,
        dataframe_contract_report: Optional[Union[ContractReport, Mapping[str, Any]]] = None,
        dimensional_contract: Optional[DimensionalContract] = None,
        dimensional_contract_report: Optional[Mapping[str, Any]] = None,
        notes: Optional[str] = None,
    ) -> GateVerdict:
        """Run Gate 0: topic clearance, ROOT branch population audit, and ACDSO data/unit contracts."""
        reasons: List[str] = []
        details: Dict[str, Any] = {
            "topic_cleared": bool(topic_cleared),
            "require_topic_clearance": self.require_topic_clearance,
            "notes": notes,
        }

        if self.require_topic_clearance and not bool(topic_cleared):
            reasons.append("analysis topic clearance not confirmed")

        # 1) ROOT branch existence & population audit
        b_audit: Optional[Dict[str, Any]] = None
        if branch_audit_report is not None:
            b_audit = dict(branch_audit_report)
        elif root_filepath is not None:
            req_b: Union[Sequence[str], Mapping[str, Sequence[str]]] = (
                required_branches
                if required_branches is not None
                else MINERVA_REQUIRED_BRANCH_CANDIDATES
            )
            b_audit = audit_root_tree_branches(
                root_filepath,
                req_b,
                tree=root_tree,
                sample_entries=branch_audit_sample_entries,
            )

        if b_audit is not None:
            details["branch_audit"] = b_audit
            if not bool(b_audit.get("passed", False)):
                missing = b_audit.get("missing_branches", [])
                unpop = b_audit.get("unpopulated_branches", [])
                reasons.append(f"ROOT branch audit failed (missing={missing}, unpopulated={unpop})")
        elif root_filepath is None and dataframe_contract is None and dataframe_contract_report is None and dimensional_contract is None and dimensional_contract_report is None:
            reasons.append("no ROOT branch audit or schema/dimensional contract check supplied")

        # 2) DataFrameContract check
        df_rep_dict: Optional[Dict[str, Any]] = None
        if dataframe_contract_report is not None:
            df_rep_dict = (
                dataframe_contract_report.to_dict()
                if isinstance(dataframe_contract_report, ContractReport)
                else dict(dataframe_contract_report)
            )
        elif dataframe_contract is not None:
            if sample_df is None:
                reasons.append("dataframe_contract provided without sample_df")
            else:
                df_rep_dict = validate_dataframe_contract(
                    sample_df, dataframe_contract, raise_on_error=False
                ).to_dict()
        if df_rep_dict is not None:
            details["dataframe_contract"] = df_rep_dict
            if not bool(df_rep_dict.get("passed", False)):
                reasons.append("DataFrameContract validation failed")

        # 3) DimensionalContract check
        dim_rep_dict: Optional[Dict[str, Any]] = None
        if dimensional_contract_report is not None:
            dim_rep_dict = dict(dimensional_contract_report)
        elif dimensional_contract is not None:
            if sample_df is None:
                reasons.append("dimensional_contract provided without sample_df")
            else:
                dim_rep_dict = dimensional_contract.validate(sample_df, raise_on_error=False)
        if dim_rep_dict is not None:
            details["dimensional_contract"] = dim_rep_dict
            if not bool(dim_rep_dict.get("passed", False)):
                reasons.append("DimensionalContract validation failed")

        passed = len(reasons) == 0
        summary = "Gate 0 passed: topic cleared and branch/unit contracts verified." if passed else "; ".join(reasons)
        self._gate0 = GateVerdict(
            gate="gate0",
            passed=passed,
            timestamp_utc=_utc_now_iso(),
            summary=summary,
            details=details,
        )
        self._persist_gate_audit()
        return self._gate0

    def run_gate1(
        self,
        measured_inclusive_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
        published_inclusive_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
        published_inclusive_cov: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
        *,
        bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        max_reduced_chi2: Optional[float] = None,
        max_abs_pull: Optional[float] = None,
    ) -> GateVerdict:
        """Run Gate 1: verify inclusive ``d sigma / dp_T`` reproduces published data within full covariance."""
        meas = np.asarray(measured_inclusive_xsec, dtype=np.float64).ravel()
        pub = np.asarray(published_inclusive_xsec, dtype=np.float64).ravel()
        cov = np.asarray(published_inclusive_cov, dtype=np.float64)
        n = int(pub.size)
        if meas.size != n or cov.shape != (n, n) or n == 0:
            raise ValueError(
                f"Gate 1 shape mismatch: measured={meas.shape}, published={pub.shape}, cov={cov.shape}."
            )
        if not (bool(np.isfinite(meas).all()) and bool(np.isfinite(pub).all()) and bool(np.isfinite(cov).all())):
            raise ValueError("Gate 1 inputs must contain only finite values.")

        widths = (
            self.grid.kinematic_widths
            if (bin_widths is None and n == self.grid.n_kin_bins)
            else (
                np.asarray(bin_widths, dtype=np.float64).ravel()
                if bin_widths is not None
                else None
            )
        )
        chi2_summary = correlated_chi2_summary(pub, meas, cov, bin_widths=widths)
        thresh_chi2 = self.gate1_max_reduced_chi2 if max_reduced_chi2 is None else float(max_reduced_chi2)
        red_chi2 = float(chi2_summary["absolute"]["reduced_chi2"])
        obs_max_pull = float(chi2_summary["max_abs_pull"])

        reasons: List[str] = []
        if bool(np.any(meas <= 0.0)):
            reasons.append("measured inclusive cross section contains non-positive bin(s)")
        if not math.isfinite(red_chi2) or red_chi2 > thresh_chi2:
            reasons.append(f"inclusive reduced chi2={red_chi2:.3f} exceeds threshold {thresh_chi2:.3f}")
        if max_abs_pull is not None and obs_max_pull > float(max_abs_pull):
            reasons.append(f"max |pull|={obs_max_pull:.3f} exceeds threshold {float(max_abs_pull):.3f}")

        passed = len(reasons) == 0
        self._gate1_published_xsec = pub.copy()
        self._gate1_published_cov = cov.copy()

        details: Dict[str, Any] = {
            "n_kin_bins": n,
            "measured_inclusive_xsec": [float(v) for v in meas.tolist()],
            "published_inclusive_xsec": [float(v) for v in pub.tolist()],
            "chi2_summary": chi2_summary,
            "max_reduced_chi2_threshold": thresh_chi2,
            "max_abs_pull_threshold": float(max_abs_pull) if max_abs_pull is not None else None,
        }
        summary = (
            f"Gate 1 passed: inclusive p_T reproduced within covariance (chi2/dof={red_chi2:.3f})."
            if passed
            else "; ".join(reasons)
        )
        self._gate1 = GateVerdict(
            gate="gate1",
            passed=passed,
            timestamp_utc=_utc_now_iso(),
            summary=summary,
            details=details,
        )
        if self.output_dir is not None:
            _write_json(self.output_dir / "gate1_inclusive_check.json", self._gate1.to_dict())
            self._persist_gate_audit()
        return self._gate1

    def run_gate2(
        self,
        migration_counts: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
        truth_counts: Union[Sequence[float], np.ndarray[Any, Any]],
        *,
        split_half: Optional[
            Tuple[
                Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
                Union[Sequence[float], np.ndarray[Any, Any]],
                Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
                Union[Sequence[float], np.ndarray[Any, Any]],
            ]
        ] = None,
        split_half_reco_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
        event_split: Optional[
            Tuple[
                Union[Sequence[int], np.ndarray[Any, Any]],
                Union[Sequence[int], np.ndarray[Any, Any]],
                Optional[Union[Sequence[float], np.ndarray[Any, Any]]],
            ]
        ] = None,
        alternate_models: Optional[
            Mapping[
                str,
                Tuple[
                    Union[Sequence[float], np.ndarray[Any, Any]],
                    Union[Sequence[float], np.ndarray[Any, Any]],
                ],
            ]
        ] = None,
        syst_errors: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        iteration_candidates: Sequence[int] = (2, 3, 4, 6, 8),
        min_diagonal_fraction: Optional[float] = None,
        max_condition_number: Optional[float] = None,
        split_half_max_reduced_chi2: float = 2.0,
        auto_evaluate_merge: bool = True,
        seed: int = 42,
    ) -> GateVerdict:
        """Run Gate 2: automated fake-data unfolding closure (split halves + alternate models)."""
        missing_tests: List[str] = []
        if self.require_gate2_split_half and split_half is None and event_split is None:
            missing_tests.append("independent split-half closure (split_half or event_split)")
        if self.require_gate2_alternate_models and not alternate_models:
            missing_tests.append("reweighted alternate-model closure (alternate_models)")

        min_diag_eff = (
            self.gate2_min_diagonal_fraction
            if min_diagonal_fraction is None
            else float(min_diagonal_fraction)
        )
        max_cond_eff = (
            self.gate2_max_condition_number
            if max_condition_number is None
            else float(max_condition_number)
        )

        closure = run_gate2_closure_suite(
            migration_counts,
            truth_counts,
            split_half=split_half,
            split_half_reco_cov=split_half_reco_cov,
            event_split=event_split,
            alternate_models=alternate_models,
            syst_errors=syst_errors,
            grid=self.grid,
            iteration_candidates=iteration_candidates,
            min_diagonal_fraction=min_diag_eff,
            max_condition_number=max_cond_eff,
            max_bias_to_syst=self.gate2_max_bias_to_syst,
            split_half_max_reduced_chi2=split_half_max_reduced_chi2,
            auto_evaluate_merge=auto_evaluate_merge,
            seed=seed,
        )
        self._gate2_report = closure

        if missing_tests:
            self._active_grid = self.grid
            self._active_closure_report = closure
            passed = False
            summary = (
                "Gate 2 failed (incomplete fake-data closure suite): missing "
                + "; ".join(missing_tests)
                + "; unfolding remains blinded."
            )
        elif closure.passed:
            self._active_grid = self.grid
            self._active_closure_report = closure
            passed = True
            summary = (
                f"Gate 2 passed on full {self.grid.n_cells}-cell grid "
                f"(recommended n_iterations={closure.recommended_iterations})."
            )
        elif (
            self.allow_merged_multiplicity_unblind
            and closure.recommended_action == "merge_highest_multiplicity"
            and closure.merged_report is not None
            and closure.merged_report.passed
        ):
            self._active_grid = self.grid.merged(self.grid.max_multiplicity - 1)
            self._active_closure_report = closure.merged_report
            passed = True
            summary = (
                f"Gate 2 passed after merging top multiplicity bin to "
                f">={self._active_grid.max_multiplicity} ({self._active_grid.n_cells} cells, "
                f"n_iterations={closure.merged_report.recommended_iterations})."
            )
        else:
            self._active_grid = self.grid
            self._active_closure_report = closure
            passed = False
            min_d = float(closure.stability_diagnostics.get("min_diagonal_fraction", 0.0))
            summary = (
                f"Gate 2 failed ({closure.recommended_action}): "
                f"min_diag={min_d:.3f}; unfolding remains blinded."
            )

        gate2_details = closure.to_dict()
        if missing_tests:
            gate2_details["missing_required_closure_tests"] = missing_tests

        self._gate2 = GateVerdict(
            gate="gate2",
            passed=passed,
            timestamp_utc=_utc_now_iso(),
            summary=summary,
            details=gate2_details,
        )
        if self.output_dir is not None:
            _write_json(self.output_dir / "gate2_closure_report.json", self._gate2.to_dict())
            self._persist_gate_audit()
        return self._gate2

    def _resolve_grid_for_shape(self, n_cells: int, context: str) -> MultiplicityGridSpec:
        if n_cells == self._active_grid.n_cells:
            return self._active_grid
        if n_cells == self.grid.n_cells:
            return self.grid
        raise ValueError(
            f"{context}: array size {n_cells} does not match active grid ({self._active_grid.n_cells} cells) "
            f"or nominal grid ({self.grid.n_cells} cells)."
        )

    def save_blinded_artifacts(
        self,
        output_dir: Optional[Union[str, Path]] = None,
        *,
        response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
        efficiency: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        mc_folded_spectrum: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        background_counts: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        covariance_result: Optional[MultiUniverseCovarianceResult] = None,
    ) -> Dict[str, str]:
        """Persist public/MC-only artifacts (response, efficiency, MC folded, covariance) while data stays blinded."""
        dst = Path(output_dir) if output_dir is not None else self.output_dir
        if dst is None:
            raise ValueError("output_dir must be supplied either in __init__ or save_blinded_artifacts().")
        dst.mkdir(parents=True, exist_ok=True)

        R = np.asarray(response_matrix, dtype=np.float64)
        if R.ndim != 2 or R.shape[0] != R.shape[1]:
            raise ValueError(f"response_matrix must be square 2D, got {R.shape}.")
        artifact_grid = self._resolve_grid_for_shape(int(R.shape[0]), "save_blinded_artifacts")
        eff = np.sum(R, axis=0) if efficiency is None else np.asarray(efficiency, dtype=np.float64).ravel()
        if eff.size != artifact_grid.n_cells:
            raise ValueError(f"efficiency length {eff.size} != {artifact_grid.n_cells}.")

        saved: Dict[str, str] = {}
        resp_npy = dst / "blinded_response_matrix.npy"
        np.save(str(resp_npy), R)
        saved["response_matrix_npy"] = str(resp_npy)

        resp_json = _write_json(
            dst / "blinded_response_matrix.json",
            {
                "blinded": True,
                "grid": artifact_grid.to_dict(),
                "response_matrix": R,
                "efficiency": eff,
            },
        )
        saved["response_matrix_json"] = str(resp_json)

        eff_json = _write_json(
            dst / "blinded_efficiency.json",
            {"blinded": True, "grid": artifact_grid.to_dict(), "efficiency": eff},
        )
        saved["efficiency_json"] = str(eff_json)

        if mc_folded_spectrum is not None or background_counts is not None:
            folded_json = _write_json(
                dst / "blinded_mc_folded_spectrum.json",
                {
                    "blinded": True,
                    "grid": artifact_grid.to_dict(),
                    "mc_folded_spectrum": (
                        np.asarray(mc_folded_spectrum, dtype=np.float64).ravel()
                        if mc_folded_spectrum is not None
                        else None
                    ),
                    "background_counts": (
                        np.asarray(background_counts, dtype=np.float64).ravel()
                        if background_counts is not None
                        else None
                    ),
                },
            )
            saved["mc_folded_spectrum_json"] = str(folded_json)

        if covariance_result is not None:
            cov_json = _write_json(
                dst / "blinded_covariance.json",
                {"blinded": True, **covariance_result.to_dict(include_matrices=True)},
            )
            saved["covariance_json"] = str(cov_json)

        audit_path = self._persist_gate_audit(dst)
        if audit_path is not None:
            saved["gate_audit_json"] = str(audit_path)
        return saved

    def export_folded_fallback(
        self,
        data_counts: Union[Sequence[float], np.ndarray[Any, Any]],
        background_counts: Union[Sequence[float], np.ndarray[Any, Any]],
        response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
        *,
        efficiency: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        covariance_result: Optional[MultiUniverseCovarianceResult] = None,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Publish folded background-subtracted spectrum + public response matrix fallback (requires Gates 0 & 1)."""
        pre_blockers: List[str] = []
        if self._gate0 is None or not self._gate0.passed:
            pre_blockers.append("gate0")
        if self._gate1 is None or not self._gate1.passed:
            pre_blockers.append("gate1")
        if pre_blockers:
            raise BlindingViolationError(
                f"Refusing folded-spectrum fallback export: prerequisite gate(s) not passed: {pre_blockers}.",
                blocking_gates=pre_blockers,
            )

        D = np.asarray(data_counts, dtype=np.float64).ravel()
        B = np.asarray(background_counts, dtype=np.float64).ravel()
        R = np.asarray(response_matrix, dtype=np.float64)
        if D.size != B.size or R.ndim != 2 or R.shape != (D.size, D.size):
            raise ValueError(
                f"Incompatible folded fallback shapes: D={D.shape}, B={B.shape}, R={R.shape}."
            )
        artifact_grid = self._resolve_grid_for_shape(int(D.size), "export_folded_fallback")
        folded = D - B
        eff = np.sum(R, axis=0) if efficiency is None else np.asarray(efficiency, dtype=np.float64).ravel()
        if eff.size != artifact_grid.n_cells:
            raise ValueError(f"efficiency length {eff.size} != {artifact_grid.n_cells}.")

        saved: Dict[str, str] = {}
        dst = Path(output_dir) if output_dir is not None else self.output_dir
        if dst is not None:
            dst.mkdir(parents=True, exist_ok=True)
            saved["folded_spectrum_json"] = str(
                _write_json(
                    dst / "folded_spectrum_fallback.json",
                    {
                        "mode": "folded_spectrum_with_public_response",
                        "grid": artifact_grid.to_dict(),
                        "data_counts": D,
                        "background_counts": B,
                        "folded_signal": folded,
                        "efficiency": eff,
                    },
                )
            )
            resp_npy = dst / "public_response_matrix.npy"
            np.save(str(resp_npy), R)
            saved["response_matrix_npy"] = str(resp_npy)
            saved["response_matrix_json"] = str(
                _write_json(
                    dst / "public_response_matrix.json",
                    {"grid": artifact_grid.to_dict(), "response_matrix": R, "efficiency": eff},
                )
            )
            if covariance_result is not None:
                saved["covariance_json"] = str(
                    _write_json(
                        dst / "folded_covariance.json",
                        covariance_result.to_dict(include_matrices=True),
                    )
                )
            audit_p = self._persist_gate_audit(dst)
            if audit_p is not None:
                saved["gate_audit_json"] = str(audit_p)

        return {
            "mode": "folded_spectrum_with_public_response",
            "grid": artifact_grid.to_dict(),
            "folded_signal": [float(v) for v in folded.tolist()],
            "efficiency": [float(v) for v in eff.tolist()],
            "saved_artifacts": saved,
        }

    def extract_unblinded_multiplicity(
        self,
        data_counts: Union[Sequence[float], np.ndarray[Any, Any]],
        background_counts: Union[Sequence[float], np.ndarray[Any, Any]],
        response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
        integrated_flux: float,
        n_targets: float,
        *,
        efficiency: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        truth_prior: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        n_iterations: Optional[int] = None,
        data_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
        background_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
        universe_groups: Optional[
            Mapping[str, Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]]
        ] = None,
        lateral_shifts: Optional[
            Mapping[
                str,
                Union[
                    Sequence[float],
                    np.ndarray[Any, Any],
                    Tuple[
                        Union[Sequence[float], np.ndarray[Any, Any]],
                        Union[Sequence[float], np.ndarray[Any, Any]],
                    ],
                ],
            ]
        ] = None,
        extra_covariances: Optional[
            Mapping[str, Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]]
        ] = None,
        include_gate2_unfolding_bias_cov: bool = True,
        inclusive_reference_xsec: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        inclusive_reference_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
        model_predictions: Optional[
            Mapping[str, Union[Sequence[float], np.ndarray[Any, Any]]]
        ] = None,
        already_efficiency_corrected: bool = True,
        output_dir: Optional[Union[str, Path]] = None,
        save_artifacts: bool = True,
    ) -> UnblindedCrossSectionResult:
        """Unblind and compute ``(d sigma / dp_T)_{n,j} = sum U(D - B) / (eps * Phi * T * dp_T)``.

        FAIL-CLOSED: Raises `BlindingViolationError` if ANY of Gates 0, 1, or 2 has not passed.
        """
        if not self.is_unblinded:
            blockers = self.blocking_gates()
            raise BlindingViolationError(
                "Refusing to unblind data multiplicity cross section until Gates 0, 1, and 2 ALL pass. "
                f"Blocking gates: {'; '.join(blockers)}.",
                blocking_gates=blockers,
            )

        grid = self._active_grid
        n_cells = grid.n_cells
        D = np.asarray(data_counts, dtype=np.float64).ravel()
        B = np.asarray(background_counts, dtype=np.float64).ravel()
        R = np.asarray(response_matrix, dtype=np.float64)
        if D.size != n_cells or B.size != n_cells or R.shape != (n_cells, n_cells):
            raise ValueError(
                f"Expected inputs matching active {n_cells}-cell grid "
                f"({grid.n_mult_bins}x{grid.n_kin_bins}), got D={D.shape}, B={B.shape}, R={R.shape}."
            )

        eff = (
            np.asarray(np.sum(R, axis=0), dtype=np.float64)
            if efficiency is None
            else np.asarray(efficiency, dtype=np.float64).ravel()
        )
        if eff.size != n_cells:
            raise ValueError(f"efficiency length ({eff.size}) must equal active n_cells ({n_cells}).")

        folded_signal = np.asarray(D - B, dtype=np.float64)

        cov_d = (
            np.diag(np.maximum(D, 0.0))
            if data_cov is None
            else np.asarray(data_cov, dtype=np.float64)
        )
        cov_b = (
            np.zeros((n_cells, n_cells), dtype=np.float64)
            if background_cov is None
            else np.asarray(background_cov, dtype=np.float64)
        )
        if cov_d.shape != (n_cells, n_cells) or cov_b.shape != (n_cells, n_cells):
            raise ValueError("data_cov and background_cov must have shape (n_cells, n_cells).")
        measured_cov = np.asarray(0.5 * ((cov_d + cov_b) + (cov_d + cov_b).T), dtype=np.float64)

        eff_iters = (
            int(n_iterations)
            if n_iterations is not None
            else (
                self._active_closure_report.recommended_iterations
                if self._active_closure_report is not None
                else 4
            )
        )

        R_eff = _prepare_response_for_unfolding(
            R, eff, already_efficiency_corrected=already_efficiency_corrected
        )

        wsvd_res = unfold_wiener_svd(
            folded_signal,
            R_eff,
            signal_prior=truth_prior,
            measured_cov=measured_cov,
            reg_order=self.wiener_svd_reg_order,
            grid=grid,
        )
        dag_res = unfold_dagostini(
            folded_signal,
            R_eff,
            truth_prior=truth_prior,
            n_iterations=eff_iters,
            measured_cov=measured_cov,
            efficiency=eff if already_efficiency_corrected else None,
        )
        inv_res = unfold_matrix_inversion(
            folded_signal,
            R_eff,
            measured_cov=measured_cov,
        )

        cell_widths = grid.cell_widths
        xsec_wsvd, stat_cov_wsvd = extract_differential_cross_section(
            wsvd_res.unfolded,
            eff,
            integrated_flux,
            n_targets,
            cell_widths,
            unfolded_cov=wsvd_res.covariance,
            already_efficiency_corrected=already_efficiency_corrected,
        )
        xsec_dag, stat_cov_dag = extract_differential_cross_section(
            dag_res.unfolded,
            eff,
            integrated_flux,
            n_targets,
            cell_widths,
            unfolded_cov=dag_res.covariance,
            already_efficiency_corrected=already_efficiency_corrected,
        )
        xsec_inv, _ = extract_differential_cross_section(
            inv_res.unfolded,
            eff,
            integrated_flux,
            n_targets,
            cell_widths,
            unfolded_cov=inv_res.covariance,
            already_efficiency_corrected=already_efficiency_corrected,
        )
        ac_xsec: Optional[np.ndarray[Any, Any]] = None
        if wsvd_res.smearing_matrix is not None:
            ac_xsec = scale_smearing_matrix_for_xsec(
                wsvd_res.smearing_matrix,
                cell_widths,
                efficiency=eff,
                already_efficiency_corrected=already_efficiency_corrected,
            )

        if self.unfolding_method == "wiener_svd":
            xsec_primary = xsec_wsvd
            stat_cov_xsec = stat_cov_wsvd
        else:
            xsec_primary = xsec_dag
            stat_cov_xsec = stat_cov_dag

        extra_cov_map: Dict[str, Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = (
            dict(extra_covariances) if extra_covariances is not None else {}
        )
        if (
            include_gate2_unfolding_bias_cov
            and "unfolding" not in extra_cov_map
            and (universe_groups is None or "unfolding" not in universe_groups)
            and (lateral_shifts is None or "unfolding" not in lateral_shifts)
            and self._active_closure_report is not None
        ):
            frac_unf = self._active_closure_report.unfolding_fractional_bias_covariance
            if frac_unf.shape == (n_cells, n_cells) and float(np.max(np.abs(frac_unf))) > 0.0:
                # Scale dimensionless fractional bias covariance to physical cross-section units
                unf_cov_xsec = (xsec_primary[:, None] * frac_unf) * xsec_primary[None, :]
                extra_cov_map["unfolding"] = np.asarray(
                    0.5 * (unf_cov_xsec + unf_cov_xsec.T), dtype=np.float64
                )

        cov_result = build_total_covariance(
            xsec_primary,
            stat_cov=stat_cov_xsec,
            universe_groups=universe_groups,
            lateral_shifts=lateral_shifts,
            extra_covariances=extra_cov_map if extra_cov_map else None,
            bin_widths=cell_widths,
        )

        inc_ref = (
            np.asarray(inclusive_reference_xsec, dtype=np.float64).ravel()
            if inclusive_reference_xsec is not None
            else self._gate1_published_xsec
        )
        inc_cov = (
            np.asarray(inclusive_reference_cov, dtype=np.float64)
            if inclusive_reference_cov is not None
            else self._gate1_published_cov
        )
        sum_rule: Optional[Dict[str, Any]] = None
        if inc_ref is not None and inc_ref.size == grid.n_kin_bins:
            sum_rule = check_multiplicity_sum_rule(
                xsec_primary.reshape((grid.n_mult_bins, grid.n_kin_bins)),
                inc_ref,
                inclusive_cov=inc_cov if (inc_cov is not None and inc_cov.shape == (grid.n_kin_bins, grid.n_kin_bins)) else None,
            )

        model_comps: Dict[str, Dict[str, Any]] = {}
        if model_predictions is not None:
            for model_name, pred in model_predictions.items():
                if self.unfolding_method == "wiener_svd" and ac_xsec is not None:
                    model_comps[str(model_name)] = wiener_svd_model_chi2(
                        xsec_primary,
                        pred,
                        cov_result.total_cov,
                        ac_xsec,
                        bin_widths=cell_widths,
                    )
                else:
                    model_comps[str(model_name)] = correlated_chi2_summary(
                        xsec_primary,
                        pred,
                        cov_result.total_cov,
                        bin_widths=cell_widths,
                    )

        saved_paths: Dict[str, str] = {}
        dst = Path(output_dir) if output_dir is not None else self.output_dir

        result = UnblindedCrossSectionResult(
            grid=grid,
            folded_signal=folded_signal,
            response_matrix=R_eff.copy(),
            efficiency=eff.copy(),
            dagostini_unfolded=dag_res,
            inversion_unfolded=inv_res,
            cross_section=xsec_primary,
            cross_section_inversion=xsec_inv,
            covariance_result=cov_result,
            sum_rule_check=sum_rule,
            model_comparisons=model_comps,
            saved_artifacts=saved_paths,
            primary_method=self.unfolding_method,
            wiener_svd_unfolded=wsvd_res,
            cross_section_wiener_svd=xsec_wsvd,
            cross_section_dagostini=xsec_dag,
            smearing_matrix_ac=ac_xsec,
        )

        if save_artifacts and dst is not None:
            dst.mkdir(parents=True, exist_ok=True)
            saved_paths["folded_spectrum_json"] = str(
                _write_json(
                    dst / "folded_spectrum.json",
                    {
                        "grid": grid.to_dict(),
                        "data_counts": D,
                        "background_counts": B,
                        "folded_signal": folded_signal,
                        "measured_cov": measured_cov,
                    },
                )
            )
            folded_df = pd.DataFrame(
                {
                    "cell_index": np.arange(n_cells, dtype=np.int64),
                    "cell_label": grid.cell_labels,
                    "data_counts": D,
                    "background_counts": B,
                    "folded_signal": folded_signal,
                }
            )
            folded_csv = dst / "folded_spectrum.csv"
            folded_df.to_csv(folded_csv, index=False, encoding="utf-8")
            saved_paths["folded_spectrum_csv"] = str(folded_csv)

            resp_npy = dst / "response_matrix.npy"
            np.save(str(resp_npy), R_eff)
            saved_paths["response_matrix_npy"] = str(resp_npy)
            saved_paths["response_matrix_json"] = str(
                _write_json(
                    dst / "response_matrix.json",
                    {
                        "grid": grid.to_dict(),
                        "response_matrix": R_eff,
                        "diagonal_fraction": dag_res.diagonal_fraction,
                        "condition_number": dag_res.condition_number,
                    },
                )
            )

            saved_paths["efficiency_json"] = str(
                _write_json(
                    dst / "efficiency.json",
                    {"grid": grid.to_dict(), "efficiency": eff},
                )
            )
            if ac_xsec is not None:
                ac_npy = dst / "smearing_matrix_ac.npy"
                np.save(str(ac_npy), ac_xsec)
                saved_paths["smearing_matrix_ac_npy"] = str(ac_npy)
                saved_paths["smearing_matrix_ac_json"] = str(
                    _write_json(
                        dst / "smearing_matrix_ac.json",
                        {
                            "grid": grid.to_dict(),
                            "reg_order": self.wiener_svd_reg_order,
                            "smearing_matrix_ac": ac_xsec,
                            "wiener_filter": wsvd_res.wiener_filter,
                        },
                    )
                )

            tot_cov_npy = dst / "total_covariance.npy"
            np.save(str(tot_cov_npy), cov_result.total_cov)
            saved_paths["total_covariance_npy"] = str(tot_cov_npy)

            sh_cov_npy = dst / "shape_only_covariance.npy"
            np.save(str(sh_cov_npy), cov_result.shape_only_cov)
            saved_paths["shape_only_covariance_npy"] = str(sh_cov_npy)

            saved_paths["covariance_json"] = str(
                _write_json(dst / "covariance.json", cov_result.to_dict(include_matrices=True))
            )

            audit_p = self._persist_gate_audit(dst)
            if audit_p is not None:
                saved_paths["gate_audit_json"] = str(audit_p)

            xsec_csv = dst / "unfolded_cross_section.csv"
            result.to_dataframe().to_csv(xsec_csv, index=False, encoding="utf-8")
            saved_paths["unfolded_cross_section_csv"] = str(xsec_csv)
            xsec_json_path = dst / "unfolded_cross_section.json"
            saved_paths["unfolded_cross_section_json"] = str(xsec_json_path)
            _write_json(xsec_json_path, result.to_dict())

        return result
