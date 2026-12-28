"""2D HEP Cross-Section Unfolding, Wiener-SVD (+ A_C), Full-Covariance Chi-Squared & Multiplicity Gates.

Implements the statistical methodology used in neutrino scattering cross-section
measurements (e.g., MINERvA multi-differential proton/charged-hadron multiplicity
and kinematic spectra):
- **Primary**: Wiener-SVD unfolding (`unfold_wiener_svd`, Tang et al. *JINST* 12 P10002,
  ``arXiv:1705.03568``) producing an exact linear unfolding operator ``U_WSVD``,
  regularized covariance ``V_WSVD``, and additional smearing matrix ``A_C = U_WSVD R``
  for zero-regularization-bias truth-model comparisons (`wiener_svd_model_chi2`).
- **Cross-check 1**: Iterative D'Agostini (Bayesian) unfolding with exact multi-iteration
  Jacobian covariance propagation (`unfold_dagostini`).
- **Cross-check 2**: Unregularized matrix-inversion unfolding with condition-number
  diagnostics (`unfold_matrix_inversion`).
- Differential cross-section extraction `d sigma / dx = U(D - B) / (eps * Phi * T * dx)`
  with full covariance scaling (`extract_differential_cross_section`) and cross-section
  smearing-matrix scaling (`scale_smearing_matrix_for_xsec`).
- Full-covariance absolute and Peelle-free shape-only chi-squared model comparison
  (`covariance_chi2`).
- Multiplicity-to-inclusive conservation sum-rule verification and fake-data
  unfolding closure tests (`check_multiplicity_sum_rule`, `run_unfolding_closure_test`,
  `run_gate2_closure_suite`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

MINERVA_PT_EDGES: Tuple[float, ...] = (0.0, 0.25, 0.40, 0.55, 0.85, 1.25, 2.50)


@dataclass(frozen=True)
class MultiplicityGridSpec:
    """2D ``(multiplicity, kinematic)`` analysis binning grid (e.g., 4x6 = 24 MINERvA cells).

    Multiplicity bins are ``0, 1, ..., max_multiplicity - 1, >=max_multiplicity``.
    Cell flat index ordering is row-major: ``cell = mult_bin * n_kin_bins + kin_bin``.
    """

    kinematic_edges: Tuple[float, ...]
    max_multiplicity: int = 3
    kinematic_name: str = "p_T_mu"
    kinematic_unit: str = "GeV/c"
    multiplicity_name: str = "N_p"

    def __post_init__(self) -> None:
        edges = tuple(float(e) for e in self.kinematic_edges)
        if len(edges) < 2:
            raise ValueError("kinematic_edges must contain at least 2 bin edges.")
        if any(not math.isfinite(e) for e in edges):
            raise ValueError("kinematic_edges must contain only finite values.")
        for i in range(len(edges) - 1):
            if edges[i + 1] <= edges[i]:
                raise ValueError(f"kinematic_edges must be strictly increasing, got {edges}.")
        if isinstance(self.max_multiplicity, bool) or int(self.max_multiplicity) < 1:
            raise ValueError(
                f"max_multiplicity must be an integer >= 1, got {self.max_multiplicity!r}."
            )
        object.__setattr__(self, "kinematic_edges", edges)
        object.__setattr__(self, "max_multiplicity", int(self.max_multiplicity))

    @classmethod
    def minerva_default(
        cls,
        *,
        max_multiplicity: int = 3,
        multiplicity_name: str = "N_p",
    ) -> "MultiplicityGridSpec":
        """Return the standard MINERvA ME nu_mu CC 24-cell grid (N=0,1,2,>=3 x 6 p_T bins)."""
        return cls(
            kinematic_edges=MINERVA_PT_EDGES,
            max_multiplicity=max_multiplicity,
            kinematic_name="p_T_mu",
            kinematic_unit="GeV/c",
            multiplicity_name=multiplicity_name,
        )

    @property
    def n_mult_bins(self) -> int:
        return int(self.max_multiplicity) + 1

    @property
    def n_kin_bins(self) -> int:
        return len(self.kinematic_edges) - 1

    @property
    def n_cells(self) -> int:
        return self.n_mult_bins * self.n_kin_bins

    @property
    def kinematic_widths(self) -> np.ndarray[Any, Any]:
        return np.asarray(np.diff(np.asarray(self.kinematic_edges, dtype=np.float64)), dtype=np.float64)

    @property
    def cell_widths(self) -> np.ndarray[Any, Any]:
        return np.asarray(np.tile(self.kinematic_widths, self.n_mult_bins), dtype=np.float64)

    @property
    def multiplicity_labels(self) -> Tuple[str, ...]:
        labels = [str(m) for m in range(self.max_multiplicity)]
        labels.append(f">={self.max_multiplicity}")
        return tuple(labels)

    @property
    def cell_labels(self) -> List[str]:
        edges = self.kinematic_edges
        out: List[str] = []
        for m_lbl in self.multiplicity_labels:
            for j in range(self.n_kin_bins):
                out.append(
                    f"{self.multiplicity_name}={m_lbl}, "
                    f"{self.kinematic_name} in [{edges[j]:.2f}, {edges[j + 1]:.2f}) {self.kinematic_unit}"
                )
        return out

    def cell_index(
        self,
        multiplicity: Union[Sequence[Union[int, float]], np.ndarray[Any, Any]],
        kinematic_val: Union[Sequence[float], np.ndarray[Any, Any]],
    ) -> np.ndarray[Any, Any]:
        """Map event arrays ``(multiplicity, kinematic_val)`` to flat cell indices in ``[0, n_cells)`` or ``-1``."""
        m_arr = np.asarray(multiplicity, dtype=np.float64).ravel()
        k_arr = np.asarray(kinematic_val, dtype=np.float64).ravel()
        if m_arr.size != k_arr.size:
            raise ValueError(
                f"multiplicity length ({m_arr.size}) must match kinematic_val length ({k_arr.size})."
            )
        edges = np.asarray(self.kinematic_edges, dtype=np.float64)
        valid = (
            np.isfinite(m_arr)
            & np.isfinite(k_arr)
            & (m_arr >= 0.0)
            & (k_arr >= edges[0])
            & (k_arr < edges[-1])
        )
        m_clipped = np.clip(np.floor(np.where(valid, m_arr, 0.0)).astype(np.int64), 0, self.max_multiplicity)
        k_bin = np.searchsorted(edges, np.where(valid, k_arr, edges[0]), side="right") - 1
        k_bin = np.clip(k_bin, 0, self.n_kin_bins - 1)
        flat = m_clipped * self.n_kin_bins + k_bin
        return np.asarray(np.where(valid, flat, -1), dtype=np.int64)

    def merge_projection_matrix(self, new_max_multiplicity: int) -> np.ndarray[Any, Any]:
        """Construct exact ``(new_cells, old_cells)`` projection matrix collapsing ``N >= new_max_multiplicity``."""
        new_max = int(new_max_multiplicity)
        if isinstance(new_max_multiplicity, bool) or new_max < 1 or new_max >= self.max_multiplicity:
            raise ValueError(
                f"new_max_multiplicity must be in [1, {self.max_multiplicity - 1}], got {new_max_multiplicity!r}."
            )
        new_n_mult = new_max + 1
        n_kin = self.n_kin_bins
        P = np.zeros((new_n_mult * n_kin, self.n_cells), dtype=np.float64)
        for old_m in range(self.n_mult_bins):
            dst_m = min(old_m, new_max)
            for j in range(n_kin):
                P[dst_m * n_kin + j, old_m * n_kin + j] = 1.0
        return P

    def merged(self, new_max_multiplicity: int) -> "MultiplicityGridSpec":
        """Return a new ``MultiplicityGridSpec`` with top multiplicity bins merged into ``>=new_max_multiplicity``."""
        _ = self.merge_projection_matrix(new_max_multiplicity)
        return MultiplicityGridSpec(
            kinematic_edges=self.kinematic_edges,
            max_multiplicity=int(new_max_multiplicity),
            kinematic_name=self.kinematic_name,
            kinematic_unit=self.kinematic_unit,
            multiplicity_name=self.multiplicity_name,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kinematic_name": self.kinematic_name,
            "kinematic_unit": self.kinematic_unit,
            "multiplicity_name": self.multiplicity_name,
            "kinematic_edges": [float(e) for e in self.kinematic_edges],
            "max_multiplicity": int(self.max_multiplicity),
            "n_mult_bins": self.n_mult_bins,
            "n_kin_bins": self.n_kin_bins,
            "n_cells": self.n_cells,
            "multiplicity_labels": list(self.multiplicity_labels),
        }


class ResponseMatrixAccumulator:
    """Constant-memory streaming accumulator for 2D ``(N, p_T)`` migration, truth, background, and data counts.

    Designed to consume bounded chunks from ``iter_root_jagged`` across multi-million-event
    samples while preserving exact weighted sum-of-squares (``sumw2``) variances.
    """

    def __init__(self, grid: Optional[MultiplicityGridSpec] = None) -> None:
        self.grid: MultiplicityGridSpec = grid if grid is not None else MultiplicityGridSpec.minerva_default()
        n = self.grid.n_cells
        self.migration_counts: np.ndarray[Any, Any] = np.zeros((n, n), dtype=np.float64)
        self.migration_sumw2: np.ndarray[Any, Any] = np.zeros((n, n), dtype=np.float64)
        self.truth_counts: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.truth_sumw2: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.background_counts: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.background_sumw2: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.reco_signal_counts: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.data_counts: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.data_sumw2: np.ndarray[Any, Any] = np.zeros(n, dtype=np.float64)
        self.n_mc_events_processed: int = 0
        self.n_truth_events_processed: int = 0
        self.n_reco_mc_events_processed: int = 0
        self.n_data_events_processed: int = 0

    def add_mc_chunk(
        self,
        true_mult: Union[Sequence[Union[int, float]], np.ndarray[Any, Any]],
        true_kin: Union[Sequence[float], np.ndarray[Any, Any]],
        reco_mult: Optional[Union[Sequence[Union[int, float]], np.ndarray[Any, Any]]] = None,
        reco_kin: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        *,
        is_signal: Optional[Union[Sequence[bool], np.ndarray[Any, Any]]] = None,
        is_selected: Optional[Union[Sequence[bool], np.ndarray[Any, Any]]] = None,
        weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
        populate_truth: bool = True,
    ) -> None:
        """Accumulate a bounded chunk of simulated MC events into migration, truth, and background.

        When streaming two-tree MINERvA AnaTuples (``Truth`` + ``MasterAnaDev``),
        pass ``populate_truth=True`` with ``reco_mult=None`` for ``Truth`` chunks
        and ``populate_truth=False`` for ``MasterAnaDev`` reco chunks so the
        efficiency denominator is never double-counted.
        """
        tm = np.asarray(true_mult, dtype=np.float64).ravel()
        tk = np.asarray(true_kin, dtype=np.float64).ravel()
        n_ev = int(tm.size)
        if tk.size != n_ev:
            raise ValueError(f"true_mult ({n_ev}) and true_kin ({tk.size}) lengths must match.")
        if n_ev == 0:
            return

        w = (
            np.ones(n_ev, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).ravel()
        )
        if w.size != n_ev or not bool(np.isfinite(w).all()):
            raise ValueError("weights must be finite and match chunk length.")
        w2 = w * w

        sig_mask = (
            np.ones(n_ev, dtype=bool)
            if is_signal is None
            else np.asarray(is_signal, dtype=bool).ravel()
        )
        if sig_mask.size != n_ev:
            raise ValueError("is_signal length must match chunk length.")

        t_cell = self.grid.cell_index(tm, tk)
        in_truth = sig_mask & (t_cell >= 0)
        if populate_truth and bool(np.any(in_truth)):
            np.add.at(self.truth_counts, t_cell[in_truth], w[in_truth])
            np.add.at(self.truth_sumw2, t_cell[in_truth], w2[in_truth])

        if (reco_mult is None) != (reco_kin is None):
            raise ValueError("reco_mult and reco_kin must both be provided or both be None.")

        if reco_mult is not None and reco_kin is not None:
            rm = np.asarray(reco_mult, dtype=np.float64).ravel()
            rk = np.asarray(reco_kin, dtype=np.float64).ravel()
            if rm.size != n_ev or rk.size != n_ev:
                raise ValueError("reco_mult and reco_kin lengths must match chunk length.")
            sel_mask = (
                np.ones(n_ev, dtype=bool)
                if is_selected is None
                else np.asarray(is_selected, dtype=bool).ravel()
            )
            if sel_mask.size != n_ev:
                raise ValueError("is_selected length must match chunk length.")
            r_cell = self.grid.cell_index(rm, rk)
            in_reco = sel_mask & (r_cell >= 0)

            in_mig = in_truth & in_reco
            if bool(np.any(in_mig)):
                rc = r_cell[in_mig]
                tc = t_cell[in_mig]
                wm = w[in_mig]
                np.add.at(self.migration_counts, (rc, tc), wm)
                np.add.at(self.migration_sumw2, (rc, tc), wm * wm)
                np.add.at(self.reco_signal_counts, rc, wm)

            # Non-signal or out-of-truth-phase-space selected events form background
            in_bkg = in_reco & (~in_truth)
            if bool(np.any(in_bkg)):
                np.add.at(self.background_counts, r_cell[in_bkg], w[in_bkg])
                np.add.at(self.background_sumw2, r_cell[in_bkg], w2[in_bkg])
            self.n_reco_mc_events_processed += n_ev

        if populate_truth:
            self.n_truth_events_processed += n_ev
        self.n_mc_events_processed += n_ev

    def add_truth_chunk(
        self,
        true_mult: Union[Sequence[Union[int, float]], np.ndarray[Any, Any]],
        true_kin: Union[Sequence[float], np.ndarray[Any, Any]],
        *,
        is_signal: Optional[Union[Sequence[bool], np.ndarray[Any, Any]]] = None,
        weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    ) -> None:
        """Accumulate MC ``Truth`` TTree events solely into the efficiency denominator."""
        self.add_mc_chunk(
            true_mult,
            true_kin,
            reco_mult=None,
            reco_kin=None,
            is_signal=is_signal,
            weights=weights,
            populate_truth=True,
        )

    def add_reco_migration_chunk(
        self,
        true_mult: Union[Sequence[Union[int, float]], np.ndarray[Any, Any]],
        true_kin: Union[Sequence[float], np.ndarray[Any, Any]],
        reco_mult: Union[Sequence[Union[int, float]], np.ndarray[Any, Any]],
        reco_kin: Union[Sequence[float], np.ndarray[Any, Any]],
        *,
        is_signal: Optional[Union[Sequence[bool], np.ndarray[Any, Any]]] = None,
        is_selected: Optional[Union[Sequence[bool], np.ndarray[Any, Any]]] = None,
        weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    ) -> None:
        """Accumulate MC ``MasterAnaDev`` reco events into migration & background without incrementing ``truth_counts``."""
        self.add_mc_chunk(
            true_mult,
            true_kin,
            reco_mult=reco_mult,
            reco_kin=reco_kin,
            is_signal=is_signal,
            is_selected=is_selected,
            weights=weights,
            populate_truth=False,
        )

    def verify_efficiency_contract(
        self,
        *,
        rtol: float = 1e-9,
        raise_on_violation: bool = False,
    ) -> Dict[str, Any]:
        """Verify two-tree contract: ``0 <= efficiency <= 1`` and ``sum_m migration[m, t] <= truth[t]``."""
        _response, efficiency = build_response_matrix(self.migration_counts, self.truth_counts)
        mig_col_sums = np.sum(self.migration_counts, axis=0)
        tol = np.maximum(1.0, np.abs(self.truth_counts)) * float(rtol)
        mig_exceeds = mig_col_sums > (self.truth_counts + tol)
        eff_bad = (efficiency < -float(rtol)) | (efficiency > 1.0 + float(rtol))
        bad_mask = mig_exceeds | eff_bad
        violating_cells = [int(i) for i in np.flatnonzero(bad_mask).tolist()]
        valid = len(violating_cells) == 0
        result: Dict[str, Any] = {
            "valid": valid,
            "efficiency_in_unit_interval": bool(not np.any(eff_bad)),
            "migration_le_truth": bool(not np.any(mig_exceeds)),
            "min_efficiency": float(np.min(efficiency)) if efficiency.size > 0 else 0.0,
            "max_efficiency": float(np.max(efficiency)) if efficiency.size > 0 else 0.0,
            "violating_cells": violating_cells,
        }
        if raise_on_violation and not valid:
            raise ValueError(
                "Two-tree efficiency contract violated: "
                f"violating_cells={violating_cells}, "
                f"max_eff={result['max_efficiency']:.6f}, "
                f"migration_le_truth={result['migration_le_truth']}."
            )
        return result

    def add_data_chunk(
        self,
        reco_mult: Union[Sequence[Union[int, float]], np.ndarray[Any, Any]],
        reco_kin: Union[Sequence[float], np.ndarray[Any, Any]],
        *,
        is_selected: Optional[Union[Sequence[bool], np.ndarray[Any, Any]]] = None,
        weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    ) -> None:
        """Accumulate a bounded chunk of reconstructed data events into reco cell counts."""
        rm = np.asarray(reco_mult, dtype=np.float64).ravel()
        rk = np.asarray(reco_kin, dtype=np.float64).ravel()
        n_ev = int(rm.size)
        if rk.size != n_ev:
            raise ValueError(f"reco_mult ({n_ev}) and reco_kin ({rk.size}) lengths must match.")
        if n_ev == 0:
            return
        sel_mask = (
            np.ones(n_ev, dtype=bool)
            if is_selected is None
            else np.asarray(is_selected, dtype=bool).ravel()
        )
        if sel_mask.size != n_ev:
            raise ValueError("is_selected length must match chunk length.")
        w = (
            np.ones(n_ev, dtype=np.float64)
            if weights is None
            else np.asarray(weights, dtype=np.float64).ravel()
        )
        if w.size != n_ev or not bool(np.isfinite(w).all()):
            raise ValueError("weights must be finite and match chunk length.")

        r_cell = self.grid.cell_index(rm, rk)
        valid = sel_mask & (r_cell >= 0)
        if bool(np.any(valid)):
            wv = w[valid]
            np.add.at(self.data_counts, r_cell[valid], wv)
            np.add.at(self.data_sumw2, r_cell[valid], wv * wv)
        self.n_data_events_processed += n_ev

    def build(self, *, strict_two_tree: bool = False) -> Dict[str, Any]:
        """Finalize accumulated counts into normalized response matrix, efficiency, and covariances."""
        response, efficiency = build_response_matrix(self.migration_counts, self.truth_counts)
        eff_contract = self.verify_efficiency_contract(raise_on_violation=strict_two_tree)
        return {
            "grid": self.grid,
            "response_matrix": response,
            "efficiency": efficiency,
            "efficiency_contract": eff_contract,
            "diagonal_fraction": _response_diagonal_fraction(response),
            "migration_counts": self.migration_counts.copy(),
            "migration_sumw2": self.migration_sumw2.copy(),
            "truth_counts": self.truth_counts.copy(),
            "truth_sumw2": self.truth_sumw2.copy(),
            "background_counts": self.background_counts.copy(),
            "background_cov": np.diag(self.background_sumw2),
            "reco_signal_counts": self.reco_signal_counts.copy(),
            "data_counts": self.data_counts.copy(),
            "data_cov": np.diag(self.data_sumw2),
            "n_mc_events_processed": self.n_mc_events_processed,
            "n_truth_events_processed": self.n_truth_events_processed,
            "n_reco_mc_events_processed": self.n_reco_mc_events_processed,
            "n_data_events_processed": self.n_data_events_processed,
        }


@dataclass(frozen=True)
class UnfoldingResult:
    """Output of a regularized or unregularized detector-response unfolding."""

    method: str
    unfolded: np.ndarray[Any, Any]
    unfolding_matrix: np.ndarray[Any, Any]
    covariance: Optional[np.ndarray[Any, Any]]
    std: Optional[np.ndarray[Any, Any]]
    n_iterations: int
    condition_number: float
    diagonal_fraction: np.ndarray[Any, Any]
    jacobian: Optional[np.ndarray[Any, Any]] = None
    smearing_matrix: Optional[np.ndarray[Any, Any]] = None
    wiener_filter: Optional[np.ndarray[Any, Any]] = None
    reg_order: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "method": self.method,
            "unfolded": [float(v) for v in self.unfolded.ravel()],
            "std": [float(v) for v in self.std.ravel()] if self.std is not None else None,
            "n_iterations": int(self.n_iterations),
            "condition_number": float(self.condition_number) if math.isfinite(self.condition_number) else None,
            "diagonal_fraction": [float(v) for v in self.diagonal_fraction.ravel()],
        }
        if self.wiener_filter is not None:
            out["wiener_filter"] = [float(v) for v in self.wiener_filter.ravel()]
            out["effective_dof"] = float(np.sum(self.wiener_filter))
        if self.reg_order is not None:
            out["reg_order"] = int(self.reg_order)
        if self.smearing_matrix is not None:
            out["smearing_matrix_diag"] = [float(v) for v in np.diag(self.smearing_matrix).tolist()]
        return out


def build_response_matrix(
    migration_counts: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    truth_counts: Union[Sequence[float], np.ndarray[Any, Any]],
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Build detector response matrix ``R[reco, true] = N(reco, true) / N_true(true)`` and efficiency vector.

    Column ``t`` of ``R`` represents ``P(reco = m | true = t)``, so
    ``efficiency[t] = sum_m R[m, t] <= 1.0``.
    """
    mig = np.asarray(migration_counts, dtype=float)
    truth = np.asarray(truth_counts, dtype=float).ravel()
    if mig.ndim != 2 or mig.shape[1] != len(truth):
        raise ValueError(
            f"migration_counts shape {mig.shape} must be (n_reco, n_true) matching truth_counts ({len(truth)},)."
        )
    if bool(np.any(truth < 0.0)) or bool(np.any(mig < 0.0)):
        raise ValueError("migration_counts and truth_counts must be non-negative.")

    safe_truth = np.where(truth > 0.0, truth, 1.0)
    response = mig / safe_truth[None, :]
    response[:, truth <= 0.0] = 0.0
    efficiency = np.sum(response, axis=0)
    return response, efficiency


def _response_diagonal_fraction(response: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Fraction of reconstructed events from each true bin that stay in the matching diagonal bin."""
    col_sums = np.sum(response, axis=0)
    n_diag = min(response.shape[0], response.shape[1])
    diag_vals = np.zeros(response.shape[1], dtype=float)
    diag_vals[:n_diag] = np.diag(response[:n_diag, :n_diag])
    return np.where(col_sums > 0.0, diag_vals / np.where(col_sums > 0.0, col_sums, 1.0), 0.0)


def unfold_dagostini(
    measured: Union[Sequence[float], np.ndarray[Any, Any]],
    response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    truth_prior: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    n_iterations: int = 4,
    measured_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    efficiency: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
) -> UnfoldingResult:
    """Iterative D'Agostini (Bayesian) unfolding with exact multi-iteration Jacobian covariance propagation.

    Parameters
    ----------
    measured:
        Background-subtracted reconstructed counts ``(D - B)``, shape ``(n_reco,)``.
    response_matrix:
        Detector response matrix ``R[m, t] = P(reco = m | true = t)``, shape ``(n_reco, n_true)``.
    truth_prior:
        Initial truth spectrum prior (e.g. MC truth counts), shape ``(n_true,)``.
        Defaults to a uniform prior when omitted.
    n_iterations:
        Number of Bayes iterations (>= 1).
    measured_cov:
        Optional covariance matrix of ``measured``, shape ``(n_reco, n_reco)``.
        When omitted, Poisson diagonal variance ``diag(max(measured, 0))`` is used.
    efficiency:
        Optional efficiency vector ``eps[t]``, shape ``(n_true,)``. Defaults to column sums
        ``sum_m R[m, t]``.
    """
    y = np.asarray(measured, dtype=float).ravel()
    R = np.asarray(response_matrix, dtype=float)
    if R.ndim != 2 or R.shape[0] != len(y):
        raise ValueError(f"response_matrix shape {R.shape} does not match measured length {len(y)}.")
    n_reco, n_true = R.shape
    iters = max(1, int(n_iterations))

    eps = np.sum(R, axis=0) if efficiency is None else np.asarray(efficiency, dtype=float).ravel()
    if len(eps) != n_true:
        raise ValueError(f"efficiency length {len(eps)} must equal n_true={n_true}.")
    inv_eps = np.where(eps > 0.0, 1.0 / np.where(eps > 0.0, eps, 1.0), 0.0)

    if truth_prior is None:
        prior_counts = np.full(n_true, max(float(np.sum(np.maximum(y, 0.0))), 1.0) / float(n_true), dtype=float)
    else:
        prior_counts = np.asarray(truth_prior, dtype=float).ravel()
        if len(prior_counts) != n_true:
            raise ValueError(f"truth_prior length {len(prior_counts)} must equal n_true={n_true}.")
        if float(np.sum(np.maximum(prior_counts, 0.0))) <= 0.0:
            raise ValueError("truth_prior must have positive total weight.")

    # Exact recursive Jacobian d(n_hat^(k)) / d(y) tracking prior-update dependence
    n_prev = np.maximum(prior_counts.astype(float), 0.0)
    dn_dy = np.zeros((n_true, n_reco), dtype=float)
    M = np.zeros((n_true, n_reco), dtype=float)

    for _ in range(iters):
        total_prev = float(np.sum(n_prev))
        if total_prev <= 0.0:
            break
        p_prev = n_prev / total_prev
        f = R @ p_prev  # folded expected probabilities per reco bin
        safe_f = np.where(f > 0.0, f, 1.0)
        # Unfolding matrix M[t, m] = R[m, t] * p_prev[t] / (eps[t] * f[m])
        M = (R.T * (p_prev * inv_eps)[:, None]) / safe_f[None, :]
        M[:, f <= 0.0] = 0.0

        n_curr = M @ y

        # Exact derivative d(n_curr_t)/d(y_r) = M[t, r] + sum_u (d(n_curr_t)/d(n_prev_u)) * d(n_prev_u)/d(y_r)
        # Since M[t, m] = (R[m, t] * n_prev[t]) / (eps[t] * sum_u R[m, u] * n_prev[u]):
        #   d(n_curr_t)/d(n_prev_u) = delta_{t,u} * (n_curr[t]/n_prev[t])
        #                             - sum_m (M[t, m] * y[m] / f_unnorm[m]) * R[m, u]
        f_unnorm = R @ n_prev
        safe_fn = np.where(f_unnorm > 0.0, f_unnorm, 1.0)
        ratio_prev = np.where(n_prev > 0.0, n_curr / np.where(n_prev > 0.0, n_prev, 1.0), 0.0)
        weighted_m = np.where(f_unnorm > 0.0, y / safe_fn, 0.0)
        # J_step[t, u] = diag(ratio_prev) - (M * weighted_m[None, :]) @ R
        J_step = np.diag(ratio_prev) - (M * weighted_m[None, :]) @ R
        dn_dy = M + J_step @ dn_dy
        n_prev = np.maximum(n_curr, 0.0)

    cov_in = (
        np.diag(np.maximum(y, 0.0))
        if measured_cov is None
        else np.asarray(measured_cov, dtype=float)
    )
    if cov_in.shape != (n_reco, n_reco):
        raise ValueError(f"measured_cov shape {cov_in.shape} must be ({n_reco}, {n_reco}).")

    cov_out = dn_dy @ cov_in @ dn_dy.T
    cov_out = 0.5 * (cov_out + cov_out.T)
    std_out = np.sqrt(np.maximum(np.diag(cov_out), 0.0))

    svals = np.linalg.svd(R, compute_uv=False)
    cond = float(svals[0] / svals[-1]) if (len(svals) > 0 and svals[-1] > 1e-15) else math.inf

    return UnfoldingResult(
        method="dagostini",
        unfolded=n_prev,
        unfolding_matrix=M,
        covariance=cov_out,
        std=std_out,
        n_iterations=iters,
        condition_number=cond,
        diagonal_fraction=_response_diagonal_fraction(R),
        jacobian=dn_dy,
    )


def _build_1d_curvature_block(n: int, reg_order: int, boundary_eps: float) -> np.ndarray[Any, Any]:
    """Construct a guaranteed nonsingular ``(n, n)`` finite-difference curvature block."""
    if n <= 1 or reg_order == 0:
        return np.eye(n, dtype=np.float64)
    if reg_order == 1 or n == 2:
        C1 = np.zeros((n, n), dtype=np.float64)
        for i in range(n - 1):
            C1[i, i] = -1.0
            C1[i, i + 1] = 1.0
        C1[n - 1, n - 1] = 1.0
        return C1
    # 2nd-order discrete Laplacian C = -L_Neumann + eps * I is strictly SPD (all eigenvalues >= eps > 0)
    eps = max(float(boundary_eps), 1e-9)
    C2 = np.zeros((n, n), dtype=np.float64)
    C2[0, 0] = 1.0 + eps
    C2[0, 1] = -1.0
    for i in range(1, n - 1):
        C2[i, i - 1] = -1.0
        C2[i, i] = 2.0 + eps
        C2[i, i + 1] = -1.0
    C2[n - 1, n - 2] = -1.0
    C2[n - 1, n - 1] = 1.0 + eps
    return C2


def build_wiener_curvature_matrix(
    n_bins: int,
    *,
    reg_order: int = 2,
    grid: Optional[MultiplicityGridSpec] = None,
    boundary_eps: float = 1e-3,
) -> np.ndarray[Any, Any]:
    """Build invertible regularization matrix ``C`` for Wiener-SVD unfolding.

    Parameters
    ----------
    n_bins:
        Number of truth bins.
    reg_order:
        ``0`` (identity / norm), ``1`` (first derivative), or ``2`` (second derivative / curvature).
    grid:
        Optional 2D ``MultiplicityGridSpec``; when provided with matching ``n_cells``,
        finite differences are applied independently within each multiplicity slice along
        the continuous kinematic axis (avoiding spurious smoothing across ``N`` boundaries).
    boundary_eps:
        Positive diagonal stabilization for 2nd-order curvature (guarantees SPD invertibility).
    """
    n = int(n_bins)
    if n < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    order = int(reg_order)
    if order not in (0, 1, 2):
        raise ValueError(f"reg_order must be 0, 1, or 2, got {reg_order!r}.")
    if order == 0:
        return np.eye(n, dtype=np.float64)

    if grid is not None and grid.n_cells == n:
        n_m = grid.n_mult_bins
        n_k = grid.n_kin_bins
        C = np.zeros((n, n), dtype=np.float64)
        block = _build_1d_curvature_block(n_k, order, boundary_eps)
        for m in range(n_m):
            s = m * n_k
            C[s : s + n_k, s : s + n_k] = block
        return C
    return _build_1d_curvature_block(n, order, boundary_eps)


def unfold_wiener_svd(
    measured: Union[Sequence[float], np.ndarray[Any, Any]],
    response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    signal_prior: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    measured_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    reg_order: int = 2,
    curvature_matrix: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    grid: Optional[MultiplicityGridSpec] = None,
    boundary_eps: float = 1e-3,
    norm_prior_to_data: bool = False,
    rcond: float = 1e-12,
) -> UnfoldingResult:
    """Wiener-SVD unfolding with exact additional smearing matrix ``A_C`` (Tang et al., arXiv:1705.03568).

    Maximizes the signal-to-noise ratio in the whitened, curvature-transformed SVD basis
    without arbitrary hand-tuned regularization parameters:

    1. Pre-whiten by measured covariance: ``Q = V^{-1/2}`` (scale-invariant eigendecomposition).
    2. Compute SVD of ``R_tilde_C = Q R C^{-1} = U D V_R^T``.
    3. Compute optimal Wiener filter ``W_i = (d_i S_{C,i})^2 / ((d_i S_{C,i})^2 + 1) in [0, 1]``
       where ``S_C = V_R^T C S_prior``.
    4. Construct linear unfolding matrix ``U_WSVD = C^{-1} V_R W D^{-1} U^T Q``,
       unfolded spectrum ``S_hat = U_WSVD M``, covariance ``V_WSVD = U_WSVD V U_WSVD^T``,
       and additional smearing matrix ``A_C = C^{-1} V_R W V_R^T C == U_WSVD R``.

    Because ``E[S_hat] = A_C S_true``, comparing any truth-level theoretical prediction
    ``m_true`` via ``A_C m_true`` eliminates regularization bias completely.
    """
    y = np.asarray(measured, dtype=np.float64).ravel()
    R = np.asarray(response_matrix, dtype=np.float64)
    if R.ndim != 2 or R.shape[0] != len(y):
        raise ValueError(f"response_matrix shape {R.shape} does not match measured length {len(y)}.")
    n_reco, n_true = R.shape
    if n_reco == 0 or n_true == 0:
        raise ValueError("measured and response_matrix must be non-empty.")
    if not bool(np.isfinite(y).all()) or not bool(np.isfinite(R).all()):
        raise ValueError("measured and response_matrix must contain only finite values.")

    if measured_cov is None:
        cov_in = np.diag(np.maximum(y, 1.0))
    else:
        cov_in = np.asarray(measured_cov, dtype=np.float64)
        if cov_in.shape != (n_reco, n_reco) or not bool(np.isfinite(cov_in).all()):
            raise ValueError(f"measured_cov must be a finite ({n_reco}, {n_reco}) matrix, got {cov_in.shape}.")
        cov_in = np.asarray(0.5 * (cov_in + cov_in.T), dtype=np.float64)

    # Scale-invariant SPD pre-whitening Q = V^{-1/2}
    s_ref = float(np.max(np.abs(cov_in)))
    if not math.isfinite(s_ref) or s_ref <= 0.0:
        raise ValueError("measured_cov must contain finite non-zero variance.")
    cov_norm = cov_in / s_ref
    eigvals, eigvecs = np.linalg.eigh(cov_norm)
    eig_max = max(float(eigvals[-1]), 1e-15)
    eig_floor = max(float(rcond), 1e-12) * eig_max
    eig_safe = np.maximum(eigvals, eig_floor)
    Q = np.asarray(
        ((eigvecs * (1.0 / np.sqrt(eig_safe))[None, :]) @ eigvecs.T) / math.sqrt(s_ref),
        dtype=np.float64,
    )

    if signal_prior is None:
        total_y = max(float(np.sum(np.maximum(y, 0.0))), 1.0)
        eff_cols = np.sum(R, axis=0)
        mean_eff = float(np.mean(eff_cols[eff_cols > 0.0])) if bool(np.any(eff_cols > 0.0)) else 1.0
        prior = np.full(n_true, total_y / max(mean_eff * float(n_true), 1e-12), dtype=np.float64)
    else:
        prior = np.asarray(signal_prior, dtype=np.float64).ravel()
        if prior.size != n_true or not bool(np.isfinite(prior).all()):
            raise ValueError(f"signal_prior must be a finite vector of length {n_true}.")
        if norm_prior_to_data:
            pred_sum = float(np.sum(R @ prior))
            y_sum = float(np.sum(y))
            if pred_sum > 0.0 and y_sum > 0.0:
                prior = prior * (y_sum / pred_sum)

    if curvature_matrix is not None:
        C = np.asarray(curvature_matrix, dtype=np.float64)
        if C.shape != (n_true, n_true) or not bool(np.isfinite(C).all()):
            raise ValueError(f"curvature_matrix must be finite with shape ({n_true}, {n_true}).")
    else:
        C = build_wiener_curvature_matrix(
            n_true,
            reg_order=reg_order,
            grid=grid,
            boundary_eps=boundary_eps,
        )
    C_inv = np.linalg.inv(C)

    R_tilde_C = (Q @ R) @ C_inv
    U_svd, d_vals, Vt_svd = np.linalg.svd(R_tilde_C, full_matrices=False)
    V_svd = Vt_svd.T

    # Signal prior in SVD-rotated curvature space: S_C = V_R^T C S_prior
    s_c = Vt_svd @ (C @ prior)
    snr_sq = (d_vals * s_c) ** 2
    w_diag = np.asarray(np.where(snr_sq > 0.0, snr_sq / (snr_sq + 1.0), 0.0), dtype=np.float64)

    d_max = float(d_vals[0]) if d_vals.size > 0 else 0.0
    d_cut = float(rcond) * max(d_max, 1e-15)
    d_inv = np.where(d_vals > d_cut, 1.0 / np.where(d_vals > d_cut, d_vals, 1.0), 0.0)
    # Zero out filter weight on numerically null singular modes so A_C == U_WSVD @ R exactly
    w_eff = np.where(d_vals > d_cut, w_diag, 0.0)

    U_wsvd = np.asarray(
        C_inv @ (V_svd * (w_eff * d_inv)[None, :]) @ U_svd.T @ Q,
        dtype=np.float64,
    )
    A_C = np.asarray(
        C_inv @ (V_svd * w_eff[None, :]) @ Vt_svd @ C,
        dtype=np.float64,
    )

    unfolded = np.asarray(U_wsvd @ y, dtype=np.float64)
    cov_out = U_wsvd @ cov_in @ U_wsvd.T
    cov_out = np.asarray(0.5 * (cov_out + cov_out.T), dtype=np.float64)
    std_out = np.asarray(np.sqrt(np.maximum(np.diag(cov_out), 0.0)), dtype=np.float64)

    svals_r = np.linalg.svd(R, compute_uv=False)
    cond = float(svals_r[0] / svals_r[-1]) if (len(svals_r) > 0 and float(svals_r[-1]) > 1e-15) else math.inf

    return UnfoldingResult(
        method="wiener_svd",
        unfolded=unfolded,
        unfolding_matrix=U_wsvd,
        covariance=cov_out,
        std=std_out,
        n_iterations=0,
        condition_number=cond,
        diagonal_fraction=_response_diagonal_fraction(R),
        jacobian=U_wsvd,
        smearing_matrix=A_C,
        wiener_filter=w_eff,
        reg_order=int(reg_order),
    )


def scale_smearing_matrix_for_xsec(
    smearing_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    bin_widths: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    efficiency: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    already_efficiency_corrected: bool = True,
) -> np.ndarray[Any, Any]:
    """Transform count-space smearing matrix ``A_C`` to differential cross-section space ``A_C^(sigma)``.

    Given ``sigma_k = S_k / (Phi * T * denom_k)`` where ``denom_k = dx_k`` (or ``eps_k * dx_k``
    when ``already_efficiency_corrected=False``), ``E[sigma_hat] = A_C^(sigma) sigma_true`` with
    ``A_C^(sigma) = diag(1 / denom) @ A_C @ diag(denom)``.
    """
    A_C = np.asarray(smearing_matrix, dtype=np.float64)
    w = np.asarray(bin_widths, dtype=np.float64).ravel()
    n = int(w.size)
    if A_C.shape != (n, n) or bool(np.any(w <= 0.0)) or not bool(np.isfinite(w).all()):
        raise ValueError(f"smearing_matrix shape {A_C.shape} must match positive bin_widths length {n}.")
    denom = w.copy()
    if not already_efficiency_corrected:
        if efficiency is None:
            raise ValueError("efficiency is required when already_efficiency_corrected=False.")
        eps = np.asarray(efficiency, dtype=np.float64).ravel()
        if eps.size != n or bool(np.any(eps <= 0.0)):
            raise ValueError("efficiency must be strictly positive and match bin_widths length.")
        denom = denom * eps
    return np.asarray((A_C / denom[:, None]) * denom[None, :], dtype=np.float64)


def wiener_svd_model_chi2(
    unfolded_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
    model_true_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
    covariance: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    smearing_matrix_ac: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    rcond: float = 1e-12,
) -> Dict[str, Any]:
    """Compare a truth-level generator model against a Wiener-SVD unfolded spectrum via ``A_C @ m_true``.

    Evaluates both absolute and Peelle-free area-normalized shape-only full-covariance ``chi^2``
    between ``unfolded_xsec`` and ``A_C @ model_true_xsec``.
    """
    d = np.asarray(unfolded_xsec, dtype=np.float64).ravel()
    m_true = np.asarray(model_true_xsec, dtype=np.float64).ravel()
    cov = np.asarray(covariance, dtype=np.float64)
    A_C = np.asarray(smearing_matrix_ac, dtype=np.float64)
    n = int(d.size)
    if m_true.size != n or cov.shape != (n, n) or A_C.shape != (n, n):
        raise ValueError(
            f"Incompatible shapes for Wiener-SVD model comparison: "
            f"d={d.shape}, m_true={m_true.shape}, cov={cov.shape}, A_C={A_C.shape}."
        )
    m_smeared = np.asarray(A_C @ m_true, dtype=np.float64)
    abs_res = covariance_chi2(d, m_smeared, cov, shape_only=False, rcond=rcond)
    shape_res: Optional[Dict[str, Any]] = None
    if n >= 2:
        shape_res = covariance_chi2(
            d, m_smeared, cov, shape_only=True, bin_widths=bin_widths, rcond=rcond
        )
    diag_std = np.sqrt(np.maximum(np.diag(0.5 * (cov + cov.T)), 0.0))
    pulls = np.where(diag_std > 0.0, (d - m_smeared) / np.where(diag_std > 0.0, diag_std, 1.0), 0.0)
    return {
        "n_bins": n,
        "folded_with_ac": True,
        "model_smeared": [float(v) for v in m_smeared.tolist()],
        "absolute": abs_res,
        "shape_only": shape_res,
        "diagonal_pulls": [float(v) for v in pulls.tolist()],
        "max_abs_pull": float(np.max(np.abs(pulls))),
    }


def unfold_matrix_inversion(
    measured: Union[Sequence[float], np.ndarray[Any, Any]],
    response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    measured_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    rcond: float = 1e-12,
) -> UnfoldingResult:
    """Unregularized matrix-inversion unfolding cross-check (practical for e.g. 24-cell grids)."""
    y = np.asarray(measured, dtype=float).ravel()
    R = np.asarray(response_matrix, dtype=float)
    if R.ndim != 2 or R.shape[0] != len(y):
        raise ValueError(f"response_matrix shape {R.shape} does not match measured length {len(y)}.")
    n_reco, n_true = R.shape

    svals = np.linalg.svd(R, compute_uv=False)
    cond = float(svals[0] / svals[-1]) if (len(svals) > 0 and svals[-1] > 1e-15) else math.inf

    if n_reco == n_true and math.isfinite(cond) and cond < (1.0 / max(rcond, 1e-15)):
        U = np.linalg.inv(R)
    else:
        U = np.linalg.pinv(R, rcond=float(rcond))

    unfolded = U @ y
    cov_in = (
        np.diag(np.maximum(y, 0.0))
        if measured_cov is None
        else np.asarray(measured_cov, dtype=float)
    )
    if cov_in.shape != (n_reco, n_reco):
        raise ValueError(f"measured_cov shape {cov_in.shape} must be ({n_reco}, {n_reco}).")

    cov_out = U @ cov_in @ U.T
    cov_out = 0.5 * (cov_out + cov_out.T)
    std_out = np.sqrt(np.maximum(np.diag(cov_out), 0.0))

    return UnfoldingResult(
        method="matrix_inversion",
        unfolded=unfolded,
        unfolding_matrix=U,
        covariance=cov_out,
        std=std_out,
        n_iterations=0,
        condition_number=cond,
        diagonal_fraction=_response_diagonal_fraction(R),
        jacobian=U,
    )


def extract_differential_cross_section(
    unfolded_counts: Union[Sequence[float], np.ndarray[Any, Any]],
    efficiency: Union[Sequence[float], np.ndarray[Any, Any]],
    integrated_flux: float,
    n_targets: float,
    bin_widths: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    unfolded_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    already_efficiency_corrected: bool = True,
) -> Tuple[np.ndarray[Any, Any], Optional[np.ndarray[Any, Any]]]:
    """Compute binned differential cross section ``(d sigma / dx)_k = N_k / (eps_k * Phi * T * dx_k)``.

    Note: ``unfold_dagostini`` and ``unfold_matrix_inversion`` operating on a full
    efficiency-including response matrix ``R[m, t] = P(reco=m | true=t)`` already
    divide out efficiency (``already_efficiency_corrected=True``). Set
    ``already_efficiency_corrected=False`` when ``unfolded_counts`` came from a
    unit-column migration matrix and needs explicit ``1 / efficiency`` scaling.
    """
    counts = np.asarray(unfolded_counts, dtype=float).ravel()
    eps = np.asarray(efficiency, dtype=float).ravel()
    widths = np.asarray(bin_widths, dtype=float).ravel()
    n = len(counts)
    if len(eps) != n or len(widths) != n:
        raise ValueError("unfolded_counts, efficiency, and bin_widths must have the same length.")
    if integrated_flux <= 0.0 or n_targets <= 0.0:
        raise ValueError("integrated_flux and n_targets must be strictly positive.")
    if bool(np.any(widths <= 0.0)):
        raise ValueError("bin_widths must be strictly positive.")
    if not already_efficiency_corrected and bool(np.any(eps <= 0.0)):
        raise ValueError("efficiency must be strictly positive when already_efficiency_corrected=False.")

    denom = float(integrated_flux) * float(n_targets) * widths
    if not already_efficiency_corrected:
        denom = denom * eps
    scale = 1.0 / denom
    xsec = counts * scale

    cov_xsec: Optional[np.ndarray[Any, Any]] = None
    if unfolded_cov is not None:
        cov_arr = np.asarray(unfolded_cov, dtype=float)
        if cov_arr.shape != (n, n):
            raise ValueError(f"unfolded_cov shape {cov_arr.shape} must be ({n}, {n}).")
        cov_xsec = (scale[:, None] * cov_arr) * scale[None, :]
        cov_xsec = 0.5 * (cov_xsec + cov_xsec.T)
    return xsec, cov_xsec


def covariance_chi2(
    data: Union[Sequence[float], np.ndarray[Any, Any]],
    model: Union[Sequence[float], np.ndarray[Any, Any]],
    covariance: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    shape_only: bool = False,
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    rcond: float = 1e-12,
) -> Dict[str, Any]:
    """Compute full-covariance ``chi^2`` (absolute or Peelle-free area-normalized shape-only)."""
    d = np.asarray(data, dtype=float).ravel()
    m = np.asarray(model, dtype=float).ravel()
    cov = np.asarray(covariance, dtype=float)
    n = len(d)
    if len(m) != n or cov.shape != (n, n) or n == 0:
        raise ValueError(f"Incompatible shapes: data={d.shape}, model={m.shape}, cov={cov.shape}.")

    if shape_only:
        if n < 2:
            raise ValueError("Shape-only covariance chi^2 requires at least 2 bins.")
        w = (
            np.ones(n, dtype=float)
            if bin_widths is None
            else np.asarray(bin_widths, dtype=float).ravel()
        )
        if len(w) != n or bool(np.any(w <= 0.0)) or not bool(np.isfinite(w).all()):
            raise ValueError("bin_widths must be finite, strictly positive, and match len(data).")
        sum_d = float(np.dot(w, d))
        sum_m = float(np.dot(w, m))
        if not math.isfinite(sum_d) or sum_d == 0.0 or not math.isfinite(sum_m) or sum_m == 0.0:
            raise ValueError("Cannot compute shape-only chi^2 when integrated area of data or model is zero.")
        p_d = d / sum_d
        p_m = m / sum_m
        # Scale-invariant Jacobian: divide twice by sum_d to avoid underflow at 1e-42 cm^2 scales
        J = np.eye(n, dtype=float) - np.outer(p_d, w)
        cov_scaled = (cov / sum_d) / sum_d
        cov_shape = J @ cov_scaled @ J.T
        # Drop last redundant bin (sum w_k p_k = 1) -> exact (n-1)x(n-1) non-singular shape space
        diff = (p_d - p_m)[:-1]
        cov_eff = 0.5 * (cov_shape[:-1, :-1] + cov_shape[:-1, :-1].T)
        dof = n - 1
        s_ref = float(np.max(np.abs(cov_eff)))
        base_shape_scale = float(np.max(np.abs(cov_scaled)))
        zero_tol = max(1e-12 * base_shape_scale, 0.0)
        if not math.isfinite(s_ref) or s_ref <= zero_tol:
            if bool(np.allclose(p_d, p_m, rtol=1e-12, atol=1e-12)):
                return {
                    "chi2": 0.0,
                    "dof": int(dof),
                    "reduced_chi2": 0.0,
                    "p_value": 1.0,
                    "shape_only": True,
                    "zero_shape_variance": True,
                }
            return {
                "chi2": None,
                "dof": int(dof),
                "reduced_chi2": None,
                "p_value": 0.0,
                "shape_only": True,
                "zero_shape_variance": True,
            }
    else:
        diff = d - m
        cov_eff = 0.5 * (cov + cov.T)
        dof = n
        s_ref = float(np.max(np.abs(cov_eff)))
        if not math.isfinite(s_ref) or s_ref <= 0.0:
            raise ValueError("covariance matrix must contain finite non-zero entries.")

    # Rescale by max(|cov_eff|) before pinv so tiny physical units (e.g. 1e-84 cm^4) never underflow
    scale_root = math.sqrt(s_ref)
    diff_norm = diff / scale_root
    cov_norm = cov_eff / s_ref
    cov_inv_norm = np.linalg.pinv(cov_norm, rcond=float(rcond))
    chi2_val = float(max(0.0, float(diff_norm @ cov_inv_norm @ diff_norm)))
    reduced = chi2_val / float(max(1, dof))
    p_val = float(stats.chi2.sf(chi2_val, df=max(1, dof)))

    return {
        "chi2": chi2_val,
        "dof": int(dof),
        "reduced_chi2": reduced,
        "p_value": p_val,
        "shape_only": bool(shape_only),
    }


def check_multiplicity_sum_rule(
    multiplicity_xsec_2d: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    inclusive_xsec: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    inclusive_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    rtol: float = 1e-2,
) -> Dict[str, Any]:
    """Verify Gate 1 / Page 5 conservation sum rule: ``sum_N (d sigma / dp_T)_{N, j} == (d sigma^inc / dp_T)_j``."""
    m2d = np.asarray(multiplicity_xsec_2d, dtype=float)
    inc = np.asarray(inclusive_xsec, dtype=float).ravel()
    if m2d.ndim != 2 or m2d.shape[1] != len(inc):
        raise ValueError(
            f"multiplicity_xsec_2d shape {m2d.shape} must be (n_mult, n_kin) matching inclusive_xsec ({len(inc)},)."
        )
    summed = np.sum(m2d, axis=0)
    residuals = summed - inc
    denom = np.where(np.abs(inc) > 0.0, np.abs(inc), 1.0)
    rel_err = np.abs(residuals) / denom
    max_rel = float(np.max(rel_err))

    res: Dict[str, Any] = {
        "summed_xsec": [float(v) for v in summed],
        "inclusive_xsec": [float(v) for v in inc],
        "residuals": [float(v) for v in residuals],
        "max_relative_error": max_rel,
        "within_rtol": bool(max_rel <= float(rtol)),
    }
    if inclusive_cov is not None:
        chi2_info = covariance_chi2(inc, summed, inclusive_cov, shape_only=False)
        res["chi2_vs_inclusive"] = chi2_info
        res["passes_covariance_gate"] = bool(chi2_info["reduced_chi2"] <= 2.0)
    return res


def run_unfolding_closure_test(
    true_signal: Union[Sequence[float], np.ndarray[Any, Any]],
    response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    fake_data_reco: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    truth_prior: Union[Sequence[float], np.ndarray[Any, Any]],
    n_iterations: int = 4,
    measured_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    syst_errors: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    n_mult_bins: Optional[int] = None,
    n_kin_bins: Optional[int] = None,
    wiener_reg_order: int = 2,
    grid: Optional[MultiplicityGridSpec] = None,
) -> Dict[str, Any]:
    """Run Gate 2 fake-data unfolding closure comparing Wiener-SVD (+ A_C), D'Agostini, and inversion."""
    truth = np.asarray(true_signal, dtype=float).ravel()
    wsvd = unfold_wiener_svd(
        fake_data_reco,
        response_matrix,
        signal_prior=truth_prior,
        measured_cov=measured_cov,
        reg_order=wiener_reg_order,
        grid=grid,
    )
    dag = unfold_dagostini(
        fake_data_reco,
        response_matrix,
        truth_prior=truth_prior,
        n_iterations=n_iterations,
        measured_cov=measured_cov,
    )
    inv = unfold_matrix_inversion(
        fake_data_reco,
        response_matrix,
        measured_cov=measured_cov,
    )

    bias_dag = dag.unfolded - truth
    bias_inv = inv.unfolded - truth
    bias_wsvd = wsvd.unfolded - truth
    ac_truth = (wsvd.smearing_matrix @ truth) if wsvd.smearing_matrix is not None else truth
    bias_wsvd_ac = wsvd.unfolded - ac_truth
    denom_t = np.where(np.abs(truth) > 0.0, np.abs(truth), 1.0)
    denom_ac = np.where(np.abs(ac_truth) > 0.0, np.abs(ac_truth), 1.0)
    rel_bias_dag = np.abs(bias_dag) / denom_t
    rel_bias_wsvd = np.abs(bias_wsvd) / denom_t
    rel_bias_wsvd_ac = np.abs(bias_wsvd_ac) / denom_ac
    dag_vs_inv_max_rel = float(np.max(np.abs(dag.unfolded - inv.unfolded) / denom_t))
    wsvd_vs_dag_max_rel = float(np.max(np.abs(wsvd.unfolded - dag.unfolded) / denom_t))

    chi2_closure = (
        covariance_chi2(truth, dag.unfolded, dag.covariance, shape_only=False)
        if (dag.covariance is not None and float(np.max(np.abs(dag.covariance))) > 0.0)
        else None
    )
    chi2_closure_wsvd_ac = (
        covariance_chi2(ac_truth, wsvd.unfolded, wsvd.covariance, shape_only=False)
        if (wsvd.covariance is not None and float(np.max(np.abs(wsvd.covariance))) > 0.0)
        else None
    )

    bias_within_syst: Optional[bool] = None
    max_bias_to_syst: Optional[float] = None
    wsvd_bias_within_syst: Optional[bool] = None
    wsvd_max_bias_to_syst: Optional[float] = None
    if syst_errors is not None:
        syst = np.asarray(syst_errors, dtype=float).ravel()
        if len(syst) != len(truth):
            raise ValueError("syst_errors length must match true_signal length.")
        abs_bias = np.abs(bias_dag)
        ratios = np.where(
            syst > 0.0,
            abs_bias / np.where(syst > 0.0, syst, 1.0),
            np.where(abs_bias <= 1e-12, 0.0, np.inf),
        )
        max_ratio_raw = float(np.max(ratios))
        bias_within_syst = bool(math.isfinite(max_ratio_raw) and max_ratio_raw <= 1.0)
        max_bias_to_syst = max_ratio_raw if math.isfinite(max_ratio_raw) else None

        abs_wsvd_ac = np.abs(bias_wsvd_ac)
        w_ratios = np.where(
            syst > 0.0,
            abs_wsvd_ac / np.where(syst > 0.0, syst, 1.0),
            np.where(abs_wsvd_ac <= 1e-12, 0.0, np.inf),
        )
        w_max_raw = float(np.max(w_ratios))
        wsvd_bias_within_syst = bool(math.isfinite(w_max_raw) and w_max_raw <= 1.0)
        wsvd_max_bias_to_syst = w_max_raw if math.isfinite(w_max_raw) else None

    mult_diag_summary: Optional[Dict[str, float]] = None
    if n_mult_bins is not None and n_kin_bins is not None and n_mult_bins * n_kin_bins == len(truth):
        diag_2d = dag.diagonal_fraction.reshape((n_mult_bins, n_kin_bins))
        mult_diag_summary = {
            f"N_bin_{i}_mean_diag": float(np.mean(diag_2d[i])) for i in range(n_mult_bins)
        }

    return {
        "n_cells": int(len(truth)),
        "dagostini_iterations": int(n_iterations),
        "wiener_svd_reg_order": int(wiener_reg_order),
        "wiener_svd_effective_dof": (
            float(np.sum(wsvd.wiener_filter)) if wsvd.wiener_filter is not None else None
        ),
        "condition_number": float(dag.condition_number) if math.isfinite(dag.condition_number) else None,
        "max_rel_bias_wiener_svd": float(np.max(rel_bias_wsvd)),
        "max_rel_bias_wiener_svd_vs_ac": float(np.max(rel_bias_wsvd_ac)),
        "rms_rel_bias_wiener_svd_vs_ac": float(np.sqrt(np.mean(rel_bias_wsvd_ac**2))),
        "wiener_svd_bias_within_syst": wsvd_bias_within_syst,
        "wiener_svd_max_bias_to_syst_ratio": wsvd_max_bias_to_syst,
        "chi2_closure_wiener_svd_ac": chi2_closure_wsvd_ac,
        "wiener_svd_vs_dagostini_max_rel": wsvd_vs_dag_max_rel,
        "max_rel_bias_dagostini": float(np.max(rel_bias_dag)),
        "rms_rel_bias_dagostini": float(np.sqrt(np.mean(rel_bias_dag**2))),
        "max_rel_bias_inversion": float(np.max(np.abs(bias_inv) / np.maximum(np.abs(truth), 1e-12))),
        "dagostini_vs_inversion_max_rel": dag_vs_inv_max_rel,
        "bias_within_syst": bias_within_syst,
        "max_bias_to_syst_ratio": max_bias_to_syst,
        "chi2_closure": chi2_closure,
        "min_diagonal_fraction": float(np.min(dag.diagonal_fraction)),
        "multiplicity_diagonal_fractions": mult_diag_summary,
    }


def merge_multiplicity_bins(
    migration_counts: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    truth_counts: Union[Sequence[float], np.ndarray[Any, Any]],
    grid: MultiplicityGridSpec,
    *,
    new_max_multiplicity: int = 2,
    vectors: Optional[Mapping[str, Union[Sequence[float], np.ndarray[Any, Any]]]] = None,
    covariances: Optional[
        Mapping[str, Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]]
    ] = None,
) -> Dict[str, Any]:
    """Collapse top multiplicity bins (e.g., 24-cell ``N>=3`` -> 18-cell ``N>=2``) with exact conservation."""
    mig = np.asarray(migration_counts, dtype=np.float64)
    truth = np.asarray(truth_counts, dtype=np.float64).ravel()
    if mig.shape != (grid.n_cells, grid.n_cells) or truth.size != grid.n_cells:
        raise ValueError(
            f"Expected migration ({grid.n_cells}, {grid.n_cells}) and truth ({grid.n_cells},), "
            f"got {mig.shape} and {truth.shape}."
        )
    P = grid.merge_projection_matrix(new_max_multiplicity)
    new_grid = grid.merged(new_max_multiplicity)
    merged_mig = np.asarray(P @ mig @ P.T, dtype=np.float64)
    merged_truth = np.asarray(P @ truth, dtype=np.float64)
    merged_resp, merged_eff = build_response_matrix(merged_mig, merged_truth)

    merged_vecs: Dict[str, np.ndarray[Any, Any]] = {}
    if vectors is not None:
        for name, vec in vectors.items():
            v_arr = np.asarray(vec, dtype=np.float64).ravel()
            if v_arr.size != grid.n_cells:
                raise ValueError(f"vectors[{name!r}] length {v_arr.size} != {grid.n_cells}.")
            merged_vecs[str(name)] = np.asarray(P @ v_arr, dtype=np.float64)

    merged_covs: Dict[str, np.ndarray[Any, Any]] = {}
    if covariances is not None:
        for name, cov_m in covariances.items():
            c_arr = np.asarray(cov_m, dtype=np.float64)
            if c_arr.shape != (grid.n_cells, grid.n_cells):
                raise ValueError(
                    f"covariances[{name!r}] shape {c_arr.shape} != ({grid.n_cells}, {grid.n_cells})."
                )
            proj_c = P @ c_arr @ P.T
            merged_covs[str(name)] = np.asarray(0.5 * (proj_c + proj_c.T), dtype=np.float64)

    return {
        "grid": new_grid,
        "projection_matrix": P,
        "migration_counts": merged_mig,
        "truth_counts": merged_truth,
        "response_matrix": merged_resp,
        "efficiency": merged_eff,
        "diagonal_fraction": _response_diagonal_fraction(merged_resp),
        "vectors": merged_vecs,
        "covariances": merged_covs,
    }


def diagnose_response_stability(
    response_matrix: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    grid: MultiplicityGridSpec,
    *,
    min_diagonal_fraction: float = 0.40,
    max_condition_number: float = 1e4,
) -> Dict[str, Any]:
    """Diagnose 24x24 (or 18x18) response diagonal fractions and condition number to decide if ``N>=3`` survives."""
    R = np.asarray(response_matrix, dtype=np.float64)
    if R.shape != (grid.n_cells, grid.n_cells):
        raise ValueError(
            f"response_matrix shape {R.shape} does not match grid ({grid.n_cells}, {grid.n_cells})."
        )
    diag = _response_diagonal_fraction(R)
    diag_2d = diag.reshape((grid.n_mult_bins, grid.n_kin_bins))
    svals = np.linalg.svd(R, compute_uv=False)
    cond = float(svals[0] / svals[-1]) if (len(svals) > 0 and float(svals[-1]) > 1e-15) else math.inf

    by_mult: Dict[str, Dict[str, Any]] = {}
    for m_idx, lbl in enumerate(grid.multiplicity_labels):
        row_diag = diag_2d[m_idx]
        min_d = float(np.min(row_diag))
        mean_d = float(np.mean(row_diag))
        by_mult[lbl] = {
            "min_diagonal_fraction": min_d,
            "mean_diagonal_fraction": mean_d,
            "cell_diagonal_fractions": [float(v) for v in row_diag.tolist()],
            "passes_threshold": bool(min_d >= float(min_diagonal_fraction)),
        }

    highest_lbl = grid.multiplicity_labels[-1]
    highest_ok = bool(by_mult[highest_lbl]["passes_threshold"])
    min_global = float(np.min(diag))
    cond_ok = bool(math.isfinite(cond) and cond <= float(max_condition_number))
    overall_ok = bool(min_global >= float(min_diagonal_fraction) and cond_ok)

    return {
        "n_cells": grid.n_cells,
        "max_multiplicity": grid.max_multiplicity,
        "min_diagonal_fraction": min_global,
        "mean_diagonal_fraction": float(np.mean(diag)),
        "condition_number": cond if math.isfinite(cond) else None,
        "threshold_diagonal_fraction": float(min_diagonal_fraction),
        "threshold_condition_number": float(max_condition_number),
        "by_multiplicity": by_mult,
        "highest_multiplicity_label": highest_lbl,
        "highest_multiplicity_stable": highest_ok,
        "condition_number_stable": cond_ok,
        "overall_stable": overall_ok,
        "recommend_merge_highest": bool(
            (not highest_ok or not cond_ok) and grid.max_multiplicity >= 3
        ),
    }


def split_events_half_closure(
    reco_cells: Union[Sequence[int], np.ndarray[Any, Any]],
    true_cells: Union[Sequence[int], np.ndarray[Any, Any]],
    *,
    n_cells: int,
    weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    seed: int = 42,
) -> Dict[str, np.ndarray[Any, Any]]:
    """Split simulated signal events deterministically into two statistically independent halves (Half A / Half B).

    Events with ``true_cells >= 0`` contribute to truth counts; events with both
    ``true_cells >= 0`` and ``reco_cells >= 0`` populate the migration matrix.
    """
    rc = np.asarray(reco_cells, dtype=np.int64).ravel()
    tc = np.asarray(true_cells, dtype=np.int64).ravel()
    n_ev = int(tc.size)
    if rc.size != n_ev or n_ev < 2:
        raise ValueError("reco_cells and true_cells must have matching lengths >= 2.")
    if isinstance(n_cells, bool) or int(n_cells) < 1:
        raise ValueError(f"n_cells must be >= 1, got {n_cells!r}.")
    nc = int(n_cells)

    w = (
        np.ones(n_ev, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel()
    )
    if w.size != n_ev or not bool(np.isfinite(w).all()):
        raise ValueError("weights must be finite and match event count.")

    rng = np.random.RandomState(int(seed))
    perm = rng.permutation(n_ev)
    mid = n_ev // 2
    idx_a = perm[:mid]
    idx_b = perm[mid:]

    def _accum(
        indices: np.ndarray[Any, Any],
    ) -> Tuple[
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
        np.ndarray[Any, Any],
    ]:
        mig = np.zeros((nc, nc), dtype=np.float64)
        mig_sumw2 = np.zeros((nc, nc), dtype=np.float64)
        truth = np.zeros(nc, dtype=np.float64)
        truth_sumw2 = np.zeros(nc, dtype=np.float64)
        reco_sumw2 = np.zeros(nc, dtype=np.float64)
        t_sub = tc[indices]
        r_sub = rc[indices]
        w_sub = w[indices]
        valid_t = (t_sub >= 0) & (t_sub < nc)
        if bool(np.any(valid_t)):
            tv = t_sub[valid_t]
            wv_t = w_sub[valid_t]
            np.add.at(truth, tv, wv_t)
            np.add.at(truth_sumw2, tv, wv_t * wv_t)
        valid_rt = valid_t & (r_sub >= 0) & (r_sub < nc)
        if bool(np.any(valid_rt)):
            r_v = r_sub[valid_rt]
            t_v = t_sub[valid_rt]
            w_v = w_sub[valid_rt]
            w2_v = w_v * w_v
            np.add.at(mig, (r_v, t_v), w_v)
            np.add.at(mig_sumw2, (r_v, t_v), w2_v)
            np.add.at(reco_sumw2, r_v, w2_v)
        return mig, mig_sumw2, truth, truth_sumw2, reco_sumw2

    mig_a, mig_a_sumw2, truth_a, truth_a_sumw2, _ = _accum(idx_a)
    mig_b, mig_b_sumw2, truth_b, truth_b_sumw2, reco_b_sumw2 = _accum(idx_b)
    reco_b = np.sum(mig_b, axis=1)
    return {
        "mig_half_a": mig_a,
        "mig_half_a_sumw2": mig_a_sumw2,
        "truth_half_a": truth_a,
        "truth_half_a_sumw2": truth_a_sumw2,
        "mig_half_b": mig_b,
        "mig_half_b_sumw2": mig_b_sumw2,
        "truth_half_b": truth_b,
        "truth_half_b_sumw2": truth_b_sumw2,
        "reco_half_b": np.asarray(reco_b, dtype=np.float64),
        "reco_half_b_cov": np.diag(reco_b_sumw2),
    }


def _split_half_closure_covariance(
    jacobian: np.ndarray[Any, Any],
    response_a: np.ndarray[Any, Any],
    truth_a: np.ndarray[Any, Any],
    mig_b: np.ndarray[Any, Any],
    truth_b: np.ndarray[Any, Any],
    *,
    truth_a_sumw2: Optional[np.ndarray[Any, Any]] = None,
    mig_b_sumw2: Optional[np.ndarray[Any, Any]] = None,
    truth_b_sumw2: Optional[np.ndarray[Any, Any]] = None,
) -> np.ndarray[Any, Any]:
    """Exact PSD covariance of split-half residual ``delta = U_A reco_B - truth_B``.

    Combines:
    1. Half B variance including reco-truth overlap (events reconstructed in ``mig_b[r, t]``
       contribute ``J[:, r] - e_t``; missed events contribute ``-e_t``).
    2. Half A finite-MC response variance (multinomial variance per truth column mapped
       through ``J``), yielding calibrated ``E[chi^2 / dof] == 1`` across all efficiencies.
    """
    n_true, n_reco = jacobian.shape
    w2_mig = np.maximum(mig_b if mig_b_sumw2 is None else mig_b_sumw2, 0.0)
    w2_truth_b = np.maximum(truth_b if truth_b_sumw2 is None else truth_b_sumw2, 0.0)
    w2_missed_b = np.maximum(w2_truth_b - np.sum(w2_mig, axis=0), 0.0)

    w2_reco = np.sum(w2_mig, axis=1)
    w2_rec_truth = np.sum(w2_mig, axis=0)
    cov_b = (
        (jacobian * w2_reco[None, :]) @ jacobian.T
        - jacobian @ w2_mig
        - w2_mig.T @ jacobian.T
        + np.diag(w2_rec_truth + w2_missed_b)
    )

    w2_ta = np.maximum(truth_a if truth_a_sumw2 is None else truth_a_sumw2, 0.0)
    cov_reco_a = np.zeros((n_reco, n_reco), dtype=np.float64)
    for t in range(n_true):
        ta_t = float(truth_a[t])
        tb_t = float(truth_b[t])
        if ta_t > 0.0 and tb_t > 0.0 and float(w2_ta[t]) > 0.0:
            scale_t = (tb_t * tb_t) * (float(w2_ta[t]) / (ta_t * ta_t))
            col = np.clip(response_a[:, t], 0.0, 1.0)
            col_sum = float(np.sum(col))
            if col_sum > 1.0:
                col = col / col_sum
            cov_reco_a += scale_t * (np.diag(col) - np.outer(col, col))
    cov_a = jacobian @ cov_reco_a @ jacobian.T

    total = 0.5 * ((cov_b + cov_a) + (cov_b + cov_a).T)
    return np.asarray(total, dtype=np.float64)


@dataclass(frozen=True)
class Gate2ClosureReport:
    """Automated Gate 2 fake-data unfolding closure verdict, diagnostics, and bias covariance."""

    passed: bool
    recommended_action: str
    recommended_iterations: int
    n_cells: int
    max_multiplicity: Optional[int]
    stability_diagnostics: Dict[str, Any]
    split_half_result: Optional[Dict[str, Any]]
    alternate_model_results: Dict[str, Dict[str, Any]]
    iteration_scan: List[Dict[str, Any]]
    unfolding_bias_covariance: np.ndarray[Any, Any]
    unfolding_fractional_bias_covariance: np.ndarray[Any, Any]
    merged_report: Optional["Gate2ClosureReport"] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "recommended_action": self.recommended_action,
            "recommended_iterations": int(self.recommended_iterations),
            "n_cells": int(self.n_cells),
            "max_multiplicity": int(self.max_multiplicity) if self.max_multiplicity is not None else None,
            "stability_diagnostics": self.stability_diagnostics,
            "split_half_result": self.split_half_result,
            "alternate_model_results": self.alternate_model_results,
            "iteration_scan": self.iteration_scan,
            "unfolding_bias_std": [
                float(v) for v in np.sqrt(np.maximum(np.diag(self.unfolding_bias_covariance), 0.0)).tolist()
            ],
            "unfolding_fractional_bias_std": [
                float(v)
                for v in np.sqrt(np.maximum(np.diag(self.unfolding_fractional_bias_covariance), 0.0)).tolist()
            ],
            "merged_report": self.merged_report.to_dict() if self.merged_report is not None else None,
        }


def run_gate2_closure_suite(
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
    grid: Optional[MultiplicityGridSpec] = None,
    iteration_candidates: Sequence[int] = (2, 3, 4, 6, 8),
    min_diagonal_fraction: float = 0.40,
    max_condition_number: float = 1e4,
    max_bias_to_syst: float = 1.0,
    split_half_max_reduced_chi2: float = 2.0,
    auto_evaluate_merge: bool = True,
    seed: int = 42,
) -> Gate2ClosureReport:
    """Automate Gate 2 fake-data unfolding closure (independent split halves + reweighted alternate models).

    Evaluates:
    1. Response diagonal fractions & condition number (testing whether ``N>=3`` survives).
    2. Regularization iteration scan over ``iteration_candidates``.
    3. Independent split-half closure (Half A builds ``R_A`` & prior; Half B is unfolded).
    4. Alternate-model reweighted closure (unfolding shifted physics models with nominal ``R``)
       to verify unfolding bias remains below the systematic uncertainty envelope.
    5. Automatic evaluation of merging ``N>=3`` into ``N>=2`` (24 -> 18 cells) or falling
       back to folded spectrum + public response matrix if the full grid fails Gate 2.
    """
    mig = np.asarray(migration_counts, dtype=np.float64)
    truth = np.asarray(truth_counts, dtype=np.float64).ravel()
    R, _eff = build_response_matrix(mig, truth)
    n_cells = int(truth.size)

    iters_list = sorted({max(1, int(k)) for k in iteration_candidates})
    if not iters_list:
        iters_list = [4]

    syst_arr: Optional[np.ndarray[Any, Any]] = None
    if syst_errors is not None:
        syst_arr = np.asarray(syst_errors, dtype=np.float64).ravel()
        if syst_arr.size != n_cells or bool(np.any(syst_arr < 0.0)) or not bool(np.isfinite(syst_arr).all()):
            raise ValueError(f"syst_errors must be finite non-negative of length {n_cells}.")

    if grid is not None:
        if grid.n_cells != n_cells:
            raise ValueError(f"grid.n_cells ({grid.n_cells}) does not match truth length ({n_cells}).")
        stab = diagnose_response_stability(
            R,
            grid,
            min_diagonal_fraction=min_diagonal_fraction,
            max_condition_number=max_condition_number,
        )
    else:
        diag = _response_diagonal_fraction(R)
        svals = np.linalg.svd(R, compute_uv=False)
        cond = float(svals[0] / svals[-1]) if (len(svals) > 0 and float(svals[-1]) > 1e-15) else math.inf
        min_d = float(np.min(diag))
        cond_ok = bool(math.isfinite(cond) and cond <= float(max_condition_number))
        stab = {
            "n_cells": n_cells,
            "max_multiplicity": None,
            "min_diagonal_fraction": min_d,
            "mean_diagonal_fraction": float(np.mean(diag)),
            "condition_number": cond if math.isfinite(cond) else None,
            "threshold_diagonal_fraction": float(min_diagonal_fraction),
            "threshold_condition_number": float(max_condition_number),
            "overall_stable": bool(min_d >= float(min_diagonal_fraction) and cond_ok),
            "highest_multiplicity_stable": bool(min_d >= float(min_diagonal_fraction)),
            "condition_number_stable": cond_ok,
            "recommend_merge_highest": False,
        }

    # Prepare independent split-half matrices (+ optional exact sumw2 from event_split)
    half_tuple: Optional[
        Tuple[
            np.ndarray[Any, Any],
            np.ndarray[Any, Any],
            np.ndarray[Any, Any],
            np.ndarray[Any, Any],
            Optional[np.ndarray[Any, Any]],
            Optional[np.ndarray[Any, Any]],
            Optional[np.ndarray[Any, Any]],
            Optional[np.ndarray[Any, Any]],
        ]
    ] = None
    if split_half is not None:
        ma = np.asarray(split_half[0], dtype=np.float64)
        ta = np.asarray(split_half[1], dtype=np.float64).ravel()
        mb = np.asarray(split_half[2], dtype=np.float64)
        tb = np.asarray(split_half[3], dtype=np.float64).ravel()
        rcov_b = (
            np.asarray(split_half_reco_cov, dtype=np.float64)
            if split_half_reco_cov is not None
            else None
        )
        half_tuple = (ma, ta, mb, tb, rcov_b, None, None, None)
    elif event_split is not None:
        es = split_events_half_closure(
            event_split[0],
            event_split[1],
            n_cells=n_cells,
            weights=event_split[2],
            seed=seed,
        )
        half_tuple = (
            es["mig_half_a"],
            es["truth_half_a"],
            es["mig_half_b"],
            es["truth_half_b"],
            es["reco_half_b_cov"],
            es["truth_half_a_sumw2"],
            es["mig_half_b_sumw2"],
            es["truth_half_b_sumw2"],
        )

    alt_norm: Dict[str, Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {}
    if alternate_models is not None:
        for m_name, (a_truth, a_reco) in alternate_models.items():
            at = np.asarray(a_truth, dtype=np.float64).ravel()
            ar = np.asarray(a_reco, dtype=np.float64).ravel()
            if at.size != n_cells or ar.size != n_cells:
                raise ValueError(
                    f"alternate_models[{m_name!r}] arrays must have length {n_cells}, got {at.size} and {ar.size}."
                )
            alt_norm[str(m_name)] = (at, ar)

    # Scan candidate iteration counts to select optimal regularization point
    scan_records: List[Dict[str, Any]] = []
    best_iters = iters_list[0]
    best_score = math.inf

    R_half_a: Optional[np.ndarray[Any, Any]] = None
    if half_tuple is not None:
        R_half_a, _ = build_response_matrix(half_tuple[0], half_tuple[1])

    def _compute_split_half_chi2(
        dag_obj: UnfoldingResult,
        ta_v: np.ndarray[Any, Any],
        mb_v: np.ndarray[Any, Any],
        tb_v: np.ndarray[Any, Any],
        rcov_override: Optional[np.ndarray[Any, Any]],
        ta_w2: Optional[np.ndarray[Any, Any]],
        mb_w2: Optional[np.ndarray[Any, Any]],
        tb_w2: Optional[np.ndarray[Any, Any]],
    ) -> Optional[Dict[str, Any]]:
        assert R_half_a is not None
        # When caller passes an explicit custom split_half_reco_cov (without event_split), honor it directly;
        # otherwise use the exact calibrated PSD split-half covariance Cov_B + Cov_A.
        if rcov_override is not None and ta_w2 is None:
            cov_use = dag_obj.covariance
        elif dag_obj.jacobian is not None:
            cov_use = _split_half_closure_covariance(
                dag_obj.jacobian,
                R_half_a,
                ta_v,
                mb_v,
                tb_v,
                truth_a_sumw2=ta_w2,
                mig_b_sumw2=mb_w2,
                truth_b_sumw2=tb_w2,
            )
        else:
            cov_use = dag_obj.covariance

        if cov_use is not None and float(np.max(np.abs(cov_use))) > 0.0:
            return covariance_chi2(tb_v, dag_obj.unfolded, cov_use, shape_only=False)
        if bool(np.allclose(tb_v, dag_obj.unfolded, rtol=1e-9, atol=1e-9)):
            return {
                "chi2": 0.0,
                "dof": int(len(tb_v)),
                "reduced_chi2": 0.0,
                "p_value": 1.0,
                "shape_only": False,
            }
        if dag_obj.covariance is not None and float(np.max(np.abs(dag_obj.covariance))) > 0.0:
            return covariance_chi2(tb_v, dag_obj.unfolded, dag_obj.covariance, shape_only=False)
        return None

    for n_it in iters_list:
        worst_alt_ratio = 0.0
        worst_alt_rel = 0.0
        for _m_name, (at, ar) in alt_norm.items():
            dag_a = unfold_dagostini(ar, R, truth_prior=truth, n_iterations=n_it)
            bias_a = np.abs(dag_a.unfolded - at)
            rel_a = float(np.max(bias_a / np.where(np.abs(at) > 0.0, np.abs(at), 1.0)))
            worst_alt_rel = max(worst_alt_rel, rel_a)
            if syst_arr is not None:
                rat_vec = np.where(
                    syst_arr > 0.0,
                    bias_a / np.where(syst_arr > 0.0, syst_arr, 1.0),
                    np.where(bias_a <= 1e-12, 0.0, np.inf),
                )
                rat_a = float(np.max(rat_vec))
                worst_alt_ratio = max(worst_alt_ratio, rat_a)

        sh_red_chi2: Optional[float] = None
        if half_tuple is not None and R_half_a is not None:
            _ma, ta, mb, tb, rcov_b, ta_w2, mb_w2, tb_w2 = half_tuple
            reco_b = np.sum(mb, axis=1)
            dag_sh = unfold_dagostini(
                reco_b,
                R_half_a,
                truth_prior=ta,
                n_iterations=n_it,
                measured_cov=rcov_b,
            )
            sh_c2 = _compute_split_half_chi2(dag_sh, ta, mb, tb, rcov_b, ta_w2, mb_w2, tb_w2)
            if sh_c2 is not None and sh_c2.get("reduced_chi2") is not None:
                sh_red_chi2 = float(sh_c2["reduced_chi2"])
            else:
                sh_red_chi2 = 0.0

        # Objective balances bias minimization with split-half chi^2 stability
        if alt_norm:
            bias_term = worst_alt_ratio if syst_arr is not None else worst_alt_rel
            chi2_penalty = (
                0.05 * abs(sh_red_chi2 - 1.0)
                if sh_red_chi2 is not None and math.isfinite(sh_red_chi2)
                else 0.0
            )
            score = bias_term + chi2_penalty
        elif sh_red_chi2 is not None:
            score = abs(sh_red_chi2 - 1.0)
        else:
            score = float(n_it)

        scan_records.append(
            {
                "n_iterations": int(n_it),
                "worst_alt_rel_bias": float(worst_alt_rel) if alt_norm else None,
                "worst_alt_bias_to_syst": (
                    float(worst_alt_ratio)
                    if (alt_norm and syst_arr is not None and math.isfinite(worst_alt_ratio))
                    else None
                ),
                "split_half_reduced_chi2": sh_red_chi2,
                "selection_score": float(score) if math.isfinite(score) else None,
            }
        )
        if score < best_score:
            best_score = score
            best_iters = n_it

    # Final detailed evaluation at best_iters
    split_half_res: Optional[Dict[str, Any]] = None
    split_half_ok = True
    if half_tuple is not None and R_half_a is not None:
        _ma, ta, mb, tb, rcov_b, ta_w2, mb_w2, tb_w2 = half_tuple
        reco_b = np.sum(mb, axis=1)
        dag_sh_best = unfold_dagostini(
            reco_b,
            R_half_a,
            truth_prior=ta,
            n_iterations=best_iters,
            measured_cov=rcov_b,
        )
        split_half_res = run_unfolding_closure_test(
            tb,
            R_half_a,
            reco_b,
            truth_prior=ta,
            n_iterations=best_iters,
            measured_cov=rcov_b,
            syst_errors=syst_arr,
            n_mult_bins=grid.n_mult_bins if grid is not None else None,
            n_kin_bins=grid.n_kin_bins if grid is not None else None,
        )
        cal_chi2 = _compute_split_half_chi2(dag_sh_best, ta, mb, tb, rcov_b, ta_w2, mb_w2, tb_w2)
        if cal_chi2 is not None:
            split_half_res["chi2_closure_reco_only"] = split_half_res.get("chi2_closure")
            split_half_res["chi2_closure"] = cal_chi2
        sh_chi2 = split_half_res.get("chi2_closure")
        if isinstance(sh_chi2, dict) and sh_chi2.get("reduced_chi2") is not None:
            split_half_ok = bool(float(sh_chi2["reduced_chi2"]) <= float(split_half_max_reduced_chi2))
        split_half_res["passes_split_half_gate"] = split_half_ok

    alt_results: Dict[str, Dict[str, Any]] = {}
    alt_ok = True
    bias_vectors: List[np.ndarray[Any, Any]] = []
    rel_bias_vectors: List[np.ndarray[Any, Any]] = []
    for m_name, (at, ar) in alt_norm.items():
        res_m = run_unfolding_closure_test(
            at,
            R,
            ar,
            truth_prior=truth,
            n_iterations=best_iters,
            syst_errors=syst_arr,
            n_mult_bins=grid.n_mult_bins if grid is not None else None,
            n_kin_bins=grid.n_kin_bins if grid is not None else None,
        )
        dag_m = unfold_dagostini(ar, R, truth_prior=truth, n_iterations=best_iters)
        bias_vec = np.asarray(dag_m.unfolded - at, dtype=np.float64)
        bias_vectors.append(bias_vec)
        safe_at = np.where(np.abs(at) > 0.0, at, 1.0)
        rel_bias_vec = np.asarray(np.where(np.abs(at) > 0.0, bias_vec / safe_at, 0.0), dtype=np.float64)
        rel_bias_vectors.append(rel_bias_vec)
        if syst_arr is not None:
            raw_ratio = res_m["max_bias_to_syst_ratio"]
            m_pass = bool(raw_ratio is not None and float(raw_ratio) <= float(max_bias_to_syst))
        else:
            m_pass = bool(float(res_m["max_rel_bias_dagostini"]) <= 0.10)
        res_m["passes_model_gate"] = m_pass
        alt_results[m_name] = res_m
        if not m_pass:
            alt_ok = False

    if bias_vectors:
        b_mat = np.vstack(bias_vectors)
        bias_cov = np.asarray((b_mat.T @ b_mat) / float(len(bias_vectors)), dtype=np.float64)
        bias_cov = np.asarray(0.5 * (bias_cov + bias_cov.T), dtype=np.float64)
        rb_mat = np.vstack(rel_bias_vectors)
        frac_bias_cov = np.asarray((rb_mat.T @ rb_mat) / float(len(rel_bias_vectors)), dtype=np.float64)
        frac_bias_cov = np.asarray(0.5 * (frac_bias_cov + frac_bias_cov.T), dtype=np.float64)
    else:
        bias_cov = np.zeros((n_cells, n_cells), dtype=np.float64)
        frac_bias_cov = np.zeros((n_cells, n_cells), dtype=np.float64)

    stability_ok = bool(stab["overall_stable"])
    passed_full = bool(stability_ok and split_half_ok and alt_ok)

    merged_rep: Optional[Gate2ClosureReport] = None
    if passed_full:
        recommended_action = "proceed_full_grid"
    else:
        recommended_action = "fallback_folded_spectrum_with_public_response"
        if auto_evaluate_merge and grid is not None and grid.max_multiplicity >= 3:
            new_max = grid.max_multiplicity - 1
            P = grid.merge_projection_matrix(new_max)
            merged_nom = merge_multiplicity_bins(mig, truth, grid, new_max_multiplicity=new_max)
            merged_grid: MultiplicityGridSpec = merged_nom["grid"]

            merged_sh: Optional[
                Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]
            ] = None
            merged_sh_cov: Optional[np.ndarray[Any, Any]] = None
            merged_ev_split: Optional[
                Tuple[
                    np.ndarray[Any, Any],
                    np.ndarray[Any, Any],
                    Optional[Union[Sequence[float], np.ndarray[Any, Any]]],
                ]
            ] = None
            if event_split is not None and split_half is None:
                cell_map = np.asarray(np.argmax(P, axis=0), dtype=np.int64)
                rc_orig = np.asarray(event_split[0], dtype=np.int64).ravel()
                tc_orig = np.asarray(event_split[1], dtype=np.int64).ravel()
                rc_m = np.where((rc_orig >= 0) & (rc_orig < n_cells), cell_map[np.clip(rc_orig, 0, n_cells - 1)], -1)
                tc_m = np.where((tc_orig >= 0) & (tc_orig < n_cells), cell_map[np.clip(tc_orig, 0, n_cells - 1)], -1)
                merged_ev_split = (rc_m, tc_m, event_split[2])
            elif half_tuple is not None:
                ma, ta, mb, tb, rcov_b, _ta_w2, _mb_w2, _tb_w2 = half_tuple
                merged_sh = (
                    np.asarray(P @ ma @ P.T, dtype=np.float64),
                    np.asarray(P @ ta, dtype=np.float64),
                    np.asarray(P @ mb @ P.T, dtype=np.float64),
                    np.asarray(P @ tb, dtype=np.float64),
                )
                if rcov_b is not None:
                    mc_b = P @ rcov_b @ P.T
                    merged_sh_cov = np.asarray(0.5 * (mc_b + mc_b.T), dtype=np.float64)

            merged_alts: Dict[str, Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]] = {
                m_name: (np.asarray(P @ at, dtype=np.float64), np.asarray(P @ ar, dtype=np.float64))
                for m_name, (at, ar) in alt_norm.items()
            }
            merged_syst: Optional[np.ndarray[Any, Any]] = None
            if syst_arr is not None:
                # Quadrature sum of per-cell systematic errors for merged bins (strict lower envelope)
                merged_syst = np.asarray(np.sqrt(P @ (syst_arr * syst_arr)), dtype=np.float64)

            merged_rep = run_gate2_closure_suite(
                merged_nom["migration_counts"],
                merged_nom["truth_counts"],
                split_half=merged_sh,
                split_half_reco_cov=merged_sh_cov,
                event_split=merged_ev_split,
                alternate_models=merged_alts if merged_alts else None,
                syst_errors=merged_syst,
                grid=merged_grid,
                iteration_candidates=iters_list,
                min_diagonal_fraction=min_diagonal_fraction,
                max_condition_number=max_condition_number,
                max_bias_to_syst=max_bias_to_syst,
                split_half_max_reduced_chi2=split_half_max_reduced_chi2,
                auto_evaluate_merge=False,
                seed=seed,
            )
            if merged_rep.passed:
                recommended_action = "merge_highest_multiplicity"

    return Gate2ClosureReport(
        passed=passed_full,
        recommended_action=recommended_action,
        recommended_iterations=int(best_iters),
        n_cells=n_cells,
        max_multiplicity=grid.max_multiplicity if grid is not None else None,
        stability_diagnostics=stab,
        split_half_result=split_half_res,
        alternate_model_results=alt_results,
        iteration_scan=scan_records,
        unfolding_bias_covariance=bias_cov,
        unfolding_fractional_bias_covariance=frac_bias_cov,
        merged_report=merged_rep,
    )
