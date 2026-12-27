"""2D HEP Cross-Section Unfolding, Full-Covariance Chi-Squared & Multiplicity Sum-Rule Gates.

Implements the statistical methodology used in neutrino scattering cross-section
measurements (e.g., MINERvA multi-differential proton/charged-hadron multiplicity
and kinematic spectra):
- Iterative D'Agostini (Bayesian) unfolding with exact multi-iteration Jacobian
  covariance propagation (`unfold_dagostini`).
- Unregularized matrix-inversion unfolding cross-check with condition-number
  diagnostics (`unfold_matrix_inversion`).
- Differential cross-section extraction `d sigma / dx = U(D - B) / (eps * Phi * T * dx)`
  with full covariance scaling (`extract_differential_cross_section`).
- Full-covariance absolute and Peelle-free shape-only chi-squared model comparison
  (`covariance_chi2`).
- Multiplicity-to-inclusive conservation sum-rule verification and fake-data
  unfolding closure tests (`check_multiplicity_sum_rule`, `run_unfolding_closure_test`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats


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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "unfolded": [float(v) for v in self.unfolded.ravel()],
            "std": [float(v) for v in self.std.ravel()] if self.std is not None else None,
            "n_iterations": int(self.n_iterations),
            "condition_number": float(self.condition_number) if math.isfinite(self.condition_number) else None,
            "diagonal_fraction": [float(v) for v in self.diagonal_fraction.ravel()],
        }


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
    )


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
        sum_d = float(np.sum(d))
        sum_m = float(np.sum(m))
        if not math.isfinite(sum_d) or sum_d == 0.0 or not math.isfinite(sum_m) or sum_m == 0.0:
            raise ValueError("Cannot compute shape-only chi^2 when sum(data) or sum(model) is zero.")
        p_d = d / sum_d
        p_m = m / sum_m
        # Scale-invariant Jacobian: normalize by sum_d first to avoid underflow at 1e-42 cm^2 scales
        J = np.eye(n, dtype=float) - np.outer(p_d, np.ones(n, dtype=float))
        cov_scaled = cov / (sum_d * sum_d)
        cov_shape = J @ cov_scaled @ J.T
        # Drop last redundant bin (sum p = 1) -> exact (n-1)x(n-1) non-singular shape space
        diff = (p_d - p_m)[:-1]
        cov_eff = cov_shape[:-1, :-1]
        dof = n - 1
    else:
        diff = d - m
        cov_eff = cov
        dof = n

    cov_eff = 0.5 * (cov_eff + cov_eff.T)
    # Rescale by max(|cov_eff|) before pinv so tiny physical units (e.g. 1e-84 cm^4) never underflow
    s_ref = float(np.max(np.abs(cov_eff)))
    if not math.isfinite(s_ref) or s_ref <= 0.0:
        raise ValueError("covariance matrix must contain finite non-zero entries.")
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
) -> Dict[str, Any]:
    """Run Gate 2 fake-data unfolding closure comparing D'Agostini vs unregularized inversion."""
    truth = np.asarray(true_signal, dtype=float).ravel()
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
    denom_t = np.where(np.abs(truth) > 0.0, np.abs(truth), 1.0)
    rel_bias_dag = np.abs(bias_dag) / denom_t
    dag_vs_inv_max_rel = float(np.max(np.abs(dag.unfolded - inv.unfolded) / denom_t))

    chi2_closure = (
        covariance_chi2(truth, dag.unfolded, dag.covariance, shape_only=False)
        if dag.covariance is not None
        else None
    )

    bias_within_syst: Optional[bool] = None
    max_bias_to_syst: Optional[float] = None
    if syst_errors is not None:
        syst = np.asarray(syst_errors, dtype=float).ravel()
        if len(syst) != len(truth):
            raise ValueError("syst_errors length must match true_signal length.")
        denom_s = np.where(syst > 0.0, syst, 1.0)
        ratios = np.abs(bias_dag) / denom_s
        max_bias_to_syst = float(np.max(ratios))
        bias_within_syst = bool(max_bias_to_syst <= 1.0)

    mult_diag_summary: Optional[Dict[str, float]] = None
    if n_mult_bins is not None and n_kin_bins is not None and n_mult_bins * n_kin_bins == len(truth):
        diag_2d = dag.diagonal_fraction.reshape((n_mult_bins, n_kin_bins))
        mult_diag_summary = {
            f"N_bin_{i}_mean_diag": float(np.mean(diag_2d[i])) for i in range(n_mult_bins)
        }

    return {
        "n_cells": int(len(truth)),
        "dagostini_iterations": int(n_iterations),
        "condition_number": float(dag.condition_number),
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
