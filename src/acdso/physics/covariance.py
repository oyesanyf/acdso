"""Full Multi-Universe Systematic Covariance, Shape-Only Covariance & Correlated Chi-Squared.

Implements the complete many-universe covariance formalism used in high-energy
physics and neutrino scattering cross-section analyses (e.g., MINERvA multi-differential
proton and charged-hadron multiplicity measurements across flux, muon-scale,
Birks/reinteraction, FSI, 2p2h, hadronization, and unfolding universes):

- Multi-universe systematic covariance:
  ``C_ab = (1 / (N_univ - ddof)) * sum_u (x_a^(u) - x_a^CV)(x_b^(u) - x_b^CV)``
- Lateral (+/-1 sigma or 1-sided) shift covariance preserving positive semi-definiteness.
- Area-normalized Peelle-free shape-only covariance (exact Jacobian and nonlinear
  universe-by-universe area normalization supporting unequal bin widths).
- Complete error-budget assembly (`build_total_covariance`) returning statistical,
  per-source systematic, total, fractional, correlation, and shape-only matrices.
- Scale-invariant full-covariance absolute & shape-only correlated ``chi^2``
  diagnostics (`correlated_chi2_summary`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats


def _finite_float_or_none(value: float) -> Optional[float]:
    f = float(value)
    return f if math.isfinite(f) else None


def _matrix_to_json(mat: np.ndarray[Any, Any]) -> List[List[Optional[float]]]:
    return [[_finite_float_or_none(float(v)) for v in row] for row in mat.tolist()]


def _vector_to_json(vec: np.ndarray[Any, Any]) -> List[Optional[float]]:
    return [_finite_float_or_none(float(v)) for v in vec.ravel().tolist()]


@dataclass(frozen=True)
class MultiUniverseCovarianceResult:
    """Complete statistical + multi-universe systematic covariance decomposition."""

    cv: np.ndarray[Any, Any]
    stat_cov: np.ndarray[Any, Any]
    syst_cov_by_source: Dict[str, np.ndarray[Any, Any]]
    total_syst_cov: np.ndarray[Any, Any]
    total_cov: np.ndarray[Any, Any]
    fractional_cov: np.ndarray[Any, Any]
    correlation_matrix: np.ndarray[Any, Any]
    shape_only_spectrum: np.ndarray[Any, Any]
    shape_only_cov: np.ndarray[Any, Any]
    stat_std: np.ndarray[Any, Any]
    syst_std: np.ndarray[Any, Any]
    total_std: np.ndarray[Any, Any]
    bin_widths: Optional[np.ndarray[Any, Any]]
    source_summary: Dict[str, Dict[str, float]]

    def to_dict(self, *, include_matrices: bool = True) -> Dict[str, Any]:
        """Serialize error budget and optional full covariance matrices to strict JSON."""
        out: Dict[str, Any] = {
            "n_bins": int(len(self.cv)),
            "cv": _vector_to_json(self.cv),
            "stat_std": _vector_to_json(self.stat_std),
            "syst_std": _vector_to_json(self.syst_std),
            "total_std": _vector_to_json(self.total_std),
            "shape_only_spectrum": _vector_to_json(self.shape_only_spectrum),
            "bin_widths": _vector_to_json(self.bin_widths) if self.bin_widths is not None else None,
            "sources": sorted(self.syst_cov_by_source.keys()),
            "source_summary": {
                str(src): {str(k): float(v) for k, v in metrics.items()}
                for src, metrics in self.source_summary.items()
            },
        }
        if include_matrices:
            out["stat_cov"] = _matrix_to_json(self.stat_cov)
            out["total_syst_cov"] = _matrix_to_json(self.total_syst_cov)
            out["total_cov"] = _matrix_to_json(self.total_cov)
            out["fractional_cov"] = _matrix_to_json(self.fractional_cov)
            out["correlation_matrix"] = _matrix_to_json(self.correlation_matrix)
            out["shape_only_cov"] = _matrix_to_json(self.shape_only_cov)
            out["syst_cov_by_source"] = {
                str(src): _matrix_to_json(mat) for src, mat in self.syst_cov_by_source.items()
            }
        return out


def multi_universe_covariance(
    cv: Union[Sequence[float], np.ndarray[Any, Any]],
    universes: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    ddof: int = 0,
) -> np.ndarray[Any, Any]:
    """Compute exact many-universe systematic covariance matrix.

    ``C_ab = (1 / (N_univ - ddof)) * sum_{u=1}^{N_univ} (x_a^(u) - x_a^CV)(x_b^(u) - x_b^CV)``.

    Parameters
    ----------
    cv:
        Central-value spectrum ``x^CV``, shape ``(n_bins,)``.
    universes:
        Shifted/reweighted universe spectra ``x^(u)``, shape ``(n_univ, n_bins)``.
    ddof:
        Delta degrees of freedom (defaults to ``0`` per MINERvA/PlotUtils convention).
    """
    cv_arr = np.asarray(cv, dtype=np.float64).ravel()
    univ_arr = np.asarray(universes, dtype=np.float64)
    if cv_arr.size == 0:
        raise ValueError("cv must be non-empty.")
    if univ_arr.ndim == 1:
        univ_arr = univ_arr.reshape(1, -1)
    if univ_arr.ndim != 2 or univ_arr.shape[1] != cv_arr.size:
        raise ValueError(
            f"universes shape {univ_arr.shape} must be (n_univ, {cv_arr.size}) matching cv."
        )
    if not bool(np.isfinite(cv_arr).all()) or not bool(np.isfinite(univ_arr).all()):
        raise ValueError("cv and universes must contain only finite values.")

    n_univ = int(univ_arr.shape[0])
    ddof_i = int(ddof)
    if n_univ < 1:
        raise ValueError("universes must contain at least 1 universe.")
    if ddof_i < 0 or ddof_i >= n_univ:
        raise ValueError(f"ddof={ddof_i} must satisfy 0 <= ddof < n_univ ({n_univ}).")

    diffs = univ_arr - cv_arr[None, :]
    cov = np.asarray((diffs.T @ diffs) / float(n_univ - ddof_i), dtype=np.float64)
    return np.asarray(0.5 * (cov + cov.T), dtype=np.float64)


def lateral_shift_covariance(
    cv: Union[Sequence[float], np.ndarray[Any, Any]],
    shifted_up: Union[Sequence[float], np.ndarray[Any, Any]],
    shifted_down: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    *,
    mode: str = "two_universe",
) -> np.ndarray[Any, Any]:
    """Compute systematic covariance from a 1-sided or +/-1 sigma lateral shift.

    Modes (when ``shifted_down`` is supplied):
    - ``"two_universe"`` (default, MINERvA PlotUtils convention):
      ``0.5 * [dx_up dx_up^T + dx_down dx_down^T]``.
    - ``"half_difference"``:
      ``delta = 0.5 * (shifted_up - shifted_down); delta delta^T``.
    Both modes are guaranteed symmetric positive semi-definite.
    """
    cv_arr = np.asarray(cv, dtype=np.float64).ravel()
    up_arr = np.asarray(shifted_up, dtype=np.float64).ravel()
    if cv_arr.size == 0 or up_arr.size != cv_arr.size:
        raise ValueError(
            f"shifted_up length ({up_arr.size}) must match non-empty cv length ({cv_arr.size})."
        )
    if not bool(np.isfinite(cv_arr).all()) or not bool(np.isfinite(up_arr).all()):
        raise ValueError("cv and shifted_up must contain only finite values.")

    if shifted_down is None:
        dx = up_arr - cv_arr
        cov = np.outer(dx, dx)
        return np.asarray(0.5 * (cov + cov.T), dtype=np.float64)

    dn_arr = np.asarray(shifted_down, dtype=np.float64).ravel()
    if dn_arr.size != cv_arr.size:
        raise ValueError(
            f"shifted_down length ({dn_arr.size}) must match cv length ({cv_arr.size})."
        )
    if not bool(np.isfinite(dn_arr).all()):
        raise ValueError("shifted_down must contain only finite values.")

    m_norm = str(mode).strip().lower()
    if m_norm == "two_universe":
        return multi_universe_covariance(cv_arr, np.vstack([up_arr, dn_arr]), ddof=0)
    if m_norm == "half_difference":
        delta = 0.5 * (up_arr - dn_arr)
        cov = np.outer(delta, delta)
        return np.asarray(0.5 * (cov + cov.T), dtype=np.float64)
    raise ValueError(
        f"Unsupported lateral shift mode {mode!r}; expected 'two_universe' or 'half_difference'."
    )


def covariance_to_correlation(
    covariance: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
) -> np.ndarray[Any, Any]:
    """Convert a covariance matrix to its Pearson correlation matrix in ``[-1, 1]``."""
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError(f"covariance must be a non-empty square 2D matrix, got {cov.shape}.")
    cov_sym = 0.5 * (cov + cov.T)
    diag = np.maximum(np.diag(cov_sym), 0.0)
    std = np.sqrt(diag)
    outer_std = np.outer(std, std)
    safe_outer = np.where(outer_std > 0.0, outer_std, 1.0)
    corr = np.where(outer_std > 0.0, cov_sym / safe_outer, 0.0)
    corr = np.asarray(np.clip(corr, -1.0, 1.0), dtype=np.float64)
    for idx in range(cov.shape[0]):
        if std[idx] > 0.0:
            corr[idx, idx] = 1.0
    return np.asarray(0.5 * (corr + corr.T), dtype=np.float64)


def compute_shape_only_covariance(
    cv: Union[Sequence[float], np.ndarray[Any, Any]],
    covariance: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    universes: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
    rescale_to_cv_area: bool = False,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Compute area-normalized (Peelle-free) shape spectrum and shape-only covariance matrix.

    For differential cross-section bins ``x_a`` with widths ``w_a`` (default ``w_a = 1``),
    the integrated area is ``A = sum_k w_k x_k`` and the normalized shape spectrum is
    ``s_a = x_a / A`` (satisfying ``sum_a w_a s_a = 1``).

    When ``universes`` is provided, each universe is area-normalized individually before
    taking the exact multi-universe covariance. Otherwise, exact first-order Jacobian
    propagation ``C^shape = J C J^T`` with ``J_ab = (delta_ab - s_a w_b) / A`` is used
    in a scale-invariant form safe at ``1e-42 cm^2`` neutrino cross-section magnitudes.

    Set ``rescale_to_cv_area=True`` to return ``(cv, A^2 * C^shape)`` in original
    cross-section units rather than unit-area normalized units.
    """
    cv_arr = np.asarray(cv, dtype=np.float64).ravel()
    cov_arr = np.asarray(covariance, dtype=np.float64)
    n = int(cv_arr.size)
    if n < 2:
        raise ValueError("Shape-only covariance requires at least 2 bins.")
    if cov_arr.shape != (n, n):
        raise ValueError(f"covariance shape {cov_arr.shape} must be ({n}, {n}).")
    if not bool(np.isfinite(cv_arr).all()) or not bool(np.isfinite(cov_arr).all()):
        raise ValueError("cv and covariance must contain only finite values.")

    if bin_widths is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(bin_widths, dtype=np.float64).ravel()
        if w.size != n or bool(np.any(w <= 0.0)) or not bool(np.isfinite(w).all()):
            raise ValueError("bin_widths must be finite, strictly positive, and match len(cv).")

    area = float(np.dot(w, cv_arr))
    if not math.isfinite(area) or area == 0.0:
        raise ValueError("Cannot compute area-normalized shape covariance when total area is zero.")
    shape_cv = np.asarray(cv_arr / area, dtype=np.float64)

    if universes is not None:
        univ_arr = np.asarray(universes, dtype=np.float64)
        if univ_arr.ndim == 1:
            univ_arr = univ_arr.reshape(1, -1)
        if univ_arr.ndim != 2 or univ_arr.shape[1] != n:
            raise ValueError(f"universes shape {univ_arr.shape} must be (n_univ, {n}).")
        areas_u = univ_arr @ w
        if bool(np.any(~np.isfinite(areas_u))) or bool(np.any(areas_u == 0.0)):
            raise ValueError("All systematic universes must have finite non-zero integrated area.")
        shape_univs = univ_arr / areas_u[:, None]
        shape_cov = multi_universe_covariance(shape_cv, shape_univs, ddof=0)
    else:
        # Divide twice by area instead of area**2 to avoid floating-point underflow at 1e-42 scales
        J0 = np.eye(n, dtype=np.float64) - np.outer(shape_cv, w)
        cov_sym = 0.5 * (cov_arr + cov_arr.T)
        cov_scaled = (cov_sym / area) / area
        shape_cov = np.asarray(J0 @ cov_scaled @ J0.T, dtype=np.float64)
        shape_cov = np.asarray(0.5 * (shape_cov + shape_cov.T), dtype=np.float64)

    if rescale_to_cv_area:
        rescaled_cov = np.asarray((shape_cov * area) * area, dtype=np.float64)
        rescaled_cov = np.asarray(0.5 * (rescaled_cov + rescaled_cov.T), dtype=np.float64)
        return cv_arr.copy(), rescaled_cov

    return shape_cv, shape_cov


def build_total_covariance(
    cv: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    stat_cov: Optional[Union[Sequence[Sequence[float]], np.ndarray[Any, Any]]] = None,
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
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    ddof: int = 0,
    lateral_mode: str = "two_universe",
) -> MultiUniverseCovarianceResult:
    """Assemble full statistical + multi-universe systematic covariance matrix and error budget.

    Accepts named many-universe systematic groups (e.g., ``flux``, ``fsi``, ``2p2h``,
    ``hadronization``, ``reinteraction``), named lateral +/-1 sigma shifts (e.g.,
    ``muon_scale``, ``birks``), and precomputed extra covariance matrices (e.g.,
    ``unfolding`` bias covariance).
    """
    cv_arr = np.asarray(cv, dtype=np.float64).ravel()
    n = int(cv_arr.size)
    if n == 0 or not bool(np.isfinite(cv_arr).all()):
        raise ValueError("cv must be a non-empty vector of finite values.")

    if stat_cov is None:
        stat_arr = np.zeros((n, n), dtype=np.float64)
    else:
        stat_arr = np.asarray(stat_cov, dtype=np.float64)
        if stat_arr.shape != (n, n) or not bool(np.isfinite(stat_arr).all()):
            raise ValueError(f"stat_cov must be a finite ({n}, {n}) matrix, got {stat_arr.shape}.")
        stat_arr = np.asarray(0.5 * (stat_arr + stat_arr.T), dtype=np.float64)

    syst_by_source: Dict[str, np.ndarray[Any, Any]] = {}

    if universe_groups is not None:
        for name, univs in universe_groups.items():
            key = str(name)
            syst_by_source[key] = multi_universe_covariance(cv_arr, univs, ddof=ddof)

    if lateral_shifts is not None:
        for name, shift_spec in lateral_shifts.items():
            key = str(name)
            raw_spec: Any = shift_spec
            if (
                isinstance(raw_spec, (tuple, list))
                and len(raw_spec) == 2
                and isinstance(raw_spec[0], (AbcSequence, np.ndarray))
                and not isinstance(raw_spec[0], (str, bytes))
                and isinstance(raw_spec[1], (AbcSequence, np.ndarray))
                and not isinstance(raw_spec[1], (str, bytes))
            ):
                cov_s = lateral_shift_covariance(
                    cv_arr,
                    np.asarray(raw_spec[0], dtype=np.float64),
                    np.asarray(raw_spec[1], dtype=np.float64),
                    mode=lateral_mode,
                )
            else:
                cov_s = lateral_shift_covariance(
                    cv_arr,
                    np.asarray(raw_spec, dtype=np.float64),
                    None,
                    mode=lateral_mode,
                )
            if key in syst_by_source:
                syst_by_source[key] = np.asarray(syst_by_source[key] + cov_s, dtype=np.float64)
            else:
                syst_by_source[key] = cov_s

    if extra_covariances is not None:
        for name, cov_raw in extra_covariances.items():
            key = str(name)
            cov_e = np.asarray(cov_raw, dtype=np.float64)
            if cov_e.shape != (n, n) or not bool(np.isfinite(cov_e).all()):
                raise ValueError(
                    f"extra_covariances[{key!r}] must be a finite ({n}, {n}) matrix, got {cov_e.shape}."
                )
            cov_e = np.asarray(0.5 * (cov_e + cov_e.T), dtype=np.float64)
            if key in syst_by_source:
                syst_by_source[key] = np.asarray(syst_by_source[key] + cov_e, dtype=np.float64)
            else:
                syst_by_source[key] = cov_e

    total_syst = np.zeros((n, n), dtype=np.float64)
    for mat in syst_by_source.values():
        total_syst = total_syst + mat
    total_syst = np.asarray(0.5 * (total_syst + total_syst.T), dtype=np.float64)

    total_cov = np.asarray(0.5 * ((stat_arr + total_syst) + (stat_arr + total_syst).T), dtype=np.float64)
    stat_std = np.asarray(np.sqrt(np.maximum(np.diag(stat_arr), 0.0)), dtype=np.float64)
    syst_std = np.asarray(np.sqrt(np.maximum(np.diag(total_syst), 0.0)), dtype=np.float64)
    total_std = np.asarray(np.sqrt(np.maximum(np.diag(total_cov), 0.0)), dtype=np.float64)

    # Fractional covariance C_ab / (cv_a * cv_b), scale-safe via sequential division
    nonzero_cv = np.abs(cv_arr) > 0.0
    safe_cv = np.where(nonzero_cv, cv_arr, 1.0)
    frac_cov = (total_cov / safe_cv[:, None]) / safe_cv[None, :]
    valid_mask = np.outer(nonzero_cv, nonzero_cv)
    frac_cov = np.asarray(np.where(valid_mask, frac_cov, 0.0), dtype=np.float64)
    frac_cov = np.asarray(0.5 * (frac_cov + frac_cov.T), dtype=np.float64)

    corr_mat = covariance_to_correlation(total_cov)

    widths_arr: Optional[np.ndarray[Any, Any]] = None
    if bin_widths is not None:
        widths_arr = np.asarray(bin_widths, dtype=np.float64).ravel()
        if widths_arr.size != n or bool(np.any(widths_arr <= 0.0)) or not bool(np.isfinite(widths_arr).all()):
            raise ValueError("bin_widths must be finite, strictly positive, and match len(cv).")

    if n >= 2 and float(np.dot(widths_arr if widths_arr is not None else np.ones(n, dtype=np.float64), cv_arr)) != 0.0:
        shape_spec, shape_cov = compute_shape_only_covariance(
            cv_arr, total_cov, bin_widths=widths_arr
        )
    else:
        shape_spec = cv_arr.copy()
        shape_cov = total_cov.copy()

    def _summarize_cov(mat: np.ndarray[Any, Any]) -> Dict[str, float]:
        std_v = np.sqrt(np.maximum(np.diag(mat), 0.0))
        if bool(np.any(nonzero_cv)):
            frac_v = std_v[nonzero_cv] / np.abs(cv_arr[nonzero_cv])
            rms_frac = float(np.sqrt(np.mean(frac_v * frac_v)))
            max_frac = float(np.max(frac_v))
        else:
            rms_frac = 0.0
            max_frac = 0.0
        return {
            "rms_frac_err": rms_frac,
            "max_frac_err": max_frac,
            "mean_abs_err": float(np.mean(std_v)),
            "trace": float(np.trace(mat)),
        }

    source_summary: Dict[str, Dict[str, float]] = {
        "stat": _summarize_cov(stat_arr),
        "total_syst": _summarize_cov(total_syst),
        "total": _summarize_cov(total_cov),
    }
    for src_name, src_mat in syst_by_source.items():
        source_summary[src_name] = _summarize_cov(src_mat)

    return MultiUniverseCovarianceResult(
        cv=cv_arr,
        stat_cov=stat_arr,
        syst_cov_by_source=syst_by_source,
        total_syst_cov=total_syst,
        total_cov=total_cov,
        fractional_cov=frac_cov,
        correlation_matrix=corr_mat,
        shape_only_spectrum=shape_spec,
        shape_only_cov=shape_cov,
        stat_std=stat_std,
        syst_std=syst_std,
        total_std=total_std,
        bin_widths=widths_arr,
        source_summary=source_summary,
    )


def correlated_chi2_summary(
    data: Union[Sequence[float], np.ndarray[Any, Any]],
    model: Union[Sequence[float], np.ndarray[Any, Any]],
    covariance: Union[Sequence[Sequence[float]], np.ndarray[Any, Any]],
    *,
    bin_widths: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    rcond: float = 1e-12,
) -> Dict[str, Any]:
    """Compute both absolute and Peelle-free shape-only correlated ``chi^2`` plus pull diagnostics."""
    d = np.asarray(data, dtype=np.float64).ravel()
    m = np.asarray(model, dtype=np.float64).ravel()
    cov = np.asarray(covariance, dtype=np.float64)
    n = int(d.size)
    if m.size != n or cov.shape != (n, n) or n == 0:
        raise ValueError(f"Incompatible shapes: data={d.shape}, model={m.shape}, cov={cov.shape}.")
    if not (bool(np.isfinite(d).all()) and bool(np.isfinite(m).all()) and bool(np.isfinite(cov).all())):
        raise ValueError("data, model, and covariance must contain only finite values.")

    cov_sym = 0.5 * (cov + cov.T)
    s_ref = float(np.max(np.abs(cov_sym)))
    if not math.isfinite(s_ref) or s_ref <= 0.0:
        raise ValueError("covariance matrix must contain finite non-zero entries.")

    # Absolute correlated chi^2 in rescaled space
    scale_root = math.sqrt(s_ref)
    diff_abs = (d - m) / scale_root
    cov_norm = cov_sym / s_ref
    cov_inv_norm = np.linalg.pinv(cov_norm, rcond=float(rcond))
    chi2_abs = float(max(0.0, float(diff_abs @ cov_inv_norm @ diff_abs)))
    dof_abs = int(n)
    abs_result: Dict[str, Any] = {
        "chi2": chi2_abs,
        "dof": dof_abs,
        "reduced_chi2": chi2_abs / float(max(1, dof_abs)),
        "p_value": float(stats.chi2.sf(chi2_abs, df=max(1, dof_abs))),
        "shape_only": False,
    }

    # Shape-only correlated chi^2 (Peelle-free area-normalized)
    shape_result: Optional[Dict[str, Any]] = None
    if n >= 2:
        w = (
            np.ones(n, dtype=np.float64)
            if bin_widths is None
            else np.asarray(bin_widths, dtype=np.float64).ravel()
        )
        if w.size != n or bool(np.any(w <= 0.0)) or not bool(np.isfinite(w).all()):
            raise ValueError("bin_widths must be finite, strictly positive, and match len(data).")
        area_d = float(np.dot(w, d))
        area_m = float(np.dot(w, m))
        if math.isfinite(area_d) and area_d != 0.0 and math.isfinite(area_m) and area_m != 0.0:
            s_d, cov_shape = compute_shape_only_covariance(d, cov_sym, bin_widths=w)
            s_m = m / area_m
            diff_sh = (s_d - s_m)[:-1]
            cov_sh_red = 0.5 * (cov_shape[:-1, :-1] + cov_shape[:-1, :-1].T)
            s_sh = float(np.max(np.abs(cov_sh_red)))
            base_shape_scale = float(np.max(np.abs((cov_sym / area_d) / area_d)))
            zero_tol = max(1e-12 * base_shape_scale, 0.0)
            dof_sh = int(n - 1)
            if math.isfinite(s_sh) and s_sh > zero_tol:
                sh_root = math.sqrt(s_sh)
                diff_sh_n = diff_sh / sh_root
                cov_sh_inv = np.linalg.pinv(cov_sh_red / s_sh, rcond=float(rcond))
                chi2_sh_val = float(max(0.0, float(diff_sh_n @ cov_sh_inv @ diff_sh_n)))
                shape_result = {
                    "chi2": chi2_sh_val,
                    "dof": dof_sh,
                    "reduced_chi2": chi2_sh_val / float(max(1, dof_sh)),
                    "p_value": float(stats.chi2.sf(chi2_sh_val, df=max(1, dof_sh))),
                    "shape_only": True,
                }
            elif bool(np.allclose(s_d, s_m, rtol=1e-12, atol=1e-12)):
                shape_result = {
                    "chi2": 0.0,
                    "dof": dof_sh,
                    "reduced_chi2": 0.0,
                    "p_value": 1.0,
                    "shape_only": True,
                    "zero_shape_variance": True,
                }
            else:
                shape_result = {
                    "chi2": None,
                    "dof": dof_sh,
                    "reduced_chi2": None,
                    "p_value": 0.0,
                    "shape_only": True,
                    "zero_shape_variance": True,
                }

    diag_std = np.sqrt(np.maximum(np.diag(cov_sym), 0.0))
    pulls = np.where(diag_std > 0.0, (d - m) / np.where(diag_std > 0.0, diag_std, 1.0), 0.0)
    eigvals = np.linalg.eigvalsh(cov_norm)
    min_eig = float(eigvals[0])
    max_eig = float(eigvals[-1])
    pos_eigs = eigvals[eigvals > float(rcond) * max(max_eig, 1e-15)]
    rank = int(pos_eigs.size)
    cond = float(max_eig / float(pos_eigs[0])) if pos_eigs.size > 0 else math.inf

    return {
        "n_bins": n,
        "absolute": abs_result,
        "shape_only": shape_result,
        "diagonal_pulls": [float(v) for v in pulls.tolist()],
        "max_abs_pull": float(np.max(np.abs(pulls))),
        "covariance_rank": rank,
        "covariance_condition_number": cond if math.isfinite(cond) else None,
        "covariance_min_rel_eigenvalue": min_eig,
        "is_psd": bool(min_eig >= -1e-10),
    }
