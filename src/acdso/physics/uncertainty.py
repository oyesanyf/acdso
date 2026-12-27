"""Measurement Uncertainty Propagation, Weighted Chi-Squared Diagnostics & Bayesian Posterior Regression.

Supports:
- First-order Taylor Jacobian error propagation (`sigma_y^2 = J Sigma_x J^T`)
  and Monte Carlo nonlinear uncertainty propagation (`propagate_uncertainty`).
- Rust-accelerated heteroscedastic chi-squared / reduced chi-squared / weighted
  R^2 evaluation (`weighted_chi2_metrics`).
- `ACDSOUncertaintyRegressor`: Weighted Least Squares + Orear/York Effective-Variance
  Errors-in-Variables (`y_err`, optional `X_err`) + Exact Conjugate Bayesian Linear/Polynomial
  Posterior returning predictive mean & calibrated total uncertainty `predict(X, return_std=True)`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from acdso._rust_accel import get_rust_core

if TYPE_CHECKING:
    class _SklearnRegressorBase:
        def get_params(self, deep: bool = True) -> Dict[str, Any]: ...
        def set_params(self, **params: Any) -> Any: ...
        def score(self, X: Any, y: Any, sample_weight: Optional[Any] = None) -> float: ...
else:
    from sklearn.base import BaseEstimator, RegressorMixin

    class _SklearnRegressorBase(BaseEstimator, RegressorMixin):
        pass


@dataclass(frozen=True)
class UncertaintyResult:
    """Propagated prediction mean, standard uncertainty, and confidence interval."""

    mean: np.ndarray[Any, Any]
    std: np.ndarray[Any, Any]
    ci_low: np.ndarray[Any, Any]
    ci_high: np.ndarray[Any, Any]
    method: str
    confidence_level: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": [float(v) for v in self.mean.ravel()],
            "std": [float(v) for v in self.std.ravel()],
            "ci_low": [float(v) for v in self.ci_low.ravel()],
            "ci_high": [float(v) for v in self.ci_high.ravel()],
            "method": self.method,
            "confidence_level": self.confidence_level,
            "lean_theorem_ref": "AcdsoFormal.Physics.quadrature_variance_nonneg",
        }


def weighted_chi2_metrics(
    y_true: Union[Sequence[float], np.ndarray[Any, Any]],
    y_pred: Union[Sequence[float], np.ndarray[Any, Any]],
    y_err: Union[Sequence[float], np.ndarray[Any, Any]],
    *,
    n_params: int = 1,
) -> Dict[str, Any]:
    """Compute heteroscedastic chi-squared, reduced chi-squared, weighted MSE, and weighted R^2."""
    yt = np.ascontiguousarray(y_true, dtype=np.float64).ravel()
    yp = np.ascontiguousarray(y_pred, dtype=np.float64).ravel()
    ye = np.ascontiguousarray(y_err, dtype=np.float64).ravel()

    rs = get_rust_core()
    if rs is not None and hasattr(rs, "weighted_chi2_stats"):
        raw = rs.weighted_chi2_stats(yt, yp, ye, int(n_params))
        out = {str(k): v for k, v in dict(raw).items()}
        out["backend"] = "rust"
        return out

    if not (len(yt) == len(yp) == len(ye)) or len(yt) == 0:
        raise ValueError("y_true, y_pred, and y_err must be non-empty arrays of identical length.")
    mask = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(ye) & (ye > 0.0)
    n_valid = int(np.sum(mask))
    if n_valid == 0:
        raise ValueError("No valid finite observations with strictly positive y_err.")
    inv_var = 1.0 / (ye[mask] ** 2)
    resid = yt[mask] - yp[mask]
    chi2 = float(np.sum((resid * resid) * inv_var))
    w_sum = float(np.sum(inv_var))
    y_bar_w = float(np.sum(inv_var * yt[mask]) / w_sum)
    wss_tot = float(np.sum(inv_var * ((yt[mask] - y_bar_w) ** 2)))
    dof = max(1, n_valid - int(n_params))
    weighted_r2 = 1.0 - (chi2 / wss_tot) if wss_tot > 1e-18 else (1.0 if chi2 <= 1e-18 else 0.0)
    return {
        "chi2": chi2,
        "dof": dof,
        "reduced_chi2": chi2 / float(dof),
        "weighted_mse": chi2 / w_sum,
        "weighted_r2": weighted_r2,
        "n_valid": n_valid,
        "backend": "python-fallback",
    }


def propagate_uncertainty(
    fn: Callable[[np.ndarray[Any, Any]], np.ndarray[Any, Any]],
    X: Union[pd.DataFrame, np.ndarray[Any, Any]],
    X_err: Union[pd.DataFrame, np.ndarray[Any, Any]],
    *,
    cov: Optional[np.ndarray[Any, Any]] = None,
    method: str = "taylor",
    n_samples: int = 2000,
    confidence_level: float = 0.95,
    rel_step: float = 1e-5,
    seed: int = 42,
) -> UncertaintyResult:
    """Propagate input measurement error bars `(X +/- X_err)` through any callable or fitted model."""
    X_arr = np.asarray(X, dtype=float)
    err_arr = np.asarray(X_err, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    if err_arr.ndim == 1:
        err_arr = err_arr.reshape(-1, 1)
    if X_arr.shape != err_arr.shape:
        raise ValueError(f"X shape {X_arr.shape} does not match X_err shape {err_arr.shape}.")
    if bool(np.any(err_arr < 0.0)) or not bool(np.isfinite(err_arr).all()):
        raise ValueError("X_err must contain finite non-negative standard deviations.")

    n_rows, n_cols = X_arr.shape
    m_norm = str(method).strip().lower()
    if m_norm not in ("taylor", "monte_carlo"):
        raise ValueError(f"Unsupported propagation method {method!r}; expected 'taylor' or 'monte_carlo'.")

    # Normal quantile z for symmetric Taylor CI
    alpha = 1.0 - float(confidence_level)
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    if m_norm == "taylor":
        y0 = np.asarray(fn(X_arr), dtype=float).ravel()
        J = np.zeros((n_rows, n_cols), dtype=float)
        for j in range(n_cols):
            h = np.maximum(rel_step * np.maximum(np.abs(X_arr[:, j]), 1.0), 1e-7)
            X_plus = X_arr.copy()
            X_minus = X_arr.copy()
            X_plus[:, j] += h
            X_minus[:, j] -= h
            J[:, j] = (np.asarray(fn(X_plus), dtype=float).ravel() - np.asarray(fn(X_minus), dtype=float).ravel()) / (
                2.0 * h
            )

        if cov is not None:
            cov_arr = np.asarray(cov, dtype=float)
            if cov_arr.shape != (n_cols, n_cols):
                raise ValueError(f"cov must have shape ({n_cols}, {n_cols}), got {cov_arr.shape}.")
            var_y = np.einsum("ij,jk,ik->i", J, cov_arr, J)
        else:
            var_y = np.sum((J * err_arr) ** 2, axis=1)
        std_y = np.asarray(np.sqrt(np.maximum(var_y, 0.0)), dtype=float)
        return UncertaintyResult(
            mean=y0,
            std=std_y,
            ci_low=np.asarray(y0 - z_crit * std_y, dtype=float),
            ci_high=np.asarray(y0 + z_crit * std_y, dtype=float),
            method="taylor",
            confidence_level=float(confidence_level),
        )

    rng = np.random.RandomState(int(seed))
    draws = max(50, int(n_samples))
    if cov is not None:
        cov_arr = np.asarray(cov, dtype=float)
        if cov_arr.shape != (n_cols, n_cols):
            raise ValueError(f"cov must have shape ({n_cols}, {n_cols}), got {cov_arr.shape}.")
        noise = rng.multivariate_normal(np.zeros(n_cols), cov_arr, size=(draws, n_rows))
    else:
        noise = rng.normal(0.0, 1.0, size=(draws, n_rows, n_cols)) * err_arr[None, :, :]

    X_mc = (X_arr[None, :, :] + noise).reshape(draws * n_rows, n_cols)
    Y_mc = np.asarray(fn(X_mc), dtype=float).reshape(draws, n_rows)

    mean_y = np.asarray(np.mean(Y_mc, axis=0), dtype=float)
    std_y = np.asarray(np.std(Y_mc, axis=0, ddof=1), dtype=float)
    q_lo = float(100.0 * (alpha / 2.0))
    q_hi = float(100.0 * (1.0 - alpha / 2.0))
    ci_lo = np.asarray(np.percentile(Y_mc, q_lo, axis=0), dtype=float)
    ci_hi = np.asarray(np.percentile(Y_mc, q_hi, axis=0), dtype=float)
    return UncertaintyResult(
        mean=mean_y,
        std=std_y,
        ci_low=ci_lo,
        ci_high=ci_hi,
        method="monte_carlo",
        confidence_level=float(confidence_level),
    )


class ACDSOUncertaintyRegressor(_SklearnRegressorBase):
    """Heteroscedastic Weighted / Errors-in-Variables Bayesian Posterior Regressor.

    Fits a linear or polynomial physical response model respecting per-observation
    measurement error bars `(y_err, optional X_err)` via iterative Effective-Variance
    Weighting (Orear/York method) and computes the exact conjugate Gaussian posterior
    `w | D ~ N(mu_N, Sigma_N)` for calibrated predictive uncertainty `predict(X, return_std=True)`.
    """

    def __init__(
        self,
        degree: int = 1,
        prior_precision: float = 1e-6,
        max_eiv_iters: int = 8,
        eiv_tol: float = 1e-6,
    ) -> None:
        self.degree = degree
        self.prior_precision = prior_precision
        self.max_eiv_iters = max_eiv_iters
        self.eiv_tol = eiv_tol

    def _design_matrix(self, X_arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        cols: List[np.ndarray[Any, Any]] = [np.ones((X_arr.shape[0], 1), dtype=float)]
        deg = max(1, int(self.degree))
        for p in range(1, deg + 1):
            cols.append(np.asarray(np.power(X_arr, p), dtype=float))
        return np.asarray(np.hstack(cols), dtype=float)

    def _design_deriv_wrt_x(self, X_arr: np.ndarray[Any, Any], w: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Analytical gradient `dy/dx_j` of the fitted polynomial basis at `X_arr`."""
        n, d = X_arr.shape
        deg = max(1, int(self.degree))
        grad = np.zeros((n, d), dtype=float)
        for p in range(1, deg + 1):
            start = 1 + (p - 1) * d
            wp = w[start : start + d]
            if p == 1:
                grad += wp[None, :]
            else:
                grad += float(p) * np.power(X_arr, p - 1) * wp[None, :]
        return grad

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray[Any, Any]],
        y: Union[pd.Series, np.ndarray[Any, Any]],
        *,
        y_err: Optional[Union[pd.Series, np.ndarray[Any, Any]]] = None,
        X_err: Optional[Union[pd.DataFrame, np.ndarray[Any, Any]]] = None,
    ) -> "ACDSOUncertaintyRegressor":
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        y_arr = np.asarray(y, dtype=float).ravel()
        if X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 2:
            raise ValueError("X and y must have identical lengths >= 2.")
        if not bool(np.isfinite(X_arr).all()) or not bool(np.isfinite(y_arr).all()):
            raise ValueError("X and y must contain finite numeric values.")

        n, d = X_arr.shape
        self._n_features_in_ = d
        Phi = self._design_matrix(X_arr)
        n_params = Phi.shape[1]

        if y_err is None:
            sigma_y = np.ones(n, dtype=float)
            self._empirical_noise_scale_ = True
        else:
            sigma_y = np.asarray(y_err, dtype=float).ravel()
            if len(sigma_y) != n or bool(np.any(sigma_y <= 0.0)) or not bool(np.isfinite(sigma_y).all()):
                raise ValueError("y_err must be finite, strictly positive, and match len(y).")
            self._empirical_noise_scale_ = False

        sigma_x: Optional[np.ndarray[Any, Any]] = None
        if X_err is not None:
            sx_arr = np.asarray(X_err, dtype=float)
            if sx_arr.ndim == 1:
                sx_arr = sx_arr.reshape(-1, 1)
            if sx_arr.shape != X_arr.shape or bool(np.any(sx_arr < 0.0)) or not bool(np.isfinite(sx_arr).all()):
                raise ValueError("X_err must be finite, non-negative, and match X shape.")
            sigma_x = sx_arr

        prior_prec = max(1e-12, float(self.prior_precision)) * np.eye(n_params, dtype=float)
        sigma_eff2 = sigma_y * sigma_y

        mu = np.zeros(n_params, dtype=float)
        cov_post = np.eye(n_params, dtype=float)
        iters = max(1, int(self.max_eiv_iters)) if sigma_x is not None else 1

        for _ in range(iters):
            inv_var = 1.0 / np.maximum(sigma_eff2, 1e-18)
            prec_post = prior_prec + (Phi.T * inv_var) @ Phi
            cov_post = np.linalg.pinv(prec_post)
            mu_new = cov_post @ ((Phi.T * inv_var) @ y_arr)
            diff = float(np.linalg.norm(mu_new - mu))
            mu = mu_new
            if sigma_x is not None:
                grad_x = self._design_deriv_wrt_x(X_arr, mu)
                sigma_eff2 = (sigma_y * sigma_y) + np.sum((grad_x * sigma_x) ** 2, axis=1)
            if diff < float(self.eiv_tol):
                break

        preds = Phi @ mu
        dof = max(1, n - n_params)
        if self._empirical_noise_scale_:
            resid = y_arr - preds
            est_var = float(np.sum(resid * resid) / float(dof))
            self._noise_var_ = max(est_var, 1e-12)
            cov_post = cov_post * self._noise_var_
            sigma_eff = np.full(n, math.sqrt(self._noise_var_), dtype=float)
        else:
            self._noise_var_ = float(np.mean(sigma_eff2))
            sigma_eff = np.sqrt(sigma_eff2)

        self.coef_: np.ndarray[Any, Any] = mu
        self.coef_cov_: np.ndarray[Any, Any] = cov_post
        self.coef_std_: np.ndarray[Any, Any] = np.sqrt(np.maximum(np.diag(cov_post), 0.0))
        self.chi2_stats_: Dict[str, Any] = weighted_chi2_metrics(y_arr, preds, sigma_eff, n_params=n_params)
        self.reduced_chi2_: float = float(self.chi2_stats_["reduced_chi2"])
        self.audit_trail_: Dict[str, Any] = {
            "degree": int(self.degree),
            "n_samples": int(n),
            "n_features": int(d),
            "n_params": int(n_params),
            "has_y_err": y_err is not None,
            "has_x_err": X_err is not None,
            "reduced_chi2": self.reduced_chi2_,
            "chi2": float(self.chi2_stats_["chi2"]),
            "weighted_r2": float(self.chi2_stats_["weighted_r2"]),
            "coef": [float(v) for v in self.coef_],
            "coef_std": [float(v) for v in self.coef_std_],
            "lean_theorem_ref": "AcdsoFormal.Physics.quadrature_variance_monotone",
        }
        return self

    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray[Any, Any]],
        *,
        X_err: Optional[Union[pd.DataFrame, np.ndarray[Any, Any]]] = None,
        return_std: bool = False,
        include_aleatoric: bool = False,
    ) -> Union[np.ndarray[Any, Any], Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
        X_arr = np.asarray(X, dtype=float)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        Phi = self._design_matrix(X_arr)
        mean = np.asarray(Phi @ self.coef_, dtype=float)
        if not return_std:
            return mean

        # Epistemic posterior variance: Phi_i^T Sigma_N Phi_i
        var_total = np.einsum("ij,jk,ik->i", Phi, self.coef_cov_, Phi)
        if include_aleatoric:
            var_total = var_total + self._noise_var_
        if X_err is not None:
            sx = np.asarray(X_err, dtype=float)
            if sx.ndim == 1:
                sx = sx.reshape(-1, 1)
            grad_x = self._design_deriv_wrt_x(X_arr, self.coef_)
            var_total = var_total + np.sum((grad_x * sx) ** 2, axis=1)

        return mean, np.asarray(np.sqrt(np.maximum(var_total, 0.0)), dtype=float)
