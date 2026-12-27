"""Physics-Informed Surrogates (ODE/PDE Residual Losses), Hard Conservation Laws & Symplectic Integrators.

Provides:
- `ACDSOPhysicsInformedRegressor`: Smooth analytical-derivative RBF/polynomial
  physics-informed regressor minimizing `L_data + lambda_phys * L_PDE + lambda_bc * L_BC + alpha * ||w||^2`
  with exact analytical partial derivatives for built-in ODE/PDE laws
  (`harmonic_oscillator`, `damped_oscillator`, `exponential_decay`, `heat_1d`,
  `advection_1d`, `laplace_2d`, `conservation_sum`) and nonlinear custom residual
  support via `scipy.optimize.least_squares`, plus exact hard conservation-sum projection.
- `symplectic_integrate_harmonic` & `symplectic_integrate_kepler`: 2nd-order
  Velocity Verlet and 4th-order Yoshida symplectic Hamiltonian integrators
  accelerated via Rust (`acdso._rust_core`) with exact pure-Python fallback.
"""

from __future__ import annotations

import importlib
import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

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

VALID_PHYSICS_LAWS = frozenset(
    {
        "harmonic_oscillator",
        "damped_oscillator",
        "exponential_decay",
        "heat_1d",
        "advection_1d",
        "laplace_2d",
        "conservation_sum",
        "custom",
    }
)


def _yoshida4_coeffs() -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float]]:
    cbrt2 = math.pow(2.0, 1.0 / 3.0)
    w1 = 1.0 / (2.0 - cbrt2)
    w0 = -cbrt2 * w1
    c = (w1 / 2.0, (w0 + w1) / 2.0, (w0 + w1) / 2.0, w1 / 2.0)
    d = (w1, w0, w1)
    return c, d


def symplectic_integrate_harmonic(
    q0: float,
    p0: float,
    omega: float = 1.0,
    dt: float = 0.01,
    steps: int = 1000,
    method: str = "yoshida4",
) -> Dict[str, Any]:
    """Symplectic integration of 1D harmonic oscillator `H(q, p) = 0.5 * (p^2 + omega^2 * q^2)`."""
    rs = get_rust_core()
    if rs is not None and hasattr(rs, "symplectic_integrate_harmonic"):
        raw = rs.symplectic_integrate_harmonic(
            float(q0), float(p0), float(omega), float(dt), int(steps), str(method)
        )
        out = {str(k): v for k, v in dict(raw).items()}
        out["backend"] = "rust"
        out["lean_theorem_ref"] = "AcdsoFormal.Physics.harmonic_energy_nonneg"
        return out

    q0_f, p0_f, om_f, dt_f = float(q0), float(p0), float(omega), float(dt)
    if not all(math.isfinite(v) for v in (q0_f, p0_f, om_f, dt_f)) or om_f <= 0.0 or dt_f <= 0.0 or steps < 1:
        raise ValueError("q0, p0 must be finite; omega > 0, dt > 0, steps >= 1 required.")
    m_norm = str(method).strip().lower()
    if m_norm not in ("verlet", "yoshida4"):
        raise ValueError(f"Unsupported symplectic method {method!r}; expected 'verlet' or 'yoshida4'.")

    om2 = om_f * om_f
    q, p = q0_f, p0_f
    e0 = 0.5 * (p * p + om2 * q * q)
    times = [0.0]
    qs = [q]
    ps = [p]
    energies = [e0]
    max_abs_drift = 0.0
    yc, yd = _yoshida4_coeffs()

    for step in range(1, int(steps) + 1):
        if m_norm == "verlet":
            p_half = p - 0.5 * dt_f * om2 * q
            q = q + dt_f * p_half
            p = p_half - 0.5 * dt_f * om2 * q
        else:
            q += yc[0] * dt_f * p
            p -= yd[0] * dt_f * om2 * q
            q += yc[1] * dt_f * p
            p -= yd[1] * dt_f * om2 * q
            q += yc[2] * dt_f * p
            p -= yd[2] * dt_f * om2 * q
            q += yc[3] * dt_f * p
        e = 0.5 * (p * p + om2 * q * q)
        drift = abs(e - e0)
        if drift > max_abs_drift:
            max_abs_drift = drift
        times.append(step * dt_f)
        qs.append(q)
        ps.append(p)
        energies.append(e)

    max_rel = max_abs_drift / abs(e0) if abs(e0) > 1e-15 else max_abs_drift
    return {
        "times": times,
        "q": qs,
        "p": ps,
        "energy": energies,
        "initial_energy": e0,
        "max_abs_energy_drift": max_abs_drift,
        "max_rel_energy_drift": max_rel,
        "backend": "python-fallback",
        "lean_theorem_ref": "AcdsoFormal.Physics.harmonic_energy_nonneg",
    }


def symplectic_integrate_kepler(
    qx0: float,
    qy0: float,
    px0: float,
    py0: float,
    mu: float = 1.0,
    dt: float = 0.005,
    steps: int = 1000,
    method: str = "yoshida4",
) -> Dict[str, Any]:
    """Symplectic integration of 2D Kepler orbital motion `H = 0.5*|p|^2 - mu/|q|`."""
    rs = get_rust_core()
    if rs is not None and hasattr(rs, "symplectic_integrate_kepler"):
        raw = rs.symplectic_integrate_kepler(
            float(qx0), float(qy0), float(px0), float(py0), float(mu), float(dt), int(steps), str(method)
        )
        out = {str(k): v for k, v in dict(raw).items()}
        out["backend"] = "rust"
        return out

    vals = (float(qx0), float(qy0), float(px0), float(py0), float(mu), float(dt))
    if not all(math.isfinite(v) for v in vals) or mu <= 0.0 or dt <= 0.0 or steps < 1:
        raise ValueError("All Kepler parameters must be finite with mu > 0, dt > 0, steps >= 1.")
    if qx0 * qx0 + qy0 * qy0 <= 1e-24:
        raise ValueError("Initial orbital radius must be strictly positive.")
    m_norm = str(method).strip().lower()
    if m_norm not in ("verlet", "yoshida4"):
        raise ValueError(f"Unsupported symplectic method {method!r}; expected 'verlet' or 'yoshida4'.")

    def _accel(x: float, y: float) -> Tuple[float, float]:
        r = max(math.hypot(x, y), 1e-12)
        inv_r3 = mu / (r * r * r)
        return (-inv_r3 * x, -inv_r3 * y)

    def _energy(x: float, y: float, vx: float, vy: float) -> float:
        r = max(math.hypot(x, y), 1e-12)
        return 0.5 * (vx * vx + vy * vy) - mu / r

    qx, qy, px, py = float(qx0), float(qy0), float(px0), float(py0)
    e0 = _energy(qx, qy, px, py)
    l0 = qx * py - qy * px
    times, qxs, qys, pxs, pys, energies, angs = [0.0], [qx], [qy], [px], [py], [e0], [l0]
    max_e_drift, max_l_drift = 0.0, 0.0
    yc, yd = _yoshida4_coeffs()

    for step in range(1, int(steps) + 1):
        if m_norm == "verlet":
            ax, ay = _accel(qx, qy)
            px_h = px + 0.5 * dt * ax
            py_h = py + 0.5 * dt * ay
            qx += dt * px_h
            qy += dt * py_h
            ax2, ay2 = _accel(qx, qy)
            px = px_h + 0.5 * dt * ax2
            py = py_h + 0.5 * dt * ay2
        else:
            qx += yc[0] * dt * px
            qy += yc[0] * dt * py
            ax, ay = _accel(qx, qy)
            px += yd[0] * dt * ax
            py += yd[0] * dt * ay
            qx += yc[1] * dt * px
            qy += yc[1] * dt * py
            ax, ay = _accel(qx, qy)
            px += yd[1] * dt * ax
            py += yd[1] * dt * ay
            qx += yc[2] * dt * px
            qy += yc[2] * dt * py
            ax, ay = _accel(qx, qy)
            px += yd[2] * dt * ax
            py += yd[2] * dt * ay
            qx += yc[3] * dt * px
            qy += yc[3] * dt * py

        e = _energy(qx, qy, px, py)
        ang = qx * py - qy * px
        max_e_drift = max(max_e_drift, abs(e - e0))
        max_l_drift = max(max_l_drift, abs(ang - l0))
        times.append(step * dt)
        qxs.append(qx)
        qys.append(qy)
        pxs.append(px)
        pys.append(py)
        energies.append(e)
        angs.append(ang)

    return {
        "times": times,
        "qx": qxs,
        "qy": qys,
        "px": pxs,
        "py": pys,
        "energy": energies,
        "angular_momentum": angs,
        "initial_energy": e0,
        "initial_angular_momentum": l0,
        "max_rel_energy_drift": max_e_drift / abs(e0) if abs(e0) > 1e-15 else max_e_drift,
        "max_abs_ang_mom_drift": max_l_drift,
        "backend": "python-fallback",
    }


def _to_2d_float_array(X: Union[pd.DataFrame, np.ndarray[Any, Any], Sequence[Sequence[float]]]) -> np.ndarray[Any, Any]:
    arr = np.asarray(X, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input array, got shape {arr.shape}")
    if not bool(np.isfinite(arr).all()):
        raise ValueError("Physics-informed regressor inputs must contain finite numbers only.")
    return arr


class ACDSOPhysicsInformedRegressor(_SklearnRegressorBase):
    """Physics-Informed RBF Surrogate enforcing ODE/PDE residuals and conservation laws.

    Uses smooth Gaussian Radial Basis Functions (`phi_k(x) = exp(-||x - c_k||^2 / (2 * s^2))`)
    plus an affine bias so analytical 1st and 2nd partial derivatives
    `d(phi)/dx_j` and `d^2(phi)/dx_j^2` are exact to machine precision.
    """

    def __init__(
        self,
        law: str = "harmonic_oscillator",
        law_params: Optional[Mapping[str, float]] = None,
        lambda_physics: float = 10.0,
        lambda_bc: float = 10.0,
        alpha: float = 1e-7,
        n_centers: int = 36,
        length_scale: Optional[float] = None,
        n_collocation: int = 128,
        conserve_sum: Optional[float] = None,
        residual_fn: Optional[
            Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]], np.ndarray[Any, Any]]
        ] = None,
        random_state: int = 42,
    ) -> None:
        self.law = law
        self.law_params = dict(law_params) if law_params is not None else None
        self.lambda_physics = lambda_physics
        self.lambda_bc = lambda_bc
        self.alpha = alpha
        self.n_centers = n_centers
        self.length_scale = length_scale
        self.n_collocation = n_collocation
        self.conserve_sum = conserve_sum
        self.residual_fn = residual_fn
        self.random_state = random_state

    def _rbf_features_and_derivs(
        self, X: np.ndarray[Any, Any]
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return `(Phi, dPhi, d2Phi)` with shapes `(n, m+1)`, `(n, d, m+1)`, `(n, d, m+1)`."""
        X_s = (X - self._x_mean_) / self._x_scale_
        n, d = X_s.shape
        m = self._centers_.shape[0]
        inv_l2 = 1.0 / (self._sigma_ * self._sigma_)

        # diff: (n, m, d)
        diff = X_s[:, None, :] - self._centers_[None, :, :]
        sq_dist = np.sum(diff * diff, axis=2)  # (n, m)
        K = np.exp(-0.5 * sq_dist * inv_l2)  # (n, m)

        Phi = np.hstack([K, np.ones((n, 1), dtype=float)])
        dPhi = np.zeros((n, d, m + 1), dtype=float)
        d2Phi = np.zeros((n, d, m + 1), dtype=float)

        for j in range(d):
            scale_j = float(self._x_scale_[j])
            inv_s = 1.0 / scale_j
            inv_s2 = inv_s * inv_s
            dj = diff[:, :, j]  # (n, m)
            # Chain rule back to physical coordinate x_j
            dPhi[:, j, :m] = -dj * inv_l2 * K * inv_s
            d2Phi[:, j, :m] = ((dj * dj) * (inv_l2 * inv_l2) - inv_l2) * K * inv_s2

        return Phi, dPhi, d2Phi

    def _linear_operator_matrix(
        self,
        Phi: np.ndarray[Any, Any],
        dPhi: np.ndarray[Any, Any],
        d2Phi: np.ndarray[Any, Any],
    ) -> Optional[np.ndarray[Any, Any]]:
        params = self.law_params or {}
        law = str(self.law).strip().lower()
        d = dPhi.shape[1]

        if law == "harmonic_oscillator":
            # u_tt + omega^2 * u = 0  (col 0 = t)
            omega = float(params.get("omega", 1.0))
            return np.asarray(d2Phi[:, 0, :] + (omega * omega) * Phi, dtype=float)
        if law == "damped_oscillator":
            # u_tt + 2*zeta*omega*u_t + omega^2 * u = 0
            omega = float(params.get("omega", 1.0))
            zeta = float(params.get("zeta", 0.1))
            return np.asarray(
                d2Phi[:, 0, :] + (2.0 * zeta * omega) * dPhi[:, 0, :] + (omega * omega) * Phi,
                dtype=float,
            )
        if law == "exponential_decay":
            # u_t + decay_rate * u = 0
            rate = float(params.get("decay_rate", params.get("lambda", 1.0)))
            return np.asarray(dPhi[:, 0, :] + rate * Phi, dtype=float)
        if law == "heat_1d":
            # u_t - diffusivity * u_xx = 0  (col 0 = t, col 1 = x)
            if d < 2:
                raise ValueError("heat_1d requires 2 input columns: [t, x].")
            diffusivity = float(params.get("alpha", params.get("diffusivity", 1.0)))
            return np.asarray(dPhi[:, 0, :] - diffusivity * d2Phi[:, 1, :], dtype=float)
        if law == "advection_1d":
            # u_t + c * u_x = 0  (col 0 = t, col 1 = x)
            if d < 2:
                raise ValueError("advection_1d requires 2 input columns: [t, x].")
            speed = float(params.get("c", params.get("speed", 1.0)))
            return np.asarray(dPhi[:, 0, :] + speed * dPhi[:, 1, :], dtype=float)
        if law == "laplace_2d":
            # u_xx + u_yy = 0  (col 0 = x, col 1 = y)
            if d < 2:
                raise ValueError("laplace_2d requires 2 input columns: [x, y].")
            return np.asarray(d2Phi[:, 0, :] + d2Phi[:, 1, :], dtype=float)
        if law in ("conservation_sum", "custom"):
            return None
        raise ValueError(f"Unsupported physics law {self.law!r}. Expected one of {sorted(VALID_PHYSICS_LAWS)}.")

    def fit(
        self,
        X: Union[pd.DataFrame, np.ndarray[Any, Any]],
        y: Union[pd.Series, pd.DataFrame, np.ndarray[Any, Any]],
        *,
        X_collocation: Optional[Union[pd.DataFrame, np.ndarray[Any, Any]]] = None,
        X_boundary: Optional[Union[pd.DataFrame, np.ndarray[Any, Any]]] = None,
        y_boundary: Optional[Union[pd.Series, np.ndarray[Any, Any]]] = None,
    ) -> "ACDSOPhysicsInformedRegressor":
        law_norm = str(self.law).strip().lower()
        if law_norm not in VALID_PHYSICS_LAWS:
            raise ValueError(f"Unsupported physics law {self.law!r}. Expected one of {sorted(VALID_PHYSICS_LAWS)}.")

        X_arr = _to_2d_float_array(X)
        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 1:
            y_2d = y_arr.reshape(-1, 1)
            self._is_1d_target_ = True
        elif y_arr.ndim == 2:
            y_2d = y_arr
            self._is_1d_target_ = False
        else:
            raise ValueError(f"Expected 1D or 2D target array, got shape {y_arr.shape}")
        if X_arr.shape[0] != y_2d.shape[0]:
            raise ValueError("X and y must have identical row counts.")
        if not bool(np.isfinite(y_2d).all()):
            raise ValueError("Target y must contain finite values only.")

        n, d = X_arr.shape
        n_outputs = y_2d.shape[1]
        self._n_features_in_ = d
        self._n_outputs_ = n_outputs

        # Standardize coordinates for isotropic RBF conditioning
        self._x_mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self._x_scale_ = np.where(std > 1e-12, std, 1.0)
        X_s = (X_arr - self._x_mean_) / self._x_scale_

        rng = np.random.RandomState(self.random_state)
        n_c = max(4, min(int(self.n_centers), max(n, int(self.n_centers))))
        if d == 1:
            lo_s, hi_s = float(np.min(X_s[:, 0])), float(np.max(X_s[:, 0]))
            self._centers_ = np.linspace(lo_s, hi_s, n_c).reshape(-1, 1)
        else:
            mins = np.min(X_s, axis=0)
            maxs = np.max(X_s, axis=0)
            if n >= n_c:
                idx = rng.choice(n, size=n_c, replace=False)
                self._centers_ = X_s[idx].copy()
            else:
                self._centers_ = rng.uniform(mins, maxs, size=(n_c, d))

        if self.length_scale is not None and float(self.length_scale) > 0.0:
            self._sigma_ = float(self.length_scale)
        else:
            # Median-spacing heuristic scaled for smooth 2nd derivatives
            span = float(np.linalg.norm(np.max(X_s, axis=0) - np.min(X_s, axis=0)))
            self._sigma_ = max(0.35, 1.8 * span / max(1.0, math.pow(float(n_c), 1.0 / d)))

        # Build collocation grid across domain bounding box if not supplied
        if X_collocation is not None:
            X_col = _to_2d_float_array(X_collocation)
        else:
            lo_p = np.min(X_arr, axis=0)
            hi_p = np.max(X_arr, axis=0)
            if d == 1:
                X_col = np.linspace(float(lo_p[0]), float(hi_p[0]), max(32, int(self.n_collocation))).reshape(-1, 1)
            else:
                X_col = rng.uniform(lo_p, hi_p, size=(max(48, int(self.n_collocation)), d))

        Phi_data, _, _ = self._rbf_features_and_derivs(X_arr)
        Phi_col, dPhi_col, d2Phi_col = self._rbf_features_and_derivs(X_col)

        n_basis = Phi_data.shape[1]
        A_blocks: List[np.ndarray[Any, Any]] = [Phi_data / math.sqrt(float(n))]
        B_blocks: List[np.ndarray[Any, Any]] = [y_2d / math.sqrt(float(n))]

        X_bc: Optional[np.ndarray[Any, Any]] = None
        y_bc: Optional[np.ndarray[Any, Any]] = None
        if X_boundary is not None and y_boundary is not None:
            X_bc = _to_2d_float_array(X_boundary)
            y_bc = np.asarray(y_boundary, dtype=float)
            if y_bc.ndim == 1:
                y_bc = y_bc.reshape(-1, 1)
            Phi_bc, _, _ = self._rbf_features_and_derivs(X_bc)
            w_bc = math.sqrt(max(0.0, float(self.lambda_bc)) / max(1.0, float(X_bc.shape[0])))
            A_blocks.append(w_bc * Phi_bc)
            B_blocks.append(w_bc * y_bc)

        L_mat = self._linear_operator_matrix(Phi_col, dPhi_col, d2Phi_col)
        if L_mat is not None and float(self.lambda_physics) > 0.0:
            w_phys = math.sqrt(float(self.lambda_physics) / max(1.0, float(X_col.shape[0])))
            A_blocks.append(w_phys * L_mat)
            B_blocks.append(np.zeros((X_col.shape[0], n_outputs), dtype=float))

        # Tikhonov ridge regularization (unregularized bias term)
        reg = math.sqrt(max(1e-12, float(self.alpha))) * np.eye(n_basis, dtype=float)
        reg[-1, -1] = 0.0
        A_blocks.append(reg)
        B_blocks.append(np.zeros((n_basis, n_outputs), dtype=float))

        A_stack = np.vstack(A_blocks)
        B_stack = np.vstack(B_blocks)
        weights, _, _, _ = np.linalg.lstsq(A_stack, B_stack, rcond=None)
        self._weights_ = np.asarray(weights, dtype=float)

        # Optional nonlinear custom PDE residual refinement via Levenberg-Marquardt
        if law_norm == "custom" and self.residual_fn is not None and float(self.lambda_physics) > 0.0:
            scipy_opt: Any = importlib.import_module("scipy.optimize")
            least_squares: Any = scipy_opt.least_squares

            w_p = math.sqrt(float(self.lambda_physics) / max(1.0, float(X_col.shape[0])))
            w_d = 1.0 / math.sqrt(float(n))
            r_fn = self.residual_fn

            def _nl_res(w_flat: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
                W = w_flat.reshape(n_basis, n_outputs)
                data_r = w_d * (Phi_data @ W - y_2d).ravel()
                u_col = Phi_col @ W
                du_col = np.einsum("ndm,mo->ndo", dPhi_col, W)
                d2u_col = np.einsum("ndm,mo->ndo", d2Phi_col, W)
                phys_r = w_p * np.asarray(r_fn(X_col, u_col, du_col, d2u_col), dtype=float).ravel()
                reg_r = math.sqrt(max(1e-12, float(self.alpha))) * W[:-1, :].ravel()
                return np.asarray(np.concatenate([data_r, phys_r, reg_r]), dtype=float)

            opt: Any = least_squares(_nl_res, self._weights_.ravel(), max_nfev=300)
            self._weights_ = np.asarray(opt.x, dtype=float).reshape(n_basis, n_outputs)

        # Compute exact post-fit physics, boundary, and conservation diagnostics
        if L_mat is not None:
            phys_res = L_mat @ self._weights_
            self.physics_residual_rms_: float = float(np.sqrt(np.mean(phys_res * phys_res)))
        elif law_norm == "custom" and self.residual_fn is not None:
            u_c = Phi_col @ self._weights_
            du_c = np.einsum("ndm,mo->ndo", dPhi_col, self._weights_)
            d2u_c = np.einsum("ndm,mo->ndo", d2Phi_col, self._weights_)
            pr = np.asarray(self.residual_fn(X_col, u_c, du_c, d2u_c), dtype=float)
            self.physics_residual_rms_ = float(np.sqrt(np.mean(pr * pr)))
        else:
            self.physics_residual_rms_ = 0.0

        if X_bc is not None and y_bc is not None:
            bc_pred = self._predict_raw(X_bc)
            self.boundary_residual_rms_: float = float(np.sqrt(np.mean((bc_pred - y_bc) ** 2)))
        else:
            self.boundary_residual_rms_ = 0.0

        self._inferred_conserve_sum_: Optional[float] = None
        pred_train = self._predict_raw(X_arr)
        if self.conserve_sum is not None and n_outputs >= 2:
            sums = np.sum(pred_train, axis=1)
            self.conservation_max_error_: float = float(np.max(np.abs(sums - float(self.conserve_sum))))
        elif law_norm == "conservation_sum" and n_outputs >= 2:
            target_sum = float(np.mean(np.sum(y_2d, axis=1)))
            self._inferred_conserve_sum_ = target_sum
            pred_proj = self._apply_conservation(pred_train)
            self.conservation_max_error_ = float(np.max(np.abs(np.sum(pred_proj, axis=1) - target_sum)))
        else:
            self.conservation_max_error_ = 0.0

        self.audit_trail_: Dict[str, Any] = {
            "law": law_norm,
            "law_params": dict(self.law_params or {}),
            "n_samples": int(n),
            "n_features": int(d),
            "n_outputs": int(n_outputs),
            "n_collocation": int(X_col.shape[0]),
            "lambda_physics": float(self.lambda_physics),
            "physics_residual_rms": self.physics_residual_rms_,
            "boundary_residual_rms": self.boundary_residual_rms_,
            "conservation_max_error": self.conservation_max_error_,
            "conserve_sum": self.conserve_sum if self.conserve_sum is not None else self._inferred_conserve_sum_,
            "lean_theorem_ref": "AcdsoFormal.Physics.conservation_projection_sum_exact",
        }
        return self

    def _apply_conservation(self, preds_2d: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        inferred_sum: Optional[float] = getattr(self, "_inferred_conserve_sum_", None)
        target_sum: Optional[float] = float(self.conserve_sum) if self.conserve_sum is not None else inferred_sum
        if target_sum is None or preds_2d.shape[1] < 2:
            return preds_2d
        # Orthogonal L2 projection onto hyperplane {y : sum_j y_j = target_sum}
        row_sums = np.sum(preds_2d, axis=1, keepdims=True)
        delta = (target_sum - row_sums) / float(preds_2d.shape[1])
        return np.asarray(preds_2d + delta, dtype=float)

    def _predict_raw(self, X_arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        Phi, _, _ = self._rbf_features_and_derivs(X_arr)
        raw = np.asarray(Phi @ self._weights_, dtype=float)
        return self._apply_conservation(raw)

    def predict(self, X: Union[pd.DataFrame, np.ndarray[Any, Any]]) -> np.ndarray[Any, Any]:
        X_arr = _to_2d_float_array(X)
        out = self._predict_raw(X_arr)
        if self._is_1d_target_:
            return np.asarray(out[:, 0], dtype=float)
        return out

    def predict_with_derivatives(
        self, X: Union[pd.DataFrame, np.ndarray[Any, Any]]
    ) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return `(u, du_dx, d2u_dx2)` evaluated analytically at `X`."""
        X_arr = _to_2d_float_array(X)
        Phi, dPhi, d2Phi = self._rbf_features_and_derivs(X_arr)
        u = self._apply_conservation(np.asarray(Phi @ self._weights_, dtype=float))
        du = np.asarray(np.einsum("ndm,mo->ndo", dPhi, self._weights_), dtype=float)
        d2u = np.asarray(np.einsum("ndm,mo->ndo", d2Phi, self._weights_), dtype=float)
        if self._is_1d_target_:
            return (
                np.asarray(u[:, 0], dtype=float),
                np.asarray(du[:, :, 0], dtype=float),
                np.asarray(d2u[:, :, 0], dtype=float),
            )
        return u, du, d2u
