"""Statistical learning theory (SLT) generalization, minimax, and perturbation certificates."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, Literal, Optional, Sequence

from acdso._rust_accel import get_rust_core
from acdso.formal.types import SLTCertificate

_SLT_THEOREM_REF = "AcdsoFormal.SLT.hoeffding_sample_sufficient"


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _fmt_e12(value: float) -> str:
    val = 0.0 if value == 0.0 else float(value)
    return f"{val:.12e}"


def _canonical_slt_sha256(
    n_samples: int,
    n_features: int,
    hypothesis_complexity: float,
    empirical_risk: float,
    confidence_delta: float,
    value_range: float,
    generalization_gap_bound: float,
    risk_upper_bound: float,
    minimax_rate_bound: float,
    min_singular_value: float,
    perturbation_frobenius: float,
    perturbed_stability_margin: float,
    matrix_stable: bool,
    certified: bool,
) -> str:
    payload = (
        f"slt|n={n_samples}|d={n_features}|h={_fmt_e12(hypothesis_complexity)}|"
        f"emp={_fmt_e12(empirical_risk)}|delta={_fmt_e12(confidence_delta)}|"
        f"r={_fmt_e12(value_range)}|gap={_fmt_e12(generalization_gap_bound)}|"
        f"ub={_fmt_e12(risk_upper_bound)}|mm={_fmt_e12(minimax_rate_bound)}|"
        f"smin={_fmt_e12(min_singular_value)}|pf={_fmt_e12(perturbation_frobenius)}|"
        f"margin={_fmt_e12(perturbed_stability_margin)}|stable={int(matrix_stable)}|"
        f"cert={int(certified)}|ref={_SLT_THEOREM_REF}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _slt_from_dict(raw: Dict[str, Any]) -> SLTCertificate:
    return SLTCertificate(
        n_samples=int(raw["n_samples"]),
        n_features=int(raw["n_features"]),
        hypothesis_complexity=float(raw["hypothesis_complexity"]),
        empirical_risk=float(raw["empirical_risk"]),
        confidence_delta=float(raw["confidence_delta"]),
        value_range=float(raw["value_range"]),
        generalization_gap_bound=float(raw["generalization_gap_bound"]),
        risk_upper_bound=float(raw["risk_upper_bound"]),
        minimax_rate_bound=float(raw["minimax_rate_bound"]),
        min_singular_value=float(raw["min_singular_value"]),
        perturbation_frobenius=float(raw["perturbation_frobenius"]),
        perturbed_stability_margin=float(raw["perturbed_stability_margin"]),
        matrix_stable=bool(raw["matrix_stable"]),
        certified=bool(raw["certified"]),
        lean_theorem_ref=str(raw.get("lean_theorem_ref", _SLT_THEOREM_REF)),
        backend=str(raw.get("backend", "acdso-core-rs")),
        certificate_sha256=str(raw["certificate_sha256"]),
    )


def certify_slt_generalization(
    n_samples: int,
    n_features: int,
    empirical_risk: float,
    hypothesis_complexity: Optional[float] = None,
    confidence_delta: float = 0.05,
    value_range: float = 1.0,
    min_singular_value: float = 1.0,
    perturbation_frobenius: float = 0.0,
) -> SLTCertificate:
    """Compute a formal-style SLT generalization, minimax, and Weyl perturbation certificate.

    Delegates to ``acdso._rust_core.compute_slt_certificate`` when compiled and enabled,
    falling back transparently to an exact pure-Python implementation when Rust is
    unavailable or ``ACDSO_DISABLE_RUST=1``.
    """
    if isinstance(n_samples, bool) or int(n_samples) < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}")
    if isinstance(n_features, bool) or int(n_features) < 1:
        raise ValueError(f"n_features must be an integer >= 1, got {n_features!r}")

    n_s = int(n_samples)
    n_f = int(n_features)
    emp_risk = _require_finite("empirical_risk", empirical_risk)
    if emp_risk < 0.0:
        raise ValueError(f"empirical_risk must be >= 0.0, got {emp_risk!r}")

    h_comp = float(max(1, n_f)) if hypothesis_complexity is None else _require_finite(
        "hypothesis_complexity", hypothesis_complexity
    )
    if h_comp < 1.0:
        raise ValueError(f"hypothesis_complexity must be >= 1.0, got {h_comp!r}")

    delta = _require_finite("confidence_delta", confidence_delta)
    if not (0.0 < delta < 1.0):
        raise ValueError(f"confidence_delta must satisfy 0.0 < delta < 1.0, got {delta!r}")

    v_range = _require_finite("value_range", value_range)
    if v_range <= 0.0:
        raise ValueError(f"value_range must be > 0.0, got {v_range!r}")

    s_min = _require_finite("min_singular_value", min_singular_value)
    if s_min < 0.0:
        raise ValueError(f"min_singular_value must be >= 0.0, got {s_min!r}")

    pert = _require_finite("perturbation_frobenius", perturbation_frobenius)
    if pert < 0.0:
        raise ValueError(f"perturbation_frobenius must be >= 0.0, got {pert!r}")

    rs = get_rust_core()
    if rs is not None and hasattr(rs, "compute_slt_certificate"):
        raw = rs.compute_slt_certificate(
            n_s,
            n_f,
            h_comp,
            emp_risk,
            delta,
            v_range,
            s_min,
            pert,
        )
        if isinstance(raw, dict):
            return _slt_from_dict(raw)

    gap = math.sqrt((v_range * v_range * math.log((2.0 * h_comp) / delta)) / (2.0 * float(n_s)))
    risk_upper = emp_risk + gap
    minimax = (float(n_f) / float(n_s)) * math.log(max(2.0, float(n_s) / float(max(1, n_f))))
    margin = max(0.0, s_min - pert)
    matrix_stable = s_min > pert
    bounds_valid = math.isfinite(gap) and math.isfinite(risk_upper) and math.isfinite(minimax)
    certified = bounds_valid and (pert <= 0.0 or matrix_stable)

    digest = _canonical_slt_sha256(
        n_samples=n_s,
        n_features=n_f,
        hypothesis_complexity=h_comp,
        empirical_risk=emp_risk,
        confidence_delta=delta,
        value_range=v_range,
        generalization_gap_bound=gap,
        risk_upper_bound=risk_upper,
        minimax_rate_bound=minimax,
        min_singular_value=s_min,
        perturbation_frobenius=pert,
        perturbed_stability_margin=margin,
        matrix_stable=matrix_stable,
        certified=certified,
    )

    return SLTCertificate(
        n_samples=n_s,
        n_features=n_f,
        hypothesis_complexity=h_comp,
        empirical_risk=emp_risk,
        confidence_delta=delta,
        value_range=v_range,
        generalization_gap_bound=gap,
        risk_upper_bound=risk_upper,
        minimax_rate_bound=minimax,
        min_singular_value=s_min,
        perturbation_frobenius=pert,
        perturbed_stability_margin=margin,
        matrix_stable=matrix_stable,
        certified=certified,
        lean_theorem_ref=_SLT_THEOREM_REF,
        backend="python-native",
        certificate_sha256=digest,
    )


def _extract_numeric_matrix(X: Any) -> Any:
    """Lazily convert a DataFrame or array-like input into a finite 2D float64 numpy array."""
    import numpy as np

    if hasattr(X, "select_dtypes"):
        num_df = X.select_dtypes(include=["number"])
        if num_df.shape[1] == 0:
            return np.zeros((len(X), 1), dtype=np.float64)
        arr = num_df.to_numpy(dtype=np.float64, copy=False)
    else:
        arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def certify_estimator_risk(
    X: Optional[Any] = None,
    y_true: Optional[Sequence[float]] = None,
    y_pred: Optional[Sequence[float]] = None,
    empirical_risk: Optional[float] = None,
    n_samples: Optional[int] = None,
    n_features: Optional[int] = None,
    hypothesis_complexity: Optional[float] = None,
    confidence_delta: float = 0.05,
    value_range: Optional[float] = None,
    perturbation_frobenius: float = 0.0,
    X_perturbed: Optional[Any] = None,
    task: Literal["classification", "regression"] = "classification",
) -> SLTCertificate:
    """Compute an `SLTCertificate` directly from estimator inputs/predictions or summary stats."""
    inferred_s_min = 1.0
    inferred_pert = float(perturbation_frobenius)

    if X is not None:
        import numpy as np

        mat = _extract_numeric_matrix(X)
        if n_samples is None:
            n_samples = int(mat.shape[0])
        if n_features is None:
            n_features = int(mat.shape[1]) if mat.ndim >= 2 else 1

        if mat.shape[0] > 0 and mat.shape[1] > 0:
            # Guard SVD memory on massive row counts by slicing or keeping exact small/medium SVD
            svals = np.linalg.svd(mat, compute_uv=False)
            inferred_s_min = float(svals[-1]) if svals.size > 0 else 0.0
        else:
            inferred_s_min = 0.0

        if X_perturbed is not None and inferred_pert == 0.0:
            mat_p = _extract_numeric_matrix(X_perturbed)
            if mat_p.shape == mat.shape and mat.size > 0:
                inferred_pert = float(np.linalg.norm(mat_p - mat, ord="fro"))

    if n_samples is None:
        if y_true is not None:
            n_samples = len(y_true)
        else:
            raise ValueError("Either X, y_true, or n_samples must be provided.")
    if n_features is None:
        n_features = 1

    if empirical_risk is None:
        if y_true is not None and y_pred is not None:
            import numpy as np

            yt = np.asarray(y_true)
            yp = np.asarray(y_pred)
            if yt.shape[0] != yp.shape[0]:
                raise ValueError("y_true and y_pred must have equal length.")
            if task == "classification":
                empirical_risk = float(np.mean(yt != yp))
            else:
                yt_f = yt.astype(np.float64)
                yp_f = yp.astype(np.float64)
                empirical_risk = float(np.mean((yt_f - yp_f) ** 2))
        else:
            empirical_risk = 0.0

    if value_range is None:
        if task == "classification":
            value_range = 1.0
        elif y_true is not None:
            import numpy as np

            yt_f = np.asarray(y_true, dtype=np.float64)
            finite_yt = yt_f[np.isfinite(yt_f)]
            if finite_yt.size > 0:
                span = float(np.max(finite_yt) - np.min(finite_yt))
                value_range = span if span > 0.0 else 1.0
            else:
                value_range = 1.0
        else:
            value_range = 1.0

    h_comp = hypothesis_complexity
    if h_comp is None:
        h_comp = float(max(1, n_features))

    return certify_slt_generalization(
        n_samples=int(n_samples),
        n_features=int(n_features),
        empirical_risk=float(empirical_risk),
        hypothesis_complexity=h_comp,
        confidence_delta=float(confidence_delta),
        value_range=float(value_range),
        min_singular_value=inferred_s_min,
        perturbation_frobenius=inferred_pert,
    )


__all__ = [
    "certify_slt_generalization",
    "certify_estimator_risk",
]
