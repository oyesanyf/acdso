"""Privacy-preserving discrete Gaussian sampling (CKS20) and Renyi-DP / (eps, delta)-DP accounting."""

from __future__ import annotations

import hashlib
import math
import random
import secrets
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

from acdso._rust_accel import get_rust_core
from acdso.formal.types import DPBudgetResult, DiscreteGaussianResult

_DP_THEOREM_REF = "AcdsoFormal.Privacy.rdp_to_dp_monotone_sigma"


def _require_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_dp_params(
    sigma: float,
    sensitivity: float,
    delta: float,
    rdp_alpha: Optional[float],
    steps: int = 1,
) -> Tuple[float, float, float, float]:
    sig = _require_finite("sigma", sigma)
    if sig <= 0.0:
        raise ValueError(f"sigma must be > 0.0, got {sig!r}")

    sens = _require_finite("sensitivity", sensitivity)
    if sens < 0.0:
        raise ValueError(f"sensitivity must be >= 0.0, got {sens!r}")

    dlt = _require_finite("delta", delta)
    if not (0.0 < dlt < 1.0):
        raise ValueError(f"delta must satisfy 0.0 < delta < 1.0, got {dlt!r}")

    if isinstance(steps, bool) or int(steps) < 1:
        raise ValueError(f"steps must be >= 1, got {steps!r}")

    if rdp_alpha is None:
        if sens > 0.0:
            opt = 1.0 + math.sqrt(
                (2.0 * sig * sig * math.log(1.0 / dlt)) / (float(steps) * sens * sens)
            )
            alpha = min(1_000_000.0, max(1.01, opt))
        else:
            alpha = 2.0
    else:
        alpha = _require_finite("rdp_alpha", rdp_alpha)
        if alpha <= 1.0:
            raise ValueError(f"rdp_alpha must be > 1.0, got {alpha!r}")

    return sig, sens, dlt, alpha


def _sample_bernoulli_rational(p: Fraction, rng: random.Random) -> bool:
    if p <= 0:
        return False
    if p >= 1:
        return True
    return rng.randrange(p.denominator) < p.numerator


def _sample_bernoulli_exp_unit(rng: random.Random) -> bool:
    """Exact Bernoulli(exp(-1)) sampler via alternating series."""
    k = 1
    while True:
        if rng.randrange(k) != 0:
            return (k % 2) == 1
        k += 1


def _sample_bernoulli_exp(gamma: Fraction, rng: random.Random) -> bool:
    """Exact Bernoulli(exp(-gamma)) sampler for rational gamma >= 0 (CKS20)."""
    if gamma <= 0:
        return True

    whole = gamma.numerator // gamma.denominator
    for _ in range(whole):
        if not _sample_bernoulli_exp_unit(rng):
            return False

    frac = gamma - whole
    if frac == 0:
        return True

    k = 1
    while True:
        if not _sample_bernoulli_rational(frac / k, rng):
            return (k % 2) == 1
        k += 1


def _sample_discrete_laplace_exact(s: int, r: int, rng: random.Random) -> int:
    """Exact DiscreteLaplace(t = s / r) sampler using rational Bernoulli(exp(-gamma))."""
    while True:
        if s == 1:
            u = 0
        else:
            while True:
                u_cand = rng.randrange(s)
                if _sample_bernoulli_exp(Fraction(u_cand, s), rng):
                    u = u_cand
                    break

        v = 0
        while _sample_bernoulli_exp_unit(rng):
            v += 1

        z = (u + s * v) // r
        sign_neg = rng.getrandbits(1) == 1
        if sign_neg and z == 0:
            continue
        return -z if sign_neg else z


def _sample_discrete_gaussian_cks20_exact(
    count: int,
    sigma: float,
    seed: Optional[int],
) -> Tuple[List[int], float]:
    """Pure-Python exact `fractions.Fraction` CKS20 discrete Gaussian sampler."""
    rng: random.Random = random.Random(int(seed)) if seed is not None else secrets.SystemRandom()

    sigma_frac = Fraction(str(sigma))
    sigma2 = sigma_frac * sigma_frac

    if sigma_frac >= 1:
        s = max(1, sigma_frac.numerator // sigma_frac.denominator)
        r = 1
    else:
        inv = Fraction(1, 1) / sigma_frac
        s = 1
        r = max(1, inv.numerator // inv.denominator)

    t = Fraction(s, r)
    center = sigma2 / t
    two_sigma2 = 2 * sigma2

    samples: List[int] = []
    outer_proposals = 0

    while len(samples) < count:
        outer_proposals += 1
        y = _sample_discrete_laplace_exact(s, r, rng)
        diff = abs(y) - center
        gamma = (diff * diff) / two_sigma2
        if _sample_bernoulli_exp(gamma, rng):
            samples.append(y)

    acceptance_rate = float(count) / float(max(1, outer_proposals))
    return samples, acceptance_rate


def _gaussian_sha256(
    samples: List[int],
    sigma: float,
    sensitivity: float,
    delta: float,
    rdp_alpha: float,
    rdp_epsilon: float,
    dp_epsilon: float,
) -> str:
    sample_digest = hashlib.sha256(
        ",".join(str(x) for x in samples).encode("utf-8")
    ).hexdigest()
    payload = (
        f"dgauss|n={len(samples)}|sigma={sigma:.12g}|sens={sensitivity:.12g}|"
        f"delta={delta:.12g}|alpha={rdp_alpha:.12g}|rdp={rdp_epsilon:.12g}|"
        f"dp={dp_epsilon:.12g}|samples={sample_digest}|thm={_DP_THEOREM_REF}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _fmt_e12(value: float) -> str:
    val = 0.0 if value == 0.0 else float(value)
    return f"{val:.12e}"


def _budget_sha256(
    steps: int,
    sigma: float,
    sensitivity: float,
    delta: float,
    rdp_alpha: float,
    per_step_rdp: float,
    total_rdp: float,
    dp_epsilon: float,
) -> str:
    payload = (
        f"dpbudget|steps={steps}|sigma={_fmt_e12(sigma)}|sens={_fmt_e12(sensitivity)}|"
        f"delta={_fmt_e12(delta)}|alpha={_fmt_e12(rdp_alpha)}|"
        f"per_rdp={_fmt_e12(per_step_rdp)}|tot_rdp={_fmt_e12(total_rdp)}|"
        f"dp_eps={_fmt_e12(dp_epsilon)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sample_discrete_gaussian(
    count: int = 1,
    sigma: float = 1.0,
    sensitivity: float = 1.0,
    delta: float = 1e-6,
    rdp_alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> DiscreteGaussianResult:
    """Sample exact CKS20 discrete Gaussian integers with certified Renyi-DP / (eps, delta)-DP bounds."""
    if isinstance(count, bool) or int(count) < 1:
        raise ValueError(f"count must be an integer >= 1, got {count!r}")
    n_count = int(count)

    sig, sens, dlt, alpha = _validate_dp_params(
        sigma=sigma,
        sensitivity=sensitivity,
        delta=delta,
        rdp_alpha=rdp_alpha,
        steps=1,
    )

    rs = get_rust_core()
    if rs is not None and hasattr(rs, "sample_discrete_gaussian"):
        raw = rs.sample_discrete_gaussian(n_count, sig, sens, dlt, alpha, seed)
        if isinstance(raw, dict):
            return DiscreteGaussianResult(
                samples=[int(x) for x in raw["samples"]],
                sigma=float(raw["sigma"]),
                sensitivity=float(raw["sensitivity"]),
                delta=float(raw["delta"]),
                rdp_alpha=float(raw["rdp_alpha"]),
                rdp_epsilon=float(raw["rdp_epsilon"]),
                dp_epsilon=float(raw["dp_epsilon"]),
                empirical_mean=float(raw["empirical_mean"]),
                empirical_variance=float(raw["empirical_variance"]),
                theoretical_variance_upper=float(raw["theoretical_variance_upper"]),
                acceptance_rate=float(raw["acceptance_rate"]),
                lean_theorem_ref=str(raw.get("lean_theorem_ref", _DP_THEOREM_REF)),
                backend=str(raw.get("backend", "acdso-core-rs")),
                certificate_sha256=str(raw["certificate_sha256"]),
            )

    samples, acceptance_rate = _sample_discrete_gaussian_cks20_exact(
        count=n_count,
        sigma=sig,
        seed=seed,
    )
    emp_mean = sum(samples) / float(n_count)
    if n_count > 1:
        emp_var = sum((float(x) - emp_mean) ** 2 for x in samples) / float(n_count - 1)
    else:
        emp_var = 0.0
    rdp_eps = (alpha * (sens * sens)) / (2.0 * sig * sig)
    dp_eps = rdp_eps + math.log(1.0 / dlt) / (alpha - 1.0)
    digest = _gaussian_sha256(
        samples=samples,
        sigma=sig,
        sensitivity=sens,
        delta=dlt,
        rdp_alpha=alpha,
        rdp_epsilon=rdp_eps,
        dp_epsilon=dp_eps,
    )

    return DiscreteGaussianResult(
        samples=samples,
        sigma=sig,
        sensitivity=sens,
        delta=dlt,
        rdp_alpha=alpha,
        rdp_epsilon=rdp_eps,
        dp_epsilon=dp_eps,
        empirical_mean=emp_mean,
        empirical_variance=emp_var,
        theoretical_variance_upper=sig * sig,
        acceptance_rate=acceptance_rate,
        lean_theorem_ref=_DP_THEOREM_REF,
        backend="python-native",
        certificate_sha256=digest,
    )


def compose_dp_gaussian_budget(
    sigma: float,
    sensitivity: float = 1.0,
    delta: float = 1e-6,
    steps: int = 1,
    rdp_alpha: Optional[float] = None,
) -> DPBudgetResult:
    """Compute homogeneous k-step Renyi-DP composition and optimal (eps, delta)-DP budget."""
    sig, sens, dlt, alpha = _validate_dp_params(
        sigma=sigma,
        sensitivity=sensitivity,
        delta=delta,
        rdp_alpha=rdp_alpha,
        steps=steps,
    )
    n_steps = int(steps)

    rs = get_rust_core()
    if rs is not None and hasattr(rs, "compute_dp_privacy_budget"):
        try:
            raw = rs.compute_dp_privacy_budget(sig, sens, dlt, alpha)
        except TypeError:
            raw = None
        if isinstance(raw, dict):
            res_sigma = float(raw.get("sigma", sig))
            res_sens = float(raw.get("sensitivity", sens))
            res_delta = float(raw.get("delta", dlt))
            res_alpha = float(raw.get("rdp_alpha", alpha))
            per_rdp = float(raw["rdp_epsilon"])
            tot_rdp = float(n_steps) * per_rdp
            if n_steps == 1:
                dp_eps = float(raw["dp_epsilon"])
            else:
                dp_eps = tot_rdp + math.log(1.0 / res_delta) / (res_alpha - 1.0)
            digest = _budget_sha256(
                steps=n_steps,
                sigma=res_sigma,
                sensitivity=res_sens,
                delta=res_delta,
                rdp_alpha=res_alpha,
                per_step_rdp=per_rdp,
                total_rdp=tot_rdp,
                dp_epsilon=dp_eps,
            )
            return DPBudgetResult(
                steps=n_steps,
                sigma=res_sigma,
                sensitivity=res_sens,
                delta=res_delta,
                rdp_alpha=res_alpha,
                per_step_rdp_epsilon=per_rdp,
                total_rdp_epsilon=tot_rdp,
                dp_epsilon=dp_eps,
                lean_theorem_ref=str(raw.get("lean_theorem_ref", _DP_THEOREM_REF)),
                backend=str(raw.get("backend", "acdso-core-rs")),
                certificate_sha256=digest,
            )

    per_step_rdp = (alpha * (sens * sens)) / (2.0 * sig * sig)
    total_rdp = float(n_steps) * per_step_rdp
    dp_eps = total_rdp + math.log(1.0 / dlt) / (alpha - 1.0)
    digest = _budget_sha256(
        steps=n_steps,
        sigma=sig,
        sensitivity=sens,
        delta=dlt,
        rdp_alpha=alpha,
        per_step_rdp=per_step_rdp,
        total_rdp=total_rdp,
        dp_epsilon=dp_eps,
    )

    return DPBudgetResult(
        steps=n_steps,
        sigma=sig,
        sensitivity=sens,
        delta=dlt,
        rdp_alpha=alpha,
        per_step_rdp_epsilon=per_step_rdp,
        total_rdp_epsilon=total_rdp,
        dp_epsilon=dp_eps,
        lean_theorem_ref=_DP_THEOREM_REF,
        backend="python-native",
        certificate_sha256=digest,
    )


def privatize_aggregate(
    value: float,
    sensitivity: float = 1.0,
    sigma: float = 1.0,
    delta: float = 1e-6,
    scale: float = 1.0,
    rdp_alpha: Optional[float] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Privatize a scalar aggregate on grid ``scale * Z`` with CKS20 discrete Gaussian noise."""
    raw_val = _require_finite("value", value)
    sc = _require_finite("scale", scale)
    if sc <= 0.0:
        raise ValueError(f"scale must be > 0.0, got {sc!r}")

    sig = _require_finite("sigma", sigma)
    sens = _require_finite("sensitivity", sensitivity)
    sigma_grid = sig / sc
    sens_grid = sens / sc

    res = sample_discrete_gaussian(
        count=1,
        sigma=sigma_grid,
        sensitivity=sens_grid,
        delta=delta,
        rdp_alpha=rdp_alpha,
        seed=seed,
    )
    quantized_raw = int(round(raw_val / sc))
    quantized_noise = int(res.samples[0])
    noisy_value = float(quantized_raw + quantized_noise) * sc

    return {
        "raw_value": raw_val,
        "noisy_value": noisy_value,
        "noise": float(quantized_noise) * sc,
        "quantized_noise": quantized_noise,
        "scale": sc,
        "sigma": sig,
        "sensitivity": sens,
        "delta": res.delta,
        "rdp_alpha": res.rdp_alpha,
        "rdp_epsilon": res.rdp_epsilon,
        "dp_epsilon": res.dp_epsilon,
        "lean_theorem_ref": res.lean_theorem_ref,
        "backend": res.backend,
        "certificate_sha256": res.certificate_sha256,
        "result": res,
    }


__all__ = [
    "sample_discrete_gaussian",
    "compose_dp_gaussian_budget",
    "privatize_aggregate",
]
