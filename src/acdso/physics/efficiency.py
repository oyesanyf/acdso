"""2D (T, theta) Efficiency Maps, Kinematic Threshold Freezing & Prong PID Diagnostics.

Implements the pre-unblinding detector-acceptance & particle-identification
workflow for neutrino charged-current hadron multiplicity analyses (e.g.,
MINERvA medium-energy nu_mu CC proton and charged-pion multiplicity):

- 2D `(T, theta)` simulated efficiency maps (`compute_efficiency_map_2d`) with
  weighted efficiency, Clopper-Pearson exact binomial 68% confidence intervals,
  and explicit polar blind-region handling (`70 deg <= theta <= 110 deg`).
- Quantitative plateau threshold freezing (`freeze_kinematic_thresholds`) to
  lock proton (`T_p`) and charged-pion (`T_pi`) thresholds before unblinding.
- Proton-score cut optimization maximizing `efficiency * purity` on simulation
  (`optimize_proton_score_cut`).
- Two-proton vertex-merging diagnostic (`analyze_two_proton_vertex_merging`)
  quantifying `P(N_reco = 1 | N_true,p = 2)` globally and vs. opening angle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import stats

DEFAULT_PROTON_KE_EDGES_MEV: Tuple[float, ...] = (
    0.0,
    50.0,
    75.0,
    100.0,
    125.0,
    150.0,
    200.0,
    300.0,
    500.0,
    1000.0,
)

DEFAULT_PION_KE_EDGES_MEV: Tuple[float, ...] = (
    0.0,
    20.0,
    35.0,
    50.0,
    75.0,
    100.0,
    150.0,
    250.0,
    500.0,
    1000.0,
)

DEFAULT_THETA_EDGES_DEG: Tuple[float, ...] = (
    0.0,
    20.0,
    40.0,
    55.0,
    70.0,
    110.0,
    130.0,
    150.0,
    180.0,
)


def _clopper_pearson_interval(
    k: float,
    n: float,
    *,
    confidence: float = 0.6826894921370859,
) -> Tuple[float, float]:
    """Compute Clopper-Pearson exact binomial confidence interval for ``k`` successes in ``n`` trials."""
    if n <= 0.0 or not math.isfinite(n) or not math.isfinite(k):
        return 0.0, 0.0
    k_clamped = min(max(float(k), 0.0), float(n))
    alpha = 1.0 - float(confidence)
    lo = 0.0 if k_clamped <= 0.0 else float(stats.beta.ppf(0.5 * alpha, k_clamped, n - k_clamped + 1.0))
    hi = 1.0 if k_clamped >= n else float(stats.beta.ppf(1.0 - 0.5 * alpha, k_clamped + 1.0, n - k_clamped))
    if not math.isfinite(lo):
        lo = 0.0
    if not math.isfinite(hi):
        hi = 1.0
    return float(max(0.0, min(lo, 1.0))), float(max(0.0, min(hi, 1.0)))


@dataclass(frozen=True)
class EfficiencyMap2D:
    """2D detector reconstruction efficiency map in kinetic energy ``T`` (MeV) and polar angle ``theta`` (deg)."""

    species: str
    ke_edges_mev: Tuple[float, ...]
    theta_edges_deg: Tuple[float, ...]
    true_counts: np.ndarray[Any, Any]
    reco_counts: np.ndarray[Any, Any]
    efficiency: np.ndarray[Any, Any]
    err_low: np.ndarray[Any, Any]
    err_high: np.ndarray[Any, Any]
    blind_theta_mask: np.ndarray[Any, Any]
    blind_theta_range: Tuple[float, float]
    overall_active_efficiency: float
    total_true_active: float
    total_reco_active: float

    @property
    def n_ke_bins(self) -> int:
        return len(self.ke_edges_mev) - 1

    @property
    def n_theta_bins(self) -> int:
        return len(self.theta_edges_deg) - 1

    @property
    def ke_centers_mev(self) -> np.ndarray[Any, Any]:
        e = np.asarray(self.ke_edges_mev, dtype=np.float64)
        return np.asarray(0.5 * (e[:-1] + e[1:]), dtype=np.float64)

    @property
    def theta_centers_deg(self) -> np.ndarray[Any, Any]:
        e = np.asarray(self.theta_edges_deg, dtype=np.float64)
        return np.asarray(0.5 * (e[:-1] + e[1:]), dtype=np.float64)

    def marginal_efficiency_vs_ke(self) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """Return active-angle marginal efficiency ``(eff, true_counts, reco_counts)`` vs. kinetic energy."""
        active = ~self.blind_theta_mask
        t_sum = np.sum(self.true_counts[:, active], axis=1)
        r_sum = np.sum(self.reco_counts[:, active], axis=1)
        eff = np.where(t_sum > 0.0, r_sum / np.where(t_sum > 0.0, t_sum, 1.0), 0.0)
        return (
            np.asarray(np.clip(eff, 0.0, 1.0), dtype=np.float64),
            np.asarray(t_sum, dtype=np.float64),
            np.asarray(r_sum, dtype=np.float64),
        )

    def to_dict(self) -> Dict[str, Any]:
        marg_eff, marg_true, marg_reco = self.marginal_efficiency_vs_ke()
        return {
            "species": self.species,
            "ke_edges_mev": [float(v) for v in self.ke_edges_mev],
            "theta_edges_deg": [float(v) for v in self.theta_edges_deg],
            "blind_theta_range_deg": [float(self.blind_theta_range[0]), float(self.blind_theta_range[1])],
            "overall_active_efficiency": float(self.overall_active_efficiency),
            "total_true_active": float(self.total_true_active),
            "total_reco_active": float(self.total_reco_active),
            "marginal_efficiency_vs_ke": [float(v) for v in marg_eff.tolist()],
            "marginal_true_vs_ke": [float(v) for v in marg_true.tolist()],
            "marginal_reco_vs_ke": [float(v) for v in marg_reco.tolist()],
            "efficiency_2d": [[float(v) for v in row] for row in self.efficiency.tolist()],
            "true_counts_2d": [[float(v) for v in row] for row in self.true_counts.tolist()],
            "reco_counts_2d": [[float(v) for v in row] for row in self.reco_counts.tolist()],
        }


def compute_efficiency_map_2d(
    true_ke_mev: Union[Sequence[float], np.ndarray[Any, Any]],
    true_theta_deg: Union[Sequence[float], np.ndarray[Any, Any]],
    is_reconstructed: Union[Sequence[bool], np.ndarray[Any, Any]],
    *,
    ke_edges_mev: Optional[Sequence[float]] = None,
    theta_edges_deg: Optional[Sequence[float]] = None,
    weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    species: str = "proton",
    blind_theta_range: Tuple[float, float] = (70.0, 110.0),
) -> EfficiencyMap2D:
    """Build a 2D ``(T, theta)`` simulated efficiency map for protons or charged pions.

    Parameters
    ----------
    true_ke_mev:
        True particle kinetic energy in MeV, shape ``(n_particles,)``.
    true_theta_deg:
        True particle polar angle relative to the neutrino beam in degrees, shape ``(n_particles,)``.
    is_reconstructed:
        Boolean mask indicating whether each true particle was reconstructed as a counted prong.
    ke_edges_mev:
        Kinetic energy bin edges in MeV (defaults to MINERvA proton or pion grid based on ``species``).
    theta_edges_deg:
        Polar angle bin edges in degrees (default includes exact ``[70, 110]`` blind zone).
    weights:
        Optional per-particle MC weights (must be finite and non-negative).
    species:
        Particle species label (e.g., ``"proton"`` or ``"pion"``).
    blind_theta_range:
        Polar-angle blind band ``(theta_min_deg, theta_max_deg)`` excluded from active acceptance.
    """
    ke = np.asarray(true_ke_mev, dtype=np.float64).ravel()
    th = np.asarray(true_theta_deg, dtype=np.float64).ravel()
    rec = np.asarray(is_reconstructed, dtype=bool).ravel()
    n_p = int(ke.size)
    if th.size != n_p or rec.size != n_p or n_p == 0:
        raise ValueError("true_ke_mev, true_theta_deg, and is_reconstructed must have matching non-zero length.")

    w = (
        np.ones(n_p, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel()
    )
    if w.size != n_p or not bool(np.isfinite(w).all()) or bool(np.any(w < 0.0)):
        raise ValueError("weights must be finite, non-negative, and match particle length.")

    sp_norm = str(species).strip().lower()
    if ke_edges_mev is None:
        ke_e = DEFAULT_PION_KE_EDGES_MEV if "pi" in sp_norm else DEFAULT_PROTON_KE_EDGES_MEV
    else:
        ke_e = tuple(float(v) for v in ke_edges_mev)
    th_e = DEFAULT_THETA_EDGES_DEG if theta_edges_deg is None else tuple(float(v) for v in theta_edges_deg)

    if len(ke_e) < 2 or any(ke_e[i + 1] <= ke_e[i] for i in range(len(ke_e) - 1)):
        raise ValueError(f"ke_edges_mev must have >= 2 strictly increasing values, got {ke_e}.")
    if len(th_e) < 2 or any(th_e[i + 1] <= th_e[i] for i in range(len(th_e) - 1)):
        raise ValueError(f"theta_edges_deg must have >= 2 strictly increasing values, got {th_e}.")

    valid = np.isfinite(ke) & np.isfinite(th)
    ke_arr = np.asarray(ke_e, dtype=np.float64)
    th_arr = np.asarray(th_e, dtype=np.float64)

    true_h, _, _ = np.histogram2d(ke[valid], th[valid], bins=[ke_arr, th_arr], weights=w[valid])
    reco_mask = valid & rec
    reco_h, _, _ = np.histogram2d(ke[reco_mask], th[reco_mask], bins=[ke_arr, th_arr], weights=w[reco_mask])

    # Effective trial counts n_eff = (sum w)^2 / sum(w^2) for weighted Clopper-Pearson intervals
    true_w2, _, _ = np.histogram2d(ke[valid], th[valid], bins=[ke_arr, th_arr], weights=(w[valid] ** 2))

    n_ke = len(ke_e) - 1
    n_th = len(th_e) - 1
    eff = np.zeros((n_ke, n_th), dtype=np.float64)
    err_lo = np.zeros((n_ke, n_th), dtype=np.float64)
    err_hi = np.zeros((n_ke, n_th), dtype=np.float64)

    for i in range(n_ke):
        for j in range(n_th):
            t_ij = float(true_h[i, j])
            r_ij = float(reco_h[i, j])
            if t_ij > 0.0:
                p_ij = min(max(r_ij / t_ij, 0.0), 1.0)
                eff[i, j] = p_ij
                w2_ij = float(true_w2[i, j])
                n_eff = (t_ij * t_ij) / w2_ij if w2_ij > 0.0 else t_ij
                lo, hi = _clopper_pearson_interval(p_ij * n_eff, n_eff)
                err_lo[i, j] = max(0.0, p_ij - lo)
                err_hi[i, j] = max(0.0, hi - p_ij)

    b_lo, b_hi = float(blind_theta_range[0]), float(blind_theta_range[1])
    th_centers = 0.5 * (th_arr[:-1] + th_arr[1:])
    blind_mask = np.asarray((th_centers >= b_lo) & (th_centers <= b_hi), dtype=bool)
    active_mask = ~blind_mask
    tot_true_act = float(np.sum(true_h[:, active_mask]))
    tot_reco_act = float(np.sum(reco_h[:, active_mask]))
    overall_eff = float(tot_reco_act / tot_true_act) if tot_true_act > 0.0 else 0.0

    return EfficiencyMap2D(
        species=str(species),
        ke_edges_mev=ke_e,
        theta_edges_deg=th_e,
        true_counts=np.asarray(true_h, dtype=np.float64),
        reco_counts=np.asarray(reco_h, dtype=np.float64),
        efficiency=eff,
        err_low=err_lo,
        err_high=err_hi,
        blind_theta_mask=blind_mask,
        blind_theta_range=(b_lo, b_hi),
        overall_active_efficiency=overall_eff,
        total_true_active=tot_true_act,
        total_reco_active=tot_reco_act,
    )


def freeze_kinematic_thresholds(
    eff_map: EfficiencyMap2D,
    *,
    min_efficiency: float = 0.20,
    min_true_counts: float = 10.0,
    provisional_threshold_mev: Optional[float] = None,
) -> Dict[str, Any]:
    """Quantitatively freeze the minimum kinetic-energy threshold ``T_min`` from a 2D ``(T, theta)`` efficiency map.

    Selects the lowest kinetic-energy bin edge above which every populated kinetic-energy
    bin in the active polar-angle region maintains marginal efficiency ``>= min_efficiency``.
    """
    if not (0.0 < float(min_efficiency) < 1.0):
        raise ValueError(f"min_efficiency must lie in (0, 1), got {min_efficiency}.")
    marg_eff, marg_true, _marg_reco = eff_map.marginal_efficiency_vs_ke()
    ke_edges = eff_map.ke_edges_mev
    n_ke = eff_map.n_ke_bins

    populated = marg_true >= float(min_true_counts)
    passing = populated & (marg_eff >= float(min_efficiency))

    # Find lowest index i such that bin i passes and no subsequent populated bin fails
    frozen_idx: Optional[int] = None
    for i in range(n_ke):
        if not bool(passing[i]):
            continue
        tail_pop = populated[i:]
        tail_pass = passing[i:]
        if bool(np.all(tail_pass[tail_pop])):
            frozen_idx = i
            break

    if frozen_idx is None:
        frozen_threshold = float(ke_edges[-1])
        plateau_eff = 0.0
        plateau_found = False
    else:
        frozen_threshold = float(ke_edges[frozen_idx])
        active_tail_true = float(np.sum(marg_true[frozen_idx:]))
        active_tail_reco = float(np.sum(eff_map.reco_counts[frozen_idx:, ~eff_map.blind_theta_mask]))
        plateau_eff = float(active_tail_reco / active_tail_true) if active_tail_true > 0.0 else 0.0
        plateau_found = True

    provisional_ok: Optional[bool] = None
    if provisional_threshold_mev is not None:
        provisional_ok = bool(plateau_found and float(provisional_threshold_mev) >= frozen_threshold)

    return {
        "species": eff_map.species,
        "min_efficiency_criterion": float(min_efficiency),
        "min_true_counts_criterion": float(min_true_counts),
        "blind_theta_range_deg": [float(eff_map.blind_theta_range[0]), float(eff_map.blind_theta_range[1])],
        "plateau_found": plateau_found,
        "frozen_ke_threshold_mev": frozen_threshold,
        "plateau_active_efficiency": plateau_eff,
        "provisional_threshold_mev": (
            float(provisional_threshold_mev) if provisional_threshold_mev is not None else None
        ),
        "provisional_threshold_acceptable": provisional_ok,
        "recommendation": (
            f"Freeze {eff_map.species} threshold at T > {frozen_threshold:.1f} MeV "
            f"(active plateau efficiency = {plateau_eff:.3f})"
            if plateau_found
            else f"No kinetic-energy plateau reached eff >= {min_efficiency:.2f}; raise threshold or widen bins."
        ),
        "ke_bin_summary": [
            {
                "ke_low_mev": float(ke_edges[i]),
                "ke_high_mev": float(ke_edges[i + 1]),
                "active_true_counts": float(marg_true[i]),
                "active_efficiency": float(marg_eff[i]),
                "passes": bool(passing[i]),
            }
            for i in range(n_ke)
        ],
    }


def optimize_proton_score_cut(
    proton_scores: Union[Sequence[float], np.ndarray[Any, Any]],
    is_true_proton: Union[Sequence[bool], np.ndarray[Any, Any]],
    *,
    weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    thresholds: Optional[Sequence[float]] = None,
    min_purity: float = 0.0,
    min_efficiency: float = 0.0,
) -> Dict[str, Any]:
    """Tune the proton PID score threshold on MC by maximizing ``efficiency * purity``."""
    scores = np.asarray(proton_scores, dtype=np.float64).ravel()
    is_p = np.asarray(is_true_proton, dtype=bool).ravel()
    n = int(scores.size)
    if is_p.size != n or n == 0:
        raise ValueError("proton_scores and is_true_proton must have matching non-zero length.")

    w = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel()
    )
    if w.size != n or not bool(np.isfinite(w).all()) or bool(np.any(w < 0.0)):
        raise ValueError("weights must be finite, non-negative, and match proton_scores length.")

    valid = np.isfinite(scores)
    scores_v = scores[valid]
    is_p_v = is_p[valid]
    w_v = w[valid]
    total_true_p = float(np.sum(w_v[is_p_v]))
    total_bg = float(np.sum(w_v[~is_p_v]))
    if total_true_p <= 0.0:
        raise ValueError("No true protons with positive weight found in sample.")

    if thresholds is None:
        lo_s = float(np.min(scores_v))
        hi_s = float(np.max(scores_v))
        cand_list = np.linspace(lo_s, hi_s, 41).tolist()
    else:
        cand_list = [float(t) for t in thresholds]

    curve: List[Dict[str, float]] = []
    best_entry: Optional[Dict[str, float]] = None
    best_fom = -1.0

    for thr in cand_list:
        sel = scores_v >= thr
        tp = float(np.sum(w_v[sel & is_p_v]))
        fp = float(np.sum(w_v[sel & (~is_p_v)]))
        eff = tp / total_true_p
        pur = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        fom = eff * pur
        entry = {
            "threshold": float(thr),
            "efficiency": float(eff),
            "purity": float(pur),
            "eff_times_purity": float(fom),
            "bg_rejection": float(1.0 - (fp / total_bg)) if total_bg > 0.0 else 1.0,
        }
        curve.append(entry)
        if pur >= float(min_purity) and eff >= float(min_efficiency) and fom > best_fom:
            best_fom = fom
            best_entry = entry

    if best_entry is None:
        best_entry = max(curve, key=lambda r: r["eff_times_purity"])

    return {
        "optimal_threshold": float(best_entry["threshold"]),
        "optimal_efficiency": float(best_entry["efficiency"]),
        "optimal_purity": float(best_entry["purity"]),
        "optimal_eff_times_purity": float(best_entry["eff_times_purity"]),
        "optimal_bg_rejection": float(best_entry["bg_rejection"]),
        "total_true_protons": total_true_p,
        "total_non_protons": total_bg,
        "scan_curve": curve,
    }


def analyze_two_proton_vertex_merging(
    true_n_protons: Union[Sequence[int], np.ndarray[Any, Any]],
    reco_n_prongs: Union[Sequence[int], np.ndarray[Any, Any]],
    *,
    opening_angle_deg: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
    angle_edges_deg: Sequence[float] = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0),
    weights: Optional[Union[Sequence[float], np.ndarray[Any, Any]]] = None,
) -> Dict[str, Any]:
    """Quantify vertex prong merging for true two-proton events: ``P(N_reco = 1 | N_true,p = 2)``.

    Directly evaluates Open Question #2 of the MINERvA multiplicity analysis plan:
    how frequently two true protons above threshold merge into a single reconstructed
    prong at the interaction vertex, globally and as a function of the two-proton
    opening angle ``Delta theta_{pp}``.
    """
    t_np = np.asarray(true_n_protons, dtype=np.int64).ravel()
    r_np = np.asarray(reco_n_prongs, dtype=np.int64).ravel()
    n = int(t_np.size)
    if r_np.size != n or n == 0:
        raise ValueError("true_n_protons and reco_n_prongs must have matching non-zero length.")

    w = (
        np.ones(n, dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64).ravel()
    )
    if w.size != n or not bool(np.isfinite(w).all()) or bool(np.any(w < 0.0)):
        raise ValueError("weights must be finite, non-negative, and match event length.")

    two_p = t_np == 2
    tot_2p = float(np.sum(w[two_p]))
    if tot_2p <= 0.0:
        return {
            "n_true_two_proton_events": 0.0,
            "merged_to_1_fraction": 0.0,
            "resolved_to_2_fraction": 0.0,
            "missed_to_0_fraction": 0.0,
            "overcounted_ge3_fraction": 0.0,
            "by_opening_angle": [],
        }

    w_m0 = float(np.sum(w[two_p & (r_np == 0)]))
    w_m1 = float(np.sum(w[two_p & (r_np == 1)]))
    w_m2 = float(np.sum(w[two_p & (r_np == 2)]))
    w_m3 = float(np.sum(w[two_p & (r_np >= 3)]))

    w2_tot = float(np.sum(w[two_p] ** 2))
    n_eff = (tot_2p * tot_2p) / w2_tot if w2_tot > 0.0 else tot_2p
    m1_frac = w_m1 / tot_2p
    lo_m1, hi_m1 = _clopper_pearson_interval(m1_frac * n_eff, n_eff)

    angle_bins: List[Dict[str, Any]] = []
    if opening_angle_deg is not None:
        ang = np.asarray(opening_angle_deg, dtype=np.float64).ravel()
        if ang.size != n:
            raise ValueError("opening_angle_deg must match event length.")
        edges = [float(e) for e in angle_edges_deg]
        for i in range(len(edges) - 1):
            a_lo, a_hi = edges[i], edges[i + 1]
            in_bin = two_p & np.isfinite(ang) & (ang >= a_lo) & (ang < a_hi)
            tot_b = float(np.sum(w[in_bin]))
            m1_b = float(np.sum(w[in_bin & (r_np == 1)]))
            m2_b = float(np.sum(w[in_bin & (r_np == 2)]))
            angle_bins.append(
                {
                    "angle_low_deg": a_lo,
                    "angle_high_deg": a_hi,
                    "true_2p_weight": tot_b,
                    "merged_to_1_fraction": (m1_b / tot_b) if tot_b > 0.0 else None,
                    "resolved_to_2_fraction": (m2_b / tot_b) if tot_b > 0.0 else None,
                }
            )

    return {
        "n_true_two_proton_events": tot_2p,
        "merged_to_1_fraction": float(m1_frac),
        "merged_to_1_ci68": [float(lo_m1), float(hi_m1)],
        "resolved_to_2_fraction": float(w_m2 / tot_2p),
        "missed_to_0_fraction": float(w_m0 / tot_2p),
        "overcounted_ge3_fraction": float(w_m3 / tot_2p),
        "by_opening_angle": angle_bins,
    }
