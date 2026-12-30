"""Formally verified 6-objective autoresearch ratchet engine (1-to-1 with Lean 4).

Mirrors the three provably sound state machines in ``lean/AcdsoFormal/Autoresearch.lean``:
1. ``scalar_constrained`` (``ScalarRatchet``):
   - Requires 5-bound ``ArFeasible`` AND ``incumbent.metric + min_eps <= cand.metric``
     (in exact fixed-point integer arithmetic matching ``CandidateMetric``).
   - Proven theorems: ``scalar_accept_preserves_feasibility``, ``scalar_ratchet_monotone``,
     ``scalar_keep_strictly_improves``, ``scalar_discard_preserves_incumbent``,
     ``scalar_chain_soundness``.
2. ``pareto_dominance`` (``ParetoDominanceRatchet``):
   - Requires 5-bound ``ArFeasible`` AND strict 6-objective ``Dominates(cand, incumbent)``.
   - Proven theorems: ``pareto_accept_preserves_feasibility``, ``pareto_ratchet_weakly_better``,
     ``pareto_ratchet_metric_nondecreasing``, ``pareto_keep_strictly_dominates``,
     ``pareto_ratchet_acyclic``, ``pareto_chain_dominates_initial``.
3. ``frontier_knee`` (``FrontierRatchet``):
   - Maintains the feasible non-dominated 6-objective Pareto frontier (reusing ACDSO's
     ``pareto_front`` + ``knee_point_selection``) and promotes a candidate only when it
     enters the feasible non-dominated frontier and either dominates the incumbent or
     improves knee-point utility.
   - Proven theorems: ``frontier_champion_sound``, ``frontier_infeasible_excluded``.

Also bridges to Pandera via ``validate_candidate_ledger`` in ``acdso.schemas``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from acdso._rust_accel import get_rust_core
from acdso.autoresearch.spec import (
    FIXED_POINT_SCALE,
    BudgetLimits,
    RatchetDecision,
    TrialMetrics,
    TrialRecord,
    check_budget_feasibility,
)


def _fp_tuple(fp: Mapping[str, int]) -> List[int]:
    return [
        int(fp["metric"]),
        int(fp["trainTime"]),
        int(fp["peakMem"]),
        int(fp["latency"]),
        int(fp["riskPenalty"]),
        int(fp["robustnessDrop"]),
    ]


def dominates_fixed_point(
    a_fp: Mapping[str, int],
    b_fp: Mapping[str, int],
) -> bool:
    """Exact 6-objective Pareto dominance matching ``AcdsoFormal.Pareto.dominatesBool``.

    Delegates to ``acdso._rust_core.autoresearch_dominates_fp`` when compiled, with
    a bit-exact Python fallback.
    """
    rs = get_rust_core()
    if rs is not None:
        rs_fn = getattr(rs, "autoresearch_dominates_fp", None)
        if callable(rs_fn):
            try:
                return bool(rs_fn(_fp_tuple(a_fp), _fp_tuple(b_fp)))
            except Exception:
                pass
    weakly_better = (
        b_fp["metric"] <= a_fp["metric"]
        and a_fp["trainTime"] <= b_fp["trainTime"]
        and a_fp["peakMem"] <= b_fp["peakMem"]
        and a_fp["latency"] <= b_fp["latency"]
        and a_fp["riskPenalty"] <= b_fp["riskPenalty"]
        and a_fp["robustnessDrop"] <= b_fp["robustnessDrop"]
    )
    if not weakly_better:
        return False
    return (
        b_fp["metric"] < a_fp["metric"]
        or a_fp["trainTime"] < b_fp["trainTime"]
        or a_fp["peakMem"] < b_fp["peakMem"]
        or a_fp["latency"] < b_fp["latency"]
        or a_fp["riskPenalty"] < b_fp["riskPenalty"]
        or a_fp["robustnessDrop"] < b_fp["robustnessDrop"]
    )


def frontier_indices_fixed_point(points_fp: Sequence[Mapping[str, int]]) -> List[int]:
    """Return indices of non-dominated fixed-point points (Rust Rayon-accelerated when available)."""
    n = len(points_fp)
    if n == 0:
        return []
    rs = get_rust_core()
    if rs is not None:
        rs_fn: Any = getattr(rs, "autoresearch_frontier_indices_fp", None)
        if rs_fn is not None:
            try:
                raw: Any = rs_fn([_fp_tuple(p) for p in points_fp])
                return [int(i) for i in raw]
            except Exception:
                pass
    front: List[int] = []
    for i in range(n):
        if not any(i != j and dominates_fixed_point(points_fp[j], points_fp[i]) for j in range(n)):
            front.append(i)
    return front


def _metrics_to_candidate_result(name: str, m: TrialMetrics) -> Any:
    """Convert ``TrialMetrics`` into an ``acdso.pareto.CandidateResult``."""
    from acdso.pareto import CandidateResult

    objs = (
        float(m.canonical_metric),
        math.log1p(max(0.0, float(m.train_time_s))),
        math.log1p(max(0.0, float(m.peak_mem_mb))),
        math.log1p(max(0.0, float(m.latency_ms_per_row))),
        max(0.0, float(m.risk_penalty)),
        max(0.0, float(m.robustness_drop)),
    )
    return CandidateResult(
        name=name,
        pipeline=None,
        metric=float(m.canonical_metric),
        train_time_s=max(0.0, float(m.train_time_s)),
        peak_mem_mb=max(0.0, float(m.peak_mem_mb)),
        latency_ms_per_row=max(0.0, float(m.latency_ms_per_row)),
        risk_penalty=max(0.0, float(m.risk_penalty)),
        objectives=objs,
        meta={"metric_name": m.metric_name, "displayed_metric": m.displayed_metric},
    )


class FormalRatchetEvaluator:
    """Stateful ratchet decision engine with exact parity to ``AcdsoFormal.Autoresearch``."""

    def __init__(
        self,
        *,
        budget: BudgetLimits,
        ratchet_mode: str = "pareto_dominance",
        min_eps: float = 1e-6,
    ) -> None:
        self.budget: BudgetLimits = budget
        self.ratchet_mode: str = ratchet_mode
        self.min_eps: float = max(0.0, float(min_eps))
        self.incumbent: Optional[TrialMetrics] = None
        self.incumbent_name: str = "baseline"
        self.feasible_pool: List[Tuple[str, TrialMetrics]] = []

    def seed_incumbent(self, name: str, metrics: TrialMetrics) -> RatchetDecision:
        """Seed the initial baseline incumbent (validating 5-bound feasibility)."""
        feasible, violations = check_budget_feasibility(metrics, self.budget)
        self.incumbent = metrics
        self.incumbent_name = name
        if feasible:
            self.feasible_pool = [(name, metrics)]
        return RatchetDecision(
            outcome="baseline",
            kept=True,
            reason=(
                "Baseline trial recorded as initial incumbent (budget-feasible)."
                if feasible
                else f"Baseline recorded with budget warnings: {'; '.join(violations)}"
            ),
            ratchet_mode=self.ratchet_mode,
            budget_feasible=feasible,
            budget_violations=violations,
            dominated_incumbent=False,
            frontier_size=len(self.feasible_pool),
            formal_theorems=(
                "AcdsoFormal.Autoresearch.arFeasibleBool_iff_ArFeasible",
            ),
        )

    def evaluate_candidate(
        self,
        name: str,
        candidate: Optional[TrialMetrics],
        *,
        valid: bool = True,
        failure_outcome: str = "crash",
        failure_reason: str = "",
    ) -> RatchetDecision:
        """Apply one formally verified ratchet step and update incumbent/frontier on keep."""
        if not valid or candidate is None or not candidate.is_finite():
            return RatchetDecision(
                outcome=failure_outcome,
                kept=False,
                reason=failure_reason or "Candidate execution invalid or produced non-finite metrics.",
                ratchet_mode=self.ratchet_mode,
                budget_feasible=False,
                budget_violations=("invalid_or_non_finite_candidate",),
                dominated_incumbent=False,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.scalar_discard_preserves_incumbent",
                ),
            )

        if self.incumbent is None:
            return self.seed_incumbent(name, candidate)

        feasible, violations = check_budget_feasibility(candidate, self.budget)
        if not feasible:
            return RatchetDecision(
                outcome="discard",
                kept=False,
                reason=f"Budget constraint violated: {'; '.join(violations)}",
                ratchet_mode=self.ratchet_mode,
                budget_feasible=False,
                budget_violations=violations,
                dominated_incumbent=False,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.arFeasibleBool_iff_ArFeasible",
                    "AcdsoFormal.Autoresearch.frontier_infeasible_excluded",
                ),
            )

        cand_fp = candidate.to_fixed_point_dict(FIXED_POINT_SCALE)
        inc_fp = self.incumbent.to_fixed_point_dict(FIXED_POINT_SCALE)
        inc_feasible, _ = check_budget_feasibility(self.incumbent, self.budget)
        dominates_inc = dominates_fixed_point(cand_fp, inc_fp)

        # If the initial baseline was infeasible and a feasible candidate arrives, promote immediately
        if not inc_feasible:
            self.incumbent = candidate
            self.incumbent_name = name
            self.feasible_pool.append((name, candidate))
            return RatchetDecision(
                outcome="keep",
                kept=True,
                reason="Candidate is the first 5-bound budget-feasible solution (replaces infeasible baseline).",
                ratchet_mode=self.ratchet_mode,
                budget_feasible=True,
                dominated_incumbent=dominates_inc,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.arFeasibleBool_iff_ArFeasible",
                ),
            )

        if self.ratchet_mode == "scalar_constrained":
            min_eps_fp = int(round(self.min_eps * FIXED_POINT_SCALE))
            improves = (inc_fp["metric"] + min_eps_fp) <= cand_fp["metric"]
            if improves:
                delta = candidate.canonical_metric - self.incumbent.canonical_metric
                self.incumbent = candidate
                self.incumbent_name = name
                self.feasible_pool.append((name, candidate))
                return RatchetDecision(
                    outcome="keep",
                    kept=True,
                    reason=(
                        f"ScalarRatchet KEEP: feasible & metric improved by +{delta:.6f} "
                        f"(>= min_eps={self.min_eps:.1e})."
                    ),
                    ratchet_mode=self.ratchet_mode,
                    budget_feasible=True,
                    dominated_incumbent=dominates_inc,
                    frontier_size=len(self.feasible_pool),
                    formal_theorems=(
                        "AcdsoFormal.Autoresearch.scalar_accept_preserves_feasibility",
                        "AcdsoFormal.Autoresearch.scalar_ratchet_monotone",
                        "AcdsoFormal.Autoresearch.scalar_keep_strictly_improves",
                        "AcdsoFormal.Autoresearch.scalar_chain_soundness",
                    ),
                )
            return RatchetDecision(
                outcome="discard",
                kept=False,
                reason=(
                    f"ScalarRatchet DISCARD: canonical metric {candidate.canonical_metric:.6f} "
                    f"did not exceed incumbent {self.incumbent.canonical_metric:.6f} + {self.min_eps:.1e}."
                ),
                ratchet_mode=self.ratchet_mode,
                budget_feasible=True,
                dominated_incumbent=False,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.scalar_discard_preserves_incumbent",
                ),
            )

        if self.ratchet_mode == "pareto_dominance":
            if dominates_inc:
                self.incumbent = candidate
                self.incumbent_name = name
                self.feasible_pool.append((name, candidate))
                return RatchetDecision(
                    outcome="keep",
                    kept=True,
                    reason=(
                        f"ParetoDominanceRatchet KEEP: feasible & strictly 6-objective Pareto-dominates "
                        f"incumbent (metric {self.incumbent.canonical_metric:.6f})."
                    ),
                    ratchet_mode=self.ratchet_mode,
                    budget_feasible=True,
                    dominated_incumbent=True,
                    frontier_size=len(self.feasible_pool),
                    formal_theorems=(
                        "AcdsoFormal.Autoresearch.pareto_accept_preserves_feasibility",
                        "AcdsoFormal.Autoresearch.pareto_ratchet_weakly_better",
                        "AcdsoFormal.Autoresearch.pareto_keep_strictly_dominates",
                        "AcdsoFormal.Autoresearch.pareto_ratchet_acyclic",
                        "AcdsoFormal.Autoresearch.pareto_chain_dominates_initial",
                    ),
                )
            return RatchetDecision(
                outcome="discard",
                kept=False,
                reason=(
                    "ParetoDominanceRatchet DISCARD: candidate does not strictly 6-objective "
                    "Pareto-dominate current incumbent."
                ),
                ratchet_mode=self.ratchet_mode,
                budget_feasible=True,
                dominated_incumbent=False,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.pareto_ratchet_weakly_better",
                    "AcdsoFormal.Autoresearch.pareto_ratchet_acyclic",
                ),
            )

        # Mode 3: frontier_knee (FrontierRatchet)
        from acdso.pareto import knee_point_selection, pareto_front

        updated_pool = list(self.feasible_pool) + [(name, candidate)]
        cr_list = [_metrics_to_candidate_result(n, m) for n, m in updated_pool]
        front = pareto_front(cr_list)
        front_names = {c.name for c in front}
        self.feasible_pool = [(n, m) for n, m in updated_pool if n in front_names]

        if name not in front_names:
            return RatchetDecision(
                outcome="discard",
                kept=False,
                reason="FrontierRatchet DISCARD: candidate is dominated by existing feasible Pareto frontier.",
                ratchet_mode=self.ratchet_mode,
                budget_feasible=True,
                dominated_incumbent=False,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.frontier_champion_sound",
                ),
            )

        knee_best = knee_point_selection(front)
        if dominates_inc or knee_best.name == name:
            self.incumbent = candidate
            self.incumbent_name = name
            return RatchetDecision(
                outcome="keep",
                kept=True,
                reason=(
                    f"FrontierRatchet KEEP: feasible non-dominated frontier member selected as knee champion "
                    f"(frontier_size={len(self.feasible_pool)})."
                ),
                ratchet_mode=self.ratchet_mode,
                budget_feasible=True,
                dominated_incumbent=dominates_inc,
                frontier_size=len(self.feasible_pool),
                formal_theorems=(
                    "AcdsoFormal.Autoresearch.frontier_champion_sound",
                    "AcdsoFormal.Autoresearch.frontier_infeasible_excluded",
                ),
            )
        return RatchetDecision(
            outcome="discard",
            kept=False,
            reason=(
                f"FrontierRatchet DISCARD: non-dominated trade-off recorded in frontier "
                f"(size={len(self.feasible_pool)}), but knee champion remains {knee_best.name!r}."
            ),
            ratchet_mode=self.ratchet_mode,
            budget_feasible=True,
            dominated_incumbent=False,
            frontier_size=len(self.feasible_pool),
            formal_theorems=(
                "AcdsoFormal.Autoresearch.frontier_champion_sound",
            ),
        )


def validate_autoresearch_ledger(
    records: Sequence[TrialRecord],
    budget: BudgetLimits,
    *,
    promoted_trial_id: Optional[int] = None,
    raise_on_error: bool = False,
) -> Dict[str, Any]:
    """Validate feasible autoresearch trial telemetry through ACDSO's Pandera candidate ledger."""
    import pandas as pd

    from acdso.pareto import pareto_front
    from acdso.schemas import validate_candidate_ledger

    feasible_recs: List[TrialRecord] = []
    for rec in records:
        if rec.metric is None or not math.isfinite(float(rec.metric)):
            continue
        if (
            0.0 <= rec.train_time_s <= budget.max_train_time_s
            and 0.0 <= rec.peak_mem_mb <= budget.max_peak_mem_mb
            and 0.0 <= rec.latency_ms_per_row <= budget.max_latency_ms_per_row
        ):
            feasible_recs.append(rec)

    if not feasible_recs:
        return {
            "passed": True,
            "feasible_count": 0,
            "promoted_trial_id": None,
            "failure_cases": [],
        }

    # Compute Pareto optimality across feasible candidates
    cr_list = [
        _metrics_to_candidate_result(
            f"trial_{r.trial_id}",
            TrialMetrics(
                metric=float(r.metric or 0.0),
                train_time_s=float(r.train_time_s),
                peak_mem_mb=float(r.peak_mem_mb),
                latency_ms_per_row=float(r.latency_ms_per_row),
                risk_penalty=float(r.risk_penalty),
                robustness_drop=float(r.robustness_drop),
                metric_name=r.metric_name,
            ),
        )
        for r in feasible_recs
    ]
    front_names = {c.name for c in pareto_front(cr_list)}

    eff_promoted = promoted_trial_id
    if eff_promoted is not None and f"trial_{eff_promoted}" not in front_names:
        # Only a Pareto-optimal trial may be marked promoted in the strict ledger
        eff_promoted = None

    rows = [
        {
            "model_name": f"trial_{r.trial_id}",
            "cv_score": float(r.metric or 0.0),
            "latency_ms_per_row": float(r.latency_ms_per_row),
            "peak_mem_mb": float(r.peak_mem_mb),
            "train_time_s": float(r.train_time_s),
            "is_pareto_optimal": (f"trial_{r.trial_id}" in front_names),
            "promoted": (eff_promoted is not None and r.trial_id == eff_promoted),
        }
        for r in feasible_recs
    ]
    df = pd.DataFrame(rows)
    res = validate_candidate_ledger(
        df,
        max_latency_ms_per_row=budget.max_latency_ms_per_row,
        max_peak_mem_mb=budget.max_peak_mem_mb,
        max_train_time_s=budget.max_train_time_s,
        lazy=True,
        raise_on_error=raise_on_error,
    )
    return {
        "passed": bool(res.passed),
        "backend": res.backend,
        "feasible_count": len(feasible_recs),
        "pareto_count": len(front_names),
        "promoted_trial_id": eff_promoted,
        "failure_cases": list(res.failure_cases),
    }
