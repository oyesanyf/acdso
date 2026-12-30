"""Registry of all ACDSO Autoresearch domain tracks (12 selectable domain keys)."""

from __future__ import annotations

from typing import Dict, Type

from acdso.autoresearch.harnesses.anomaly import AnomalyHarness
from acdso.autoresearch.harnesses.astro import AstroDetrendHarness
from acdso.autoresearch.harnesses.base import DomainHarness, load_default_program_md
from acdso.autoresearch.harnesses.clustering import ClusteringHarness
from acdso.autoresearch.harnesses.decision import DecisionCausalHarness
from acdso.autoresearch.harnesses.formal_lean import FormalLeanHarness
from acdso.autoresearch.harnesses.llm_nano import LlmNanoHarness
from acdso.autoresearch.harnesses.minerva_mc import MinervaMCUnfoldingHarness
from acdso.autoresearch.harnesses.physics import PhysicsPinnHarness, PhysicsSymbolicHarness
from acdso.autoresearch.harnesses.ranking import RankingHarness
from acdso.autoresearch.harnesses.tabular import TabularHarness
from acdso.autoresearch.harnesses.timeseries import TimeSeriesHarness

_HARNESS_REGISTRY: Dict[str, Type[DomainHarness]] = {
    "tabular": TabularHarness,
    "timeseries": TimeSeriesHarness,
    "physics_pinn": PhysicsPinnHarness,
    "physics_symbolic": PhysicsSymbolicHarness,
    "astro_detrend": AstroDetrendHarness,
    "minerva_mc_unfolding": MinervaMCUnfoldingHarness,
    "formal_lean": FormalLeanHarness,
    "llm_nano": LlmNanoHarness,
    "anomaly": AnomalyHarness,
    "clustering": ClusteringHarness,
    "ranking": RankingHarness,
    "decision_causal": DecisionCausalHarness,
}


def get_domain_harness(domain: str) -> DomainHarness:
    """Instantiate the immutable domain oracle harness for ``domain``."""
    key = str(domain).strip().lower()
    cls = _HARNESS_REGISTRY.get(key)
    if cls is None:
        raise ValueError(f"Unknown autoresearch domain {domain!r}; available: {sorted(_HARNESS_REGISTRY)}")
    return cls()


__all__ = [
    "DomainHarness",
    "TabularHarness",
    "TimeSeriesHarness",
    "PhysicsPinnHarness",
    "PhysicsSymbolicHarness",
    "AstroDetrendHarness",
    "MinervaMCUnfoldingHarness",
    "FormalLeanHarness",
    "LlmNanoHarness",
    "AnomalyHarness",
    "ClusteringHarness",
    "RankingHarness",
    "DecisionCausalHarness",
    "get_domain_harness",
    "load_default_program_md",
]
