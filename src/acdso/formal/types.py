"""Typed dataclass schemas for ACDSO formal verification, SLT, DP sampling, and Lean bridge."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional


@dataclass
class ToolchainCapability:
    """Detected Lean 4 / Lake / leangate / Rust backend capabilities."""

    lean_available: bool
    lake_available: bool
    lean_path: Optional[str]
    lake_path: Optional[str]
    lean_version: Optional[str]
    lake_version: Optional[str]
    leangate_available: bool
    rust_core_available: bool
    execution_mode: Literal["lean_toolchain", "native_fallback"]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SLTCertificate:
    """Statistical learning theory generalization, minimax, and Weyl perturbation certificate."""

    n_samples: int
    n_features: int
    hypothesis_complexity: float
    empirical_risk: float
    confidence_delta: float
    value_range: float
    generalization_gap_bound: float
    risk_upper_bound: float
    minimax_rate_bound: float
    min_singular_value: float
    perturbation_frobenius: float
    perturbed_stability_margin: float
    matrix_stable: bool
    certified: bool
    lean_theorem_ref: str
    backend: str
    certificate_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiscreteGaussianResult:
    """Certified CKS20 discrete Gaussian sample vector and Renyi-DP / (eps, delta)-DP metadata."""

    samples: List[int]
    sigma: float
    sensitivity: float
    delta: float
    rdp_alpha: float
    rdp_epsilon: float
    dp_epsilon: float
    empirical_mean: float
    empirical_variance: float
    theoretical_variance_upper: float
    acceptance_rate: float
    lean_theorem_ref: str
    backend: str
    certificate_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DPBudgetResult:
    """Composed Renyi-DP and (eps, delta)-DP privacy budget for discrete Gaussian mechanisms."""

    steps: int
    sigma: float
    sensitivity: float
    delta: float
    rdp_alpha: float
    per_step_rdp_epsilon: float
    total_rdp_epsilon: float
    dp_epsilon: float
    lean_theorem_ref: str
    backend: str
    certificate_sha256: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProofStepRecord:
    """Single tactic step and goal transition extracted from a Lean 4 proof."""

    step_index: int
    tactic: str
    line_number: int
    goals_before: List[str]
    goals_after: List[str]
    status: Literal["progressed", "solved", "error", "static_parsed"]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProofStateRecord:
    """Structured declaration and proof-state trace extracted from Lean 4 source."""

    file_path: str
    theorem_name: str
    declaration_kind: Literal["theorem", "lemma", "def", "example"]
    statement: str
    tactics: List[str]
    proof_steps: List[ProofStepRecord]
    dependencies: List[str]
    has_sorry: bool
    custom_axioms: List[str]
    goal_source: Literal["lean_compiler", "static_ast_analysis"]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LeanInteractiveStep:
    """Single observation returned by `LeanInteractiveEnv.reset` or `LeanInteractiveEnv.step`."""

    step_index: int
    tactic: str
    goals: List[str]
    reward: float
    done: bool
    error: Optional[str]
    goal_source: Literal["lean_compiler", "static_ast_analysis"]
    info: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class LeanVerificationReport:
    """Project-wide Lean 4 hygiene, build, and axiom-audit verification report."""

    passed: bool
    mode: Literal["lean_toolchain_and_hygiene", "native_hygiene_only"]
    lean_compiled: bool
    files_checked: List[str]
    theorems_verified: List[str]
    sorry_count: int
    forbidden_tokens: List[Dict[str, Any]]
    custom_axioms: List[str]
    diagnostics: List[str]
    lean_stdout: str
    lean_stderr: str
    capability: ToolchainCapability

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


__all__ = [
    "ToolchainCapability",
    "SLTCertificate",
    "DiscreteGaussianResult",
    "DPBudgetResult",
    "ProofStepRecord",
    "ProofStateRecord",
    "LeanInteractiveStep",
    "LeanVerificationReport",
]
