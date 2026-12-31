"""ACDSO formal verification, SLT bounds, DP discrete Gaussian sampling, and Lean 4 bridge."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

if TYPE_CHECKING:
    from acdso.formal.astro_cert import (
        ASTRO_THEOREM_MANIFEST,
        evaluate_astro_spec_mirror,
        merge_fleet_verdict_formal,
        packet_to_lean_spec,
        undiluted_depth_ppm_exact,
        verify_astro_candidate_lean,
    )
    from acdso.formal.lean_bridge import (
        LeanInteractiveEnv,
        detect_lean_toolchain,
        export_proof_dataset,
        extract_proof_states,
        verify_lean_project,
    )
    from acdso.formal.lean_provisioner import (
        detect_lean_astro_certifier,
        ensure_astro_certifier_binary,
        provision_lean_toolchain,
    )
    from acdso.formal.privacy import (
        compose_dp_gaussian_budget,
        privatize_aggregate,
        sample_discrete_gaussian,
    )
    from acdso.formal.slt import (
        certify_estimator_risk,
        certify_slt_generalization,
    )
    from acdso.formal.types import (
        DiscreteGaussianResult,
        DPBudgetResult,
        LeanInteractiveStep,
        LeanVerificationReport,
        ProofStateRecord,
        ProofStepRecord,
        SLTCertificate,
        ToolchainCapability,
    )

_LAZY_SUBMODULES = frozenset({
    "types",
    "slt",
    "privacy",
    "lean_bridge",
    "lean_provisioner",
    "astro_cert",
})

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    "ToolchainCapability": ("acdso.formal.types", "ToolchainCapability"),
    "SLTCertificate": ("acdso.formal.types", "SLTCertificate"),
    "DiscreteGaussianResult": ("acdso.formal.types", "DiscreteGaussianResult"),
    "DPBudgetResult": ("acdso.formal.types", "DPBudgetResult"),
    "ProofStepRecord": ("acdso.formal.types", "ProofStepRecord"),
    "ProofStateRecord": ("acdso.formal.types", "ProofStateRecord"),
    "LeanInteractiveStep": ("acdso.formal.types", "LeanInteractiveStep"),
    "LeanVerificationReport": ("acdso.formal.types", "LeanVerificationReport"),
    "certify_slt_generalization": ("acdso.formal.slt", "certify_slt_generalization"),
    "certify_estimator_risk": ("acdso.formal.slt", "certify_estimator_risk"),
    "sample_discrete_gaussian": ("acdso.formal.privacy", "sample_discrete_gaussian"),
    "compose_dp_gaussian_budget": ("acdso.formal.privacy", "compose_dp_gaussian_budget"),
    "privatize_aggregate": ("acdso.formal.privacy", "privatize_aggregate"),
    "detect_lean_toolchain": ("acdso.formal.lean_bridge", "detect_lean_toolchain"),
    "extract_proof_states": ("acdso.formal.lean_bridge", "extract_proof_states"),
    "export_proof_dataset": ("acdso.formal.lean_bridge", "export_proof_dataset"),
    "LeanInteractiveEnv": ("acdso.formal.lean_bridge", "LeanInteractiveEnv"),
    "verify_lean_project": ("acdso.formal.lean_bridge", "verify_lean_project"),
    "detect_lean_astro_certifier": ("acdso.formal.lean_provisioner", "detect_lean_astro_certifier"),
    "ensure_astro_certifier_binary": ("acdso.formal.lean_provisioner", "ensure_astro_certifier_binary"),
    "provision_lean_toolchain": ("acdso.formal.lean_provisioner", "provision_lean_toolchain"),
    "ASTRO_THEOREM_MANIFEST": ("acdso.formal.astro_cert", "ASTRO_THEOREM_MANIFEST"),
    "evaluate_astro_spec_mirror": ("acdso.formal.astro_cert", "evaluate_astro_spec_mirror"),
    "merge_fleet_verdict_formal": ("acdso.formal.astro_cert", "merge_fleet_verdict_formal"),
    "packet_to_lean_spec": ("acdso.formal.astro_cert", "packet_to_lean_spec"),
    "undiluted_depth_ppm_exact": ("acdso.formal.astro_cert", "undiluted_depth_ppm_exact"),
    "verify_astro_candidate_lean": ("acdso.formal.astro_cert", "verify_astro_candidate_lean"),
}


def __getattr__(name: str) -> Any:
    """Lazy import for `acdso.formal` public symbols and submodules."""
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> List[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ToolchainCapability",
    "SLTCertificate",
    "DiscreteGaussianResult",
    "DPBudgetResult",
    "ProofStepRecord",
    "ProofStateRecord",
    "LeanInteractiveStep",
    "LeanVerificationReport",
    "certify_slt_generalization",
    "certify_estimator_risk",
    "sample_discrete_gaussian",
    "compose_dp_gaussian_budget",
    "privatize_aggregate",
    "detect_lean_toolchain",
    "extract_proof_states",
    "export_proof_dataset",
    "LeanInteractiveEnv",
    "verify_lean_project",
    "detect_lean_astro_certifier",
    "ensure_astro_certifier_binary",
    "provision_lean_toolchain",
    "ASTRO_THEOREM_MANIFEST",
    "evaluate_astro_spec_mirror",
    "merge_fleet_verdict_formal",
    "packet_to_lean_spec",
    "undiluted_depth_ppm_exact",
    "verify_astro_candidate_lean",
]
