"""ACDSO Autoresearch Engine: Formally Verified, OS-Contained Autonomous Experiment Loop.

Implements Karpathy's immutable-oracle + single-mutable-file + ``program.md`` + fixed
wall-clock budget + Git ratchet + ``results.tsv`` architecture across 7 ACDSO scientific
and ML tracks, preserving sub-1s cold import latency via PEP 562 lazy attribute loading.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, Dict, Tuple

if TYPE_CHECKING:
    from acdso.autoresearch.adapter import (
        AutoresearchAdapter,
        AutoresearchClassifier,
        AutoresearchPipelineEstimator,
        AutoresearchRegressor,
    )
    from acdso.autoresearch.agent import AutoresearchAgent
    from acdso.autoresearch.ast_policy import AstPolicyResult, validate_experiment_code_ast
    from acdso.autoresearch.engine import AutoresearchEngine, load_session_summary
    from acdso.autoresearch.git_ratchet import (
        GitRatchetError,
        GitRatchetWorkspace,
        build_oracle_manifest,
        verify_oracle_manifest,
    )
    from acdso.autoresearch.harnesses import get_domain_harness, load_default_program_md
    from acdso.autoresearch.proposer import AutoresearchProposer, ProposalResult
    from acdso.autoresearch.ratchet import (
        FormalRatchetEvaluator,
        dominates_fixed_point,
        validate_autoresearch_ledger,
    )
    from acdso.autoresearch.sandbox import (
        SandboxContainmentError,
        SandboxExecutionResult,
        run_sandboxed_trial,
        win32_job_struct_size,
    )
    from acdso.autoresearch.spec import (
        DOMAIN_NAMES,
        FORBIDDEN_AUTORESEARCH_DIRECTIVES,
        PROPOSER_MODES,
        RATCHET_MODES,
        SANDBOX_BACKENDS,
        AutoresearchConfig,
        BudgetLimits,
        RatchetDecision,
        TrialMetrics,
        TrialRecord,
        append_results_tsv,
        read_results_tsv,
        validate_charter_text,
        validate_directive_token,
    )

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DOMAIN_NAMES": ("acdso.autoresearch.spec", "DOMAIN_NAMES"),
    "RATCHET_MODES": ("acdso.autoresearch.spec", "RATCHET_MODES"),
    "SANDBOX_BACKENDS": ("acdso.autoresearch.spec", "SANDBOX_BACKENDS"),
    "PROPOSER_MODES": ("acdso.autoresearch.spec", "PROPOSER_MODES"),
    "FORBIDDEN_AUTORESEARCH_DIRECTIVES": ("acdso.autoresearch.spec", "FORBIDDEN_AUTORESEARCH_DIRECTIVES"),
    "BudgetLimits": ("acdso.autoresearch.spec", "BudgetLimits"),
    "AutoresearchConfig": ("acdso.autoresearch.spec", "AutoresearchConfig"),
    "TrialMetrics": ("acdso.autoresearch.spec", "TrialMetrics"),
    "TrialRecord": ("acdso.autoresearch.spec", "TrialRecord"),
    "RatchetDecision": ("acdso.autoresearch.spec", "RatchetDecision"),
    "validate_charter_text": ("acdso.autoresearch.spec", "validate_charter_text"),
    "validate_directive_token": ("acdso.autoresearch.spec", "validate_directive_token"),
    "append_results_tsv": ("acdso.autoresearch.spec", "append_results_tsv"),
    "read_results_tsv": ("acdso.autoresearch.spec", "read_results_tsv"),
    "AstPolicyResult": ("acdso.autoresearch.ast_policy", "AstPolicyResult"),
    "validate_experiment_code_ast": ("acdso.autoresearch.ast_policy", "validate_experiment_code_ast"),
    "SandboxContainmentError": ("acdso.autoresearch.sandbox", "SandboxContainmentError"),
    "SandboxExecutionResult": ("acdso.autoresearch.sandbox", "SandboxExecutionResult"),
    "run_sandboxed_trial": ("acdso.autoresearch.sandbox", "run_sandboxed_trial"),
    "win32_job_struct_size": ("acdso.autoresearch.sandbox", "win32_job_struct_size"),
    "GitRatchetError": ("acdso.autoresearch.git_ratchet", "GitRatchetError"),
    "GitRatchetWorkspace": ("acdso.autoresearch.git_ratchet", "GitRatchetWorkspace"),
    "build_oracle_manifest": ("acdso.autoresearch.git_ratchet", "build_oracle_manifest"),
    "verify_oracle_manifest": ("acdso.autoresearch.git_ratchet", "verify_oracle_manifest"),
    "FormalRatchetEvaluator": ("acdso.autoresearch.ratchet", "FormalRatchetEvaluator"),
    "dominates_fixed_point": ("acdso.autoresearch.ratchet", "dominates_fixed_point"),
    "validate_autoresearch_ledger": ("acdso.autoresearch.ratchet", "validate_autoresearch_ledger"),
    "AutoresearchProposer": ("acdso.autoresearch.proposer", "AutoresearchProposer"),
    "ProposalResult": ("acdso.autoresearch.proposer", "ProposalResult"),
    "AutoresearchEngine": ("acdso.autoresearch.engine", "AutoresearchEngine"),
    "load_session_summary": ("acdso.autoresearch.engine", "load_session_summary"),
    "AutoresearchAdapter": ("acdso.autoresearch.adapter", "AutoresearchAdapter"),
    "AutoresearchPipelineEstimator": ("acdso.autoresearch.adapter", "AutoresearchPipelineEstimator"),
    "AutoresearchClassifier": ("acdso.autoresearch.adapter", "AutoresearchClassifier"),
    "AutoresearchRegressor": ("acdso.autoresearch.adapter", "AutoresearchRegressor"),
    "AutoresearchAgent": ("acdso.autoresearch.agent", "AutoresearchAgent"),
    "get_domain_harness": ("acdso.autoresearch.harnesses", "get_domain_harness"),
    "load_default_program_md": ("acdso.autoresearch.harnesses", "load_default_program_md"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AstPolicyResult",
    "AutoresearchAdapter",
    "AutoresearchAgent",
    "AutoresearchClassifier",
    "AutoresearchConfig",
    "AutoresearchEngine",
    "AutoresearchPipelineEstimator",
    "AutoresearchProposer",
    "AutoresearchRegressor",
    "BudgetLimits",
    "DOMAIN_NAMES",
    "FORBIDDEN_AUTORESEARCH_DIRECTIVES",
    "FormalRatchetEvaluator",
    "GitRatchetError",
    "GitRatchetWorkspace",
    "PROPOSER_MODES",
    "ProposalResult",
    "RATCHET_MODES",
    "RatchetDecision",
    "SANDBOX_BACKENDS",
    "SandboxContainmentError",
    "SandboxExecutionResult",
    "TrialMetrics",
    "TrialRecord",
    "append_results_tsv",
    "build_oracle_manifest",
    "dominates_fixed_point",
    "get_domain_harness",
    "load_default_program_md",
    "load_session_summary",
    "read_results_tsv",
    "run_sandboxed_trial",
    "validate_autoresearch_ledger",
    "validate_charter_text",
    "validate_directive_token",
    "validate_experiment_code_ast",
    "verify_oracle_manifest",
    "win32_job_struct_size",
]
