"""Candidate mutation proposer: Local Multi-Model LLM Fusion + Deterministic Mutator fallback.

- Uses ``LocalLLMFusionEngine.deliberate_proposal`` with:
  * Strict 400ms Ollama probe & runtime free RAM/VRAM anti-OOM model sizing.
  * Domain-aware ``preferred_families`` (``("goedel", "deepseek", "qwen")`` for
    ``formal_lean`` so ``Goedel-Prover-V2-8B-GGUF`` is prioritized automatically).
  * ``expect_json=False`` for ``formal_lean`` (no Ollama JSON grammar corruption on
    Lean 4 proof blocks) and strict JSON extraction for Python tracks.
  * Zero external cloud egress.
- Every LLM-synthesized candidate is immediately audited by ``validate_experiment_code_ast``;
  when the local LLM is unreachable or produces an invalid edit under ``proposer_mode="auto"``,
  cleanly falls back to the explicitly labeled ``deterministic_mutator`` (zero fake outputs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from acdso.autoresearch.ast_policy import validate_experiment_code_ast
from acdso.autoresearch.harnesses.base import DomainHarness
from acdso.autoresearch.spec import (
    AutoresearchConfig,
    TrialRecord,
    sanitize_clean_text,
    strict_json_dumps,
)

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_LEAN_FENCE_RE = re.compile(r"```(?:lean4|lean)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class ProposalResult:
    """One proposed candidate edit ready for AST verification & sandbox execution."""

    code: str
    description: str
    backend: str
    participating_models: Tuple[str, ...] = ()
    participating_families: Tuple[str, ...] = ()
    latencies_ms: Dict[str, float] = field(default_factory=dict)
    memory_telemetry: Dict[str, Any] = field(default_factory=dict)
    fallback_used: bool = False
    ast_rejected_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "description": self.description,
            "backend": self.backend,
            "participating_models": list(self.participating_models),
            "participating_families": list(self.participating_families),
            "latencies_ms": dict(self.latencies_ms),
            "memory_telemetry": dict(self.memory_telemetry),
            "fallback_used": self.fallback_used,
            "ast_rejected_reason": self.ast_rejected_reason,
        }


def _extract_code_from_llm(raw_code: str, domain: str) -> str:
    text = sanitize_clean_text(raw_code).strip()
    if not text:
        return ""
    pat = _LEAN_FENCE_RE if domain == "formal_lean" else _PY_FENCE_RE
    m = pat.search(text)
    if m and m.group(1).strip():
        return m.group(1).strip()
    return text


class AutoresearchProposer:
    """Proposes single-file experiment edits using LocalLLMFusionEngine or deterministic mutations."""

    def __init__(
        self,
        *,
        config: AutoresearchConfig,
        harness: DomainHarness,
    ) -> None:
        self.config: AutoresearchConfig = config
        self.harness: DomainHarness = harness
        self._det_candidates: Tuple[Tuple[str, str], ...] = tuple(
            harness.deterministic_candidates(config)
        )

    def _propose_deterministic(
        self,
        *,
        trial_index: int,
        current_code: str,
        ast_rejected_reason: Optional[str] = None,
        fallback_used: bool = False,
    ) -> ProposalResult:
        if self._det_candidates:
            idx = max(0, int(trial_index) - 1) % len(self._det_candidates)
            desc, code = self._det_candidates[idx]
            return ProposalResult(
                code=code,
                description=desc,
                backend="deterministic_mutator",
                fallback_used=fallback_used,
                ast_rejected_reason=ast_rejected_reason,
            )
        return ProposalResult(
            code=current_code,
            description=f"deterministic_mutator baseline repeat (trial {trial_index})",
            backend="deterministic_mutator",
            fallback_used=fallback_used,
            ast_rejected_reason=ast_rejected_reason,
        )

    def propose(
        self,
        *,
        trial_index: int,
        program_md: str,
        current_code: str,
        history: Sequence[TrialRecord],
        locked_signatures: Sequence[str] = (),
    ) -> ProposalResult:
        """Produce the next candidate file content for ``trial_index``."""
        mode = self.config.proposer_mode
        if mode == "deterministic_mutator":
            return self._propose_deterministic(
                trial_index=trial_index,
                current_code=current_code,
                fallback_used=False,
            )

        from acdso.swarm.llm_fusion import FusionConfig, LocalLLMFusionEngine

        fcfg = FusionConfig(
            ollama_base_url=self.config.ollama_base_url,
            openai_base_url=self.config.openai_base_url,
            allow_ollama=True,
            max_proposers=2 if self.config.tier == "fast_gpu" else 3,
            temperature=0.25,
            chat_timeout_sec=min(45.0, max(15.0, self.config.budget.time_budget_s)),
        )
        engine = LocalLLMFusionEngine(fcfg)

        recent_rows = [
            {
                "trial_id": r.trial_id,
                "status": r.status,
                "metric": r.metric,
                "train_time_s": round(r.train_time_s, 3),
                "peak_mem_mb": round(r.peak_mem_mb, 2),
                "description": r.description,
                "error": r.error,
            }
            for r in list(history)[-6:]
        ]

        if self.harness.domain == "formal_lean":
            sys_prompt = (
                "You are an expert Lean 4 formal verification prover inside ACDSO Autoresearch. "
                "Output ONLY a complete valid Lean 4 file inside a ```lean4 ... ``` block. "
                "Keep all locked theorem signatures verbatim. NEVER use sorry, admit, sorryAx, "
                "native_decide, unsafe, or custom axiom declarations."
            )
            user_prompt = (
                f"Charter:\n{program_md[:1800]}\n\n"
                f"Recent trial history:\n{strict_json_dumps(recent_rows, indent=2)}\n\n"
                f"Current {self.harness.mutable_target_relpath}:\n```lean4\n{current_code}\n```\n\n"
                "Propose an improved, shorter or cleaner Lean 4 proof preserving all locked theorem signatures."
            )
        else:
            sys_prompt = (
                "You are an autonomous scientific research engineer inside ACDSO Autoresearch. "
                "Return strict JSON with keys {\"description\": str, \"hypothesis\": str, \"code\": str} "
                f"where `code` is the complete replacement for `{self.harness.mutable_target_relpath}`. "
                "Use ONLY pure numeric/ML allowlisted libraries (no os, sys, subprocess, socket, open, eval, exec)."
            )
            user_prompt = (
                f"Domain: {self.harness.domain} | Metric: {self.harness.metric_name} "
                f"({'higher' if self.harness.higher_is_better else 'lower'} is better)\n"
                f"Charter:\n{program_md[:1800]}\n\n"
                f"Recent trial history:\n{strict_json_dumps(recent_rows, indent=2)}\n\n"
                f"Current {self.harness.mutable_target_relpath}:\n```python\n{current_code}\n```\n\n"
                "Propose one concrete algorithmic or hyperparameter improvement that stays within "
                f"budget (time<={self.config.budget.max_train_time_s}s, mem<={self.config.budget.max_peak_mem_mb}MB)."
            )

        out = engine.deliberate_proposal(
            task_name=f"autoresearch_{self.harness.domain}",
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            evidence_summary=strict_json_dumps(recent_rows),
            output_schema_hint='{"description": "...", "hypothesis": "...", "code": "..."}',
            tier=self.config.tier,
            expect_json=self.harness.llm_expect_json,
            preferred_families=self.harness.preferred_llm_families,
        )

        backend = str(out.get("backend", "deterministic_fallback"))
        raw_res = out.get("result")
        res: Mapping[str, Any] = raw_res if isinstance(raw_res, Mapping) else {}
        raw_code = str(res.get("code", ""))
        extracted = _extract_code_from_llm(raw_code, self.harness.domain)
        desc = sanitize_clean_text(str(res.get("description") or f"LLM fusion proposal (trial {trial_index})")).strip()

        if backend != "deterministic_fallback" and extracted:
            ast_check = validate_experiment_code_ast(
                extracted,
                domain=self.harness.domain,
                locked_signatures=locked_signatures,
            )
            if ast_check.valid:
                return ProposalResult(
                    code=extracted,
                    description=desc[:240],
                    backend=backend,
                    participating_models=tuple(str(m) for m in out.get("participating_models", [])),
                    participating_families=tuple(str(f) for f in out.get("participating_families", [])),
                    latencies_ms={
                        str(k): float(v)
                        for k, v in (out.get("latencies_ms") or {}).items()
                        if isinstance(v, (int, float))
                    },
                    memory_telemetry=dict(out.get("memory_telemetry") or {}),
                    fallback_used=False,
                )
            rej_reason = "; ".join(ast_check.violations[:3])
            if mode == "llm_fusion":
                return ProposalResult(
                    code=extracted,
                    description=f"AST-rejected LLM proposal: {desc[:180]}",
                    backend=backend,
                    participating_models=tuple(str(m) for m in out.get("participating_models", [])),
                    participating_families=tuple(str(f) for f in out.get("participating_families", [])),
                    fallback_used=False,
                    ast_rejected_reason=rej_reason,
                )
            return self._propose_deterministic(
                trial_index=trial_index,
                current_code=current_code,
                ast_rejected_reason=rej_reason,
                fallback_used=True,
            )

        if mode == "llm_fusion":
            raise RuntimeError(
                f"proposer_mode='llm_fusion' requested, but no local LLM produced a valid proposal (backend={backend})."
            )
        return self._propose_deterministic(
            trial_index=trial_index,
            current_code=current_code,
            ast_rejected_reason=f"llm_backend_unavailable:{backend}",
            fallback_used=True,
        )
