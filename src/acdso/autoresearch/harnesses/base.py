"""Immutable domain harness interface and shared loader utilities for ACDSO Autoresearch."""

from __future__ import annotations

import importlib.resources
import importlib.util
from abc import ABC, abstractmethod
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics, sanitize_clean_text

PROGRAMS_DIR: Path = Path(__file__).resolve().parent.parent / "programs"


def load_default_program_md(domain: str) -> str:
    """Load the packaged default ``program.md`` charter for ``domain`` (wheel & source safe)."""
    filename = f"{domain}.md"
    try:
        pkg_files = importlib.resources.files("acdso.autoresearch.programs")
        res = pkg_files.joinpath(filename)
        if res.is_file():
            return sanitize_clean_text(res.read_text(encoding="utf-8"))
    except Exception:
        pass
    fallback = PROGRAMS_DIR / filename
    if fallback.is_file():
        return sanitize_clean_text(fallback.read_text(encoding="utf-8"))
    return (
        f"# ACDSO Autoresearch Charter ({domain})\n\n"
        "Iteratively improve the single mutable target file while strictly preserving all "
        "immutable oracle files, blinding locks, and 5-bound production budgets.\n"
    )


def load_experiment_module(experiment_path: Path, module_name: str = "_acdso_ar_experiment") -> ModuleType:
    """Dynamically load a validated experiment.py inside the sandboxed worker subprocess."""
    spec = importlib.util.spec_from_file_location(module_name, str(experiment_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {experiment_path}")
    mod = importlib.util.module_from_spec(spec)
    loader: Any = spec.loader
    loader.exec_module(mod)
    return mod


class DomainHarness(ABC):
    """Immutable domain evaluation oracle contract for one ACDSO Autoresearch track."""

    domain: str = "tabular"
    mutable_target_relpath: str = "experiment.py"
    metric_name: str = "score"
    higher_is_better: bool = True
    preferred_llm_families: Tuple[str, ...] = ("qwen", "deepseek", "gemma")
    llm_expect_json: bool = True

    def default_program_md(self) -> str:
        return load_default_program_md(self.domain)

    def locked_signatures(self, oracle_state: Mapping[str, Any]) -> Tuple[str, ...]:
        """Optional locked signatures (used by ``formal_lean`` to lock theorem statements)."""
        raw = oracle_state.get("locked_signatures")
        if isinstance(raw, (list, tuple)):
            return tuple(str(x) for x in raw if str(x).strip())
        return ()

    @abstractmethod
    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        """Return the valid baseline source code for the single mutable target file."""

    @abstractmethod
    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        """Create immutable oracle data/splits (including sealed holdout) & return locked paths."""

    @abstractmethod
    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        """Evaluate the candidate inside the OS-contained worker subprocess."""

    @abstractmethod
    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        """Evaluate the final champion ONCE on the sealed holdout split at export time."""

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        """Return ordered ``(description, source_code)`` real domain mutations for offline/auto fallback."""
        return ()
