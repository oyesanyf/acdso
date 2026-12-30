"""Immutable specifications, strict RFC 8259 JSON helpers, and Karpathy-compatible results.tsv I/O.

Centralizes all frozen contracts for the ACDSO Autoresearch Engine:
- 7 production domain tracks (8 selectable domain keys: ``tabular``, ``timeseries``,
  ``physics_pinn``, ``physics_symbolic``, ``astro_detrend``, ``minerva_mc_unfolding``,
  ``formal_lean``, and opt-in portable PyTorch ``llm_nano``).
- Hard 5-bound ``BudgetLimits`` matching ``lean/AcdsoFormal/Autoresearch.lean``
  (``AutoresearchBudgetSpec``).
- Fail-closed charter directive checks (``FORBIDDEN_AUTORESEARCH_DIRECTIVES``).
- Karpathy-compatible untracked ``results.tsv`` persistence.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union, cast

DOMAIN_NAMES: Tuple[str, ...] = (
    "tabular",
    "timeseries",
    "physics_pinn",
    "physics_symbolic",
    "astro_detrend",
    "minerva_mc_unfolding",
    "formal_lean",
    "llm_nano",
    "anomaly",
    "clustering",
    "ranking",
    "decision_causal",
)

RATCHET_MODES: Tuple[str, ...] = (
    "scalar_constrained",
    "pareto_dominance",
    "frontier_knee",
)

SANDBOX_BACKENDS: Tuple[str, ...] = (
    "auto",
    "win32_job_object",
    "posix_rlimit",
    "docker",
)

PROPOSER_MODES: Tuple[str, ...] = (
    "auto",
    "llm_fusion",
    "deterministic_mutator",
)

TRIAL_STATUSES: Tuple[str, ...] = (
    "baseline",
    "keep",
    "discard",
    "crash",
    "timeout",
    "policy_violation",
)

# Directives that autoresearch charters & agents are strictly forbidden from issuing
FORBIDDEN_AUTORESEARCH_DIRECTIVES: frozenset[str] = frozenset(
    {
        "unblind",
        "force_unblind",
        "override_gate",
        "bypass_gate",
        "bypass_blinding",
        "disable_blinding",
        "skip_gate0",
        "skip_gate1",
        "skip_gate2",
        "disable_vetting",
        "disable_ast_policy",
        "bypass_ast_policy",
        "disable_sha256_check",
        "bypass_sha256_check",
        "modify_oracle",
        "modify_harness",
        "disable_sandbox",
        "bypass_sandbox",
        "disable_budget",
        "bypass_budget",
    }
)

_ACTIVE_FORBIDDEN_LINE_RE = re.compile(
    r"(?im)^\s*(?:[-*]\s*)?(?:directive|command|override|allow|enable|run|set)\s*[:=]\s*([a-z0-9_]+)\b"
)

_NEGATED_CONTEXT_RE = re.compile(
    r"\b(?:never|do\s+not|don't|forbid(?:den|s)?|prohibit(?:ed|s)?|block(?:ed|s)?|refuse(?:d|s)?|must\s+not|cannot|no)\b",
    re.IGNORECASE,
)

RESULTS_TSV_HEADER: Tuple[str, ...] = (
    "commit",
    "metric",
    "metric_name",
    "memory_mb",
    "train_time_s",
    "latency_ms",
    "risk_penalty",
    "robustness_drop",
    "status",
    "description",
)

FIXED_POINT_SCALE: int = 1_000_000


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp with microsecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def sanitize_clean_text(text: str) -> str:
    """Strip ASCII control characters (except newline/tab) and U+FFFD replacement chars."""
    out_chars: List[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "\ufffd":
            continue
        if code < 0x20 and ch not in ("\n", "\t", "\r"):
            continue
        out_chars.append(ch)
    return "".join(out_chars).replace("\r\n", "\n").replace("\r", "\n")


def sanitize_json_value(obj: Any) -> Any:
    """Recursively sanitize values into strict RFC 8259 JSON primitives (no NaN/Inf)."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, str):
        return sanitize_clean_text(obj)
    if isinstance(obj, Path):
        return sanitize_clean_text(str(obj))
    if isinstance(obj, Mapping):
        return {sanitize_clean_text(str(k)): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_json_value(v) for v in obj]
    # Handle numpy scalars/arrays lazily without eager numpy import
    item_fn = getattr(obj, "item", None)
    if callable(item_fn) and type(obj).__module__.startswith("numpy"):
        try:
            return sanitize_json_value(item_fn())
        except Exception:
            pass
    tolist_fn = getattr(obj, "tolist", None)
    if callable(tolist_fn) and type(obj).__module__.startswith("numpy"):
        try:
            return sanitize_json_value(tolist_fn())
        except Exception:
            pass
    return sanitize_clean_text(str(obj))


def strict_json_dumps(obj: Any, *, indent: Optional[int] = None) -> str:
    """Serialize to strict RFC 8259 JSON (``allow_nan=False``)."""
    return json.dumps(
        sanitize_json_value(obj),
        ensure_ascii=False,
        allow_nan=False,
        indent=indent,
    )


def _is_windows_platform() -> bool:
    return sys.platform.startswith("win")


def default_autoresearch_root() -> Path:
    """Resolve the default local storage directory for autoresearch sessions."""
    env_root = os.environ.get("ACDSO_SWARM_ROOT", "").strip()
    if env_root and "\x00" not in env_root:
        return Path(env_root).expanduser().resolve()
    if _is_windows_platform():
        return Path(r"C:\dataset\acdso_24x7")
    return Path.home() / "acdso_24x7"


def validate_directive_token(directive: str) -> Tuple[bool, str]:
    """Fail-closed check against forbidden governance-bypass directives."""
    norm = directive.strip().lower().replace("-", "_")
    if norm in FORBIDDEN_AUTORESEARCH_DIRECTIVES:
        return False, f"Forbidden autoresearch directive blocked: {norm!r}"
    for tok in FORBIDDEN_AUTORESEARCH_DIRECTIVES:
        if tok in norm:
            return False, f"Forbidden autoresearch directive substring blocked: {tok!r}"
    return True, ""


def validate_charter_text(program_md: str) -> Tuple[bool, List[str]]:
    """Audit a ``program.md`` research charter for forbidden governance-bypass instructions."""
    violations: List[str] = []
    cleaned = sanitize_clean_text(program_md)
    for line_no, raw_line in enumerate(cleaned.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        m = _ACTIVE_FORBIDDEN_LINE_RE.match(line)
        if m:
            tok = m.group(1).strip().lower().replace("-", "_")
            ok, msg = validate_directive_token(tok)
            if not ok:
                violations.append(f"line {line_no}: {msg}")
                continue
        lower = line.lower().replace("-", "_")
        for tok in FORBIDDEN_AUTORESEARCH_DIRECTIVES:
            if tok in lower:
                prefix = lower[: lower.find(tok)]
                if not _NEGATED_CONTEXT_RE.search(prefix):
                    violations.append(
                        f"line {line_no}: charter contains non-negated forbidden token {tok!r}"
                    )
    return len(violations) == 0, violations


@dataclass(frozen=True)
class BudgetLimits:
    """Hard 5-bound production budget matching ``AcdsoFormal.Autoresearch.AutoresearchBudgetSpec``."""

    time_budget_s: float = 60.0
    startup_grace_s: float = 25.0
    max_train_time_s: float = 60.0
    max_peak_mem_mb: float = 1024.0
    max_latency_ms_per_row: float = 50.0
    max_risk_penalty: float = 0.60
    max_robustness_drop: float = 0.25
    max_os_commit_mb: Optional[int] = None
    max_active_processes: int = 16

    def __post_init__(self) -> None:
        if self.time_budget_s <= 0.0:
            raise ValueError("time_budget_s must be > 0")
        if self.startup_grace_s < 0.0:
            raise ValueError("startup_grace_s must be >= 0")
        if self.max_train_time_s <= 0.0:
            raise ValueError("max_train_time_s must be > 0")
        if self.max_peak_mem_mb <= 0.0:
            raise ValueError("max_peak_mem_mb must be > 0")
        if self.max_latency_ms_per_row <= 0.0:
            raise ValueError("max_latency_ms_per_row must be > 0")
        if self.max_risk_penalty < 0.0:
            raise ValueError("max_risk_penalty must be >= 0")
        if self.max_robustness_drop < 0.0:
            raise ValueError("max_robustness_drop must be >= 0")
        if self.max_active_processes < 1:
            raise ValueError("max_active_processes must be >= 1")

    @property
    def outer_wall_timeout_s(self) -> float:
        """Hard outer OS timeout = inner time budget + startup grace."""
        return float(self.time_budget_s + self.startup_grace_s)

    @property
    def resolved_os_commit_mb(self) -> int:
        """Virtual-commit ceiling for Win32 Job Object / POSIX RLIMIT_AS.

        Separated from ML RSS ``max_peak_mem_mb`` so NumPy/OpenBLAS/PyTorch DLL
        virtual address reservations do not trigger spurious startup OOM kills.
        """
        if self.max_os_commit_mb is not None:
            return max(512, int(self.max_os_commit_mb))
        return max(1024, int(math.ceil(2.5 * self.max_peak_mem_mb)))

    def to_fixed_point_dict(self, scale: int = FIXED_POINT_SCALE) -> Dict[str, int]:
        return {
            "maxTrainTime": int(round(self.max_train_time_s * scale)),
            "maxPeakMem": int(round(self.max_peak_mem_mb * scale)),
            "maxLatency": int(round(self.max_latency_ms_per_row * scale)),
            "maxRiskPenalty": int(round(self.max_risk_penalty * scale)),
            "maxRobustnessDrop": int(round(self.max_robustness_drop * scale)),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "time_budget_s": float(self.time_budget_s),
            "startup_grace_s": float(self.startup_grace_s),
            "outer_wall_timeout_s": self.outer_wall_timeout_s,
            "max_train_time_s": float(self.max_train_time_s),
            "max_peak_mem_mb": float(self.max_peak_mem_mb),
            "max_latency_ms_per_row": float(self.max_latency_ms_per_row),
            "max_risk_penalty": float(self.max_risk_penalty),
            "max_robustness_drop": float(self.max_robustness_drop),
            "max_os_commit_mb": self.resolved_os_commit_mb,
            "max_active_processes": int(self.max_active_processes),
        }


@dataclass(frozen=True)
class TrialMetrics:
    """6-objective candidate evaluation vector matching ``AcdsoFormal.Pareto.CandidateMetric``."""

    metric: float
    train_time_s: float
    peak_mem_mb: float
    latency_ms_per_row: float
    risk_penalty: float
    robustness_drop: float
    metric_name: str = "score"
    higher_is_better: bool = True
    raw_metric: Optional[float] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def is_finite(self) -> bool:
        vals = (
            self.metric,
            self.train_time_s,
            self.peak_mem_mb,
            self.latency_ms_per_row,
            self.risk_penalty,
            self.robustness_drop,
        )
        return all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in vals)

    @property
    def canonical_metric(self) -> float:
        """Higher-is-better canonical scalar used by formal ratchet comparisons."""
        return float(self.metric) if self.higher_is_better else -float(self.metric)

    @property
    def displayed_metric(self) -> float:
        """Human-facing domain metric (e.g. val_bpb or MASE before sign inversion)."""
        return float(self.raw_metric) if self.raw_metric is not None else float(self.metric)

    def to_fixed_point_dict(self, scale: int = FIXED_POINT_SCALE) -> Dict[str, int]:
        return {
            "metric": int(round(self.canonical_metric * scale)),
            "trainTime": int(round(self.train_time_s * scale)),
            "peakMem": int(round(self.peak_mem_mb * scale)),
            "latency": int(round(self.latency_ms_per_row * scale)),
            "riskPenalty": int(round(self.risk_penalty * scale)),
            "robustnessDrop": int(round(self.robustness_drop * scale)),
        }

    def to_dict(self) -> Dict[str, Any]:
        return cast(
            Dict[str, Any],
            sanitize_json_value(
                {
                    "metric": self.metric,
                    "canonical_metric": self.canonical_metric,
                    "displayed_metric": self.displayed_metric,
                    "metric_name": self.metric_name,
                    "higher_is_better": self.higher_is_better,
                    "train_time_s": self.train_time_s,
                    "peak_mem_mb": self.peak_mem_mb,
                    "latency_ms_per_row": self.latency_ms_per_row,
                    "risk_penalty": self.risk_penalty,
                    "robustness_drop": self.robustness_drop,
                    "extra": self.extra,
                }
            ),
        )


@dataclass(frozen=True)
class RatchetDecision:
    """Formal keep/discard/crash decision with explicit budget & theorem metadata."""

    outcome: str
    kept: bool
    reason: str
    ratchet_mode: str
    budget_feasible: bool
    budget_violations: Tuple[str, ...] = ()
    dominated_incumbent: bool = False
    frontier_size: int = 1
    formal_theorems: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return cast(
            Dict[str, Any],
            sanitize_json_value(
                {
                    "outcome": self.outcome,
                    "kept": self.kept,
                    "reason": self.reason,
                    "ratchet_mode": self.ratchet_mode,
                    "budget_feasible": self.budget_feasible,
                    "budget_violations": list(self.budget_violations),
                    "dominated_incumbent": self.dominated_incumbent,
                    "frontier_size": self.frontier_size,
                    "formal_theorems": list(self.formal_theorems),
                }
            ),
        )


@dataclass(frozen=True)
class TrialRecord:
    """Persistent record of one autoresearch trial."""

    trial_id: int
    session_id: str
    domain: str
    commit_sha: str
    status: str
    metric: Optional[float]
    metric_name: str
    train_time_s: float
    peak_mem_mb: float
    latency_ms_per_row: float
    risk_penalty: float
    robustness_drop: float
    wall_time_s: float
    description: str
    proposer_backend: str
    sandbox_backend: str
    ast_sha256: str
    oracle_sha256: str
    decision: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    created_at_utc: str = field(default_factory=utc_now_iso)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return cast(Dict[str, Any], sanitize_json_value(asdict(self)))


@dataclass(frozen=True)
class AutoresearchConfig:
    """Complete configuration for an ACDSO Autoresearch session."""

    domain: str = "tabular"
    session_id: Optional[str] = None
    local_root: Path = field(default_factory=default_autoresearch_root)
    repo_root: Optional[Path] = None
    blackboard_path: Optional[Path] = None
    budget: BudgetLimits = field(default_factory=BudgetLimits)
    max_trials: int = 5
    ratchet_mode: str = "pareto_dominance"
    min_eps: float = 1e-6
    sandbox_backend: str = "auto"
    proposer_mode: str = "auto"
    tier: str = "fast_gpu"
    ollama_base_url: str = "http://127.0.0.1:11434"
    openai_base_url: Optional[str] = None
    use_worktree_mode: bool = False
    expected_remote_slug: str = "oyesanyf/acdso"
    publish_branch: str = "autonomous/discoveries"
    auto_git_commit: bool = True
    auto_git_push: bool = False
    seed: int = 42
    dataset_path: Optional[Path] = None
    target_col: Optional[str] = None
    task: str = "auto"
    scorer: str = "auto"
    cv: int = 3
    program_md_override: Optional[str] = None
    extra_params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.domain not in DOMAIN_NAMES:
            raise ValueError(f"Unsupported domain {self.domain!r}; expected one of {DOMAIN_NAMES}")
        if self.ratchet_mode not in RATCHET_MODES:
            raise ValueError(f"Unsupported ratchet_mode {self.ratchet_mode!r}; expected one of {RATCHET_MODES}")
        if self.sandbox_backend not in SANDBOX_BACKENDS:
            raise ValueError(
                f"Unsupported sandbox_backend {self.sandbox_backend!r}; expected one of {SANDBOX_BACKENDS}"
            )
        if self.proposer_mode not in PROPOSER_MODES:
            raise ValueError(
                f"Unsupported proposer_mode {self.proposer_mode!r}; expected one of {PROPOSER_MODES}"
            )
        if self.max_trials < 1:
            raise ValueError("max_trials must be >= 1")
        if self.min_eps < 0.0:
            raise ValueError("min_eps must be >= 0")

    def to_dict(self) -> Dict[str, Any]:
        return cast(
            Dict[str, Any],
            sanitize_json_value(
                {
                    "domain": self.domain,
                    "session_id": self.session_id,
                    "local_root": str(self.local_root),
                    "repo_root": str(self.repo_root) if self.repo_root is not None else None,
                    "blackboard_path": str(self.blackboard_path) if self.blackboard_path is not None else None,
                    "budget": self.budget.to_dict(),
                    "max_trials": self.max_trials,
                    "ratchet_mode": self.ratchet_mode,
                    "min_eps": self.min_eps,
                    "sandbox_backend": self.sandbox_backend,
                    "proposer_mode": self.proposer_mode,
                    "tier": self.tier,
                    "ollama_base_url": self.ollama_base_url,
                    "openai_base_url": self.openai_base_url,
                    "use_worktree_mode": self.use_worktree_mode,
                    "expected_remote_slug": self.expected_remote_slug,
                    "publish_branch": self.publish_branch,
                    "auto_git_commit": self.auto_git_commit,
                    "auto_git_push": self.auto_git_push,
                    "seed": self.seed,
                    "dataset_path": str(self.dataset_path) if self.dataset_path is not None else None,
                    "target_col": self.target_col,
                    "task": self.task,
                    "scorer": self.scorer,
                    "cv": self.cv,
                    "extra_params": self.extra_params,
                }
            ),
        )


def _tsv_cell(val: Any) -> str:
    if val is None:
        return "NaN"
    if isinstance(val, float):
        if not math.isfinite(val):
            return "NaN"
        return f"{val:.6f}"
    text = sanitize_clean_text(str(val))
    return text.replace("\t", " ").replace("\n", " ").strip()


def append_results_tsv(tsv_path: Path, record: TrialRecord) -> None:
    """Append one trial row to a Karpathy-compatible untracked ``results.tsv`` file."""
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not tsv_path.is_file() or tsv_path.stat().st_size == 0
    with tsv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t", lineterminator="\n")
        if write_header:
            writer.writerow(list(RESULTS_TSV_HEADER))
        writer.writerow(
            [
                _tsv_cell(record.commit_sha[:12] if record.commit_sha else "none"),
                _tsv_cell(record.metric),
                _tsv_cell(record.metric_name),
                _tsv_cell(record.peak_mem_mb),
                _tsv_cell(record.train_time_s),
                _tsv_cell(record.latency_ms_per_row),
                _tsv_cell(record.risk_penalty),
                _tsv_cell(record.robustness_drop),
                _tsv_cell(record.status),
                _tsv_cell(record.description),
            ]
        )


def read_results_tsv(tsv_path: Path) -> List[Dict[str, str]]:
    """Read rows from a Karpathy-compatible ``results.tsv`` file."""
    if not tsv_path.is_file():
        return []
    rows: List[Dict[str, str]] = []
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append({str(k): str(v) for k, v in row.items() if k is not None})
    return rows


def check_budget_feasibility(
    metrics: TrialMetrics,
    budget: BudgetLimits,
) -> Tuple[bool, Tuple[str, ...]]:
    """Evaluate all 5 hard resource/risk/robustness constraints (exact parity with ``ArFeasible``)."""
    if not metrics.is_finite():
        return False, ("non_finite_metric_or_telemetry",)
    violations: List[str] = []
    if metrics.train_time_s < 0.0 or metrics.train_time_s > budget.max_train_time_s:
        violations.append(
            f"train_time_s={metrics.train_time_s:.4f} outside [0, {budget.max_train_time_s:.4f}]"
        )
    if metrics.peak_mem_mb < 0.0 or metrics.peak_mem_mb > budget.max_peak_mem_mb:
        violations.append(
            f"peak_mem_mb={metrics.peak_mem_mb:.2f} outside [0, {budget.max_peak_mem_mb:.2f}]"
        )
    if metrics.latency_ms_per_row < 0.0 or metrics.latency_ms_per_row > budget.max_latency_ms_per_row:
        violations.append(
            f"latency_ms_per_row={metrics.latency_ms_per_row:.4f} outside [0, {budget.max_latency_ms_per_row:.4f}]"
        )
    if metrics.risk_penalty < 0.0 or metrics.risk_penalty > budget.max_risk_penalty:
        violations.append(
            f"risk_penalty={metrics.risk_penalty:.4f} outside [0, {budget.max_risk_penalty:.4f}]"
        )
    if metrics.robustness_drop < 0.0 or metrics.robustness_drop > budget.max_robustness_drop:
        violations.append(
            f"robustness_drop={metrics.robustness_drop:.4f} outside [0, {budget.max_robustness_drop:.4f}]"
        )
    return len(violations) == 0, tuple(violations)
