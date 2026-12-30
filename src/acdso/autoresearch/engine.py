"""ACDSO Autoresearch Engine: init, single-trial ratchet, autonomous loop, holdout & publish.

Unifies:
- Immutable domain harnesses & pre-/post-trial SHA-256 oracle integrity locks.
- Domain-profiled fail-closed AST / Lean hygiene validation.
- Single-mutable-file Git ratchet (standalone local repo by default; opt-in worktree).
- Fail-closed OS containment sandbox (Win32 Job Object / POSIX rlimit / Docker).
- Formally verified 3-mode ratchet (`scalar_constrained`, `pareto_dominance`, `frontier_knee`)
  + Pandera candidate ledger validation (`validate_candidate_ledger`).
- WAL SQLite persistence (`SwarmBlackboard`) + untracked Karpathy-compatible `results.tsv`.
- Sealed holdout evaluation & dual local/repo champion publication via `SwarmReportPublisher`
  (with `verify_repository_boundary` and SVG progress chart).
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, cast

from acdso.autoresearch.ast_policy import validate_experiment_code_ast
from acdso.autoresearch.git_ratchet import (
    GitRatchetWorkspace,
    build_oracle_manifest,
    manifest_digest,
    verify_oracle_manifest,
)
from acdso.autoresearch.harnesses import DomainHarness, get_domain_harness
from acdso.autoresearch.proposer import AutoresearchProposer, ProposalResult
from acdso.autoresearch.ratchet import FormalRatchetEvaluator, validate_autoresearch_ledger
from acdso.autoresearch.sandbox import (
    SandboxContainmentError,
    SandboxExecutionResult,
    run_sandboxed_trial,
)
from acdso.autoresearch.spec import (
    AutoresearchConfig,
    BudgetLimits,
    TrialMetrics,
    TrialRecord,
    append_results_tsv,
    read_results_tsv,
    sanitize_clean_text,
    sanitize_json_value,
    strict_json_dumps,
    utc_now_iso,
    validate_charter_text,
)

SRC_ROOT: Path = Path(__file__).resolve().parents[2]


def _render_ratchet_progress_svg(records: Sequence[TrialRecord], domain: str, metric_name: str) -> str:
    """Render a clean standalone SVG stepped-incumbent progress chart for report publication."""
    width, height = 760, 260
    pad_l, pad_r, pad_t, pad_b = 64, 24, 28, 42
    pts = [
        (r.trial_id, float(r.metric), r.status)
        for r in records
        if r.metric is not None and math.isfinite(float(r.metric))
    ]
    if not pts:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
            f'<rect width="{width}" height="{height}" fill="#0f172a"/>'
            f'<text x="380" y="130" fill="#94a3b8" text-anchor="middle" font-family="sans-serif" font-size="14">'
            f"ACDSO Autoresearch ({domain}) - No finite trials yet</text></svg>"
        )

    ys = [p[1] for p in pts]
    y_min, y_max = min(ys), max(ys)
    if abs(y_max - y_min) < 1e-9:
        y_min -= 0.5
        y_max += 0.5
    else:
        margin = 0.1 * (y_max - y_min)
        y_min -= margin
        y_max += margin

    x_min = min(p[0] for p in pts)
    x_max = max(p[0] for p in pts)
    span_x = max(1, x_max - x_min)
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    def _sx(x: int) -> float:
        return pad_l + ((x - x_min) / span_x) * pw

    def _sy(y: float) -> float:
        return pad_t + (1.0 - (y - y_min) / (y_max - y_min)) * ph

    # Stepped incumbent path across kept/baseline trials
    step_pts: List[str] = []
    inc_val: Optional[float] = None
    for tid, val, st in pts:
        if inc_val is None or st in ("baseline", "keep"):
            if inc_val is not None:
                step_pts.append(f"{_sx(tid):.1f},{_sy(inc_val):.1f}")
            inc_val = val
            step_pts.append(f"{_sx(tid):.1f},{_sy(inc_val):.1f}")
        else:
            step_pts.append(f"{_sx(tid):.1f},{_sy(inc_val):.1f}")

    circles: List[str] = []
    for tid, val, st in pts:
        color = "#22c55e" if st in ("baseline", "keep") else ("#f59e0b" if st == "discard" else "#ef4444")
        circles.append(
            f'<circle cx="{_sx(tid):.1f}" cy="{_sy(val):.1f}" r="4.5" fill="{color}" stroke="#0f172a" stroke-width="1.2"/>'
        )

    poly = f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{" ".join(step_pts)}"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">'
        f'<rect width="{width}" height="{height}" fill="#0b1120" rx="8"/>'
        f'<text x="{pad_l}" y="18" fill="#e2e8f0" font-family="sans-serif" font-size="13" font-weight="600">'
        f"ACDSO Autoresearch ({domain}) - {metric_name} Ratchet</text>"
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#334155"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#334155"/>'
        f'<text x="{pad_l - 8}" y="{pad_t + 6}" fill="#94a3b8" text-anchor="end" font-family="monospace" font-size="10">{y_max:.4f}</text>'
        f'<text x="{pad_l - 8}" y="{height - pad_b}" fill="#94a3b8" text-anchor="end" font-family="monospace" font-size="10">{y_min:.4f}</text>'
        f"{poly}"
        f'{"".join(circles)}'
        f"</svg>"
    )


class AutoresearchEngine:
    """End-to-end zero-shortcut ACDSO Autoresearch session orchestrator."""

    def __init__(self, config: AutoresearchConfig) -> None:
        self.config: AutoresearchConfig = config
        self.harness: DomainHarness = get_domain_harness(config.domain)
        self.session_id: str = (
            sanitize_clean_text(config.session_id).strip()
            if config.session_id
            else f"ar_{config.domain}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        )
        self.session_dir: Path = (
            Path(config.local_root).resolve() / "autoresearch" / "sessions" / self.session_id
        )
        self.workspace_dir: Path = self.session_dir / "workspace"
        self.results_tsv_path: Path = self.session_dir / "results.tsv"
        self.state_json_path: Path = self.session_dir / "session_state.json"
        self.oracle_state_path: Path = self.session_dir / "oracle" / "oracle_state.json"
        # Keep standalone local repo branch name short to avoid Windows MAX_PATH ref-lock limits
        self.branch_name: str = (
            f"ar/{config.domain[:8]}/{self.session_id[-12:]}"
            if config.use_worktree_mode
            else "autoresearch"
        )

        self.git_workspace: GitRatchetWorkspace = GitRatchetWorkspace(
            workspace_dir=self.workspace_dir,
            branch_name=self.branch_name,
            mutable_target_relpath=self.harness.mutable_target_relpath,
            use_worktree_mode=config.use_worktree_mode,
            repo_root=config.repo_root,
            expected_remote_slug=config.expected_remote_slug,
        )
        self.ratchet: FormalRatchetEvaluator = FormalRatchetEvaluator(
            budget=config.budget,
            ratchet_mode=config.ratchet_mode,
            min_eps=config.min_eps,
        )
        self.proposer: AutoresearchProposer = AutoresearchProposer(
            config=config,
            harness=self.harness,
        )
        self.oracle_state: Dict[str, Any] = {}
        self.oracle_manifest: Dict[str, str] = {}
        self.oracle_sha256: str = ""
        self.program_md: str = ""
        self.records: List[TrialRecord] = []
        self.best_trial_id: Optional[int] = None
        self.best_commit_sha: str = ""

    def _get_blackboard(self) -> Any:
        from acdso.swarm.blackboard import SwarmBlackboard

        bb_path = (
            Path(self.config.blackboard_path)
            if self.config.blackboard_path is not None
            else (Path(self.config.local_root).resolve() / "swarm_blackboard.sqlite3")
        )
        return SwarmBlackboard(bb_path)

    def _persist_session_state(self, status: str = "active") -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "session_id": self.session_id,
            "domain": self.config.domain,
            "status": status,
            "branch_name": self.branch_name,
            "workspace_dir": str(self.workspace_dir),
            "results_tsv_path": str(self.results_tsv_path),
            "mutable_target_relpath": self.harness.mutable_target_relpath,
            "metric_name": self.harness.metric_name,
            "higher_is_better": self.harness.higher_is_better,
            "ratchet_mode": self.config.ratchet_mode,
            "sandbox_backend": self.config.sandbox_backend,
            "oracle_sha256": self.oracle_sha256,
            "oracle_manifest": self.oracle_manifest,
            "best_trial_id": self.best_trial_id,
            "best_commit_sha": self.best_commit_sha,
            "best_metric": self.ratchet.incumbent.displayed_metric if self.ratchet.incumbent else None,
            "trials_count": len(self.records),
            "config": self.config.to_dict(),
            "updated_at_utc": utc_now_iso(),
        }
        self.state_json_path.write_text(strict_json_dumps(payload, indent=2), encoding="utf-8")

        bb = self._get_blackboard()
        bb.upsert_autoresearch_session(
            session_id=self.session_id,
            domain=self.config.domain,
            status=status,
            ratchet_mode=self.config.ratchet_mode,
            sandbox_backend=self.config.sandbox_backend,
            workspace_dir=str(self.workspace_dir),
            results_tsv_path=str(self.results_tsv_path),
            oracle_sha256=self.oracle_sha256,
            best_commit_sha=self.best_commit_sha,
            best_metric=self.ratchet.incumbent.displayed_metric if self.ratchet.incumbent else None,
            metric_name=self.harness.metric_name,
            trials_completed=len(self.records),
            keeps_count=sum(1 for r in self.records if r.status in ("baseline", "keep")),
            config_json=strict_json_dumps(self.config.to_dict()),
        )

    def _record_trial(self, rec: TrialRecord) -> None:
        self.records.append(rec)
        append_results_tsv(self.results_tsv_path, rec)
        bb = self._get_blackboard()
        bb.record_autoresearch_trial(rec.to_dict())
        self._persist_session_state(status="active")

    def init_session(self, *, run_baseline: bool = True) -> Dict[str, Any]:
        """Initialize immutable oracle, validate program.md, init isolated Git repo, and run baseline."""
        self.session_dir.mkdir(parents=True, exist_ok=True)
        program_text = (
            sanitize_clean_text(self.config.program_md_override)
            if self.config.program_md_override is not None
            else self.harness.default_program_md()
        )
        ok_charter, charter_violations = validate_charter_text(program_text)
        if not ok_charter:
            raise ValueError(
                "Autoresearch program.md charter rejected (forbidden directive): "
                + "; ".join(charter_violations)
            )
        self.program_md = program_text

        # Prepare immutable oracle assets & compute locked SHA-256 manifest
        oracle_state, oracle_paths = self.harness.prepare_oracle_assets(self.session_dir, self.config)
        self.oracle_state = dict(oracle_state)
        self.oracle_state_path.parent.mkdir(parents=True, exist_ok=True)
        self.oracle_state_path.write_text(strict_json_dumps(self.oracle_state, indent=2), encoding="utf-8")

        all_locked = list(oracle_paths) + [self.oracle_state_path]
        self.oracle_manifest = build_oracle_manifest(all_locked)
        self.oracle_sha256 = manifest_digest(self.oracle_manifest)

        baseline_code = self.harness.baseline_experiment_code(self.config)
        ast_res = validate_experiment_code_ast(
            baseline_code,
            domain=self.config.domain,
            locked_signatures=self.harness.locked_signatures(self.oracle_state),
        )
        if not ast_res.valid:
            raise ValueError(f"Baseline code failed AST policy: {ast_res.violations}")

        head_sha = self.git_workspace.initialize(
            initial_files={
                "program.md": self.program_md,
                self.harness.mutable_target_relpath: baseline_code,
            },
            commit_message=f"chore(autoresearch/{self.config.domain}): initialize baseline session {self.session_id}",
        )
        self.best_commit_sha = head_sha
        self._persist_session_state(status="initialized")

        baseline_record: Optional[TrialRecord] = None
        if run_baseline:
            baseline_record = self.run_single_trial(
                candidate_code=baseline_code,
                description="baseline",
                proposer_backend="baseline",
                is_baseline=True,
            )

        return {
            "session_id": self.session_id,
            "domain": self.config.domain,
            "workspace_dir": str(self.workspace_dir),
            "results_tsv_path": str(self.results_tsv_path),
            "oracle_sha256": self.oracle_sha256,
            "head_sha": self.git_workspace.head_sha(),
            "baseline_trial": baseline_record.to_dict() if baseline_record is not None else None,
        }

    def run_single_trial(
        self,
        *,
        candidate_code: Optional[str] = None,
        description: str = "manual trial",
        proposer_backend: str = "manual",
        is_baseline: bool = False,
        _win32_assign_hook: Optional[Callable[[Any, Any], bool]] = None,
    ) -> TrialRecord:
        """Execute ONE complete audited trial (SHA-256 -> AST -> single-file diff -> OS sandbox -> Ratchet)."""
        trial_id = len(self.records)
        locked_sigs = self.harness.locked_signatures(self.oracle_state)

        # 1. Pre-trial immutable oracle SHA-256 verification
        ok_pre, pre_drifts = verify_oracle_manifest(self.oracle_manifest)
        if not ok_pre:
            self.git_workspace.rollback_discard()
            rec = TrialRecord(
                trial_id=trial_id,
                session_id=self.session_id,
                domain=self.config.domain,
                commit_sha=self.git_workspace.head_sha(),
                status="policy_violation",
                metric=None,
                metric_name=self.harness.metric_name,
                train_time_s=0.0,
                peak_mem_mb=0.0,
                latency_ms_per_row=0.0,
                risk_penalty=1.0,
                robustness_drop=1.0,
                wall_time_s=0.0,
                description=description,
                proposer_backend=proposer_backend,
                sandbox_backend=self.config.sandbox_backend,
                ast_sha256="",
                oracle_sha256=self.oracle_sha256,
                error="Pre-trial immutable oracle tampered: " + "; ".join(pre_drifts),
            )
            self._record_trial(rec)
            return rec

        # 2. Write candidate code (if supplied) and check single-file diff + AST policy
        if candidate_code is not None:
            self.git_workspace.write_target(candidate_code)
        code_on_disk = self.git_workspace.read_target()

        ok_diff, disallowed_files = self.git_workspace.verify_single_file_diff()
        if not ok_diff:
            self.git_workspace.rollback_discard()
            rec = TrialRecord(
                trial_id=trial_id,
                session_id=self.session_id,
                domain=self.config.domain,
                commit_sha=self.git_workspace.head_sha(),
                status="policy_violation",
                metric=None,
                metric_name=self.harness.metric_name,
                train_time_s=0.0,
                peak_mem_mb=0.0,
                latency_ms_per_row=0.0,
                risk_penalty=1.0,
                robustness_drop=1.0,
                wall_time_s=0.0,
                description=description,
                proposer_backend=proposer_backend,
                sandbox_backend=self.config.sandbox_backend,
                ast_sha256="",
                oracle_sha256=self.oracle_sha256,
                error=f"Single-file diff invariant violated; modified paths outside {self.harness.mutable_target_relpath}: {disallowed_files}",
            )
            self._record_trial(rec)
            return rec

        ast_res = validate_experiment_code_ast(
            code_on_disk,
            domain=self.config.domain,
            locked_signatures=locked_sigs,
        )
        if not ast_res.valid:
            self.git_workspace.rollback_discard()
            rec = TrialRecord(
                trial_id=trial_id,
                session_id=self.session_id,
                domain=self.config.domain,
                commit_sha=self.git_workspace.head_sha(),
                status="policy_violation",
                metric=None,
                metric_name=self.harness.metric_name,
                train_time_s=0.0,
                peak_mem_mb=0.0,
                latency_ms_per_row=0.0,
                risk_penalty=1.0,
                robustness_drop=1.0,
                wall_time_s=0.0,
                description=description,
                proposer_backend=proposer_backend,
                sandbox_backend=self.config.sandbox_backend,
                ast_sha256=ast_res.code_sha256,
                oracle_sha256=self.oracle_sha256,
                error="AST/Hygiene policy rejected candidate: " + "; ".join(ast_res.violations[:5]),
            )
            self._record_trial(rec)
            return rec

        # 3. Execute inside fail-closed OS containment sandbox
        trial_tmp = self.session_dir / f"sandbox_tmp_{trial_id}"
        trial_tmp.mkdir(parents=True, exist_ok=True)
        result_json_path = trial_tmp / "trial_result.json"

        argv = [
            sys.executable,
            "-B",
            "-m",
            "acdso.autoresearch._worker",
            "--domain",
            self.config.domain,
            "--workspace",
            str(self.workspace_dir),
            "--oracle-state",
            str(self.oracle_state_path),
            "--result-json",
            str(result_json_path),
            "--time-budget",
            str(self.config.budget.time_budget_s),
            "--seed",
            str(int(self.config.seed)),
        ]

        try:
            sb_res: SandboxExecutionResult = run_sandboxed_trial(
                argv,
                cwd=self.workspace_dir,
                src_root=SRC_ROOT,
                budget=self.config.budget,
                result_json_path=result_json_path,
                sandbox_backend=self.config.sandbox_backend,
                _win32_assign_hook=_win32_assign_hook,
            )
        except SandboxContainmentError:
            self.git_workspace.rollback_discard()
            shutil.rmtree(trial_tmp, ignore_errors=True)
            raise
        finally:
            shutil.rmtree(trial_tmp, ignore_errors=True)

        # 4. Post-trial immutable oracle SHA-256 & single-file diff re-verification
        ok_post, post_drifts = verify_oracle_manifest(self.oracle_manifest)
        ok_post_diff, post_disallowed = self.git_workspace.verify_single_file_diff()
        if not ok_post or not ok_post_diff:
            self.git_workspace.rollback_discard()
            errs: List[str] = []
            if not ok_post:
                errs.append("Post-trial oracle drift: " + "; ".join(post_drifts))
            if not ok_post_diff:
                errs.append(f"Post-trial unexpected workspace files: {post_disallowed}")
            rec = TrialRecord(
                trial_id=trial_id,
                session_id=self.session_id,
                domain=self.config.domain,
                commit_sha=self.git_workspace.head_sha(),
                status="policy_violation",
                metric=None,
                metric_name=self.harness.metric_name,
                train_time_s=sb_res.wall_time_s,
                peak_mem_mb=sb_res.peak_rss_mb,
                latency_ms_per_row=0.0,
                risk_penalty=1.0,
                robustness_drop=1.0,
                wall_time_s=sb_res.wall_time_s,
                description=description,
                proposer_backend=proposer_backend,
                sandbox_backend=sb_res.backend,
                ast_sha256=ast_res.code_sha256,
                oracle_sha256=self.oracle_sha256,
                error="; ".join(errs),
            )
            self._record_trial(rec)
            return rec

        # 5. Parse worker metrics and apply formally verified ratchet
        payload = sb_res.result_payload
        trial_metrics: Optional[TrialMetrics] = None
        worker_details: Dict[str, Any] = {}
        err_msg: Optional[str] = sb_res.error
        failure_outcome = "timeout" if sb_res.timed_out else "crash"

        if (
            not sb_res.timed_out
            and sb_res.exit_code == 0
            and isinstance(payload, Mapping)
            and bool(payload.get("ok"))
            and isinstance(payload.get("metrics"), Mapping)
        ):
            m_dict = payload["metrics"]
            worker_details = dict(payload.get("details") or {})
            traced_mem = float(m_dict.get("peak_mem_mb", 0.0))
            eff_mem = max(traced_mem, float(sb_res.peak_rss_mb)) if sb_res.peak_rss_mb > 0.0 else traced_mem
            trial_metrics = TrialMetrics(
                metric=float(m_dict["metric"]),
                train_time_s=float(m_dict["train_time_s"]),
                peak_mem_mb=eff_mem,
                latency_ms_per_row=float(m_dict["latency_ms_per_row"]),
                risk_penalty=float(m_dict["risk_penalty"]),
                robustness_drop=float(m_dict["robustness_drop"]),
                metric_name=str(m_dict.get("metric_name", self.harness.metric_name)),
                higher_is_better=bool(m_dict.get("higher_is_better", self.harness.higher_is_better)),
                raw_metric=(
                    float(m_dict["raw_metric"])
                    if m_dict.get("raw_metric") is not None
                    else float(m_dict["metric"])
                ),
                extra={**dict(m_dict.get("extra") or {}), "in_job_verified": sb_res.in_job_verified},
            )
        elif isinstance(payload, Mapping) and payload.get("error"):
            err_msg = str(payload["error"])
            if payload.get("status") == "timeout":
                failure_outcome = "timeout"

        if is_baseline and trial_metrics is not None and trial_metrics.is_finite():
            decision = self.ratchet.seed_incumbent(f"trial_{trial_id}", trial_metrics)
            commit_sha = self.git_workspace.head_sha()
            self.best_trial_id = trial_id
            self.best_commit_sha = commit_sha
        else:
            decision = self.ratchet.evaluate_candidate(
                f"trial_{trial_id}",
                trial_metrics,
                valid=(trial_metrics is not None and trial_metrics.is_finite()),
                failure_outcome=failure_outcome,
                failure_reason=err_msg or "Trial crashed or returned non-finite metric.",
            )
            if decision.kept:
                commit_sha = self.git_workspace.commit_keep(
                    f"feat(autoresearch/{self.config.domain}): keep trial {trial_id} "
                    f"({self.harness.metric_name}={trial_metrics.displayed_metric:.6f}) - {description[:100]}"
                    if trial_metrics is not None
                    else f"feat(autoresearch/{self.config.domain}): keep trial {trial_id}"
                )
                self.best_trial_id = trial_id
                self.best_commit_sha = commit_sha
            else:
                commit_sha = self.git_workspace.rollback_discard()

        rec = TrialRecord(
            trial_id=trial_id,
            session_id=self.session_id,
            domain=self.config.domain,
            commit_sha=commit_sha,
            status=decision.outcome,
            metric=trial_metrics.displayed_metric if trial_metrics is not None else None,
            metric_name=self.harness.metric_name,
            train_time_s=trial_metrics.train_time_s if trial_metrics is not None else sb_res.wall_time_s,
            peak_mem_mb=trial_metrics.peak_mem_mb if trial_metrics is not None else sb_res.peak_rss_mb,
            latency_ms_per_row=trial_metrics.latency_ms_per_row if trial_metrics is not None else 0.0,
            risk_penalty=trial_metrics.risk_penalty if trial_metrics is not None else 1.0,
            robustness_drop=trial_metrics.robustness_drop if trial_metrics is not None else 1.0,
            wall_time_s=sb_res.wall_time_s,
            description=description,
            proposer_backend=proposer_backend,
            sandbox_backend=sb_res.backend,
            ast_sha256=ast_res.code_sha256,
            oracle_sha256=self.oracle_sha256,
            decision=decision.to_dict(),
            error=err_msg,
            extra={
                "in_job_verified": sb_res.in_job_verified,
                "details": worker_details,
            },
        )
        self._record_trial(rec)
        return rec

    def run_loop(
        self,
        *,
        n_trials: Optional[int] = None,
        on_trial: Optional[Callable[[TrialRecord], None]] = None,
    ) -> Dict[str, Any]:
        """Run ``n_trials`` autonomous propose -> AST -> sandbox -> ratchet iterations."""
        if not self.oracle_manifest:
            self.init_session(run_baseline=True)

        total = int(n_trials) if n_trials is not None else int(self.config.max_trials)
        locked_sigs = self.harness.locked_signatures(self.oracle_state)
        completed_records: List[TrialRecord] = []

        for step_idx in range(1, total + 1):
            current_code = self.git_workspace.read_target()
            prop: ProposalResult = self.proposer.propose(
                trial_index=step_idx,
                program_md=self.program_md,
                current_code=current_code,
                history=self.records,
                locked_signatures=locked_sigs,
            )
            rec = self.run_single_trial(
                candidate_code=prop.code,
                description=prop.description,
                proposer_backend=prop.backend,
                is_baseline=False,
            )
            completed_records.append(rec)
            if on_trial is not None:
                on_trial(rec)

        ledger_check = validate_autoresearch_ledger(
            self.records,
            self.config.budget,
            promoted_trial_id=self.best_trial_id,
            raise_on_error=False,
        )
        self._persist_session_state(status="completed")
        return {
            "session_id": self.session_id,
            "domain": self.config.domain,
            "trials_run": len(completed_records),
            "total_records": len(self.records),
            "keeps": sum(1 for r in self.records if r.status in ("baseline", "keep")),
            "discards": sum(1 for r in self.records if r.status == "discard"),
            "crashes": sum(1 for r in self.records if r.status in ("crash", "timeout", "policy_violation")),
            "best_trial_id": self.best_trial_id,
            "best_commit_sha": self.best_commit_sha,
            "best_metric": self.ratchet.incumbent.displayed_metric if self.ratchet.incumbent else None,
            "metric_name": self.harness.metric_name,
            "results_tsv_path": str(self.results_tsv_path),
            "ledger_validation": ledger_check,
            "records": [r.to_dict() for r in self.records],
        }

    def evaluate_sealed_holdout(self) -> Dict[str, Any]:
        """Evaluate the final champion ONCE on the sealed holdout split & quantify Goodhart gap."""
        ok_oracle, drifts = verify_oracle_manifest(self.oracle_manifest)
        if not ok_oracle:
            raise RuntimeError("Cannot evaluate sealed holdout: oracle tampered: " + "; ".join(drifts))

        hold = self.harness.evaluate_sealed_holdout(
            workspace_dir=self.workspace_dir,
            oracle_state=self.oracle_state,
            seed=int(self.config.seed),
        )
        inc_canonical = self.ratchet.incumbent.canonical_metric if self.ratchet.incumbent else None
        hold_score = float(hold.get("sealed_holdout_score", 0.0))
        gap = (inc_canonical - hold_score) if inc_canonical is not None else None
        return cast(
            Dict[str, Any],
            sanitize_json_value(
                {
                    **hold,
                    "incumbent_canonical_metric": inc_canonical,
                    "train_val_vs_holdout_gap": gap,
                    "goodhart_overfit_warning": bool(gap is not None and gap > 0.15),
                }
            ),
        )

    def export_champion(
        self,
        *,
        publish_to_repo: bool = False,
        repo_root: Optional[Path] = None,
        auto_git_commit: Optional[bool] = None,
        auto_git_push: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Audit sealed holdout, validate Pandera ledger, generate SVG chart, and optionally publish."""
        holdout = self.evaluate_sealed_holdout()
        ledger = validate_autoresearch_ledger(
            self.records,
            self.config.budget,
            promoted_trial_id=self.best_trial_id,
            raise_on_error=True,
        )
        champion_code = self.git_workspace.read_target()
        svg_path = self.session_dir / "ratchet_progress.svg"
        svg_path.write_text(
            _render_ratchet_progress_svg(self.records, self.config.domain, self.harness.metric_name),
            encoding="utf-8",
        )

        export_payload: Dict[str, Any] = sanitize_json_value(
            {
                "session_id": self.session_id,
                "domain": self.config.domain,
                "best_trial_id": self.best_trial_id,
                "best_commit_sha": self.best_commit_sha,
                "best_metric": self.ratchet.incumbent.displayed_metric if self.ratchet.incumbent else None,
                "metric_name": self.harness.metric_name,
                "ratchet_mode": self.config.ratchet_mode,
                "oracle_sha256": self.oracle_sha256,
                "sealed_holdout": holdout,
                "ledger_validation": ledger,
                "results_tsv_rows": read_results_tsv(self.results_tsv_path),
                "champion_code": champion_code,
                "svg_chart_path": str(svg_path),
                "published": None,
            }
        )

        export_json_path = self.session_dir / "champion_export.json"
        export_json_path.write_text(strict_json_dumps(export_payload, indent=2), encoding="utf-8")

        if publish_to_repo:
            from acdso.swarm.publisher import (
                SwarmReportPublisher,
                resolve_default_repo_root,
                verify_repository_boundary,
            )

            eff_repo = (
                Path(repo_root).resolve()
                if repo_root is not None
                else (self.config.repo_root.resolve() if self.config.repo_root is not None else resolve_default_repo_root())
            )
            verify_repository_boundary(
                eff_repo,
                expected_remote_slug=self.config.expected_remote_slug,
            )
            pub = SwarmReportPublisher(
                local_root=Path(self.config.local_root).resolve(),
                repo_root=eff_repo,
                expected_remote_slug=self.config.expected_remote_slug,
                publish_branch=self.config.publish_branch,
                auto_git_commit=self.config.auto_git_commit if auto_git_commit is None else bool(auto_git_commit),
                auto_git_push=self.config.auto_git_push if auto_git_push is None else bool(auto_git_push),
                use_publish_worktree=True,
            )
            md_lines = [
                f"# ACDSO Autoresearch Champion: `{self.session_id}` ({self.config.domain})",
                "",
                f"- **Domain**: `{self.config.domain}`",
                f"- **Best Trial**: `{self.best_trial_id}` (commit `{self.best_commit_sha[:12]}`)",
                f"- **Best {self.harness.metric_name}**: `{export_payload['best_metric']}`",
                f"- **Sealed Holdout Score**: `{holdout.get('sealed_holdout_score')}` (gap: `{holdout.get('train_val_vs_holdout_gap')}`)",
                f"- **Oracle SHA-256**: `{self.oracle_sha256[:16]}`",
                f"- **Pandera Ledger Passed**: `{ledger.get('passed')}`",
                "",
                "![Autoresearch Ratchet Progress](figures/ratchet_progress.svg)",
                "",
                "## Champion Source",
                "",
                f"```{'lean4' if self.config.domain == 'formal_lean' else 'python'}",
                champion_code,
                "```",
            ]
            pub_res = pub.publish_report(
                track="autoresearch",
                run_id=self.session_id,
                title=f"Autoresearch {self.config.domain} champion ({self.harness.metric_name}={export_payload['best_metric']})",
                markdown_body="\n".join(md_lines) + "\n",
                summary_data={
                    "session_id": self.session_id,
                    "domain": self.config.domain,
                    "best_metric": export_payload["best_metric"],
                    "metric_name": self.harness.metric_name,
                    "sealed_holdout": holdout,
                    "ledger_validation": ledger,
                    "trials_count": len(self.records),
                },
                figures=[svg_path],
                log_entry_summary=(
                    f"Best {self.harness.metric_name}={export_payload['best_metric']}; "
                    f"sealed holdout gap={holdout.get('train_val_vs_holdout_gap')}"
                ),
            )
            export_payload["published"] = pub_res.to_dict() if hasattr(pub_res, "to_dict") else sanitize_json_value(pub_res)

        self._persist_session_state(status="exported")
        return export_payload


def load_session_summary(local_root: Path, session_id: str) -> Dict[str, Any]:
    """Load persisted state + results.tsv for a session ID."""
    sdir = Path(local_root).resolve() / "autoresearch" / "sessions" / session_id
    state_path = sdir / "session_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Autoresearch session {session_id!r} not found at {sdir}")
    state = cast(Dict[str, Any], json.loads(state_path.read_text(encoding="utf-8")))
    state["results_tsv_rows"] = read_results_tsv(sdir / "results.tsv")
    return state
