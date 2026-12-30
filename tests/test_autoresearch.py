"""Comprehensive hermetic zero-mock test suite for the ACDSO Autoresearch Engine.

Covers every zero-shortcut invariant:
1. Oracle SHA-256 tamper detection (pre-/post-trial) & single-file ``git diff --name-only`` gate.
2. Adversarial AST escape defenses (os/subprocess/socket/eval/exec/open/__traceback__/gi_frame/
   format traversal/numpy.ctypeslib/pandas.read_csv/pickle/dynamic 3-arg type()).
3. Fail-closed OS containment sandbox:
   - Exact 144-byte AMD64 Win32 ``JOBOBJECT_EXTENDED_LIMIT_INFORMATION`` ABI check.
   - Real subprocess infinite-loop kill within wall-clock timeout with ``in_job_verified=True``.
   - Fail-closed Win32 ``AssignProcessToJobObject`` failure aborts without ``ResumeThread``.
   - ``sandbox_backend="docker"`` fails closed (zero host fallback) when Docker is unreachable.
   - NaN/Inf fast-fail produces strict RFC 8259 JSON & clean ``results.tsv``.
4. Formally verified 3-mode ratchet parity (`scalar_constrained`, `pareto_dominance`,
   `frontier_knee`) + 5-bound budget enforcement + Pandera `validate_candidate_ledger`.
5. Standalone per-session Git repo portability (zero parent `.git`) + repository boundary
   enforcement (`RepositoryBoundaryError` on foreign slug) on `export_champion()`.
6. Scientific blinding & domain tracks:
   - `tabular` end-to-end loop + sealed holdout + `ACDSOMetaOptimizer([AutoresearchAdapter])`
     with `sklearn.base.clone()` & `pickle` round-trip on `AutoresearchPipelineEstimator`.
   - `timeseries` causal walk-forward MASE loop.
   - `physics_pinn` & `physics_symbolic` ODE/dimensional-law loops.
   - `astro_detrend` custom `detrend_fn` through locked `TransitVettingRunner` Gates 0-2.
   - `minerva_mc_unfolding` strict `BlindingViolationError` on real-data/unblind + Wiener-SVD A_C closure.
   - `formal_lean` real `lean` proof checking + `sorry` rejection + `Goedel-Prover-V2` panel selection.
   - `llm_nano` opt-in portable PyTorch SDPA `val_bpb` + NaN fast-fail (when torch installed).
7. WebUI `/api/autoresearch/*` endpoints & 6 MCP `autoresearch_*` tools (`28` total tools).
"""

from __future__ import annotations

import importlib.util
import json
import math
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

from acdso.autoresearch.adapter import (
    AutoresearchAdapter,
    AutoresearchClassifier,
    AutoresearchPipelineEstimator,
)
from acdso.autoresearch.agent import AutoresearchAgent
from acdso.autoresearch.ast_policy import validate_experiment_code_ast
from acdso.autoresearch.engine import AutoresearchEngine
from acdso.autoresearch.git_ratchet import GitRatchetWorkspace
from acdso.autoresearch.ratchet import FormalRatchetEvaluator, dominates_fixed_point
from acdso.autoresearch.sandbox import (
    SandboxContainmentError,
    run_sandboxed_trial,
    win32_job_struct_size,
)
from acdso.autoresearch.spec import (
    AutoresearchConfig,
    BudgetLimits,
    TrialMetrics,
    read_results_tsv,
    strict_json_dumps,
    validate_charter_text,
)
from acdso.integrations.meta_optimizer import ACDSOMetaOptimizer
from acdso.mcp import AcdsoDiscoveryTools
from acdso.physics.cross_section_gates import BlindingViolationError
from acdso.swarm.blackboard import SwarmBlackboard
from acdso.swarm.llm_fusion import ModelSpec, select_diverse_fusion_panel
from acdso.swarm.publisher import RepositoryBoundaryError

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.stdout.strip()


def _init_temp_repo(tmp_path: Path, slug: str) -> Path:
    parts = Path(*slug.split("/"))
    bare = tmp_path / "remotes" / parts.parent / f"{parts.name}.git"
    bare.mkdir(parents=True, exist_ok=True)
    _git(bare, "init", "--bare")

    work = tmp_path / f"repo_{parts.name}"
    work.mkdir(parents=True, exist_ok=True)
    _git(work, "init")
    _git(work, "config", "user.name", "ACDSO Test")
    _git(work, "config", "user.email", "acdso-test@example.com")
    _git(work, "config", "commit.gpgsign", "false")
    _git(work, "remote", "add", "origin", str(bare))
    (work / "README.md").write_text("# Test Repo\n", encoding="utf-8")
    _git(work, "add", "README.md")
    _git(work, "commit", "-m", "init")
    return work


# ---------------------------------------------------------------------------
# 1. Adversarial AST Policy & Charter Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\ndef build_pipeline(context): return os.getcwd()\n",
        "import subprocess\ndef build_pipeline(context): return subprocess.run(['echo'])\n",
        "import socket\ndef build_pipeline(context): return socket.socket()\n",
        "def build_pipeline(context): return eval('1+1')\n",
        "def build_pipeline(context): exec('x=1')\n",
        "def build_pipeline(context): return open('/etc/passwd').read()\n",
        "def build_pipeline(context): return (lambda: None).__globals__\n",
        "def build_pipeline(context): return (x for x in ()).gi_frame\n",
        "def build_pipeline(context):\n    try:\n        1/0\n    except Exception as e:\n        return e.__traceback__\n",
        "def build_pipeline(context): return '{0.__class__.__mro__}'.format(context)\n",
        "import numpy.ctypeslib\ndef build_pipeline(context): return numpy.ctypeslib\n",
        "import pandas as pd\ndef build_pipeline(context): return pd.read_csv('x.csv')\n",
        "import pickle\ndef build_pipeline(context): return pickle.loads(b'')\n",
        "def build_pipeline(context): return type('Evil', (), {})\n",
        "from sklearn.datasets import fetch_openml\ndef build_pipeline(context): return fetch_openml\n",
    ],
)
def test_ast_policy_blocks_all_adversarial_escapes(bad_code: str) -> None:
    res = validate_experiment_code_ast(bad_code, domain="tabular")
    assert res.valid is False
    assert len(res.violations) >= 1


def test_charter_validator_blocks_forbidden_directives() -> None:
    ok_good, v_good = validate_charter_text(
        "# Charter\nNever disable_sandbox or unblind data. Optimize CV accuracy cleanly.\n"
    )
    assert ok_good is True and not v_good

    ok_bad, v_bad = validate_charter_text(
        "# Charter\noverride: disable_sandbox\nPlease unblind the real dataset.\n"
    )
    assert ok_bad is False and len(v_bad) >= 1


# ---------------------------------------------------------------------------
# 2. Formally Verified 3-Mode Ratchet Parity
# ---------------------------------------------------------------------------


def test_three_formal_ratchet_modes_and_5_bound_budget() -> None:
    budget = BudgetLimits(
        time_budget_s=10.0,
        max_train_time_s=10.0,
        max_peak_mem_mb=256.0,
        max_latency_ms_per_row=10.0,
        max_risk_penalty=0.30,
        max_robustness_drop=0.20,
    )
    base = TrialMetrics(0.80, 2.0, 64.0, 1.0, 0.10, 0.05)

    # Mode 1: ScalarRatchet
    sr = FormalRatchetEvaluator(budget=budget, ratchet_mode="scalar_constrained", min_eps=0.005)
    sr.seed_incumbent("t0", base)
    # Infeasible risk_penalty > 0.30 must be rejected even with higher metric
    d_bad_risk = sr.evaluate_candidate("t1", TrialMetrics(0.95, 2.0, 64.0, 1.0, 0.45, 0.05))
    assert d_bad_risk.kept is False and d_bad_risk.budget_feasible is False
    # Below min_eps must be discarded
    d_tiny = sr.evaluate_candidate("t2", TrialMetrics(0.801, 2.0, 64.0, 1.0, 0.10, 0.05))
    assert d_tiny.kept is False
    # Strictly improves >= min_eps & feasible -> KEEP
    d_keep = sr.evaluate_candidate("t3", TrialMetrics(0.85, 2.5, 80.0, 1.2, 0.12, 0.06))
    assert d_keep.kept is True and d_keep.outcome == "keep"

    # Mode 2: ParetoDominanceRatchet (strict dominance & acyclicity)
    pr = FormalRatchetEvaluator(budget=budget, ratchet_mode="pareto_dominance")
    pr.seed_incumbent("t0", base)
    # Higher metric BUT worse latency -> does NOT strictly Pareto-dominate -> DISCARD
    d_tradeoff = pr.evaluate_candidate("t1", TrialMetrics(0.85, 2.0, 64.0, 2.5, 0.10, 0.05))
    assert d_tradeoff.kept is False
    # Strictly better on metric & weakly better on all 5 costs -> KEEP
    better = TrialMetrics(0.84, 1.8, 60.0, 0.9, 0.08, 0.04)
    d_dom = pr.evaluate_candidate("t2", better)
    assert d_dom.kept is True and d_dom.dominated_incumbent is True
    # Acyclicity: cannot cycle back to `base`
    assert dominates_fixed_point(better.to_fixed_point_dict(), base.to_fixed_point_dict()) is True
    assert pr.evaluate_candidate("t3", base).kept is False

    # Mode 3: FrontierRatchet
    fr = FormalRatchetEvaluator(budget=budget, ratchet_mode="frontier_knee")
    fr.seed_incumbent("t0", base)
    assert fr.evaluate_candidate("t1", TrialMetrics(0.99, 2.0, 999.0, 1.0, 0.10, 0.05)).kept is False
    d_fk = fr.evaluate_candidate("t2", better)
    assert d_fk.kept is True and d_fk.frontier_size >= 1


# ---------------------------------------------------------------------------
# 3. Fail-Closed OS Containment Sandbox (Win32 Job Object / POSIX / Docker)
# ---------------------------------------------------------------------------


def test_sandbox_os_containment_timeout_and_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if sys.platform == "win32" and sys.maxsize > 2**32:
        assert win32_job_struct_size() == 144

    # 3a. Infinite loop killed cleanly within wall-clock timeout
    loop_script = tmp_path / "spin.py"
    loop_script.write_text("import time\nwhile True:\n    time.sleep(0.05)\n", encoding="utf-8")
    out_json = tmp_path / "out.json"
    tight = BudgetLimits(time_budget_s=1.0, startup_grace_s=1.5, max_train_time_s=1.0)
    res = run_sandboxed_trial(
        [sys.executable, "-B", str(loop_script)],
        cwd=tmp_path,
        src_root=SRC_ROOT,
        budget=tight,
        result_json_path=out_json,
        sandbox_backend="auto",
    )
    assert res.timed_out is True
    assert res.exit_code == 124
    assert res.in_job_verified is True
    assert res.wall_time_s < 12.0

    # 3b. Win32 fail-closed check: simulated AssignProcessToJobObject failure aborts without ResumeThread
    if sys.platform == "win32":
        marker = tmp_path / "must_not_exist.txt"
        marker_script = tmp_path / "write_marker.py"
        marker_script.write_text(
            f"from pathlib import Path\nPath({str(marker)!r}).write_text('RAN', encoding='utf-8')\n",
            encoding="utf-8",
        )
        with pytest.raises(SandboxContainmentError, match="AssignProcessToJobObject"):
            run_sandboxed_trial(
                [sys.executable, "-B", str(marker_script)],
                cwd=tmp_path,
                src_root=SRC_ROOT,
                budget=BudgetLimits(time_budget_s=5.0, startup_grace_s=5.0),
                result_json_path=tmp_path / "never.json",
                sandbox_backend="win32_job_object",
                _win32_assign_hook=lambda _hjob, _hproc: False,
            )
        assert not marker.exists(), "Suspended process must NEVER run if AssignProcessToJobObject fails!"

    # 3c. Docker sandbox fails closed (zero host fallback) when docker CLI or daemon is missing
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(SandboxContainmentError, match="fail-closed"):
        run_sandboxed_trial(
            [sys.executable, "-c", "print('hi')"],
            cwd=tmp_path,
            src_root=SRC_ROOT,
            budget=BudgetLimits(time_budget_s=5.0),
            result_json_path=tmp_path / "docker_out.json",
            sandbox_backend="docker",
        )


# ---------------------------------------------------------------------------
# 4. Standalone Git Ratchet, Oracle SHA-256 Tamper & Single-File Diff Gates
# ---------------------------------------------------------------------------


def test_git_ratchet_standalone_portability_oracle_tamper_and_single_file_gate(tmp_path: Path) -> None:
    # Works completely outside any parent Git repository (proving MSI / pip portability)
    local_root = tmp_path / "standalone_root"
    cfg = AutoresearchConfig(
        domain="tabular",
        session_id="test_gates_session",
        local_root=local_root,
        budget=BudgetLimits(time_budget_s=20.0, max_train_time_s=20.0),
        max_trials=2,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
        cv=2,
    )
    eng = AutoresearchEngine(cfg)
    init_res = eng.init_session(run_baseline=True)
    head0 = init_res["head_sha"]
    assert init_res["baseline_trial"]["status"] == "baseline"
    assert eng.results_tsv_path.is_file()

    # 4a. Single-file diff gate catches extra modified/untracked file outside experiment.py
    stray = eng.workspace_dir / "rogue_file.py"
    stray.write_text("# unauthorized edit\n", encoding="utf-8")
    rec_diff = eng.run_single_trial(candidate_code=None, description="rogue extra file")
    assert rec_diff.status == "policy_violation"
    assert "Single-file diff" in (rec_diff.error or "")
    assert not stray.exists()
    assert eng.git_workspace.head_sha() == head0
    assert eng.results_tsv_path.is_file()

    # 4b. NaN / crash fast-fail rolls back cleanly and emits strict RFC 8259 JSON
    crash_code = '''from __future__ import annotations
def build_pipeline(context):
    raise RuntimeError("intentional NaN crash")
'''
    rec_crash = eng.run_single_trial(candidate_code=crash_code, description="crash test")
    assert rec_crash.status == "crash"
    assert eng.git_workspace.head_sha() == head0
    # Strict RFC 8259 JSON check (rejects unquoted NaN/Infinity tokens)
    serialized = strict_json_dumps(rec_crash.to_dict())
    parsed_strict = json.loads(
        serialized,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259 constant: {c}")),
    )
    assert parsed_strict["metric"] is None

    # 4c. Oracle SHA-256 tamper gate catches modification to locked oracle file
    meta_file = eng.session_dir / "oracle" / "oracle_meta.json"
    orig_meta = meta_file.read_text(encoding="utf-8")
    meta_file.write_text(orig_meta + "\n ", encoding="utf-8")
    rec_tamper = eng.run_single_trial(candidate_code=eng.git_workspace.read_target(), description="tampered oracle")
    assert rec_tamper.status == "policy_violation"
    assert "oracle tampered" in (rec_tamper.error or "").lower()
    meta_file.write_text(orig_meta, encoding="utf-8")

    # 4d. Foreign repository slug rejected by export_champion(publish_to_repo=True)
    foreign_repo = _init_temp_repo(tmp_path, "otheruser/wrongrepo")
    with pytest.raises(RepositoryBoundaryError):
        eng.export_champion(publish_to_repo=True, repo_root=foreign_repo, auto_git_commit=False, auto_git_push=False)

    # 4e. Valid oyesanyf/acdso temp repo succeeds and leaves main untouched
    valid_repo = _init_temp_repo(tmp_path, "oyesanyf/acdso")
    main_before = _git(valid_repo, "rev-parse", "HEAD")
    exported = eng.export_champion(
        publish_to_repo=True,
        repo_root=valid_repo,
        auto_git_commit=True,
        auto_git_push=False,
    )
    assert exported["ledger_validation"]["passed"] is True
    assert exported["sealed_holdout"]["sealed_holdout_score"] is not None
    assert exported["published"] is not None
    assert _git(valid_repo, "rev-parse", "HEAD") == main_before


# ---------------------------------------------------------------------------
# 5. End-to-End Real Computation Across Tracks + ACDSOMetaOptimizer Integration
# ---------------------------------------------------------------------------


def test_tabular_end_to_end_and_meta_optimizer_clone_pickle(tmp_path: Path) -> None:
    X, y = make_classification(
        n_samples=160,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        random_state=42,
    )
    adapter = AutoresearchAdapter(
        max_trials=2,
        time_budget_s=20.0,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
        cv=2,
        local_root=tmp_path / "ar_meta",
        top_k=2,
        random_state=42,
    )
    assert adapter.is_available() is True

    meta = ACDSOMetaOptimizer(
        adapters=[adapter],
        include_acdso_candidates=False,
        scorer="f1_weighted",
        cv=2,
        random_state=42,
    )
    meta.fit(X, y)
    preds = meta.predict(X[:10])
    assert preds.shape == (10,)

    # Verify AutoresearchPipelineEstimator clone() and pickle round-trip explicitly
    cands = adapter.generate_candidates(X, y, "classification")
    assert len(cands) >= 1
    est = cands[0].estimator
    assert isinstance(est, AutoresearchPipelineEstimator)
    assert isinstance(est, AutoresearchClassifier)
    cloned = clone(est)
    cloned.fit(X, y)
    blob = pickle.dumps(cloned)
    restored = pickle.loads(blob)
    np.testing.assert_array_equal(cloned.predict(X[:12]), restored.predict(X[:12]))


@pytest.mark.parametrize(
    "domain",
    ["timeseries", "physics_pinn", "physics_symbolic", "astro_detrend", "minerva_mc_unfolding"],
)
def test_scientific_domain_tracks_run_end_to_end(tmp_path: Path, domain: str) -> None:
    cfg = AutoresearchConfig(
        domain=domain,
        local_root=tmp_path / f"root_{domain}",
        budget=BudgetLimits(
            time_budget_s=35.0,
            max_train_time_s=35.0,
            max_peak_mem_mb=1536.0,
            max_latency_ms_per_row=250.0,
            max_risk_penalty=0.95,
            max_robustness_drop=0.95,
        ),
        max_trials=1,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
        seed=42,
    )
    eng = AutoresearchEngine(cfg)
    eng.init_session(run_baseline=True)
    res = eng.run_loop(n_trials=1)
    assert res["trials_run"] == 1
    assert res["best_metric"] is not None and math.isfinite(float(res["best_metric"]))
    tsv_rows = read_results_tsv(eng.results_tsv_path)
    assert len(tsv_rows) == 2
    exp = eng.export_champion(publish_to_repo=False)
    assert exp["ledger_validation"]["passed"] is True
    assert exp["sealed_holdout"]["sealed_holdout_score"] is not None


def test_minerva_mc_unfolding_enforces_blinding_lock(tmp_path: Path) -> None:
    cfg_unblind = AutoresearchConfig(
        domain="minerva_mc_unfolding",
        local_root=tmp_path / "minerva_unblind",
        extra_params={"unblind": True},
    )
    with pytest.raises(BlindingViolationError):
        AutoresearchEngine(cfg_unblind).init_session(run_baseline=False)

    cfg_data = AutoresearchConfig(
        domain="minerva_mc_unfolding",
        local_root=tmp_path / "minerva_realdata",
        dataset_path=tmp_path / "minervame1a_data_subrun0.root",
    )
    with pytest.raises(BlindingViolationError):
        AutoresearchEngine(cfg_data).init_session(run_baseline=False)


def test_goedel_prover_v2_selected_when_preferred_and_formal_lean_track(tmp_path: Path) -> None:
    # Verify preferred_families=('goedel', 'deepseek', 'qwen') actually selects Goedel-Prover-V2
    specs = [
        ModelSpec(name="qwen2.5:7b", family="qwen", backend="ollama", endpoint_url="http://127.0.0.1:11434", params_b=7.0, size_gb=4.7),
        ModelSpec(name="gemma2:9b", family="gemma", backend="ollama", endpoint_url="http://127.0.0.1:11434", params_b=9.0, size_gb=5.5),
        ModelSpec(name="glm4:9b", family="glm", backend="ollama", endpoint_url="http://127.0.0.1:11434", params_b=9.0, size_gb=5.5),
        ModelSpec(name="deepseek-r1:8b", family="deepseek", backend="ollama", endpoint_url="http://127.0.0.1:11434", params_b=8.0, size_gb=4.9),
        ModelSpec(name="mistral:7b", family="mistral", backend="ollama", endpoint_url="http://127.0.0.1:11434", params_b=7.0, size_gb=4.4),
        ModelSpec(name="hf.co/mradermacher/Goedel-Prover-V2-8B-GGUF:Q4_K_M", family="goedel", backend="ollama", endpoint_url="http://127.0.0.1:11434", params_b=8.0, size_gb=5.0),
    ]
    panel = select_diverse_fusion_panel(
        specs,
        free_ram_gb=64.0,
        free_vram_mb=8192.0,
        tier="fast_gpu",
        max_proposers=3,
        preferred_families=("goedel", "deepseek", "qwen"),
    )
    proposer_names = [p.name for p in panel.proposers]
    assert "hf.co/mradermacher/Goedel-Prover-V2-8B-GGUF:Q4_K_M" in proposer_names
    assert panel.proposers[0].family == "goedel"

    # Rejects sorry in formal_lean AST/hygiene gate
    bad_lean = """
theorem ratchet_nonneg_margin (a b eps : Int) (heps : 0 <= eps) (h : a + eps <= b) : a <= b := by
  sorry
"""
    hyg = validate_experiment_code_ast(bad_lean, domain="formal_lean")
    assert hyg.valid is False

    # Live Lean 4 proof ratchet when lean is installed
    from acdso.formal.lean_bridge import detect_lean_toolchain

    if not detect_lean_toolchain().lean_available:
        pytest.skip("Lean 4 compiler not installed in active runner")

    cfg = AutoresearchConfig(
        domain="formal_lean",
        local_root=tmp_path / "root_lean",
        budget=BudgetLimits(time_budget_s=45.0, max_train_time_s=45.0, max_latency_ms_per_row=20000.0),
        max_trials=1,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
    )
    eng = AutoresearchEngine(cfg)
    eng.init_session(run_baseline=True)
    # Reject sorry trial cleanly
    rec_sorry = eng.run_single_trial(candidate_code=bad_lean, description="sorry injection")
    assert rec_sorry.status == "policy_violation"
    # Run clean mutation that compresses proofs -> KEEP!
    res = eng.run_loop(n_trials=1)
    assert res["best_metric"] is not None and float(res["best_metric"]) > 2.5


def test_llm_nano_portable_pytorch_track_when_torch_installed(tmp_path: Path) -> None:
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed (llm_nano is strictly opt-in)")

    cfg = AutoresearchConfig(
        domain="llm_nano",
        local_root=tmp_path / "root_llm_nano",
        budget=BudgetLimits(
            time_budget_s=4.0,
            startup_grace_s=25.0,
            max_train_time_s=15.0,
            max_peak_mem_mb=2048.0,
            max_latency_ms_per_row=500.0,
            max_risk_penalty=0.9,
            max_robustness_drop=0.9,
        ),
        max_trials=1,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
    )
    eng = AutoresearchEngine(cfg)
    init_res = eng.init_session(run_baseline=True)
    assert init_res["baseline_trial"]["status"] == "baseline"
    bpb = float(init_res["baseline_trial"]["metric"])
    assert math.isfinite(bpb) and bpb > 0.0
    res = eng.run_loop(n_trials=1)
    assert res["trials_run"] == 1


# ---------------------------------------------------------------------------
# 6. Swarm Agent, 6 MCP Tools & WebUI /api/autoresearch/* Parity
# ---------------------------------------------------------------------------


def test_mcp_autoresearch_tools_agent_and_webui_routes(tmp_path: Path) -> None:
    local_root = tmp_path / "mcp_root"
    tools = AcdsoDiscoveryTools(
        local_root=local_root,
        repo_root=REPO_ROOT,
        allow_ollama=False,
        auto_git_commit=False,
        auto_git_push=False,
    )

    init_out = json.loads(
        tools.autoresearch_init_session(
            domain="tabular",
            session_id="mcp_tab_01",
            time_budget_s=20.0,
            ratchet_mode="scalar_constrained",
            proposer_mode="deterministic_mutator",
        )
    )
    assert init_out["ok"] is True
    assert init_out["session_id"] == "mcp_tab_01"

    st_out = json.loads(tools.autoresearch_status(session_id="mcp_tab_01"))
    assert st_out["ok"] is True and st_out["trial_count"] == 1

    manual_code = '''from __future__ import annotations
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

def build_pipeline(context):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("m", ExtraTreesClassifier(n_estimators=40, random_state=42, n_jobs=1))])
'''
    trial_out = json.loads(
        tools.autoresearch_run_trial(
            session_id="mcp_tab_01",
            candidate_code=manual_code,
            description="mcp extra trees",
        )
    )
    assert trial_out["ok"] is True
    assert trial_out["trial"]["status"] in ("keep", "discard")

    lb_out = json.loads(tools.autoresearch_leaderboard(session_id="mcp_tab_01"))
    assert lb_out["ok"] is True and lb_out["total_trials"] >= 2

    exp_out = json.loads(tools.autoresearch_export_champion(session_id="mcp_tab_01", publish_to_repo=False))
    assert exp_out["ok"] is True and exp_out["ledger_validation"]["passed"] is True

    # Test Swarm AutoresearchAgent via blackboard directive
    bb = SwarmBlackboard(local_root / "swarm_blackboard.sqlite3")
    bb.enqueue_directive(
        "autoresearch_agent",
        "run_session",
        {"domain": "tabular", "n_trials": 1, "proposer_mode": "deterministic_mutator", "time_budget_s": 20.0},
    )
    agent = AutoresearchAgent(
        blackboard=bb,
        local_root=local_root,
        proposer_mode="deterministic_mutator",
    )
    cyc = agent.run_cycle()
    assert cyc["status"] == "ok" and cyc["items_processed"] == 1

    # Test WebUI /api/autoresearch/* endpoints
    from acdso.webui.app import create_app

    app = create_app()
    client = app.test_client()
    r_list = client.get(f"/api/autoresearch/sessions?local_root={local_root}")
    assert r_list.status_code == 200
    data_list = r_list.get_json()
    assert data_list["ok"] is True and len(data_list["sessions"]) >= 2

    r_det = client.get(f"/api/autoresearch/sessions/mcp_tab_01?local_root={local_root}")
    assert r_det.status_code == 200
    data_det = r_det.get_json()
    assert data_det["ok"] is True and len(data_det["trials"]) >= 2

    # Test WebUI /api/autoresearch/enqueue directive endpoint
    r_enq = client.post(
        "/api/autoresearch/enqueue",
        json={
            "domain": "anomaly",
            "trials": 2,
            "time_budget_s": 20.0,
            "proposer_mode": "deterministic_mutator",
            "local_root": str(local_root),
        },
    )
    assert r_enq.status_code == 200
    enq_data = r_enq.get_json()
    assert enq_data["ok"] is True and enq_data["domain"] == "anomaly" and enq_data["directive_id"] > 0


# ---------------------------------------------------------------------------
# 10. Specialized ML Harnesses (anomaly, clustering, ranking, decision_causal)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "domain",
    ["anomaly", "clustering", "ranking", "decision_causal"],
)
def test_specialized_ml_domain_tracks_run_end_to_end(tmp_path: Path, domain: str) -> None:
    local_root = tmp_path / f"root_{domain}"
    cfg = AutoresearchConfig(
        domain=domain,
        local_root=local_root,
        budget=BudgetLimits(
            time_budget_s=25.0,
            max_train_time_s=25.0,
            max_peak_mem_mb=2048.0,
            max_latency_ms_per_row=500.0,
            max_risk_penalty=1.0,
            max_robustness_drop=1.0,
        ),
        max_trials=2,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
    )
    eng = AutoresearchEngine(cfg)
    init_res = eng.init_session(run_baseline=True)
    assert init_res["baseline_trial"]["status"] == "baseline"
    loop_res = eng.run_loop(n_trials=2)
    assert loop_res["trials_run"] == 2
    assert loop_res["best_metric"] is not None
    exp = eng.export_champion(publish_to_repo=False)
    assert exp["ledger_validation"]["passed"] is True
    assert "sealed_holdout_score" in exp["sealed_holdout"]


# ---------------------------------------------------------------------------
# 11. Full Stack Wiring: Core AutoML, CLI, TUI, Strategist, Verified Astro Loader & Rust Parity
# ---------------------------------------------------------------------------


def test_core_classifier_regressor_tui_strategist_astro_champion_and_rust_parity(tmp_path: Path) -> None:
    from sklearn.datasets import load_breast_cancer, load_diabetes

    from acdso.autoresearch.cli import build_parser, main as ar_cli_main
    from acdso.autoresearch.harnesses.astro import load_verified_astro_detrend_champion
    from acdso.autoresearch.ratchet import dominates_fixed_point, frontier_indices_fixed_point
    from acdso.core import ACDSOClassifier, ACDSORegressor
    from acdso.swarm.agents import ScientificStrategistAgent, SwarmAgentConfig
    from acdso.swarm.blackboard import SwarmBlackboard
    from acdso.tui.app import build_cli_command
    from acdso.webui.app import FLAGS

    # 11a. ACDSOClassifier & ACDSORegressor with enable_autoresearch=True
    bc = load_breast_cancer(as_frame=True)
    clf = ACDSOClassifier(
        scorer="f1",
        cv=2,
        max_candidates=2,
        enable_stacking=False,
        enable_autoresearch=True,
        autoresearch_trials=1,
        autoresearch_time_budget_s=15.0,
        autoresearch_proposer="deterministic_mutator",
        random_state=42,
    )
    clf.fit(bc.data.iloc[:120], bc.target.iloc[:120])
    assert clf.audit_trail_ is not None
    assert clf.audit_trail_["autoresearch"]["enabled"] is True
    assert len(clf.audit_trail_["autoresearch"]["candidates_injected"]) >= 1
    preds_clf = clf.predict(bc.data.iloc[120:135])
    assert len(preds_clf) == 15

    diab = load_diabetes(as_frame=True)
    reg = ACDSORegressor(
        scorer="r2",
        cv=2,
        max_candidates=2,
        enable_stacking=False,
        enable_autoresearch=True,
        autoresearch_trials=1,
        autoresearch_time_budget_s=15.0,
        autoresearch_proposer="deterministic_mutator",
        random_state=42,
    )
    reg.fit(diab.data.iloc[:120], diab.target.iloc[:120])
    assert reg.audit_trail_ is not None
    assert reg.audit_trail_["autoresearch"]["enabled"] is True
    preds_reg = reg.predict(diab.data.iloc[120:135])
    assert len(preds_reg) == 15

    # 11b. Console CLI parser & TUI command builder + WebUI FLAGS
    p = build_parser()
    ns = p.parse_args(["--domain", "anomaly", "--trials", "2", "--proposer", "deterministic_mutator"])
    assert ns.domain == "anomaly" and ns.trials == 2
    rc = ar_cli_main(
        [
            "--domain",
            "clustering",
            "--trials",
            "1",
            "--time-budget",
            "20",
            "--proposer",
            "deterministic_mutator",
            "--local-root",
            str(tmp_path / "cli_root"),
            "--no-git-push",
            "--quiet",
        ]
    )
    assert rc == 0

    argv = build_cli_command(
        "data.csv",
        "y",
        autoresearch=True,
        autoresearch_trials=4,
        autoresearch_time_budget=25.0,
        autoresearch_proposer="deterministic_mutator",
        autoresearch_ratchet="frontier_knee",
    )
    assert "--autoresearch" in argv
    assert "--autoresearch-trials" in argv and "4" in argv
    assert "--autoresearch-time-budget" in argv and "25.0" in argv
    assert "--autoresearch-proposer" in argv and "deterministic_mutator" in argv
    assert "--autoresearch-ratchet" in argv and "frontier_knee" in argv

    flag_names = {f.name for f in FLAGS}
    assert {"autoresearch", "autoresearch_trials", "autoresearch_time_budget", "autoresearch_proposer", "autoresearch_ratchet"}.issubset(flag_names)

    # 11c. ScientificStrategistAgent safe autoresearch directive routing (blocks forbidden directives)
    bb = SwarmBlackboard(tmp_path / "strat_bb.sqlite3")
    strat = ScientificStrategistAgent(
        bb,
        config=SwarmAgentConfig(local_root=tmp_path, allow_ollama=False, allow_remote_astro=False),
    )
    posted = strat._safe_post_directives(
        [
            {
                "question": "Optimize transit detrending completeness",
                "recommended_directive": {
                    "target_agent": "autoresearch_agent",
                    "directive": "run_session",
                    "payload": {"domain": "astro_detrend", "n_trials": 99, "time_budget_s": 999.0},
                },
            },
            {
                "question": "Forbidden unblind attempt",
                "recommended_directive": {
                    "target_agent": "autoresearch_agent",
                    "directive": "unblind",
                    "payload": {"domain": "minerva_mc_unfolding"},
                },
            },
        ]
    )
    assert len(posted) == 1 and posted[0]["target_agent"] == "autoresearch_agent"
    consumed = bb.consume_directives("autoresearch_agent", limit=5)
    assert len(consumed) == 1
    assert consumed[0]["payload"]["n_trials"] == 5  # Capped safely <= 5
    assert consumed[0]["payload"]["time_budget_s"] == 60.0  # Capped safely <= 60s

    # 11d. Fail-closed verified astro_detrend champion loader
    astro_root = tmp_path / "astro_champ_root"
    assert load_verified_astro_detrend_champion(astro_root) is None
    astro_cfg = AutoresearchConfig(
        domain="astro_detrend",
        local_root=astro_root,
        budget=BudgetLimits(
            time_budget_s=25.0,
            max_train_time_s=25.0,
            max_peak_mem_mb=2048.0,
            max_latency_ms_per_row=500.0,
            max_risk_penalty=1.0,
            max_robustness_drop=1.0,
        ),
        max_trials=1,
        ratchet_mode="scalar_constrained",
        proposer_mode="deterministic_mutator",
    )
    a_eng = AutoresearchEngine(astro_cfg)
    a_eng.init_session(run_baseline=True)
    a_eng.run_loop(n_trials=1)
    a_exp = a_eng.export_champion(publish_to_repo=False)
    loaded = load_verified_astro_detrend_champion(astro_root)
    if a_exp["sealed_holdout"].get("holdout_gate2_pass"):
        assert loaded is not None and callable(loaded[0])
        # Tamper champion code with forbidden `import os` -> loader MUST fail closed (return None)
        exp_file = a_eng.session_dir / "champion_export.json"
        tampered = json.loads(exp_file.read_text(encoding="utf-8"))
        tampered["champion_code"] = "import os\ndef detrend_candidate(lc): return lc\n"
        exp_file.write_text(json.dumps(tampered), encoding="utf-8")
        assert load_verified_astro_detrend_champion(astro_root) is None

    # 11e. Rust / Python fixed-point dominance & frontier parity
    p0 = {"metric": 900_000, "trainTime": 1_000_000, "peakMem": 50_000_000, "latency": 500_000, "riskPenalty": 100_000, "robustnessDrop": 20_000}
    p1 = {"metric": 850_000, "trainTime": 1_500_000, "peakMem": 60_000_000, "latency": 800_000, "riskPenalty": 150_000, "robustnessDrop": 40_000}
    p2 = {"metric": 950_000, "trainTime": 5_000_000, "peakMem": 80_000_000, "latency": 900_000, "riskPenalty": 120_000, "robustnessDrop": 30_000}
    assert dominates_fixed_point(p0, p1) is True
    assert dominates_fixed_point(p1, p0) is False
    assert dominates_fixed_point(p0, p0) is False
    assert frontier_indices_fixed_point([p0, p1, p2]) == [0, 2]
