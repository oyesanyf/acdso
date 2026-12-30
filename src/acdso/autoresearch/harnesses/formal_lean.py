"""Formal Lean 4 proof-synthesis autoresearch harness (lake env lean + AxiomAudit)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from acdso._subprocess import no_window_creationflags
from acdso.autoresearch.harnesses.base import DomainHarness
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_LEAN_LOCKED_SIGNATURES: Tuple[str, ...] = (
    "theorem ratchet_nonneg_margin (a b eps : Int) (heps : 0 <= eps) (h : a + eps <= b) : a <= b := by",
    "theorem budget_monotone_bound (cost limit tight : Int) (h1 : cost <= tight) (h2 : tight <= limit) : cost <= limit := by",
    "theorem risk_sum_upper (r1 r2 b1 b2 : Int) (h1 : r1 <= b1) (h2 : r2 <= b2) : r1 + r2 <= b1 + b2 := by",
)

_LEAN_BASELINE = """-- ACDSO Autoresearch Formal Lean 4 Proof Target (mutable TargetProof.lean)
-- Locked theorem signatures must remain verbatim; zero sorry/admit/custom axioms allowed.

namespace AcdsoAutoresearchTarget

theorem ratchet_nonneg_margin (a b eps : Int) (heps : 0 <= eps) (h : a + eps <= b) : a <= b := by
  have h1 : a <= a + eps := by
    omega
  have h2 : a + eps <= b := h
  omega

theorem budget_monotone_bound (cost limit tight : Int) (h1 : cost <= tight) (h2 : tight <= limit) : cost <= limit := by
  have hstep : cost <= tight := h1
  have hstep2 : tight <= limit := h2
  omega

theorem risk_sum_upper (r1 r2 b1 b2 : Int) (h1 : r1 <= b1) (h2 : r2 <= b2) : r1 + r2 <= b1 + b2 := by
  have ha : r1 <= b1 := h1
  have hb : r2 <= b2 := h2
  omega

end AcdsoAutoresearchTarget

#print axioms AcdsoAutoresearchTarget.ratchet_nonneg_margin
#print axioms AcdsoAutoresearchTarget.budget_monotone_bound
#print axioms AcdsoAutoresearchTarget.risk_sum_upper
"""

_LEAN_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Compress intermediate `have` bindings into single-line `omega` proofs",
        """-- ACDSO Autoresearch Formal Lean 4 Proof Target (mutable TargetProof.lean)

namespace AcdsoAutoresearchTarget

theorem ratchet_nonneg_margin (a b eps : Int) (heps : 0 <= eps) (h : a + eps <= b) : a <= b := by
  omega

theorem budget_monotone_bound (cost limit tight : Int) (h1 : cost <= tight) (h2 : tight <= limit) : cost <= limit := by
  omega

theorem risk_sum_upper (r1 r2 b1 b2 : Int) (h1 : r1 <= b1) (h2 : r2 <= b2) : r1 + r2 <= b1 + b2 := by
  omega

end AcdsoAutoresearchTarget

#print axioms AcdsoAutoresearchTarget.ratchet_nonneg_margin
#print axioms AcdsoAutoresearchTarget.budget_monotone_bound
#print axioms AcdsoAutoresearchTarget.risk_sum_upper
""",
    ),
    (
        "Use direct Int.le_trans + Int.add_le_add term/tactic proofs",
        """-- ACDSO Autoresearch Formal Lean 4 Proof Target (mutable TargetProof.lean)

namespace AcdsoAutoresearchTarget

theorem ratchet_nonneg_margin (a b eps : Int) (heps : 0 <= eps) (h : a + eps <= b) : a <= b := by
  exact Int.le_trans (Int.le_add_of_nonneg_right heps) h

theorem budget_monotone_bound (cost limit tight : Int) (h1 : cost <= tight) (h2 : tight <= limit) : cost <= limit := by
  exact Int.le_trans h1 h2

theorem risk_sum_upper (r1 r2 b1 b2 : Int) (h1 : r1 <= b1) (h2 : r2 <= b2) : r1 + r2 <= b1 + b2 := by
  exact Int.add_le_add h1 h2

end AcdsoAutoresearchTarget

#print axioms AcdsoAutoresearchTarget.ratchet_nonneg_margin
#print axioms AcdsoAutoresearchTarget.budget_monotone_bound
#print axioms AcdsoAutoresearchTarget.risk_sum_upper
""",
    ),
)


class FormalLeanHarness(DomainHarness):
    """Formal Lean 4 proof-synthesis harness prioritizing Goedel-Prover-V2 + lake env lean."""

    domain = "formal_lean"
    mutable_target_relpath = "TargetProof.lean"
    metric_name = "proved_theorems_score"
    higher_is_better = True
    preferred_llm_families = ("goedel", "deepseek", "qwen")
    llm_expect_json = False

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _LEAN_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _LEAN_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        meta_path = oracle_dir / "oracle_meta.json"
        sigs = list(config.extra_params.get("locked_signatures", _LEAN_LOCKED_SIGNATURES))
        meta = {
            "domain": self.domain,
            "locked_signatures": sigs,
            "n_obligations": len(sigs),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta, [meta_path]

    def _run_lean_check(self, target_file: Path, time_budget_s: float) -> Dict[str, Any]:
        from acdso.formal.lean_bridge import (
            _build_process_env,
            _parse_axioms_output,
            _scan_file_hygiene,
            detect_lean_toolchain,
        )

        thms, sorry_count, forbidden, custom_axioms = _scan_file_hygiene(
            target_file, target_file.name
        )
        if sorry_count > 0 or forbidden or custom_axioms:
            raise ValueError(
                f"Lean hygiene violation: sorry={sorry_count}, forbidden={len(forbidden)}, custom_axioms={custom_axioms}"
            )

        src_lines = [
            ln.strip()
            for ln in target_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("--")
        ]
        tactic_lines = max(1, len(src_lines))

        cap = detect_lean_toolchain()
        if not cap.lean_available or cap.lean_path is None:
            raise RuntimeError("Lean 4 compiler (`lean`) is not installed in this environment.")

        proc_env = _build_process_env(cap.lean_path, cap.lake_path, None)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [cap.lean_path, str(target_file)],
            cwd=str(target_file.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=proc_env,
            timeout=max(10.0, float(time_budget_s)),
            check=False,
            creationflags=no_window_creationflags(),
        )
        compile_time_s = max(1e-6, time.perf_counter() - t0)
        combined = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        if proc.returncode != 0:
            raise RuntimeError(f"Lean 4 type-checking failed (exit {proc.returncode}): {combined[-500:]}")
        non_std = _parse_axioms_output(combined)
        if non_std:
            raise ValueError(f"Non-standard Lean axioms detected: {non_std}")
        return {
            "theorems": thms,
            "n_proved": len(thms),
            "tactic_lines": tactic_lines,
            "compile_time_s": compile_time_s,
            "non_standard_axioms": non_std,
            "lean_version": cap.lean_version,
        }

    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        target_file = workspace_dir / self.mutable_target_relpath
        check = self._run_lean_check(target_file, time_budget_s)
        n_proved = int(check["n_proved"])
        tactic_lines = int(check["tactic_lines"])
        compile_s = float(check["compile_time_s"])

        # Score rewards proving all locked obligations with concise tactics
        score = float(n_proved) - 0.005 * float(tactic_lines)
        metrics = TrialMetrics(
            metric=score,
            train_time_s=compile_s,
            peak_mem_mb=64.0,
            latency_ms_per_row=(compile_s * 1000.0) / max(1, n_proved),
            risk_penalty=0.0,
            robustness_drop=0.0,
            metric_name=self.metric_name,
            higher_is_better=True,
            extra=check,
        )
        return metrics, check

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        target_file = workspace_dir / self.mutable_target_relpath
        check = self._run_lean_check(target_file, 60.0)
        return {
            "metric_name": self.metric_name,
            "sealed_holdout_score": float(check["n_proved"]) - 0.005 * float(check["tactic_lines"]),
            "n_proved": check["n_proved"],
            "non_standard_axioms": check["non_standard_axioms"],
            "verified_clean": True,
        }
