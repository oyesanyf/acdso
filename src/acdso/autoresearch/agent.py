"""24/7 Discovery Swarm ``AutoresearchAgent`` (opt-in ``autoresearch`` swarm track).

Processes explicit ``autoresearch_agent`` directives from ``SwarmBlackboard`` (never
auto-unblinding or bypassing gates), executes bounded trial steps under OS containment,
and records every trial into WAL SQLite + untracked ``results.tsv``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from acdso.autoresearch.engine import AutoresearchEngine
from acdso.autoresearch.spec import (
    DOMAIN_NAMES,
    AutoresearchConfig,
    BudgetLimits,
    validate_directive_token,
)


class AutoresearchAgent:
    """Opt-in swarm worker running bounded autonomous autoresearch steps per cycle."""

    agent_name: str = "autoresearch_agent"
    track: str = "autoresearch"

    def __init__(
        self,
        *,
        blackboard: Any,
        local_root: Path,
        repo_root: Optional[Path] = None,
        ollama_base_url: str = "http://127.0.0.1:11434",
        sandbox_backend: str = "auto",
        proposer_mode: str = "auto",
        default_time_budget_s: float = 30.0,
    ) -> None:
        self.blackboard = blackboard
        self.local_root: Path = Path(local_root).resolve()
        self.repo_root: Optional[Path] = Path(repo_root).resolve() if repo_root is not None else None
        self.ollama_base_url: str = ollama_base_url
        self.sandbox_backend: str = sandbox_backend
        self.proposer_mode: str = proposer_mode
        self.default_time_budget_s: float = float(default_time_budget_s)
        self._cycles: int = 0

    def run_cycle(self) -> Dict[str, Any]:
        """Consume at most one queued autoresearch directive and execute its bounded trials."""
        self._cycles += 1
        self.blackboard.record_heartbeat(
            self.agent_name,
            "running",
            current_task="checking_autoresearch_directives",
            cycle_delta=1,
        )

        directives = self.blackboard.consume_directives(self.agent_name, limit=1)
        if not directives:
            self.blackboard.record_heartbeat(
                self.agent_name,
                "idle",
                current_task="no_pending_autoresearch_directives",
                cycle_delta=0,
            )
            return {
                "track": self.track,
                "agent": self.agent_name,
                "status": "ok",
                "items_processed": 0,
                "needs_backoff": True,
                "outcomes": [],
            }

        outcomes: List[Dict[str, Any]] = []
        items_processed = 0
        for row in directives:
            directive_text = str(row.get("directive", "")).strip()
            ok_dir, reason = validate_directive_token(directive_text)
            if not ok_dir:
                outcomes.append({"status": "rejected_directive", "directive": directive_text, "error": reason})
                continue

            raw_payload = row.get("payload_json", "{}")
            try:
                payload = json.loads(raw_payload) if isinstance(raw_payload, str) else dict(raw_payload or {})
            except Exception:
                payload = {}

            domain = str(payload.get("domain", "tabular")).strip().lower()
            if domain not in DOMAIN_NAMES:
                outcomes.append({"status": "rejected_domain", "domain": domain})
                continue

            n_trials = max(1, min(10, int(payload.get("n_trials", 2))))
            time_budget_s = max(5.0, min(300.0, float(payload.get("time_budget_s", self.default_time_budget_s))))
            ratchet_mode = str(payload.get("ratchet_mode", "pareto_dominance"))
            session_id = payload.get("session_id")

            cfg = AutoresearchConfig(
                domain=domain,
                session_id=str(session_id) if session_id else None,
                local_root=self.local_root,
                repo_root=self.repo_root,
                blackboard_path=self.blackboard.db_path,
                budget=BudgetLimits(
                    time_budget_s=time_budget_s,
                    max_train_time_s=time_budget_s,
                ),
                max_trials=n_trials,
                ratchet_mode=ratchet_mode,
                sandbox_backend=str(payload.get("sandbox_backend", self.sandbox_backend)),
                proposer_mode=str(payload.get("proposer_mode", self.proposer_mode)),
                ollama_base_url=self.ollama_base_url,
            )
            engine = AutoresearchEngine(cfg)
            engine.init_session(run_baseline=True)
            res = engine.run_loop(n_trials=n_trials)
            items_processed += int(res["trials_run"])
            outcomes.append(
                {
                    "status": "completed",
                    "session_id": res["session_id"],
                    "domain": domain,
                    "trials_run": res["trials_run"],
                    "keeps": res["keeps"],
                    "best_metric": res["best_metric"],
                    "metric_name": res["metric_name"],
                }
            )

        self.blackboard.record_heartbeat(
            self.agent_name,
            "idle",
            current_task="autoresearch_cycle_complete",
            cycle_delta=0,
            items_delta=items_processed,
        )
        return {
            "track": self.track,
            "agent": self.agent_name,
            "status": "ok",
            "items_processed": items_processed,
            "needs_backoff": items_processed == 0,
            "outcomes": outcomes,
        }
