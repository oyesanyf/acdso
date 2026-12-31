"""WAL-mode SQLite Blackboard & Inter-Agent Message Bus for the ACDSO 24/7 Swarm.

Provides thread-safe, crash-resilient state persistence and inter-agent coordination
across the Exoplanet (`astro`), MINERvA (`minerva`), arXiv Literature (`literature`),
and Disk/Health Sentinel (`sentinel`) tracks.

Key invariants:
- SQLite runs in ``WAL`` journal mode with ``synchronous=NORMAL`` and ``busy_timeout=15000``.
- Atomic work claiming uses ``BEGIN IMMEDIATE`` transactions so concurrent threads or
  processes never double-claim a target or subrun.
- All JSON payloads are sanitized and serialized with ``allow_nan=False`` (strict RFC 8259).
- All connections opened by an instance are tracked and deterministically closed via
  ``close()`` (and context-manager ``__exit__``) so Windows file handles are cleanly freed.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# Default persistent local storage root (overridable via ACDSO_SWARM_ROOT)
_DEFAULT_WIN_SWARM_ROOT = Path(r"C:\dataset\acdso_24x7")


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def resolve_default_swarm_root() -> Path:
    """Resolve the default local swarm storage directory cleanly across platforms."""
    env_override = os.environ.get("ACDSO_SWARM_ROOT", "").strip()
    if env_override:
        return Path(env_override)
    if _is_windows():
        return _DEFAULT_WIN_SWARM_ROOT
    return Path.home() / ".acdso_24x7"


DEFAULT_LOCAL_SWARM_ROOT: Path = resolve_default_swarm_root()
DEFAULT_BLACKBOARD_PATH: Path = DEFAULT_LOCAL_SWARM_ROOT / "swarm_blackboard.sqlite3"

_FORBIDDEN_CONTROL_CODEPOINTS = frozenset(
    list(range(0x00, 0x09))
    + [0x0B, 0x0C]
    + list(range(0x0E, 0x20))
    + [0x7F]
    + list(range(0x80, 0xA0))
    + [0xFFFD]
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in fixed-width ISO-8601 format (microsecond precision)."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def utc_future_iso(seconds: float) -> str:
    """Return a future UTC timestamp offset by ``seconds`` in fixed-width ISO-8601 format."""
    return (datetime.now(timezone.utc) + timedelta(seconds=float(seconds))).isoformat(
        timespec="microseconds"
    )


def sanitize_clean_text(text: str) -> str:
    """Strip forbidden C0/C1 control characters and replacement glyphs from text."""
    return "".join(ch for ch in text if ord(ch) not in _FORBIDDEN_CONTROL_CODEPOINTS)


def sanitize_for_json(value: Any) -> Any:
    """Recursively convert arbitrary Python/NumPy values into strict RFC 8259 JSON primitives."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(value)
    if isinstance(value, str):
        return sanitize_clean_text(value)
    if isinstance(value, Path):
        return sanitize_clean_text(str(value))
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        fval = float(value)
        return None if not math.isfinite(fval) else fval
    if isinstance(value, np.ndarray):
        return sanitize_for_json(value.tolist())
    if isinstance(value, Mapping):
        return {sanitize_clean_text(str(k)): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [sanitize_for_json(v) for v in value]
    return sanitize_clean_text(str(value))


def strict_json_dumps(value: Any, *, indent: Optional[int] = None) -> str:
    """Serialize ``value`` to strict RFC 8259 JSON (``allow_nan=False``, clean UTF-8)."""
    clean = sanitize_for_json(value)
    return json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=indent, sort_keys=False)


def _optional_finite_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _optional_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {str(k): row[k] for k in row.keys()}


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_heartbeats (
    agent_name TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    current_task TEXT NOT NULL DEFAULT '',
    cycle_count INTEGER NOT NULL DEFAULT 0,
    items_processed INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS swarm_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender TEXT NOT NULL,
    recipient TEXT NOT NULL,
    topic TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    consumed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_swarm_messages_recipient_status
    ON swarm_messages (recipient, status, id);

CREATE TABLE IF NOT EXISTS astro_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tic_id INTEGER NOT NULL,
    target_name TEXT NOT NULL,
    mission TEXT NOT NULL DEFAULT 'TESS',
    sector INTEGER NOT NULL DEFAULT 0,
    priority INTEGER NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_retry_at TEXT,
    raw_fits_path TEXT,
    last_error TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(tic_id, mission, sector)
);
CREATE INDEX IF NOT EXISTS idx_astro_queue_claim
    ON astro_queue (status, priority DESC, id ASC);

CREATE TABLE IF NOT EXISTS planet_candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tic_id INTEGER NOT NULL,
    target_name TEXT NOT NULL,
    sector INTEGER NOT NULL DEFAULT 0,
    period_days REAL,
    t0_btjd REAL,
    duration_days REAL,
    depth_ppm REAL,
    snr REAL,
    spn REAL,
    sde REAL,
    n_transits INTEGER,
    odd_even_sigma REAL,
    secondary_snr REAL,
    centroid_sigma REAL,
    gate0_pass INTEGER NOT NULL DEFAULT 0,
    gate1_pass INTEGER NOT NULL DEFAULT 0,
    gate2_pass INTEGER NOT NULL DEFAULT 0,
    promoted INTEGER NOT NULL DEFAULT 0,
    novelty_status TEXT NOT NULL DEFAULT 'UNCLASSIFIED',
    exofop_match TEXT,
    local_report_dir TEXT,
    repo_report_dir TEXT,
    discovered_at TEXT NOT NULL,
    audit_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_planet_candidates_tic
    ON planet_candidates (tic_id, promoted DESC, id DESC);

CREATE TABLE IF NOT EXISTS minerva_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    playlist TEXT NOT NULL,
    stream_type TEXT NOT NULL,
    subrun_index INTEGER NOT NULL,
    xrootd_url TEXT NOT NULL,
    priority INTEGER NOT NULL DEFAULT 100,
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    pot_used REAL NOT NULL DEFAULT 0.0,
    events_selected INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(playlist, stream_type, subrun_index)
);
CREATE INDEX IF NOT EXISTS idx_minerva_queue_claim
    ON minerva_queue (status, priority DESC, id ASC);

CREATE TABLE IF NOT EXISTS minerva_milestones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    playlist TEXT NOT NULL,
    mc_subruns INTEGER NOT NULL DEFAULT 0,
    data_subruns INTEGER NOT NULL DEFAULT 0,
    total_pot_data REAL NOT NULL DEFAULT 0.0,
    total_pot_mc REAL NOT NULL DEFAULT 0.0,
    gate0_pass INTEGER NOT NULL DEFAULT 0,
    gate1_pass INTEGER NOT NULL DEFAULT 0,
    gate2_pass INTEGER NOT NULL DEFAULT 0,
    unblinded INTEGER NOT NULL DEFAULT 0,
    w_window_events INTEGER NOT NULL DEFAULT 0,
    local_report_dir TEXT,
    repo_report_dir TEXT,
    summary_json TEXT NOT NULL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_minerva_milestones_playlist
    ON minerva_milestones (playlist, id DESC);

CREATE TABLE IF NOT EXISTS arxiv_papers (
    arxiv_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    authors TEXT NOT NULL,
    category TEXT NOT NULL,
    published TEXT NOT NULL,
    relevance_track TEXT NOT NULL,
    summary TEXT NOT NULL,
    llm_triage TEXT,
    fetched_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_arxiv_papers_track
    ON arxiv_papers (relevance_track, fetched_at DESC);

CREATE TABLE IF NOT EXISTS circuit_breakers (
    track TEXT PRIMARY KEY,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    state TEXT NOT NULL DEFAULT 'closed',
    opened_at TEXT,
    cooldown_until TEXT,
    last_error TEXT
);

CREATE TABLE IF NOT EXISTS directives (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_agent TEXT NOT NULL,
    directive TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    consumed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_directives_target
    ON directives (target_agent, consumed, id ASC);

CREATE TABLE IF NOT EXISTS swarm_kv (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS autoresearch_sessions (
    session_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'initialized',
    ratchet_mode TEXT NOT NULL DEFAULT 'pareto_dominance',
    sandbox_backend TEXT NOT NULL DEFAULT 'auto',
    workspace_dir TEXT NOT NULL DEFAULT '',
    results_tsv_path TEXT NOT NULL DEFAULT '',
    oracle_sha256 TEXT NOT NULL DEFAULT '',
    best_commit_sha TEXT NOT NULL DEFAULT '',
    best_metric REAL,
    metric_name TEXT NOT NULL DEFAULT 'score',
    trials_completed INTEGER NOT NULL DEFAULT 0,
    keeps_count INTEGER NOT NULL DEFAULT 0,
    config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_autoresearch_sessions_domain
    ON autoresearch_sessions (domain, updated_at DESC);

CREATE TABLE IF NOT EXISTS autoresearch_trials (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    trial_id INTEGER NOT NULL,
    domain TEXT NOT NULL,
    commit_sha TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    metric REAL,
    metric_name TEXT NOT NULL DEFAULT 'score',
    train_time_s REAL NOT NULL DEFAULT 0.0,
    peak_mem_mb REAL NOT NULL DEFAULT 0.0,
    latency_ms_per_row REAL NOT NULL DEFAULT 0.0,
    risk_penalty REAL NOT NULL DEFAULT 0.0,
    robustness_drop REAL NOT NULL DEFAULT 0.0,
    wall_time_s REAL NOT NULL DEFAULT 0.0,
    description TEXT NOT NULL DEFAULT '',
    proposer_backend TEXT NOT NULL DEFAULT '',
    sandbox_backend TEXT NOT NULL DEFAULT '',
    ast_sha256 TEXT NOT NULL DEFAULT '',
    oracle_sha256 TEXT NOT NULL DEFAULT '',
    decision_json TEXT NOT NULL DEFAULT '{}',
    error TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(session_id, trial_id)
);
CREATE INDEX IF NOT EXISTS idx_autoresearch_trials_session
    ON autoresearch_trials (session_id, trial_id ASC);
"""


class SwarmBlackboard:
    """Thread-safe WAL-mode SQLite blackboard & message bus for ACDSO 24/7 agents."""

    def __init__(self, db_path: Optional[Path] = None, *, busy_timeout_ms: int = 15000) -> None:
        self.db_path: Path = Path(db_path) if db_path is not None else DEFAULT_BLACKBOARD_PATH
        self.busy_timeout_ms: int = max(1000, int(busy_timeout_ms))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._connections: List[sqlite3.Connection] = []
        self._closed: bool = False
        self._initialize_schema()

    def _create_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=float(self.busy_timeout_ms) / 1000.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms};")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        return conn

    def _get_connection(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("SwarmBlackboard connection pool has been closed.")
        conn: Optional[sqlite3.Connection] = getattr(self._local, "conn", None)
        if conn is None:
            with self._lock:
                if self._closed:
                    raise RuntimeError("SwarmBlackboard connection pool has been closed.")
                conn = self._create_connection()
                self._local.conn = conn
                self._connections.append(conn)
        return conn

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._get_connection()
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
                conn.execute("COMMIT")
            except Exception:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise

    def _initialize_schema(self) -> None:
        with self._lock:
            conn = self._get_connection()
            conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        """Close all tracked SQLite connections cleanly."""
        with self._lock:
            self._closed = True
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
            if hasattr(self._local, "conn"):
                delattr(self._local, "conn")

    def __enter__(self) -> SwarmBlackboard:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def journal_mode(self) -> str:
        """Return the active SQLite journal mode (expected: ``wal``)."""
        conn = self._get_connection()
        row = conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row is not None else ""

    # ------------------------------------------------------------------
    # Key-Value Cursor Persistence (swarm_kv)
    # ------------------------------------------------------------------

    def get_kv(self, key: str, default: Any = None) -> Any:
        conn = self._get_connection()
        row = conn.execute("SELECT value_json FROM swarm_kv WHERE key = ?", (str(key),)).fetchone()
        if row is None:
            return default
        try:
            return json.loads(str(row["value_json"]))
        except json.JSONDecodeError:
            return default

    def set_kv(self, key: str, value: Any) -> None:
        now = utc_now_iso()
        payload = strict_json_dumps(value)
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO swarm_kv (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (str(key), payload, now),
            )

    def advance_tess_sector(self, *, min_sector: int = 1, max_sector: int = 90) -> int:
        """Atomically read and rotate ``next_tess_sector`` in ``swarm_kv``."""
        lo = max(1, int(min_sector))
        hi = max(lo, int(max_sector))
        now = utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT value_json FROM swarm_kv WHERE key = 'next_tess_sector'"
            ).fetchone()
            current = lo
            if row is not None:
                try:
                    parsed = int(json.loads(str(row["value_json"])))
                    if lo <= parsed <= hi:
                        current = parsed
                except (ValueError, TypeError, json.JSONDecodeError):
                    current = lo
            nxt = lo if current >= hi else current + 1
            conn.execute(
                """
                INSERT INTO swarm_kv (key, value_json, updated_at)
                VALUES ('next_tess_sector', ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (strict_json_dumps(nxt), now),
            )
            return current

    # ------------------------------------------------------------------
    # Agent Heartbeats
    # ------------------------------------------------------------------

    def record_heartbeat(
        self,
        agent_name: str,
        status: str,
        *,
        current_task: str = "",
        cycle_delta: int = 0,
        items_delta: int = 0,
        last_error: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        clean_task = sanitize_clean_text(str(current_task))
        clean_err = sanitize_clean_text(str(last_error)) if last_error is not None else None
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO agent_heartbeats (
                    agent_name, status, current_task, cycle_count, items_processed, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_name) DO UPDATE SET
                    status = excluded.status,
                    current_task = excluded.current_task,
                    cycle_count = agent_heartbeats.cycle_count + ?,
                    items_processed = agent_heartbeats.items_processed + ?,
                    last_error = CASE
                        WHEN ? IS NOT NULL THEN ?
                        WHEN excluded.status IN ('running', 'idle', 'ok') THEN NULL
                        ELSE agent_heartbeats.last_error
                    END,
                    updated_at = excluded.updated_at
                """,
                (
                    str(agent_name),
                    str(status),
                    clean_task,
                    max(0, int(cycle_delta)),
                    max(0, int(items_delta)),
                    clean_err,
                    now,
                    max(0, int(cycle_delta)),
                    max(0, int(items_delta)),
                    clean_err,
                    clean_err,
                ),
            )
            row = conn.execute(
                "SELECT * FROM agent_heartbeats WHERE agent_name = ?",
                (str(agent_name),),
            ).fetchone()
            return _row_to_dict(row) if row is not None else {}

    def list_heartbeats(self) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        rows = conn.execute("SELECT * FROM agent_heartbeats ORDER BY agent_name ASC").fetchall()
        return [_row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Inter-Agent Message Bus (swarm_messages)
    # ------------------------------------------------------------------

    def publish_message(
        self,
        sender: str,
        recipient: str,
        topic: str,
        payload: Mapping[str, Any],
    ) -> int:
        now = utc_now_iso()
        payload_json = strict_json_dumps(dict(payload))
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO swarm_messages (sender, recipient, topic, payload_json, status, created_at)
                VALUES (?, ?, ?, ?, 'pending', ?)
                """,
                (str(sender), str(recipient), str(topic), payload_json, now),
            )
            return int(cur.lastrowid or 0)

    def consume_messages(
        self,
        recipient: str,
        *,
        topic: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Atomically fetch and mark pending messages for ``recipient`` as consumed."""
        lim = max(1, int(limit))
        now = utc_now_iso()
        with self._write_tx() as conn:
            if topic is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM swarm_messages
                    WHERE recipient = ? AND topic = ? AND status = 'pending'
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (str(recipient), str(topic), lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM swarm_messages
                    WHERE recipient = ? AND status = 'pending'
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (str(recipient), lim),
                ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            update_params: List[Any] = [now, *ids]
            conn.execute(
                f"UPDATE swarm_messages SET status = 'consumed', consumed_at = ? WHERE id IN ({placeholders})",
                update_params,
            )
        results: List[Dict[str, Any]] = []
        for r in rows:
            item = _row_to_dict(r)
            item["status"] = "consumed"
            item["consumed_at"] = now
            try:
                item["payload"] = json.loads(str(item["payload_json"]))
            except json.JSONDecodeError:
                item["payload"] = {}
            results.append(item)
        return results

    def pending_message_count(self, recipient: Optional[str] = None) -> int:
        conn = self._get_connection()
        if recipient is not None:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM swarm_messages WHERE recipient = ? AND status = 'pending'",
                (str(recipient),),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM swarm_messages WHERE status = 'pending'"
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    # ------------------------------------------------------------------
    # Directives
    # ------------------------------------------------------------------

    def enqueue_directive(
        self,
        target_agent: str,
        directive: str,
        payload: Optional[Mapping[str, Any]] = None,
    ) -> int:
        now = utc_now_iso()
        payload_json = strict_json_dumps(dict(payload) if payload is not None else {})
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO directives (target_agent, directive, payload_json, consumed, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (str(target_agent), sanitize_clean_text(str(directive)), payload_json, now),
            )
            return int(cur.lastrowid or 0)

    def has_pending_directive(self, target_agent: str, directive: str) -> bool:
        """Return True if an unconsumed directive with the same target and action is already queued."""
        conn = self._get_connection()
        row = conn.execute(
            """
            SELECT 1 FROM directives
            WHERE target_agent = ? AND directive = ? AND consumed = 0
            LIMIT 1
            """,
            (str(target_agent), sanitize_clean_text(str(directive))),
        ).fetchone()
        return row is not None

    def consume_directives(
        self,
        target_agent: str,
        *,
        include_broadcast: bool = True,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        lim = max(1, int(limit))
        with self._write_tx() as conn:
            if include_broadcast:
                rows = conn.execute(
                    """
                    SELECT * FROM directives
                    WHERE target_agent IN (?, 'all') AND consumed = 0
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (str(target_agent), lim),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM directives
                    WHERE target_agent = ? AND consumed = 0
                    ORDER BY id ASC
                    LIMIT ?
                    """,
                    (str(target_agent), lim),
                ).fetchall()
            if not rows:
                return []
            ids = [int(r["id"]) for r in rows]
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"UPDATE directives SET consumed = 1 WHERE id IN ({placeholders})", ids)
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = _row_to_dict(r)
            d["consumed"] = 1
            try:
                d["payload"] = json.loads(str(d["payload_json"]))
            except json.JSONDecodeError:
                d["payload"] = {}
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Circuit Breakers
    # ------------------------------------------------------------------

    def record_breaker_success(self, track: str) -> Dict[str, Any]:
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO circuit_breakers (track, consecutive_failures, state, opened_at, cooldown_until, last_error)
                VALUES (?, 0, 'closed', NULL, NULL, NULL)
                ON CONFLICT(track) DO UPDATE SET
                    consecutive_failures = 0,
                    state = 'closed',
                    opened_at = NULL,
                    cooldown_until = NULL,
                    last_error = NULL
                """,
                (str(track),),
            )
            row = conn.execute(
                "SELECT * FROM circuit_breakers WHERE track = ?",
                (str(track),),
            ).fetchone()
            return _row_to_dict(row) if row is not None else {}

    def record_breaker_failure(
        self,
        track: str,
        error: str,
        *,
        failure_threshold: int = 5,
        base_cooldown_sec: float = 30.0,
        max_cooldown_sec: float = 900.0,
    ) -> Dict[str, Any]:
        now = utc_now_iso()
        clean_err = sanitize_clean_text(str(error))[:1000]
        thresh = max(1, int(failure_threshold))
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM circuit_breakers WHERE track = ?",
                (str(track),),
            ).fetchone()
            failures = (int(row["consecutive_failures"]) if row is not None else 0) + 1
            if failures >= thresh:
                exponent = min(8, failures - thresh)
                cooldown = min(float(max_cooldown_sec), float(base_cooldown_sec) * (2.0**exponent))
                state = "open"
                opened_at: Optional[str] = now
                cooldown_until: Optional[str] = utc_future_iso(cooldown)
            else:
                state = "closed"
                opened_at = None
                cooldown_until = None
            conn.execute(
                """
                INSERT INTO circuit_breakers (track, consecutive_failures, state, opened_at, cooldown_until, last_error)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(track) DO UPDATE SET
                    consecutive_failures = excluded.consecutive_failures,
                    state = excluded.state,
                    opened_at = excluded.opened_at,
                    cooldown_until = excluded.cooldown_until,
                    last_error = excluded.last_error
                """,
                (str(track), failures, state, opened_at, cooldown_until, clean_err),
            )
            updated = conn.execute(
                "SELECT * FROM circuit_breakers WHERE track = ?",
                (str(track),),
            ).fetchone()
            return _row_to_dict(updated) if updated is not None else {}

    def is_breaker_open(self, track: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
        now = utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM circuit_breakers WHERE track = ?",
                (str(track),),
            ).fetchone()
            if row is None:
                return False, None
            info = _row_to_dict(row)
            if str(info["state"]) != "open":
                return False, info
            cooldown_until = info.get("cooldown_until")
            if cooldown_until is not None and str(cooldown_until) <= now:
                conn.execute(
                    "UPDATE circuit_breakers SET state = 'half_open' WHERE track = ?",
                    (str(track),),
                )
                info["state"] = "half_open"
                return False, info
            return True, info

    def reset_breaker(self, track: Optional[str] = None) -> int:
        with self._write_tx() as conn:
            if track is not None:
                cur = conn.execute(
                    """
                    UPDATE circuit_breakers
                    SET consecutive_failures = 0, state = 'closed', opened_at = NULL,
                        cooldown_until = NULL, last_error = NULL
                    WHERE track = ?
                    """,
                    (str(track),),
                )
                return int(cur.rowcount)
            cur = conn.execute(
                """
                UPDATE circuit_breakers
                SET consecutive_failures = 0, state = 'closed', opened_at = NULL,
                    cooldown_until = NULL, last_error = NULL
                """
            )
            return int(cur.rowcount)

    # ------------------------------------------------------------------
    # Exoplanet Discovery Queue & Candidates
    # ------------------------------------------------------------------

    def enqueue_astro_target(
        self,
        tic_id: int,
        target_name: str,
        *,
        mission: str = "TESS",
        sector: int = 0,
        priority: int = 100,
        raw_fits_path: Optional[str] = None,
        requeue_if_exists: bool = False,
    ) -> bool:
        now = utc_now_iso()
        clean_name = sanitize_clean_text(str(target_name))
        with self._write_tx() as conn:
            if requeue_if_exists:
                cur = conn.execute(
                    """
                    INSERT INTO astro_queue (
                        tic_id, target_name, mission, sector, priority, status,
                        attempts, next_retry_at, raw_fits_path, last_error, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'queued', 0, NULL, ?, NULL, ?)
                    ON CONFLICT(tic_id, mission, sector) DO UPDATE SET
                        target_name = excluded.target_name,
                        priority = MAX(astro_queue.priority, excluded.priority),
                        status = 'queued',
                        next_retry_at = NULL,
                        raw_fits_path = COALESCE(excluded.raw_fits_path, astro_queue.raw_fits_path),
                        last_error = NULL,
                        updated_at = excluded.updated_at
                    """,
                    (
                        int(tic_id),
                        clean_name,
                        str(mission),
                        int(sector),
                        int(priority),
                        str(raw_fits_path) if raw_fits_path is not None else None,
                        now,
                    ),
                )
                return int(cur.rowcount) > 0
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO astro_queue (
                    tic_id, target_name, mission, sector, priority, status,
                    attempts, next_retry_at, raw_fits_path, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'queued', 0, NULL, ?, NULL, ?)
                """,
                (
                    int(tic_id),
                    clean_name,
                    str(mission),
                    int(sector),
                    int(priority),
                    str(raw_fits_path) if raw_fits_path is not None else None,
                    now,
                ),
            )
            return int(cur.rowcount) > 0

    def enqueue_astro_targets_bulk(self, targets: Sequence[Mapping[str, Any]]) -> int:
        if not targets:
            return 0
        now = utc_now_iso()
        inserted = 0
        with self._write_tx() as conn:
            for t in targets:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO astro_queue (
                        tic_id, target_name, mission, sector, priority, status,
                        attempts, next_retry_at, raw_fits_path, last_error, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'queued', 0, NULL, ?, NULL, ?)
                    """,
                    (
                        int(t["tic_id"]),
                        sanitize_clean_text(str(t.get("target_name") or f"TIC {int(t['tic_id'])}")),
                        str(t.get("mission") or "TESS"),
                        int(t.get("sector") or 0),
                        int(t.get("priority") or 100),
                        str(t["raw_fits_path"]) if t.get("raw_fits_path") is not None else None,
                        now,
                    ),
                )
                inserted += int(cur.rowcount)
        return inserted

    def count_astro_queue(self, status: Optional[str] = None) -> int:
        conn = self._get_connection()
        if status is not None:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM astro_queue WHERE status = ?",
                (str(status),),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM astro_queue").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def claim_next_astro_target(self, *, max_attempts: int = 5) -> Optional[Dict[str, Any]]:
        """Atomically claim the highest-priority ready target from ``astro_queue``."""
        now = utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT * FROM astro_queue
                WHERE status IN ('queued', 'retry')
                  AND attempts < ?
                  AND (next_retry_at IS NULL OR next_retry_at <= ?)
                ORDER BY priority DESC, id ASC
                LIMIT 1
                """,
                (max(1, int(max_attempts)), now),
            ).fetchone()
            if row is None:
                return None
            item_id = int(row["id"])
            conn.execute(
                """
                UPDATE astro_queue
                SET status = 'claimed', attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, item_id),
            )
            claimed = conn.execute("SELECT * FROM astro_queue WHERE id = ?", (item_id,)).fetchone()
            return _row_to_dict(claimed) if claimed is not None else None

    def complete_astro_target(
        self,
        item_id: int,
        *,
        status: str = "completed",
        raw_fits_path: Optional[str] = None,
        last_error: Optional[str] = None,
        retry_delay_sec: Optional[float] = None,
    ) -> None:
        now = utc_now_iso()
        next_retry = utc_future_iso(retry_delay_sec) if retry_delay_sec is not None else None
        clean_err = sanitize_clean_text(str(last_error))[:1000] if last_error is not None else None
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE astro_queue
                SET status = ?,
                    next_retry_at = ?,
                    raw_fits_path = COALESCE(?, raw_fits_path),
                    last_error = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (str(status), next_retry, raw_fits_path, clean_err, now, int(item_id)),
            )

    def get_evictable_astro_fits(self, *, limit: int = 100) -> List[Dict[str, Any]]:
        """Return completed astro targets with raw FITS paths that were NOT promoted."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT q.id, q.tic_id, q.target_name, q.sector, q.raw_fits_path
            FROM astro_queue q
            WHERE q.raw_fits_path IS NOT NULL
              AND q.raw_fits_path != ''
              AND q.status IN ('completed', 'failed')
              AND NOT EXISTS (
                  SELECT 1 FROM planet_candidates pc
                  WHERE pc.tic_id = q.tic_id AND pc.promoted = 1
              )
            ORDER BY q.updated_at ASC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def clear_astro_fits_path(self, item_id: int) -> None:
        now = utc_now_iso()
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE astro_queue SET raw_fits_path = NULL, updated_at = ? WHERE id = ?",
                (now, int(item_id)),
            )

    def purge_queued_astro_targets(
        self,
        *,
        max_sector_below: Optional[int] = None,
        max_priority: int = 499,
        purge_known_toi_names: bool = False,
    ) -> int:
        """Delete stale low-priority ``queued`` astro targets (e.g., when shifting focus sectors or skipping TOIs)."""
        with self._write_tx() as conn:
            if max_sector_below is not None and purge_known_toi_names:
                cur = conn.execute(
                    """
                    DELETE FROM astro_queue
                    WHERE status = 'queued'
                      AND priority <= ?
                      AND (sector < ? OR UPPER(target_name) LIKE 'TOI-%')
                    """,
                    (int(max_priority), int(max_sector_below)),
                )
            elif max_sector_below is not None:
                cur = conn.execute(
                    """
                    DELETE FROM astro_queue
                    WHERE status = 'queued'
                      AND priority <= ?
                      AND sector < ?
                    """,
                    (int(max_priority), int(max_sector_below)),
                )
            elif purge_known_toi_names:
                cur = conn.execute(
                    """
                    DELETE FROM astro_queue
                    WHERE status = 'queued'
                      AND priority <= ?
                      AND UPPER(target_name) LIKE 'TOI-%'
                    """,
                    (int(max_priority),),
                )
            else:
                cur = conn.execute(
                    """
                    DELETE FROM astro_queue
                    WHERE status = 'queued'
                      AND priority <= ?
                    """,
                    (int(max_priority),),
                )
            return int(cur.rowcount or 0)

    def demote_superseded_tic(
        self,
        tic_id: int,
        *,
        keep_candidate_id: Optional[int] = None,
        novelty_status: str = "FALSE_POSITIVE_SUPERSEDED",
        reason: str = "",
    ) -> int:
        """Demote older promoted rows for ``tic_id`` after deep vetting proves a false positive."""
        clean_status = sanitize_clean_text(str(novelty_status)) or "FALSE_POSITIVE_SUPERSEDED"
        clean_reason = sanitize_clean_text(str(reason))
        with self._write_tx() as conn:
            if keep_candidate_id is not None:
                rows = conn.execute(
                    "SELECT id, audit_json FROM planet_candidates WHERE tic_id = ? AND promoted = 1 AND id != ?",
                    (int(tic_id), int(keep_candidate_id)),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, audit_json FROM planet_candidates WHERE tic_id = ? AND promoted = 1",
                    (int(tic_id),),
                ).fetchall()
            demoted = 0
            for row in rows:
                cid = int(row["id"])
                try:
                    audit_obj = json.loads(str(row["audit_json"]))
                    if not isinstance(audit_obj, dict):
                        audit_obj = {"prior_audit": audit_obj}
                except (ValueError, TypeError):
                    audit_obj = {}
                audit_obj["superseded_by_deep_vetting"] = {
                    "demoted_at_utc": utc_now_iso(),
                    "superseded_by_candidate_id": keep_candidate_id,
                    "new_novelty_status": clean_status,
                    "reason": clean_reason,
                }
                conn.execute(
                    """
                    UPDATE planet_candidates
                    SET promoted = 0,
                        novelty_status = ?,
                        audit_json = ?
                    WHERE id = ?
                    """,
                    (clean_status, strict_json_dumps(audit_obj), cid),
                )
                demoted += 1
            return demoted

    def record_planet_candidate(self, candidate: Mapping[str, Any]) -> int:
        now = str(candidate.get("discovered_at") or utc_now_iso())
        audit_payload = candidate.get("audit_json")
        if isinstance(audit_payload, str):
            try:
                parsed = json.loads(audit_payload)
                audit_json = strict_json_dumps(parsed)
            except json.JSONDecodeError:
                audit_json = strict_json_dumps({"raw_audit": audit_payload})
        elif audit_payload is not None:
            audit_json = strict_json_dumps(audit_payload)
        else:
            audit_json = strict_json_dumps(dict(candidate))

        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO planet_candidates (
                    tic_id, target_name, sector, period_days, t0_btjd, duration_days,
                    depth_ppm, snr, spn, sde, n_transits, odd_even_sigma, secondary_snr,
                    centroid_sigma, gate0_pass, gate1_pass, gate2_pass, promoted,
                    novelty_status, exofop_match, local_report_dir, repo_report_dir,
                    discovered_at, audit_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(candidate["tic_id"]),
                    sanitize_clean_text(str(candidate.get("target_name") or f"TIC {int(candidate['tic_id'])}")),
                    int(candidate.get("sector") or 0),
                    _optional_finite_float(candidate.get("period_days")),
                    _optional_finite_float(candidate.get("t0_btjd")),
                    _optional_finite_float(candidate.get("duration_days")),
                    _optional_finite_float(candidate.get("depth_ppm")),
                    _optional_finite_float(candidate.get("snr")),
                    _optional_finite_float(candidate.get("spn")),
                    _optional_finite_float(candidate.get("sde")),
                    _optional_int(candidate.get("n_transits")),
                    _optional_finite_float(candidate.get("odd_even_sigma")),
                    _optional_finite_float(candidate.get("secondary_snr")),
                    _optional_finite_float(candidate.get("centroid_sigma")),
                    1 if bool(candidate.get("gate0_pass")) else 0,
                    1 if bool(candidate.get("gate1_pass")) else 0,
                    1 if bool(candidate.get("gate2_pass")) else 0,
                    1 if bool(candidate.get("promoted")) else 0,
                    sanitize_clean_text(str(candidate.get("novelty_status") or "UNCLASSIFIED")),
                    (
                        sanitize_clean_text(str(candidate["exofop_match"]))
                        if candidate.get("exofop_match") is not None
                        else None
                    ),
                    str(candidate["local_report_dir"]) if candidate.get("local_report_dir") is not None else None,
                    str(candidate["repo_report_dir"]) if candidate.get("repo_report_dir") is not None else None,
                    now,
                    audit_json,
                ),
            )
            return int(cur.lastrowid or 0)

    def update_planet_candidate_reports(
        self,
        candidate_id: int,
        *,
        local_report_dir: Optional[str] = None,
        repo_report_dir: Optional[str] = None,
    ) -> None:
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE planet_candidates
                SET local_report_dir = COALESCE(?, local_report_dir),
                    repo_report_dir = COALESCE(?, repo_report_dir)
                WHERE id = ?
                """,
                (local_report_dir, repo_report_dir, int(candidate_id)),
            )

    def list_planet_candidates(
        self,
        *,
        promoted_only: bool = False,
        novelty_status: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        lim = max(1, int(limit))
        if promoted_only and novelty_status is not None:
            rows = conn.execute(
                """
                SELECT * FROM planet_candidates
                WHERE promoted = 1 AND novelty_status = ?
                ORDER BY promoted DESC, id DESC LIMIT ?
                """,
                (str(novelty_status), lim),
            ).fetchall()
        elif promoted_only:
            rows = conn.execute(
                """
                SELECT * FROM planet_candidates
                WHERE promoted = 1
                ORDER BY promoted DESC, id DESC LIMIT ?
                """,
                (lim,),
            ).fetchall()
        elif novelty_status is not None:
            rows = conn.execute(
                """
                SELECT * FROM planet_candidates
                WHERE novelty_status = ?
                ORDER BY promoted DESC, id DESC LIMIT ?
                """,
                (str(novelty_status), lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM planet_candidates ORDER BY promoted DESC, id DESC LIMIT ?",
                (lim,),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = _row_to_dict(r)
            try:
                item["audit"] = json.loads(str(item["audit_json"]))
            except json.JSONDecodeError:
                item["audit"] = {}
            out.append(item)
        return out

    def get_planet_candidate(
        self,
        *,
        candidate_id: Optional[int] = None,
        tic_id: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        conn = self._get_connection()
        row: Optional[sqlite3.Row] = None
        if candidate_id is not None:
            row = conn.execute(
                "SELECT * FROM planet_candidates WHERE id = ?",
                (int(candidate_id),),
            ).fetchone()
        elif tic_id is not None:
            row = conn.execute(
                "SELECT * FROM planet_candidates WHERE tic_id = ? ORDER BY promoted DESC, id DESC LIMIT 1",
                (int(tic_id),),
            ).fetchone()
        if row is None:
            return None
        item = _row_to_dict(row)
        try:
            item["audit"] = json.loads(str(item["audit_json"]))
        except json.JSONDecodeError:
            item["audit"] = {}
        return item

    def get_all_planet_candidates_raw(self) -> List[Dict[str, Any]]:
        """Return every row in ``planet_candidates`` (raw ``audit_json``) for cleaning & deduping."""
        conn = self._get_connection()
        rows = conn.execute("SELECT * FROM planet_candidates ORDER BY id ASC").fetchall()
        return [_row_to_dict(r) for r in rows]

    def update_planet_candidate_clean_state(
        self,
        candidate_id: int,
        *,
        gate0_pass: bool,
        gate1_pass: bool,
        gate2_pass: bool,
        promoted: bool,
        novelty_status: str,
        audit_json: str,
    ) -> None:
        """Atomically update a candidate's gates, promotion flag, novelty status, and audit payload."""
        clean_nov = sanitize_clean_text(str(novelty_status)) or "UNCLASSIFIED"
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE planet_candidates
                SET gate0_pass = ?,
                    gate1_pass = ?,
                    gate2_pass = ?,
                    promoted = ?,
                    novelty_status = ?,
                    audit_json = ?
                WHERE id = ?
                """,
                (
                    1 if gate0_pass else 0,
                    1 if gate1_pass else 0,
                    1 if gate2_pass else 0,
                    1 if promoted else 0,
                    clean_nov,
                    audit_json,
                    int(candidate_id),
                ),
            )

    def delete_planet_candidates_by_ids(self, candidate_ids: Sequence[int]) -> int:
        """Delete duplicate/collapsed candidate rows by primary key in safe chunks."""
        ids = sorted({int(i) for i in candidate_ids})
        if not ids:
            return 0
        deleted = 0
        chunk_size = 400
        with self._write_tx() as conn:
            for start in range(0, len(ids), chunk_size):
                chunk = ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"DELETE FROM planet_candidates WHERE id IN ({placeholders})",
                    chunk,
                )
                deleted += int(cur.rowcount or 0)
        return deleted

    def requeue_astro_target_priority(
        self,
        *,
        tic_id: int,
        target_name: str,
        sector: int = 0,
        priority: int = 950,
    ) -> int:
        """Re-enqueue a TIC at high priority (resetting existing queue row or inserting new)."""
        now = utc_now_iso()
        clean_name = sanitize_clean_text(str(target_name or f"TIC {int(tic_id)}"))
        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM astro_queue WHERE tic_id = ? ORDER BY id DESC LIMIT 1",
                (int(tic_id),),
            ).fetchone()
            if existing is not None:
                qid = int(existing["id"])
                conn.execute(
                    """
                    UPDATE astro_queue
                    SET status = 'queued',
                        priority = MAX(priority, ?),
                        attempts = 0,
                        next_retry_at = NULL,
                        last_error = NULL,
                        updated_at = ?
                    WHERE id = ?
                    """,
                    (int(priority), now, qid),
                )
                return qid
            cur = conn.execute(
                """
                INSERT INTO astro_queue (
                    tic_id, target_name, mission, sector, priority, status,
                    attempts, next_retry_at, raw_fits_path, last_error, updated_at
                )
                VALUES (?, ?, 'TESS', ?, ?, 'queued', 0, NULL, NULL, NULL, ?)
                """,
                (int(tic_id), clean_name, int(sector), int(priority), now),
            )
            return int(cur.lastrowid or 0)

    def list_completed_astro_tic_ids(self) -> List[int]:
        """Return sorted unique TIC IDs already completed/audited in local SQLite."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT DISTINCT tic_id FROM (
                SELECT tic_id FROM astro_queue WHERE status = 'completed'
                UNION
                SELECT tic_id FROM planet_candidates
            )
            ORDER BY tic_id ASC
            """
        ).fetchall()
        return [int(r["tic_id"]) for r in rows if r["tic_id"] is not None]

    def mark_peer_audited_tics(self, tic_ids: Sequence[int]) -> int:
        """Record TIC IDs already audited by peer computers as completed in ``astro_queue``."""
        unique_tics = sorted({int(t) for t in tic_ids if int(t) > 0})
        if not unique_tics:
            return 0
        now = utc_now_iso()
        existing_set = set(self.list_completed_astro_tic_ids())
        to_mark = [t for t in unique_tics if t not in existing_set]
        if not to_mark:
            return 0
        inserted = 0
        with self._write_tx() as conn:
            for tid in to_mark:
                # Skip if already queued at high explicit priority (>= 500) locally
                hi_row = conn.execute(
                    "SELECT 1 FROM astro_queue WHERE tic_id = ? AND status = 'queued' AND priority >= 500 LIMIT 1",
                    (tid,),
                ).fetchone()
                if hi_row is not None:
                    continue
                # Cancel any low-priority duplicate queued entry for this peer-audited TIC
                conn.execute(
                    """
                    UPDATE astro_queue
                    SET status = 'completed', last_error = 'audited_by_peer_node', updated_at = ?
                    WHERE tic_id = ? AND status = 'queued' AND priority < 500
                    """,
                    (now, tid),
                )
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO astro_queue (
                        tic_id, target_name, mission, sector, priority, status,
                        attempts, next_retry_at, raw_fits_path, last_error, updated_at
                    )
                    VALUES (?, ?, 'TESS', 0, 50, 'completed', 0, NULL, NULL, 'audited_by_peer_node', ?)
                    """,
                    (tid, f"TIC {tid}", now),
                )
                inserted += int(cur.rowcount or 0)
        return inserted

    # ------------------------------------------------------------------
    # MINERvA Queue & Milestones
    # ------------------------------------------------------------------

    def enqueue_minerva_subrun(
        self,
        playlist: str,
        stream_type: str,
        subrun_index: int,
        xrootd_url: str,
        *,
        priority: int = 100,
    ) -> bool:
        now = utc_now_iso()
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO minerva_queue (
                    playlist, stream_type, subrun_index, xrootd_url, priority,
                    status, attempts, pot_used, events_selected, last_error, updated_at
                )
                VALUES (?, ?, ?, ?, ?, 'queued', 0, 0.0, 0, NULL, ?)
                """,
                (
                    sanitize_clean_text(str(playlist)),
                    sanitize_clean_text(str(stream_type).upper()),
                    int(subrun_index),
                    sanitize_clean_text(str(xrootd_url)),
                    int(priority),
                    now,
                ),
            )
            return int(cur.rowcount) > 0

    def enqueue_minerva_subruns_bulk(self, items: Sequence[Mapping[str, Any]]) -> int:
        if not items:
            return 0
        now = utc_now_iso()
        inserted = 0
        with self._write_tx() as conn:
            for item in items:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO minerva_queue (
                        playlist, stream_type, subrun_index, xrootd_url, priority,
                        status, attempts, pot_used, events_selected, last_error, updated_at
                    )
                    VALUES (?, ?, ?, ?, ?, 'queued', 0, 0.0, 0, NULL, ?)
                    """,
                    (
                        sanitize_clean_text(str(item["playlist"])),
                        sanitize_clean_text(str(item["stream_type"]).upper()),
                        int(item["subrun_index"]),
                        sanitize_clean_text(str(item["xrootd_url"])),
                        int(item.get("priority") or 100),
                        now,
                    ),
                )
                inserted += int(cur.rowcount)
        return inserted

    def claim_next_minerva_subrun(self, *, max_attempts: int = 5) -> Optional[Dict[str, Any]]:
        """Atomically claim the next ready MINERvA subrun from ``minerva_queue``."""
        now = utc_now_iso()
        with self._write_tx() as conn:
            row = conn.execute(
                """
                SELECT * FROM minerva_queue
                WHERE status IN ('queued', 'retry') AND attempts < ?
                ORDER BY priority DESC, id ASC
                LIMIT 1
                """,
                (max(1, int(max_attempts)),),
            ).fetchone()
            if row is None:
                return None
            item_id = int(row["id"])
            conn.execute(
                """
                UPDATE minerva_queue
                SET status = 'claimed', attempts = attempts + 1, updated_at = ?
                WHERE id = ?
                """,
                (now, item_id),
            )
            claimed = conn.execute("SELECT * FROM minerva_queue WHERE id = ?", (item_id,)).fetchone()
            return _row_to_dict(claimed) if claimed is not None else None

    def complete_minerva_subrun(
        self,
        item_id: int,
        *,
        status: str = "completed",
        pot_used: float = 0.0,
        events_selected: int = 0,
        last_error: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        pot = float(pot_used) if math.isfinite(float(pot_used)) else 0.0
        clean_err = sanitize_clean_text(str(last_error))[:1000] if last_error is not None else None
        with self._write_tx() as conn:
            conn.execute(
                """
                UPDATE minerva_queue
                SET status = ?, pot_used = ?, events_selected = ?, last_error = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(status), pot, max(0, int(events_selected)), clean_err, now, int(item_id)),
            )

    def summarize_minerva_playlist_progress(self, playlist: str) -> Dict[str, Any]:
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT stream_type, status, COUNT(*) AS cnt,
                   COALESCE(SUM(pot_used), 0.0) AS pot_sum,
                   COALESCE(SUM(events_selected), 0) AS ev_sum
            FROM minerva_queue
            WHERE playlist = ?
            GROUP BY stream_type, status
            """,
            (str(playlist),),
        ).fetchall()
        mc_subruns = 0
        data_subruns = 0
        total_pot_mc = 0.0
        total_pot_data = 0.0
        events_total = 0
        queued_remaining = 0
        for r in rows:
            st = str(r["stream_type"]).upper()
            status = str(r["status"])
            cnt = int(r["cnt"])
            if status == "completed":
                if st == "MC":
                    mc_subruns += cnt
                    total_pot_mc += float(r["pot_sum"])
                elif st == "DATA":
                    data_subruns += cnt
                    total_pot_data += float(r["pot_sum"])
                events_total += int(r["ev_sum"])
            elif status in ("queued", "retry"):
                queued_remaining += cnt
        return {
            "playlist": str(playlist),
            "mc_subruns": mc_subruns,
            "data_subruns": data_subruns,
            "total_pot_mc": total_pot_mc,
            "total_pot_data": total_pot_data,
            "events_selected_total": events_total,
            "queued_remaining": queued_remaining,
        }

    def record_minerva_milestone(self, milestone: Mapping[str, Any]) -> int:
        now = str(milestone.get("recorded_at") or utc_now_iso())
        summary_raw = milestone.get("summary_json")
        if isinstance(summary_raw, str):
            try:
                summary_json = strict_json_dumps(json.loads(summary_raw))
            except json.JSONDecodeError:
                summary_json = strict_json_dumps({"raw_summary": summary_raw})
        elif summary_raw is not None:
            summary_json = strict_json_dumps(summary_raw)
        else:
            summary_json = strict_json_dumps(dict(milestone))

        gate0 = bool(milestone.get("gate0_pass"))
        gate1 = bool(milestone.get("gate1_pass"))
        gate2 = bool(milestone.get("gate2_pass"))
        # Strict fail-closed blinding invariant at database write boundary too
        unblinded = bool(milestone.get("unblinded")) and gate0 and gate1 and gate2

        with self._write_tx() as conn:
            cur = conn.execute(
                """
                INSERT INTO minerva_milestones (
                    playlist, mc_subruns, data_subruns, total_pot_data, total_pot_mc,
                    gate0_pass, gate1_pass, gate2_pass, unblinded, w_window_events,
                    local_report_dir, repo_report_dir, summary_json, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sanitize_clean_text(str(milestone.get("playlist") or "minervame1A")),
                    max(0, int(milestone.get("mc_subruns") or 0)),
                    max(0, int(milestone.get("data_subruns") or 0)),
                    _optional_finite_float(milestone.get("total_pot_data")) or 0.0,
                    _optional_finite_float(milestone.get("total_pot_mc")) or 0.0,
                    1 if gate0 else 0,
                    1 if gate1 else 0,
                    1 if gate2 else 0,
                    1 if unblinded else 0,
                    max(0, int(milestone.get("w_window_events") or 0)),
                    str(milestone["local_report_dir"]) if milestone.get("local_report_dir") is not None else None,
                    str(milestone["repo_report_dir"]) if milestone.get("repo_report_dir") is not None else None,
                    summary_json,
                    now,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_evictable_minerva_subruns(self, *, limit: int = 100) -> List[Dict[str, Any]]:
        """Return completed MINERvA subruns whose playlist already has a recorded milestone."""
        conn = self._get_connection()
        rows = conn.execute(
            """
            SELECT mq.id, mq.playlist, mq.stream_type, mq.subrun_index, mq.xrootd_url
            FROM minerva_queue mq
            WHERE mq.status = 'completed'
              AND EXISTS (
                  SELECT 1 FROM minerva_milestones mm
                  WHERE mm.playlist = mq.playlist
              )
            ORDER BY mq.updated_at ASC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def list_minerva_milestones(
        self,
        *,
        playlist: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        if playlist is not None:
            rows = conn.execute(
                "SELECT * FROM minerva_milestones WHERE playlist = ? ORDER BY id DESC LIMIT ?",
                (str(playlist), max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM minerva_milestones ORDER BY id DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            item = _row_to_dict(r)
            try:
                item["summary"] = json.loads(str(item["summary_json"]))
            except json.JSONDecodeError:
                item["summary"] = {}
            out.append(item)
        return out

    # ------------------------------------------------------------------
    # arXiv Papers
    # ------------------------------------------------------------------

    def upsert_arxiv_paper(self, paper: Mapping[str, Any]) -> bool:
        now = str(paper.get("fetched_at") or utc_now_iso())
        arxiv_id = sanitize_clean_text(str(paper["arxiv_id"])).strip()
        if not arxiv_id:
            return False
        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT 1 FROM arxiv_papers WHERE arxiv_id = ?",
                (arxiv_id,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO arxiv_papers (
                    arxiv_id, title, authors, category, published,
                    relevance_track, summary, llm_triage, fetched_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(arxiv_id) DO UPDATE SET
                    title = excluded.title,
                    authors = excluded.authors,
                    category = excluded.category,
                    published = excluded.published,
                    relevance_track = excluded.relevance_track,
                    summary = excluded.summary,
                    llm_triage = COALESCE(excluded.llm_triage, arxiv_papers.llm_triage),
                    fetched_at = excluded.fetched_at
                """,
                (
                    arxiv_id,
                    sanitize_clean_text(str(paper.get("title") or "")),
                    sanitize_clean_text(str(paper.get("authors") or "")),
                    sanitize_clean_text(str(paper.get("category") or "")),
                    sanitize_clean_text(str(paper.get("published") or "")),
                    sanitize_clean_text(str(paper.get("relevance_track") or "general")),
                    sanitize_clean_text(str(paper.get("summary") or "")),
                    (
                        sanitize_clean_text(str(paper["llm_triage"]))
                        if paper.get("llm_triage") is not None
                        else None
                    ),
                    now,
                ),
            )
            return existing is None

    def list_arxiv_papers(
        self,
        *,
        relevance_track: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        if relevance_track is not None:
            rows = conn.execute(
                "SELECT * FROM arxiv_papers WHERE relevance_track = ? ORDER BY published DESC, fetched_at DESC LIMIT ?",
                (str(relevance_track), max(1, int(limit))),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM arxiv_papers ORDER BY published DESC, fetched_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Crash Recovery & Full Structured Snapshot
    # ------------------------------------------------------------------

    def reclaim_stale_claims(self, *, stale_after_sec: float = 1800.0) -> Dict[str, int]:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=float(stale_after_sec))).isoformat(
            timespec="microseconds"
        )
        now = utc_now_iso()
        with self._write_tx() as conn:
            cur_a = conn.execute(
                """
                UPDATE astro_queue
                SET status = 'retry', next_retry_at = ?, updated_at = ?,
                    last_error = COALESCE(last_error, 'Reclaimed stale claim after worker interruption')
                WHERE status = 'claimed' AND updated_at < ?
                """,
                (now, now, cutoff),
            )
            cur_m = conn.execute(
                """
                UPDATE minerva_queue
                SET status = 'retry', updated_at = ?,
                    last_error = COALESCE(last_error, 'Reclaimed stale claim after worker interruption')
                WHERE status = 'claimed' AND updated_at < ?
                """,
                (now, cutoff),
            )
            cur_ar = conn.execute(
                """
                UPDATE autoresearch_sessions
                SET status = 'stale_reclaimed', updated_at = ?
                WHERE status = 'active' AND updated_at < ?
                """,
                (now, cutoff),
            )
            return {
                "astro_reclaimed": int(cur_a.rowcount),
                "minerva_reclaimed": int(cur_m.rowcount),
                "autoresearch_reclaimed": int(cur_ar.rowcount),
            }

    # ------------------------------------------------------------------
    # ACDSO Autoresearch Sessions & Trials (WAL SQLite)
    # ------------------------------------------------------------------

    def upsert_autoresearch_session(
        self,
        *,
        session_id: str,
        domain: str,
        status: str,
        ratchet_mode: str,
        sandbox_backend: str,
        workspace_dir: str,
        results_tsv_path: str,
        oracle_sha256: str,
        best_commit_sha: str,
        best_metric: Optional[float],
        metric_name: str,
        trials_completed: int,
        keeps_count: int,
        config_json: str,
    ) -> None:
        now = utc_now_iso()
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO autoresearch_sessions (
                    session_id, domain, status, ratchet_mode, sandbox_backend,
                    workspace_dir, results_tsv_path, oracle_sha256, best_commit_sha,
                    best_metric, metric_name, trials_completed, keeps_count,
                    config_json, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    status = excluded.status,
                    best_commit_sha = excluded.best_commit_sha,
                    best_metric = excluded.best_metric,
                    trials_completed = excluded.trials_completed,
                    keeps_count = excluded.keeps_count,
                    config_json = excluded.config_json,
                    updated_at = excluded.updated_at
                """,
                (
                    sanitize_clean_text(session_id),
                    sanitize_clean_text(domain),
                    sanitize_clean_text(status),
                    sanitize_clean_text(ratchet_mode),
                    sanitize_clean_text(sandbox_backend),
                    sanitize_clean_text(workspace_dir),
                    sanitize_clean_text(results_tsv_path),
                    sanitize_clean_text(oracle_sha256),
                    sanitize_clean_text(best_commit_sha),
                    _optional_finite_float(best_metric),
                    sanitize_clean_text(metric_name),
                    int(trials_completed),
                    int(keeps_count),
                    sanitize_clean_text(config_json),
                    now,
                    now,
                ),
            )

    def record_autoresearch_trial(self, trial: Mapping[str, Any]) -> None:
        now = str(trial.get("created_at_utc") or utc_now_iso())
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO autoresearch_trials (
                    session_id, trial_id, domain, commit_sha, status, metric, metric_name,
                    train_time_s, peak_mem_mb, latency_ms_per_row, risk_penalty, robustness_drop,
                    wall_time_s, description, proposer_backend, sandbox_backend,
                    ast_sha256, oracle_sha256, decision_json, error, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, trial_id) DO UPDATE SET
                    commit_sha = excluded.commit_sha,
                    status = excluded.status,
                    metric = excluded.metric,
                    error = excluded.error
                """,
                (
                    sanitize_clean_text(str(trial.get("session_id", ""))),
                    int(trial.get("trial_id", 0)),
                    sanitize_clean_text(str(trial.get("domain", ""))),
                    sanitize_clean_text(str(trial.get("commit_sha", ""))),
                    sanitize_clean_text(str(trial.get("status", "crash"))),
                    _optional_finite_float(trial.get("metric")),
                    sanitize_clean_text(str(trial.get("metric_name", "score"))),
                    float(_optional_finite_float(trial.get("train_time_s")) or 0.0),
                    float(_optional_finite_float(trial.get("peak_mem_mb")) or 0.0),
                    float(_optional_finite_float(trial.get("latency_ms_per_row")) or 0.0),
                    float(_optional_finite_float(trial.get("risk_penalty")) or 0.0),
                    float(_optional_finite_float(trial.get("robustness_drop")) or 0.0),
                    float(_optional_finite_float(trial.get("wall_time_s")) or 0.0),
                    sanitize_clean_text(str(trial.get("description", ""))),
                    sanitize_clean_text(str(trial.get("proposer_backend", ""))),
                    sanitize_clean_text(str(trial.get("sandbox_backend", ""))),
                    sanitize_clean_text(str(trial.get("ast_sha256", ""))),
                    sanitize_clean_text(str(trial.get("oracle_sha256", ""))),
                    strict_json_dumps(trial.get("decision") or {}),
                    sanitize_clean_text(str(trial["error"])) if trial.get("error") is not None else None,
                    now,
                ),
            )

    def list_autoresearch_sessions(
        self,
        *,
        domain: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        lim = max(1, min(int(limit), 500))
        if domain:
            rows = conn.execute(
                "SELECT * FROM autoresearch_sessions WHERE domain = ? ORDER BY updated_at DESC LIMIT ?",
                (str(domain), lim),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM autoresearch_sessions ORDER BY updated_at DESC LIMIT ?",
                (lim,),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]

    def get_autoresearch_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_connection()
        row = conn.execute(
            "SELECT * FROM autoresearch_sessions WHERE session_id = ?",
            (str(session_id),),
        ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_autoresearch_trials(
        self,
        session_id: str,
        *,
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        conn = self._get_connection()
        lim = max(1, min(int(limit), 2000))
        rows = conn.execute(
            "SELECT * FROM autoresearch_trials WHERE session_id = ? ORDER BY trial_id ASC LIMIT ?",
            (str(session_id), lim),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = _row_to_dict(r)
            try:
                d["decision"] = json.loads(str(d.get("decision_json") or "{}"))
            except json.JSONDecodeError:
                d["decision"] = {}
            out.append(d)
        return out

    def snapshot(self, *, recent_limit: int = 20) -> Dict[str, Any]:
        """Return a comprehensive, strict-JSON-safe snapshot for MCP & digest reporting."""
        lim = max(1, int(recent_limit))
        conn = self._get_connection()

        def _status_counts(sql: str) -> Dict[str, int]:
            rows = conn.execute(sql).fetchall()
            return {str(r["status"]): int(r["cnt"]) for r in rows}

        astro_counts = _status_counts("SELECT status, COUNT(*) AS cnt FROM astro_queue GROUP BY status")
        minerva_counts = _status_counts("SELECT status, COUNT(*) AS cnt FROM minerva_queue GROUP BY status")
        msg_counts = _status_counts("SELECT status, COUNT(*) AS cnt FROM swarm_messages GROUP BY status")

        cand_tot_row = conn.execute(
            """
            SELECT COUNT(*) AS total,
                   COALESCE(SUM(promoted), 0) AS promoted,
                   COALESCE(SUM(CASE WHEN novelty_status = 'NOVEL_CANDIDATE' AND promoted = 1 THEN 1 ELSE 0 END), 0) AS novel_promoted
            FROM planet_candidates
            """
        ).fetchone()
        minerva_pot_row = conn.execute(
            """
            SELECT COALESCE(SUM(CASE WHEN stream_type = 'DATA' AND status = 'completed' THEN pot_used ELSE 0.0 END), 0.0) AS pot_data,
                   COALESCE(SUM(CASE WHEN stream_type = 'MC' AND status = 'completed' THEN pot_used ELSE 0.0 END), 0.0) AS pot_mc,
                   COALESCE(SUM(CASE WHEN status = 'completed' THEN events_selected ELSE 0 END), 0) AS events_selected
            FROM minerva_queue
            """
        ).fetchone()
        arxiv_cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM arxiv_papers").fetchone()
        dir_pending_row = conn.execute("SELECT COUNT(*) AS cnt FROM directives WHERE consumed = 0").fetchone()

        breakers = [_row_to_dict(r) for r in conn.execute("SELECT * FROM circuit_breakers ORDER BY track ASC").fetchall()]
        kv_rows = conn.execute("SELECT key, value_json, updated_at FROM swarm_kv ORDER BY key ASC").fetchall()
        kv_map: Dict[str, Any] = {}
        for r in kv_rows:
            try:
                kv_map[str(r["key"])] = json.loads(str(r["value_json"]))
            except json.JSONDecodeError:
                kv_map[str(r["key"])] = str(r["value_json"])

        return {
            "timestamp_utc": utc_now_iso(),
            "db_path": str(self.db_path),
            "journal_mode": self.journal_mode(),
            "heartbeats": self.list_heartbeats(),
            "circuit_breakers": breakers,
            "queues": {
                "astro": astro_counts,
                "minerva": minerva_counts,
                "messages": msg_counts,
                "pending_directives": int(dir_pending_row["cnt"]) if dir_pending_row is not None else 0,
            },
            "astro_summary": {
                "candidates_audited": int(cand_tot_row["total"]) if cand_tot_row is not None else 0,
                "candidates_promoted": int(cand_tot_row["promoted"]) if cand_tot_row is not None else 0,
                "novel_promoted": int(cand_tot_row["novel_promoted"]) if cand_tot_row is not None else 0,
                "next_tess_sector": kv_map.get("next_tess_sector", 1),
                "recent_candidates": self.list_planet_candidates(limit=lim),
            },
            "minerva_summary": {
                "total_pot_data": float(minerva_pot_row["pot_data"]) if minerva_pot_row is not None else 0.0,
                "total_pot_mc": float(minerva_pot_row["pot_mc"]) if minerva_pot_row is not None else 0.0,
                "events_selected_total": int(minerva_pot_row["events_selected"]) if minerva_pot_row is not None else 0,
                "recent_milestones": self.list_minerva_milestones(limit=lim),
            },
            "literature_summary": {
                "papers_indexed": int(arxiv_cnt_row["cnt"]) if arxiv_cnt_row is not None else 0,
                "recent_papers": self.list_arxiv_papers(limit=lim),
            },
            "autoresearch_summary": {
                "sessions_total": int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM autoresearch_sessions").fetchone()["cnt"]
                ),
                "trials_total": int(
                    conn.execute("SELECT COUNT(*) AS cnt FROM autoresearch_trials").fetchone()["cnt"]
                ),
                "recent_sessions": self.list_autoresearch_sessions(limit=min(lim, 20)),
            },
            "kv": kv_map,
        }
