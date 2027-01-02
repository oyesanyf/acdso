"""Flask application backing the ACDSO web GUI.

Design notes
------------
The pipeline itself lives in ``run_acdso.py`` (~11k lines, argparse driven).
Rather than re-import and re-wire its internals, this GUI builds the exact
same command line and runs it as a subprocess, streaming stdout back to the
browser.  That keeps the GUI honest: every flag exposed here means the same
thing it means on the command line, and there is no second code path to keep
in sync.

One run at a time.  ACDSO writes artifacts to ``reports/`` under
deterministic, dataset-derived names (``reports/predictions_<base>_<target>
_full_dataset.csv`` and friends), so two concurrent runs on the same file
would silently clobber each other's output.  The manager refuses to start a
second job while one is live.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_file, stream_with_context
from werkzeug.exceptions import HTTPException
from werkzeug.utils import secure_filename

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from .auto_config import (
    FolderDataset,
    auto_configure_folder,
    auto_configure_upload,
    scan_folder_dataset,
)

# src/acdso/webui/app.py -> src/acdso/webui -> src/acdso -> src -> <repo root>
REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER = REPO_ROOT / "run_acdso.py"
UPLOAD_DIR = REPO_ROOT / "uploads"
REPORTS_DIR = REPO_ROOT / "reports"
LOG_DIR = REPORTS_DIR / "webui_logs"

#: Formats ``run_acdso.py`` documents as loadable (including scientific FITS/NetCDF/HDF5/ROOT).
ALLOWED_SUFFIXES = {
    ".csv",
    ".xlsx",
    ".xls",
    ".parquet",
    ".json",
    ".feather",
    ".pkl",
    ".fits",
    ".fit",
    ".fts",
    ".nc",
    ".nc4",
    ".cdf",
    ".h5",
    ".hdf5",
    ".root",
}

MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_LOG_LINES = 40_000
MAX_PERSISTED_UPLOADS = 50

_UPLOAD_INDEX_LOCK = threading.Lock()
_REPORT_CACHE_LOCK = threading.Lock()
_UI_SESSION_LOCK = threading.Lock()
_REPORT_CACHE: dict[str, Any] = {"sig": None, "items": []}
_MAX_UI_SESSION_BYTES = 65_536

_UPLOAD_FILE_RE = re.compile(r"^(?P<stem>.+)_(?P<id>[0-9a-f]{12})$", re.IGNORECASE)
_PROGRESS_RE = re.compile(r"^\[ACDSO_PROGRESS\]\s*(\{.*\})\s*$")


# ---------------------------------------------------------------------------
# Flag specification -- single source of truth for the form and for argv
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Flag:
    """One CLI flag, rendered into the form and back out into argv."""

    name: str  # form field name
    cli: str  # flag as passed to run_acdso.py
    kind: str  # bool | text | int | float | choice | columns
    label: str
    help: str = ""
    default: Any = None
    choices: tuple[str, ...] = ()
    group: str = "General"
    dead: bool = False
    tier: str = "advanced"  # core | mode | advanced | dead
    depends_on: str = ""


FLAGS: tuple[Flag, ...] = (
    # --- What to predict -------------------------------------------------
    Flag(
        "predict", "--predict", "columns", "Predict target(s)",
        "Train fresh model(s) and write predictions for the whole dataset. "
        "This is the main path: pick one or more columns.",
        group="Target", tier="core",
    ),
    Flag(
        "target", "--target", "columns", "Train-only target(s)",
        "Train without the prediction step. Leave empty when using "
        "'Predict target(s)' above -- setting both is redundant.",
        group="Target", tier="core",
    ),
    Flag(
        "multi_output", "--multi-output", "bool", "Multi-output model",
        "One model predicting all targets at once instead of one model per target.",
        default=False, group="Target", tier="advanced",
    ),
    Flag(
        "task", "--task", "choice", "Task type",
        "Leave on 'auto' to let ACDSO infer classification vs regression, or pick a specialized task.",
        default="auto",
        choices=(
            "auto",
            "classification",
            "regression",
            "clustering",
            "anomaly",
            "multilabel",
            "ranking",
            "survival",
            "recommender",
            "transfer",
            "physics",
            "astro",
        ),
        group="Target", tier="core",
    ),
    # --- Astronomy / Exoplanets ------------------------------------------
    Flag(
        "astro_target", "--astro-target", "text", "MAST target star",
        "NASA MAST target star name or TIC/KIC ID for --task astro (e.g., 'Pi Mensae', 'TOI-700').",
        default=None, group="Astronomy / Exoplanets", tier="core",
    ),
    Flag(
        "detrend_method", "--detrend-method", "choice", "Detrending method",
        "Transit-safe stellar variability detrending method for --task astro.",
        default="savgol",
        choices=("savgol", "spline", "biweight"),
        group="Astronomy / Exoplanets", tier="core",
    ),
    Flag(
        "min_period", "--min-period", "float", "Min period (days)",
        "Minimum orbital period in days for --task astro BLS/TLS search.",
        default=0.5, group="Astronomy / Exoplanets", tier="core",
    ),
    Flag(
        "max_period", "--max-period", "float", "Max period (days)",
        "Maximum orbital period in days for --task astro BLS/TLS search.",
        default=20.0, group="Astronomy / Exoplanets", tier="core",
    ),
    Flag(
        "vet_benchmark", "--vet-benchmark", "text", "Benchmark star",
        "Optional NASA Exoplanet Archive benchmark name for Gate 2 verification (e.g., 'Pi Mensae c', 'TOI-700').",
        default=None, group="Astronomy / Exoplanets", tier="advanced",
    ),
    # --- Physics / HEP ---------------------------------------------------
    Flag(
        "dataset_dir", "--dataset-dir", "text", "Dataset folder",
        "Local folder path for multi-file Physics/HEP or scientific workflows.",
        default=None, group="Physics / HEP", tier="core",
    ),
    Flag(
        "physics_mode", "--physics-mode", "choice", "Physics workflow",
        "Scientific/HEP physics workflow mode (auto, minerva_hep, unfolding_wiener_svd, symbolic, uncertainty, pinn, dimensional_audit).",
        default="auto",
        choices=(
            "auto",
            "minerva_hep",
            "unfolding_wiener_svd",
            "symbolic",
            "uncertainty",
            "pinn",
            "dimensional_audit",
        ),
        group="Physics / HEP", tier="core",
    ),
    Flag(
        "unfolding", "--unfolding", "choice", "Primary unfolding",
        "Primary HEP cross-section unfolding algorithm (Wiener-SVD + A_C default).",
        default="wiener_svd",
        choices=("wiener_svd", "dagostini", "matrix_inversion"),
        group="Physics / HEP", tier="core",
    ),
    Flag(
        "plots", "--plots", "bool", "Generate plots",
        "Generate publication-quality PNG figures alongside Physics/HEP reports.",
        default=False, group="Physics / HEP", tier="core",
    ),
    Flag(
        "lean_audit", "--lean-audit", "bool", "Lean 4 proof audit",
        "Run scoped Lean 4 formal proof verification (lean/AcdsoFormal/Physics.lean).",
        default=False, group="Physics / HEP", tier="advanced",
    ),
    Flag(
        "gate0_advisory", "--gate0-advisory", "bool", "Gate 0 advisory",
        "Treat Gate 0 topic clearance as advisory while keeping Gates 1 & 2 fail-closed blinded.",
        default=False, group="Physics / HEP", tier="advanced",
    ),
    # --- Columns & Grouping ----------------------------------------------
    Flag(
        "group_col", "--group-col", "columns", "Group column",
        "Entity/group column for grouped CV (GroupKFold / StratifiedGroupKFold).",
        group="Cross-Validation", tier="advanced",
    ),
    Flag(
        "cv_strategy", "--cv-strategy", "choice", "CV strategy",
        "Cross-validation splitting strategy.",
        default="auto",
        choices=("auto", "kfold", "stratified", "group_kfold", "stratified_group_kfold", "temporal"),
        group="Cross-Validation", tier="advanced",
    ),
    # --- Classical NLP ---------------------------------------------------
    Flag(
        "text_cols", "--text-cols", "columns", "Text columns",
        "Comma-separated free-text columns for classical NLP featurization.",
        group="NLP", tier="advanced",
    ),
    Flag(
        "nlp_method", "--nlp-method", "choice", "NLP method",
        "NLP featurization method (classical TF-IDF/LDA/NMF or pretrained embeddings).",
        default="auto",
        choices=("auto", "tfidf", "ngram", "lda", "nmf", "combined", "pretrained"),
        group="NLP", tier="advanced",
    ),
    # --- Automated Transfer Learning & Multimodal ------------------------
    Flag(
        "transfer_learning", "--transfer-learning", "bool", "Enable transfer learning",
        "Include pretrained transfer-learning candidates inside classification/regression runs.",
        default=False, group="Transfer Learning", tier="advanced",
    ),
    Flag(
        "transfer_backend", "--transfer-backend", "choice", "Transfer backend",
        "Automated transfer learning backend.",
        default="auto",
        choices=(
            "auto",
            "hf_transformers",
            "hf_lora",
            "feature_extraction",
            "vision",
            "autogluon_multimodal",
            "ludwig",
            "hf_autotrain",
            "autokeras",
            "unsloth",
        ),
        group="Transfer Learning", tier="advanced",
    ),
    Flag(
        "transfer_backbone", "--transfer-backbone", "text", "Transfer backbone",
        "Pretrained backbone ID or local path (e.g., distilbert-base-uncased, resnet18).",
        default=None, group="Transfer Learning", tier="advanced",
    ),
    Flag(
        "transfer_strategy", "--transfer-strategy", "choice", "Transfer strategy",
        "Fine-tuning freeze/unfreeze or PEFT/LoRA strategy.",
        default="auto",
        choices=("auto", "frozen", "linear_probe", "partial_unfreeze", "lora", "full_finetune"),
        group="Transfer Learning", tier="advanced",
    ),
    Flag(
        "transfer_epochs", "--transfer-epochs", "int", "Transfer epochs",
        "Number of fine-tuning epochs (>= 1) for neural transfer learning.",
        default=3, group="Transfer Learning", tier="advanced",
    ),
    Flag(
        "image_cols", "--image-cols", "columns", "Image columns",
        "Comma-separated image file path columns for vision/multimodal transfer learning.",
        group="Transfer Learning", tier="advanced",
    ),
    # --- Formally Verified Autoresearch Ratchet --------------------------
    Flag(
        "autoresearch", "--autoresearch", "bool", "Enable Autoresearch ratchet",
        "Run bounded OS-contained ACDSO Autoresearch trials and compete the verified champion on the Pareto front.",
        default=False, group="Autoresearch", tier="advanced",
    ),
    Flag(
        "autoresearch_trials", "--autoresearch-trials", "int", "Autoresearch trials",
        "Number of autonomous mutation trials (>= 1) when --autoresearch is enabled.",
        default=3, group="Autoresearch", tier="advanced", depends_on="autoresearch",
    ),
    Flag(
        "autoresearch_time_budget", "--autoresearch-time-budget", "float", "Per-trial budget (s)",
        "Fixed per-trial wall/train budget in seconds (>= 5.0) for Autoresearch.",
        default=20.0, group="Autoresearch", tier="advanced", depends_on="autoresearch",
    ),
    Flag(
        "autoresearch_proposer", "--autoresearch-proposer", "choice", "Autoresearch proposer",
        "Candidate proposal driver: auto (Local Ollama Fusion -> mutator), llm_fusion, or deterministic_mutator.",
        default="auto",
        choices=("auto", "llm_fusion", "deterministic_mutator"),
        group="Autoresearch", tier="advanced", depends_on="autoresearch",
    ),
    Flag(
        "autoresearch_ratchet", "--autoresearch-ratchet", "choice", "Autoresearch ratchet",
        "Formally verified Lean 4 ratchet mode.",
        default="pareto_dominance",
        choices=("pareto_dominance", "scalar_constrained", "frontier_knee"),
        group="Autoresearch", tier="advanced", depends_on="autoresearch",
    ),
    # --- Clustering ------------------------------------------------------
    Flag(
        "cluster_algo", "--cluster-algo", "choice", "Cluster algorithm",
        "Clustering algorithm for --task clustering.",
        default="auto",
        choices=("auto", "kmeans", "hdbscan", "gmm"),
        group="Clustering", tier="advanced",
    ),
    Flag(
        "n_clusters", "--n-clusters", "int", "Number of clusters",
        "Target number of clusters (>= 2) for clustering.",
        default=None, group="Clustering", tier="advanced",
    ),
    Flag(
        "dim_reduce", "--dim-reduce", "choice", "Dim reduction",
        "Dimensionality reduction pipeline before clustering.",
        default="none",
        choices=("none", "pca", "umap"),
        group="Clustering", tier="advanced",
    ),
    Flag(
        "cluster_metric", "--cluster-metric", "choice", "Cluster metric",
        "Internal cluster validation metric for auto tuning.",
        default="silhouette",
        choices=("silhouette", "davies_bouldin"),
        group="Clustering", tier="advanced",
    ),
    # --- Anomaly Detection -----------------------------------------------
    Flag(
        "anomaly_algo", "--anomaly-algo", "choice", "Anomaly algorithm",
        "Anomaly detection algorithm for --task anomaly.",
        default="auto",
        choices=("auto", "isolation_forest", "lof", "ocsvm"),
        group="Anomaly", tier="advanced",
    ),
    Flag(
        "contamination", "--contamination", "text", "Contamination",
        "Expected anomaly proportion ('auto' or float in (0.0, 0.5]).",
        default="auto", group="Anomaly", tier="advanced",
    ),
    # --- Specialized Supervised ------------------------------------------
    Flag(
        "event_col", "--event-col", "columns", "Event column",
        "Event indicator column (1=event, 0=censored) for --task survival.",
        group="Specialized", tier="advanced",
    ),
    Flag(
        "time_col", "--time-col", "columns", "Time column",
        "Time-to-event column for --task survival.",
        group="Specialized", tier="advanced",
    ),
    Flag(
        "query_col", "--query-col", "columns", "Query group column",
        "Query group identifier column for --task ranking.",
        group="Specialized", tier="advanced",
    ),
    Flag(
        "user_col", "--user-col", "columns", "User column",
        "User identifier column for --task recommender.",
        group="Specialized", tier="advanced",
    ),
    Flag(
        "item_col", "--item-col", "columns", "Item column",
        "Item identifier column for --task recommender.",
        group="Specialized", tier="advanced",
    ),
    Flag(
        "rating_col", "--rating-col", "columns", "Rating column",
        "Optional explicit rating/interaction column for --task recommender.",
        group="Specialized", tier="advanced",
    ),
    # --- Out-of-Core Scale -----------------------------------------------
    Flag(
        "chunk_size", "--chunk-size", "int", "Chunk size",
        "Row chunk size (>= 1) for streaming/out-of-core execution.",
        default=50000, group="Scale", tier="advanced",
    ),
    Flag(
        "scale_mode", "--scale-mode", "choice", "Scale mode",
        "Execution memory mode: auto, in_memory, chunked, or subsample.",
        default="auto",
        choices=("auto", "in_memory", "chunked", "subsample"),
        group="Scale", tier="advanced",
    ),
    # --- Columns ---------------------------------------------------------
    Flag(
        "exclude", "--exclude", "columns", "Exclude columns",
        "Columns to drop before training.",
        group="Columns", tier="core",
    ),
    Flag(
        "no_auto_exclude", "--no-auto-exclude", "bool", "Disable auto-exclusion",
        "Turn off automatic leakage / ID / constant-column detection.",
        default=False, group="Columns", tier="advanced",
    ),
    # --- Pipeline phases -------------------------------------------------
    Flag(
        "autonomous", "--autonomous", "bool", "Autonomous pipeline",
        "Full pipeline: EDA -> Risk -> AutoML -> Time Series. Always on -- "
        "run_acdso.py uses this as the default/fallback mode whenever no "
        "mode-switching flag is checked.",
        default=True, group="Pipeline", dead=True, tier="dead",
    ),
    Flag(
        "simple", "--simple", "bool", "Quick mode",
        "EDA + AutoML only. Skips Time Series and benchmarks.",
        default=False, group="Pipeline", tier="core",
    ),
    Flag(
        "benchmark", "--benchmark", "bool", "Run benchmarks",
        "Compare against FLAML, TPOT, H2O, AutoGluon. Slow -- 10-30 min per target.",
        default=False, group="Pipeline", tier="core",
    ),
    Flag(
        "skip_benchmark", "--skip-benchmark", "bool", "Skip benchmark phase",
        "Skip benchmarking inside autonomous mode. Recommended for multi-target runs.",
        default=True, group="Pipeline", tier="advanced",
    ),
    Flag(
        "timeseries", "--timeseries", "bool", "Time series mode",
        "SWITCHES modes rather than adding to the pipeline: runs ONLY the "
        "Time Series demo instead of the full EDA/AutoML/TimeSeries pipeline.",
        default=False, group="Pipeline", tier="mode",
    ),
    Flag(
        "decision", "--decision", "bool", "Decision intelligence",
        "SWITCHES modes: runs ONLY causal analysis, uplift modelling and "
        "action optimization on --file (or synthetic data if no file).",
        default=False, group="Pipeline", tier="mode",
    ),
    Flag(
        "policy", "--policy", "bool", "Policy learning (RLlib)",
        "SWITCHES modes: runs ONLY the reinforcement-learning policy demo "
        "on synthetic data, instead of the full pipeline.",
        default=False, group="Pipeline", tier="mode",
    ),
    Flag(
        "v3", "--v3", "bool", "v3 innovations",
        "SWITCHES modes: runs ONLY the stress-testing / successive-halving "
        "/ risk-calibration demo on built-in data, instead of the full pipeline.",
        default=False, group="Pipeline", tier="mode",
    ),
    Flag(
        "all", "--all", "bool", "Run all built-in demos",
        "SWITCHES modes: ignores any uploaded file and runs all 25 bundled "
        "demo datasets instead.",
        default=False, group="Pipeline", tier="mode",
    ),
    # --- Time series -----------------------------------------------------
    Flag(
        "datetime_col", "--datetime-col", "columns", "Datetime column",
        "Timestamp column for time-series work.",
        group="Time series", tier="core",
    ),
    Flag(
        "horizon", "--horizon", "int", "Forecast horizon",
        "Steps to forecast ahead.",
        default=7, group="Time series", tier="advanced",
    ),
    # --- Decision intelligence -------------------------------------------
    Flag(
        "treatment", "--treatment", "columns", "Treatment column",
        "The intervention column, e.g. 'offered_incentive'. Only used when "
        "'Decision intelligence' is active.",
        group="Decision", tier="advanced", depends_on="decision",
    ),
    Flag(
        "budget", "--budget", "float", "Budget constraint",
        "Budget ceiling for action optimization. Only used when "
        "'Decision intelligence' is active.",
        group="Decision", tier="advanced", depends_on="decision",
    ),
    # --- Model selection / runtime ---------------------------------------
    Flag(
        "best_score", "--best-score", "bool", "Select by best CV score",
        "Pick the highest-scoring model instead of the multi-objective "
        "knee-point trade-off (speed / memory / risk).",
        default=False, group="Runtime", tier="advanced",
    ),
    Flag(
        "time_budget", "--time-budget", "int", "Time budget (seconds)",
        "Per-system budget for no-file benchmark comparison (built-in datasets).",
        default=21600, group="Runtime", tier="advanced", depends_on="benchmark_no_file",
    ),
    Flag(
        "force", "--force", "bool", "Fresh run (--force)",
        "Delete existing models and reports for this dataset before training.",
        default=False, group="Runtime", tier="advanced",
    ),
    Flag(
        "datasets", "--datasets", "text", "Benchmark datasets",
        "Comma-separated built-in dataset names, or 'all' (no-file benchmark).",
        default=None, group="Runtime", tier="advanced", depends_on="benchmark_no_file",
    ),
    Flag(
        "output", "--output", "text", "Benchmark output JSON",
        "Optional path for no-file benchmark results JSON.",
        group="Runtime", tier="advanced", depends_on="benchmark_no_file",
    ),
)

FLAGS_BY_NAME = {f.name: f for f in FLAGS}


# ---------------------------------------------------------------------------
# Uploads & Disk Persistence
# ---------------------------------------------------------------------------


@dataclass
class Upload:
    id: str
    path: Path
    original_name: str
    columns: list[str]
    rows: int | None
    preview: list[dict[str, Any]]
    size_bytes: int = 0
    uploaded_at: float = 0.0
    dtypes: dict[str, str] = field(default_factory=dict)
    column_stats: list[dict[str, Any]] = field(default_factory=list)
    predictable_columns: list[str] = field(default_factory=list)
    excluded_columns: dict[str, dict[str, str]] = field(default_factory=dict)
    needs_inspect: bool = False
    is_local: bool = False
    suggest_target_cache: dict[str, Any] | None = None
    horizon_cache: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def to_summary_dict(self, include_preview: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "upload_id": self.id,
            "filename": self.original_name,
            "stored_as": self.path.name,
            "is_local": self.is_local,
            "local_path": str(self.path) if self.is_local else None,
            "size_bytes": self.size_bytes,
            "uploaded_at": self.uploaded_at,
            "columns": self.columns,
            "rows": self.rows,
            "dtypes": self.dtypes,
            "column_stats": self.column_stats,
            "predictable_columns": self.predictable_columns,
            "excluded_columns": self.excluded_columns,
            "needs_inspect": self.needs_inspect,
        }
        if include_preview:
            payload["preview"] = self.preview
        return payload


def _read_frame(path: Path, nrows: int | None = 50, usecols: list[str] | None = None):
    """Load an uploaded file with optional row limit and column projection."""
    import pandas as pd

    def limit(frame):
        if usecols:
            keep = [c for c in usecols if c in frame.columns]
            if keep:
                frame = frame[keep]
        return frame if nrows is None else frame.head(nrows)

    suffix = path.suffix.lower()
    if suffix == ".csv":
        last_err: Exception | None = None
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                return pd.read_csv(path, nrows=nrows, usecols=usecols, encoding=enc)
            except UnicodeDecodeError as exc:
                last_err = exc
        if last_err is not None:
            raise last_err
        return pd.read_csv(path, nrows=nrows, usecols=usecols)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path, nrows=nrows, usecols=usecols)
    if suffix == ".parquet":
        if nrows is not None:
            try:
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(path)
                first = next(pf.iter_batches(batch_size=max(1, nrows), columns=usecols), None)
                if first is None:
                    return pd.DataFrame(columns=usecols or [])
                return first.to_pandas().head(nrows)
            except Exception:
                pass
        return limit(pd.read_parquet(path, columns=usecols))
    if suffix == ".json":
        return limit(pd.read_json(path))
    if suffix == ".feather":
        return limit(pd.read_feather(path, columns=usecols))
    if suffix == ".pkl":
        return limit(pd.read_pickle(path))
    if suffix in {".fits", ".fit", ".fts", ".nc", ".nc4", ".cdf", ".h5", ".hdf5", ".root"}:
        from acdso.physics.io import load_scientific_file

        return limit(load_scientific_file(path))
    raise ValueError(f"Unsupported file type: {suffix}")


def _sanitize_json_value(val: Any) -> Any:
    """Recursively convert values into RFC 8259-compliant JSON primitives (non-finite -> None)."""
    if val is None or isinstance(val, str):
        return val
    if isinstance(val, bool):
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, dict):
        return {str(k): _sanitize_json_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_json_value(v) for v in val]
    if type(val).__module__.startswith("numpy") and hasattr(val, "item"):
        try:
            return _sanitize_json_value(val.item())
        except Exception:
            pass
    try:
        if val != val:  # catches float NaN / pandas NA-like scalars without eager imports
            return None
    except Exception:
        pass
    return val


def _json_safe_preview(frame, limit: int = 10) -> list[dict[str, Any]]:
    """First rows as JSON-serialisable dicts, NaN and +/-Inf collapsed to null."""
    head = frame.head(limit)
    records = head.astype(object).where(head.notna(), None).to_dict("records")
    return _sanitize_json_value(records)


def _row_count(path: Path) -> int | None:
    """Fast row count for CSV (1 MiB binary chunk scan) and Parquet metadata."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq

            return int(pq.ParquetFile(path).metadata.num_rows)
        except Exception:
            return None
    if suffix != ".csv":
        return None
    try:
        newlines = 0
        last_byte = b""
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                newlines += chunk.count(b"\n")
                last_byte = chunk[-1:]
        if not last_byte:
            return 0
        total_lines = newlines + (0 if last_byte == b"\n" else 1)
        return max(total_lines - 1, 0)
    except OSError:
        return None


def _compute_column_stats(
    sample,
    pred_cols: list[str],
    excluded_reasons: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Compute per-column stats and role hints from the already-loaded sample."""
    import pandas as pd

    from .column_validator import _is_datetime_like

    pred_set = set(pred_cols)
    n_rows = len(sample)
    stats: list[dict[str, Any]] = []
    for col in sample.columns:
        name = str(col)
        s = sample[col]
        null_count = int(s.isna().sum())
        null_pct = round((null_count / n_rows) * 100.0, 1) if n_rows > 0 else 0.0
        nunique = int(s.nunique(dropna=True))
        excl = excluded_reasons.get(name)
        reason_code = excl["reason"] if excl else None
        if reason_code == "datetime" or _is_datetime_like(s):
            role_hint = "datetime"
        elif reason_code in ("all_null", "constant"):
            role_hint = "constant"
        elif reason_code in ("id_like", "unique_non_float"):
            role_hint = "id"
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            role_hint = "numeric"
        else:
            role_hint = "categorical"
        stats.append(
            {
                "name": name,
                "dtype": str(s.dtype),
                "nunique": nunique,
                "null_count": null_count,
                "null_pct": null_pct,
                "role_hint": role_hint,
                "predictable": name in pred_set,
                "exclude_reason": excl["detail"] if excl else None,
            }
        )
    return stats


def _inspect_upload_record(record: Upload) -> Upload:
    """Populate columns, stats, preview, and row count for an Upload record."""
    from .column_validator import analyze_predictable_columns

    sample = _read_frame(record.path, nrows=5000)
    if sample.columns.has_duplicates:
        raise ValueError("Duplicate column names are not supported in uploaded datasets.")
    suffix = record.path.suffix.lower()
    if suffix in {".csv", ".xlsx", ".xls"} and len(sample) < 5000:
        rows: int | None = int(len(sample))
    else:
        rows = _row_count(record.path)
        if rows is None:
            rows = int(len(sample)) if len(sample) < 5000 else None

    pred_cols, excluded = analyze_predictable_columns(sample)
    col_stats = _compute_column_stats(sample, pred_cols, excluded)

    record.columns = [str(c) for c in sample.columns]
    record.rows = rows
    record.preview = _json_safe_preview(sample, limit=10)
    record.dtypes = {str(c): str(t) for c, t in sample.dtypes.items()}
    record.predictable_columns = pred_cols
    record.excluded_columns = excluded
    record.column_stats = col_stats
    record.needs_inspect = False
    try:
        record.size_bytes = int(record.path.stat().st_size)
    except OSError:
        pass
    return record


def _load_upload_index(upload_dir: Path) -> dict[str, Upload]:
    """Load persisted uploads from ``.uploads_index.json`` without eager pandas reads."""
    records: dict[str, Upload] = {}
    if not upload_dir.is_dir():
        return records

    index_path = upload_dir / ".uploads_index.json"
    if index_path.is_file():
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
            items = raw if isinstance(raw, list) else raw.get("uploads", [])
            for item in items:
                if not isinstance(item, dict):
                    continue
                uid = str(item.get("upload_id") or "").strip()
                stored_as = str(item.get("stored_as") or "").strip()
                if not uid or not stored_as:
                    continue
                path = upload_dir / stored_as
                if not path.is_file():
                    continue
                records[uid] = Upload(
                    id=uid,
                    path=path,
                    original_name=str(item.get("filename") or stored_as),
                    columns=[str(c) for c in (item.get("columns") or [])],
                    rows=item.get("rows"),
                    preview=list(item.get("preview") or []),
                    size_bytes=int(item.get("size_bytes") or path.stat().st_size),
                    uploaded_at=float(item.get("uploaded_at") or path.stat().st_mtime),
                    dtypes=dict(item.get("dtypes") or {}),
                    column_stats=list(item.get("column_stats") or []),
                    predictable_columns=list(item.get("predictable_columns") or []),
                    excluded_columns=dict(item.get("excluded_columns") or {}),
                    needs_inspect=bool(item.get("needs_inspect", not item.get("columns"))),
                )
        except Exception:
            pass

    # Discover existing upload files not yet in the index without parsing huge files.
    known_names = {u.path.name for u in records.values()}
    try:
        with os.scandir(upload_dir) as it:
            for entry in it:
                if not entry.is_file():
                    continue
                name = entry.name
                if name.startswith(".") or name in known_names:
                    continue
                p = Path(entry.path)
                if p.suffix.lower() not in ALLOWED_SUFFIXES:
                    continue
                m = _UPLOAD_FILE_RE.match(p.stem)
                if not m:
                    continue
                uid = m.group("id").lower()
                if uid in records:
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                records[uid] = Upload(
                    id=uid,
                    path=p,
                    original_name=f"{m.group('stem')}{p.suffix}",
                    columns=[],
                    rows=None,
                    preview=[],
                    size_bytes=int(st.st_size),
                    uploaded_at=float(st.st_mtime),
                    needs_inspect=True,
                )
    except OSError:
        pass

    return records


def _save_upload_index(upload_dir: Path, uploads: dict[str, Upload] | list[Upload]) -> None:
    """Persist up to ``MAX_PERSISTED_UPLOADS`` upload metadata records atomically."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    index_path = upload_dir / ".uploads_index.json"
    tmp_path = upload_dir / f".uploads_index.{uuid.uuid4().hex[:8]}.tmp"
    with _UPLOAD_INDEX_LOCK:
        values = list(uploads.values()) if isinstance(uploads, dict) else list(uploads)
        ordered = sorted(values, key=lambda u: u.uploaded_at, reverse=True)[:MAX_PERSISTED_UPLOADS]
        payload = [u.to_summary_dict(include_preview=True) for u in ordered]
        try:
            tmp_path.write_text(json.dumps(payload, default=str), encoding="utf-8")
            os.replace(tmp_path, index_path)
        finally:
            tmp_path.unlink(missing_ok=True)


_FOLDER_INDEX_LOCK = threading.Lock()


def _load_folder_index(upload_dir: Path) -> dict[str, FolderDataset]:
    """Load persisted folder dataset registrations from ``.folders_index.json``."""
    records: dict[str, FolderDataset] = {}
    if not upload_dir.is_dir():
        return records
    index_path = upload_dir / ".folders_index.json"
    if not index_path.is_file():
        return records
    try:
        raw = json.loads(index_path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else raw.get("folders", [])
        for item in items:
            if not isinstance(item, dict):
                continue
            fid = str(item.get("folder_id") or "").strip()
            raw_p = str(item.get("path") or "").strip()
            if not fid or not raw_p:
                continue
            p = Path(raw_p)
            if not p.is_dir():
                continue
            records[fid] = FolderDataset(
                id=fid,
                path=p,
                name=str(item.get("name") or p.name or raw_p),
                source=str(item.get("source") or "local"),
                loaded_at=float(item.get("loaded_at") or time.time()),
                total_files=int(item.get("total_files") or 0),
                total_bytes=int(item.get("total_bytes") or 0),
                by_extension=dict(item.get("by_extension") or {}),
                subdirs=list(item.get("subdirs") or []),
                dataset_kind=str(item.get("dataset_kind") or "generic_folder"),
                loadable_files=list(item.get("loadable_files") or []),
                truncated=bool(item.get("truncated", False)),
            )
    except Exception:
        pass
    return records


def _save_folder_index(upload_dir: Path, folders: dict[str, FolderDataset] | list[FolderDataset]) -> None:
    """Persist up to ``MAX_PERSISTED_UPLOADS`` folder records atomically."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    index_path = upload_dir / ".folders_index.json"
    tmp_path = upload_dir / f".folders_index.{uuid.uuid4().hex[:8]}.tmp"
    with _FOLDER_INDEX_LOCK:
        values = list(folders.values()) if isinstance(folders, dict) else list(folders)
        ordered = sorted(values, key=lambda f: f.loaded_at, reverse=True)[:MAX_PERSISTED_UPLOADS]
        payload = [f.to_dict() for f in ordered]
        try:
            tmp_path.write_text(json.dumps(payload, default=str), encoding="utf-8")
            os.replace(tmp_path, index_path)
        finally:
            tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Job execution
# ---------------------------------------------------------------------------


def _parse_nonneg_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError("boolean is not a valid phase integer")
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError("non-finite float is not a valid phase integer")
        return max(0, int(val))
    if isinstance(val, str):
        text = val.strip()
        if not text:
            return default
        try:
            return max(0, int(text))
        except ValueError:
            num = float(text)
            if not math.isfinite(num):
                raise ValueError("non-finite float is not a valid phase integer")
            return max(0, int(num))
    raise TypeError(f"unsupported numeric type: {type(val).__name__}")


def _parse_progress_line(line: str) -> dict[str, Any] | None:
    m = _PROGRESS_RE.match(line.strip())
    if not m:
        return None
    try:
        raw = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(raw, dict):
        return None
    try:
        phase = _parse_nonneg_int(raw.get("phase", 0), default=0)
        total = _parse_nonneg_int(raw.get("total", 0), default=0)
    except (TypeError, ValueError, OverflowError):
        return None
    name = str(raw.get("name") or "").strip()
    status = str(raw.get("status") or "running").strip().lower()
    if status not in ("running", "done", "error", "skipped"):
        status = "running"
    detail = str(raw.get("detail") or "").strip()
    percent = min(100, max(0, round((phase / total) * 100))) if total > 0 else 0
    return {
        "phase": phase,
        "total": total,
        "name": name,
        "status": status,
        "percent": percent,
        "detail": detail,
    }


def _format_progress_line(prog: dict[str, Any]) -> str:
    prefix = f"[phase {prog['phase']}/{prog['total']}]" if prog["total"] > 0 else "[phase]"
    name = prog["name"] or "Pipeline"
    status = prog["status"]
    detail = f" - {prog['detail']}" if prog["detail"] else ""
    return f"{prefix} {name} ({status}){detail}"


@dataclass
class Job:
    id: str
    argv: list[str]
    started_at: float
    log_path: Path
    lines: list[str] = field(default_factory=list)
    status: str = "running"  # queued | running | finished | failed | cancelled
    returncode: int | None = None
    dropped_lines: int = 0
    proc: subprocess.Popen | None = None
    progress: dict[str, Any] | None = None
    queued_at: float | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _cond: threading.Condition = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._cond = threading.Condition(self._lock)

    @property
    def command(self) -> str:
        return " ".join(shlex.quote(a) for a in self.argv)

    def notify(self) -> None:
        with self._lock:
            self._cond.notify_all()

    def append(self, line: str) -> None:
        with self._lock:
            self.lines.append(line)
            if len(self.lines) > MAX_LOG_LINES:
                overflow = len(self.lines) - MAX_LOG_LINES
                del self.lines[:overflow]
                self.dropped_lines += overflow
            self._cond.notify_all()

    def set_progress(self, progress: dict[str, Any]) -> None:
        with self._lock:
            self.progress = dict(progress)
            self._cond.notify_all()

    def get_progress(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self.progress) if self.progress is not None else None

    def slice_from(self, cursor: int) -> tuple[list[str], int]:
        """Log lines after ``cursor``, in absolute line numbering."""
        with self._lock:
            base = self.dropped_lines
            start = max(cursor - base, 0)
            return list(self.lines[start:]), base + len(self.lines)


class JobManager:
    """Runs one ACDSO job at a time with an opt-in FIFO queue and SSE notifications."""

    def __init__(self) -> None:
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._active: str | None = None
        self._queue: list[Job] = []

    @property
    def active_job(self) -> Job | None:
        with self._lock:
            return self._jobs.get(self._active) if self._active else None

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def recent(self, limit: int = 20) -> list[Job]:
        with self._lock:
            jobs = sorted(
                self._jobs.values(),
                key=lambda j: j.queued_at if j.queued_at is not None else j.started_at,
                reverse=True,
            )
        return jobs[:limit]

    def list_queue(self) -> list[dict[str, Any]]:
        with self._lock:
            items = []
            for pos, j in enumerate(self._queue, start=1):
                items.append(
                    {
                        "job_id": j.id,
                        "status": j.status,
                        "queue_position": pos,
                        "queued_at": j.queued_at,
                        "command": j.command,
                    }
                )
            return items

    def queue_position(self, job_id: str) -> int:
        with self._lock:
            for pos, j in enumerate(self._queue, start=1):
                if j.id == job_id:
                    return pos
            return 0

    def cancel_queued(self, job_id: str) -> bool:
        target: Job | None = None
        with self._lock:
            for idx, j in enumerate(self._queue):
                if j.id == job_id:
                    target = self._queue.pop(idx)
                    break
        if target is None:
            return False
        with target._lock:
            target.status = "cancelled"
            target.returncode = -1
            target._cond.notify_all()
        target.append("[webui] cancelled before execution (removed from queue)")
        return True

    def start(self, argv: list[str]) -> Job:
        with self._lock:
            active = self._jobs.get(self._active) if self._active else None
            if active is not None and active.status == "running":
                raise RuntimeError(
                    "A run is already in progress. Stop it, wait for it to finish, "
                    "or pass queue=true to enqueue this run."
                )
            job = self._create_job_locked(argv, status="running")
            self._active = job.id

        self._launch_job(job)
        return job

    def enqueue(self, argv: list[str]) -> tuple[Job, int]:
        """Start immediately if idle; otherwise append to FIFO queue and return (job, position)."""
        with self._lock:
            active = self._jobs.get(self._active) if self._active else None
            if active is None or active.status != "running":
                job = self._create_job_locked(argv, status="running")
                self._active = job.id
                should_launch = True
                pos = 0
            else:
                job = self._create_job_locked(argv, status="queued")
                self._queue.append(job)
                should_launch = False
                pos = len(self._queue)

        if should_launch:
            self._launch_job(job)
            return job, 0

        job.append(f"[webui] queued at position #{pos}; waiting for active run to finish...")
        return job, pos

    def _create_job_locked(self, argv: list[str], status: str) -> Job:
        job_id = uuid.uuid4().hex[:12]
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        now = time.time()
        job = Job(
            id=job_id,
            argv=argv,
            started_at=now,
            log_path=LOG_DIR / f"run_{job_id}.log",
            status=status,
            queued_at=now if status == "queued" else None,
        )
        self._jobs[job_id] = job
        return job

    def _launch_job(self, job: Job) -> None:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        src_dir = str(REPO_ROOT / "src")
        prev_py = env.get("PYTHONPATH", "")
        if src_dir not in prev_py.split(os.pathsep):
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev_py}" if prev_py else src_dir

        creationflags = (
            no_window_creationflags(int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)))
            if sys.platform == "win32"
            else 0
        )
        startupinfo = no_window_startupinfo()

        with self._lock:
            with job._lock:
                if job.status == "cancelled":
                    if self._active == job.id:
                        self._active = None
                    job._cond.notify_all()
                    return
                job.status = "running"
                job.started_at = time.time()
                job._cond.notify_all()

        try:
            proc = subprocess.Popen(
                job.argv,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
                startupinfo=startupinfo,
            )
        except Exception:
            with self._lock:
                with job._lock:
                    job.status = "failed"
                    job.returncode = -1
                    job._cond.notify_all()
                if self._active == job.id:
                    self._active = None
            self._promote_next()
            raise

        cancelled_early = False
        with job._lock:
            if job.status == "cancelled":
                cancelled_early = True
            job.proc = proc
            job._cond.notify_all()

        if cancelled_early:
            self._terminate_proc(proc)
            with self._lock:
                if self._active == job.id:
                    self._active = None
            self._promote_next()
            return

        job.append(f"$ {job.command}")
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()

    def _promote_next(self) -> None:
        next_job: Job | None = None
        with self._lock:
            active = self._jobs.get(self._active) if self._active else None
            if active is not None and active.status == "running":
                return
            while self._queue:
                cand = self._queue.pop(0)
                with cand._lock:
                    if cand.status == "queued":
                        cand.status = "running"
                        cand.started_at = time.time()
                        cand._cond.notify_all()
                        next_job = cand
                        self._active = cand.id
                        break
            if next_job is None:
                self._active = None

        if next_job is not None:
            try:
                self._launch_job(next_job)
            except Exception as exc:  # noqa: BLE001
                next_job.append(f"[webui] failed to launch queued job: {exc}")

    @staticmethod
    def _terminate_proc(proc: subprocess.Popen[str]) -> None:
        if sys.platform == "win32":
            try:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                    check=False,
                    creationflags=no_window_creationflags(),
                    startupinfo=no_window_startupinfo(),
                )
            except Exception:
                pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass

    def _pump(self, job: Job) -> None:
        """Drain the child's stdout into the job log until it exits."""
        proc = job.proc
        assert proc is not None and proc.stdout is not None
        swarm_batch_total = 0
        swarm_done = 0
        swarm_vet = 0
        ar_total_trials = 0
        try:
            for idx_a, tok in enumerate(job.argv):
                if tok == "--trials" and idx_a + 1 < len(job.argv):
                    ar_total_trials = max(1, int(job.argv[idx_a + 1]))
                    break
        except (TypeError, ValueError):
            ar_total_trials = 0
        try:
            with job.log_path.open("w", encoding="utf-8", errors="replace") as log:
                log.write(f"$ {job.command}\n")
                for raw in proc.stdout:
                    line = raw.rstrip("\r\n")
                    try:
                        prog = _parse_progress_line(line)
                    except Exception:  # noqa: BLE001 - never kill pump on malformed marker
                        prog = None
                    if prog is not None:
                        job.set_progress(prog)
                        display_line = _format_progress_line(prog)
                    else:
                        display_line = line
                        # Also synthesize live progress bars from Swarm & Autoresearch CLI output lines
                        if "[ACDSO-Autoresearch] Starting" in line:
                            tot_ar = (ar_total_trials + 2) if ar_total_trials > 0 else 5
                            job.set_progress(
                                {
                                    "phase": 0,
                                    "total": tot_ar,
                                    "name": "Autoresearch Baseline",
                                    "status": "running",
                                    "percent": 8,
                                    "detail": line.split("]", 1)[-1].strip()[:120],
                                }
                            )
                        elif "[trial " in line:
                            m_tr = re.search(r"\[trial\s+(\d+)\s*\|\s*([^\]]+)\]", line)
                            if m_tr:
                                tr_num = int(m_tr.group(1))
                                tr_st = m_tr.group(2).strip()
                                tot_ar = (ar_total_trials + 2) if ar_total_trials > 0 else max(4, tr_num + 2)
                                pct_ar = min(96, max(12, round(((tr_num + 1) / tot_ar) * 100)))
                                job.set_progress(
                                    {
                                        "phase": tr_num + 1,
                                        "total": tot_ar,
                                        "name": f"Autoresearch Trial {tr_num}/{ar_total_trials or '?'}",
                                        "status": "running",
                                        "percent": pct_ar,
                                        "detail": f"{tr_st} — {line.split(']', 1)[-1].strip()[:100]}",
                                    }
                                )
                        elif "[ACDSO] Starting" in line and "astro_batch=" in line:
                            m_b = re.search(r"astro_batch=(\d+)", line)
                            if m_b:
                                swarm_batch_total = max(1, int(m_b.group(1)))
                                job.set_progress(
                                    {
                                        "phase": 0,
                                        "total": swarm_batch_total * 2,
                                        "name": "Swarm Planet Hunter",
                                        "status": "running",
                                        "percent": 5,
                                        "detail": f"Batch of {swarm_batch_total} stars started",
                                    }
                                )
                        elif "[ASTRO] Done " in line:
                            swarm_done += 1
                            denom = max(1, swarm_batch_total * 2 if swarm_batch_total > 0 else swarm_done + 1)
                            pct = min(85, round((swarm_done / denom) * 100))
                            job.set_progress(
                                {
                                    "phase": swarm_done,
                                    "total": denom,
                                    "name": "ASTRO Scan & Deep-Vet",
                                    "status": "running",
                                    "percent": pct,
                                    "detail": line.split("] ", 1)[-1][:120],
                                }
                            )
                        elif "[VET] " in line:
                            swarm_vet += 1
                            denom = max(1, swarm_batch_total * 2 if swarm_batch_total > 0 else swarm_done + swarm_vet)
                            pct = min(98, round(((swarm_done + swarm_vet) / denom) * 100))
                            job.set_progress(
                                {
                                    "phase": swarm_done + swarm_vet,
                                    "total": denom,
                                    "name": "Adversarial Vetting",
                                    "status": "running",
                                    "percent": pct,
                                    "detail": line.split("] ", 1)[-1][:120],
                                }
                            )
                        elif "[ACDSO] Cycle finished" in line:
                            job.set_progress(
                                {
                                    "phase": 1,
                                    "total": 1,
                                    "name": "Swarm Cycle Complete",
                                    "status": "done",
                                    "percent": 100,
                                    "detail": line,
                                }
                            )
                    job.append(display_line)
                    log.write(display_line + "\n")
                    log.flush()
        finally:
            rc = proc.wait()
            with job._lock:
                job.returncode = rc
                if job.status != "cancelled":
                    job.status = "finished" if rc == 0 else "failed"
                if job.progress is not None:
                    updated = dict(job.progress)
                    if job.status == "finished":
                        updated["status"] = "done"
                        updated["percent"] = 100
                    elif job.status == "failed":
                        updated["status"] = "error"
                    job.progress = updated
                job._cond.notify_all()
            _invalidate_reports_cache()
            job.append(
                f"[webui] process exited with code {rc} "
                f"after {time.time() - job.started_at:.1f}s"
            )
            self._promote_next()

    def stop(self, job: Job) -> bool:
        with self._lock:
            with job._lock:
                if job.status == "queued":
                    try:
                        self._queue.remove(job)
                    except ValueError:
                        pass
                    job.status = "cancelled"
                    job.returncode = -1
                    job._cond.notify_all()
                    return True
                if job.status != "running":
                    return False
                proc = job.proc
                job.status = "cancelled"
                if job.progress is not None:
                    updated = dict(job.progress)
                    updated["status"] = "error"
                    updated["detail"] = "Cancelled by user"
                    job.progress = updated
                job._cond.notify_all()
                if proc is None:
                    if self._active == job.id:
                        self._active = None
                    promote = True
                else:
                    promote = False
                    if proc.poll() is not None:
                        return False

        if promote:
            self._promote_next()
            return True
        self._terminate_proc(proc)
        return True


# ---------------------------------------------------------------------------
# argv construction
# ---------------------------------------------------------------------------


def _as_list(value: Any, field_name: str = "field") -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [p.strip() for p in value.split(",") if p.strip()]
    if isinstance(value, (list, tuple)):
        out: list[str] = []
        for v in value:
            if v is None:
                continue
            if isinstance(v, (dict, list, tuple, set)):
                raise ValueError(f"{field_name} entries must be column names")
            text = str(v).strip()
            if text:
                out.append(text)
        return out
    raise ValueError(f"{field_name} must be a list of column names or comma-separated string")


def _json_dict_payload() -> tuple[dict[str, Any] | None, tuple[Any, int] | None]:
    """Parse request body as a JSON object (dict), returning a 400 JSON error otherwise."""
    raw_body = request.get_data(cache=True)
    if not raw_body or not raw_body.strip():
        return {}, None
    try:
        data = request.get_json(force=True, silent=False)
    except Exception:  # noqa: BLE001
        return None, (jsonify(error="Request body must be valid JSON."), 400)
    if not isinstance(data, dict):
        return None, (jsonify(error="Request body must be a JSON object."), 400)
    return data, None


def build_argv(
    payload: dict[str, Any],
    data_file: Path | None,
    dataset_dir: Path | None = None,
) -> list[str]:
    """Translate a form payload into a ``run_acdso.py`` command line."""
    argv = [sys.executable, "-u", str(RUNNER)]

    if dataset_dir is not None:
        argv += ["--dataset-dir", str(dataset_dir)]
    elif data_file is not None:
        argv += ["--file", str(data_file)]

    raw_task = payload.get("task")
    if raw_task not in (None, ""):
        if isinstance(raw_task, bool) or not isinstance(raw_task, str):
            raise ValueError("Task type must be a string")
        task_norm = raw_task.strip().lower()
    else:
        task_norm = "auto"
    if dataset_dir is not None and task_norm == "auto":
        task_norm = "physics"

    _physics_only_flags = {"physics_mode", "unfolding", "lean_audit"}
    _astro_only_flags = {"astro_target", "detrend_method", "min_period", "max_period", "vet_benchmark"}
    _scientific_shared_flags = {"plots", "gate0_advisory"}
    _non_scientific_defaults = {"autonomous", "skip_benchmark", "horizon", "time_budget"}

    min_p_val: float | None = None
    max_p_val: float | None = None

    for flag in FLAGS:
        value = payload.get(flag.name)

        if flag.name == "dataset_dir":
            if dataset_dir is not None:
                continue
            if task_norm not in ("physics", "astro"):
                continue
        if flag.name in _physics_only_flags and task_norm != "physics":
            continue
        if flag.name in _astro_only_flags and task_norm != "astro":
            continue
        if flag.name in _scientific_shared_flags and task_norm not in ("physics", "astro"):
            continue
        if task_norm in ("physics", "astro") and flag.name in _non_scientific_defaults:
            continue
        if flag.name in ("predict", "target") and task_norm in ("clustering", "anomaly", "recommender", "astro"):
            continue
        if flag.name in ("predict", "target") and task_norm == "physics" and dataset_dir is not None:
            continue
        if flag.name == "task" and task_norm == "physics" and value in (None, "", "auto"):
            value = "physics"

        if flag.kind == "bool":
            if bool(value):
                argv.append(flag.cli)
            continue

        if flag.kind == "columns":
            joined = ",".join(_as_list(value, flag.name))
            if joined:
                argv += [flag.cli, joined]
            continue

        if value in (None, "", []):
            continue

        if flag.kind == "int":
            if isinstance(value, bool):
                raise ValueError(f"{flag.label}: expected an integer, got boolean")
            try:
                num = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{flag.label}: expected an integer, got {value!r}") from exc
            if not math.isfinite(num) or int(num) != num:
                raise ValueError(f"{flag.label}: expected an integer, got {value!r}")
            ival = int(num)
            if flag.name == "n_clusters" and ival < 2:
                raise ValueError(f"{flag.label}: must be >= 2")
            if flag.name in ("chunk_size", "horizon", "time_budget", "transfer_epochs") and ival < 1:
                raise ValueError(f"{flag.label}: must be >= 1")
            argv += [flag.cli, str(ival)]
        elif flag.kind == "float":
            if isinstance(value, bool):
                raise ValueError(f"{flag.label}: expected a number, got boolean")
            try:
                num = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{flag.label}: must be a finite number") from exc
            if not math.isfinite(num):
                raise ValueError(f"{flag.label}: must be a finite number")
            if flag.name == "min_period":
                if num <= 0.0:
                    raise ValueError(f"{flag.label}: must be > 0")
                min_p_val = num
            elif flag.name == "max_period":
                if num <= 0.0:
                    raise ValueError(f"{flag.label}: must be > 0")
                max_p_val = num
            argv += [flag.cli, str(num)]
        elif flag.kind == "choice":
            if isinstance(value, bool) or not isinstance(value, str):
                raise ValueError(f"{flag.label}: expected one of {flag.choices}")
            text = value.strip()
            if flag.name == "task":
                text = text.lower()
            if text not in flag.choices:
                raise ValueError(f"{flag.label}: {text!r} is not one of {flag.choices}")
            if text != flag.default:
                argv += [flag.cli, text]
        elif flag.name == "contamination":
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError(
                    f"{flag.label}: must be 'auto' or a finite number in (0.0, 0.5]"
                )
            if isinstance(value, str):
                text = value.strip()
                if not text or text.lower() == "auto":
                    continue
                try:
                    c_val = float(text)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"{flag.label}: must be 'auto' or a finite number in (0.0, 0.5]"
                    ) from exc
            else:
                try:
                    c_val = float(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"{flag.label}: must be 'auto' or a finite number in (0.0, 0.5]"
                    ) from exc
            if not math.isfinite(c_val) or c_val <= 0.0 or c_val > 0.5:
                raise ValueError(
                    f"{flag.label}: must be 'auto' or a finite number in (0.0, 0.5]"
                )
            argv += [flag.cli, str(c_val)]
        else:
            if isinstance(value, bool) or not isinstance(value, str):
                raise ValueError(f"{flag.label}: expected text value")
            text = value.strip()
            if flag.name == "output":
                if "\x00" in text:
                    raise ValueError("Output path contains invalid NUL byte")
                norm_out = text.replace("\\", "/")
                if text.startswith(("\\\\", "//")) or ".." in [p for p in norm_out.split("/") if p]:
                    raise ValueError("Output path must stay inside the reports/ directory")
                base = REPORTS_DIR.resolve()
                cand = Path(norm_out)
                resolved = cand.resolve() if cand.is_absolute() else (base / cand).resolve()
                if resolved == base or base not in resolved.parents or "webui_logs" in resolved.relative_to(base).parts:
                    raise ValueError("Output path must stay inside the reports/ directory")
                text = str(resolved)
            argv += [flag.cli, text]

    if task_norm == "astro":
        eff_min_p = min_p_val if min_p_val is not None else 0.5
        eff_max_p = max_p_val if max_p_val is not None else 20.0
        if eff_max_p <= eff_min_p:
            raise ValueError(f"Max period ({eff_max_p}) must be > Min period ({eff_min_p})")

    return argv


# ---------------------------------------------------------------------------
# Artifacts (scandir + snapshot-keyed cache)
# ---------------------------------------------------------------------------


_RUN_KEY_RE = re.compile(r"(?:^|_)([0-9a-f]{12}|[0-9a-f]{6})(?:_|\.)")


def _run_key(name: str) -> str | None:
    """Pull the run-hash token out of a report filename, if it has one."""
    m = _RUN_KEY_RE.search(name)
    return m.group(1) if m else None


def _invalidate_reports_cache() -> None:
    with _REPORT_CACHE_LOCK:
        _REPORT_CACHE["sig"] = None
        _REPORT_CACHE["items"] = []


def _all_report_files() -> list[dict[str, Any]]:
    """Every file under ``reports/`` (excluding webui job logs), newest first."""
    if not REPORTS_DIR.is_dir():
        return []

    base_resolved = REPORTS_DIR.resolve()
    log_dir_resolved = LOG_DIR.resolve()

    raw_entries: list[tuple[str, str, int, int, float]] = []
    stack: list[Path] = [REPORTS_DIR]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    name = entry.name
                    if entry.is_dir(follow_symlinks=False):
                        if name == "webui_logs":
                            continue
                        try:
                            if Path(entry.path).resolve() == log_dir_resolved:
                                continue
                        except OSError:
                            continue
                        stack.append(Path(entry.path))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if name.startswith(".") or name.lower().endswith(".log"):
                        continue
                    try:
                        st = entry.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    p = Path(entry.path)
                    try:
                        rel = p.resolve().relative_to(base_resolved).as_posix()
                    except Exception:
                        rel = p.relative_to(REPORTS_DIR).as_posix()
                    raw_entries.append((rel, name, int(st.st_size), int(st.st_mtime_ns), float(st.st_mtime)))
        except OSError:
            continue

    sig = tuple(sorted((r[0], r[2], r[3]) for r in raw_entries))
    with _REPORT_CACHE_LOCK:
        if _REPORT_CACHE["sig"] == sig:
            return [dict(item) for item in _REPORT_CACHE["items"]]

    found: list[dict[str, Any]] = []
    for rel, name, size, _mtime_ns, mtime in raw_entries:
        found.append(
            {
                "path": rel,
                "name": name,
                "size": size,
                "modified": mtime,
                "kind": Path(name).suffix.lstrip(".").lower(),
                "run_key": _run_key(name),
            }
        )

    groups: dict[str, list[dict[str, Any]]] = {}
    for f in found:
        key = f["run_key"] or f["path"]
        groups.setdefault(key, []).append(f)
    for members in groups.values():
        start = min(m["modified"] for m in members)
        end = max(m["modified"] for m in members)
        for m in members:
            m["run_start"] = start
            m["run_end"] = end
            m["run_seconds"] = round(end - start, 1)

    found.sort(key=lambda a: a["modified"], reverse=True)
    with _REPORT_CACHE_LOCK:
        _REPORT_CACHE["sig"] = sig
        _REPORT_CACHE["items"] = [dict(item) for item in found]
    return found


def artifacts_since(started_at: float) -> list[dict[str, Any]]:
    """Files under ``reports/`` touched by a run, newest first."""
    cutoff = started_at - 2  # tolerate filesystem timestamp granularity
    return [f for f in _all_report_files() if f["modified"] >= cutoff]


def _write_forecast_csv(result: dict[str, Any], upload_name: str) -> str:
    """Write history+forecast to a uniquely time-stamped CSV in ``reports/``."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    base = (Path(secure_filename(upload_name)).stem or "data")[:24].strip("._-") or "data"
    safe_col = (
        re.sub(r"[^A-Za-z0-9]+", "_", result["value_col"]).strip("_")[:20].strip("_")
        or "value"
    )
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid6 = uuid.uuid4().hex[:6]
    name = f"forecast_{base}_{safe_col}_{stamp}_{uid6}.csv"

    # Keep total path within Windows MAX_PATH (250 chars) against resolved REPORTS_DIR.
    reports_len = len(str(REPORTS_DIR.resolve()))
    max_name_len = 250 - reports_len - 1
    if len(name) > max_name_len:
        fixed_len = len("forecast_") + 2 + len(stamp) + 1 + len(uid6) + len(".csv")
        avail = max_name_len - fixed_len
        if avail >= 2:
            b_lim = max(1, min(len(base), avail // 2))
            c_lim = max(1, min(len(safe_col), avail - b_lim))
            b_trim = base[:b_lim].strip("._-")
            c_trim = safe_col[:c_lim].strip("_")
            if b_trim and c_trim:
                name = f"forecast_{b_trim}_{c_trim}_{stamp}_{uid6}.csv"
            elif b_trim:
                name = f"forecast_{b_trim}_{stamp}_{uid6}.csv"
            elif c_trim:
                name = f"forecast_{c_trim}_{stamp}_{uid6}.csv"
            else:
                name = f"forecast_{stamp}_{uid6}.csv"
        else:
            name = f"forecast_{stamp}_{uid6}.csv"
        if len(name) > max_name_len:
            name = f"forecast_{stamp}_{uid6}.csv"

    path = REPORTS_DIR / name

    is_bytes = bool(re.search(r"\(B\)|bytes?\b", result["value_col"], re.IGNORECASE))
    header = ["period", result["value_col"]]
    if is_bytes:
        header.append(re.sub(r"\(B\)", "(GB)", result["value_col"], flags=re.IGNORECASE))
    header.append("type")

    def row_values(row: dict[str, Any], kind: str) -> list[Any]:
        values = [row["period"], row["value"]]
        if is_bytes:
            values.append(round(row["value"] / 1e9, 3))
        values.append(kind)
        return values

    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in result["history"]:
            writer.writerow(row_values(row, "actual"))
        for row in result["forecast"]:
            writer.writerow(row_values(row, "forecast"))

    _invalidate_reports_cache()
    return name


def _resolve_report_target(rel: str) -> tuple[Path | None, tuple[str, int] | None]:
    """Resolve ``rel`` strictly inside ``REPORTS_DIR`` (excluding ``webui_logs``)."""
    rel = (rel or "").strip()
    if not rel:
        return None, ("Missing path", 400)
    if "\x00" in rel:
        return None, ("Invalid path", 400)

    # OS-independent path traversal, UNC, drive-letter, and ADS rejection
    # (critical on POSIX where backslashes and Windows drive prefixes are literal chars).
    norm = rel.replace("\\", "/")
    if (
        rel.startswith(("\\\\", "//"))
        or norm.startswith("/")
        or re.match(r"^[A-Za-z]:", norm)
        or ":" in norm
        or ".." in [part for part in norm.split("/") if part]
    ):
        return None, ("Path outside the reports directory", 403)

    base = REPORTS_DIR.resolve()
    target = (base / norm).resolve()
    if target == base:
        return None, ("Access to reports root is forbidden", 403)
    if base not in target.parents:
        return None, ("Path outside the reports directory", 403)

    log_base = LOG_DIR.resolve()
    if (
        target == log_base
        or log_base in target.parents
        or "webui_logs" in target.relative_to(base).parts
        or any(part.startswith(".") for part in target.relative_to(base).parts)
    ):
        return None, ("Access to internal WebUI state via report API is forbidden", 403)

    if not target.is_file():
        return None, ("No such artifact", 404)
    return target, None


def _strip_heavy_report_blobs(obj: Any) -> Any:
    """Recursively strip large inline ``eda_html`` / ``console_output`` fields."""
    if not isinstance(obj, dict):
        return obj
    cleaned = {}
    for k, v in obj.items():
        if k in ("eda_html", "console_output"):
            continue
        if k == "target_reports" and isinstance(v, dict):
            cleaned[k] = {tk: _strip_heavy_report_blobs(tv) for tk, tv in v.items()}
        else:
            cleaned[k] = v
    return cleaned


def _summarize_json_report(rel: str, data: dict[str, Any]) -> dict[str, Any]:
    cleaned = _sanitize_json_value(_strip_heavy_report_blobs(data))
    if (
        cleaned.get("kind") == "physics"
        or cleaned.get("task") == "physics"
        or "wiener_svd_benchmark" in cleaned
        or "gate_runner" in cleaned
    ):
        kind = "physics"
    elif "target_reports" in cleaned or (
        "models" in cleaned and isinstance(cleaned.get("models"), dict) and "phase_results" not in cleaned
    ):
        kind = "multi_target"
    elif "candidates_evaluated" in cleaned and "phase_results" not in cleaned:
        kind = "audit"
    else:
        kind = "combined"

    audit = cleaned.get("audit_trail") if isinstance(cleaned.get("audit_trail"), dict) else {}
    if kind == "audit":
        audit = cleaned

    def _pick_list(*vals: Any) -> list[Any]:
        for v in vals:
            if isinstance(v, list) and v:
                return list(v)
        return []

    candidates = _pick_list(
        audit.get("candidates_evaluated"),
        audit.get("candidates"),
        cleaned.get("candidates_evaluated"),
        cleaned.get("candidates"),
    )
    pareto_front = _pick_list(audit.get("pareto_front"), cleaned.get("pareto_front"))
    pruned_or_failed = _pick_list(audit.get("pruned_or_failed"), cleaned.get("pruned_or_failed"))

    raw_selected = cleaned.get("selected_model")
    selected_model = raw_selected if isinstance(raw_selected, dict) else None
    if selected_model is None:
        if isinstance(audit.get("selected"), dict):
            selected_model = audit.get("selected")
        elif isinstance(audit.get("selected_candidate"), dict):
            selected_model = audit.get("selected_candidate")

    phase_results = cleaned.get("phase_results")
    phases: list[dict[str, Any]] = []
    if isinstance(phase_results, dict):
        for group_items in phase_results.values():
            if isinstance(group_items, list):
                phases.extend(item for item in group_items if isinstance(item, dict))
    elif isinstance(phase_results, list):
        phases = [item for item in phase_results if isinstance(item, dict)]

    summary = cleaned.get("summary") if isinstance(cleaned.get("summary"), dict) else {}
    dataset_info = cleaned.get("dataset_info") if isinstance(cleaned.get("dataset_info"), dict) else {}
    risk_report = (
        cleaned.get("risk_report")
        if isinstance(cleaned.get("risk_report"), dict)
        else (audit.get("risk_report") if isinstance(audit.get("risk_report"), dict) else None)
    )
    eda_report = cleaned.get("eda_report") if isinstance(cleaned.get("eda_report"), dict) else None
    target_reports_out: dict[str, Any] | None = None

    if isinstance(cleaned.get("target_reports"), dict):
        target_reports_out = {}
        for tname, trep in cleaned["target_reports"].items():
            if isinstance(trep, dict):
                target_reports_out[str(tname)] = _summarize_json_report(f"{rel}::{tname}", trep)
        if target_reports_out:
            primary = next(
                (tr for tr in target_reports_out.values() if tr.get("selected_model") is not None),
                next(iter(target_reports_out.values())),
            )
            if selected_model is None and isinstance(primary.get("selected_model"), dict):
                selected_model = primary.get("selected_model")
            if not candidates and isinstance(primary.get("candidates_evaluated"), list):
                candidates = list(primary.get("candidates_evaluated") or [])
            if not pareto_front and isinstance(primary.get("pareto_front"), list):
                pareto_front = list(primary.get("pareto_front") or [])
            if not pruned_or_failed and isinstance(primary.get("pruned_or_failed"), list):
                pruned_or_failed = list(primary.get("pruned_or_failed") or [])
            if risk_report is None and isinstance(primary.get("risk_report"), dict):
                risk_report = primary.get("risk_report")
            if eda_report is None and isinstance(primary.get("eda_report"), dict):
                eda_report = primary.get("eda_report")
            if not dataset_info and isinstance(primary.get("dataset_info"), dict):
                dataset_info = primary.get("dataset_info") or {}
            if not summary and isinstance(primary.get("summary"), dict):
                summary = primary.get("summary") or {}
    elif kind == "multi_target" and isinstance(cleaned.get("models"), dict):
        models = cleaned["models"]
        target_reports_out = {}
        if isinstance(models.get("multi_output"), dict):
            mo = models["multi_output"]
            mo_type = mo.get("type", "MultiOutput")
            fit_t = mo.get("fit_time")
            raw_mo_targets = mo.get("targets") if isinstance(mo.get("targets"), list) else cleaned.get("targets")
            mo_targets = raw_mo_targets if isinstance(raw_mo_targets, list) else []
            first_metric = None
            for tname in mo_targets:
                if not isinstance(tname, str):
                    continue
                m_dict = mo.get(tname) if isinstance(mo.get(tname), dict) else {}
                sc = m_dict.get("r2") if "r2" in m_dict else m_dict.get("f1", m_dict.get("accuracy"))
                if first_metric is None and sc is not None:
                    first_metric = sc
                target_reports_out[str(tname)] = {
                    "selected_model": {"name": mo_type, "metrics": {"metric": sc, "train_time_s": fit_t}},
                    "meta": {"target": tname, "task": cleaned.get("task")},
                }
                candidates.append({"name": f"{mo_type} ({tname})", "metric": sc, "train_time_s": fit_t})
            if selected_model is None:
                selected_model = {"name": mo_type, "metrics": {"metric": first_metric, "train_time_s": fit_t}}
        else:
            for tname, minfo in models.items():
                if not isinstance(minfo, dict):
                    continue
                mname = minfo.get("selected_model") or minfo.get("name") or "Unknown"
                sc = minfo.get("score")
                ft = minfo.get("fit_time")
                sel_obj = {"name": mname, "metrics": {"metric": sc, "train_time_s": ft}}
                target_reports_out[str(tname)] = {
                    "selected_model": sel_obj,
                    "meta": {"target": tname, "task": minfo.get("task")},
                }
                candidates.append({"name": f"{mname} ({tname})", "metric": sc, "train_time_s": ft})
                if selected_model is None:
                    selected_model = sel_obj

    resolved_task = cleaned.get("task") or (
        risk_report.get("task") if isinstance(risk_report, dict) else None
    )
    meta = {
        "timestamp": cleaned.get("timestamp"),
        "mode": cleaned.get("mode") or kind,
        "file": cleaned.get("file"),
        "target": cleaned.get("target") or cleaned.get("targets"),
        "task": resolved_task,
        "datetime_col": cleaned.get("datetime_col"),
        "html_report_path": cleaned.get("html_report_path") if isinstance(cleaned.get("html_report_path"), str) else None,
    }

    feature_importance = (
        cleaned.get("feature_importance")
        or audit.get("feature_importance")
        or (cleaned.get("additional_info") or {}).get("feature_importance")
        if isinstance(cleaned.get("additional_info"), dict)
        else (cleaned.get("feature_importance") or audit.get("feature_importance"))
    )

    return _sanitize_json_value({
        "path": rel,
        "kind": kind,
        "task": resolved_task,
        "meta": meta,
        "summary": summary,
        "metrics": cleaned.get("metrics"),
        "dataset_info": dataset_info,
        "phase_results": phase_results,
        "phases": phases,
        "selected_model": selected_model,
        "test_performance": cleaned.get("test_performance"),
        "audit_trail": audit if audit else None,
        "candidates_evaluated": candidates,
        "pareto_front": pareto_front,
        "pruned_or_failed": pruned_or_failed,
        "risk_report": risk_report,
        "eda_report": eda_report,
        "feature_importance": feature_importance,
        "predictions": cleaned.get("predictions"),
        "timeseries": cleaned.get("timeseries"),
        "benchmark_results": cleaned.get("benchmark_results"),
        "target_reports": target_reports_out,
        "clustering": cleaned.get("clustering"),
        "anomaly": cleaned.get("anomaly"),
        "cv": cleaned.get("cv"),
        "nlp": cleaned.get("nlp"),
        "specialized": cleaned.get("specialized"),
        "scale": cleaned.get("scale"),
        "physics": (
            {
                "physics_mode": cleaned.get("physics_mode"),
                "unfolding": cleaned.get("unfolding"),
                "dataset_dir": cleaned.get("dataset_dir"),
                "inventory": cleaned.get("inventory"),
                "flux_analysis": cleaned.get("flux_analysis"),
                "channels_analysis": cleaned.get("channels_analysis"),
                "higher_resonance_analysis": cleaned.get("higher_resonance_analysis"),
                "root_opendata_audit": cleaned.get("root_opendata_audit"),
                "wiener_svd_benchmark": cleaned.get("wiener_svd_benchmark"),
                "single_file_results": cleaned.get("single_file_results"),
                "lean_formal_audit": cleaned.get("lean_formal_audit"),
                "gate_runner": cleaned.get("gate_runner"),
                "figures": cleaned.get("figures"),
                "markdown_report_path": cleaned.get("markdown_report_path"),
                "html_report_path": cleaned.get("html_report_path"),
            }
            if kind == "physics"
            else None
        ),
    })


def _summarize_csv_report(rel: str, target: Path, limit: int) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    columns: list[str] = []
    total_rows = 0
    pred_cols: list[str] = []
    pred_samples: dict[str, list[str]] = {}

    with target.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            return {
                "path": rel,
                "kind": "csv",
                "columns": [],
                "rows": [],
                "total_rows": 0,
                "prediction_stats": {},
            }
        columns = [str(c) for c in header]
        pred_cols = [c for c in columns if c.endswith("_predicted") or c in ("type",)]
        for pc in pred_cols:
            pred_samples[pc] = []

        for raw_row in reader:
            total_rows += 1
            if len(rows) < limit:
                row_dict = {
                    columns[i]: (raw_row[i] if i < len(raw_row) else "")
                    for i in range(len(columns))
                }
                rows.append(row_dict)
            if total_rows <= 2000:
                for pc in pred_cols:
                    idx = columns.index(pc)
                    val = raw_row[idx] if idx < len(raw_row) else ""
                    if val != "":
                        pred_samples[pc].append(val)

    prediction_stats: dict[str, Any] = {}
    for pc, vals in pred_samples.items():
        if not vals:
            continue
        counts: dict[str, int] = {}
        for v in vals:
            counts[v] = counts.get(v, 0) + 1
        top = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        prediction_stats[pc] = {
            "sampled": len(vals),
            "distinct_sampled": len(counts),
            "top_values": [{"value": k, "count": cnt} for k, cnt in top],
        }

    return {
        "path": rel,
        "kind": "csv",
        "columns": columns,
        "rows": rows,
        "total_rows": total_rows,
        "prediction_stats": prediction_stats,
    }


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> Flask:
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    app.json.sort_keys = False

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manager = JobManager()
    uploads_lock = threading.Lock()
    uploads: dict[str, Upload] = _load_upload_index(UPLOAD_DIR)
    folders_lock = threading.Lock()
    folders: dict[str, FolderDataset] = _load_folder_index(UPLOAD_DIR)

    def _get_upload(raw_id: Any) -> Upload | None:
        if not isinstance(raw_id, str) or not raw_id:
            return None
        with uploads_lock:
            return uploads.get(raw_id)

    def _snapshot_uploads() -> list[Upload]:
        with uploads_lock:
            return list(uploads.values())

    def _get_folder(raw_id: Any) -> FolderDataset | None:
        if not isinstance(raw_id, str) or not raw_id:
            return None
        with folders_lock:
            return folders.get(raw_id)

    def _snapshot_folders() -> list[FolderDataset]:
        with folders_lock:
            return list(folders.values())

    def _lean_dir_available() -> bool:
        return (REPO_ROOT / "lean" / "AcdsoFormal").is_dir()

    def _ensure_inspected(record: Upload) -> Upload:
        if record.needs_inspect or not record.columns:
            _inspect_upload_record(record)
            _save_upload_index(UPLOAD_DIR, _snapshot_uploads())
        return record

    def _build_flag_meta() -> list[dict[str, Any]]:
        return [
            {
                "name": f.name,
                "cli": f.cli,
                "kind": f.kind,
                "default": f.default,
                "choices": list(f.choices),
                "group": f.group,
                "label": f.label,
                "dead": f.dead,
                "tier": f.tier,
                "depends_on": f.depends_on,
            }
            for f in FLAGS
        ]

    @app.get("/")
    def index():
        groups: dict[str, list[Flag]] = {}
        for flag in FLAGS:
            groups.setdefault(flag.group, []).append(flag)
        flag_meta = _build_flag_meta()
        return render_template(
            "index.html",
            groups=groups,
            allowed=sorted(ALLOWED_SUFFIXES),
            repo_root=str(REPO_ROOT),
            flag_meta=json.dumps(flag_meta),
        )

    @app.get("/api/flags")
    def list_flags():
        return jsonify(flags=_build_flag_meta())

    @app.get("/api/uploads")
    def list_uploads():
        ordered = sorted(_snapshot_uploads(), key=lambda u: u.uploaded_at, reverse=True)
        existing = [u for u in ordered if u.path.is_file()]
        return jsonify(
            uploads=[u.to_summary_dict(include_preview=False) for u in existing[:MAX_PERSISTED_UPLOADS]]
        )

    @app.get("/api/uploads/<upload_id>")
    def get_upload(upload_id: str):
        record = _get_upload(upload_id)
        if record is None or not record.path.is_file():
            return jsonify(error="Upload not found"), 404
        try:
            _ensure_inspected(record)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not read the file: {exc}"), 400
        return jsonify(record.to_summary_dict(include_preview=True))

    @app.post("/api/upload")
    def upload():
        file = request.files.get("file")
        if file is None or not file.filename:
            return jsonify(error="No file part in the request"), 400

        raw_path = Path(file.filename)
        suffix = raw_path.suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            return (
                jsonify(
                    error=f"Unsupported file type {suffix or '(none)'}. "
                    f"Allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}"
                ),
                400,
            )

        stem = (Path(secure_filename(raw_path.stem)).name or "upload")[:60].strip("._-") or "upload"
        upload_id = uuid.uuid4().hex[:12]
        # Enforce Windows MAX_PATH headroom against resolved UPLOAD_DIR.
        # Format is "{stem}_{upload_id}{suffix}" where "_{upload_id}" is 13 chars.
        upload_dir_len = len(str(UPLOAD_DIR.resolve()))
        max_stem_len = max(1, 250 - upload_dir_len - 1 - 13 - len(suffix))
        if len(stem) > max_stem_len:
            stem = stem[:max_stem_len].strip("._-") or "u"
        dest = UPLOAD_DIR / f"{stem}_{upload_id}{suffix}"
        try:
            UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
            file.save(dest)
        except OSError as exc:
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            return jsonify(error=f"Could not save uploaded file: {exc}"), 500

        record = Upload(
            id=upload_id,
            path=dest,
            original_name=file.filename,
            columns=[],
            rows=None,
            preview=[],
            size_bytes=int(dest.stat().st_size) if dest.is_file() else 0,
            uploaded_at=time.time(),
            needs_inspect=True,
        )
        try:
            _inspect_upload_record(record)
        except Exception as exc:  # noqa: BLE001 - surface any parse failure verbatim
            dest.unlink(missing_ok=True)
            return jsonify(error=f"Could not read the file: {exc}"), 400

        with uploads_lock:
            uploads[upload_id] = record
            snapshot = list(uploads.values())
        try:
            _save_upload_index(UPLOAD_DIR, snapshot)
        except OSError as exc:
            with uploads_lock:
                uploads.pop(upload_id, None)
            try:
                dest.unlink(missing_ok=True)
            except OSError:
                pass
            return jsonify(error=f"Could not update upload index: {exc}"), 500

        return jsonify(record.to_summary_dict(include_preview=True))

    @app.get("/api/folders")
    def list_folders():
        ordered = sorted(_snapshot_folders(), key=lambda f: f.loaded_at, reverse=True)
        existing = [f for f in ordered if f.path.is_dir()]
        return jsonify(folders=[f.to_dict() for f in existing[:MAX_PERSISTED_UPLOADS]])

    @app.get("/api/folders/<folder_id>")
    def get_folder(folder_id: str):
        rec = _get_folder(folder_id)
        if rec is None or not rec.path.is_dir():
            return jsonify(error="Folder not found"), 404
        cfg = auto_configure_folder(rec, lean_available=_lean_dir_available())
        return jsonify({**rec.to_dict(), "auto_config": cfg})

    @app.post("/api/pick-folder")
    def pick_folder():
        """Open a native OS folder selection dialog via isolated tkinter subprocess."""
        helper = (
            "import tkinter as tk\n"
            "from tkinter import filedialog\n"
            "root = tk.Tk()\n"
            "root.withdraw()\n"
            "try:\n"
            "    root.attributes('-topmost', True)\n"
            "except Exception:\n"
            "    pass\n"
            "sel = filedialog.askdirectory(title='Select ACDSO Dataset Folder')\n"
            "root.destroy()\n"
            "print(sel or '')\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", helper],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=False,
                creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if sys.platform == "win32" else 0),
            )
        except subprocess.TimeoutExpired:
            return jsonify(error="Folder picker timed out; paste the folder path directly instead."), 408
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Native folder picker unavailable: {exc}"), 501

        if proc.returncode != 0:
            err_txt = (proc.stderr or proc.stdout or "").strip()
            return jsonify(
                error=f"Native OS folder picker unavailable in this session ({err_txt[:160]}). Paste a folder path or use Upload Folder."
            ), 501

        chosen = (proc.stdout or "").strip().splitlines()
        selected_path = chosen[-1].strip() if chosen else ""
        if not selected_path:
            return jsonify(path="", cancelled=True)
        return jsonify(path=selected_path, cancelled=False)

    @app.post("/api/load-folder")
    def load_folder():
        """Inspect a local directory in-place (zero-copy) for Physics/HEP or multi-file datasets."""
        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        raw_path = payload.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            return jsonify(error="Enter a local folder path (e.g. C:\\dataset\\minerva)."), 400
        cleaned_raw = raw_path.strip().strip('"').strip("'")
        if "\x00" in cleaned_raw:
            return jsonify(error="Folder path contains invalid NUL byte."), 400
        try:
            target_dir = Path(cleaned_raw).expanduser().resolve()
        except OSError as exc:
            return jsonify(error=f"Invalid folder path: {exc}"), 400
        if not target_dir.is_dir():
            return jsonify(error=f"Folder not found: {cleaned_raw}"), 400

        try:
            folder_rec = scan_folder_dataset(
                target_dir,
                source="local",
                allowed_suffixes=ALLOWED_SUFFIXES,
            )
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not inspect folder: {exc}"), 400

        with folders_lock:
            folders[folder_rec.id] = folder_rec
            snap = list(folders.values())
        try:
            _save_folder_index(UPLOAD_DIR, snap)
        except OSError:
            pass

        cfg = auto_configure_folder(folder_rec, lean_available=_lean_dir_available())
        return jsonify({**folder_rec.to_dict(), "auto_config": cfg})

    @app.post("/api/upload-folder")
    def upload_folder():
        """Accept browser directory upload (<input type='file' webkitdirectory multiple>)."""
        files = request.files.getlist("files") or request.files.getlist("file")
        if not files:
            return jsonify(error="No files provided in folder upload."), 400
        rel_paths = request.form.getlist("paths")
        folder_id = uuid.uuid4().hex[:12]

        # Derive clean root folder name from first relative path
        first_rel = (rel_paths[0] if rel_paths else (files[0].filename or "folder")).replace("\\", "/")
        top_seg = first_rel.split("/")[0] if "/" in first_rel else Path(first_rel).stem
        safe_top = re.sub(r"[^A-Za-z0-9_-]+", "_", top_seg).strip("_-")[:32] or "folder"
        dest_root = (UPLOAD_DIR / f"folder_{safe_top}_{folder_id}").resolve()
        dest_root.mkdir(parents=True, exist_ok=True)

        saved_count = 0
        try:
            for idx, fobj in enumerate(files):
                if not fobj or not fobj.filename:
                    continue
                raw_rel = (rel_paths[idx] if idx < len(rel_paths) else fobj.filename) or fobj.filename
                norm_rel = raw_rel.replace("\\", "/").lstrip("/")
                if "\x00" in norm_rel or re.match(r"^[A-Za-z]:", norm_rel):
                    continue
                parts = [
                    secure_filename(seg)
                    for seg in norm_rel.split("/")
                    if seg and seg not in (".", "..")
                ]
                parts = [p for p in parts if p]
                if not parts:
                    continue
                # Strip redundant top-level folder prefix so subdir hierarchy stays clean
                if len(parts) > 1 and parts[0].lower() == secure_filename(top_seg).lower():
                    rel_parts = parts[1:]
                else:
                    rel_parts = parts
                target_file = (dest_root / Path(*rel_parts)).resolve()
                if dest_root not in target_file.parents:
                    continue
                if len(str(target_file)) >= 248:
                    # Shorten nested path safely under Windows MAX_PATH
                    target_file = (dest_root / f"f{idx}_{secure_filename(rel_parts[-1])}").resolve()
                target_file.parent.mkdir(parents=True, exist_ok=True)
                fobj.save(target_file)
                saved_count += 1
        except OSError as exc:
            return jsonify(error=f"Could not save uploaded folder: {exc}"), 500

        if saved_count == 0:
            return jsonify(error="No valid files found in uploaded folder."), 400

        folder_rec = scan_folder_dataset(
            dest_root,
            source="uploaded",
            folder_id=folder_id,
            display_name=top_seg or safe_top,
            allowed_suffixes=ALLOWED_SUFFIXES,
        )
        with folders_lock:
            folders[folder_rec.id] = folder_rec
            snap = list(folders.values())
        try:
            _save_folder_index(UPLOAD_DIR, snap)
        except OSError:
            pass

        cfg = auto_configure_folder(folder_rec, lean_available=_lean_dir_available())
        return jsonify({**folder_rec.to_dict(), "auto_config": cfg})

    @app.post("/api/load-local-file")
    def load_local_file():
        """Load a single file from an already-registered folder (zero-copy, traversal-confined)."""
        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        fid = payload.get("folder_id")
        rel_raw = payload.get("relative_path")
        folder_rec = _get_folder(fid)
        if folder_rec is None or not folder_rec.path.is_dir():
            return jsonify(error="Unknown folder -- load the folder first."), 400
        if not isinstance(rel_raw, str) or not rel_raw.strip():
            return jsonify(error="Missing relative_path."), 400
        if "\x00" in rel_raw:
            return jsonify(error="Invalid relative_path."), 400
        norm_rel = rel_raw.replace("\\", "/").strip()
        if (
            rel_raw.startswith(("\\\\", "//"))
            or norm_rel.startswith("/")
            or re.match(r"^[A-Za-z]:", norm_rel)
            or ".." in [p for p in norm_rel.split("/") if p]
        ):
            return jsonify(error="File path escapes the loaded folder."), 403

        base = folder_rec.path.resolve()
        target = (base / norm_rel).resolve()
        if target == base or base not in target.parents:
            return jsonify(error="File path escapes the loaded folder."), 403
        if not target.is_file():
            return jsonify(error="File not found inside loaded folder."), 404
        if target.suffix.lower() not in ALLOWED_SUFFIXES:
            return jsonify(error=f"Unsupported file type {target.suffix.lower() or '(none)'}."), 400

        upload_id = uuid.uuid4().hex[:12]
        record = Upload(
            id=upload_id,
            path=target,
            original_name=norm_rel,
            columns=[],
            rows=None,
            preview=[],
            size_bytes=int(target.stat().st_size),
            uploaded_at=time.time(),
            needs_inspect=True,
            is_local=True,
        )
        try:
            _inspect_upload_record(record)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not read the file: {exc}"), 400

        with uploads_lock:
            uploads[upload_id] = record

        try:
            sample = _read_frame(record.path, nrows=1000)
        except Exception:
            sample = None
        cfg = auto_configure_upload(record, sample_frame=sample, lean_available=_lean_dir_available())
        return jsonify({**record.to_summary_dict(include_preview=True), "auto_config": cfg})

    @app.post("/api/auto-configure")
    def auto_configure_route():
        """Auto-generate optimal ACDSO CLI flags based on the loaded file or folder."""
        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        folder_id = payload.get("folder_id")
        upload_id = payload.get("upload_id")

        if isinstance(folder_id, str) and folder_id.strip():
            folder_rec = _get_folder(folder_id.strip())
            if folder_rec is None or not folder_rec.path.is_dir():
                return jsonify(error="Loaded folder not found."), 404
            return jsonify(auto_configure_folder(folder_rec, lean_available=_lean_dir_available()))

        if isinstance(upload_id, str) and upload_id.strip():
            record = _get_upload(upload_id.strip())
            if record is None or not record.path.is_file():
                return jsonify(error="Upload not found."), 404
            try:
                _ensure_inspected(record)
                sample = _read_frame(record.path, nrows=1000)
            except Exception:
                sample = None
            return jsonify(
                auto_configure_upload(record, sample_frame=sample, lean_available=_lean_dir_available())
            )

        return jsonify(error="Load a dataset file or folder first to auto-create CLI flags."), 400

    @app.post("/api/forecast")
    def forecast():
        """Aggregate an upload to period totals and project it forward."""
        from .forecast import SeriesSpec, VALID_AGGS, VALID_GRAINS, run_forecast

        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        record = _get_upload(payload.get("upload_id"))
        if record is None or not record.path.is_file():
            return jsonify(error="Upload a data file first"), 400

        date_col = payload.get("date_col")
        value_col = payload.get("value_col")
        if not isinstance(date_col, str) or not isinstance(value_col, str) or not date_col or not value_col:
            return jsonify(error="Pick both a period column and a value column"), 400

        agg = str(payload.get("agg") or "sum")
        if agg not in VALID_AGGS:
            return jsonify(error=f"Unsupported aggregation: {agg}"), 400

        grain = str(payload.get("grain") or "auto")
        if grain not in VALID_GRAINS:
            return jsonify(error=f"Unsupported grain: {grain}"), 400

        raw_h = payload.get("horizon")
        if raw_h is None or raw_h == "":
            horizon = 3
        else:
            if isinstance(raw_h, bool):
                return jsonify(error="Horizon must be a whole number between 1 and 36"), 400
            try:
                horizon_f = float(raw_h)
                if not math.isfinite(horizon_f) or int(horizon_f) != horizon_f:
                    raise ValueError("non-integer")
                horizon = int(horizon_f)
            except (TypeError, ValueError):
                return jsonify(error="Horizon must be a whole number between 1 and 36"), 400
            if horizon < 1 or horizon > 36:
                return jsonify(error="Horizon must be between 1 and 36"), 400

        raw_filters = payload.get("filters")
        if raw_filters is None:
            filters: dict[str, list[str]] = {}
        elif not isinstance(raw_filters, dict):
            return jsonify(error="filters must be a JSON object mapping column names to values"), 400
        else:
            filters = {}
            for k, v in raw_filters.items():
                if not isinstance(k, str) or not k.strip():
                    return jsonify(error="Filter column names must be non-empty strings"), 400
                if v is None:
                    continue
                if isinstance(v, (str, int, float, bool)):
                    if isinstance(v, float) and not math.isfinite(v):
                        return jsonify(error=f"Filter for {k!r} contains a non-finite number"), 400
                    filters[k] = [str(v)]
                elif isinstance(v, (list, tuple)):
                    items: list[str] = []
                    for item in v:
                        if not isinstance(item, (str, int, float, bool)):
                            return jsonify(error=f"Filter values for {k!r} must be scalar values"), 400
                        if isinstance(item, float) and not math.isfinite(item):
                            return jsonify(error=f"Filter for {k!r} contains a non-finite number"), 400
                        items.append(str(item))
                    filters[k] = items
                else:
                    return jsonify(error=f"Filter for {k!r} must be a scalar or list of values"), 400

        spec = SeriesSpec(
            date_col=date_col,
            value_col=value_col,
            agg=agg,
            grain=grain,
            group_filters=filters,
            drop_first=bool(payload.get("drop_first")),
            drop_last=bool(payload.get("drop_last")),
        )

        try:
            cols_needed = list(dict.fromkeys([spec.date_col, spec.value_col, *filters.keys()]))
            try:
                frame = _read_frame(record.path, nrows=None, usecols=cols_needed)
            except Exception:
                frame = _read_frame(record.path, nrows=None)
            result = run_forecast(frame, spec, horizon)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Forecast failed: {exc}"), 500

        try:
            result["csv_path"] = _write_forecast_csv(result, record.original_name)
        except OSError as exc:
            return jsonify(error=f"Failed to write forecast CSV: {exc}"), 500
        return jsonify(result)

    @app.post("/api/suggest-target")
    def suggest_target_route():
        """Rank predictable columns as plausible targets (top 3 by default)."""
        from .column_validator import analyze_predictable_columns, suggest_target_columns

        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        record = _get_upload(payload.get("upload_id"))
        if record is None or not record.path.is_file():
            return jsonify(error="Upload a data file first"), 400

        if record.suggest_target_cache is not None and not payload.get("refresh"):
            return jsonify(**record.suggest_target_cache, cached=True)

        try:
            _ensure_inspected(record)
            sample = _read_frame(record.path, nrows=1000)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not read the file: {exc}"), 400

        candidates = list(record.predictable_columns)
        excluded = dict(record.excluded_columns)
        if not candidates and not excluded:
            candidates, excluded = analyze_predictable_columns(sample)
        result = suggest_target_columns(sample, candidates, top_n=3)
        full_res = {**result, "candidates": candidates, "excluded_columns": excluded}
        record.suggest_target_cache = full_res
        return jsonify(**full_res, cached=False)

    @app.post("/api/suggest-horizon")
    def suggest_horizon_route():
        """Recommend --horizon once a datetime column and a target are picked."""
        from .column_validator import suggest_horizon

        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        record = _get_upload(payload.get("upload_id"))
        if record is None or not record.path.is_file():
            return jsonify(error="Upload a data file first"), 400

        raw_dt = payload.get("datetime_col")
        raw_tc = payload.get("target_col")
        if (raw_dt is not None and not isinstance(raw_dt, str)) or (
            raw_tc is not None and not isinstance(raw_tc, str)
        ):
            return jsonify(error="datetime_col and target_col must be strings"), 400

        datetime_col = (raw_dt or "").strip()
        target_col = (raw_tc or "").strip()
        if not datetime_col or not target_col:
            return jsonify(error="Pick a datetime column and a target column first"), 400

        try:
            _ensure_inspected(record)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not read the file: {exc}"), 400

        if record.columns:
            missing = [c for c in (datetime_col, target_col) if c not in record.columns]
            if missing:
                return jsonify(error=f"Unknown column(s): {', '.join(missing)}"), 400

        cache_key = (datetime_col, target_col)
        if cache_key in record.horizon_cache:
            return jsonify(**record.horizon_cache[cache_key], cached=True)

        try:
            sample = _read_frame(record.path, nrows=20_000, usecols=[datetime_col, target_col])
            result = suggest_horizon(sample, datetime_col, target_col)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not suggest horizon: {exc}"), 400

        record.horizon_cache[cache_key] = result
        return jsonify(**result, cached=False)

    def _column_roles_from_payload(payload: dict[str, Any]) -> dict[str, list[str]]:
        return {
            "predict": _as_list(payload.get("predict"), "predict"),
            "target": _as_list(payload.get("target"), "target"),
            "exclude": _as_list(payload.get("exclude"), "exclude"),
            "datetime_col": _as_list(payload.get("datetime_col"), "datetime_col"),
            "treatment": _as_list(payload.get("treatment"), "treatment"),
            "group_col": _as_list(payload.get("group_col"), "group_col"),
            "text_cols": _as_list(payload.get("text_cols"), "text_cols"),
            "image_cols": _as_list(payload.get("image_cols"), "image_cols"),
            "event_col": _as_list(payload.get("event_col"), "event_col"),
            "time_col": _as_list(payload.get("time_col"), "time_col"),
            "query_col": _as_list(payload.get("query_col"), "query_col"),
            "user_col": _as_list(payload.get("user_col"), "user_col"),
            "item_col": _as_list(payload.get("item_col"), "item_col"),
            "rating_col": _as_list(payload.get("rating_col"), "rating_col"),
        }

    @app.post("/api/validate-columns")
    def validate_columns_route():
        """Advisory + blocking validation of selected column roles."""
        from .column_validator import validate_columns

        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        record = _get_upload(payload.get("upload_id"))
        if record is None or not record.path.is_file():
            return jsonify(error="Upload a data file first"), 400

        raw_task = payload.get("task")
        if raw_task not in (None, "") and (isinstance(raw_task, bool) or not isinstance(raw_task, str)):
            return jsonify(error="task must be a string"), 400
        task = (raw_task or "auto").strip().lower()

        try:
            roles = _column_roles_from_payload(payload)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        if not any(roles.values()):
            return jsonify(ok=True, source="rules", issues=[])

        try:
            frame = _read_frame(record.path, nrows=2000)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not read the file: {exc}"), 400

        result = validate_columns(frame, roles, task=task)
        return jsonify(result.to_dict())

    @app.post("/api/nl-plan")
    def nl_plan_route():
        """Turn a free-text request into a column-role plan."""
        from .nl_plan import build_plan

        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        record = _get_upload(payload.get("upload_id"))
        if record is None or not record.path.is_file():
            return jsonify(error="Upload a data file first"), 400

        raw_prompt = payload.get("prompt")
        if raw_prompt is not None and not isinstance(raw_prompt, str):
            return jsonify(error="prompt must be a string"), 400
        prompt = (raw_prompt or "").strip()
        if not prompt:
            return jsonify(error="Type a request first"), 400

        try:
            frame = _read_frame(record.path, nrows=1000)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not read the file: {exc}"), 400

        try:
            plan = build_plan(prompt, frame)
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not build plan: {exc}"), 500
        return jsonify(plan)

    @app.post("/api/run")
    def run():
        from .column_validator import _rule_based_validate

        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        raw_upload_id = payload.get("upload_id")
        if raw_upload_id is not None and not isinstance(raw_upload_id, str):
            return jsonify(error="upload_id must be a string"), 400
        upload_id = raw_upload_id

        raw_folder_id = payload.get("folder_id")
        if raw_folder_id is not None and not isinstance(raw_folder_id, str):
            return jsonify(error="folder_id must be a string"), 400
        folder_id = raw_folder_id

        raw_astro_target = payload.get("astro_target")
        has_astro_target = isinstance(raw_astro_target, str) and bool(raw_astro_target.strip())

        run_all_demos = bool(payload.get("all"))
        standalone_no_file = bool(
            payload.get("v3")
            or payload.get("policy")
            or payload.get("timeseries")
            or payload.get("decision")
            or (payload.get("benchmark") and not upload_id and not folder_id)
        )

        raw_task = payload.get("task")
        if raw_task in (None, ""):
            task_norm = "auto"
        elif isinstance(raw_task, bool) or not isinstance(raw_task, str):
            return jsonify(error="Task type must be a string."), 400
        else:
            task_norm = raw_task.strip().lower()
            if task_norm not in FLAGS_BY_NAME["task"].choices:
                return jsonify(error=f"Unsupported task type: {task_norm!r}"), 400

        if task_norm == "astro" and has_astro_target:
            standalone_no_file = True

        # Numeric parameter bounds validation
        for int_field, label, min_val in (
            ("horizon", "Forecast horizon", 1),
            ("time_budget", "Time budget", 1),
            ("n_clusters", "Number of clusters", 2),
            ("chunk_size", "Chunk size", 1),
        ):
            raw_val = payload.get(int_field)
            if raw_val not in (None, ""):
                if isinstance(raw_val, bool):
                    return jsonify(error=f"{label} must be an integer >= {min_val}"), 400
                try:
                    num = float(raw_val)
                    if not math.isfinite(num) or int(num) != num or int(num) < min_val:
                        raise ValueError("invalid")
                except (TypeError, ValueError, OverflowError):
                    return jsonify(error=f"{label} must be an integer >= {min_val}"), 400

        raw_budget = payload.get("budget")
        if raw_budget not in (None, ""):
            if isinstance(raw_budget, bool):
                return jsonify(error="Budget constraint must be a finite number >= 0"), 400
            try:
                b_val = float(raw_budget)
                if not math.isfinite(b_val) or b_val < 0:
                    raise ValueError("invalid")
            except (TypeError, ValueError, OverflowError):
                return jsonify(error="Budget constraint must be a finite number >= 0"), 400

        raw_contam = payload.get("contamination")
        if raw_contam not in (None, ""):
            if isinstance(raw_contam, bool) or not isinstance(raw_contam, (str, int, float)):
                return jsonify(error="Contamination must be 'auto' or a finite number in (0.0, 0.5]"), 400
            if isinstance(raw_contam, str):
                contam_text = raw_contam.strip()
                if contam_text and contam_text.lower() != "auto":
                    try:
                        c_val = float(contam_text)
                        if not math.isfinite(c_val) or c_val <= 0.0 or c_val > 0.5:
                            raise ValueError("invalid")
                    except (TypeError, ValueError, OverflowError):
                        return jsonify(error="Contamination must be 'auto' or a finite number in (0.0, 0.5]"), 400
            else:
                try:
                    c_val = float(raw_contam)
                    if not math.isfinite(c_val) or c_val <= 0.0 or c_val > 0.5:
                        raise ValueError("invalid")
                except (TypeError, ValueError, OverflowError):
                    return jsonify(error="Contamination must be 'auto' or a finite number in (0.0, 0.5]"), 400

        try:
            roles = _column_roles_from_payload(payload)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

        data_file: Path | None = None
        dataset_dir: Path | None = None
        record = None
        if folder_id:
            frec = _get_folder(folder_id)
            if frec is None or not frec.path.is_dir():
                return jsonify(error="Unknown folder -- re-load the folder first."), 400
            dataset_dir = frec.path
            if task_norm == "auto":
                task_norm = "astro" if frec.dataset_kind == "astro_lightcurve_folder" else "physics"
        elif isinstance(payload.get("dataset_dir"), str) and payload.get("dataset_dir", "").strip() and not upload_id:
            raw_dd = payload["dataset_dir"].strip()
            if "\x00" in raw_dd:
                return jsonify(error="Dataset folder path contains invalid NUL byte."), 400
            dd_path = Path(raw_dd).expanduser().resolve()
            if not dd_path.is_dir():
                return jsonify(error=f"Dataset folder not found: {raw_dd}"), 400
            dataset_dir = dd_path
            if task_norm == "auto":
                task_norm = "physics"
        elif upload_id:
            record = _get_upload(upload_id)
            if record is None or not record.path.is_file():
                return jsonify(error="Unknown upload -- re-upload the file"), 400
            data_file = record.path
        elif not run_all_demos and not standalone_no_file:
            return (
                jsonify(
                    error="Upload a data file, load a dataset folder, or select a built-in demo mode to run without one."
                ),
                400,
            )

        has_target = bool(roles["predict"] or roles["target"])
        if (data_file is not None or dataset_dir is not None) and not run_all_demos and not standalone_no_file:
            if task_norm in ("clustering", "anomaly", "physics", "astro"):
                pass
            elif task_norm == "survival":
                target_cols_comb = roles["predict"] or roles["target"]
                if not ((roles["time_col"] and roles["event_col"]) or len(target_cols_comb) == 2):
                    return jsonify(error="Survival task requires time_col and event_col (or 2 target columns)."), 400
            elif task_norm == "recommender":
                if not (roles["user_col"] and roles["item_col"]):
                    return jsonify(error="Recommender task requires user_col and item_col."), 400
            elif task_norm == "ranking":
                if not has_target or not (roles["query_col"] or roles["group_col"]):
                    return jsonify(error="Ranking task requires a target column and query_col (or group_col)."), 400
            elif not has_target:
                return jsonify(error="Pick at least one target column to predict."), 400

        if record is not None:
            try:
                _ensure_inspected(record)
            except Exception as exc:  # noqa: BLE001
                return jsonify(error=f"Could not read the uploaded file: {exc}"), 400

            if any(roles.values()) and task_norm not in ("physics", "astro"):
                try:
                    frame = _read_frame(record.path, nrows=2000)
                except Exception as exc:  # noqa: BLE001
                    return jsonify(error=f"Could not read the uploaded file: {exc}"), 400

                check = _rule_based_validate(frame, roles, task=task_norm)
                if not check.ok:
                    blocking = [i for i in check.issues if i.severity == "block"]
                    return (
                        jsonify(
                            error="Column selection conflict: " + " ".join(i.message for i in blocking),
                            column_issues=check.to_dict(),
                        ),
                        400,
                    )

        try:
            run_payload = dict(payload)
            if task_norm != "auto" and run_payload.get("task") in (None, "", "auto"):
                run_payload["task"] = task_norm
            argv = build_argv(run_payload, data_file, dataset_dir=dataset_dir)
        except (ValueError, TypeError) as exc:
            return jsonify(error=f"Invalid option: {exc}"), 400

        want_queue = bool(payload.get("queue"))
        if want_queue:
            job, qpos = manager.enqueue(argv)
            _invalidate_reports_cache()
            return (
                jsonify(
                    job_id=job.id,
                    command=job.command,
                    status=job.status,
                    queue_position=qpos,
                ),
                202 if qpos > 0 else 200,
            )

        try:
            job = manager.start(argv)
        except RuntimeError as exc:
            return jsonify(error=str(exc), queueable=True), 409

        _invalidate_reports_cache()
        return jsonify(job_id=job.id, command=job.command, status=job.status, queue_position=0)

    @app.get("/api/job/<job_id>")
    def job_status(job_id: str):
        job = manager.get(job_id)
        if job is None:
            return jsonify(error="Unknown job"), 404
        cursor = request.args.get("cursor", type=int, default=0)
        lines, next_cursor = job.slice_from(cursor)
        with job._lock:
            status = job.status
            returncode = job.returncode
            progress = dict(job.progress) if job.progress is not None else None
        try:
            log_file = str(job.log_path.relative_to(REPO_ROOT))
        except ValueError:
            log_file = str(job.log_path)
        return jsonify(
            job_id=job.id,
            status=status,
            returncode=returncode,
            command=job.command,
            elapsed=round(time.time() - job.started_at, 1),
            lines=lines,
            cursor=next_cursor,
            progress=progress,
            queue_position=manager.queue_position(job.id),
            log_file=log_file,
            artifacts=artifacts_since(job.started_at),
        )

    @app.get("/api/job/<job_id>/stream")
    def job_stream(job_id: str):
        """Server-Sent Events stream for real-time job logs, progress, and completion."""
        job = manager.get(job_id)
        if job is None:
            return jsonify(error="Unknown job"), 404

        init_cursor = max(0, request.args.get("cursor", type=int, default=0))
        max_seconds = request.args.get("max_seconds", type=float, default=3600.0)
        max_seconds = max(1.0, min(float(max_seconds), 86400.0))

        def _sse(event: str, payload: dict[str, Any]) -> str:
            return f"event: {event}\ndata: {json.dumps(_sanitize_json_value(payload), ensure_ascii=False)}\n\n"

        @stream_with_context
        def _generate():
            cursor = init_cursor
            last_prog_key: str | None = None
            last_status: str | None = None
            last_heartbeat = time.monotonic()
            started = time.monotonic()

            try:
                log_file = str(job.log_path.relative_to(REPO_ROOT))
            except ValueError:
                log_file = str(job.log_path)

            while True:
                lines, next_cursor = job.slice_from(cursor)
                with job._lock:
                    status = job.status
                    returncode = job.returncode
                    progress = dict(job.progress) if job.progress is not None else None
                    started_at = job.started_at

                if lines:
                    cursor = next_cursor
                    yield _sse("log", {"lines": lines, "cursor": cursor})

                prog_key = json.dumps(progress, sort_keys=True) if progress is not None else None
                if prog_key != last_prog_key and progress is not None:
                    last_prog_key = prog_key
                    yield _sse("progress", {"progress": progress, "status": status})

                now_mono = time.monotonic()
                if status != last_status or (status in ("queued", "running") and (now_mono - last_heartbeat) >= 2.0):
                    last_status = status
                    last_heartbeat = now_mono
                    yield _sse(
                        "status",
                        {
                            "job_id": job.id,
                            "status": status,
                            "returncode": returncode,
                            "command": job.command,
                            "elapsed": round(time.time() - started_at, 1),
                            "queue_position": manager.queue_position(job.id),
                            "log_file": log_file,
                        },
                    )

                if status in ("finished", "failed", "cancelled"):
                    # Flush any final lines appended right at exit
                    tail_lines, tail_cursor = job.slice_from(cursor)
                    if tail_lines:
                        cursor = tail_cursor
                        yield _sse("log", {"lines": tail_lines, "cursor": cursor})
                    yield _sse(
                        "done",
                        {
                            "job_id": job.id,
                            "status": status,
                            "returncode": returncode,
                            "elapsed": round(time.time() - started_at, 1),
                            "cursor": cursor,
                            "progress": progress,
                            "log_file": log_file,
                            "artifacts": artifacts_since(started_at),
                        },
                    )
                    break

                if time.monotonic() - started >= max_seconds:
                    yield _sse("timeout", {"cursor": cursor, "status": status})
                    break

                with job._lock:
                    has_new = (job.dropped_lines + len(job.lines)) > cursor
                    if not has_new and job.status in ("queued", "running"):
                        job._cond.wait(timeout=1.5)
                if (job.dropped_lines + len(job.lines)) == cursor:
                    yield ": keepalive\n\n"

        # Omit hop-by-hop headers (e.g. Connection) per PEP 3333 so Waitress/WSGI servers stream cleanly
        headers = {
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
        return Response(_generate(), mimetype="text/event-stream", headers=headers)

    @app.get("/api/queue")
    def queue_list():
        active = manager.active_job
        active_info = None
        if active is not None and active.status == "running":
            with active._lock:
                active_info = {
                    "job_id": active.id,
                    "status": active.status,
                    "command": active.command,
                    "elapsed": round(time.time() - active.started_at, 1),
                    "progress": dict(active.progress) if active.progress is not None else None,
                }
        return jsonify(active_job=active_info, queue=manager.list_queue())

    @app.delete("/api/queue/<job_id>")
    def queue_cancel(job_id: str):
        removed = manager.cancel_queued(job_id)
        if not removed:
            return jsonify(error="Job is not currently queued"), 404
        return jsonify(cancelled=True, job_id=job_id, queue=manager.list_queue())

    def _build_comparison_payload(raw_paths: Any) -> tuple[dict[str, Any] | None, tuple[Any, int] | None]:
        if not isinstance(raw_paths, list) or not (2 <= len(raw_paths) <= 4):
            return None, (jsonify(error="Provide between 2 and 4 JSON report paths to compare."), 400)

        summaries: list[dict[str, Any]] = []
        for raw_p in raw_paths:
            if not isinstance(raw_p, str) or not raw_p.strip():
                return None, (jsonify(error="Each report path must be a non-empty string."), 400)
            rel = raw_p.strip()
            target, err = _resolve_report_target(rel)
            if err is not None:
                return None, (jsonify(error=err[0]), err[1])
            assert target is not None
            if target.suffix.lower() != ".json":
                return None, (jsonify(error=f"Compare supports JSON reports only (got {rel})"), 400)
            try:
                data = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:  # noqa: BLE001
                return None, (jsonify(error=f"Malformed JSON report '{rel}': {exc}"), 400)
            if not isinstance(data, dict):
                return None, (jsonify(error=f"Unsupported JSON report '{rel}'"), 400)
            summaries.append(_summarize_json_report(rel, data))

        def _pick_metric_score(metrics_dict: dict[str, Any], top_metrics: dict[str, Any], sel_dict: dict[str, Any]) -> Any:
            for src in (metrics_dict, top_metrics):
                if not isinstance(src, dict):
                    continue
                for k in (
                    "metric",
                    "silhouette_score",
                    "f1_micro",
                    "ndcg_at_k",
                    "c_index",
                    "rmse",
                    "accuracy",
                    "r2",
                    "f1",
                    "roc_auc",
                    "n_anomalies",
                ):
                    val = src.get(k)
                    if val is not None and not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val):
                        return val
            raw_sel_metric = sel_dict.get("metric")
            if raw_sel_metric is not None and not isinstance(raw_sel_metric, bool) and isinstance(raw_sel_metric, (int, float)) and math.isfinite(raw_sel_metric):
                return raw_sel_metric
            return None

        def _extract_kpis(s: dict[str, Any]) -> dict[str, Any]:
            sel = s.get("selected_model") if isinstance(s.get("selected_model"), dict) else {}
            metrics = sel.get("metrics") if isinstance(sel.get("metrics"), dict) else {}
            top_metrics = s.get("metrics") if isinstance(s.get("metrics"), dict) else {}
            meta = s.get("meta") if isinstance(s.get("meta"), dict) else {}
            rr = s.get("risk_report") if isinstance(s.get("risk_report"), dict) else {}
            ds = s.get("dataset_info") if isinstance(s.get("dataset_info"), dict) else {}
            cands_val = s.get("candidates_evaluated")
            pareto_val = s.get("pareto_front")
            score = _pick_metric_score(metrics, top_metrics, sel)
            train_t = metrics.get("train_time_s")
            mem = metrics.get("peak_mem_mb")
            risk = metrics.get("risk_penalty")
            lat = metrics.get("latency_ms_per_row")
            return {
                "path": s.get("path"),
                "target": meta.get("target"),
                "task": meta.get("task") or s.get("task") or rr.get("task"),
                "selected_model": sel.get("name") or sel.get("model_name") or "None",
                "metric": score,
                "train_time_s": train_t,
                "peak_mem_mb": mem,
                "latency_ms_per_row": lat,
                "risk_penalty": risk,
                "test_performance": s.get("test_performance"),
                "rows": ds.get("rows"),
                "columns": ds.get("columns"),
                "candidates_count": len(cands_val) if isinstance(cands_val, list) else 0,
                "pareto_count": len(pareto_val) if isinstance(pareto_val, list) else 0,
            }

        items = [_extract_kpis(s) for s in summaries]
        base = items[0]
        for idx, item in enumerate(items):
            if idx == 0:
                item["deltas"] = {"metric": 0.0, "train_time_s": 0.0, "peak_mem_mb": 0.0, "risk_penalty": 0.0}
                continue
            deltas: dict[str, float | None] = {}
            for key in ("metric", "train_time_s", "peak_mem_mb", "risk_penalty"):
                a, b = base.get(key), item.get(key)
                if (
                    not isinstance(a, bool)
                    and not isinstance(b, bool)
                    and isinstance(a, (int, float))
                    and isinstance(b, (int, float))
                    and math.isfinite(a)
                    and math.isfinite(b)
                ):
                    deltas[key] = round(float(b) - float(a), 6)
                else:
                    deltas[key] = None
            item["deltas"] = deltas

        return _sanitize_json_value({"baseline": base["path"], "reports": items}), None

    @app.post("/api/compare-reports")
    def compare_reports():
        """Compare 2-4 JSON experiment reports side-by-side with baseline deltas."""
        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None

        comp, err = _build_comparison_payload(payload.get("paths"))
        if err is not None:
            return err
        return jsonify(comp)

    @app.get("/api/print/comparison")
    def print_comparison():
        """Render a publication-grade printable HTML comparison of 2-4 JSON reports."""
        from .print_reports import render_printable_comparison_report

        raw_paths = [p.strip() for p in request.args.getlist("path") if p and p.strip()]
        comp, err = _build_comparison_payload(raw_paths)
        if err is not None:
            return err
        assert comp is not None
        autoprint = request.args.get("autoprint") == "1"
        html_doc = render_printable_comparison_report(comp, autoprint=autoprint)
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.post("/api/job/<job_id>/stop")
    @app.post("/api/stop/<job_id>")
    def job_stop(job_id: str):
        job = manager.get(job_id)
        if job is None:
            return jsonify(error="Unknown job"), 404
        stopped = manager.stop(job)
        with job._lock:
            status = job.status
        return jsonify(stopped=stopped, status=status)

    @app.get("/api/jobs")
    def job_list():
        now = time.time()
        items = []
        for j in manager.recent():
            with j._lock:
                items.append(
                    {
                        "job_id": j.id,
                        "status": j.status,
                        "returncode": j.returncode,
                        "started_at": j.started_at,
                        "elapsed": round(now - j.started_at, 1),
                        "command": j.command,
                        "progress": dict(j.progress) if j.progress is not None else None,
                    }
                )
        return jsonify(jobs=items)

    @app.get("/api/reports")
    def reports_list():
        """All files ever written to reports/ -- past runs, not just the live job."""
        limit = request.args.get("limit", type=int, default=300)
        limit = max(1, min(limit, 2000))
        all_reports = _all_report_files()
        return jsonify(
            reports=all_reports[:limit],
            total=len(all_reports),
            shown=min(limit, len(all_reports)),
        )

    @app.get("/api/report-summary")
    def report_summary():
        """Safely parse a JSON or CSV report inside ``reports/`` for in-app inspection."""
        rel = request.args.get("path", "")
        target, err = _resolve_report_target(rel)
        if err is not None:
            return jsonify(error=err[0]), err[1]
        assert target is not None

        limit = request.args.get("limit", type=int, default=50)
        limit = max(1, min(limit, 200))
        suffix = target.suffix.lower()
        if suffix == ".json":
            try:
                data = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:  # noqa: BLE001
                return jsonify(error=f"Malformed JSON report: {exc}"), 400
            if not isinstance(data, dict):
                return jsonify(error="Unsupported JSON report structure (expected object)"), 400
            return jsonify(_summarize_json_report(rel, data))
        if suffix == ".csv":
            try:
                return jsonify(_sanitize_json_value(_summarize_csv_report(rel, target, limit)))
            except Exception as exc:  # noqa: BLE001
                return jsonify(error=f"Could not read CSV report: {exc}"), 400
        return jsonify(error=f"Report summary supports .json and .csv files, not {suffix or '(none)'}"), 400

    @app.get("/api/artifact")
    def artifact():
        rel = request.args.get("path", "")
        target, err = _resolve_report_target(rel)
        if err is not None:
            return jsonify(error=err[0]), err[1]
        assert target is not None
        inline = request.args.get("inline") == "1"
        return send_file(target, as_attachment=not inline)

    @app.get("/api/print/artifact")
    def print_artifact():
        """Render any report file under reports/ as a clean printable HTML5 page."""
        from .print_reports import render_printable_artifact

        rel = request.args.get("path", "")
        target, err = _resolve_report_target(rel)
        if err is not None:
            return jsonify(error=err[0]), err[1]
        assert target is not None
        autoprint = request.args.get("autoprint") == "1"

        summary_data: dict[str, Any] | None = None
        if target.suffix.lower() == ".json":
            try:
                raw_obj = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            except Exception as exc:  # noqa: BLE001
                return jsonify(error=f"Malformed JSON report: {exc}"), 400
            if isinstance(raw_obj, dict):
                summary_data = _summarize_json_report(rel, raw_obj)
        try:
            html_doc = render_printable_artifact(
                rel,
                target,
                summary_data=summary_data,
                autoprint=autoprint,
            )
        except Exception as exc:  # noqa: BLE001
            return jsonify(error=f"Could not render printable report: {exc}"), 500
        return Response(html_doc, mimetype="text/html; charset=utf-8")

    @app.delete("/api/reports")
    def reports_delete():
        """Delete one report file (?path=...) or every report file (?all=1)."""
        if manager.active_job is not None and manager.active_job.status == "running":
            return jsonify(error="Cannot delete while a job is running"), 409

        if request.args.get("all") == "1":
            deleted, errors = [], []
            for entry in _all_report_files():
                target = REPORTS_DIR / entry["path"]
                try:
                    target.unlink()
                    deleted.append(entry["path"])
                except OSError as exc:
                    errors.append({"path": entry["path"], "error": str(exc)})
            _invalidate_reports_cache()
            return jsonify(deleted=deleted, errors=errors)

        rel = request.args.get("path", "")
        target, err = _resolve_report_target(rel)
        if err is not None:
            return jsonify(error=err[0]), err[1]
        assert target is not None
        try:
            target.unlink()
        except OSError as exc:
            return jsonify(error=str(exc)), 500
        _invalidate_reports_cache()
        return jsonify(deleted=[rel])

    def _ui_session_path() -> Path:
        return REPORTS_DIR / ".webui_session.json"

    @app.get("/api/ui-session")
    def ui_session_get():
        path = _ui_session_path()
        data: dict[str, Any] = {}
        with _UI_SESSION_LOCK:
            if path.is_file():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(raw, dict):
                        data = raw
                except Exception:  # noqa: BLE001
                    data = {}
        return jsonify(_sanitize_json_value({"ok": True, "session": data}))

    @app.put("/api/ui-session")
    @app.post("/api/ui-session")
    def ui_session_put():
        payload, err_resp = _json_dict_payload()
        if err_resp is not None:
            return err_resp
        assert payload is not None
        session_patch = payload.get("session") if isinstance(payload.get("session"), dict) else payload
        if not isinstance(session_patch, dict):
            return jsonify(error="Session payload must be a JSON object."), 400
        replace_all = bool(payload.get("replace", False))
        path = _ui_session_path()
        with _UI_SESSION_LOCK:
            current: dict[str, Any] = {}
            if not replace_all and path.is_file():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(raw, dict):
                        current = raw
                except Exception:  # noqa: BLE001
                    current = {}
            for k, v in session_patch.items():
                if k == "replace":
                    continue
                if isinstance(k, str) and len(k) <= 80:
                    current[k] = _sanitize_json_value(v)
            current["_updated_at"] = round(time.time(), 3)
            encoded = json.dumps(current, ensure_ascii=False)
            if len(encoded.encode("utf-8")) > _MAX_UI_SESSION_BYTES:
                return jsonify(error="Session payload exceeds 64 KB limit."), 413
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
            try:
                tmp.write_text(encoded, encoding="utf-8")
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        return jsonify(_sanitize_json_value({"ok": True, "session": current}))

    @app.get("/api/health")
    def health():
        from acdso._rust_accel import rust_backend_info

        active = manager.active_job
        active_info = None
        if active is not None and active.status in ("running", "queued"):
            with active._lock:
                active_info = {
                    "job_id": active.id,
                    "status": active.status,
                    "command": active.command,
                    "started_at": active.started_at,
                    "elapsed": round(time.time() - active.started_at, 1),
                    "progress": dict(active.progress) if active.progress is not None else None,
                }
        recent_jobs = manager.recent(limit=1)
        latest_info = None
        if recent_jobs:
            lj = recent_jobs[0]
            with lj._lock:
                latest_info = {
                    "job_id": lj.id,
                    "status": lj.status,
                    "returncode": lj.returncode,
                    "command": lj.command,
                    "started_at": lj.started_at,
                    "elapsed": round(time.time() - lj.started_at, 1),
                    "progress": dict(lj.progress) if lj.progress is not None else None,
                }
        return jsonify(
            _sanitize_json_value(
                {
                    "ok": True,
                    "repo_root": str(REPO_ROOT),
                    "runner": str(RUNNER),
                    "runner_present": RUNNER.is_file(),
                    "active_job": active.id if active and active.status == "running" else None,
                    "active_job_info": active_info,
                    "latest_job": latest_info,
                    "queue_length": len(manager.list_queue()),
                    "rust_backend": rust_backend_info(),
                }
            )
        )

    @app.errorhandler(HTTPException)
    def _api_http_error(exc: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify(error=exc.description or exc.name), exc.code or 500
        return exc

    @app.errorhandler(500)
    def _api_internal_error(exc: Exception):
        if request.path.startswith("/api/"):
            orig = getattr(exc, "original_exception", exc)
            return jsonify(error=f"Internal server error: {orig}"), 500
        return exc

    from .cli_parity import register_cli_parity_routes

    register_cli_parity_routes(app, manager, _invalidate_reports_cache)

    return app


_DEFAULT_APP: Flask | None = None
_DEFAULT_APP_LOCK = threading.Lock()


def __getattr__(name: str):
    global _DEFAULT_APP
    if name == "app":
        with _DEFAULT_APP_LOCK:
            if _DEFAULT_APP is None:
                _DEFAULT_APP = create_app()
            return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
