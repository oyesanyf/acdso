"""Folder dataset inventory and dataset-driven CLI flag synthesis for ACDSO WebUI.

Deliberately avoids importing ``pandas`` / ``numpy`` / ``sklearn`` at module import time so
WebUI startup stays lightweight (<50 ms).
"""

from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCIENTIFIC_EXTS: frozenset[str] = frozenset(
    {".root", ".fits", ".fit", ".fts", ".nc", ".nc4", ".cdf", ".h5", ".hdf5"}
)
TABULAR_EXTS: frozenset[str] = frozenset(
    {".csv", ".parquet", ".xlsx", ".xls", ".json", ".feather", ".pkl"}
)
HEP_SECTION_DIRS: frozenset[str] = frozenset(
    {"channels", "flux", "opendata_root", "catalog", "acdso_ready"}
)
SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {".git", ".hg", ".svn", "__pycache__", "node_modules", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
)

_PHYSICS_COL_RE = re.compile(
    r"(^|_)(pt_?mu|pz_?mu|w_?exp|dsigma|xsec|cross_?sec|flux|e_?nu|q2|qsquared|"
    r"proton|pion|michel|birks|gev|mev|bin_center|bin_width|bin_low|bin_high|"
    r"err_?(tot|stat|syst)|sigma_?y|y_?err|theta_?mu|vtx)(_|$)",
    re.IGNORECASE,
)
_PHYSICS_FILE_RE = re.compile(
    r"(minerva|nuisance|nukecc|cc0pi|ccinc|cc1pi|numi|flux|unfold|wexp|proton|pion|hadron|particle|hep)",
    re.IGNORECASE,
)
_ASTRO_COL_RE = re.compile(
    r"^(pdcsap_flux|sap_flux|pdcsap_flux_err|sap_flux_err|mom_centr1|mom_centr2|psf_centr1|psf_centr2|sap_quality|cadenceno)$",
    re.IGNORECASE,
)
_ASTRO_FILE_RE = re.compile(
    r"(_lc\.fits$|_lc\.fit$|_llc\.fits$|_slc\.fits$|^tess\d+|kplr\d+|ktwo\d+|toi[-_]?\d+|lightcurve)",
    re.IGNORECASE,
)
_ERR_COL_RE = re.compile(r"(^|_)(err|error|unc|uncertainty|sigma|std)(_|$)", re.IGNORECASE)
_TIME_SURV_RE = re.compile(r"^(time|duration|tenure|survival_?time|time_to_event|futime|days|months)$", re.IGNORECASE)
_EVENT_SURV_RE = re.compile(r"^(event|status|censored|observed|death|churned|failed)$", re.IGNORECASE)
_USER_COL_RE = re.compile(r"^(user_?id|customer_?id|member_?id|account_?id|uid)$", re.IGNORECASE)
_ITEM_COL_RE = re.compile(r"^(item_?id|product_?id|movie_?id|sku_?id|track_?id|iid)$", re.IGNORECASE)
_RATING_COL_RE = re.compile(r"^(rating|score|stars|interaction|preference)$", re.IGNORECASE)
_QUERY_COL_RE = re.compile(r"^(query_?id|qid|search_?id|session_?query|rank_?group)$", re.IGNORECASE)
_GROUP_COL_RE = re.compile(
    r"^(patient_?id|subject_?id|entity_?id|group_?id|device_?id|store_?id|user_?id|customer_?id|clinic_?id|site_?id)$",
    re.IGNORECASE,
)
_IMG_PATH_RE = re.compile(r"\.(png|jpe?g|webp|bmp|tiff?)$", re.IGNORECASE)


@dataclass
class FolderDataset:
    """Metadata and file inventory for a loaded local or uploaded directory."""

    id: str
    path: Path
    name: str
    source: str  # "local" | "uploaded"
    loaded_at: float
    total_files: int = 0
    total_bytes: int = 0
    by_extension: dict[str, int] = field(default_factory=dict)
    subdirs: list[str] = field(default_factory=list)
    dataset_kind: str = "generic_folder"
    loadable_files: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder_id": self.id,
            "path": str(self.path),
            "name": self.name,
            "source": self.source,
            "loaded_at": self.loaded_at,
            "total_files": self.total_files,
            "total_bytes": self.total_bytes,
            "by_extension": dict(self.by_extension),
            "subdirs": list(self.subdirs),
            "dataset_kind": self.dataset_kind,
            "loadable_files": list(self.loadable_files),
            "truncated": self.truncated,
        }


def _quote_cli_arg(value: str) -> str:
    if not value:
        return '""'
    if any(ch.isspace() or ch in '&|<>^;"\'' for ch in value):
        escaped = value.replace('"', '\\"')
        return f'"{escaped}"'
    return value


def format_cli_command(
    flags: dict[str, Any],
    *,
    file_display: str | None = None,
    dataset_dir: str | None = None,
) -> str:
    """Format a copy-ready ``python run_acdso.py ...`` command string from flags."""
    parts: list[str] = ["python", "run_acdso.py"]
    if dataset_dir:
        parts += ["--dataset-dir", _quote_cli_arg(dataset_dir)]
    elif file_display:
        parts += ["--file", _quote_cli_arg(file_display)]

    task = str(flags.get("task") or "auto").strip().lower()
    if task != "auto":
        parts += ["--task", task]

    def _add_cols(key: str, cli: str) -> None:
        raw = flags.get(key)
        if not raw:
            return
        vals = [str(x).strip() for x in (raw if isinstance(raw, (list, tuple)) else str(raw).split(",")) if str(x).strip()]
        if vals:
            parts.extend([cli, _quote_cli_arg(",".join(vals))])

    if task not in ("clustering", "anomaly", "recommender"):
        _add_cols("predict", "--predict")
        if not flags.get("predict"):
            _add_cols("target", "--target")

    if task == "astro":
        if flags.get("astro_target"):
            parts += ["--astro-target", _quote_cli_arg(str(flags["astro_target"]))]
        dm = str(flags.get("detrend_method") or "savgol").strip().lower()
        if dm and dm != "savgol":
            parts += ["--detrend-method", dm]
        if flags.get("min_period") not in (None, "", 0.5):
            parts += ["--min-period", str(flags["min_period"])]
        if flags.get("max_period") not in (None, "", 20.0):
            parts += ["--max-period", str(flags["max_period"])]
        if flags.get("vet_benchmark"):
            parts += ["--vet-benchmark", _quote_cli_arg(str(flags["vet_benchmark"]))]
        if flags.get("plots"):
            parts.append("--plots")
        if flags.get("gate0_advisory"):
            parts.append("--gate0-advisory")
        return " ".join(parts)

    if task == "physics":
        pm = str(flags.get("physics_mode") or "auto").strip().lower()
        if pm and pm != "auto":
            parts += ["--physics-mode", pm]
        unf = str(flags.get("unfolding") or "wiener_svd").strip().lower()
        if unf and unf != "wiener_svd":
            parts += ["--unfolding", unf]
        elif dataset_dir or pm in ("minerva_hep", "unfolding_wiener_svd"):
            parts += ["--unfolding", unf or "wiener_svd"]
        if flags.get("plots"):
            parts.append("--plots")
        if flags.get("lean_audit"):
            parts.append("--lean-audit")
        if flags.get("gate0_advisory"):
            parts.append("--gate0-advisory")
        return " ".join(parts)

    _add_cols("datetime_col", "--datetime-col")
    if flags.get("datetime_col") and flags.get("horizon") not in (None, ""):
        parts += ["--horizon", str(flags["horizon"])]

    _add_cols("group_col", "--group-col")
    if flags.get("cv_strategy") and str(flags["cv_strategy"]) != "auto":
        parts += ["--cv-strategy", str(flags["cv_strategy"])]

    _add_cols("text_cols", "--text-cols")
    if flags.get("nlp_method") and str(flags["nlp_method"]) != "auto":
        parts += ["--nlp-method", str(flags["nlp_method"])]

    _add_cols("image_cols", "--image-cols")
    if flags.get("transfer_learning"):
        parts.append("--transfer-learning")
    if flags.get("transfer_backend") and str(flags["transfer_backend"]) != "auto":
        parts += ["--transfer-backend", str(flags["transfer_backend"])]
    if flags.get("transfer_strategy") and str(flags["transfer_strategy"]) != "auto":
        parts += ["--transfer-strategy", str(flags["transfer_strategy"])]

    if task == "clustering":
        if flags.get("cluster_algo") and str(flags["cluster_algo"]) != "auto":
            parts += ["--cluster-algo", str(flags["cluster_algo"])]
        if flags.get("dim_reduce") and str(flags["dim_reduce"]) != "none":
            parts += ["--dim-reduce", str(flags["dim_reduce"])]
        if flags.get("n_clusters"):
            parts += ["--n-clusters", str(flags["n_clusters"])]
    elif task == "anomaly":
        if flags.get("anomaly_algo") and str(flags["anomaly_algo"]) != "auto":
            parts += ["--anomaly-algo", str(flags["anomaly_algo"])]
    elif task == "survival":
        _add_cols("time_col", "--time-col")
        _add_cols("event_col", "--event-col")
    elif task == "ranking":
        _add_cols("query_col", "--query-col")
    elif task == "recommender":
        _add_cols("user_col", "--user-col")
        _add_cols("item_col", "--item-col")
        _add_cols("rating_col", "--rating-col")

    if flags.get("scale_mode") and str(flags["scale_mode"]) != "auto":
        parts += ["--scale-mode", str(flags["scale_mode"])]
        if flags.get("chunk_size"):
            parts += ["--chunk-size", str(flags["chunk_size"])]

    if flags.get("simple"):
        parts.append("--simple")
    elif flags.get("skip_benchmark"):
        parts.append("--skip-benchmark")

    return " ".join(parts)


def scan_folder_dataset(
    folder_path: Path,
    *,
    source: str = "local",
    folder_id: str | None = None,
    display_name: str | None = None,
    allowed_suffixes: Iterable[str] = (),
    max_files: int = 10_000,
    max_depth: int = 6,
    max_loadable: int = 150,
) -> FolderDataset:
    """Safely scan a local or uploaded directory with bounded depth and file count."""
    root = folder_path.resolve()
    if not root.is_dir():
        raise ValueError(f"Folder does not exist: {folder_path}")

    allowed = {s.lower() for s in allowed_suffixes} if allowed_suffixes else (SCIENTIFIC_EXTS | TABULAR_EXTS)
    fid = folder_id or uuid.uuid4().hex[:12]
    name = display_name or root.name or str(root)

    total_files = 0
    total_bytes = 0
    by_ext: dict[str, int] = {}
    subdirs: list[str] = []
    loadable: list[dict[str, Any]] = []
    hep_hits = 0
    astro_hits = 0
    truncated = False

    try:
        subdirs = sorted(
            entry.name
            for entry in os.scandir(root)
            if entry.is_dir(follow_symlinks=False)
            and not entry.name.startswith(".")
            and entry.name not in SKIP_DIR_NAMES
        )
    except OSError:
        subdirs = []

    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur = Path(dirpath)
        depth = len(cur.parts) - root_depth
        # Prune hidden/build dirs and enforce depth bound
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in SKIP_DIR_NAMES
        )
        if depth >= max_depth:
            dirnames[:] = []

        for fname in sorted(filenames):
            if fname.startswith("."):
                continue
            if total_files >= max_files:
                truncated = True
                break
            fpath = cur / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            total_files += 1
            fsize = int(st.st_size)
            total_bytes += fsize
            ext = fpath.suffix.lower() or "<no_ext>"
            by_ext[ext] = by_ext.get(ext, 0) + 1

            if ext == ".root" or _PHYSICS_FILE_RE.search(fname):
                hep_hits += 1
            if ext in {".fits", ".fit", ".fts"} and _ASTRO_FILE_RE.search(fname):
                astro_hits += 1

            if ext in allowed:
                try:
                    rel = fpath.relative_to(root).as_posix()
                except ValueError:
                    rel = fname
                loadable.append(
                    {
                        "relative_path": rel,
                        "name": fname,
                        "ext": ext,
                        "size_bytes": fsize,
                    }
                )
        if truncated:
            break

    def _file_priority(item: dict[str, Any]) -> tuple[int, str]:
        ext = str(item["ext"]).lower()
        rel = str(item["relative_path"]).lower()
        if ext == ".root":
            p = 0 if "opendata" in rel else 1
        elif ext in SCIENTIFIC_EXTS:
            p = 2
        elif ext in {".csv", ".parquet"}:
            p = 3
        else:
            p = 4
        return (p, rel)

    loadable.sort(key=_file_priority)
    loadable = loadable[:max_loadable]

    subdir_set = {d.lower() for d in subdirs}
    sci_count = sum(by_ext.get(e, 0) for e in SCIENTIFIC_EXTS)
    tab_count = sum(by_ext.get(e, 0) for e in TABULAR_EXTS)
    root_count = by_ext.get(".root", 0)

    if (subdir_set & HEP_SECTION_DIRS and (root_count > 0 or hep_hits >= 2)) or root_count >= 2 or (
        root_count >= 1 and hep_hits >= 1
    ):
        dataset_kind = "minerva_hep"
    elif astro_hits > 0 and root_count == 0:
        dataset_kind = "astro_lightcurve_folder"
    elif sci_count > 0:
        dataset_kind = "scientific_folder"
    elif tab_count > 0:
        dataset_kind = "tabular_folder"
    else:
        dataset_kind = "generic_folder"

    return FolderDataset(
        id=fid,
        path=root,
        name=name,
        source=source,
        loaded_at=time.time(),
        total_files=total_files,
        total_bytes=total_bytes,
        by_extension=dict(sorted(by_ext.items())),
        subdirs=subdirs,
        dataset_kind=dataset_kind,
        loadable_files=loadable,
        truncated=truncated,
    )


def auto_configure_folder(
    folder: FolderDataset,
    *,
    lean_available: bool = False,
) -> dict[str, Any]:
    """Synthesize optimal CLI flags and explanation for a loaded directory."""
    reasons: list[str] = []
    root_n = int(folder.by_extension.get(".root", 0))
    sci_n = sum(int(folder.by_extension.get(e, 0)) for e in SCIENTIFIC_EXTS)
    tab_n = sum(int(folder.by_extension.get(e, 0)) for e in TABULAR_EXTS)

    if folder.dataset_kind == "minerva_hep":
        flags: dict[str, Any] = {
            "task": "physics",
            "dataset_dir": str(folder.path),
            "physics_mode": "minerva_hep",
            "unfolding": "wiener_svd",
            "plots": True,
            "lean_audit": bool(lean_available),
            "gate0_advisory": True,
            "skip_benchmark": True,
            "simple": False,
        }
        reasons.append(
            f"Detected MINERvA / HEP multi-file dataset folder ({folder.total_files:,} files, "
            f"{root_n} .root files, sections: {', '.join(folder.subdirs[:6]) or 'root'})."
        )
        reasons.append(
            "Selected --task physics --physics-mode minerva_hep with primary Wiener-SVD (+ A_C) "
            "unfolding, D'Agostini & Matrix Inversion cross-checks, and publication figures (--plots)."
        )
        reasons.append(
            "Enabled --gate0-advisory so Gate 0 branch/contract audits run automatically while "
            "Gates 1 & 2 remain fail-closed blinded; full JSON/HTML/Markdown reports will be written to reports/."
        )
        if lean_available:
            reasons.append("Enabled --lean-audit to verify scoped algebraic HEP theorems in lean/AcdsoFormal/Physics.lean.")
    elif folder.dataset_kind == "astro_lightcurve_folder":
        fits_n = sum(int(folder.by_extension.get(e, 0)) for e in (".fits", ".fit", ".fts"))
        flags = {
            "task": "astro",
            "dataset_dir": str(folder.path),
            "detrend_method": "savgol",
            "min_period": 0.5,
            "max_period": 20.0,
            "plots": True,
            "gate0_advisory": False,
            "skip_benchmark": True,
            "simple": False,
        }
        reasons.append(
            f"Detected TESS/Kepler FITS light-curve folder ({fits_n} FITS light-curve file(s) across {folder.total_files:,} files)."
        )
        reasons.append(
            "Selected --task astro --plots to run gap-split transit-safe detrending, BLS periodic search, "
            "fail-closed Gate 0-2 vetting, and publication figure generation."
        )
        cmd = format_cli_command(flags, dataset_dir=str(folder.path))
        return {
            "ok": True,
            "source_kind": "folder",
            "dataset_kind": folder.dataset_kind,
            "goal_mode": "astro",
            "flags": flags,
            "command": cmd,
            "reasons": reasons,
        }
    elif folder.dataset_kind == "scientific_folder":
        flags = {
            "task": "physics",
            "dataset_dir": str(folder.path),
            "physics_mode": "auto",
            "unfolding": "wiener_svd",
            "plots": True,
            "lean_audit": bool(lean_available),
            "gate0_advisory": False,
            "skip_benchmark": True,
            "simple": False,
        }
        reasons.append(
            f"Detected scientific dataset folder ({sci_n} scientific files across {folder.total_files:,} total files)."
        )
        reasons.append(
            "Selected --task physics --physics-mode auto --plots to run scientific I/O, dimensional contracts, "
            "uncertainty/unfolding analysis, and generate JSON/HTML/Markdown reports."
        )
    else:
        flags = {
            "task": "physics",
            "dataset_dir": str(folder.path),
            "physics_mode": "auto",
            "unfolding": "wiener_svd",
            "plots": True,
            "lean_audit": False,
            "gate0_advisory": False,
            "skip_benchmark": True,
            "simple": False,
        }
        reasons.append(
            f"Loaded folder with {folder.total_files:,} file(s) ({tab_n} tabular dataset file(s))."
        )
        reasons.append(
            "Configured folder-wide Physics/Scientific audit (--task physics --dataset-dir ... --plots), "
            "or click any individual file in the folder list below to auto-create tabular AutoML flags."
        )

    cmd = format_cli_command(flags, dataset_dir=str(folder.path))
    return {
        "ok": True,
        "source_kind": "folder",
        "dataset_kind": folder.dataset_kind,
        "goal_mode": "physics",
        "flags": flags,
        "command": cmd,
        "reasons": reasons,
    }


def auto_configure_upload(
    record: Any,
    sample_frame: Any | None = None,
    *,
    lean_available: bool = False,
) -> dict[str, Any]:
    """Synthesize optimal CLI flags and explanation for a single uploaded/local dataset file."""
    from .column_validator import suggest_horizon, suggest_target_columns

    path = Path(record.path)
    ext = path.suffix.lower()
    orig_name = str(getattr(record, "original_name", path.name))
    stored_as = path.name
    columns: list[str] = list(getattr(record, "columns", []) or [])
    dtypes: dict[str, str] = dict(getattr(record, "dtypes", {}) or {})
    col_stats: list[dict[str, Any]] = list(getattr(record, "column_stats", []) or [])
    predictable: list[str] = list(getattr(record, "predictable_columns", []) or [])
    rows: int | None = getattr(record, "rows", None)

    stats_by_name = {str(s["name"]): s for s in col_stats if isinstance(s, dict) and "name" in s}
    reasons: list[str] = []
    flags: dict[str, Any] = {
        "task": "auto",
        "predict": [],
        "target": [],
        "datetime_col": "",
        "horizon": 7,
        "group_col": "",
        "cv_strategy": "auto",
        "text_cols": [],
        "nlp_method": "auto",
        "image_cols": [],
        "transfer_learning": False,
        "transfer_backend": "auto",
        "transfer_strategy": "auto",
        "cluster_algo": "auto",
        "dim_reduce": "none",
        "anomaly_algo": "auto",
        "time_col": "",
        "event_col": "",
        "query_col": "",
        "user_col": "",
        "item_col": "",
        "rating_col": "",
        "scale_mode": "auto",
        "chunk_size": None,
        "physics_mode": "auto",
        "unfolding": "wiener_svd",
        "plots": False,
        "lean_audit": False,
        "gate0_advisory": False,
        "simple": False,
        "skip_benchmark": True,
    }

    err_cols = [c for c in columns if _ERR_COL_RE.search(c)]
    physics_col_hits = [c for c in columns if _PHYSICS_COL_RE.search(c)]
    astro_col_hits = [c for c in columns if _ASTRO_COL_RE.match(c)]
    upper_cols = {c.upper() for c in columns}
    is_fits_ext = ext in {".fits", ".fit", ".fts"}
    is_astro_lightcurve = is_fits_ext and (
        bool(astro_col_hits)
        or ({"TIME", "QUALITY"}.issubset(upper_cols) and any("FLUX" in c for c in upper_cols))
        or bool(_ASTRO_FILE_RE.search(orig_name))
    )
    is_scientific_ext = ext in SCIENTIFIC_EXTS
    is_physics_tabular = (
        (len(physics_col_hits) >= 2)
        or (bool(_PHYSICS_FILE_RE.search(orig_name)) and (len(physics_col_hits) >= 1 or len(err_cols) >= 1))
    )

    # 0) TESS / Kepler / K2 FITS Light-Curve Files (Exoplanet Transit Detection & Vetting)
    if is_astro_lightcurve:
        flags["task"] = "astro"
        flags["plots"] = True
        flags["detrend_method"] = "savgol"
        flags["min_period"] = 0.5
        flags["max_period"] = 20.0
        reasons.append(
            f"Detected TESS/Kepler FITS light curve ({orig_name}) with photometric columns: "
            f"{', '.join((astro_col_hits or columns)[:4])}."
        )
        reasons.append(
            "Selected --task astro --plots for transit-safe detrending, BLS search, "
            "fail-closed Gate 0-2 false-positive vetting, and 4 diagnostic figures."
        )
        file_disp = str(path) if getattr(record, "is_local", False) else f"uploads/{stored_as}"
        return {
            "ok": True,
            "source_kind": "file",
            "dataset_kind": "astro_lightcurve",
            "goal_mode": "astro",
            "flags": flags,
            "command": format_cli_command(flags, file_display=file_disp),
            "reasons": reasons,
        }

    def _pick_physics_observable() -> str | None:
        non_err = [c for c in predictable if c not in err_cols]
        for pat in (r"(dsigma|xsec|cross_?sec)", r"(flux|value|rate|count)", r"(energy|force|signal|y)$"):
            hit = next((c for c in non_err if re.search(pat, c, re.IGNORECASE)), None)
            if hit:
                return hit
        return non_err[-1] if non_err else (predictable[-1] if predictable else None)

    # 1) Scientific / Physics files (.root, .fits, .nc, .h5, or physics cross-section CSV)
    if is_scientific_ext or is_physics_tabular:
        flags["task"] = "physics"
        flags["plots"] = True
        flags["unfolding"] = "wiener_svd"
        obs = _pick_physics_observable()
        if obs:
            flags["predict"] = [obs]
        has_anatuple_cols = any(
            c in columns for c in ("vtx", "muon_theta", "MasterAnaDev_leptonE", "isMinosMatchTrack")
        )
        if ext == ".root" and has_anatuple_cols:
            flags["physics_mode"] = "minerva_hep"
            flags["gate0_advisory"] = True
            flags["lean_audit"] = bool(lean_available)
            reasons.append(f"Detected CERN ROOT AnaTuple ({orig_name}) with MINERvA reconstruction branches.")
            reasons.append("Selected --task physics --physics-mode minerva_hep --unfolding wiener_svd --plots --gate0-advisory.")
        elif err_cols:
            flags["physics_mode"] = "uncertainty"
            reasons.append(
                f"Detected physics/scientific dataset ({orig_name}) with measurement uncertainty column(s): {', '.join(err_cols[:3])}."
            )
            reasons.append(
                f"Selected --task physics --physics-mode uncertainty --plots"
                + (f" on observable '{obs}'" if obs else "")
                + " to run weighted chi-squared Bayesian regression & dimensional checks."
            )
        else:
            flags["physics_mode"] = "auto"
            flags["lean_audit"] = bool(lean_available)
            reasons.append(
                f"Detected scientific/physics dataset ({orig_name}, {ext}, {len(columns)} columns)."
            )
            reasons.append(
                "Selected --task physics --physics-mode auto --plots to run dimensional contracts, "
                "symbolic/uncertainty analysis, and export JSON/HTML/Markdown reports."
            )
        file_disp = f"uploads/{stored_as}" if getattr(record, "is_local", False) is False else str(path)
        return {
            "ok": True,
            "source_kind": "file",
            "dataset_kind": "physics_file",
            "goal_mode": "physics",
            "flags": flags,
            "command": format_cli_command(flags, file_display=file_disp),
            "reasons": reasons,
        }

    # 2) Specialized tabular ML tasks (Survival, Recommender, Ranking)
    time_hit = next((c for c in columns if _TIME_SURV_RE.match(c) and stats_by_name.get(c, {}).get("role_hint") == "numeric"), None)
    event_hit = next(
        (
            c
            for c in columns
            if _EVENT_SURV_RE.match(c)
            and stats_by_name.get(c, {}).get("nunique") == 2
        ),
        None,
    )
    user_hit = next((c for c in columns if _USER_COL_RE.match(c)), None)
    item_hit = next((c for c in columns if _ITEM_COL_RE.match(c)), None)
    rating_hit = next((c for c in columns if _RATING_COL_RE.match(c) and c in predictable), None)
    query_hit = next((c for c in columns if _QUERY_COL_RE.match(c)), None)

    goal_mode = "predict"
    dataset_kind = "tabular_supervised"

    if time_hit and event_hit:
        flags["task"] = "survival"
        flags["time_col"] = time_hit
        flags["event_col"] = event_hit
        dataset_kind = "tabular_survival"
        reasons.append(f"Detected time-to-event columns ('{time_hit}' + binary '{event_hit}').")
        reasons.append(f"Configured --task survival --time-col {time_hit} --event-col {event_hit}.")
    elif user_hit and item_hit and len(columns) <= 6:
        flags["task"] = "recommender"
        flags["user_col"] = user_hit
        flags["item_col"] = item_hit
        if rating_hit:
            flags["rating_col"] = rating_hit
        dataset_kind = "tabular_recommender"
        reasons.append(f"Detected interaction schema ('{user_hit}' x '{item_hit}').")
        reasons.append(f"Configured --task recommender --user-col {user_hit} --item-col {item_hit}.")
    elif query_hit and predictable:
        rel_target = next(
            (c for c in predictable if re.search(r"(rel|rank|score|label|target|click)", c, re.IGNORECASE) and c != query_hit),
            next((c for c in predictable if c != query_hit), None),
        )
        if rel_target:
            flags["task"] = "ranking"
            flags["query_col"] = query_hit
            flags["predict"] = [rel_target]
            dataset_kind = "tabular_ranking"
            reasons.append(f"Detected query-group column '{query_hit}' and relevance target '{rel_target}'.")
            reasons.append(f"Configured --task ranking --predict {rel_target} --query-col {query_hit}.")

    # 3) Standard supervised vs unsupervised clustering
    if flags["task"] == "auto":
        if not predictable:
            flags["task"] = "clustering"
            flags["cluster_algo"] = "auto"
            num_count = sum(1 for s in col_stats if s.get("role_hint") == "numeric")
            if num_count >= 10:
                flags["dim_reduce"] = "pca"
            dataset_kind = "tabular_unsupervised"
            reasons.append("No supervised target column detected; configured targetless --task clustering.")
        else:
            chosen_target = predictable[-1]
            target_reason = "selected default predictable target column"
            if sample_frame is not None:
                try:
                    sugg = suggest_target_columns(sample_frame, predictable, top_n=1)
                    if sugg.get("suggestions"):
                        chosen_target = str(sugg["suggestions"][0]["column"])
                        target_reason = str(sugg["suggestions"][0].get("reason") or target_reason)
                except Exception:  # noqa: BLE001
                    pass
            flags["predict"] = [chosen_target]
            st_t = stats_by_name.get(chosen_target, {})
            dt_t = str(dtypes.get(chosen_target, "")).lower()
            nuniq_t = st_t.get("nunique")
            if ("int" in dt_t or "float" in dt_t) and (nuniq_t is None or int(nuniq_t) > 15):
                flags["task"] = "regression"
            elif ("object" in dt_t or "category" in dt_t or "bool" in dt_t or "str" in dt_t) or (
                nuniq_t is not None and int(nuniq_t) <= 15
            ):
                flags["task"] = "classification"
            else:
                flags["task"] = "auto"
            reasons.append(f"Selected target '{chosen_target}' (--task {flags['task']}): {target_reason}.")

    # 4) Supporting tabular flags (datetime + horizon, entity groups, NLP text, vision, scale)
    dt_col = next((s["name"] for s in col_stats if s.get("role_hint") == "datetime"), None)
    if dt_col and flags["task"] in ("auto", "classification", "regression"):
        flags["datetime_col"] = str(dt_col)
        if sample_frame is not None and flags["predict"]:
            try:
                h_res = suggest_horizon(sample_frame, str(dt_col), str(flags["predict"][0]))
                if h_res and h_res.get("horizon") is not None:
                    flags["horizon"] = int(h_res["horizon"])
            except Exception:  # noqa: BLE001
                pass
        reasons.append(f"Detected datetime column '{dt_col}'; enabled --datetime-col {dt_col} --horizon {flags['horizon']}.")
    elif flags["task"] in ("auto", "classification", "regression"):
        flags["simple"] = True
        reasons.append("No datetime column detected; enabled --simple for fast EDA + AutoML execution.")

    # Repeated entity group column for GroupKFold
    if flags["task"] in ("auto", "classification", "regression") and rows and rows >= 10:
        target_set = set(flags.get("predict") or [])
        for c in columns:
            if c in target_set:
                continue
            if _GROUP_COL_RE.match(c):
                nuniq = stats_by_name.get(c, {}).get("nunique")
                if nuniq is not None and 2 <= int(nuniq) <= int(rows * 0.85):
                    flags["group_col"] = c
                    flags["cv_strategy"] = (
                        "stratified_group_kfold" if flags["task"] == "classification" else "group_kfold"
                    )
                    reasons.append(
                        f"Detected repeated entity column '{c}' ({nuniq} groups); enabled --group-col {c} --cv-strategy {flags['cv_strategy']}."
                    )
                    break

    # Free-text NLP & image path columns
    if sample_frame is not None and flags["task"] in ("auto", "classification", "regression", "clustering", "anomaly"):
        target_set = set(flags.get("predict") or [])
        text_cols: list[str] = []
        img_cols: list[str] = []
        for c in columns:
            if c in target_set or c == flags.get("datetime_col"):
                continue
            st_c = stats_by_name.get(c, {})
            if st_c.get("role_hint") != "categorical":
                continue
            try:
                ser = sample_frame[c].dropna().astype(str).head(50)
                if len(ser) == 0:
                    continue
                img_frac = sum(1 for v in ser if _IMG_PATH_RE.search(v.strip())) / len(ser)
                if img_frac >= 0.6:
                    img_cols.append(c)
                    continue
                avg_len = sum(len(v) for v in ser) / len(ser)
                avg_words = sum(len(v.split()) for v in ser) / len(ser)
                if avg_len >= 28.0 and avg_words >= 4.0:
                    text_cols.append(c)
            except Exception:  # noqa: BLE001
                continue
        if text_cols:
            flags["text_cols"] = text_cols[:3]
            flags["nlp_method"] = "tfidf"
            reasons.append(f"Detected free-text column(s) {', '.join(text_cols[:3])}; enabled --text-cols --nlp-method tfidf.")
        if img_cols:
            flags["image_cols"] = img_cols[:2]
            flags["transfer_learning"] = True
            flags["transfer_backend"] = "vision"
            reasons.append(f"Detected image-path column(s) {', '.join(img_cols[:2])}; enabled --image-cols --transfer-learning --transfer-backend vision.")

    # Out-of-core scale mode for > 200k rows
    if rows is not None and int(rows) > 200_000:
        flags["scale_mode"] = "chunked"
        flags["chunk_size"] = 50000
        reasons.append(f"Large dataset ({rows:,} rows > 200,000); enabled --scale-mode chunked --chunk-size 50000.")

    file_disp = str(path) if getattr(record, "is_local", False) else f"uploads/{stored_as}"
    return {
        "ok": True,
        "source_kind": "file",
        "dataset_kind": dataset_kind,
        "goal_mode": goal_mode,
        "flags": flags,
        "command": format_cli_command(flags, file_display=file_disp),
        "reasons": reasons,
    }
