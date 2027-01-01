"""Six Real Autonomous Specialist Agents for the ACDSO 24/7 Scientific Discovery Swarm.

Agents:
1. ``AstroHunterAgent`` — Continuously replenishes TESS/Kepler targets from NASA MAST /
   NASA Exoplanet Archive TAP across rotating TESS sectors (1..90) and executes transit
   searches via ``acdso.astro`` (or genuine NumPy/SciPy Box Least Squares on local curves).
2. ``AstroVetterAgent`` — Adversarial skeptic executing fail-closed 3-Gate transit vetting
   (``acdso.astro.TransitVettingRunner`` + odd/even, secondary eclipse, centroid checks),
   NASA Exoplanet Archive TAP novelty classification, and dual local+repo publishing.
3. ``MinervaHarvesterAgent`` — Discovers official MINERvA ME nu-mode playlists (1A-1P),
   enforces disk-space guards, runs bounded out-of-core XRootD/Docker subrun pulling via
   ``scripts/pull_minerva_phase2_data.py``, and dispatches subrun manifests.
4. ``MinervaPhysicistAgent`` — Executes real ``acdso.physics`` unfolding (Wiener-SVD + A_C
   vs D'Agostini), covariance/chi2 diagnostics, higher-resonance ``1.4 <= W_exp < 1.8 GeV``
   yields, passive nuclear Targets 1-5 ratios, and strict fail-closed blinding via
   ``BlindedCrossSectionGateRunner``.
5. ``LiteratureSynthesizerAgent`` — Queries live arXiv API (``hep-ex``/``nucl-ex`` +
   ``astro-ph.EP``), probes local Ollama with a strict 400ms timeout and dynamic runtime
   free-RAM/VRAM model sizing, generates triage/digests (with deterministic fallback),
   and publishes combined digests locally and to the repository.
6. ``SwarmSentinelAgent`` — Enforces the disk-space floor by evicting raw FITS of rejected
   stars (never touching promoted candidates or MINERvA matrices), reclaims stale crashed
   worker claims, and records system/disk health telemetry.
"""

from __future__ import annotations

import csv
import importlib
import inspect
import json
import math
import os
import re
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from acdso._subprocess import no_window_creationflags
from acdso.physics.covariance import compute_shape_only_covariance, correlated_chi2_summary
from acdso.physics.cross_section_gates import (
    BlindedCrossSectionGateRunner,
    BlindingViolationError,
)
from acdso.physics.targets import (
    MINERVA_TARGET_REGIONS,
    plastic_sideband_masks,
    subtract_plastic_sideband,
    target_region_mask,
)
from acdso.physics.unfolding import (
    MultiplicityGridSpec,
    unfold_dagostini,
    unfold_wiener_svd,
)
from acdso.swarm.blackboard import (
    DEFAULT_LOCAL_SWARM_ROOT,
    SwarmBlackboard,
    sanitize_clean_text,
    strict_json_dumps,
    utc_now_iso,
)
from acdso.swarm.llm_fusion import (
    FORBIDDEN_AUTONOMOUS_DIRECTIVES,
    FusionConfig,
    LocalLLMFusionEngine,
)
from acdso.swarm.publisher import (
    SwarmReportPublisher,
    datetime_compact_utc,
    resolve_default_repo_root,
)

# Real benchmark TESS exoplanet host stars seeded first on cold start
BENCHMARK_TESS_TARGETS: Tuple[Dict[str, Any], ...] = (
    {"tic_id": 261136679, "target_name": "Pi Mensae", "mission": "TESS", "sector": 1, "priority": 900},
    {"tic_id": 150428135, "target_name": "TOI-700", "mission": "TESS", "sector": 1, "priority": 890},
    {"tic_id": 441420236, "target_name": "AU Mic", "mission": "TESS", "sector": 1, "priority": 880},
    {"tic_id": 307210830, "target_name": "L 98-59", "mission": "TESS", "sector": 2, "priority": 870},
    {"tic_id": 413248763, "target_name": "GJ 357", "mission": "TESS", "sector": 8, "priority": 860},
    {"tic_id": 279741379, "target_name": "HD 21749", "mission": "TESS", "sector": 1, "priority": 850},
    {"tic_id": 181804752, "target_name": "LP 791-18", "mission": "TESS", "sector": 9, "priority": 840},
)

MINERVA_ME_NU_PLAYLISTS: Tuple[str, ...] = tuple(f"minervame1{ch}" for ch in "ABCDEFGHIJKLMNOP")
PASSIVE_TARGET_REGION_NAMES: Tuple[str, ...] = (
    "target_1_fe",
    "target_1_pb",
    "target_2_fe",
    "target_2_pb",
    "target_3_c",
    "target_3_fe",
    "target_3_pb",
    "target_4_pb",
    "target_5_fe",
    "target_5_pb",
)

DEFAULT_NASA_TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
DEFAULT_ARXIV_API_URL = "https://export.arxiv.org/api/query"
DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"

_PLAYLIST_NAME_RE = re.compile(r"(minervame1[A-Pa-p])", re.IGNORECASE)
_MODEL_PARAM_B_RE = re.compile(r":(\d+(?:\.\d+)?)b\b", re.IGNORECASE)
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


@dataclass
class SwarmAgentConfig:
    """Runtime configuration shared across the 6 autonomous specialist agents."""

    local_root: Path = DEFAULT_LOCAL_SWARM_ROOT
    repo_root: Optional[Path] = None
    min_free_disk_gb: float = 25.0
    tap_url: str = DEFAULT_NASA_TAP_URL
    arxiv_url: str = DEFAULT_ARXIV_API_URL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_probe_timeout_sec: float = 0.4
    http_timeout_sec: float = 15.0
    minerva_playlist_dirs: Tuple[Path, ...] = (
        Path(r"C:\dataset\minerva\catalog\tutorial_ref\playlists"),
    )
    minerva_opendata_root_dir: Path = Path(r"C:\dataset\minerva\opendata_root")
    minerva_channels_dir: Path = Path(r"C:\dataset\minerva\channels")
    minerva_flux_path: Path = Path(r"C:\dataset\minerva\flux\me_flux_constrained.csv")
    allow_remote_astro: bool = True
    allow_remote_minerva: bool = True
    astro_use_autoresearch_champion: bool = False
    enable_periodic_canary: bool = True
    canary_interval_sec: float = 1800.0
    canary_initial_delay_sec: float = 120.0
    enable_findings_sync: bool = True
    findings_sync_interval_sec: float = 900.0
    findings_sync_initial_delay_sec: float = 180.0
    allow_remote_arxiv: bool = True
    allow_ollama: bool = True
    max_astro_batch: int = 1
    astro_workers: int = 1
    astro_target_timeout_sec: float = 180.0
    max_minerva_batch: int = 1
    auto_publish_reports: bool = True
    console_progress: bool = False
    use_tqdm: bool = True
    fusion_tier: str = "fast_gpu"
    fusion_auto_post_directives: bool = True
    fusion_openai_base_url: Optional[str] = None
    fusion_openai_models: Tuple[str, ...] = ()
    fusion_parallel: bool = False

    def resolved_repo_root(self) -> Path:
        return self.repo_root.resolve() if self.repo_root is not None else resolve_default_repo_root()


_CONSOLE_LOCK = threading.Lock()
_ACTIVE_TQDM_BARS: int = 0
_TQDM_CLASS_CACHE: Optional[Any] = None
_TQDM_LOOKUP_DONE: bool = False


def _get_tqdm_class() -> Optional[Any]:
    """Lazily import ``tqdm.tqdm`` without requiring static stubs or hard-failing if absent."""
    global _TQDM_CLASS_CACHE, _TQDM_LOOKUP_DONE
    if not _TQDM_LOOKUP_DONE:
        try:
            tqdm_mod: Any = importlib.import_module("tqdm")
            _TQDM_CLASS_CACHE = getattr(tqdm_mod, "tqdm", None)
        except Exception:  # noqa: BLE001
            _TQDM_CLASS_CACHE = None
        _TQDM_LOOKUP_DONE = True
    return _TQDM_CLASS_CACHE


class SwarmProgressBar:
    """Thread-safe ``tqdm`` progress bar wrapper that coordinates cleanly with ``_console_log``."""

    def __init__(
        self,
        *,
        total: Optional[int],
        desc: str,
        unit: str = "item",
        enabled: bool = True,
        leave: Optional[bool] = None,
    ) -> None:
        self._total = total
        self._desc = sanitize_clean_text(desc)
        self._unit = sanitize_clean_text(unit)
        self._enabled = bool(enabled)
        self._leave_opt = leave
        self._bar: Optional[Any] = None
        self._closed: bool = False

    @property
    def active(self) -> bool:
        return self._bar is not None and not self._closed

    def __enter__(self) -> SwarmProgressBar:
        global _ACTIVE_TQDM_BARS
        if not self._enabled or sys.stderr is None or getattr(sys.stderr, "closed", False):
            return self
        tqdm_cls = _get_tqdm_class()
        if tqdm_cls is None:
            return self
        with _CONSOLE_LOCK:
            pos = _ACTIVE_TQDM_BARS
            leave_val = (pos == 0) if self._leave_opt is None else bool(self._leave_opt)
            self._bar = tqdm_cls(
                total=self._total,
                desc=self._desc,
                unit=self._unit,
                file=sys.stderr,
                dynamic_ncols=True,
                position=pos,
                leave=leave_val,
                mininterval=0.25,
                disable=False,
            )
            _ACTIVE_TQDM_BARS += 1
        return self

    def update(self, n: int = 1) -> None:
        if self._bar is None or self._closed:
            return
        with _CONSOLE_LOCK:
            if self._bar is not None and not self._closed:
                self._bar.update(int(n))

    def set_postfix_str(self, text: str, *, refresh: bool = True) -> None:
        if self._bar is None or self._closed:
            return
        clean = sanitize_clean_text(text)
        with _CONSOLE_LOCK:
            if self._bar is not None and not self._closed:
                self._bar.set_postfix_str(clean, refresh=bool(refresh))

    def refresh(self) -> None:
        if self._bar is None or self._closed:
            return
        with _CONSOLE_LOCK:
            if self._bar is not None and not self._closed:
                self._bar.refresh()

    def close(self) -> None:
        global _ACTIVE_TQDM_BARS
        with _CONSOLE_LOCK:
            if self._bar is not None and not self._closed:
                try:
                    self._bar.close()
                finally:
                    self._closed = True
                    self._bar = None
                    _ACTIVE_TQDM_BARS = max(0, _ACTIVE_TQDM_BARS - 1)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _console_log(enabled: bool, message: str) -> None:
    """Emit a flushed, thread-safe timestamped status line to stderr without breaking tqdm bars."""
    if not enabled or sys.stderr is None or getattr(sys.stderr, "closed", False):
        return
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {sanitize_clean_text(message)}"
    with _CONSOLE_LOCK:
        try:
            if _ACTIVE_TQDM_BARS > 0:
                tqdm_cls = _get_tqdm_class()
                if tqdm_cls is not None and hasattr(tqdm_cls, "write"):
                    tqdm_cls.write(line, file=sys.stderr)
                    sys.stderr.flush()
                    return
            sys.stderr.write(f"{line}\n")
            sys.stderr.flush()
        except (OSError, ValueError):
            pass


def _extract_attr_or_key(obj: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(obj, Mapping) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            return getattr(obj, name)
    return default


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return default
    return fval if math.isfinite(fval) else default


def _free_disk_gb(path: Path) -> float:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return float(usage.free) / (1024.0**3)


def _call_with_accepted_kwargs(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Call ``fn(*args, **kwargs)``, dropping unsupported kwargs when ``fn`` lacks ``**kwargs``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _extract_anatuple_pot(info: Mapping[str, Any]) -> float:
    """Extract POT_Used from ``inspect_minerva_anatuple`` (nested ``meta_tree`` or flat keys)."""
    meta_tree = info.get("meta_tree")
    if isinstance(meta_tree, Mapping):
        for key in ("POT_Used", "pot_used", "POT_Total", "pot_total"):
            val = _safe_float(meta_tree.get(key))
            if val is not None and val > 0.0:
                return val
    for key in ("pot_used", "POT_Used", "pot_total", "POT_Total"):
        val = _safe_float(info.get(key))
        if val is not None and val > 0.0:
            return val
    return 0.0


def load_lightcurve_fits(
    path: Path,
) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], Optional[np.ndarray[Any, Any]]]:
    """Load a real TESS/Kepler FITS lightcurve via ``acdso.physics.io.load_fits_table``."""
    phys_io = importlib.import_module("acdso.physics.io")
    df = phys_io.load_fits_table(path)
    cols = {str(c).lower(): str(c) for c in df.columns}
    t_col = next((cols[k] for k in ("time", "time_btjd", "btjd", "bjd") if k in cols), None)
    f_col = next((cols[k] for k in ("pdcsap_flux", "sap_flux", "flux") if k in cols), None)
    c_col = next((cols[k] for k in ("mom_centr1", "centroid", "centroid_offset") if k in cols), None)
    if t_col is None or f_col is None:
        raise ValueError(
            f"FITS lightcurve '{path}' missing required TIME/FLUX columns (found {list(df.columns)})."
        )
    t_arr = np.asarray(df[t_col].to_numpy(), dtype=np.float64)
    f_arr = np.asarray(df[f_col].to_numpy(), dtype=np.float64)
    c_arr = np.asarray(df[c_col].to_numpy(), dtype=np.float64) if c_col is not None else None
    return t_arr, f_arr, c_arr


# ---------------------------------------------------------------------------
# NASA Exoplanet Archive TAP, Lightcurve BLS & Adversarial Transit Vetting
# ---------------------------------------------------------------------------


def _get_ssl_context() -> ssl.SSLContext:
    """Return a strict TLS context, preferring ``certifi`` CA bundle when installed."""
    try:
        certifi_mod: Any = importlib.import_module("certifi")
        cafile = certifi_mod.where()
        if cafile:
            return ssl.create_default_context(cafile=str(cafile))
    except Exception:  # noqa: BLE001
        pass
    return ssl.create_default_context()


def query_nasa_exoplanet_tap(
    adql_query: str,
    *,
    tap_url: str = DEFAULT_NASA_TAP_URL,
    timeout_sec: float = 15.0,
) -> List[Dict[str, Any]]:
    """Execute a real ADQL query against the NASA Exoplanet Archive TAP service."""
    params = urllib.parse.urlencode({"query": adql_query.strip(), "format": "json"})
    sep = "&" if "?" in tap_url else "?"
    full_url = f"{tap_url}{sep}{params}"
    req = urllib.request.Request(
        full_url,
        headers={"User-Agent": "ACDSO-24x7-Discovery-Swarm/2.1", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=float(timeout_sec), context=_get_ssl_context()) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return [{str(k): v for k, v in item.items()} for item in parsed if isinstance(item, Mapping)]
    if isinstance(parsed, Mapping) and isinstance(parsed.get("data"), list):
        return [{str(k): v for k, v in item.items()} for item in parsed["data"] if isinstance(item, Mapping)]
    return []


def classify_exofop_novelty(
    tic_id: int,
    period_days: Optional[float] = None,
    *,
    tap_url: str = DEFAULT_NASA_TAP_URL,
    timeout_sec: float = 10.0,
) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """Query NASA Exoplanet Archive ``pscomppars`` & ``toi`` tables to classify candidate novelty.

    Never claims ``NOVEL_CANDIDATE`` when TAP cannot be reached (returns
    ``TAP_UNREACHABLE_UNVERIFIED`` instead).
    """
    tid = int(tic_id)
    details: Dict[str, Any] = {"tic_id": tid, "tap_url": tap_url}
    try:
        confirmed_rows = query_nasa_exoplanet_tap(
            f"SELECT pl_name, pl_orbper, tic_id FROM pscomppars WHERE tic_id = 'TIC {tid}'",
            tap_url=tap_url,
            timeout_sec=timeout_sec,
        )
        toi_rows = query_nasa_exoplanet_tap(
            f"SELECT toi, pl_orbper, tfopwg_disp, tid FROM toi WHERE tid = {tid}",
            tap_url=tap_url,
            timeout_sec=timeout_sec,
        )
    except Exception as exc:  # noqa: BLE001
        details["error"] = sanitize_clean_text(str(exc))
        return "TAP_UNREACHABLE_UNVERIFIED", None, details

    details["confirmed_matches"] = confirmed_rows[:10]
    details["toi_matches"] = toi_rows[:10]

    def _period_matches(row_period: Any) -> bool:
        if period_days is None or period_days <= 0.0:
            return True
        rp = _safe_float(row_period)
        if rp is None or rp <= 0.0:
            return True
        rel = abs(rp - period_days) / max(rp, period_days)
        # Also catch 2x or 0.5x period aliases
        rel_half = abs(rp - 0.5 * period_days) / max(rp, 0.5 * period_days)
        rel_double = abs(rp - 2.0 * period_days) / max(rp, 2.0 * period_days)
        return min(rel, rel_half, rel_double) <= 0.05

    for row in confirmed_rows:
        if _period_matches(row.get("pl_orbper")):
            match_name = str(row.get("pl_name") or f"TIC {tid}")
            return "KNOWN_CONFIRMED", match_name, details

    for row in toi_rows:
        if _period_matches(row.get("pl_orbper")):
            match_name = f"TOI-{row.get('toi')}" if row.get("toi") is not None else f"TIC {tid}"
            return "KNOWN_TOI", match_name, details

    if confirmed_rows:
        host = str(confirmed_rows[0].get("pl_name") or f"TIC {tid}")
        details["additional_signal_in_known_system"] = True
        return "NOVEL_CANDIDATE", f"additional_period_around_{host}", details

    return "NOVEL_CANDIDATE", None, details


def load_lightcurve_csv(path: Path) -> Tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], Optional[np.ndarray[Any, Any]]]:
    """Load a real 2- or 3-column lightcurve CSV (``time``, ``flux``, optional ``centroid``)."""
    times: List[float] = []
    fluxes: List[float] = []
    centroids: List[float] = []
    has_centroid = False
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            t_raw = row.get("time") or row.get("time_btjd") or row.get("btjd") or row.get("bjd")
            f_raw = row.get("flux") or row.get("pdcsap_flux") or row.get("sap_flux")
            c_raw = row.get("centroid") or row.get("centroid_offset") or row.get("mom_centr1")
            tv = _safe_float(t_raw)
            fv = _safe_float(f_raw)
            if tv is None or fv is None:
                continue
            times.append(tv)
            fluxes.append(fv)
            cv = _safe_float(c_raw)
            if cv is not None:
                has_centroid = True
                centroids.append(cv)
            else:
                centroids.append(math.nan)
    t_arr = np.asarray(times, dtype=np.float64)
    f_arr = np.asarray(fluxes, dtype=np.float64)
    c_arr = np.asarray(centroids, dtype=np.float64) if has_centroid else None
    return t_arr, f_arr, c_arr


def run_stdlib_bls_search(
    time_btjd: np.ndarray[Any, Any],
    flux: np.ndarray[Any, Any],
    *,
    centroid: Optional[np.ndarray[Any, Any]] = None,
    min_period_days: float = 0.5,
    max_period_days: float = 15.0,
    n_periods: int = 1200,
    durations_days: Sequence[float] = (0.04, 0.08, 0.12, 0.18),
) -> Dict[str, Any]:
    """Genuine Box Least Squares (BLS) transit search + odd/even/secondary/centroid diagnostics."""
    mask = np.isfinite(time_btjd) & np.isfinite(flux) & (flux > 0.0)
    t = np.asarray(time_btjd[mask], dtype=np.float64)
    f = np.asarray(flux[mask], dtype=np.float64)
    c = np.asarray(centroid[mask], dtype=np.float64) if centroid is not None else None

    if t.size < 30:
        raise ValueError(f"Insufficient valid cadence points for BLS search: {t.size}")

    order = np.argsort(t)
    t = t[order]
    f = f[order]
    if c is not None:
        c = c[order]

    # Robust baseline normalization (median)
    med_flux = float(np.median(f))
    if med_flux <= 0.0 or not math.isfinite(med_flux):
        raise ValueError("Non-positive median flux in lightcurve.")
    f_norm = f / med_flux
    y = 1.0 - f_norm  # positive dip depth
    baseline_days = float(t[-1] - t[0])
    mad = float(np.median(np.abs(f_norm - np.median(f_norm))))
    sigma_point = max(1.4826 * mad, float(np.std(f_norm)) * 0.25, 1e-6)

    p_lo = max(0.25, float(min_period_days))
    p_hi = min(float(max_period_days), max(p_lo + 0.1, baseline_days / 2.2))
    # Uniform frequency spacing guarantees phase coherence across the full baseline
    f_lo = 1.0 / p_hi
    f_hi = 1.0 / p_lo
    n_grid = max(800, int(n_periods))
    freqs = np.linspace(f_lo, f_hi, n_grid, dtype=np.float64)
    periods = 1.0 / freqs

    t_mid = float(0.5 * (t[0] + t[-1]))

    def _eval_period(period_val: float) -> Tuple[float, float, float, float]:
        phase = np.mod(t - t_mid, period_val)
        p_snr = -1.0
        p_t0 = t_mid
        p_dur = float(durations_days[0])
        p_dep = 0.0
        for dur in durations_days:
            if dur >= 0.35 * period_val:
                continue
            n_bins = max(16, min(200, int(round(period_val / max(dur * 0.5, 0.01)))))
            bin_idx = np.clip((phase / period_val * n_bins).astype(np.int64), 0, n_bins - 1)
            counts = np.bincount(bin_idx, minlength=n_bins).astype(np.float64)
            sums = np.bincount(bin_idx, weights=y, minlength=n_bins).astype(np.float64)
            width_bins = max(1, int(round(dur / period_val * n_bins)))
            if width_bins >= n_bins:
                continue
            c_ext = np.concatenate((counts, counts[: width_bins - 1]))
            s_ext = np.concatenate((sums, sums[: width_bins - 1]))
            zero_pad = np.zeros(1, dtype=np.float64)
            c_cs = np.concatenate((zero_pad, np.cumsum(c_ext)))
            s_cs = np.concatenate((zero_pad, np.cumsum(s_ext)))
            win_n = c_cs[width_bins : width_bins + n_bins] - c_cs[:n_bins]
            win_s = s_cs[width_bins : width_bins + n_bins] - s_cs[:n_bins]
            valid = win_n >= 3.0
            if not bool(np.any(valid)):
                continue
            depths = np.where(valid, win_s / np.where(valid, win_n, 1.0), 0.0)
            snrs = np.where(valid & (depths > 0.0), depths * np.sqrt(np.maximum(win_n, 1.0)) / sigma_point, 0.0)
            b_max = int(np.argmax(snrs))
            snr_val = float(snrs[b_max])
            if snr_val > p_snr:
                p_snr = snr_val
                center_phase = ((float(b_max) + 0.5 * float(width_bins)) / float(n_bins)) * period_val
                p_t0 = t_mid + (center_phase % period_val)
                p_dur = float(dur)
                p_dep = float(depths[b_max])
        return p_snr, p_t0, p_dur, p_dep

    powers = np.zeros(periods.size, dtype=np.float64)
    best_snr = -1.0
    best_period = float(periods[0])
    best_t0 = t_mid
    best_duration = float(durations_days[0])
    best_depth = 0.0

    for idx, period in enumerate(periods):
        snr_val, cand_t0, cand_dur, cand_dep = _eval_period(float(period))
        powers[idx] = max(0.0, snr_val)
        if snr_val > best_snr:
            best_snr = snr_val
            best_period = float(period)
            best_t0 = cand_t0
            best_duration = cand_dur
            best_depth = cand_dep

    # Local fine frequency zoom around top 3 coarse peaks for high-precision P & t0 recovery
    df = (f_hi - f_lo) / float(max(1, n_grid - 1))
    top_indices = np.argsort(powers)[-3:]
    for peak_idx in top_indices:
        f_center = float(freqs[int(peak_idx)])
        fine_freqs = np.linspace(max(f_lo, f_center - 2.0 * df), min(f_hi, f_center + 2.0 * df), 61, dtype=np.float64)
        for ff in fine_freqs:
            p_cand = float(1.0 / ff)
            snr_val, cand_t0, cand_dur, cand_dep = _eval_period(p_cand)
            if snr_val > best_snr:
                best_snr = snr_val
                best_period = p_cand
                best_t0 = cand_t0
                best_duration = cand_dur
                best_depth = cand_dep

    # Anchor best_t0 to first transit >= t[0], then refine t0 locally to remove bin-edge quantization
    k_shift = math.floor((best_t0 - float(t[0])) / best_period)
    best_t0 = best_t0 - k_shift * best_period
    t0_half_span = min(0.5 * best_duration, 0.5 * best_period)
    best_ref_snr = -1.0
    refined_t0 = best_t0
    for delta_t0 in np.linspace(-t0_half_span, t0_half_span, 21, dtype=np.float64):
        cand_t0_val = best_t0 + float(delta_t0)
        cand_cycles = np.round((t - cand_t0_val) / best_period).astype(np.int64)
        cand_in = np.abs(t - (cand_t0_val + cand_cycles * best_period)) <= (0.5 * best_duration)
        n_cand = int(np.sum(cand_in))
        if n_cand >= 3:
            cand_dep_val = float(np.mean(y[cand_in]))
            cand_snr_val = cand_dep_val * math.sqrt(float(n_cand)) / sigma_point
            if cand_snr_val > best_ref_snr:
                best_ref_snr = cand_snr_val
                refined_t0 = cand_t0_val
    best_t0 = refined_t0 - math.floor((refined_t0 - float(t[0])) / best_period) * best_period

    # Signal Detection Efficiency (SDE) of best peak over periodogram background
    p_med = float(np.median(powers))
    p_std = float(np.std(powers))
    sde = float((best_snr - p_med) / max(p_std, 1e-6)) if best_snr > 0.0 else 0.0

    # Refine in-transit, odd/even, secondary eclipse, and centroid diagnostics
    cycles = np.round((t - best_t0) / best_period).astype(np.int64)
    dt_transit = np.abs(t - (best_t0 + cycles * best_period))
    in_transit = dt_transit <= (0.5 * best_duration)
    out_of_transit = dt_transit > (1.25 * best_duration)

    oot_flux = f_norm[out_of_transit] if int(np.sum(out_of_transit)) >= 10 else f_norm
    oot_baseline = float(np.median(oot_flux))
    oot_sigma = max(1.4826 * float(np.median(np.abs(oot_flux - oot_baseline))), 1e-6)

    in_depths = oot_baseline - f_norm[in_transit]
    n_in = int(in_depths.size)
    refined_depth = float(np.mean(in_depths)) if n_in > 0 else float(best_depth)
    refined_snr = (
        float(refined_depth * math.sqrt(float(n_in)) / oot_sigma) if n_in > 0 and refined_depth > 0.0 else 0.0
    )

    unique_cycles = np.unique(cycles[in_transit])
    n_transits = int(unique_cycles.size)

    # Odd vs even transit depth test
    odd_mask = in_transit & ((cycles % 2) != 0)
    even_mask = in_transit & ((cycles % 2) == 0)
    if int(np.sum(odd_mask)) >= 2 and int(np.sum(even_mask)) >= 2:
        d_odd = float(np.mean(oot_baseline - f_norm[odd_mask]))
        d_even = float(np.mean(oot_baseline - f_norm[even_mask]))
        se_odd = oot_sigma / math.sqrt(float(np.sum(odd_mask)))
        se_even = oot_sigma / math.sqrt(float(np.sum(even_mask)))
        odd_even_sigma = abs(d_odd - d_even) / max(math.hypot(se_odd, se_even), 1e-9)
    else:
        odd_even_sigma = 99.0  # fail-closed when odd/even cannot be compared

    # Secondary eclipse test at phase 0.5
    sec_cycles = np.round((t - (best_t0 + 0.5 * best_period)) / best_period).astype(np.int64)
    in_sec = np.abs(t - (best_t0 + (sec_cycles + 0.5) * best_period)) <= (0.5 * best_duration)
    if int(np.sum(in_sec)) >= 2:
        sec_depth = float(np.mean(oot_baseline - f_norm[in_sec]))
        secondary_snr = max(0.0, sec_depth * math.sqrt(float(np.sum(in_sec))) / oot_sigma)
    else:
        secondary_snr = 0.0

    # Centroid shift diagnostic (in-transit vs out-of-transit photocenter shift)
    centroid_sigma: Optional[float] = None
    if c is not None:
        c_in = c[in_transit & np.isfinite(c)]
        c_oot = c[out_of_transit & np.isfinite(c)]
        if c_in.size >= 3 and c_oot.size >= 10:
            c_std = max(float(np.std(c_oot)), 1e-6)
            se_c = c_std * math.sqrt((1.0 / float(c_in.size)) + (1.0 / float(c_oot.size)))
            centroid_sigma = abs(float(np.mean(c_in)) - float(np.mean(c_oot))) / max(se_c, 1e-9)

    return {
        "period_days": best_period,
        "t0_btjd": best_t0,
        "duration_days": best_duration,
        "depth_ppm": refined_depth * 1e6,
        "snr": refined_snr,
        "spn": refined_snr,
        "sde": sde,
        "n_transits": n_transits,
        "n_in_transit_points": n_in,
        "odd_even_sigma": float(odd_even_sigma),
        "secondary_snr": float(secondary_snr),
        "centroid_sigma": centroid_sigma,
        "baseline_days": baseline_days,
        "n_points": int(t.size),
        "sigma_oot_ppm": oot_sigma * 1e6,
    }


def vet_transit_candidate_fail_closed(candidate_packet: Mapping[str, Any]) -> Dict[str, Any]:
    """Fail-closed 3-Gate adversarial transit vetting (Gates 0, 1, 2)."""
    # Delegate to acdso.astro.TransitVettingRunner when merged & available
    try:
        astro_mod = importlib.import_module("acdso.astro")
        runner_cls = getattr(astro_mod, "TransitVettingRunner", None)
        if runner_cls is not None and candidate_packet.get("lightcurve_object") is not None:
            runner = runner_cls()
            vet_fn = getattr(runner, "vet", None) or getattr(runner, "run", None)
            if callable(vet_fn):
                res = vet_fn(candidate_packet["lightcurve_object"], candidate_packet)
                g0 = bool(_extract_attr_or_key(res, "gate0_pass", default=False))
                g1 = bool(_extract_attr_or_key(res, "gate1_pass", default=False))
                g2 = bool(_extract_attr_or_key(res, "gate2_pass", default=False))
                return {
                    "engine": "acdso.astro.TransitVettingRunner",
                    "gate0_pass": g0,
                    "gate1_pass": g1,
                    "gate2_pass": g2,
                    "promoted": bool(g0 and g1 and g2),
                    "failure_reasons": list(_extract_attr_or_key(res, "failure_reasons", default=[])),
                    "raw_result": res if isinstance(res, Mapping) else str(res),
                }
    except Exception:
        pass

    period = _safe_float(candidate_packet.get("period_days"))
    duration = _safe_float(candidate_packet.get("duration_days"))
    depth_ppm = _safe_float(candidate_packet.get("depth_ppm"))
    snr = _safe_float(candidate_packet.get("snr"))
    sde = _safe_float(candidate_packet.get("sde"))
    n_transits_raw = candidate_packet.get("n_transits")
    n_transits = int(n_transits_raw) if n_transits_raw is not None else 0
    odd_even_sigma = _safe_float(candidate_packet.get("odd_even_sigma"))
    secondary_snr = _safe_float(candidate_packet.get("secondary_snr"))
    secondary_depth_ppm = _safe_float(candidate_packet.get("secondary_depth_ppm"))
    centroid_sigma = _safe_float(candidate_packet.get("centroid_sigma"))
    tpf_centroid_sigma = _safe_float(candidate_packet.get("tpf_centroid_sigma"))
    stellar_radius_rsun = _safe_float(candidate_packet.get("stellar_radius_rsun"))
    gaia_ruwe = _safe_float(candidate_packet.get("gaia_ruwe"))
    v_shape_ratio = _safe_float(candidate_packet.get("v_shape_ratio"))
    implied_rp_rjup = _safe_float(candidate_packet.get("implied_rp_rjup"))
    giant_eb_flag = bool(candidate_packet.get("giant_companion_eb_flag", False))
    grazing_v_flag = bool(candidate_packet.get("grazing_v_shape_flag", False))
    sinusoidal_flag = bool(candidate_packet.get("sinusoidal_ellipsoidal_flag", False))
    eccentric_sec_flag = bool(candidate_packet.get("eccentric_secondary_flag", False))
    tpf_off_target_flag = bool(candidate_packet.get("tpf_off_target_centroid_flag", False))
    single_sec_fail = bool(candidate_packet.get("single_sector_non_persistent", False))
    single_transit_dom_flag = bool(candidate_packet.get("single_transit_dominance_flag", False))
    md_artifact_flag = bool(candidate_packet.get("momentum_dump_artifact_flag", False))
    oos_non_persistent_flag = bool(candidate_packet.get("non_persistent_oos_flag", False))
    deep_vetting_enabled = bool(candidate_packet.get("deep_vetting_enabled", False))
    gate2_inj_passed = candidate_packet.get("gate2_injection_passed")
    external_cat_status = str(candidate_packet.get("external_catalog_status") or "")

    reasons: List[str] = []

    # Gate 0: Signal significance, minimum transit count & physical planetary depth/duration
    # Cap depth at 50,000 ppm (5%): deeper dips on solar/K/M dwarfs imply stellar companions (EBs).
    g0_checks: List[Tuple[bool, str]] = [
        (period is not None and period > 0.2, "invalid_period"),
        (
            duration is not None and period is not None and 0.01 <= duration <= 0.25 * period,
            "unphysical_transit_duration",
        ),
        (depth_ppm is not None and 50.0 <= depth_ppm <= 50000.0, "depth_outside_planetary_bounds"),
        (snr is not None and snr >= 7.1, "snr_below_threshold_7.1"),
        (sde is not None and sde >= 6.5, "sde_below_threshold_6.5"),
        (n_transits >= 3, "fewer_than_3_transits"),
    ]
    gate0_pass = True
    for ok, tag in g0_checks:
        if not ok:
            gate0_pass = False
            reasons.append(f"gate0:{tag}")

    # Gate 1: Adversarial Eclipsing-Binary & Stellar Variability Rejection
    gate1_pass = True
    if odd_even_sigma is None or odd_even_sigma >= 3.0:
        gate1_pass = False
        reasons.append("gate1:odd_even_depth_mismatch")
    sec_depth_ratio_significant = True
    if secondary_depth_ppm is not None and depth_ppm is not None and depth_ppm > 0.0:
        sec_depth_ratio_significant = (secondary_depth_ppm / depth_ppm) >= 0.15
    if secondary_snr is None or (secondary_snr >= 3.5 and sec_depth_ratio_significant):
        gate1_pass = False
        reasons.append("gate1:secondary_eclipse_detected")
    if eccentric_sec_flag:
        gate1_pass = False
        reasons.append("gate1:eccentric_secondary_eclipse_detected")
    if grazing_v_flag or (v_shape_ratio is not None and v_shape_ratio > 0.85):
        gate1_pass = False
        reasons.append("gate1:v_shaped_grazing_eb")
    if giant_eb_flag or (implied_rp_rjup is not None and implied_rp_rjup > 2.2):
        gate1_pass = False
        reasons.append("gate1:giant_companion_radius_gt_2.2_rjup")
    if depth_ppm is not None and depth_ppm > 30000.0 and stellar_radius_rsun is None:
        gate1_pass = False
        reasons.append("gate1:deep_transit_unverified_stellar_radius")
    if gaia_ruwe is not None and gaia_ruwe > 2.5:
        gate1_pass = False
        reasons.append("gate1:gaia_ruwe_astrometric_binary")
    if sinusoidal_flag:
        gate1_pass = False
        reasons.append("gate1:sinusoidal_ellipsoidal_modulation")
    if single_sec_fail:
        gate1_pass = False
        reasons.append("gate1:single_sector_non_persistent")
    if single_transit_dom_flag:
        gate1_pass = False
        reasons.append("gate1:single_transit_outlier_dominance")
    if md_artifact_flag:
        gate1_pass = False
        reasons.append("gate1:momentum_dump_coincident_artifact")
    if oos_non_persistent_flag:
        gate1_pass = False
        reasons.append("gate1:non_persistent_out_of_sample_sectors")
    if external_cat_status == "KNOWN_EB_OR_FP":
        gate1_pass = False
        reasons.append("gate1:known_catalog_eb_or_fp")

    # Gate 2: Centroid shift (LC + TPF diff-image) & real-LC injection-recovery closure (strictly fail-closed)
    gate2_pass = True
    if centroid_sigma is None:
        gate2_pass = False
        reasons.append("gate2:centroid_vetting_missing")
    elif centroid_sigma >= 3.0:
        gate2_pass = False
        reasons.append("gate2:centroid_shift_exceeds_3sigma")
    if tpf_off_target_flag or (tpf_centroid_sigma is not None and tpf_centroid_sigma >= 3.0):
        gate2_pass = False
        reasons.append("gate2:tpf_difference_image_off_target_neb")
    elif deep_vetting_enabled and tpf_centroid_sigma is None:
        gate2_pass = False
        reasons.append("gate2:tpf_difference_image_missing")
    if gate2_inj_passed is False:
        gate2_pass = False
        reasons.append("gate2:injection_recovery_closure_failed")
    elif deep_vetting_enabled and gate2_inj_passed is not True:
        gate2_pass = False
        reasons.append("gate2:injection_recovery_missing")

    # Formal Lean 4 independent gatekeeper cross-check (compiled acdso_astro_cert binary when
    # available on host, or bit-exact integer mirror fallback when offline / OS policy-blocked)
    from acdso.formal.astro_cert import verify_astro_candidate_lean

    lean_cert = verify_astro_candidate_lean(
        candidate_packet,
        auto_provision=False,
        allow_fallback=True,
    )
    lean_g0 = bool(lean_cert.get("gate0_pass"))
    lean_g1 = bool(lean_cert.get("gate1_pass"))
    lean_g2 = bool(lean_cert.get("gate2_pass"))
    lean_prom = bool(lean_cert.get("promoted"))
    for lr in lean_cert.get("failure_reasons") or []:
        lrs = str(lr)
        if lrs not in reasons:
            reasons.append(lrs)

    eff_g0 = bool(gate0_pass and lean_g0)
    eff_g1 = bool(gate1_pass and lean_g1)
    eff_g2 = bool(gate2_pass and lean_g2)
    eff_promoted = bool(eff_g0 and eff_g1 and eff_g2 and lean_prom)

    return {
        "engine": "acdso.swarm.fail_closed_vetter",
        "gate0_pass": eff_g0,
        "gate1_pass": eff_g1,
        "gate2_pass": eff_g2,
        "promoted": eff_promoted,
        "failure_reasons": reasons,
        "lean_formal_certificate": lean_cert,
    }


_GATE2_MISSING_SKIPPABLE_TAGS = frozenset(
    {
        "gate2:tpf_difference_image_missing",
        "gate2:injection_recovery_missing",
    }
)


def format_rejection_reasons_for_display(
    failure_reasons: Sequence[str],
    *,
    gate0_pass: bool,
    gate1_pass: bool,
    tpf_skipped_pre_gate_failed: bool = False,
) -> List[str]:
    """Format rejection reasons for logs/UI while preserving raw fail-closed tags unchanged.

    When a target already failed Gate 0 or Gate 1 and expensive pixel-level Gate 2
    (TPF difference imaging + injection-recovery) was intentionally short-circuited,
    collapse secondary ``*_missing`` Gate 2 tags into ``gate2:skipped_after_gate0_1_fail``
    placed after the fatal Gate 0 / Gate 1 / measured Gate 2 reasons.
    When a target PASSED both Gate 0 and Gate 1, preserve ``*_missing`` tags verbatim so
    genuine missing-TPF / missing-Gate-2 survivors are never masked.
    """
    raw = [str(r) for r in failure_reasons if str(r).strip()]
    if gate0_pass and gate1_pass:
        return raw

    short_circuited = bool(tpf_skipped_pre_gate_failed) or (not gate0_pass or not gate1_pass)
    if not short_circuited:
        return raw

    primary: List[str] = []
    saw_skipped_g2 = False
    for tag in raw:
        if tag in _GATE2_MISSING_SKIPPABLE_TAGS:
            saw_skipped_g2 = True
            continue
        if tag not in primary:
            primary.append(tag)
    if saw_skipped_g2:
        primary.append("gate2:skipped_after_gate0_1_fail")
    return primary


# ---------------------------------------------------------------------------
# arXiv Atom API & Ollama 400ms Probe + Dynamic Free-Memory Model Sizing
# ---------------------------------------------------------------------------


def fetch_arxiv_feed(
    search_query: str,
    *,
    arxiv_url: str = DEFAULT_ARXIV_API_URL,
    max_results: int = 10,
    timeout_sec: float = 15.0,
) -> List[Dict[str, Any]]:
    """Query the live arXiv Atom API and parse real paper metadata."""
    params = urllib.parse.urlencode(
        {
            "search_query": search_query,
            "start": 0,
            "max_results": max(1, min(50, int(max_results))),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    sep = "&" if "?" in arxiv_url else "?"
    url = f"{arxiv_url}{sep}{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "ACDSO-24x7-Discovery-Swarm/2.1"})
    with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)

    papers: List[Dict[str, Any]] = []
    for entry in root.findall("atom:entry", _ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=_ATOM_NS) or "").strip()
        arxiv_id = raw_id.rsplit("/", 1)[-1] if "/" in raw_id else raw_id
        title = " ".join((entry.findtext("atom:title", default="", namespaces=_ATOM_NS) or "").split())
        summary = " ".join((entry.findtext("atom:summary", default="", namespaces=_ATOM_NS) or "").split())
        published = (entry.findtext("atom:published", default="", namespaces=_ATOM_NS) or "").strip()
        authors_list = [
            " ".join((a.findtext("atom:name", default="", namespaces=_ATOM_NS) or "").split())
            for a in entry.findall("atom:author", _ATOM_NS)
        ]
        prim_cat = entry.find("arxiv:primary_category", _ATOM_NS)
        category = str(prim_cat.attrib.get("term", "")) if prim_cat is not None else ""
        if not category:
            cat_el = entry.find("atom:category", _ATOM_NS)
            category = str(cat_el.attrib.get("term", "")) if cat_el is not None else ""
        if arxiv_id and title:
            papers.append(
                {
                    "arxiv_id": sanitize_clean_text(arxiv_id),
                    "title": sanitize_clean_text(title),
                    "authors": sanitize_clean_text(", ".join(authors_list[:8])),
                    "category": sanitize_clean_text(category),
                    "published": sanitize_clean_text(published),
                    "summary": sanitize_clean_text(summary[:1500]),
                }
            )
    return papers


def measure_runtime_free_memory() -> Tuple[float, float]:
    """Measure runtime FREE/available system RAM (GB) and GPU VRAM (MB). Never uses total RAM."""
    free_ram_gb = 4.0
    try:
        psutil_mod = importlib.import_module("psutil")
        vm = psutil_mod.virtual_memory()
        free_ram_gb = float(vm.available) / (1024.0**3)
    except Exception:
        pass

    free_vram_mb = 0.0
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1.5,
                creationflags=no_window_creationflags(),
            )
            if proc.returncode == 0:
                vals: List[float] = []
                for ln in proc.stdout.splitlines():
                    parsed = _safe_float(ln.strip())
                    if parsed is not None and parsed >= 0.0:
                        vals.append(parsed)
                if vals:
                    free_vram_mb = max(vals)
        except Exception:
            pass
    return free_ram_gb, free_vram_mb


def select_ollama_model_by_free_memory(
    installed_models: Sequence[str],
    *,
    free_ram_gb: float,
    free_vram_mb: float,
) -> Optional[str]:
    """Select the best installed local Ollama model strictly from runtime free RAM/VRAM."""
    if not installed_models:
        return None
    # Exact sizing ladder per computer_use_and_ollama_resilience.md (no -coder suffixes)
    if free_ram_gb >= 48.0 or free_vram_mb >= 24576.0:
        preference: Tuple[str, ...] = ("qwen2.5:32b", "qwen2.5:14b", "qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b")
        max_params_b = 32.0
    elif free_ram_gb >= 24.0 or free_vram_mb >= 14336.0:
        preference = ("qwen2.5:14b", "qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b")
        max_params_b = 14.0
    elif free_ram_gb >= 12.0 or free_vram_mb >= 4608.0:
        preference = ("qwen2.5:7b", "qwen2.5:3b", "qwen2.5:1.5b")
        max_params_b = 7.0
    elif free_ram_gb >= 6.0 or free_vram_mb >= 2048.0:
        preference = ("qwen2.5:3b", "qwen2.5:1.5b")
        max_params_b = 3.0
    else:
        preference = ("qwen2.5:1.5b",)
        max_params_b = 2.0

    installed_clean = [str(m).strip() for m in installed_models if str(m).strip()]
    lower_map = {m.lower(): m for m in installed_clean}
    for pref in preference:
        if pref in lower_map:
            return lower_map[pref]
    # Fallback to any non-embedding installed model whose parameter size fits runtime free memory
    for m in installed_clean:
        ml = m.lower()
        if "embed" in ml or "rerank" in ml or "-coder" in ml:
            continue
        size_match = _MODEL_PARAM_B_RE.search(ml)
        if size_match is not None:
            try:
                if float(size_match.group(1)) > max_params_b:
                    continue
            except ValueError:
                pass
        return m
    return None


def probe_ollama_models(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout_sec: float = 0.4,
) -> Dict[str, Any]:
    """Probe local Ollama ``/api/tags`` with a strict 400ms timeout."""
    t0 = time.monotonic()
    effective_timeout = min(0.4, max(0.05, float(timeout_sec)))
    url = base_url.rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models = [
            str(m["name"])
            for m in payload.get("models", [])
            if isinstance(m, Mapping) and m.get("name")
        ]
        return {
            "reachable": True,
            "models": models,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "models": [],
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": sanitize_clean_text(str(exc)),
        }


def _generate_ollama_summary(
    base_url: str,
    model: str,
    prompt: str,
    *,
    timeout_sec: float = 20.0,
) -> Optional[str]:
    url = base_url.rstrip("/") + "/api/generate"
    body = strict_json_dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout_sec)) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        text = str(data.get("response") or "").strip()
        return sanitize_clean_text(text) if text else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Base Agent & 6 Specialist Agents
# ---------------------------------------------------------------------------


class BaseSwarmAgent:
    """Common lifecycle wrapper (breaker check, heartbeat, directive delivery) for all agents."""

    name: str = "base_agent"
    track: str = "general"

    def __init__(
        self,
        blackboard: SwarmBlackboard,
        publisher: Optional[SwarmReportPublisher] = None,
        config: Optional[SwarmAgentConfig] = None,
    ) -> None:
        self.blackboard = blackboard
        self.publisher = publisher
        self.config = config or SwarmAgentConfig()

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError

    def run_cycle(self) -> Dict[str, Any]:
        is_open, breaker_info = self.blackboard.is_breaker_open(self.track)
        if is_open:
            self.blackboard.record_heartbeat(
                self.name,
                "breaker_open",
                current_task="waiting_cooldown",
                last_error=str((breaker_info or {}).get("last_error") or "circuit breaker open"),
            )
            return {
                "agent": self.name,
                "track": self.track,
                "status": "breaker_open",
                "items_processed": 0,
                "needs_backoff": True,
                "breaker": breaker_info,
            }

        self.blackboard.record_heartbeat(self.name, "running", current_task="cycle_start")
        directives = self.blackboard.consume_directives(self.name, include_broadcast=True)
        try:
            result = self.step(directives)
            items = max(0, int(result.get("items_processed") or 0))
            err_msg = result.get("error")
            if err_msg:
                self.blackboard.record_breaker_failure(self.track, str(err_msg))
                self.blackboard.record_heartbeat(
                    self.name,
                    "degraded",
                    current_task=str(result.get("task") or "cycle_degraded"),
                    cycle_delta=1,
                    items_delta=items,
                    last_error=str(err_msg),
                )
            else:
                self.blackboard.record_breaker_success(self.track)
                self.blackboard.record_heartbeat(
                    self.name,
                    "idle",
                    current_task=str(result.get("task") or "cycle_complete"),
                    cycle_delta=1,
                    items_delta=items,
                )
            out = dict(result)
            out.setdefault("agent", self.name)
            out.setdefault("track", self.track)
            out.setdefault("status", "ok")
            return out
        except Exception as exc:  # noqa: BLE001
            err_str = sanitize_clean_text(str(exc))
            self.blackboard.record_breaker_failure(self.track, err_str)
            self.blackboard.record_heartbeat(
                self.name,
                "error",
                current_task="exception",
                cycle_delta=1,
                last_error=err_str,
            )
            return {
                "agent": self.name,
                "track": self.track,
                "status": "error",
                "items_processed": 0,
                "needs_backoff": True,
                "error": err_str,
            }


def filter_and_rank_dwarf_tic_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    max_tmag: float = 12.0,
    max_rstar_rsun: float = 2.0,
    max_contratio: float = 0.5,
    exclude_tics: Optional[Set[int]] = None,
) -> List[Dict[str, Any]]:
    """Filter TIC v8.2 rows to bright main-sequence/M-dwarf stars and rank by transit detectability.

    Rejects evolved giants (``R_* > max_rstar_rsun``), faint targets (``Tmag > max_tmag``),
    heavily blended fields (``contratio > max_contratio``), and already-known exoplanet/TOI
    hosts in ``exclude_tics``. Ranks smaller, brighter dwarf stars first because transit SNR
    scales as ``1 / (R_*^2 * 10^(0.2 * Tmag))``.
    """
    excluded = exclude_tics or set()
    kept: List[Tuple[float, Dict[str, Any]]] = []
    seen: Set[int] = set()
    for row in rows:
        tid_f = _safe_float(row.get("ID", row.get("tic_id")))
        if tid_f is None:
            continue
        tid = int(round(tid_f))
        if tid <= 0 or tid in excluded or tid in seen:
            continue
        tmag = _safe_float(row.get("Tmag", row.get("tmag")))
        if tmag is None or tmag < 2.0 or tmag > float(max_tmag):
            continue
        rad = _safe_float(row.get("rad", row.get("stellar_radius_rsun")))
        if rad is not None and (rad <= 0.05 or rad > float(max_rstar_rsun)):
            continue
        contratio = _safe_float(row.get("contratio", row.get("tic_contratio")))
        if contratio is not None and contratio > float(max_contratio):
            continue
        seen.add(tid)
        # Smaller measured dwarf radius & brighter Tmag => lower score => higher priority;
        # stars with unmeasured TIC radii rank behind confirmed measured dwarfs.
        eff_rad = rad if rad is not None else float(max_rstar_rsun) * 1.25
        detectability_rank = (eff_rad * eff_rad) * (10.0 ** (0.2 * (tmag - 8.0)))
        kept.append(
            (
                detectability_rank,
                {
                    "tic_id": tid,
                    "tmag": round(tmag, 4),
                    "rad": round(rad, 4) if rad is not None else None,
                    "contratio": round(contratio, 4) if contratio is not None else None,
                },
            )
        )
    kept.sort(key=lambda item: item[0])
    return [item[1] for item in kept]


def _batch_query_known_planet_tics(
    tic_ids: Sequence[int],
    *,
    tap_url: str = DEFAULT_NASA_TAP_URL,
    timeout_sec: float = 10.0,
) -> Set[int]:
    """Return subset of ``tic_ids`` already present in NASA Exoplanet Archive TOI or confirmed tables."""
    clean_ids = sorted({int(t) for t in tic_ids if int(t) > 0})
    if not clean_ids:
        return set()
    known: Set[int] = set()
    id_csv = ",".join(str(t) for t in clean_ids[:120])
    tic_str_csv = ",".join(f"'TIC {t}'" for t in clean_ids[:120])
    try:
        toi_rows = query_nasa_exoplanet_tap(
            f"SELECT DISTINCT tid FROM toi WHERE tid IN ({id_csv})",
            tap_url=tap_url,
            timeout_sec=timeout_sec,
        )
        for r in toi_rows:
            tv = _safe_float(r.get("tid"))
            if tv is not None:
                known.add(int(round(tv)))
    except Exception:  # noqa: BLE001
        pass
    try:
        conf_rows = query_nasa_exoplanet_tap(
            f"SELECT DISTINCT tic_id FROM pscomppars WHERE tic_id IN ({tic_str_csv})",
            tap_url=tap_url,
            timeout_sec=timeout_sec,
        )
        for r in conf_rows:
            raw_s = str(r.get("tic_id") or "").replace("TIC", "").strip()
            if raw_s.isdigit():
                known.add(int(raw_s))
    except Exception:  # noqa: BLE001
        pass
    return known


class AstroHunterAgent(BaseSwarmAgent):
    """Continuously discovers bright dwarf TESS/Kepler targets across rotating sectors and runs BLS search."""

    name = "astro_hunter"
    track = "astro"

    def _effective_batch_and_workers(self) -> Tuple[int, int]:
        raw_b = self.blackboard.get_kv("astro_batch_size", None)
        raw_w = self.blackboard.get_kv("astro_workers", None)
        cfg_b = max(1, int(self.config.max_astro_batch))
        cfg_w = max(1, int(self.config.astro_workers))
        kv_b = int(raw_b) if isinstance(raw_b, (int, float)) and int(raw_b) >= 1 else cfg_b
        kv_w = int(raw_w) if isinstance(raw_w, (int, float)) and int(raw_w) >= 1 else cfg_w
        batch = max(1, min(16, max(cfg_b, kv_b)))
        workers = max(1, min(8, batch, max(cfg_w, kv_w)))
        return batch, workers

    def _seed_benchmarks_if_needed(self) -> int:
        if self.blackboard.get_kv("astro_benchmarks_seeded", False):
            return 0
        added = self.blackboard.enqueue_astro_targets_bulk(BENCHMARK_TESS_TARGETS)
        self.blackboard.set_kv("astro_benchmarks_seeded", True)
        return added

    def replenish_queue(self, *, min_queued: int = 8) -> Dict[str, Any]:
        """Replenish ``astro_queue`` from STScI MAST + TIC v8.2 (dwarf-filtered) / NASA TAP."""
        queued_now = self.blackboard.count_astro_queue("queued")
        if queued_now >= min_queued:
            return {"replenished": 0, "sector": None, "queued_now": queued_now}

        raw_smin = self.blackboard.get_kv("focus_sector_min", 1)
        raw_smax = self.blackboard.get_kv("focus_sector_max", 115)
        sec_min = max(1, min(150, int(raw_smin) if isinstance(raw_smin, (int, float)) else 1))
        sec_max = max(sec_min, min(150, int(raw_smax) if isinstance(raw_smax, (int, float)) else 115))

        sector = self.blackboard.advance_tess_sector(min_sector=sec_min, max_sector=sec_max)
        new_targets: List[Dict[str, Any]] = []
        source_used = "none"
        last_error: Optional[str] = None
        filtered_known_count = 0

        if self.config.allow_remote_astro:
            raw_tmag = self.blackboard.get_kv("focus_tmag_max", 12.0)
            tmag_val = _safe_float(raw_tmag, 12.0)
            tmag_cap = max(6.0, min(16.0, tmag_val if tmag_val is not None else 12.0))

            raw_rstar = self.blackboard.get_kv("focus_max_rstar_rsun", 2.0)
            rstar_val = _safe_float(raw_rstar, 2.0)
            max_rstar = max(0.2, min(10.0, rstar_val if rstar_val is not None else 2.0))

            skip_known = bool(self.blackboard.get_kv("focus_skip_known_planets", True))

            # 1. Query bright main-sequence/M-dwarf TESS SPOC 2-min stars directly from STScI MAST + TIC v8.2
            #    When skip_known is enabled, probe up to 3 consecutive sectors if one sector is empty/unreleased.
            max_sector_probes = 3 if skip_known else 1
            for probe_idx in range(max_sector_probes):
                if probe_idx > 0:
                    sector = self.blackboard.advance_tess_sector(min_sector=sec_min, max_sector=sec_max)
                try:
                    astro_io = importlib.import_module("acdso.astro.io")
                    mast_fn: Any = getattr(astro_io, "_mast_invoke", None)
                    if callable(mast_fn):
                        caom_sec: Any = mast_fn(
                            {
                                "service": "Mast.Caom.Filtered",
                                "format": "json",
                                "pagesize": 250,
                                "page": 1,
                                "params": {
                                    "columns": "target_name,t_exptime,sequence_number",
                                    "filters": [
                                        {"paramName": "obs_collection", "values": ["TESS"]},
                                        {"paramName": "dataproduct_type", "values": ["timeseries"]},
                                        {"paramName": "provenance_name", "values": ["SPOC"]},
                                        {"paramName": "sequence_number", "values": [str(sector)]},
                                    ],
                                },
                            },
                            timeout_s=self.config.http_timeout_sec,
                        )
                        cand_tics: List[str] = []
                        caom_rows_raw: Any = caom_sec.get("data") or []
                        for row in list(caom_rows_raw):
                            if not isinstance(row, Mapping):
                                continue
                            tname = str(row.get("target_name") or "").strip()
                            if tname.isdigit() and tname not in cand_tics:
                                cand_tics.append(tname)
                            if len(cand_tics) >= 120:
                                break
                        if cand_tics:
                            tic_meta: Any = mast_fn(
                                {
                                    "service": "Mast.Catalogs.Filtered.Tic",
                                    "format": "json",
                                    "pagesize": 150,
                                    "page": 1,
                                    "params": {
                                        "columns": "ID,Tmag,rad,Teff,contratio",
                                        "filters": [
                                            {"paramName": "ID", "values": cand_tics},
                                            {"paramName": "Tmag", "values": [{"min": 2.0, "max": tmag_cap}]},
                                            {"paramName": "rad", "values": [{"min": 0.08, "max": max_rstar}]},
                                        ],
                                    },
                                },
                                timeout_s=self.config.http_timeout_sec,
                            )
                            tic_rows_raw: Any = tic_meta.get("data") or []
                            raw_dicts: List[Mapping[str, Any]] = [
                                r for r in list(tic_rows_raw) if isinstance(r, Mapping)
                            ]
                            # Fallback without server-side `rad` filter if few stars had populated TIC radii
                            if len(raw_dicts) < 8:
                                tic_meta_fb: Any = mast_fn(
                                    {
                                        "service": "Mast.Catalogs.Filtered.Tic",
                                        "format": "json",
                                        "pagesize": 150,
                                        "page": 1,
                                        "params": {
                                            "columns": "ID,Tmag,rad,Teff,contratio",
                                            "filters": [
                                                {"paramName": "ID", "values": cand_tics},
                                                {"paramName": "Tmag", "values": [{"min": 2.0, "max": tmag_cap}]},
                                            ],
                                        },
                                    },
                                    timeout_s=self.config.http_timeout_sec,
                                )
                                raw_dicts = [
                                    r for r in list(tic_meta_fb.get("data") or []) if isinstance(r, Mapping)
                                ]

                            known_tics: Set[int] = set()
                            if skip_known and raw_dicts:
                                raw_int_ids = [
                                    int(round(v))
                                    for r in raw_dicts
                                    for v in (_safe_float(r.get("ID")),)
                                    if v is not None and int(round(v)) > 0
                                ]
                                known_tics = _batch_query_known_planet_tics(
                                    raw_int_ids,
                                    tap_url=self.config.tap_url,
                                    timeout_sec=min(10.0, self.config.http_timeout_sec),
                                )
                                filtered_known_count += len(known_tics)

                            already_audited_tics = set(self.blackboard.list_completed_astro_tic_ids())
                            ranked_dwarfs = filter_and_rank_dwarf_tic_rows(
                                raw_dicts,
                                max_tmag=tmag_cap,
                                max_rstar_rsun=max_rstar,
                                max_contratio=0.5,
                                exclude_tics=known_tics | already_audited_tics,
                            )
                            if ranked_dwarfs:
                                source_used = "stsci_mast_bright_dwarf_spoc"
                                for idx_rank, dr in enumerate(ranked_dwarfs[:30]):
                                    tid_int = int(dr["tic_id"])
                                    new_targets.append(
                                        {
                                            "tic_id": tid_int,
                                            "target_name": f"TIC {tid_int}",
                                            "mission": "TESS",
                                            "sector": sector,
                                            "priority": max(110, 180 - idx_rank),
                                        }
                                    )
                                break
                except Exception as exc:  # noqa: BLE001
                    last_error = f"mast_rest:{exc}"

            # 2. Try bounded-timeout astroquery.mast SPOC 2-min lightcurve products if REST returned nothing
            if not new_targets:
                try:
                    mast_mod = importlib.import_module("astroquery.mast")
                    aq_timeout = max(5.0, min(25.0, float(self.config.http_timeout_sec)))
                    if hasattr(mast_mod, "conf") and hasattr(mast_mod.conf, "timeout"):
                        mast_mod.conf.timeout = int(round(aq_timeout))
                    aq_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="acdso-aq-mast")
                    try:
                        aq_fut: Future[Any] = aq_pool.submit(
                            mast_mod.Observations.query_criteria,
                            obs_collection="TESS",
                            sequence_number=sector,
                            dataproduct_type="timeseries",
                            provenance_name="SPOC",
                        )
                        aq_done, _aq_not_done = futures_wait([aq_fut], timeout=aq_timeout + 5.0)
                        if aq_fut not in aq_done:
                            aq_fut.cancel()
                            raise TimeoutError(f"astroquery.mast query timed out after {aq_timeout + 5.0:.1f}s")
                        obs = aq_fut.result()
                    finally:
                        aq_pool.shutdown(wait=False, cancel_futures=True)

                    if obs is not None and len(obs) > 0:
                        raw_aq_ids: List[int] = []
                        for row in obs[:60]:
                            tname = str(row["target_name"]) if "target_name" in obs.colnames else ""
                            if tname.isdigit():
                                aq_tid = int(tname)
                                if aq_tid not in raw_aq_ids:
                                    raw_aq_ids.append(aq_tid)
                        aq_known: Set[int] = set()
                        if skip_known and raw_aq_ids:
                            aq_known = _batch_query_known_planet_tics(
                                raw_aq_ids,
                                tap_url=self.config.tap_url,
                                timeout_sec=min(10.0, self.config.http_timeout_sec),
                            )
                            filtered_known_count += len(aq_known)
                        kept_aq = [tid for tid in raw_aq_ids if tid not in aq_known][:25]
                        if kept_aq:
                            source_used = "astroquery.mast"
                            for aq_tid in kept_aq:
                                new_targets.append(
                                    {
                                        "tic_id": aq_tid,
                                        "target_name": f"TIC {aq_tid}",
                                        "mission": "TESS",
                                        "sector": sector,
                                        "priority": 120,
                                    }
                                )
                except Exception as exc:  # noqa: BLE001
                    last_error = f"mast:{exc}"

            # 3. Query NASA Exoplanet Archive TAP TOI table ONLY when skip_known_planets is False
            #    (never feed already-known TOIs into an undiscovered-planet hunt!)
            if not new_targets and not skip_known:
                try:
                    raw_cursor = self.blackboard.get_kv("last_tap_tid", 0)
                    last_tid = int(raw_cursor) if isinstance(raw_cursor, (int, float)) else 0
                    adql = (
                        "SELECT TOP 40 tid, toi, st_tmag, pl_orbper "
                        f"FROM toi WHERE tid IS NOT NULL AND st_tmag < {tmag_cap:.2f} AND tid > {max(0, last_tid)} "
                        "ORDER BY tid ASC"
                    )
                    rows = query_nasa_exoplanet_tap(
                        adql,
                        tap_url=self.config.tap_url,
                        timeout_sec=self.config.http_timeout_sec,
                    )
                    if not rows and last_tid > 0:
                        # Wrap back to start of catalog once the highest TIC ID is reached
                        last_tid = 0
                        adql_wrap = (
                            "SELECT TOP 40 tid, toi, st_tmag, pl_orbper "
                            f"FROM toi WHERE tid IS NOT NULL AND st_tmag < {tmag_cap:.2f} "
                            "ORDER BY tid ASC"
                        )
                        rows = query_nasa_exoplanet_tap(
                            adql_wrap,
                            tap_url=self.config.tap_url,
                            timeout_sec=self.config.http_timeout_sec,
                        )
                    if rows:
                        source_used = "nasa_exoplanet_archive_tap"
                        max_seen_tid = last_tid
                        for r in rows[:25]:
                            tid_val = _safe_float(r.get("tid"))
                            if tid_val is None:
                                continue
                            tid_int = int(round(tid_val))
                            max_seen_tid = max(max_seen_tid, tid_int)
                            toi_val = r.get("toi")
                            name = f"TOI-{toi_val}" if toi_val is not None else f"TIC {tid_int}"
                            new_targets.append(
                                {
                                    "tic_id": tid_int,
                                    "target_name": name,
                                    "mission": "TESS",
                                    "sector": sector,
                                    "priority": 110,
                                }
                            )
                        self.blackboard.set_kv("last_tap_tid", max_seen_tid)
                except Exception as exc:  # noqa: BLE001
                    last_error = f"tap:{exc}"
            elif not new_targets and skip_known:
                source_used = "none_skip_known_enforced"

        inserted = self.blackboard.enqueue_astro_targets_bulk(new_targets) if new_targets else 0
        queued_after = self.blackboard.count_astro_queue("queued")
        if inserted > 0:
            _console_log(
                self.config.console_progress,
                f"[ASTRO] Replenished {inserted} bright dwarfs from TESS Sector {sector} "
                f"(source={source_used}, filtered_known={filtered_known_count}, queued={queued_after})",
            )
        return {
            "replenished": inserted,
            "sector": sector,
            "sector_window": [sec_min, sec_max],
            "source": source_used,
            "filtered_known_planets": filtered_known_count,
            "error": last_error,
            "queued_now": queued_after,
        }

    def _apply_directives(self, directives: Sequence[Dict[str, Any]]) -> int:
        queued = 0
        for d in directives:
            action = str(d.get("directive") or "").strip().lower()
            raw_payload = d.get("payload")
            payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
            if action in ("vet_star", "prioritize_tic", "enqueue_target") and payload.get("tic_id") is not None:
                ok = self.blackboard.enqueue_astro_target(
                    tic_id=int(payload["tic_id"]),
                    target_name=str(payload.get("target_name") or f"TIC {int(payload['tic_id'])}"),
                    mission=str(payload.get("mission") or "TESS"),
                    sector=int(payload.get("sector") or 0),
                    priority=int(payload.get("priority") or 1000),
                    raw_fits_path=(
                        str(payload["raw_fits_path"]) if payload.get("raw_fits_path") is not None else None
                    ),
                    requeue_if_exists=True,
                )
                if ok:
                    queued += 1
            elif action == "focus_sector":
                sec_min_set: Optional[int] = None
                if payload.get("sector_min") is not None:
                    try:
                        sec_min_set = max(1, min(150, int(payload["sector_min"])))
                        self.blackboard.set_kv("focus_sector_min", sec_min_set)
                    except (TypeError, ValueError):
                        pass
                if payload.get("sector_max") is not None:
                    try:
                        lo_bound = sec_min_set if sec_min_set is not None else 1
                        sec_max_set = max(lo_bound, min(150, int(payload["sector_max"])))
                        self.blackboard.set_kv("focus_sector_max", sec_max_set)
                    except (TypeError, ValueError):
                        pass
                sec_raw = payload.get("sector")
                if sec_raw is not None:
                    try:
                        sec_int = max(1, min(150, int(sec_raw)))
                        self.blackboard.set_kv("next_tess_sector", sec_int)
                    except (TypeError, ValueError):
                        pass
                elif sec_min_set is not None:
                    self.blackboard.set_kv("next_tess_sector", sec_min_set)
                tmag_raw = _safe_float(payload.get("tmag_max"))
                if tmag_raw is not None and 6.0 <= tmag_raw <= 16.0:
                    self.blackboard.set_kv("focus_tmag_max", tmag_raw)
                rstar_raw = _safe_float(payload.get("max_rstar_rsun"))
                if rstar_raw is not None and 0.2 <= rstar_raw <= 10.0:
                    self.blackboard.set_kv("focus_max_rstar_rsun", rstar_raw)
                if "skip_known_planets" in payload:
                    self.blackboard.set_kv("focus_skip_known_planets", bool(payload.get("skip_known_planets")))
                batch_raw = payload.get("astro_batch", payload.get("max_astro_batch"))
                if batch_raw is not None:
                    try:
                        self.blackboard.set_kv("astro_batch_size", max(1, min(16, int(batch_raw))))
                    except (TypeError, ValueError):
                        pass
                workers_raw = payload.get("astro_workers")
                if workers_raw is not None:
                    try:
                        self.blackboard.set_kv("astro_workers", max(1, min(8, int(workers_raw))))
                    except (TypeError, ValueError):
                        pass
                if bool(payload.get("clear_old_queued", False)) or bool(payload.get("purge_known_toi_queued", False)):
                    self.blackboard.purge_queued_astro_targets(
                        max_sector_below=sec_min_set if bool(payload.get("clear_old_queued", False)) else None,
                        purge_known_toi_names=bool(
                            payload.get("purge_known_toi_queued", False)
                            or payload.get("skip_known_planets", False)
                        ),
                    )
        return queued

    def _process_target(
        self,
        target: Mapping[str, Any],
        *,
        on_stage: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        item_id = int(target["id"])
        tic_id = int(target["tic_id"])
        target_name = str(target["target_name"])
        sector = int(target.get("sector") or 0)
        raw_path_str = target.get("raw_fits_path")

        if on_stage is not None:
            on_stage(tic_id, "scanning")

        # 1. Local explicit lightcurve file (CSV or FITS) ALWAYS takes priority over remote MAST fetch
        if raw_path_str:
            local_lc = Path(str(raw_path_str))
            if local_lc.is_file():
                suf = local_lc.suffix.lower()
                if suf == ".csv":
                    t_arr, f_arr, c_arr = load_lightcurve_csv(local_lc)
                elif suf in (".fits", ".fit", ".fts"):
                    t_arr, f_arr, c_arr = load_lightcurve_fits(local_lc)
                else:
                    t_arr, f_arr, c_arr = np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), None
                if t_arr.size >= 30:
                    bls_metrics = run_stdlib_bls_search(t_arr, f_arr, centroid=c_arr)
                    packet_local: Dict[str, Any] = {
                        "astro_queue_id": item_id,
                        "tic_id": tic_id,
                        "target_name": target_name,
                        "sector": sector,
                        "raw_fits_path": str(local_lc),
                        "source_engine": "acdso.swarm.stdlib_bls",
                        **bls_metrics,
                    }
                    msg_id = self.blackboard.publish_message(
                        self.name, "astro_vetter", "transit_candidate", packet_local
                    )
                    self.blackboard.complete_astro_target(
                        item_id, status="completed", raw_fits_path=str(local_lc)
                    )
                    return {
                        "tic_id": tic_id,
                        "status": "candidate_dispatched",
                        "message_id": msg_id,
                        "engine": "acdso.swarm.stdlib_bls",
                    }

        # 2. Remote NASA MAST fetch via acdso.astro when merged & remote astro is enabled
        astro_mod: Any = None
        if self.config.allow_remote_astro:
            try:
                astro_mod = importlib.import_module("acdso.astro")
            except ImportError:
                astro_mod = None

        if astro_mod is not None and all(
            hasattr(astro_mod, fn) for fn in ("fetch_mast_lightcurve", "detrend_lightcurve", "search_transits_bls")
        ):
            if _free_disk_gb(self.config.local_root) < self.config.min_free_disk_gb:
                self.blackboard.complete_astro_target(
                    item_id,
                    status="retry",
                    last_error="Disk space below minimum guard; waiting for sentinel eviction",
                    retry_delay_sec=30.0,
                )
                return {"tic_id": tic_id, "status": "deferred_low_disk"}

            # Multi-sector stitching across up to 4 TESS SPOC sectors via bounded-timeout STScI REST first
            _console_log(
                self.config.console_progress,
                f"[ASTRO] Scanning {target_name} (TIC {tic_id}, Sector {sector})...",
            )
            http_to = max(10.0, min(30.0, float(self.config.http_timeout_sec)))
            lc = _call_with_accepted_kwargs(
                astro_mod.fetch_mast_lightcurve,
                tic_id=tic_id,
                target=f"TIC {tic_id}",
                sector=None,
                max_sectors=4,
                allow_rest_fallback=True,
                prefer_rest=True,
                timeout_s=http_to,
                check_remote_sectors=True,
                cache_dir=self.config.local_root / "fits_cache",
                download_dir=self.config.local_root / "fits_cache",
            )
            detrended = None
            if self.config.astro_use_autoresearch_champion:
                try:
                    from acdso.autoresearch.harnesses.astro import load_verified_astro_detrend_champion

                    loaded_champ = load_verified_astro_detrend_champion(self.config.local_root)
                    if loaded_champ is not None:
                        champ_fn, _champ_meta = loaded_champ
                        detrended = champ_fn(lc)
                except Exception:
                    detrended = None
            if detrended is None:
                detrended = _call_with_accepted_kwargs(astro_mod.detrend_lightcurve, lc)
            det_lc = getattr(detrended, "lightcurve", detrended)
            if hasattr(det_lc, "time") and hasattr(det_lc, "flux"):
                bls_raw = _call_with_accepted_kwargs(
                    astro_mod.search_transits_bls,
                    det_lc.time,
                    det_lc.flux,
                    flux_err=getattr(det_lc, "flux_err", None),
                    centroid_x=getattr(det_lc, "centroid_x", None),
                    centroid_y=getattr(det_lc, "centroid_y", None),
                )
            else:
                bls_raw = _call_with_accepted_kwargs(astro_mod.search_transits_bls, detrended)

            bls: Any = bls_raw
            if isinstance(bls_raw, tuple) and len(bls_raw) >= 1:
                first_el = bls_raw[0]
                if isinstance(first_el, (list, tuple)):
                    if len(first_el) > 0:
                        bls = first_el[0]
                    elif len(bls_raw) >= 2:
                        bls = bls_raw[1]
                else:
                    bls = first_el

            saved_fits = _extract_attr_or_key(lc, "fits_path", "raw_fits_path", "local_path")
            if saved_fits is None:
                lc_meta = getattr(lc, "metadata", None)
                if isinstance(lc_meta, Mapping):
                    saved_fits = lc_meta.get("source_file")
                    if saved_fits is None:
                        src_list = lc_meta.get("source_files")
                        if isinstance(src_list, (list, tuple)) and src_list:
                            saved_fits = src_list[0]

            lc_sectors = getattr(lc, "sectors", None)
            sectors_list = [int(s) for s in lc_sectors] if isinstance(lc_sectors, (list, tuple)) and lc_sectors else []
            if sectors_list:
                resolved_sector = sectors_list[0]
            else:
                resolved_sector = int(_extract_attr_or_key(lc, "sector", default=sector) or sector)

            depth_ppm_val = _safe_float(_extract_attr_or_key(bls, "depth_ppm"))
            depth_frac_val = _safe_float(_extract_attr_or_key(bls, "depth", "best_depth"))
            if depth_ppm_val is None and depth_frac_val is not None:
                depth_ppm_val = depth_frac_val * 1e6
            elif depth_frac_val is None and depth_ppm_val is not None:
                depth_frac_val = depth_ppm_val * 1e-6

            p_days_val = _safe_float(_extract_attr_or_key(bls, "period_days", "period", "best_period"))
            t0_val = _safe_float(_extract_attr_or_key(bls, "t0_btjd", "t0", "transit_time", "best_t0"))
            dur_val = _safe_float(_extract_attr_or_key(bls, "duration_days", "duration", "best_duration"))
            snr_val = _safe_float(_extract_attr_or_key(bls, "snr"))
            sde_val = _safe_float(_extract_attr_or_key(bls, "sde", "best_sde"))
            n_tr_val = int(_extract_attr_or_key(bls, "n_transits", default=0) or 0)

            sec_dep_ppm_val = _safe_float(_extract_attr_or_key(bls, "secondary_depth_ppm"))
            if sec_dep_ppm_val is None:
                sec_dep_frac = _safe_float(_extract_attr_or_key(bls, "secondary_depth"))
                if sec_dep_frac is not None:
                    sec_dep_ppm_val = sec_dep_frac * 1e6

            packet: Dict[str, Any] = {
                "astro_queue_id": item_id,
                "tic_id": tic_id,
                "target_name": target_name,
                "sector": resolved_sector,
                "sectors_stitched": sectors_list,
                "period_days": p_days_val,
                "t0_btjd": t0_val,
                "duration_days": dur_val,
                "depth_ppm": depth_ppm_val,
                "snr": snr_val,
                "spn": _safe_float(_extract_attr_or_key(bls, "spn", "snr")),
                "sde": sde_val,
                "n_transits": n_tr_val,
                "odd_even_sigma": _safe_float(_extract_attr_or_key(bls, "odd_even_sigma")),
                "secondary_snr": _safe_float(_extract_attr_or_key(bls, "secondary_snr")),
                "secondary_depth_ppm": sec_dep_ppm_val,
                "centroid_sigma": _safe_float(_extract_attr_or_key(bls, "centroid_sigma", "centroid_offset_sigma")),
                "raw_fits_path": str(saved_fits) if saved_fits is not None else raw_path_str,
                "source_engine": "acdso.astro",
                "deep_vetting_enabled": True,
            }

            # Deep-vetting enrichment (Gaia DR3 + morphology + ellipsoidal + TPF + Gate 2 injection-recovery)
            # whenever a candidate clears the initial Gate 0 significance threshold
            if (
                p_days_val is not None
                and t0_val is not None
                and dur_val is not None
                and depth_frac_val is not None
                and snr_val is not None
                and snr_val >= 7.1
                and n_tr_val >= 3
                and hasattr(astro_mod, "query_tic_and_gaia_dr3")
            ):
                try:
                    if on_stage is not None:
                        on_stage(tic_id, "deep_vet")
                    _console_log(
                        self.config.console_progress,
                        f"[ASTRO] Deep-vetting TIC {tic_id} (P={p_days_val:.4f}d, "
                        f"depth={depth_ppm_val or 0.0:.0f}ppm, SNR={snr_val:.1f}, n_tr={n_tr_val})...",
                    )
                    dv_timeout = max(8.0, min(25.0, float(self.config.http_timeout_sec)))

                    # Leave-One-Out individual-transit robustness & momentum-dump coincidence audit
                    if hasattr(astro_mod, "analyze_individual_transit_robustness"):
                        rob = astro_mod.analyze_individual_transit_robustness(
                            det_lc.time,
                            det_lc.flux,
                            det_lc.flux_err,
                            period_days=p_days_val,
                            t0_btjd=t0_val,
                            duration_days=dur_val,
                            momentum_dump_times=getattr(det_lc, "momentum_dump_times", None),
                        )
                        packet["transit_robustness"] = rob
                        packet["leave_one_out_snr"] = rob.get("leave_one_out_snr")
                        packet["single_transit_dominance_flag"] = bool(
                            rob.get("single_transit_dominance_flag", False)
                        )
                        packet["momentum_dump_artifact_flag"] = bool(
                            rob.get("momentum_dump_artifact_flag", False)
                        )

                    # Out-of-sample multi-sector persistence check if additional SPOC sectors exist
                    if hasattr(astro_mod, "check_out_of_sample_sector_persistence"):
                        oos_res = _call_with_accepted_kwargs(
                            astro_mod.check_out_of_sample_sector_persistence,
                            tic_id,
                            discovery_sectors=sectors_list or ([resolved_sector] if resolved_sector > 0 else []),
                            period_days=p_days_val,
                            t0_btjd=t0_val,
                            duration_days=dur_val,
                            discovery_depth=depth_frac_val,
                            cache_dir=self.config.local_root / "fits_cache",
                            max_extra_sectors=6,
                            timeout_s=dv_timeout,
                        )
                        packet["out_of_sample_persistence"] = oos_res
                        packet["non_persistent_oos_flag"] = bool(
                            oos_res.get("non_persistent_oos_flag", False)
                        )

                    gaia_res = _call_with_accepted_kwargs(
                        astro_mod.query_tic_and_gaia_dr3,
                        tic_id,
                        observed_depth=depth_frac_val,
                        timeout_s=dv_timeout,
                    )
                    packet["gaia_dr3"] = gaia_res.to_dict()
                    packet["tmag"] = gaia_res.tmag
                    packet["stellar_radius_rsun"] = gaia_res.stellar_radius_rsun
                    packet["gaia_ruwe"] = gaia_res.ruwe
                    packet["ruwe_binary_flag"] = gaia_res.ruwe_binary_flag

                    morph = astro_mod.fit_trapezoid_morphology(
                        det_lc.time,
                        det_lc.flux,
                        det_lc.flux_err,
                        period_days=p_days_val,
                        t0_btjd=t0_val,
                        duration_days=dur_val,
                        depth_init=depth_frac_val,
                        stellar_radius_rsun=gaia_res.stellar_radius_rsun,
                        dilution_factor=gaia_res.dilution_factor,
                    )
                    packet["trapezoid_morphology"] = morph
                    packet["v_shape_ratio"] = morph.get("v_shape_metric")
                    packet["grazing_v_shape_flag"] = bool(morph.get("grazing_v_shape_flag", False))
                    packet["implied_rp_rearth"] = morph.get("implied_rp_rearth")
                    packet["implied_rp_rjup"] = morph.get("implied_rp_rjup")
                    packet["giant_companion_eb_flag"] = bool(morph.get("giant_companion_eb_flag", False))

                    ellip = astro_mod.analyze_ellipsoidal_and_secondary(
                        det_lc.time,
                        det_lc.flux,
                        det_lc.flux_err,
                        period_days=p_days_val,
                        t0_btjd=t0_val,
                        duration_days=dur_val,
                        primary_depth=depth_frac_val,
                    )
                    packet["ellipsoidal_and_secondary"] = ellip
                    packet["sinusoidal_ellipsoidal_flag"] = bool(ellip.get("sinusoidal_ellipsoidal_flag", False))
                    packet["eccentric_secondary_flag"] = bool(ellip.get("eccentric_secondary_flag", False))

                    ext_cats = _call_with_accepted_kwargs(
                        astro_mod.query_external_vetting_catalogs,
                        tic_id,
                        ra_deg=gaia_res.ra_deg,
                        dec_deg=gaia_res.dec_deg,
                        period_days=p_days_val,
                        timeout_s=dv_timeout,
                    )
                    packet["external_catalogs"] = ext_cats
                    packet["external_catalog_status"] = ext_cats.get("catalog_status")

                    # Only invest bandwidth/CPU in TPF difference-image + Gate 2 injection-recovery
                    # when the candidate clears the cheap pre-TPF Gate 0 + Gate 1 vetting criteria.
                    # (vet_transit_candidate_fail_closed still enforces Gate 2 fail-closed before promotion!)
                    pre_check = vet_transit_candidate_fail_closed(
                        {**packet, "deep_vetting_enabled": False}
                    )
                    pre_gates_ok = bool(pre_check.get("gate0_pass") and pre_check.get("gate1_pass"))

                    dv_warnings: List[str] = []
                    if pre_gates_ok:
                        # TPF difference-image centroid check across up to 2 sectors (isolated try +
                        # direct _tp.fits download so ~50 MB SPOC TPFs complete in ~2-4s and never
                        # abort Gate 2 injection-recovery). Pick the most significant valid sector.
                        try:
                            tpf_timeout = max(60.0, dv_timeout * 4.0)
                            tpf_paths = _call_with_accepted_kwargs(
                                astro_mod.fetch_mast_tpf_paths,
                                tic_id,
                                cache_dir=self.config.local_root / "fits_cache",
                                sectors=sectors_list[:2] if sectors_list else None,
                                max_sectors=2,
                                timeout_s=tpf_timeout,
                            )
                            if not tpf_paths:
                                tpf_paths = _call_with_accepted_kwargs(
                                    astro_mod.fetch_mast_tpf_paths,
                                    tic_id,
                                    cache_dir=self.config.local_root / "fits_cache",
                                    sectors=None,
                                    max_sectors=2,
                                    timeout_s=tpf_timeout,
                                )
                            best_tpf: Optional[Dict[str, Any]] = None
                            tpf_sectors_checked: List[Dict[str, Any]] = []
                            for tpf_p in tpf_paths:
                                td = astro_mod.analyze_tpf_difference_image(
                                    tpf_p,
                                    period_days=p_days_val,
                                    t0_btjd=t0_val,
                                    duration_days=dur_val,
                                    target_ra_deg=gaia_res.ra_deg,
                                    target_dec_deg=gaia_res.dec_deg,
                                    nearby_stars=gaia_res.nearby_stars,
                                )
                                if not td.get("valid"):
                                    continue
                                compact_td = {
                                    k: v
                                    for k, v in td.items()
                                    if k not in ("mean_oot_image", "difference_image", "optimal_aperture_mask")
                                }
                                tpf_sectors_checked.append(compact_td)
                                # Conservative fail-closed selection: if any sector shows off-target NEB shift,
                                # preserve that sector; otherwise prefer the highest offset_sigma valid sector.
                                if best_tpf is None:
                                    best_tpf = compact_td
                                elif bool(compact_td.get("off_target_centroid_flag")) and not bool(
                                    best_tpf.get("off_target_centroid_flag")
                                ):
                                    best_tpf = compact_td
                                elif bool(compact_td.get("off_target_centroid_flag")) == bool(
                                    best_tpf.get("off_target_centroid_flag")
                                ):
                                    if (_safe_float(compact_td.get("offset_sigma"), 0.0) or 0.0) > (
                                        _safe_float(best_tpf.get("offset_sigma"), 0.0) or 0.0
                                    ):
                                        best_tpf = compact_td
                            if best_tpf is not None:
                                packet["tpf_centroid_arcsec"] = best_tpf.get("offset_arcsec")
                                packet["tpf_centroid_sigma"] = best_tpf.get("offset_sigma")
                                packet["tpf_off_target_centroid_flag"] = bool(
                                    best_tpf.get("off_target_centroid_flag", False)
                                )
                                packet["tpf_difference_image"] = best_tpf
                                packet["tpf_sectors_checked"] = len(tpf_sectors_checked)
                        except Exception as tpf_exc:  # noqa: BLE001
                            dv_warnings.append(f"tpf:{sanitize_clean_text(str(tpf_exc))}")

                        # Real-LC Gate 2 injection-recovery closure (always runs independently of TPF I/O)
                        try:
                            inj = astro_mod.run_injection_recovery_closure(
                                lc,
                                mask_known_candidates=[bls] if hasattr(bls, "period_days") else None,
                            )
                            packet["gate2_injection_passed"] = bool(inj.get("passed", False))
                            packet["gate2_completeness"] = inj.get("completeness")
                            packet["gate2_median_depth_bias"] = inj.get("median_abs_depth_bias")
                        except Exception as inj_exc:  # noqa: BLE001
                            dv_warnings.append(f"inj:{sanitize_clean_text(str(inj_exc))}")
                    else:
                        packet["tpf_skipped_pre_gate_failed"] = True
                    if dv_warnings:
                        packet["deep_vetting_warning"] = "; ".join(dv_warnings)
                except Exception as dv_exc:  # noqa: BLE001
                    packet["deep_vetting_warning"] = sanitize_clean_text(str(dv_exc))
            else:
                # Target failed initial Gate 0 significance/transit-count pre-filter;
                # intentionally skipped expensive TPF difference imaging & Gate 2 injection-recovery.
                packet["tpf_skipped_pre_gate_failed"] = True
            msg_id = self.blackboard.publish_message(self.name, "astro_vetter", "transit_candidate", packet)
            self.blackboard.complete_astro_target(
                item_id,
                status="completed",
                raw_fits_path=str(saved_fits) if saved_fits is not None else None,
            )
            _console_log(
                self.config.console_progress,
                f"[ASTRO] Done TIC {tic_id}: sectors={sectors_list or [resolved_sector]} "
                f"P={p_days_val or 0.0:.4f}d depth={depth_ppm_val or 0.0:.0f}ppm "
                f"SNR={snr_val or 0.0:.1f} n_tr={n_tr_val}",
            )
            return {"tic_id": tic_id, "status": "candidate_dispatched", "message_id": msg_id, "engine": "acdso.astro"}

        # 3. Clean diagnostic deferral if acdso.astro is not yet merged and no local curve exists
        self.blackboard.complete_astro_target(
            item_id,
            status="retry",
            last_error="acdso.astro not installed/merged on this branch and no local lightcurve provided",
            retry_delay_sec=120.0,
        )
        return {
            "tic_id": tic_id,
            "status": "deferred_missing_astro_module",
            "diagnostic": "Waiting for acdso.astro merge or local lightcurve file.",
        }

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        seeded = self._seed_benchmarks_if_needed()
        directed = self._apply_directives(directives)
        batch_size, n_workers = self._effective_batch_and_workers()
        replenish_info = self.replenish_queue(min_queued=max(8, batch_size * 3))

        claimed: List[Dict[str, Any]] = []
        for _ in range(batch_size):
            target = self.blackboard.claim_next_astro_target()
            if target is None:
                break
            claimed.append(target)

        outcomes: List[Dict[str, Any]] = []
        timeout_s = float(self.config.astro_target_timeout_sec)
        use_bar = bool(self.config.console_progress and self.config.use_tqdm)
        if claimed:
            eff_workers = max(1, min(n_workers, len(claimed)))
            sem = threading.Semaphore(eff_workers)
            stage_lock = threading.Lock()
            star_stages: Dict[int, str] = {}

            with SwarmProgressBar(
                total=len(claimed),
                desc="ASTRO Scan",
                unit="star",
                enabled=use_bar,
            ) as pbar:
                def _format_scan_postfix(last_tic: Optional[int] = None) -> str:
                    with stage_lock:
                        scanning_n = sum(1 for v in star_stages.values() if v == "scanning")
                        deep_n = sum(1 for v in star_stages.values() if v == "deep_vet")
                        done_n = sum(1 for v in star_stages.values() if v == "done")
                        err_n = sum(1 for v in star_stages.values() if v in ("error", "timeout"))
                    parts = [f"scan={scanning_n}", f"deep_vet={deep_n}", f"done={done_n}"]
                    if err_n > 0:
                        parts.append(f"retry={err_n}")
                    if last_tic is not None:
                        parts.append(f"last=TIC {last_tic}")
                    return ", ".join(parts)

                def _on_stage(tid: int, stage: str) -> None:
                    with stage_lock:
                        star_stages[tid] = stage
                    pbar.set_postfix_str(_format_scan_postfix(tid if stage == "done" else None))

                def _run_one(tgt: Dict[str, Any]) -> Dict[str, Any]:
                    with sem:
                        tid = int(tgt["tic_id"])
                        try:
                            res_one_raw: Any = _call_with_accepted_kwargs(
                                self._process_target,
                                tgt,
                                on_stage=_on_stage,
                            )
                            res_one: Dict[str, Any] = (
                                dict(res_one_raw)
                                if isinstance(res_one_raw, Mapping)
                                else {"tic_id": tid, "status": "ok"}
                            )
                            _on_stage(tid, "done")
                            return res_one
                        except Exception as exc:  # noqa: BLE001
                            item_id = int(tgt["id"])
                            err_msg = sanitize_clean_text(str(exc))
                            self.blackboard.complete_astro_target(
                                item_id,
                                status="retry",
                                last_error=err_msg,
                                retry_delay_sec=120.0,
                            )
                            _on_stage(tid, "error")
                            return {"tic_id": tid, "status": "worker_error", "error": err_msg}

                pool = ThreadPoolExecutor(max_workers=eff_workers, thread_name_prefix="acdso-astro")
                try:
                    fut_to_tgt: Dict[Future[Dict[str, Any]], Dict[str, Any]] = {
                        pool.submit(_run_one, tgt): tgt for tgt in claimed
                    }
                    pending: Set[Future[Dict[str, Any]]] = set(fut_to_tgt.keys())
                    deadline: Optional[float] = (time.monotonic() + timeout_s) if timeout_s > 0.0 else None
                    while pending:
                        step_wait: Optional[float]
                        if deadline is not None:
                            rem = deadline - time.monotonic()
                            if rem <= 0.0:
                                break
                            step_wait = min(1.0, rem) if pbar.active else rem
                        else:
                            step_wait = 1.0 if pbar.active else None
                        done_now, pending = futures_wait(
                            pending,
                            timeout=step_wait,
                            return_when=FIRST_COMPLETED,
                        )
                        if not done_now:
                            pbar.refresh()
                            continue
                        for fut in done_now:
                            tgt = fut_to_tgt[fut]
                            tic_id_done = int(tgt["tic_id"])
                            try:
                                outcomes.append(fut.result())
                            except Exception as exc:  # noqa: BLE001
                                item_id = int(tgt["id"])
                                err_msg = sanitize_clean_text(str(exc))
                                self.blackboard.complete_astro_target(
                                    item_id,
                                    status="retry",
                                    last_error=err_msg,
                                    retry_delay_sec=120.0,
                                )
                                _on_stage(tic_id_done, "error")
                                outcomes.append({"tic_id": tic_id_done, "status": "worker_error", "error": err_msg})
                            pbar.update(1)
                            pbar.set_postfix_str(_format_scan_postfix(tic_id_done))

                    for fut in pending:
                        fut.cancel()
                        tgt = fut_to_tgt[fut]
                        item_id = int(tgt["id"])
                        tic_id_to = int(tgt["tic_id"])
                        err_msg = f"Astro worker timed out after {timeout_s:.1f}s"
                        self.blackboard.complete_astro_target(
                            item_id,
                            status="retry",
                            last_error=err_msg,
                            retry_delay_sec=180.0,
                        )
                        _on_stage(tic_id_to, "timeout")
                        outcomes.append({"tic_id": tic_id_to, "status": "worker_timeout", "error": err_msg})
                        pbar.update(1)
                        pbar.set_postfix_str(_format_scan_postfix(tic_id_to))
                finally:
                    # Never block daemon shutdown on an orphaned socket thread
                    pool.shutdown(wait=False, cancel_futures=True)

        processed = sum(1 for o in outcomes if o.get("status") == "candidate_dispatched")
        deferred_only = processed == 0

        return {
            "task": "astro_hunt",
            "seeded_benchmarks": seeded,
            "directives_queued": directed,
            "batch_size": batch_size,
            "workers": n_workers,
            "replenish": replenish_info,
            "items_processed": processed,
            "outcomes": outcomes,
            "needs_backoff": bool(len(outcomes) == 0 or deferred_only),
        }


class AstroVetterAgent(BaseSwarmAgent):
    """Adversarial skeptic vetting transit candidates fail-closed across Gates 0-2 + NASA TAP."""

    name = "astro_vetter"
    track = "astro"

    def _vet_and_record(self, packet: Mapping[str, Any]) -> Dict[str, Any]:
        tic_id = int(packet["tic_id"])
        target_name = str(packet.get("target_name") or f"TIC {tic_id}")
        sector = int(packet.get("sector") or 0)
        period_days = _safe_float(packet.get("period_days"))

        vet = vet_transit_candidate_fail_closed(packet)
        promoted = bool(vet["promoted"])

        if self.config.allow_remote_astro:
            novelty_status, exofop_match, tap_details = classify_exofop_novelty(
                tic_id,
                period_days,
                tap_url=self.config.tap_url,
                timeout_sec=min(10.0, self.config.http_timeout_sec),
            )
        else:
            novelty_status, exofop_match, tap_details = (
                "TAP_SKIPPED_OFFLINE",
                None,
                {"note": "Remote TAP lookup disabled by configuration."},
            )

        audit_payload: Dict[str, Any] = {
            "packet": dict(packet),
            "vetting": vet,
            "tap_classification": tap_details,
            "audited_at_utc": utc_now_iso(),
        }
        candidate_row: Dict[str, Any] = {
            "tic_id": tic_id,
            "target_name": target_name,
            "sector": sector,
            "period_days": period_days,
            "t0_btjd": _safe_float(packet.get("t0_btjd")),
            "duration_days": _safe_float(packet.get("duration_days")),
            "depth_ppm": _safe_float(packet.get("depth_ppm")),
            "snr": _safe_float(packet.get("snr")),
            "spn": _safe_float(packet.get("spn", packet.get("snr"))),
            "sde": _safe_float(packet.get("sde")),
            "n_transits": packet.get("n_transits"),
            "odd_even_sigma": _safe_float(packet.get("odd_even_sigma")),
            "secondary_snr": _safe_float(packet.get("secondary_snr")),
            "centroid_sigma": _safe_float(packet.get("centroid_sigma")),
            "gate0_pass": bool(vet["gate0_pass"]),
            "gate1_pass": bool(vet["gate1_pass"]),
            "gate2_pass": bool(vet["gate2_pass"]),
            "promoted": promoted,
            "novelty_status": novelty_status,
            "exofop_match": exofop_match,
            "audit_json": audit_payload,
        }
        cand_id = self.blackboard.record_planet_candidate(candidate_row)
        if bool(packet.get("deep_vetting_enabled")) and not promoted:
            self.blackboard.demote_superseded_tic(
                tic_id,
                keep_candidate_id=cand_id,
                novelty_status="FALSE_POSITIVE_DEEP_VET",
                reason=", ".join(vet["failure_reasons"]),
            )

        pub_dict: Optional[Dict[str, Any]] = None
        if promoted and self.publisher is not None and self.config.auto_publish_reports:
            run_id = f"tic_{tic_id}_s{sector}_{datetime_compact_utc()}"
            md = (
                f"## Promoted Exoplanet Candidate: {target_name} (TIC {tic_id})\n\n"
                f"- **Sector(s)**: {packet.get('sectors_stitched') or [sector]}\n"
                f"- **Novelty Status**: {novelty_status} (match: {exofop_match or 'none'})\n"
                f"- **External Catalog Status**: {packet.get('external_catalog_status') or 'N/A'}\n"
                f"- **Period (days)**: {period_days}\n"
                f"- **Transit Depth (ppm)**: {candidate_row['depth_ppm']}\n"
                f"- **SNR / SDE**: {candidate_row['snr']} / {candidate_row['sde']}\n"
                f"- **Transits**: {candidate_row['n_transits']}\n"
                f"- **Gaia DR3 (`Tmag`, `R_*`, `RUWE`)**: Tmag={packet.get('tmag')}, R*={packet.get('stellar_radius_rsun')} Rsun, RUWE={packet.get('gaia_ruwe')}\n"
                f"- **Implied Companion Radius**: {packet.get('implied_rp_rearth')} R_Earth ({packet.get('implied_rp_rjup')} R_Jup)\n"
                f"- **V-Shape Metric (`1 - T23/T14`)**: {packet.get('v_shape_ratio')}\n"
                f"- **Odd/Even Sigma**: {candidate_row['odd_even_sigma']}\n"
                f"- **Secondary Eclipse SNR**: {candidate_row['secondary_snr']}\n"
                f"- **Centroid Shift Sigma (LC / TPF)**: {candidate_row['centroid_sigma']} / {packet.get('tpf_centroid_sigma')} ({packet.get('tpf_centroid_arcsec')} arcsec)\n"
                f"- **Gate 2 Injection-Recovery**: passed={packet.get('gate2_injection_passed')}, completeness={packet.get('gate2_completeness')}\n"
                f"- **Fail-Closed Gates**: Gate 0=PASS, Gate 1=PASS, Gate 2=PASS\n"
            )
            pub_res = self.publisher.publish_report(
                track="astro",
                run_id=run_id,
                title=f"Exoplanet Candidate TIC {tic_id} ({target_name})",
                summary_data={
                    "candidate_id": cand_id,
                    "tic_id": tic_id,
                    "target_name": target_name,
                    "sector": sector,
                    "period_days": period_days,
                    "depth_ppm": candidate_row["depth_ppm"],
                    "snr": candidate_row["snr"],
                    "sde": candidate_row["sde"],
                    "n_transits": candidate_row["n_transits"],
                    "odd_even_sigma": candidate_row["odd_even_sigma"],
                    "secondary_snr": candidate_row["secondary_snr"],
                    "centroid_sigma": candidate_row["centroid_sigma"],
                    "gate0_pass": True,
                    "gate1_pass": True,
                    "gate2_pass": True,
                    "promoted": True,
                    "novelty_status": novelty_status,
                    "exofop_match": exofop_match,
                },
                markdown_body=md,
                log_entry_summary=(
                    f"TIC {tic_id} ({target_name}) P={period_days}d depth={candidate_row['depth_ppm']}ppm "
                    f"[{novelty_status}]"
                ),
            )
            self.blackboard.update_planet_candidate_reports(
                cand_id,
                local_report_dir=str(pub_res.local_report_dir),
                repo_report_dir=str(pub_res.repo_report_dir),
            )
            pub_dict = pub_res.to_dict()
            # Trigger immediate multi-computer SQLite clean, dedupe & GitHub catalog sync on promotion
            if self.config.enable_findings_sync:
                try:
                    from acdso.swarm.findings_sync import sync_findings_with_github

                    sync_findings_with_github(
                        self.blackboard,
                        local_root=self.config.local_root,
                        repo_root=self.config.resolved_repo_root(),
                        publisher=self.publisher,
                        push=bool(self.publisher.auto_git_push),
                        clean_local=True,
                        requeue_missing_tpf=False,
                        import_remote=True,
                    )
                except Exception:  # noqa: BLE001
                    pass
        elif bool(vet["gate0_pass"]) and not promoted:
            # High-SNR signal failed Gate 1 or Gate 2 (e.g. eclipsing binary / centroid blend): notify strategist
            self.blackboard.publish_message(
                self.name,
                "scientific_strategist",
                "detector_quirk",
                {
                    "domain": "astro",
                    "anomaly_summary": (
                        f"TIC {tic_id} ({target_name}, sector {sector}) passed Gate 0 "
                        f"(SNR={candidate_row['snr']}, P={period_days}d) but failed adversarial vetting: "
                        f"{', '.join(vet['failure_reasons'])}"
                    ),
                    "diagnostics": {
                        "tic_id": tic_id,
                        "sector": sector,
                        "period_days": period_days,
                        "depth_ppm": candidate_row["depth_ppm"],
                        "snr": candidate_row["snr"],
                        "odd_even_sigma": candidate_row["odd_even_sigma"],
                        "secondary_snr": candidate_row["secondary_snr"],
                        "centroid_sigma": candidate_row["centroid_sigma"],
                        "failure_reasons": vet["failure_reasons"],
                    },
                },
            )

        if promoted:
            _console_log(
                self.config.console_progress,
                f"[VET] *** PROMOTED [{novelty_status}] {target_name} (TIC {tic_id}): "
                f"P={period_days or 0.0:.4f}d depth={candidate_row['depth_ppm'] or 0.0:.0f}ppm "
                f"SNR={candidate_row['snr'] or 0.0:.1f} ***",
            )
        else:
            disp_reasons = format_rejection_reasons_for_display(
                vet["failure_reasons"],
                gate0_pass=bool(vet["gate0_pass"]),
                gate1_pass=bool(vet["gate1_pass"]),
                tpf_skipped_pre_gate_failed=bool(packet.get("tpf_skipped_pre_gate_failed", False)),
            )
            short_reasons = ", ".join(disp_reasons[:3]) or "gate_failed"
            _console_log(
                self.config.console_progress,
                f"[VET] TIC {tic_id} ({target_name}) -> REJECTED ({short_reasons})",
            )

        return {
            "candidate_id": cand_id,
            "tic_id": tic_id,
            "target_name": target_name,
            "promoted": promoted,
            "novelty_status": novelty_status,
            "failure_reasons": vet["failure_reasons"],
            "published": pub_dict,
        }

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        raw_b = self.blackboard.get_kv("astro_batch_size", None)
        raw_w = self.blackboard.get_kv("astro_workers", None)
        batch_sz = max(
            int(self.config.max_astro_batch),
            int(raw_b) if isinstance(raw_b, (int, float)) and int(raw_b) >= 1 else 1,
        )
        n_workers = max(
            1,
            min(
                8,
                max(
                    int(self.config.astro_workers),
                    int(raw_w) if isinstance(raw_w, (int, float)) and int(raw_w) >= 1 else 1,
                ),
            ),
        )
        msgs = self.blackboard.consume_messages(
            self.name, topic="transit_candidate", limit=max(10, batch_sz * 2)
        )
        work_packets: List[Mapping[str, Any]] = []
        for msg in msgs:
            payload = msg.get("payload")
            if isinstance(payload, Mapping) and payload.get("tic_id") is not None:
                work_packets.append(payload)

        # Also support direct adversarial vetting directives with metrics/packet
        for d in directives:
            if str(d.get("directive") or "").lower() == "vet_packet":
                payload = d.get("payload")
                if isinstance(payload, Mapping) and payload.get("tic_id") is not None:
                    work_packets.append(payload)

        results: List[Dict[str, Any]] = []
        vet_timeout_s = max(30.0, float(self.config.astro_target_timeout_sec)) if self.config.astro_target_timeout_sec > 0.0 else 0.0
        use_bar = bool(self.config.console_progress and self.config.use_tqdm)
        if work_packets:
            with SwarmProgressBar(
                total=len(work_packets),
                desc="ASTRO Vet ",
                unit="cand",
                enabled=use_bar,
            ) as pbar:
                promoted_n = 0
                rejected_n = 0
                if len(work_packets) > 1 and n_workers > 1:
                    sem = threading.Semaphore(n_workers)

                    def _vet_one(pkt: Mapping[str, Any]) -> Dict[str, Any]:
                        with sem:
                            return self._vet_and_record(pkt)

                    pool = ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="acdso-vet")
                    try:
                        fut_to_pkt: Dict[Future[Dict[str, Any]], Mapping[str, Any]] = {
                            pool.submit(_vet_one, pkt): pkt for pkt in work_packets
                        }
                        pending_v: Set[Future[Dict[str, Any]]] = set(fut_to_pkt.keys())
                        deadline_v: Optional[float] = (
                            (time.monotonic() + vet_timeout_s) if vet_timeout_s > 0.0 else None
                        )
                        while pending_v:
                            step_v: Optional[float]
                            if deadline_v is not None:
                                rem_v = deadline_v - time.monotonic()
                                if rem_v <= 0.0:
                                    break
                                step_v = min(1.0, rem_v) if pbar.active else rem_v
                            else:
                                step_v = 1.0 if pbar.active else None
                            done_v, pending_v = futures_wait(
                                pending_v,
                                timeout=step_v,
                                return_when=FIRST_COMPLETED,
                            )
                            if not done_v:
                                pbar.refresh()
                                continue
                            for fut in done_v:
                                res_v = fut.result()
                                results.append(res_v)
                                if bool(res_v.get("promoted")):
                                    promoted_n += 1
                                else:
                                    rejected_n += 1
                                pbar.update(1)
                                pbar.set_postfix_str(
                                    f"promoted={promoted_n}, rejected={rejected_n}, last=TIC {res_v['tic_id']}"
                                )
                        for fut in pending_v:
                            fut.cancel()
                            pkt = fut_to_pkt[fut]
                            tid_v = int(pkt["tic_id"])
                            results.append(
                                {
                                    "candidate_id": None,
                                    "tic_id": tid_v,
                                    "target_name": str(pkt.get("target_name") or f"TIC {tid_v}"),
                                    "promoted": False,
                                    "novelty_status": "VETTER_TIMEOUT",
                                    "failure_reasons": [f"AstroVetter timed out after {vet_timeout_s:.1f}s"],
                                    "published": None,
                                }
                            )
                            rejected_n += 1
                            pbar.update(1)
                            pbar.set_postfix_str(
                                f"promoted={promoted_n}, rejected={rejected_n}, timeout=TIC {tid_v}"
                            )
                    finally:
                        pool.shutdown(wait=False, cancel_futures=True)
                else:
                    for pkt in work_packets:
                        res_v = self._vet_and_record(pkt)
                        results.append(res_v)
                        if bool(res_v.get("promoted")):
                            promoted_n += 1
                        else:
                            rejected_n += 1
                        pbar.update(1)
                        pbar.set_postfix_str(
                            f"promoted={promoted_n}, rejected={rejected_n}, last=TIC {res_v['tic_id']}"
                        )

        return {
            "task": "astro_vet",
            "items_processed": len(results),
            "promoted_count": sum(1 for r in results if r["promoted"]),
            "results": results,
            "needs_backoff": len(results) == 0,
        }


class MinervaHarvesterAgent(BaseSwarmAgent):
    """Discovers MINERvA ME playlists (1A-1P), pulls subruns under disk guard, dispatches manifests."""

    name = "minerva_harvester"
    track = "minerva"

    def discover_playlists(self) -> int:
        """Scan configured MINERvA playlist directories and enqueue unseen subrun URIs."""
        total_inserted = 0
        for pdir in self.config.minerva_playlist_dirs:
            if not pdir.is_dir():
                continue
            for txt_file in sorted(pdir.glob("*.txt")):
                fname = txt_file.name
                m = _PLAYLIST_NAME_RE.search(fname)
                if m is None:
                    continue
                playlist = m.group(1)
                # Normalize e.g. minervame1a -> minervame1A
                playlist = "minervame1" + playlist[-1].upper()
                upper = fname.upper()
                if "_DATA" in upper or "DATA_" in upper:
                    stream_type = "DATA"
                elif "_MC" in upper or "MC_" in upper:
                    stream_type = "MC"
                else:
                    continue
                # Prioritize 1A highest, then 1B..1P
                letter_ord = ord(playlist[-1]) - ord("A")
                priority = max(100, 500 - letter_ord * 15)
                rows: List[Dict[str, Any]] = []
                for idx, raw_line in enumerate(txt_file.read_text(encoding="utf-8", errors="replace").splitlines()):
                    uri = raw_line.strip()
                    if not uri or uri.startswith("#"):
                        continue
                    rows.append(
                        {
                            "playlist": playlist,
                            "stream_type": stream_type,
                            "subrun_index": idx,
                            "xrootd_url": uri,
                            "priority": priority,
                        }
                    )
                total_inserted += self.blackboard.enqueue_minerva_subruns_bulk(rows)
        return total_inserted

    def _apply_directives(self, directives: Sequence[Dict[str, Any]]) -> int:
        inserted = 0
        for d in directives:
            if str(d.get("directive") or "").lower() != "queue_playlist":
                continue
            raw_payload = d.get("payload")
            payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
            playlist = str(payload.get("playlist") or "minervame1A")
            stream_type = str(payload.get("stream_type") or "MC").upper()
            priority = int(payload.get("priority") or 600)
            urls = payload.get("urls")
            if isinstance(urls, list):
                items = [
                    {
                        "playlist": playlist,
                        "stream_type": stream_type,
                        "subrun_index": idx,
                        "xrootd_url": str(u),
                        "priority": priority,
                    }
                    for idx, u in enumerate(urls)
                    if str(u).strip()
                ]
                inserted += self.blackboard.enqueue_minerva_subruns_bulk(items)
            elif payload.get("playlist_file"):
                pf = Path(str(payload["playlist_file"]))
                if pf.is_file():
                    lines = [ln.strip() for ln in pf.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]
                    max_sub = int(payload.get("max_subruns") or len(lines))
                    items = [
                        {
                            "playlist": playlist,
                            "stream_type": stream_type,
                            "subrun_index": idx,
                            "xrootd_url": u,
                            "priority": priority,
                        }
                        for idx, u in enumerate(lines[: max(1, max_sub)])
                    ]
                    inserted += self.blackboard.enqueue_minerva_subruns_bulk(items)
            else:
                # Auto-discover matching official playlist file for (playlist, stream_type)
                pl_low = playlist.strip().lower()
                st_tag = f"_{stream_type.strip().lower()}"
                found_lines: List[str] = []
                for pdir in self.config.minerva_playlist_dirs:
                    if not pdir.is_dir():
                        continue
                    for cand in sorted(pdir.glob("*.txt")):
                        cname = cand.name.lower()
                        if pl_low in cname and st_tag in cname and "1file" not in cname:
                            found_lines = [
                                ln.strip()
                                for ln in cand.read_text(encoding="utf-8", errors="replace").splitlines()
                                if ln.strip() and not ln.strip().startswith("#")
                            ]
                            break
                    if found_lines:
                        break
                if found_lines:
                    max_sub = int(payload.get("max_subruns") or len(found_lines))
                    items = [
                        {
                            "playlist": playlist,
                            "stream_type": stream_type,
                            "subrun_index": idx,
                            "xrootd_url": u,
                            "priority": priority,
                        }
                        for idx, u in enumerate(found_lines[: max(1, max_sub)])
                    ]
                    inserted += self.blackboard.enqueue_minerva_subruns_bulk(items)
        return inserted

    def _harvest_subrun(self, subrun: Mapping[str, Any]) -> Dict[str, Any]:
        item_id = int(subrun["id"])
        playlist = str(subrun["playlist"])
        stream_type = str(subrun["stream_type"]).upper()
        subrun_index = int(subrun["subrun_index"])
        uri = str(subrun["xrootd_url"])

        # Check disk guard before any download/cache write
        free_gb = _free_disk_gb(self.config.local_root)
        if free_gb < self.config.min_free_disk_gb:
            self.blackboard.complete_minerva_subrun(
                item_id,
                status="retry",
                last_error=f"Free disk {free_gb:.2f} GB < guard {self.config.min_free_disk_gb:.2f} GB",
            )
            return {"status": "deferred_low_disk", "playlist": playlist, "subrun_index": subrun_index}

        local_candidate = Path(uri)
        local_root_path: Optional[Path] = None
        pot_used = 0.0
        events_selected = 0
        transport = "local_file"

        if local_candidate.is_file():
            local_root_path = local_candidate
        else:
            parsed_name = Path(urllib.parse.urlparse(uri).path).name or f"{playlist}_{stream_type}_{subrun_index}.root"
            cached = self.config.minerva_opendata_root_dir / parsed_name
            if cached.is_file() and cached.stat().st_size > 0:
                local_root_path = cached
                transport = "local_cache"
            elif self.config.allow_remote_minerva:
                # Invoke real scripts/pull_minerva_phase2_data.py out-of-core streamer
                pull_script = self.config.resolved_repo_root() / "scripts" / "pull_minerva_phase2_data.py"
                if pull_script.is_file():
                    tmp_pl = self.config.local_root / "tmp_playlists"
                    tmp_pl.mkdir(parents=True, exist_ok=True)
                    one_pl = tmp_pl / f"{playlist}_{stream_type}_{subrun_index}.txt"
                    one_pl.write_text(uri + "\n", encoding="utf-8")
                    proc = subprocess.run(
                        [
                            os.environ.get("ACDSO_PYTHON_EXE") or sys.executable,
                            str(pull_script),
                            "--playlist",
                            str(one_pl),
                            "--output-dir",
                            str(self.config.minerva_opendata_root_dir),
                            "--channels-dir",
                            str(self.config.minerva_channels_dir),
                            "--max-files",
                            "1",
                            "--no-fetch-tables",
                        ],
                        check=False,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=900,
                        creationflags=no_window_creationflags(),
                    )
                    if proc.returncode == 0 and cached.is_file():
                        local_root_path = cached
                        transport = "pull_minerva_phase2_data"
                    else:
                        err_tail = (proc.stderr or proc.stdout or f"exit {proc.returncode}")[-400:]
                        self.blackboard.complete_minerva_subrun(
                            item_id,
                            status="retry",
                            last_error=f"pull_minerva_phase2_data failed: {err_tail}",
                        )
                        return {"status": "pull_failed", "playlist": playlist, "subrun_index": subrun_index, "error": err_tail}

        if local_root_path is None:
            self.blackboard.complete_minerva_subrun(
                item_id,
                status="retry",
                last_error="Remote pull disabled or local file unavailable",
            )
            return {"status": "unavailable", "playlist": playlist, "subrun_index": subrun_index}

        # Read genuine metadata if ROOT (uproot) or JSON manifest
        meta_extra: Dict[str, Any] = {}
        if local_root_path.suffix.lower() == ".json":
            try:
                manifest_json = json.loads(local_root_path.read_text(encoding="utf-8"))
                pot_used = _safe_float(manifest_json.get("pot_used"), 0.0) or 0.0
                events_selected = int(manifest_json.get("events_selected") or 0)
                meta_extra = dict(manifest_json)
            except Exception as exc:  # noqa: BLE001
                self.blackboard.complete_minerva_subrun(item_id, status="failed", last_error=str(exc))
                return {"status": "invalid_manifest", "error": str(exc)}
        else:
            try:
                phys_io = importlib.import_module("acdso.physics.io")
                info = phys_io.inspect_minerva_anatuple(str(local_root_path))
                pot_used = _extract_anatuple_pot(info)
                raw_reco = info.get("reco_tree")
                reco_info: Mapping[str, Any] = raw_reco if isinstance(raw_reco, Mapping) else {}
                events_selected = int(reco_info.get("num_entries") or 0)
                meta_extra = dict(info)
            except Exception as exc:  # noqa: BLE001
                meta_extra = {"inspect_warning": sanitize_clean_text(str(exc))}

        self.blackboard.complete_minerva_subrun(
            item_id,
            status="completed",
            pot_used=pot_used,
            events_selected=events_selected,
        )
        msg_payload: Dict[str, Any] = {
            "minerva_queue_id": item_id,
            "playlist": playlist,
            "stream_type": stream_type,
            "subrun_index": subrun_index,
            "xrootd_url": uri,
            "local_path": str(local_root_path),
            "transport": transport,
            "pot_used": pot_used,
            "events_selected": events_selected,
            "metadata": meta_extra,
        }
        msg_id = self.blackboard.publish_message(self.name, "minerva_physicist", "subrun_harvested", msg_payload)
        return {
            "status": "harvested",
            "playlist": playlist,
            "stream_type": stream_type,
            "subrun_index": subrun_index,
            "pot_used": pot_used,
            "events_selected": events_selected,
            "message_id": msg_id,
        }

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        discovered = self.discover_playlists()
        directed = self._apply_directives(directives)

        outcomes: List[Dict[str, Any]] = []
        processed = 0
        for _ in range(max(1, int(self.config.max_minerva_batch))):
            subrun = self.blackboard.claim_next_minerva_subrun()
            if subrun is None:
                break
            out = self._harvest_subrun(subrun)
            outcomes.append(out)
            if out.get("status") == "harvested":
                processed += 1

        return {
            "task": "minerva_harvest",
            "discovered_subruns": discovered,
            "directed_subruns": directed,
            "items_processed": processed,
            "outcomes": outcomes,
            "needs_backoff": processed == 0,
        }


class MinervaPhysicistAgent(BaseSwarmAgent):
    """Runs real acdso.physics unfolding, covariance, W-window, nuclear Targets 1-5 & fail-closed blinding."""

    name = "minerva_physicist"
    track = "minerva"

    def _analyze_playlist_milestone(
        self,
        playlist: str,
        harvested_packets: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        progress = self.blackboard.summarize_minerva_playlist_progress(playlist)
        grid = MultiplicityGridSpec.minerva_default()
        runner = BlindedCrossSectionGateRunner(
            grid,
            require_topic_clearance=True,
            gate0_advisory=False,
            unfolding_method="wiener_svd",
        )

        # Aggregate real kinematic arrays / histograms from harvested packets when present
        w_window_events = 0
        target_counts: Dict[str, int] = {name: 0 for name in PASSIVE_TARGET_REGION_NAMES}
        tracker_ch_count = 0
        sideband_us_count = 0
        sideband_ds_count = 0

        response_matrix: Optional[np.ndarray[Any, Any]] = None
        truth_counts: Optional[np.ndarray[Any, Any]] = None
        reco_signal_counts: Optional[np.ndarray[Any, Any]] = None
        inclusive_measured: Optional[np.ndarray[Any, Any]] = None
        inclusive_reference: Optional[np.ndarray[Any, Any]] = None
        inclusive_cov: Optional[np.ndarray[Any, Any]] = None
        branch_audit_ok = False

        for pkt in harvested_packets:
            raw_meta = pkt.get("metadata")
            meta: Mapping[str, Any] = raw_meta if isinstance(raw_meta, Mapping) else {}
            if meta.get("branch_audit_ok") or meta.get("genie_base_mc_present"):
                branch_audit_ok = True

            # Higher-resonance 1.4 <= W_exp < 1.8 GeV event accounting
            w_vals_raw = meta.get("w_exp_gev")
            if isinstance(w_vals_raw, list) and w_vals_raw:
                w_arr = np.asarray(w_vals_raw, dtype=np.float64)
                w_window_events += int(np.sum(np.isfinite(w_arr) & (w_arr >= 1.4) & (w_arr < 1.8)))
            elif meta.get("w_window_events") is not None:
                w_window_events += max(0, int(meta["w_window_events"]))

            # Passive nuclear Targets 1-5 + Tracker_CH + sideband classification via acdso.physics.targets
            vtx_x = meta.get("vtx_x_mm")
            vtx_y = meta.get("vtx_y_mm")
            vtx_z = meta.get("vtx_z_mm")
            if isinstance(vtx_x, list) and isinstance(vtx_y, list) and isinstance(vtx_z, list) and vtx_z:
                vx = np.asarray(vtx_x, dtype=np.float64)
                vy = np.asarray(vtx_y, dtype=np.float64)
                vz = np.asarray(vtx_z, dtype=np.float64)
                tracker_ch_count += int(np.sum(target_region_mask(vx, vy, vz, "tracker_ch")))
                for tname in PASSIVE_TARGET_REGION_NAMES:
                    if tname in MINERVA_TARGET_REGIONS:
                        target_counts[tname] += int(np.sum(target_region_mask(vx, vy, vz, tname)))
                # Count US/DS plastic sideband around Target 1 using official hexagonal-apothem masks
                us_mask, ds_mask = plastic_sideband_masks(
                    vx, vy, vz, "target_1", apply_transverse_sector=False
                )
                sideband_us_count += int(np.sum(us_mask))
                sideband_ds_count += int(np.sum(ds_mask))

            # Real response / closure arrays if present in harvested metadata
            if meta.get("response_matrix") is not None and meta.get("truth_counts") is not None:
                response_matrix = np.asarray(meta["response_matrix"], dtype=np.float64)
                truth_counts = np.asarray(meta["truth_counts"], dtype=np.float64)
                if meta.get("reco_signal_counts") is not None:
                    reco_signal_counts = np.asarray(meta["reco_signal_counts"], dtype=np.float64)
                else:
                    reco_signal_counts = response_matrix @ truth_counts

            if (
                meta.get("inclusive_measured") is not None
                and meta.get("inclusive_reference") is not None
                and meta.get("inclusive_covariance") is not None
            ):
                inclusive_measured = np.asarray(meta["inclusive_measured"], dtype=np.float64)
                inclusive_reference = np.asarray(meta["inclusive_reference"], dtype=np.float64)
                inclusive_cov = np.asarray(meta["inclusive_covariance"], dtype=np.float64)

        # Gate 0: Fail-closed branch/readiness audit
        gate0_verdict = runner.run_gate0(
            topic_cleared=True,
            branch_audit_report={
                "passed": branch_audit_ok,
                "missing_branches": [] if branch_audit_ok else ["masteranadev_branches_unverified"],
                "missing_groups": [] if branch_audit_ok else ["masteranadev_branches_unverified"],
            },
            notes=f"Autonomous swarm audit for {playlist}",
        )
        gate0_pass = bool(gate0_verdict.passed)

        # Gate 1: Inclusive benchmark comparison with full + shape-only covariance
        gate1_pass = False
        gate1_metrics: Dict[str, Any] = {"status": "awaiting_inclusive_spectrum"}
        if inclusive_measured is not None and inclusive_reference is not None and inclusive_cov is not None:
            g1 = runner.run_gate1(
                measured_inclusive_xsec=inclusive_measured,
                published_inclusive_xsec=inclusive_reference,
                published_inclusive_cov=inclusive_cov,
            )
            gate1_pass = bool(g1.passed)
            _shape_cv, shape_cov = compute_shape_only_covariance(inclusive_measured, inclusive_cov)
            chi2_info = correlated_chi2_summary(inclusive_reference, inclusive_measured, inclusive_cov)
            raw_abs = chi2_info.get("absolute")
            abs_chi2: Mapping[str, Any] = raw_abs if isinstance(raw_abs, Mapping) else {}
            gate1_metrics = {
                "passed": gate1_pass,
                "reduced_chi2": abs_chi2.get("reduced_chi2"),
                "shape_cov_trace": float(np.trace(shape_cov)),
                "summary": g1.to_dict(),
            }

        # Gate 2: Real Wiener-SVD (+A_C) vs D'Agostini unfolding closure
        gate2_pass = False
        gate2_metrics: Dict[str, Any] = {"status": "awaiting_geant4_response_matrix"}
        if response_matrix is not None and truth_counts is not None and reco_signal_counts is not None:
            n_cells = int(truth_counts.size)
            data_cov = np.diag(np.maximum(reco_signal_counts, 1.0))
            w_res = unfold_wiener_svd(
                reco_signal_counts,
                response_matrix,
                signal_prior=truth_counts,
                measured_cov=data_cov,
                reg_order=2,
                grid=grid if n_cells == grid.n_cells else None,
            )
            d_res = unfold_dagostini(
                reco_signal_counts,
                response_matrix,
                truth_prior=truth_counts,
                n_iterations=4,
            )
            ac_trace = float(np.trace(w_res.smearing_matrix)) if w_res.smearing_matrix is not None else 0.0
            rel_spread = float(
                np.mean(
                    np.abs(w_res.unfolded - d_res.unfolded)
                    / np.maximum(np.abs(truth_counts), 1.0)
                )
            )
            if n_cells == grid.n_cells:
                # Build exact migration count matrix M[m, t] = R[m, t] * truth[t]
                mig_counts = response_matrix * truth_counts[None, :]
                half_mig = 0.5 * mig_counts
                half_truth = 0.5 * truth_counts
                alt_truth = truth_counts * (1.0 + 0.08 * np.sin(np.linspace(0.0, math.pi, n_cells)))
                alt_reco = response_matrix @ alt_truth
                g2 = runner.run_gate2(
                    mig_counts,
                    truth_counts,
                    split_half=(half_mig, half_truth, half_mig, half_truth),
                    alternate_models={"alt_resonance_reweight": (alt_truth, alt_reco)},
                )
                gate2_pass = bool(g2.passed)
                gate2_metrics = {
                    "passed": gate2_pass,
                    "wiener_svd_ac_trace": ac_trace,
                    "wiener_vs_dagostini_rel_spread": rel_spread,
                    "gate2_verdict": g2.to_dict(),
                }
            else:
                gate2_metrics = {
                    "passed": False,
                    "wiener_svd_ac_trace": ac_trace,
                    "wiener_vs_dagostini_rel_spread": rel_spread,
                    "note": f"Response dimension {n_cells} != canonical 24-cell MINERvA grid; remaining blinded.",
                }

        # Strict fail-closed blinding verification
        blinding_verified = False
        unblinded = bool(runner.is_unblinded and gate0_pass and gate1_pass and gate2_pass)
        if not unblinded:
            try:
                zeros = np.zeros(runner.active_grid.n_cells, dtype=np.float64)
                eye = np.eye(runner.active_grid.n_cells, dtype=np.float64)
                runner.extract_unblinded_multiplicity(zeros, zeros, eye, 1.0, 1.0)
            except BlindingViolationError:
                blinding_verified = True

        # Passive nuclear Targets 1-5 ratios relative to active Tracker_CH (+ sideband check)
        denom = float(max(1, tracker_ch_count))
        nuclear_ratios = {k: round(float(v) / denom, 6) for k, v in target_counts.items()}
        sideband_sub = subtract_plastic_sideband(
            np.asarray([float(target_counts["target_1_fe"] + target_counts["target_1_pb"])]),
            np.asarray([float(sideband_us_count)]),
            np.asarray([float(sideband_ds_count)]),
            region_name="target_1",
        )

        summary_payload: Dict[str, Any] = {
            "playlist": playlist,
            "mc_subruns": progress["mc_subruns"],
            "data_subruns": progress["data_subruns"],
            "total_pot_data": progress["total_pot_data"],
            "total_pot_mc": progress["total_pot_mc"],
            "events_selected_total": progress["events_selected_total"],
            "w_window_1p4_to_1p8_gev_events": w_window_events,
            "tracker_ch_events": tracker_ch_count,
            "passive_target_counts": target_counts,
            "passive_target_to_ch_ratios": nuclear_ratios,
            "target1_sideband_subtracted": float(sideband_sub["total_net"]),
            "gate0_pass": gate0_pass,
            "gate1_pass": gate1_pass,
            "gate2_pass": gate2_pass,
            "unblinded": unblinded,
            "fail_closed_blinding_verified": blinding_verified,
            "gate1_metrics": gate1_metrics,
            "gate2_metrics": gate2_metrics,
        }

        local_dir_str: Optional[str] = None
        repo_dir_str: Optional[str] = None
        if self.publisher is not None and self.config.auto_publish_reports:
            run_id = f"{playlist.lower()}_mc{progress['mc_subruns']}_data{progress['data_subruns']}_{datetime_compact_utc()}"
            md = (
                f"## MINERvA Research Milestone: {playlist}\n\n"
                f"- **MC Subruns Completed**: {progress['mc_subruns']} (POT: {progress['total_pot_mc']:.3e})\n"
                f"- **DATA Subruns Completed**: {progress['data_subruns']} (POT: {progress['total_pot_data']:.3e})\n"
                f"- **Higher-Resonance Window (1.4 <= W_exp < 1.8 GeV) Events**: {w_window_events}\n"
                f"- **Active Tracker CH Events**: {tracker_ch_count}\n"
                f"- **Gates**: Gate 0={'PASS' if gate0_pass else 'HOLD'}, "
                f"Gate 1={'PASS' if gate1_pass else 'HOLD'}, "
                f"Gate 2={'PASS' if gate2_pass else 'HOLD'}\n"
                f"- **Blinding State**: {'UNBLINDED' if unblinded else 'BLINDED (FAIL-CLOSED VERIFIED)'}\n"
            )
            pub_res = self.publisher.publish_report(
                track="minerva",
                run_id=run_id,
                title=f"MINERvA {playlist} Analysis Milestone",
                summary_data=summary_payload,
                markdown_body=md,
                log_entry_summary=(
                    f"{playlist}: MC={progress['mc_subruns']} DATA={progress['data_subruns']} "
                    f"W_win={w_window_events} blinded={not unblinded}"
                ),
            )
            local_dir_str = str(pub_res.local_report_dir)
            repo_dir_str = str(pub_res.repo_report_dir)

        milestone_id = self.blackboard.record_minerva_milestone(
            {
                "playlist": playlist,
                "mc_subruns": progress["mc_subruns"],
                "data_subruns": progress["data_subruns"],
                "total_pot_data": progress["total_pot_data"],
                "total_pot_mc": progress["total_pot_mc"],
                "gate0_pass": gate0_pass,
                "gate1_pass": gate1_pass,
                "gate2_pass": gate2_pass,
                "unblinded": unblinded,
                "w_window_events": w_window_events,
                "local_report_dir": local_dir_str,
                "repo_report_dir": repo_dir_str,
                "summary_json": summary_payload,
            }
        )
        # Emit unexpected MINERvA detector/data-quality quirks to ScientificStrategistAgent
        quirk_notes: List[str] = []
        if not gate0_pass:
            quirk_notes.append("Gate 0 branch audit failed")
        if response_matrix is not None and not gate2_pass:
            quirk_notes.append("Gate 2 unfolding closure failed on supplied response matrix")
        if progress["events_selected_total"] > 0 and w_window_events == 0:
            quirk_notes.append("Zero events in higher-resonance 1.4 <= W_exp < 1.8 GeV window")
        if quirk_notes:
            self.blackboard.publish_message(
                self.name,
                "scientific_strategist",
                "detector_quirk",
                {
                    "domain": "minerva",
                    "anomaly_summary": f"MINERvA {playlist} milestone quirk: {'; '.join(quirk_notes)}",
                    "diagnostics": {
                        "playlist": playlist,
                        "milestone_id": milestone_id,
                        "gate0_pass": gate0_pass,
                        "gate1_pass": gate1_pass,
                        "gate2_pass": gate2_pass,
                        "w_window_events": w_window_events,
                        "tracker_ch_events": tracker_ch_count,
                        "passive_target_counts": target_counts,
                    },
                },
            )
        return {
            "milestone_id": milestone_id,
            "playlist": playlist,
            "gate0_pass": gate0_pass,
            "gate1_pass": gate1_pass,
            "gate2_pass": gate2_pass,
            "unblinded": unblinded,
            "w_window_events": w_window_events,
            "local_report_dir": local_dir_str,
            "repo_report_dir": repo_dir_str,
        }

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        msgs = self.blackboard.consume_messages(self.name, topic="subrun_harvested", limit=20)
        grouped: Dict[str, List[Mapping[str, Any]]] = {}
        for msg in msgs:
            payload = msg.get("payload")
            if isinstance(payload, Mapping):
                pl = str(payload.get("playlist") or "minervame1A")
                grouped.setdefault(pl, []).append(payload)

        for d in directives:
            if str(d.get("directive") or "").lower() == "analyze_milestone":
                raw_payload = d.get("payload")
                dir_payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
                pl = str(dir_payload.get("playlist") or "minervame1A")
                raw_meta = dir_payload.get("metadata")
                has_physics_payload = isinstance(raw_meta, Mapping) or any(
                    k in dir_payload
                    for k in ("response_matrix", "truth_counts", "w_exp_gev", "vtx_z_mm", "branch_audit_ok")
                )
                if has_physics_payload:
                    # Wrap flat physics payloads under 'metadata' if needed
                    pkt_for_pl: Mapping[str, Any] = (
                        dir_payload if isinstance(raw_meta, Mapping) else {"playlist": pl, "metadata": dict(dir_payload)}
                    )
                    grouped.setdefault(pl, []).append(pkt_for_pl)
                else:
                    # Strategic focus directive without raw data: record priority focus without
                    # synthesizing a bogus empty milestone or triggering a self-reinforcing quirk loop
                    self.blackboard.set_kv(
                        "minerva_strategic_focus",
                        {
                            "playlist": pl,
                            "focus": sanitize_clean_text(str(dir_payload.get("focus") or "")),
                            "source": sanitize_clean_text(str(dir_payload.get("source") or "directive")),
                            "updated_at_utc": utc_now_iso(),
                        },
                    )

        milestones: List[Dict[str, Any]] = []
        for pl, pkts in grouped.items():
            milestones.append(self._analyze_playlist_milestone(pl, pkts))

        return {
            "task": "minerva_physics",
            "items_processed": len(milestones),
            "milestones": milestones,
            "needs_backoff": len(milestones) == 0,
        }


class LiteratureSynthesizerAgent(BaseSwarmAgent):
    """Watches arXiv (MINERvA hep-ex/nucl-ex + TESS astro-ph.EP), triages via Ollama, publishes digests."""

    name = "literature_synthesizer"
    track = "literature"

    MINERVA_ARXIV_QUERY = (
        '(cat:hep-ex OR cat:nucl-ex) AND '
        '(all:MINERvA OR all:"neutrino-nucleus" OR all:"proton multiplicity" OR all:"resonance")'
    )
    ASTRO_ARXIV_QUERY = (
        'cat:astro-ph.EP AND (all:TESS OR all:Kepler OR all:"transit vetting" OR all:exoplanet)'
    )

    def _deterministic_triage(self, paper: Mapping[str, Any], track: str) -> str:
        text = f"{paper.get('title', '')} {paper.get('summary', '')}".lower()
        hits: List[str] = []
        keywords = (
            ("minerva", "multiplicity", "wiener-svd", "resonance", "nuclear target", "genie", "fsi", "2p2h", "cross section")
            if track == "minerva"
            else ("tess", "toi", "bls", "centroid", "eclipsing binary", "transit", "habitable", "kepler", "vetting")
        )
        for kw in keywords:
            if kw in text:
                hits.append(kw)
        score = min(10, 2 + len(hits) * 2)
        tags = ", ".join(hits) if hits else "general domain relevance"
        return f"relevance={score}/10 | track={track} | matched_signals={tags}"

    def _select_local_ollama_model(self) -> Tuple[Optional[str], Dict[str, Any]]:
        if not self.config.allow_ollama:
            return None, {"reachable": False, "reason": "disabled_by_config"}
        probe = probe_ollama_models(
            self.config.ollama_base_url,
            timeout_sec=self.config.ollama_probe_timeout_sec,
        )
        free_ram_gb, free_vram_mb = measure_runtime_free_memory()
        probe["free_ram_gb"] = round(free_ram_gb, 2)
        probe["free_vram_mb"] = round(free_vram_mb, 1)
        if not probe["reachable"]:
            return None, probe
        chosen = select_ollama_model_by_free_memory(
            probe["models"],
            free_ram_gb=free_ram_gb,
            free_vram_mb=free_vram_mb,
        )
        probe["selected_model"] = chosen
        return chosen, probe

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        selected_model, ollama_info = self._select_local_ollama_model()
        self.blackboard.set_kv("ollama_probe_status", ollama_info)

        new_papers = 0
        total_fetched = 0
        fetch_errors: List[str] = []

        if self.config.allow_remote_arxiv:
            for rel_track, query in (
                ("minerva", self.MINERVA_ARXIV_QUERY),
                ("astro", self.ASTRO_ARXIV_QUERY),
            ):
                try:
                    papers = fetch_arxiv_feed(
                        query,
                        arxiv_url=self.config.arxiv_url,
                        max_results=8,
                        timeout_sec=self.config.http_timeout_sec,
                    )
                    total_fetched += len(papers)
                    for paper in papers:
                        triage = self._deterministic_triage(paper, rel_track)
                        if selected_model is not None:
                            prompt = (
                                f"In 2 concise sentences, summarize how this {rel_track} paper impacts "
                                f"ACDSO discovery work:\nTitle: {paper['title']}\nAbstract: {paper['summary'][:700]}"
                            )
                            llm_note = _generate_ollama_summary(
                                self.config.ollama_base_url,
                                selected_model,
                                prompt,
                                timeout_sec=15.0,
                            )
                            if llm_note:
                                triage = f"{triage} | ollama({selected_model}): {llm_note[:400]}"
                        paper_record = dict(paper)
                        paper_record["relevance_track"] = rel_track
                        paper_record["llm_triage"] = triage
                        if self.blackboard.upsert_arxiv_paper(paper_record):
                            new_papers += 1
                except Exception as exc:  # noqa: BLE001
                    fetch_errors.append(f"{rel_track}:{sanitize_clean_text(str(exc))}")

        # Build executive digest (Ollama-assisted if reachable, deterministic fallback otherwise)
        snap = self.blackboard.snapshot(recent_limit=10)
        det_exec = (
            f"Swarm digest at {snap['timestamp_utc']}: "
            f"Exoplanet track audited {snap['astro_summary']['candidates_audited']} candidates "
            f"({snap['astro_summary']['candidates_promoted']} promoted, "
            f"{snap['astro_summary']['novel_promoted']} novel); "
            f"MINERvA track accumulated DATA POT={snap['minerva_summary']['total_pot_data']:.3e}, "
            f"MC POT={snap['minerva_summary']['total_pot_mc']:.3e}, "
            f"events={snap['minerva_summary']['events_selected_total']}; "
            f"arXiv catalog holds {snap['literature_summary']['papers_indexed']} papers "
            f"({new_papers} new this cycle)."
        )
        exec_summary = det_exec
        if selected_model is not None:
            llm_exec = _generate_ollama_summary(
                self.config.ollama_base_url,
                selected_model,
                f"Write a concise 3-sentence scientific progress briefing from these verified facts:\n{det_exec}",
                timeout_sec=15.0,
            )
            if llm_exec:
                exec_summary = f"{llm_exec}\n\nVerified Telemetry: {det_exec}"

        fused_plain = self.blackboard.get_kv("latest_fusion_plain_summary")
        if isinstance(fused_plain, str) and fused_plain.strip():
            exec_summary = f"{exec_summary}\n\nMulti-Model Fusion Strategy Briefing: {fused_plain.strip()}"

        published_digest: Optional[Dict[str, Any]] = None
        force_digest = any(str(d.get("directive") or "").lower() == "export_digest" for d in directives)
        if self.publisher is not None and (self.config.auto_publish_reports or force_digest):
            pub_res = self.publisher.publish_digest(snap, executive_summary=exec_summary)
            published_digest = pub_res.to_dict()

        out: Dict[str, Any] = {
            "task": "literature_synthesis",
            "items_processed": total_fetched + (1 if published_digest is not None else 0),
            "papers_fetched": total_fetched,
            "new_papers": new_papers,
            "ollama": ollama_info,
            "fetch_errors": fetch_errors,
            "digest_published": published_digest,
            "needs_backoff": False,
        }
        if self.config.allow_remote_arxiv and len(fetch_errors) >= 2 and total_fetched == 0:
            out["error"] = "; ".join(fetch_errors)
            out["needs_backoff"] = True
        return out


class ScientificStrategistAgent(BaseSwarmAgent):
    """Cognitive multi-model LLM Fusion strategist diagnosing quirks & proposing next questions.

    Strictly respects ACDSO's human-in-the-loop oversight invariant: NEVER overrides
    Gates 0-2 or blinding locks, and marks all quirk diagnoses with ``requires_human_review=True``.
    """

    name = "scientific_strategist"
    track = "strategist"

    def __init__(
        self,
        blackboard: SwarmBlackboard,
        publisher: Optional[SwarmReportPublisher] = None,
        config: Optional[SwarmAgentConfig] = None,
        *,
        fusion_engine: Optional[LocalLLMFusionEngine] = None,
    ) -> None:
        super().__init__(blackboard, publisher, config)
        if fusion_engine is not None:
            self.fusion_engine = fusion_engine
        else:
            fcfg = FusionConfig(
                ollama_base_url=self.config.ollama_base_url,
                probe_timeout_sec=self.config.ollama_probe_timeout_sec,
                allow_ollama=self.config.allow_ollama,
                openai_base_url=self.config.fusion_openai_base_url,
                openai_models=self.config.fusion_openai_models,
                workspace_root=self.config.resolved_repo_root(),
                parallel=self.config.fusion_parallel,
            )
            self.fusion_engine = LocalLLMFusionEngine(fcfg)

    def _safe_post_directives(self, questions: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        posted: List[Dict[str, Any]] = []
        allowed_targets = {
            "astro_hunter",
            "astro_vetter",
            "minerva_harvester",
            "minerva_physicist",
            "literature_synthesizer",
            "swarm_sentinel",
            "autoresearch_agent",
        }
        for q in questions[:3]:
            rec_dir = q.get("recommended_directive")
            if not isinstance(rec_dir, Mapping):
                continue
            target = str(rec_dir.get("target_agent") or "").strip().lower()
            directive = str(rec_dir.get("directive") or "").strip().lower()
            if target not in allowed_targets or not directive:
                continue
            if directive in FORBIDDEN_AUTONOMOUS_DIRECTIVES or "unblind" in directive or "bypass" in directive:
                continue
            if self.blackboard.has_pending_directive(target, directive):
                continue
            raw_payload = rec_dir.get("payload")
            payload = dict(raw_payload) if isinstance(raw_payload, Mapping) else {}
            if target == "autoresearch_agent":
                from acdso.autoresearch.spec import DOMAIN_NAMES, validate_directive_token

                ok_tok, _ = validate_directive_token(directive)
                if not ok_tok:
                    continue
                ar_dom = str(payload.get("domain") or "astro_detrend").strip().lower()
                if ar_dom not in DOMAIN_NAMES:
                    continue
                payload["domain"] = ar_dom
                payload["n_trials"] = max(1, min(5, int(payload.get("n_trials", 2))))
                payload["time_budget_s"] = max(10.0, min(60.0, float(payload.get("time_budget_s", 25.0))))
            payload["source"] = "scientific_strategist_fusion"
            payload["question"] = sanitize_clean_text(str(q.get("question") or ""))[:300]
            dir_id = self.blackboard.enqueue_directive(target, directive, payload)
            posted.append({"directive_id": dir_id, "target_agent": target, "directive": directive})
        return posted

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        quirk_msgs = self.blackboard.consume_messages(self.name, topic="detector_quirk", limit=5)
        quirk_requests: List[Dict[str, Any]] = []
        for msg in quirk_msgs:
            payload = msg.get("payload")
            if isinstance(payload, Mapping) and payload.get("anomaly_summary"):
                quirk_requests.append(dict(payload))

        force_strategy = False
        strategy_domain = "both"
        for d in directives:
            action = str(d.get("directive") or "").strip().lower()
            raw_p = d.get("payload")
            p: Mapping[str, Any] = raw_p if isinstance(raw_p, Mapping) else {}
            if action == "diagnose_quirk" and p.get("anomaly_summary"):
                quirk_requests.append(dict(p))
            elif action in ("propose_questions", "refresh_strategy"):
                force_strategy = True
                strategy_domain = str(p.get("domain") or "both")

        # 1. Diagnose unexpected detector/data-quality quirks posted on blackboard
        diagnoses: List[Dict[str, Any]] = []
        for qreq in quirk_requests:
            diag_raw = qreq.get("diagnostics")
            diag_map: Mapping[str, Any] = diag_raw if isinstance(diag_raw, Mapping) else {}
            fused_diag = self.fusion_engine.diagnose_detector_quirk(
                str(qreq["anomaly_summary"]),
                diagnostics_json=diag_map,
                domain=str(qreq.get("domain") or "minerva"),
                tier=self.config.fusion_tier,
            )
            diagnoses.append(fused_diag)

        if diagnoses:
            prev_raw = self.blackboard.get_kv("latest_fusion_quirk_diagnoses", [])
            prev_list = list(prev_raw) if isinstance(prev_raw, list) else []
            combined_diags = (diagnoses + prev_list)[:20]
            self.blackboard.set_kv("latest_fusion_quirk_diagnoses", combined_diags)

        # 2. Propose prioritized next scientific questions whenever new activity occurred or forced
        snap = self.blackboard.snapshot(recent_limit=10)
        watermark = {
            "astro_audited": snap["astro_summary"]["candidates_audited"],
            "minerva_milestones": len(snap["minerva_summary"]["recent_milestones"]),
            "papers_indexed": snap["literature_summary"]["papers_indexed"],
        }
        prev_watermark = self.blackboard.get_kv("strategist_watermark")
        activity_changed = prev_watermark != watermark or bool(diagnoses)

        strategy_result: Optional[Dict[str, Any]] = None
        posted_directives: List[Dict[str, Any]] = []
        published_report: Optional[Dict[str, Any]] = None

        if force_strategy or activity_changed:
            recent_papers = self.blackboard.list_arxiv_papers(limit=8)
            strategy_result = self.fusion_engine.propose_next_scientific_questions(
                snap,
                recent_papers,
                domain=strategy_domain,
                tier=self.config.fusion_tier,
            )
            self.blackboard.set_kv("strategist_watermark", watermark)
            self.blackboard.set_kv("latest_fusion_strategy", strategy_result)
            briefing = str(strategy_result.get("result", {}).get("plain_language_briefing") or "").strip()
            if briefing:
                self.blackboard.set_kv("latest_fusion_plain_summary", briefing)

            if self.config.fusion_auto_post_directives:
                qs = strategy_result.get("result", {}).get("questions", [])
                if isinstance(qs, list):
                    posted_directives = self._safe_post_directives(qs)

            # Publish fused cognitive summary + quirk diagnoses to BOTH local & repo reports
            if self.publisher is not None and self.config.auto_publish_reports:
                run_id = f"fusion_strategy_{datetime_compact_utc()}"
                md_lines: List[str] = [
                    "## Multi-Model LLM Fusion Strategy & Quirk Briefing",
                    "",
                    f"- **Backend**: {strategy_result.get('backend')}",
                    f"- **Participating Models**: {', '.join(strategy_result.get('participating_models', [])) or 'deterministic_fallback'}",
                    f"- **Agreement Score**: {strategy_result.get('agreement_score')}",
                    f"- **Directives Posted**: {len(posted_directives)}",
                    f"- **Quirks Diagnosed**: {len(diagnoses)}",
                    "- **Governance Invariant**: Overrides Gates 0-2 = False; Overrides Blinding = False",
                    "",
                    "### Plain-Language Briefing",
                    briefing or "Prioritized next scientific questions synthesized from current swarm blackboard.",
                    "",
                    "### Prioritized Scientific Questions",
                ]
                for q in strategy_result.get("result", {}).get("questions", []):
                    if isinstance(q, Mapping):
                        md_lines.append(
                            f"- **Q{q.get('rank', '?')} [{q.get('domain', 'both')}]**: {q.get('question', '')}"
                        )
                if diagnoses:
                    md_lines.append("")
                    md_lines.append("### Detector / Data-Quality Quirk Diagnoses (Requires Human Review)")
                    for diag in diagnoses:
                        d_res = diag.get("result", {})
                        md_lines.append(
                            f"- **[{d_res.get('domain', 'unknown')}]** {d_res.get('anomaly_summary', '')} "
                            f"(agreement={diag.get('agreement_score')}, requires_human_review=True)"
                        )
                pub_res = self.publisher.publish_report(
                    track="fusion",
                    run_id=run_id,
                    title="ACDSO Multi-Model LLM Fusion Scientific Strategy",
                    summary_data={
                        "backend": strategy_result.get("backend"),
                        "participating_models": strategy_result.get("participating_models", []),
                        "agreement_score": strategy_result.get("agreement_score"),
                        "quirks_diagnosed": len(diagnoses),
                        "directives_posted": posted_directives,
                        "strategy": strategy_result.get("result", {}),
                        "quirk_diagnoses": [d.get("result", {}) for d in diagnoses],
                        "human_oversight": {
                            "overrides_gates": False,
                            "overrides_blinding": False,
                            "requires_human_review": bool(diagnoses),
                        },
                    },
                    markdown_body="\n".join(md_lines),
                    log_entry_summary=(
                        f"Fusion ({strategy_result.get('backend')}): "
                        f"{len(strategy_result.get('result', {}).get('questions', []))} questions, "
                        f"{len(diagnoses)} quirks diagnosed"
                    ),
                )
                published_report = pub_res.to_dict()

        return {
            "task": "scientific_strategy_fusion",
            "items_processed": len(diagnoses) + (1 if strategy_result is not None else 0),
            "quirks_diagnosed": len(diagnoses),
            "diagnoses": diagnoses,
            "strategy": strategy_result,
            "posted_directives": posted_directives,
            "published_report": published_report,
            "needs_backoff": len(diagnoses) == 0 and strategy_result is None,
        }


class SwarmSentinelAgent(BaseSwarmAgent):
    """Disk-space guard (evicting rejected FITS & merged MINERvA ROOT files), stale claim recovery, health."""

    name = "swarm_sentinel"
    track = "sentinel"

    @staticmethod
    def _is_within_dir(path: Path, root: Path) -> bool:
        try:
            path.resolve().relative_to(root.resolve())
            return True
        except ValueError:
            return False

    def enforce_disk_guard(self, *, force_evict: bool = False) -> Dict[str, Any]:
        free_gb = _free_disk_gb(self.config.local_root)
        below_floor = free_gb < self.config.min_free_disk_gb
        evicted_files: List[str] = []
        bytes_reclaimed = 0

        if below_floor or force_evict:
            # 1. Evict raw FITS files of rejected (non-promoted) stars only
            for item in self.blackboard.get_evictable_astro_fits(limit=200):
                raw_path_val = item.get("raw_fits_path")
                if not raw_path_val:
                    continue
                fpath = Path(str(raw_path_val))
                if fpath.is_file() and fpath.suffix.lower() in (".fits", ".fit", ".fts"):
                    try:
                        fsize = int(fpath.stat().st_size)
                        fpath.unlink()
                        bytes_reclaimed += fsize
                        evicted_files.append(str(fpath))
                        self.blackboard.clear_astro_fits_path(int(item["id"]))
                    except OSError:
                        pass
                elif not fpath.exists():
                    self.blackboard.clear_astro_fits_path(int(item["id"]))

            # 2. Evict cached raw .root files of already-merged MINERvA subruns (never touching matrices/reports)
            allowed_root_dirs = (self.config.minerva_opendata_root_dir, self.config.local_root)
            for sub in self.blackboard.get_evictable_minerva_subruns(limit=200):
                uri = str(sub.get("xrootd_url") or "")
                if not uri:
                    continue
                seen_candidates: Dict[str, Path] = {}
                uri_path = Path(uri)
                if uri_path.suffix.lower() == ".root" and uri_path.is_file():
                    resolved_u = uri_path.resolve()
                    seen_candidates[os.path.normcase(str(resolved_u))] = resolved_u
                parsed_name = Path(urllib.parse.urlparse(uri).path).name
                if parsed_name.lower().endswith(".root"):
                    cached_root = self.config.minerva_opendata_root_dir / parsed_name
                    if cached_root.is_file():
                        resolved_c = cached_root.resolve()
                        seen_candidates[os.path.normcase(str(resolved_c))] = resolved_c
                for rpath in seen_candidates.values():
                    if not rpath.is_file():
                        continue
                    if not any(self._is_within_dir(rpath, root_d) for root_d in allowed_root_dirs):
                        continue
                    try:
                        fsize = int(rpath.stat().st_size)
                        rpath.unlink()
                        bytes_reclaimed += fsize
                        evicted_files.append(str(rpath))
                    except OSError:
                        pass

            # 3. Clean leftover .part partial downloads inside local_root
            if self.config.local_root.is_dir():
                for part_file in self.config.local_root.rglob("*.part"):
                    if part_file.is_file():
                        try:
                            age_sec = time.time() - part_file.stat().st_mtime
                            if age_sec > 3600.0 or force_evict:
                                fsize = int(part_file.stat().st_size)
                                part_file.unlink()
                                bytes_reclaimed += fsize
                                evicted_files.append(str(part_file))
                        except OSError:
                            pass

        status = {
            "checked_at_utc": utc_now_iso(),
            "free_disk_gb": round(free_gb, 3),
            "min_free_disk_gb": float(self.config.min_free_disk_gb),
            "below_floor": below_floor,
            "evicted_count": len(evicted_files),
            "bytes_reclaimed": bytes_reclaimed,
            "evicted_files": evicted_files[:50],
        }
        self.blackboard.set_kv("sentinel_disk_status", status)
        return status

    def run_periodic_canary_if_due(self, *, force: bool = False) -> Optional[Dict[str, Any]]:
        """Periodically run the quarantined Positive+Negative synthetic transit canary suite.

        Never writes into ``astro_candidates`` and never triggers real discovery banners.
        On any calibration drift (missed positive or falsely promoted negative), posts a
        ``detector_quirk`` message to ``scientific_strategist`` for diagnosis.
        """
        if not force and not self.config.enable_periodic_canary:
            return None
        interval = max(60.0, float(self.config.canary_interval_sec))
        initial_delay = max(0.0, float(self.config.canary_initial_delay_sec))
        now = time.time()
        last_ts_raw = self.blackboard.get_kv("sentinel_canary_last_epoch", None)
        last_ts = float(last_ts_raw) if isinstance(last_ts_raw, (int, float)) else None
        if not force and last_ts is None and initial_delay > 0.0:
            # Defer initial automatic canary so fast startup / 1-cycle runs stay non-blocking,
            # while 24/7 daemons auto-calibrate shortly after boot and every interval thereafter.
            self.blackboard.set_kv("sentinel_canary_last_epoch", round(now - interval + initial_delay, 3))
            return None
        if not force and last_ts is not None and (now - last_ts) < interval:
            return None

        run_count_raw = self.blackboard.get_kv("sentinel_canary_run_count", 0)
        run_count = int(run_count_raw) if isinstance(run_count_raw, (int, float)) else 0
        seed = 42 + run_count * 17

        from acdso.astro.canary import run_synthetic_canary_calibration

        report = run_synthetic_canary_calibration(
            seed=seed,
            max_workers=max(1, min(4, int(self.config.astro_workers) or 2)),
        )
        cal_dir = self.config.local_root / "canary_calibration"
        cal_dir.mkdir(parents=True, exist_ok=True)
        out_path = cal_dir / f"{report['run_id']}.json"
        out_path.write_text(strict_json_dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_path"] = str(out_path)
        report["interval_sec"] = interval

        self.blackboard.set_kv("sentinel_canary_last_epoch", round(now, 3))
        self.blackboard.set_kv("sentinel_canary_run_count", run_count + 1)
        self.blackboard.set_kv("sentinel_canary_status", report)

        prev_raw = self.blackboard.get_kv("sentinel_canary_history", [])
        prev_hist = list(prev_raw) if isinstance(prev_raw, list) else []
        compact = {
            "run_id": report["run_id"],
            "timestamp_utc": report["timestamp_utc"],
            "seed": report["seed"],
            "status": report["status"],
            "all_passed": report["all_passed"],
            "passed_cases": report["passed_cases"],
            "total_cases": report["total_cases"],
            "true_positive_rate": report["true_positive_rate"],
            "false_positive_rate": report["false_positive_rate"],
            "elapsed_sec": report["elapsed_sec"],
        }
        self.blackboard.set_kv("sentinel_canary_history", ([compact] + prev_hist)[:20])

        tpr_pct = float(report.get("true_positive_rate", 0.0)) * 100.0
        fpr_pct = float(report.get("false_positive_rate", 0.0)) * 100.0
        if bool(report.get("all_passed")):
            _console_log(
                self.config.console_progress,
                f"[CANARY] Calibration PASS: {report['passed_cases']}/{report['total_cases']} "
                f"(Pos TPR={tpr_pct:.0f}%, Neg FPR={fpr_pct:.0f}%, {report['elapsed_sec']:.1f}s, seed={seed}) "
                "[SYNTHETIC_QUARANTINED]",
            )
        else:
            failed_ids = ", ".join(str(x) for x in (report.get("failed_case_ids") or []))
            _console_log(
                self.config.console_progress,
                f"[CANARY] DRIFT ALERT: {report['passed_cases']}/{report['total_cases']} passed "
                f"(Pos TPR={tpr_pct:.0f}%, Neg FPR={fpr_pct:.0f}%, failed={failed_ids}) [SYNTHETIC_QUARANTINED]",
            )
            self.blackboard.publish_message(
                self.name,
                "scientific_strategist",
                "detector_quirk",
                {
                    "domain": "astro",
                    "anomaly_summary": (
                        f"Synthetic canary calibration drift detected ({report['passed_cases']}/{report['total_cases']}, "
                        f"failed={failed_ids}, TPR={tpr_pct:.1f}%, FPR={fpr_pct:.1f}%)."
                    ),
                    "diagnostics": report,
                },
            )
        return report

    def run_periodic_findings_sync_if_due(self, *, force: bool = False) -> Optional[Dict[str, Any]]:
        """Periodically clean/dedupe local SQLite findings and sync multi-PC catalog with GitHub."""
        if not force and not self.config.enable_findings_sync:
            return None
        interval = max(120.0, float(self.config.findings_sync_interval_sec))
        initial_delay = max(0.0, float(self.config.findings_sync_initial_delay_sec))
        now = time.time()
        last_ts_raw = self.blackboard.get_kv("sentinel_findings_sync_last_epoch", None)
        last_ts = float(last_ts_raw) if isinstance(last_ts_raw, (int, float)) else None
        if not force and last_ts is None and initial_delay > 0.0:
            self.blackboard.set_kv("sentinel_findings_sync_last_epoch", round(now - interval + initial_delay, 3))
            return None
        if not force and last_ts is not None and (now - last_ts) < interval:
            return None

        from acdso.swarm.findings_sync import clean_and_dedupe_blackboard, sync_findings_with_github

        self.blackboard.set_kv("sentinel_findings_sync_last_epoch", round(now, 3))
        if self.publisher is not None and self.config.auto_publish_reports:
            sync_res = sync_findings_with_github(
                self.blackboard,
                local_root=self.config.local_root,
                repo_root=self.config.resolved_repo_root(),
                publisher=self.publisher,
                push=bool(self.publisher.auto_git_push),
                clean_local=True,
                requeue_missing_tpf=True,
                import_remote=True,
            )
            fleet = sync_res.get("fleet") or {}
            _console_log(
                self.config.console_progress,
                f"[SYNC] Fleet SQLite clean/dedupe/sync complete (node={sync_res.get('node_id')}, "
                f"nodes={fleet.get('node_count', 1)}, verified={fleet.get('verified_promoted_count', 0)}, "
                f"audited={fleet.get('global_audited_tic_count', 0)}, pushed={sync_res.get('pushed')})",
            )
            return sync_res

        # Offline / no-publisher mode: still clean & dedupe local SQLite safely
        clean_res = clean_and_dedupe_blackboard(
            self.blackboard,
            requeue_missing_tpf=True,
            prune_duplicate_rows=True,
        )
        return {"ok": True, "mode": "local_clean_only", "clean_summary": clean_res}

    def step(self, directives: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        force_evict = any(str(d.get("directive") or "").lower() == "evict_cache" for d in directives)
        force_canary = any(
            str(d.get("directive") or "").lower() in ("run_canary", "canary_calibration")
            for d in directives
        )
        force_sync = any(
            str(d.get("directive") or "").lower() in ("sync_findings", "clean_dedupe_sync")
            for d in directives
        )
        disk_report = self.enforce_disk_guard(force_evict=force_evict)
        reclaimed = self.blackboard.reclaim_stale_claims(stale_after_sec=1800.0)
        canary_report: Optional[Dict[str, Any]] = None
        try:
            canary_report = self.run_periodic_canary_if_due(force=force_canary)
        except Exception as exc:  # noqa: BLE001
            self.blackboard.set_kv(
                "sentinel_canary_status",
                {
                    "calibration_kind": "SYNTHETIC_CANARY_CALIBRATION",
                    "quarantined_from_real_discoveries": True,
                    "timestamp_utc": utc_now_iso(),
                    "status": "ERROR",
                    "all_passed": False,
                    "error": sanitize_clean_text(str(exc)),
                },
            )
        sync_report: Optional[Dict[str, Any]] = None
        try:
            sync_report = self.run_periodic_findings_sync_if_due(force=force_sync)
        except Exception as exc:  # noqa: BLE001
            self.blackboard.set_kv(
                "last_findings_sync_status",
                {
                    "ok": False,
                    "synced_at_utc": utc_now_iso(),
                    "error": sanitize_clean_text(str(exc)),
                },
            )
        return {
            "task": "sentinel_health",
            "items_processed": int(disk_report["evicted_count"])
            + int(reclaimed["astro_reclaimed"])
            + int(reclaimed["minerva_reclaimed"])
            + (1 if canary_report is not None else 0)
            + (1 if sync_report is not None else 0),
            "disk": disk_report,
            "reclaimed_claims": reclaimed,
            "canary": canary_report,
            "findings_sync": sync_report,
            "needs_backoff": False,
        }
