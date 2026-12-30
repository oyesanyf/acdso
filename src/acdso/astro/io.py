"""Out-of-core TESS / Kepler / K2 FITS light-curve I/O and NASA MAST retrieval.

Design invariants:
- Zero fake/mocked fallback data: local FITS files are parsed via
  ``astropy.io.fits`` (``memmap=True``) when installed, seamlessly falling back
  to ACDSO's real pure-stdlib binary FITS BINTABLE parser
  (``acdso.physics.io._read_fits_stdlib``) with native endianness normalization.
- Preserves raw SPOC quality flags, momentum-dump timestamps (bit 5 = 32), and
  scattered-light counts (bit 12 = 4096) prior to quality stripping so Gate 0
  can audit transit-coincident spacecraft events.
- Supports bounded-memory streaming across multi-sector FITS directories via
  ``iter_fits_lightcurve_chunks``.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import importlib.util
import json
import math
import re
import ssl
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import pandas as pd

from acdso.physics.io import (
    _read_fits_hdu_header,
    _read_fits_stdlib,
    _to_native_endian,
)

# Official NASA TESS SPOC quality bitmask flags (Lightkurve / TESS Science Data Product Description)
TESS_DEFAULT_QUALITY_BITMASK: int = 7407
TESS_HARD_QUALITY_BITMASK: int = 8191
TESS_HARDEST_QUALITY_BITMASK: int = 65535
TESS_MOMENTUM_DUMP_BIT: int = 32  # Bit 5 (1-based bit 6): Reaction wheel desaturation / momentum dump
TESS_SCATTERED_LIGHT_BIT: int = 4096  # Bit 12 (1-based bit 13): Stray/scattered Earth+Moon light

_FITS_BLOCK_BYTES: int = 2880
_FITS_SUFFIXES: Tuple[str, ...] = (".fits", ".fit", ".fts")

_QUALITY_BITMASK_PRESETS: Dict[str, int] = {
    "none": 0,
    "default": TESS_DEFAULT_QUALITY_BITMASK,
    "hard": TESS_HARD_QUALITY_BITMASK,
    "hardest": TESS_HARDEST_QUALITY_BITMASK,
}


def resolve_quality_bitmask(quality_bitmask: Union[str, int]) -> int:
    """Resolve a named SPOC quality bitmask preset or explicit integer mask."""
    if isinstance(quality_bitmask, bool):
        return TESS_DEFAULT_QUALITY_BITMASK if quality_bitmask else 0
    if isinstance(quality_bitmask, int):
        if quality_bitmask < 0:
            raise ValueError(f"quality_bitmask must be non-negative (got {quality_bitmask})")
        return int(quality_bitmask)
    key = str(quality_bitmask).strip().lower()
    if key in _QUALITY_BITMASK_PRESETS:
        return _QUALITY_BITMASK_PRESETS[key]
    try:
        val = int(key, 0)
        if val < 0:
            raise ValueError(f"quality_bitmask must be non-negative (got {val})")
        return val
    except ValueError as exc:
        raise ValueError(
            f"Unknown quality_bitmask {quality_bitmask!r}. "
            f"Expected one of {sorted(_QUALITY_BITMASK_PRESETS)} or a non-negative integer."
        ) from exc


@dataclass
class LightCurveData:
    """Standardized astronomical light curve with quality and centroid audit metadata."""

    time: np.ndarray[Any, Any]
    flux: np.ndarray[Any, Any]
    flux_err: np.ndarray[Any, Any]
    quality: np.ndarray[Any, Any]
    raw_quality: np.ndarray[Any, Any]
    momentum_dump_times: np.ndarray[Any, Any]
    centroid_x: Optional[np.ndarray[Any, Any]] = None
    centroid_y: Optional[np.ndarray[Any, Any]] = None
    mission: str = "TESS"
    target_id: str = "UNKNOWN"
    time_system: str = "BTJD"
    sectors: Tuple[int, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_cadences(self) -> int:
        return int(self.time.size)

    @property
    def baseline_days(self) -> float:
        if self.time.size < 2:
            return 0.0
        return float(np.nanmax(self.time) - np.nanmin(self.time))

    @property
    def cadence_days(self) -> float:
        if self.time.size < 2:
            return 0.0
        diffs = np.asarray(np.diff(np.sort(self.time)), dtype=np.float64)
        pos = diffs[np.isfinite(diffs) & (diffs > 0.0)]
        return float(np.median(pos)) if pos.size > 0 else 0.0

    def slice_cadences(self, start: int, stop: int) -> LightCurveData:
        """Return a bounded slice of cadences preserving mission/target metadata."""
        t_sub = np.asarray(self.time[start:stop], dtype=np.float64)
        f_sub = np.asarray(self.flux[start:stop], dtype=np.float64)
        e_sub = np.asarray(self.flux_err[start:stop], dtype=np.float64)
        q_sub = np.asarray(self.quality[start:stop], dtype=np.int64)
        cx_sub = (
            np.asarray(self.centroid_x[start:stop], dtype=np.float64)
            if self.centroid_x is not None
            else None
        )
        cy_sub = (
            np.asarray(self.centroid_y[start:stop], dtype=np.float64)
            if self.centroid_y is not None
            else None
        )
        if t_sub.size > 0 and self.momentum_dump_times.size > 0:
            t_lo = float(np.min(t_sub))
            t_hi = float(np.max(t_sub))
            md_mask = (self.momentum_dump_times >= t_lo) & (self.momentum_dump_times <= t_hi)
            md_sub = np.asarray(self.momentum_dump_times[md_mask], dtype=np.float64)
        else:
            md_sub = np.zeros(0, dtype=np.float64)
        orig_kept = max(1, int(self.time.size))
        ratio = float(t_sub.size) / float(orig_kept)
        orig_raw = int(self.metadata.get("raw_cadences", max(self.raw_quality.size, orig_kept)))
        orig_fin = int(self.metadata.get("finite_cadences", orig_kept))
        orig_scat = int(self.metadata.get("scattered_light_count", 0))
        chunk_raw = max(int(t_sub.size), int(round(orig_raw * ratio))) if t_sub.size > 0 else 0
        chunk_fin = max(int(t_sub.size), min(chunk_raw, int(round(orig_fin * ratio)))) if t_sub.size > 0 else 0
        chunk_scat = min(chunk_raw, int(round(orig_scat * ratio))) if t_sub.size > 0 else 0

        meta = dict(self.metadata)
        meta["chunk_slice"] = [int(start), int(stop)]
        meta["raw_cadences"] = chunk_raw
        meta["finite_cadences"] = chunk_fin
        meta["finite_fraction"] = float(chunk_fin / max(1, chunk_raw)) if chunk_raw > 0 else 0.0
        meta["kept_cadences"] = int(t_sub.size)
        meta["quality_kept_fraction"] = float(t_sub.size / max(1, chunk_raw)) if chunk_raw > 0 else 0.0
        meta["scattered_light_count"] = chunk_scat
        meta["scattered_light_fraction"] = float(chunk_scat / max(1, chunk_raw)) if chunk_raw > 0 else 0.0
        return LightCurveData(
            time=t_sub,
            flux=f_sub,
            flux_err=e_sub,
            quality=q_sub,
            raw_quality=q_sub.copy(),
            momentum_dump_times=md_sub,
            centroid_x=cx_sub,
            centroid_y=cy_sub,
            mission=self.mission,
            target_id=self.target_id,
            time_system=self.time_system,
            sectors=self.sectors,
            metadata=meta,
        )

    def to_summary_dict(self) -> Dict[str, Any]:
        """Serialize compact non-array diagnostics for strict JSON audit trails."""
        return {
            "target_id": self.target_id,
            "mission": self.mission,
            "time_system": self.time_system,
            "sectors": [int(s) for s in self.sectors],
            "n_cadences": self.n_cadences,
            "baseline_days": self.baseline_days,
            "cadence_days": self.cadence_days,
            "cadence_minutes": self.cadence_days * 1440.0,
            "t_start": float(self.time[0]) if self.time.size > 0 else None,
            "t_end": float(self.time[-1]) if self.time.size > 0 else None,
            "n_momentum_dumps": int(self.momentum_dump_times.size),
            "has_centroids": bool(self.centroid_x is not None and self.centroid_y is not None),
            "metadata": dict(self.metadata),
        }


def _estimate_white_noise_err(flux: np.ndarray[Any, Any]) -> float:
    """Robustly estimate per-cadence white scatter via point-to-point MAD."""
    finite = flux[np.isfinite(flux)]
    if finite.size < 3:
        return 1e-4
    diffs = np.diff(finite)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    sigma = 1.4826 * mad / math.sqrt(2.0)
    if not math.isfinite(sigma) or sigma <= 0.0:
        std_v = float(np.std(finite))
        sigma = std_v if math.isfinite(std_v) and std_v > 0.0 else 1e-4
    return sigma


def _read_all_fits_headers_stdlib(path: Path) -> List[Dict[str, Any]]:
    """Read FITS headers from every HDU in ``path`` using pure stdlib."""
    headers: List[Dict[str, Any]] = []
    with path.open("rb") as fh:
        while True:
            hdr = _read_fits_hdu_header(fh)
            if hdr is None:
                break
            headers.append(hdr)
            naxis = int(hdr.get("NAXIS", 0))
            bitpix = abs(int(hdr.get("BITPIX", 8))) // 8
            pcount = int(hdr.get("PCOUNT", 0))
            gcount = int(hdr.get("GCOUNT", 1))
            if naxis == 0:
                data_bytes = 0
            else:
                prod = 1
                for ax in range(1, naxis + 1):
                    prod *= int(hdr.get(f"NAXIS{ax}", 0))
                data_bytes = bitpix * gcount * (pcount + prod)
            padded = ((data_bytes + _FITS_BLOCK_BYTES - 1) // _FITS_BLOCK_BYTES) * _FITS_BLOCK_BYTES
            if padded > 0:
                fh.seek(padded, 1)
    return headers


def write_fits_bintable_stdlib(
    data: Union[pd.DataFrame, Mapping[str, Any]],
    path: Union[str, Path],
    *,
    header_cards: Optional[Mapping[str, Any]] = None,
    extname: str = "LIGHTCURVE",
) -> Path:
    """Write a genuine big-endian binary FITS BINTABLE file using pure stdlib + NumPy.

    Compatible with both ``astropy.io.fits.open(..., memmap=True)`` and
    ``acdso.physics.io._read_fits_stdlib``. Supports custom primary header cards
    (e.g. ``TELESCOP``, ``TICID``, ``SECTOR``, ``OBJECT``, ``BJDREFI``).
    """
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df = data.copy() if isinstance(data, pd.DataFrame) else pd.DataFrame(dict(data))

    def _card(key: str, val: Any, *, force_str: bool = False) -> bytes:
        k = str(key).upper().ljust(8)[:8]
        if force_str or isinstance(val, str):
            raw_s = str(val).encode("ascii", errors="replace").decode("ascii")
            # FITS string card has 70 value bytes ("'...'") -> max 68 interior bytes;
            # never slice through an escaped single quote ('') or drop the closing quote.
            out_chars: List[str] = []
            cur_len = 0
            for ch in raw_s:
                piece = "''" if ch == "'" else ch
                if cur_len + len(piece) > 68:
                    break
                out_chars.append(piece)
                cur_len += len(piece)
            s_clean = "".join(out_chars)
            rendered = f"'{s_clean}'".ljust(20)
        elif isinstance(val, bool):
            rendered = ("T" if val else "F").rjust(20)
        elif isinstance(val, (int, np.integer)):
            rendered = str(int(val)).rjust(20)
        elif isinstance(val, (float, np.floating)):
            rendered = f"{float(val):.10G}".rjust(20)
        else:
            raw_s = str(val).encode("ascii", errors="replace").decode("ascii")
            out_chars = []
            cur_len = 0
            for ch in raw_s:
                piece = "''" if ch == "'" else ch
                if cur_len + len(piece) > 68:
                    break
                out_chars.append(piece)
                cur_len += len(piece)
            rendered = f"'{''.join(out_chars)}'".ljust(20)
        return f"{k}= {rendered}".ljust(80)[:80].encode("ascii", errors="replace")

    def _pad_block(raw: bytes, pad_byte: bytes) -> bytes:
        rem = len(raw) % _FITS_BLOCK_BYTES
        return raw if rem == 0 else raw + (pad_byte * (_FITS_BLOCK_BYTES - rem))

    primary_cards: List[bytes] = [
        _card("SIMPLE", True),
        _card("BITPIX", 8),
        _card("NAXIS", 0),
        _card("EXTEND", True),
    ]
    reserved_primary = {"SIMPLE", "BITPIX", "NAXIS", "EXTEND", "END"}
    if header_cards:
        for k, v in header_cards.items():
            ku = str(k).upper().strip()
            if ku and ku not in reserved_primary and v is not None:
                primary_cards.append(_card(ku, v))
    primary_cards.append(b"END".ljust(80))
    primary_hdr = _pad_block(b"".join(primary_cards), b" ")

    col_specs: List[Tuple[str, str, np.dtype[Any]]] = []
    row_width = 0
    for col in df.columns:
        cname = str(col)
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            dt: np.dtype[Any] = np.dtype("?")
            col_specs.append((cname, "1L", dt))
            row_width += 1
        elif pd.api.types.is_integer_dtype(s):
            vals_int = s.to_numpy()
            if vals_int.dtype == np.int32 or (
                vals_int.size > 0
                and int(np.min(vals_int)) >= -2_147_483_648
                and int(np.max(vals_int)) <= 2_147_483_647
                and cname.upper() in ("QUALITY", "SAP_QUALITY", "CADENCENO")
            ):
                dt = np.dtype(">i4")
                col_specs.append((cname, "1J", dt))
                row_width += 4
            else:
                dt = np.dtype(">i8")
                col_specs.append((cname, "1K", dt))
                row_width += 8
        elif pd.api.types.is_numeric_dtype(s):
            if s.to_numpy().dtype == np.float32:
                dt = np.dtype(">f4")
                col_specs.append((cname, "1E", dt))
                row_width += 4
            else:
                dt = np.dtype(">f8")
                col_specs.append((cname, "1D", dt))
                row_width += 8
        else:
            encoded = [str("" if pd.isna(v) else v).encode("ascii", errors="replace") for v in s.tolist()]
            max_len = max([len(b) for b in encoded] + [1])
            dt = np.dtype(f"S{max_len}")
            col_specs.append((cname, f"{max_len}A", dt))
            row_width += max_len

    ext_cards: List[bytes] = [
        _card("XTENSION", "BINTABLE", force_str=True),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", row_width),
        _card("NAXIS2", len(df)),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", len(col_specs)),
        _card("EXTNAME", extname, force_str=True),
    ]
    if header_cards:
        for k in ("TELESCOP", "INSTRUME", "OBJECT", "TICID", "SECTOR", "QUARTER", "BJDREFI", "BJDREFF", "TIMESYS"):
            if k in header_cards and header_cards[k] is not None:
                ext_cards.append(_card(k, header_cards[k]))
    for idx, (cname, tform, _dt) in enumerate(col_specs, start=1):
        ext_cards.append(_card(f"TTYPE{idx}", cname, force_str=True))
        ext_cards.append(_card(f"TFORM{idx}", tform, force_str=True))
    ext_cards.append(b"END".ljust(80))
    ext_hdr = _pad_block(b"".join(ext_cards), b" ")

    n_rows = len(df)
    if n_rows > 0 and col_specs:
        struct_dtype = np.dtype([(cname, dt) for cname, _tf, dt in col_specs])
        buf = np.empty(n_rows, dtype=struct_dtype)
        for cname, tform, dt in col_specs:
            if tform.endswith("A"):
                width = dt.itemsize
                buf[cname] = [
                    str("" if pd.isna(v) else v).encode("ascii", errors="replace")[:width].ljust(width, b" ")
                    for v in df[cname].tolist()
                ]
            elif tform == "1L":
                buf[cname] = df[cname].to_numpy(dtype=bool)
            elif tform == "1J":
                buf[cname] = df[cname].to_numpy(dtype=np.int32).astype(">i4")
            elif tform == "1K":
                buf[cname] = df[cname].to_numpy(dtype=np.int64).astype(">i8")
            elif tform == "1E":
                buf[cname] = df[cname].to_numpy(dtype=np.float32).astype(">f4")
            else:
                buf[cname] = df[cname].to_numpy(dtype=np.float64).astype(">f8")
        payload = buf.tobytes()
    else:
        payload = b""

    dst.write_bytes(primary_hdr + ext_hdr + _pad_block(payload, b"\x00"))
    return dst


def _extract_header_metadata(
    primary_hdr: Mapping[str, Any],
    ext_hdr: Mapping[str, Any],
    path: Path,
) -> Tuple[str, str, str, Tuple[int, ...], Dict[str, Any]]:
    def _get(key: str) -> Any:
        val = ext_hdr.get(key)
        if val is None or val == "":
            val = primary_hdr.get(key)
        return val

    raw_mission = str(_get("TELESCOP") or _get("MISSION") or "").strip().upper()
    if "TESS" in raw_mission:
        mission = "TESS"
    elif "KEPLER" in raw_mission:
        mission = "K2" if str(_get("CAMPAIGN") or "").strip() else "Kepler"
    elif "K2" in raw_mission:
        mission = "K2"
    elif raw_mission:
        mission = raw_mission
    else:
        mission = "TESS" if "tess" in path.name.lower() else "UNKNOWN"

    tic_id = _get("TICID")
    kep_id = _get("KEPLERID")
    obj_name = _get("OBJECT")
    if tic_id is not None and str(tic_id).strip():
        target_id = f"TIC {str(tic_id).strip()}"
    elif kep_id is not None and str(kep_id).strip():
        target_id = f"KIC {str(kep_id).strip()}"
    elif obj_name is not None and str(obj_name).strip():
        target_id = str(obj_name).strip()
    else:
        target_id = path.stem

    bjdrefi = _get("BJDREFI")
    if bjdrefi is not None:
        try:
            bjd_i = int(round(float(bjdrefi)))
            if bjd_i == 2457000:
                time_system = "BTJD"
            elif bjd_i == 2454833:
                time_system = "BKJD"
            else:
                time_system = f"BJD-{bjd_i}"
        except (TypeError, ValueError):
            time_system = "BTJD" if mission == "TESS" else "DAYS"
    else:
        time_system = "BTJD" if mission == "TESS" else ("BKJD" if mission in ("Kepler", "K2") else "DAYS")

    sectors: List[int] = []
    for key in ("SECTOR", "QUARTER", "CAMPAIGN"):
        s_val = _get(key)
        if s_val is not None:
            try:
                sectors.append(int(s_val))
                break
            except (TypeError, ValueError):
                pass
    if not sectors:
        m_sec = re.search(r"-s(\d{4})-", path.name.lower())
        if m_sec:
            sectors.append(int(m_sec.group(1)))

    meta_hdr: Dict[str, Any] = {
        "source_file": str(path),
        "object": str(obj_name).strip() if obj_name is not None else target_id,
    }
    for k in ("TELESCOP", "INSTRUME", "TICID", "KEPLERID", "SECTOR", "QUARTER", "CAMPAIGN", "BJDREFI", "BJDREFF", "TESSMAG", "TEFF", "RADIUS"):
        v = _get(k)
        if v is not None:
            meta_hdr[k.lower()] = v
    return mission, target_id, time_system, tuple(sorted(set(sectors))), meta_hdr


def _load_fits_columns_astropy(
    path: Path,
) -> Tuple[Dict[str, np.ndarray[Any, Any]], Dict[str, Any], Dict[str, Any]]:
    fits: Any = importlib.import_module("astropy.io.fits")
    with fits.open(str(path), memmap=True) as hdul:
        primary_hdr = {str(k): hdul[0].header[k] for k in hdul[0].header.keys() if k and k not in ("COMMENT", "HISTORY", "")}
        chosen_hdu: Any = None
        for hdu in hdul:
            if str(hdu.header.get("EXTNAME", "")).strip().upper() == "LIGHTCURVE" and hdu.data is not None:
                chosen_hdu = hdu
                break
        if chosen_hdu is None:
            for hdu in hdul:
                if hdu.data is not None and isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                    chosen_hdu = hdu
                    break
        if chosen_hdu is None:
            raise ValueError(f"No readable LIGHTCURVE or BINTABLE HDU found in FITS file: {path}")

        ext_hdr = {
            str(k): chosen_hdu.header[k]
            for k in chosen_hdu.header.keys()
            if k and k not in ("COMMENT", "HISTORY", "")
        }
        cols: Dict[str, np.ndarray[Any, Any]] = {}
        col_names = list(getattr(chosen_hdu.columns, "names", ()) or ())
        for cname in col_names:
            raw_arr = np.asarray(chosen_hdu.data[cname])
            if raw_arr.ndim == 1:
                cols[str(cname)] = _to_native_endian(raw_arr)
        return cols, primary_hdr, ext_hdr


def _load_fits_columns_stdlib(
    path: Path,
) -> Tuple[Dict[str, np.ndarray[Any, Any]], Dict[str, Any], Dict[str, Any]]:
    headers = _read_all_fits_headers_stdlib(path)
    primary_hdr = headers[0] if headers else {}
    chosen_idx: Optional[int] = None
    for idx, hdr in enumerate(headers):
        if str(hdr.get("EXTNAME", "")).strip().upper() == "LIGHTCURVE":
            chosen_idx = idx
            break
    if chosen_idx is None:
        for idx, hdr in enumerate(headers):
            if str(hdr.get("XTENSION", "")).strip().upper() in ("BINTABLE", "TABLE"):
                chosen_idx = idx
                break
    ext_hdr = headers[chosen_idx] if (chosen_idx is not None and chosen_idx < len(headers)) else {}
    df = _read_fits_stdlib(path, hdu_index=chosen_idx)
    cols: Dict[str, np.ndarray[Any, Any]] = {}
    for col in df.columns:
        arr = df[col].to_numpy()
        cols[str(col)] = _to_native_endian(arr)
    return cols, primary_hdr, ext_hdr


def _lookup_col(
    cols: Mapping[str, np.ndarray[Any, Any]],
    candidates: Sequence[str],
) -> Optional[Tuple[str, np.ndarray[Any, Any]]]:
    by_upper = {k.upper(): (k, v) for k, v in cols.items()}
    for cand in candidates:
        hit = by_upper.get(cand.upper())
        if hit is not None:
            return hit
    return None


def load_fits_lightcurve(
    path: Union[str, Path],
    *,
    flux_column: str = "PDCSAP_FLUX",
    quality_bitmask: Union[str, int] = "default",
    normalize: bool = True,
    use_astropy: Optional[bool] = None,
) -> LightCurveData:
    """Load a TESS / Kepler / K2 FITS light curve with quality stripping and audit metadata.

    Uses ``astropy.io.fits`` (``memmap=True``) when installed (unless ``use_astropy=False``),
    and falls back to ACDSO's pure-stdlib binary FITS BINTABLE parser
    (``acdso.physics.io._read_fits_stdlib``) when ``astropy`` is unavailable.
    """
    fpath = Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"Light-curve FITS file not found: {fpath}")

    bitmask_int = resolve_quality_bitmask(quality_bitmask)

    reader_used = "stdlib"
    cols: Dict[str, np.ndarray[Any, Any]]
    primary_hdr: Dict[str, Any]
    ext_hdr: Dict[str, Any]

    if use_astropy is False:
        cols, primary_hdr, ext_hdr = _load_fits_columns_stdlib(fpath)
    else:
        try:
            cols, primary_hdr, ext_hdr = _load_fits_columns_astropy(fpath)
            reader_used = "astropy"
        except ImportError:
            if use_astropy is True:
                raise ImportError(
                    "astropy is required when use_astropy=True. Install with: pip install \"acdso[astro]\""
                )
            cols, primary_hdr, ext_hdr = _load_fits_columns_stdlib(fpath)
            reader_used = "stdlib"

    time_hit = _lookup_col(cols, ("TIME", "BTJD", "BJD", "BKJD", "T"))
    if time_hit is None:
        raise KeyError(f"TIME column not found in {fpath}. Available columns: {sorted(cols.keys())}")
    time_col_name, time_raw_arr = time_hit
    time_raw = np.asarray(time_raw_arr, dtype=np.float64).ravel()

    flux_candidates: List[str] = [flux_column]
    if flux_column.upper() == "PDCSAP_FLUX":
        flux_candidates.extend(["SAP_FLUX", "FLUX"])
    elif flux_column.upper() == "SAP_FLUX":
        flux_candidates.extend(["PDCSAP_FLUX", "FLUX"])
    flux_hit = _lookup_col(cols, flux_candidates)
    if flux_hit is None:
        raise KeyError(
            f"Flux column {flux_column!r} not found in {fpath}. Available columns: {sorted(cols.keys())}"
        )
    flux_col_used, flux_raw_arr = flux_hit
    flux_raw = np.asarray(flux_raw_arr, dtype=np.float64).ravel()

    err_candidates = [f"{flux_col_used}_ERR", "PDCSAP_FLUX_ERR", "SAP_FLUX_ERR", "FLUX_ERR", "ERR"]
    err_hit = _lookup_col(cols, err_candidates)
    if err_hit is not None:
        err_raw = np.asarray(err_hit[1], dtype=np.float64).ravel()
    else:
        err_raw = np.full_like(flux_raw, np.nan, dtype=np.float64)

    qual_hit = _lookup_col(cols, ("QUALITY", "SAP_QUALITY"))
    if qual_hit is not None:
        raw_quality = np.nan_to_num(np.asarray(qual_hit[1], dtype=np.float64).ravel(), nan=0.0).astype(np.int64)
    else:
        raw_quality = np.zeros(time_raw.size, dtype=np.int64)

    cx_hit = _lookup_col(cols, ("MOM_CENTR1", "PSF_CENTR1", "CENTROID_X"))
    cy_hit = _lookup_col(cols, ("MOM_CENTR2", "PSF_CENTR2", "CENTROID_Y"))
    cx_raw = np.asarray(cx_hit[1], dtype=np.float64).ravel() if cx_hit is not None else None
    cy_raw = np.asarray(cy_hit[1], dtype=np.float64).ravel() if cy_hit is not None else None

    # Preserve momentum-dump timestamps BEFORE quality masking (Gate 0 audit)
    md_mask = np.isfinite(time_raw) & ((raw_quality & TESS_MOMENTUM_DUMP_BIT) != 0)
    momentum_dump_times = np.sort(np.asarray(time_raw[md_mask], dtype=np.float64))
    scattered_light_count = int(np.sum((raw_quality & TESS_SCATTERED_LIGHT_BIT) != 0))

    finite_mask = np.isfinite(time_raw) & np.isfinite(flux_raw)
    quality_mask = (raw_quality & bitmask_int) == 0
    keep = finite_mask & quality_mask

    raw_n = int(time_raw.size)
    finite_n = int(np.sum(finite_mask))
    kept_n = int(np.sum(keep))
    if kept_n == 0:
        raise ValueError(
            f"No valid finite cadences remained in {fpath} after quality_bitmask={bitmask_int} "
            f"(raw_cadences={raw_n}, finite_cadences={finite_n})."
        )

    time_kept = np.asarray(time_raw[keep], dtype=np.float64)
    flux_kept = np.asarray(flux_raw[keep], dtype=np.float64)
    err_kept = np.asarray(err_raw[keep], dtype=np.float64)
    qual_kept = np.asarray(raw_quality[keep], dtype=np.int64)
    cx_kept = np.asarray(cx_raw[keep], dtype=np.float64) if cx_raw is not None else None
    cy_kept = np.asarray(cy_raw[keep], dtype=np.float64) if cy_raw is not None else None

    order = np.argsort(time_kept, kind="mergesort")
    time_kept = time_kept[order]
    flux_kept = flux_kept[order]
    err_kept = err_kept[order]
    qual_kept = qual_kept[order]
    if cx_kept is not None:
        cx_kept = cx_kept[order]
    if cy_kept is not None:
        cy_kept = cy_kept[order]

    # Fill any missing/non-positive flux_err entries with robust MAD estimate
    bad_err = (~np.isfinite(err_kept)) | (err_kept <= 0.0)
    if bool(np.any(bad_err)):
        fallback_sigma = _estimate_white_noise_err(flux_kept)
        err_kept = np.where(bad_err, fallback_sigma, err_kept)

    norm_scale = 1.0
    if normalize:
        med = float(np.median(flux_kept))
        if not math.isfinite(med) or med <= 0.0:
            raise ValueError(f"Cannot normalize light curve with non-positive median flux ({med}) in {fpath}.")
        norm_scale = med
        flux_kept = flux_kept / norm_scale
        err_kept = err_kept / norm_scale

    mission, target_id, time_system, sectors, meta_hdr = _extract_header_metadata(primary_hdr, ext_hdr, fpath)
    meta_hdr.update(
        {
            "reader": reader_used,
            "time_column": time_col_name,
            "flux_column": flux_col_used,
            "quality_bitmask": int(bitmask_int),
            "raw_cadences": raw_n,
            "finite_cadences": finite_n,
            "finite_fraction": float(finite_n / max(1, raw_n)),
            "kept_cadences": kept_n,
            "quality_kept_fraction": float(kept_n / max(1, raw_n)),
            "momentum_dump_count": int(momentum_dump_times.size),
            "scattered_light_count": scattered_light_count,
            "scattered_light_fraction": float(scattered_light_count / max(1, raw_n)),
            "normalized": bool(normalize),
            "normalization_median": float(norm_scale),
        }
    )

    return LightCurveData(
        time=time_kept,
        flux=flux_kept,
        flux_err=err_kept,
        quality=qual_kept,
        raw_quality=raw_quality,
        momentum_dump_times=momentum_dump_times,
        centroid_x=cx_kept,
        centroid_y=cy_kept,
        mission=mission,
        target_id=target_id,
        time_system=time_system,
        sectors=sectors,
        metadata=meta_hdr,
    )


def stitch_lightcurves(
    lightcurves: Sequence[LightCurveData],
    *,
    normalize_each: bool = True,
) -> LightCurveData:
    """Stitch multiple sector/quarter ``LightCurveData`` objects into one sorted light curve."""
    non_empty = [lc for lc in lightcurves if lc.n_cadences > 0]
    if not non_empty:
        raise ValueError("Cannot stitch an empty sequence of light curves.")
    if len(non_empty) == 1 and not normalize_each:
        return non_empty[0]

    times_list: List[np.ndarray[Any, Any]] = []
    flux_list: List[np.ndarray[Any, Any]] = []
    err_list: List[np.ndarray[Any, Any]] = []
    qual_list: List[np.ndarray[Any, Any]] = []
    raw_qual_list: List[np.ndarray[Any, Any]] = []
    md_list: List[np.ndarray[Any, Any]] = []
    has_centroids = all(lc.centroid_x is not None and lc.centroid_y is not None for lc in non_empty)
    cx_list: List[np.ndarray[Any, Any]] = []
    cy_list: List[np.ndarray[Any, Any]] = []
    sectors_all: List[int] = []
    source_files: List[str] = []
    raw_cadences_sum = 0
    finite_cadences_sum = 0
    scattered_sum = 0

    for lc in non_empty:
        f = np.asarray(lc.flux, dtype=np.float64)
        e = np.asarray(lc.flux_err, dtype=np.float64)
        if normalize_each:
            med = float(np.median(f))
            if math.isfinite(med) and med > 0.0:
                f = f / med
                e = e / med
        times_list.append(np.asarray(lc.time, dtype=np.float64))
        flux_list.append(f)
        err_list.append(e)
        qual_list.append(np.asarray(lc.quality, dtype=np.int64))
        raw_qual_list.append(np.asarray(lc.raw_quality, dtype=np.int64))
        if lc.momentum_dump_times.size > 0:
            md_list.append(np.asarray(lc.momentum_dump_times, dtype=np.float64))
        if has_centroids and lc.centroid_x is not None and lc.centroid_y is not None:
            # Subtract per-sector median centroid so multi-sector offsets do not bias centroid vetting
            cx_arr = np.asarray(lc.centroid_x, dtype=np.float64)
            cy_arr = np.asarray(lc.centroid_y, dtype=np.float64)
            cx_fin = cx_arr[np.isfinite(cx_arr)]
            cy_fin = cy_arr[np.isfinite(cy_arr)]
            cx_med = float(np.median(cx_fin)) if cx_fin.size > 0 else 0.0
            cy_med = float(np.median(cy_fin)) if cy_fin.size > 0 else 0.0
            cx_list.append(cx_arr - cx_med)
            cy_list.append(cy_arr - cy_med)
        sectors_all.extend(lc.sectors)
        src = lc.metadata.get("source_file")
        if src:
            source_files.append(str(src))
        raw_cadences_sum += int(lc.metadata.get("raw_cadences", lc.raw_quality.size))
        finite_cadences_sum += int(lc.metadata.get("finite_cadences", lc.n_cadences))
        scattered_sum += int(lc.metadata.get("scattered_light_count", 0))

    time_cat = np.concatenate(times_list)
    flux_cat = np.concatenate(flux_list)
    err_cat = np.concatenate(err_list)
    qual_cat = np.concatenate(qual_list)
    raw_qual_cat = np.concatenate(raw_qual_list)
    md_cat = np.sort(np.unique(np.concatenate(md_list))) if md_list else np.zeros(0, dtype=np.float64)

    order = np.argsort(time_cat, kind="mergesort")
    time_cat = time_cat[order]
    flux_cat = flux_cat[order]
    err_cat = err_cat[order]
    qual_cat = qual_cat[order]
    cx_cat = np.concatenate(cx_list)[order] if has_centroids else None
    cy_cat = np.concatenate(cy_list)[order] if has_centroids else None

    first = non_empty[0]
    meta = dict(first.metadata)
    meta.update(
        {
            "stitched_count": len(non_empty),
            "source_files": source_files,
            "raw_cadences": raw_cadences_sum,
            "finite_cadences": finite_cadences_sum,
            "finite_fraction": float(finite_cadences_sum / max(1, raw_cadences_sum)),
            "kept_cadences": int(time_cat.size),
            "quality_kept_fraction": float(time_cat.size / max(1, raw_cadences_sum)),
            "momentum_dump_count": int(md_cat.size),
            "scattered_light_count": scattered_sum,
            "scattered_light_fraction": float(scattered_sum / max(1, raw_cadences_sum)),
            "normalized": True,
        }
    )

    return LightCurveData(
        time=time_cat,
        flux=flux_cat,
        flux_err=err_cat,
        quality=qual_cat,
        raw_quality=raw_qual_cat,
        momentum_dump_times=md_cat,
        centroid_x=cx_cat,
        centroid_y=cy_cat,
        mission=first.mission,
        target_id=first.target_id,
        time_system=first.time_system,
        sectors=tuple(sorted(set(sectors_all))),
        metadata=meta,
    )


def _expand_fits_paths(paths: Union[str, Path, Sequence[Union[str, Path]]]) -> List[Path]:
    raw_list: List[Path]
    if isinstance(paths, (str, Path)):
        raw_list = [Path(paths)]
    else:
        raw_list = [Path(p) for p in paths]

    resolved: List[Path] = []
    for item in raw_list:
        if item.is_dir():
            found = sorted(
                p for p in item.rglob("*") if p.is_file() and p.suffix.lower() in _FITS_SUFFIXES
            )
            resolved.extend(found)
        elif item.is_file():
            resolved.append(item)
        else:
            raise FileNotFoundError(f"FITS path not found: {item}")
    if not resolved:
        raise FileNotFoundError(f"No FITS files ({_FITS_SUFFIXES}) found in: {paths}")
    return resolved


def iter_fits_lightcurve_chunks(
    paths: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    max_cadences_per_chunk: int = 25_000,
    flux_column: str = "PDCSAP_FLUX",
    quality_bitmask: Union[str, int] = "default",
    normalize: bool = True,
    use_astropy: Optional[bool] = None,
) -> Iterator[LightCurveData]:
    """Stream one or many FITS light curves in bounded-memory cadence chunks."""
    if max_cadences_per_chunk < 1:
        raise ValueError(f"max_cadences_per_chunk must be >= 1 (got {max_cadences_per_chunk})")

    file_list = _expand_fits_paths(paths)
    buffer_lcs: List[LightCurveData] = []
    buffer_count = 0

    for fpath in file_list:
        lc = load_fits_lightcurve(
            fpath,
            flux_column=flux_column,
            quality_bitmask=quality_bitmask,
            normalize=normalize,
            use_astropy=use_astropy,
        )
        # If this file alone exceeds max_cadences_per_chunk, flush pending buffer then slice directly
        if lc.n_cadences >= max_cadences_per_chunk:
            if buffer_lcs:
                yield stitch_lightcurves(buffer_lcs, normalize_each=False)
                buffer_lcs.clear()
                buffer_count = 0
            for start in range(0, lc.n_cadences, max_cadences_per_chunk):
                stop = min(start + max_cadences_per_chunk, lc.n_cadences)
                yield lc.slice_cadences(start, stop)
            continue

        if buffer_count + lc.n_cadences > max_cadences_per_chunk and buffer_lcs:
            yield stitch_lightcurves(buffer_lcs, normalize_each=False)
            buffer_lcs.clear()
            buffer_count = 0

        buffer_lcs.append(lc)
        buffer_count += lc.n_cadences

    if buffer_lcs:
        yield stitch_lightcurves(buffer_lcs, normalize_each=False)


def _safe_target_dirname(target: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", target.strip()).strip("_-")
    return cleaned.lower() or "target"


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


def _mast_invoke(payload: Mapping[str, Any], timeout_s: float = 30.0) -> Dict[str, Any]:
    """Invoke the official NASA STScI MAST Portal REST API v0 (HTTPS)."""
    encoded = urllib.parse.urlencode({"request": json.dumps(dict(payload))}).encode("utf-8")
    req = urllib.request.Request(
        "https://mast.stsci.edu/api/v0/invoke",
        data=encoded,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "text/plain",
            "User-Agent": "ACDSO-Astro/2.1 (NASA-MAST-Client)",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s, context=_get_ssl_context()) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    try:
        parsed: Any = json.loads(raw)
    except json.JSONDecodeError as exc:
        preview = raw[:200].replace("\n", " ")
        raise RuntimeError(
            f"MAST API returned non-JSON response for service={payload.get('service')!r}: {preview!r}"
        ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected MAST API response type: {type(parsed).__name__}")
    return {str(k): v for k, v in parsed.items()}


def _download_mast_uri(data_uri: str, dst_path: Path, timeout_s: float = 60.0) -> Path:
    if dst_path.is_file() and dst_path.stat().st_size > 2880:
        return dst_path
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + urllib.parse.quote(data_uri, safe="/:")
    req = urllib.request.Request(url, headers={"User-Agent": "ACDSO-Astro/2.1 (NASA-MAST-Client)"})
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout_s, context=_get_ssl_context()) as resp:
        data = resp.read()
    tmp_path.write_bytes(data)
    tmp_path.replace(dst_path)
    return dst_path


def _fetch_mast_via_stsci_rest(
    target: str,
    *,
    mission: str,
    author: str,
    sector: Optional[Union[int, Sequence[int]]],
    exptime: Optional[Union[float, int, str]],
    target_cache: Path,
    max_sectors: Optional[int],
    timeout_s: float = 30.0,
) -> List[Path]:
    """Download official NASA MAST SPOC FITS light curves via STScI Portal REST API."""
    m_tic = re.search(r"tic\s*[-_]?\s*(\d+)", target, re.IGNORECASE)
    if m_tic:
        tic_num = str(int(m_tic.group(1)))
        filters: List[Dict[str, Any]] = [
            {"paramName": "obs_collection", "values": [mission.upper()]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
            {"paramName": "target_name", "values": [tic_num]},
        ]
        if author:
            filters.append({"paramName": "provenance_name", "values": [author.upper()]})
        caom_res = _mast_invoke(
            {
                "service": "Mast.Caom.Filtered",
                "format": "json",
                "pagesize": 50000,
                "page": 1,
                "params": {
                    "columns": "obsid,obs_id,target_name,t_exptime,sequence_number,dataURL,provenance_name",
                    "filters": filters,
                },
            },
            timeout_s=timeout_s,
        )
    else:
        # Resolve astronomical name to sky coordinates via MAST Name Lookup (format must be inside params)
        name_res = _mast_invoke(
            {
                "service": "Mast.Name.Lookup",
                "params": {"input": target, "format": "json"},
            },
            timeout_s=timeout_s,
        )
        resolved = name_res.get("resolvedCoordinate") or []
        if not resolved:
            raise ValueError(f"MAST Name Lookup could not resolve target {target!r}.")
        ra = float(resolved[0]["ra"])
        dec = float(resolved[0]["decl"])
        tol_dec = 0.01
        tol_ra = tol_dec / max(0.05, abs(math.cos(math.radians(dec))))
        filters_pos: List[Dict[str, Any]] = [
            {"paramName": "obs_collection", "values": [mission.upper()]},
            {"paramName": "dataproduct_type", "values": ["timeseries"]},
        ]
        if author:
            filters_pos.append({"paramName": "provenance_name", "values": [author.upper()]})
        if (ra - tol_ra) >= 0.0 and (ra + tol_ra) <= 360.0:
            # Indexed s_ra/s_dec range query avoids slow STScI spatial stored-procedure timeouts
            filters_pos.append({"paramName": "s_ra", "values": [{"min": ra - tol_ra, "max": ra + tol_ra}]})
            filters_pos.append({"paramName": "s_dec", "values": [{"min": dec - tol_dec, "max": dec + tol_dec}]})
            caom_res = _mast_invoke(
                {
                    "service": "Mast.Caom.Filtered",
                    "format": "json",
                    "pagesize": 50000,
                    "page": 1,
                    "params": {
                        "columns": "obsid,obs_id,target_name,t_exptime,sequence_number,dataURL,provenance_name,s_ra,s_dec",
                        "filters": filters_pos,
                    },
                }
            )
        else:
            caom_res = _mast_invoke(
                {
                    "service": "Mast.Caom.Filtered.Position",
                    "format": "json",
                    "pagesize": 50000,
                    "page": 1,
                    "params": {
                        "columns": "*",
                        "filters": filters_pos,
                        "position": f"{ra:.6f}, {dec:.6f}, {tol_dec}",
                    },
                }
            )
        # If multiple nearby targets fell inside the 0.01 deg box, keep the closest target_name
        raw_pos_rows = list(caom_res.get("data") or [])
        if raw_pos_rows and any(r.get("s_ra") is not None and r.get("s_dec") is not None for r in raw_pos_rows):
            cos_d = max(0.05, abs(math.cos(math.radians(dec))))
            best_tname: Optional[str] = None
            best_dist_sq = float("inf")
            for r in raw_pos_rows:
                try:
                    dra = (float(r["s_ra"]) - ra) * cos_d
                    ddec = float(r["s_dec"]) - dec
                    d2 = dra * dra + ddec * ddec
                    if d2 < best_dist_sq and r.get("target_name"):
                        best_dist_sq = d2
                        best_tname = str(r["target_name"])
                except (KeyError, TypeError, ValueError):
                    continue
            if best_tname is not None:
                caom_res["data"] = [r for r in raw_pos_rows if str(r.get("target_name")) == best_tname]

    rows = list(caom_res.get("data") or [])
    if not rows:
        raise ValueError(f"No MAST {mission}/{author} timeseries observations found for {target!r}.")

    wanted_sectors: Optional[set[int]] = None
    if sector is not None:
        wanted_sectors = {int(sector)} if isinstance(sector, int) else {int(s) for s in sector}

    def _matches_exptime(row_exp: Any) -> bool:
        if exptime is None:
            return True
        try:
            exp_val = float(row_exp)
            target_exp = float(exptime)
            return abs(exp_val - target_exp) <= max(5.0, 0.15 * target_exp)
        except (TypeError, ValueError):
            return True

    # Select unique observations per sector, preferring exact cadence match
    by_sector: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        sec_raw = row.get("sequence_number")
        try:
            sec_i = int(sec_raw) if sec_raw is not None else -1
        except (TypeError, ValueError):
            sec_i = -1
        if wanted_sectors is not None and sec_i not in wanted_sectors:
            continue
        if not _matches_exptime(row.get("t_exptime")):
            continue
        url = str(row.get("dataURL") or "")
        if not url.lower().endswith("_lc.fits"):
            # Skip non-LC timeseries (e.g. fast 20s unless requested, or TPFs)
            if not url.lower().endswith("lc.fits"):
                continue
        if sec_i not in by_sector or url.lower().endswith("-s_lc.fits"):
            by_sector[sec_i] = row

    if not by_sector and exptime is not None:
        # Relax exptime filter if exact cadence unavailable
        for row in rows:
            sec_raw = row.get("sequence_number")
            try:
                sec_i = int(sec_raw) if sec_raw is not None else -1
            except (TypeError, ValueError):
                sec_i = -1
            if wanted_sectors is not None and sec_i not in wanted_sectors:
                continue
            url = str(row.get("dataURL") or "")
            if url.lower().endswith("lc.fits") and sec_i not in by_sector:
                by_sector[sec_i] = row

    selected_rows = [by_sector[k] for k in sorted(by_sector.keys())]
    if max_sectors is not None and max_sectors > 0:
        selected_rows = selected_rows[:max_sectors]
    if not selected_rows:
        raise ValueError(
            f"No matching MAST FITS light curves found for target={target!r} (sector={sector!r}, exptime={exptime!r})."
        )

    download_jobs: List[Tuple[str, Path]] = []
    for row in selected_rows:
        data_uri = str(row.get("dataURL") or "").strip()
        if not data_uri:
            obsid = row.get("obsid")
            if obsid is None:
                continue
            prod_res = _mast_invoke(
                {
                    "service": "Mast.Caom.Products",
                    "format": "json",
                    "pagesize": 50000,
                    "page": 1,
                    "params": {"obsid": str(obsid)},
                },
                timeout_s=timeout_s,
            )
            for pr in prod_res.get("data") or []:
                uri_p = str(pr.get("dataURI") or "")
                if uri_p.lower().endswith("_lc.fits"):
                    data_uri = uri_p
                    break
        if data_uri:
            fname = data_uri.rsplit("/", 1)[-1]
            download_jobs.append((data_uri, target_cache / fname))

    if not download_jobs:
        raise RuntimeError(f"Could not resolve downloadable FITS URIs from MAST for target={target!r}.")

    # Bounded concurrent download of multi-sector FITS files with non-blocking timeout cleanup
    dl_timeout = max(30.0, float(timeout_s) * 2.0)
    n_workers = min(4, len(download_jobs))
    if n_workers > 1:
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
        try:
            futs = [pool.submit(_download_mast_uri, uri, dst, dl_timeout) for uri, dst in download_jobs]
            done, not_done = concurrent.futures.wait(futs, timeout=max(45.0, dl_timeout * 1.5))
            if not_done:
                for nf in not_done:
                    nf.cancel()
                if not done:
                    raise TimeoutError(f"MAST FITS download timed out for target={target!r}.")
            paths_out: List[Path] = []
            for f in futs:
                if f in done:
                    paths_out.append(f.result())
            if not paths_out:
                raise TimeoutError(f"MAST FITS download returned no completed files for target={target!r}.")
            return paths_out
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    return [_download_mast_uri(uri, dst, dl_timeout) for uri, dst in download_jobs]


def fetch_mast_lightcurve(
    target: str,
    *,
    mission: str = "TESS",
    author: str = "SPOC",
    sector: Optional[Union[int, Sequence[int]]] = None,
    exptime: Optional[Union[float, int, str]] = 120,
    cache_dir: Optional[Union[str, Path]] = None,
    flux_column: str = "PDCSAP_FLUX",
    quality_bitmask: Union[str, int] = "default",
    normalize: bool = True,
    max_sectors: Optional[int] = None,
    allow_rest_fallback: bool = False,
    check_remote_sectors: bool = False,
    prefer_rest: bool = False,
    timeout_s: float = 30.0,
) -> LightCurveData:
    """Download (or load cached) NASA MAST SPOC light-curve FITS files via ``lightkurve``.

    Caches real FITS files inside ``cache_dir`` so subsequent runs are offline-reproducible.
    Raises a clear ``ImportError`` with ``pip install "acdso[astro]"`` instructions if
    ``lightkurve`` is not installed (unless ``allow_rest_fallback=True``). If ``lightkurve``
    is installed but blocked by an OS DLL policy (e.g. Windows Smart App Control blocking
    ``astropy._wcs``), seamlessly falls back to the official NASA STScI MAST Portal REST API
    to download the exact same official SPOC FITS files.
    """
    target_cache: Optional[Path] = None
    if cache_dir is not None:
        target_cache = Path(cache_dir) / _safe_target_dirname(target)
        target_cache.mkdir(parents=True, exist_ok=True)
        cached_fits = (
            []
            if check_remote_sectors
            else sorted(
                p for p in target_cache.rglob("*") if p.is_file() and p.suffix.lower() in _FITS_SUFFIXES
            )
        )
        if cached_fits:
            wanted_sectors: Optional[set[int]] = None
            if sector is not None:
                wanted_sectors = {int(sector)} if isinstance(sector, int) else {int(s) for s in sector}

            want_fast = False
            try:
                want_fast = exptime is not None and float(exptime) <= 30.0
            except (TypeError, ValueError):
                want_fast = False

            def _cache_priority(p: Path) -> Tuple[int, str]:
                low = p.name.lower()
                is_fast = ("fast-lc" in low) or ("fast_lc" in low)
                if want_fast:
                    return (0 if is_fast else 1, low)
                if low.endswith("-s_lc.fits"):
                    return (0, low)
                return (1 if not is_fast else 2, low)

            by_sector_cache: Dict[int, Path] = {}
            untagged_cache: List[Path] = []
            for cf in sorted(cached_fits, key=_cache_priority):
                m_sec = re.search(r"-s(\d{4})-", cf.name.lower())
                if m_sec is not None:
                    sec_num = int(m_sec.group(1))
                    if wanted_sectors is not None and sec_num not in wanted_sectors:
                        continue
                    if sec_num not in by_sector_cache:
                        by_sector_cache[sec_num] = cf
                elif wanted_sectors is None:
                    untagged_cache.append(cf)

            if wanted_sectors is not None:
                # Require EVERY requested sector to be present in cache before returning a cache hit
                cache_complete = wanted_sectors.issubset(by_sector_cache.keys())
                selected_cached = [by_sector_cache[s] for s in sorted(wanted_sectors)] if cache_complete else []
            else:
                selected_cached = [by_sector_cache[s] for s in sorted(by_sector_cache.keys())] + untagged_cache

            if max_sectors is not None and max_sectors > 0:
                selected_cached = selected_cached[:max_sectors]
            if selected_cached:
                loaded = [
                    load_fits_lightcurve(
                        cf,
                        flux_column=flux_column,
                        quality_bitmask=quality_bitmask,
                        normalize=normalize,
                    )
                    for cf in selected_cached
                ]
                stitched = stitch_lightcurves(loaded, normalize_each=normalize)
                stitched.metadata["mast_cache_hit"] = True
                stitched.metadata["mast_query_target"] = target
                return stitched

    if prefer_rest:
        rest_cache = target_cache if target_cache is not None else (Path.cwd() / ".acdso_mast_cache" / _safe_target_dirname(target))
        rest_cache.mkdir(parents=True, exist_ok=True)
        try:
            rest_paths = _fetch_mast_via_stsci_rest(
                target,
                mission=mission,
                author=author,
                sector=sector,
                exptime=exptime,
                target_cache=rest_cache,
                max_sectors=max_sectors,
                timeout_s=timeout_s,
            )
            loaded_rest = [
                load_fits_lightcurve(
                    p,
                    flux_column=flux_column,
                    quality_bitmask=quality_bitmask,
                    normalize=normalize,
                )
                for p in rest_paths
            ]
            stitched_rest = stitch_lightcurves(loaded_rest, normalize_each=normalize)
            stitched_rest.metadata["mast_cache_hit"] = False
            stitched_rest.metadata["mast_query_target"] = target
            stitched_rest.metadata["mast_transport"] = "stsci_rest_api"
            return stitched_rest
        except Exception:
            if not allow_rest_fallback or importlib.util.find_spec("lightkurve") is None:
                raise

    lk: Any = None
    lk_spec_present = importlib.util.find_spec("lightkurve") is not None
    try:
        lk = importlib.import_module("lightkurve")
    except ImportError as exc:
        if lk_spec_present or allow_rest_fallback:
            rest_cache = target_cache if target_cache is not None else (Path.cwd() / ".acdso_mast_cache" / _safe_target_dirname(target))
            rest_cache.mkdir(parents=True, exist_ok=True)
            rest_paths = _fetch_mast_via_stsci_rest(
                target,
                mission=mission,
                author=author,
                sector=sector,
                exptime=exptime,
                target_cache=rest_cache,
                max_sectors=max_sectors,
                timeout_s=timeout_s,
            )
            loaded_rest = [
                load_fits_lightcurve(
                    p,
                    flux_column=flux_column,
                    quality_bitmask=quality_bitmask,
                    normalize=normalize,
                )
                for p in rest_paths
            ]
            stitched_rest = stitch_lightcurves(loaded_rest, normalize_each=normalize)
            stitched_rest.metadata["mast_cache_hit"] = False
            stitched_rest.metadata["mast_query_target"] = target
            stitched_rest.metadata["mast_transport"] = "stsci_rest_api"
            return stitched_rest
        raise ImportError(
            "Fetching live NASA MAST light curves requires 'lightkurve' and 'astropy'. "
            "Install optional astronomy extras with: pip install \"acdso[astro]\""
        ) from exc

    # Cap astroquery.mast socket timeout so lightkurve never hangs indefinitely
    try:
        aq_mast: Any = importlib.import_module("astroquery.mast")
        if hasattr(aq_mast, "conf") and hasattr(aq_mast.conf, "timeout"):
            aq_mast.conf.timeout = min(60, max(5, int(round(timeout_s))))
    except Exception:  # noqa: BLE001
        pass

    search_kwargs: Dict[str, Any] = {"mission": mission}
    if author:
        search_kwargs["author"] = author
    if sector is not None:
        search_kwargs["sector"] = sector
    if exptime is not None:
        search_kwargs["exptime"] = exptime

    search_res = lk.search_lightcurve(target, **search_kwargs)
    if len(search_res) == 0 and exptime is not None:
        # Retry without cadence filter if 2-minute SPOC cadence is unavailable for this target
        search_kwargs.pop("exptime", None)
        search_res = lk.search_lightcurve(target, **search_kwargs)
    if len(search_res) == 0:
        raise ValueError(
            f"No MAST light curves found for target={target!r} (mission={mission!r}, author={author!r}, sector={sector!r})."
        )

    if max_sectors is not None and max_sectors > 0 and len(search_res) > max_sectors:
        search_res = search_res[:max_sectors]

    dl_dir = str(target_cache) if target_cache is not None else None
    lcc = search_res.download_all(download_dir=dl_dir)
    if lcc is None or len(lcc) == 0:
        raise RuntimeError(f"MAST download returned no light curves for target={target!r}.")

    downloaded_paths: List[Path] = []
    for item in lcc:
        fname = getattr(item, "filename", None)
        if fname and Path(str(fname)).is_file():
            downloaded_paths.append(Path(str(fname)))

    if downloaded_paths:
        # Deduplicate while preserving sector order
        unique_paths = list(dict.fromkeys(downloaded_paths))
        loaded = [
            load_fits_lightcurve(
                p,
                flux_column=flux_column,
                quality_bitmask=quality_bitmask,
                normalize=normalize,
            )
            for p in unique_paths
        ]
        stitched = stitch_lightcurves(loaded, normalize_each=normalize)
        stitched.metadata["mast_cache_hit"] = False
        stitched.metadata["mast_query_target"] = target
        return stitched

    # Fallback: read directly from downloaded LightCurveCollection objects if filenames were in-memory
    lcs_mem: List[LightCurveData] = []
    for item in lcc:
        t_arr = np.asarray(item.time.value, dtype=np.float64)
        f_col = flux_column.lower()
        if hasattr(item, f_col):
            f_arr = np.asarray(getattr(item, f_col).value, dtype=np.float64)
        else:
            f_arr = np.asarray(item.flux.value, dtype=np.float64)
        e_arr = np.asarray(item.flux_err.value, dtype=np.float64)
        q_raw = (
            np.asarray(item.quality.value, dtype=np.int64)
            if hasattr(item, "quality") and item.quality is not None
            else np.zeros(t_arr.size, dtype=np.int64)
        )
        mask_bits = resolve_quality_bitmask(quality_bitmask)
        md_times = np.sort(t_arr[np.isfinite(t_arr) & ((q_raw & TESS_MOMENTUM_DUMP_BIT) != 0)])
        keep = np.isfinite(t_arr) & np.isfinite(f_arr) & ((q_raw & mask_bits) == 0)
        t_k = t_arr[keep]
        f_k = f_arr[keep]
        e_k = np.where(np.isfinite(e_arr[keep]) & (e_arr[keep] > 0.0), e_arr[keep], _estimate_white_noise_err(f_k))
        if normalize:
            med = float(np.median(f_k))
            if med > 0.0:
                f_k = f_k / med
                e_k = e_k / med
        sec_val = getattr(item, "sector", None)
        sec_tuple = (int(sec_val),) if sec_val is not None else ()
        lcs_mem.append(
            LightCurveData(
                time=t_k,
                flux=f_k,
                flux_err=e_k,
                quality=q_raw[keep],
                raw_quality=q_raw,
                momentum_dump_times=md_times,
                centroid_x=None,
                centroid_y=None,
                mission=mission,
                target_id=str(getattr(item, "label", target)),
                time_system="BTJD" if mission.upper() == "TESS" else "BKJD",
                sectors=sec_tuple,
                metadata={
                    "reader": "lightkurve_memory",
                    "mast_cache_hit": False,
                    "mast_query_target": target,
                    "raw_cadences": int(t_arr.size),
                    "finite_cadences": int(np.sum(np.isfinite(t_arr) & np.isfinite(f_arr))),
                    "finite_fraction": float(np.sum(np.isfinite(t_arr) & np.isfinite(f_arr)) / max(1, t_arr.size)),
                    "kept_cadences": int(t_k.size),
                    "momentum_dump_count": int(md_times.size),
                    "scattered_light_count": int(np.sum((q_raw & TESS_SCATTERED_LIGHT_BIT) != 0)),
                },
            )
        )
    return stitch_lightcurves(lcs_mem, normalize_each=normalize)
