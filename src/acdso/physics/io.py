"""Native scientific file loaders for physics & astronomy datasets (FITS, NetCDF, HDF5, ROOT).

Design invariants:
- Zero fake/mocked fallback data: every format either parses real binary records
  natively (pure-stdlib FITS BINTABLE/TABLE/IMAGE parser; SciPy built-in NetCDF3
  reader) or delegates to the official optional scientific library (`astropy`,
  `xarray`/`netCDF4`, `h5py`/`tables`, `uproot`), raising a clear `ImportError`
  with installation guidance (`pip install acdso[physics]`) if an optional
  library is required for a specific binary variant (e.g. HDF5/NetCDF4/ROOT).
"""

from __future__ import annotations

import glob
import importlib
import math
import re
import struct
import sys
from collections.abc import Mapping as AbcMapping
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import pandas as pd

_StateT = TypeVar("_StateT")

SCIENTIFIC_SUFFIXES = frozenset({".fits", ".fit", ".fts", ".nc", ".nc4", ".cdf", ".h5", ".hdf5", ".root"})

_FITS_BLOCK_BYTES = 2880
_FITS_TFORM_STRUCT: Dict[str, Tuple[str, int]] = {
    "L": ("?", 1),
    "B": ("B", 1),
    "I": ("h", 2),
    "J": ("i", 4),
    "K": ("q", 8),
    "E": ("f", 4),
    "D": ("d", 8),
}


def _to_native_endian(arr: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Convert big-/non-native-endian scientific binary arrays (NetCDF3/FITS) to native byte order for pandas."""
    bo = arr.dtype.byteorder
    if (bo == ">" and sys.byteorder == "little") or (bo == "<" and sys.byteorder == "big"):
        return np.asarray(arr.astype(arr.dtype.newbyteorder("=")))
    return arr


def _normalize_df_endianness(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure every column in a scientific DataFrame uses native byte order."""
    out = df.copy()
    for col in out.columns:
        dt = out[col].dtype
        bo = getattr(dt, "byteorder", "=")
        new_bo_fn = getattr(dt, "newbyteorder", None)
        if callable(new_bo_fn) and ((bo == ">" and sys.byteorder == "little") or (bo == "<" and sys.byteorder == "big")):
            native_dtype: Any = new_bo_fn("=")
            out[col] = out[col].to_numpy().astype(native_dtype)
    return out


def _parse_fits_header_cards(header_bytes: bytes) -> Dict[str, Any]:
    cards: Dict[str, Any] = {}
    for offset in range(0, len(header_bytes), 80):
        card = header_bytes[offset : offset + 80].decode("ascii", errors="replace")
        key = card[:8].strip()
        if key == "END":
            break
        if not key or card[8:10] != "= ":
            continue
        raw_val = card[10:]
        # Strip inline comment outside single quotes
        val_str = raw_val.strip()
        val: Any
        if val_str.startswith("'"):
            end_q = val_str.find("'", 1)
            val = val_str[1:end_q].strip() if end_q != -1 else val_str.strip("' ")
        else:
            if "/" in val_str:
                val_str = val_str.split("/", 1)[0].strip()
            if val_str in ("T", "F"):
                val = val_str == "T"
            else:
                try:
                    val = int(val_str)
                except ValueError:
                    try:
                        val = float(val_str)
                    except ValueError:
                        val = val_str
        cards[key] = val
    return cards


def _read_fits_hdu_header(fh: Any) -> Optional[Dict[str, Any]]:
    chunks: List[bytes] = []
    while True:
        block = fh.read(_FITS_BLOCK_BYTES)
        if not block:
            return None if not chunks else _parse_fits_header_cards(b"".join(chunks))
        chunks.append(block)
        found_end = False
        for offset in range(0, len(block), 80):
            if block[offset : offset + 8] == b"END     " or block[offset : offset + 4] == b"END ":
                found_end = True
                break
        if found_end:
            break
    return _parse_fits_header_cards(b"".join(chunks))


def _read_fits_stdlib(path: Path, hdu_index: Optional[int] = None) -> pd.DataFrame:
    """Pure-stdlib FITS reader supporting BINTABLE, ASCII TABLE, and 2D primary/image HDUs."""
    hdus: List[Tuple[Dict[str, Any], bytes]] = []
    with path.open("rb") as fh:
        while True:
            hdr = _read_fits_hdu_header(fh)
            if hdr is None:
                break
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
            payload = fh.read(padded)[:data_bytes] if padded > 0 else b""
            hdus.append((hdr, payload))

    if not hdus:
        raise ValueError(f"Empty or invalid FITS file: {path}")

    # Pick requested HDU or first BINTABLE/TABLE, else primary image HDU with data
    chosen_idx: Optional[int] = hdu_index
    if chosen_idx is None:
        for i, (hdr, payload) in enumerate(hdus):
            if str(hdr.get("XTENSION", "")).upper() in ("BINTABLE", "TABLE") and payload:
                chosen_idx = i
                break
        if chosen_idx is None:
            for i, (_hdr, payload) in enumerate(hdus):
                if payload:
                    chosen_idx = i
                    break
    if chosen_idx is None or chosen_idx < 0 or chosen_idx >= len(hdus):
        raise ValueError(f"No readable tabular/image HDU found in FITS file: {path}")

    hdr, payload = hdus[chosen_idx]
    xtension = str(hdr.get("XTENSION", "")).upper()

    if xtension == "BINTABLE":
        tfields = int(hdr.get("TFIELDS", 0))
        row_len = int(hdr.get("NAXIS1", 0))
        n_rows = int(hdr.get("NAXIS2", 0))
        col_specs: List[Tuple[str, str, int]] = []
        for idx in range(1, tfields + 1):
            cname = str(hdr.get(f"TTYPE{idx}", f"col_{idx}")).strip()
            tform = str(hdr.get(f"TFORM{idx}", "")).strip()
            repeat_str = "".join(ch for ch in tform if ch.isdigit())
            code = "".join(ch for ch in tform if ch.isalpha()).upper()
            repeat = int(repeat_str) if repeat_str else 1
            col_specs.append((cname, code, repeat))

        cols_data: Dict[str, List[Any]] = {name: [] for name, _, _ in col_specs}
        for r in range(n_rows):
            row_start = r * row_len
            cursor = row_start
            for cname, code, repeat in col_specs:
                if code == "A":
                    raw_s = payload[cursor : cursor + repeat].decode("ascii", errors="replace").strip()
                    cols_data[cname].append(raw_s)
                    cursor += repeat
                elif code in _FITS_TFORM_STRUCT:
                    fmt_char, width = _FITS_TFORM_STRUCT[code]
                    vals = struct.unpack(f">{repeat}{fmt_char}", payload[cursor : cursor + repeat * width])
                    cols_data[cname].append(vals[0] if repeat == 1 else list(vals))
                    cursor += repeat * width
                else:
                    raise ValueError(f"Unsupported FITS BINTABLE TFORM code {code!r} in column {cname!r}.")
        return pd.DataFrame(cols_data)

    if xtension == "TABLE":
        tfields = int(hdr.get("TFIELDS", 0))
        row_len = int(hdr.get("NAXIS1", 0))
        n_rows = int(hdr.get("NAXIS2", 0))
        ascii_specs: List[Tuple[str, int, str]] = []
        for idx in range(1, tfields + 1):
            cname = str(hdr.get(f"TTYPE{idx}", f"col_{idx}")).strip()
            tbcol = int(hdr.get(f"TBCOL{idx}", 1)) - 1
            tform = str(hdr.get(f"TFORM{idx}", "A8")).strip().upper()
            ascii_specs.append((cname, tbcol, tform))
        cols_ascii: Dict[str, List[Any]] = {name: [] for name, _, _ in ascii_specs}
        for r in range(n_rows):
            line = payload[r * row_len : (r + 1) * row_len].decode("ascii", errors="replace")
            for idx, (cname, start_pos, tform) in enumerate(ascii_specs):
                end_pos = ascii_specs[idx + 1][1] if idx + 1 < len(ascii_specs) else row_len
                token = line[start_pos:end_pos].strip()
                if tform.startswith(("F", "E", "D")):
                    cols_ascii[cname].append(float(token) if token else math.nan)
                elif tform.startswith("I"):
                    cols_ascii[cname].append(int(token) if token else 0)
                else:
                    cols_ascii[cname].append(token)
        return pd.DataFrame(cols_ascii)

    # Primary / IMAGE HDU fallback: flatten 1D/2D numeric image into columns
    bitpix_signed = int(hdr.get("BITPIX", -64))
    naxis = int(hdr.get("NAXIS", 0))
    dtype_map = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}
    if bitpix_signed not in dtype_map or naxis == 0:
        raise ValueError(f"Unsupported FITS IMAGE BITPIX={bitpix_signed}, NAXIS={naxis}")
    arr = np.frombuffer(payload, dtype=dtype_map[bitpix_signed]).astype(float)
    if naxis == 2:
        n1 = int(hdr.get("NAXIS1", 1))
        n2 = int(hdr.get("NAXIS2", 1))
        mat = arr.reshape((n2, n1))
        return pd.DataFrame(mat, columns=pd.Index([f"pix_{c}" for c in range(n1)]))
    return pd.DataFrame({"value": arr})


def write_fits_bintable_stdlib(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    """Write a standard FITS BINTABLE file using pure stdlib (big-endian IEEE-754/int/ASCII)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    def _card(key: str, val: Any, is_str: bool = False) -> bytes:
        k = key.ljust(8)[:8]
        if is_str:
            rendered = f"'{str(val)}'".ljust(20)
        elif isinstance(val, bool):
            rendered = ("T" if val else "F").rjust(20)
        else:
            rendered = str(val).rjust(20)
        return f"{k}= {rendered}".ljust(80)[:80].encode("ascii")

    def _pad_block(raw: bytes) -> bytes:
        rem = len(raw) % _FITS_BLOCK_BYTES
        return raw if rem == 0 else raw + (b" " * (_FITS_BLOCK_BYTES - rem))

    def _pad_data(raw: bytes) -> bytes:
        rem = len(raw) % _FITS_BLOCK_BYTES
        return raw if rem == 0 else raw + (b"\x00" * (_FITS_BLOCK_BYTES - rem))

    # Primary empty HDU
    primary_hdr = _pad_block(
        _card("SIMPLE", True)
        + _card("BITPIX", 8)
        + _card("NAXIS", 0)
        + _card("EXTEND", True)
        + b"END".ljust(80)
    )

    col_meta: List[Tuple[str, str, int]] = []
    row_width = 0
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            col_meta.append((str(col), "1L", 1))
            row_width += 1
        elif pd.api.types.is_integer_dtype(s):
            col_meta.append((str(col), "1K", 8))
            row_width += 8
        elif pd.api.types.is_numeric_dtype(s):
            col_meta.append((str(col), "1D", 8))
            row_width += 8
        else:
            max_len = max([len(str(v).encode("ascii", errors="replace")) for v in s.fillna("").tolist()] + [1])
            col_meta.append((str(col), f"{max_len}A", max_len))
            row_width += max_len

    ext_cards = [
        _card("XTENSION", "BINTABLE", is_str=True),
        _card("BITPIX", 8),
        _card("NAXIS", 2),
        _card("NAXIS1", row_width),
        _card("NAXIS2", len(df)),
        _card("PCOUNT", 0),
        _card("GCOUNT", 1),
        _card("TFIELDS", len(col_meta)),
    ]
    for idx, (cname, tform, _w) in enumerate(col_meta, start=1):
        ext_cards.append(_card(f"TTYPE{idx}", cname, is_str=True))
        ext_cards.append(_card(f"TFORM{idx}", tform, is_str=True))
    ext_cards.append(b"END".ljust(80))
    ext_hdr = _pad_block(b"".join(ext_cards))

    rows_buf = bytearray()
    for r in range(len(df)):
        for cname, tform, width in col_meta:
            val = df[cname].iloc[r]
            if tform == "1L":
                rows_buf.extend(struct.pack(">?", bool(val)))
            elif tform == "1K":
                rows_buf.extend(struct.pack(">q", int(val)))
            elif tform == "1D":
                rows_buf.extend(struct.pack(">d", float(val)))
            else:
                enc = str("" if pd.isna(val) else val).encode("ascii", errors="replace")[:width]
                rows_buf.extend(enc.ljust(width, b" "))

    dst.write_bytes(primary_hdr + ext_hdr + _pad_data(bytes(rows_buf)))
    return dst


def load_fits_table(filepath: Union[str, Path], *, hdu_index: Optional[int] = None) -> pd.DataFrame:
    """Load a FITS table or image HDU via ``astropy.io.fits`` (when installed) or ACDSO's stdlib FITS reader."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"FITS file not found: {path}")
    try:
        fits: Any = importlib.import_module("astropy.io.fits")
        astropy_table: Any = importlib.import_module("astropy.table")
        Table: Any = astropy_table.Table

        with fits.open(str(path)) as hdul:
            if hdu_index is not None:
                df_hdu = Table(hdul[hdu_index].data).to_pandas()
                return _normalize_df_endianness(
                    cast(pd.DataFrame, df_hdu if isinstance(df_hdu, pd.DataFrame) else pd.DataFrame(df_hdu))
                )
            for hdu in hdul:
                if getattr(hdu, "data", None) is not None and isinstance(
                    hdu, (fits.BinTableHDU, fits.TableHDU)
                ):
                    df_tbl = Table(hdu.data).to_pandas()
                    return _normalize_df_endianness(
                        cast(pd.DataFrame, df_tbl if isinstance(df_tbl, pd.DataFrame) else pd.DataFrame(df_tbl))
                    )
    except ImportError:
        pass
    return _read_fits_stdlib(path, hdu_index=hdu_index)


def load_netcdf_table(filepath: Union[str, Path]) -> pd.DataFrame:
    """Load a NetCDF file via ``xarray`` / ``netCDF4`` or SciPy's built-in ``scipy.io.netcdf_file``."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"NetCDF file not found: {path}")

    try:
        xr: Any = importlib.import_module("xarray")

        with xr.open_dataset(str(path)) as ds:
            df_xr = ds.to_dataframe().reset_index()
            return cast(pd.DataFrame, df_xr if isinstance(df_xr, pd.DataFrame) else pd.DataFrame(df_xr))
    except ImportError:
        pass

    try:
        scipy_io: Any = importlib.import_module("scipy.io")
        netcdf_file: Any = scipy_io.netcdf_file

        with netcdf_file(str(path), "r", mmap=False) as nc:
            cols: Dict[str, np.ndarray[Any, Any]] = {}
            max_len = 0
            for name, var in nc.variables.items():
                arr = _to_native_endian(np.asarray(var.data).ravel())
                cols[str(name)] = arr
                if len(arr) > max_len:
                    max_len = len(arr)
            if not cols:
                return pd.DataFrame()
            aligned = {k: v for k, v in cols.items() if len(v) == max_len}
            return pd.DataFrame(aligned if aligned else {k: v[:1] for k, v in cols.items()})
    except Exception as exc:
        raise ImportError(
            f"Cannot read NetCDF4/HDF5-backed file '{path}' with SciPy NetCDF3 reader ({exc}). "
            "Install optional physics extras: pip install acdso[physics] (xarray, netCDF4)."
        ) from exc


def load_hdf5_table(filepath: Union[str, Path], *, key: Optional[str] = None) -> pd.DataFrame:
    """Load an HDF5 dataset (`.h5`/`.hdf5`) via ``h5py`` or ``pandas.read_hdf`` (PyTables)."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    try:
        h5py: Any = importlib.import_module("h5py")

        with h5py.File(str(path), "r") as hf:
            if key is not None:
                ds = hf[key]
                arr = _to_native_endian(np.asarray(ds))
                if arr.dtype.names:
                    return _normalize_df_endianness(pd.DataFrame({name: arr[name] for name in arr.dtype.names}))
                if arr.ndim == 2:
                    return pd.DataFrame(arr, columns=pd.Index([f"col_{i}" for i in range(arr.shape[1])]))
                return pd.DataFrame({key.strip("/"): arr.ravel()})
            # Collect 1D equal-length datasets or first structured/2D dataset
            one_d: Dict[str, np.ndarray[Any, Any]] = {}
            first_2d: Optional[pd.DataFrame] = None

            def _visit(name: str, obj: Any) -> None:
                nonlocal first_2d
                if isinstance(obj, h5py.Dataset):
                    arr = _to_native_endian(np.asarray(obj))
                    if arr.dtype.names and first_2d is None:
                        first_2d = _normalize_df_endianness(pd.DataFrame({n: arr[n] for n in arr.dtype.names}))
                    elif arr.ndim == 1:
                        one_d[name] = arr
                    elif arr.ndim == 2 and first_2d is None:
                        first_2d = pd.DataFrame(arr, columns=pd.Index([f"{name}_{i}" for i in range(arr.shape[1])]))

            hf.visititems(_visit)
            if one_d:
                lengths = [len(v) for v in one_d.values()]
                target_len = max(set(lengths), key=lengths.count)
                return pd.DataFrame({k: v for k, v in one_d.items() if len(v) == target_len})
            if first_2d is not None:
                return first_2d
            return pd.DataFrame()
    except ImportError:
        pass

    try:
        obj: Any = pd.read_hdf(str(path), key=key)
        if isinstance(obj, pd.DataFrame):
            return obj
        return pd.DataFrame(obj)
    except ImportError as exc:
        raise ImportError(
            f"Cannot read HDF5 file '{path}': neither 'h5py' nor 'tables' is installed. "
            "Install optional physics extras: pip install acdso[physics]."
        ) from exc


def _is_root_ttree(obj: Any) -> bool:
    return hasattr(obj, "num_entries") and hasattr(obj, "arrays") and hasattr(obj, "keys")


def _root_histogram_ndim(obj: Any) -> int:
    if not hasattr(obj, "to_numpy") or not hasattr(obj, "axes"):
        return 0
    try:
        axes = obj.axes
        n_axes = len(axes)
        return n_axes if n_axes in (1, 2) else 0
    except Exception:
        return 0


def _root_hist_to_dataframe(obj: Any) -> pd.DataFrame:
    """Convert a CERN ROOT TH1 or TH2 histogram into a tidy tabular DataFrame with uncertainties."""
    np_res = obj.to_numpy(flow=False)
    variances_fn = getattr(obj, "variances", None)
    variances_raw: Any = None
    if callable(variances_fn):
        try:
            variances_raw = variances_fn(flow=False)
        except TypeError:
            variances_raw = variances_fn()
        except Exception:
            variances_raw = None

    if len(np_res) == 2:
        values = np.asarray(np_res[0], dtype=float).ravel()
        edges = np.asarray(np_res[1], dtype=float).ravel()
        bin_low = edges[:-1]
        bin_high = edges[1:]
        if variances_raw is not None:
            errs = np.sqrt(np.maximum(np.asarray(variances_raw, dtype=float).ravel(), 0.0))
        else:
            errs = np.zeros_like(values)
        return pd.DataFrame(
            {
                "bin_low": bin_low,
                "bin_high": bin_high,
                "bin_center": 0.5 * (bin_low + bin_high),
                "bin_width": bin_high - bin_low,
                "value": values,
                "error": errs,
            }
        )

    if len(np_res) == 3:
        values_2d = np.asarray(np_res[0], dtype=float)
        x_edges = np.asarray(np_res[1], dtype=float).ravel()
        y_edges = np.asarray(np_res[2], dtype=float).ravel()
        nx = len(x_edges) - 1
        ny = len(y_edges) - 1
        x_low = np.repeat(x_edges[:-1], ny)
        x_high = np.repeat(x_edges[1:], ny)
        y_low = np.tile(y_edges[:-1], nx)
        y_high = np.tile(y_edges[1:], nx)
        vals_flat = values_2d.reshape(nx * ny)
        if variances_raw is not None:
            errs_flat = np.sqrt(np.maximum(np.asarray(variances_raw, dtype=float).reshape(nx * ny), 0.0))
        else:
            errs_flat = np.zeros(nx * ny, dtype=float)
        return pd.DataFrame(
            {
                "x_low": x_low,
                "x_high": x_high,
                "x_center": 0.5 * (x_low + x_high),
                "y_low": y_low,
                "y_high": y_high,
                "y_center": 0.5 * (y_low + y_high),
                "value": vals_flat,
                "error": errs_flat,
            }
        )

    raise ValueError(f"Unsupported ROOT histogram dimensionality (expected 1D or 2D, got tuple length {len(np_res)}).")


def _select_scalar_root_branches(tree_obj: Any) -> Optional[List[str]]:
    """Return 1D scalar branch names for a ROOT TTree when jagged/object branches are present."""
    try:
        all_names = list(tree_obj.keys())
    except Exception:
        return None
    if not all_names:
        return None
    scalar_names: List[str] = []
    saw_complex = False
    for name in all_names:
        try:
            branch = tree_obj[name]
            interp = getattr(branch, "interpretation", None)
            interp_cls = type(interp).__name__ if interp is not None else ""
            if any(tok in interp_cls for tok in ("Jagged", "Objects", "Group", "Strided", "STL", "Vector")):
                saw_complex = True
                continue
            # Also exclude multidimensional fixed-shape branches (shape length > 1)
            shape = getattr(getattr(interp, "inner_dtype", None), "shape", ())
            if shape and len(shape) > 0:
                saw_complex = True
                continue
            scalar_names.append(str(name))
        except Exception:
            saw_complex = True
    if saw_complex and scalar_names:
        return scalar_names
    return None


def _is_remote_root_uri(path_str: str) -> bool:
    return path_str.startswith(("root://", "http://", "https://", "s3://", "gs://"))


def _resolve_open_root_target(filepath: Union[str, Path]) -> str:
    """Resolve a local ROOT path or remote URI (root://, https://, etc.) for uproot.open."""
    raw = str(filepath)
    if _is_remote_root_uri(raw):
        return raw
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"ROOT file not found: {path}")
    return str(path)


def list_root_keys(filepath: Union[str, Path]) -> List[Dict[str, Any]]:
    """Inspect all top-level keys (TTrees, TH1/TH2 histograms, matrices) in a CERN ROOT file."""
    target = _resolve_open_root_target(filepath)
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot inspect CERN ROOT file '{target}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot)."
        ) from exc

    summary: List[Dict[str, Any]] = []
    with uproot.open(target) as rf:
        for key in rf.keys():
            obj = rf[key]
            classname = str(getattr(obj, "classname", type(obj).__name__))
            if _is_root_ttree(obj):
                summary.append(
                    {
                        "key": str(key),
                        "classname": classname,
                        "kind": "TTree",
                        "num_entries": int(getattr(obj, "num_entries", 0)),
                        "num_branches": len(list(obj.keys())),
                    }
                )
            else:
                h_ndim = _root_histogram_ndim(obj)
                if h_ndim in (1, 2):
                    axes = obj.axes
                    bins = [int(len(ax.edges()) - 1) for ax in axes]
                    summary.append(
                        {
                            "key": str(key),
                            "classname": classname,
                            "kind": f"TH{h_ndim}",
                            "bins": bins,
                        }
                    )
                else:
                    summary.append({"key": str(key), "classname": classname, "kind": "other"})
    return summary


def load_root_table(
    filepath: Union[str, Path],
    *,
    tree: Optional[str] = None,
    branches: Optional[Sequence[str]] = None,
    entry_stop: Optional[int] = None,
) -> pd.DataFrame:
    """Load a CERN ROOT TTree or TH1/TH2 histogram (`.root`) into a pandas DataFrame via ``uproot``.

    When ``tree`` is omitted, automatically picks the largest ``TTree`` by entry count,
    or falls back to the first ``TH1``/``TH2`` histogram (converting bin edges, contents,
    and uncertainties into tabular columns). For ``TTree`` files containing jagged vector
    branches, scalar 1D branches are auto-selected unless explicit ``branches`` are passed.
    Supports both local file paths and remote ``root://`` / ``https://`` URIs.
    """
    target = _resolve_open_root_target(filepath)
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot read CERN ROOT file '{target}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot)."
        ) from exc

    with uproot.open(target) as rf:
        keys = list(rf.keys())
        if not keys:
            raise ValueError(f"ROOT file '{target}' contains no keys/TTrees.")

        if tree is not None:
            target_key = tree
        else:
            best_tree_key: Optional[str] = None
            best_tree_entries = -1
            first_hist_key: Optional[str] = None
            for k in keys:
                cand = rf[k]
                if _is_root_ttree(cand):
                    n_ent = int(getattr(cand, "num_entries", 0))
                    if n_ent > best_tree_entries:
                        best_tree_entries = n_ent
                        best_tree_key = str(k)
                elif first_hist_key is None and _root_histogram_ndim(cand) in (1, 2):
                    first_hist_key = str(k)
            target_key = best_tree_key or first_hist_key or str(keys[0])

        obj = rf[target_key]
        if _is_root_ttree(obj):
            if branches is not None:
                branch_set = {str(b) for b in branches}

                def _branch_filter(bn: str, _s: Set[str] = branch_set) -> bool:
                    return str(bn) in _s

                df_root = obj.arrays(
                    filter_name=_branch_filter,
                    entry_stop=entry_stop,
                    library="pd",
                )
            else:
                exprs = _select_scalar_root_branches(obj)
                df_root = obj.arrays(expressions=exprs, entry_stop=entry_stop, library="pd")
            if isinstance(df_root, pd.DataFrame):
                return _normalize_df_endianness(df_root)
            return _normalize_df_endianness(pd.DataFrame(df_root))

        if _root_histogram_ndim(obj) in (1, 2):
            return _root_hist_to_dataframe(obj)

        raise ValueError(
            f"ROOT object '{target_key}' in '{target}' ({getattr(obj, 'classname', type(obj).__name__)}) "
            "is neither a TTree nor a 1D/2D histogram (TH1/TH2)."
        )


def _branch_jagged_metadata(branch: Any) -> Tuple[bool, str, str]:
    """Classify a ROOT TBranch as jagged/variable-length vs fixed scalar."""
    typename = str(getattr(branch, "typename", ""))
    interp = getattr(branch, "interpretation", None)
    interp_cls = type(interp).__name__ if interp is not None else ""
    t_lower = typename.lower()
    is_jagged = (
        any(tok in interp_cls for tok in ("Jagged", "STL", "Vector"))
        or "vector<" in t_lower
        or ("[" in typename and "]" in typename)
    )
    if not is_jagged:
        shape = getattr(getattr(interp, "inner_dtype", None), "shape", ())
        if shape and len(shape) > 0:
            is_jagged = True
    return is_jagged, typename, interp_cls


def _pick_default_root_tree(rf: Any, path_label: str) -> str:
    """Select the largest TTree in an opened uproot file and strip any ROOT cycle suffix."""
    best_key: Optional[str] = None
    best_entries = -1
    for key in rf.keys():
        cand = rf[key]
        if _is_root_ttree(cand):
            n_ent = int(getattr(cand, "num_entries", 0))
            if n_ent > best_entries:
                best_entries = n_ent
                best_key = str(key)
    if best_key is None:
        raise ValueError(f"ROOT file '{path_label}' contains no TTree keys.")
    return best_key.split(";", 1)[0]


def _resolve_root_file_tree_map(
    filepaths: Union[str, Path, Sequence[Union[str, Path]], Mapping[Union[str, Path], str]],
    tree: Optional[str],
    uproot: Any,
) -> Tuple[Dict[str, str], str]:
    """Normalize single file, glob pattern, file list, or {path: tree} map into uproot.iterate input."""
    if isinstance(filepaths, AbcMapping):
        if len(filepaths) == 0:
            raise ValueError("filepaths mapping must be non-empty.")
        resolved_map: Dict[str, str] = {}
        first_tree_name: Optional[str] = None
        for k_path, v_tree in filepaths.items():
            p_str = str(k_path)
            if not _is_remote_root_uri(p_str) and not Path(p_str).is_file():
                raise FileNotFoundError(f"ROOT file not found: {p_str}")
            t_str = str(v_tree)
            resolved_map[p_str] = t_str
            if first_tree_name is None:
                first_tree_name = t_str
        return resolved_map, (first_tree_name or "")

    raw_items: List[str] = []
    if isinstance(filepaths, (str, Path)):
        raw_items = [str(filepaths)]
    else:
        raw_items = [str(item) for item in filepaths]
    if not raw_items:
        raise ValueError("filepaths sequence must be non-empty.")

    expanded: List[str] = []
    for item in raw_items:
        if _is_remote_root_uri(item):
            expanded.append(item)
        elif Path(item).is_file():
            expanded.append(str(Path(item)))
        elif any(ch in item for ch in ("*", "?", "[")):
            matches = sorted(glob.glob(item, recursive=True))
            if not matches:
                raise FileNotFoundError(f"No ROOT files matched pattern: {item}")
            expanded.extend(matches)
        else:
            raise FileNotFoundError(f"ROOT file not found: {item}")

    if tree is not None:
        resolved_tree = str(tree)
    else:
        with uproot.open(expanded[0]) as rf:
            resolved_tree = _pick_default_root_tree(rf, expanded[0])

    return {p: resolved_tree for p in expanded}, resolved_tree


def inspect_root_branches(
    filepath: Union[str, Path],
    *,
    tree: Optional[str] = None,
    pattern: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect branch names, C++ typenames, jaggedness, and sizes in a ROOT TTree without loading data."""
    target = _resolve_open_root_target(filepath)
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot inspect CERN ROOT file '{target}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
        ) from exc

    regex = re.compile(pattern, re.IGNORECASE) if pattern is not None else None

    with uproot.open(target) as rf:
        target_tree = str(tree) if tree is not None else _pick_default_root_tree(rf, target)
        obj = rf[target_tree]
        if not _is_root_ttree(obj):
            raise ValueError(f"ROOT object '{target_tree}' in '{target}' is not a TTree.")
        num_entries = int(getattr(obj, "num_entries", 0))
        branches_info: List[Dict[str, Any]] = []
        n_scalar = 0
        n_jagged = 0
        for bname in obj.keys():
            name_str = str(bname)
            if regex is not None and regex.search(name_str) is None:
                continue
            branch = obj[bname]
            is_jagged, typename, interp_cls = _branch_jagged_metadata(branch)
            if is_jagged:
                n_jagged += 1
            else:
                n_scalar += 1
            comp_raw = getattr(branch, "compressed_bytes", None)
            uncomp_raw = getattr(branch, "uncompressed_bytes", None)
            branches_info.append(
                {
                    "name": name_str,
                    "typename": typename,
                    "interpretation": interp_cls,
                    "is_jagged": is_jagged,
                    "num_entries": int(getattr(branch, "num_entries", num_entries)),
                    "compressed_bytes": (
                        int(comp_raw)
                        if isinstance(comp_raw, (int, np.integer)) and not isinstance(comp_raw, bool)
                        else None
                    ),
                    "uncompressed_bytes": (
                        int(uncomp_raw)
                        if isinstance(uncomp_raw, (int, np.integer)) and not isinstance(uncomp_raw, bool)
                        else None
                    ),
                }
            )

    return {
        "filepath": target,
        "tree": target_tree,
        "num_entries": num_entries,
        "num_branches": len(branches_info),
        "num_scalar_branches": n_scalar,
        "num_jagged_branches": n_jagged,
        "branches": branches_info,
    }


def audit_root_tree_branches(
    filepath: Union[str, Path],
    required_branches: Union[Sequence[str], Mapping[str, Sequence[str]]],
    *,
    tree: Optional[str] = None,
    sample_entries: int = 1000,
    sentinel_values: Sequence[float] = (-9999.0, -999.0, -99999.0),
) -> Dict[str, Any]:
    """Audit Gate 0 branch availability and population (scalar + jagged) on a bounded ROOT sample.

    Parameters
    ----------
    filepath:
        Path or remote URI to a CERN ROOT file containing a ``TTree``.
    required_branches:
        Either a list of exact required branch names, or a mapping
        ``{logical_name: [candidate_branch_1, candidate_branch_2, ...]}`` allowing
        alias resolution across playlist/tuple versions.
    tree:
        Optional ``TTree`` name (auto-selects largest ``TTree`` when omitted).
    sample_entries:
        Maximum number of leading events to sample for population checks (bounded RAM).
    sentinel_values:
        Numeric placeholder values (e.g. ``-9999.0``) excluded when checking whether
        a branch carries populated physics values.
    """
    target = _resolve_open_root_target(filepath)
    if isinstance(sample_entries, bool) or int(sample_entries) < 0:
        raise ValueError(f"sample_entries must be a non-negative integer, got {sample_entries!r}.")

    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot audit CERN ROOT file '{target}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
        ) from exc

    if isinstance(required_branches, str):
        raise TypeError("required_branches must be a sequence of branch names or a mapping, not a bare str.")
    spec_map: Dict[str, List[str]] = {}
    if isinstance(required_branches, AbcMapping):
        for logical, candidates in required_branches.items():
            cand_list = [str(candidates)] if isinstance(candidates, str) else [str(c) for c in candidates]
            if not cand_list:
                raise ValueError(f"required_branches[{logical!r}] must contain at least one branch candidate.")
            spec_map[str(logical)] = cand_list
    else:
        for b in required_branches:
            b_str = str(b)
            spec_map[b_str] = [b_str]

    with uproot.open(target) as rf:
        target_tree = str(tree) if tree is not None else _pick_default_root_tree(rf, target)
        obj = rf[target_tree]
        if not _is_root_ttree(obj):
            raise ValueError(f"ROOT object '{target_tree}' in '{target}' is not a TTree.")
        num_entries = int(getattr(obj, "num_entries", 0))
        available_names = {str(k) for k in obj.keys()}

        resolved: Dict[str, str] = {}
        missing: List[str] = []
        branch_details: Dict[str, Dict[str, Any]] = {}
        for logical, candidates in spec_map.items():
            matched: Optional[str] = None
            for cand in candidates:
                if cand in available_names:
                    matched = cand
                    break
            if matched is None:
                missing.append(logical)
                branch_details[logical] = {
                    "matched_branch": None,
                    "candidates": candidates,
                    "exists": False,
                    "populated": False,
                }
            else:
                resolved[logical] = matched
                is_jagged, typename, interp_cls = _branch_jagged_metadata(obj[matched])
                branch_details[logical] = {
                    "matched_branch": matched,
                    "candidates": candidates,
                    "exists": True,
                    "is_jagged": is_jagged,
                    "typename": typename,
                    "interpretation": interp_cls,
                    "populated": num_entries > 0 if int(sample_entries) == 0 else False,
                }

        n_sample = min(int(sample_entries), num_entries)
        unpopulated: List[str] = []
        if n_sample > 0 and resolved:
            try:
                ak: Any = importlib.import_module("awkward")
            except ImportError as exc:
                raise ImportError(
                    "Branch population audit requires 'awkward' to inspect jagged ROOT branches. "
                    "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
                ) from exc

            matched_unique = sorted(set(resolved.values()))
            matched_set = set(matched_unique)

            def _in_matched_set(bname: str) -> bool:
                return str(bname) in matched_set

            def _make_exact_filter(target_name: str) -> Callable[[str], bool]:
                def _match(bname: str) -> bool:
                    return str(bname) == target_name

                return _match

            sampled_map: Dict[str, Any] = {}
            read_errors: Dict[str, str] = {}
            try:
                sampled_batch = obj.arrays(
                    filter_name=_in_matched_set,
                    entry_stop=n_sample,
                    library="ak",
                )
                batch_fields = set(str(f) for f in ak.fields(sampled_batch))
                for b_name in matched_unique:
                    if b_name in batch_fields:
                        sampled_map[b_name] = sampled_batch[b_name]
            except Exception:
                # Per-branch fallback so one custom C++/unreadable branch never aborts Gate 0 audit
                for b_name in matched_unique:
                    try:
                        single = obj.arrays(
                            filter_name=_make_exact_filter(b_name),
                            entry_stop=n_sample,
                            library="ak",
                        )
                        if b_name in set(str(f) for f in ak.fields(single)):
                            sampled_map[b_name] = single[b_name]
                    except Exception as branch_exc:
                        read_errors[b_name] = str(branch_exc)

            sentinels = [float(sv) for sv in sentinel_values if math.isfinite(float(sv))]

            for logical, matched_name in resolved.items():
                info = branch_details[logical]
                if matched_name not in sampled_map:
                    info.update(
                        {
                            "n_events_sampled": n_sample,
                            "n_nonempty_events": 0,
                            "n_total_elements": 0,
                            "n_finite_non_sentinel": 0,
                            "populated": False,
                            "min_value": None,
                            "max_value": None,
                            "mean_value": None,
                            "read_error": read_errors.get(matched_name, "branch could not be materialized"),
                        }
                    )
                    unpopulated.append(logical)
                    continue

                arr = sampled_map[matched_name]
                ndim = int(getattr(arr, "ndim", 1))
                is_jagged_b = ndim >= 2
                info["is_jagged"] = bool(is_jagged_b)

                if is_jagged_b:
                    counts = np.asarray(ak.to_numpy(ak.num(arr, axis=1)), dtype=np.int64)
                    n_nonempty_events = int(np.sum(counts > 0))
                    flat_ak = ak.flatten(arr, axis=None)
                else:
                    flat_ak = arr
                    n_nonempty_events = int(len(arr))

                try:
                    raw_np = ak.to_numpy(flat_ak, allow_missing=True)
                    if np.ma.isMaskedArray(raw_np):
                        flat_np = np.asarray(raw_np.compressed())
                    else:
                        flat_np = np.asarray(raw_np)
                except Exception:
                    flat_np = np.asarray(ak.to_list(flat_ak), dtype=object)

                n_total_elem = int(flat_np.size)
                min_val: Optional[float] = None
                max_val: Optional[float] = None
                mean_val: Optional[float] = None

                if n_total_elem == 0:
                    n_valid = 0
                elif flat_np.dtype.names:
                    # Structured record (e.g., TVector3 / TLorentzVector): validate numeric subfields
                    numeric_parts: List[np.ndarray[Any, Any]] = []
                    for fname in flat_np.dtype.names:
                        sub = np.asarray(flat_np[fname]).ravel()
                        if np.issubdtype(sub.dtype, np.number) and not np.issubdtype(sub.dtype, np.bool_):
                            numeric_parts.append(sub.astype(np.float64, copy=False))
                    if numeric_parts:
                        vals_f = np.concatenate(numeric_parts)
                        n_total_elem = int(vals_f.size)
                        valid_mask = np.isfinite(vals_f)
                        for sv in sentinels:
                            valid_mask = valid_mask & (vals_f != sv)
                        n_valid = int(np.sum(valid_mask))
                        if n_valid > 0:
                            clean = vals_f[valid_mask]
                            min_val = float(np.min(clean))
                            max_val = float(np.max(clean))
                            mean_val = float(np.mean(clean))
                    else:
                        n_valid = int(sum(1 for v in flat_np.tolist() if v is not None and str(v) != ""))
                elif np.issubdtype(flat_np.dtype, np.bool_):
                    n_valid = n_total_elem
                    min_val = float(np.min(flat_np))
                    max_val = float(np.max(flat_np))
                    mean_val = float(np.mean(flat_np))
                elif np.issubdtype(flat_np.dtype, np.number):
                    vals_f = flat_np.astype(np.float64, copy=False)
                    valid_mask = np.isfinite(vals_f)
                    for sv in sentinels:
                        valid_mask = valid_mask & (vals_f != sv)
                    n_valid = int(np.sum(valid_mask))
                    if not is_jagged_b:
                        n_nonempty_events = n_valid
                    if n_valid > 0:
                        clean = vals_f[valid_mask]
                        min_val = float(np.min(clean))
                        max_val = float(np.max(clean))
                        mean_val = float(np.mean(clean))
                else:
                    n_valid = int(sum(1 for v in flat_np.tolist() if v is not None and str(v) != ""))

                populated = n_valid > 0
                info.update(
                    {
                        "n_events_sampled": n_sample,
                        "n_nonempty_events": n_nonempty_events,
                        "n_total_elements": n_total_elem,
                        "n_finite_non_sentinel": n_valid,
                        "populated": populated,
                        "min_value": min_val,
                        "max_value": max_val,
                        "mean_value": mean_val,
                    }
                )
                if not populated:
                    unpopulated.append(logical)
        elif num_entries == 0:
            unpopulated = sorted(resolved.keys())

    return {
        "passed": len(missing) == 0 and len(unpopulated) == 0,
        "filepath": target,
        "tree": target_tree,
        "num_entries": num_entries,
        "sample_entries": min(int(sample_entries), num_entries),
        "resolved_branches": resolved,
        "missing_branches": missing,
        "unpopulated_branches": unpopulated,
        "branch_details": branch_details,
    }


def _chunk_num_events(chunk: Any, library: str) -> int:
    if library == "np" and isinstance(chunk, dict):
        if not chunk:
            return 0
        first_val = next(iter(chunk.values()))
        return int(len(first_val))
    if library == "pd" and isinstance(chunk, tuple):
        if not chunk:
            return 0
        first_df = chunk[0]
        if isinstance(first_df, pd.DataFrame) and isinstance(first_df.index, pd.MultiIndex):
            return int(first_df.index.get_level_values(0).nunique())
        return int(len(first_df))
    if library == "pd" and isinstance(chunk, pd.DataFrame) and isinstance(chunk.index, pd.MultiIndex):
        return int(chunk.index.get_level_values(0).nunique())
    return int(len(chunk))


def _ak_to_clean_numpy(ak: Any, arr: Any) -> np.ndarray[Any, Any]:
    """Convert an Awkward array to a native-endian NumPy array without silently dropping masks."""
    raw: Any = ak.to_numpy(arr, allow_missing=True)
    if np.ma.isMaskedArray(raw):
        if np.issubdtype(raw.dtype, np.floating) or np.issubdtype(raw.dtype, np.integer):
            filled = np.asarray(np.ma.filled(raw.astype(np.float64), np.nan), dtype=np.float64)
            return _to_native_endian(filled)
        return np.asarray(np.ma.filled(raw, None), dtype=object)
    return _to_native_endian(np.asarray(raw))


def _is_rntuple_object(obj: Any) -> bool:
    """Return True when ``obj`` is a ROOT RNTuple (which has ``fields`` rather than ``branches``)."""
    return hasattr(obj, "fields") and not hasattr(obj, "branches")


def _filter_rntuple_chunk_with_cut(
    chunk: Any,
    *,
    cut_expr: str,
    requested_fields: Optional[List[str]],
    all_keys: Set[str],
    aliases: Optional[Dict[str, str]],
    library: str,
    uproot_mod: Any,
    file_path: str,
    object_path: str,
) -> Any:
    """Apply a Python-language ``cut`` expression to an RNTuple chunk.

    ``uproot`` 5.7.x currently ignores ``cut=`` on ``ROOT::RNTuple`` objects;
    evaluating the cut expression with uproot's own ``PythonLanguage`` AST
    compiler guarantees identical filtering semantics for both TTrees and RNTuples.
    """
    lang_mod: Any = getattr(getattr(uproot_mod, "language", None), "python", None)
    if lang_mod is None:
        lang_mod = importlib.import_module("uproot.language.python")
    lang = lang_mod.python_language
    alias_map: Dict[str, str] = dict(aliases) if aliases else {}

    values: Dict[str, Any] = {}
    if library == "ak":
        for fname in getattr(chunk, "fields", ()):
            values[str(fname)] = chunk[fname]
    elif library == "np" and isinstance(chunk, dict):
        for fname, arr in chunk.items():
            values[str(fname)] = arr
    elif library == "pd" and isinstance(chunk, pd.DataFrame):
        for col in chunk.columns:
            values[str(col)] = chunk[col]
    else:
        raise ValueError(f"Unsupported RNTuple chunk type for library={library!r}: {type(chunk).__name__}")

    scope: Dict[str, Any] = {"function": lang.functions}

    def _getter(name: str) -> Any:
        if name not in values:
            if name in alias_map:
                values[name] = lang_mod._expression_to_function(
                    alias_map[name],
                    all_keys,
                    alias_map,
                    lang.functions,
                    lang.getter,
                    scope,
                    file_path,
                    object_path,
                )()
            else:
                raise KeyError(f"Cut expression referenced unavailable RNTuple field {name!r}.")
        return values[name]

    scope[lang.getter] = _getter
    mask_raw = lang_mod._expression_to_function(
        cut_expr,
        all_keys,
        alias_map,
        lang.functions,
        lang.getter,
        scope,
        file_path,
        object_path,
    )()
    mask = mask_raw != 0

    if library == "ak":
        filtered = chunk[mask]
        if requested_fields is not None:
            avail = set(str(f) for f in getattr(filtered, "fields", ()))
            keep = [f for f in requested_fields if f in avail]
            if len(keep) != len(avail):
                filtered = filtered[keep]
        return filtered
    if library == "np" and isinstance(chunk, dict):
        keep_keys = requested_fields if requested_fields is not None else list(chunk.keys())
        return {k: chunk[k][mask] for k in keep_keys if k in chunk}
    if library == "pd" and isinstance(chunk, pd.DataFrame):
        filtered_df = chunk.loc[mask]
        if requested_fields is not None:
            keep_cols = [c for c in requested_fields if c in filtered_df.columns]
            filtered_df = filtered_df.loc[:, keep_cols]
        return filtered_df
    return chunk


def iter_root_jagged(
    filepaths: Union[str, Path, Sequence[Union[str, Path]], Mapping[Union[str, Path], str]],
    *,
    tree: Optional[str] = None,
    expressions: Optional[Sequence[str]] = None,
    cut: Optional[str] = None,
    filter_name: Optional[Any] = None,
    step_size: Union[int, str] = "100 MB",
    library: str = "ak",
    entry_start: Optional[int] = None,
    entry_stop: Optional[int] = None,
    aliases: Optional[Mapping[str, str]] = None,
    allow_missing: bool = False,
    max_chunks: Optional[int] = None,
) -> Iterator[Any]:
    """Stream one or more CERN ROOT files with jagged/variable-length branches out-of-core.

    Built on ``uproot.iterate`` + ``awkward`` so multi-million-event HEP samples
    (e.g., MINERvA Playlist 1A / 4.1M-event AnaTuples with ``std::vector`` prong
    arrays for direction, proton score, momentum, exiting flags, and Michel electrons)
    are processed in bounded ``O(step_size)`` RAM without materializing flat tables.

    Parameters
    ----------
    filepaths:
        Single ``.root`` path, glob pattern, sequence of paths, or ``{path: tree}`` map.
    tree:
        Optional ``TTree`` name (auto-selects largest ``TTree`` in first file when omitted).
    expressions:
        Branch names or uproot expressions to read per chunk.
    cut:
        Optional uproot boolean cut expression applied per chunk.
    filter_name:
        Optional uproot branch-name filter (string glob, sequence, regex, or callable)
        useful when literal branch names contain characters such as ``/``, ``.``, or ``-``.
    step_size:
        Chunk budget as entry count (``int``) or memory target (e.g. ``"100 MB"``).
    library:
        Array backend for yielded chunks: ``"ak"`` (Awkward Array, default for jagged),
        ``"np"``, or ``"pd"``.
    entry_start / entry_stop:
        Optional global raw TTree ``[entry_start, entry_stop)`` event window (applied
        consistently before ``cut`` across both single-file and multi-file streams,
        skipping earlier files in O(1) metadata time).
    aliases:
        Optional ``{alias: expression}`` dict forwarded to ``uproot``.
    allow_missing:
        Forwarded to ``uproot.iterate`` for multi-file sets with optional trees.
    max_chunks:
        Optional cap on number of yielded chunks.
    """
    lib_norm = str(library).strip().lower()
    if lib_norm not in ("ak", "np", "pd"):
        raise ValueError(f"Unsupported library {library!r}; expected 'ak', 'np', or 'pd'.")
    if isinstance(step_size, bool):
        raise ValueError("step_size cannot be a boolean.")
    if isinstance(step_size, int) and step_size < 1:
        raise ValueError(f"Integer step_size must be >= 1, got {step_size}.")
    if isinstance(step_size, str) and not step_size.strip():
        raise ValueError("String step_size must be non-empty (e.g. '100 MB').")
    if entry_start is not None and (isinstance(entry_start, bool) or int(entry_start) < 0):
        raise ValueError(f"entry_start must be a non-negative integer, got {entry_start!r}.")
    if entry_stop is not None and (isinstance(entry_stop, bool) or int(entry_stop) < 0):
        raise ValueError(f"entry_stop must be a non-negative integer, got {entry_stop!r}.")
    if entry_start is not None and entry_stop is not None and int(entry_stop) < int(entry_start):
        raise ValueError(f"entry_stop ({entry_stop}) cannot be less than entry_start ({entry_start}).")
    if max_chunks is not None and (isinstance(max_chunks, bool) or int(max_chunks) < 1):
        raise ValueError(f"max_chunks must be a positive integer, got {max_chunks!r}.")

    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            "Out-of-core jagged ROOT streaming requires 'uproot'. "
            "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
        ) from exc

    if lib_norm == "ak":
        try:
            importlib.import_module("awkward")
        except ImportError as exc:
            raise ImportError(
                "Jagged ROOT streaming with library='ak' requires 'awkward'. "
                "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
            ) from exc

    file_tree_map, _ = _resolve_root_file_tree_map(filepaths, tree, uproot)
    expr_list = list(expressions) if expressions is not None else None
    alias_dict = dict(aliases) if aliases is not None else None
    start_i = int(entry_start) if entry_start is not None else None
    stop_i = int(entry_stop) if entry_stop is not None else None
    cap_chunks = int(max_chunks) if max_chunks is not None else None

    def _chunk_stream() -> Iterator[Any]:
        if start_i is not None and stop_i is not None and stop_i == start_i:
            return

        base_kwargs: Dict[str, Any] = {
            "expressions": expr_list,
            "cut": cut,
            "step_size": step_size,
            "library": lib_norm,
            "aliases": alias_dict,
        }
        if filter_name is not None:
            base_kwargs["filter_name"] = filter_name

        yielded = 0
        has_literal_glob_chars = any(
            glob.has_magic(str(p)) and Path(str(p)).is_file() for p in file_tree_map.keys()
        )
        if start_i is not None or stop_i is not None or has_literal_glob_chars or cut is not None:
            # Slice raw TTree/RNTuple entry ranges consistently across 1 or N files with O(1)
            # file skipping, handle literal filesystem paths containing glob metacharacters
            # (e.g. 'case[0]/x.root'), and enforce `cut` reliably on both TTrees and RNTuples
            # (uproot 5.7.x currently ignores `cut=` on RNTuple objects).
            global_offset = 0
            for f_path, f_tree in file_tree_map.items():
                if stop_i is not None and global_offset >= stop_i:
                    return
                with uproot.open(f_path) as rf:
                    if f_tree not in rf:
                        if allow_missing:
                            continue
                        raise KeyError(f"Tree {f_tree!r} not found in ROOT file '{f_path}'.")
                    t_obj = rf[f_tree]
                    n_file = int(getattr(t_obj, "num_entries", 0))
                    file_start = global_offset
                    file_end = global_offset + n_file
                    global_offset = file_end
                    if n_file == 0:
                        continue
                    if start_i is not None and file_end <= start_i:
                        continue
                    local_start = max(0, start_i - file_start) if start_i is not None else 0
                    local_stop = min(n_file, stop_i - file_start) if stop_i is not None else n_file
                    if local_stop <= local_start:
                        continue

                    is_rntuple = _is_rntuple_object(t_obj)
                    file_kwargs = dict(base_kwargs)
                    rntuple_cut_keys: Optional[Set[str]] = None
                    rntuple_requested: Optional[List[str]] = None
                    if is_rntuple and cut is not None:
                        rntuple_cut_keys = {str(k) for k in t_obj.keys()}
                        lang_mod: Any = getattr(getattr(uproot, "language", None), "python", None)
                        if lang_mod is None:
                            lang_mod = importlib.import_module("uproot.language.python")
                        cut_symbols = list(
                            lang_mod.python_language.free_symbols(
                                cut,
                                rntuple_cut_keys,
                                alias_dict or {},
                                str(f_path),
                                str(f_tree),
                            )
                        )
                        if expr_list is not None:
                            rntuple_requested = list(expr_list)
                            file_kwargs["expressions"] = list(dict.fromkeys([*expr_list, *cut_symbols]))
                        elif filter_name is not None:
                            matched_keys = [str(k) for k in t_obj.keys(filter_name=filter_name)]
                            rntuple_requested = matched_keys
                            file_kwargs.pop("filter_name", None)
                            file_kwargs["expressions"] = list(dict.fromkeys([*matched_keys, *cut_symbols]))
                        file_kwargs["cut"] = None

                    for chunk in t_obj.iterate(
                        entry_start=local_start,
                        entry_stop=local_stop,
                        **file_kwargs,
                    ):
                        if is_rntuple and cut is not None and rntuple_cut_keys is not None:
                            chunk = _filter_rntuple_chunk_with_cut(
                                chunk,
                                cut_expr=cut,
                                requested_fields=rntuple_requested,
                                all_keys=rntuple_cut_keys,
                                aliases=alias_dict,
                                library=lib_norm,
                                uproot_mod=uproot,
                                file_path=str(f_path),
                                object_path=str(f_tree),
                            )
                        if _chunk_num_events(chunk, lib_norm) == 0:
                            continue
                        yield chunk
                        yielded += 1
                        if cap_chunks is not None and yielded >= cap_chunks:
                            return
            return

        for chunk in uproot.iterate(
            file_tree_map,
            allow_missing=bool(allow_missing),
            **base_kwargs,
        ):
            if _chunk_num_events(chunk, lib_norm) == 0:
                continue
            yield chunk
            yielded += 1
            if cap_chunks is not None and yielded >= cap_chunks:
                return

    return _chunk_stream()


def reduce_root_jagged(
    filepaths: Union[str, Path, Sequence[Union[str, Path]], Mapping[Union[str, Path], str]],
    reducer: Callable[[_StateT, Any], _StateT],
    initial_state: _StateT,
    *,
    tree: Optional[str] = None,
    expressions: Optional[Sequence[str]] = None,
    cut: Optional[str] = None,
    filter_name: Optional[Any] = None,
    step_size: Union[int, str] = "100 MB",
    library: str = "ak",
    entry_start: Optional[int] = None,
    entry_stop: Optional[int] = None,
    aliases: Optional[Mapping[str, str]] = None,
    allow_missing: bool = False,
    max_chunks: Optional[int] = None,
) -> Tuple[_StateT, Dict[str, Any]]:
    """Bounded-memory out-of-core map-reduce over ``iter_root_jagged`` chunks."""
    lib_norm = str(library).strip().lower()
    state = initial_state
    n_chunks = 0
    n_events = 0
    for chunk in iter_root_jagged(
        filepaths,
        tree=tree,
        expressions=expressions,
        cut=cut,
        filter_name=filter_name,
        step_size=step_size,
        library=lib_norm,
        entry_start=entry_start,
        entry_stop=entry_stop,
        aliases=aliases,
        allow_missing=allow_missing,
        max_chunks=max_chunks,
    ):
        n_chunks += 1
        n_events += _chunk_num_events(chunk, lib_norm)
        state = reducer(state, chunk)
    return state, {
        "n_chunks": n_chunks,
        "n_events": n_events,
        "step_size": step_size,
        "library": lib_norm,
    }


def flatten_jagged_chunk(
    chunk: Any,
    *,
    event_fields: Optional[Sequence[str]] = None,
    jagged_fields: Optional[Sequence[str]] = None,
    event_id_col: str = "event_idx",
    subentry_col: str = "prong_idx",
    event_offset: int = 0,
) -> pd.DataFrame:
    """Flatten a single bounded Awkward chunk (event scalars + per-event jagged prongs) to a tidy DataFrame.

    Broadcasts event-level kinematic branches (e.g., ``p_T_mu``, ``theta_mu``) across
    each event's variable-length prong branches (e.g., ``prong_proton_score``,
    ``prong_KE``, ``prong_theta``, ``prong_exiting``) using vectorized Awkward/NumPy
    operations suitable for ACDSO contracts and prong-PID classifiers.
    """
    try:
        ak: Any = importlib.import_module("awkward")
    except ImportError as exc:
        raise ImportError(
            "flatten_jagged_chunk requires 'awkward'. "
            "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
        ) from exc

    all_fields = [str(f) for f in ak.fields(chunk)]
    if not all_fields:
        return pd.DataFrame()

    if event_fields is None and jagged_fields is None:
        ev_cols: List[str] = []
        jag_cols: List[str] = []
        for field_name in all_fields:
            ndim = int(getattr(chunk[field_name], "ndim", 1))
            if ndim > 1:
                jag_cols.append(field_name)
            else:
                ev_cols.append(field_name)
    else:
        ev_cols = [str(c) for c in event_fields] if event_fields is not None else []
        jag_cols = [str(c) for c in jagged_fields] if jagged_fields is not None else []
        missing_f = [c for c in ev_cols + jag_cols if c not in all_fields]
        if missing_f:
            raise ValueError(f"Requested field(s) not present in Awkward chunk: {missing_f}.")

    n_events = int(len(chunk))
    if not jag_cols:
        scalar_data: Dict[str, Any] = {
            event_id_col: np.arange(n_events, dtype=np.int64) + int(event_offset)
        }
        for col in ev_cols:
            try:
                scalar_data[col] = _ak_to_clean_numpy(ak, chunk[col])
            except Exception:
                scalar_data[col] = ak.to_list(chunk[col])
        return _normalize_df_endianness(pd.DataFrame(scalar_data))

    counts = np.asarray(ak.to_numpy(ak.num(chunk[jag_cols[0]], axis=1)), dtype=np.int64)
    for col in jag_cols[1:]:
        other_counts = np.asarray(ak.to_numpy(ak.num(chunk[col], axis=1)), dtype=np.int64)
        if not bool(np.array_equal(counts, other_counts)):
            raise ValueError(
                f"Jagged field {col!r} has per-event lengths that do not match {jag_cols[0]!r}."
            )

    n_prongs = int(np.sum(counts))
    ev_ids = np.repeat(np.arange(n_events, dtype=np.int64) + int(event_offset), counts)
    if n_prongs > 0:
        offsets = np.cumsum(counts) - counts
        sub_ids = np.arange(n_prongs, dtype=np.int64) - np.repeat(offsets, counts)
    else:
        sub_ids = np.empty(0, dtype=np.int64)

    out_cols: Dict[str, Any] = {
        event_id_col: ev_ids,
        subentry_col: sub_ids,
    }
    for col in ev_cols:
        try:
            ev_arr = _ak_to_clean_numpy(ak, chunk[col])
            if ev_arr.ndim == 1:
                out_cols[col] = np.repeat(ev_arr, counts)
            elif ev_arr.ndim == 2:
                rep_mat = np.repeat(ev_arr, counts, axis=0)
                for k in range(rep_mat.shape[1]):
                    out_cols[f"{col}_{k}"] = rep_mat[:, k]
            else:
                ev_list = ak.to_list(chunk[col])
                out_cols[col] = [ev_list[i] for i, c in enumerate(counts.tolist()) for _ in range(int(c))]
        except Exception:
            ev_list = ak.to_list(chunk[col])
            out_cols[col] = [ev_list[i] for i, c in enumerate(counts.tolist()) for _ in range(int(c))]
    for col in jag_cols:
        flat_ak = ak.flatten(chunk[col], axis=1)
        try:
            flat_arr = _ak_to_clean_numpy(ak, flat_ak)
            if flat_arr.ndim == 1:
                out_cols[col] = flat_arr
            elif flat_arr.ndim == 2:
                # Fixed-width per-prong vector (e.g., 3D direction vector prong_axis_vector)
                for k in range(flat_arr.shape[1]):
                    out_cols[f"{col}_{k}"] = flat_arr[:, k]
            else:
                out_cols[col] = ak.to_list(flat_ak)
        except Exception:
            # Variable-length 3D nested vector or string per prong -> store as Python lists
            out_cols[col] = ak.to_list(flat_ak)

    return _normalize_df_endianness(pd.DataFrame(out_cols))


def read_root_meta_pot(
    filepaths: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    meta_tree: str = "Meta",
) -> Dict[str, Any]:
    """Aggregate ``POT_Used``, ``POT_Total``, and finite Meta scalars across local or remote ROOT files."""
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            "Reading MINERvA Meta POT tree requires 'uproot'. "
            "Install optional physics extras: pip install acdso[physics] (uproot)."
        ) from exc

    file_tree_map, _ = _resolve_root_file_tree_map(filepaths, meta_tree, uproot)
    totals: Dict[str, float] = {"POT_Used": 0.0, "POT_Total": 0.0}
    n_files_with_meta = 0
    for f_path in file_tree_map:
        with uproot.open(f_path) as rf:
            matched_key = next(
                (str(k) for k in rf.keys() if str(k).split(";", 1)[0] == meta_tree),
                None,
            )
            if matched_key is None:
                continue
            obj = rf[matched_key]
            if not _is_root_ttree(obj):
                continue
            n_files_with_meta += 1
            arrs = obj.arrays(library="np")
            for k_name, arr_val in arrs.items():
                flat = np.asarray(arr_val, dtype=np.float64).ravel()
                if flat.size > 0 and bool(np.isfinite(flat).all()):
                    totals[str(k_name)] = totals.get(str(k_name), 0.0) + float(np.sum(flat))

    return {
        "meta_tree": meta_tree,
        "n_files": len(file_tree_map),
        "n_files_with_meta": n_files_with_meta,
        **totals,
    }


def _classify_mc_tune_branches(reco_branches: Sequence[str]) -> Dict[str, Any]:
    """Classify GENIE 2.12 base, systematic weights, flux CV weights, and MnvTune v1 branches."""
    bset = {str(b) for b in reco_branches}
    genie_base_present = {"mc_incomingE", "mc_intType", "mc_targetZ"}.issubset(bset)
    genie_sys_weight_branches = sorted(
        b
        for b in bset
        if b.lower().startswith("truth_genie_wgt") or "genie_wgt" in b.lower()
    )
    cv_flux_weight_branches = sorted(
        b
        for b in bset
        if any(
            tok in b.lower()
            for tok in ("totalflux", "ppfx1_cvweight", "horncurrent_cvweight", "mc_cvweight_total")
        )
        and "totalxsec" not in b.lower()
    )
    cv_xsec_weight_branches = sorted(
        b
        for b in bset
        if "totalxsec" in b.lower() or "xsec_cvweight" in b.lower()
    )
    mnvtune_weight_branches = sorted(
        b
        for b in bset
        if any(
            tok in b.lower()
            for tok in ("wgt_flux_and_cv", "mnvtune", "rpa_wgt", "2p2h_wgt", "genie_cv_wgt")
        )
    )
    return {
        "genie_base_mc_present": bool(genie_base_present),
        "mnvtune_v1_weights_present": len(mnvtune_weight_branches) > 0,
        "mnvtune_v1_weight_branches": mnvtune_weight_branches,
        "cv_flux_weight_branches": cv_flux_weight_branches,
        "cv_xsec_weight_branches": cv_xsec_weight_branches,
        "genie_sys_weight_branches": genie_sys_weight_branches,
    }


def inspect_minerva_anatuple(
    filepath: Union[str, Path],
    *,
    reco_tree: str = "MasterAnaDev",
    truth_tree: str = "Truth",
    meta_tree: str = "Meta",
) -> Dict[str, Any]:
    """Inspect a MINERvA AnaTuple (local or remote) across ``MasterAnaDev``, ``Truth``, and ``Meta`` trees."""
    target = _resolve_open_root_target(filepath)
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot inspect MINERvA AnaTuple '{target}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot)."
        ) from exc

    with uproot.open(target) as rf:
        keys_map = {str(k).split(";", 1)[0]: str(k) for k in rf.keys()}
        resolved_reco = reco_tree if reco_tree in keys_map else _pick_default_root_tree(rf, target)

        reco_obj = rf[keys_map.get(resolved_reco, resolved_reco)]
        reco_entries = int(getattr(reco_obj, "num_entries", 0)) if _is_root_ttree(reco_obj) else 0
        reco_branches = [str(b) for b in reco_obj.keys()] if _is_root_ttree(reco_obj) else []
        reco_bset = set(reco_branches)

        truth_present = truth_tree in keys_map and _is_root_ttree(rf[keys_map[truth_tree]])
        truth_entries = int(getattr(rf[keys_map[truth_tree]], "num_entries", 0)) if truth_present else 0
        truth_branches = (
            [str(b) for b in rf[keys_map[truth_tree]].keys()] if truth_present else []
        )

        meta_present = meta_tree in keys_map and _is_root_ttree(rf[keys_map[meta_tree]])
        meta_entries = int(getattr(rf[keys_map[meta_tree]], "num_entries", 0)) if meta_present else 0

    meta_pot: Dict[str, Any] = (
        read_root_meta_pot(target, meta_tree=meta_tree)
        if meta_present
        else {
            "meta_tree": meta_tree,
            "n_files": 1,
            "n_files_with_meta": 0,
            "POT_Used": 0.0,
            "POT_Total": 0.0,
        }
    )

    tune_info = _classify_mc_tune_branches(reco_branches)
    is_mc = bool(tune_info["genie_base_mc_present"]) or truth_present or any(
        b in reco_bset for b in ("mc_primFSLepton", "mc_FSPartPDG", "mc_vtx")
    )

    return {
        "filepath": target,
        "is_remote": _is_remote_root_uri(target),
        "is_mc": bool(is_mc),
        "genie_base_mc_present": bool(tune_info["genie_base_mc_present"]),
        "mnvtune_v1_weights_present": bool(tune_info["mnvtune_v1_weights_present"]),
        "mnvtune_v1_weight_branches": tune_info["mnvtune_v1_weight_branches"],
        "cv_flux_weight_branches": tune_info["cv_flux_weight_branches"],
        "cv_xsec_weight_branches": tune_info["cv_xsec_weight_branches"],
        "genie_sys_weight_branches": tune_info["genie_sys_weight_branches"],
        "reco_tree": {
            "name": resolved_reco,
            "present": True,
            "num_entries": reco_entries,
            "num_branches": len(reco_branches),
        },
        "truth_tree": {
            "name": truth_tree,
            "present": bool(truth_present),
            "num_entries": truth_entries,
            "num_branches": len(truth_branches),
        },
        "meta_tree": {
            "name": meta_tree,
            "present": bool(meta_present),
            "num_entries": meta_entries,
            "POT_Used": float(meta_pot.get("POT_Used", 0.0)),
            "POT_Total": float(meta_pot.get("POT_Total", 0.0)),
        },
    }


def iter_minerva_two_tree(
    filepaths: Union[str, Path, Sequence[Union[str, Path]]],
    *,
    reco_tree: str = "MasterAnaDev",
    truth_tree: str = "Truth",
    meta_tree: str = "Meta",
    reco_branches: Optional[Sequence[str]] = None,
    truth_branches: Optional[Sequence[str]] = None,
    step_size: Union[int, str] = "100 MB",
    library: str = "ak",
    entry_stop_reco: Optional[int] = None,
    entry_stop_truth: Optional[int] = None,
    max_chunks: Optional[int] = None,
) -> Dict[str, Any]:
    """Open bounded-RAM branch-filtered streams for ``MasterAnaDev``, ``Truth``, and ``Meta`` trees.

    Works uniformly for local files, glob patterns, file lists, and remote ``root://`` /
    ``https://`` XRootD/WebDAV URIs. Returns a dictionary containing ``meta_pot``,
    ``reco_tree``, ``truth_tree``, ``reco_stream``, and ``truth_stream`` (``None`` when
    no ``Truth`` tree exists, such as DATA-only AnaTuples).
    """
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            "Two-tree MINERvA AnaTuple streaming requires 'uproot'. "
            "Install optional physics extras: pip install acdso[physics] (uproot, awkward)."
        ) from exc

    file_map, resolved_reco = _resolve_root_file_tree_map(filepaths, reco_tree, uproot)
    file_list = list(file_map.keys())
    first_file = file_list[0]

    has_truth = False
    with uproot.open(first_file) as rf:
        keys_map = {str(k).split(";", 1)[0]: str(k) for k in rf.keys()}
        if resolved_reco not in keys_map:
            resolved_reco = _pick_default_root_tree(rf, first_file)
        if truth_tree in keys_map and _is_root_ttree(rf[keys_map[truth_tree]]):
            has_truth = int(getattr(rf[keys_map[truth_tree]], "num_entries", 0)) > 0

    meta_pot = read_root_meta_pot(file_list, meta_tree=meta_tree)

    reco_filter: Optional[Any] = None
    if reco_branches is not None:
        r_set = {str(b) for b in reco_branches}

        def _reco_fn(bname: str, _s: Set[str] = r_set) -> bool:
            return str(bname) in _s

        reco_filter = _reco_fn

    reco_stream = iter_root_jagged(
        file_list,
        tree=resolved_reco,
        filter_name=reco_filter,
        step_size=step_size,
        library=library,
        entry_stop=entry_stop_reco,
        max_chunks=max_chunks,
    )

    truth_stream: Optional[Iterator[Any]] = None
    if has_truth:
        truth_filter: Optional[Any] = None
        if truth_branches is not None:
            t_set = {str(b) for b in truth_branches}

            def _truth_fn(bname: str, _s: Set[str] = t_set) -> bool:
                return str(bname) in _s

            truth_filter = _truth_fn

        truth_stream = iter_root_jagged(
            file_list,
            tree=truth_tree,
            filter_name=truth_filter,
            step_size=step_size,
            library=library,
            entry_stop=entry_stop_truth,
            max_chunks=max_chunks,
        )

    return {
        "files": file_list,
        "reco_tree": resolved_reco,
        "truth_tree": truth_tree if has_truth else None,
        "meta_pot": meta_pot,
        "reco_stream": reco_stream,
        "truth_stream": truth_stream,
    }


def load_scientific_file(
    filepath: Union[str, Path],
    *,
    key: Optional[str] = None,
    hdu_index: Optional[int] = None,
    tree: Optional[str] = None,
    branches: Optional[Sequence[str]] = None,
    entry_stop: Optional[int] = None,
) -> pd.DataFrame:
    """Unified dispatcher for scientific file formats (`.fits`, `.fit`, `.fts`, `.nc`, `.nc4`, `.h5`, `.hdf5`, `.root`)."""
    raw = str(filepath)
    if _is_remote_root_uri(raw):
        return load_root_table(raw, tree=tree, branches=branches, entry_stop=entry_stop)
    path = Path(filepath)
    ext = path.suffix.lower()
    if ext in (".fits", ".fit", ".fts"):
        return load_fits_table(path, hdu_index=hdu_index)
    if ext in (".nc", ".nc4", ".cdf"):
        return load_netcdf_table(path)
    if ext in (".h5", ".hdf5"):
        return load_hdf5_table(path, key=key)
    if ext == ".root":
        return load_root_table(path, tree=tree, branches=branches, entry_stop=entry_stop)
    raise ValueError(
        f"Unsupported scientific file suffix {ext!r}. Expected one of {sorted(SCIENTIFIC_SUFFIXES)}."
    )
