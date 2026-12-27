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

import importlib
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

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
            out[col] = out[col].to_numpy().astype(new_bo_fn("="))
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
        return pd.DataFrame(mat, columns=[f"pix_{c}" for c in range(n1)])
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
                    return pd.DataFrame(arr, columns=[f"col_{i}" for i in range(arr.shape[1])])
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
                        first_2d = pd.DataFrame(arr, columns=[f"{name}_{i}" for i in range(arr.shape[1])])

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


def list_root_keys(filepath: Union[str, Path]) -> List[Dict[str, Any]]:
    """Inspect all top-level keys (TTrees, TH1/TH2 histograms, matrices) in a CERN ROOT file."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"ROOT file not found: {path}")
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot inspect CERN ROOT file '{path}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot)."
        ) from exc

    summary: List[Dict[str, Any]] = []
    with uproot.open(str(path)) as rf:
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
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"ROOT file not found: {path}")
    try:
        uproot: Any = importlib.import_module("uproot")
    except ImportError as exc:
        raise ImportError(
            f"Cannot read CERN ROOT file '{path}': 'uproot' is not installed. "
            "Install optional physics extras: pip install acdso[physics] (uproot)."
        ) from exc

    with uproot.open(str(path)) as rf:
        keys = list(rf.keys())
        if not keys:
            raise ValueError(f"ROOT file '{path}' contains no keys/TTrees.")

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
            exprs = list(branches) if branches is not None else _select_scalar_root_branches(obj)
            df_root = obj.arrays(expressions=exprs, entry_stop=entry_stop, library="pd")
            if isinstance(df_root, pd.DataFrame):
                return _normalize_df_endianness(df_root)
            return _normalize_df_endianness(pd.DataFrame(df_root))

        if _root_histogram_ndim(obj) in (1, 2):
            return _root_hist_to_dataframe(obj)

        raise ValueError(
            f"ROOT object '{target_key}' in '{path}' ({getattr(obj, 'classname', type(obj).__name__)}) "
            "is neither a TTree nor a 1D/2D histogram (TH1/TH2)."
        )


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
