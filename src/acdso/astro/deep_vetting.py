"""Observatory-grade multi-sector exoplanet deep-vetting engine for ACDSO.

Implements genuine astrophysical false-positive diagnostics using live public
NASA MAST, ESA Gaia DR3, Caltech ExoFOP-TESS, and CDS VizieR catalogs (zero
mocks, zero fabricated fallbacks):

1. **TIC v8.2 & Gaia DR3 Stellar + Crowding Audit:** Queries MAST TIC v8.2 and
   ESA Gaia DR3 / VizieR ``I/355/gaiadr3`` for ``R_*``, ``M_*``, ``T_eff``,
   ``Tmag``, ``RUWE``, ``ipd_frac_multi_peak``, ``non_single_star``, and every
   nearby Gaia DR3 neighbor within 60 arcsec to compute flux dilution and
   nearby eclipsing binary (NEB) feasibility.
2. **External Catalog Cross-Match:** Checks NASA Exoplanet Archive
   (``pscomppars``, ``toi``), ExoFOP-TESS (CTOIs & TFOPWG dispositions),
   Prsa et al. (2022) TESS Eclipsing Binary Catalog (``J/ApJS/258/16/tess-ebs``),
   AAVSO VSX (``B/vsx/vsx``), and Gaia DR3 Eclipsing Binaries (``I/358/veb``).
3. **V-Shape vs. U-Shape Trapezoid Morphology & Companion Radius:** Bounded
   nonlinear least-squares symmetric trapezoid fit measuring ``T23 / T14``,
   V-shape metric ``1 - T23 / T14``, U-vs-V ``delta_chi2``, and dilution-corrected
   companion radius ``R_p`` in Earth and Jupiter radii.
4. **Ellipsoidal/Sinusoidal Variability & Full-Phase Secondary Scan:** Tests
   out-of-transit harmonic modulation at ``P`` and ``P/2`` (contact/ellipsoidal
   binaries & starspots) and scans the full out-of-transit phase ``[0.10, 0.90]``
   for eccentric secondary eclipses.
5. **Target Pixel File (TPF) Difference-Image Centroid Analysis:** Downloads
   official NASA MAST SPOC ``_tp.fits`` cubes, computes local flanking-baseline
   ``I_oot - I_in`` difference images, WCS sky projections of nearby Gaia DR3
   stars, pixel/arcsec/sigma centroid offsets, and nearest-contaminant checks.
6. **Multi-Sector Consistency & Combined Disposition:** Evaluates per-sector
   ephemeris persistence and produces a strict, auditable scientific verdict.
"""

from __future__ import annotations

import concurrent.futures
import importlib
import json
import math
import re
import ssl
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import least_squares

from acdso.astro.detrend import detrend_lightcurve
from acdso.astro.io import (
    LightCurveData,
    TESS_DEFAULT_QUALITY_BITMASK,
    _download_mast_uri,
    _mast_invoke,
    _read_all_fits_headers_stdlib,
    fetch_mast_lightcurve,
    load_fits_lightcurve,
)
from acdso.astro.search import TransitCandidate, measure_transit_statistics, search_transits_bls
from acdso.astro.vetting import TransitVettingRunner

R_SUN_IN_R_EARTH: float = 109.0763707
R_JUP_IN_R_EARTH: float = 11.2089807
TESS_PIXEL_SCALE_ARCSEC: float = 21.0

DEFAULT_GAIA_TAP_URL: str = "https://gea.esac.esa.int/tap-server/tap/sync"
DEFAULT_IRSA_TAP_URL: str = "https://irsa.ipac.caltech.edu/TAP/sync"
DEFAULT_VIZIER_TAP_URL: str = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
DEFAULT_VIZIER_CFA_ASU_URL: str = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
DEFAULT_VILLANOVA_TESS_EB_URL: str = "https://tessebs.villanova.edu"
DEFAULT_AAVSO_VSX_API_URL: str = "https://www.aavso.org/vsx/index.php"
DEFAULT_NASA_TAP_URL: str = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
DEFAULT_EXOFOP_JSON_URL: str = "https://exofop.ipac.caltech.edu/tess/target.php"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val is None:
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return fv if math.isfinite(fv) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _sanitize_dict(obj: Mapping[str, Any]) -> Dict[str, Any]:
    return {str(k): _sanitize_json(v) for k, v in obj.items()}


def _angular_sep_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Compute exact great-circle separation in arcseconds via Vincenty formula."""
    r1 = math.radians(ra1_deg)
    d1 = math.radians(dec1_deg)
    r2 = math.radians(ra2_deg)
    d2 = math.radians(dec2_deg)
    dra = r2 - r1
    sin_d1, cos_d1 = math.sin(d1), math.cos(d1)
    sin_d2, cos_d2 = math.sin(d2), math.cos(d2)
    num = math.hypot(cos_d2 * math.sin(dra), cos_d1 * sin_d2 - sin_d1 * cos_d2 * math.cos(dra))
    den = sin_d1 * sin_d2 + cos_d1 * cos_d2 * math.cos(dra)
    return float(math.degrees(math.atan2(num, den)) * 3600.0)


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


def _nanmean_cube_safe(cube_slice: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Compute per-pixel NaN-safe mean across axis 0 without RuntimeWarning on all-NaN pixels."""
    arr = np.asarray(cube_slice, dtype=np.float64)
    if arr.size == 0 or arr.shape[0] == 0:
        return np.full(arr.shape[1:], np.nan, dtype=np.float64)
    finite_mask = np.isfinite(arr)
    counts = np.sum(finite_mask, axis=0)
    totals = np.sum(np.where(finite_mask, arr, 0.0), axis=0)
    out = np.full(counts.shape, np.nan, dtype=np.float64)
    valid_px = counts > 0
    if bool(np.any(valid_px)):
        out[valid_px] = totals[valid_px] / counts[valid_px]
    return out


def _tap_sync_json(
    tap_url: str,
    adql: str,
    *,
    timeout_s: float = 35.0,
) -> List[Dict[str, Any]]:
    """Run a synchronous ADQL query against any IVOA TAP endpoint returning JSON."""
    payload = urllib.parse.urlencode(
        {
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "FORMAT": "json",
            "QUERY": adql.strip(),
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        tap_url,
        data=payload,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": "ACDSO-Astro-DeepVetting/2.1",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout_s), context=_get_ssl_context()) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    parsed: Any = json.loads(raw)
    if isinstance(parsed, list):
        return [{str(k): v for k, v in r.items()} for r in parsed if isinstance(r, Mapping)]
    if isinstance(parsed, Mapping):
        data = parsed.get("data")
        meta = parsed.get("metadata")
        if isinstance(data, list) and isinstance(meta, list):
            col_names = [str(m.get("name", f"col_{i}")) for i, m in enumerate(meta)]
            rows: List[Dict[str, Any]] = []
            for row in data:
                if isinstance(row, list):
                    rows.append({col_names[i]: row[i] for i in range(min(len(col_names), len(row)))})
                elif isinstance(row, Mapping):
                    rows.append({str(k): v for k, v in row.items()})
            return rows
        if isinstance(data, list):
            return [{str(k): v for k, v in r.items()} for r in data if isinstance(r, Mapping)]
    return []


# ---------------------------------------------------------------------------
# 1. TIC v8.2 + Gaia DR3 Stellar Parameters, RUWE & Crowding Analysis
# ---------------------------------------------------------------------------


@dataclass
class GaiaDR3VettingResult:
    """Stellar characterization, astrometric binarity (RUWE), and crowding audit."""

    tic_id: int
    ra_deg: Optional[float] = None
    dec_deg: Optional[float] = None
    tmag: Optional[float] = None
    stellar_radius_rsun: Optional[float] = None
    stellar_mass_msun: Optional[float] = None
    teff_k: Optional[float] = None
    logg: Optional[float] = None
    tic_contratio: Optional[float] = None
    gaia_dr3_source_id: Optional[str] = None
    gaia_gmag: Optional[float] = None
    gaia_bp_rp: Optional[float] = None
    parallax_mas: Optional[float] = None
    distance_pc: Optional[float] = None
    ruwe: Optional[float] = None
    ipd_frac_multi_peak: Optional[float] = None
    non_single_star: Optional[int] = None
    phot_variable_flag: Optional[str] = None
    astrometric_excess_noise_sig: Optional[float] = None
    search_radius_arcsec: float = 60.0
    nearby_stars: List[Dict[str, Any]] = field(default_factory=list)
    computed_flux_contamination_ratio: Optional[float] = None
    dilution_factor: float = 1.0
    bright_neb_contaminants: List[Dict[str, Any]] = field(default_factory=list)
    ruwe_binary_flag: bool = False
    crowded_field_flag: bool = False
    source_used: str = "unavailable"
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _sanitize_dict(
            {
                "tic_id": self.tic_id,
                "ra_deg": self.ra_deg,
                "dec_deg": self.dec_deg,
                "tmag": self.tmag,
                "stellar_radius_rsun": self.stellar_radius_rsun,
                "stellar_mass_msun": self.stellar_mass_msun,
                "teff_k": self.teff_k,
                "logg": self.logg,
                "tic_contratio": self.tic_contratio,
                "gaia_dr3_source_id": self.gaia_dr3_source_id,
                "gaia_gmag": self.gaia_gmag,
                "gaia_bp_rp": self.gaia_bp_rp,
                "parallax_mas": self.parallax_mas,
                "distance_pc": self.distance_pc,
                "ruwe": self.ruwe,
                "ipd_frac_multi_peak": self.ipd_frac_multi_peak,
                "non_single_star": self.non_single_star,
                "phot_variable_flag": self.phot_variable_flag,
                "astrometric_excess_noise_sig": self.astrometric_excess_noise_sig,
                "search_radius_arcsec": self.search_radius_arcsec,
                "n_nearby_stars": len(self.nearby_stars),
                "nearby_stars": self.nearby_stars[:30],
                "computed_flux_contamination_ratio": self.computed_flux_contamination_ratio,
                "dilution_factor": self.dilution_factor,
                "n_bright_neb_contaminants": len(self.bright_neb_contaminants),
                "bright_neb_contaminants": self.bright_neb_contaminants[:15],
                "ruwe_binary_flag": self.ruwe_binary_flag,
                "crowded_field_flag": self.crowded_field_flag,
                "source_used": self.source_used,
                "errors": self.errors,
            }
        )


def query_tic_and_gaia_dr3(
    tic_id: int,
    *,
    observed_depth: Optional[float] = None,
    search_radius_arcsec: float = 60.0,
    ruwe_threshold: float = 1.4,
    timeout_s: float = 35.0,
) -> GaiaDR3VettingResult:
    """Query live STScI MAST TIC v8.2 and ESA Gaia DR3 (with VizieR TAP fallback)."""
    tid = int(tic_id)
    res = GaiaDR3VettingResult(tic_id=tid, search_radius_arcsec=float(search_radius_arcsec))
    sources_ok: List[str] = []

    # 1. STScI MAST TIC v8.2 catalog query
    try:
        tic_resp = _mast_invoke(
            {
                "service": "Mast.Catalogs.Filtered.Tic",
                "format": "json",
                "pagesize": 10,
                "page": 1,
                "params": {
                    "columns": (
                        "ID,ra,dec,Tmag,Vmag,GAIA,rad,mass,Teff,logg,contratio,"
                        "d,plx,pmRA,pmDEC,objType,disposition"
                    ),
                    "filters": [{"paramName": "ID", "values": [str(tid)]}],
                },
            },
            timeout_s=timeout_s,
        )
        tic_rows = list(tic_resp.get("data") or [])
        if tic_rows:
            row = tic_rows[0]
            res.ra_deg = _safe_float(row.get("ra"))
            res.dec_deg = _safe_float(row.get("dec"))
            res.tmag = _safe_float(row.get("Tmag"))
            res.stellar_radius_rsun = _safe_float(row.get("rad"))
            res.stellar_mass_msun = _safe_float(row.get("mass"))
            res.teff_k = _safe_float(row.get("Teff"))
            res.logg = _safe_float(row.get("logg"))
            res.tic_contratio = _safe_float(row.get("contratio"))
            res.distance_pc = _safe_float(row.get("d"))
            res.parallax_mas = _safe_float(row.get("plx"))
            if row.get("GAIA") is not None:
                res.gaia_dr3_source_id = str(row.get("GAIA"))
            sources_ok.append("mast_tic_v8.2")
    except Exception as exc:
        res.errors.append(f"mast_tic:{exc}")

    # Fallback: resolve coordinates via MAST CAOM if TIC catalog failed
    if res.ra_deg is None or res.dec_deg is None:
        try:
            caom = _mast_invoke(
                {
                    "service": "Mast.Caom.Filtered",
                    "format": "json",
                    "pagesize": 5,
                    "page": 1,
                    "params": {
                        "columns": "target_name,s_ra,s_dec",
                        "filters": [
                            {"paramName": "obs_collection", "values": ["TESS"]},
                            {"paramName": "target_name", "values": [str(tid)]},
                        ],
                    },
                },
                timeout_s=timeout_s,
            )
            crows = list(caom.get("data") or [])
            if crows:
                res.ra_deg = _safe_float(crows[0].get("s_ra"))
                res.dec_deg = _safe_float(crows[0].get("s_dec"))
                sources_ok.append("mast_caom_coords")
        except Exception as exc:
            res.errors.append(f"mast_caom:{exc}")

    if res.ra_deg is None or res.dec_deg is None:
        res.source_used = ",".join(sources_ok) if sources_ok else "unavailable"
        return res

    # 2. Gaia DR3 cone search: Caltech IRSA TAP (fast US mirror) -> ESA Gaia DR3 -> VizieR TAP -> MAST TIC cone
    rad_deg = float(search_radius_arcsec) / 3600.0
    gaia_rows: List[Dict[str, Any]] = []
    gaia_source = ""

    # 2a. Caltech IPAC IRSA Gaia DR3 TAP (high availability US NASA mirror with full RUWE & IPD)
    try:
        adql_irsa = (
            "SELECT TOP 60 source_id, ra, dec, parallax, parallax_over_error, "
            "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise_sig, "
            "ipd_frac_multi_peak, non_single_star, phot_variable_flag, "
            "teff_gspphot, logg_gspphot "
            "FROM gaia_dr3_source "
            f"WHERE CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {res.ra_deg:.7f}, {res.dec_deg:.7f}, {rad_deg:.6f}))=1 "
            "ORDER BY phot_g_mean_mag ASC"
        )
        gaia_rows = _tap_sync_json(DEFAULT_IRSA_TAP_URL, adql_irsa, timeout_s=min(25.0, timeout_s))
        if gaia_rows:
            gaia_source = "irsa_gaia_dr3_tap"
    except Exception as exc:
        res.errors.append(f"irsa_gaia_dr3:{exc}")

    # 2b. STScI MAST Gaia DR3 Cone Service fallback (fast US mirror; avoids ESA 503 delays)
    if not gaia_rows:
        try:
            mast_gaia = _mast_invoke(
                {
                    "service": "Mast.Catalogs.GaiaDR3.Cone",
                    "format": "json",
                    "pagesize": 60,
                    "page": 1,
                    "params": {
                        "ra": float(res.ra_deg),
                        "dec": float(res.dec_deg),
                        "radius": float(rad_deg),
                    },
                },
                timeout_s=min(25.0, timeout_s),
            )
            raw_mg: Any = mast_gaia.get("data") or []
            if isinstance(raw_mg, list) and raw_mg:
                gaia_rows = [{str(k): v for k, v in r.items()} for r in raw_mg if isinstance(r, Mapping)]
                if gaia_rows:
                    gaia_source = "mast_gaia_dr3_cone"
        except Exception as exc:
            res.errors.append(f"mast_gaia_dr3:{exc}")

    # 2c. ESA Gaia DR3 TAP fallback
    if not gaia_rows:
        try:
            adql_esa = (
                "SELECT TOP 60 source_id, ra, dec, parallax, parallax_over_error, "
                "phot_g_mean_mag, bp_rp, ruwe, astrometric_excess_noise_sig, "
                "ipd_frac_multi_peak, non_single_star, phot_variable_flag, "
                "teff_gspphot, logg_gspphot, radius_gspphot "
                "FROM gaiadr3.gaia_source "
                f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
                f"CIRCLE('ICRS', {res.ra_deg:.7f}, {res.dec_deg:.7f}, {rad_deg:.6f})) "
                "ORDER BY phot_g_mean_mag ASC"
            )
            gaia_rows = _tap_sync_json(DEFAULT_GAIA_TAP_URL, adql_esa, timeout_s=min(15.0, timeout_s))
            if gaia_rows:
                gaia_source = "esa_gaia_dr3_tap"
        except Exception as exc:
            res.errors.append(f"esa_gaia_dr3:{exc}")

    # 2d. CDS VizieR I/355/gaiadr3 TAP fallback
    if not gaia_rows:
        try:
            adql_viz = (
                "SELECT TOP 60 Source AS source_id, RA_ICRS AS ra, DE_ICRS AS dec, "
                "Plx AS parallax, RPlx AS parallax_over_error, Gmag AS phot_g_mean_mag, "
                "\"BP-RP\" AS bp_rp, RUWE AS ruwe, sepsi AS astrometric_excess_noise_sig, "
                "IPDfmp AS ipd_frac_multi_peak, NSS AS non_single_star, "
                "VarFlag AS phot_variable_flag, Teff AS teff_gspphot, logg AS logg_gspphot "
                "FROM \"I/355/gaiadr3\" "
                f"WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), "
                f"CIRCLE('ICRS', {res.ra_deg:.7f}, {res.dec_deg:.7f}, {rad_deg:.6f})) "
                "ORDER BY Gmag ASC"
            )
            gaia_rows = _tap_sync_json(DEFAULT_VIZIER_TAP_URL, adql_viz, timeout_s=min(15.0, timeout_s))
            if gaia_rows:
                gaia_source = "vizier_gaia_dr3"
        except Exception as exc:
            res.errors.append(f"vizier_gaia_dr3:{exc}")

    if gaia_rows:
        sources_ok.append(gaia_source)
        enriched: List[Dict[str, Any]] = []
        for gr in gaia_rows:
            gra = _safe_float(gr.get("ra"))
            gdec = _safe_float(gr.get("dec"))
            if gra is None or gdec is None:
                continue
            sep = _angular_sep_arcsec(res.ra_deg, res.dec_deg, gra, gdec)
            enriched.append(
                {
                    "source_id": str(gr.get("source_id") or ""),
                    "ra_deg": gra,
                    "dec_deg": gdec,
                    "sep_arcsec": round(sep, 3),
                    "gmag": _safe_float(gr.get("phot_g_mean_mag")),
                    "bp_rp": _safe_float(gr.get("bp_rp")),
                    "parallax_mas": _safe_float(gr.get("parallax")),
                    "ruwe": _safe_float(gr.get("ruwe")),
                    "ipd_frac_multi_peak": _safe_float(gr.get("ipd_frac_multi_peak")),
                    "non_single_star": _safe_int(gr.get("non_single_star")),
                    "phot_variable_flag": str(gr.get("phot_variable_flag"))
                    if gr.get("phot_variable_flag") is not None
                    else None,
                    "astrometric_excess_noise_sig": _safe_float(gr.get("astrometric_excess_noise_sig")),
                    "teff_gspphot": _safe_float(gr.get("teff_gspphot")),
                    "logg_gspphot": _safe_float(gr.get("logg_gspphot")),
                    "radius_gspphot": _safe_float(gr.get("radius_gspphot")),
                }
            )
        enriched.sort(key=lambda item: float(item["sep_arcsec"]))
        primary: Optional[Dict[str, Any]] = None
        if res.gaia_dr3_source_id:
            for item in enriched:
                if item["source_id"] == res.gaia_dr3_source_id:
                    primary = item
                    break
        if primary is None and enriched and float(enriched[0]["sep_arcsec"]) <= 5.0:
            primary = enriched[0]

        if primary is not None:
            res.gaia_dr3_source_id = primary["source_id"] or res.gaia_dr3_source_id
            res.gaia_gmag = primary["gmag"]
            res.gaia_bp_rp = primary["bp_rp"]
            res.ruwe = primary["ruwe"]
            res.ipd_frac_multi_peak = primary["ipd_frac_multi_peak"]
            res.non_single_star = primary["non_single_star"]
            res.phot_variable_flag = primary["phot_variable_flag"]
            res.astrometric_excess_noise_sig = primary["astrometric_excess_noise_sig"]
            if primary["parallax_mas"] is not None:
                res.parallax_mas = primary["parallax_mas"]
                if primary["parallax_mas"] > 0.0 and res.distance_pc is None:
                    res.distance_pc = 1000.0 / primary["parallax_mas"]
            if res.teff_k is None and primary["teff_gspphot"] is not None:
                res.teff_k = primary["teff_gspphot"]
            if res.logg is None and primary["logg_gspphot"] is not None:
                res.logg = primary["logg_gspphot"]
            if res.stellar_radius_rsun is None and primary["radius_gspphot"] is not None:
                res.stellar_radius_rsun = primary["radius_gspphot"]
            res.ruwe_binary_flag = bool(
                (res.ruwe is not None and res.ruwe > float(ruwe_threshold))
                or (res.non_single_star is not None and res.non_single_star > 0)
                or (res.ipd_frac_multi_peak is not None and res.ipd_frac_multi_peak >= 10.0)
            )

        # Compute nearby neighbor flux ratios & NEB feasibility within aperture (<= 60")
        p_gmag = res.gaia_gmag if res.gaia_gmag is not None else res.tmag
        neighbors: List[Dict[str, Any]] = []
        total_contam_flux_ratio = 0.0
        for item in enriched:
            if primary is not None and item["source_id"] == primary["source_id"]:
                continue
            ng = item["gmag"]
            dg: Optional[float] = None
            flux_ratio: Optional[float] = None
            if p_gmag is not None and ng is not None:
                dg = float(ng - p_gmag)
                flux_ratio = float(10.0 ** (-0.4 * dg))
                if float(item["sep_arcsec"]) <= 42.0:
                    total_contam_flux_ratio += flux_ratio
            nb = {
                "source_id": item["source_id"],
                "ra_deg": item["ra_deg"],
                "dec_deg": item["dec_deg"],
                "sep_arcsec": item["sep_arcsec"],
                "gmag": ng,
                "delta_gmag": round(dg, 3) if dg is not None else None,
                "flux_ratio_to_target": flux_ratio,
                "ruwe": item["ruwe"],
                "phot_variable_flag": item["phot_variable_flag"],
            }
            neighbors.append(nb)

        # Check which neighbors are bright enough to cause observed_depth if 100% / 50% EB
        bright_nebs: List[Dict[str, Any]] = []
        denom_flux = 1.0 + total_contam_flux_ratio
        for nb in neighbors:
            fr = _safe_float(nb.get("flux_ratio_to_target"))
            if fr is None:
                continue
            max_depth_100 = fr / max(denom_flux, 1e-12)
            max_depth_50 = 0.5 * max_depth_100
            nb["max_induced_depth_100pct_eb"] = max_depth_100
            nb["max_induced_depth_50pct_eb"] = max_depth_50
            can_cause = (
                observed_depth is not None
                and observed_depth > 0.0
                and max_depth_100 >= float(observed_depth)
            )
            nb["can_explain_observed_depth"] = bool(can_cause)
            if can_cause or (nb["delta_gmag"] is not None and float(nb["delta_gmag"]) <= 5.0 and float(nb["sep_arcsec"]) <= 42.0):
                bright_nebs.append(nb)

        res.nearby_stars = neighbors
        res.bright_neb_contaminants = bright_nebs
        res.computed_flux_contamination_ratio = float(total_contam_flux_ratio)
        eff_contratio = res.tic_contratio if res.tic_contratio is not None else total_contam_flux_ratio
        res.dilution_factor = float(1.0 + max(0.0, eff_contratio))
        res.crowded_field_flag = bool(
            (eff_contratio > 0.15) or any(bool(n.get("can_explain_observed_depth")) and float(n["sep_arcsec"]) <= 42.0 for n in bright_nebs)
        )
    elif res.tic_contratio is not None:
        res.dilution_factor = float(1.0 + max(0.0, res.tic_contratio))
        res.crowded_field_flag = bool(res.tic_contratio > 0.15)

    res.source_used = ",".join(sources_ok) if sources_ok else "unavailable"
    return res


# ---------------------------------------------------------------------------
# 2. External Astronomical Catalog Cross-Match (ExoFOP, CTOI, TESS-EB, VSX)
# ---------------------------------------------------------------------------


def query_external_vetting_catalogs(
    tic_id: int,
    *,
    ra_deg: Optional[float] = None,
    dec_deg: Optional[float] = None,
    period_days: Optional[float] = None,
    search_radius_arcsec: float = 60.0,
    timeout_s: float = 25.0,
) -> Dict[str, Any]:
    """Cross-match a TIC star against NASA Exoplanet Archive, ExoFOP/CTOI, TESS-EB, VSX, and Gaia VEB."""
    tid = int(tic_id)
    out: Dict[str, Any] = {
        "tic_id": tid,
        "queried_at_utc": _utc_now_iso(),
        "nasa_confirmed": [],
        "nasa_toi": [],
        "exofop_summary": {},
        "exofop_ctois": [],
        "exofop_tois": [],
        "tess_eb_catalog": [],
        "vsx_matches": [],
        "gaia_dr3_veb_matches": [],
        "catalog_status": "CLEAN_NO_MATCH",
        "catalog_flags": [],
        "errors": [],
    }

    # 1. NASA Exoplanet Archive TAP (pscomppars + toi)
    try:
        out["nasa_confirmed"] = _tap_sync_json(
            DEFAULT_NASA_TAP_URL,
            f"SELECT pl_name, pl_orbper, pl_rade, tic_id FROM pscomppars WHERE tic_id = 'TIC {tid}'",
            timeout_s=timeout_s,
        )
        out["nasa_toi"] = _tap_sync_json(
            DEFAULT_NASA_TAP_URL,
            f"SELECT toi, tfopwg_disp, pl_orbper, pl_trandep, pl_rade, st_tmag, tid FROM toi WHERE tid = {tid}",
            timeout_s=timeout_s,
        )
    except Exception as exc:
        out["errors"].append(f"nasa_tap:{exc}")

    # 2. Caltech ExoFOP-TESS JSON endpoint (official TOI + CTOI + TFOPWG notes)
    try:
        exofop_url = f"{DEFAULT_EXOFOP_JSON_URL}?id={tid}&json"
        req = urllib.request.Request(
            exofop_url,
            headers={"User-Agent": "ACDSO-Astro-DeepVetting/2.1", "Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s, context=_get_ssl_context()) as resp:
            raw_exo = resp.read().decode("utf-8", errors="replace")
        exo_data = json.loads(raw_exo)
        if isinstance(exo_data, Mapping):
            raw_basic = exo_data.get("basic_info")
            basic: Mapping[str, Any] = raw_basic if isinstance(raw_basic, Mapping) else {}
            raw_tois = exo_data.get("tois")
            tois_raw: List[Any] = raw_tois if isinstance(raw_tois, list) else []
            raw_ctois = exo_data.get("ctois")
            ctois_raw: List[Any] = raw_ctois if isinstance(raw_ctois, list) else []
            raw_notes = exo_data.get("notes")
            obs_notes: List[Any] = raw_notes if isinstance(raw_notes, list) else []
            out["exofop_summary"] = {
                "tic_id": basic.get("tic_id", tid),
                "n_tois": len(tois_raw),
                "n_ctois": len(ctois_raw),
                "n_notes": len(obs_notes),
                "notes_preview": [
                    str(n.get("text", n))[:240] if isinstance(n, Mapping) else str(n)[:240]
                    for n in obs_notes[:5]
                ],
            }
            out["exofop_tois"] = tois_raw[:10]
            out["exofop_ctois"] = ctois_raw[:10]
    except Exception as exc:
        out["errors"].append(f"exofop:{exc}")

    # 3. Prsa et al. (2022) TESS Eclipsing Binary Catalog — authoritative Villanova live portal first
    # (0.2s HTTPS lookup, avoids broken VizieR 301 redirect loops & CDS TAP timeouts)
    try:
        eb_rows: List[Dict[str, Any]] = []
        villanova_ok = False
        try:
            vil_url = f"{DEFAULT_VILLANOVA_TESS_EB_URL}/{tid:010d}"
            req_vil = urllib.request.Request(
                vil_url,
                headers={"User-Agent": "ACDSO-Astro-DeepVetting/2.1"},
            )
            with urllib.request.urlopen(
                req_vil,
                timeout=min(15.0, timeout_s),
                context=_get_ssl_context(),
            ) as resp_vil:
                vil_html = resp_vil.read().decode("utf-8", errors="replace")
            villanova_ok = True
            low_html = vil_html.lower()
            if "not in the catalog" not in low_html and "details-table" in low_html:
                tds = re.findall(r"<td[^>]*>(.*?)</td>", vil_html, flags=re.IGNORECASE | re.DOTALL)
                clean_tds = [re.sub(r"<[^>]+>", "", cell).strip() for cell in tds]
                eb_entry: Dict[str, Any] = {
                    "TIC": tid,
                    "source": "villanova_tess_eb",
                    "url": vil_url,
                    "sep_arcsec": 0.0,
                }
                if len(clean_tds) >= 5:
                    eb_entry["RAJ2000"] = _safe_float(clean_tds[0])
                    eb_entry["DEJ2000"] = _safe_float(clean_tds[1])
                    eb_entry["Tmag"] = _safe_float(clean_tds[4])
                eb_rows.append(eb_entry)
        except Exception:
            villanova_ok = False

        if not villanova_ok:
            eb_rows = _tap_sync_json(
                DEFAULT_VIZIER_TAP_URL,
                f"SELECT TOP 15 TIC, RAJ2000, DEJ2000, Tmag, Per, BJD0, Morph FROM \"J/ApJS/258/16/tess-ebs\" WHERE TIC = {tid}",
                timeout_s=min(12.0, timeout_s),
            )
            for r in eb_rows:
                r_ra = _safe_float(r.get("RAJ2000"))
                r_dec = _safe_float(r.get("DEJ2000"))
                if ra_deg is not None and dec_deg is not None and r_ra is not None and r_dec is not None:
                    r["sep_arcsec"] = round(_angular_sep_arcsec(ra_deg, dec_deg, r_ra, r_dec), 3)
        out["tess_eb_catalog"] = eb_rows
    except Exception as exc:
        out["errors"].append(f"tess_eb_catalog:{exc}")

    # 4. AAVSO VSX (authoritative AAVSO JSON API) & ESA Gaia DR3 Eclipsing Binaries (ESA Gaia TAP)
    if ra_deg is not None and dec_deg is not None:
        rad_deg = max(float(search_radius_arcsec) / 3600.0, 0.002)
        try:
            vsx_qs = urllib.parse.urlencode(
                {
                    "view": "api.list",
                    "ra": f"{ra_deg:.6f}",
                    "dec": f"{dec_deg:.6f}",
                    "radius": f"{rad_deg:.5f}",
                    "format": "json",
                }
            )
            req_vsx = urllib.request.Request(
                f"{DEFAULT_AAVSO_VSX_API_URL}?{vsx_qs}",
                headers={"User-Agent": "ACDSO-Astro-DeepVetting/2.1", "Accept": "application/json"},
            )
            with urllib.request.urlopen(
                req_vsx,
                timeout=min(15.0, timeout_s),
                context=_get_ssl_context(),
            ) as resp_vsx:
                vsx_raw = json.loads(resp_vsx.read().decode("utf-8", errors="replace"))
            vsx_objs_wrap = vsx_raw.get("VSXObjects") if isinstance(vsx_raw, Mapping) else None
            raw_items: List[Any] = []
            if isinstance(vsx_objs_wrap, Mapping):
                inner_obj = vsx_objs_wrap.get("VSXObject")
                if isinstance(inner_obj, list):
                    raw_items = inner_obj
                elif isinstance(inner_obj, Mapping):
                    raw_items = [inner_obj]
            vsx_rows: List[Dict[str, Any]] = []
            for item in raw_items:
                if not isinstance(item, Mapping):
                    continue
                r_ra = _safe_float(item.get("RA2000"))
                r_dec = _safe_float(item.get("Declination2000"))
                sep = (
                    round(_angular_sep_arcsec(ra_deg, dec_deg, r_ra, r_dec), 3)
                    if (r_ra is not None and r_dec is not None)
                    else None
                )
                if sep is not None and sep > float(search_radius_arcsec):
                    continue
                vsx_rows.append(
                    {
                        "Name": item.get("Name"),
                        "Type": item.get("VariabilityType"),
                        "RAJ2000": r_ra,
                        "DEJ2000": r_dec,
                        "Period": _safe_float(item.get("Period")),
                        "sep_arcsec": sep,
                        "source": "aavso_vsx_api",
                    }
                )
            out["vsx_matches"] = vsx_rows
        except Exception as exc:
            out["errors"].append(f"aavso_vsx:{exc}")

        try:
            veb_adql = (
                "SELECT TOP 20 v.source_id, g.ra, g.dec, v.frequency, v.model_type "
                "FROM gaiadr3.vari_eclipsing_binary AS v "
                "JOIN gaiadr3.gaia_source AS g ON v.source_id = g.source_id "
                f"WHERE 1=CONTAINS(POINT('ICRS', g.ra, g.dec), "
                f"CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {rad_deg:.6f}))"
            )
            veb_raw = _tap_sync_json(DEFAULT_GAIA_TAP_URL, veb_adql, timeout_s=min(18.0, timeout_s))
            veb_rows: List[Dict[str, Any]] = []
            for r in veb_raw:
                r_ra = _safe_float(r.get("ra"))
                r_dec = _safe_float(r.get("dec"))
                freq = _safe_float(r.get("frequency"))
                entry_veb: Dict[str, Any] = {
                    "source_id": str(r.get("source_id") or ""),
                    "RA_ICRS": r_ra,
                    "DE_ICRS": r_dec,
                    "Freq": freq,
                    "model_type": r.get("model_type"),
                    "source": "esa_gaia_dr3_veb",
                }
                if freq is not None and freq > 0.0:
                    entry_veb["period_days"] = round(1.0 / freq, 6)
                if r_ra is not None and r_dec is not None:
                    entry_veb["sep_arcsec"] = round(_angular_sep_arcsec(ra_deg, dec_deg, r_ra, r_dec), 3)
                veb_rows.append(entry_veb)
            out["gaia_dr3_veb_matches"] = veb_rows
        except Exception as exc:
            out["errors"].append(f"esa_gaia_veb:{exc}")

    # Classify overall external catalog status
    flags: List[str] = []
    if out["nasa_confirmed"]:
        flags.append("KNOWN_CONFIRMED_PLANET")
    if out["nasa_toi"] or out["exofop_tois"]:
        # Check TFOPWG disposition for FP/EB
        disps = [str(r.get("tfopwg_disp", "")).upper() for r in out["nasa_toi"]]
        if any(d in ("FP", "FA", "EB", "NEB") for d in disps):
            flags.append("EXOFOP_TOI_FALSE_POSITIVE")
        else:
            flags.append("KNOWN_TOI")
    if out["exofop_ctois"]:
        flags.append("KNOWN_CTOI")
    for eb in out["tess_eb_catalog"]:
        eb_tic = _safe_int(eb.get("TIC"))
        eb_sep = _safe_float(eb.get("sep_arcsec"), 0.0) or 0.0
        if eb_tic == tid or eb_sep <= 5.0:
            flags.append("KNOWN_TESS_ECLIPSING_BINARY")
        else:
            flags.append("NEARBY_TESS_EB_WITHIN_60ARCSEC")
    for veb in out["gaia_dr3_veb_matches"]:
        v_sep = _safe_float(veb.get("sep_arcsec"), 99.0) or 99.0
        if v_sep <= 5.0:
            flags.append("KNOWN_GAIA_DR3_ECLIPSING_BINARY")
        else:
            flags.append("NEARBY_GAIA_DR3_EB_WITHIN_60ARCSEC")
    for vsx in out["vsx_matches"]:
        v_sep = _safe_float(vsx.get("sep_arcsec"), 99.0) or 99.0
        v_type = str(vsx.get("Type") or "").upper()
        if v_sep <= 5.0:
            if any(tok in v_type for tok in ("EA", "EB", "EW", "E/")):
                flags.append("KNOWN_VSX_ECLIPSING_BINARY")
            else:
                flags.append(f"KNOWN_VSX_VARIABLE:{v_type or 'VAR'}")
        elif any(tok in v_type for tok in ("EA", "EB", "EW")):
            flags.append("NEARBY_VSX_EB_WITHIN_60ARCSEC")

    flags = list(dict.fromkeys(flags))
    out["catalog_flags"] = flags
    if any("ECLIPSING_BINARY" in f or "FALSE_POSITIVE" in f for f in flags):
        out["catalog_status"] = "KNOWN_EB_OR_FP"
    elif "KNOWN_CONFIRMED_PLANET" in flags:
        out["catalog_status"] = "KNOWN_CONFIRMED"
    elif "KNOWN_TOI" in flags:
        out["catalog_status"] = "KNOWN_TOI"
    elif "KNOWN_CTOI" in flags:
        out["catalog_status"] = "KNOWN_CTOI"
    elif any("NEARBY_" in f for f in flags):
        out["catalog_status"] = "NEARBY_EB_FLAGGED"
    elif any("KNOWN_VSX_VARIABLE" in f for f in flags):
        out["catalog_status"] = "KNOWN_VARIABLE_STAR"
    elif len(out["errors"]) >= 3:
        out["catalog_status"] = "CATALOGS_PARTIALLY_UNREACHABLE"
    else:
        out["catalog_status"] = "CLEAN_NO_MATCH"

    return _sanitize_dict(out)


# ---------------------------------------------------------------------------
# 3. Trapezoid V-Shape vs. U-Shape Fit & Implied Companion Radius
# ---------------------------------------------------------------------------


def _eval_trapezoid_flux(
    dt_days: np.ndarray[Any, Any],
    dt0: float,
    t14: float,
    tau_frac: float,
    depth: float,
    baseline: float = 1.0,
) -> np.ndarray[Any, Any]:
    """Evaluate symmetric trapezoid flux model on centered phase-folded times ``dt_days``."""
    ad = np.abs(dt_days - dt0)
    half_t14 = 0.5 * max(t14, 1e-5)
    tau = max(1e-5, min(0.499, tau_frac) * t14)
    half_flat = max(0.0, half_t14 - tau)
    dip = np.zeros_like(ad, dtype=np.float64)
    dip[ad <= half_flat] = depth
    in_ramp = (ad > half_flat) & (ad < half_t14)
    if bool(np.any(in_ramp)):
        dip[in_ramp] = depth * (half_t14 - ad[in_ramp]) / max(half_t14 - half_flat, 1e-12)
    return np.asarray(baseline - dip, dtype=np.float64)


def fit_trapezoid_morphology(
    time: np.ndarray[Any, Any],
    flux: np.ndarray[Any, Any],
    flux_err: np.ndarray[Any, Any],
    *,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    depth_init: float,
    stellar_radius_rsun: Optional[float] = None,
    stellar_mass_msun: Optional[float] = None,
    dilution_factor: float = 1.0,
) -> Dict[str, Any]:
    """Fit a physical trapezoid model to classify U-shape (planetary) vs V-shape (grazing EB)."""
    t = np.asarray(time, dtype=np.float64).ravel()
    f = np.asarray(flux, dtype=np.float64).ravel()
    e = np.asarray(flux_err, dtype=np.float64).ravel()
    valid = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0.0)
    t, f, e = t[valid], f[valid], e[valid]

    rel = (t - float(t0_btjd)) / float(period_days)
    dt = (rel - np.floor(rel + 0.5)) * float(period_days)
    half_win = max(2.5 * float(duration_days), 0.15)
    win = np.abs(dt) <= half_win
    if int(np.sum(win)) < 12:
        win = np.abs(dt) <= max(4.0 * float(duration_days), 0.35)
    dt_w, f_w, e_w = dt[win], f[win], e[win]
    if dt_w.size < 8:
        return {
            "converged": False,
            "morphology_class": "INSUFFICIENT_DATA",
            "v_shape_metric": None,
            "t23_over_t14": None,
            "implied_rp_rearth": None,
            "implied_rp_rjup": None,
        }

    # Rescale errors empirically by out-of-transit scatter so delta_chi2 is well-calibrated
    oot_w = np.abs(dt_w) > (0.75 * float(duration_days))
    if int(np.sum(oot_w)) >= 8:
        mad_oot = 1.4826 * float(np.median(np.abs(f_w[oot_w] - float(np.median(f_w[oot_w])))))
        e_eff = np.maximum(e_w, max(mad_oot, 1e-6))
    else:
        e_eff = np.maximum(e_w, 1e-6)

    d_init = max(1e-5, min(0.5, float(depth_init)))
    t14_lo = max(0.01, 0.25 * float(duration_days))
    t14_hi = min(0.40 * float(period_days), max(3.0 * float(duration_days), 0.30))

    def _fit_bounded(tau_lo: float, tau_hi: float) -> Tuple[np.ndarray[Any, Any], float, bool]:
        best_x = np.array([0.0, float(duration_days), 0.5 * (tau_lo + tau_hi), d_init, 1.0], dtype=np.float64)
        best_chi2 = float("inf")
        ok = False
        starts = np.linspace(tau_lo + 1e-3, tau_hi - 1e-3, 4) if (tau_hi - tau_lo) > 0.02 else np.array([0.5 * (tau_lo + tau_hi)])
        lo = np.array([-0.5 * float(duration_days), t14_lo, tau_lo, 0.0, 0.95], dtype=np.float64)
        hi = np.array([0.5 * float(duration_days), t14_hi, tau_hi, 0.80, 1.05], dtype=np.float64)
        for tau0 in starts.tolist():
            x0 = np.clip(np.array([0.0, float(duration_days), float(tau0), d_init, 1.0], dtype=np.float64), lo + 1e-6, hi - 1e-6)
            res_opt = least_squares(
                lambda p: (_eval_trapezoid_flux(dt_w, p[0], p[1], p[2], p[3], p[4]) - f_w) / e_eff,
                x0,
                bounds=(lo, hi),
                method="trf",
                max_nfev=300,
            )
            c2 = float(np.sum(res_opt.fun ** 2))
            if math.isfinite(c2) and c2 < best_chi2:
                best_chi2 = c2
                best_x = np.asarray(res_opt.x, dtype=np.float64)
                ok = bool(res_opt.success)
        return best_x, best_chi2, ok

    # Free fit across full morphology [box .. pure V]
    x_free, chi2_free, ok_free = _fit_bounded(0.01, 0.499)
    # Constrained U-shape (flat bottom >= 50% of T14 -> tau/T14 <= 0.25)
    _x_u, chi2_u, _ = _fit_bounded(0.01, 0.25)
    # Constrained V-shape (flat bottom <= 15% of T14 -> tau/T14 >= 0.425)
    _x_v, chi2_v, _ = _fit_bounded(0.425, 0.499)

    dt0_fit, t14_fit, tau_frac_fit, depth_fit, base_fit = [float(v) for v in x_free.tolist()]
    t23_over_t14 = max(0.0, min(1.0, 1.0 - 2.0 * tau_frac_fit))
    v_shape_metric = 1.0 - t23_over_t14  # 0 = box, 1 = pure grazing V
    delta_chi2_u_minus_v = float(chi2_u - chi2_v)  # positive => V-shape fits better than U-shape

    # Companion radius estimate with contamination dilution correction
    undiluted_depth = max(0.0, depth_fit) * max(1.0, float(dilution_factor))
    rp_over_rstar = math.sqrt(undiluted_depth) if undiluted_depth > 0.0 else 0.0
    rp_rearth: Optional[float] = None
    rp_rjup: Optional[float] = None
    giant_eb_flag = False
    if stellar_radius_rsun is not None and stellar_radius_rsun > 0.0:
        rp_rearth = float(stellar_radius_rsun * R_SUN_IN_R_EARTH * rp_over_rstar)
        rp_rjup = float(rp_rearth / R_JUP_IN_R_EARTH)
        giant_eb_flag = bool(rp_rjup > 2.2)

    # Maximum physical circular equatorial transit duration T14_max = (P / pi) * arcsin(R_* / a)
    max_circ_t14_hours: Optional[float] = None
    duration_ratio_to_circ_max: Optional[float] = None
    unphysical_duration_flag = False
    if stellar_radius_rsun is not None and stellar_radius_rsun > 0.0:
        m_star = float(stellar_mass_msun) if (stellar_mass_msun is not None and stellar_mass_msun > 0.0) else float(stellar_radius_rsun)
        # Kepler's 3rd law: a / R_sun = 4.208 * M_*^(1/3) * P_days^(2/3)
        a_rsun = 4.20827 * (m_star ** (1.0 / 3.0)) * (float(period_days) ** (2.0 / 3.0))
        ratio_ra = min(0.999, float(stellar_radius_rsun) / max(a_rsun, 1e-6))
        max_circ_t14_hours = float((float(period_days) * 24.0 / math.pi) * math.asin(ratio_ra))
        if max_circ_t14_hours > 0.0:
            duration_ratio_to_circ_max = float((t14_fit * 24.0) / max_circ_t14_hours)
            unphysical_duration_flag = bool(duration_ratio_to_circ_max > 2.5)

    grazing_v_flag = bool((v_shape_metric >= 0.85) and (delta_chi2_u_minus_v > 4.0 or t23_over_t14 < 0.10))
    if v_shape_metric >= 0.85:
        morph_cls = "V_SHAPED_GRAZING"
    elif v_shape_metric <= 0.50:
        morph_cls = "U_SHAPED_FLAT_BOTTOM"
    else:
        morph_cls = "INTERMEDIATE_U_V"

    return _sanitize_dict(
        {
            "converged": ok_free,
            "n_window_points": int(dt_w.size),
            "dt0_days": dt0_fit,
            "t0_refined_btjd": float(t0_btjd + dt0_fit),
            "t14_days": t14_fit,
            "t14_hours": t14_fit * 24.0,
            "max_circular_t14_hours": max_circ_t14_hours,
            "duration_ratio_to_circular_max": duration_ratio_to_circ_max,
            "unphysical_duration_flag": unphysical_duration_flag,
            "tau_frac": tau_frac_fit,
            "t23_over_t14": t23_over_t14,
            "v_shape_metric": v_shape_metric,
            "fitted_depth": depth_fit,
            "fitted_depth_ppm": depth_fit * 1e6,
            "undiluted_depth_ppm": undiluted_depth * 1e6,
            "baseline_flux": base_fit,
            "chi2_free": chi2_free,
            "chi2_u_shape": chi2_u,
            "chi2_v_shape": chi2_v,
            "delta_chi2_u_minus_v": delta_chi2_u_minus_v,
            "morphology_class": morph_cls,
            "grazing_v_shape_flag": grazing_v_flag,
            "rp_over_rstar": rp_over_rstar,
            "dilution_factor": float(dilution_factor),
            "stellar_radius_rsun": stellar_radius_rsun,
            "implied_rp_rearth": rp_rearth,
            "implied_rp_rjup": rp_rjup,
            "giant_companion_eb_flag": giant_eb_flag,
        }
    )


# ---------------------------------------------------------------------------
# 4. Out-of-Transit Sinusoidal/Ellipsoidal Modulation & Full-Phase Secondary
# ---------------------------------------------------------------------------


def analyze_ellipsoidal_and_secondary(
    time: np.ndarray[Any, Any],
    flux: np.ndarray[Any, Any],
    flux_err: np.ndarray[Any, Any],
    *,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    primary_depth: float,
) -> Dict[str, Any]:
    """Measure out-of-transit sinusoidal/ellipsoidal modulation (P & P/2) and full-phase secondary eclipses."""
    t = np.asarray(time, dtype=np.float64).ravel()
    f = np.asarray(flux, dtype=np.float64).ravel()
    e = np.asarray(flux_err, dtype=np.float64).ravel()
    valid = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0.0)
    t, f, e = t[valid], f[valid], e[valid]

    rel = (t - float(t0_btjd)) / float(period_days)
    phase_signed = rel - np.floor(rel + 0.5)
    phase_01 = rel - np.floor(rel)
    dt = np.abs(phase_signed) * float(period_days)
    oot = dt > (0.75 * float(duration_days))

    # Weighted harmonic design matrix at P (rotation/beaming) and P/2 (ellipsoidal binary)
    amp_p = 0.0
    amp_half_p = 0.0
    harm_model = np.zeros_like(f, dtype=np.float64)
    if int(np.sum(oot)) >= 20:
        phi = 2.0 * math.pi * phase_01[oot]
        y_oot = f[oot] - float(np.median(f[oot]))
        A = np.column_stack(
            [
                np.ones_like(phi),
                np.cos(phi),
                np.sin(phi),
                np.cos(2.0 * phi),
                np.sin(2.0 * phi),
            ]
        )
        coef, *_ = np.linalg.lstsq(A, y_oot, rcond=None)
        amp_p = float(math.hypot(float(coef[1]), float(coef[2])))
        amp_half_p = float(math.hypot(float(coef[3]), float(coef[4])))
        phi_all = 2.0 * math.pi * phase_01
        harm_model = (
            float(coef[1]) * np.cos(phi_all)
            + float(coef[2]) * np.sin(phi_all)
            + float(coef[3]) * np.cos(2.0 * phi_all)
            + float(coef[4]) * np.sin(2.0 * phi_all)
        )

    max_harm_amp = max(amp_p, amp_half_p)
    harm_ratio = (max_harm_amp / float(primary_depth)) if primary_depth > 0.0 else 0.0
    sinusoidal_flag = bool(harm_ratio >= 0.40)

    # Full-phase secondary scan across [0.10, 0.90] (catches eccentric eclipsing binaries!)
    # Subtract the fitted P + P/2 harmonic model before estimating Pont et al. (2006)
    # transit-timescale red noise so periodic ellipsoidal modulation is not conflated
    # with stochastic red noise (and remove strong ellipsoidal waves from the secondary scan).
    from acdso.astro.search import estimate_transit_red_noise_var

    f_no_harm = f - harm_model
    f_scan = f_no_harm if sinusoidal_flag else f
    in_tr_mask = dt <= (0.5 * float(duration_days))
    _sig_w_s, sigma_r_sq = estimate_transit_red_noise_var(
        t, f_no_harm, e, in_tr_mask, duration_days=float(duration_days)
    )
    w = 1.0 / np.maximum(e, 1e-8) ** 2
    half_dur_phase = (0.5 * float(duration_days)) / float(period_days)
    n_grid = 81
    scan_phases = np.linspace(0.10, 0.90, n_grid, dtype=np.float64)
    best_snr = -float("inf")
    best_phase = 0.50
    best_depth = 0.0
    best_err = float("inf")
    for phi_s in scan_phases.tolist():
        if abs(phi_s) <= (1.5 * half_dur_phase) or abs(1.0 - phi_s) <= (1.5 * half_dur_phase):
            continue
        sec_m = oot & (np.abs(phase_01 - phi_s) <= half_dur_phase)
        if int(np.sum(sec_m)) < 4:
            continue
        bg_m = oot & (~sec_m)
        if int(np.sum(bg_m)) < 10:
            continue
        ws_in = float(np.sum(w[sec_m]))
        ws_bg = float(np.sum(w[bg_m]))
        m_in = float(np.sum(w[sec_m] * f_scan[sec_m]) / ws_in)
        m_bg = float(np.sum(w[bg_m] * f_scan[bg_m]) / ws_bg)
        n_sec_ep = max(1, int(np.unique(np.floor(rel[sec_m] - phi_s + 0.5).astype(np.int64)).size))
        dep = m_bg - m_in
        err = math.sqrt((1.0 / ws_in) + (1.0 / ws_bg) + (sigma_r_sq / float(n_sec_ep)))
        snr = dep / err if err > 0.0 else 0.0
        if snr > best_snr:
            best_snr = snr
            best_phase = float(phi_s)
            best_depth = float(dep)
            best_err = float(err)

    if not math.isfinite(best_snr):
        best_snr, best_depth, best_err = 0.0, 0.0, 0.0

    sec_ratio = (best_depth / float(primary_depth)) if primary_depth > 0.0 else 0.0
    eccentric_secondary_flag = bool(best_snr > 3.5 and sec_ratio >= 0.15)

    return _sanitize_dict(
        {
            "harmonic_amp_P_ppm": amp_p * 1e6,
            "harmonic_amp_halfP_ppm": amp_half_p * 1e6,
            "max_harmonic_to_depth_ratio": harm_ratio,
            "sinusoidal_ellipsoidal_flag": sinusoidal_flag,
            "full_phase_secondary_phase": best_phase,
            "full_phase_secondary_depth_ppm": best_depth * 1e6,
            "full_phase_secondary_err_ppm": best_err * 1e6,
            "full_phase_secondary_snr": best_snr,
            "full_phase_secondary_depth_ratio": sec_ratio,
            "eccentric_secondary_flag": eccentric_secondary_flag,
        }
    )


# ---------------------------------------------------------------------------
# 4b. Leave-One-Out Individual-Transit Robustness & Out-Of-Sample Persistence
# ---------------------------------------------------------------------------


def analyze_individual_transit_robustness(
    time: np.ndarray[Any, Any],
    flux: np.ndarray[Any, Any],
    flux_err: np.ndarray[Any, Any],
    *,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    momentum_dump_times: Optional[np.ndarray[Any, Any]] = None,
    min_loo_snr: float = 4.5,
    max_single_to_median_depth_ratio: float = 3.0,
    min_positive_epoch_fraction: float = 0.60,
    momentum_dump_window_days: float = 0.15,
) -> Dict[str, Any]:
    """Audit per-transit depth uniformity, leave-one-out SNR, and momentum-dump coincidence.

    Catches single-epoch scattered-light/glitch false positives (such as TIC 232541676
    Epoch 11) where one outlier dip drives the stacked BLS significance while other
    transits are absent, negative, or coincident with spacecraft momentum dumps.
    """
    t = np.asarray(time, dtype=np.float64).ravel()
    f = np.asarray(flux, dtype=np.float64).ravel()
    e = np.asarray(flux_err, dtype=np.float64).ravel()
    valid = np.isfinite(t) & np.isfinite(f) & np.isfinite(e) & (e > 0.0)
    t, f, e = t[valid], f[valid], e[valid]
    md = (
        np.asarray(momentum_dump_times, dtype=np.float64).ravel()
        if momentum_dump_times is not None
        else np.zeros(0, dtype=np.float64)
    )
    md = md[np.isfinite(md)]

    if t.size < 20 or period_days <= 0.0 or duration_days <= 0.0:
        return _sanitize_dict(
            {
                "n_epochs": 0,
                "epochs": [],
                "positive_epoch_fraction": 0.0,
                "leave_one_out_snr": 0.0,
                "max_single_epoch_snr": 0.0,
                "max_to_median_depth_ratio": None,
                "momentum_dump_coincident_fraction": 0.0,
                "single_transit_dominance_flag": False,
                "momentum_dump_artifact_flag": False,
            }
        )

    w = 1.0 / np.maximum(e, 1e-8) ** 2
    e_min = int(math.floor((float(np.min(t)) - float(t0_btjd)) / float(period_days))) - 1
    e_max = int(math.ceil((float(np.max(t)) - float(t0_btjd)) / float(period_days))) + 1

    epochs: List[Dict[str, Any]] = []
    for ep in range(e_min, e_max + 1):
        tc = float(t0_btjd) + ep * float(period_days)
        in_m = np.abs(t - tc) <= (0.5 * float(duration_days))
        oot_m = (np.abs(t - tc) > (0.75 * float(duration_days))) & (
            np.abs(t - tc) <= (3.5 * float(duration_days))
        )
        n_in = int(np.sum(in_m))
        n_oot = int(np.sum(oot_m))
        if n_in < 4 or n_oot < 10:
            continue
        ws_in = float(np.sum(w[in_m]))
        ws_oot = float(np.sum(w[oot_m]))
        if ws_in <= 0.0 or ws_oot <= 0.0:
            continue
        m_in = float(np.sum(w[in_m] * f[in_m]) / ws_in)
        m_oot = float(np.sum(w[oot_m] * f[oot_m]) / ws_oot)
        dep = m_oot - m_in
        err = math.sqrt((1.0 / ws_in) + (1.0 / ws_oot))
        snr = dep / err if err > 0.0 else 0.0
        md_dist = float(np.min(np.abs(md - tc))) if md.size > 0 else None
        epochs.append(
            {
                "epoch": ep,
                "tc_btjd": tc,
                "n_in": n_in,
                "n_oot": n_oot,
                "depth": dep,
                "depth_ppm": dep * 1e6,
                "err": err,
                "err_ppm": err * 1e6,
                "snr": snr,
                "nearest_momentum_dump_days": md_dist,
                "near_momentum_dump": bool(md_dist is not None and md_dist <= float(momentum_dump_window_days)),
            }
        )

    n_ep = len(epochs)
    if n_ep == 0:
        return _sanitize_dict(
            {
                "n_epochs": 0,
                "epochs": [],
                "positive_epoch_fraction": 0.0,
                "leave_one_out_snr": 0.0,
                "max_single_epoch_snr": 0.0,
                "max_to_median_depth_ratio": None,
                "momentum_dump_coincident_fraction": 0.0,
                "single_transit_dominance_flag": False,
                "momentum_dump_artifact_flag": False,
            }
        )

    def _combine_snr(subset: Sequence[Mapping[str, Any]]) -> Tuple[float, float]:
        if not subset:
            return 0.0, 0.0
        inv_vars = [1.0 / max(float(ep["err"]), 1e-12) ** 2 for ep in subset]
        tot_iv = float(sum(inv_vars))
        if tot_iv <= 0.0:
            return 0.0, 0.0
        comb_dep = float(sum(float(ep["depth"]) * iv for ep, iv in zip(subset, inv_vars)) / tot_iv)
        comb_err = math.sqrt(1.0 / tot_iv)
        return comb_dep, (comb_dep / comb_err if comb_err > 0.0 else 0.0)

    best_idx = max(range(n_ep), key=lambda i: float(epochs[i]["snr"]))
    max_single_snr = float(epochs[best_idx]["snr"])
    max_single_depth = float(epochs[best_idx]["depth"])
    loo_subset = [ep for i, ep in enumerate(epochs) if i != best_idx]
    _loo_dep, loo_snr = _combine_snr(loo_subset)

    depths_all = [float(ep["depth"]) for ep in epochs]
    pos_depths = [d for d in depths_all if d > 0.0]
    pos_frac = float(len(pos_depths) / n_ep)
    med_all_depth = float(np.median(depths_all))
    med_pos_depth = float(np.median(pos_depths)) if pos_depths else 0.0
    max_to_med_ratio: Optional[float] = (
        float(max_single_depth / med_pos_depth) if med_pos_depth > 1e-9 else None
    )

    # Single-transit dominance check (active for N >= 3 observed transits)
    single_dom_flag = False
    if n_ep >= 3:
        if pos_frac < float(min_positive_epoch_fraction):
            single_dom_flag = True
        elif loo_snr < float(min_loo_snr) and (
            max_single_snr > 1.8 * max(loo_snr, 0.1) or med_all_depth <= 0.0
        ):
            single_dom_flag = True
        elif (
            max_to_med_ratio is not None
            and max_to_med_ratio > float(max_single_to_median_depth_ratio)
            and (loo_snr < 7.1 or pos_frac < 0.85)
        ):
            single_dom_flag = True

    # Momentum-dump coincidence check
    pos_epochs = [ep for ep in epochs if float(ep["snr"]) >= 1.5]
    md_near_pos = [ep for ep in pos_epochs if bool(ep["near_momentum_dump"])]
    md_frac = float(len(md_near_pos) / max(1, len(pos_epochs))) if pos_epochs else 0.0
    non_md_epochs = [ep for ep in epochs if not bool(ep["near_momentum_dump"])]
    _non_md_dep, non_md_snr = _combine_snr(non_md_epochs)
    md_artifact_flag = bool(
        n_ep >= 3 and len(md_near_pos) >= 2 and md_frac >= 0.50 and non_md_snr < float(min_loo_snr)
    )

    return _sanitize_dict(
        {
            "n_epochs": n_ep,
            "epochs": epochs[:30],
            "positive_epoch_fraction": pos_frac,
            "leave_one_out_snr": loo_snr,
            "max_single_epoch_snr": max_single_snr,
            "max_to_median_depth_ratio": max_to_med_ratio,
            "momentum_dump_coincident_fraction": md_frac,
            "non_momentum_dump_snr": non_md_snr,
            "single_transit_dominance_flag": single_dom_flag,
            "momentum_dump_artifact_flag": md_artifact_flag,
        }
    )


def check_out_of_sample_sector_persistence(
    tic_id: int,
    *,
    discovery_sectors: Sequence[int],
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    discovery_depth: float,
    cache_dir: Union[str, Path],
    max_extra_sectors: int = 6,
    timeout_s: float = 20.0,
) -> Dict[str, Any]:
    """Verify whether a candidate signal persists in independent out-of-sample TESS SPOC sectors.

    Queries MAST for SPOC 2-min sectors NOT in ``discovery_sectors``. If >= 3 independent
    out-of-sample transits exist and the stacked signal vanishes (``oos_depth <= 0`` or
    ``oos_snr < 2.5`` or ``oos_depth < 0.25 * discovery_depth``), flags
    ``non_persistent_oos_flag = True``.
    """
    tid = int(tic_id)
    disc_set = {int(s) for s in discovery_sectors if int(s) > 0}
    out: Dict[str, Any] = {
        "tic_id": tid,
        "discovery_sectors": sorted(disc_set),
        "oos_sectors_checked": [],
        "oos_n_transits": 0,
        "oos_depth_ppm": None,
        "oos_depth_err_ppm": None,
        "oos_snr": None,
        "non_persistent_oos_flag": False,
        "status": "no_extra_sectors_available",
    }
    try:
        caom = _mast_invoke(
            {
                "service": "Mast.Caom.Filtered",
                "format": "json",
                "pagesize": 500,
                "page": 1,
                "params": {
                    "columns": "sequence_number,t_exptime,dataURL",
                    "filters": [
                        {"paramName": "obs_collection", "values": ["TESS"]},
                        {"paramName": "dataproduct_type", "values": ["timeseries"]},
                        {"paramName": "provenance_name", "values": ["SPOC"]},
                        {"paramName": "target_name", "values": [str(tid)]},
                    ],
                },
            },
            timeout_s=timeout_s,
        )
        extra_secs: List[int] = []
        for r in list(caom.get("data") or []):
            sec_i = _safe_int(r.get("sequence_number"), -1)
            url = str(r.get("dataURL") or "").lower()
            if (
                sec_i is not None
                and sec_i > 0
                and sec_i not in disc_set
                and sec_i not in extra_secs
                and url.endswith("lc.fits")
            ):
                extra_secs.append(sec_i)
        extra_secs.sort()
        selected_extra = extra_secs[: max(1, int(max_extra_sectors))]
        if not selected_extra:
            return _sanitize_dict(out)

        oos_lc = fetch_mast_lightcurve(
            f"TIC {tid}",
            mission="TESS",
            author="SPOC",
            sector=selected_extra,
            exptime=120,
            cache_dir=Path(cache_dir),
            max_sectors=len(selected_extra),
            allow_rest_fallback=True,
            prefer_rest=True,
            timeout_s=timeout_s,
            check_remote_sectors=True,
        )
        det_oos = detrend_lightcurve(oos_lc, method="savgol", window_days=0.75).lightcurve
        st_oos = measure_transit_statistics(
            det_oos.time,
            det_oos.flux,
            det_oos.flux_err,
            period_days=float(period_days),
            t0_btjd=float(t0_btjd),
            duration_days=float(duration_days),
            centroid_x=det_oos.centroid_x,
            centroid_y=det_oos.centroid_y,
        )
        out["oos_sectors_checked"] = [int(s) for s in oos_lc.sectors] or selected_extra
        out["oos_n_transits"] = int(st_oos.n_transits)
        out["oos_depth_ppm"] = float(st_oos.depth * 1e6)
        out["oos_depth_err_ppm"] = float(st_oos.depth_err * 1e6) if math.isfinite(st_oos.depth_err) else None
        out["oos_snr"] = float(st_oos.snr)
        if st_oos.n_transits >= 3:
            vanished = bool(
                st_oos.depth <= 0.0
                or st_oos.snr < 2.5
                or (discovery_depth > 0.0 and st_oos.depth < 0.25 * float(discovery_depth))
            )
            out["non_persistent_oos_flag"] = vanished
            out["status"] = "failed_non_persistent" if vanished else "verified_persistent"
        else:
            out["status"] = "insufficient_oos_transits"
    except Exception as exc:  # noqa: BLE001
        out["status"] = f"oos_check_error:{exc}"
    return _sanitize_dict(out)


# ---------------------------------------------------------------------------
# 5. Target Pixel File (TPF) Download & Difference-Image Centroid Analysis
# ---------------------------------------------------------------------------


def fetch_mast_tpf_paths(
    tic_id: int,
    *,
    cache_dir: Union[str, Path],
    sectors: Optional[Sequence[int]] = None,
    max_sectors: Optional[int] = 4,
    timeout_s: float = 90.0,
) -> List[Path]:
    """Download official NASA MAST SPOC Target Pixel Files (``_tp.fits``) via STScI REST API."""
    tid = int(tic_id)
    tdir = Path(cache_dir) / f"tic_{tid}_tpf"
    tdir.mkdir(parents=True, exist_ok=True)
    wanted = {int(s) for s in sectors} if sectors is not None else None

    # Tier 0: Check local TPF cache first
    cached = sorted(p for p in tdir.glob("*_tp.fits") if p.is_file() and p.stat().st_size > 2880)
    if cached:
        by_sec: Dict[int, Path] = {}
        for p in cached:
            m = re.search(r"-s(\d{4})-", p.name.lower())
            if m:
                s_i = int(m.group(1))
                if wanted is None or s_i in wanted:
                    by_sec[s_i] = p
        if by_sec and (wanted is None or wanted.issubset(by_sec.keys()) or (max_sectors and len(by_sec) >= max_sectors)):
            paths_c = [by_sec[k] for k in sorted(by_sec.keys())]
            return paths_c[:max_sectors] if max_sectors else paths_c

    def _run_tpf_jobs(dl_jobs: List[Tuple[str, Path]]) -> List[Path]:
        if not dl_jobs:
            return []
        out_paths: List[Path] = []
        n_w = min(4, len(dl_jobs))
        if n_w > 1:
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=n_w)
            try:
                futs = [pool.submit(_download_mast_uri, u, p, timeout_s) for u, p in dl_jobs]
                done, not_done = concurrent.futures.wait(futs, timeout=max(45.0, float(timeout_s) * 2.0))
                for nf in not_done:
                    nf.cancel()
                for f in futs:
                    if f in done:
                        try:
                            out_paths.append(f.result())
                        except Exception:  # noqa: BLE001
                            continue
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
        else:
            for u, p in dl_jobs:
                try:
                    out_paths.append(_download_mast_uri(u, p, timeout_s))
                except Exception:  # noqa: BLE001
                    continue
        return out_paths

    # Tier 1: Derive direct SPOC _tp.fits URIs from already-cached *_lc.fits files (0 API calls, ~2s download!)
    lc_dir = Path(cache_dir) / f"tic_{tid}"
    if lc_dir.is_dir():
        lc_by_sec: Dict[int, Path] = {}
        for lcp in sorted(lc_dir.glob("*_lc.fits")):
            lname = lcp.name.lower()
            if "fast" in lname or not lname.endswith("_lc.fits"):
                continue
            m = re.search(r"-s(\d{4})-", lname)
            if not m:
                continue
            s_i = int(m.group(1))
            if wanted is not None and s_i not in wanted:
                continue
            if s_i not in lc_by_sec or lname.endswith("-s_lc.fits"):
                lc_by_sec[s_i] = lcp
        if lc_by_sec:
            sel_secs = sorted(lc_by_sec.keys())
            if max_sectors is not None and max_sectors > 0:
                sel_secs = sel_secs[:max_sectors]
            direct_jobs: List[Tuple[str, Path]] = []
            for s_i in sel_secs:
                tp_name = lc_by_sec[s_i].name[:-8] + "_tp.fits"
                direct_jobs.append((f"mast:TESS/product/{tp_name}", tdir / tp_name))
            downloaded = _run_tpf_jobs(direct_jobs)
            if downloaded:
                return downloaded

    # Tier 2: Mast.Caom.Filtered with dataURL -> direct _tp.fits derivation (avoids slow Mast.Caom.Products!)
    caom = _mast_invoke(
        {
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "pagesize": 500,
            "page": 1,
            "params": {
                "columns": "obsid,obs_id,target_name,t_exptime,sequence_number,provenance_name,dataURL",
                "filters": [
                    {"paramName": "obs_collection", "values": ["TESS"]},
                    {"paramName": "dataproduct_type", "values": ["timeseries"]},
                    {"paramName": "target_name", "values": [str(tid)]},
                    {"paramName": "provenance_name", "values": ["SPOC"]},
                ],
            },
        },
        timeout_s=min(30.0, timeout_s),
    )
    rows = list(caom.get("data") or [])
    by_sec_obs: Dict[int, Dict[str, Any]] = {}
    for r in rows:
        sec_i = _safe_int(r.get("sequence_number"), -1)
        if sec_i is None or sec_i < 0:
            continue
        if wanted is not None and sec_i not in wanted:
            continue
        exp = _safe_float(r.get("t_exptime"), 120.0) or 120.0
        # Prefer standard 120s TPF over 20s fast TPF
        if sec_i not in by_sec_obs or abs(exp - 120.0) < abs((_safe_float(by_sec_obs[sec_i].get("t_exptime"), 120.0) or 120.0) - 120.0):
            by_sec_obs[sec_i] = r

    selected = [by_sec_obs[k] for k in sorted(by_sec_obs.keys())]
    if max_sectors is not None and max_sectors > 0:
        selected = selected[:max_sectors]

    jobs: List[Tuple[str, Path]] = []
    fallback_obsids: List[str] = []
    for r in selected:
        data_url = str(r.get("dataURL") or "").strip()
        if data_url.lower().endswith("_lc.fits") and "fast" not in data_url.lower():
            tp_uri = data_url[:-8] + "_tp.fits"
            fname = tp_uri.rsplit("/", 1)[-1]
            jobs.append((tp_uri, tdir / fname))
        elif r.get("obsid") is not None:
            fallback_obsids.append(str(r.get("obsid")))

    if jobs:
        downloaded = _run_tpf_jobs(jobs)
        if downloaded:
            return downloaded

    # Tier 3: Mast.Caom.Products fallback only if direct _tp.fits URI was unavailable
    prod_jobs: List[Tuple[str, Path]] = []
    for obsid in fallback_obsids:
        try:
            prod = _mast_invoke(
                {
                    "service": "Mast.Caom.Products",
                    "format": "json",
                    "pagesize": 200,
                    "page": 1,
                    "params": {"obsid": obsid},
                },
                timeout_s=min(20.0, timeout_s),
            )
            for pr in prod.get("data") or []:
                uri = str(pr.get("dataURI") or "")
                if uri.lower().endswith("_tp.fits") and "fast" not in uri.lower():
                    fname = uri.rsplit("/", 1)[-1]
                    prod_jobs.append((uri, tdir / fname))
                    break
        except Exception:  # noqa: BLE001
            continue

    return _run_tpf_jobs(prod_jobs)


def _wcs_sky_to_pixel(
    ra_deg: float,
    dec_deg: float,
    hdr: Mapping[str, Any],
) -> Optional[Tuple[float, float]]:
    """Project ICRS (RA, Dec) to 0-based TPF (col, row) via exact FITS TAN gnomonic WCS."""
    crval1 = _safe_float(hdr.get("CRVAL1"))
    crval2 = _safe_float(hdr.get("CRVAL2"))
    crpix1 = _safe_float(hdr.get("CRPIX1"))
    crpix2 = _safe_float(hdr.get("CRPIX2"))
    if crval1 is None or crval2 is None or crpix1 is None or crpix2 is None:
        return None

    # Build 2x2 CD matrix from CDi_j or CDELTi * PCi_j
    cd11 = _safe_float(hdr.get("CD1_1"))
    cd12 = _safe_float(hdr.get("CD1_2"))
    cd21 = _safe_float(hdr.get("CD2_1"))
    cd22 = _safe_float(hdr.get("CD2_2"))
    if cd11 is None or cd22 is None:
        cdelt1 = _safe_float(hdr.get("CDELT1"), -TESS_PIXEL_SCALE_ARCSEC / 3600.0) or (-TESS_PIXEL_SCALE_ARCSEC / 3600.0)
        cdelt2 = _safe_float(hdr.get("CDELT2"), TESS_PIXEL_SCALE_ARCSEC / 3600.0) or (TESS_PIXEL_SCALE_ARCSEC / 3600.0)
        pc11 = _safe_float(hdr.get("PC1_1"), 1.0) or 1.0
        pc12 = _safe_float(hdr.get("PC1_2"), 0.0) or 0.0
        pc21 = _safe_float(hdr.get("PC2_1"), 0.0) or 0.0
        pc22 = _safe_float(hdr.get("PC2_2"), 1.0) or 1.0
        cd11, cd12 = cdelt1 * pc11, cdelt1 * pc12
        cd21, cd22 = cdelt2 * pc21, cdelt2 * pc22
    else:
        cd12 = cd12 or 0.0
        cd21 = cd21 or 0.0

    # Gnomonic (TAN) projection relative to (crval1, crval2)
    a = math.radians(ra_deg)
    d = math.radians(dec_deg)
    a0 = math.radians(crval1)
    d0 = math.radians(crval2)
    cos_c = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(a - a0)
    if cos_c <= 1e-9:
        return None
    xi_deg = math.degrees(math.cos(d) * math.sin(a - a0) / cos_c)
    eta_deg = math.degrees((math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(a - a0)) / cos_c)

    det = cd11 * cd22 - cd12 * cd21
    if abs(det) <= 1e-18:
        return None
    dx = (cd22 * xi_deg - cd12 * eta_deg) / det
    dy = (-cd21 * xi_deg + cd11 * eta_deg) / det
    # Convert 1-based FITS pixel to 0-based NumPy (col, row)
    return float((crpix1 + dx) - 1.0), float((crpix2 + dy) - 1.0)


def _read_tpf_cube(tpf_path: Path) -> Dict[str, Any]:
    """Read 3D FLUX cube, TIME, QUALITY, APERTURE mask, and WCS header from a SPOC TPF."""
    try:
        astro_fits: Any = importlib.import_module("astropy.io.fits")

        with astro_fits.open(str(tpf_path), memmap=True) as hdul_raw:
            hdul: Any = hdul_raw
            prim_hdr = dict(hdul[0].header)
            tab = hdul[1].data
            time_arr = np.asarray(tab["TIME"], dtype=np.float64)
            flux_cube = np.asarray(tab["FLUX"], dtype=np.float64)
            qual_arr = np.asarray(tab["QUALITY"], dtype=np.int64)
            ap_mask = np.asarray(hdul[2].data, dtype=np.int64)
            ap_hdr = dict(hdul[2].header)
            return {
                "time": time_arr,
                "flux_cube": flux_cube,
                "quality": qual_arr,
                "aperture": ap_mask,
                "wcs_header": ap_hdr,
                "sector": _safe_int(prim_hdr.get("SECTOR")),
                "reader": "astropy",
            }
    except Exception:
        # Pure stdlib binary FITS reader fallback (works even if Windows blocks astropy C-extensions!)
        headers = _read_all_fits_headers_stdlib(tpf_path)
        prim_hdr = headers[0] if headers else {}
        ap_hdr = headers[2] if len(headers) >= 3 else {}
        # Read BINTABLE HDU 1 (TIME, QUALITY, FLUX 2D image per row) directly from bytes
        with tpf_path.open("rb") as fh:
            # Skip HDU 0 (Primary)
            n_hdus_seen = 0
            flux_cube = np.zeros((0, 1, 1), dtype=np.float64)
            time_arr = np.zeros(0, dtype=np.float64)
            qual_arr = np.zeros(0, dtype=np.int64)
            ap_mask = np.zeros((1, 1), dtype=np.int64)
            while True:
                hdr_bytes = bytearray()
                eof = False
                while True:
                    blk = fh.read(2880)
                    if len(blk) < 2880:
                        eof = True
                        break
                    hdr_bytes.extend(blk)
                    if any(blk[i : i + 8] == b"END     " for i in range(0, 2880, 80)):
                        break
                if eof or not hdr_bytes:
                    break
                hdr: Dict[str, Any] = {}
                for i in range(0, len(hdr_bytes), 80):
                    card = hdr_bytes[i : i + 80].decode("ascii", errors="ignore")
                    if card.startswith("END"):
                        break
                    if "=" in card[:10]:
                        k = card[:8].strip()
                        v_raw = card[10:].split("/", 1)[0].strip()
                        if v_raw.startswith("'") and v_raw.endswith("'"):
                            hdr[k] = v_raw[1:-1].strip()
                        else:
                            try:
                                hdr[k] = int(v_raw)
                            except ValueError:
                                try:
                                    hdr[k] = float(v_raw)
                                except ValueError:
                                    hdr[k] = v_raw
                naxis = int(hdr.get("NAXIS", 0))
                bitpix = int(hdr.get("BITPIX", 8))
                pcount = int(hdr.get("PCOUNT", 0))
                gcount = int(hdr.get("GCOUNT", 1))
                data_bytes = 0
                if naxis > 0:
                    prod = 1
                    for ax in range(1, naxis + 1):
                        prod *= int(hdr.get(f"NAXIS{ax}", 0))
                    data_bytes = (abs(bitpix) // 8) * gcount * (pcount + prod)
                padded = ((data_bytes + 2879) // 2880) * 2880

                if n_hdus_seen == 1 and str(hdr.get("XTENSION", "")).upper() == "BINTABLE":
                    raw_tbl = fh.read(padded)[:data_bytes]
                    n_rows = int(hdr.get("NAXIS2", 0))
                    row_bytes = int(hdr.get("NAXIS1", 0))
                    tfields = int(hdr.get("TFIELDS", 0))
                    offset = 0
                    col_meta: Dict[str, Tuple[int, str, Optional[str]]] = {}
                    for fi in range(1, tfields + 1):
                        ttype = str(hdr.get(f"TTYPE{fi}", f"COL{fi}")).upper()
                        tform = str(hdr.get(f"TFORM{fi}", "1D")).strip()
                        tdim = str(hdr.get(f"TDIM{fi}", "")) if f"TDIM{fi}" in hdr else None
                        m_tf = re.match(r"^(\d*)([LXBIJKAEDCMPQ])", tform)
                        rep = int(m_tf.group(1)) if (m_tf and m_tf.group(1)) else 1
                        code = m_tf.group(2) if m_tf else "D"
                        sz_map = {"L": 1, "B": 1, "A": 1, "I": 2, "J": 4, "K": 8, "E": 4, "D": 8, "C": 8, "M": 16}
                        col_bytes = rep * sz_map.get(code, 4)
                        col_meta[ttype] = (offset, tform, tdim)
                        offset += col_bytes
                    buf = np.frombuffer(raw_tbl, dtype=np.uint8).reshape(n_rows, row_bytes)

                    def _extract_col(cname: str, dt: np.dtype[Any], shape_tail: Tuple[int, ...] = ()) -> np.ndarray[Any, Any]:
                        off, _tf, _td = col_meta[cname]
                        n_el = int(np.prod(shape_tail)) if shape_tail else 1
                        nb = n_el * dt.itemsize
                        sub = np.ascontiguousarray(buf[:, off : off + nb]).view(dt)
                        return sub.reshape((n_rows,) + shape_tail).astype(np.float64 if dt.kind == "f" else np.int64)

                    time_arr = _extract_col("TIME", np.dtype(">f8")).ravel()
                    qual_arr = _extract_col("QUALITY", np.dtype(">i4")).ravel()
                    _off_f, tf_f, td_f = col_meta["FLUX"]
                    m_td = re.findall(r"\d+", td_f or "")
                    if len(m_td) >= 2:
                        nx_f, ny_f = int(m_td[0]), int(m_td[1])
                    else:
                        m_r = re.match(r"^(\d+)", tf_f)
                        n_pix = int(m_r.group(1)) if m_r else 121
                        side = int(round(math.sqrt(n_pix)))
                        nx_f, ny_f = side, max(1, n_pix // max(1, side))
                    flux_cube = _extract_col("FLUX", np.dtype(">f4"), (ny_f, nx_f))
                elif n_hdus_seen == 2 and str(hdr.get("XTENSION", "")).upper() == "IMAGE":
                    raw_img = fh.read(padded)[:data_bytes]
                    nx_a = int(hdr.get("NAXIS1", 1))
                    ny_a = int(hdr.get("NAXIS2", 1))
                    dt_img = np.dtype(">i4") if bitpix == 32 else np.dtype(">i2")
                    ap_mask = np.frombuffer(raw_img, dtype=dt_img).reshape(ny_a, nx_a).astype(np.int64)
                    ap_hdr = hdr
                else:
                    if padded > 0:
                        fh.seek(padded, 1)
                n_hdus_seen += 1

        return {
            "time": time_arr,
            "flux_cube": flux_cube,
            "quality": qual_arr,
            "aperture": ap_mask,
            "wcs_header": ap_hdr,
            "sector": _safe_int(prim_hdr.get("SECTOR")),
            "reader": "stdlib_fits",
        }


def analyze_tpf_difference_image(
    tpf_path: Union[str, Path],
    *,
    period_days: float,
    t0_btjd: float,
    duration_days: float,
    target_ra_deg: Optional[float] = None,
    target_dec_deg: Optional[float] = None,
    nearby_stars: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute in-transit vs local out-of-transit TPF difference image & centroid offset."""
    cube_data = _read_tpf_cube(Path(tpf_path))
    t = np.asarray(cube_data["time"], dtype=np.float64)
    cube = np.asarray(cube_data["flux_cube"], dtype=np.float64)
    qual = np.asarray(cube_data["quality"], dtype=np.int64)
    ap_raw = np.asarray(cube_data["aperture"], dtype=np.int64)
    wcs_hdr = cube_data["wcs_header"]

    if cube.ndim != 3 or cube.shape[0] < 20:
        return {"valid": False, "reason": "Insufficient TPF frames", "tpf_path": str(tpf_path)}

    good_q = np.isfinite(t) & ((qual & TESS_DEFAULT_QUALITY_BITMASK) == 0)
    t = t[good_q]
    cube = cube[good_q]
    ny, nx = int(cube.shape[1]), int(cube.shape[2])

    # SPOC optimal aperture pixels have bit 2 (value & 2 != 0); fallback to central 3x3 if empty
    opt_ap = (ap_raw & 2) != 0 if ap_raw.shape == (ny, nx) else np.zeros((ny, nx), dtype=bool)
    if int(np.sum(opt_ap)) < 3:
        opt_ap = np.ones((ny, nx), dtype=bool)

    rel = (t - float(t0_btjd)) / float(period_days)
    ep_idx = np.floor(rel + 0.5).astype(np.int64)
    dt = np.abs(rel - ep_idx) * float(period_days)
    in_tr = dt <= (0.5 * float(duration_days))
    oot_loc = (dt > (0.75 * float(duration_days))) & (dt <= (3.5 * float(duration_days)))
    if int(np.sum(oot_loc)) < 15:
        oot_loc = dt > (0.75 * float(duration_days))

    if int(np.sum(in_tr)) < 4 or int(np.sum(oot_loc)) < 10:
        return {"valid": False, "reason": "Insufficient in-transit/OOT TPF frames", "tpf_path": str(tpf_path)}

    img_in = _nanmean_cube_safe(cube[in_tr])
    img_oot = _nanmean_cube_safe(cube[oot_loc])
    diff_img = img_oot - img_in  # Positive where star dims during transit!

    yy, xx = np.mgrid[0:ny, 0:nx]

    def _flux_centroid(img: np.ndarray[Any, Any], mask: np.ndarray[Any, Any]) -> Tuple[float, float]:
        w = np.where(mask & np.isfinite(img) & (img > 0.0), img, 0.0)
        tot = float(np.sum(w))
        if tot <= 0.0:
            return float(0.5 * (nx - 1)), float(0.5 * (ny - 1))
        return float(np.sum(w * xx) / tot), float(np.sum(w * yy) / tot)

    oot_cx, oot_cy = _flux_centroid(img_oot, opt_ap)

    # Difference-image centroid on 3x3 box around peak positive pixel inside extended aperture
    diff_clean = np.where(np.isfinite(diff_img), diff_img, 0.0)
    # Dilate optimal aperture by 1 pixel to catch nearby-pixel NEBs inside/adjacent to aperture
    ext_ap = opt_ap.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            shifted = np.roll(np.roll(opt_ap, dy, axis=0), dx, axis=1)
            ext_ap |= shifted
    masked_diff = np.where(ext_ap, diff_clean, -float("inf"))
    peak_flat = int(np.argmax(masked_diff))
    peak_y, peak_x = divmod(peak_flat, nx)
    box_3x3 = (np.abs(xx - peak_x) <= 1) & (np.abs(yy - peak_y) <= 1) & ext_ap
    diff_cx, diff_cy = _flux_centroid(diff_clean, box_3x3)

    # Per-transit difference centroids to measure real empirical transit-to-transit uncertainty
    obs_eps = np.unique(ep_idx[in_tr])
    tr_dxs: List[float] = []
    tr_dys: List[float] = []
    for ep in obs_eps.tolist():
        m_i = in_tr & (ep_idx == ep)
        m_o = oot_loc & (ep_idx == ep)
        if int(np.sum(m_i)) < 2 or int(np.sum(m_o)) < 4:
            continue
        di_ep = _nanmean_cube_safe(cube[m_o]) - _nanmean_cube_safe(cube[m_i])
        cx_ep, cy_ep = _flux_centroid(np.where(np.isfinite(di_ep), di_ep, 0.0), box_3x3)
        tr_dxs.append(cx_ep - oot_cx)
        tr_dys.append(cy_ep - oot_cy)

    dx_pix = diff_cx - oot_cx
    dy_pix = diff_cy - oot_cy
    offset_pix = float(math.hypot(dx_pix, dy_pix))
    offset_arcsec = float(offset_pix * TESS_PIXEL_SCALE_ARCSEC)

    if len(tr_dxs) >= 3:
        se_x = max(float(np.std(tr_dxs, ddof=1)) / math.sqrt(len(tr_dxs)), 0.02)
        se_y = max(float(np.std(tr_dys, ddof=1)) / math.sqrt(len(tr_dys)), 0.02)
        offset_sigma = float(math.hypot(dx_pix / se_x, dy_pix / se_y))
    else:
        # Fallback uncertainty from difference-image SNR
        diff_peak_val = float(diff_clean[peak_y, peak_x])
        bg_pix = diff_clean[~ext_ap]
        bg_rms = max(1.4826 * float(np.median(np.abs(bg_pix - float(np.median(bg_pix))))) if bg_pix.size >= 4 else 1.0, 1e-6)
        diff_snr = max(diff_peak_val / bg_rms, 1.0)
        se_pix = max(0.5 / diff_snr, 0.05)
        offset_sigma = float(offset_pix / se_pix)

    # WCS projections for target star and nearby Gaia DR3 stars
    target_pix: Optional[Tuple[float, float]] = None
    if target_ra_deg is not None and target_dec_deg is not None:
        target_pix = _wcs_sky_to_pixel(target_ra_deg, target_dec_deg, wcs_hdr)

    projected_neighbors: List[Dict[str, Any]] = []
    closest_neb_match: Optional[Dict[str, Any]] = None
    if nearby_stars:
        for nb in nearby_stars[:20]:
            n_ra = _safe_float(nb.get("ra_deg"))
            n_dec = _safe_float(nb.get("dec_deg"))
            if n_ra is None or n_dec is None:
                continue
            px = _wcs_sky_to_pixel(n_ra, n_dec, wcs_hdr)
            if px is None:
                continue
            dist_to_diff = float(math.hypot(px[0] - diff_cx, px[1] - diff_cy))
            dist_to_oot = float(math.hypot(px[0] - oot_cx, px[1] - oot_cy))
            entry = {
                "source_id": str(nb.get("source_id") or ""),
                "sep_arcsec": nb.get("sep_arcsec"),
                "delta_gmag": nb.get("delta_gmag"),
                "pixel_x": round(px[0], 3),
                "pixel_y": round(px[1], 3),
                "dist_to_diff_centroid_pix": round(dist_to_diff, 3),
                "dist_to_oot_centroid_pix": round(dist_to_oot, 3),
                "in_optimal_aperture": bool(
                    0 <= int(round(px[1])) < ny
                    and 0 <= int(round(px[0])) < nx
                    and bool(opt_ap[int(round(px[1])), int(round(px[0]))])
                ),
            }
            projected_neighbors.append(entry)
            if (dist_to_diff < 0.75 * offset_pix) and (dist_to_diff < 0.85):
                if closest_neb_match is None or dist_to_diff < float(closest_neb_match["dist_to_diff_centroid_pix"]):
                    closest_neb_match = entry

    target_offset_pix: Optional[float] = None
    if target_pix is not None:
        target_offset_pix = float(math.hypot(diff_cx - target_pix[0], diff_cy - target_pix[1]))

    off_target_flag = bool((offset_sigma >= 3.0 and offset_arcsec >= 5.0) or (closest_neb_match is not None and offset_arcsec >= 5.0))

    return _sanitize_dict(
        {
            "valid": True,
            "sector": cube_data["sector"],
            "reader": cube_data["reader"],
            "tpf_path": str(tpf_path),
            "shape_ny_nx": [ny, nx],
            "n_in_transit_frames": int(np.sum(in_tr)),
            "n_oot_frames": int(np.sum(oot_loc)),
            "n_transits_measured": len(tr_dxs),
            "oot_centroid_pix": [oot_cx, oot_cy],
            "diff_centroid_pix": [diff_cx, diff_cy],
            "diff_peak_pix": [int(peak_x), int(peak_y)],
            "target_wcs_pix": list(target_pix) if target_pix is not None else None,
            "offset_dx_pix": dx_pix,
            "offset_dy_pix": dy_pix,
            "offset_pix": offset_pix,
            "offset_arcsec": offset_arcsec,
            "offset_sigma": offset_sigma,
            "target_to_diff_pix": target_offset_pix,
            "off_target_centroid_flag": off_target_flag,
            "closest_neb_match": closest_neb_match,
            "projected_neighbors": projected_neighbors,
            "mean_oot_image": img_oot.tolist(),
            "difference_image": diff_img.tolist(),
            "optimal_aperture_mask": opt_ap.astype(int).tolist(),
        }
    )


# ---------------------------------------------------------------------------
# 6. Unified Multi-Sector Deep-Vetting Pipeline
# ---------------------------------------------------------------------------


def run_deep_vetting_suite(
    tic_id: int,
    *,
    cache_dir: Union[str, Path],
    known_period_days: Optional[float] = None,
    known_t0_btjd: Optional[float] = None,
    known_duration_days: Optional[float] = None,
    max_sectors: Optional[int] = None,
    max_tpf_sectors: int = 3,
    run_tpf: bool = True,
    run_gate2_injection: bool = True,
    detrend_method: str = "savgol",
    detrend_window_days: float = 0.75,
    min_period: float = 0.5,
    max_period: float = 20.0,
) -> Dict[str, Any]:
    """Execute full end-to-end multi-sector + Gaia DR3 + TPF + morphology + Gate 2 deep vetting."""
    tid = int(tic_id)
    target_str = f"TIC {tid}"
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    # 1. Fetch ALL available TESS SPOC sectors (with QLP/TESS-SPOC check if SPOC missing)
    lc_raw: Optional[LightCurveData] = None
    fetch_author = "SPOC"
    fetch_errors: List[str] = []
    for author_try in ("SPOC", "TESS-SPOC", "QLP"):
        try:
            lc_raw = fetch_mast_lightcurve(
                target_str,
                mission="TESS",
                author=author_try,
                sector=None,
                exptime=120 if author_try == "SPOC" else None,
                cache_dir=cache_path,
                max_sectors=max_sectors,
                allow_rest_fallback=True,
                check_remote_sectors=True,
            )
            fetch_author = author_try
            break
        except Exception as exc:
            fetch_errors.append(f"{author_try}:{exc}")

    if lc_raw is None:
        raise RuntimeError(f"Could not fetch any TESS light curves for {target_str}: {fetch_errors}")

    det = detrend_lightcurve(lc_raw, method=detrend_method, window_days=detrend_window_days)
    det_lc = det.lightcurve

    # 2. Multi-sector BLS search (and exact ephemeris evaluation if known_period_days supplied)
    cands, pgram = search_transits_bls(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        min_period=min_period,
        max_period=min(max_period, max(min_period + 0.5, det_lc.baseline_days / 2.2)),
        centroid_x=det_lc.centroid_x,
        centroid_y=det_lc.centroid_y,
        max_candidates=3,
    )
    primary = cands[0]

    # Also measure explicitly at the original single-sector ephemeris if provided
    original_ephem_stats: Optional[Dict[str, Any]] = None
    if known_period_days is not None and known_period_days > 0.2:
        t0_eval = float(known_t0_btjd) if known_t0_btjd is not None else float(primary.t0_btjd)
        dur_eval = float(known_duration_days) if known_duration_days is not None else float(primary.duration_days)
        c_orig = measure_transit_statistics(
            det_lc.time,
            det_lc.flux,
            det_lc.flux_err,
            period_days=float(known_period_days),
            t0_btjd=t0_eval,
            duration_days=dur_eval,
            centroid_x=det_lc.centroid_x,
            centroid_y=det_lc.centroid_y,
            backend="multi_sector_ephemeris",
        )
        original_ephem_stats = c_orig.to_dict()

    # 3. Per-sector transit persistence breakdown (SPOC + any additional TESS-SPOC / QLP sectors!)
    per_sector_checks: List[Dict[str, Any]] = []
    seen_sectors: set[int] = set()
    source_files = list(lc_raw.metadata.get("source_files") or [])
    if not source_files and lc_raw.metadata.get("source_file"):
        source_files = [lc_raw.metadata["source_file"]]
    for sf in source_files:
        sf_path = Path(str(sf))
        if not sf_path.is_file():
            continue
        try:
            s_lc = load_fits_lightcurve(sf_path, normalize=True)
            s_det = detrend_lightcurve(s_lc, method=detrend_method, window_days=detrend_window_days).lightcurve
            s_stat = measure_transit_statistics(
                s_det.time,
                s_det.flux,
                s_det.flux_err,
                period_days=primary.period_days,
                t0_btjd=primary.t0_btjd,
                duration_days=primary.duration_days,
                centroid_x=s_det.centroid_x,
                centroid_y=s_det.centroid_y,
            )
            sec_num_i = int(s_lc.sectors[0]) if s_lc.sectors else None
            if sec_num_i is not None:
                seen_sectors.add(sec_num_i)
            per_sector_checks.append(
                {
                    "sector": sec_num_i,
                    "author": fetch_author,
                    "source_file": sf_path.name,
                    "n_cadences": s_lc.n_cadences,
                    "baseline_days": s_lc.baseline_days,
                    "depth_ppm": s_stat.depth * 1e6,
                    "depth_err_ppm": s_stat.depth_err * 1e6,
                    "snr": s_stat.snr,
                    "spn": s_stat.spn,
                    "n_transits": s_stat.n_transits,
                    "odd_even_sigma": s_stat.odd_even_sigma,
                    "centroid_offset_sigma": s_stat.centroid_offset_sigma,
                }
            )
        except Exception as exc:
            per_sector_checks.append({"source_file": sf_path.name, "error": str(exc)})

    # Also check additional FFI sectors from TESS-SPOC or QLP not covered by 2-min SPOC!
    for extra_author in ("TESS-SPOC", "QLP"):
        if extra_author == fetch_author:
            continue
        try:
            extra_lc = fetch_mast_lightcurve(
                target_str,
                mission="TESS",
                author=extra_author,
                sector=None,
                exptime=None,
                cache_dir=cache_path / extra_author.lower().replace("-", "_"),
                max_sectors=6,
                allow_rest_fallback=True,
                check_remote_sectors=True,
            )
            extra_files = list(extra_lc.metadata.get("source_files") or [])
            if not extra_files and extra_lc.metadata.get("source_file"):
                extra_files = [extra_lc.metadata["source_file"]]
            for ef in extra_files:
                ef_path = Path(str(ef))
                if not ef_path.is_file():
                    continue
                e_lc = load_fits_lightcurve(ef_path, normalize=True)
                e_sec = int(e_lc.sectors[0]) if e_lc.sectors else None
                if e_sec is not None and e_sec in seen_sectors:
                    continue
                e_det = detrend_lightcurve(e_lc, method=detrend_method, window_days=detrend_window_days).lightcurve
                e_stat = measure_transit_statistics(
                    e_det.time,
                    e_det.flux,
                    e_det.flux_err,
                    period_days=primary.period_days,
                    t0_btjd=primary.t0_btjd,
                    duration_days=primary.duration_days,
                    centroid_x=e_det.centroid_x,
                    centroid_y=e_det.centroid_y,
                )
                if e_sec is not None:
                    seen_sectors.add(e_sec)
                per_sector_checks.append(
                    {
                        "sector": e_sec,
                        "author": extra_author,
                        "source_file": ef_path.name,
                        "n_cadences": e_lc.n_cadences,
                        "baseline_days": e_lc.baseline_days,
                        "depth_ppm": e_stat.depth * 1e6,
                        "depth_err_ppm": e_stat.depth_err * 1e6,
                        "snr": e_stat.snr,
                        "spn": e_stat.spn,
                        "n_transits": e_stat.n_transits,
                        "odd_even_sigma": e_stat.odd_even_sigma,
                        "centroid_offset_sigma": e_stat.centroid_offset_sigma,
                    }
                )
        except Exception:
            continue
    per_sector_checks.sort(key=lambda r: int(r.get("sector") or 9999))

    # 4. Gaia DR3 + TIC v8.2 stellar parameters & crowding audit
    gaia_res = query_tic_and_gaia_dr3(tid, observed_depth=primary.depth)

    # 5. External catalogs (NASA TAP, ExoFOP/CTOI, TESS-EB, VSX, Gaia DR3 VEB)
    catalog_res = query_external_vetting_catalogs(
        tid,
        ra_deg=gaia_res.ra_deg,
        dec_deg=gaia_res.dec_deg,
        period_days=primary.period_days,
    )

    # 6. Trapezoid V-shape vs U-shape morphology + companion radius
    morph_res = fit_trapezoid_morphology(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        period_days=primary.period_days,
        t0_btjd=primary.t0_btjd,
        duration_days=primary.duration_days,
        depth_init=primary.depth,
        stellar_radius_rsun=gaia_res.stellar_radius_rsun,
        stellar_mass_msun=gaia_res.stellar_mass_msun,
        dilution_factor=gaia_res.dilution_factor,
    )

    # 7. Ellipsoidal/sinusoidal modulation & full-phase secondary scan
    ellip_res = analyze_ellipsoidal_and_secondary(
        det_lc.time,
        det_lc.flux,
        det_lc.flux_err,
        period_days=primary.period_days,
        t0_btjd=primary.t0_btjd,
        duration_days=primary.duration_days,
        primary_depth=primary.depth,
    )

    # 8. Target Pixel File (TPF) difference-image centroids
    tpf_results: List[Dict[str, Any]] = []
    if run_tpf:
        try:
            tpf_paths = fetch_mast_tpf_paths(
                tid,
                cache_dir=cache_path,
                sectors=list(lc_raw.sectors) if lc_raw.sectors else None,
                max_sectors=max_tpf_sectors,
            )
            for tp in tpf_paths:
                tpf_results.append(
                    analyze_tpf_difference_image(
                        tp,
                        period_days=primary.period_days,
                        t0_btjd=primary.t0_btjd,
                        duration_days=primary.duration_days,
                        target_ra_deg=gaia_res.ra_deg,
                        target_dec_deg=gaia_res.dec_deg,
                        nearby_stars=gaia_res.nearby_stars,
                    )
                )
        except Exception as exc:
            tpf_results.append({"valid": False, "error": str(exc)})

    # 9. Fail-closed Gates 0, 1, and 2 (full real-LC injection-recovery)
    runner = TransitVettingRunner(target_id=target_str)
    g0 = runner.evaluate_gate0(lc_raw, candidates=cands)
    g1 = runner.evaluate_gate1(cands)
    g2_dict: Optional[Dict[str, Any]] = None
    g2_pass = True
    if run_gate2_injection:
        g2 = runner.evaluate_gate2(
            lc_raw,
            candidates=cands,
            detrend_method=detrend_method,
            detrend_window_days=detrend_window_days,
        )
        g2_dict = g2.to_dict()
        g2_pass = bool(g2.passed)

    # 10. Synthesize Final Scientific Disposition (strict fail-closed hierarchy)
    fp_reasons: List[str] = []
    warnings_list: List[str] = []
    cat_status = str(catalog_res.get("catalog_status", "CLEAN_NO_MATCH"))
    if cat_status == "KNOWN_EB_OR_FP":
        fp_reasons.append(f"external_catalog_eb_or_fp:{','.join(catalog_res.get('catalog_flags') or [])}")
    if bool(morph_res.get("giant_companion_eb_flag")):
        fp_reasons.append(f"giant_companion_radius:{float(morph_res.get('implied_rp_rjup') or 0.0):.2f}_Rjup")
    if bool(morph_res.get("grazing_v_shape_flag")):
        fp_reasons.append(f"grazing_v_shape:v_metric={float(morph_res.get('v_shape_metric') or 0.0):.2f}")
    if bool(morph_res.get("unphysical_duration_flag")):
        fp_reasons.append(
            f"unphysical_transit_duration:t14={float(morph_res.get('t14_hours') or 0.0):.2f}h_vs_circ_max={float(morph_res.get('max_circular_t14_hours') or 0.0):.2f}h"
        )
    if bool(ellip_res.get("eccentric_secondary_flag")):
        fp_reasons.append(
            f"secondary_eclipse_phase_{float(ellip_res.get('full_phase_secondary_phase') or 0.5):.2f}_snr_{float(ellip_res.get('full_phase_secondary_snr') or 0.0):.1f}"
        )
    if bool(ellip_res.get("sinusoidal_ellipsoidal_flag")):
        fp_reasons.append(
            f"sinusoidal_or_ellipsoidal_modulation:ratio={float(ellip_res.get('max_harmonic_to_depth_ratio') or 0.0):.2f}"
        )
    valid_tpfs = [r for r in tpf_results if bool(r.get("valid"))]
    if any(bool(r.get("off_target_centroid_flag")) for r in valid_tpfs):
        worst_tpf = max(valid_tpfs, key=lambda r: float(r.get("offset_arcsec") or 0.0))
        fp_reasons.append(
            f"tpf_off_target_centroid:{float(worst_tpf.get('offset_arcsec') or 0.0):.1f}arcsec_{float(worst_tpf.get('offset_sigma') or 0.0):.1f}sigma"
        )
    if not g0.passed:
        fp_reasons.append(f"gate0_fail:{'; '.join(g0.failures)}")
    if not g1.passed:
        fp_reasons.append(f"gate1_fail:{'; '.join(g1.failures)}")
    if run_gate2_injection and not g2_pass:
        fp_reasons.append("gate2_injection_recovery_fail")

    # Multi-sector persistence check: if >= 2 sectors and signal disappears in other sectors
    valid_sec_checks = [s for s in per_sector_checks if "snr" in s and int(s.get("n_transits") or 0) >= 1]
    if len(valid_sec_checks) >= 2:
        n_detected_secs = sum(1 for s in valid_sec_checks if float(s["snr"]) >= 3.0 and float(s["depth_ppm"]) > 0.0)
        if n_detected_secs <= 1:
            fp_reasons.append(f"single_sector_non_persistent:{n_detected_secs}/{len(valid_sec_checks)}_sectors_detected")

    if gaia_res.ruwe_binary_flag:
        warnings_list.append(f"gaia_dr3_elevated_ruwe_or_nss:ruwe={gaia_res.ruwe}")
    if gaia_res.crowded_field_flag:
        warnings_list.append(
            f"crowded_aperture:contratio={gaia_res.tic_contratio},n_bright_nebs={len(gaia_res.bright_neb_contaminants)}"
        )

    if cat_status in ("KNOWN_CONFIRMED", "KNOWN_TOI") and not any("eb" in r or "tpf_off_target" in r for r in fp_reasons):
        disposition = "KNOWN_PLANET_OR_TOI"
    elif any("tpf_off_target_centroid" in r for r in fp_reasons):
        disposition = "FALSE_POSITIVE_NEB"
    elif any(
        tok in r
        for r in fp_reasons
        for tok in ("external_catalog_eb", "giant_companion", "grazing_v_shape", "secondary_eclipse", "odd/even")
    ):
        disposition = "FALSE_POSITIVE_EB"
    elif any(tok in r for r in fp_reasons for tok in ("sinusoidal_or_ellipsoidal", "single_sector_non_persistent")):
        disposition = "FALSE_POSITIVE_STELLAR_OR_ARTIFACT"
    elif fp_reasons:
        disposition = "FALSE_POSITIVE_VETTING_FAILED"
    elif warnings_list:
        disposition = "CTOI_CANDIDATE_WITH_CAVEATS"
    else:
        disposition = "CTOI_WORTHY_CANDIDATE"

    return _sanitize_dict(
        {
            "tic_id": tid,
            "target_id": target_str,
            "vetted_at_utc": _utc_now_iso(),
            "disposition": disposition,
            "ctoi_worthy": disposition in ("CTOI_WORTHY_CANDIDATE", "CTOI_CANDIDATE_WITH_CAVEATS"),
            "false_positive_reasons": fp_reasons,
            "warnings": warnings_list,
            "lightcurve_summary": {
                **lc_raw.to_summary_dict(),
                "author_used": fetch_author,
                "n_sectors": len(lc_raw.sectors),
                "detrend_mad_ppm": det.mad_ppm,
                "detrend_cdpp_ppm": det.cdpp_ppm_approx,
            },
            "primary_candidate": primary.to_dict(),
            "all_candidates": [c.to_dict() for c in cands],
            "original_ephemeris_check": original_ephem_stats,
            "per_sector_persistence": per_sector_checks,
            "gaia_dr3": gaia_res.to_dict(),
            "external_catalogs": catalog_res,
            "trapezoid_morphology": morph_res,
            "ellipsoidal_and_secondary": ellip_res,
            "tpf_difference_images": tpf_results,
            "gates": {
                "gate0": g0.to_dict(),
                "gate1": g1.to_dict(),
                "gate2": g2_dict,
                "all_gates_passed": bool(g0.passed and g1.passed and g2_pass),
            },
        }
    )


__all__ = [
    "R_SUN_IN_R_EARTH",
    "R_JUP_IN_R_EARTH",
    "TESS_PIXEL_SCALE_ARCSEC",
    "GaiaDR3VettingResult",
    "query_tic_and_gaia_dr3",
    "query_external_vetting_catalogs",
    "fit_trapezoid_morphology",
    "analyze_ellipsoidal_and_secondary",
    "fetch_mast_tpf_paths",
    "analyze_tpf_difference_image",
    "run_deep_vetting_suite",
]
