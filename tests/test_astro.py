"""Comprehensive hermetic real-math test suite for ``acdso.astro``.

Zero mocks: constructs real binary big-endian FITS BINTABLE light curves via
``write_fits_bintable_stdlib``, executes real transit-safe detrending, real
Kovacs-Zucker-Mazeh NumPy BLS (and ``astropy`` BLS parity when installed),
fail-closed Gate 0-2 vetting, real-LC injection-recovery closure, publication
report generation, and WebUI auto-configuration detection.
"""

from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import acdso
from acdso.astro import (
    KNOWN_TRANSIT_BENCHMARKS,
    TESS_DEFAULT_QUALITY_BITMASK,
    TESS_MOMENTUM_DUMP_BIT,
    TESS_SCATTERED_LIGHT_BIT,
    LightCurveData,
    TransitVettingRunner,
    VettingBlindingError,
    compute_signal_to_pink_noise,
    detrend_lightcurve,
    fetch_mast_lightcurve,
    inject_trapezoid_transit,
    iter_fits_lightcurve_chunks,
    load_fits_lightcurve,
    run_astro_cli,
    run_bls_and_vet,
    run_injection_recovery_closure,
    search_transits_bls,
    split_lightcurve_segments,
    stitch_lightcurves,
    write_fits_bintable_stdlib,
)
from acdso.webui.auto_config import auto_configure_folder, auto_configure_upload, scan_folder_dataset

def _can_import(mod_name: str) -> bool:
    try:
        importlib.import_module(mod_name)
        return True
    except ImportError:
        return False


HAS_ASTROPY = _can_import("astropy.io.fits")
HAS_MATPLOTLIB = _can_import("matplotlib.pyplot")


def _make_synthetic_tess_lc(
    *,
    n_days: float = 27.0,
    cadence_min: float = 10.0,
    noise_ppm: float = 250.0,
    period: float = 4.2,
    t0: float = 1326.1,
    duration: float = 0.12,
    depth_ppm: float = 1800.0,
    stellar_amp_ppm: float = 6000.0,
    add_downlink_gap: bool = True,
    momentum_dump_times: List[float] | None = None,
    seed: int = 123,
) -> LightCurveData:
    rng = np.random.default_rng(seed)
    dt_days = cadence_min / 1440.0
    t_all = np.arange(1325.0, 1325.0 + n_days, dt_days, dtype=np.float64)
    if add_downlink_gap:
        mid = 1325.0 + 0.5 * n_days
        t_all = t_all[(t_all < mid - 0.75) | (t_all > mid + 0.75)]

    t_rel = t_all - t_all[0]
    stellar = (
        1.0
        + (stellar_amp_ppm * 1e-6) * np.sin(2.0 * math.pi * t_rel / 6.8)
        + (0.5 * stellar_amp_ppm * 1e-6) * np.cos(2.0 * math.pi * t_rel / 11.3)
        + 1.5e-3 * ((t_rel / n_days) - 0.5) ** 2
    )
    sigma = noise_ppm * 1e-6
    flux = stellar + rng.normal(0.0, sigma, size=t_all.size)
    if depth_ppm > 0.0:
        flux = inject_trapezoid_transit(
            t_all,
            flux,
            period=period,
            t0=t0,
            duration=duration,
            depth=depth_ppm * 1e-6,
            ingress_frac=0.10,
        )
    flux_err = np.full(t_all.size, sigma, dtype=np.float64)
    qual = np.zeros(t_all.size, dtype=np.int64)
    md = np.asarray(momentum_dump_times if momentum_dump_times is not None else [1327.0, 1332.5, 1343.2], dtype=np.float64)
    cx = rng.normal(0.0, 0.02, size=t_all.size)
    cy = rng.normal(0.0, 0.02, size=t_all.size)

    return LightCurveData(
        time=t_all,
        flux=flux / float(np.median(flux)),
        flux_err=flux_err / float(np.median(flux)),
        quality=qual,
        raw_quality=qual.copy(),
        momentum_dump_times=md,
        centroid_x=cx,
        centroid_y=cy,
        mission="TESS",
        target_id="TIC 999000111",
        time_system="BTJD",
        sectors=(1,),
        metadata={
            "raw_cadences": int(t_all.size),
            "finite_cadences": int(t_all.size),
            "finite_fraction": 1.0,
            "kept_cadences": int(t_all.size),
            "scattered_light_count": 0,
            "scattered_light_fraction": 0.0,
        },
    )


class TestAstroFitsIOAndStreaming:
    """Real binary FITS BINTABLE roundtrips, quality bitmasks, and out-of-core streaming."""

    def test_fits_roundtrip_bitmask_momentum_dumps_and_astropy_parity(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        n = 1200
        time = np.linspace(1325.0, 1335.0, n, dtype=np.float64)
        flux = 10000.0 * (1.0 + rng.normal(0.0, 3e-4, size=n))
        flux_err = np.full(n, 3.0, dtype=np.float64)
        quality = np.zeros(n, dtype=np.int32)
        cx = 512.0 + rng.normal(0.0, 0.01, size=n)
        cy = 1024.0 + rng.normal(0.0, 0.01, size=n)

        # Inject momentum dumps (bit 5 = 32), scattered light (bit 12 = 4096), impulsive outliers (512), and NaNs
        md_indices = [100, 400, 900]
        sl_indices = [200, 201]
        out_indices = [600, 601]
        nan_indices = [50, 51]
        quality[md_indices] |= TESS_MOMENTUM_DUMP_BIT
        quality[sl_indices] |= TESS_SCATTERED_LIGHT_BIT
        quality[out_indices] |= 512
        flux[nan_indices] = np.nan

        fits_path = tmp_path / "tess_s0001_lc.fits"
        write_fits_bintable_stdlib(
            {
                "TIME": time,
                "PDCSAP_FLUX": flux,
                "PDCSAP_FLUX_ERR": flux_err,
                "QUALITY": quality,
                "MOM_CENTR1": cx,
                "MOM_CENTR2": cy,
            },
            fits_path,
            header_cards={
                "TELESCOP": "TESS",
                "TICID": 261136679,
                "SECTOR": 1,
                "OBJECT": "Pi Mensae",
                "BJDREFI": 2457000,
            },
        )
        assert fits_path.is_file() and fits_path.stat().st_size % 2880 == 0

        lc_std = load_fits_lightcurve(fits_path, quality_bitmask="default", use_astropy=False)
        assert lc_std.mission == "TESS"
        assert lc_std.target_id == "TIC 261136679"
        assert lc_std.time_system == "BTJD"
        assert lc_std.sectors == (1,)
        assert lc_std.metadata["reader"] == "stdlib"
        assert lc_std.metadata["quality_bitmask"] == TESS_DEFAULT_QUALITY_BITMASK
        # Stripped: 3 momentum dumps + 2 scattered light + 2 NaNs = 7 cadences (512 kept under default 7407)
        assert lc_std.n_cadences == n - 7
        assert lc_std.momentum_dump_times.size == 3
        assert np.allclose(lc_std.momentum_dump_times, time[md_indices], atol=1e-9)
        assert math.isclose(float(np.median(lc_std.flux)), 1.0, rel_tol=1e-9)
        assert lc_std.centroid_x is not None and lc_std.centroid_y is not None

        # Hard bitmask also strips bit 512 impulsive outliers
        lc_hard = load_fits_lightcurve(fits_path, quality_bitmask="hard", use_astropy=False)
        assert lc_hard.n_cadences == n - 9

        # Astropy parity check when installed
        if HAS_ASTROPY:
            lc_ap = load_fits_lightcurve(fits_path, quality_bitmask="default", use_astropy=True)
            assert lc_ap.metadata["reader"] == "astropy"
            assert lc_ap.n_cadences == lc_std.n_cadences
            assert np.allclose(lc_ap.time, lc_std.time, atol=1e-12)
            assert np.allclose(lc_ap.flux, lc_std.flux, rtol=1e-9, atol=1e-12)
            assert np.allclose(lc_ap.momentum_dump_times, lc_std.momentum_dump_times, atol=1e-12)

    def test_iter_fits_lightcurve_chunks_bounded_streaming(self, tmp_path: Path) -> None:
        sec_dir = tmp_path / "sectors"
        sec_dir.mkdir()
        for sec in (1, 2, 3):
            t = np.linspace(1325.0 + (sec - 1) * 28.0, 1325.0 + (sec - 1) * 28.0 + 25.0, 600, dtype=np.float64)
            f = 5000.0 * (1.0 + 0.001 * np.sin(t))
            e = np.full(600, 1.5, dtype=np.float64)
            q = np.zeros(600, dtype=np.int32)
            write_fits_bintable_stdlib(
                {"TIME": t, "PDCSAP_FLUX": f, "PDCSAP_FLUX_ERR": e, "QUALITY": q},
                sec_dir / f"tess-s{sec:04d}-lc.fits",
                header_cards={"TELESCOP": "TESS", "TICID": 150428135, "SECTOR": sec, "BJDREFI": 2457000},
            )

        chunks = list(iter_fits_lightcurve_chunks(sec_dir, max_cadences_per_chunk=500, use_astropy=False))
        assert len(chunks) >= 4
        assert all(c.n_cadences <= 500 for c in chunks)
        total_cadences = sum(c.n_cadences for c in chunks)
        assert total_cadences == 1800

        stitched = stitch_lightcurves(chunks, normalize_each=False)
        assert stitched.n_cadences == 1800
        assert stitched.sectors == (1, 2, 3)
        assert bool(np.all(np.diff(stitched.time) >= 0.0))

    def test_fetch_mast_uses_local_fits_cache_offline(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "mast_cache"
        target_dir = cache_dir / "pi_mensae"
        target_dir.mkdir(parents=True)
        t = np.linspace(1325.0, 1350.0, 500, dtype=np.float64)
        write_fits_bintable_stdlib(
            {
                "TIME": t,
                "PDCSAP_FLUX": np.ones_like(t) * 1e4,
                "PDCSAP_FLUX_ERR": np.ones_like(t) * 2.0,
                "QUALITY": np.zeros(t.size, dtype=np.int32),
            },
            target_dir / "tess2018206-s0001-0000000261136679-0120-s_lc.fits",
            header_cards={"TELESCOP": "TESS", "TICID": 261136679, "SECTOR": 1, "BJDREFI": 2457000},
        )
        lc = fetch_mast_lightcurve("Pi Mensae", sector=1, cache_dir=cache_dir)
        assert lc.metadata["mast_cache_hit"] is True
        assert lc.n_cadences == 500
        assert lc.sectors == (1,)

    def test_write_fits_long_header_string_with_quotes_readable_by_astropy(self, tmp_path: Path) -> None:
        fits_path = tmp_path / "long_hdr_lc.fits"
        t = np.linspace(1325.0, 1335.0, 60, dtype=np.float64)
        long_obj = "Pi Mensae's very long astronomical target identifier " + ("X" * 50)
        write_fits_bintable_stdlib(
            {"TIME": t, "PDCSAP_FLUX": np.ones_like(t) * 1e4, "PDCSAP_FLUX_ERR": np.ones_like(t) * 2.0, "QUALITY": np.zeros(t.size, dtype=np.int32)},
            fits_path,
            header_cards={"TELESCOP": "TESS", "OBJECT": long_obj, "BJDREFI": 2457000},
        )
        lc_std = load_fits_lightcurve(fits_path, use_astropy=False)
        assert lc_std.n_cadences == 60
        if HAS_ASTROPY:
            lc_ap = load_fits_lightcurve(fits_path, use_astropy=True)
            assert lc_ap.n_cadences == 60

    def test_fetch_mast_cache_deduplicates_cadence_and_requires_all_sectors(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        cache_dir = tmp_path / "mast_cache"
        target_dir = cache_dir / "tic_261136679"
        target_dir.mkdir(parents=True)
        t = np.linspace(1325.0, 1350.0, 120, dtype=np.float64)
        for fname in (
            "tess2019-s0011-0000000261136679-0143-s_lc.fits",
            "tess2019-s0011-0000000261136679-0143-a_fast-lc.fits",
        ):
            write_fits_bintable_stdlib(
                {"TIME": t, "PDCSAP_FLUX": np.ones_like(t) * 1e4, "PDCSAP_FLUX_ERR": np.ones_like(t) * 2.0, "QUALITY": np.zeros(t.size, dtype=np.int32)},
                target_dir / fname,
                header_cards={"TELESCOP": "TESS", "TICID": 261136679, "SECTOR": 11, "BJDREFI": 2457000},
            )
        # Single-sector cache hit must pick ONLY the matching 120s cadence (not double cadences)
        lc_s11 = fetch_mast_lightcurve("TIC 261136679", sector=11, exptime=120, cache_dir=cache_dir)
        assert lc_s11.metadata["mast_cache_hit"] is True
        assert lc_s11.n_cadences == 120
        assert lc_s11.sectors == (11,)

        # Requesting [11, 12] when only sector 11 is cached must NOT falsely return a cache hit
        import importlib
        import importlib.util

        orig_find_spec = importlib.util.find_spec
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **kw: None if name == "lightkurve" else orig_find_spec(name, *a, **kw))
        orig_import = importlib.import_module

        def _block_lk(name: str, package: str | None = None) -> Any:
            if name == "lightkurve":
                raise ImportError("simulated missing lightkurve")
            return orig_import(name, package)

        monkeypatch.setattr(importlib, "import_module", _block_lk)
        with pytest.raises(ImportError, match="acdso\\[astro\\]"):
            fetch_mast_lightcurve("TIC 261136679", sector=[11, 12], exptime=120, cache_dir=cache_dir)

    def test_iter_chunks_and_kepler_sap_quality_metadata_fidelity(self, tmp_path: Path) -> None:
        # Chunking a single file must not multiply raw_cadences or scattered_light_count
        fp = tmp_path / "tess_big_s0001_lc.fits"
        tb = np.linspace(1325.0, 1355.0, 1000, dtype=np.float64)
        qb = np.zeros(1000, dtype=np.int32)
        qb[:100] = TESS_SCATTERED_LIGHT_BIT
        write_fits_bintable_stdlib(
            {"TIME": tb, "PDCSAP_FLUX": np.ones(1000) * 1e4, "PDCSAP_FLUX_ERR": np.ones(1000) * 2.0, "QUALITY": qb},
            fp,
            header_cards={"TELESCOP": "TESS", "TICID": 111222, "SECTOR": 1, "BJDREFI": 2457000},
        )
        chunks = list(iter_fits_lightcurve_chunks(fp, max_cadences_per_chunk=300, use_astropy=False))
        assert len(chunks) == 3
        stitched = stitch_lightcurves(chunks, normalize_each=False)
        assert stitched.n_cadences == 900
        assert abs(int(stitched.metadata["raw_cadences"]) - 1000) <= 3
        assert abs(int(stitched.metadata["scattered_light_count"]) - 100) <= 3

        # Kepler FITS with SAP_QUALITY, BKJD, missing MOM_CENTR1/2
        kp = tmp_path / "kplr001234567_llc.fits"
        tk = np.linspace(130.0, 220.0, 600, dtype=np.float64)
        qk = np.zeros(600, dtype=np.int32)
        qk[5] = 16
        write_fits_bintable_stdlib(
            {"TIME": tk, "PDCSAP_FLUX": np.ones(600) * 1e5, "PDCSAP_FLUX_ERR": np.ones(600) * 10.0, "SAP_QUALITY": qk},
            kp,
            header_cards={"TELESCOP": "Kepler", "KEPLERID": 1234567, "QUARTER": 3, "BJDREFI": 2454833},
        )
        lc_k = load_fits_lightcurve(kp, use_astropy=False)
        assert lc_k.mission == "Kepler"
        assert lc_k.target_id == "KIC 1234567"
        assert lc_k.time_system == "BKJD"
        assert lc_k.sectors == (3,)
        assert lc_k.centroid_x is None and lc_k.centroid_y is None


class TestTransitSafeDetrending:
    """Gap splitting, iterative asymmetric sigma clipping, and depth preservation."""

    @pytest.mark.parametrize("method", ["savgol", "spline", "biweight"])
    def test_detrend_flattens_variability_and_preserves_transit_depth(self, method: str) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=27.0,
            cadence_min=10.0,
            noise_ppm=200.0,
            period=4.5,
            t0=1326.5,
            duration=0.12,
            depth_ppm=1500.0,
            stellar_amp_ppm=12000.0,
            add_downlink_gap=True,
            seed=101,
        )
        segs = split_lightcurve_segments(lc.time, max_gap_days=0.5)
        assert len(segs) == 2

        det = detrend_lightcurve(lc, method=method, window_days=0.75, n_iter=3)
        assert det.segment_count == 2
        assert det.raw_mad_ppm / det.mad_ppm > 10.0
        assert math.isfinite(det.cdpp_ppm_approx) and det.cdpp_ppm_approx > 0.0

        # Check transit depth retention directly on the true ephemeris (> 90%)
        rel = (det.lightcurve.time - 1326.5) / 4.5
        dt_mid = np.abs(rel - np.floor(rel + 0.5)) * 4.5
        flat_core = dt_mid <= 0.04
        oot = dt_mid > 0.12
        recovered_depth_ppm = (float(np.median(det.lightcurve.flux[oot])) - float(np.median(det.lightcurve.flux[flat_core]))) * 1e6
        assert recovered_depth_ppm > 1350.0, f"{method} eroded transit depth to {recovered_depth_ppm:.1f} ppm (<90% of 1500 ppm)"
        assert recovered_depth_ppm < 1650.0

    @pytest.mark.parametrize("method", ["savgol", "spline", "biweight"])
    def test_detrend_sorts_unsorted_timestamps_cleanly(self, method: str) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=14.0,
            cadence_min=15.0,
            noise_ppm=200.0,
            period=3.5,
            t0=1326.5,
            duration=0.10,
            depth_ppm=1500.0,
            stellar_amp_ppm=3000.0,
            add_downlink_gap=False,
            seed=109,
        )
        perm = np.arange(lc.n_cadences)
        perm[0], perm[15] = perm[15], perm[0]
        perm[50], perm[120] = perm[120], perm[50]
        lc_unsorted = LightCurveData(
            time=lc.time[perm],
            flux=lc.flux[perm],
            flux_err=lc.flux_err[perm],
            quality=lc.quality[perm],
            raw_quality=lc.raw_quality,
            momentum_dump_times=lc.momentum_dump_times,
            centroid_x=lc.centroid_x[perm] if lc.centroid_x is not None else None,
            centroid_y=lc.centroid_y[perm] if lc.centroid_y is not None else None,
            mission=lc.mission,
            target_id=lc.target_id,
            time_system=lc.time_system,
            sectors=lc.sectors,
            metadata=dict(lc.metadata),
        )
        det = detrend_lightcurve(lc_unsorted, method=method, window_days=0.75)
        assert bool(np.all(np.diff(det.lightcurve.time) >= 0.0))
        assert math.isfinite(det.mad_ppm) and det.mad_ppm < 400.0


class TestBLSAndMultiPlanetSearch:
    """Exact white SNR math, SPN red-noise sensitivity, multi-planet masking, and Astropy parity."""

    def test_single_planet_bls_exact_snr_and_astropy_parity(self) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=26.0,
            cadence_min=10.0,
            noise_ppm=250.0,
            period=3.75,
            t0=1326.4,
            duration=0.11,
            depth_ppm=2000.0,
            stellar_amp_ppm=0.0,
            add_downlink_gap=False,
            seed=202,
        )
        cands_np, pg_np = search_transits_bls(
            lc.time,
            lc.flux,
            lc.flux_err,
            min_period=1.0,
            max_period=10.0,
            backend="numpy",
            max_candidates=1,
        )
        assert len(cands_np) == 1
        c = cands_np[0]
        assert abs(c.period_days - 3.75) / 3.75 < 0.005
        assert abs(c.depth * 1e6 - 2000.0) / 2000.0 < 0.12
        # Critical math verification: exact white SNR == depth / depth_err (NOT sqrt(depth / depth_err))
        assert math.isclose(c.snr, c.depth / c.depth_err, rel_tol=1e-9)
        assert c.snr > 25.0
        assert c.spn > 20.0
        assert c.sde > 5.0
        assert pg_np.backend == "numpy"

        if HAS_ASTROPY:
            cands_ap, pg_ap = search_transits_bls(
                lc.time,
                lc.flux,
                lc.flux_err,
                min_period=1.0,
                max_period=10.0,
                backend="astropy",
                max_candidates=1,
            )
            assert pg_ap.backend == "astropy"
            ca = cands_ap[0]
            assert abs(ca.period_days - c.period_days) / 3.75 < 0.005
            assert math.isclose(ca.snr, ca.depth / ca.depth_err, rel_tol=1e-9)
            assert abs(ca.snr - c.snr) / max(c.snr, 1.0) < 0.12

    def test_two_planet_iterative_masking_recovery(self) -> None:
        rng = np.random.default_rng(303)
        t = np.arange(1325.0, 1353.0, 10.0 / 1440.0, dtype=np.float64)
        sigma = 200e-6
        f = 1.0 + rng.normal(0.0, sigma, size=t.size)
        f = inject_trapezoid_transit(t, f, period=3.15, t0=1326.2, duration=0.10, depth=2200e-6, ingress_frac=0.10)
        f = inject_trapezoid_transit(t, f, period=5.45, t0=1327.8, duration=0.12, depth=1400e-6, ingress_frac=0.10)
        e = np.full(t.size, sigma, dtype=np.float64)

        cands, _pg = search_transits_bls(
            t,
            f,
            e,
            min_period=1.2,
            max_period=10.0,
            backend="numpy",
            max_candidates=2,
        )
        assert len(cands) == 2
        recovered_periods = sorted(c.period_days for c in cands)
        assert abs(recovered_periods[0] - 3.15) / 3.15 < 0.005
        assert abs(recovered_periods[1] - 5.45) / 5.45 < 0.005

    def test_spn_penalizes_correlated_red_noise(self) -> None:
        rng = np.random.default_rng(404)
        t = np.arange(0.0, 25.0, 10.0 / 1440.0, dtype=np.float64)
        sigma = 300e-6
        white = 1.0 + rng.normal(0.0, sigma, size=t.size)
        # Strong correlated AR(1) red noise matched to ~300 ppm point-to-point scatter but large 3-hour drift
        raw_r = rng.normal(0.0, 1.0, size=t.size)
        red_walk = np.zeros_like(raw_r)
        phi = 0.96
        for i in range(1, t.size):
            red_walk[i] = phi * red_walk[i - 1] + math.sqrt(1.0 - phi * phi) * raw_r[i]
        red = 1.0 + red_walk * (1200e-6) + rng.normal(0.0, sigma, size=t.size)

        in_tr = np.abs(((t - 1.5) / 4.0) - np.floor(((t - 1.5) / 4.0) + 0.5)) * 4.0 <= 0.06
        err = np.full(t.size, sigma, dtype=np.float64)
        spn_white = compute_signal_to_pink_noise(t, white, err, in_tr, depth=1500e-6, duration_days=0.12, n_transits=6)
        spn_red = compute_signal_to_pink_noise(t, red, err, in_tr, depth=1500e-6, duration_days=0.12, n_transits=6)
        assert spn_white > 20.0
        assert spn_red < 0.5 * spn_white

    def test_bls_and_vet_handles_nan_cadences_none_flux_err_usp_and_invalid_period_bounds(self) -> None:
        rng = np.random.default_rng(455)
        t = np.arange(1325.0, 1352.0, 10.0 / 1440.0, dtype=np.float64)
        f = 1.0 + rng.normal(0.0, 2e-4, size=t.size)
        f = inject_trapezoid_transit(t, f, period=4.0, t0=1326.0, duration=0.12, depth=2000e-6)
        f_with_nan = f.copy()
        f_with_nan[50] = np.nan

        cand_nan = run_bls_and_vet(t, f_with_nan, None, min_period=1.5, max_period=8.0, backend="numpy")
        cands_bls, _ = search_transits_bls(t, f_with_nan, None, min_period=1.5, max_period=8.0, backend="numpy", max_candidates=1)
        assert math.isfinite(cand_nan.depth) and cand_nan.depth > 1600e-6
        assert cand_nan.gate1_pass is True
        assert math.isclose(cand_nan.snr, cands_bls[0].snr, rel_tol=0.05)

        # min_period exceeding baseline must raise ValueError instead of fabricating a longer window
        with pytest.raises(ValueError, match="Invalid period search range"):
            search_transits_bls(t[:100], f[:100], None, min_period=10.0, max_period=20.0, backend="numpy")

        # Ultra-short-period (USP) planet P = 0.25 d recovery
        t_usp = np.arange(1325.0, 1329.0, 2.0 / 1440.0, dtype=np.float64)
        f_usp = 1.0 + rng.normal(0.0, 2e-4, size=t_usp.size)
        f_usp = inject_trapezoid_transit(t_usp, f_usp, period=0.25, t0=1325.1, duration=0.03, depth=1500e-6)
        cs_usp, _ = search_transits_bls(t_usp, f_usp, np.full_like(t_usp, 2e-4), min_period=0.15, max_period=0.5, backend="numpy", max_candidates=1)
        assert abs(cs_usp[0].period_days - 0.25) / 0.25 < 0.005
        assert cs_usp[0].snr > 20.0


class TestGate012FailClosedVetting:
    """Fail-closed Gate 0, Gate 1, and Gate 2 vetting and false-positive rejection."""

    def test_clean_planet_passes_gates_0_1_2_and_promotes(self, tmp_path: Path) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=27.0,
            cadence_min=10.0,
            noise_ppm=220.0,
            period=4.15,
            t0=1326.2,
            duration=0.12,
            depth_ppm=1800.0,
            stellar_amp_ppm=4000.0,
            add_downlink_gap=True,
            momentum_dump_times=[1325.3, 1331.9, 1345.0],
            seed=505,
        )
        det = detrend_lightcurve(lc, method="savgol", window_days=0.75)
        cands, _pg = search_transits_bls(
            det.lightcurve.time,
            det.lightcurve.flux,
            det.lightcurve.flux_err,
            min_period=1.5,
            max_period=10.0,
            backend="numpy",
            max_candidates=1,
            centroid_x=det.lightcurve.centroid_x,
            centroid_y=det.lightcurve.centroid_y,
        )

        runner = TransitVettingRunner(target_id=lc.target_id, output_dir=tmp_path)
        g0 = runner.evaluate_gate0(lc, candidates=cands, min_period=1.5)
        g1 = runner.evaluate_gate1(cands)

        # Before Gate 2 runs, promote_candidates MUST fail closed
        with pytest.raises(VettingBlindingError) as exc_info:
            runner.promote_candidates(cands)
        assert "gate2" in exc_info.value.blocking_gates

        g2 = runner.evaluate_gate2(
            lc,
            candidates=cands,
            trial_periods=[2.9, 5.2],
            trial_depths=[1500e-6, 2500e-6],
            duration_days=0.12,
            detrend_method="savgol",
            bls_backend="numpy",
            seed=42,
        )
        assert g0.passed is True
        assert g1.passed is True
        assert g2.passed is True
        assert cands[0].odd_even_sigma < 2.5
        assert cands[0].secondary_snr < 3.0
        assert cands[0].centroid_offset_sigma is not None and cands[0].centroid_offset_sigma < 3.0

        promoted = runner.promote_candidates(cands)
        assert len(promoted) == 1
        assert abs(promoted[0].period_days - 4.15) / 4.15 < 0.005

        audit_file = tmp_path / "vetting_gate_audit.json"
        assert audit_file.is_file()
        audit_data = json.loads(audit_file.read_text(encoding="utf-8"))
        assert audit_data["all_gates_passed"] is True
        assert audit_data["blocking_gates"] == []

    def test_eclipsing_binary_odd_even_mismatch_rejected_and_blocked(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(606)
        t = np.arange(1325.0, 1353.0, 10.0 / 1440.0, dtype=np.float64)
        sigma = 180e-6
        f = 1.0 + rng.normal(0.0, sigma, size=t.size)
        # Inject alternating deep (2400 ppm) and shallow (800 ppm) eclipses at half the true EB period (3.5 d)
        rel = (t - 1326.0) / 3.5
        ep = np.floor(rel + 0.5).astype(np.int64)
        in_tr = np.abs(rel - ep) * 3.5 <= 0.06
        odd_tr = in_tr & ((ep & 1) == 1)
        even_tr = in_tr & ((ep & 1) == 0)
        f[odd_tr] *= 1.0 - 2400e-6
        f[even_tr] *= 1.0 - 800e-6
        e = np.full(t.size, sigma, dtype=np.float64)

        cand = run_bls_and_vet(t, f, e, min_period=2.0, max_period=5.0, backend="numpy")
        assert abs(cand.period_days - 3.5) / 3.5 < 0.01
        assert cand.odd_even_sigma > 5.0
        assert cand.gate1_pass is False

        runner = TransitVettingRunner(target_id="EB-ODD-EVEN", output_dir=tmp_path)
        g1 = runner.evaluate_gate1([cand])
        assert g1.passed is False
        with pytest.raises(VettingBlindingError) as exc_info:
            runner.promote_candidates([cand])
        assert "gate1" in exc_info.value.blocking_gates
        assert (tmp_path / "vetting_gate_audit.json").is_file()

    def test_secondary_eclipse_at_phase_05_rejected_by_gate1(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(707)
        t = np.arange(1325.0, 1353.0, 10.0 / 1440.0, dtype=np.float64)
        sigma = 180e-6
        f = 1.0 + rng.normal(0.0, sigma, size=t.size)
        # Primary transit at phase 0.0 (2200 ppm) + secondary eclipse at phase 0.50 (1100 ppm)
        f = inject_trapezoid_transit(t, f, period=4.0, t0=1326.0, duration=0.12, depth=2200e-6, ingress_frac=0.10)
        f = inject_trapezoid_transit(t, f, period=4.0, t0=1328.0, duration=0.12, depth=1100e-6, ingress_frac=0.10)
        e = np.full(t.size, sigma, dtype=np.float64)

        cand = run_bls_and_vet(t, f, e, min_period=2.5, max_period=6.0, backend="numpy")
        assert cand.secondary_snr > 5.0
        assert cand.gate1_pass is False

        runner = TransitVettingRunner(target_id="EB-SEC-05", output_dir=tmp_path)
        g1 = runner.evaluate_gate1([cand])
        assert g1.passed is False
        with pytest.raises(VettingBlindingError):
            runner.promote_candidates([cand])

    def test_centroid_shift_blend_rejected_by_gate1(self) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=26.0,
            cadence_min=10.0,
            noise_ppm=200.0,
            period=4.0,
            t0=1326.0,
            duration=0.12,
            depth_ppm=2000.0,
            stellar_amp_ppm=0.0,
            add_downlink_gap=False,
            seed=808,
        )
        assert lc.centroid_x is not None
        rel = (lc.time - 1326.0) / 4.0
        in_tr = np.abs(rel - np.floor(rel + 0.5)) * 4.0 <= 0.06
        lc.centroid_x[in_tr] += 0.35  # Massive 0.35-pixel in-transit centroid shift (background EB blend)

        cand = run_bls_and_vet(
            lc.time,
            lc.flux,
            lc.flux_err,
            min_period=2.0,
            max_period=8.0,
            backend="numpy",
            centroid_x=lc.centroid_x,
            centroid_y=lc.centroid_y,
        )
        assert cand.centroid_offset_sigma is not None and cand.centroid_offset_sigma > 5.0
        assert cand.gate1_pass is False

    def test_momentum_dump_coincidence_fails_gate0(self) -> None:
        # Place momentum dumps directly on 4 out of 6 transits of P=4.0 d
        coincident_dumps = [1326.0, 1330.0, 1334.0, 1338.0]
        lc = _make_synthetic_tess_lc(
            n_days=26.0,
            cadence_min=10.0,
            noise_ppm=200.0,
            period=4.0,
            t0=1326.0,
            duration=0.12,
            depth_ppm=2000.0,
            stellar_amp_ppm=0.0,
            add_downlink_gap=False,
            momentum_dump_times=coincident_dumps,
            seed=909,
        )
        cand = run_bls_and_vet(lc.time, lc.flux, lc.flux_err, min_period=2.0, max_period=8.0, backend="numpy")
        runner = TransitVettingRunner(target_id=lc.target_id)
        g0 = runner.evaluate_gate0(lc, candidates=[cand], min_period=2.0)
        assert g0.passed is False
        assert float(g0.metrics["max_momentum_dump_coincidence"]) >= 0.50

    def test_gate2_benchmark_period_verification_pi_mensae(self) -> None:
        assert "Pi Mensae c" in KNOWN_TRANSIT_BENCHMARKS
        assert "TOI-700" in KNOWN_TRANSIT_BENCHMARKS
        lc = _make_synthetic_tess_lc(
            n_days=28.0,
            cadence_min=10.0,
            noise_ppm=180.0,
            period=6.2679,
            t0=1326.5,
            duration=0.123,
            depth_ppm=1600.0,
            stellar_amp_ppm=2000.0,
            add_downlink_gap=False,
            seed=1010,
        )
        det = detrend_lightcurve(lc, method="savgol", window_days=0.75)
        cands, _pg = search_transits_bls(
            det.lightcurve.time,
            det.lightcurve.flux,
            det.lightcurve.flux_err,
            min_period=2.0,
            max_period=12.0,
            backend="numpy",
            max_candidates=1,
        )
        runner = TransitVettingRunner(target_id="TIC 261136679", benchmark_name="Pi Mensae c")
        g2 = runner.evaluate_gate2(
            lc,
            candidates=cands,
            trial_periods=[3.1, 5.3],
            trial_depths=[1500e-6],
            bls_backend="numpy",
            seed=7,
        )
        assert g2.passed is True
        bver = g2.metrics["benchmark_verification"]
        assert bver is not None and bver["n_matched_planets"] == 1

    def test_gate2_rejects_empty_trial_depths_and_gate0_blocks_secondary_dump_alias(self, tmp_path: Path) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=26.0,
            cadence_min=10.0,
            noise_ppm=200.0,
            period=4.0,
            t0=1326.0,
            duration=0.12,
            depth_ppm=2000.0,
            stellar_amp_ppm=0.0,
            add_downlink_gap=False,
            # Place momentum dumps on a DIFFERENT 5.5 d cadence (not coinciding with rank-1 P=4.0 d)
            momentum_dump_times=[1327.3, 1332.8, 1338.3, 1343.8],
            seed=1015,
        )
        with pytest.raises(ValueError, match="trial_depths"):
            run_injection_recovery_closure(lc, trial_periods=[3.0], trial_depths=[], bls_backend="numpy")

        c1 = run_bls_and_vet(lc.time, lc.flux, lc.flux_err, min_period=2.0, max_period=8.0, backend="numpy")
        # Synthesize a secondary candidate whose transits coincide 100% with the 5.5 d momentum dumps
        from dataclasses import replace

        c2 = replace(c1, rank=2, period_days=5.5, t0_btjd=1327.3, gate1_pass=True)
        runner = TransitVettingRunner(target_id=lc.target_id, output_dir=tmp_path)
        g0 = runner.evaluate_gate0(lc, candidates=[c1, c2], min_period=2.0)
        assert g0.passed is True
        assert g0.metrics["momentum_dump_flagged_ranks"] == [2]
        runner.evaluate_gate1([c1, c2])
        runner.evaluate_gate2(lc, candidates=[c1], trial_periods=[2.9, 5.2], trial_depths=[1800e-6], bls_backend="numpy", seed=7)
        promoted = runner.promote_candidates([c1, c2])
        assert [c.rank for c in promoted] == [1]


class TestAstroReportCLIAndWebUI:
    """Strict RFC 8259 JSON, HTML/Markdown reports, 4 PNG figures, lazy exports, and WebUI auto-config."""

    def test_run_astro_cli_emits_strict_json_html_markdown_and_figures(self, tmp_path: Path) -> None:
        lc = _make_synthetic_tess_lc(
            n_days=25.0,
            cadence_min=12.0,
            noise_ppm=220.0,
            period=3.8,
            t0=1326.1,
            duration=0.11,
            depth_ppm=2000.0,
            stellar_amp_ppm=3000.0,
            add_downlink_gap=True,
            seed=1111,
        )
        fits_path = tmp_path / "tess_target_lc.fits"
        write_fits_bintable_stdlib(
            {
                "TIME": lc.time,
                "PDCSAP_FLUX": lc.flux * 1e4,
                "PDCSAP_FLUX_ERR": lc.flux_err * 1e4,
                "QUALITY": lc.quality.astype(np.int32),
                "MOM_CENTR1": lc.centroid_x,
                "MOM_CENTR2": lc.centroid_y,
            },
            fits_path,
            header_cards={"TELESCOP": "TESS", "TICID": 12345678, "SECTOR": 2, "BJDREFI": 2457000},
        )
        outdir = tmp_path / "astro_report"
        res = run_astro_cli(
            file_path=fits_path,
            min_period=1.5,
            max_period=8.0,
            max_candidates=1,
            search_backend="numpy",
            plots=True,
            outdir=outdir,
        )

        # Strict RFC 8259 JSON verification (forbid NaN/Infinity constants)
        def _forbid_non_finite(token: str) -> Any:
            raise ValueError(f"Non-RFC8259 JSON constant found: {token}")

        json_text = Path(res["json_path"]).read_text(encoding="utf-8")
        parsed = json.loads(json_text, parse_constant=_forbid_non_finite)
        assert parsed["target_id"] == "TIC 12345678"
        assert parsed["promoted"] is True

        md_text = Path(res["markdown_path"]).read_text(encoding="utf-8")
        html_text = Path(res["html_path"]).read_text(encoding="utf-8")
        assert "Stop/Go Vetting Gate Summary" in md_text
        assert "https://github.com/oyesanyf/acdso" in md_text
        assert "https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md" in md_text
        assert "<!DOCTYPE html>" in html_text
        assert "https://github.com/oyesanyf/acdso" in html_text
        assert "https://github.com/oyesanyf/acdso/blob/main/docs/astro_benchmark/README.md" in html_text
        assert "\ufffd" not in md_text and "\ufffd" not in html_text

        if HAS_MATPLOTLIB:
            expected_figs = (
                "fig1_raw_and_detrended_lightcurve.png",
                "fig2_bls_periodogram_and_phase_fold.png",
                "fig3_gate1_odd_even_and_secondary.png",
                "fig4_gate2_injection_recovery_closure.png",
            )
            for fname in expected_figs:
                fp = outdir / "figures" / fname
                assert fp.is_file() and fp.stat().st_size > 1000
            assert "data:image/png;base64," in html_text

    def test_webui_auto_config_detects_tess_fits_lightcurves(self, tmp_path: Path) -> None:
        fits_path = tmp_path / "tess2018206_s0001_lc.fits"
        t = np.linspace(1325.0, 1335.0, 100, dtype=np.float64)
        write_fits_bintable_stdlib(
            {
                "TIME": t,
                "PDCSAP_FLUX": np.ones_like(t) * 1e4,
                "PDCSAP_FLUX_ERR": np.ones_like(t) * 2.0,
                "QUALITY": np.zeros(t.size, dtype=np.int32),
            },
            fits_path,
        )

        @dataclass
        class _UploadRec:
            path: Path
            original_name: str
            columns: List[str]
            dtypes: Dict[str, str]
            column_stats: List[Dict[str, Any]]
            predictable_columns: List[str]
            rows: int
            is_local: bool = True

        rec = _UploadRec(
            path=fits_path,
            original_name=fits_path.name,
            columns=["TIME", "PDCSAP_FLUX", "PDCSAP_FLUX_ERR", "QUALITY"],
            dtypes={"TIME": "float64", "PDCSAP_FLUX": "float64", "PDCSAP_FLUX_ERR": "float64", "QUALITY": "int32"},
            column_stats=[],
            predictable_columns=["PDCSAP_FLUX"],
            rows=100,
        )
        cfg = auto_configure_upload(rec)
        assert cfg["flags"]["task"] == "astro"
        assert cfg["flags"]["plots"] is True
        assert "--task astro" in cfg["command"]
        assert "--plots" in cfg["command"]

        folder = scan_folder_dataset(tmp_path)
        assert folder.dataset_kind == "astro_lightcurve_folder"
        fcfg = auto_configure_folder(folder)
        assert fcfg["flags"]["task"] == "astro"
        assert "--task astro" in fcfg["command"]

        # End-to-end WebUI build_argv & /api/run validation for auto-configured astro flags
        from acdso.webui import create_app
        from acdso.webui.app import build_argv

        argv_up = build_argv(cfg["flags"], data_file=fits_path)
        assert "--task" in argv_up and "astro" in argv_up
        assert "--plots" in argv_up
        assert "--file" in argv_up and str(fits_path) in argv_up

        argv_dir = build_argv(fcfg["flags"], data_file=None, dataset_dir=tmp_path)
        assert "--task" in argv_dir and "astro" in argv_dir
        assert "--dataset-dir" in argv_dir and str(tmp_path) in argv_dir
        assert "--plots" in argv_dir

        with pytest.raises(ValueError, match="Max period"):
            build_argv({"task": "astro", "min_period": 10.0, "max_period": 5.0}, data_file=fits_path)

        # Verify WebUI HTML includes astro task option and /api/run rejects invalid period range cleanly
        app = create_app()
        app.config["TESTING"] = True
        client = app.test_client()
        assert 'value="astro"' in client.get("/").get_data(as_text=True)
        bad_run = client.post("/api/run", json={"task": "astro", "astro_target": "Pi Mensae", "min_period": 15.0, "max_period": 5.0})
        assert bad_run.status_code == 400
        assert "Max period" in (bad_run.get_json() or {}).get("error", "")

    def test_run_acdso_subprocess_task_astro(self, tmp_path: Path) -> None:
        import os
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        lc = _make_synthetic_tess_lc(
            n_days=24.0,
            cadence_min=15.0,
            noise_ppm=220.0,
            period=4.0,
            t0=1326.2,
            duration=0.12,
            depth_ppm=2200.0,
            stellar_amp_ppm=0.0,
            add_downlink_gap=False,
            seed=1212,
        )
        fits_p = tmp_path / "tess_subproc_lc.fits"
        write_fits_bintable_stdlib(
            {
                "TIME": lc.time,
                "PDCSAP_FLUX": lc.flux * 1e4,
                "PDCSAP_FLUX_ERR": lc.flux_err * 1e4,
                "QUALITY": lc.quality.astype(np.int32),
            },
            fits_p,
            header_cards={"TELESCOP": "TESS", "TICID": 77665544, "SECTOR": 4, "BJDREFI": 2457000},
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(repo_root / "src")
        proc = subprocess.run(
            [
                sys.executable,
                str(repo_root / "run_acdso.py"),
                "--task",
                "astro",
                "--file",
                str(fits_p),
                "--min-period",
                "1.5",
                "--max-period",
                "8.0",
                "--plots",
            ],
            cwd=str(tmp_path),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "[PROMOTED]" in proc.stdout
        report_jsons = list((tmp_path / "reports" / "runs").rglob("astro_results.json"))
        assert len(report_jsons) == 1
        data = json.loads(report_jsons[0].read_text(encoding="utf-8"))
        assert data["target_id"] == "TIC 77665544"
        assert data["promoted"] is True

    def test_top_level_acdso_lazy_exports(self) -> None:
        assert hasattr(acdso, "astro")
        assert acdso.LightCurveData is LightCurveData
        assert acdso.TransitVettingRunner is TransitVettingRunner
        assert acdso.VettingBlindingError is VettingBlindingError
        assert acdso.run_bls_and_vet is run_bls_and_vet
        assert acdso.run_injection_recovery_closure is run_injection_recovery_closure
        assert acdso.run_astro_cli is run_astro_cli
