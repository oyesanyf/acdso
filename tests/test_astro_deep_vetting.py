"""Tests for observatory-grade exoplanet deep-vetting checks in acdso.astro.deep_vetting
and their integration into acdso.swarm.agents.vet_transit_candidate_fail_closed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from acdso.astro.deep_vetting import (
    _eval_trapezoid_flux,
    _wcs_sky_to_pixel,
    analyze_ellipsoidal_and_secondary,
    analyze_tpf_difference_image,
    fit_trapezoid_morphology,
)
from acdso.astro.vetting import inject_trapezoid_transit
from acdso.swarm.agents import vet_transit_candidate_fail_closed


def _write_synthetic_tpf_fits(
    path: Path,
    *,
    time: np.ndarray,
    cube: np.ndarray,
    quality: np.ndarray,
    aperture: np.ndarray,
    sector: int = 1,
    ra_deg: float = 30.0,
    dec_deg: float = -40.0,
) -> Path:
    """Write a genuine SPOC-compatible 3-HDU FITS Target Pixel File (Primary + BINTABLE + IMAGE)."""
    ny, nx = aperture.shape
    n_rows = int(time.size)
    n_pix = ny * nx

    def _card(k: str, v: object) -> bytes:
        ku = k.upper().ljust(8)[:8]
        if isinstance(v, bool):
            val = ("T" if v else "F").rjust(20)
        elif isinstance(v, int):
            val = str(v).rjust(20)
        elif isinstance(v, float):
            val = f"{v:.10G}".rjust(20)
        else:
            val = f"'{v}'".ljust(20)
        return f"{ku}= {val}".ljust(80)[:80].encode("ascii")

    def _pad(b: bytes, fill: bytes) -> bytes:
        rem = len(b) % 2880
        return b if rem == 0 else b + fill * (2880 - rem)

    # HDU 0: Primary
    h0 = _pad(
        b"".join(
            [
                _card("SIMPLE", True),
                _card("BITPIX", 8),
                _card("NAXIS", 0),
                _card("EXTEND", True),
                _card("SECTOR", sector),
                b"END".ljust(80),
            ]
        ),
        b" ",
    )

    # HDU 1: TARGETTABLES BINTABLE (TIME >f8, QUALITY >i4, FLUX (n_pix)>f4)
    row_bytes = 8 + 4 + 4 * n_pix
    h1 = _pad(
        b"".join(
            [
                _card("XTENSION", "BINTABLE"),
                _card("BITPIX", 8),
                _card("NAXIS", 2),
                _card("NAXIS1", row_bytes),
                _card("NAXIS2", n_rows),
                _card("PCOUNT", 0),
                _card("GCOUNT", 1),
                _card("TFIELDS", 3),
                _card("TTYPE1", "TIME"),
                _card("TFORM1", "1D"),
                _card("TTYPE2", "QUALITY"),
                _card("TFORM2", "1J"),
                _card("TTYPE3", "FLUX"),
                _card("TFORM3", f"{n_pix}E"),
                _card("TDIM3", f"({nx},{ny})"),
                b"END".ljust(80),
            ]
        ),
        b" ",
    )
    row_dtype = np.dtype([("TIME", ">f8"), ("QUALITY", ">i4"), ("FLUX", ">f4", (ny, nx))])
    tbl = np.zeros(n_rows, dtype=row_dtype)
    tbl["TIME"] = time.astype(np.float64)
    tbl["QUALITY"] = quality.astype(np.int32)
    tbl["FLUX"] = cube.astype(np.float32)
    d1 = _pad(tbl.tobytes(), b"\x00")

    # HDU 2: APERTURE IMAGE with TAN WCS centered on pixel (nx/2, ny/2)
    h2 = _pad(
        b"".join(
            [
                _card("XTENSION", "IMAGE"),
                _card("BITPIX", 32),
                _card("NAXIS", 2),
                _card("NAXIS1", nx),
                _card("NAXIS2", ny),
                _card("PCOUNT", 0),
                _card("GCOUNT", 1),
                _card("CRVAL1", ra_deg),
                _card("CRVAL2", dec_deg),
                _card("CRPIX1", 0.5 * (nx + 1)),
                _card("CRPIX2", 0.5 * (ny + 1)),
                _card("CD1_1", -21.0 / 3600.0),
                _card("CD1_2", 0.0),
                _card("CD2_1", 0.0),
                _card("CD2_2", 21.0 / 3600.0),
                b"END".ljust(80),
            ]
        ),
        b" ",
    )
    d2 = _pad(aperture.astype(">i4").tobytes(), b"\x00")

    path.write_bytes(h0 + h1 + d1 + h2 + d2)
    return path


class TestDeepVettingPhysicsAndMorphology:
    """Verify V-vs-U trapezoid fit, companion radius, ellipsoidal/secondary, and TPF difference images."""

    def test_trapezoid_separates_u_shape_planet_from_grazing_v_shape_and_giant_eb(self):
        rng = np.random.default_rng(42)
        t = np.linspace(1325.0, 1352.0, 18000, dtype=np.float64)
        err = np.full_like(t, 250e-6)
        noise = rng.normal(0.0, 250e-6, size=t.size)

        # 1. Clean U-shaped sub-Neptune transit (ingress_frac=0.10, depth=2000 ppm, R*=1.0 Rsun -> Rp ~ 4.9 Re)
        f_u = inject_trapezoid_transit(
            t, np.ones_like(t), period=4.2, t0=1326.5, duration=0.14, depth=2000e-6, ingress_frac=0.10
        ) + noise
        res_u = fit_trapezoid_morphology(
            t, f_u, err, period_days=4.2, t0_btjd=1326.5, duration_days=0.14, depth_init=2000e-6, stellar_radius_rsun=1.0
        )
        assert res_u["converged"] is True
        assert res_u["morphology_class"] == "U_SHAPED_FLAT_BOTTOM"
        assert res_u["t23_over_t14"] > 0.65
        assert res_u["grazing_v_shape_flag"] is False
        assert res_u["giant_companion_eb_flag"] is False
        assert 4.0 < res_u["implied_rp_rearth"] < 5.6
        json.dumps(res_u, allow_nan=False)

        # 2. Grazing V-shaped giant eclipsing binary (ingress_frac=0.49, depth=80000 ppm, R*=1.5 Rsun -> Rp ~ 46 Re ~ 4.1 Rj)
        f_v = inject_trapezoid_transit(
            t, np.ones_like(t), period=4.2, t0=1326.5, duration=0.14, depth=80000e-6, ingress_frac=0.49
        ) + noise
        res_v = fit_trapezoid_morphology(
            t, f_v, err, period_days=4.2, t0_btjd=1326.5, duration_days=0.14, depth_init=60000e-6, stellar_radius_rsun=1.5
        )
        assert res_v["converged"] is True
        assert res_v["v_shape_metric"] >= 0.85
        assert res_v["grazing_v_shape_flag"] is True
        assert res_v["giant_companion_eb_flag"] is True
        assert res_v["implied_rp_rjup"] > 3.0

    def test_ellipsoidal_modulation_and_eccentric_secondary_eclipse_detection(self):
        rng = np.random.default_rng(7)
        t = np.linspace(1325.0, 1352.0, 12000, dtype=np.float64)
        err = np.full_like(t, 200e-6)
        period = 3.5
        t0 = 1326.0
        dur = 0.12

        # Signal with strong ellipsoidal modulation at P/2 (2000 ppm) + eccentric secondary at phase 0.32 (1500 ppm)
        phase = (t - t0) / period
        ellip_wave = 2000e-6 * np.cos(4.0 * math.pi * phase)
        flux = np.ones_like(t) + ellip_wave + rng.normal(0.0, 200e-6, size=t.size)
        flux = inject_trapezoid_transit(t, flux, period=period, t0=t0, duration=dur, depth=4000e-6, ingress_frac=0.15)
        flux = inject_trapezoid_transit(
            t, flux, period=period, t0=t0 + 0.32 * period, duration=dur, depth=1500e-6, ingress_frac=0.15
        )
        res = analyze_ellipsoidal_and_secondary(
            t, flux, err, period_days=period, t0_btjd=t0, duration_days=dur, primary_depth=4000e-6
        )
        assert res["sinusoidal_ellipsoidal_flag"] is True
        assert res["harmonic_amp_halfP_ppm"] > 1500.0
        assert res["eccentric_secondary_flag"] is True
        assert abs(res["full_phase_secondary_phase"] - 0.32) < 0.03
        assert res["full_phase_secondary_snr"] > 10.0

    def test_tpf_difference_image_separates_on_target_planet_from_offset_neb(self, tmp_path: Path):
        ny, nx = 9, 9
        yy, xx = np.mgrid[0:ny, 0:nx]
        t = np.linspace(1325.0, 1352.0, 1500, dtype=np.float64)
        qual = np.zeros(t.size, dtype=np.int32)
        ap = np.zeros((ny, nx), dtype=np.int32)
        ap[3:6, 3:6] = 3  # optimal aperture centered on target at (4, 4)

        period, t0, dur = 4.0, 1326.0, 0.16
        rel = (t - t0) / period
        in_tr = np.abs(rel - np.floor(rel + 0.5)) * period <= (0.5 * dur)

        # Target PSF centered at (4, 4) + fainter neighbor PSF at (6, 4) (2 pixels = 42" away)
        psf_target = 10000.0 * np.exp(-0.5 * ((xx - 4.0) ** 2 + (yy - 4.0) ** 2) / 0.85**2)
        psf_neighbor = 2500.0 * np.exp(-0.5 * ((xx - 6.0) ** 2 + (yy - 4.0) ** 2) / 0.85**2)

        # Case A: True on-target transit (target dims by 5%)
        cube_on = np.broadcast_to(psf_target + psf_neighbor, (t.size, ny, nx)).copy()
        cube_on[in_tr] -= 0.05 * psf_target
        tpf_on = _write_synthetic_tpf_fits(
            tmp_path / "on_target_tp.fits", time=t, cube=cube_on, quality=qual, aperture=ap
        )
        res_on = analyze_tpf_difference_image(
            tpf_on, period_days=period, t0_btjd=t0, duration_days=dur, target_ra_deg=30.0, target_dec_deg=-40.0
        )
        assert res_on["valid"] is True
        assert res_on["offset_pix"] < 0.35
        assert res_on["off_target_centroid_flag"] is False

        # Case B: Nearby eclipsing binary at (6, 4) dims by 20% while target is constant!
        cube_neb = np.broadcast_to(psf_target + psf_neighbor, (t.size, ny, nx)).copy()
        cube_neb[in_tr] -= 0.20 * psf_neighbor
        tpf_neb = _write_synthetic_tpf_fits(
            tmp_path / "neb_offset_tp.fits", time=t, cube=cube_neb, quality=qual, aperture=ap
        )
        # Neighbor sky coordinate 2 pixels in +x (~ -42" in RA / cos(dec))
        neb_ra = 30.0 - (2.0 * 21.0 / 3600.0) / math.cos(math.radians(-40.0))
        res_neb = analyze_tpf_difference_image(
            tpf_neb,
            period_days=period,
            t0_btjd=t0,
            duration_days=dur,
            target_ra_deg=30.0,
            target_dec_deg=-40.0,
            nearby_stars=[{"source_id": "GAIA_NEB_1", "ra_deg": neb_ra, "dec_deg": -40.0, "sep_arcsec": 42.0, "delta_gmag": 1.5}],
        )
        assert res_neb["valid"] is True
        assert res_neb["offset_pix"] > 1.0
        assert res_neb["offset_arcsec"] > 20.0
        assert res_neb["off_target_centroid_flag"] is True
        assert res_neb["closest_neb_match"] is not None
        assert res_neb["closest_neb_match"]["source_id"] == "GAIA_NEB_1"

    def test_wcs_tan_projection_roundtrip_center_pixel(self):
        hdr = {
            "CRVAL1": 120.0,
            "CRVAL2": -30.0,
            "CRPIX1": 6.0,
            "CRPIX2": 6.0,
            "CD1_1": -21.0 / 3600.0,
            "CD1_2": 0.0,
            "CD2_1": 0.0,
            "CD2_2": 21.0 / 3600.0,
        }
        px = _wcs_sky_to_pixel(120.0, -30.0, hdr)
        assert px is not None
        assert math.isclose(px[0], 5.0, abs_tol=1e-6)
        assert math.isclose(px[1], 5.0, abs_tol=1e-6)

    def test_swarm_fail_closed_vetter_enforces_new_deep_vetting_checks(self):
        base_pkt = {
            "period_days": 4.2,
            "duration_days": 0.14,
            "depth_ppm": 2500.0,
            "snr": 12.0,
            "sde": 9.5,
            "n_transits": 7,
            "odd_even_sigma": 0.8,
            "secondary_snr": 1.1,
            "centroid_sigma": 0.9,
            "v_shape_ratio": 0.3,
            "implied_rp_rjup": 0.45,
            "gate2_injection_passed": True,
            "external_catalog_status": "CLEAN_NO_MATCH",
        }
        assert vet_transit_candidate_fail_closed(base_pkt)["promoted"] is True

        # Reject giant EB companion (Rp > 2.2 Rjup)
        r_giant = vet_transit_candidate_fail_closed({**base_pkt, "implied_rp_rjup": 3.4, "giant_companion_eb_flag": True})
        assert r_giant["promoted"] is False
        assert any("giant_companion" in r for r in r_giant["failure_reasons"])

        # Reject off-target TPF difference-image centroid (NEB)
        r_tpf = vet_transit_candidate_fail_closed({**base_pkt, "tpf_off_target_centroid_flag": True})
        assert r_tpf["promoted"] is False
        assert any("tpf_difference_image" in r for r in r_tpf["failure_reasons"])

        # Reject failed Gate 2 injection-recovery closure
        r_g2 = vet_transit_candidate_fail_closed({**base_pkt, "gate2_injection_passed": False})
        assert r_g2["promoted"] is False
        assert any("injection_recovery" in r for r in r_g2["failure_reasons"])

        # Reject known catalog eclipsing binary
        r_eb = vet_transit_candidate_fail_closed({**base_pkt, "external_catalog_status": "KNOWN_EB_OR_FP"})
        assert r_eb["promoted"] is False
        assert any("known_catalog_eb_or_fp" in r for r in r_eb["failure_reasons"])


class TestTurboDwarfPlanetHunter:
    """Tests for bright dwarf pre-filtering, Sectors 65-95 directives, concurrent workers, and superseding demotion."""

    def test_dwarf_filter_rejects_red_giants_crowded_and_known_hosts_and_ranks_dwarfs_first(self):
        from acdso.swarm.agents import filter_and_rank_dwarf_tic_rows

        rows = [
            {"ID": 278831202, "Tmag": 9.01, "rad": 20.99, "contratio": 0.01},  # Red giant -> REJECT
            {"ID": 100000001, "Tmag": 13.50, "rad": 0.45, "contratio": 0.01},  # Too faint -> REJECT
            {"ID": 100000002, "Tmag": 9.50, "rad": 0.80, "contratio": 0.92},   # Too blended -> REJECT
            {"ID": 307210830, "Tmag": 9.40, "rad": 0.31, "contratio": 0.01},   # Known planet host -> REJECT
            {"ID": 200000001, "Tmag": 11.20, "rad": 1.40, "contratio": 0.05},  # F-dwarf -> KEEP (#2)
            {"ID": 200000002, "Tmag": 9.80, "rad": 0.42, "contratio": 0.02},   # Bright M-dwarf -> KEEP (#1)
            {"ID": 200000003, "Tmag": 10.50, "rad": None, "contratio": 0.03},  # Unknown radius -> KEEP (#3)
        ]
        ranked = filter_and_rank_dwarf_tic_rows(
            rows,
            max_tmag=12.0,
            max_rstar_rsun=2.0,
            max_contratio=0.5,
            exclude_tics={307210830},
        )
        ids = [r["tic_id"] for r in ranked]
        assert ids == [200000002, 200000001, 200000003]

    def test_focus_sector_directive_updates_window_purges_old_queue_and_runs_concurrent_workers(
        self, tmp_path: Path
    ):
        from acdso.swarm.agents import AstroHunterAgent, AstroVetterAgent, SwarmAgentConfig
        from acdso.swarm.blackboard import SwarmBlackboard

        bb = SwarmBlackboard(tmp_path / "swarm.sqlite3")
        try:
            bb.set_kv("astro_benchmarks_seeded", True)
            # Stale low-priority Sector 1 & 2 targets plus a high-priority user target
            bb.enqueue_astro_target(tic_id=111, target_name="Old S1", sector=1, priority=140)
            bb.enqueue_astro_target(tic_id=222, target_name="Old S2", sector=2, priority=140)
            bb.enqueue_astro_target(tic_id=333, target_name="Pinned User Star", sector=1, priority=950)

            # Create 4 real synthetic transit lightcurves for concurrent worker verification
            rng = np.random.default_rng(123)
            t = np.linspace(1325.0, 1352.0, 4000, dtype=np.float64)
            csv_paths = []
            for idx in range(4):
                p = 2.5 + 0.4 * idx
                f = inject_trapezoid_transit(
                    t,
                    np.ones_like(t),
                    period=p,
                    t0=1326.0,
                    duration=0.10,
                    depth=2500e-6,
                    ingress_frac=0.15,
                ) + rng.normal(0.0, 150e-6, size=t.size)
                c = rng.normal(0.0, 0.01, size=t.size)
                csv_p = tmp_path / f"dwarf_{idx}.csv"
                lines = ["time,flux,centroid"] + [
                    f"{t[k]:.6f},{f[k]:.6f},{c[k]:.6f}" for k in range(0, t.size, 4)
                ]
                csv_p.write_text("\n".join(lines), encoding="utf-8")
                csv_paths.append(csv_p)
                bb.enqueue_astro_target(
                    tic_id=900001 + idx,
                    target_name=f"Dwarf-{idx}",
                    sector=65 + idx,
                    priority=800 + idx,
                    raw_fits_path=str(csv_p),
                )

            cfg = SwarmAgentConfig(
                local_root=tmp_path,
                repo_root=tmp_path,
                allow_remote_astro=False,
                auto_publish_reports=False,
            )
            hunter = AstroHunterAgent(bb, None, cfg)
            vetter = AstroVetterAgent(bb, None, cfg)

            directives = [
                {
                    "directive": "focus_sector",
                    "payload": {
                        "sector_min": 65,
                        "sector_max": 95,
                        "tmag_max": 12.0,
                        "max_rstar_rsun": 2.0,
                        "skip_known_planets": True,
                        "astro_batch": 4,
                        "astro_workers": 4,
                        "clear_old_queued": True,
                    },
                }
            ]
            hunt_out = hunter.step(directives)
            assert bb.get_kv("focus_sector_min") == 65
            assert bb.get_kv("focus_sector_max") == 95
            assert bb.get_kv("focus_max_rstar_rsun") == 2.0
            assert bb.get_kv("astro_batch_size") == 4
            assert bb.get_kv("astro_workers") == 4
            assert hunt_out["batch_size"] == 4
            assert hunt_out["workers"] == 4
            # Pinned user star (333) had no local file & remote disabled (deferred), while 3 dwarfs dispatched
            assert hunt_out["items_processed"] >= 3

            # Drain and vet concurrently via AstroVetterAgent
            vet_out = vetter.step([])
            assert vet_out["items_processed"] == hunt_out["items_processed"]
        finally:
            bb.close()

    def test_demote_superseded_tic_demotes_stale_pre_upgrade_false_positive(self, tmp_path: Path):
        from acdso.swarm.blackboard import SwarmBlackboard

        bb = SwarmBlackboard(tmp_path / "demote.sqlite3")
        try:
            old_id = bb.record_planet_candidate(
                {
                    "tic_id": 147131328,
                    "target_name": "TIC 147131328",
                    "sector": 1,
                    "period_days": 4.1911,
                    "depth_ppm": 4471.0,
                    "snr": 8.92,
                    "gate0_pass": True,
                    "gate1_pass": True,
                    "gate2_pass": True,
                    "promoted": True,
                    "novelty_status": "NOVEL_CANDIDATE",
                }
            )
            new_id = bb.record_planet_candidate(
                {
                    "tic_id": 147131328,
                    "target_name": "TIC 147131328",
                    "sector": 1,
                    "period_days": 4.1911,
                    "depth_ppm": 4471.0,
                    "snr": 8.92,
                    "gate0_pass": True,
                    "gate1_pass": False,
                    "gate2_pass": False,
                    "promoted": False,
                    "novelty_status": "FALSE_POSITIVE_NEB",
                }
            )
            demoted = bb.demote_superseded_tic(
                147131328,
                keep_candidate_id=new_id,
                novelty_status="FALSE_POSITIVE_NEB",
                reason="Gaia DR3 6578740224923049856 NEB under 5.84 sigma TPF centroid",
            )
            assert demoted == 1
            promoted_rows = bb.list_planet_candidates(promoted_only=True)
            assert all(int(r["id"]) != old_id for r in promoted_rows)
        finally:
            bb.close()

    def test_astro_hunter_worker_timeout_never_hangs_and_requeues_for_retry(self, tmp_path: Path):
        import threading
        import time

        from acdso.swarm.agents import AstroHunterAgent, SwarmAgentConfig
        from acdso.swarm.blackboard import SwarmBlackboard

        bb = SwarmBlackboard(tmp_path / "timeout_test.sqlite3")
        release = threading.Event()
        try:
            bb.set_kv("astro_benchmarks_seeded", True)
            bb.enqueue_astro_target(tic_id=700001, target_name="TIC 700001", sector=72, priority=200)
            bb.enqueue_astro_target(tic_id=700002, target_name="TIC 700002", sector=72, priority=190)

            cfg = SwarmAgentConfig(
                local_root=tmp_path,
                repo_root=tmp_path,
                allow_remote_astro=False,
                auto_publish_reports=False,
                max_astro_batch=2,
                astro_workers=2,
                astro_target_timeout_sec=0.35,
            )
            hunter = AstroHunterAgent(bb, None, cfg)

            def _fake_process(tgt):
                tid = int(tgt["tic_id"])
                if tid == 700001:
                    release.wait(timeout=10.0)
                    return {"tic_id": tid, "status": "late_finish"}
                bb.complete_astro_target(int(tgt["id"]), status="completed")
                return {"tic_id": tid, "status": "candidate_dispatched"}

            hunter._process_target = _fake_process  # type: ignore[method-assign]
            t0 = time.monotonic()
            out = hunter.step([])
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0, f"AstroHunterAgent.step hung for {elapsed:.2f}s despite 0.35s timeout"

            by_tic = {int(o["tic_id"]): o["status"] for o in out["outcomes"]}
            assert by_tic[700002] == "candidate_dispatched"
            assert by_tic[700001] == "worker_timeout"
            assert bb.count_astro_queue("claimed") == 0
            assert bb.count_astro_queue("retry") == 1
        finally:
            release.set()
            bb.close()

    def test_replenish_queue_never_falls_back_to_known_tois_when_skip_known_enabled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from acdso.astro import io as astro_io
        from acdso.swarm import agents as swarm_agents
        from acdso.swarm.blackboard import SwarmBlackboard

        bb = SwarmBlackboard(tmp_path / "skip_toi.sqlite3")
        try:
            bb.set_kv("astro_benchmarks_seeded", True)
            bb.set_kv("focus_sector_min", 72)
            bb.set_kv("focus_sector_max", 95)
            bb.set_kv("focus_skip_known_planets", True)

            monkeypatch.setattr(astro_io, "_mast_invoke", lambda *_a, **_kw: {"data": []})
            tap_called = {"count": 0}

            def _fail_if_tap_called(*_a, **_kw):
                tap_called["count"] += 1
                return [{"tid": 65212867, "toi": "1007.01", "st_tmag": 8.88, "pl_orbper": 7.0}]

            monkeypatch.setattr(swarm_agents, "query_nasa_exoplanet_tap", _fail_if_tap_called)

            # Force astroquery fallback to return empty too
            orig_import = swarm_agents.importlib.import_module

            def _patched_import(name: str, package=None):
                if name == "astroquery.mast":
                    raise ImportError("simulated unavailable astroquery")
                return orig_import(name, package)

            monkeypatch.setattr(swarm_agents.importlib, "import_module", _patched_import)

            cfg = swarm_agents.SwarmAgentConfig(
                local_root=tmp_path,
                repo_root=tmp_path,
                allow_remote_astro=True,
                auto_publish_reports=False,
            )
            hunter = swarm_agents.AstroHunterAgent(bb, None, cfg)
            rep = hunter.replenish_queue(min_queued=8)
            assert rep["replenished"] == 0
            assert rep["source"] == "none_skip_known_enforced"
            assert tap_called["count"] == 0
            assert bb.count_astro_queue("queued") == 0
        finally:
            bb.close()

    def test_purge_queued_astro_targets_removes_known_tois_preserving_unvetted_and_pinned(self, tmp_path: Path):
        from acdso.swarm.blackboard import SwarmBlackboard

        bb = SwarmBlackboard(tmp_path / "purge_toi.sqlite3")
        try:
            bb.enqueue_astro_target(tic_id=65212867, target_name="TOI-1007.01", sector=71, priority=110)
            bb.enqueue_astro_target(tic_id=12345678, target_name="TIC 12345678", sector=72, priority=180)
            bb.enqueue_astro_target(tic_id=99999999, target_name="TOI-700", sector=1, priority=900)
            removed = bb.purge_queued_astro_targets(purge_known_toi_names=True)
            assert removed == 1
            assert bb.count_astro_queue("queued") == 2
        finally:
            bb.close()

    def test_nanmean_cube_safe_no_runtime_warning_on_all_nan_pixels(self):
        import warnings

        from acdso.astro.deep_vetting import _nanmean_cube_safe

        cube = np.array(
            [
                [[np.nan, 1.0], [2.0, np.nan]],
                [[np.nan, 3.0], [4.0, np.nan]],
            ],
            dtype=np.float64,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = _nanmean_cube_safe(cube)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        assert np.isnan(res[0, 0]) and np.isnan(res[1, 1])
        assert res[0, 1] == pytest.approx(2.0)
        assert res[1, 0] == pytest.approx(3.0)

    def test_coordinator_track_timeout_recovers_cleanly(self, tmp_path: Path):
        import threading
        import time

        from acdso.swarm.agents import SwarmAgentConfig
        from acdso.swarm.blackboard import SwarmBlackboard
        from acdso.swarm.coordinator import SwarmConfig, SwarmCoordinator

        bb = SwarmBlackboard(tmp_path / "coord_timeout.sqlite3")
        release = threading.Event()
        try:
            cfg = SwarmConfig(
                local_root=tmp_path,
                repo_root=tmp_path,
                tracks=("astro", "sentinel"),
                track_timeout_sec=0.35,
                keep_awake=False,
                auto_git_commit=False,
                auto_git_push=False,
                agent_config=SwarmAgentConfig(
                    local_root=tmp_path,
                    repo_root=tmp_path,
                    allow_remote_astro=False,
                    allow_remote_minerva=False,
                    allow_remote_arxiv=False,
                    allow_ollama=False,
                    auto_publish_reports=False,
                ),
            )
            coord = SwarmCoordinator(cfg, blackboard=bb)
            coord.astro_hunter.run_cycle = lambda: (release.wait(timeout=10.0) or {"items_processed": 0})  # type: ignore[method-assign]
            t0 = time.monotonic()
            res = coord.run_once(tracks=("astro", "sentinel"))
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0
            assert res["results"]["astro"]["status"] == "timeout"
            assert res["results"]["sentinel"]["status"] == "ok"
        finally:
            release.set()
            bb.close()

    def test_individual_transit_robustness_flags_single_event_outlier_and_passes_real_planet(self):
        from acdso.astro.deep_vetting import analyze_individual_transit_robustness

        rng = np.random.default_rng(77)
        t = np.linspace(1690.0, 1790.0, 15000, dtype=np.float64)
        period = 18.0
        t0 = 1697.0
        dur = 0.15
        err = np.full_like(t, 300e-6)

        # Case A: Genuine uniform 1000 ppm planet across 5 transits -> must PASS
        f_real = inject_trapezoid_transit(
            t, np.ones_like(t), period=period, t0=t0, duration=dur, depth=1000e-6, ingress_frac=0.15
        ) + rng.normal(0.0, 300e-6, size=t.size)
        res_real = analyze_individual_transit_robustness(
            t, f_real, err, period_days=period, t0_btjd=t0, duration_days=dur
        )
        assert res_real["n_epochs"] >= 5
        assert res_real["single_transit_dominance_flag"] is False
        assert res_real["momentum_dump_artifact_flag"] is False
        assert res_real["leave_one_out_snr"] > 10.0

        # Case B: Single huge outlier dip at epoch 3 (TIC 232541676-style glitch) -> must FLAG
        f_glitch = 1.0 + rng.normal(0.0, 300e-6, size=t.size)
        tc_outlier = t0 + 2 * period
        f_glitch[np.abs(t - tc_outlier) <= 0.5 * dur] -= 1500e-6
        res_glitch = analyze_individual_transit_robustness(
            t, f_glitch, err, period_days=period, t0_btjd=t0, duration_days=dur
        )
        assert res_glitch["single_transit_dominance_flag"] is True

        # Case C: Dips coincident with spacecraft momentum dumps -> must FLAG
        f_md = 1.0 + rng.normal(0.0, 300e-6, size=t.size)
        md_times = np.array([t0 + 0.05, t0 + period + 0.04, t0 + 2 * period - 0.06], dtype=np.float64)
        for tc_m in (t0, t0 + period, t0 + 2 * period):
            f_md[np.abs(t - tc_m) <= 0.5 * dur] -= 600e-6
        res_md = analyze_individual_transit_robustness(
            t, f_md, err, period_days=period, t0_btjd=t0, duration_days=dur, momentum_dump_times=md_times
        )
        assert res_md["momentum_dump_artifact_flag"] is True

    def test_fail_closed_vetter_rejects_single_event_md_and_non_persistent_oos_flags(self):
        base_pkt = {
            "period_days": 18.17,
            "duration_days": 0.15,
            "depth_ppm": 250.0,
            "snr": 10.8,
            "sde": 8.4,
            "n_transits": 5,
            "odd_even_sigma": 0.1,
            "secondary_snr": 1.2,
            "centroid_sigma": 0.9,
            "v_shape_ratio": 0.4,
            "implied_rp_rjup": 0.22,
            "gate2_injection_passed": True,
        }
        assert vet_transit_candidate_fail_closed(base_pkt)["promoted"] is True

        for flag_key, expected_tag in (
            ("single_transit_dominance_flag", "gate1:single_transit_outlier_dominance"),
            ("momentum_dump_artifact_flag", "gate1:momentum_dump_coincident_artifact"),
            ("non_persistent_oos_flag", "gate1:non_persistent_out_of_sample_sectors"),
        ):
            pkt = {**base_pkt, flag_key: True}
            verdict = vet_transit_candidate_fail_closed(pkt)
            assert verdict["promoted"] is False
            assert verdict["gate1_pass"] is False
            assert expected_tag in verdict["failure_reasons"]

    def test_console_progress_emits_live_status_to_stderr(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
        from acdso.swarm.agents import AstroVetterAgent, SwarmAgentConfig
        from acdso.swarm.blackboard import SwarmBlackboard

        bb = SwarmBlackboard(tmp_path / "console_test.sqlite3")
        try:
            cfg = SwarmAgentConfig(
                local_root=tmp_path,
                repo_root=tmp_path,
                allow_remote_astro=False,
                auto_publish_reports=False,
                console_progress=True,
            )
            vetter = AstroVetterAgent(bb, None, cfg)
            vetter.step(
                [
                    {
                        "directive": "vet_packet",
                        "payload": {
                            "tic_id": 232541676,
                            "target_name": "TIC 232541676",
                            "sector": 14,
                            "period_days": 18.17,
                            "duration_days": 0.15,
                            "depth_ppm": 170.1,
                            "snr": 10.75,
                            "sde": 8.38,
                            "n_transits": 5,
                            "odd_even_sigma": 0.04,
                            "secondary_snr": 3.49,
                            "centroid_sigma": 0.99,
                            "single_transit_dominance_flag": True,
                        },
                    }
                ]
            )
            captured = capsys.readouterr()
            assert "[VET] TIC 232541676" in captured.err
            assert "REJECTED" in captured.err
            assert "single_transit_outlier_dominance" in captured.err
        finally:
            bb.close()
