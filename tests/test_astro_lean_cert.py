"""Tests for Lean 4 exoplanet formal certifier, Zero-Touch provisioner, and WebUI button feedback."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict

import pytest

from acdso.formal.astro_cert import (
    ASTRO_THEOREM_MANIFEST,
    evaluate_astro_spec_mirror,
    merge_fleet_verdict_formal,
    packet_to_lean_spec,
    undiluted_depth_ppm_exact,
    verify_astro_candidate_lean,
)
from acdso.formal.lean_provisioner import (
    compute_astro_lean_source_sha256,
    detect_lean_astro_certifier,
    ensure_astro_certifier_binary,
    is_os_policy_block_error,
    provision_lean_toolchain,
    read_pinned_lean_toolchain,
)
from acdso.swarm.agents import vet_transit_candidate_fail_closed

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _valid_planet_packet(**overrides: Any) -> Dict[str, Any]:
    pkt: Dict[str, Any] = {
        "tic_id": 150428135,
        "target_name": "TOI-700 d",
        "period_days": 9.977,
        "duration_days": 0.134,
        "depth_ppm": 640.0,
        "dilution_factor": 1.02,
        "snr": 15.2,
        "sde": 11.4,
        "n_transits": 5,
        "odd_even_sigma": 0.42,
        "secondary_snr": 0.85,
        "secondary_depth_ppm": 45.0,
        "eccentric_secondary_flag": False,
        "grazing_v_shape_flag": False,
        "v_shape_ratio": 0.28,
        "giant_companion_eb_flag": False,
        "implied_rp_rjup": 0.11,
        "stellar_radius_rsun": 0.42,
        "gaia_ruwe": 1.04,
        "duration_ratio_to_circular_max": 0.92,
        "sinusoidal_ellipsoidal_flag": False,
        "single_sector_non_persistent": False,
        "single_transit_dominance_flag": False,
        "momentum_dump_artifact_flag": False,
        "non_persistent_oos_flag": False,
        "external_catalog_status": "CLEAN_NO_MATCH",
        "centroid_sigma": 0.35,
        "tpf_off_target_centroid_flag": False,
        "tpf_centroid_sigma": 0.62,
        "deep_vetting_enabled": True,
        "gate2_injection_passed": True,
    }
    pkt.update(overrides)
    return pkt


def test_lean_astro_sources_exist_and_are_zero_sorry_zero_mathlib() -> None:
    astro_lean = LEAN_DIR / "AcdsoFormal" / "Astro.lean"
    cert_main = LEAN_DIR / "AcdsoFormal" / "AstroCertMain.lean"
    axiom_audit = LEAN_DIR / "AcdsoFormal" / "AxiomAudit.lean"
    lakefile = LEAN_DIR / "lakefile.lean"

    assert astro_lean.is_file()
    assert cert_main.is_file()
    assert axiom_audit.is_file()

    for path in (astro_lean, cert_main):
        src = path.read_text(encoding="utf-8")
        # Strip line comments before checking forbidden tokens
        code_only = "\n".join(ln.split("--", 1)[0] for ln in src.splitlines())
        for bad in ("sorry", "admit", "sorryAx", "native_decide", "unsafe", "import Mathlib"):
            assert not re.search(rf"\b{re.escape(bad)}\b", code_only), f"Forbidden token {bad} in {path.name}"

    audit_txt = axiom_audit.read_text(encoding="utf-8")
    assert "import AcdsoFormal.Astro" in audit_txt
    for thm in ASTRO_THEOREM_MANIFEST:
        assert f"#print axioms {thm}" in audit_txt

    lake_txt = lakefile.read_text(encoding="utf-8")
    assert "lean_exe acdso_astro_cert" in lake_txt
    assert "AcdsoFormal.AstroCertMain" in lake_txt


def test_dilution_monotonicity_and_fleet_merge_lattice_properties() -> None:
    for d in (0, 50, 640, 15_000, 50_000):
        for dil in (500, 1000, 1025, 1500, 2500):
            assert undiluted_depth_ppm_exact(d, dil) >= d

    verdicts = ("unknown", "promoted", "refuted")
    for a in verdicts:
        assert merge_fleet_verdict_formal(a, a) == a
        assert merge_fleet_verdict_formal("refuted", a) == "refuted"
        assert merge_fleet_verdict_formal(a, "refuted") == "refuted"
        for b in verdicts:
            assert merge_fleet_verdict_formal(a, b) == merge_fleet_verdict_formal(b, a)
            for c in verdicts:
                assert merge_fleet_verdict_formal(
                    merge_fleet_verdict_formal(a, b), c
                ) == merge_fleet_verdict_formal(a, merge_fleet_verdict_formal(b, c))


def test_packet_to_lean_spec_converts_nan_inf_to_none_fail_closed() -> None:
    pkt = _valid_planet_packet(
        odd_even_sigma=float("nan"),
        centroid_sigma=float("inf"),
        tpf_centroid_sigma=float("-inf"),
    )
    spec = packet_to_lean_spec(pkt)
    assert spec["odd_even_msigma"] is None
    assert spec["centroid_msigma"] is None
    assert spec["tpf_centroid_msigma"] is None

    res = evaluate_astro_spec_mirror(spec)
    assert res["promoted"] is False
    assert "gate1:odd_even_depth_mismatch" in res["failure_reasons"]
    assert "gate2:centroid_vetting_missing" in res["failure_reasons"]
    assert "gate2:tpf_difference_image_missing" in res["failure_reasons"]


@pytest.mark.parametrize(
    ("case_name", "overrides", "expected_promoted", "expected_reason"),
    [
        ("clean_toi700_planet", {}, True, None),
        ("tic321545682_depth_104433ppm", {"depth_ppm": 104433.0}, False, "gate0:depth_outside_planetary_bounds"),
        ("tic379163992_missing_tpf", {"tpf_centroid_sigma": None}, False, "gate2:tpf_difference_image_missing"),
        ("tic379163992_off_target_tpf_11p73s", {"tpf_centroid_sigma": 11.73}, False, "gate2:tpf_difference_image_off_target_neb"),
        ("missing_gate2_under_deep_vet", {"gate2_injection_passed": None}, False, "gate2:injection_recovery_missing"),
        ("giant_companion_subgiant_quadratic", {"depth_ppm": 15000.0, "stellar_radius_rsun": 2.0, "implied_rp_rjup": None}, False, "gate1:giant_companion_radius_gt_2.2_rjup"),
        ("deep_transit_unverified_radius", {"depth_ppm": 35000.0, "stellar_radius_rsun": None}, False, "gate1:deep_transit_unverified_stellar_radius"),
        ("high_gaia_ruwe_binary", {"gaia_ruwe": 2.85}, False, "gate1:gaia_ruwe_astrometric_binary"),
        ("known_catalog_eb", {"external_catalog_status": "KNOWN_EB_OR_FP"}, False, "gate1:known_catalog_eb_or_fp"),
        ("unphysical_kepler_duration_ratio", {"duration_ratio_to_circular_max": 3.1}, False, "gate1:unphysical_kepler_duration_ratio"),
    ],
)
def test_vetter_and_lean_formal_certifier_cases(
    case_name: str,
    overrides: Dict[str, Any],
    expected_promoted: bool,
    expected_reason: str | None,
) -> None:
    pkt = _valid_planet_packet(**overrides)
    verdict = vet_transit_candidate_fail_closed(pkt)
    assert verdict["promoted"] is expected_promoted, f"{case_name}: {verdict}"
    cert = verdict.get("lean_formal_certificate")
    assert isinstance(cert, dict)
    assert cert["promoted"] is expected_promoted
    assert cert["dual_engine_agrees"] is True
    assert cert["verification_mode"] in ("lean4_compiled_binary", "python_mirror_fallback")
    if expected_reason is not None:
        assert expected_reason in verdict["failure_reasons"]
        assert expected_reason in cert["failure_reasons"]


def test_compiled_lean_binary_when_available_on_host() -> None:
    """When lake/acdso_astro_cert is available (e.g., Linux CI & non-WDAC hosts), verify live binary execution."""
    info = detect_lean_astro_certifier(LEAN_DIR)
    if not info["binary_available"] and info["lake_available"] and not info["blocked_by_os_policy"]:
        built = ensure_astro_certifier_binary(
            lean_dir=LEAN_DIR,
            auto_provision=False,
            run_axiom_audit=True,
            quiet=True,
        )
        if built.get("blocked_by_os_policy"):
            pytest.skip("OS Application Control blocked lake.exe on this host (WinError 4551).")
        info = detect_lean_astro_certifier(LEAN_DIR)

    if not info["binary_available"] or info["blocked_by_os_policy"]:
        pytest.skip("Compiled acdso_astro_cert binary not available or blocked by OS policy on this host.")

    ok_cert = verify_astro_candidate_lean(_valid_planet_packet(), lean_dir=LEAN_DIR, allow_fallback=False)
    assert ok_cert["ok"] is True
    assert ok_cert["verification_mode"] == "lean4_compiled_binary"
    assert ok_cert["lean_certified"] is True
    assert ok_cert["dual_engine_agrees"] is True
    assert ok_cert["promoted"] is True

    fp_cert = verify_astro_candidate_lean(
        _valid_planet_packet(depth_ppm=104433.0),
        lean_dir=LEAN_DIR,
        allow_fallback=False,
    )
    assert fp_cert["verification_mode"] == "lean4_compiled_binary"
    assert fp_cert["promoted"] is False
    assert "gate0:depth_outside_planetary_bounds" in fp_cert["failure_reasons"]


def test_provisioner_detects_policy_block_and_enforces_no_modify_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert is_os_policy_block_error("An Application Control policy has blocked this file. (os error 4551)") is True
    assert is_os_policy_block_error(OSError(13, "Application Control policy blocked")) is True
    assert is_os_policy_block_error("normal error") is False
    assert read_pinned_lean_toolchain(LEAN_DIR).startswith("leanprover/lean4:")
    assert len(compute_astro_lean_source_sha256(LEAN_DIR)) == 64

    # Verify ACDSO_SKIP_LEAN_PROVISION skips downloading cleanly
    monkeypatch.setenv("ACDSO_SKIP_LEAN_PROVISION", "1")
    skipped = provision_lean_toolchain(lean_dir=LEAN_DIR, elan_home=tmp_path / "elan", allow_download=True)
    assert skipped["action"] == "skipped_by_env"

    # Verify --no-modify-path is strictly present in provisioner source (Zero-Touch PATH invariant)
    prov_src = (REPO_ROOT / "src" / "acdso" / "formal" / "lean_provisioner.py").read_text(encoding="utf-8")
    assert "--no-modify-path" in prov_src
    assert "HKCU" not in prov_src.replace("(`HKCU`/`HKLM`)", "")
    assert "setx" not in prov_src.lower()


def test_webui_lean_status_endpoint_and_button_feedback_assets(tmp_path: Path) -> None:
    from acdso.webui.app import create_app

    app = create_app()
    client = app.test_client()

    # /api/swarm/status exposes lean_astro_certifier diagnostics
    r = client.get(f"/api/swarm/status?local_root={tmp_path / 'swarm'}")
    assert r.status_code == 200
    data = r.get_json()
    assert data["ok"] is True
    assert isinstance(data.get("lean_astro_certifier"), dict)
    assert "pinned_toolchain" in data["lean_astro_certifier"]

    # /api/cli/entrypoints includes provision_lean_toolchain.py
    ep_r = client.get("/api/cli/entrypoints")
    assert ep_r.status_code == 200
    ep_ids = [e["id"] for e in ep_r.get_json()["entrypoints"]]
    assert "scripts/provision_lean_toolchain.py" in ep_ids

    # Static WebUI assets include universal button tactile states, toast stack, and Lean 4 controls
    html = (REPO_ROOT / "src" / "acdso" / "webui" / "templates" / "index.html").read_text(encoding="utf-8")
    css = (REPO_ROOT / "src" / "acdso" / "webui" / "static" / "workbench.css").read_text(encoding="utf-8")
    wb_js = (REPO_ROOT / "src" / "acdso" / "webui" / "static" / "workbench.js").read_text(encoding="utf-8")
    cp_js = (REPO_ROOT / "src" / "acdso" / "webui" / "static" / "cli_parity.js").read_text(encoding="utf-8")

    assert 'id="acdsoToastRegion"' in html
    assert 'popover="manual"' in html
    assert 'id="swarmProvisionLeanBtn"' in html
    assert 'id="swarmCheckLeanBtn"' in html
    assert "button:active:not(:disabled)" in css
    assert ".acdso-toast" in css
    assert "transition-behavior: allow-discrete;" in css
    assert "ACDSOFeedback" in wb_js
    assert "btn-pressed-ripple" in wb_js
    assert "runBtnAction" in cp_js
    assert "preset-selected" in cp_js


def test_format_rejection_reasons_distinguishes_short_circuit_from_true_missing_gate2() -> None:
    from acdso.swarm.agents import format_rejection_reasons_for_display

    # 1. Target failed Gate 0 / Gate 1 and intentionally short-circuited expensive Gate 2:
    #    secondary *_missing tags collapse to gate2:skipped_after_gate0_1_fail while fatal
    #    Gate 0/1 and measured LC centroid tags remain verbatim.
    short_circ = format_rejection_reasons_for_display(
        [
            "gate0:fewer_than_3_transits",
            "gate1:secondary_eclipse_detected",
            "gate2:centroid_shift_exceeds_3sigma",
            "gate2:tpf_difference_image_missing",
            "gate2:injection_recovery_missing",
        ],
        gate0_pass=False,
        gate1_pass=False,
        tpf_skipped_pre_gate_failed=True,
    )
    assert short_circ == [
        "gate0:fewer_than_3_transits",
        "gate1:secondary_eclipse_detected",
        "gate2:centroid_shift_exceeds_3sigma",
        "gate2:skipped_after_gate0_1_fail",
    ]

    # 2. Target PASSED Gate 0 + Gate 1: missing TPF / injection-recovery tags MUST stay verbatim
    #    so genuine unverified Gate 0+1 survivors are never masked.
    true_missing = format_rejection_reasons_for_display(
        [
            "gate2:tpf_difference_image_missing",
            "gate2:injection_recovery_missing",
        ],
        gate0_pass=True,
        gate1_pass=True,
        tpf_skipped_pre_gate_failed=False,
    )
    assert true_missing == [
        "gate2:tpf_difference_image_missing",
        "gate2:injection_recovery_missing",
    ]

    # 3. Underlying fail-closed vetter + Lean 4 certifier still emit raw missing tags unchanged
    pkt = _valid_planet_packet(
        n_transits=2,
        tpf_centroid_sigma=None,
        gate2_injection_passed=None,
        tpf_skipped_pre_gate_failed=True,
    )
    verdict = vet_transit_candidate_fail_closed(pkt)
    assert verdict["promoted"] is False
    assert "gate0:fewer_than_3_transits" in verdict["failure_reasons"]
    assert "gate2:tpf_difference_image_missing" in verdict["failure_reasons"]
    assert "gate2:injection_recovery_missing" in verdict["failure_reasons"]
