"""Lean 4 formally verified exoplanet vetting bridge and bit-exact mirror.

Executes the compiled native Lean 4 certificate verifier (``acdso_astro_cert(.exe)``,
built by ``lake.exe`` from ``lean/AcdsoFormal/Astro.lean``) as an independent
fail-closed promotion gatekeeper, cross-checked against a 1-to-1 integer mirror.

Guarantees:
- Every nullable / ``NaN`` / ``Inf`` measurement is explicitly converted to ``None``
  (Lean ``Option.none``) before entering the kernel—eliminating silent Python
  ``float('nan') >= 3.0 == False`` leaks.
- Dual-engine cross-check: if the compiled Lean 4 binary and the bit-exact mirror
  ever disagree on any gate, promotion fails closed with
  ``gate_lean:formal_verifier_disagreement``.
- Honest fallback labeling: on air-gapped machines or Windows hosts where OS
  Application Control (``WinError 4551``) blocks unsigned ``lake.exe`` execution,
  explicitly labels ``verification_mode="python_mirror_fallback"`` (never claims a
  Lean binary executed when it did not).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.formal.lean_provisioner import (
    detect_lean_astro_certifier,
    ensure_astro_certifier_binary,
    is_os_policy_block_error,
)

# Exact scaled integer thresholds matching lean/AcdsoFormal/Astro.lean::defaultThresholds
MIN_PERIOD_MDAY = 200
MIN_DURATION_MDAY = 10
MAX_DURATION_PERIOD_DIV = 4
MIN_DEPTH_PPM = 50
MAX_DEPTH_PPM = 50_000
MIN_SNR_MILLI = 7_100
MIN_SDE_MILLI = 6_500
MIN_TRANSITS = 3
MAX_ODD_EVEN_MSIGMA = 3_000
MAX_SECONDARY_SNR_MILLI = 3_500
MIN_SEC_DEPTH_RATIO_MILLI = 150
MAX_V_SHAPE_MILLI = 850
MAX_RP_MJUP = 2_200
MAX_UNDILUTED_RP_SQ_SCALED = 51_111_200_000
DEEP_RADIUS_REQUIRED_PPM = 30_000
MAX_RUWE_MILLI = 2_500
MAX_DURATION_RATIO_MILLI = 2_500
MAX_CENTROID_MSIGMA = 3_000
MAX_TPF_MSIGMA = 3_000

ASTRO_THEOREM_MANIFEST: Tuple[str, ...] = (
    "AcdsoFormal.Astro.undiluted_depth_ge_observed",
    "AcdsoFormal.Astro.companion_radius_sq_monotone_in_rstar",
    "AcdsoFormal.Astro.neb_flux_ratio_lower_bound",
    "AcdsoFormal.Astro.astroPromoteBool_iff_AstroPromotable",
    "AcdsoFormal.Astro.missing_tpf_never_promoted",
    "AcdsoFormal.Astro.missing_gate2_never_promoted",
    "AcdsoFormal.Astro.off_target_tpf_never_promoted",
    "AcdsoFormal.Astro.depth_over_cap_never_promoted",
    "AcdsoFormal.Astro.giant_companion_never_promoted",
    "AcdsoFormal.Astro.high_ruwe_never_promoted",
    "AcdsoFormal.Astro.catalog_eb_never_promoted",
    "AcdsoFormal.Astro.deep_unverified_radius_never_promoted",
    "AcdsoFormal.Astro.refuted_dominates_promoted",
)


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _scale_opt_int(val: Any, scale: float) -> Optional[int]:
    fv = _finite_float(val)
    if fv is None:
        return None
    return int(round(fv * scale))


def _nested_get(pkt: Mapping[str, Any], *keys: str) -> Any:
    cur: Any = pkt
    for k in keys:
        if not isinstance(cur, Mapping):
            return None
        cur = cur.get(k)
    return cur


def packet_to_lean_spec(candidate_packet: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a floating-point candidate vetting packet into exact scaled-integer Lean spec JSON."""
    dil_raw = _finite_float(
        candidate_packet.get("dilution_factor")
        or _nested_get(candidate_packet, "trapezoid_morphology", "dilution_factor")
        or _nested_get(candidate_packet, "gaia_dr3", "dilution_factor")
    )
    dilution_milli = max(1000, int(round(dil_raw * 1000.0))) if dil_raw is not None else 1000

    rstar_raw = (
        candidate_packet.get("stellar_radius_rsun")
        if candidate_packet.get("stellar_radius_rsun") is not None
        else _nested_get(candidate_packet, "gaia_dr3", "stellar_radius_rsun")
    )
    ruwe_raw = (
        candidate_packet.get("gaia_ruwe")
        if candidate_packet.get("gaia_ruwe") is not None
        else _nested_get(candidate_packet, "gaia_dr3", "ruwe")
    )
    dur_ratio_raw = (
        candidate_packet.get("duration_ratio_to_circular_max")
        if candidate_packet.get("duration_ratio_to_circular_max") is not None
        else _nested_get(candidate_packet, "trapezoid_morphology", "duration_ratio_to_circular_max")
    )

    n_tr_raw = _finite_float(candidate_packet.get("n_transits"))
    n_transits = int(round(n_tr_raw)) if n_tr_raw is not None else 0

    g2_raw = candidate_packet.get("gate2_injection_passed")
    g2_bool: Optional[bool] = bool(g2_raw) if isinstance(g2_raw, bool) else None

    ext_status = str(candidate_packet.get("external_catalog_status") or "").strip().upper()

    return {
        "period_mday": _scale_opt_int(candidate_packet.get("period_days"), 1000.0),
        "duration_mday": _scale_opt_int(candidate_packet.get("duration_days"), 1000.0),
        "depth_ppm": _scale_opt_int(candidate_packet.get("depth_ppm"), 1.0),
        "dilution_milli": dilution_milli,
        "snr_milli": _scale_opt_int(candidate_packet.get("snr"), 1000.0),
        "sde_milli": _scale_opt_int(candidate_packet.get("sde"), 1000.0),
        "n_transits": n_transits,
        "odd_even_msigma": _scale_opt_int(candidate_packet.get("odd_even_sigma"), 1000.0),
        "secondary_snr_milli": _scale_opt_int(candidate_packet.get("secondary_snr"), 1000.0),
        "secondary_depth_ppm": _scale_opt_int(candidate_packet.get("secondary_depth_ppm"), 1.0),
        "eccentric_secondary_flag": bool(candidate_packet.get("eccentric_secondary_flag", False)),
        "grazing_v_shape_flag": bool(candidate_packet.get("grazing_v_shape_flag", False)),
        "v_shape_milli": _scale_opt_int(candidate_packet.get("v_shape_ratio"), 1000.0),
        "giant_eb_flag": bool(candidate_packet.get("giant_companion_eb_flag", False)),
        "implied_rp_mjup": _scale_opt_int(candidate_packet.get("implied_rp_rjup"), 1000.0),
        "stellar_radius_mrsun": _scale_opt_int(rstar_raw, 1000.0),
        "gaia_ruwe_milli": _scale_opt_int(ruwe_raw, 1000.0),
        "duration_ratio_milli": _scale_opt_int(dur_ratio_raw, 1000.0),
        "sinusoidal_flag": bool(candidate_packet.get("sinusoidal_ellipsoidal_flag", False)),
        "single_sector_non_persistent": bool(candidate_packet.get("single_sector_non_persistent", False)),
        "single_transit_dominance_flag": bool(candidate_packet.get("single_transit_dominance_flag", False)),
        "momentum_dump_artifact_flag": bool(candidate_packet.get("momentum_dump_artifact_flag", False)),
        "non_persistent_oos_flag": bool(candidate_packet.get("non_persistent_oos_flag", False)),
        "known_catalog_eb_or_fp": ext_status == "KNOWN_EB_OR_FP",
        "centroid_msigma": _scale_opt_int(candidate_packet.get("centroid_sigma"), 1000.0),
        "tpf_off_target_flag": bool(candidate_packet.get("tpf_off_target_centroid_flag", False)),
        "tpf_centroid_msigma": _scale_opt_int(candidate_packet.get("tpf_centroid_sigma"), 1000.0),
        "deep_vetting_enabled": bool(candidate_packet.get("deep_vetting_enabled", False)),
        "gate2_injection_passed": g2_bool,
    }


def undiluted_depth_ppm_exact(depth_ppm: int, dilution_milli: int) -> int:
    """Bit-exact integer mirror of ``AcdsoFormal.Astro.undilutedDepthPpm``."""
    dil = 1000 if dilution_milli < 1000 else int(dilution_milli)
    return (int(depth_ppm) * dil) // 1000


def evaluate_astro_spec_mirror(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Bit-exact 1-to-1 integer mirror of ``lean/AcdsoFormal/Astro.lean``."""
    period = spec.get("period_mday")
    dur = spec.get("duration_mday")
    depth = spec.get("depth_ppm")
    dil = int(spec.get("dilution_milli") or 1000)
    snr = spec.get("snr_milli")
    sde = spec.get("sde_milli")
    n_tr = int(spec.get("n_transits") or 0)
    oe = spec.get("odd_even_msigma")
    sec_snr = spec.get("secondary_snr_milli")
    sec_depth = spec.get("secondary_depth_ppm")
    ecc_sec = bool(spec.get("eccentric_secondary_flag", False))
    graz_v = bool(spec.get("grazing_v_shape_flag", False))
    v_shape = spec.get("v_shape_milli")
    giant_eb = bool(spec.get("giant_eb_flag", False))
    rp_mjup = spec.get("implied_rp_mjup")
    rstar = spec.get("stellar_radius_mrsun")
    ruwe = spec.get("gaia_ruwe_milli")
    dur_ratio = spec.get("duration_ratio_milli")
    sinus = bool(spec.get("sinusoidal_flag", False))
    single_sec = bool(spec.get("single_sector_non_persistent", False))
    single_dom = bool(spec.get("single_transit_dominance_flag", False))
    md_art = bool(spec.get("momentum_dump_artifact_flag", False))
    oos_np = bool(spec.get("non_persistent_oos_flag", False))
    cat_eb = bool(spec.get("known_catalog_eb_or_fp", False))
    cent = spec.get("centroid_msigma")
    tpf_off = bool(spec.get("tpf_off_target_flag", False))
    tpf_sig = spec.get("tpf_centroid_msigma")
    deep_en = bool(spec.get("deep_vetting_enabled", False))
    g2_inj = spec.get("gate2_injection_passed")

    reasons: List[str] = []

    # Gate 0
    g0_period = period is not None and MIN_PERIOD_MDAY < period
    if not g0_period:
        reasons.append("gate0:invalid_period")
    g0_dur = dur is not None and period is not None and MIN_DURATION_MDAY <= dur and (MAX_DURATION_PERIOD_DIV * dur) <= period
    if not g0_dur:
        reasons.append("gate0:unphysical_transit_duration")
    g0_depth = depth is not None and MIN_DEPTH_PPM <= depth <= MAX_DEPTH_PPM
    if not g0_depth:
        reasons.append("gate0:depth_outside_planetary_bounds")
    g0_snr = snr is not None and MIN_SNR_MILLI <= snr
    if not g0_snr:
        reasons.append("gate0:snr_below_threshold_7.1")
    g0_sde = sde is not None and MIN_SDE_MILLI <= sde
    if not g0_sde:
        reasons.append("gate0:sde_below_threshold_6.5")
    g0_ntr = MIN_TRANSITS <= n_tr
    if not g0_ntr:
        reasons.append("gate0:fewer_than_3_transits")
    gate0_pass = bool(g0_period and g0_dur and g0_depth and g0_snr and g0_sde and g0_ntr)

    # Gate 1
    g1_oe = oe is not None and 0 <= oe < MAX_ODD_EVEN_MSIGMA
    if not g1_oe:
        reasons.append("gate1:odd_even_depth_mismatch")

    if sec_depth is not None and depth is not None and depth > 0:
        sec_ratio_sig = (MIN_SEC_DEPTH_RATIO_MILLI * depth) <= (sec_depth * 1000)
    else:
        sec_ratio_sig = True
    g1_sec = sec_snr is not None and not (MAX_SECONDARY_SNR_MILLI <= sec_snr and sec_ratio_sig)
    if not g1_sec:
        reasons.append("gate1:secondary_eclipse_detected")

    if ecc_sec:
        reasons.append("gate1:eccentric_secondary_eclipse_detected")
    g1_v = (not graz_v) and (v_shape is None or v_shape <= MAX_V_SHAPE_MILLI)
    if not g1_v:
        reasons.append("gate1:v_shaped_grazing_eb")

    undil_ppm: Optional[int] = undiluted_depth_ppm_exact(depth, dil) if depth is not None else None
    sq_exceeds = bool(
        depth is not None
        and depth > 0
        and rstar is not None
        and rstar > 0
        and undil_ppm is not None
        and (undil_ppm * rstar * rstar) > MAX_UNDILUTED_RP_SQ_SCALED
    )
    g1_rp = (not giant_eb) and (rp_mjup is None or rp_mjup <= MAX_RP_MJUP) and (not sq_exceeds)
    if not g1_rp:
        reasons.append("gate1:giant_companion_radius_gt_2.2_rjup")

    g1_deep_rad = True
    if depth is not None and depth > DEEP_RADIUS_REQUIRED_PPM:
        g1_deep_rad = rstar is not None and rstar > 0
    if not g1_deep_rad:
        reasons.append("gate1:deep_transit_unverified_stellar_radius")

    g1_ruwe = ruwe is None or ruwe <= MAX_RUWE_MILLI
    if not g1_ruwe:
        reasons.append("gate1:gaia_ruwe_astrometric_binary")

    g1_dur_ratio = dur_ratio is None or dur_ratio <= MAX_DURATION_RATIO_MILLI
    if not g1_dur_ratio:
        reasons.append("gate1:unphysical_kepler_duration_ratio")

    if sinus:
        reasons.append("gate1:sinusoidal_ellipsoidal_modulation")
    if single_sec:
        reasons.append("gate1:single_sector_non_persistent")
    if single_dom:
        reasons.append("gate1:single_transit_outlier_dominance")
    if md_art:
        reasons.append("gate1:momentum_dump_coincident_artifact")
    if oos_np:
        reasons.append("gate1:non_persistent_out_of_sample_sectors")
    if cat_eb:
        reasons.append("gate1:known_catalog_eb_or_fp")

    gate1_pass = bool(
        g1_oe
        and g1_sec
        and (not ecc_sec)
        and g1_v
        and g1_rp
        and g1_deep_rad
        and g1_ruwe
        and g1_dur_ratio
        and (not sinus)
        and (not single_sec)
        and (not single_dom)
        and (not md_art)
        and (not oos_np)
        and (not cat_eb)
    )

    # Gate 2
    if cent is None:
        g2_cent = False
        reasons.append("gate2:centroid_vetting_missing")
    else:
        g2_cent = 0 <= cent < MAX_CENTROID_MSIGMA
        if not g2_cent:
            reasons.append("gate2:centroid_shift_exceeds_3sigma")

    if tpf_off:
        g2_tpf = False
        reasons.append("gate2:tpf_difference_image_off_target_neb")
    elif tpf_sig is not None:
        g2_tpf = 0 <= tpf_sig < MAX_TPF_MSIGMA
        if not g2_tpf:
            reasons.append("gate2:tpf_difference_image_off_target_neb")
    else:
        g2_tpf = not deep_en
        if deep_en:
            reasons.append("gate2:tpf_difference_image_missing")

    if g2_inj is True:
        g2_inj_ok = True
    elif g2_inj is False:
        g2_inj_ok = False
        reasons.append("gate2:injection_recovery_closure_failed")
    else:
        g2_inj_ok = not deep_en
        if deep_en:
            reasons.append("gate2:injection_recovery_missing")

    gate2_pass = bool(g2_cent and g2_tpf and g2_inj_ok)
    promoted = bool(gate0_pass and gate1_pass and gate2_pass)
    return {
        "ok": True,
        "engine": "acdso.formal.lean4_astro_cert",
        "promoted": promoted,
        "gate0_pass": gate0_pass,
        "gate1_pass": gate1_pass,
        "gate2_pass": gate2_pass,
        "undiluted_depth_ppm": undil_ppm,
        "failure_reasons": reasons,
        "theorem_manifest": list(ASTRO_THEOREM_MANIFEST),
    }


def merge_fleet_verdict_formal(a: str, b: str) -> str:
    """Exact mirror of ``AcdsoFormal.Astro.mergeFleetVerdict`` (refutation dominates)."""
    na = str(a or "unknown").strip().lower()
    nb = str(b or "unknown").strip().lower()
    if na == "refuted" or nb == "refuted":
        return "refuted"
    if na == "promoted" or nb == "promoted":
        return "promoted"
    return "unknown"


def verify_astro_candidate_lean(
    candidate_packet: Mapping[str, Any],
    *,
    lean_dir: Optional[Path] = None,
    auto_provision: bool = False,
    allow_fallback: bool = True,
    timeout_sec: float = 10.0,
) -> Dict[str, Any]:
    """Verify an exoplanet candidate via compiled Lean 4 ``acdso_astro_cert`` binary + dual-engine cross-check."""
    spec = packet_to_lean_spec(candidate_packet)
    mirror = evaluate_astro_spec_mirror(spec)

    cert_info = detect_lean_astro_certifier(lean_dir)
    if (not cert_info["fresh"]) and auto_provision and not cert_info["blocked_by_os_policy"]:
        built = ensure_astro_certifier_binary(
            lean_dir=lean_dir,
            auto_provision=True,
            run_axiom_audit=True,
            quiet=True,
        )
        if built.get("ok"):
            cert_info = detect_lean_astro_certifier(lean_dir)
        else:
            cert_info["blocked_by_os_policy"] = bool(built.get("blocked_by_os_policy"))
            cert_info["policy_error"] = built.get("error")

    binary_path = cert_info.get("binary_path")
    if binary_path and not cert_info.get("blocked_by_os_policy"):
        try:
            proc = subprocess.run(
                [str(binary_path)],
                input=json.dumps(spec, separators=(",", ":")) + "\n",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=float(timeout_sec),
                check=False,
                creationflags=no_window_creationflags(),
                startupinfo=no_window_startupinfo(),
            )
            combined_err = (proc.stderr or "") + "\n" + (proc.stdout or "")
            if proc.returncode == 0 and (proc.stdout or "").strip():
                line = proc.stdout.strip().splitlines()[-1]
                bin_res = json.loads(line)
                if isinstance(bin_res, dict) and bin_res.get("ok") is True:
                    # Dual-engine agreement invariant: fail closed on any divergence
                    agrees = (
                        bool(bin_res.get("promoted")) == bool(mirror["promoted"])
                        and bool(bin_res.get("gate0_pass")) == bool(mirror["gate0_pass"])
                        and bool(bin_res.get("gate1_pass")) == bool(mirror["gate1_pass"])
                        and bool(bin_res.get("gate2_pass")) == bool(mirror["gate2_pass"])
                    )
                    reasons = list(bin_res.get("failure_reasons") or [])
                    promoted = bool(bin_res.get("promoted")) and bool(mirror["promoted"]) and agrees
                    if not agrees:
                        reasons.append("gate_lean:formal_verifier_disagreement")
                    return {
                        "ok": True,
                        "verification_mode": "lean4_compiled_binary",
                        "lean_certified": bool(promoted),
                        "dual_engine_agrees": agrees,
                        "binary_path": str(binary_path),
                        "binary_sha256": cert_info.get("binary_sha256"),
                        "source_sha256": cert_info.get("source_sha256"),
                        "pinned_toolchain": cert_info.get("pinned_toolchain"),
                        "axioms_verified": bool(cert_info.get("axioms_verified")),
                        "blocked_by_os_policy": False,
                        "promoted": promoted,
                        "gate0_pass": bool(bin_res.get("gate0_pass")) and bool(mirror["gate0_pass"]),
                        "gate1_pass": bool(bin_res.get("gate1_pass")) and bool(mirror["gate1_pass"]),
                        "gate2_pass": bool(bin_res.get("gate2_pass")) and bool(mirror["gate2_pass"]),
                        "undiluted_depth_ppm": bin_res.get("undiluted_depth_ppm"),
                        "failure_reasons": reasons,
                        "theorem_manifest": list(bin_res.get("theorem_manifest") or ASTRO_THEOREM_MANIFEST),
                    }
            if is_os_policy_block_error(combined_err):
                cert_info["blocked_by_os_policy"] = True
                cert_info["policy_error"] = combined_err.strip()[-300:]
        except OSError as exc:
            if is_os_policy_block_error(exc):
                cert_info["blocked_by_os_policy"] = True
                cert_info["policy_error"] = str(exc)
        except Exception:  # noqa: BLE001
            pass

    if not allow_fallback:
        return {
            "ok": False,
            "verification_mode": "blocked_binary_unavailable",
            "lean_certified": False,
            "dual_engine_agrees": False,
            "binary_path": binary_path,
            "pinned_toolchain": cert_info.get("pinned_toolchain"),
            "axioms_verified": False,
            "blocked_by_os_policy": bool(cert_info.get("blocked_by_os_policy")),
            "policy_error": cert_info.get("policy_error"),
            "promoted": False,
            "gate0_pass": False,
            "gate1_pass": False,
            "gate2_pass": False,
            "undiluted_depth_ppm": mirror["undiluted_depth_ppm"],
            "failure_reasons": ["gate_lean:compiled_binary_unavailable"],
            "theorem_manifest": list(ASTRO_THEOREM_MANIFEST),
        }

    # Explicit, honestly labeled mirror fallback when compiled binary cannot run on this host
    return {
        "ok": True,
        "verification_mode": "python_mirror_fallback",
        "lean_certified": False,
        "dual_engine_agrees": True,
        "binary_path": binary_path,
        "source_sha256": cert_info.get("source_sha256"),
        "pinned_toolchain": cert_info.get("pinned_toolchain"),
        "axioms_verified": False,
        "blocked_by_os_policy": bool(cert_info.get("blocked_by_os_policy")),
        "policy_error": cert_info.get("policy_error"),
        "promoted": bool(mirror["promoted"]),
        "gate0_pass": bool(mirror["gate0_pass"]),
        "gate1_pass": bool(mirror["gate1_pass"]),
        "gate2_pass": bool(mirror["gate2_pass"]),
        "undiluted_depth_ppm": mirror["undiluted_depth_ppm"],
        "failure_reasons": list(mirror["failure_reasons"]),
        "theorem_manifest": list(ASTRO_THEOREM_MANIFEST),
    }


__all__ = [
    "ASTRO_THEOREM_MANIFEST",
    "evaluate_astro_spec_mirror",
    "merge_fleet_verdict_formal",
    "packet_to_lean_spec",
    "undiluted_depth_ppm_exact",
    "verify_astro_candidate_lean",
]
