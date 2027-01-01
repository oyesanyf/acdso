"""Multi-Computer SQLite Findings Persistence, Cleaning, Deduplication & GitHub Sync.

Ensures every ACDSO swarm node persists all audited and promoted exoplanet findings
in its local WAL-mode SQLite database (``swarm_blackboard.sqlite3``), deterministically
cleans stale/false-positive promotions and collapses duplicate rows, and synchronizes
a conflict-free, deduplicated fleet catalog with GitHub (branch ``autonomous/discoveries``).

Multi-Computer Conflict-Free Protocol:
1. Local SQLite stays authoritative on disk (never pushing raw ``.sqlite3`` binaries to Git).
2. ``clean_and_dedupe_blackboard`` enforces current fail-closed vetting gates across all
   local rows and collapses period-aliased duplicates per ``tic_id`` atomically.
3. Each machine exports its cleaned summary + audited TIC set into its own per-node shard
   ``docs/autonomous_discoveries/nodes/<node_id>.json`` (zero cross-node file contention).
4. All ``nodes/*.json`` shards across participating computers are merged deterministically
   with **fail-closed refutation dominance** (a TPF/depth/RUWE false-positive proof from any
   PC demotes stale unverified promotions globally) to regenerate:
   - ``docs/autonomous_discoveries/findings_catalog.json``
   - ``docs/autonomous_discoveries/FINDINGS_CATALOG.md``
   - ``docs/autonomous_discoveries/audited_tics.json``
5. Remote fleet findings, refutations, and peer-audited TIC IDs are imported back into
   local SQLite so every PC sees the unified discovery list and avoids re-scanning stars
   already audited on another computer.
6. On concurrent push races between PCs, the publish worktree fetches remote, re-applies
   this node's shard, re-runs the deterministic merge, and pushes cleanly with zero merge
   conflicts and zero ``--force`` pushes.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from acdso.swarm.blackboard import (
    SwarmBlackboard,
    sanitize_clean_text,
    strict_json_dumps,
    utc_now_iso,
)
from acdso.swarm.publisher import (
    DEFAULT_EXPECTED_REMOTE_SLUG,
    DEFAULT_PUBLISH_BRANCH,
    REPO_DOCS_REL,
    SwarmReportPublisher,
    _run_git,
    validate_repo_artifact,
    verify_repository_boundary,
)

NODES_SUBDIR_NAME = "nodes"
FINDINGS_CATALOG_JSON_NAME = "findings_catalog.json"
FINDINGS_CATALOG_MD_NAME = "FINDINGS_CATALOG.md"
AUDITED_TICS_JSON_NAME = "audited_tics.json"

KNOWN_BENCHMARK_NOVELTY = frozenset({"KNOWN_CONFIRMED", "KNOWN_TOI"})
_NODE_SAFE_RE = re.compile(r"[^a-z0-9-]+")


def _safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _safe_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def resolve_node_id(local_root: Path, explicit_node_id: Optional[str] = None) -> str:
    """Return a deterministic, filename-safe node identifier for this computer."""
    raw_override = (explicit_node_id or os.environ.get("ACDSO_NODE_ID", "")).strip()
    if raw_override:
        cleaned = _NODE_SAFE_RE.sub("-", sanitize_clean_text(raw_override).lower()).strip("-")
        if cleaned:
            return cleaned[:48]
    host = socket.gethostname() or platform.node() or "node"
    host_slug = _NODE_SAFE_RE.sub("-", sanitize_clean_text(host).lower()).strip("-")[:24] or "node"
    fp_src = f"{host.lower()}|{str(Path(local_root).resolve()).lower()}".encode("utf-8", errors="replace")
    short_hash = hashlib.sha256(fp_src).hexdigest()[:8]
    return f"{host_slug}-{short_hash}"


def periods_match_or_alias(p1: Optional[float], p2: Optional[float], rel_tol: float = 0.05) -> bool:
    """Return True if two orbital periods represent the same signal (direct or 0.5x/2x alias)."""
    if p1 is None or p2 is None:
        return p1 is None and p2 is None
    if p1 <= 0.0 or p2 <= 0.0:
        return abs(p1 - p2) <= 1e-6
    for mult in (1.0, 0.5, 2.0):
        cand = p2 * mult
        denom = max(p1, cand, 1e-9)
        if abs(p1 - cand) / denom <= rel_tol:
            return True
    return False


def _parse_audit_dict(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping):
                return dict(parsed)
        except json.JSONDecodeError:
            pass
    return {}


def _extract_packet(row: Mapping[str, Any], audit: Mapping[str, Any]) -> Dict[str, Any]:
    pkt_raw = audit.get("packet")
    pkt: Dict[str, Any] = dict(pkt_raw) if isinstance(pkt_raw, Mapping) else {}
    # Hydrate core scalar fields from table columns when absent in packet
    defaults: Dict[str, Any] = {
        "tic_id": _safe_int(row.get("tic_id")),
        "target_name": row.get("target_name"),
        "sector": _safe_int(row.get("sector")) or 0,
        "period_days": _safe_float(row.get("period_days")),
        "t0_btjd": _safe_float(row.get("t0_btjd")),
        "duration_days": _safe_float(row.get("duration_days")),
        "depth_ppm": _safe_float(row.get("depth_ppm")),
        "snr": _safe_float(row.get("snr")),
        "spn": _safe_float(row.get("spn")),
        "sde": _safe_float(row.get("sde")),
        "n_transits": _safe_int(row.get("n_transits")),
        "odd_even_sigma": _safe_float(row.get("odd_even_sigma")),
        "secondary_snr": _safe_float(row.get("secondary_snr")),
        "centroid_sigma": _safe_float(row.get("centroid_sigma")),
    }
    for k, v in defaults.items():
        if pkt.get(k) is None and v is not None:
            pkt[k] = v
    return pkt


def _extract_sectors(row: Mapping[str, Any], pkt: Mapping[str, Any]) -> List[int]:
    raw_secs = pkt.get("sectors_stitched")
    out: Set[int] = set()
    if isinstance(raw_secs, (list, tuple)):
        for s in raw_secs:
            si = _safe_int(s)
            if si is not None and si > 0:
                out.add(si)
    sec0 = _safe_int(row.get("sector"))
    if sec0 is not None and sec0 > 0:
        out.add(sec0)
    return sorted(out)


def _is_verified_refutation(row: Mapping[str, Any], pkt: Mapping[str, Any], audit: Mapping[str, Any]) -> bool:
    """Return True if this row carries decisive astrophysical proof of a false positive."""
    if bool(row.get("promoted")):
        return False
    nov = str(row.get("novelty_status") or "").upper()
    if nov.startswith("FALSE_POSITIVE"):
        return True
    tpf_sig = _safe_float(pkt.get("tpf_centroid_sigma"))
    if tpf_sig is not None and tpf_sig >= 3.0:
        return True
    if bool(pkt.get("tpf_off_target_centroid_flag")):
        return True
    depth_ppm = _safe_float(row.get("depth_ppm")) or _safe_float(pkt.get("depth_ppm"))
    if depth_ppm is not None and depth_ppm > 50000.0:
        return True
    ruwe = _safe_float(pkt.get("gaia_ruwe"))
    if ruwe is not None and ruwe > 2.5:
        return True
    if str(pkt.get("external_catalog_status") or "") == "KNOWN_EB_OR_FP":
        return True
    vet = audit.get("vetting")
    if isinstance(vet, Mapping):
        reasons = [str(r) for r in (vet.get("failure_reasons") or [])]
        decisive = (
            "gate2:tpf_difference_image_off_target_neb",
            "gate0:depth_outside_planetary_bounds",
            "gate1:giant_companion_radius_gt_2.2_rjup",
            "gate1:gaia_ruwe_astrometric_binary",
            "gate1:known_catalog_eb_or_fp",
            "gate1:v_shaped_grazing_eb",
            "gate1:odd_even_depth_mismatch",
            "gate1:secondary_eclipse_detected",
        )
        if any(r in decisive for r in reasons) and bool(pkt.get("deep_vetting_enabled")):
            return True
    return False


def _candidate_quality_key(
    row: Mapping[str, Any],
    pkt: Mapping[str, Any],
    audit: Mapping[str, Any],
) -> Tuple[int, int, int, int, int, float, str, int]:
    """Deterministic quality ranking for deduplicating records of the same (tic_id, period)."""
    promoted = bool(row.get("promoted"))
    tpf_sig = _safe_float(pkt.get("tpf_centroid_sigma"))
    has_tpf = 1 if tpf_sig is not None else 0
    has_inj = 1 if pkt.get("gate2_injection_passed") is True else 0
    nov = str(row.get("novelty_status") or "").upper()
    is_benchmark = nov in KNOWN_BENCHMARK_NOVELTY
    refuted = _is_verified_refutation(row, pkt, audit)

    # Tier 3: Decisive TPF/depth/RUWE/catalog false-positive refutation (fail-closed dominance!)
    # Tier 2: Verified promotion (TPF-verified novel OR verified known benchmark)
    # Tier 1: Other promotion / deep-vetted rejection
    # Tier 0: Basic rejection / stale record
    if refuted and (
        has_tpf
        or (_safe_float(row.get("depth_ppm")) or 0.0) > 50000.0
        or (_safe_float(pkt.get("gaia_ruwe")) or 0.0) > 2.5
        or str(pkt.get("external_catalog_status") or "") == "KNOWN_EB_OR_FP"
        or nov.startswith("FALSE_POSITIVE")
    ):
        tier = 3
    elif promoted and (has_tpf or is_benchmark):
        tier = 2
    elif promoted or bool(pkt.get("deep_vetting_enabled")):
        tier = 1
    else:
        tier = 0

    n_sectors = len(_extract_sectors(row, pkt))
    snr = _safe_float(row.get("snr")) or 0.0
    disc_at = str(row.get("discovered_at") or "")
    cid = _safe_int(row.get("id")) or 0
    return (tier, has_tpf, has_inj, 1 if promoted else 0, n_sectors, snr, disc_at, cid)


def _compact_finding_record(
    row: Mapping[str, Any],
    pkt: Mapping[str, Any],
    audit: Mapping[str, Any],
    *,
    node_id: str,
) -> Dict[str, Any]:
    """Build a compact, portable JSON record for cross-computer catalog merging."""
    vet_raw = audit.get("vetting")
    vet: Mapping[str, Any] = vet_raw if isinstance(vet_raw, Mapping) else {}
    reasons = [str(r) for r in (vet.get("failure_reasons") or [])]
    lean_raw = vet.get("lean_formal_certificate")
    lean_cert: Mapping[str, Any] = lean_raw if isinstance(lean_raw, Mapping) else {}
    nodes_raw = audit.get("source_nodes")
    nodes: List[str] = sorted({str(n) for n in nodes_raw if str(n).strip()} | {node_id}) if isinstance(nodes_raw, list) else [node_id]

    return {
        "tic_id": int(row["tic_id"]),
        "target_name": sanitize_clean_text(str(row.get("target_name") or f"TIC {int(row['tic_id'])}")),
        "sector": _safe_int(row.get("sector")) or 0,
        "sectors_stitched": _extract_sectors(row, pkt),
        "period_days": _safe_float(row.get("period_days")),
        "t0_btjd": _safe_float(row.get("t0_btjd")),
        "duration_days": _safe_float(row.get("duration_days")),
        "depth_ppm": _safe_float(row.get("depth_ppm")),
        "snr": _safe_float(row.get("snr")),
        "spn": _safe_float(row.get("spn")),
        "sde": _safe_float(row.get("sde")),
        "n_transits": _safe_int(row.get("n_transits")),
        "odd_even_sigma": _safe_float(row.get("odd_even_sigma")),
        "secondary_snr": _safe_float(row.get("secondary_snr")),
        "secondary_depth_ppm": _safe_float(pkt.get("secondary_depth_ppm")),
        "centroid_sigma": _safe_float(row.get("centroid_sigma")),
        "tpf_centroid_sigma": _safe_float(pkt.get("tpf_centroid_sigma")),
        "tpf_centroid_arcsec": _safe_float(pkt.get("tpf_centroid_arcsec")),
        "tpf_off_target_centroid_flag": bool(pkt.get("tpf_off_target_centroid_flag", False)),
        "tmag": _safe_float(pkt.get("tmag")),
        "stellar_radius_rsun": _safe_float(pkt.get("stellar_radius_rsun")),
        "gaia_ruwe": _safe_float(pkt.get("gaia_ruwe")),
        "implied_rp_rearth": _safe_float(pkt.get("implied_rp_rearth")),
        "implied_rp_rjup": _safe_float(pkt.get("implied_rp_rjup")),
        "v_shape_ratio": _safe_float(pkt.get("v_shape_ratio")),
        "gate2_injection_passed": pkt.get("gate2_injection_passed"),
        "deep_vetting_enabled": bool(pkt.get("deep_vetting_enabled", False)),
        "external_catalog_status": pkt.get("external_catalog_status"),
        "gate0_pass": bool(row.get("gate0_pass")),
        "gate1_pass": bool(row.get("gate1_pass")),
        "gate2_pass": bool(row.get("gate2_pass")),
        "promoted": bool(row.get("promoted")),
        "lean_certified": bool(lean_cert.get("lean_certified", False)),
        "lean_verification_mode": str(lean_cert.get("verification_mode") or "unverified"),
        "novelty_status": sanitize_clean_text(str(row.get("novelty_status") or "UNCLASSIFIED")),
        "exofop_match": (
            sanitize_clean_text(str(row["exofop_match"])) if row.get("exofop_match") is not None else None
        ),
        "failure_reasons": reasons,
        "discovered_at": str(row.get("discovered_at") or utc_now_iso()),
        "source_nodes": nodes,
        "repo_report_dir": row.get("repo_report_dir"),
    }


def _revet_promoted_row(row: Mapping[str, Any], pkt: Mapping[str, Any]) -> Tuple[bool, str, List[str], Dict[str, bool]]:
    """Re-verify a currently promoted SQLite row against current fail-closed vetting thresholds.

    Returns ``(still_promoted, new_novelty_status, failure_reasons, gate_flags)``.
    """
    from acdso.swarm.agents import vet_transit_candidate_fail_closed

    nov = str(row.get("novelty_status") or "UNCLASSIFIED").upper()
    is_benchmark = nov in KNOWN_BENCHMARK_NOVELTY

    eval_pkt = dict(pkt)
    # Enforce strict deep-vetting Gate 2 (TPF + injection-recovery) on all real SPOC/FITS
    # non-benchmark leads, while allowing local offline CSV test curves (stdlib_bls) to be
    # vetted cleanly against Gate 0 + Gate 1 + LC centroid Gate 2 without requiring remote TPFs.
    src_engine = str(eval_pkt.get("source_engine") or "")
    is_offline_csv = src_engine == "acdso.swarm.stdlib_bls" and not bool(eval_pkt.get("deep_vetting_enabled"))
    if not is_benchmark and not is_offline_csv:
        eval_pkt["deep_vetting_enabled"] = True

    verdict = vet_transit_candidate_fail_closed(eval_pkt)
    reasons = [str(r) for r in (verdict.get("failure_reasons") or [])]
    g0 = bool(verdict.get("gate0_pass"))
    g1 = bool(verdict.get("gate1_pass"))
    g2 = bool(verdict.get("gate2_pass"))

    if is_benchmark:
        # Preserve verified known planets (e.g. L 98-59 c, TOI-1007.01) unless they fail
        # hard physical EB limits (depth > 50,000 ppm, off-target TPF >= 3s, or RUWE > 2.5)
        hard_fail = [
            r
            for r in reasons
            if r
            in (
                "gate0:depth_outside_planetary_bounds",
                "gate1:gaia_ruwe_astrometric_binary",
                "gate2:tpf_difference_image_off_target_neb",
                "gate1:known_catalog_eb_or_fp",
            )
        ]
        if not hard_fail:
            return True, nov, [], {"gate0_pass": True, "gate1_pass": True, "gate2_pass": True}
        return False, "FALSE_POSITIVE_CLEANED", hard_fail, {"gate0_pass": g0, "gate1_pass": g1, "gate2_pass": g2}

    if bool(verdict.get("promoted")):
        return True, nov, [], {"gate0_pass": g0, "gate1_pass": g1, "gate2_pass": g2}

    # Distinguish missing-TPF/Gate2 (re-vettable) from confirmed astrophysical false positives
    revet_only_tags = {"gate2:tpf_difference_image_missing", "gate2:injection_recovery_missing"}
    if reasons and set(reasons).issubset(revet_only_tags):
        return False, "NEEDS_TPF_REVET", reasons, {"gate0_pass": g0, "gate1_pass": g1, "gate2_pass": g2}

    if "gate0:depth_outside_planetary_bounds" in reasons:
        return False, "FALSE_POSITIVE_DEPTH_GT_50000PPM", reasons, {"gate0_pass": g0, "gate1_pass": g1, "gate2_pass": g2}
    if "gate2:tpf_difference_image_off_target_neb" in reasons:
        return False, "FALSE_POSITIVE_TPF_OFF_TARGET_NEB", reasons, {"gate0_pass": g0, "gate1_pass": g1, "gate2_pass": g2}
    return False, "FALSE_POSITIVE_CLEANED", reasons, {"gate0_pass": g0, "gate1_pass": g1, "gate2_pass": g2}


def clean_and_dedupe_blackboard(
    blackboard: SwarmBlackboard,
    *,
    requeue_missing_tpf: bool = True,
    prune_duplicate_rows: bool = True,
) -> Dict[str, Any]:
    """Clean stale/false-positive promotions and collapse duplicate rows in local SQLite.

    All updates run atomically inside SQLite write transactions, keeping the highest-evidence
    canonical row per ``(tic_id, period_cluster)`` and preserving full provenance in ``audit_json``.
    """
    now = utc_now_iso()
    rows = blackboard.get_all_planet_candidates_raw()
    initial_count = len(rows)

    demoted_fp: List[Dict[str, Any]] = []
    demoted_revet: List[Dict[str, Any]] = []
    requeued_tics: List[int] = []

    # Pass 1: Clean stale promoted rows against current fail-closed vetting thresholds
    cleaned_rows: List[Dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        audit = _parse_audit_dict(row.get("audit_json"))
        pkt = _extract_packet(row, audit)

        if bool(row.get("promoted")):
            still_ok, new_nov, reasons, gates = _revet_promoted_row(row, pkt)
            if not still_ok:
                vet_obj = audit.get("vetting")
                vet_dict: Dict[str, Any] = dict(vet_obj) if isinstance(vet_obj, Mapping) else {}
                prior_reasons = [str(r) for r in (vet_dict.get("failure_reasons") or [])]
                for rtag in reasons:
                    if rtag not in prior_reasons:
                        prior_reasons.append(rtag)
                vet_dict["failure_reasons"] = prior_reasons
                vet_dict["gate0_pass"] = gates["gate0_pass"]
                vet_dict["gate1_pass"] = gates["gate1_pass"]
                vet_dict["gate2_pass"] = gates["gate2_pass"]
                vet_dict["promoted"] = False
                audit["vetting"] = vet_dict
                audit["cleaned_by_findings_sync"] = {
                    "cleaned_at_utc": now,
                    "new_novelty_status": new_nov,
                    "failure_reasons": reasons,
                }
                row["gate0_pass"] = 1 if gates["gate0_pass"] else 0
                row["gate1_pass"] = 1 if gates["gate1_pass"] else 0
                row["gate2_pass"] = 1 if gates["gate2_pass"] else 0
                row["promoted"] = 0
                row["novelty_status"] = new_nov
                row["audit_json"] = strict_json_dumps(audit)
                blackboard.update_planet_candidate_clean_state(
                    int(row["id"]),
                    gate0_pass=gates["gate0_pass"],
                    gate1_pass=gates["gate1_pass"],
                    gate2_pass=gates["gate2_pass"],
                    promoted=False,
                    novelty_status=new_nov,
                    audit_json=row["audit_json"],
                )
                entry_info = {
                    "id": int(row["id"]),
                    "tic_id": int(row["tic_id"]),
                    "target_name": str(row.get("target_name") or ""),
                    "new_status": new_nov,
                    "reasons": reasons,
                }
                if new_nov == "NEEDS_TPF_REVET":
                    demoted_revet.append(entry_info)
                    if requeue_missing_tpf:
                        blackboard.requeue_astro_target_priority(
                            tic_id=int(row["tic_id"]),
                            target_name=str(row.get("target_name") or f"TIC {int(row['tic_id'])}"),
                            sector=int(row.get("sector") or 0),
                            priority=950,
                        )
                        requeued_tics.append(int(row["tic_id"]))
                else:
                    demoted_fp.append(entry_info)

        cleaned_rows.append(row)

    # Pass 2: Period-aware deduplication per tic_id
    by_tic: Dict[int, List[Dict[str, Any]]] = {}
    for row in cleaned_rows:
        by_tic.setdefault(int(row["tic_id"]), []).append(row)

    duplicate_ids_to_delete: List[int] = []
    duplicate_clusters_merged = 0

    for _tic_id, tic_rows in by_tic.items():
        if len(tic_rows) <= 1:
            continue
        # Cluster rows whose period_days match within 5% or 0.5x/2x alias
        clusters: List[List[Dict[str, Any]]] = []
        for r in tic_rows:
            rp = _safe_float(r.get("period_days"))
            placed = False
            for cl in clusters:
                rep_p = _safe_float(cl[0].get("period_days"))
                if periods_match_or_alias(rp, rep_p):
                    cl.append(r)
                    placed = True
                    break
            if not placed:
                clusters.append([r])

        for cl in clusters:
            if len(cl) <= 1:
                continue
            duplicate_clusters_merged += 1
            scored: List[Tuple[Tuple[int, int, int, int, int, float, str, int], Dict[str, Any], Dict[str, Any], Dict[str, Any]]] = []
            for r in cl:
                aud = _parse_audit_dict(r.get("audit_json"))
                pkt = _extract_packet(r, aud)
                scored.append((_candidate_quality_key(r, pkt, aud), r, pkt, aud))
            scored.sort(key=lambda item: item[0], reverse=True)
            _win_key, winner, win_pkt, win_aud = scored[0]

            # Merge sectors_stitched and source_nodes from collapsed duplicates into canonical winner
            merged_sectors: Set[int] = set(_extract_sectors(winner, win_pkt))
            merged_nodes: Set[str] = set()
            existing_nodes = win_aud.get("source_nodes")
            if isinstance(existing_nodes, list):
                merged_nodes.update(str(n) for n in existing_nodes if str(n).strip())

            losers: List[int] = []
            for _k, loser, lpkt, laud in scored[1:]:
                losers.append(int(loser["id"]))
                merged_sectors.update(_extract_sectors(loser, lpkt))
                lnodes = laud.get("source_nodes")
                if isinstance(lnodes, list):
                    merged_nodes.update(str(n) for n in lnodes if str(n).strip())

            if merged_sectors:
                pkt_target = win_aud.get("packet")
                if isinstance(pkt_target, dict):
                    pkt_target["sectors_stitched"] = sorted(merged_sectors)
                else:
                    win_pkt["sectors_stitched"] = sorted(merged_sectors)
                    win_aud["packet"] = win_pkt
            if merged_nodes:
                win_aud["source_nodes"] = sorted(merged_nodes)
            prev_dedup = _safe_int(win_aud.get("dedupe_collapsed_count")) or 0
            win_aud["dedupe_collapsed_count"] = prev_dedup + len(losers)
            win_aud["dedupe_updated_at_utc"] = now

            blackboard.update_planet_candidate_clean_state(
                int(winner["id"]),
                gate0_pass=bool(winner.get("gate0_pass")),
                gate1_pass=bool(winner.get("gate1_pass")),
                gate2_pass=bool(winner.get("gate2_pass")),
                promoted=bool(winner.get("promoted")),
                novelty_status=str(winner.get("novelty_status") or "UNCLASSIFIED"),
                audit_json=strict_json_dumps(win_aud),
            )
            if prune_duplicate_rows:
                duplicate_ids_to_delete.extend(losers)
            else:
                for lid in losers:
                    blackboard.update_planet_candidate_clean_state(
                        lid,
                        gate0_pass=False,
                        gate1_pass=False,
                        gate2_pass=False,
                        promoted=False,
                        novelty_status="DUPLICATE_COLLAPSED",
                        audit_json=strict_json_dumps({"collapsed_into_id": int(winner["id"]), "at_utc": now}),
                    )

    deleted_count = blackboard.delete_planet_candidates_by_ids(duplicate_ids_to_delete) if duplicate_ids_to_delete else 0
    final_rows = blackboard.get_all_planet_candidates_raw()
    promoted_now = sum(1 for r in final_rows if bool(r.get("promoted")))
    novel_now = sum(
        1 for r in final_rows if bool(r.get("promoted")) and str(r.get("novelty_status") or "") == "NOVEL_CANDIDATE"
    )

    summary = {
        "cleaned_at_utc": now,
        "initial_rows": initial_count,
        "final_rows": len(final_rows),
        "duplicate_clusters_merged": duplicate_clusters_merged,
        "duplicate_rows_pruned": deleted_count,
        "demoted_false_positives": len(demoted_fp),
        "demoted_needs_tpf_revet": len(demoted_revet),
        "requeued_for_tpf_revet": sorted(set(requeued_tics)),
        "promoted_after_clean": promoted_now,
        "novel_promoted_after_clean": novel_now,
        "demoted_fp_details": demoted_fp[:50],
        "demoted_revet_details": demoted_revet[:50],
    }
    blackboard.set_kv("last_findings_clean_summary", summary)
    return summary


def export_node_shard(
    blackboard: SwarmBlackboard,
    *,
    node_id: str,
) -> Dict[str, Any]:
    """Export this computer's cleaned SQLite findings, refutations, and audited TIC set."""
    rows = blackboard.get_all_planet_candidates_raw()
    promoted_list: List[Dict[str, Any]] = []
    refutations_list: List[Dict[str, Any]] = []
    audited_tics: Set[int] = set()

    for row in rows:
        tid = _safe_int(row.get("tic_id"))
        if tid is not None and tid > 0:
            audited_tics.add(tid)
        audit = _parse_audit_dict(row.get("audit_json"))
        pkt = _extract_packet(row, audit)
        if bool(row.get("promoted")):
            promoted_list.append(_compact_finding_record(row, pkt, audit, node_id=node_id))
        elif _is_verified_refutation(row, pkt, audit):
            refutations_list.append(_compact_finding_record(row, pkt, audit, node_id=node_id))

    # Include completed astro_queue TICs as well so peer PCs skip them
    for q_tid in blackboard.list_completed_astro_tic_ids():
        if q_tid > 0:
            audited_tics.add(q_tid)

    promoted_list.sort(key=lambda x: (0 if x["novelty_status"] == "NOVEL_CANDIDATE" else 1, -(x.get("snr") or 0.0), x["tic_id"]))
    refutations_list.sort(key=lambda x: (x["tic_id"], -(x.get("snr") or 0.0)))

    return {
        "schema_version": 1,
        "node_id": node_id,
        "hostname": sanitize_clean_text(socket.gethostname() or platform.node() or "unknown"),
        "exported_at_utc": utc_now_iso(),
        "total_candidates_in_sqlite": len(rows),
        "promoted_count": len(promoted_list),
        "novel_promoted_count": sum(1 for x in promoted_list if x["novelty_status"] == "NOVEL_CANDIDATE"),
        "refutations_count": len(refutations_list),
        "audited_tic_count": len(audited_tics),
        "promoted_findings": promoted_list,
        "refutations": refutations_list,
        "audited_tic_ids": sorted(audited_tics),
    }


def _finding_quality_tuple_compact(rec: Mapping[str, Any]) -> Tuple[int, int, int, int, float, str]:
    has_tpf = 1 if _safe_float(rec.get("tpf_centroid_sigma")) is not None else 0
    has_inj = 1 if rec.get("gate2_injection_passed") is True else 0
    is_prom = 1 if bool(rec.get("promoted")) else 0
    secs = rec.get("sectors_stitched")
    n_sec = len(secs) if isinstance(secs, list) else 0
    snr = _safe_float(rec.get("snr")) or 0.0
    disc = str(rec.get("discovered_at") or "")
    return (has_tpf, has_inj, is_prom, n_sec, snr, disc)


def merge_multi_node_shards(
    shards: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Deterministically merge findings shards from N computers with fail-closed refutation dominance.

    Guarantees:
    - Same ``(tic_id, period_cluster)`` discovered on multiple PCs collapses to 1 canonical entry
      with unioned ``source_nodes`` and ``sectors_stitched``.
    - A verified false-positive refutation from ANY computer globally excludes that signal from
      ``verified_findings`` so stale nodes cannot resurrect debunked false positives.
    - Every surviving novel finding in ``verified_findings`` is re-checked against current
      fail-closed promotion gates before entering the canonical catalog.
    """
    all_refutations: List[Dict[str, Any]] = []
    all_promoted: List[Dict[str, Any]] = []
    global_audited_tics: Set[int] = set()
    nodes_summary: List[Dict[str, Any]] = []

    for shard in sorted(shards, key=lambda s: str(s.get("node_id") or "")):
        nid = str(shard.get("node_id") or "unknown")
        nodes_summary.append(
            {
                "node_id": nid,
                "hostname": str(shard.get("hostname") or nid),
                "exported_at_utc": str(shard.get("exported_at_utc") or ""),
                "total_candidates_in_sqlite": _safe_int(shard.get("total_candidates_in_sqlite")) or 0,
                "promoted_count": _safe_int(shard.get("promoted_count")) or 0,
                "novel_promoted_count": _safe_int(shard.get("novel_promoted_count")) or 0,
                "refutations_count": _safe_int(shard.get("refutations_count")) or 0,
                "audited_tic_count": _safe_int(shard.get("audited_tic_count")) or 0,
            }
        )
        for tid_raw in shard.get("audited_tic_ids") or []:
            ti = _safe_int(tid_raw)
            if ti is not None and ti > 0:
                global_audited_tics.add(ti)
        for ref in shard.get("refutations") or []:
            if isinstance(ref, Mapping) and _safe_int(ref.get("tic_id")):
                rec = dict(ref)
                src_nodes = set(str(x) for x in (rec.get("source_nodes") or []) if str(x).strip()) | {nid}
                rec["source_nodes"] = sorted(src_nodes)
                all_refutations.append(rec)
        for prom in shard.get("promoted_findings") or []:
            if isinstance(prom, Mapping) and _safe_int(prom.get("tic_id")):
                rec = dict(prom)
                src_nodes = set(str(x) for x in (rec.get("source_nodes") or []) if str(x).strip()) | {nid}
                rec["source_nodes"] = sorted(src_nodes)
                all_promoted.append(rec)

    def _cluster_records(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_tic: Dict[int, List[Dict[str, Any]]] = {}
        for r in records:
            by_tic.setdefault(int(r["tic_id"]), []).append(r)
        merged_out: List[Dict[str, Any]] = []
        for _tid, group in sorted(by_tic.items()):
            clusters: List[List[Dict[str, Any]]] = []
            for rec in group:
                p = _safe_float(rec.get("period_days"))
                placed = False
                for cl in clusters:
                    if periods_match_or_alias(p, _safe_float(cl[0].get("period_days"))):
                        cl.append(rec)
                        placed = True
                        break
                if not placed:
                    clusters.append([rec])
            for cl in clusters:
                cl_sorted = sorted(cl, key=_finding_quality_tuple_compact, reverse=True)
                best = dict(cl_sorted[0])
                nodes_u: Set[str] = set()
                secs_u: Set[int] = set()
                reasons_u: List[str] = []
                for item in cl_sorted:
                    for n in item.get("source_nodes") or []:
                        if str(n).strip():
                            nodes_u.add(str(n))
                    for s in item.get("sectors_stitched") or []:
                        si = _safe_int(s)
                        if si is not None and si > 0:
                            secs_u.add(si)
                    for rtag in item.get("failure_reasons") or []:
                        rs = str(rtag)
                        if rs and rs not in reasons_u:
                            reasons_u.append(rs)
                best["source_nodes"] = sorted(nodes_u)
                if secs_u:
                    best["sectors_stitched"] = sorted(secs_u)
                best["failure_reasons"] = reasons_u
                merged_out.append(best)
        return merged_out

    merged_refutations = _cluster_records(all_refutations)
    merged_promoted_raw = _cluster_records(all_promoted)

    # Index refutations by tic_id for fail-closed dominance check
    ref_by_tic: Dict[int, List[Dict[str, Any]]] = {}
    for ref in merged_refutations:
        ref_by_tic.setdefault(int(ref["tic_id"]), []).append(ref)

    verified_findings: List[Dict[str, Any]] = []
    suppressed_by_fleet_refutation: List[Dict[str, Any]] = []

    for cand in merged_promoted_raw:
        tid = int(cand["tic_id"])
        cp = _safe_float(cand.get("period_days"))
        # Fail-closed: if ANY peer PC proved this (tic_id, period) is a false positive, suppress it!
        matched_ref = next(
            (r for r in ref_by_tic.get(tid, []) if periods_match_or_alias(cp, _safe_float(r.get("period_days")))),
            None,
        )
        if matched_ref is not None:
            suppressed_by_fleet_refutation.append(
                {
                    "tic_id": tid,
                    "target_name": cand.get("target_name"),
                    "period_days": cp,
                    "refuted_by_nodes": matched_ref.get("source_nodes"),
                    "refutation_status": matched_ref.get("novelty_status"),
                    "failure_reasons": matched_ref.get("failure_reasons"),
                }
            )
            continue

        # Also re-check current fail-closed gates on every merged candidate so stale PCs can't sneak in EBs
        still_ok, new_nov, reasons, _gates = _revet_promoted_row(cand, cand)
        if not still_ok:
            suppressed_by_fleet_refutation.append(
                {
                    "tic_id": tid,
                    "target_name": cand.get("target_name"),
                    "period_days": cp,
                    "refuted_by_nodes": cand.get("source_nodes"),
                    "refutation_status": new_nov,
                    "failure_reasons": reasons,
                }
            )
            continue

        cand["novelty_status"] = new_nov
        verified_findings.append(cand)

    verified_findings.sort(
        key=lambda x: (
            0 if x.get("novelty_status") == "NOVEL_CANDIDATE" else 1,
            -(_safe_float(x.get("snr")) or 0.0),
            int(x["tic_id"]),
        )
    )
    novel_count = sum(1 for x in verified_findings if x.get("novelty_status") == "NOVEL_CANDIDATE")

    return {
        "schema_version": 1,
        "updated_at_utc": utc_now_iso(),
        "node_count": len(nodes_summary),
        "global_audited_tic_count": len(global_audited_tics),
        "verified_promoted_count": len(verified_findings),
        "verified_novel_count": novel_count,
        "global_refutations_count": len(merged_refutations),
        "suppressed_stale_promotions": suppressed_by_fleet_refutation,
        "nodes": nodes_summary,
        "verified_findings": verified_findings,
        "refutations": merged_refutations,
        "audited_tic_ids": sorted(global_audited_tics),
    }


def render_findings_catalog_markdown(catalog: Mapping[str, Any]) -> str:
    """Render a clean, GitHub-friendly Markdown dashboard for the deduplicated multi-PC catalog."""
    lines: List[str] = [
        "# ACDSO Multi-Computer Verified Exoplanet Findings Catalog",
        "",
        f"- **Last Synchronized (UTC)**: {sanitize_clean_text(str(catalog.get('updated_at_utc') or utc_now_iso()))}",
        f"- **Participating Computers**: {catalog.get('node_count', 0)}",
        f"- **Unique Stars Audited (Fleet Total)**: {catalog.get('global_audited_tic_count', 0)}",
        f"- **Verified Promoted Candidates**: {catalog.get('verified_promoted_count', 0)} (Novel: {catalog.get('verified_novel_count', 0)})",
        f"- **Verified False-Positive Refutations**: {catalog.get('global_refutations_count', 0)}",
        "",
        "## Verified Promoted Candidates (Deduplicated & Fail-Closed Cleaned)",
        "",
    ]

    findings = catalog.get("verified_findings") or []
    if findings:
        lines.append(
            "| TIC ID | Target | Sectors | Period (d) | Depth (ppm) | SNR | Tr | Tmag | R* (Rsun) | RUWE | Rp | LC / TPF sigma | Status | Nodes |"
        )
        lines.append("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
        for f in findings:
            secs = ",".join(str(s) for s in (f.get("sectors_stitched") or [])) or str(f.get("sector") or "-")
            p_str = f"{float(f['period_days']):.4f}" if _safe_float(f.get("period_days")) is not None else "-"
            d_str = f"{float(f['depth_ppm']):.0f}" if _safe_float(f.get("depth_ppm")) is not None else "-"
            snr_str = f"{float(f['snr']):.1f}" if _safe_float(f.get("snr")) is not None else "-"
            ntr_str = str(f.get("n_transits") if f.get("n_transits") is not None else "-")
            tmag_str = f"{float(f['tmag']):.2f}" if _safe_float(f.get("tmag")) is not None else "-"
            rs_str = f"{float(f['stellar_radius_rsun']):.2f}" if _safe_float(f.get("stellar_radius_rsun")) is not None else "-"
            ruwe_str = f"{float(f['gaia_ruwe']):.2f}" if _safe_float(f.get("gaia_ruwe")) is not None else "-"
            rp_rj = _safe_float(f.get("implied_rp_rjup"))
            rp_re = _safe_float(f.get("implied_rp_rearth"))
            if rp_re is not None and rp_re >= 10.0 and rp_rj is not None:
                rp_str = f"{rp_rj:.2f} Rj"
            elif rp_re is not None:
                rp_str = f"{rp_re:.2f} Re"
            else:
                rp_str = "-"
            lc_s = _safe_float(f.get("centroid_sigma"))
            tpf_s = _safe_float(f.get("tpf_centroid_sigma"))
            cent_str = f"{lc_s:.2f} / {tpf_s:.2f}" if (lc_s is not None and tpf_s is not None) else (
                f"{lc_s:.2f} / -" if lc_s is not None else "-"
            )
            nov = sanitize_clean_text(str(f.get("novelty_status") or ""))
            match = sanitize_clean_text(str(f.get("exofop_match") or ""))
            status_str = f"{nov} ({match})" if match else nov
            nodes_str = ", ".join(sanitize_clean_text(str(n)) for n in (f.get("source_nodes") or []))
            lines.append(
                f"| {f['tic_id']} | {sanitize_clean_text(str(f.get('target_name') or ''))} | {secs} | "
                f"{p_str} | {d_str} | {snr_str} | {ntr_str} | {tmag_str} | {rs_str} | {ruwe_str} | "
                f"{rp_str} | {cent_str} | {status_str} | {nodes_str} |"
            )
    else:
        lines.append("_No verified promoted candidates yet._")

    lines.extend(["", "## Multi-Computer Fleet Nodes", ""])
    nodes = catalog.get("nodes") or []
    if nodes:
        lines.append("| Node ID | Host | SQLite Rows | Promoted (Novel) | Unique Audited TICs | Last Sync (UTC) |")
        lines.append("|---|---|---:|---:|---:|---|")
        for n in nodes:
            lines.append(
                f"| {sanitize_clean_text(str(n.get('node_id') or ''))} | "
                f"{sanitize_clean_text(str(n.get('hostname') or ''))} | "
                f"{n.get('total_candidates_in_sqlite', 0)} | "
                f"{n.get('promoted_count', 0)} ({n.get('novel_promoted_count', 0)}) | "
                f"{n.get('audited_tic_count', 0)} | "
                f"{sanitize_clean_text(str(n.get('exported_at_utc') or ''))} |"
            )
    else:
        lines.append("_No nodes synced yet._")

    lines.append("")
    return "\n".join(lines)


def import_fleet_catalog_to_blackboard(
    blackboard: SwarmBlackboard,
    catalog: Mapping[str, Any],
    *,
    local_node_id: str,
    import_peer_audited_tics: bool = True,
) -> Dict[str, int]:
    """Import peer PCs' verified findings, global refutations, and audited TICs into local SQLite."""
    now = utc_now_iso()
    local_rows = blackboard.get_all_planet_candidates_raw()
    by_tic: Dict[int, List[Dict[str, Any]]] = {}
    for r in local_rows:
        by_tic.setdefault(int(r["tic_id"]), []).append(dict(r))

    imported_findings = 0
    demoted_by_peer = 0

    # 1. Apply global peer refutations (fail-closed)
    for ref in catalog.get("refutations") or []:
        if not isinstance(ref, Mapping):
            continue
        tid = _safe_int(ref.get("tic_id"))
        if tid is None:
            continue
        rp = _safe_float(ref.get("period_days"))
        ref_nodes = [str(n) for n in (ref.get("source_nodes") or [])]
        for lrow in by_tic.get(tid, []):
            if not bool(lrow.get("promoted")):
                continue
            if periods_match_or_alias(_safe_float(lrow.get("period_days")), rp):
                aud = _parse_audit_dict(lrow.get("audit_json"))
                aud["refuted_by_fleet_sync"] = {
                    "synced_at_utc": now,
                    "refuted_by_nodes": ref_nodes,
                    "refutation_status": ref.get("novelty_status"),
                    "failure_reasons": ref.get("failure_reasons"),
                }
                new_status = sanitize_clean_text(str(ref.get("novelty_status") or "FALSE_POSITIVE_FLEET_REFUTED"))
                blackboard.update_planet_candidate_clean_state(
                    int(lrow["id"]),
                    gate0_pass=bool(ref.get("gate0_pass")),
                    gate1_pass=bool(ref.get("gate1_pass")),
                    gate2_pass=False,
                    promoted=False,
                    novelty_status=new_status,
                    audit_json=strict_json_dumps(aud),
                )
                lrow["promoted"] = 0
                demoted_by_peer += 1

    # 2. Import peer verified discoveries not already present locally
    for cand in catalog.get("verified_findings") or []:
        if not isinstance(cand, Mapping):
            continue
        tid = _safe_int(cand.get("tic_id"))
        if tid is None:
            continue
        src_nodes = [str(n) for n in (cand.get("source_nodes") or [])]
        if local_node_id in src_nodes:
            # Already originated from or merged with this node
            continue
        cp = _safe_float(cand.get("period_days"))
        already_local = any(
            bool(lr.get("promoted")) and periods_match_or_alias(_safe_float(lr.get("period_days")), cp)
            for lr in by_tic.get(tid, [])
        )
        if already_local:
            continue
        audit_payload = {
            "packet": dict(cand),
            "vetting": {
                "engine": "acdso.swarm.fleet_sync",
                "gate0_pass": bool(cand.get("gate0_pass", True)),
                "gate1_pass": bool(cand.get("gate1_pass", True)),
                "gate2_pass": bool(cand.get("gate2_pass", True)),
                "promoted": True,
                "failure_reasons": [],
            },
            "source_nodes": src_nodes,
            "imported_from_fleet_utc": now,
        }
        blackboard.record_planet_candidate(
            {
                "tic_id": tid,
                "target_name": str(cand.get("target_name") or f"TIC {tid}"),
                "sector": _safe_int(cand.get("sector")) or 0,
                "period_days": cp,
                "t0_btjd": _safe_float(cand.get("t0_btjd")),
                "duration_days": _safe_float(cand.get("duration_days")),
                "depth_ppm": _safe_float(cand.get("depth_ppm")),
                "snr": _safe_float(cand.get("snr")),
                "spn": _safe_float(cand.get("spn")),
                "sde": _safe_float(cand.get("sde")),
                "n_transits": _safe_int(cand.get("n_transits")),
                "odd_even_sigma": _safe_float(cand.get("odd_even_sigma")),
                "secondary_snr": _safe_float(cand.get("secondary_snr")),
                "centroid_sigma": _safe_float(cand.get("centroid_sigma")),
                "gate0_pass": True,
                "gate1_pass": True,
                "gate2_pass": True,
                "promoted": True,
                "novelty_status": str(cand.get("novelty_status") or "NOVEL_CANDIDATE"),
                "exofop_match": cand.get("exofop_match"),
                "repo_report_dir": cand.get("repo_report_dir"),
                "discovered_at": str(cand.get("discovered_at") or now),
                "audit_json": audit_payload,
            }
        )
        imported_findings += 1

    # 3. Record peer-audited TIC IDs as completed in local astro_queue so PCs partition work
    peer_tics_marked = 0
    if import_peer_audited_tics:
        remote_tics = [
            int(t) for t in (catalog.get("audited_tic_ids") or []) if _safe_int(t) is not None and int(t) > 0
        ]
        if remote_tics:
            peer_tics_marked = blackboard.mark_peer_audited_tics(remote_tics)

    return {
        "imported_findings": imported_findings,
        "demoted_by_peer_refutation": demoted_by_peer,
        "peer_audited_tics_marked": peer_tics_marked,
    }


def _read_all_node_shards(nodes_dir: Path) -> List[Dict[str, Any]]:
    shards: List[Dict[str, Any]] = []
    if not nodes_dir.is_dir():
        return shards
    for p in sorted(nodes_dir.glob("*.json")):
        if not p.is_file():
            continue
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(obj, Mapping) and obj.get("node_id"):
                shards.append(dict(obj))
        except (OSError, json.JSONDecodeError):
            continue
    return shards


def _write_catalog_bundle(
    docs_dir: Path,
    *,
    node_id: str,
    node_shard: Mapping[str, Any],
) -> Tuple[Dict[str, Any], List[Path]]:
    """Write this node's shard, merge all peer shards, and emit canonical JSON + Markdown files."""
    nodes_dir = docs_dir / NODES_SUBDIR_NAME
    nodes_dir.mkdir(parents=True, exist_ok=True)

    node_path = nodes_dir / f"{node_id}.json"
    node_path.write_text(strict_json_dumps(node_shard, indent=2) + "\n", encoding="utf-8")
    validate_repo_artifact(node_path)

    all_shards = _read_all_node_shards(nodes_dir)
    catalog = merge_multi_node_shards(all_shards)

    # Split audited_tic_ids into audited_tics.json so findings_catalog.json stays sleek & readable
    audited_ids = list(catalog.get("audited_tic_ids") or [])
    catalog_light = {k: v for k, v in catalog.items() if k != "audited_tic_ids"}

    cat_json_path = docs_dir / FINDINGS_CATALOG_JSON_NAME
    cat_md_path = docs_dir / FINDINGS_CATALOG_MD_NAME
    audited_json_path = docs_dir / AUDITED_TICS_JSON_NAME

    cat_json_path.write_text(strict_json_dumps(catalog_light, indent=2) + "\n", encoding="utf-8")
    cat_md_path.write_text(render_findings_catalog_markdown(catalog_light), encoding="utf-8")
    audited_json_path.write_text(
        strict_json_dumps(
            {
                "schema_version": 1,
                "updated_at_utc": catalog["updated_at_utc"],
                "global_audited_tic_count": len(audited_ids),
                "audited_tic_ids": audited_ids,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for fp in (cat_json_path, cat_md_path, audited_json_path):
        validate_repo_artifact(fp)

    return catalog, [node_path, cat_json_path, cat_md_path, audited_json_path]


def sync_findings_with_github(
    blackboard: SwarmBlackboard,
    *,
    local_root: Path,
    repo_root: Path,
    publisher: Optional[SwarmReportPublisher] = None,
    node_id: Optional[str] = None,
    publish_branch: str = DEFAULT_PUBLISH_BRANCH,
    expected_remote_slug: str = DEFAULT_EXPECTED_REMOTE_SLUG,
    push: bool = True,
    clean_local: bool = True,
    requeue_missing_tpf: bool = True,
    import_remote: bool = True,
    max_push_attempts: int = 3,
) -> Dict[str, Any]:
    """Full end-to-end multi-computer SQLite clean, dedupe, cross-node merge & GitHub sync.

    Never writes raw ``.sqlite3`` files to Git, strictly enforces repository boundary
    verification, and resolves concurrent multi-PC pushes by fetching and deterministically
    re-merging all per-node shards (zero git merge conflicts).
    """
    resolved_node = resolve_node_id(local_root, node_id)
    verify_repository_boundary(repo_root, expected_remote_slug)

    pub = publisher or SwarmReportPublisher(
        local_root=local_root,
        repo_root=repo_root,
        expected_remote_slug=expected_remote_slug,
        publish_branch=publish_branch,
        auto_git_commit=True,
        auto_git_push=push,
        use_publish_worktree=True,
    )

    clean_summary: Optional[Dict[str, Any]] = None
    if clean_local:
        clean_summary = clean_and_dedupe_blackboard(
            blackboard,
            requeue_missing_tpf=requeue_missing_tpf,
            prune_duplicate_rows=True,
        )

    node_shard = export_node_shard(blackboard, node_id=resolved_node)

    # Always write a local disk mirror of the cleaned catalog inside local_root/reports/findings_sync
    local_sync_dir = Path(local_root) / "findings_sync"
    local_sync_dir.mkdir(parents=True, exist_ok=True)
    _local_cat, _ = _write_catalog_bundle(local_sync_dir, node_id=resolved_node, node_shard=node_shard)

    with pub._lock:
        pub.verify_boundary()
        wt_dir = pub._ensure_publish_worktree()

        committed = False
        pushed = False
        commit_sha: Optional[str] = None
        git_note = ""
        final_catalog: Dict[str, Any] = _local_cat

        for attempt in range(1, max(1, int(max_push_attempts)) + 1):
            # Pull latest remote branch state cleanly so all peer node shards are visible
            if push:
                fetch_proc = _run_git(
                    wt_dir,
                    ["fetch", "origin", publish_branch],
                    check=False,
                    timeout_sec=45.0,
                )
                if fetch_proc.returncode == 0:
                    rem_exists = _run_git(
                        wt_dir,
                        ["show-ref", "--verify", "--quiet", f"refs/remotes/origin/{publish_branch}"],
                        check=False,
                    )
                    if rem_exists.returncode == 0:
                        _run_git(wt_dir, ["reset", "--hard", f"origin/{publish_branch}"], check=True)

            docs_dir = wt_dir / REPO_DOCS_REL
            final_catalog, written_paths = _write_catalog_bundle(
                docs_dir,
                node_id=resolved_node,
                node_shard=node_shard,
            )

            # Mirror canonical catalog into repo_root/docs/autonomous_discoveries too (non-invasive)
            repo_docs = Path(repo_root) / REPO_DOCS_REL
            repo_docs.mkdir(parents=True, exist_ok=True)
            for wp in written_paths:
                rel = wp.relative_to(wt_dir)
                dst = Path(repo_root) / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(wp, dst)

            _run_git(wt_dir, ["add", "--", REPO_DOCS_REL.as_posix()], check=True)
            staged_proc = _run_git(wt_dir, ["diff", "--cached", "--name-only"], check=True)
            staged_files = [ln.strip() for ln in staged_proc.stdout.splitlines() if ln.strip()]

            if not staged_files:
                sha_p = _run_git(wt_dir, ["rev-parse", "HEAD"], check=False)
                commit_sha = sha_p.stdout.strip() if sha_p.returncode == 0 else None
                git_note = "Catalog already up to date on GitHub."
                pushed = push
                break

            # Strict artifact & prefix audit before committing
            allowed_prefix = REPO_DOCS_REL.as_posix() + "/"
            for rel_s in staged_files:
                norm_rel = rel_s.replace("\\", "/")
                if not norm_rel.startswith(allowed_prefix):
                    _run_git(wt_dir, ["reset", "--", REPO_DOCS_REL.as_posix()], check=False)
                    raise RuntimeError(f"Refused to stage out-of-scope file during findings sync: {norm_rel}")
                fp = wt_dir / norm_rel
                if fp.exists():
                    validate_repo_artifact(fp)

            msg = (
                f"chore(swarm): sync cleaned deduped findings from {resolved_node} "
                f"(verified={final_catalog['verified_promoted_count']}, "
                f"novel={final_catalog['verified_novel_count']}, "
                f"audited={final_catalog['global_audited_tic_count']})"
            )
            clean_msg = sanitize_clean_text(msg).replace("`", "'")
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".txt",
                prefix="acdso_sync_",
                delete=False,
            ) as fh:
                fh.write(clean_msg + "\n")
                msg_path = Path(fh.name)
            try:
                _run_git(wt_dir, ["commit", "-F", str(msg_path)], check=True)
            finally:
                try:
                    msg_path.unlink()
                except OSError:
                    pass

            committed = True
            commit_sha = _run_git(wt_dir, ["rev-parse", "HEAD"], check=True).stdout.strip()

            if not push:
                git_note = f"Committed cleaned fleet catalog locally on branch {publish_branch}."
                break

            push_proc = _run_git(
                wt_dir,
                ["push", "-u", "origin", publish_branch],
                check=False,
                timeout_sec=120.0,
            )
            if push_proc.returncode == 0:
                pushed = True
                git_note = f"Synced & pushed to origin/{publish_branch} (attempt {attempt})."
                break
            git_note = f"Push attempt {attempt} rejected: {push_proc.stderr.strip()[:250]}"

    # Import peer discoveries, refutations, and audited TICs back into local SQLite
    import_summary: Dict[str, int] = {
        "imported_findings": 0,
        "demoted_by_peer_refutation": 0,
        "peer_audited_tics_marked": 0,
    }
    if import_remote:
        import_summary = import_fleet_catalog_to_blackboard(
            blackboard,
            final_catalog,
            local_node_id=resolved_node,
            import_peer_audited_tics=True,
        )

    result: Dict[str, Any] = {
        "ok": True,
        "synced_at_utc": utc_now_iso(),
        "node_id": resolved_node,
        "publish_branch": publish_branch,
        "committed": committed,
        "pushed": pushed,
        "commit_sha": commit_sha,
        "git_message": git_note,
        "clean_summary": clean_summary,
        "import_summary": import_summary,
        "fleet": {
            "node_count": final_catalog.get("node_count", 1),
            "global_audited_tic_count": final_catalog.get("global_audited_tic_count", 0),
            "verified_promoted_count": final_catalog.get("verified_promoted_count", 0),
            "verified_novel_count": final_catalog.get("verified_novel_count", 0),
            "global_refutations_count": final_catalog.get("global_refutations_count", 0),
            "nodes": final_catalog.get("nodes", []),
        },
        "local_catalog_json": str(local_sync_dir / FINDINGS_CATALOG_JSON_NAME),
        "repo_catalog_md": str(Path(repo_root) / REPO_DOCS_REL / FINDINGS_CATALOG_MD_NAME),
        "github_catalog_url": f"https://github.com/{expected_remote_slug}/blob/{publish_branch}/{REPO_DOCS_REL.as_posix()}/{FINDINGS_CATALOG_MD_NAME}",
    }
    blackboard.set_kv("last_findings_sync_status", result)
    return result
