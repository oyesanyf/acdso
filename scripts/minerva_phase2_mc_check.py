#!/usr/bin/env python3
"""MINERvA Phase 2 MC Cross-Check, Nuclear Target Separation & Real GEANT4 24x24 Runner.

Calls ``src/acdso/physics/`` production modules directly (``targets.py``,
``minerva_phase2.py``, ``io.py``, ``root6_bridge.py``, ``unfolding.py``,
``cross_section_gates.py``) with zero duplicated physics or unfolding logic:
  - Streams Playlist 1A Data + GENIE 2.12.6 (+ MnvTune v1 if present) MC out-of-core
    using real ``MasterAnaDev`` branches and the separate ``Truth`` TTree denominator.
  - Executes the shared event loop over downstream active ``Tracker_CH`` and upstream
    passive nuclear targets (``Target1``..``Target5``, ``WaterTarget_H2O``) with
    US/DS CH plastic sideband subtraction and MC ``mc_targetZ`` bleed-through checks.
  - Computes Gate 1 Data vs. GENIE 2.12 overlay comparisons & ratio panels for
    ``E_nu_reco = E_mu + E_recoil`` (against constrained ME NuMI flux), inclusive
    ``p_T``, ``p_parallel``, ``theta_mu``, ``W_exp``, and ``E_recoil``, plus Gate 1
    inclusive ``d sigma / dp_T`` validation.
  - Compiles & plots published nuclear-target baselines (``NukeCC1pip``, ``CCinc``,
    ``CCDIS``, ``CC0pi``, ``NukeCC0pi_2D``, ``CCcoh``) alongside MC predictions.
  - Populates the real GEANT4 24x24 response matrix (replacing the Phase 1
    parameterized placeholder), freezes ``(T, theta)`` thresholds and the
    ``MasterAnaDev_proton_score1`` PID cut, runs Gate 2 split-half + alternate-model
    closure (Wiener-SVD ``+ A_C`` primary vs. Iterative D'Agostini), and enforces
    fail-closed blinding unless BOTH Gate 1 and Gate 2 pass on real MC.
  - Publishes self-contained outputs under ``--outdir`` (default ``docs/minerva_phase2``)
    and optionally mirrors organized run outputs under ``--reports-run-dir``.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from acdso.physics import (  # noqa: E402
    DEFAULT_TRACKER_CH_N_NUCLEONS,
    MINERVA_TARGET_REGIONS,
    detect_root6_environment,
    inspect_minerva_anatuple,
    run_minerva_phase2_pipeline,
    run_root6_cpp_harvester,
)

DEFAULT_DATA_PATH = Path(r"C:\dataset\minerva\opendata_root\MasterAnaDev_data_AnaTuple_run00010066_Playlist.root")
DEFAULT_OPENDATA_DIR = Path(r"C:\dataset\minerva\opendata_root")
DEFAULT_FLUX_PATH = Path(r"C:\dataset\minerva\flux\MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root")
DEFAULT_CHANNELS_DIR = Path(r"C:\dataset\minerva\channels")
DEFAULT_OUTDIR = _REPO_ROOT / "docs" / "minerva_phase2"

_REMOTE_PREFIXES = ("root://", "http://", "https://", "s3://", "gs://")


def _is_remote_uri(raw: str) -> bool:
    return raw.startswith(_REMOTE_PREFIXES)


def _sanitize_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _extract_mc_paths_from_manifest(manifest_path: Path) -> List[str]:
    """Read MC file paths or URIs from a manifest JSON written by pull_minerva_phase2_data.py."""
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, dict):
        return []

    candidates: List[str] = []
    for key in ("mc_files", "local_files", "files", "outputs", "entries"):
        val = payload.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    candidates.append(item.strip())
                elif isinstance(item, dict):
                    for subk in ("local_path", "subset_path", "path", "filepath", "file", "uri"):
                        sv = item.get(subk)
                        if isinstance(sv, str) and sv.strip():
                            candidates.append(sv.strip())
                            break
    for key in ("local_path", "subset_path", "mc_path", "output_path", "filepath", "uri"):
        sv = payload.get(key)
        if isinstance(sv, str) and sv.strip():
            candidates.append(sv.strip())

    resolved: List[str] = []
    for cand in candidates:
        if _is_remote_uri(cand):
            resolved.append(cand)
        else:
            p = Path(cand)
            if not p.is_absolute():
                p = (manifest_path.parent / p).resolve()
            if p.is_file() and p.suffix.lower() == ".root" and p.stat().st_size > 0:
                resolved.append(str(p))
    return list(dict.fromkeys(resolved))


def discover_mc_inputs(
    mc_args: Optional[Sequence[str]],
    search_dir: Path,
) -> List[str]:
    """Resolve explicit ``--mc`` inputs or auto-discover real Playlist 1A MC on disk.

    Fails loudly if no real MC file or manifest entry exists — never fabricates MC.
    """
    if mc_args:
        resolved: List[str] = []
        for raw in mc_args:
            item = str(raw).strip()
            if not item:
                continue
            if _is_remote_uri(item):
                resolved.append(item)
                continue
            p = Path(item)
            if p.is_file():
                if p.suffix.lower() == ".json":
                    found = _extract_mc_paths_from_manifest(p)
                    if not found:
                        raise FileNotFoundError(f"Manifest JSON contains no valid MC ROOT paths: {p}")
                    resolved.extend(found)
                else:
                    resolved.append(str(p))
            elif p.is_dir():
                matches = sorted(
                    m for m in p.glob("MasterAnaDev_mc_*.root") if m.is_file() and m.stat().st_size > 0
                )
                if not matches:
                    raise FileNotFoundError(f"No MasterAnaDev_mc_*.root files found inside directory: {p}")
                resolved.extend(str(m) for m in matches)
            elif any(ch in item for ch in ("*", "?", "[")):
                parent = p.parent if str(p.parent) not in ("", ".") else Path.cwd()
                matches = sorted(m for m in parent.glob(p.name) if m.is_file() and m.stat().st_size > 0)
                if not matches:
                    raise FileNotFoundError(f"No MC ROOT files matched pattern: {item}")
                resolved.extend(str(m) for m in matches)
            else:
                raise FileNotFoundError(f"MC file not found: {item}")
        if resolved:
            return list(dict.fromkeys(resolved))

    # Auto-discovery in search_dir (and its parent C:\dataset\minerva)
    if search_dir.is_dir():
        primary = sorted(
            p
            for p in search_dir.glob("MasterAnaDev_mc_AnaTuple_run00110040_Playlist*.root")
            if p.is_file() and p.stat().st_size > 0
        )
        if primary:
            return [str(p) for p in primary]

        any_mc = sorted(
            p
            for p in search_dir.glob("MasterAnaDev_mc_*.root")
            if p.is_file() and p.stat().st_size > 0
        )
        if any_mc:
            return [str(p) for p in any_mc]

        for manifest_dir in (search_dir, search_dir.parent):
            if not manifest_dir.is_dir():
                continue
            for mpath in sorted(manifest_dir.glob("*manifest*.json")):
                found = _extract_mc_paths_from_manifest(mpath)
                if found:
                    return found

    raise FileNotFoundError(
        "No real Playlist 1A GENIE 2.12 MC AnaTuple found on disk.\n"
        f"Looked in: {search_dir}\n"
        "Pull or cache real Playlist 1A MC first via:\n"
        "  python scripts/pull_minerva_phase2_data.py\n"
        "or pass an explicit file/URI via --mc <path_or_root_uri>. "
        "ACDSO refuses to fabricate synthetic MC."
    )


def _fmt_float(val: Any, fmt: str = ".3f", fallback: str = "n/a") -> str:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
        return format(float(val), fmt)
    return fallback


def _proportional_truth_entry_stop(
    mc_meta: Mapping[str, Any],
    max_mc_entries: Optional[int],
) -> Optional[int]:
    """Scale Truth TTree entry_stop proportionally to MasterAnaDev entry_stop."""
    if max_mc_entries is None:
        return None
    cap = int(max_mc_entries)
    n_reco_total = int((mc_meta.get("reco_tree") or {}).get("num_entries") or 0)
    n_truth_total = int((mc_meta.get("truth_tree") or {}).get("num_entries") or 0)
    if n_reco_total > 0 and n_truth_total > 0:
        return max(1, int(round(float(cap) * float(n_truth_total) / float(n_reco_total))))
    return cap


def render_phase2_readme(
    results: Mapping[str, Any],
    *,
    region: str,
    region_mode: str,
    topic_cleared: Optional[bool] = None,
) -> str:
    """Render a self-contained Phase 2 Markdown report for Fermilab collaborators."""
    data_meta = results.get("data_meta") or {}
    mc_meta = results.get("mc_meta") or {}
    pot = results.get("pot") or {}
    flux = results.get("flux_info") or {}
    g0 = results.get("gate0") or {}
    g1 = results.get("gate1") or {}
    g2 = results.get("gate2") or {}
    blind = results.get("blinding_status") or {}
    shared = results.get("shared_nuclear_targets") or {}
    nsuite = results.get("published_nuclear_suite") or {}
    g4 = results.get("geant4_diagnostics") or {}
    r6 = results.get("root6_harvester") or {}
    figs = results.get("figures") or {}

    is_blinded = bool(blind.get("blinded", True))
    tune_branches = mc_meta.get("mnvtune_v1_weight_branches") or []
    mc_name = Path(str(mc_meta.get("filepath", "Playlist1A_MC"))).name
    data_name = Path(str(data_meta.get("filepath", "Playlist1A_DATA"))).name

    lines: List[str] = [
        "# MINERvA Phase 2 Multiplicity & Nuclear-Target Analysis Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Primary Region:** `{region}` (`region_mode={region_mode}`)",
        f"- **Data Sample:** `{data_name}` (`entries={(data_meta.get('reco_tree') or {}).get('num_entries', 'n/a')}`, `POT_Used={_fmt_float(pot.get('data_POT_Used'), '.6e')}`)",
        f"- **MC Sample:** `{mc_name}` (`genie_base_mc_present={mc_meta.get('genie_base_mc_present')}`, `mnvtune_v1_weights_present={mc_meta.get('mnvtune_v1_weights_present')}`, `Truth` entries=`{(mc_meta.get('truth_tree') or {}).get('num_entries', 'n/a')}`, `POT_Used={_fmt_float(pot.get('mc_POT_Used'), '.6e')}`, `pot_scale={_fmt_float(pot.get('pot_scale'), '.6e')}`)",
        f"- **Response Matrix Source:** `{results.get('matrix_source', 'real_geant4_24x24')}` *(replaces the Phase 1 parameterized migration matrix placeholder with the real GEANT4 24x24 response matrix from Playlist 1A MC)*",
        f"- **Multiplicity Blinding Status:** `{'BLINDED (FAIL-CLOSED)' if is_blinded else 'UNBLINDED (GATES 1 & 2 PASSED)'}`",
        "",
    ]
    if tune_branches:
        lines.append(f"- **Detected MnvTune v1 Weight Branches:** `{', '.join(str(b) for b in tune_branches)}`")
        lines.append("")

    if r6:
        lines.extend(
            [
                "## Native ROOT6 / MAT Harvester Status",
                "",
                f"- **Executed:** `{r6.get('executed', False)}` | **Backend:** `{r6.get('backend', 'uproot_awkward_portable')}`",
                f"- **Detail:** {r6.get('note', 'See minerva_phase2_results.json for ROOT6 environment diagnostics.')}",
                "",
            ]
        )

    g0_det = g0.get("details") or {}
    g0_topic = bool(g0_det.get("topic_cleared") if topic_cleared is None else topic_cleared)
    g0_adv = bool(g0_det.get("advisory", True))
    g0_note = (
        f" (`gate0_advisory={g0_adv}, topic_cleared={g0_topic}`"
        + (
            " — `--topic-cleared` flag set"
            if g0_topic
            else " — pass `--topic-cleared` once MINERvA Open Data topic is cleared"
        )
        + ")"
    )
    lines.extend(
        [
            "## Stop/Go Gate Summary & Blinding Enforcement",
            "",
            "| Gate | Status | Summary |",
            "| :--- | :---: | :--- |",
            f"| **Gate 0** *(Advisory Branch & Provenance)* | `{'PASS' if g0.get('passed') else 'FAIL/ADVISORY'}` | {g0.get('summary', '')}{g0_note} |",
        ]
    )
    g1_v = (g1.get("reference_comparison") or {}).get("gate1_verdict") or {}
    g2_nch = results.get("gate2_N_ch") or g2.get("n_ch_gate2") or {}
    lines.append(
        f"| **Gate 1** *(Inclusive $d\\sigma/dp_T$ Reproduction)* | `{'PASS' if g1_v.get('passed') else 'FAIL'}` | {g1_v.get('summary', 'See gate_artifacts/')} |"
    )
    lines.append(
        f"| **Gate 2 (`N_p`)** *(Real GEANT4 24x24 Wiener-SVD Closure)* | `{'PASS' if g2.get('passed') else 'FAIL'}` | {g2.get('summary', '')} |"
    )
    if g2_nch:
        lines.append(
            f"| **Gate 2 (`N_ch`)** *(Real GEANT4 24x24 Charged-Hadron Closure)* | `{'PASS' if g2_nch.get('passed') else 'FAIL'}` | {g2_nch.get('summary', '')} |"
        )
    lines.append(
        f"| **Blinding Guard** | `{'LOCKED' if is_blinded else 'OPEN'}` | {blind.get('fail_closed_verification', 'Blocking gates: ' + str(blind.get('blocking_gates', [])))} |"
    )
    lines.append("")

    # Section 1: Gate 1 Data vs GENIE 2.12 MC
    obs = g1.get("observables") or {}
    lines.extend(
        [
            "## 1. Gate 1: Playlist 1A Data vs. GENIE 2.12 MC & Constrained ME NuMI Flux",
            "",
            f"- **Constrained ME NuMI Flux (`{flux.get('key', 'flux_ch;1')}`):** Mean $E_\\nu = {_fmt_float(flux.get('mean_energy_gev'))}$ GeV, Peak $E_\\nu = {_fmt_float(flux.get('peak_energy_gev'))}$ GeV, $\\int \\Phi = {_fmt_float(flux.get('integrated_flux_cm2_per_pot'), '.4e')}\\ \\mathrm{{cm}}^2/\\mathrm{{POT}}$.",
            "- **Neutrino Energy Reconstruction:** $E_{\\nu,\\text{reco}} = E_\\mu + E_{\\text{recoil}}$ from `MasterAnaDev_leptonE[:, 3]` + `recoilE_SplineCorrected` with `MasterAnaDev_recoil_E` / `recoil_summed_energy` fallback (matching `MASTERANADEV_BRANCH_ALIASES[\"recoil_e\"]` and `CVUniverse.h`).",
            "",
            "| Observable | Bins | $\\chi^2$ | DoF | $\\chi^2 / \\text{DoF}$ | Data Total | MC Base (POT-Scaled) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ok, olabel in (
        ("enu_reco", "$E_{\\nu,\\text{reco}}$ (GeV)"),
        ("muon_pt", "Inclusive $p_{T,\\mu}$ (GeV/c)"),
        ("muon_pz", "Inclusive $p_{\\parallel,\\mu}$ (GeV/c)"),
        ("muon_theta", "Inclusive $\\theta_\\mu$ (deg)"),
        ("w_exp", "Hadronic Mass $W_{\\exp}$ (GeV)"),
        ("recoil_e", "Recoil Energy $E_{\\text{recoil}}$ (GeV)"),
    ):
        o = obs.get(ok)
        if not isinstance(o, dict):
            continue
        d_tot = sum(float(v) for v in (o.get("data_counts") or []))
        m_tot = sum(float(v) for v in (o.get("mc_base_pot_scaled") or []))
        lines.append(
            f"| {olabel} | {o.get('n_bins', 0)} | {_fmt_float(o.get('chi2'), '.2f')} | {o.get('dof', 0)} | **{_fmt_float(o.get('reduced_chi2'), '.2f')}** | {d_tot:,.1f} | {m_tot:,.1f} |"
        )

    ref_cmp = g1.get("reference_comparison") or {}
    if ref_cmp:
        g1_c2 = ((g1_v.get("details") or {}).get("chi2_summary") or {})
        g1_abs = g1_c2.get("absolute") or {}
        g1_shp = g1_c2.get("shape_only") or {}
        ex_1pip = ref_cmp.get("exclusive_1pip_crosscheck") or {}
        ex_c2 = ex_1pip.get("chi2_summary") or {}
        ex_abs = ex_c2.get("absolute") or {}
        ex_shp = ex_c2.get("shape_only") or {}
        lines.extend(
            [
                "",
                f"- **Gate 1 Inclusive Cross-Check (`{ref_cmp.get('reference_name', '')}`):** {len(ref_cmp.get('measured_inclusive_xsec') or [])} $p_{{T,\\mu}}$ bins, apples-to-apples Data vs. GENIE 2.12 MC `reduced_chi2 = {_fmt_float(g1_abs.get('reduced_chi2'), '.3f')}` (shape-only `reduced_chi2 = {_fmt_float(g1_shp.get('reduced_chi2'), '.3f')}`, verdict=`{'PASS' if g1_v.get('passed') else 'FAIL'}`).",
            ]
        )
        if ex_1pip:
            lines.append(
                f"- **Exclusive `NukeCC1pip` Reference Cross-Check (`{ex_1pip.get('reference_name', 'NukeCC1pip_CH_ptmu')}`):** $W_{{\\exp}} < {ex_1pip.get('w_exp_max_gev', 1.4)}$ GeV (`michel_tag_applied={ex_1pip.get('michel_tag_applied')}`), Data counts=`{sum(float(v) for v in (ex_1pip.get('data_counts') or [])):.1f}`, MC POT-scaled=`{sum(float(v) for v in (ex_1pip.get('mc_counts_pot_scaled') or [])):.1f}`, absolute `reduced_chi2 = {_fmt_float(ex_abs.get('reduced_chi2'), '.2f')}`, shape-only `reduced_chi2 = {_fmt_float(ex_shp.get('reduced_chi2'), '.2f')}`."
            )
    lines.append("")

    # Section 2: Shared Nuclear Target Loop & Sideband Subtraction
    lines.extend(
        [
            "## 2. Shared Event Loop: CH Tracker vs. Passive Nuclear Targets & Sideband Subtraction",
            "",
            "Both downstream active `Tracker_CH` (`5980 <= vtx_z <= 8422` mm) and upstream passive nuclear targets (`Target1`–`Target5`, with `Target 3` at `4890.0 <= z <= 4990.0` mm, `WaterTarget_H2O`, hexagonal apothem `<= 850` mm, 25 mm seam buffer) execute inside the same `targets.py` event loop using MC-calibrated US/DS CH plastic sideband scales.",
            "",
        ]
    )
    sb_data = shared.get("sideband_subtraction_data") or {}
    mc_sb_scales = shared.get("mc_sideband_scales") or {}
    if sb_data:
        lines.extend(
            [
                "| Passive Target Region | Raw Data | US/DS Scale (`us` / `ds`) | US/DS CH Background | Net Target Yield (+/- Total Unc) | Background Fraction |",
                "| :--- | ---: | :---: | ---: | ---: | ---: |",
            ]
        )
        for rk, sinfo in sb_data.items():
            sc = mc_sb_scales.get(rk) or {}
            sc_str = f"`{_fmt_float(sc.get('us_scale', sinfo.get('us_scale')), '.3f')}` / `{_fmt_float(sc.get('ds_scale', sinfo.get('ds_scale')), '.3f')}`"
            lines.append(
                f"| `{rk}` | {_fmt_float(sinfo.get('total_raw'), '.1f')} | {sc_str} | {_fmt_float(sinfo.get('total_background'), '.1f')} | {_fmt_float(sinfo.get('total_net'), '.1f')} +/- {_fmt_float(sinfo.get('total_uncertainty_sum'), '.1f')} | {100.0 * float(sinfo.get('background_fraction') or 0.0):.1f}% |"
            )
        lines.append("")

    if shared.get("water_target_note") or shared.get("water_target_empty_in_mc"):
        lines.append(
            f"- **Playlist 1A `WaterTarget_H2O` Provenance (`empty_in_mc={bool(shared.get('water_target_empty_in_mc', False))}`):** "
            "Playlist 1A MC has zero `mc_targetZ == 8` (H2O/O16) events inside the passive `5170..5420` mm `WaterTarget_H2O` window (empty-water target configuration), distinct from `mc_targetZ == 8` oxygen nuclei present elsewhere in the detector (e.g. epoxy/CH/ecals)."
        )
        lines.append("")

    bleed = shared.get("bleed_through_diagnostics") or {}
    if bleed:
        per_reg = bleed.get("per_region") or {}
        tracker_reg = per_reg.get("Tracker_CH") or {}
        tracker_purity = tracker_reg.get("region_purity")
        target_p_strs = [
            f"`{rk}`={_fmt_float((per_reg.get(rk) or {}).get('region_purity'), '.3f')}"
            for rk in (
                "Target1_Fe",
                "Target1_Pb",
                "Target2_Fe",
                "Target2_Pb",
                "Target3_C",
                "Target3_Fe",
                "Target3_Pb",
                "Target4_Pb",
                "Target5_Fe",
                "Target5_Pb",
            )
            if rk in per_reg
        ]
        target_summary = f"; passive purities: {', '.join(target_p_strs)}" if target_p_strs else ""
        lines.append(
            f"- **MC Bleed-Through & `mc_targetZ` Check:** evaluated across `{bleed.get('n_events', 'n/a')}` MC selected events (`Tracker_CH` region purity `{_fmt_float(tracker_purity, '.3f')}`, `CH` bleed-through `{_fmt_float(tracker_reg.get('ch_bleed_through_fraction'), '.3f')}`{target_summary})."
        )
        lines.append("")

    # Section 3: Published Nuclear Target Comparisons
    lines.extend(
        [
            "## 3. Published MINERvA Nuclear-Target Baselines & MC Cross-Checks",
            "",
            f"- **Compiled Channels:** `NukeCC1pip` ({len((nsuite.get('nukecc1pip') or {}).get('targets') or {})} targets), `CCinc` ({len((nsuite.get('ccinc') or {}).get('vs_x') or {})} nuclei vs. x), `CCDIS` ({len((nsuite.get('ccdis') or {}).get('vs_x') or {})} nuclei vs. x), `CC0pi` ({len((nsuite.get('cc0pi') or {}).get('vs_Q2') or {})} nuclei vs. $Q^2$), `NukeCC0pi_2D` (present=`{(nsuite.get('nukecc0pi_2d') or {}).get('present')}`), `CCcoh` ({len((nsuite.get('cccoh') or {}).get('tables') or {})} tables).",
            f"- **Target-Flux Matching (`NukeCC0pi_2D`):** {(nsuite.get('nukecc0pi_2d') or {}).get('target_flux_matched_ch_note', '')}",
            "",
        ]
    )

    # Section 4: Real GEANT4 24x24 Response Matrix, Threshold Freeze & Gate 2 Closure
    eff_c_np = g4.get("efficiency_contract_N_p") or {}
    eff_c_nch = g4.get("efficiency_contract_N_ch") or {}
    wcheck = g4.get("wiener_svd_24x24_crosscheck") or {}
    wcheck_nch = g4.get("wiener_svd_24x24_crosscheck_N_ch") or {}
    p_freeze = g4.get("proton_threshold_freeze") or {}
    pi_freeze = g4.get("pion_threshold_freeze") or {}
    pid_opt = g4.get("proton_score_optimization") or {}
    p_ke = p_freeze.get("frozen_ke_threshold_mev", p_freeze.get("recommended_ke_min_mev"))
    pi_ke = pi_freeze.get("frozen_ke_threshold_mev", pi_freeze.get("recommended_ke_min_mev"))
    g2_stab_np = (g2.get("details") or {}).get("stability_diagnostics") or {}
    g2_stab_nch = (g2_nch.get("details") or {}).get("stability_diagnostics") or {}
    kappa_val = wcheck.get("condition_number")
    kappa_str = (
        _fmt_float(kappa_val, ".2f")
        if kappa_val is not None
        else "n/a (singular)"
    )
    kappa_nch_val = wcheck_nch.get("condition_number")
    kappa_nch_str = (
        _fmt_float(kappa_nch_val, ".2f")
        if kappa_nch_val is not None
        else "n/a (singular)"
    )
    lines.extend(
        [
            "## 4. Real GEANT4 24x24 Response Matrix, Threshold Freeze & Gate 2 Closure",
            "",
            "> **Matrix Provenance Replacement:** Phase 1 used a parameterized 24x24 migration matrix placeholder solely for numeric readiness checks. Here in Phase 2, that placeholder is **completely replaced** by the real GEANT4 $24 \\times 24$ response matrix accumulated from Playlist 1A MC (`Truth` TTree efficiency denominator + `MasterAnaDev` reco migration without double-counting).",
            "",
            f"- **Two-Tree Efficiency Contract (`N_p`):** `valid={eff_c_np.get('valid')}`, `efficiency in [0, 1]={eff_c_np.get('efficiency_in_unit_interval')}`, `migration <= truth={eff_c_np.get('migration_le_truth')}`, range `[{_fmt_float(eff_c_np.get('min_efficiency'))}, {_fmt_float(eff_c_np.get('max_efficiency'))}]`.",
            f"- **Two-Tree Efficiency Contract (`N_ch`):** `valid={eff_c_nch.get('valid')}`, `efficiency in [0, 1]={eff_c_nch.get('efficiency_in_unit_interval')}`, `migration <= truth={eff_c_nch.get('migration_le_truth')}`, range `[{_fmt_float(eff_c_nch.get('min_efficiency'))}, {_fmt_float(eff_c_nch.get('max_efficiency'))}]`.",
            f"- **Frozen Proton Threshold (`T_p, theta_p`):** frozen `T_p >= {_fmt_float(p_ke, '.1f')}` MeV (plateau active eff `{_fmt_float(p_freeze.get('plateau_active_efficiency'), '.3f')}`, blind zone `70-110 deg` excluded).",
            f"- **Frozen Pion Threshold (`T_pi, theta_pi`):** frozen `T_pi >= {_fmt_float(pi_ke, '.1f')}` MeV (plateau active eff `{_fmt_float(pi_freeze.get('plateau_active_efficiency'), '.3f')}`).",
            f"- **Optimized `prong_part_score` / `MasterAnaDev_proton_score1` Cut:** threshold `= {_fmt_float(pid_opt.get('optimal_threshold'), '.2f')}` (eff={_fmt_float(pid_opt.get('optimal_efficiency'))}, purity={_fmt_float(pid_opt.get('optimal_purity'))}).",
            f"- **Gate 2 Stability (`N_p`):** `passed={g2.get('passed')}`, `min_diag={_fmt_float(g2_stab_np.get('min_diagonal_fraction'))}`, `mean_diag={_fmt_float(g2_stab_np.get('mean_diagonal_fraction'))}`, action=`{(g2.get('details') or {}).get('recommended_action', 'n/a')}`.",
            f"- **Gate 2 Stability (`N_ch`):** `passed={g2_nch.get('passed')}`, `min_diag={_fmt_float(g2_stab_nch.get('min_diagonal_fraction'))}`, `mean_diag={_fmt_float(g2_stab_nch.get('mean_diagonal_fraction'))}`, action=`{(g2_nch.get('details') or {}).get('recommended_action', 'n/a')}`.",
            f"- **Wiener-SVD (`+ A_C`) vs. D'Agostini (`N_p`):** condition number $\\kappa(R) = {kappa_str}$, $\\|U R - A_C\\|_\\infty = {_fmt_float(wcheck.get('ac_operator_identity_max_err'), '.2e')}$, effective DOF = `{_fmt_float(wcheck.get('wiener_effective_dof'), '.2f')} / 24`, D'Agostini max rel. bias = `{_fmt_float(wcheck.get('dagostini_4iter_max_rel_bias'), '.4f')}`.",
            f"- **Wiener-SVD (`+ A_C`) vs. D'Agostini (`N_ch`):** condition number $\\kappa(R) = {kappa_nch_str}$, $\\|U R - A_C\\|_\\infty = {_fmt_float(wcheck_nch.get('ac_operator_identity_max_err'), '.2e')}$, effective DOF = `{_fmt_float(wcheck_nch.get('wiener_effective_dof'), '.2f')} / 24`, D'Agostini max rel. bias = `{_fmt_float(wcheck_nch.get('dagostini_4iter_max_rel_bias'), '.4f')}`.",
            "",
        ]
    )

    if figs:
        lines.extend(["## 5. Generated Phase 2 Figures", ""])
        for k_fig, p_fig in figs.items():
            fname = Path(str(p_fig)).name
            lines.append(f"### `{k_fig}`")
            lines.append("")
            lines.append(f"![{k_fig}](./figures/{fname})")
            lines.append("")

    return "\n".join(lines)


def _mirror_directory_tree(src_dir: Path, dst_dir: Path) -> None:
    """Copy self-contained Phase 2 artifacts from src_dir to dst_dir cleanly."""
    if src_dir.resolve() == dst_dir.resolve():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        target = dst_dir / item.name
        if item.is_dir():
            shutil.copytree(str(item), str(target), dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(str(item), str(target))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute MINERvA Phase 2 MC cross-checks, nuclear target separation, and Gate 1/2 closure."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to Playlist 1A Data AnaTuple (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--mc",
        nargs="*",
        default=None,
        help=(
            "Playlist 1A MC AnaTuple path(s), glob, remote root:// URI, or manifest JSON. "
            "If omitted, auto-discovers MasterAnaDev_mc_AnaTuple_run00110040_Playlist*.root "
            "or pull manifest under C:\\dataset\\minerva\\opendata_root\\."
        ),
    )
    parser.add_argument(
        "--region",
        type=str,
        default="tracker_ch",
        choices=sorted(MINERVA_TARGET_REGIONS.keys()),
        help="Primary detector region for Gate 1 & 24x24 response matrix (default: tracker_ch).",
    )
    parser.add_argument(
        "--region-mode",
        type=str,
        default="all",
        choices=("tracker_ch", "nuclear_targets", "all"),
        help="Shared event-loop region mode (default: all).",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=DEFAULT_OUTDIR,
        help=f"Self-contained Phase 2 output directory (default: {DEFAULT_OUTDIR}).",
    )
    parser.add_argument(
        "--reports-run-dir",
        type=Path,
        default=None,
        help="Optional organized run directory under reports/runs/ to mirror Phase 2 deliverables.",
    )
    parser.add_argument(
        "--root6-harvester",
        action="store_true",
        help="Execute native C++17 ROOT6/MAT harvester alongside uproot streaming if available.",
    )
    parser.add_argument(
        "--flux",
        type=Path,
        default=DEFAULT_FLUX_PATH,
        help=f"Constrained ME NuMI flux ROOT file (default: {DEFAULT_FLUX_PATH}).",
    )
    parser.add_argument(
        "--channels-dir",
        type=Path,
        default=DEFAULT_CHANNELS_DIR,
        help=f"Published MINERvA nuclear-target channels directory (default: {DEFAULT_CHANNELS_DIR}).",
    )
    parser.add_argument(
        "--max-mc-entries",
        type=int,
        default=None,
        help="Optional cap on MasterAnaDev MC entries; Truth TTree cap scales proportionally by Truth/MasterAnaDev entry ratio.",
    )
    parser.add_argument(
        "--max-data-entries",
        type=int,
        default=None,
        help="Optional cap on Data entries read.",
    )
    parser.add_argument(
        "--step-size",
        type=str,
        default="50 MB",
        help="Uproot bounded streaming chunk size (default: 50 MB).",
    )
    parser.add_argument(
        "--unfolding",
        type=str,
        default="wiener_svd",
        choices=("wiener_svd", "dagostini"),
        help="Primary unfolding engine (default: wiener_svd).",
    )
    parser.add_argument(
        "--n-targets",
        type=float,
        default=DEFAULT_TRACKER_CH_N_NUCLEONS,
        help="Fiducial target nucleon count (default: TargetUtils Tracker_CH 3.23e30).",
    )
    parser.add_argument(
        "--topic-cleared",
        action="store_true",
        help="Confirm MINERvA Open Data topic clearance for Gate 0.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating Matplotlib PNG figures.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    data_path: Path = args.data
    if not data_path.is_file():
        raise FileNotFoundError(f"Playlist 1A Data AnaTuple not found: {data_path}")
    if not args.flux.is_file():
        raise FileNotFoundError(f"Constrained ME NuMI flux ROOT file not found: {args.flux}")
    if not args.channels_dir.is_dir():
        raise FileNotFoundError(f"Published MINERvA channels directory not found: {args.channels_dir}")

    mc_inputs = discover_mc_inputs(args.mc, data_path.parent)
    mc_meta = inspect_minerva_anatuple(mc_inputs[0])
    if not mc_meta.get("genie_base_mc_present"):
        raise RuntimeError(
            f"MC input {mc_inputs[0]} does not contain GENIE 2.12 base truth branches "
            "(mc_incomingE, mc_intType, mc_targetZ). Refusing to proceed with non-MC input."
        )

    outdir: Path = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)

    entry_stop_mc_reco = args.max_mc_entries
    entry_stop_mc_truth = _proportional_truth_entry_stop(mc_meta, args.max_mc_entries)

    results = run_minerva_phase2_pipeline(
        data_files=[data_path],
        mc_files=mc_inputs,
        flux_path=args.flux,
        channels_dir=args.channels_dir,
        output_dir=outdir,
        region=args.region,
        region_mode=args.region_mode,
        entry_stop_data=args.max_data_entries,
        entry_stop_mc_reco=entry_stop_mc_reco,
        entry_stop_mc_truth=entry_stop_mc_truth,
        step_size=args.step_size,
        n_targets=float(args.n_targets),
        unfolding_method=args.unfolding,
        gate0_advisory=True,
        topic_cleared=bool(args.topic_cleared),
        generate_plots=not bool(args.no_plots),
    )

    if args.root6_harvester:
        root6_env = detect_root6_environment(_REPO_ROOT)
        if root6_env.get("harvester_ready"):
            r6_dir = outdir / "root6_harvester"
            mc_local = [Path(m) for m in mc_inputs if not _is_remote_uri(m)]
            mc_r6 = (
                run_root6_cpp_harvester(
                    input_files=mc_local,
                    output_dir=r6_dir / "mc",
                    region=args.region_mode,
                    max_events=args.max_mc_entries,
                )
                if mc_local
                else None
            )
            data_r6 = run_root6_cpp_harvester(
                input_files=[data_path],
                output_dir=r6_dir / "data",
                region=args.region_mode,
                max_events=args.max_data_entries,
            )
            results["root6_harvester"] = {
                "executed": True,
                "backend": "root6_cpp",
                "note": "Executed native C++17 ROOT6 harvester for Data and MC.",
                "root6_environment": root6_env,
                "data_summary": data_r6,
                "mc_summary": mc_r6,
            }
        else:
            results["root6_harvester"] = {
                "executed": False,
                "backend": "uproot_awkward_portable",
                "note": "Native compiled ROOT6 harvester binary not present on this host; portable uproot+awkward path executed.",
                "root6_environment": root6_env,
            }
        out_json = outdir / "minerva_phase2_results.json"
        out_json.write_text(
            json.dumps(_sanitize_json(results), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    readme_path = outdir / "README.md"
    readme_path.write_text(
        render_phase2_readme(
            results,
            region=args.region,
            region_mode=args.region_mode,
            topic_cleared=bool(args.topic_cleared),
        ),
        encoding="utf-8",
    )

    if args.reports_run_dir is not None:
        _mirror_directory_tree(outdir, args.reports_run_dir)
        print(f"[OK] Mirrored Phase 2 run deliverables to: {args.reports_run_dir}")

    print(f"[OK] Phase 2 results JSON: {outdir / 'minerva_phase2_results.json'}")
    print(f"[OK] Phase 2 report README: {readme_path}")
    print(f"[OK] Blinding status: blinded={results['blinding_status']['blinded']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
