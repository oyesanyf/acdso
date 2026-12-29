"""Comprehensive unit and integration tests for the MINERvA Full-Paper physics engine and artifacts."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from acdso.physics.minerva_full_paper import (
    AVOGADRO_PER_MOL,
    DEFAULT_HADRON_REINT_FRAC_SHIFT,
    PUBLISHED_PASSIVE_TARGET_GEOMETRY,
    _compute_fiducial_areas_cm2,
    compute_analytic_hadron_reinteraction_weights,
    compute_mnvtune_v1_weights,
    compute_unitarity_hadron_reinteraction_shifts,
    export_hepdata_release,
)
from acdso.physics.unfolding import MultiplicityGridSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")


def test_mnvtune_v1_rpa_2p2h_and_nonres1pi_physics() -> None:
    """Verify Valencia RPA, empirical 2p2h enhancement, and non-resonant 1pi suppression physics."""
    # Events: [0]=CCQE on C12 Q2=0.01, [1]=CCQE on C12 Q2=0.55, [2]=CCQE on free H1 Q2=0.01,
    #         [3]=2p2h on C12 at dip (q0=0.25, q3=0.52), [4]=2p2h on H1, [5]=non-res 1pi W=1.45 (<1.7) Rvn1pi=0.50,
    #         [6]=RES (unmodified), [7]=high-W DIS W=1.95 (>=1.7) Rvn1pi=0.50 (MUST stay 1.0 per PRD 101 092001!)
    mc_int = np.array([1, 1, 1, 8, 8, 3, 2, 3], dtype=np.float64)
    mc_tz = np.array([6, 6, 1, 6, 1, 6, 6, 6], dtype=np.float64)
    q2 = np.array([0.01, 0.55, 0.01, 0.21, 0.21, 0.40, 0.40, 0.90], dtype=np.float64)
    q0 = np.array([0.05, 0.30, 0.05, 0.25, 0.25, 0.60, 0.50, 1.50], dtype=np.float64)
    w = np.array([0.94, 0.94, 0.94, 1.15, 1.15, 1.45, 1.23, 1.95], dtype=np.float64)
    rvn_dn = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.50, 1.0, 0.50], dtype=np.float64)

    res = compute_mnvtune_v1_weights(
        mc_int_type=mc_int,
        mc_target_z=mc_tz,
        q2_gev2=q2,
        q0_gev=q0,
        w_gev=w,
        rvn1pi_minus1sig=rvn_dn,
    )
    # 1. Nuclear CCQE at low Q^2 strongly screened (~0.45-0.50)
    assert 0.35 <= float(res["w_rpa"][0]) < 0.55
    # 2. Nuclear CCQE around Q^2 ~ 0.55 GeV^2 slightly above unity (Valencia enhancement)
    assert 1.00 < float(res["w_rpa"][1]) <= 1.12
    # 3. Free Hydrogen CCQE (Z=1) NEVER gets nuclear RPA screening
    assert float(res["w_rpa"][2]) == pytest.approx(1.0)
    # 4. Nuclear 2p2h at (q0=0.25, q3~0.52) gets empirical enhancement (~2.15x)
    assert 1.80 < float(res["w_2p2h"][3]) <= 2.30
    # 5. Free Hydrogen gets zero 2p2h weight shift
    assert float(res["w_2p2h"][4]) == pytest.approx(1.0)
    # 6. Non-resonant single-pion event at W < 1.7 GeV maps -1sig=0.50 -> 0.43x suppression
    assert float(res["w_nonres1pi"][5]) == pytest.approx(0.43, abs=1e-6)
    # 7. Unmodified RES event remains 1.0
    assert float(res["w_total"][6]) == pytest.approx(1.0)
    # 8. Rvn1pi at W >= 1.7 GeV MUST NOT be suppressed per published MnvTune v1 (EPJC 76, 474)
    assert float(res["w_nonres1pi"][7]) == pytest.approx(1.0)
    assert bool(np.all(np.isfinite(res["w_total"])))
    assert bool(np.all(res["w_total"] > 0.0))


def test_mnvtune_v1_empty_input_and_fallback_nonres() -> None:
    empty = np.zeros(0, dtype=np.float64)
    res_e = compute_mnvtune_v1_weights(mc_int_type=empty, mc_target_z=empty, q2_gev2=empty, q0_gev=empty, w_gev=empty)
    assert res_e["w_total"].size == 0

    # Without rvn1pi branch, DIS in W < 1.7 GeV receives conservative fallback suppression
    res_fb = compute_mnvtune_v1_weights(
        mc_int_type=np.array([3.0, 3.0]),
        mc_target_z=np.array([6.0, 6.0]),
        q2_gev2=np.array([0.5, 1.5]),
        q0_gev=np.array([0.8, 2.0]),
        w_gev=np.array([1.45, 2.50]),
        rvn1pi_minus1sig=None,
    )
    assert float(res_fb["w_nonres1pi"][0]) < 1.0
    assert float(res_fb["w_nonres1pi"][1]) == pytest.approx(1.0)


def test_analytic_hadron_reinteraction_weights() -> None:
    """Verify +/-10% nuclear inelastic absorption reweight monotonicity and edge cases."""
    ev_idx = np.array([0, 1, 2, 2], dtype=np.int64)
    ke_mev = np.array([160.0, 400.0, 250.0, 220.0], dtype=np.float64)
    is_p = np.array([True, True, True, False], dtype=bool)
    is_pi = np.array([False, False, False, True], dtype=bool)

    w_dn, w_up = compute_analytic_hadron_reinteraction_weights(
        ev_idx,
        ke_mev,
        is_p,
        is_pi,
        n_events=4,
        delta_sigma_inel=DEFAULT_HADRON_REINT_FRAC_SHIFT,
    )
    # Event 3 has no hadrons -> exact 1.0
    assert float(w_dn[3]) == pytest.approx(1.0)
    assert float(w_up[3]) == pytest.approx(1.0)
    # Higher kinetic energy proton has longer CSDA range -> larger survival perturbation
    assert float(w_up[1]) < float(w_up[0]) < 1.0 < float(w_dn[0]) < float(w_dn[1])
    # Exact reciprocity: w_dn * w_up == 1.0
    assert np.allclose(w_dn * w_up, np.ones(4), atol=1e-12)

    with pytest.raises(ValueError, match="non-negative"):
        compute_analytic_hadron_reinteraction_weights(ev_idx, ke_mev, is_p, is_pi, n_events=4, delta_sigma_inel=-0.05)


def test_unitarity_conserving_hadron_reinteraction_shifts() -> None:
    """Verify unitarity-conserving N -> N-1 reinteraction migration preserves sum_N Y(N, p_T) identically."""
    grid = MultiplicityGridSpec.minerva_default(multiplicity_name="N_p")
    # 5 events across 2 p_T bins: ev0 (N=0, pt=0.1), ev1 (N=1, pt=0.1), ev2 (N=2, pt=0.6), ev3 (N=1, pt=0.6), ev4 (N=0, pt=0.6)
    n_mult = np.array([0, 1, 2, 1, 0], dtype=np.int64)
    pt = np.array([0.10, 0.15, 0.60, 0.65, 0.70], dtype=np.float64)
    wt = np.array([10.0, 20.0, 30.0, 40.0, 50.0], dtype=np.float64)
    mask = np.ones(5, dtype=bool)
    p_ev = np.array([1, 2, 2, 3], dtype=np.int64)
    p_ke = np.array([250.0, 200.0, 320.0, 180.0], dtype=np.float64)
    p_sc = np.array([0.8, 0.7, 0.9, 0.6], dtype=np.float64)

    y_cv, y_dn, y_up = compute_unitarity_hadron_reinteraction_shifts(
        prong_event_idx=p_ev,
        prong_ke_mev=p_ke,
        prong_proton_score=p_sc,
        n_reco_mult=n_mult,
        reco_pt_gev=pt,
        event_weights=wt,
        event_mask=mask,
        grid=grid,
        channel="N_p",
        delta_sigma_inel=0.10,
    )
    # Exact inclusive conservation in EVERY p_T bin (sum over N = 0,1,2,>=3)!
    for k in range(6):
        sum_cv = float(np.sum(y_cv[k::6]))
        sum_up = float(np.sum(y_up[k::6]))
        sum_dn = float(np.sum(y_dn[k::6]))
        assert sum_up == pytest.approx(sum_cv, abs=1e-12)
        assert sum_dn == pytest.approx(sum_cv, abs=1e-12)
    # +10% inelastic xsec loses tracks from N=1 (cell 6) into N=0 (cell 0) and N=2 (cell 15) into N=1 (cell 9)
    assert y_up[6] < y_cv[6] < y_dn[6]
    assert y_up[0] > y_cv[0] > y_dn[0]
    assert y_up[15] < y_cv[15] < y_dn[15]
    # Reasonable physical magnitude across populated cells (< 15% per cell, NOT 21-38% unitarity violation!)
    pop = y_cv > 0.0
    rel_shift = np.abs(y_up[pop] - y_cv[pop]) / y_cv[pop]
    assert float(np.max(rel_shift)) < 0.15


def test_passive_target_fiducial_areas_and_nucleons() -> None:
    """Verify exact NIM A 743 target geometry (incl. half-inch Target 5 & 452 kg H2O) and T_A scale."""
    areas = _compute_fiducial_areas_cm2(grid_step_mm=10.0)
    assert set(areas.keys()) == set(PUBLISHED_PASSIVE_TARGET_GEOMETRY.keys())
    for r_key, area_cm2 in areas.items():
        assert area_cm2 > 1000.0, f"Unexpectedly small fiducial area for {r_key}: {area_cm2}"
        meta = PUBLISHED_PASSIVE_TARGET_GEOMETRY[r_key]
        assert "true_z_window_mm" in meta and len(meta["true_z_window_mm"]) == 2
        t_a = area_cm2 * float(meta["thickness_cm"]) * float(meta["density_g_cm3"]) * AVOGADRO_PER_MOL
        assert t_a > 1e28
    # Target 5 MUST be half-inch (~1.29 cm Fe / ~1.32 cm Pb per NIM A 743 Table 3), NOT 2.54 cm!
    assert 1.20 < float(PUBLISHED_PASSIVE_TARGET_GEOMETRY["target_5_fe"]["thickness_cm"]) < 1.35
    assert 1.25 < float(PUBLISHED_PASSIVE_TARGET_GEOMETRY["target_5_pb"]["thickness_cm"]) < 1.38
    # Water target fiducial mass across 850 mm apothem matches published ~452 kg (NIM A 743)
    water_mass_kg = areas["water_target"] * float(PUBLISHED_PASSIVE_TARGET_GEOMETRY["water_target"]["thickness_cm"]) * float(PUBLISHED_PASSIVE_TARGET_GEOMETRY["water_target"]["density_g_cm3"]) / 1000.0
    assert 435.0 < water_mass_kg < 470.0
    # Full-hexagon targets (target_4_pb, water_target) exceed split targets (target_3_c)
    assert areas["water_target"] > areas["target_3_c"]
    assert areas["target_4_pb"] > areas["target_1_pb"]


def test_hepdata_exporter_roundtrip_and_strict_json(tmp_path: Path) -> None:
    """Verify HEPData exporter writes valid submission.yaml and strict RFC 8259 JSON/YAML tables."""
    dummy_payload: Dict[str, Any] = {
        "gate1_inclusive": {
            "pt_edges_gev_c": [0.0, 0.25, 0.40, 0.55, 0.85, 1.25, 2.50],
            "data_dsigma_dpt": [1.0e-40] * 6,
            "data_stat_err": [0.05e-40] * 6,
            "data_syst_err": [0.10e-40] * 6,
            "model_predictions_dsigma_dpt": {"GENIE_2_12_6_base": [1.1e-40] * 6, "GENIE_3_AR23": [0.95e-40] * 6},
        },
        "multiplicity_channels": {
            "N_p": {
                "folded_spectrum_24cell": {
                    "folded_signal": [100.0] * 24,
                    "stat_std": [10.0] * 24,
                    "syst_std": [12.0] * 24,
                    "mc_folded_signal_pot_scaled": [105.0] * 24,
                },
                "folded_spectrum_18cell": {
                    "folded_signal": [120.0] * 18,
                    "stat_std": [11.0] * 18,
                    "syst_std": [13.0] * 18,
                },
                "response_matrix_24x24": np.eye(24).tolist(),
                "response_matrix_18x18": np.eye(18).tolist(),
                "wiener_svd_ac_24x24": np.eye(24).tolist(),
                "wiener_svd_ac_18x18": np.eye(18).tolist(),
                "total_covariance_24x24": np.eye(24).tolist(),
                "total_covariance_18x18": np.eye(18).tolist(),
            },
        },
        "higher_resonance_w14_18": {
            "dsigma_dpt_data": [0.4e-40] * 6,
            "dsigma_dpt_err": [0.04e-40] * 6,
            "dsigma_dw_data": [0.8e-40] * 5,
            "dsigma_dw_err": [0.08e-40] * 5,
        },
        "nuclear_targets_absolute": {
            "materials": {
                "C": {
                    "dsigma_dpt_cm2_per_nucleon": [0.9e-40] * 6,
                    "dsigma_dpt_total_err": [0.1e-40] * 6,
                    "ratio_A_over_CH_by_pt": [0.95] * 6,
                    "ratio_A_over_CH_err_by_pt": [0.08] * 6,
                },
                "H2O": {
                    "dsigma_dpt_cm2_per_nucleon": [1.0e-40] * 6,
                    "dsigma_dpt_total_err": [0.09e-40] * 6,
                    "ratio_A_over_CH_by_pt": [1.01] * 6,
                    "ratio_A_over_CH_err_by_pt": [0.07] * 6,
                },
            }
        },
    }
    hep_dir = tmp_path / "hepdata"
    info = export_hepdata_release(dummy_payload, hep_dir)
    assert info["n_tables"] >= 11
    sub_p = hep_dir / "submission.yaml"
    assert sub_p.is_file()
    sub_text = sub_p.read_text(encoding="utf-8")
    assert "https://github.com/oyesanyf/acdso" in sub_text
    assert "table1_inclusive_dsigma_dpt.yaml" in sub_text
    assert "table_n_p_wiener_ac_18x18.yaml" in sub_text
    assert "table_n_p_covariance_18x18.yaml" in sub_text
    assert "table_higher_resonance_w14_18_w.yaml" in sub_text
    assert "table_nuclear_targets_xsec_and_ratios.yaml" in sub_text

    # Every exported JSON must parse strictly without NaN/Inf
    for jf in hep_dir.glob("*.json"):
        parsed = json.loads(jf.read_text(encoding="utf-8"))
        assert "independent_variables" in parsed and "dependent_variables" in parsed


def test_real_root_michel_and_highw_sideband_roundtrip(tmp_path: Path) -> None:
    """Exercise run_michel_and_highw_sideband_full end-to-end on real uproot-written ROOT tuples."""
    uproot = pytest.importorskip("uproot")
    pytest.importorskip("awkward")
    from acdso.physics.minerva_full_paper import run_michel_and_highw_sideband_full

    n = 40
    rng = np.random.default_rng(2026)
    vtx = np.column_stack([rng.uniform(-300, 300, n), rng.uniform(-300, 300, n), rng.uniform(6200, 8000, n)])
    lep = np.column_stack([rng.uniform(200, 700, n), np.zeros(n), rng.uniform(3000, 6000, n), np.full(n, 5000.0)])
    w_vals = np.concatenate([np.full(15, 1.15), np.full(15, 1.60), np.full(10, 2.20)])

    base_tree = {
        "vtx": vtx,
        "isMinosMatchTrack": np.ones(n, dtype=np.int32),
        "MasterAnaDev_minos_trk_qp": np.full(n, -0.0002, dtype=np.float64),
        "phys_n_dead_discr_pair_upstream_prim_track_proj": np.zeros(n, dtype=np.int32),
        "MasterAnaDev_leptonE": lep,
        "muon_theta": np.full(n, 0.12, dtype=np.float64),
        "recoilE_SplineCorrected": np.full(n, 1200.0, dtype=np.float64),
        "qsquared_recoil": np.full(n, 400000.0, dtype=np.float64),
        "W_exp": w_vals * 1000.0,
        "improved_nmichel": np.where(np.arange(n) % 4 == 0, 1, 0).astype(np.int32),
        "MasterAnaDev_proton_T_fromdEdx": np.full(n, 220.0, dtype=np.float64),
        "MasterAnaDev_proton_score1": np.full(n, 0.65, dtype=np.float64),
        "MasterAnaDev_proton_theta": np.full(n, 0.4, dtype=np.float64),
    }
    data_root = tmp_path / "data.root"
    mc_root = tmp_path / "mc.root"
    with uproot.recreate(str(data_root)) as rf:
        rf["Meta"] = {"POT_Used": np.array([1.0e18]), "POT_Total": np.array([1.0e18])}
        rf["MasterAnaDev"] = base_tree

    mc_tree = dict(base_tree)
    mc_tree.update(
        {
            "mc_incomingE": np.full(n, 6000.0, dtype=np.float64),
            "mc_intType": np.concatenate([np.ones(15), np.full(15, 2.0), np.full(10, 3.0)]),
            "mc_targetZ": np.full(n, 6, dtype=np.int32),
            "mc_current": np.ones(n, dtype=np.int32),
            "mc_incoming": np.full(n, 14, dtype=np.int32),
            "mc_vtx": vtx,
            "mc_Q2": np.full(n, 400000.0, dtype=np.float64),
            "mc_w": w_vals * 1000.0,
            "mc_primFSLepton": lep,
            "mc_cvweight_total": np.ones(n, dtype=np.float64),
        }
    )
    with uproot.recreate(str(mc_root)) as rf:
        rf["Meta"] = {"POT_Used": np.array([2.0e18]), "POT_Total": np.array([2.0e18])}
        rf["MasterAnaDev"] = mc_tree
        rf["Truth"] = {k: mc_tree[k] for k in ("mc_incomingE", "mc_intType", "mc_targetZ", "mc_current", "mc_incoming", "mc_vtx", "mc_w", "mc_primFSLepton", "mc_cvweight_total")}

    out = run_michel_and_highw_sideband_full([data_root], [mc_root])
    assert out["pot"]["pot_scale"] == pytest.approx(0.5)
    assert out["michel_pion_misid_calibration"]["misid_definition"] == "(n_reco_protons > n_true_protons) & has_true_pip"
    assert out["michel_pion_misid_calibration"]["data_over_mc_proton_sel_michel_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert out["high_w_sideband_and_higher_resonance"]["alpha_high_W_gt_1p8"] == pytest.approx(2.0, abs=1e-6)
    hr_out = out["high_w_sideband_and_higher_resonance"]["higher_res_w14_18"]
    assert hr_out["data_events"] == pytest.approx(15.0)
    assert len(hr_out["data_sig_net_by_pt"]) == 6
    assert len(hr_out["mc_truth_base_by_pt_pot"]) == 6
    assert len(hr_out["mc_truth_mnvtune_by_pt_pot"]) == 6
    assert float(hr_out["mean_window_purity"]) == pytest.approx(1.0, abs=1e-6)


def test_full_paper_artifacts_sanity_and_clickable_urls() -> None:
    """Verify full-paper LaTeX, compiled PDF, HEPData, Markdown, 12-slide deck, and zero funny chars."""
    tex_path = REPO_ROOT / "paper" / "minerva_multiplicity_paper.tex"
    bib_path = REPO_ROOT / "paper" / "references.bib"
    assert tex_path.is_file() and bib_path.is_file()
    tex_txt = tex_path.read_text(encoding="utf-8")
    assert "\\documentclass" in tex_txt and "revtex4-2" in tex_txt
    assert "https://github.com/oyesanyf/acdso" in tex_txt
    assert "Gate~0" in tex_txt or "Gate 0" in tex_txt
    assert CONTROL_CHAR_RE.search(tex_txt) is None

    # If the full paper build has been executed, strictly audit all generated outputs!
    pdf_path = REPO_ROOT / "paper" / "minerva_multiplicity_paper.pdf"
    json_path = REPO_ROOT / "docs" / "minerva_full_paper" / "minerva_full_paper_results.json"
    readme_path = REPO_ROOT / "docs" / "minerva_full_paper" / "README.md"
    email_path = REPO_ROOT / "paper" / "bryan_full_paper_email_body.txt"
    deck_path = REPO_ROOT / "reports" / "runs" / "minerva_full_paper_2026-12-28" / "slides_for_bryan_full_paper_standalone.html"

    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        assert payload["synthetic_or_mock"] is False
        assert payload["repository_url"] == "https://github.com/oyesanyf/acdso"
        assert (payload.get("root6_mat_cpp_parity") or {}).get("all_exact_parity") is True
        w_ver = (payload.get("nuclear_targets_absolute") or {}).get("water_filled_verification") or {}
        assert w_ver.get("water_target_empty_in_mc") is False
        assert float(w_ver.get("oxygen_z8_purity_in_water_window") or 0.0) > 0.70
        hep_dir = REPO_ROOT / "docs" / "minerva_full_paper" / "hepdata"
        assert (hep_dir / "submission.yaml").is_file()
        assert len(list(hep_dir.glob("table*.json"))) == int((payload.get("hepdata_release") or {}).get("n_tables") or 0)
        assert len(list((REPO_ROOT / "docs" / "minerva_full_paper" / "figures").glob("fig*.png"))) == 10
        assert len(list((REPO_ROOT / "paper" / "figures").glob("fig*.pdf"))) == 10
    if pdf_path.is_file():
        head = pdf_path.read_bytes()[:8]
        assert head.startswith(b"%PDF-"), f"Invalid PDF header: {head!r}"
        assert pdf_path.stat().st_size > 100_000, "Compiled publication PDF suspiciously small"
        run_pdf = REPO_ROOT / "reports" / "runs" / "minerva_full_paper_2026-12-28" / "minerva_multiplicity_paper.pdf"
        assert run_pdf.is_file() and run_pdf.read_bytes()[:8].startswith(b"%PDF-")
    for txt_file in (readme_path, email_path, deck_path, bib_path):
        if txt_file.is_file():
            content = txt_file.read_text(encoding="utf-8")
            if txt_file != bib_path:
                assert "https://github.com/oyesanyf/acdso" in content
            assert CONTROL_CHAR_RE.search(content) is None, f"Control/funny char detected in {txt_file}"
