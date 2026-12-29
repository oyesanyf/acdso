"""Comprehensive unit, physics, and artifact tests for MINERvA Internal Tech Note & Slides."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from acdso.physics.minerva_technote import (
    COLLABORATION_TERMINOLOGY_MAP,
    DEFAULT_CONSTRAINED_FLUX_PATH,
    DEFAULT_UNCONSTRAINED_FLUX_PATH,
    FULL_ME_EXPOSURE_POT,
    TECHNOTE_2D_HIGHRES_W_EDGES,
    TECHNOTE_2D_PT_EDGES,
    TECHNOTE_2D_PZ_EDGES,
    TECHNOTE_3D_PT_EDGES,
    TECHNOTE_3D_PZ_EDGES,
    TECHNOTE_7OBS_BINS,
    build_constrained_ppfx_covariance,
    compute_3d_feasibility_metrics,
    compute_differential_eff_purity_1d,
    compute_nue_flux_constraint_weights,
    compute_pid_fom_curves,
    compute_unfolding_stability_fom_table,
    extract_beam_focus_universe_ratios,
    fit_experimental_nuisance_pulls,
    load_nue_flux_constraint_curve,
    summarize_observable_with_full_cov,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]")
GATE_JARGON_RE = re.compile(r"\bGate\s*[012]\b|Gate~[012]\b", re.IGNORECASE)


def test_nue_flux_constraint_curve_and_weights_synthetic_root(tmp_path: Path) -> None:
    """Verify exact overlap rebinning, flux conservation, and MeV->GeV auto-scaling."""
    uproot = pytest.importorskip("uproot")
    unc_p = tmp_path / "unc.root"
    con_p = tmp_path / "con.root"
    # Coarse 0.5 GeV unconstrained vs fine 0.1 GeV constrained (exact 0.905 ratio everywhere)
    e_u = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 12.0], dtype=np.float64)
    v_u = np.array([1e-5, 5e-5, 1.2e-4, 1.0e-4, 3e-5], dtype=np.float64)
    e_c = np.linspace(0.0, 12.0, 61, dtype=np.float64)
    c_mid = 0.5 * (e_c[:-1] + e_c[1:])
    idx_u = np.clip(np.searchsorted(e_u, c_mid, side="right") - 1, 0, v_u.size - 1)
    v_c = v_u[idx_u] * 0.905

    with uproot.recreate(str(unc_p)) as rf:
        rf["reweightedflux_rebinned_CV_WithStatErr"] = (v_u, e_u)
    with uproot.recreate(str(con_p)) as rf:
        rf["flux_ch"] = (v_c, e_c)

    curve = load_nue_flux_constraint_curve(con_p, unc_p)
    assert curve["global_ratio_con_over_unc"] == pytest.approx(0.905, abs=1e-9)
    assert curve["peak_2_to_8_gev_ratio"] == pytest.approx(0.905, abs=1e-9)
    assert curve["flux_conservation_rel_diff"] < 1e-12

    w_gev = compute_nue_flux_constraint_weights(np.array([1.5, 3.2, 5.8, 7.1, 15.0]), curve=curve)
    assert np.allclose(w_gev, 0.905, atol=1e-9)
    # MeV auto-scaling check
    w_mev = compute_nue_flux_constraint_weights(np.array([3200.0, 5800.0, 7100.0]), curve=curve)
    assert np.allclose(w_mev, 0.905, atol=1e-9)


def test_real_fermilab_nue_flux_files_when_present() -> None:
    """When Fermilab ME NuMI flux files are present locally, verify exact 2-8 GeV constraint ratio."""
    if not (DEFAULT_CONSTRAINED_FLUX_PATH.is_file() and DEFAULT_UNCONSTRAINED_FLUX_PATH.is_file()):
        pytest.skip("Local Fermilab ME NuMI flux files not mounted in CI environment")
    pytest.importorskip("uproot")
    curve = load_nue_flux_constraint_curve(DEFAULT_CONSTRAINED_FLUX_PATH, DEFAULT_UNCONSTRAINED_FLUX_PATH)
    assert 0.895 <= float(curve["peak_2_to_8_gev_ratio"]) <= 0.915
    assert 0.895 <= float(curve["global_ratio_con_over_unc"]) <= 0.915
    assert float(curve["flux_conservation_rel_diff"]) < 1e-5


def test_beam_focus_fixed_point_decoding_and_constrained_ppfx_covariance() -> None:
    """Verify 1e7 fixed-point decoding of mc_wgt_Flux_BeamFocus and PSD constrained PPFX cov."""
    rng = np.random.default_rng(123)
    bf_raw = (1.0 + rng.normal(0.0, 0.03, size=(20, 50))) * 1e7
    chunk = {"mc_wgt_Flux_BeamFocus": bf_raw}
    ratios, n_u, diag = extract_beam_focus_universe_ratios(chunk, {"mc_wgt_Flux_BeamFocus"}, 20, max_universes=30)
    assert ratios is not None and n_u == 30
    assert diag["fixed_point_1e7_decoded"] is True
    assert diag["non_unity"] is True
    assert 0.85 < float(np.median(ratios)) < 1.15

    cv = np.array([100.0, 250.0, 400.0, 300.0, 150.0, 50.0], dtype=np.float64)
    # Construct 100 universes with ~8% norm spread + ~2% shape tilt
    norm_u = rng.normal(1.0, 0.08, size=(100, 1))
    tilt = np.linspace(-0.025, 0.025, 6)[None, :] * rng.normal(0.0, 1.0, size=(100, 1))
    ppfx_u = cv[None, :] * (norm_u + tilt)
    bf_u = cv[None, :] * (1.0 + 0.015 * np.linspace(-1.0, 1.0, 6)[None, :] * rng.normal(0.0, 1.0, size=(50, 1)))

    res = build_constrained_ppfx_covariance(cv, ppfx_u, constrained_norm_frac_err=0.033, beam_focus_universes=bf_u)
    cov_c = res["cov_constrained"]
    assert cov_c.shape == (6, 6)
    assert np.allclose(cov_c, cov_c.T, atol=1e-12)
    eigs = np.linalg.eigvalsh(cov_c)
    assert float(np.min(eigs)) >= -1e-9
    # Constrained fractional error must be strictly smaller than ~8% unconstrained PPFX!
    assert float(np.mean(res["constrained_frac_err_by_bin"])) < float(np.mean(res["unconstrained_frac_err_by_bin"]))
    assert len(res["shape_templates"]) == 3


def test_diagnostic_gaussian_nuisance_pull_fit_woodbury_identity() -> None:
    """Verify closed-form Gaussian pull fit satisfies exact Woodbury identity and PSD post-fit cov."""
    m0 = np.array([1000.0, 2000.0, 2500.0, 1800.0, 900.0, 400.0], dtype=np.float64)
    s0 = 0.033 * m0  # Flux norm
    s1 = np.array([-30.0, -40.0, 10.0, 45.0, 35.0, 20.0], dtype=np.float64)  # Tilt
    s2 = np.array([15.0, -25.0, -35.0, 20.0, 25.0, 10.0], dtype=np.float64)  # Recoil shift
    S = np.column_stack([s0, s1, s2])
    true_theta = np.array([0.8, -0.5, 0.4], dtype=np.float64)
    d = m0 + S @ true_theta

    res = fit_experimental_nuisance_pulls(
        data_counts=d,
        mc_counts=m0,
        data_var=d,
        mc_stat_var=0.5 * m0,
        shift_templates=S,
        parameter_names=["flux_norm", "shape_tilt", "recoil_scale"],
    )
    assert res["diagnostic_only"] is True
    # Exact Woodbury identity: chi2_post_total == chi2_prefit_fullcov!
    assert res["woodbury_identity_abs_diff"] < 1e-9
    assert res["chi2_postfit_data_stat"] < res["chi2_prefit_stat_only"]
    # Post-fit uncertainty must be strictly constrained (<= 1.0 sigma prior)
    for p in res["pulls"]:
        assert 0.0 < float(p["post_fit_err_sigma"]) <= 1.0 + 1e-12
    assert float(res["theta_hat"][0]) > 0.0


def test_differential_eff_purity_pid_foms_and_stability_table() -> None:
    """Verify bounded Clopper-Pearson differential eff/purity, 3 PID FOM curves, and stability FOM."""
    edges = [0.0, 1.0, 2.0, 3.0, 4.0]
    res_ep = compute_differential_eff_purity_1d(
        eff_num=[40.0, 80.0, 70.0, 30.0],
        eff_den=[100.0, 100.0, 100.0, 100.0],
        pur_num=[40.0, 80.0, 70.0, 30.0],
        pur_den=[50.0, 90.0, 80.0, 40.0],
        edges=edges,
        variable_name="test_var",
    )
    assert all(0.0 <= v <= 1.0 for v in res_ep["efficiency"])
    assert all(0.0 <= v <= 1.0 for v in res_ep["purity"])
    assert res_ep["overall_efficiency"] == pytest.approx(220.0 / 400.0)
    assert res_ep["overall_purity"] == pytest.approx(220.0 / 260.0)

    # PID FOM scan with true protons peaking at high score and background at low score
    thrs = np.linspace(0.0, 1.0, 11)
    tp_h = np.array([2, 3, 5, 10, 15, 25, 40, 50, 40, 10], dtype=np.float64)
    bg_h = np.array([80, 60, 40, 20, 10, 5, 3, 2, 1, 0], dtype=np.float64)
    foms = compute_pid_fom_curves(thrs, tp_h, bg_h, pot_scale=0.75, frozen_cut=0.30)
    assert foms["opt_fom3_eff_x_pur2"]["threshold"] >= foms["opt_fom1_eff_x_pur"]["threshold"] - 1e-9
    assert len(foms["curve"]) == 10
    assert 0.0 < float(foms["at_frozen_cut"]["fom1_eff_x_pur"]) <= 1.0

    stab = compute_unfolding_stability_fom_table(
        [
            {"proton_ke_min_mev": 150.0, "grid_18": {"mean_diag_np0": 0.69, "mean_diag_np1": 0.31, "mean_diag_np2p": 0.07, "min_diag_np2p": 0.06, "condition_number": 170.0}, "reco_np_ge2_signal_pot": 400.0, "reco_np_ge2_bg_pot": 1200.0},
            {"proton_ke_min_mev": 125.0, "grid_18": {"mean_diag_np0": 0.68, "mean_diag_np1": 0.32, "mean_diag_np2p": 0.08, "min_diag_np2p": 0.065, "condition_number": 155.0}, "reco_np_ge2_signal_pot": 500.0, "reco_np_ge2_bg_pot": 1400.0},
        ]
    )
    assert [r["proton_ke_min_mev"] for r in stab] == [125.0, 150.0]
    assert stab[0]["high_n_stat_power_s_over_sqrt_sb"] > stab[1]["high_n_stat_power_s_over_sqrt_sb"]
    assert stab[0]["passes_unfolding_diag_0p40"] is False


def test_3d_feasibility_and_observable_summary() -> None:
    """Verify exact 11.83x full-ME exposure scaling in 3D feasibility metrics and observable cov."""
    counts = np.full((3, 4, 6), 20.0, dtype=np.float64)
    counts[0] = 500.0
    counts[1] = 100.0
    counts[2] = 15.0
    data_pot = 8.968946226551533e19
    f3 = compute_3d_feasibility_metrics(counts, data_pot_1a=data_pot, full_me_pot=FULL_ME_EXPOSURE_POT)
    assert f3["n_cells"] == 72
    assert f3["full_me_exposure_scale"] == pytest.approx(FULL_ME_EXPOSURE_POT / data_pot, rel=1e-9)
    # 15 * 11.83 = 177.4 > 50, so all 72 cells exceed 50 events at full ME exposure!
    assert f3["playlist_1a_summary"]["cells_gt_50"] == 48
    assert f3["full_me_projected_summary"]["cells_gt_50"] == 72
    assert f3["full_me_projected_summary"]["cells_gt_200"] == 48

    obs = summarize_observable_with_full_cov(
        name="enu_reco",
        unit="GeV",
        edges=[0.0, 2.0, 4.0, 6.0, 8.0],
        data_counts=np.array([100.0, 500.0, 600.0, 300.0]),
        data_sumw2=np.array([100.0, 500.0, 600.0, 300.0]),
        mc_counts=np.array([102.0, 495.0, 605.0, 298.0]),
        mc_stat_var=np.array([50.0, 250.0, 300.0, 150.0]),
        syst_cov=np.diag([25.0, 400.0, 600.0, 200.0]),
    )
    assert obs["chi2_summary"]["abs_reduced_chi2"] < 0.5
    assert len(COLLABORATION_TERMINOLOGY_MAP) == 4
    assert len(TECHNOTE_7OBS_BINS) == 7
    assert len(TECHNOTE_2D_PT_EDGES) == 7 and len(TECHNOTE_2D_PZ_EDGES) == 7
    assert len(TECHNOTE_2D_HIGHRES_W_EDGES) == 5
    assert len(TECHNOTE_3D_PT_EDGES) == 7 and len(TECHNOTE_3D_PZ_EDGES) == 5


def test_technote_and_slides_artifacts_terminology_and_v1_preservation() -> None:
    """Audit Tech Note, 16:9 Beamer Slides, email body, zero Gate jargon, zero funny chars, and untouched v1."""
    tn_tex = REPO_ROOT / "technote" / "minerva_multiplicity_technote.tex"
    sl_tex = REPO_ROOT / "technote" / "minerva_collaboration_slides.tex"
    bib_p = REPO_ROOT / "technote" / "references.bib"
    assert tn_tex.is_file() and sl_tex.is_file() and bib_p.is_file()

    tn_txt = tn_tex.read_text(encoding="utf-8")
    sl_txt = sl_tex.read_text(encoding="utf-8")
    assert "Femi Oyesanya" in tn_txt and "Femi Oyesanya" in sl_txt
    assert "aspectratio=169" in sl_txt
    # ZERO custom Gate 0 / Gate 1 / Gate 2 jargon in Tech Note or Slides prose!
    assert GATE_JARGON_RE.search(tn_txt) is None, "Found prohibited Gate 0/1/2 jargon in technote .tex!"
    assert GATE_JARGON_RE.search(sl_txt) is None, "Found prohibited Gate 0/1/2 jargon in slides .tex!"
    assert CONTROL_CHAR_RE.search(tn_txt) is None
    assert CONTROL_CHAR_RE.search(sl_txt) is None

    # Verify archived v1 full-paper files are still intact!
    assert (REPO_ROOT / "paper" / "minerva_multiplicity_paper.tex").is_file()
    assert (REPO_ROOT / "paper" / "minerva_multiplicity_paper.pdf").is_file()
    assert (REPO_ROOT / "docs" / "minerva_full_paper" / "minerva_full_paper_results.json").is_file()

    # If Tech Note pipeline outputs have been rendered, validate every generated artifact strictly!
    tn_json = REPO_ROOT / "docs" / "minerva_technote" / "minerva_technote_results.json"
    tn_pdf = REPO_ROOT / "technote" / "minerva_multiplicity_technote.pdf"
    sl_pdf = REPO_ROOT / "technote" / "minerva_collaboration_slides.pdf"
    email_p = REPO_ROOT / "technote" / "bryan_technote_email_body.md"
    html_p = REPO_ROOT / "reports" / "runs" / "minerva_technote_2026-12-29" / "slides_collaboration_standalone.html"

    if tn_json.is_file():
        payload: Dict[str, Any] = json.loads(tn_json.read_text(encoding="utf-8"))
        assert payload["synthetic_or_mock"] is False
        assert payload["author"] == "Femi Oyesanya"
        assert payload["odp_provenance"]["v1_full_paper_preserved_untouched"] is True
        assert payload["battery1_nuisance_pull_fits"]["enu_reco"]["exp_only_mnvtune_v1"]["woodbury_identity_abs_diff"] < 1e-8
        assert len(list((REPO_ROOT / "technote" / "figures").glob("tn_fig*.pdf"))) == 14
        assert len(list((REPO_ROOT / "docs" / "minerva_technote" / "figures").glob("tn_fig*.png"))) == 14
    if tn_pdf.is_file():
        assert tn_pdf.read_bytes()[:5] == b"%PDF-"
        assert tn_pdf.stat().st_size > 100_000
    if sl_pdf.is_file():
        assert sl_pdf.read_bytes()[:5] == b"%PDF-"
        assert sl_pdf.stat().st_size > 100_000
    if email_p.is_file():
        em_txt = email_p.read_text(encoding="utf-8")
        assert "Femi Oyesanya" in em_txt
        assert "$" not in em_txt, "Email body must not contain raw $ LaTeX!"
        assert CONTROL_CHAR_RE.search(em_txt) is None
        assert "https://github.com/oyesanyf/acdso/blob/main/technote/minerva_multiplicity_technote.pdf" in em_txt
        assert "https://github.com/oyesanyf/acdso/blob/main/technote/minerva_collaboration_slides.pdf" in em_txt
    if html_p.is_file():
        h_txt = html_p.read_text(encoding="utf-8")
        assert "data:image/png;base64," in h_txt
        assert CONTROL_CHAR_RE.search(h_txt) is None
