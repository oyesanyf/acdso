"""Acceptance and regression tests for Lean 4 formal verification, SLT certificates,
CKS20 discrete Gaussian DP sampling, and the Python-to-Lean proof-state bridge.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import acdso
from acdso.formal import (
    DPBudgetResult,
    DiscreteGaussianResult,
    LeanInteractiveEnv,
    LeanInteractiveStep,
    LeanVerificationReport,
    ProofStateRecord,
    SLTCertificate,
    ToolchainCapability,
    certify_estimator_risk,
    certify_slt_generalization,
    compose_dp_gaussian_budget,
    detect_lean_toolchain,
    export_proof_dataset,
    extract_proof_states,
    privatize_aggregate,
    sample_discrete_gaussian,
    verify_lean_project,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"
FIXTURES_LEAN = LEAN_DIR / "AcdsoFormal" / "ProofBridgeFixtures.lean"


class TestSLTCertificates:
    """Real-math verification of Statistical Learning Theory & Weyl perturbation certificates."""

    def test_slt_certificate_exact_formulas_and_monotonicity(self):
        c1 = certify_slt_generalization(
            n_samples=200,
            n_features=8,
            empirical_risk=0.07,
            hypothesis_complexity=16.0,
            confidence_delta=0.05,
            value_range=1.0,
            min_singular_value=2.5,
            perturbation_frobenius=0.4,
        )
        assert isinstance(c1, SLTCertificate)
        expected_gap = math.sqrt((1.0**2 * math.log((2.0 * 16.0) / 0.05)) / (2.0 * 200.0))
        expected_minimax = (8.0 / 200.0) * math.log(max(2.0, 200.0 / 8.0))
        assert math.isclose(c1.generalization_gap_bound, expected_gap, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(c1.risk_upper_bound, 0.07 + expected_gap, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(c1.minimax_rate_bound, expected_minimax, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(c1.perturbed_stability_margin, 2.1, rel_tol=1e-12, abs_tol=1e-12)
        assert c1.matrix_stable is True
        assert c1.certified is True
        assert c1.lean_theorem_ref == "AcdsoFormal.SLT.hoeffding_sample_sufficient"
        assert len(c1.certificate_sha256) == 64
        json.dumps(c1.to_dict(), allow_nan=False)

        # Determinism of certificate hash
        c1_repeat = certify_slt_generalization(
            n_samples=200,
            n_features=8,
            empirical_risk=0.07,
            hypothesis_complexity=16.0,
            confidence_delta=0.05,
            value_range=1.0,
            min_singular_value=2.5,
            perturbation_frobenius=0.4,
        )
        assert c1_repeat.certificate_sha256 == c1.certificate_sha256

        # Monotonicity: more samples strictly tightens gap and minimax rate
        c_more = certify_slt_generalization(
            n_samples=1000,
            n_features=8,
            empirical_risk=0.07,
            hypothesis_complexity=16.0,
            confidence_delta=0.05,
            value_range=1.0,
            min_singular_value=2.5,
            perturbation_frobenius=0.4,
        )
        assert c_more.generalization_gap_bound < c1.generalization_gap_bound
        assert c_more.minimax_rate_bound < c1.minimax_rate_bound

        # Weyl instability when perturbation exceeds min singular value
        c_unstable = certify_slt_generalization(
            n_samples=200,
            n_features=8,
            empirical_risk=0.07,
            min_singular_value=0.25,
            perturbation_frobenius=0.50,
        )
        assert c_unstable.perturbed_stability_margin == 0.0
        assert c_unstable.matrix_stable is False
        assert c_unstable.certified is False

    def test_certify_estimator_risk_with_real_matrices_and_validation_errors(self):
        rng = np.random.RandomState(42)
        X = rng.normal(size=(160, 5))
        # Ensure well-conditioned design matrix with known singular value floor
        X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
        X_pert = X_df + rng.normal(scale=0.01, size=X_df.shape)
        y_true = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(int)
        y_pred = y_true.copy()
        y_pred[:8] = 1 - y_pred[:8]  # 5% empirical error

        cert = certify_estimator_risk(
            X=X_df,
            y_true=y_true.tolist(),
            y_pred=y_pred.tolist(),
            X_perturbed=X_pert,
            task="classification",
        )
        assert cert.n_samples == 160
        assert cert.n_features == 5
        assert math.isclose(cert.empirical_risk, 8.0 / 160.0, rel_tol=1e-12)
        assert cert.min_singular_value > 0.0
        assert cert.perturbation_frobenius > 0.0
        assert cert.matrix_stable is True
        assert cert.certified is True

        with pytest.raises(ValueError):
            certify_slt_generalization(n_samples=0, n_features=3, empirical_risk=0.1)
        with pytest.raises(ValueError):
            certify_slt_generalization(n_samples=10, n_features=3, empirical_risk=0.1, confidence_delta=1.0)
        with pytest.raises(ValueError):
            certify_slt_generalization(n_samples=10, n_features=3, empirical_risk=float("nan"))


class TestDiscreteGaussianAndDifferentialPrivacy:
    """Real CKS20 sampling statistics and Rényi-DP -> (eps, delta)-DP verification."""

    @pytest.mark.parametrize("sigma", [1.5, 4.0])
    def test_cks20_sampling_moments_and_determinism(self, sigma: float):
        res1 = sample_discrete_gaussian(
            count=4000,
            sigma=sigma,
            sensitivity=1.0,
            delta=1e-6,
            seed=2026,
        )
        res2 = sample_discrete_gaussian(
            count=4000,
            sigma=sigma,
            sensitivity=1.0,
            delta=1e-6,
            seed=2026,
        )
        assert isinstance(res1, DiscreteGaussianResult)
        assert len(res1.samples) == 4000
        assert all(isinstance(v, int) for v in res1.samples)
        assert res1.samples == res2.samples
        assert res1.certificate_sha256 == res2.certificate_sha256
        assert len(res1.certificate_sha256) == 64
        assert 0.0 < res1.acceptance_rate <= 1.0
        assert res1.rdp_alpha > 1.0
        assert res1.rdp_epsilon > 0.0
        assert res1.dp_epsilon > res1.rdp_epsilon
        assert math.isclose(res1.theoretical_variance_upper, sigma * sigma, rel_tol=1e-12)

        # Standard error of empirical mean is sigma / sqrt(4000); allow 5 SE margin
        se_mean = sigma / math.sqrt(4000.0)
        assert abs(res1.empirical_mean) < 5.0 * se_mean
        # Empirical variance should closely match theoretical discrete Gaussian variance ~ sigma^2
        assert abs(res1.empirical_variance - sigma * sigma) < 0.20 * (sigma * sigma)
        json.dumps(res1.to_dict(), allow_nan=False)

    def test_dp_composition_monotonicity_and_privatize_aggregate(self):
        b1 = compose_dp_gaussian_budget(sigma=3.0, sensitivity=1.0, delta=1e-6, steps=1, rdp_alpha=5.0)
        b10 = compose_dp_gaussian_budget(sigma=3.0, sensitivity=1.0, delta=1e-6, steps=10, rdp_alpha=5.0)
        b_larger_sigma = compose_dp_gaussian_budget(sigma=6.0, sensitivity=1.0, delta=1e-6, steps=1, rdp_alpha=5.0)

        assert isinstance(b1, DPBudgetResult)
        assert math.isclose(b10.total_rdp_epsilon, 10.0 * b1.per_step_rdp_epsilon, rel_tol=1e-12)
        assert b10.dp_epsilon > b1.dp_epsilon
        assert b_larger_sigma.per_step_rdp_epsilon < b1.per_step_rdp_epsilon
        assert b_larger_sigma.dp_epsilon < b1.dp_epsilon

        priv = privatize_aggregate(value=12.5, sensitivity=0.5, sigma=2.0, delta=1e-6, scale=0.25, seed=99)
        assert math.isfinite(priv["noisy_value"])
        assert priv["dp_epsilon"] > 0.0
        assert len(priv["certificate_sha256"]) == 64

        with pytest.raises(ValueError):
            sample_discrete_gaussian(count=5, sigma=0.0)
        with pytest.raises(ValueError):
            compose_dp_gaussian_budget(sigma=2.0, delta=0.0)
        with pytest.raises(ValueError):
            compose_dp_gaussian_budget(sigma=2.0, delta=1.0)


class TestLeanToolchainProofBridgeAndHygiene:
    """Real Lean 4 toolchain detection, hygiene/axiom verification, proof extraction, and interactive env."""

    def test_detect_lean_toolchain_native_absent_and_present_paths(self, tmp_path: Path, monkeypatch):
        # 1. Default environment detection (honors PATH and ~/.elan/bin without Registry mutation)
        cap = detect_lean_toolchain()
        assert isinstance(cap, ToolchainCapability)
        assert cap.execution_mode in ("lean_toolchain", "native_fallback")
        if cap.lean_available:
            assert cap.lean_path is not None and Path(cap.lean_path).is_file()
            assert cap.execution_mode == "lean_toolchain"
        else:
            assert cap.execution_mode == "native_fallback"

        # 2. Absent Lean/Lake toolchain reports lean_available=False truthfully
        empty_home = tmp_path / "no_elan_home"
        empty_home.mkdir()
        monkeypatch.setenv("ACDSO_LEAN_BIN", "")
        monkeypatch.setenv("ACDSO_LAKE_BIN", "")
        monkeypatch.setenv("ACDSO_ELAN_BIN", "")
        monkeypatch.setenv("ELAN_HOME", str(empty_home / ".elan"))
        monkeypatch.setenv("USERPROFILE", str(empty_home))
        monkeypatch.setenv("PATH", str(empty_home))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))

        absent_cap = detect_lean_toolchain()
        assert absent_cap.lean_available is False
        assert absent_cap.lake_available is False
        assert absent_cap.lean_path is None
        assert absent_cap.lake_path is None
        assert absent_cap.execution_mode == "native_fallback"

    def test_verify_lean_project_passes_clean_project_and_rejects_sorry_and_axiom(self, tmp_path: Path):
        assert LEAN_DIR.is_dir(), "Missing lean/ directory in repository root"
        report = verify_lean_project(LEAN_DIR, run_lake_build=True, use_leangate_cli=True)
        assert isinstance(report, LeanVerificationReport)
        assert report.passed is True, f"Lean verification failed: {report.diagnostics}\n{report.lean_stderr}"
        assert report.sorry_count == 0
        assert report.forbidden_tokens == []
        assert report.custom_axioms == []
        assert "AcdsoFormal/Spec.lean" in report.files_checked
        assert "AcdsoFormal/SLT.lean" in report.files_checked
        assert "AcdsoFormal/Privacy.lean" in report.files_checked
        assert "AcdsoFormal/Pareto.lean" in report.files_checked
        assert "AcdsoFormal/Optimization.lean" in report.files_checked
        assert "AcdsoFormal/MLFoundations.lean" in report.files_checked
        assert "AcdsoFormal/Supervised.lean" in report.files_checked
        assert "AcdsoFormal/NeuralNets.lean" in report.files_checked
        assert "AcdsoFormal/Unsupervised.lean" in report.files_checked
        assert "AcdsoFormal/ProofBridgeFixtures.lean" in report.files_checked
        assert "AcdsoFormal/AxiomAudit.lean" in report.files_checked
        for leanml_file in (
            "LeanML/Foundations/MetricSpaces.lean",
            "LeanML/Foundations/VectorSpaces.lean",
            "LeanML/Foundations/NormedSpaces.lean",
            "LeanML/Optimization/Basic.lean",
            "LeanML/Supervised/Regression/Linear/Origin.lean",
            "LeanML/Supervised/Regression/Linear/Affine.lean",
            "LeanML/Supervised/Regression/Polynomial.lean",
            "LeanML/Supervised/Regression/Ridge.lean",
            "LeanML/Supervised/Classification/Logistic.lean",
            "LeanML/Supervised/Classification/SVM.lean",
            "LeanML/Supervised/Classification/KNN.lean",
            "LeanML/Supervised/NeuralNets/Perceptron.lean",
            "LeanML/Supervised/NeuralNets/MLP.lean",
            "LeanML/Supervised/NeuralNets/Backprop.lean",
            "LeanML/Unsupervised/Clustering/KMeans.lean",
            "LeanML/Unsupervised/DimensionReduction/PCA.lean",
            "LeanML/AxiomAudit.lean",
            "LeanMLTests.lean",
        ):
            assert leanml_file in report.files_checked, f"Missing adapted LeanML file: {leanml_file}"
        assert "acdso_formal_headline_soundness" in report.theorems_verified
        for pareto_thm in (
            "dominates_irrefl",
            "dominates_asymm",
            "dominates_trans",
            "feasible_filter_sound",
            "pareto_frontier_nondominated",
            "promoted_champion_sound",
        ):
            assert pareto_thm in report.theorems_verified
        for opt_thm in (
            "squared_loss_nonneg",
            "origin_ols_optimality",
            "origin_ols_int_optimality",
            "ridge_denom_pos",
            "ridge_optimality",
            "mse_midpoint_convex",
            "squared_loss_midpoint_convex",
        ):
            assert opt_thm in report.theorems_verified
        for ml_thm in (
            "l1Dist_triangle",
            "parallelogram_law",
            "cauchy_schwarz_vec",
            "centroid_minimizes_sse",
            "gd_quadratic_descent_step",
            "affine_ols_intercept_optimality",
            "multivariate_ols_optimality",
            "multivariate_ridge_optimality",
            "logistic_sigmoid_bounds",
            "logistic_sigmoid_monotone",
            "hingeLoss_midpoint_convex",
            "svm_soft_margin_nonneg",
            "knn_distance_scale_order_invariant",
            "knn_unanimous_majority",
            "perceptron_novikoff_mistake_bound",
            "relu_lipschitz",
            "backprop_chain_rule_w1_exact",
            "backprop_chain_rule_w2_exact",
            "kmeans_assign_step_nonincreasing",
            "kmeans_mstep_centroid_optimal",
            "pca_gram_psd",
            "pca_rayleigh_upper_bound",
            "gd_quadratic_multi_step_monotone",
            "affine_ols_minimizes",
            "polynomial_ols_minimizes",
            "ridge_multivariate_minimizes",
            "sigmoid_half_threshold",
        ):
            assert ml_thm in report.theorems_verified

        if report.capability.lake_available:
            assert report.mode == "lean_toolchain_and_hygiene"
            assert report.lean_compiled is True
            assert "sorryAx" not in report.lean_stdout
        else:
            assert report.mode == "native_hygiene_only"
            assert report.lean_compiled is False

        # Negative fail-closed test: file with `sorry` and custom `axiom` must fail
        bad_dir = tmp_path / "bad_lean"
        bad_dir.mkdir()
        (bad_dir / "Bad.lean").write_text(
            "axiom bogusAx : False\n\ntheorem bad_thm : True := by\n  sorry\n",
            encoding="utf-8",
        )
        bad_report = verify_lean_project(bad_dir, run_lake_build=False, use_leangate_cli=False)
        assert bad_report.passed is False
        assert bad_report.sorry_count >= 1
        assert "bogusAx" in bad_report.custom_axioms
        assert len(bad_report.forbidden_tokens) >= 2

    def test_verify_lean_project_relative_path(self, monkeypatch):
        monkeypatch.chdir(REPO_ROOT)
        report = verify_lean_project("lean", run_lake_build=True, use_leangate_cli=True)
        assert report.passed is True, f"Relative verify_lean_project('lean') failed: {report.diagnostics}"
        assert report.sorry_count == 0
        assert report.custom_axioms == []
        if report.capability.lake_available:
            assert report.lean_compiled is True

    def test_extract_proof_states_and_export_jsonl(self, tmp_path: Path):
        assert FIXTURES_LEAN.is_file()
        records = extract_proof_states(FIXTURES_LEAN, use_lean_repl=True, lean_dir=LEAN_DIR)
        assert len(records) >= 3
        by_name = {r.theorem_name: r for r in records}
        for thm_name in ("slt_margin_chain", "dp_composition_chain", "contract_range_invariant"):
            assert thm_name in by_name
            rec = by_name[thm_name]
            assert isinstance(rec, ProofStateRecord)
            assert rec.has_sorry is False
            assert rec.custom_axioms == []
            assert len(rec.tactics) >= 2
            assert len(rec.proof_steps) == len(rec.tactics)
            assert rec.goal_source in ("lean_compiler", "static_ast_analysis")
            if detect_lean_toolchain().lean_available:
                assert rec.goal_source == "lean_compiler"
                assert len(rec.proof_steps[0].goals_before) >= 1

        # Static extraction mode explicitly skips REPL even when lean is installed
        static_records = extract_proof_states(FIXTURES_LEAN, use_lean_repl=False, lean_dir=LEAN_DIR)
        assert all(r.goal_source == "static_ast_analysis" for r in static_records)

        # JSONL dataset export
        out_jsonl = tmp_path / "proof_dataset.jsonl"
        exported = export_proof_dataset(LEAN_DIR, output_jsonl_path=out_jsonl, use_lean_repl=False)
        assert out_jsonl.is_file()
        lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == len(exported)
        assert any(item["theorem_name"] == "acdso_formal_headline_soundness" for item in lines)

    def test_lean_interactive_env_live_or_static_fallback(self, tmp_path: Path, monkeypatch):
        cap = detect_lean_toolchain()
        env = LeanInteractiveEnv(lean_dir=LEAN_DIR, source_file=FIXTURES_LEAN, timeout_s=20.0)
        init_obs = env.reset("contract_range_invariant")
        assert isinstance(init_obs, LeanInteractiveStep)
        assert init_obs.step_index == 0
        assert init_obs.done is False
        assert len(init_obs.goals) >= 1

        if cap.lean_available:
            assert init_obs.goal_source == "lean_compiler"
            assert init_obs.info["lean_available"] is True

            # Invalid tactic returns reward=-1.0 with diagnostic error
            bad_step = env.step("exact nonexistent_lemma_xyz")
            assert bad_step.done is False
            assert bad_step.reward == -1.0
            assert bad_step.error

            # Valid proof progression + completion
            s1 = env.step("have hOrdered : lo <= hi := Nat.le_trans hLower hUpper")
            assert s1.error is None
            assert s1.done is False
            assert s1.reward == 0.0
            assert len(s1.goals) >= 1

            s2 = env.step("rw [hZeroViol]; exact ⟨hOrdered, hNonEmpty⟩")
            assert s2.error is None
            assert s2.done is True
            assert s2.reward == 1.0
            assert s2.goals == []
        else:
            assert init_obs.goal_source == "static_ast_analysis"
            assert init_obs.info["lean_available"] is False

        # Explicitly verify absent-Lean fallback path even when Lean is installed
        empty_home = tmp_path / "empty_elan"
        empty_home.mkdir()
        monkeypatch.setenv("ACDSO_LEAN_BIN", "")
        monkeypatch.setenv("ACDSO_LAKE_BIN", "")
        monkeypatch.setenv("ELAN_HOME", str(empty_home / ".elan"))
        monkeypatch.setenv("USERPROFILE", str(empty_home))
        monkeypatch.setenv("PATH", str(empty_home))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))

        fb_env = LeanInteractiveEnv(lean_dir=LEAN_DIR, source_file=FIXTURES_LEAN)
        fb_reset = fb_env.reset("contract_range_invariant")
        assert fb_reset.goal_source == "static_ast_analysis"
        assert fb_reset.info["lean_available"] is False
        fb_step = fb_env.step("omega")
        assert fb_step.goal_source == "static_ast_analysis"
        assert fb_step.info["lean_available"] is False
        assert fb_step.done is False

    def test_lean_interactive_env_rejects_sorry_admit_and_invalid_bin_fails_closed(self, monkeypatch):
        env = LeanInteractiveEnv(lean_dir=LEAN_DIR, source_file=FIXTURES_LEAN, timeout_s=20.0)
        env.reset("contract_range_invariant")
        for forbidden_tac in ("sorry", "admit"):
            res = env.step(forbidden_tac)
            assert res.done is False
            assert res.reward == -1.0
            assert res.error

        monkeypatch.setenv("ACDSO_LEAN_BIN", "/nonexistent/lean")
        cap = detect_lean_toolchain()
        assert cap.lean_available is False
        assert cap.execution_mode == "native_fallback"

        monkeypatch.chdir(REPO_ROOT)
        rep = verify_lean_project("lean", run_lake_build=True, use_leangate_cli=False)
        assert rep.lean_compiled is False

        recs = extract_proof_states(FIXTURES_LEAN, use_lean_repl=True, lean_dir=LEAN_DIR)
        assert len(recs) >= 1
        assert recs[0].goal_source == "static_ast_analysis"

    def test_top_level_lazy_exports_for_formal(self):
        assert acdso.certify_slt_generalization is certify_slt_generalization
        assert acdso.sample_discrete_gaussian is sample_discrete_gaussian
        assert acdso.verify_lean_project is verify_lean_project
