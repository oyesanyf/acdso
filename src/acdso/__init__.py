"""
ACDSO v3.0: Risk-Optimized AutoML for Production Systems
=========================================================

A production-oriented AutoML library that unifies contextual risk diagnostics,
adaptive pipeline synthesis, and multi-objective optimization into a single
closed-loop optimization procedure.

ACDSO optimizes predictive performance alongside:
- Training cost
- Inference latency
- Memory footprint
- Quantifiable data/model risk (semantic leakage, temporal leakage,
  multicollinearity, instability)

Key Features:
- Continuous, severity-aware risk functions (not binary flags)
- Constraint-based pruning for production guardrails
- Pareto knee-point selection (not naive "best accuracy")
- JSON-serializable Risk Audit Trail for MLOps integration
- Extensible hooks for meta-learning and LLM-based advisory

Basic Usage:
    >>> from acdso import ACDSOClassifier, ACDSORegressor
    >>>
    >>> # Classification
    >>> clf = ACDSOClassifier(scorer="f1", cv=5, preference="safe")
    >>> clf.fit(X_train, y_train)
    >>> predictions = clf.predict(X_test)
    >>> print(clf.risk_report_)
    >>> print(clf.audit_trail_)
    >>>
    >>> # Regression
    >>> reg = ACDSORegressor(scorer="r2", cv=5)
    >>> reg.fit(X_train, y_train)
    >>> predictions = reg.predict(X_test)

Authors: DS-TUI Development Team
Version: 2.0.0 (Production-Ready)
License: MIT
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

__version__ = "2.1.0"
__author__ = "DS-TUI Development Team"
__license__ = "MIT"

_LAZY_SUBMODULES = frozenset({
    "core",
    "eda",
    "risk",
    "utils",
    "pareto",
    "feature_importance",
    "auto_preprocessing",
    "advisors",
    "integrations",
    "timeseries",
    "decision",
    # M1-M5 submodules
    "cv",
    "nlp",
    "clustering",
    "anomaly",
    "multilabel",
    "ranking",
    "survival",
    "recommender",
    "scale",
    # Automated Transfer Learning & Multimodal Fine-Tuning
    "transfer",
    # Formal Verification, Proof-Bridge & Typed Data-Pipeline Contracts
    "formal",
    "contracts",
    # Physics & Scientific Machine Learning Suite
    "physics",
})

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Core estimators
    "ACDSOClassifier": ("acdso.core", "ACDSOClassifier"),
    "ACDSORegressor": ("acdso.core", "ACDSORegressor"),
    # Auto EDA
    "ACDSOAutoEDA": ("acdso.eda", "ACDSOAutoEDA"),
    "ColumnProfile": ("acdso.eda", "ColumnProfile"),
    "DataQualityReport": ("acdso.eda", "DataQualityReport"),
    "EDAReport": ("acdso.eda", "EDAReport"),
    "EDACandidate": ("acdso.eda", "EDACandidate"),
    "CorrelationResult": ("acdso.eda", "CorrelationResult"),
    "AnomalyResult": ("acdso.eda", "AnomalyResult"),
    "EDABackend": ("acdso.eda", "EDABackend"),
    "get_available_backends": ("acdso.eda", "get_available_backends"),
    "get_backend_adapter": ("acdso.eda", "get_backend_adapter"),
    "YDataProfilingAdapter": ("acdso.eda", "YDataProfilingAdapter"),
    "SweetvizAdapter": ("acdso.eda", "SweetvizAdapter"),
    "DataprepAdapter": ("acdso.eda", "DataprepAdapter"),
    "DTaleAdapter": ("acdso.eda", "DTaleAdapter"),
    "quick_profile": ("acdso.eda", "quick_profile"),
    "compare_datasets": ("acdso.eda", "compare_datasets"),
    "validate_data": ("acdso.eda", "validate_data"),
    "infer_data_types": ("acdso.eda", "infer_data_types"),
    "get_preprocessing_recommendations": ("acdso.eda", "get_preprocessing_recommendations"),
    # Risk analysis components
    "RiskReport": ("acdso.risk", "RiskReport"),
    "analyze_risk": ("acdso.risk", "analyze_risk"),
    "compute_risk_penalty": ("acdso.risk", "compute_risk_penalty"),
    # Utility functions
    "build_preprocessor": ("acdso.utils", "build_preprocessor"),
    "detect_datetime_column": ("acdso.utils", "detect_datetime_column"),
    "infer_target_type": ("acdso.utils", "infer_target_type"),
    "split_columns": ("acdso.utils", "split_columns"),
    # Pareto optimization
    "CandidateResult": ("acdso.pareto", "CandidateResult"),
    "pareto_front": ("acdso.pareto", "pareto_front"),
    "knee_point_selection": ("acdso.pareto", "knee_point_selection"),
    # Safe Feature Importance
    "SafeFeatureImportance": ("acdso.feature_importance", "SafeFeatureImportance"),
    "FeatureImportanceResult": ("acdso.feature_importance", "FeatureImportanceResult"),
    "SafeImportanceReport": ("acdso.feature_importance", "SafeImportanceReport"),
    "compute_safe_importance": ("acdso.feature_importance", "compute_safe_importance"),
    # AutoEDA-Informed Preprocessing
    "AutoPreprocessor": ("acdso.auto_preprocessing", "AutoPreprocessor"),
    "PreprocessingPlan": ("acdso.auto_preprocessing", "PreprocessingPlan"),
    "PreprocessingAction": ("acdso.auto_preprocessing", "PreprocessingAction"),
    "TargetEncoder": ("acdso.auto_preprocessing", "TargetEncoder"),
    "SkewnessTransformer": ("acdso.auto_preprocessing", "SkewnessTransformer"),
    "OutlierClipper": ("acdso.auto_preprocessing", "OutlierClipper"),
    "create_eda_preprocessor": ("acdso.auto_preprocessing", "create_eda_preprocessor"),
    # LLM advisors
    "LLMAdvisor": ("acdso.advisors", "LLMAdvisor"),
    "LLMConfig": ("acdso.advisors", "LLMConfig"),
    "PromptTemplate": ("acdso.advisors", "PromptTemplate"),
    "BaseLLMProvider": ("acdso.advisors", "BaseLLMProvider"),
    "OpenAIProvider": ("acdso.advisors", "OpenAIProvider"),
    "AnthropicProvider": ("acdso.advisors", "AnthropicProvider"),
    "AzureOpenAIProvider": ("acdso.advisors", "AzureOpenAIProvider"),
    "OllamaProvider": ("acdso.advisors", "OllamaProvider"),
    "OpenAICompatibleProvider": ("acdso.advisors", "OpenAICompatibleProvider"),
    "create_advisor": ("acdso.advisors", "create_advisor"),
    "llm_advisor_stub": ("acdso.advisors", "llm_advisor_stub"),
    "BaseLLMAdvisor": ("acdso.advisors", "BaseLLMAdvisor"),
    "StubLLMAdvisor": ("acdso.advisors", "StubLLMAdvisor"),
    "LLMLabelAnalyzer": ("acdso.advisors", "LLMLabelAnalyzer"),
    "LabelAnalysisResult": ("acdso.advisors", "LabelAnalysisResult"),
    "analyze_labels_with_llm": ("acdso.advisors", "analyze_labels_with_llm"),
    "LLMColumnAnalyzer": ("acdso.advisors", "LLMColumnAnalyzer"),
    "ColumnAnalysisResult": ("acdso.advisors", "ColumnAnalysisResult"),
    "auto_exclude_columns": ("acdso.advisors", "auto_exclude_columns"),
    # Entity-grouped & temporal cross-validation (R3 / M1)
    "VALID_CV_STRATEGIES": ("acdso.cv", "VALID_CV_STRATEGIES"),
    "build_cv_splitter": ("acdso.cv", "build_cv_splitter"),
    "validate_no_group_leakage": ("acdso.cv", "validate_no_group_leakage"),
    "validate_groups": ("acdso.cv", "validate_groups"),
    "splitter_supports_groups": ("acdso.cv", "splitter_supports_groups"),
    "resolve_cv_strategy_name": ("acdso.cv", "resolve_cv_strategy_name"),
    "iter_cv_splits": ("acdso.cv", "iter_cv_splits"),
    "sample_by_groups": ("acdso.cv", "sample_by_groups"),
    "group_holdout_split": ("acdso.cv", "group_holdout_split"),
    # Classical NLP & free-text featurization (R4 / M2)
    "TextFeaturizer": ("acdso.nlp", "TextFeaturizer"),
    "detect_text_columns": ("acdso.nlp", "detect_text_columns"),
    # Unsupervised clustering & trainable anomaly detection (R1, R2 / M3)
    "ACDSOClusterer": ("acdso.clustering", "ACDSOClusterer"),
    "ACDSOAnomalyDetector": ("acdso.anomaly", "ACDSOAnomalyDetector"),
    # Specialized supervised formulations (R5 / M4)
    "ACDSOMultiLabelClassifier": ("acdso.multilabel", "ACDSOMultiLabelClassifier"),
    "ACDSORanker": ("acdso.ranking", "ACDSORanker"),
    "ndcg_at_k": ("acdso.ranking", "ndcg_at_k"),
    "ACDSOSurvivalAnalyzer": ("acdso.survival", "ACDSOSurvivalAnalyzer"),
    "concordance_index": ("acdso.survival", "concordance_index"),
    "ACDSORecommender": ("acdso.recommender", "ACDSORecommender"),
    # Out-of-core scale (R6 / M5) & Rust acceleration info
    "ACDSOOutOfCoreTrainer": ("acdso.scale", "ACDSOOutOfCoreTrainer"),
    "iter_file_chunks": ("acdso.scale", "iter_file_chunks"),
    "reservoir_sample_file": ("acdso.scale", "reservoir_sample_file"),
    "stream_profile_csv": ("acdso.scale", "stream_profile_csv"),
    "rust_backend_info": ("acdso._rust_accel", "rust_backend_info"),
    # Automated Transfer Learning & Multimodal Fine-Tuning
    "ACDSOTransferLearner": ("acdso.transfer.learner", "ACDSOTransferLearner"),
    "PretrainedTextFeaturizer": ("acdso.transfer.featurizers", "PretrainedTextFeaturizer"),
    "PretrainedImageFeaturizer": ("acdso.transfer.featurizers", "PretrainedImageFeaturizer"),
    "ModalityProfile": ("acdso.transfer.modalities", "ModalityProfile"),
    "TransferConfigRecommendation": ("acdso.transfer.modalities", "TransferConfigRecommendation"),
    "detect_image_columns": ("acdso.transfer.modalities", "detect_image_columns"),
    "detect_audio_columns": ("acdso.transfer.modalities", "detect_audio_columns"),
    "detect_modalities": ("acdso.transfer.modalities", "detect_modalities"),
    "get_available_transfer_backends": ("acdso.transfer.modalities", "get_available_transfer_backends"),
    "recommend_transfer_config": ("acdso.transfer.modalities", "recommend_transfer_config"),
    "AutoGluonMultiModalAdapter": ("acdso.transfer.adapters", "AutoGluonMultiModalAdapter"),
    "LudwigAdapter": ("acdso.transfer.adapters", "LudwigAdapter"),
    "HuggingFaceTransferAdapter": ("acdso.transfer.adapters", "HuggingFaceTransferAdapter"),
    "HuggingFaceAutoTrainAdapter": ("acdso.transfer.adapters", "HuggingFaceAutoTrainAdapter"),
    "VisionTransferAdapter": ("acdso.transfer.adapters", "VisionTransferAdapter"),
    "UnslothAdapter": ("acdso.transfer.adapters", "UnslothAdapter"),
    # Formal Verification, SLT, DP Sampling & Lean Proof-State Bridge
    "ToolchainCapability": ("acdso.formal", "ToolchainCapability"),
    "SLTCertificate": ("acdso.formal", "SLTCertificate"),
    "DiscreteGaussianResult": ("acdso.formal", "DiscreteGaussianResult"),
    "DPBudgetResult": ("acdso.formal", "DPBudgetResult"),
    "ProofStepRecord": ("acdso.formal", "ProofStepRecord"),
    "ProofStateRecord": ("acdso.formal", "ProofStateRecord"),
    "LeanInteractiveStep": ("acdso.formal", "LeanInteractiveStep"),
    "LeanVerificationReport": ("acdso.formal", "LeanVerificationReport"),
    "certify_slt_generalization": ("acdso.formal", "certify_slt_generalization"),
    "certify_estimator_risk": ("acdso.formal", "certify_estimator_risk"),
    "sample_discrete_gaussian": ("acdso.formal", "sample_discrete_gaussian"),
    "compose_dp_gaussian_budget": ("acdso.formal", "compose_dp_gaussian_budget"),
    "privatize_aggregate": ("acdso.formal", "privatize_aggregate"),
    "detect_lean_toolchain": ("acdso.formal", "detect_lean_toolchain"),
    "extract_proof_states": ("acdso.formal", "extract_proof_states"),
    "export_proof_dataset": ("acdso.formal", "export_proof_dataset"),
    "LeanInteractiveEnv": ("acdso.formal", "LeanInteractiveEnv"),
    "verify_lean_project": ("acdso.formal", "verify_lean_project"),
    # Data-Pipeline Contracts & Typed Execution
    "ColumnContract": ("acdso.contracts", "ColumnContract"),
    "DataFrameContract": ("acdso.contracts", "DataFrameContract"),
    "ContractViolation": ("acdso.contracts", "ContractViolation"),
    "ContractReport": ("acdso.contracts", "ContractReport"),
    "DataContractError": ("acdso.contracts", "DataContractError"),
    "ValidatedTabularFrame": ("acdso.contracts", "ValidatedTabularFrame"),
    "TypedPipelineGate": ("acdso.contracts", "TypedPipelineGate"),
    "validate_dataframe_contract": ("acdso.contracts", "validate_dataframe_contract"),
    "validate_with_external_adapters": ("acdso.contracts", "validate_with_external_adapters"),
    # Physics & Scientific ML (SI Units, Buckingham-Pi, PINNs, Symplectic, Symbolic, Uncertainty, Scientific I/O)
    "DimensionVector": ("acdso.physics", "DimensionVector"),
    "ParsedUnit": ("acdso.physics", "ParsedUnit"),
    "PhysicalQuantity": ("acdso.physics", "PhysicalQuantity"),
    "DimensionalConsistencyError": ("acdso.physics", "DimensionalConsistencyError"),
    "DimensionlessGroup": ("acdso.physics", "DimensionlessGroup"),
    "DimensionalContract": ("acdso.physics", "DimensionalContract"),
    "parse_unit": ("acdso.physics", "parse_unit"),
    "check_equation_dimensions": ("acdso.physics", "check_equation_dimensions"),
    "buckingham_pi_groups": ("acdso.physics", "buckingham_pi_groups"),
    "convert_dataframe_to_si": ("acdso.physics", "convert_dataframe_to_si"),
    "ACDSOPhysicsInformedRegressor": ("acdso.physics", "ACDSOPhysicsInformedRegressor"),
    "symplectic_integrate_harmonic": ("acdso.physics", "symplectic_integrate_harmonic"),
    "symplectic_integrate_kepler": ("acdso.physics", "symplectic_integrate_kepler"),
    "SymbolicEquationCandidate": ("acdso.physics", "SymbolicEquationCandidate"),
    "ACDSOSymbolicRegressor": ("acdso.physics", "ACDSOSymbolicRegressor"),
    "UncertaintyResult": ("acdso.physics", "UncertaintyResult"),
    "ACDSOUncertaintyRegressor": ("acdso.physics", "ACDSOUncertaintyRegressor"),
    "propagate_uncertainty": ("acdso.physics", "propagate_uncertainty"),
    "weighted_chi2_metrics": ("acdso.physics", "weighted_chi2_metrics"),
    "MultiUniverseCovarianceResult": ("acdso.physics", "MultiUniverseCovarianceResult"),
    "multi_universe_covariance": ("acdso.physics", "multi_universe_covariance"),
    "lateral_shift_covariance": ("acdso.physics", "lateral_shift_covariance"),
    "covariance_to_correlation": ("acdso.physics", "covariance_to_correlation"),
    "compute_shape_only_covariance": ("acdso.physics", "compute_shape_only_covariance"),
    "build_total_covariance": ("acdso.physics", "build_total_covariance"),
    "correlated_chi2_summary": ("acdso.physics", "correlated_chi2_summary"),
    "DEFAULT_PROTON_KE_EDGES_MEV": ("acdso.physics", "DEFAULT_PROTON_KE_EDGES_MEV"),
    "DEFAULT_PION_KE_EDGES_MEV": ("acdso.physics", "DEFAULT_PION_KE_EDGES_MEV"),
    "DEFAULT_THETA_EDGES_DEG": ("acdso.physics", "DEFAULT_THETA_EDGES_DEG"),
    "EfficiencyMap2D": ("acdso.physics", "EfficiencyMap2D"),
    "compute_efficiency_map_2d": ("acdso.physics", "compute_efficiency_map_2d"),
    "freeze_kinematic_thresholds": ("acdso.physics", "freeze_kinematic_thresholds"),
    "optimize_proton_score_cut": ("acdso.physics", "optimize_proton_score_cut"),
    "analyze_two_proton_vertex_merging": ("acdso.physics", "analyze_two_proton_vertex_merging"),
    "MINERVA_PT_EDGES": ("acdso.physics", "MINERVA_PT_EDGES"),
    "MultiplicityGridSpec": ("acdso.physics", "MultiplicityGridSpec"),
    "ResponseMatrixAccumulator": ("acdso.physics", "ResponseMatrixAccumulator"),
    "UnfoldingResult": ("acdso.physics", "UnfoldingResult"),
    "Gate2ClosureReport": ("acdso.physics", "Gate2ClosureReport"),
    "build_response_matrix": ("acdso.physics", "build_response_matrix"),
    "build_wiener_curvature_matrix": ("acdso.physics", "build_wiener_curvature_matrix"),
    "unfold_wiener_svd": ("acdso.physics", "unfold_wiener_svd"),
    "scale_smearing_matrix_for_xsec": ("acdso.physics", "scale_smearing_matrix_for_xsec"),
    "wiener_svd_model_chi2": ("acdso.physics", "wiener_svd_model_chi2"),
    "unfold_dagostini": ("acdso.physics", "unfold_dagostini"),
    "unfold_matrix_inversion": ("acdso.physics", "unfold_matrix_inversion"),
    "extract_differential_cross_section": ("acdso.physics", "extract_differential_cross_section"),
    "covariance_chi2": ("acdso.physics", "covariance_chi2"),
    "check_multiplicity_sum_rule": ("acdso.physics", "check_multiplicity_sum_rule"),
    "run_unfolding_closure_test": ("acdso.physics", "run_unfolding_closure_test"),
    "merge_multiplicity_bins": ("acdso.physics", "merge_multiplicity_bins"),
    "diagnose_response_stability": ("acdso.physics", "diagnose_response_stability"),
    "split_events_half_closure": ("acdso.physics", "split_events_half_closure"),
    "run_gate2_closure_suite": ("acdso.physics", "run_gate2_closure_suite"),
    "MINERVA_KINEMATIC_CUTS": ("acdso.physics", "MINERVA_KINEMATIC_CUTS"),
    "MINERVA_REQUIRED_BRANCH_CANDIDATES": ("acdso.physics", "MINERVA_REQUIRED_BRANCH_CANDIDATES"),
    "MINERVA_SYSTEMATIC_FAMILIES": ("acdso.physics", "MINERVA_SYSTEMATIC_FAMILIES"),
    "MINERVA_TRUTH_GENERATOR_MODELS": ("acdso.physics", "MINERVA_TRUTH_GENERATOR_MODELS"),
    "BlindingViolationError": ("acdso.physics", "BlindingViolationError"),
    "GateVerdict": ("acdso.physics", "GateVerdict"),
    "UnblindedCrossSectionResult": ("acdso.physics", "UnblindedCrossSectionResult"),
    "BlindedCrossSectionGateRunner": ("acdso.physics", "BlindedCrossSectionGateRunner"),
    "build_minerva_dimensional_contract": ("acdso.physics", "build_minerva_dimensional_contract"),
    "propagate_universes_through_unfolding": ("acdso.physics", "propagate_universes_through_unfolding"),
    "list_root_keys": ("acdso.physics", "list_root_keys"),
    "inspect_root_branches": ("acdso.physics", "inspect_root_branches"),
    "audit_root_tree_branches": ("acdso.physics", "audit_root_tree_branches"),
    "iter_root_jagged": ("acdso.physics", "iter_root_jagged"),
    "reduce_root_jagged": ("acdso.physics", "reduce_root_jagged"),
    "flatten_jagged_chunk": ("acdso.physics", "flatten_jagged_chunk"),
    "load_scientific_file": ("acdso.physics", "load_scientific_file"),
    "load_fits_table": ("acdso.physics", "load_fits_table"),
    "load_netcdf_table": ("acdso.physics", "load_netcdf_table"),
    "load_hdf5_table": ("acdso.physics", "load_hdf5_table"),
    "load_root_table": ("acdso.physics", "load_root_table"),
}


def __getattr__(name: str) -> Any:
    """Lazy import for ACDSO public symbols and submodules."""
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    # Version info
    "__version__",
    "__author__",
    "__license__",
    # Core estimators
    "ACDSOClassifier",
    "ACDSORegressor",
    # Auto EDA
    "ACDSOAutoEDA",
    "ColumnProfile",
    "DataQualityReport",
    "EDAReport",
    "EDACandidate",
    "CorrelationResult",
    "AnomalyResult",
    "EDABackend",
    "get_available_backends",
    "get_backend_adapter",
    "YDataProfilingAdapter",
    "SweetvizAdapter",
    "DataprepAdapter",
    "DTaleAdapter",
    "quick_profile",
    "compare_datasets",
    "validate_data",
    "infer_data_types",
    "get_preprocessing_recommendations",
    # Risk components
    "RiskReport",
    "analyze_risk",
    "compute_risk_penalty",
    # Utilities
    "build_preprocessor",
    "detect_datetime_column",
    "infer_target_type",
    "split_columns",
    # Pareto optimization
    "CandidateResult",
    "pareto_front",
    "knee_point_selection",
    # Safe Feature Importance
    "SafeFeatureImportance",
    "FeatureImportanceResult",
    "SafeImportanceReport",
    "compute_safe_importance",
    # AutoEDA-Informed Preprocessing
    "AutoPreprocessor",
    "PreprocessingPlan",
    "PreprocessingAction",
    "TargetEncoder",
    "SkewnessTransformer",
    "OutlierClipper",
    "create_eda_preprocessor",
    # Advisors
    "LLMAdvisor",
    "LLMConfig",
    "PromptTemplate",
    "BaseLLMProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "AzureOpenAIProvider",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "create_advisor",
    "llm_advisor_stub",
    "BaseLLMAdvisor",
    "StubLLMAdvisor",
    # Integrations submodule
    "integrations",
    # Time series submodule (AutoTS)
    "timeseries",
    # Decision Intelligence submodule (DoWhy, EconML, OR-Tools, RLlib)
    "decision",
    # Cross-validation (R3 / M1)
    "VALID_CV_STRATEGIES",
    "build_cv_splitter",
    "validate_no_group_leakage",
    "validate_groups",
    "splitter_supports_groups",
    "resolve_cv_strategy_name",
    "iter_cv_splits",
    "sample_by_groups",
    "group_holdout_split",
    # Classical NLP (R4 / M2)
    "TextFeaturizer",
    "detect_text_columns",
    # Clustering & Anomaly Detection (R1, R2 / M3)
    "ACDSOClusterer",
    "ACDSOAnomalyDetector",
    # Specialized Supervised Formulations (R5 / M4)
    "ACDSOMultiLabelClassifier",
    "ACDSORanker",
    "ndcg_at_k",
    "ACDSOSurvivalAnalyzer",
    "concordance_index",
    "ACDSORecommender",
    # Out-of-Core Scale (R6 / M5) & Rust acceleration
    "ACDSOOutOfCoreTrainer",
    "iter_file_chunks",
    "reservoir_sample_file",
    "stream_profile_csv",
    "rust_backend_info",
    # M1-M5 lazy submodules
    "cv",
    "nlp",
    "clustering",
    "anomaly",
    "multilabel",
    "ranking",
    "survival",
    "recommender",
    "scale",
    # Automated Transfer Learning & Multimodal Fine-Tuning
    "transfer",
    "ACDSOTransferLearner",
    "PretrainedTextFeaturizer",
    "PretrainedImageFeaturizer",
    "ModalityProfile",
    "TransferConfigRecommendation",
    "detect_image_columns",
    "detect_audio_columns",
    "detect_modalities",
    "get_available_transfer_backends",
    "recommend_transfer_config",
    "AutoGluonMultiModalAdapter",
    "LudwigAdapter",
    "HuggingFaceTransferAdapter",
    "HuggingFaceAutoTrainAdapter",
    "VisionTransferAdapter",
    "UnslothAdapter",
    # Formal Verification, SLT, DP Sampling & Lean Proof-State Bridge
    "formal",
    "ToolchainCapability",
    "SLTCertificate",
    "DiscreteGaussianResult",
    "DPBudgetResult",
    "ProofStepRecord",
    "ProofStateRecord",
    "LeanInteractiveStep",
    "LeanVerificationReport",
    "certify_slt_generalization",
    "certify_estimator_risk",
    "sample_discrete_gaussian",
    "compose_dp_gaussian_budget",
    "privatize_aggregate",
    "detect_lean_toolchain",
    "extract_proof_states",
    "export_proof_dataset",
    "LeanInteractiveEnv",
    "verify_lean_project",
    # Data-Pipeline Contracts & Typed Execution
    "contracts",
    "ColumnContract",
    "DataFrameContract",
    "ContractViolation",
    "ContractReport",
    "DataContractError",
    "ValidatedTabularFrame",
    "TypedPipelineGate",
    "validate_dataframe_contract",
    "validate_with_external_adapters",
    # Physics & Scientific ML
    "physics",
    "DimensionVector",
    "ParsedUnit",
    "PhysicalQuantity",
    "DimensionalConsistencyError",
    "DimensionlessGroup",
    "DimensionalContract",
    "parse_unit",
    "check_equation_dimensions",
    "buckingham_pi_groups",
    "convert_dataframe_to_si",
    "ACDSOPhysicsInformedRegressor",
    "symplectic_integrate_harmonic",
    "symplectic_integrate_kepler",
    "SymbolicEquationCandidate",
    "ACDSOSymbolicRegressor",
    "UncertaintyResult",
    "ACDSOUncertaintyRegressor",
    "propagate_uncertainty",
    "weighted_chi2_metrics",
    "MultiUniverseCovarianceResult",
    "multi_universe_covariance",
    "lateral_shift_covariance",
    "covariance_to_correlation",
    "compute_shape_only_covariance",
    "build_total_covariance",
    "correlated_chi2_summary",
    "DEFAULT_PROTON_KE_EDGES_MEV",
    "DEFAULT_PION_KE_EDGES_MEV",
    "DEFAULT_THETA_EDGES_DEG",
    "EfficiencyMap2D",
    "compute_efficiency_map_2d",
    "freeze_kinematic_thresholds",
    "optimize_proton_score_cut",
    "analyze_two_proton_vertex_merging",
    "MINERVA_PT_EDGES",
    "MultiplicityGridSpec",
    "ResponseMatrixAccumulator",
    "UnfoldingResult",
    "Gate2ClosureReport",
    "build_response_matrix",
    "build_wiener_curvature_matrix",
    "unfold_wiener_svd",
    "scale_smearing_matrix_for_xsec",
    "wiener_svd_model_chi2",
    "unfold_dagostini",
    "unfold_matrix_inversion",
    "extract_differential_cross_section",
    "covariance_chi2",
    "check_multiplicity_sum_rule",
    "run_unfolding_closure_test",
    "merge_multiplicity_bins",
    "diagnose_response_stability",
    "split_events_half_closure",
    "run_gate2_closure_suite",
    "MINERVA_KINEMATIC_CUTS",
    "MINERVA_REQUIRED_BRANCH_CANDIDATES",
    "MINERVA_SYSTEMATIC_FAMILIES",
    "MINERVA_TRUTH_GENERATOR_MODELS",
    "BlindingViolationError",
    "GateVerdict",
    "UnblindedCrossSectionResult",
    "BlindedCrossSectionGateRunner",
    "build_minerva_dimensional_contract",
    "propagate_universes_through_unfolding",
    "list_root_keys",
    "inspect_root_branches",
    "audit_root_tree_branches",
    "iter_root_jagged",
    "reduce_root_jagged",
    "flatten_jagged_chunk",
    "load_scientific_file",
    "load_fits_table",
    "load_netcdf_table",
    "load_hdf5_table",
    "load_root_table",
]

