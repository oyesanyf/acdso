"""
ACDSO v2.0 - Integrations Module
=================================

Adapters and wrappers for integrating ACDSO with other AutoML tools.

ACDSO acts as the unified decision layer that applies:
- Risk diagnostics
- Constraint pruning (latency/memory/time)
- Pareto front construction
- Knee-point selection
- Audit trail generation

Other AutoML tools become either:
- Candidate generators (they propose pipelines/models)
- Sub-optimizers (they search within a candidate family)

While ACDSO does the final multi-objective selection.

Supported Integrations:
- auto-sklearn (sklearn-native)
- TPOT (sklearn-native pipelines)
- FLAML (sklearn-friendly)
- H2O AutoML (adapter required)
- AutoGluon (adapter required)

Example Usage:
    >>> from acdso.integrations import ACDSOMetaOptimizer, AutoSklearnAdapter, TPOTAdapter
    >>>
    >>> # Create adapters for different AutoML tools
    >>> autosklearn_adapter = AutoSklearnAdapter(time_budget=120)
    >>> tpot_adapter = TPOTAdapter(generations=5)
    >>>
    >>> # Create meta-optimizer
    >>> meta = ACDSOMetaOptimizer(
    ...     adapters=[autosklearn_adapter, tpot_adapter],
    ...     max_latency_ms_per_row=10.0,
    ...     preference="safe",
    ... )
    >>>
    >>> # Fit and select best model
    >>> meta.fit(X_train, y_train)
    >>> print(meta.audit_trail_)
"""

import importlib
from typing import Dict, Tuple

from acdso.integrations.base import (
    BaseAutoMLAdapter,
    ExternalModelWrapper,
    CandidateSource,
)

from acdso.integrations.meta_optimizer import ACDSOMetaOptimizer

from acdso.integrations.sklearn_native import (
    AutoSklearnAdapter,
    TPOTAdapter,
    FLAMLAdapter,
)

from acdso.integrations.external import (
    H2OAdapter,
    AutoGluonAdapter,
    GenericModelWrapper,
)

_LAZY_TRANSFER_ADAPTERS: Dict[str, Tuple[str, str]] = {
    "AutoGluonMultiModalAdapter": ("acdso.transfer.adapters", "AutoGluonMultiModalAdapter"),
    "LudwigAdapter": ("acdso.transfer.adapters", "LudwigAdapter"),
    "HuggingFaceTransferAdapter": ("acdso.transfer.adapters", "HuggingFaceTransferAdapter"),
    "HuggingFaceAutoTrainAdapter": ("acdso.transfer.adapters", "HuggingFaceAutoTrainAdapter"),
    "VisionTransferAdapter": ("acdso.transfer.adapters", "VisionTransferAdapter"),
    "UnslothAdapter": ("acdso.transfer.adapters", "UnslothAdapter"),
    "AutoresearchAdapter": ("acdso.autoresearch.adapter", "AutoresearchAdapter"),
    "AutoresearchPipelineEstimator": ("acdso.autoresearch.adapter", "AutoresearchPipelineEstimator"),
    "AutoresearchClassifier": ("acdso.autoresearch.adapter", "AutoresearchClassifier"),
    "AutoresearchRegressor": ("acdso.autoresearch.adapter", "AutoresearchRegressor"),
}


def __getattr__(name: str):
    if name in _LAZY_TRANSFER_ADAPTERS:
        mod_name, attr_name = _LAZY_TRANSFER_ADAPTERS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Base classes
    "BaseAutoMLAdapter",
    "ExternalModelWrapper",
    "CandidateSource",
    # Meta optimizer
    "ACDSOMetaOptimizer",
    # sklearn-native adapters
    "AutoSklearnAdapter",
    "TPOTAdapter",
    "FLAMLAdapter",
    # External adapters
    "H2OAdapter",
    "AutoGluonAdapter",
    "GenericModelWrapper",
    # Automated Transfer Learning & Multimodal adapters
    "AutoGluonMultiModalAdapter",
    "LudwigAdapter",
    "HuggingFaceTransferAdapter",
    "HuggingFaceAutoTrainAdapter",
    "VisionTransferAdapter",
    "UnslothAdapter",
    # Formally Verified Autonomous Research Engine adapter
    "AutoresearchAdapter",
    "AutoresearchPipelineEstimator",
    "AutoresearchClassifier",
    "AutoresearchRegressor",
]

