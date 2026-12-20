"""
ACDSO - Automated Transfer Learning & Multimodal Fine-Tuning
=============================================================

Unified transfer learning subsystem integrating:
- Content-based modality detection (tabular, text, image, audio, multimodal)
- Hardware- and SLA-aware backbone & fine-tuning strategy recommendation
- Pretrained text and vision featurizers (Hugging Face, sentence-transformers,
  timm, torchvision, Keras, and deterministic offline vision descriptors)
- Native risk-optimized automated transfer learning (ACDSOTransferLearner)
  with frozen feature extraction, linear probing, gradual freeze/unfreeze,
  PEFT/LoRA adapters, and multimodal tabular+text+image fusion
- External automated transfer learning adapters for ACDSOMetaOptimizer:
  AutoGluon MultiModal, Ludwig (declarative YAML), Hugging Face Transformers
  & AutoTrain, Vision Transfer (timm/torchvision/AutoKeras/Keras), and Unsloth

All heavy deep learning dependencies (torch, transformers, peft, timm,
autogluon, ludwig, tensorflow/keras, etc.) are imported lazily on first use
so importing ``acdso`` or ``acdso.transfer`` adds negligible startup latency.
"""

from __future__ import annotations

import importlib
from typing import Dict, Tuple

_LAZY_ATTRS: Dict[str, Tuple[str, str]] = {
    # Modalities & recommendation
    "ModalityProfile": ("acdso.transfer.modalities", "ModalityProfile"),
    "TransferConfigRecommendation": ("acdso.transfer.modalities", "TransferConfigRecommendation"),
    "detect_image_columns": ("acdso.transfer.modalities", "detect_image_columns"),
    "detect_audio_columns": ("acdso.transfer.modalities", "detect_audio_columns"),
    "detect_modalities": ("acdso.transfer.modalities", "detect_modalities"),
    "get_available_transfer_backends": ("acdso.transfer.modalities", "get_available_transfer_backends"),
    "recommend_transfer_config": ("acdso.transfer.modalities", "recommend_transfer_config"),
    # Pretrained featurizers
    "PretrainedTextFeaturizer": ("acdso.transfer.featurizers", "PretrainedTextFeaturizer"),
    "PretrainedImageFeaturizer": ("acdso.transfer.featurizers", "PretrainedImageFeaturizer"),
    # Native automated transfer learner
    "ACDSOTransferLearner": ("acdso.transfer.learner", "ACDSOTransferLearner"),
    # External & framework adapters
    "AutoGluonMultiModalAdapter": ("acdso.transfer.adapters", "AutoGluonMultiModalAdapter"),
    "LudwigAdapter": ("acdso.transfer.adapters", "LudwigAdapter"),
    "HuggingFaceTransferAdapter": ("acdso.transfer.adapters", "HuggingFaceTransferAdapter"),
    "HuggingFaceAutoTrainAdapter": ("acdso.transfer.adapters", "HuggingFaceAutoTrainAdapter"),
    "VisionTransferAdapter": ("acdso.transfer.adapters", "VisionTransferAdapter"),
    "UnslothAdapter": ("acdso.transfer.adapters", "UnslothAdapter"),
}


def __getattr__(name: str):
    if name in _LAZY_ATTRS:
        mod_name, attr_name = _LAZY_ATTRS[name]
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "ModalityProfile",
    "TransferConfigRecommendation",
    "detect_image_columns",
    "detect_audio_columns",
    "detect_modalities",
    "get_available_transfer_backends",
    "recommend_transfer_config",
    "PretrainedTextFeaturizer",
    "PretrainedImageFeaturizer",
    "ACDSOTransferLearner",
    "AutoGluonMultiModalAdapter",
    "LudwigAdapter",
    "HuggingFaceTransferAdapter",
    "HuggingFaceAutoTrainAdapter",
    "VisionTransferAdapter",
    "UnslothAdapter",
]
