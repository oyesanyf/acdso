"""
ACDSO Transfer Learning - Modality Detection, Backend Registry & Recommendations
=================================================================================

Zero-heavy-import utilities for detecting multimodal columns (tabular, text,
image paths/objects, audio paths), probing installed transfer learning backends
without triggering eager deep-learning imports, and recommending backbones and
fine-tuning strategies matched to hardware and production constraints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import os
import re
import sys
from typing import Any, Dict, Iterable, List, Optional

_IMAGE_EXT_RE = re.compile(
    r"\.(?:jpg|jpeg|png|bmp|webp|gif|tif|tiff|jfif)(?:[?#].*)?$",
    re.IGNORECASE,
)
_AUDIO_EXT_RE = re.compile(
    r"\.(?:wav|mp3|flac|ogg|m4a|aac|opus|wma)(?:[?#].*)?$",
    re.IGNORECASE,
)

VALID_TRANSFER_BACKENDS = (
    "auto",
    "hf_transformers",
    "hf_lora",
    "feature_extraction",
    "vision",
    "autogluon_multimodal",
    "ludwig",
    "hf_autotrain",
    "autokeras",
    "unsloth",
)

VALID_TRANSFER_STRATEGIES = (
    "auto",
    "frozen",
    "linear_probe",
    "partial_unfreeze",
    "lora",
    "full_finetune",
)


@dataclass
class ModalityProfile:
    """Structured breakdown of detected data modalities in a DataFrame."""

    numeric_cols: List[Any] = field(default_factory=list)
    categorical_cols: List[Any] = field(default_factory=list)
    text_cols: List[Any] = field(default_factory=list)
    image_cols: List[Any] = field(default_factory=list)
    audio_cols: List[Any] = field(default_factory=list)
    primary_modality: str = "tabular"

    @property
    def has_unstructured(self) -> bool:
        return bool(self.text_cols or self.image_cols or self.audio_cols)

    @property
    def has_tabular(self) -> bool:
        return bool(self.numeric_cols or self.categorical_cols)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "numeric_cols": [str(c) for c in self.numeric_cols],
            "categorical_cols": [str(c) for c in self.categorical_cols],
            "text_cols": [str(c) for c in self.text_cols],
            "image_cols": [str(c) for c in self.image_cols],
            "audio_cols": [str(c) for c in self.audio_cols],
            "primary_modality": self.primary_modality,
            "has_tabular": self.has_tabular,
            "has_unstructured": self.has_unstructured,
        }


@dataclass
class TransferConfigRecommendation:
    """Recommended transfer learning configuration tailored to modality & SLA."""

    backend: str
    strategy: str
    text_backbone: Optional[str] = None
    image_backbone: Optional[str] = None
    audio_backbone: Optional[str] = None
    quantization: str = "none"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    batch_size: int = 16
    learning_rate: float = 3e-4
    epochs: int = 3
    image_size: int = 224
    device: str = "cpu"
    rationale: List[str] = field(default_factory=list)
    available_alternatives: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "backend": self.backend,
            "strategy": self.strategy,
            "text_backbone": self.text_backbone,
            "image_backbone": self.image_backbone,
            "audio_backbone": self.audio_backbone,
            "quantization": self.quantization,
            "lora_r": int(self.lora_r),
            "lora_alpha": int(self.lora_alpha),
            "lora_dropout": float(self.lora_dropout),
            "batch_size": int(self.batch_size),
            "learning_rate": float(self.learning_rate),
            "epochs": int(self.epochs),
            "image_size": int(self.image_size),
            "device": self.device,
            "rationale": list(self.rationale),
            "available_alternatives": list(self.available_alternatives),
        }


def _find_spec_safe(module_name: str) -> bool:
    """Check whether a module (or dotted submodule) is importable without importing it."""
    try:
        parts = module_name.split(".")
        # Walk parent packages via find_spec to avoid ModuleNotFoundError on missing parent
        prefix = ""
        for part in parts:
            prefix = f"{prefix}.{part}" if prefix else part
            spec = importlib.util.find_spec(prefix)
            if spec is None:
                return False
        return True
    except Exception:
        return False


def _is_pil_like(val: Any) -> bool:
    return (
        val is not None
        and not isinstance(val, (str, bytes, int, float, bool))
        and hasattr(val, "convert")
        and hasattr(val, "resize")
        and hasattr(val, "size")
    )


def _is_image_array_like(val: Any) -> bool:
    shape = getattr(val, "shape", None)
    ndim = getattr(val, "ndim", None)
    if shape is None or ndim not in (2, 3):
        return False
    if ndim == 2:
        return int(shape[0]) >= 8 and int(shape[1]) >= 8
    return int(shape[0]) >= 8 and int(shape[1]) >= 8 and int(shape[2]) in (1, 3, 4)


def _looks_like_media_path(val: Any, ext_re: re.Pattern[str]) -> bool:
    if isinstance(val, os.PathLike):
        text = os.fspath(val)
    elif isinstance(val, str):
        text = val.strip()
    else:
        return False
    if not text or len(text) > 1024:
        return False
    # Reject multi-sentence free prose that merely mentions ".png" inside text
    if "\n" in text or "\r" in text:
        return False
    if not ext_re.search(text):
        return False
    # Allow spaces in Windows/macOS paths, but reject long prose sentences
    words = text.split()
    if len(words) > 10 and "/" not in text and "\\" not in text:
        return False
    return True


def detect_image_columns(
    df: Any,
    exclude_cols: Optional[Iterable[Any]] = None,
    min_match_ratio: float = 0.6,
) -> List[Any]:
    """Identify columns containing image file paths, PIL Images, or 2D/3D image arrays.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to inspect.
    exclude_cols : iterable, optional
        Columns to skip unconditionally.
    min_match_ratio : float, default=0.6
        Minimum fraction of sampled non-null cells that must look like images.

    Returns
    -------
    list
        Column keys detected as image columns, in DataFrame order.
    """
    if df is None or not hasattr(df, "columns") or not hasattr(df, "iloc") or len(df) == 0:
        return []

    import pandas as pd

    exclude = set(exclude_cols) if exclude_cols is not None else set()
    detected: List[Any] = []

    for idx, col in enumerate(df.columns):
        if col in exclude:
            continue
        s = df.iloc[:, idx]
        dtype = s.dtype
        if (
            pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
        ):
            continue

        non_null = s.dropna()
        if len(non_null) == 0:
            continue

        sample_vals = list(non_null.head(200))
        hits = 0
        valid_checked = 0
        for val in sample_vals:
            if isinstance(val, str) and not val.strip():
                continue
            valid_checked += 1
            if (
                _is_pil_like(val)
                or _is_image_array_like(val)
                or _looks_like_media_path(val, _IMAGE_EXT_RE)
            ):
                hits += 1

        if valid_checked > 0 and (hits / valid_checked) >= float(min_match_ratio):
            detected.append(col)

    return detected


def detect_audio_columns(
    df: Any,
    exclude_cols: Optional[Iterable[Any]] = None,
    min_match_ratio: float = 0.6,
) -> List[Any]:
    """Identify columns containing audio file paths (.wav, .mp3, .flac, .ogg, etc.)."""
    if df is None or not hasattr(df, "columns") or not hasattr(df, "iloc") or len(df) == 0:
        return []

    import pandas as pd

    exclude = set(exclude_cols) if exclude_cols is not None else set()
    detected: List[Any] = []

    for idx, col in enumerate(df.columns):
        if col in exclude:
            continue
        s = df.iloc[:, idx]
        dtype = s.dtype
        if (
            pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_datetime64_any_dtype(dtype)
            or pd.api.types.is_timedelta64_dtype(dtype)
        ):
            continue

        non_null = s.dropna()
        if len(non_null) == 0:
            continue

        sample_vals = list(non_null.head(200))
        hits = 0
        valid_checked = 0
        for val in sample_vals:
            if isinstance(val, str) and not val.strip():
                continue
            valid_checked += 1
            if _looks_like_media_path(val, _AUDIO_EXT_RE):
                hits += 1

        if valid_checked > 0 and (hits / valid_checked) >= float(min_match_ratio):
            detected.append(col)

    return detected


def detect_modalities(
    df: Any,
    text_cols: Optional[Iterable[Any]] = None,
    image_cols: Optional[Iterable[Any]] = None,
    audio_cols: Optional[Iterable[Any]] = None,
    exclude_cols: Optional[Iterable[Any]] = None,
) -> ModalityProfile:
    """Partition DataFrame columns into disjoint numeric, categorical, text, image, and audio modalities."""
    import pandas as pd
    from acdso.nlp import detect_text_columns

    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)

    exclude = set(exclude_cols) if exclude_cols is not None else set()
    all_cols = [c for c in df.columns if c not in exclude]
    col_set = set(all_cols)

    # 1. Image columns (explicit or auto-detected)
    if image_cols is not None:
        eff_image = [c for c in image_cols if c in col_set]
    else:
        eff_image = detect_image_columns(df, exclude_cols=exclude)
    claimed = set(eff_image)

    # 2. Audio columns (explicit or auto-detected)
    if audio_cols is not None:
        eff_audio = [c for c in audio_cols if c in col_set and c not in claimed]
    else:
        eff_audio = detect_audio_columns(df, exclude_cols=exclude | claimed)
    claimed |= set(eff_audio)

    # 3. Numeric columns
    eff_numeric = [
        c for c in all_cols
        if c not in claimed and pd.api.types.is_numeric_dtype(df[c])
    ]
    claimed |= set(eff_numeric)

    # 4. Text columns (explicit or auto-detected excluding image/audio/numeric)
    if text_cols is not None:
        eff_text = [c for c in text_cols if c in col_set and c not in claimed]
    else:
        eff_text = detect_text_columns(df, exclude_cols=exclude | claimed)
    claimed |= set(eff_text)

    # 5. Remaining columns are categorical
    eff_categorical = [c for c in all_cols if c not in claimed]

    # Classify primary modality
    has_tab = bool(eff_numeric or eff_categorical)
    unstructured_kinds = sum(bool(x) for x in (eff_text, eff_image, eff_audio))
    if unstructured_kinds == 0:
        primary = "tabular"
    elif unstructured_kinds > 1 or has_tab:
        primary = "multimodal"
    elif eff_image:
        primary = "image"
    elif eff_text:
        primary = "text"
    else:
        primary = "audio"

    return ModalityProfile(
        numeric_cols=eff_numeric,
        categorical_cols=eff_categorical,
        text_cols=eff_text,
        image_cols=eff_image,
        audio_cols=eff_audio,
        primary_modality=primary,
    )


def get_available_transfer_backends(probe_hardware: bool = False) -> Dict[str, Any]:
    """Report available transfer learning libraries and compute hardware.

    Uses ``importlib.util.find_spec`` so checking availability does NOT trigger
    heavy imports (``torch``, ``transformers``, ``tensorflow``, etc.) unless
    ``probe_hardware=True`` or ``torch`` is already loaded in ``sys.modules``.
    """
    has_torch = _find_spec_safe("torch")
    has_transformers = _find_spec_safe("transformers")
    has_peft = _find_spec_safe("peft")
    has_accelerate = _find_spec_safe("accelerate")
    has_datasets = _find_spec_safe("datasets")
    has_pillow = _find_spec_safe("PIL")
    has_st = _find_spec_safe("sentence_transformers")
    has_timm = _find_spec_safe("timm")
    has_torchvision = _find_spec_safe("torchvision")
    has_ag_mm = _find_spec_safe("autogluon.multimodal")
    has_ludwig = _find_spec_safe("ludwig")
    has_autotrain = _find_spec_safe("autotrain")
    has_autokeras = _find_spec_safe("autokeras")
    has_keras = _find_spec_safe("keras")
    has_tf = _find_spec_safe("tensorflow")
    has_unsloth_pkg = _find_spec_safe("unsloth")

    cuda_available: Optional[bool] = None
    mps_available: Optional[bool] = None
    device = "cpu"

    if has_torch and (probe_hardware or "torch" in sys.modules):
        try:
            import torch

            cuda_available = bool(torch.cuda.is_available())
            mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
            mps_available = bool(mps_backend is not None and mps_backend.is_available())
            if cuda_available:
                device = "cuda"
            elif mps_available:
                device = "mps"
            else:
                device = "cpu"
        except Exception:
            cuda_available = False
            mps_available = False
            device = "cpu"
    elif has_torch:
        device = "auto"

    return {
        "pytorch": has_torch,
        "hf_transformers": has_torch and has_transformers,
        "peft_lora": has_torch and has_transformers and has_peft,
        "accelerate": has_accelerate,
        "datasets": has_datasets,
        "pillow": has_pillow,
        "sentence_transformers": has_st,
        "timm": has_torch and has_timm,
        "torchvision": has_torch and has_torchvision,
        "autogluon_multimodal": has_ag_mm,
        "ludwig": has_ludwig,
        "hf_autotrain": has_autotrain,
        "autokeras": has_autokeras,
        "keras": has_keras or has_tf,
        "tensorflow": has_tf,
        "unsloth": bool(has_unsloth_pkg and (cuda_available is True)),
        "unsloth_package_installed": has_unsloth_pkg,
        "vision_native": has_pillow,
        "feature_extraction": True,
        "cuda_available": cuda_available,
        "mps_available": mps_available,
        "device": device,
    }


def recommend_transfer_config(
    modality_profile: ModalityProfile,
    task: str = "classification",
    n_samples: int = 1000,
    preference: str = "balanced",
    max_latency_ms_per_row: Optional[float] = None,
    backend: str = "auto",
    available_backends: Optional[Dict[str, Any]] = None,
    probe_hardware: bool = False,
) -> TransferConfigRecommendation:
    """Recommend an automated transfer learning backend, backbone, and fine-tuning strategy."""
    avail = (
        dict(available_backends)
        if available_backends is not None
        else get_available_transfer_backends(probe_hardware=probe_hardware)
    )
    pref = str(preference or "balanced").strip().lower()
    req_backend = str(backend or "auto").strip().lower()
    has_gpu = bool(avail.get("cuda_available"))
    device = "cuda" if has_gpu else ("mps" if avail.get("mps_available") else "cpu")

    rationale: List[str] = []
    alternatives: List[str] = []

    for alt_key, alt_name in (
        ("autogluon_multimodal", "autogluon_multimodal"),
        ("ludwig", "ludwig"),
        ("peft_lora", "hf_lora"),
        ("hf_transformers", "hf_transformers"),
        ("hf_autotrain", "hf_autotrain"),
        ("timm", "vision"),
        ("autokeras", "autokeras"),
        ("unsloth", "unsloth"),
        ("feature_extraction", "feature_extraction"),
    ):
        if avail.get(alt_key):
            alternatives.append(alt_name)

    strict_latency = max_latency_ms_per_row is not None and float(max_latency_ms_per_row) <= 15.0
    fast_mode = pref in ("fast", "speed", "safe", "low_risk") or strict_latency

    # Backbone defaults per modality
    text_backbone: Optional[str] = None
    image_backbone: Optional[str] = None
    audio_backbone: Optional[str] = None

    if modality_profile.text_cols:
        if avail.get("sentence_transformers") and fast_mode:
            text_backbone = "sentence-transformers/all-MiniLM-L6-v2"
        elif has_gpu and pref in ("accurate", "accuracy"):
            text_backbone = "microsoft/deberta-v3-small"
        else:
            text_backbone = "distilbert-base-uncased"

    if modality_profile.image_cols:
        if avail.get("timm"):
            image_backbone = "resnet18" if fast_mode or not has_gpu else "convnext_tiny"
        elif avail.get("torchvision"):
            image_backbone = "resnet18" if fast_mode or not has_gpu else "resnet50"
        elif avail.get("hf_transformers") and has_gpu:
            image_backbone = "google/vit-base-patch16-224"
        elif avail.get("keras"):
            image_backbone = "MobileNetV2" if fast_mode else "EfficientNetB0"
        else:
            image_backbone = "builtin_vision"

    if modality_profile.audio_cols:
        audio_backbone = "facebook/wav2vec2-base"

    # Strategy selection
    if strict_latency or n_samples < 40:
        strategy = "frozen"
        rationale.append(
            "Selected frozen pretrained feature extraction for low latency / small sample regime."
        )
    elif has_gpu and pref in ("accurate", "accuracy") and n_samples >= 500:
        strategy = "partial_unfreeze" if not avail.get("peft_lora") else "lora"
        rationale.append("GPU detected with accuracy preference: enabling parameter-efficient/partial fine-tuning.")
    elif avail.get("peft_lora") and modality_profile.text_cols and not fast_mode:
        strategy = "lora"
        rationale.append("PEFT LoRA available: adapting foundation backbone with low-rank adapters.")
    elif avail.get("pytorch") and not fast_mode and n_samples >= 60:
        strategy = "linear_probe"
        rationale.append("CPU environment: using linear probe on pretrained representations for fast convergence.")
    else:
        strategy = "frozen"
        rationale.append("Fast/safe CPU configuration: frozen pretrained embeddings + lightweight tabular head.")

    # Backend selection
    if req_backend != "auto":
        chosen_backend = req_backend
        rationale.append(f"Using explicitly requested backend '{chosen_backend}'.")
    else:
        if modality_profile.primary_modality == "multimodal" and avail.get("autogluon_multimodal") and not strict_latency:
            chosen_backend = "autogluon_multimodal"
            rationale.append("AutoGluon MultiModal available for mixed-modality transfer learning.")
        elif modality_profile.primary_modality == "image":
            if avail.get("timm") or avail.get("torchvision") or avail.get("autokeras") or avail.get("keras"):
                chosen_backend = "vision"
                rationale.append("Vision transfer backend selected for image-primary dataset.")
            else:
                chosen_backend = "feature_extraction"
                rationale.append("Using lightweight native vision feature extraction + ACDSO heads.")
        elif modality_profile.text_cols and avail.get("peft_lora") and strategy == "lora":
            chosen_backend = "hf_lora"
            rationale.append("Hugging Face Transformers + PEFT LoRA selected for text/multimodal adaptation.")
        elif modality_profile.text_cols and avail.get("hf_transformers"):
            chosen_backend = "hf_transformers" if strategy != "frozen" else "feature_extraction"
            rationale.append("Hugging Face Transformers selected for text transfer learning.")
        elif avail.get("ludwig") and modality_profile.audio_cols:
            chosen_backend = "ludwig"
            rationale.append("Ludwig declarative backend selected for audio/multimodal columns.")
        else:
            chosen_backend = "feature_extraction"
            rationale.append("Selected lightweight native feature extraction + risk-optimized ACDSO heads.")

    quantization = "int4" if (chosen_backend in ("unsloth", "hf_autotrain") and has_gpu) else "none"
    lr = 2e-4 if strategy == "lora" else (5e-5 if strategy in ("full_finetune", "partial_unfreeze") else 1e-3)
    epochs = 2 if (not has_gpu and fast_mode) else (3 if not has_gpu else 5)
    batch_size = 32 if has_gpu else 16

    return TransferConfigRecommendation(
        backend=chosen_backend,
        strategy=strategy,
        text_backbone=text_backbone,
        image_backbone=image_backbone,
        audio_backbone=audio_backbone,
        quantization=quantization,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        batch_size=batch_size,
        learning_rate=lr,
        epochs=epochs,
        image_size=224,
        device=device,
        rationale=rationale,
        available_alternatives=alternatives,
    )
