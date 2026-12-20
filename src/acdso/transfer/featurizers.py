"""
ACDSO Transfer Learning - Pretrained Text & Image Featurizers
==============================================================

Scikit-learn compatible transformers that turn unstructured free-text and
image columns into dense, finite numerical embeddings using pretrained
backbones (Hugging Face Transformers, Sentence-Transformers, timm,
torchvision, Keras, custom injected PyTorch modules, or offline vision
descriptors).

All heavy deep-learning packages are imported lazily inside fit/transform.
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted

from acdso.transfer.modalities import _find_spec_safe, _is_image_array_like, _is_pil_like


def _is_missing_scalar(val: Any) -> bool:
    if val is None or val is pd.NA or val is pd.NaT:
        return True
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return True
    if isinstance(val, (str, bytes, os.PathLike)):
        return False
    if _is_pil_like(val) or _is_image_array_like(val):
        return False
    try:
        res = pd.isna(val)
        return bool(res) if isinstance(res, (bool, np.bool_)) else False
    except (TypeError, ValueError):
        return False


def _resolve_torch_device(device: str) -> str:
    dev = str(device or "auto").strip().lower()
    if dev != "auto":
        return dev
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _coerce_2d_columns(
    X: Any,
    default_prefix: str = "col",
) -> Tuple[List[List[Any]], List[str]]:
    """Coerce 1D/2D DataFrame, Series, ndarray, or list into per-column lists."""
    if isinstance(X, pd.DataFrame):
        col_names = [str(c) for c in X.columns]
        cols_vals = [X.iloc[:, i].tolist() for i in range(X.shape[1])]
        return cols_vals, col_names

    if isinstance(X, pd.Series):
        col_name = str(X.name) if X.name is not None else f"{default_prefix}_0"
        return [X.tolist()], [col_name]

    if isinstance(X, np.ndarray):
        arr = X
    elif isinstance(X, (list, tuple)):
        if len(X) == 0:
            return [[]], [f"{default_prefix}_0"]
        first = X[0]
        # Careful: a 2D/3D numpy image array inside a list is a single sample, not a 2D table of columns
        if isinstance(first, (list, tuple, pd.Series)) and not _is_image_array_like(first):
            n_cols = len(first)
            cols_vals = [[row[j] for row in X] for j in range(n_cols)]
            col_names = [f"{default_prefix}_{j}" for j in range(n_cols)]
            return cols_vals, col_names
        return [list(X)], [f"{default_prefix}_0"]
    else:
        arr = np.asarray(X, dtype=object)

    if arr.ndim == 0:
        raise ValueError(f"Expected 1D or 2D input, got 0D scalar.")
    if arr.ndim == 1:
        return [arr.tolist()], [f"{default_prefix}_0"]
    if arr.ndim == 2:
        cols_vals = [arr[:, j].tolist() for j in range(arr.shape[1])]
        col_names = [f"{default_prefix}_{j}" for j in range(arr.shape[1])]
        return cols_vals, col_names
    raise ValueError(f"Expected 1D or 2D tabular column input, got {arr.ndim}D array.")


class PretrainedTextFeaturizer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible pretrained text embedding featurizer.

    Extracts dense semantic embeddings from one or more free-text columns using
    Hugging Face ``transformers`` (mean/CLS pooling), ``sentence_transformers``,
    or a custom injected PyTorch/HF model & tokenizer (ideal for offline or
    domain-specific checkpoints).

    Parameters
    ----------
    model_name : str, default="distilbert-base-uncased"
        Hugging Face Hub model ID, sentence-transformers model name, or local directory.
    backend : str, default="auto"
        One of ``"auto"``, ``"huggingface"``, ``"sentence_transformers"``, ``"custom"``.
    pooling : str, default="mean"
        Token pooling strategy for Hugging Face encoders: ``"mean"`` or ``"cls"``.
    max_length : int, default=128
        Maximum sequence token length.
    batch_size : int, default=32
        Batch size for embedding inference.
    output_dim : int, optional
        If provided, fits a PCA projection to compress each text column's embedding
        to ``min(output_dim, n_samples, raw_dim)`` dimensions.
    normalize_embeddings : bool, default=True
        Whether to L2-normalize embeddings.
    device : str, default="auto"
        Compute device: ``"auto"``, ``"cpu"``, ``"cuda"``, or ``"mps"``.
    random_state : int, optional, default=42
        Random seed for deterministic projection.
    custom_model : Any, optional
        Pre-loaded PyTorch / Hugging Face encoder module (bypasses hub downloads).
    custom_tokenizer : Any, optional
        Pre-loaded Hugging Face tokenizer or callable returning dict with ``input_ids``
        (and optionally ``attention_mask``).
    local_files_only : bool, default=False
        Pass ``local_files_only=True`` to Hugging Face Hub loaders.
    fallback_to_hashing : bool, default=False
        If True and pretrained loading fails (e.g. offline environment without cached
        weights), fall back to deterministic hashed n-gram features with a warning.
    """

    _VALID_BACKENDS = frozenset({"auto", "huggingface", "sentence_transformers", "custom"})
    _VALID_POOLING = frozenset({"mean", "cls"})

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        backend: str = "auto",
        pooling: str = "mean",
        max_length: int = 128,
        batch_size: int = 32,
        output_dim: Optional[int] = None,
        normalize_embeddings: bool = True,
        device: str = "auto",
        random_state: Optional[int] = 42,
        custom_model: Optional[Any] = None,
        custom_tokenizer: Optional[Any] = None,
        local_files_only: bool = False,
        fallback_to_hashing: bool = False,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.pooling = pooling
        self.max_length = max_length
        self.batch_size = batch_size
        self.output_dim = output_dim
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.random_state = random_state
        self.custom_model = custom_model
        self.custom_tokenizer = custom_tokenizer
        self.local_files_only = local_files_only
        self.fallback_to_hashing = fallback_to_hashing

    def _resolve_backend(self) -> str:
        if self.backend not in self._VALID_BACKENDS:
            raise ValueError(
                f"Unknown backend {self.backend!r}. Expected one of {sorted(self._VALID_BACKENDS)}."
            )
        if self.custom_model is not None:
            return "custom"
        if self.backend == "custom":
            raise ValueError("backend='custom' requires custom_model to be provided.")
        if self.backend == "sentence_transformers":
            if not _find_spec_safe("sentence_transformers"):
                raise ImportError(
                    "sentence-transformers is not installed. Install with: "
                    "pip install sentence-transformers"
                )
            return "sentence_transformers"
        if self.backend == "huggingface":
            if not (_find_spec_safe("torch") and _find_spec_safe("transformers")):
                raise ImportError(
                    "PyTorch and Hugging Face transformers are required. Install with: "
                    "pip install acdso[transfer]"
                )
            return "huggingface"

        # auto
        if _find_spec_safe("sentence_transformers") and "sentence-transformers" in str(self.model_name):
            return "sentence_transformers"
        if _find_spec_safe("torch") and _find_spec_safe("transformers"):
            return "huggingface"
        if _find_spec_safe("sentence_transformers"):
            return "sentence_transformers"
        if self.fallback_to_hashing:
            return "hashing_fallback"
        raise ImportError(
            "PretrainedTextFeaturizer requires torch+transformers or sentence-transformers. "
            "Install with: pip install acdso[transfer]"
        )

    def _ensure_encoder_loaded(self) -> None:
        if getattr(self, "_runtime_encoder_ready", False):
            return

        resolved = getattr(self, "backend_used_", None) or self._resolve_backend()
        self.backend_used_ = resolved
        self.device_used_ = _resolve_torch_device(self.device)

        if resolved == "custom":
            self._encoder_model = self.custom_model
            self._encoder_tokenizer = self.custom_tokenizer
            if hasattr(self._encoder_model, "eval"):
                self._encoder_model.eval()
            if hasattr(self._encoder_model, "to"):
                try:
                    self._encoder_model.to(self.device_used_)
                except Exception:
                    self.device_used_ = "cpu"
            self._runtime_encoder_ready = True
            return

        if resolved == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(
                    self.model_name,
                    device=self.device_used_,
                    local_files_only=self.local_files_only,
                )
                self._runtime_encoder_ready = True
                return
            except Exception as exc:
                if not self.fallback_to_hashing:
                    raise
                warnings.warn(
                    f"PretrainedTextFeaturizer failed to load '{self.model_name}' via "
                    f"sentence-transformers ({exc}); falling back to deterministic hashing.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.backend_used_ = "hashing_fallback"
                self._runtime_encoder_ready = True
                return

        if resolved == "huggingface":
            try:
                from transformers import AutoModel, AutoTokenizer

                eff_local_only = bool(
                    self.local_files_only
                    or os.environ.get("HF_HUB_OFFLINE") == "1"
                    or os.environ.get("TRANSFORMERS_OFFLINE") == "1"
                )
                self._encoder_tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    local_files_only=eff_local_only,
                )
                self._encoder_model = AutoModel.from_pretrained(
                    self.model_name,
                    local_files_only=eff_local_only,
                )
                self._encoder_model.eval()
                self._encoder_model.to(self.device_used_)
                self._runtime_encoder_ready = True
                return
            except Exception as exc:
                if not self.fallback_to_hashing:
                    raise
                warnings.warn(
                    f"PretrainedTextFeaturizer failed to load '{self.model_name}' via "
                    f"transformers ({exc}); falling back to deterministic hashing.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self.backend_used_ = "hashing_fallback"
                self._runtime_encoder_ready = True
                return

        # hashing_fallback
        self._runtime_encoder_ready = True

    def _encode_docs_raw(self, docs: List[str]) -> np.ndarray:
        self._ensure_encoder_loaded()
        n = len(docs)
        if n == 0:
            raw_dim = int(getattr(self, "_raw_dim", 1))
            return np.empty((0, raw_dim), dtype=np.float64)

        clean_docs = ["" if _is_missing_scalar(v) else str(v) for v in docs]
        backend = self.backend_used_

        if backend == "hashing_fallback":
            from sklearn.feature_extraction.text import HashingVectorizer

            dim = int(self.output_dim) if (self.output_dim is not None and int(self.output_dim) >= 2) else 64
            hv = HashingVectorizer(
                n_features=max(8, dim),
                alternate_sign=False,
                norm="l2" if self.normalize_embeddings else None,
                ngram_range=(1, 2),
            )
            arr = hv.transform(clean_docs).toarray().astype(np.float64)
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        if backend == "sentence_transformers":
            emb = self._st_model.encode(
                clean_docs,
                batch_size=max(1, int(self.batch_size)),
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=bool(self.normalize_embeddings),
            )
            arr = np.asarray(emb, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

        # huggingface or custom PyTorch/HF model
        import torch

        model = self._encoder_model
        # Prefer the underlying base encoder if a *ForSequenceClassification wrapper was passed
        encoder_callable = getattr(model, "base_model", model)
        if encoder_callable is None or not callable(encoder_callable):
            encoder_callable = model
        tokenizer = self._encoder_tokenizer
        bs = max(1, int(self.batch_size))
        max_len = max(4, int(self.max_length))
        device = self.device_used_

        chunks: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, n, bs):
                batch_texts = clean_docs[start : start + bs]
                if tokenizer is not None:
                    encoded = tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=max_len,
                        return_tensors="pt",
                    )
                    encoded = {
                        k: (v.to(device) if hasattr(v, "to") else v)
                        for k, v in encoded.items()
                    }
                    outputs = encoder_callable(**encoded)
                    attn_mask = encoded.get("attention_mask")
                else:
                    # Fallback for custom encoder accepting raw string batches
                    outputs = encoder_callable(batch_texts)
                    attn_mask = None

                if hasattr(outputs, "last_hidden_state"):
                    hidden = outputs.last_hidden_state
                elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    hidden = outputs.pooler_output
                elif hasattr(outputs, "logits") and outputs.logits is not None:
                    hidden = outputs.logits
                elif isinstance(outputs, (tuple, list)):
                    hidden = outputs[0]
                else:
                    hidden = outputs

                if hidden.ndim == 3:
                    if self.pooling == "cls":
                        pooled = hidden[:, 0, :]
                    elif attn_mask is not None:
                        mask = attn_mask.unsqueeze(-1).to(hidden.dtype)
                        denom = mask.sum(dim=1).clamp(min=1e-9)
                        pooled = (hidden * mask).sum(dim=1) / denom
                    else:
                        pooled = hidden.mean(dim=1)
                elif hidden.ndim == 2:
                    pooled = hidden
                else:
                    pooled = hidden.reshape(len(batch_texts), -1)

                chunks.append(pooled.detach().cpu().numpy().astype(np.float64))

        arr = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if self.normalize_embeddings:
            arr = _l2_normalize(arr)
        return arr

    def _build_feature_names_out(self, col_labels: List[str]) -> np.ndarray:
        names: List[str] = []
        multi = len(self._col_dims) > 1
        for j, width in enumerate(self._col_dims):
            prefix = f"{col_labels[j]}__" if multi else ""
            for k in range(width):
                names.append(f"{prefix}emb_{k}")
        return np.asarray(names, dtype=object)

    def fit(self, X: Any, y: Any = None) -> "PretrainedTextFeaturizer":
        if self.pooling not in self._VALID_POOLING:
            raise ValueError(
                f"Unknown pooling {self.pooling!r}. Expected one of {sorted(self._VALID_POOLING)}."
            )
        if int(self.max_length) < 1:
            raise ValueError(f"max_length must be >= 1, got {self.max_length!r}.")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}.")
        if self.output_dim is not None and int(self.output_dim) < 1:
            raise ValueError(f"output_dim must be >= 1, got {self.output_dim!r}.")

        cols_docs, col_names = _coerce_2d_columns(X, default_prefix="text")
        if len(cols_docs) == 0 or len(cols_docs[0]) == 0:
            raise ValueError("Cannot fit PretrainedTextFeaturizer on empty input.")

        self.backend_used_ = self._resolve_backend()
        self._runtime_encoder_ready = False
        self._ensure_encoder_loaded()

        self.n_features_in_ = len(cols_docs)
        self._col_names = col_names
        if isinstance(X, pd.DataFrame) and all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        self._projectors: List[Optional[PCA]] = []
        self._col_dims: List[int] = []
        self._raw_dim: int = 1

        for docs in cols_docs:
            emb = self._encode_docs_raw(docs)
            raw_dim = int(emb.shape[1])
            self._raw_dim = raw_dim
            if self.output_dim is not None and int(self.output_dim) < raw_dim:
                n_comp = min(int(self.output_dim), emb.shape[0], raw_dim)
                if n_comp >= 1 and emb.shape[0] >= 2:
                    pca = PCA(n_components=n_comp, random_state=self.random_state)
                    pca.fit(emb)
                    self._projectors.append(pca)
                    self._col_dims.append(n_comp)
                else:
                    self._projectors.append(None)
                    self._col_dims.append(raw_dim)
            else:
                self._projectors.append(None)
                self._col_dims.append(raw_dim)

        self.feature_names_out_ = self._build_feature_names_out(col_names)
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["_col_dims", "_projectors", "n_features_in_", "feature_names_out_"])
        cols_docs, _ = _coerce_2d_columns(X, default_prefix="text")
        if len(cols_docs) != self.n_features_in_:
            raise ValueError(
                f"X has {len(cols_docs)} column(s), expected {self.n_features_in_}."
            )

        n_rows = len(cols_docs[0])
        total_width = len(self.feature_names_out_)
        if n_rows == 0:
            return np.empty((0, total_width), dtype=np.float64)

        blocks: List[np.ndarray] = []
        for docs, proj in zip(cols_docs, self._projectors):
            emb = self._encode_docs_raw(docs)
            if proj is not None:
                emb = proj.transform(emb).astype(np.float64)
                if self.normalize_embeddings:
                    emb = _l2_normalize(emb)
            blocks.append(np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64))

        return blocks[0] if len(blocks) == 1 else np.hstack(blocks)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["_col_dims", "n_features_in_", "feature_names_out_"])
        if input_features is None:
            return self.feature_names_out_.copy()
        labels = [str(c) for c in input_features]
        if len(labels) != self.n_features_in_:
            raise ValueError(
                f"input_features has {len(labels)} feature(s), expected {self.n_features_in_}."
            )
        return self._build_feature_names_out(labels)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        # Keep pickles lightweight for hub models; preserve injected custom models
        if self.custom_model is None:
            state.pop("_encoder_model", None)
            state.pop("_encoder_tokenizer", None)
            state.pop("_st_model", None)
            state["_runtime_encoder_ready"] = False
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self.custom_model is None:
            self._runtime_encoder_ready = False


def _load_rgb_array(val: Any, image_size: int) -> Tuple[Optional[np.ndarray], bool]:
    """Load an image path, PIL Image, or numpy array into an (H, W, 3) float32 array in [0, 1]."""
    if _is_missing_scalar(val):
        return None, False

    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow is required for image transfer learning. Install with: pip install pillow"
        ) from exc

    img = None
    try:
        if _is_pil_like(val):
            img = val.convert("RGB")
        elif _is_image_array_like(val):
            arr = np.asarray(val)
            if arr.dtype != np.uint8:
                if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
                    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                else:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                img = Image.fromarray(arr).convert("RGB")
            elif arr.ndim == 3 and arr.shape[2] == 1:
                img = Image.fromarray(arr[:, :, 0]).convert("RGB")
            else:
                img = Image.fromarray(arr[:, :, :3]).convert("RGB")
        elif isinstance(val, (str, os.PathLike)):
            path_str = os.fspath(val).strip()
            if not path_str or not os.path.isfile(path_str):
                return None, False
            with Image.open(path_str) as opened:
                img = opened.convert("RGB")
        else:
            return None, False

        resample = getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR)
        resized = img.resize((image_size, image_size), resample=resample)
        arr_f = np.asarray(resized, dtype=np.float32) / 255.0
        return arr_f, True
    except Exception:
        return None, False


def _extract_builtin_vision_descriptor(rgb_arr: np.ndarray) -> np.ndarray:
    """Extract a deterministic 64-dim spatial color + gradient descriptor (offline fallback)."""
    # 1. Global RGB mean, std, min, max, skew-proxy (15 dims)
    means = rgb_arr.mean(axis=(0, 1))
    stds = rgb_arr.std(axis=(0, 1))
    q25 = np.percentile(rgb_arr, 25, axis=(0, 1))
    q50 = np.percentile(rgb_arr, 50, axis=(0, 1))
    q75 = np.percentile(rgb_arr, 75, axis=(0, 1))

    # 2. 2x2 spatial pyramid RGB mean + std (24 dims)
    h, w, _ = rgb_arr.shape
    hm, wm = max(1, h // 2), max(1, w // 2)
    quads = [
        rgb_arr[:hm, :wm],
        rgb_arr[:hm, wm:],
        rgb_arr[hm:, :wm],
        rgb_arr[hm:, wm:],
    ]
    quad_feats: List[np.ndarray] = []
    for q in quads:
        if q.size == 0:
            quad_feats.append(np.zeros(6, dtype=np.float64))
        else:
            quad_feats.append(np.concatenate([q.mean(axis=(0, 1)), q.std(axis=(0, 1))]))

    # 3. 16-bin RGB channel histograms (5 bins per channel = 15 dims)
    hists = []
    for c in range(3):
        h_c, _ = np.histogram(rgb_arr[:, :, c], bins=5, range=(0.0, 1.0))
        hists.append(h_c.astype(np.float64) / max(1.0, float(h_c.sum())))

    # 4. Edge/gradient orientation + magnitude summary (10 dims)
    gray = 0.299 * rgb_arr[:, :, 0] + 0.587 * rgb_arr[:, :, 1] + 0.114 * rgb_arr[:, :, 2]
    gy, gx = np.gradient(gray)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.arctan2(gy, gx)
    orient_hist, _ = np.histogram(ang, bins=8, range=(-np.pi, np.pi), weights=mag)
    orient_sum = float(orient_hist.sum())
    if orient_sum > 1e-12:
        orient_hist = orient_hist / orient_sum
    edge_stats = np.array([float(mag.mean()), float(mag.std())], dtype=np.float64)

    vec = np.concatenate(
        [means, stds, q25, q50, q75] + quad_feats + hists + [orient_hist, edge_stats]
    ).astype(np.float64)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


class PretrainedImageFeaturizer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible vision transfer learning feature extractor.

    Automates image loading, RGB conversion, resizing, ImageNet normalization,
    and dense feature extraction from pretrained vision backbones across
    ``timm``, ``torchvision``, Hugging Face vision models (ViT/ConvNeXt/ResNet),
    ``keras.applications``, custom PyTorch ``nn.Module`` backbones, or a
    deterministic offline spatial/gradient descriptor (``builtin_vision``).
    """

    _VALID_BACKENDS = frozenset(
        {"auto", "timm", "torchvision", "huggingface", "keras", "builtin_vision", "custom"}
    )
    _IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        model_name: str = "resnet18",
        backend: str = "auto",
        image_size: int = 224,
        batch_size: int = 16,
        output_dim: Optional[int] = None,
        normalize_embeddings: bool = True,
        device: str = "auto",
        random_state: Optional[int] = 42,
        custom_model: Optional[Any] = None,
        local_files_only: bool = False,
        fallback_to_builtin: bool = True,
    ) -> None:
        self.model_name = model_name
        self.backend = backend
        self.image_size = image_size
        self.batch_size = batch_size
        self.output_dim = output_dim
        self.normalize_embeddings = normalize_embeddings
        self.device = device
        self.random_state = random_state
        self.custom_model = custom_model
        self.local_files_only = local_files_only
        self.fallback_to_builtin = fallback_to_builtin

    def _resolve_backend(self) -> str:
        if self.backend not in self._VALID_BACKENDS:
            raise ValueError(
                f"Unknown backend {self.backend!r}. Expected one of {sorted(self._VALID_BACKENDS)}."
            )
        if self.custom_model is not None:
            return "custom"
        if self.backend == "custom":
            raise ValueError("backend='custom' requires custom_model to be provided.")
        if self.backend == "builtin_vision" or self.model_name == "builtin_vision":
            return "builtin_vision"
        if self.backend != "auto":
            return self.backend

        # auto selection
        if "/" in str(self.model_name) and _find_spec_safe("torch") and _find_spec_safe("transformers"):
            return "huggingface"
        if _find_spec_safe("torch") and _find_spec_safe("timm"):
            return "timm"
        if _find_spec_safe("torch") and _find_spec_safe("torchvision"):
            return "torchvision"
        if _find_spec_safe("keras") or _find_spec_safe("tensorflow"):
            return "keras"
        return "builtin_vision"

    def _ensure_encoder_loaded(self) -> None:
        if getattr(self, "_runtime_encoder_ready", False):
            return

        resolved = getattr(self, "backend_used_", None) or self._resolve_backend()
        self.backend_used_ = resolved
        self.device_used_ = _resolve_torch_device(self.device)

        if resolved == "builtin_vision":
            self._runtime_encoder_ready = True
            return

        if resolved == "custom":
            self._encoder_model = self.custom_model
            if hasattr(self._encoder_model, "eval"):
                self._encoder_model.eval()
            if hasattr(self._encoder_model, "to"):
                try:
                    self._encoder_model.to(self.device_used_)
                except Exception:
                    self.device_used_ = "cpu"
            self._runtime_encoder_ready = True
            return

        try:
            if resolved == "timm":
                import timm

                model = timm.create_model(self.model_name, pretrained=True, num_classes=0)
                model.eval()
                model.to(self.device_used_)
                self._encoder_model = model
                self._runtime_encoder_ready = True
                return

            if resolved == "torchvision":
                import torch.nn as nn
                import torchvision.models as tv_models

                model = tv_models.get_model(self.model_name, weights="DEFAULT")
                if hasattr(model, "fc"):
                    model.fc = nn.Identity()
                elif hasattr(model, "classifier"):
                    model.classifier = nn.Identity()
                elif hasattr(model, "heads"):
                    model.heads = nn.Identity()
                model.eval()
                model.to(self.device_used_)
                self._encoder_model = model
                self._runtime_encoder_ready = True
                return

            if resolved == "huggingface":
                from transformers import AutoModel

                model = AutoModel.from_pretrained(
                    self.model_name,
                    local_files_only=self.local_files_only,
                )
                model.eval()
                model.to(self.device_used_)
                self._encoder_model = model
                self._runtime_encoder_ready = True
                return

            if resolved == "keras":
                try:
                    import keras
                    apps = keras.applications
                except ImportError:
                    from tensorflow import keras
                    apps = keras.applications

                app_cls = getattr(apps, self.model_name, None) or getattr(apps, "MobileNetV2")
                self._keras_model = app_cls(
                    include_top=False,
                    weights="imagenet",
                    pooling="avg",
                    input_shape=(int(self.image_size), int(self.image_size), 3),
                )
                self._runtime_encoder_ready = True
                return
        except Exception as exc:
            if not self.fallback_to_builtin:
                raise
            warnings.warn(
                f"PretrainedImageFeaturizer failed to load '{self.model_name}' via "
                f"{resolved} ({exc}); falling back to builtin_vision descriptors.",
                RuntimeWarning,
                stacklevel=2,
            )
            self.backend_used_ = "builtin_vision"
            self._runtime_encoder_ready = True

    def _encode_images_raw(self, values: List[Any]) -> np.ndarray:
        self._ensure_encoder_loaded()
        n = len(values)
        if n == 0:
            raw_dim = int(getattr(self, "_raw_dim", 64))
            return np.empty((0, raw_dim), dtype=np.float64)

        img_size = max(8, int(self.image_size))
        loaded_arrays: List[np.ndarray] = []
        valid_mask: List[bool] = []
        missing_count = 0

        for v in values:
            arr, ok = _load_rgb_array(v, img_size)
            if ok and arr is not None:
                loaded_arrays.append(arr)
                valid_mask.append(True)
            else:
                loaded_arrays.append(np.zeros((img_size, img_size, 3), dtype=np.float32))
                valid_mask.append(False)
                missing_count += 1

        self.missing_image_count_ = int(getattr(self, "missing_image_count_", 0)) + missing_count
        backend = self.backend_used_

        if backend == "builtin_vision":
            vecs = [
                _extract_builtin_vision_descriptor(arr) if ok else np.zeros(64, dtype=np.float64)
                for arr, ok in zip(loaded_arrays, valid_mask)
            ]
            out = np.vstack(vecs).astype(np.float64)
            if self.normalize_embeddings:
                out = _l2_normalize(out)
            return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

        if backend == "keras":
            batch_np = np.stack(loaded_arrays, axis=0) * 255.0
            preds = self._keras_model.predict(batch_np, batch_size=max(1, int(self.batch_size)), verbose=0)
            out = np.asarray(preds, dtype=np.float64)
            if out.ndim == 1:
                out = out.reshape(-1, 1)
            for idx, ok in enumerate(valid_mask):
                if not ok:
                    out[idx] = 0.0
            out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
            if self.normalize_embeddings:
                out = _l2_normalize(out)
            return out

        # PyTorch backends: custom, timm, torchvision, huggingface
        import torch

        model = self._encoder_model
        bs = max(1, int(self.batch_size))
        device = self.device_used_
        chunks: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n, bs):
                batch_list = loaded_arrays[start : start + bs]
                batch_np = np.stack(batch_list, axis=0)  # (B, H, W, 3)
                batch_norm = (batch_np - self._IMAGENET_MEAN) / self._IMAGENET_STD
                tensor = torch.from_numpy(batch_norm.transpose(0, 3, 1, 2)).to(device=device, dtype=torch.float32)

                if backend == "huggingface":
                    outputs = model(pixel_values=tensor)
                else:
                    try:
                        outputs = model(tensor)
                    except TypeError:
                        outputs = model(pixel_values=tensor)

                if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    feat = outputs.pooler_output
                elif hasattr(outputs, "last_hidden_state"):
                    feat = outputs.last_hidden_state.mean(dim=1)
                elif isinstance(outputs, (tuple, list)):
                    feat = outputs[0]
                else:
                    feat = outputs

                if feat.ndim > 2:
                    feat = feat.mean(dim=tuple(range(2, feat.ndim)))
                chunks.append(feat.detach().cpu().numpy().astype(np.float64))

        out = np.vstack(chunks) if len(chunks) > 1 else chunks[0]
        for idx, ok in enumerate(valid_mask):
            if not ok:
                out[idx] = 0.0
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        if self.normalize_embeddings:
            out = _l2_normalize(out)
        return out

    def _build_feature_names_out(self, col_labels: List[str]) -> np.ndarray:
        names: List[str] = []
        multi = len(self._col_dims) > 1
        for j, width in enumerate(self._col_dims):
            prefix = f"{col_labels[j]}__" if multi else ""
            for k in range(width):
                names.append(f"{prefix}img_emb_{k}")
        return np.asarray(names, dtype=object)

    def fit(self, X: Any, y: Any = None) -> "PretrainedImageFeaturizer":
        if int(self.image_size) < 8:
            raise ValueError(f"image_size must be >= 8, got {self.image_size!r}.")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}.")
        if self.output_dim is not None and int(self.output_dim) < 1:
            raise ValueError(f"output_dim must be >= 1, got {self.output_dim!r}.")

        cols_vals, col_names = _coerce_2d_columns(X, default_prefix="image")
        if len(cols_vals) == 0 or len(cols_vals[0]) == 0:
            raise ValueError("Cannot fit PretrainedImageFeaturizer on empty input.")

        self.backend_used_ = self._resolve_backend()
        self._runtime_encoder_ready = False
        self.missing_image_count_ = 0
        self._ensure_encoder_loaded()

        self.n_features_in_ = len(cols_vals)
        self._col_names = col_names
        if isinstance(X, pd.DataFrame) and all(isinstance(c, str) for c in X.columns):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        elif hasattr(self, "feature_names_in_"):
            delattr(self, "feature_names_in_")

        self._projectors: List[Optional[PCA]] = []
        self._col_dims: List[int] = []
        self._raw_dim: int = 64

        for vals in cols_vals:
            emb = self._encode_images_raw(vals)
            raw_dim = int(emb.shape[1])
            self._raw_dim = raw_dim
            if self.output_dim is not None and int(self.output_dim) < raw_dim:
                n_comp = min(int(self.output_dim), emb.shape[0], raw_dim)
                if n_comp >= 1 and emb.shape[0] >= 2:
                    pca = PCA(n_components=n_comp, random_state=self.random_state)
                    pca.fit(emb)
                    self._projectors.append(pca)
                    self._col_dims.append(n_comp)
                else:
                    self._projectors.append(None)
                    self._col_dims.append(raw_dim)
            else:
                self._projectors.append(None)
                self._col_dims.append(raw_dim)

        self.feature_names_out_ = self._build_feature_names_out(col_names)
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["_col_dims", "_projectors", "n_features_in_", "feature_names_out_"])
        cols_vals, _ = _coerce_2d_columns(X, default_prefix="image")
        if len(cols_vals) != self.n_features_in_:
            raise ValueError(
                f"X has {len(cols_vals)} column(s), expected {self.n_features_in_}."
            )

        n_rows = len(cols_vals[0])
        total_width = len(self.feature_names_out_)
        if n_rows == 0:
            return np.empty((0, total_width), dtype=np.float64)

        blocks: List[np.ndarray] = []
        for vals, proj in zip(cols_vals, self._projectors):
            emb = self._encode_images_raw(vals)
            if proj is not None:
                emb = proj.transform(emb).astype(np.float64)
                if self.normalize_embeddings:
                    emb = _l2_normalize(emb)
            blocks.append(np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64))

        return blocks[0] if len(blocks) == 1 else np.hstack(blocks)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, ["_col_dims", "n_features_in_", "feature_names_out_"])
        if input_features is None:
            return self.feature_names_out_.copy()
        labels = [str(c) for c in input_features]
        if len(labels) != self.n_features_in_:
            raise ValueError(
                f"input_features has {len(labels)} feature(s), expected {self.n_features_in_}."
            )
        return self._build_feature_names_out(labels)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        if self.custom_model is None:
            state.pop("_encoder_model", None)
            state.pop("_keras_model", None)
            state["_runtime_encoder_ready"] = False
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        if self.custom_model is None:
            self._runtime_encoder_ready = False
