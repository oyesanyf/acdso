"""
ACDSO Transfer Learning - Native Automated Transfer Learning Engine
====================================================================

Provides:
- ``_detect_lora_target_modules`` and ``_apply_transfer_strategy`` for
  automated freeze/unfreeze scheduling and PEFT/LoRA adapter injection
- ``_PyTorchTransferEstimator``: scikit-learn compatible, picklable PyTorch
  transfer learning estimator supporting text, vision, and multimodal fusion
- ``ACDSOTransferLearner``: risk-optimized multi-objective automated transfer
  learning estimator unifying modality detection, backbone recommendation,
  grouped/temporal CV, constraint pruning, Pareto knee-point selection,
  external AutoML transfer adapters, and strict JSON audit trails.
"""

from __future__ import annotations

import copy
import math
import time
import tracemalloc
import warnings
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from acdso.cv import (
    build_cv_splitter,
    iter_cv_splits,
    resolve_cv_strategy_name,
    validate_groups,
)
from acdso.pareto import CandidateResult, knee_point_selection, pareto_front
from acdso.risk import RiskReport, analyze_risk, compute_risk_penalty
from acdso.transfer.featurizers import (
    PretrainedImageFeaturizer,
    PretrainedTextFeaturizer,
    _load_rgb_array,
    _resolve_torch_device,
)
from acdso.transfer.modalities import (
    VALID_TRANSFER_BACKENDS,
    VALID_TRANSFER_STRATEGIES,
    ModalityProfile,
    TransferConfigRecommendation,
    _find_spec_safe,
    detect_modalities,
    get_available_transfer_backends,
    recommend_transfer_config,
)
from acdso.utils import (
    build_preprocessor,
    infer_target_type,
    measure_latency_ms_per_row,
)


_HEAD_NAME_HINTS = ("classifier", "score", "head", "fc", "out_proj", "lm_head", "fusion_head")


def _count_parameters(model: Any) -> Dict[str, Any]:
    total = 0
    trainable = 0
    for p in model.parameters():
        n = int(p.numel())
        total += n
        if p.requires_grad:
            trainable += n
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(pct, 4),
    }


def _detect_lora_target_modules(model: Any) -> List[str]:
    """Auto-discover linear projection layer leaf names suitable for PEFT LoRA."""
    import torch.nn as nn

    linear_leaf_names: List[str] = []
    for full_name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            leaf = full_name.split(".")[-1]
            lower_full = full_name.lower()
            if any(h == leaf.lower() or f".{h}" in lower_full for h in _HEAD_NAME_HINTS):
                continue
            if leaf not in linear_leaf_names:
                linear_leaf_names.append(leaf)

    if not linear_leaf_names:
        return []

    leaf_set = set(linear_leaf_names)
    priority_groups = (
        ["query", "value"],
        ["q_proj", "v_proj"],
        ["q_lin", "v_lin"],
        ["query_key_value"],
        ["c_attn"],
        ["qkv"],
    )
    for group in priority_groups:
        if all(g in leaf_set for g in group):
            return list(group)

    # Fallback: target up to 4 encoder linear leaf names
    return linear_leaf_names[:4]


def _is_head_param(name: str) -> bool:
    low = name.lower()
    parts = low.split(".")
    return any(p in _HEAD_NAME_HINTS for p in parts)


def _apply_transfer_strategy(
    model: Any,
    strategy: str = "lora",
    *,
    unfreeze_layers: int = 2,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: Optional[List[str]] = None,
    use_hf_seq_cls_task: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Apply freeze/unfreeze or PEFT/LoRA strategy to a PyTorch model.

    Returns ``(adapted_model, strategy_metadata)``.
    """
    strat = str(strategy or "auto").strip().lower()
    if strat == "auto":
        strat = "lora" if _find_spec_safe("peft") else "linear_probe"

    if strat in ("frozen", "linear_probe"):
        has_head = False
        for name, p in model.named_parameters():
            if _is_head_param(name):
                p.requires_grad = True
                has_head = True
            else:
                p.requires_grad = False
        if not has_head:
            # Ensure at least the last parameter tensor is trainable
            params = list(model.parameters())
            for p in params[-2:]:
                p.requires_grad = True
        stats = _count_parameters(model)
        stats.update({"strategy_applied": strat, "lora_applied": False, "target_modules": []})
        return model, stats

    if strat == "full_finetune":
        for p in model.parameters():
            p.requires_grad = True
        stats = _count_parameters(model)
        stats.update({"strategy_applied": "full_finetune", "lora_applied": False, "target_modules": []})
        return model, stats

    if strat == "lora":
        if _find_spec_safe("peft"):
            try:
                from peft import LoraConfig, TaskType, get_peft_model

                targets = (
                    list(lora_target_modules)
                    if lora_target_modules
                    else _detect_lora_target_modules(model)
                )
                if targets:
                    head_modules = []
                    for full_name, _ in model.named_modules():
                        leaf = full_name.split(".")[-1]
                        if leaf in _HEAD_NAME_HINTS and leaf not in head_modules:
                            head_modules.append(leaf)

                    cfg_kwargs: Dict[str, Any] = {
                        "r": max(1, int(lora_r)),
                        "lora_alpha": max(1, int(lora_alpha)),
                        "lora_dropout": float(lora_dropout),
                        "target_modules": targets,
                        "bias": "none",
                    }
                    if use_hf_seq_cls_task:
                        cfg_kwargs["task_type"] = TaskType.SEQ_CLS
                    elif head_modules:
                        cfg_kwargs["modules_to_save"] = head_modules

                    lora_cfg = LoraConfig(**cfg_kwargs)
                    peft_model = get_peft_model(model, lora_cfg)
                    # Guarantee head weights stay trainable if modules_to_save did not catch them
                    for name, p in peft_model.named_parameters():
                        if _is_head_param(name):
                            p.requires_grad = True
                    stats = _count_parameters(peft_model)
                    stats.update(
                        {
                            "strategy_applied": "lora",
                            "lora_applied": True,
                            "lora_r": max(1, int(lora_r)),
                            "lora_alpha": max(1, int(lora_alpha)),
                            "target_modules": targets,
                        }
                    )
                    return peft_model, stats
            except Exception as exc:
                warnings.warn(
                    f"LoRA injection failed ({type(exc).__name__}: {exc}); "
                    "falling back to partial_unfreeze.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        # Fallback if peft missing or no linear layers available
        strat = "partial_unfreeze"

    # partial_unfreeze
    for name, p in model.named_parameters():
        p.requires_grad = _is_head_param(name)

    named_params = [(n, p) for n, p in model.named_parameters() if not _is_head_param(n)]
    n_unfreeze_tensors = max(2, int(unfreeze_layers) * 4)
    for _, p in named_params[-n_unfreeze_tensors:]:
        p.requires_grad = True

    stats = _count_parameters(model)
    stats.update(
        {
            "strategy_applied": "partial_unfreeze",
            "lora_applied": False,
            "unfreeze_layers": int(unfreeze_layers),
            "target_modules": [],
        }
    )
    return model, stats


def _build_lightweight_cnn(in_channels: int = 3, embed_dim: int = 32) -> Any:
    """Compact PyTorch ConvNet backbone for offline vision/multimodal fine-tuning."""
    import torch.nn as nn

    class _CompactVisionEncoder(nn.Module):
        def __init__(self, c_in: int, d_out: int) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(c_in, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, d_out, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.proj = nn.Linear(d_out, d_out)

        def forward(self, x: Any) -> Any:
            h = self.features(x).flatten(1)
            return self.proj(h)

    return _CompactVisionEncoder(in_channels, embed_dim)


def _build_fusion_net(
    text_encoder: Optional[Any],
    text_dim: int,
    image_encoder: Optional[Any],
    image_dim: int,
    tabular_dim: int,
    out_dim: int,
    pooling: str = "mean",
) -> Any:
    """Build a PyTorch multimodal fusion module combining text, vision, and tabular branches."""
    import torch
    import torch.nn as nn

    class _MultimodalFusionNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.text_encoder = text_encoder
            self.image_encoder = image_encoder
            self.pooling = pooling
            total_in = max(1, int(text_dim) + int(image_dim) + int(tabular_dim))
            hidden = min(128, max(32, total_in))
            self.fusion_head = nn.Sequential(
                nn.LayerNorm(total_in),
                nn.Linear(total_in, hidden),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden, out_dim),
            )

        def _pool_text(self, outputs: Any, attn_mask: Optional[Any]) -> Any:
            if hasattr(outputs, "last_hidden_state"):
                hidden = outputs.last_hidden_state
            elif hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                hidden = outputs.pooler_output
            elif isinstance(outputs, (tuple, list)):
                hidden = outputs[0]
            else:
                hidden = outputs

            if hidden.ndim == 3:
                if self.pooling == "cls":
                    return hidden[:, 0, :]
                if attn_mask is not None:
                    mask = attn_mask.unsqueeze(-1).to(hidden.dtype)
                    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                return hidden.mean(dim=1)
            if hidden.ndim == 2:
                return hidden
            return hidden.reshape(hidden.shape[0], -1)

        def _pool_image(self, outputs: Any) -> Any:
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
            return feat

        def forward(
            self,
            text_inputs: Optional[Dict[str, Any]] = None,
            pixel_values: Optional[Any] = None,
            tabular_features: Optional[Any] = None,
        ) -> Any:
            parts: List[Any] = []
            if self.text_encoder is not None and text_inputs is not None:
                t_out = self.text_encoder(**text_inputs)
                parts.append(self._pool_text(t_out, text_inputs.get("attention_mask")))
            if self.image_encoder is not None and pixel_values is not None:
                try:
                    i_out = self.image_encoder(pixel_values)
                except TypeError:
                    i_out = self.image_encoder(pixel_values=pixel_values)
                parts.append(self._pool_image(i_out))
            if tabular_features is not None:
                parts.append(tabular_features)
            fused = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            return self.fusion_head(fused)

    return _MultimodalFusionNet()


class _PyTorchTransferEstimator(BaseEstimator):
    """Scikit-learn compatible PyTorch fine-tuning / LoRA transfer learning estimator.

    Handles single-modality (text or image) and multimodal (tabular + text + image)
    DataFrames with automated freeze/unfreeze or PEFT LoRA adaptation.
    """

    _IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        task: str = "classification",
        backbone: Optional[str] = None,
        strategy: str = "lora",
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: Optional[float] = None,
        weight_decay: float = 0.01,
        unfreeze_layers: int = 2,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        max_length: int = 128,
        image_size: int = 64,
        text_cols: Optional[List[str]] = None,
        image_cols: Optional[List[str]] = None,
        device: str = "auto",
        time_budget_s: Optional[float] = None,
        random_state: int = 42,
        custom_text_model: Optional[Any] = None,
        custom_tokenizer: Optional[Any] = None,
        custom_image_model: Optional[Any] = None,
        local_files_only: bool = False,
    ) -> None:
        self.task = task
        self.backbone = backbone
        self.strategy = strategy
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.unfreeze_layers = unfreeze_layers
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self.max_length = max_length
        self.image_size = image_size
        self.text_cols = text_cols
        self.image_cols = image_cols
        self.device = device
        self.time_budget_s = time_budget_s
        self.random_state = random_state
        self.custom_text_model = custom_text_model
        self.custom_tokenizer = custom_tokenizer
        self.custom_image_model = custom_image_model
        self.local_files_only = local_files_only

    def _concat_text_rows(self, df: pd.DataFrame, text_cols: List[Any]) -> List[str]:
        if not text_cols:
            return []
        out: List[str] = []
        for idx in range(len(df)):
            pieces = []
            for c in text_cols:
                val = df[c].iloc[idx]
                if val is not None and not (isinstance(val, float) and math.isnan(val)):
                    s = str(val).strip()
                    if s and s.lower() != "nan":
                        pieces.append(s)
            out.append(" [SEP] ".join(pieces) if pieces else "")
        return out

    def _load_image_batch(self, values: List[Any]) -> np.ndarray:
        img_size = max(8, int(self.image_size))
        batch = []
        for val in values:
            arr, ok = _load_rgb_array(val, img_size)
            if ok and arr is not None:
                norm = (arr - self._IMAGENET_MEAN) / self._IMAGENET_STD
            else:
                norm = np.zeros((img_size, img_size, 3), dtype=np.float32)
            batch.append(norm.transpose(2, 0, 1))
        return np.stack(batch, axis=0).astype(np.float32)

    def _init_text_branch(self, n_outputs: int, pure_hf_seq_cls: bool) -> Tuple[Optional[Any], Optional[Any], int, bool]:
        if self.custom_text_model is not None:
            model_copy = copy.deepcopy(self.custom_text_model)
            tok = self.custom_tokenizer
            if pure_hf_seq_cls and hasattr(model_copy, "classifier"):
                return model_copy, tok, 0, True
            # Determine hidden dim via config or dummy forward
            cfg = getattr(model_copy, "config", None)
            dim = int(getattr(cfg, "hidden_size", 0) or 0)
            if dim <= 0:
                import torch
                with torch.no_grad():
                    enc = tok(["probe"], padding=True, truncation=True, max_length=min(16, int(self.max_length)), return_tensors="pt")
                    out = model_copy(**enc)
                    h = getattr(out, "last_hidden_state", out[0] if isinstance(out, (tuple, list)) else out)
                    dim = int(h.shape[-1])
            return model_copy, tok, dim, False

        model_id = self.backbone or "distilbert-base-uncased"
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=self.local_files_only)
        if pure_hf_seq_cls:
            problem_type = "regression" if self.task == "regression" else "single_label_classification"
            model = AutoModelForSequenceClassification.from_pretrained(
                model_id,
                num_labels=n_outputs,
                problem_type=problem_type,
                ignore_mismatched_sizes=True,
                local_files_only=self.local_files_only,
            )
            return model, tok, 0, True

        encoder = AutoModel.from_pretrained(model_id, local_files_only=self.local_files_only)
        dim = int(getattr(getattr(encoder, "config", None), "hidden_size", 768))
        return encoder, tok, dim, False

    def _init_image_branch(self) -> Tuple[Any, int]:
        import torch

        if self.custom_image_model is not None:
            enc = copy.deepcopy(self.custom_image_model)
            img_size = max(8, int(self.image_size))
            with torch.no_grad():
                probe = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
                try:
                    out = enc(probe)
                except TypeError:
                    out = enc(pixel_values=probe)
                if hasattr(out, "pooler_output") and out.pooler_output is not None:
                    feat = out.pooler_output
                elif hasattr(out, "last_hidden_state"):
                    feat = out.last_hidden_state.mean(dim=1)
                elif isinstance(out, (tuple, list)):
                    feat = out[0]
                else:
                    feat = out
                if feat.ndim > 2:
                    feat = feat.mean(dim=tuple(range(2, feat.ndim)))
                dim = int(feat.shape[-1])
            return enc, dim

        if self.backbone and self.backbone not in ("builtin_vision", "compact_cnn"):
            if _find_spec_safe("timm"):
                import timm

                enc = timm.create_model(self.backbone, pretrained=True, num_classes=0)
                dim = int(getattr(enc, "num_features", 512))
                return enc, dim
            if _find_spec_safe("torchvision"):
                import torch.nn as nn
                import torchvision.models as tv_models

                enc = tv_models.get_model(self.backbone, weights="DEFAULT")
                dim = 512
                if hasattr(enc, "fc"):
                    dim = int(enc.fc.in_features)
                    enc.fc = nn.Identity()
                elif hasattr(enc, "classifier") and hasattr(enc.classifier, "in_features"):
                    dim = int(enc.classifier.in_features)
                    enc.classifier = nn.Identity()
                return enc, dim
            if "/" in self.backbone and _find_spec_safe("transformers"):
                from transformers import AutoModel

                enc = AutoModel.from_pretrained(self.backbone, local_files_only=self.local_files_only)
                dim = int(getattr(getattr(enc, "config", None), "hidden_size", 768))
                return enc, dim

        enc = _build_lightweight_cnn(in_channels=3, embed_dim=32)
        return enc, 32

    def fit(self, X: Any, y: Any) -> "_PyTorchTransferEstimator":
        import torch
        import torch.nn as nn

        t0 = time.time()
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))

        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        n_samples = len(df)
        if n_samples == 0:
            raise ValueError("Cannot fit _PyTorchTransferEstimator on empty data.")

        profile = detect_modalities(
            df,
            text_cols=self.text_cols,
            image_cols=self.image_cols,
        )
        self.modality_profile_ = profile
        self._text_cols = list(profile.text_cols)
        self._image_cols = list(profile.image_cols)
        self._num_cols = list(profile.numeric_cols)
        self._cat_cols = list(profile.categorical_cols)
        self._input_columns = list(df.columns)

        if self.task == "classification":
            self._label_encoder = LabelEncoder()
            y_enc = self._label_encoder.fit_transform(y_arr)
            self.classes_ = self._label_encoder.classes_
            n_outputs = max(2, len(self.classes_))
            y_tensor_all = torch.tensor(y_enc, dtype=torch.long)
            self._y_mean = 0.0
            self._y_std = 1.0
        else:
            self._label_encoder = None
            y_float = y_arr.astype(np.float64)
            self._y_mean = float(np.mean(y_float))
            std_val = float(np.std(y_float))
            self._y_std = std_val if (math.isfinite(std_val) and std_val > 1e-8) else 1.0
            y_scaled = (y_float - self._y_mean) / self._y_std
            n_outputs = 1
            y_tensor_all = torch.tensor(y_scaled, dtype=torch.float32)

        # Tabular preprocessor if tabular columns exist
        self._tab_pre: Optional[ColumnTransformer] = None
        tab_mat: Optional[np.ndarray] = None
        tab_dim = 0
        if self._num_cols or self._cat_cols:
            self._tab_pre = build_preprocessor(
                self._num_cols,
                self._cat_cols,
                sparse_threshold=0.0,
            )
            tab_mat = np.asarray(self._tab_pre.fit_transform(df), dtype=np.float32)
            tab_mat = np.nan_to_num(tab_mat, nan=0.0, posinf=0.0, neginf=0.0)
            tab_dim = int(tab_mat.shape[1])

        has_text = bool(self._text_cols)
        has_image = bool(self._image_cols)
        pure_hf_seq_cls = has_text and not has_image and tab_dim == 0

        self._tokenizer = None
        self._is_pure_hf_seq_cls = False

        if pure_hf_seq_cls:
            raw_model, tok, _, is_seq_cls = self._init_text_branch(n_outputs, pure_hf_seq_cls=True)
            self._tokenizer = tok
            self._is_pure_hf_seq_cls = is_seq_cls
            if not is_seq_cls:
                # Wrap base encoder with fusion head
                cfg = getattr(raw_model, "config", None)
                t_dim = int(getattr(cfg, "hidden_size", 32))
                raw_model = _build_fusion_net(raw_model, t_dim, None, 0, 0, n_outputs)
        else:
            text_enc, text_dim = None, 0
            if has_text:
                text_enc, tok, text_dim, _ = self._init_text_branch(n_outputs, pure_hf_seq_cls=False)
                self._tokenizer = tok
            image_enc, image_dim = None, 0
            if has_image:
                image_enc, image_dim = self._init_image_branch()
            raw_model = _build_fusion_net(
                text_enc, text_dim, image_enc, image_dim, tab_dim, n_outputs
            )

        self._model, param_stats = _apply_transfer_strategy(
            raw_model,
            strategy=self.strategy,
            unfreeze_layers=self.unfreeze_layers,
            lora_r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            lora_target_modules=self.lora_target_modules,
            use_hf_seq_cls_task=self._is_pure_hf_seq_cls,
        )
        self.param_stats_ = param_stats
        self.strategy_applied_ = str(param_stats.get("strategy_applied", self.strategy))

        device = _resolve_torch_device(self.device)
        self.device_used_ = device
        self._model.to(device)
        self._model.train()

        # Prepare raw modal inputs once for fast epoch iteration
        all_texts = self._concat_text_rows(df, self._text_cols) if has_text else None
        all_img_vals = df[self._image_cols[0]].tolist() if has_image else None

        # Discriminative learning rates: head gets base lr, unfrozen backbone gets 0.2 * lr
        base_lr = (
            float(self.learning_rate)
            if self.learning_rate is not None
            else (
                5e-4
                if self.strategy_applied_ == "lora"
                else (1e-3 if self.strategy_applied_ in ("frozen", "linear_probe") else 1e-4)
            )
        )
        head_params = []
        backbone_params = []
        for name, p in self._model.named_parameters():
            if not p.requires_grad:
                continue
            if _is_head_param(name) or "lora_" in name.lower():
                head_params.append(p)
            else:
                backbone_params.append(p)

        param_groups = []
        if head_params:
            param_groups.append({"params": head_params, "lr": base_lr})
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": base_lr * 0.2})
        if not param_groups:
            # Safety net: unfreeze last tensor if nothing trainable
            for p in list(self._model.parameters())[-2:]:
                p.requires_grad = True
                param_groups.append({"params": [p], "lr": base_lr})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=float(self.weight_decay))
        criterion: Any = nn.CrossEntropyLoss() if self.task == "classification" else nn.MSELoss()

        bs = max(1, min(int(self.batch_size), n_samples))
        n_epochs = max(1, int(self.epochs))
        rng = np.random.RandomState(int(self.random_state))
        history: List[float] = []

        use_amp = device == "cuda"
        for _epoch in range(n_epochs):
            if self.time_budget_s is not None and (time.time() - t0) >= float(self.time_budget_s):
                break
            perm = rng.permutation(n_samples)
            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, bs):
                if self.time_budget_s is not None and (time.time() - t0) >= float(self.time_budget_s):
                    break
                idx = perm[start : start + bs]
                optimizer.zero_grad()

                text_batch = None
                if all_texts is not None and self._tokenizer is not None:
                    b_texts = [all_texts[i] for i in idx]
                    enc = self._tokenizer(
                        b_texts,
                        padding=True,
                        truncation=True,
                        max_length=max(4, int(self.max_length)),
                        return_tensors="pt",
                    )
                    text_batch = {
                        k: (v.to(device) if hasattr(v, "to") else v)
                        for k, v in enc.items()
                    }

                img_tensor = None
                if all_img_vals is not None:
                    img_np = self._load_image_batch([all_img_vals[i] for i in idx])
                    img_tensor = torch.from_numpy(img_np).to(device)

                tab_tensor = None
                if tab_mat is not None:
                    tab_tensor = torch.from_numpy(tab_mat[idx]).to(device)

                target_batch = y_tensor_all[idx].to(device)

                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    if self._is_pure_hf_seq_cls and text_batch is not None:
                        out = self._model(**text_batch)
                        logits = out.logits if hasattr(out, "logits") else out[0]
                    else:
                        logits = self._model(
                            text_inputs=text_batch,
                            pixel_values=img_tensor,
                            tabular_features=tab_tensor,
                        )

                    if self.task == "classification":
                        loss = criterion(logits, target_batch)
                    else:
                        loss = criterion(logits.reshape(-1), target_batch)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self._model.parameters() if p.requires_grad],
                    max_norm=1.0,
                )
                optimizer.step()
                epoch_loss += float(loss.detach().cpu().item())
                n_batches += 1

            if n_batches > 0:
                history.append(epoch_loss / n_batches)

        self._model.eval()
        self.training_history_ = history
        return self

    def _forward_logits(self, X: Any) -> np.ndarray:
        import torch

        if not hasattr(self, "_model") or self._model is None:
            raise RuntimeError("_PyTorchTransferEstimator is not fitted.")

        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self._input_columns)
        n = len(df)
        if n == 0:
            width = len(self.classes_) if self.task == "classification" else 1
            return np.empty((0, width), dtype=np.float64)

        device = getattr(self, "device_used_", "cpu")
        try:
            self._model.to(device)
        except Exception:
            device = "cpu"
            self.device_used_ = "cpu"
            self._model.to(device)
        self._model.eval()

        all_texts = self._concat_text_rows(df, self._text_cols) if self._text_cols else None
        all_img_vals = df[self._image_cols[0]].tolist() if self._image_cols else None
        tab_mat = None
        if self._tab_pre is not None:
            tab_mat = np.asarray(self._tab_pre.transform(df), dtype=np.float32)
            tab_mat = np.nan_to_num(tab_mat, nan=0.0, posinf=0.0, neginf=0.0)

        bs = max(1, int(self.batch_size))
        outputs_list: List[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, n, bs):
                end = min(n, start + bs)
                text_batch = None
                if all_texts is not None and self._tokenizer is not None:
                    enc = self._tokenizer(
                        all_texts[start:end],
                        padding=True,
                        truncation=True,
                        max_length=max(4, int(self.max_length)),
                        return_tensors="pt",
                    )
                    text_batch = {
                        k: (v.to(device) if hasattr(v, "to") else v)
                        for k, v in enc.items()
                    }

                img_tensor = None
                if all_img_vals is not None:
                    img_np = self._load_image_batch(all_img_vals[start:end])
                    img_tensor = torch.from_numpy(img_np).to(device)

                tab_tensor = None
                if tab_mat is not None:
                    tab_tensor = torch.from_numpy(tab_mat[start:end]).to(device)

                if self._is_pure_hf_seq_cls and text_batch is not None:
                    out = self._model(**text_batch)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                else:
                    logits = self._model(
                        text_inputs=text_batch,
                        pixel_values=img_tensor,
                        tabular_features=tab_tensor,
                    )
                outputs_list.append(logits.detach().cpu().numpy().astype(np.float64))

        arr = np.vstack(outputs_list) if len(outputs_list) > 1 else outputs_list[0]
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.task != "classification":
            raise AttributeError("predict_proba is only available for classification.")
        logits = self._forward_logits(X)
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.clip(np.sum(exps, axis=1, keepdims=True), 1e-12, None)
        return np.asarray(probs, dtype=np.float64)

    def predict(self, X: Any) -> np.ndarray:
        if self.task == "classification":
            probs = self.predict_proba(X)
            idx = np.argmax(probs, axis=1)
            return self._label_encoder.inverse_transform(idx)
        raw = self._forward_logits(X).reshape(-1)
        return (raw * self._y_std + self._y_mean).astype(np.float64)

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        model = state.get("_model")
        if model is not None and hasattr(model, "to"):
            # Serialize weights on CPU so GPU-trained pickles load cleanly on CPU
            state["_model"] = copy.deepcopy(model).to("cpu")
            state["device_used_"] = "cpu"
        return state


def _json_safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


class ACDSOTransferLearner(BaseEstimator):
    """Risk-Optimized Automated Transfer Learning & Multimodal Fine-Tuning Estimator.

    Automates transfer learning across text, vision, and mixed tabular+multimodal
    datasets while preserving ACDSO's core production guarantees:
    - Content-based modality detection (tabular, text, image, audio)
    - Hardware- & SLA-aware backbone and fine-tuning strategy recommendation
    - Frozen pretrained feature extraction, linear probing, partial unfreezing,
      PEFT/LoRA adapters, and external AutoML transfer frameworks
      (AutoGluon MultiModal, Ludwig, HF AutoTrain, Vision/AutoKeras, Unsloth)
    - Risk diagnostics & group/temporal leakage-free cross-validation
    - Hard constraint pruning + multi-objective Pareto knee-point selection
    - Strict RFC-8259 JSON-serializable audit trail
    """

    def __init__(
        self,
        task: str = "auto",
        backend: str = "auto",
        backbone: Optional[str] = None,
        strategy: str = "auto",
        scorer: Optional[str] = None,
        cv: int = 3,
        cv_strategy: str = "auto",
        preference: str = "balanced",
        selection_mode: str = "knee_point",
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: Optional[float] = None,
        unfreeze_layers: int = 2,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        max_length: int = 128,
        image_size: int = 224,
        embedding_dim: Optional[int] = 64,
        text_cols: Optional[List[str]] = None,
        image_cols: Optional[List[str]] = None,
        audio_cols: Optional[List[str]] = None,
        include_classical_baseline: bool = True,
        time_budget_s: Optional[float] = None,
        max_train_time_s: Optional[float] = None,
        max_peak_mem_mb: Optional[float] = None,
        max_latency_ms_per_row: Optional[float] = None,
        device: str = "auto",
        llm_advisor: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        random_state: int = 42,
        verbose: int = 0,
        custom_text_model: Optional[Any] = None,
        custom_tokenizer: Optional[Any] = None,
        custom_image_model: Optional[Any] = None,
        local_files_only: bool = False,
        fallback_to_offline: bool = True,
    ) -> None:
        self.task = task
        self.backend = backend
        self.backbone = backbone
        self.strategy = strategy
        self.scorer = scorer
        self.cv = cv
        self.cv_strategy = cv_strategy
        self.preference = preference
        self.selection_mode = selection_mode
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.unfreeze_layers = unfreeze_layers
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_target_modules = lora_target_modules
        self.max_length = max_length
        self.image_size = image_size
        self.embedding_dim = embedding_dim
        self.text_cols = text_cols
        self.image_cols = image_cols
        self.audio_cols = audio_cols
        self.include_classical_baseline = include_classical_baseline
        self.time_budget_s = time_budget_s
        self.max_train_time_s = max_train_time_s
        self.max_peak_mem_mb = max_peak_mem_mb
        self.max_latency_ms_per_row = max_latency_ms_per_row
        self.device = device
        self.llm_advisor = llm_advisor
        self.random_state = random_state
        self.verbose = verbose
        self.custom_text_model = custom_text_model
        self.custom_tokenizer = custom_tokenizer
        self.custom_image_model = custom_image_model
        self.local_files_only = local_files_only
        self.fallback_to_offline = fallback_to_offline

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(f"[ACDSO Transfer] {msg}")

    def _validate_init_params(self) -> Tuple[str, str]:
        backend_norm = str(self.backend or "auto").strip().lower()
        if backend_norm not in VALID_TRANSFER_BACKENDS:
            raise ValueError(
                f"Unknown transfer backend {self.backend!r}. Expected one of {VALID_TRANSFER_BACKENDS}."
            )
        strategy_norm = str(self.strategy or "auto").strip().lower()
        if strategy_norm not in VALID_TRANSFER_STRATEGIES:
            raise ValueError(
                f"Unknown transfer strategy {self.strategy!r}. Expected one of {VALID_TRANSFER_STRATEGIES}."
            )
        if int(self.epochs) < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs!r}.")
        if int(self.batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size!r}.")
        return backend_norm, strategy_norm

    def _resolve_task_and_scorer(self, y: np.ndarray) -> Tuple[str, str]:
        task_req = str(self.task or "auto").strip().lower()
        if task_req == "auto":
            inferred = infer_target_type(y)
            resolved_task = "regression" if inferred == "regression" else "classification"
        elif task_req in ("classification", "regression"):
            resolved_task = task_req
        else:
            raise ValueError(f"task must be 'auto', 'classification', or 'regression', got {self.task!r}.")

        base_scorer = self.scorer or ("accuracy" if resolved_task == "classification" else "r2")
        if resolved_task == "classification":
            from acdso.core import _auto_adjust_scorer

            eff_scorer = _auto_adjust_scorer(base_scorer, y, resolved_task)
        else:
            eff_scorer = base_scorer
        return resolved_task, eff_scorer

    def _build_frozen_transfer_preprocessor(
        self,
        profile: ModalityProfile,
        rec: TransferConfigRecommendation,
    ) -> ColumnTransformer:
        from acdso.utils import _CategoricalSanitizer, _NumericSanitizer
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        transformers: List[Tuple[str, Any, List[Any]]] = []

        if profile.numeric_cols:
            num_pipe = Pipeline(
                [
                    ("sanitize", _NumericSanitizer()),
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler(with_mean=False)),
                ]
            )
            transformers.append(("num", num_pipe, list(profile.numeric_cols)))

        if profile.categorical_cols:
            cat_pipe = Pipeline(
                [
                    ("sanitize", _CategoricalSanitizer()),
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]
            )
            transformers.append(("cat", cat_pipe, list(profile.categorical_cols)))

        if profile.text_cols:
            text_model_name = self.backbone or rec.text_backbone or "distilbert-base-uncased"
            text_feat = PretrainedTextFeaturizer(
                model_name=text_model_name,
                backend="custom" if self.custom_text_model is not None else "auto",
                max_length=self.max_length,
                batch_size=self.batch_size,
                output_dim=self.embedding_dim,
                device=self.device,
                random_state=self.random_state,
                custom_model=self.custom_text_model,
                custom_tokenizer=self.custom_tokenizer,
                local_files_only=self.local_files_only,
                fallback_to_hashing=self.fallback_to_offline,
            )
            transformers.append(("pretrained_text", text_feat, list(profile.text_cols)))

        if profile.image_cols:
            img_model_name = (
                self.backbone
                if (self.backbone and not profile.text_cols)
                else (rec.image_backbone or "builtin_vision")
            )
            img_feat = PretrainedImageFeaturizer(
                model_name=img_model_name,
                backend="custom" if self.custom_image_model is not None else "auto",
                image_size=self.image_size,
                batch_size=self.batch_size,
                output_dim=self.embedding_dim,
                device=self.device,
                random_state=self.random_state,
                custom_model=self.custom_image_model,
                local_files_only=self.local_files_only,
                fallback_to_builtin=self.fallback_to_offline,
            )
            transformers.append(("pretrained_image", img_feat, list(profile.image_cols)))

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            sparse_threshold=0.0,
        )

    def _build_external_adapter(
        self,
        backend_name: str,
        profile: ModalityProfile,
        rec: TransferConfigRecommendation,
    ) -> Optional[Any]:
        from acdso.transfer.adapters import (
            AutoGluonMultiModalAdapter,
            HuggingFaceAutoTrainAdapter,
            LudwigAdapter,
            UnslothAdapter,
            VisionTransferAdapter,
        )

        budget = int(self.time_budget_s) if self.time_budget_s else 180
        if backend_name == "autogluon_multimodal":
            return AutoGluonMultiModalAdapter(
                time_limit=budget,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        if backend_name == "ludwig":
            return LudwigAdapter(
                epochs=self.epochs,
                batch_size=self.batch_size,
                text_backbone=self.backbone or rec.text_backbone or "distilbert-base-uncased",
                image_backbone=rec.image_backbone or "resnet18",
                random_state=self.random_state,
                verbose=self.verbose,
            )
        if backend_name == "hf_autotrain":
            return HuggingFaceAutoTrainAdapter(
                model_name=self.backbone or rec.text_backbone or "distilbert-base-uncased",
                epochs=self.epochs,
                batch_size=self.batch_size,
                lora_r=self.lora_r,
                lora_alpha=self.lora_alpha,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        if backend_name == "autokeras":
            return VisionTransferAdapter(
                backend="autokeras",
                backbone=self.backbone or "MobileNetV2",
                image_size=self.image_size,
                epochs=self.epochs,
                batch_size=self.batch_size,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        if backend_name == "unsloth":
            return UnslothAdapter(
                model_name=self.backbone or "unsloth/Llama-3.2-1B-bnb-4bit",
                epochs=self.epochs,
                batch_size=self.batch_size,
                lora_r=self.lora_r,
                lora_alpha=self.lora_alpha,
                random_state=self.random_state,
                verbose=self.verbose,
            )
        return None

    def _generate_candidates(
        self,
        df: pd.DataFrame,
        y: np.ndarray,
        task: str,
        profile: ModalityProfile,
        backend_eff: str,
        strategy_eff: str,
        rec: TransferConfigRecommendation,
    ) -> List[Tuple[str, Any, Dict[str, Any]]]:
        """Build transfer-learning and optional baseline candidates."""
        candidates: List[Tuple[str, Any, Dict[str, Any]]] = []

        # 1. External AutoML transfer framework path if explicitly selected
        if backend_eff in ("autogluon_multimodal", "ludwig", "hf_autotrain", "autokeras", "unsloth"):
            adapter = self._build_external_adapter(backend_eff, profile, rec)
            if adapter is not None and adapter.is_available():
                ext_cands = adapter.generate_candidates(df, y, task)
                for c in ext_cands:
                    candidates.append(
                        (
                            c.name,
                            c.estimator,
                            {
                                "backend": backend_eff,
                                "strategy": backend_eff,
                                "prefitted": True,
                                **c.metadata,
                            },
                        )
                    )
            elif not self.fallback_to_offline:
                raise ImportError(
                    f"Requested transfer backend '{backend_eff}' is not available in this environment."
                )
            else:
                self._log(
                    f"Backend '{backend_eff}' unavailable; falling back to native ACDSO transfer learning."
                )

        # 2. Native frozen pretrained feature extraction + tabular/multimodal heads
        if profile.has_unstructured or profile.has_tabular:
            frozen_pre = self._build_frozen_transfer_preprocessor(profile, rec)
            if task == "classification":
                linear_head = LogisticRegression(max_iter=1000, random_state=self.random_state)
                rf_head = RandomForestClassifier(
                    n_estimators=60, max_depth=8, random_state=self.random_state, n_jobs=1
                )
            else:
                linear_head = Ridge(alpha=1.0, random_state=self.random_state)
                rf_head = RandomForestRegressor(
                    n_estimators=60, max_depth=8, random_state=self.random_state, n_jobs=1
                )

            candidates.append(
                (
                    "TransferFrozen_Linear",
                    Pipeline([("pre", clone(frozen_pre)), ("model", linear_head)]),
                    {
                        "backend": "feature_extraction",
                        "strategy": "frozen",
                        "backbone": self.backbone or rec.text_backbone or rec.image_backbone or "builtin",
                        "prefitted": False,
                    },
                )
            )
            candidates.append(
                (
                    "TransferFrozen_RF",
                    Pipeline([("pre", clone(frozen_pre)), ("model", rf_head)]),
                    {
                        "backend": "feature_extraction",
                        "strategy": "frozen",
                        "backbone": self.backbone or rec.text_backbone or rec.image_backbone or "builtin",
                        "prefitted": False,
                    },
                )
            )

        # 3. Native PyTorch Fine-Tuning / PEFT LoRA candidate
        should_add_torch = (
            _find_spec_safe("torch")
            and backend_eff != "feature_extraction"
            and strategy_eff != "frozen"
            and (
                self.custom_text_model is not None
                or self.custom_image_model is not None
                or profile.image_cols
                or (profile.text_cols and backend_eff in ("hf_transformers", "hf_lora"))
                or (not profile.text_cols and profile.has_tabular and backend_eff in ("hf_transformers", "hf_lora"))
            )
        )
        # Also include PyTorch fine-tuning when user requested a non-frozen strategy explicitly on text/vision
        if (
            not should_add_torch
            and _find_spec_safe("torch")
            and backend_eff != "feature_extraction"
            and strategy_eff in ("linear_probe", "partial_unfreeze", "lora", "full_finetune")
            and (profile.has_unstructured or profile.has_tabular)
        ):
            should_add_torch = True

        if should_add_torch:
            eff_nn_strategy = strategy_eff
            if backend_eff == "hf_lora" and eff_nn_strategy == "auto":
                eff_nn_strategy = "lora"
            elif eff_nn_strategy == "auto":
                eff_nn_strategy = rec.strategy if rec.strategy != "frozen" else "linear_probe"

            nn_est = _PyTorchTransferEstimator(
                task=task,
                backbone=self.backbone,
                strategy=eff_nn_strategy,
                epochs=self.epochs,
                batch_size=self.batch_size,
                learning_rate=self.learning_rate,
                unfreeze_layers=self.unfreeze_layers,
                lora_r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                lora_target_modules=self.lora_target_modules,
                max_length=self.max_length,
                image_size=self.image_size,
                text_cols=list(profile.text_cols),
                image_cols=list(profile.image_cols),
                device=self.device,
                time_budget_s=self.time_budget_s,
                random_state=self.random_state,
                custom_text_model=self.custom_text_model,
                custom_tokenizer=self.custom_tokenizer,
                custom_image_model=self.custom_image_model,
                local_files_only=self.local_files_only,
            )
            label_tag = eff_nn_strategy.replace("_", " ").title().replace(" ", "")
            candidates.append(
                (
                    f"TransferPyTorch_{label_tag}",
                    nn_est,
                    {
                        "backend": "hf_lora" if eff_nn_strategy == "lora" else "hf_transformers",
                        "strategy": eff_nn_strategy,
                        "backbone": self.backbone or rec.text_backbone or rec.image_backbone or "compact_cnn",
                        "prefitted": False,
                    },
                )
            )

        # 4. Optional classical tabular / TF-IDF baseline for honest Pareto comparison
        if self.include_classical_baseline and (profile.has_tabular or profile.text_cols):
            classical_pre = build_preprocessor(
                list(profile.numeric_cols),
                list(profile.categorical_cols),
                text_cols=list(profile.text_cols) or None,
                text_method="tfidf",
                sparse_threshold=0.3,
            )
            base_head = (
                LogisticRegression(max_iter=1000, random_state=self.random_state)
                if task == "classification"
                else Ridge(alpha=1.0, random_state=self.random_state)
            )
            candidates.append(
                (
                    "ClassicalBaseline_Linear",
                    Pipeline([("pre", classical_pre), ("model", base_head)]),
                    {
                        "backend": "classical_baseline",
                        "strategy": "classical",
                        "backbone": "tfidf+tabular" if profile.text_cols else "tabular",
                        "prefitted": False,
                    },
                )
            )

        return candidates

    def _passes_constraints(self, result: CandidateResult) -> bool:
        if self.max_train_time_s is not None and result.train_time_s > float(self.max_train_time_s):
            return False
        if self.max_peak_mem_mb is not None and result.peak_mem_mb > float(self.max_peak_mem_mb):
            return False
        if (
            self.max_latency_ms_per_row is not None
            and result.latency_ms_per_row > float(self.max_latency_ms_per_row)
        ):
            return False
        return True

    def fit(
        self,
        X: Any,
        y: Any,
        groups: Optional[Any] = None,
        cv_strategy: Optional[str] = None,
    ) -> "ACDSOTransferLearner":
        t0 = time.time()
        backend_req, strategy_req = self._validate_init_params()

        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        y_arr = np.asarray(y)
        if len(df) == 0 or len(y_arr) != len(df):
            raise ValueError(
                f"X and y must be non-empty with matching lengths (got {len(df)} vs {len(y_arr)})."
            )

        eff_cv_strategy = self.cv_strategy if cv_strategy is None else cv_strategy
        groups_arr: Optional[np.ndarray] = None
        if groups is not None:
            groups_arr = validate_groups(groups, n_samples=len(df), min_unique=2)

        task, eff_scorer = self._resolve_task_and_scorer(y_arr)
        self.task_ = task
        self._effective_scorer_ = eff_scorer

        profile = detect_modalities(
            df,
            text_cols=self.text_cols,
            image_cols=self.image_cols,
            audio_cols=self.audio_cols,
        )
        self.modality_profile_ = profile

        avail_backends = get_available_transfer_backends(probe_hardware=False)
        rec = recommend_transfer_config(
            profile,
            task=task,
            n_samples=len(df),
            preference=self.preference,
            max_latency_ms_per_row=self.max_latency_ms_per_row,
            backend=backend_req,
            available_backends=avail_backends,
        )
        self.recommendation_ = rec
        self._log(
            f"Modality={profile.primary_modality}, backend={rec.backend}, strategy={rec.strategy}"
        )

        # Build CV splitter (respecting groups and temporal strategies)
        cv_eff = self.cv
        if (
            groups_arr is not None
            and not hasattr(cv_eff, "split")
            and isinstance(cv_eff, (int, np.integer))
        ):
            cv_eff = max(2, min(int(cv_eff), int(len(np.unique(groups_arr)))))
        elif (
            task == "classification"
            and not hasattr(cv_eff, "split")
            and isinstance(cv_eff, (int, np.integer))
        ):
            _, counts = np.unique(y_arr, return_counts=True)
            min_cls = int(counts.min()) if len(counts) else 2
            cv_eff = max(2, min(int(cv_eff), min_cls))

        splitter = build_cv_splitter(
            cv=cv_eff,
            y=y_arr,
            groups=groups_arr,
            task=task,
            cv_strategy=eff_cv_strategy,
            random_state=self.random_state,
        )
        self.cv_strategy_ = resolve_cv_strategy_name(splitter)
        cv_splits = iter_cv_splits(
            splitter,
            df,
            y_arr,
            groups_arr,
            validate_groups_leakage=(groups_arr is not None),
        )

        # Risk analysis (drop image/audio columns from tabular VIF/univariate checks)
        risk_cols = [c for c in df.columns if c not in set(profile.image_cols) | set(profile.audio_cols)]
        risk_df = df[risk_cols] if risk_cols else df
        try:
            risk_report = analyze_risk(
                risk_df,
                y_arr,
                task=task,
                scorer=eff_scorer,
                cv=cv_eff,
                random_state=self.random_state,
                llm_advisor=self.llm_advisor,
                groups=groups_arr,
                cv_strategy=eff_cv_strategy,
            )
        except Exception:
            risk_report = RiskReport(
                n_rows=len(df),
                n_cols=df.shape[1],
                missing_ratio=float(df.isna().mean().mean()) if df.size else 0.0,
            )

        candidates = self._generate_candidates(
            df, y_arr, task, profile, backend_req, strategy_req, rec
        )
        if not candidates:
            raise RuntimeError("No transfer learning candidates could be constructed for this dataset.")

        scorer_fn = get_scorer(eff_scorer)
        results: List[CandidateResult] = []
        failures: List[Dict[str, Any]] = []
        raw_templates: Dict[str, Any] = {}

        for name, est, meta in candidates:
            if self.time_budget_s is not None and (time.time() - t0) >= float(self.time_budget_s):
                if results:
                    self._log("Time budget reached; stopping candidate evaluation.")
                    break

            raw_templates[name] = est
            cand_start = time.time()
            started_tm = not tracemalloc.is_tracing()
            if started_tm:
                tracemalloc.start()
            try:
                is_prefitted = bool(meta.get("prefitted", False))
                if is_prefitted:
                    score_val = float(scorer_fn(est, df, y_arr))
                    scores_arr = np.array([score_val], dtype=np.float64)
                    fitted_est = est
                else:
                    fold_scores: List[float] = []
                    for tr_idx, va_idx in cv_splits:
                        X_tr = df.iloc[tr_idx]
                        y_tr = y_arr[tr_idx]
                        X_va = df.iloc[va_idx]
                        y_va = y_arr[va_idx]
                        est_fold = clone(est)
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            est_fold.fit(X_tr, y_tr)
                        fold_scores.append(float(scorer_fn(est_fold, X_va, y_va)))
                    scores_arr = np.asarray(fold_scores, dtype=np.float64)
                    fitted_est = clone(est)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fitted_est.fit(df, y_arr)

                _, peak_bytes = tracemalloc.get_traced_memory()
            except Exception as exc:
                failures.append(
                    {
                        "name": name,
                        "reason": f"{type(exc).__name__}: {exc}",
                        "backend": meta.get("backend"),
                        "strategy": meta.get("strategy"),
                    }
                )
                self._log(f"Candidate {name} failed: {type(exc).__name__}: {exc}")
                continue
            finally:
                if started_tm and tracemalloc.is_tracing():
                    tracemalloc.stop()

            if scores_arr.size == 0 or not np.all(np.isfinite(scores_arr)):
                failures.append({"name": name, "reason": "non_finite_cv_scores"})
                continue

            train_time_s = float(time.time() - cand_start)
            peak_mem_mb = float(peak_bytes / (1024 * 1024))
            metric = float(np.mean(scores_arr))
            cv_std = float(np.std(scores_arr)) if len(scores_arr) > 1 else 0.0
            risk_pen = compute_risk_penalty(
                risk_report, cv_score_std=cv_std, preference=self.preference
            )
            latency = float(measure_latency_ms_per_row(fitted_est, df.head(min(64, len(df)))))

            cand_meta = dict(meta)
            cand_meta["cv_scores"] = [float(s) for s in scores_arr]
            cand_meta["cv_score_std"] = cv_std
            if hasattr(fitted_est, "param_stats_"):
                cand_meta["param_stats"] = dict(fitted_est.param_stats_)
                cand_meta["strategy_applied"] = getattr(fitted_est, "strategy_applied_", meta.get("strategy"))
            if hasattr(fitted_est, "device_used_"):
                cand_meta["device"] = getattr(fitted_est, "device_used_", "cpu")

            cand_res = CandidateResult(
                name=name,
                pipeline=fitted_est,
                metric=metric,
                train_time_s=train_time_s,
                peak_mem_mb=peak_mem_mb,
                latency_ms_per_row=latency,
                risk_penalty=risk_pen,
                objectives=(
                    metric,
                    math.log1p(train_time_s),
                    math.log1p(peak_mem_mb),
                    math.log1p(latency),
                    risk_pen,
                ),
                meta=cand_meta,
            )

            if not self._passes_constraints(cand_res):
                failures.append(
                    {
                        "name": name,
                        "reason": "constraints",
                        "metric": _json_safe_float(metric),
                        "train_time_s": _json_safe_float(train_time_s),
                        "peak_mem_mb": _json_safe_float(peak_mem_mb),
                        "latency_ms_per_row": _json_safe_float(latency),
                    }
                )
                continue

            results.append(cand_res)

        if not results:
            raise RuntimeError(
                f"No transfer learning candidates passed evaluation/constraints. Failures: {failures}"
            )

        best_std = float(np.min([r.meta.get("cv_score_std", 0.0) for r in results]))
        risk_report.cv_score_std = best_std

        front = pareto_front(results)
        pref_norm = str(self.preference or "balanced").strip().lower()
        if self.selection_mode == "best_score" or pref_norm in ("accuracy", "metric"):
            best = max(
                results,
                key=lambda r: (
                    float(r.metric),
                    -float(r.risk_penalty),
                    -float(r.train_time_s),
                    str(r.name),
                ),
            )
        else:
            best = knee_point_selection(front, preference=self.preference)

        self.best_estimator_ = best.pipeline
        self.best_candidate_name_ = best.name
        self.risk_report_ = asdict(risk_report)
        if task == "classification" and hasattr(best.pipeline, "classes_"):
            self.classes_ = best.pipeline.classes_

        self.pareto_front_ = [
            {
                "name": r.name,
                "backend": r.meta.get("backend"),
                "strategy": r.meta.get("strategy_applied") or r.meta.get("strategy"),
                "metric": _json_safe_float(r.metric),
                "train_time_s": _json_safe_float(r.train_time_s),
                "peak_mem_mb": _json_safe_float(r.peak_mem_mb),
                "latency_ms_per_row": _json_safe_float(r.latency_ms_per_row),
                "risk_penalty": _json_safe_float(r.risk_penalty),
            }
            for r in front
        ]

        selected_param_stats = best.meta.get("param_stats") or {}
        self.transfer_summary_ = {
            "task": task,
            "scorer": eff_scorer,
            "primary_modality": profile.primary_modality,
            "modalities": profile.to_dict(),
            "backend_requested": backend_req,
            "backend_used": best.meta.get("backend") or rec.backend,
            "backbone": best.meta.get("backbone") or self.backbone or rec.text_backbone or rec.image_backbone,
            "strategy_requested": strategy_req,
            "strategy_applied": best.meta.get("strategy_applied") or best.meta.get("strategy") or rec.strategy,
            "lora_applied": bool(selected_param_stats.get("lora_applied", False)),
            "trainable_params": selected_param_stats.get("trainable_params"),
            "total_params": selected_param_stats.get("total_params"),
            "trainable_pct": selected_param_stats.get("trainable_pct"),
            "device": best.meta.get("device") or rec.device,
            "selected_candidate": best.name,
            "best_metric": _json_safe_float(best.metric),
            "cv_strategy": self.cv_strategy_,
            "recommendation": rec.to_dict(),
            "available_backends": avail_backends,
        }

        self.audit_trail_ = {
            "task": task,
            "scorer": eff_scorer,
            "total_time_s": _json_safe_float(time.time() - t0),
            "cv_strategy": self.cv_strategy_,
            "groups_provided": groups_arr is not None,
            "n_groups": int(len(np.unique(groups_arr))) if groups_arr is not None else None,
            "risk_report": self.risk_report_,
            "constraints": {
                "max_train_time_s": self.max_train_time_s,
                "max_peak_mem_mb": self.max_peak_mem_mb,
                "max_latency_ms_per_row": self.max_latency_ms_per_row,
            },
            "transfer": self.transfer_summary_,
            "candidates_evaluated": [
                {
                    "name": r.name,
                    "backend": r.meta.get("backend"),
                    "strategy": r.meta.get("strategy_applied") or r.meta.get("strategy"),
                    "backbone": r.meta.get("backbone"),
                    "metric": _json_safe_float(r.metric),
                    "train_time_s": _json_safe_float(r.train_time_s),
                    "peak_mem_mb": _json_safe_float(r.peak_mem_mb),
                    "latency_ms_per_row": _json_safe_float(r.latency_ms_per_row),
                    "risk_penalty": _json_safe_float(r.risk_penalty),
                    "cv_scores": r.meta.get("cv_scores"),
                    "cv_score_std": _json_safe_float(r.meta.get("cv_score_std")),
                    "param_stats": r.meta.get("param_stats"),
                }
                for r in results
            ],
            "pareto_front": self.pareto_front_,
            "pruned_or_failed": failures,
            "selected": {
                "name": best.name,
                "backend": best.meta.get("backend"),
                "strategy": best.meta.get("strategy_applied") or best.meta.get("strategy"),
                "metric": _json_safe_float(best.metric),
                "train_time_s": _json_safe_float(best.train_time_s),
                "peak_mem_mb": _json_safe_float(best.peak_mem_mb),
                "latency_ms_per_row": _json_safe_float(best.latency_ms_per_row),
                "risk_penalty": _json_safe_float(best.risk_penalty),
            },
        }
        return self

    def get_transfer_summary(self) -> Dict[str, Any]:
        if not hasattr(self, "transfer_summary_") or self.transfer_summary_ is None:
            raise RuntimeError("ACDSOTransferLearner is not fitted. Call fit() first.")
        return dict(self.transfer_summary_)

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "best_estimator_") or self.best_estimator_ is None:
            raise RuntimeError("ACDSOTransferLearner is not fitted. Call fit() first.")
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return np.asarray(self.best_estimator_.predict(df))

    def predict_proba(self, X: Any) -> np.ndarray:
        if not hasattr(self, "best_estimator_") or self.best_estimator_ is None:
            raise RuntimeError("ACDSOTransferLearner is not fitted. Call fit() first.")
        if getattr(self, "task_", None) != "classification":
            raise AttributeError("predict_proba is only available for classification.")
        if not hasattr(self.best_estimator_, "predict_proba"):
            raise AttributeError("Selected transfer model does not support predict_proba().")
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return np.asarray(self.best_estimator_.predict_proba(df))

    def score(self, X: Any, y: Any) -> float:
        if not hasattr(self, "best_estimator_") or self.best_estimator_ is None:
            raise RuntimeError("ACDSOTransferLearner is not fitted. Call fit() first.")
        scorer_fn = get_scorer(self._effective_scorer_)
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return float(scorer_fn(self.best_estimator_, df, y))
