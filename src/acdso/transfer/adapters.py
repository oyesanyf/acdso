"""
ACDSO Transfer Learning - Automated Transfer Learning Framework Adapters
=========================================================================

Adapters integrating major automated transfer learning & low-code fine-tuning
ecosystems into ``ACDSOMetaOptimizer`` and ``ACDSOTransferLearner``:

- ``AutoGluonMultiModalAdapter``: Amazon AutoGluon ``MultiModalPredictor``
  (text, images, and mixed tabular data with HF/timm backbone selection)
- ``LudwigAdapter``: Declarative YAML transfer learning for tabular, text,
  image, and audio modalities (includes zero-dependency YAML config builder)
- ``HuggingFaceTransferAdapter``: Native PyTorch + Hugging Face ``transformers``
  + PEFT/LoRA candidate generator (runs out of the box when torch+transformers
  are installed)
- ``HuggingFaceAutoTrainAdapter``: Hugging Face AutoTrain low-code fine-tuning
  with automatic quantization and LoRA defaults
- ``VisionTransferAdapter``: Vision-focused transfer learning across ``timm``,
  ``torchvision``, Hugging Face vision models, ``autokeras``, and ``keras``
  (automates resizing, output head adaptation, and freeze/unfreeze policies)
- ``UnslothAdapter``: GPU-accelerated 4-bit QLoRA / LoRA foundation model
  adaptation via Unsloth ``FastLanguageModel``

All optional dependencies are imported lazily inside methods; importing this
module adds no heavy ML overhead.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import warnings
import weakref
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from acdso.integrations.base import (
    CandidateSource,
    ExternalAutoMLAdapter,
    SklearnNativeAdapter,
)
from acdso.transfer.modalities import (
    _find_spec_safe,
    detect_modalities,
)


def _dump_yaml_fallback(data: Any, indent: int = 0) -> str:
    """Serialize nested dicts/lists/scalars to clean YAML without requiring PyYAML."""
    pad = "  " * indent
    if isinstance(data, dict):
        lines: List[str] = []
        for k, v in data.items():
            if isinstance(v, (dict, list)) and len(v) > 0:
                lines.append(f"{pad}{k}:")
                lines.append(_dump_yaml_fallback(v, indent + 1))
            elif isinstance(v, dict):
                lines.append(f"{pad}{k}: {{}}")
            elif isinstance(v, list):
                lines.append(f"{pad}{k}: []")
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
        return "\n".join(lines)
    if isinstance(data, list):
        lines = []
        for item in data:
            if isinstance(item, dict) and item:
                first_k = next(iter(item))
                first_v = item[first_k]
                if isinstance(first_v, (dict, list)) and first_v:
                    lines.append(f"{pad}- {first_k}:")
                    lines.append(_dump_yaml_fallback(first_v, indent + 2))
                else:
                    lines.append(f"{pad}- {first_k}: {_yaml_scalar(first_v)}")
                for k, v in list(item.items())[1:]:
                    if isinstance(v, (dict, list)) and v:
                        lines.append(f"{pad}  {k}:")
                        lines.append(_dump_yaml_fallback(v, indent + 2))
                    else:
                        lines.append(f"{pad}  {k}: {_yaml_scalar(v)}")
            elif isinstance(item, (dict, list)):
                lines.append(f"{pad}- {{}}" if isinstance(item, dict) else f"{pad}- []")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_yaml_scalar(data)}"


def _yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    s = str(val)
    if not s or any(ch in s for ch in (":", "#", "\n", '"', "'", "{", "}", "[", "]")) or s.strip() != s:
        return json.dumps(s)
    return s


def _ensure_dataframe(X: Any) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X.copy()
    return pd.DataFrame(X)


# ============================================================================
# 1. AutoGluon MultiModal Adapter
# ============================================================================


class AutoGluonMultiModalAdapter(ExternalAutoMLAdapter):
    """Adapter for Amazon AutoGluon ``MultiModalPredictor``.

    Automates transfer learning across text, image paths, and mixed tabular
    DataFrames by selecting pretrained backbones from Hugging Face and ``timm``,
    handling feature preprocessing, tuning hyperparameters, and ensembling.

    Parameters
    ----------
    time_limit : int, default=300
        Maximum training time in seconds.
    presets : str, default="medium_quality"
        AutoGluon MultiModal quality preset (``"medium_quality"``, ``"high_quality"``,
        ``"best_quality"``).
    eval_metric : str, optional
        Evaluation metric (auto-selected if None).
    hyperparameters : dict, optional
        Optional AutoGluon MultiModal hyperparameters dict (e.g. backbone overrides,
        ``optimization.max_epochs``, ``env.num_gpus``).
    column_types : dict, optional
        Explicit mapping from column name to AutoGluon modality type
        (``"text"``, ``"image_path"``, ``"numerical"``, ``"categorical"``).
    problem_type : str, optional
        Override AutoGluon problem type (``"binary"``, ``"multiclass"``, ``"regression"``).
    save_path : str, optional
        Persistent directory to save the fitted MultiModalPredictor. If None,
        uses a temporary directory cleaned up automatically when the wrapped
        predictor is garbage-collected.
    top_k : int, default=1
        Number of candidates to emit.
    random_state : int, optional, default=42
        Random seed.
    verbose : int, default=0
        Verbosity level.
    """

    def __init__(
        self,
        time_limit: int = 300,
        presets: str = "medium_quality",
        eval_metric: Optional[str] = None,
        hyperparameters: Optional[Dict[str, Any]] = None,
        column_types: Optional[Dict[str, str]] = None,
        problem_type: Optional[str] = None,
        save_path: Optional[str] = None,
        top_k: int = 1,
        random_state: Optional[int] = 42,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            name="AutoGluonMultiModal",
            top_k=top_k,
            random_state=random_state,
            verbose=verbose,
        )
        self.time_limit = time_limit
        self.presets = presets
        self.eval_metric = eval_metric
        self.hyperparameters = hyperparameters
        self.column_types = column_types
        self.problem_type = problem_type
        self.save_path = save_path

    def is_available(self) -> bool:
        """Check if ``autogluon.multimodal`` is installed."""
        return _find_spec_safe("autogluon.multimodal")

    def _infer_column_types(self, df: pd.DataFrame) -> Dict[str, str]:
        if self.column_types is not None:
            return dict(self.column_types)
        profile = detect_modalities(df)
        mapping: Dict[str, str] = {}
        for c in profile.image_cols:
            mapping[str(c)] = "image_path"
        for c in profile.text_cols:
            mapping[str(c)] = "text"
        for c in profile.numeric_cols:
            mapping[str(c)] = "numerical"
        for c in profile.categorical_cols:
            mapping[str(c)] = "categorical"
        return mapping

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        if not self.is_available():
            self._log(
                "autogluon.multimodal not installed. Install with: "
                "pip install acdso[autogluon-multimodal]"
            )
            return []

        self._log(f"Starting AutoGluon MultiModalPredictor (time_limit={self.time_limit}s)...")
        start_time = time.time()
        temp_dir: Optional[str] = None

        try:
            from autogluon.multimodal import MultiModalPredictor

            train_data = _ensure_dataframe(X)
            col_types = self._infer_column_types(train_data)
            target_col = "__target__"
            train_data[target_col] = np.asarray(y)

            problem_type = self.problem_type
            if problem_type is None:
                if task == "classification":
                    n_classes = int(len(np.unique(y)))
                    problem_type = "binary" if n_classes == 2 else "multiclass"
                else:
                    problem_type = "regression"

            eval_metric = self.eval_metric or ("accuracy" if task == "classification" else "r2")
            model_dir = self.save_path
            if model_dir is None:
                temp_dir = tempfile.mkdtemp(prefix="acdso_ag_mm_")
                model_dir = temp_dir

            predictor = MultiModalPredictor(
                label=target_col,
                problem_type=problem_type,
                eval_metric=eval_metric,
                path=model_dir,
                verbosity=self.verbose,
            )

            fit_kwargs: Dict[str, Any] = {
                "train_data": train_data,
                "time_limit": self.time_limit,
                "presets": self.presets,
            }
            if self.hyperparameters:
                fit_kwargs["hyperparameters"] = dict(self.hyperparameters)
            if col_types:
                fit_kwargs["column_types"] = col_types
            if self.random_state is not None:
                fit_kwargs["seed"] = int(self.random_state)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    predictor.fit(**fit_kwargs)
                except TypeError:
                    # Handle minor API signature variations across AutoGluon versions
                    fit_kwargs.pop("column_types", None)
                    fit_kwargs.pop("seed", None)
                    predictor.fit(**fit_kwargs)

            self._generation_time = time.time() - start_time
            self._generation_metadata = {
                "presets": self.presets,
                "problem_type": problem_type,
                "eval_metric": eval_metric,
                "column_types": col_types,
            }

            def make_predict_fn(pred_obj: Any):
                def predict_fn(X_input: Any) -> np.ndarray:
                    df_in = _ensure_dataframe(X_input)
                    out = pred_obj.predict(df_in)
                    return np.asarray(out.values if hasattr(out, "values") else out)

                return predict_fn

            def make_predict_proba_fn(pred_obj: Any):
                def predict_proba_fn(X_input: Any) -> np.ndarray:
                    df_in = _ensure_dataframe(X_input)
                    out = pred_obj.predict_proba(df_in)
                    return np.asarray(out.values if hasattr(out, "values") else out)

                return predict_proba_fn

            candidate = self.wrap_external_model(
                predict_fn=make_predict_fn(predictor),
                name=f"autogluon_multimodal_{self.presets}",
                rank=0,
                predict_proba_fn=make_predict_proba_fn(predictor) if task == "classification" else None,
                metadata={
                    "presets": self.presets,
                    "problem_type": problem_type,
                    "eval_metric": eval_metric,
                    "column_types": col_types,
                    "model_path": model_dir,
                },
            )
            # Keep predictor dir alive for the lifetime of the wrapped model
            candidate.estimator._predictor_ref = predictor
            if temp_dir is not None:
                weakref.finalize(candidate.estimator, shutil.rmtree, temp_dir, ignore_errors=True)
                temp_dir = None

            self._log(f"Generated 1 AutoGluon MultiModal candidate in {self._generation_time:.1f}s")
            return [candidate]

        except Exception as exc:
            self._log(f"AutoGluon MultiModal failed: {type(exc).__name__}: {exc}")
            self._generation_time = time.time() - start_time
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            return []


# ============================================================================
# 2. Ludwig Declarative Transfer Learning Adapter
# ============================================================================


class LudwigAdapter(ExternalAutoMLAdapter):
    """Declarative YAML transfer learning adapter for Ludwig.

    Automatically synthesizes a valid Ludwig configuration (``input_features``,
    ``output_features``, ``trainer``) from detected tabular, text, image, and
    audio columns, wiring up pretrained encoders (Hugging Face, timm/torchvision,
    wav2vec2). Also accepts an explicit ``config`` dict or YAML ``config_path``.

    ``build_config()`` and ``export_config_yaml()`` work even when ``ludwig``
    is not installed, enabling inspection and offline declarative workflows.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[str] = None,
        text_backbone: str = "distilbert-base-uncased",
        image_backbone: str = "resnet18",
        audio_backbone: str = "facebook/wav2vec2-base",
        trainable_encoders: bool = True,
        epochs: int = 5,
        batch_size: int = 16,
        learning_rate: float = 1e-4,
        top_k: int = 1,
        random_state: Optional[int] = 42,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            name="Ludwig",
            top_k=top_k,
            random_state=random_state,
            verbose=verbose,
        )
        self.config = config
        self.config_path = config_path
        self.text_backbone = text_backbone
        self.image_backbone = image_backbone
        self.audio_backbone = audio_backbone
        self.trainable_encoders = trainable_encoders
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

    def is_available(self) -> bool:
        """Check if ``ludwig`` is installed."""
        return _find_spec_safe("ludwig")

    def build_config(
        self,
        X: Any,
        y: Any = None,
        task: str = "classification",
        target_name: str = "__target__",
    ) -> Dict[str, Any]:
        """Auto-generate a declarative Ludwig transfer-learning config dictionary."""
        if self.config is not None:
            return dict(self.config)

        df = _ensure_dataframe(X)
        profile = detect_modalities(df)

        input_features: List[Dict[str, Any]] = []
        for col in profile.numeric_cols:
            input_features.append({"name": str(col), "type": "number"})
        for col in profile.categorical_cols:
            input_features.append({"name": str(col), "type": "category"})
        for col in profile.text_cols:
            input_features.append(
                {
                    "name": str(col),
                    "type": "text",
                    "encoder": {
                        "type": "auto_transformer",
                        "pretrained_model_name_or_path": self.text_backbone,
                        "trainable": bool(self.trainable_encoders),
                    },
                }
            )
        for col in profile.image_cols:
            input_features.append(
                {
                    "name": str(col),
                    "type": "image",
                    "encoder": {
                        "type": "timm",
                        "model_name": self.image_backbone,
                        "use_pretrained": True,
                        "trainable": bool(self.trainable_encoders),
                    },
                }
            )
        for col in profile.audio_cols:
            input_features.append(
                {
                    "name": str(col),
                    "type": "audio",
                    "encoder": {
                        "type": "wav2vec2",
                        "pretrained_model_name_or_path": self.audio_backbone,
                        "trainable": bool(self.trainable_encoders),
                    },
                }
            )

        out_type = "number" if task == "regression" else "category"
        if task == "classification" and y is not None and len(np.unique(y)) == 2:
            out_type = "binary"

        output_features = [{"name": target_name, "type": out_type}]
        return {
            "input_features": input_features,
            "output_features": output_features,
            "trainer": {
                "epochs": max(1, int(self.epochs)),
                "batch_size": max(1, int(self.batch_size)),
                "learning_rate": float(self.learning_rate),
            },
        }

    def export_config_yaml(
        self,
        X: Any,
        y: Any = None,
        task: str = "classification",
        target_name: str = "__target__",
    ) -> str:
        """Render the declarative Ludwig transfer-learning config as YAML."""
        cfg = self.build_config(X, y=y, task=task, target_name=target_name)
        try:
            import yaml  # type: ignore

            return str(yaml.safe_dump(cfg, sort_keys=False))
        except Exception:
            return _dump_yaml_fallback(cfg) + "\n"

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        if not self.is_available():
            self._log("Ludwig not installed. Install with: pip install acdso[ludwig]")
            return []

        self._log("Starting Ludwig declarative transfer learning...")
        start_time = time.time()
        temp_dir: Optional[str] = None

        try:
            from ludwig.api import LudwigModel

            train_df = _ensure_dataframe(X)
            target_col = "__target__"
            train_df[target_col] = np.asarray(y)

            cfg_or_path: Any = self.config_path if self.config_path else self.build_config(
                train_df.drop(columns=[target_col]), y=y, task=task, target_name=target_col
            )

            temp_dir = tempfile.mkdtemp(prefix="acdso_ludwig_")
            model = LudwigModel(config=cfg_or_path)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.train(
                    dataset=train_df,
                    output_directory=temp_dir,
                    skip_save_processed_input=True,
                )

            self._generation_time = time.time() - start_time
            self._generation_metadata = {
                "config": cfg_or_path if isinstance(cfg_or_path, dict) else {"config_path": self.config_path},
                "epochs": self.epochs,
            }

            def _extract_preds(pred_df: Any) -> np.ndarray:
                if isinstance(pred_df, tuple):
                    pred_df = pred_df[0]
                if isinstance(pred_df, pd.DataFrame):
                    pred_col = f"{target_col}_predictions"
                    if pred_col in pred_df.columns:
                        return np.asarray(pred_df[pred_col].values)
                    return np.asarray(pred_df.iloc[:, 0].values)
                return np.asarray(pred_df)

            def _extract_proba(pred_df: Any) -> np.ndarray:
                if isinstance(pred_df, tuple):
                    pred_df = pred_df[0]
                if isinstance(pred_df, pd.DataFrame):
                    prob_cols = [c for c in pred_df.columns if "probabilities" in str(c)]
                    if prob_cols:
                        if len(prob_cols) == 1 and isinstance(pred_df[prob_cols[0]].iloc[0], (list, np.ndarray)):
                            return np.vstack(pred_df[prob_cols[0]].values).astype(np.float64)
                        return pred_df[prob_cols].to_numpy(dtype=np.float64)
                    prob_single = f"{target_col}_probability"
                    if prob_single in pred_df.columns:
                        p1 = pred_df[prob_single].to_numpy(dtype=np.float64)
                        return np.column_stack([1.0 - p1, p1])
                raise AttributeError("Ludwig model predictions did not include class probabilities.")

            def predict_fn(X_input: Any) -> np.ndarray:
                res = model.predict(dataset=_ensure_dataframe(X_input))
                return _extract_preds(res)

            def predict_proba_fn(X_input: Any) -> np.ndarray:
                res = model.predict(dataset=_ensure_dataframe(X_input))
                return _extract_proba(res)

            candidate = self.wrap_external_model(
                predict_fn=predict_fn,
                name="ludwig_multimodal",
                rank=0,
                predict_proba_fn=predict_proba_fn if task == "classification" else None,
                metadata={
                    "framework": "ludwig",
                    "epochs": self.epochs,
                    "config": cfg_or_path if isinstance(cfg_or_path, dict) else str(cfg_or_path),
                },
            )
            candidate.estimator._ludwig_model_ref = model
            if temp_dir is not None:
                weakref.finalize(candidate.estimator, shutil.rmtree, temp_dir, ignore_errors=True)
                temp_dir = None

            return [candidate]

        except Exception as exc:
            self._log(f"Ludwig failed: {type(exc).__name__}: {exc}")
            self._generation_time = time.time() - start_time
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            return []


# ============================================================================
# 3. Hugging Face Transformers + PEFT/LoRA Native Adapter
# ============================================================================


class HuggingFaceTransferAdapter(SklearnNativeAdapter):
    """Sklearn-native adapter generating PyTorch + Hugging Face + PEFT/LoRA candidates.

    Runs directly on the installed ``torch`` + ``transformers`` (+ optional ``peft``)
    stack so ``ACDSOMetaOptimizer`` can compare pretrained fine-tuning and frozen
    embeddings head-to-head against tabular AutoML tools (FLAML, TPOT, H2O,
    AutoGluon, and native ACDSO).
    """

    def __init__(
        self,
        backbone: str = "distilbert-base-uncased",
        strategies: Optional[List[str]] = None,
        epochs: int = 2,
        batch_size: int = 16,
        learning_rate: Optional[float] = None,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        max_length: int = 128,
        image_size: int = 64,
        top_k: int = 2,
        random_state: Optional[int] = 42,
        verbose: int = 0,
        custom_text_model: Optional[Any] = None,
        custom_tokenizer: Optional[Any] = None,
        custom_image_model: Optional[Any] = None,
        local_files_only: bool = False,
    ) -> None:
        super().__init__(
            name="HuggingFaceTransfer",
            top_k=top_k,
            random_state=random_state,
            verbose=verbose,
        )
        self.backbone = backbone
        self.strategies = strategies
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.max_length = max_length
        self.image_size = image_size
        self.custom_text_model = custom_text_model
        self.custom_tokenizer = custom_tokenizer
        self.custom_image_model = custom_image_model
        self.local_files_only = local_files_only

    def is_available(self) -> bool:
        """Check if PyTorch and Hugging Face transformers are installed."""
        return _find_spec_safe("torch") and _find_spec_safe("transformers")

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        if not self.is_available():
            self._log("torch/transformers not installed. Install with: pip install acdso[transfer]")
            return []

        from acdso.transfer.learner import _PyTorchTransferEstimator

        t0 = time.time()
        df = _ensure_dataframe(X)
        y_arr = np.asarray(y)
        strat_list = (
            list(self.strategies)
            if self.strategies
            else (["lora", "linear_probe"] if _find_spec_safe("peft") else ["linear_probe", "partial_unfreeze"])
        )

        candidates: List[CandidateSource] = []
        for rank, strat in enumerate(strat_list[: max(1, int(self.top_k))]):
            try:
                est = _PyTorchTransferEstimator(
                    task=task,
                    backbone=self.backbone,
                    strategy=strat,
                    epochs=self.epochs,
                    batch_size=self.batch_size,
                    learning_rate=self.learning_rate,
                    lora_r=self.lora_r,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                    max_length=self.max_length,
                    image_size=self.image_size,
                    random_state=42 if self.random_state is None else int(self.random_state),
                    custom_text_model=self.custom_text_model,
                    custom_tokenizer=self.custom_tokenizer,
                    custom_image_model=self.custom_image_model,
                    local_files_only=self.local_files_only,
                )
                est.fit(df, y_arr)
                candidates.append(
                    self.wrap_estimator(
                        estimator=est,
                        name=f"hf_transfer_{strat}",
                        rank=rank,
                        metadata={
                            "backbone": self.backbone,
                            "strategy": getattr(est, "strategy_applied_", strat),
                            "param_stats": getattr(est, "param_stats_", {}),
                        },
                    )
                )
            except Exception as exc:
                self._log(f"HF transfer strategy '{strat}' failed: {type(exc).__name__}: {exc}")

        self._generation_time = time.time() - t0
        self._generation_metadata = {
            "backbone": self.backbone,
            "strategies_requested": strat_list,
            "peft_available": _find_spec_safe("peft"),
        }
        return candidates


# ============================================================================
# 4. Hugging Face AutoTrain Adapter
# ============================================================================


class HuggingFaceAutoTrainAdapter(ExternalAutoMLAdapter):
    """Adapter for Hugging Face AutoTrain (``autotrain-advanced``).

    Streamlines low-code foundation model fine-tuning with automatic sensible
    defaults, quantization (``int4``/``int8``/``none``), and LoRA/PEFT adapters.
    """

    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        quantization: str = "none",
        peft: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.05,
        epochs: int = 3,
        batch_size: int = 8,
        lr: float = 2e-4,
        max_seq_length: int = 256,
        top_k: int = 1,
        random_state: Optional[int] = 42,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            name="HuggingFaceAutoTrain",
            top_k=top_k,
            random_state=random_state,
            verbose=verbose,
        )
        self.model_name = model_name
        self.quantization = quantization
        self.peft = peft
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_seq_length = max_seq_length

    def is_available(self) -> bool:
        """Check if ``autotrain`` is installed."""
        return _find_spec_safe("autotrain")

    def build_autotrain_params(
        self,
        data_path: str,
        project_name: str,
        text_column: str,
        target_column: str = "__target__",
        task: str = "classification",
    ) -> Dict[str, Any]:
        """Build a reproducible Hugging Face AutoTrain parameter dictionary."""
        return {
            "model": self.model_name,
            "data_path": data_path,
            "project_name": project_name,
            "text_column": text_column,
            "target_column": target_column,
            "task": "text-classification" if task == "classification" else "text-regression",
            "epochs": max(1, int(self.epochs)),
            "batch_size": max(1, int(self.batch_size)),
            "lr": float(self.lr),
            "max_seq_length": int(self.max_seq_length),
            "peft": bool(self.peft),
            "quantization": str(self.quantization),
            "lora_r": int(self.lora_r),
            "lora_alpha": int(self.lora_alpha),
            "lora_dropout": float(self.lora_dropout),
            "seed": 42 if self.random_state is None else int(self.random_state),
        }

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        if not self.is_available():
            self._log(
                "Hugging Face AutoTrain not installed. Install with: pip install acdso[autotrain]"
            )
            return []

        self._log(f"Starting Hugging Face AutoTrain for '{self.model_name}'...")
        start_time = time.time()
        temp_dir: Optional[str] = None

        try:
            from autotrain.trainers.text_classification.params import TextClassificationParams
            from autotrain.trainers.text_classification.__main__ import train as autotrain_run
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            import torch

            df = _ensure_dataframe(X)
            profile = detect_modalities(df)
            text_col = str(profile.text_cols[0]) if profile.text_cols else str(df.columns[0])

            temp_dir = tempfile.mkdtemp(prefix="acdso_autotrain_")
            data_dir = os.path.join(temp_dir, "data")
            out_dir = os.path.join(temp_dir, "project")
            os.makedirs(data_dir, exist_ok=True)

            train_df = pd.DataFrame({text_col: df[text_col].astype(str), "__target__": y})
            train_df.to_csv(os.path.join(data_dir, "train.csv"), index=False)

            params_dict = self.build_autotrain_params(
                data_path=data_dir,
                project_name=out_dir,
                text_column=text_col,
                target_column="__target__",
                task=task,
            )
            params = TextClassificationParams(
                data_path=data_dir,
                model=self.model_name,
                project_name=out_dir,
                text_column=text_col,
                target_column="__target__",
                epochs=self.epochs,
                batch_size=self.batch_size,
                lr=self.lr,
                max_seq_length=self.max_seq_length,
            )
            autotrain_run(params)

            tok = AutoTokenizer.from_pretrained(out_dir)
            mdl = AutoModelForSequenceClassification.from_pretrained(out_dir)
            mdl.eval()

            self._generation_time = time.time() - start_time
            self._generation_metadata = params_dict

            def _infer_logits(X_in: Any) -> np.ndarray:
                df_in = _ensure_dataframe(X_in)
                texts = df_in[text_col].fillna("").astype(str).tolist()
                enc = tok(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    logits = mdl(**enc).logits.detach().cpu().numpy().astype(np.float64)
                return logits

            def predict_fn(X_in: Any) -> np.ndarray:
                logits = _infer_logits(X_in)
                if task == "regression":
                    return logits.reshape(-1)
                return np.argmax(logits, axis=1)

            def predict_proba_fn(X_in: Any) -> np.ndarray:
                logits = _infer_logits(X_in)
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                exps = np.exp(shifted)
                return exps / np.clip(np.sum(exps, axis=1, keepdims=True), 1e-12, None)

            cand = self.wrap_external_model(
                predict_fn=predict_fn,
                name=f"hf_autotrain_{os.path.basename(self.model_name)}",
                rank=0,
                predict_proba_fn=predict_proba_fn if task == "classification" else None,
                metadata={"framework": "hf_autotrain", "params": params_dict},
            )
            cand.estimator._model_ref = (mdl, tok)
            if temp_dir is not None:
                weakref.finalize(cand.estimator, shutil.rmtree, temp_dir, ignore_errors=True)
                temp_dir = None
            return [cand]

        except Exception as exc:
            self._log(f"Hugging Face AutoTrain failed: {type(exc).__name__}: {exc}")
            self._generation_time = time.time() - start_time
            if temp_dir is not None:
                shutil.rmtree(temp_dir, ignore_errors=True)
            return []


# ============================================================================
# 5. Vision Transfer Learning Adapter (PyTorch/timm/torchvision + AutoKeras/Keras)
# ============================================================================


class VisionTransferAdapter(ExternalAutoMLAdapter):
    """Vision-focused automated transfer learning adapter.

    Automates backbone selection, image resizing & RGB normalization, output
    layer replacement, and layer freeze/unfreeze scheduling across:
    - PyTorch (``timm``, ``torchvision``, Hugging Face ViT/ConvNeXt, or builtin CNN)
    - TensorFlow / Keras (``autokeras.ImageClassifier`` / ``ImageRegressor`` and
      ``keras.applications``)
    """

    def __init__(
        self,
        backend: str = "auto",
        backbone: str = "resnet18",
        strategy: str = "linear_probe",
        image_size: int = 224,
        epochs: int = 3,
        batch_size: int = 16,
        max_trials: int = 3,
        unfreeze_layers: int = 2,
        image_col: Optional[str] = None,
        top_k: int = 1,
        random_state: Optional[int] = 42,
        verbose: int = 0,
        custom_image_model: Optional[Any] = None,
    ) -> None:
        super().__init__(
            name="VisionTransfer",
            top_k=top_k,
            random_state=random_state,
            verbose=verbose,
        )
        self.backend = backend
        self.backbone = backbone
        self.strategy = strategy
        self.image_size = image_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.max_trials = max_trials
        self.image_col = image_col
        self.unfreeze_layers = unfreeze_layers
        self.custom_image_model = custom_image_model

    def _resolve_vision_backend(self) -> str:
        req = str(self.backend or "auto").strip().lower()
        if req != "auto":
            return req
        if self.custom_image_model is not None and _find_spec_safe("torch"):
            return "pytorch"
        if _find_spec_safe("torch") and _find_spec_safe("timm"):
            return "timm"
        if _find_spec_safe("torch") and _find_spec_safe("torchvision"):
            return "torchvision"
        if _find_spec_safe("autokeras"):
            return "autokeras"
        if _find_spec_safe("keras") or _find_spec_safe("tensorflow"):
            return "keras"
        if _find_spec_safe("torch") and _find_spec_safe("PIL"):
            return "pytorch"
        return "unavailable"

    def is_available(self) -> bool:
        resolved = self._resolve_vision_backend()
        if resolved == "autokeras":
            return _find_spec_safe("autokeras") and _find_spec_safe("PIL")
        if resolved == "keras":
            return (_find_spec_safe("keras") or _find_spec_safe("tensorflow")) and _find_spec_safe("PIL")
        if resolved == "timm":
            return _find_spec_safe("torch") and _find_spec_safe("timm") and _find_spec_safe("PIL")
        if resolved == "torchvision":
            return _find_spec_safe("torch") and _find_spec_safe("torchvision") and _find_spec_safe("PIL")
        if resolved in ("pytorch", "hf_vision"):
            return _find_spec_safe("torch") and _find_spec_safe("PIL")
        return False

    def _load_image_tensor_4d(self, df: pd.DataFrame, img_col: Any) -> np.ndarray:
        from acdso.transfer.featurizers import _load_rgb_array

        size = max(8, int(self.image_size))
        arrs = []
        for val in df[img_col].tolist():
            rgb, ok = _load_rgb_array(val, size)
            arrs.append(rgb if (ok and rgb is not None) else np.zeros((size, size, 3), dtype=np.float32))
        return np.stack(arrs, axis=0).astype(np.float32)

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        if not self.is_available():
            self._log(
                f"Vision transfer backend '{self.backend}' not available. "
                "Install torch+pillow (or acdso[vision-transfer] / acdso[autokeras])."
            )
            return []

        t0 = time.time()
        df = _ensure_dataframe(X)
        y_arr = np.asarray(y)
        resolved = self._resolve_vision_backend()
        profile = detect_modalities(df, image_cols=[self.image_col] if self.image_col else None)
        if not profile.image_cols:
            self._log("No image columns detected for VisionTransferAdapter.")
            return []
        img_col = profile.image_cols[0]

        try:
            if resolved == "autokeras":
                import autokeras as ak

                X_imgs = self._load_image_tensor_4d(df, img_col) * 255.0
                temp_dir = tempfile.mkdtemp(prefix="acdso_autokeras_")
                ak_cls = ak.ImageClassifier if task == "classification" else ak.ImageRegressor
                ak_model = ak_cls(
                    max_trials=max(1, int(self.max_trials)),
                    directory=temp_dir,
                    overwrite=True,
                    seed=42 if self.random_state is None else int(self.random_state),
                )
                ak_model.fit(X_imgs, y_arr, epochs=max(1, int(self.epochs)), batch_size=self.batch_size, verbose=self.verbose)

                def ak_predict(X_in: Any) -> np.ndarray:
                    imgs = self._load_image_tensor_4d(_ensure_dataframe(X_in), img_col) * 255.0
                    preds = ak_model.predict(imgs, verbose=0)
                    return np.asarray(preds).reshape(-1)

                self._generation_time = time.time() - t0
                self._generation_metadata = {"backend": "autokeras", "image_size": self.image_size}
                cand = self.wrap_external_model(
                    predict_fn=ak_predict,
                    name=f"vision_autokeras_{self.image_size}",
                    rank=0,
                    metadata={"backend": "autokeras", "image_col": str(img_col)},
                )
                cand.estimator._ak_model_ref = ak_model
                weakref.finalize(cand.estimator, shutil.rmtree, temp_dir, ignore_errors=True)
                return [cand]

            if resolved == "keras":
                try:
                    import keras
                except ImportError:
                    from tensorflow import keras
                from sklearn.preprocessing import LabelEncoder

                X_imgs = self._load_image_tensor_4d(df, img_col) * 255.0
                app_cls = getattr(keras.applications, self.backbone, None) or keras.applications.MobileNetV2
                base = app_cls(
                    include_top=False,
                    weights="imagenet",
                    pooling="avg",
                    input_shape=(int(self.image_size), int(self.image_size), 3),
                )
                base.trainable = self.strategy in ("full_finetune", "partial_unfreeze")
                if self.strategy == "partial_unfreeze" and hasattr(base, "layers"):
                    for layer in base.layers[: -max(1, int(self.unfreeze_layers))]:
                        layer.trainable = False

                inputs = keras.Input(shape=(int(self.image_size), int(self.image_size), 3))
                feats = base(inputs, training=False)
                le = None
                if task == "classification":
                    le = LabelEncoder()
                    y_fit = le.fit_transform(y_arr)
                    n_classes = len(le.classes_)
                    outputs = keras.layers.Dense(n_classes, activation="softmax")(feats)
                    loss_name = "sparse_categorical_crossentropy"
                else:
                    y_fit = y_arr.astype(np.float32)
                    outputs = keras.layers.Dense(1)(feats)
                    loss_name = "mse"

                k_model = keras.Model(inputs, outputs)
                k_model.compile(optimizer="adam", loss=loss_name)
                k_model.fit(X_imgs, y_fit, epochs=max(1, int(self.epochs)), batch_size=self.batch_size, verbose=0)

                def k_predict_proba(X_in: Any) -> np.ndarray:
                    imgs = self._load_image_tensor_4d(_ensure_dataframe(X_in), img_col) * 255.0
                    return np.asarray(k_model.predict(imgs, verbose=0), dtype=np.float64)

                def k_predict(X_in: Any) -> np.ndarray:
                    raw = k_predict_proba(X_in)
                    if task == "classification" and le is not None:
                        return le.inverse_transform(np.argmax(raw, axis=1))
                    return raw.reshape(-1)

                self._generation_time = time.time() - t0
                self._generation_metadata = {"backend": "keras", "backbone": self.backbone, "strategy": self.strategy}
                cand = self.wrap_external_model(
                    predict_fn=k_predict,
                    predict_proba_fn=k_predict_proba if task == "classification" else None,
                    name=f"vision_keras_{self.backbone}",
                    rank=0,
                    metadata={"backend": "keras", "backbone": self.backbone, "strategy": self.strategy},
                )
                cand.estimator._keras_model_ref = k_model
                return [cand]

            # PyTorch / timm / torchvision / HF vision / custom vision backbone
            from acdso.transfer.learner import _PyTorchTransferEstimator

            est = _PyTorchTransferEstimator(
                task=task,
                backbone=self.backbone,
                strategy=self.strategy,
                epochs=self.epochs,
                batch_size=self.batch_size,
                unfreeze_layers=self.unfreeze_layers,
                image_size=self.image_size,
                image_cols=[img_col],
                random_state=42 if self.random_state is None else int(self.random_state),
                custom_image_model=self.custom_image_model,
            )
            est.fit(df, y_arr)
            self._generation_time = time.time() - t0
            self._generation_metadata = {
                "backend": resolved,
                "backbone": self.backbone,
                "strategy": getattr(est, "strategy_applied_", self.strategy),
                "param_stats": getattr(est, "param_stats_", {}),
            }

            cand = self.wrap_external_model(
                predict_fn=est.predict,
                predict_proba_fn=est.predict_proba if task == "classification" else None,
                name=f"vision_{resolved}_{self.backbone}",
                rank=0,
                metadata=dict(self._generation_metadata),
            )
            cand.estimator._torch_estimator_ref = est
            return [cand]

        except Exception as exc:
            self._log(f"VisionTransferAdapter failed: {type(exc).__name__}: {exc}")
            self._generation_time = time.time() - t0
            return []


# ============================================================================
# 6. Unsloth LLM / Text QLoRA Transfer Adapter
# ============================================================================


class UnslothAdapter(ExternalAutoMLAdapter):
    """Adapter for Unsloth GPU-accelerated 4-bit QLoRA / LoRA fine-tuning.

    Streamlines foundation LLM adaptation with automatic 4-bit quantization
    and LoRA target-module injection when both ``unsloth`` and CUDA GPU are
    available; degrades cleanly on CPU-only hosts.
    """

    def __init__(
        self,
        model_name: str = "unsloth/Llama-3.2-1B-bnb-4bit",
        max_seq_length: int = 512,
        load_in_4bit: bool = True,
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
        epochs: int = 2,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        top_k: int = 1,
        random_state: Optional[int] = 42,
        verbose: int = 0,
    ) -> None:
        super().__init__(
            name="Unsloth",
            top_k=top_k,
            random_state=random_state,
            verbose=verbose,
        )
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate

    def is_available(self) -> bool:
        """Unsloth requires both the ``unsloth`` package and a CUDA-capable GPU."""
        if not _find_spec_safe("unsloth"):
            return False
        if not _find_spec_safe("torch"):
            return False
        try:
            import torch

            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def build_unsloth_config(self) -> Dict[str, Any]:
        """Return the effective Unsloth LoRA & quantization configuration."""
        return {
            "model_name": self.model_name,
            "max_seq_length": int(self.max_seq_length),
            "load_in_4bit": bool(self.load_in_4bit),
            "lora_r": int(self.lora_r),
            "lora_alpha": int(self.lora_alpha),
            "lora_dropout": float(self.lora_dropout),
            "target_modules": list(
                self.target_modules
                or ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
            ),
            "epochs": max(1, int(self.epochs)),
            "batch_size": max(1, int(self.batch_size)),
            "learning_rate": float(self.learning_rate),
        }

    def generate_candidates(
        self,
        X: Any,
        y: Any,
        task: str,
    ) -> List[CandidateSource]:
        if not self.is_available():
            self._log(
                "Unsloth unavailable (requires CUDA GPU and `pip install acdso[unsloth]`). Skipping."
            )
            return []

        self._log(f"Starting Unsloth QLoRA fine-tuning for '{self.model_name}'...")
        start_time = time.time()

        try:
            from unsloth import FastLanguageModel
            import torch
            import torch.nn as nn
            from sklearn.preprocessing import LabelEncoder

            cfg = self.build_unsloth_config()
            df = _ensure_dataframe(X)
            profile = detect_modalities(df)
            text_cols = profile.text_cols or [df.columns[0]]
            texts = [
                " ".join(str(df[c].iloc[i]) for c in text_cols)
                for i in range(len(df))
            ]

            base_model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_name,
                max_seq_length=self.max_seq_length,
                load_in_4bit=self.load_in_4bit,
            )
            peft_model = FastLanguageModel.get_peft_model(
                base_model,
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=cfg["target_modules"],
                random_state=42 if self.random_state is None else int(self.random_state),
            )

            hidden_size = int(getattr(getattr(peft_model, "config", None), "hidden_size", 2048))
            y_arr = np.asarray(y)
            le = None
            if task == "classification":
                le = LabelEncoder()
                y_t = torch.tensor(le.fit_transform(y_arr), dtype=torch.long)
                head = nn.Linear(hidden_size, len(le.classes_))
                loss_fn: Any = nn.CrossEntropyLoss()
            else:
                y_t = torch.tensor(y_arr.astype(np.float32), dtype=torch.float32)
                head = nn.Linear(hidden_size, 1)
                loss_fn = nn.MSELoss()

            device = "cuda" if torch.cuda.is_available() else "cpu"
            head.to(device)
            opt = torch.optim.AdamW(
                list(head.parameters()) + [p for p in peft_model.parameters() if p.requires_grad],
                lr=self.learning_rate,
            )

            peft_model.train()
            bs = max(1, int(self.batch_size))
            for _ in range(max(1, int(self.epochs))):
                for start in range(0, len(texts), bs):
                    batch_txt = texts[start : start + bs]
                    enc = tokenizer(
                        batch_txt,
                        padding=True,
                        truncation=True,
                        max_length=self.max_seq_length,
                        return_tensors="pt",
                    )
                    enc = {k: v.to(device) for k, v in enc.items()}
                    out = peft_model(**enc, output_hidden_states=True)
                    last_h = out.hidden_states[-1].mean(dim=1).float()
                    logits = head(last_h)
                    target = y_t[start : start + bs].to(device)
                    loss = loss_fn(logits, target) if task == "classification" else loss_fn(logits.reshape(-1), target)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

            peft_model.eval()
            head.eval()
            self._generation_time = time.time() - start_time
            self._generation_metadata = cfg

            def _score_logits(X_in: Any) -> np.ndarray:
                df_in = _ensure_dataframe(X_in)
                t_in = [" ".join(str(df_in[c].iloc[i]) for c in text_cols) for i in range(len(df_in))]
                enc = tokenizer(
                    t_in,
                    padding=True,
                    truncation=True,
                    max_length=self.max_seq_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                with torch.no_grad():
                    out = peft_model(**enc, output_hidden_states=True)
                    last_h = out.hidden_states[-1].mean(dim=1).float()
                    return head(last_h).detach().cpu().numpy().astype(np.float64)

            def predict_fn(X_in: Any) -> np.ndarray:
                logits = _score_logits(X_in)
                if task == "classification" and le is not None:
                    return le.inverse_transform(np.argmax(logits, axis=1))
                return logits.reshape(-1)

            def predict_proba_fn(X_in: Any) -> np.ndarray:
                logits = _score_logits(X_in)
                shifted = logits - np.max(logits, axis=1, keepdims=True)
                exps = np.exp(shifted)
                return exps / np.clip(np.sum(exps, axis=1, keepdims=True), 1e-12, None)

            cand = self.wrap_external_model(
                predict_fn=predict_fn,
                predict_proba_fn=predict_proba_fn if task == "classification" else None,
                name=f"unsloth_{os.path.basename(self.model_name)}",
                rank=0,
                metadata={"framework": "unsloth", **cfg},
            )
            cand.estimator._unsloth_ref = (peft_model, head, tokenizer)
            return [cand]

        except Exception as exc:
            self._log(f"Unsloth failed: {type(exc).__name__}: {exc}")
            self._generation_time = time.time() - start_time
            return []
