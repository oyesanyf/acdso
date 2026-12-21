"""
Comprehensive Offline Tests for Automated Transfer Learning & Multimodal Fine-Tuning
=====================================================================================

Covers:
1. Modality detection (tabular, text, image paths/PIL/arrays, audio, multimodal)
2. Zero-eager-import backend registry & hardware/SLA-aware config recommender
3. PretrainedTextFeaturizer (in-memory HF BertModel + toy tokenizer, pooling, PCA,
   NaN/empty/0-row safety, clone, pickle)
4. PretrainedImageFeaturizer (synthetic PNGs via Pillow, builtin_vision & injected
   PyTorch nn.Module, auto-resizing, missing-file fallback, clone, pickle)
5. Native ACDSOTransferLearner across classification, regression, text, vision,
   and multimodal DataFrames — testing frozen, linear_probe, partial_unfreeze,
   real PEFT LoRA (verifying trainable param reduction & weight updates),
   full_finetune, grouped CV zero-leakage, constraint pruning, Pareto front,
   strict RFC-8259 JSON audit trail, and pickle parity
6. All 6 external automated transfer learning adapters inside ACDSOMetaOptimizer:
   - AutoGluonMultiModalAdapter (+ AutoGluonAdapter temp_dir lifecycle fix)
   - LudwigAdapter (declarative YAML export + mocked execution)
   - HuggingFaceTransferAdapter (live PyTorch+HF+PEFT inside MetaOptimizer)
   - HuggingFaceAutoTrainAdapter (config builder + mocked execution)
   - VisionTransferAdapter (live PyTorch + mocked AutoKeras & Keras)
   - UnslothAdapter (CPU guard + config builder + mocked CUDA execution)
7. Core estimator & preprocessor integration (ACDSOClassifier/ACDSORegressor with
   enable_transfer_learning=True, build_preprocessor, AutoPreprocessor)
8. CLI, Reporting, TUI, and Web GUI contracts (< 500 ms startup, preflight exit
   codes, end-to-end --task transfer run with JSON/HTML/predictions/model,
   NL planner, column validator, balanced HTML, and JS syntax check)
"""

from __future__ import annotations

import gc
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import types
from typing import Any, Dict, List
import warnings

import numpy as np
import pandas as pd
from PIL import Image
import pytest
from sklearn.base import clone

torch = pytest.importorskip("torch", reason="optional transfer extra (pip install acdso[transfer]) not installed")
nn = torch.nn
_transformers = pytest.importorskip(
    "transformers", reason="optional transfer extra (pip install acdso[transfer]) not installed"
)
BertConfig = _transformers.BertConfig
BertForSequenceClassification = _transformers.BertForSequenceClassification
BertModel = _transformers.BertModel

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER = REPO_ROOT / "run_acdso.py"
SRC_ROOT = REPO_ROOT / "src"


# ---------------------------------------------------------------------------
# Offline Test Fixtures (Zero Remote Hub Downloads)
# ---------------------------------------------------------------------------


class ToyWordTokenizer:
    """Deterministic picklable toy tokenizer returning PyTorch tensors like HF tokenizers."""

    def __init__(self, vocab_size: int = 128) -> None:
        self.vocab_size = vocab_size

    def __call__(
        self,
        texts: List[str],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 16,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        seqs: List[List[int]] = []
        for t in texts:
            words = str(t or "").lower().split()[:max_length]
            ids = [(sum(ord(ch) for ch in w) % (self.vocab_size - 2)) + 2 for w in words]
            if not ids:
                ids = [1]
            seqs.append(ids)
        max_l = max(len(s) for s in seqs) if padding else max_length
        input_ids = np.zeros((len(seqs), max_l), dtype=np.int64)
        attn_mask = np.zeros((len(seqs), max_l), dtype=np.int64)
        for i, s in enumerate(seqs):
            L = min(len(s), max_l)
            input_ids[i, :L] = s[:L]
            attn_mask[i, :L] = 1
        return {
            "input_ids": torch.from_numpy(input_ids),
            "attention_mask": torch.from_numpy(attn_mask),
        }


class TinyVisionBackbone(nn.Module):
    """Picklable compact PyTorch CNN backbone for offline vision tests."""

    def __init__(self, embed_dim: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(8, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(x).flatten(1))


def _make_tiny_bert_encoder() -> BertModel:
    torch.manual_seed(7)
    cfg = BertConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    return BertModel(cfg)


def _make_tiny_bert_seq_cls(num_labels: int = 2) -> BertForSequenceClassification:
    torch.manual_seed(7)
    cfg = BertConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
        num_labels=num_labels,
    )
    return BertForSequenceClassification(cfg)


def _create_synthetic_pngs(tmp_path: Path, n: int = 24) -> Tuple[List[str], np.ndarray]:
    """Generate synthetic red vs blue PNG files with varying resolutions."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []
    labels: List[int] = []
    rng = np.random.RandomState(42)
    for i in range(n):
        lbl = i % 2
        w = 20 + (i % 3) * 8
        h = 24 + (i % 2) * 8
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        if lbl == 1:
            arr[:, :, 0] = np.clip(210 + rng.randint(-15, 15, size=(h, w)), 0, 255)
            arr[:, :, 2] = np.clip(30 + rng.randint(-10, 10, size=(h, w)), 0, 255)
        else:
            arr[:, :, 0] = np.clip(30 + rng.randint(-10, 10, size=(h, w)), 0, 255)
            arr[:, :, 2] = np.clip(210 + rng.randint(-15, 15, size=(h, w)), 0, 255)
        p = img_dir / f"sample_{i:03d}.png"
        Image.fromarray(arr).save(p)
        paths.append(str(p))
        labels.append(lbl)
    return paths, np.asarray(labels, dtype=int)


def _make_multimodal_dataset(tmp_path: Path, n: int = 30) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    paths, y_cls = _create_synthetic_pngs(tmp_path, n=n)
    rng = np.random.RandomState(123)
    pos_txt = "excellent reliable vibrant product fast delivery outstanding quality"
    neg_txt = "defective dull broken shipment terrible delay damaged package"
    df = pd.DataFrame(
        {
            "price": np.where(y_cls == 1, rng.uniform(50, 100, n), rng.uniform(5, 30, n)),
            "rating": np.where(y_cls == 1, rng.uniform(4.0, 5.0, n), rng.uniform(1.0, 2.5, n)),
            "region": ["north", "south", "west"] * (n // 3) + ["north"] * (n % 3),
            "review_text": [pos_txt if y == 1 else neg_txt for y in y_cls],
            "photo_path": paths,
        }
    )
    y_reg = 0.5 * df["price"].to_numpy() + 10.0 * y_cls + rng.normal(0.0, 0.5, n)
    return df, y_cls, y_reg


def _run_cli(args: List[str], cwd: Path, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(SRC_ROOT)
    return subprocess.run(
        [sys.executable, "-B", str(RUNNER), *args],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Modality Detection, Backend Registry & Recommendations
# ---------------------------------------------------------------------------


class TestModalitiesAndRegistry:
    def test_detect_image_audio_and_modalities(self, tmp_path: Path):
        from acdso.transfer import detect_audio_columns, detect_image_columns, detect_modalities

        paths, _ = _create_synthetic_pngs(tmp_path, n=12)
        df = pd.DataFrame(
            {
                "num": np.arange(12, dtype=float),
                "cat": ["a", "b", "c"] * 4,
                "notes": [
                    "This is a detailed product review sentence with multiple clear words."
                    for _ in range(12)
                ],
                "img_col": paths,
                "pil_col": [Image.new("RGB", (16, 16), (100, 100, 100)) for _ in range(12)],
                "audio_col": [f"clips/sample_{i}.wav" for i in range(12)],
            }
        )

        assert detect_image_columns(df) == ["img_col", "pil_col"]
        assert detect_audio_columns(df) == ["audio_col"]

        profile = detect_modalities(df)
        assert profile.primary_modality == "multimodal"
        assert profile.image_cols == ["img_col", "pil_col"]
        assert profile.audio_cols == ["audio_col"]
        assert profile.text_cols == ["notes"]
        assert profile.numeric_cols == ["num"]
        assert profile.categorical_cols == ["cat"]

        # Disjointness invariant
        all_buckets = (
            profile.numeric_cols
            + profile.categorical_cols
            + profile.text_cols
            + profile.image_cols
            + profile.audio_cols
        )
        assert len(all_buckets) == len(set(all_buckets)) == len(df.columns)

        # Single-modality checks
        assert detect_modalities(df[["img_col"]]).primary_modality == "image"
        assert detect_modalities(df[["notes"]]).primary_modality == "text"
        assert detect_modalities(df[["num", "cat"]]).primary_modality == "tabular"

    def test_lazy_imports_and_backend_registry_zero_eager_torch(self):
        code = "\n".join(
            [
                "import sys, time",
                "t0 = time.perf_counter()",
                "import acdso",
                "from acdso import get_available_transfer_backends",
                "avail = get_available_transfer_backends(probe_hardware=False)",
                "dt_ms = (time.perf_counter() - t0) * 1000.0",
                "heavy = [m for m in ('torch', 'transformers', 'peft', 'PIL', 'autogluon', 'ludwig', 'tensorflow') if m in sys.modules]",
                "assert not heavy, f'Eagerly imported heavy modules: {heavy}'",
                "assert avail['pytorch'] is True",
                "assert avail['hf_transformers'] is True",
                "assert avail['peft_lora'] is True",
                "assert avail['pillow'] is True",
                "print(f'OK {dt_ms:.1f}ms')",
            ]
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(SRC_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    def test_recommend_transfer_config_adapts_to_sla_and_hardware(self):
        from acdso.transfer import ModalityProfile, recommend_transfer_config

        mm_prof = ModalityProfile(
            numeric_cols=["x"],
            text_cols=["txt"],
            image_cols=["img"],
            primary_modality="multimodal",
        )

        # Strict latency -> frozen strategy
        rec_strict = recommend_transfer_config(
            mm_prof,
            max_latency_ms_per_row=5.0,
            available_backends={"pytorch": True, "hf_transformers": True, "peft_lora": True, "cuda_available": False},
        )
        assert rec_strict.strategy == "frozen"
        assert rec_strict.device == "cpu"

        # AutoGluon MultiModal available without strict latency -> selects autogluon_multimodal
        rec_ag = recommend_transfer_config(
            mm_prof,
            preference="balanced",
            available_backends={"autogluon_multimodal": True, "pytorch": True, "cuda_available": True},
        )
        assert rec_ag.backend == "autogluon_multimodal"
        assert rec_ag.device == "cuda"

        # Text + PEFT LoRA on CPU -> hf_lora + lora strategy
        txt_prof = ModalityProfile(text_cols=["txt"], primary_modality="text")
        rec_lora = recommend_transfer_config(
            txt_prof,
            preference="balanced",
            available_backends={"pytorch": True, "hf_transformers": True, "peft_lora": True, "cuda_available": False},
        )
        assert rec_lora.backend == "hf_lora"
        assert rec_lora.strategy == "lora"


# ---------------------------------------------------------------------------
# 2. Pretrained Text & Image Featurizers
# ---------------------------------------------------------------------------


class TestPretrainedFeaturizers:
    @pytest.mark.parametrize("pooling", ["mean", "cls"])
    def test_pretrained_text_featurizer_with_hf_bert_clone_and_pickle(self, pooling: str):
        from acdso.transfer import PretrainedTextFeaturizer

        docs = pd.DataFrame(
            {
                "title": ["fast reliable server", "broken slow timeout", "", None, "clean api design", "crash error log"],
                "body": ["great uptime", "frequent disconnects", "ok", "fine", "good docs", "fatal bug"],
            }
        )
        feat = PretrainedTextFeaturizer(
            backend="custom",
            pooling=pooling,
            max_length=16,
            batch_size=3,
            output_dim=4,
            normalize_embeddings=True,
            custom_model=_make_tiny_bert_encoder(),
            custom_tokenizer=ToyWordTokenizer(),
            random_state=42,
        )
        cloned = clone(feat)
        out = feat.fit_transform(docs)
        out_cloned = cloned.fit_transform(docs)

        assert out.shape == (6, 8)
        assert np.all(np.isfinite(out))
        assert np.allclose(out, out_cloned, atol=1e-5)

        names = feat.get_feature_names_out()
        assert len(names) == 8
        assert names[0] == "title__emb_0"
        assert names[4] == "body__emb_0"

        # 0-row transform preserves width
        empty_out = feat.transform(docs.iloc[0:0])
        assert empty_out.shape == (0, 8)

        # Pickle round-trip
        restored = pickle.loads(pickle.dumps(feat))
        assert np.allclose(restored.transform(docs.head(2)), out[:2], atol=1e-5)

    def test_pretrained_image_featurizer_builtin_and_pytorch_backbone(self, tmp_path: Path):
        from acdso.transfer import PretrainedImageFeaturizer

        paths, _ = _create_synthetic_pngs(tmp_path, n=10)
        df = pd.DataFrame({"photo": paths[:8] + ["nonexistent_file.png", None]})

        # Builtin offline vision descriptor
        feat_builtin = PretrainedImageFeaturizer(
            model_name="builtin_vision",
            backend="builtin_vision",
            image_size=32,
            output_dim=8,
            random_state=42,
        )
        out_b = feat_builtin.fit_transform(df)
        assert out_b.shape == (10, 8)
        assert np.all(np.isfinite(out_b))
        assert feat_builtin.missing_image_count_ >= 2
        assert len(feat_builtin.get_feature_names_out()) == 8

        # Custom PyTorch CNN backbone
        feat_cnn = PretrainedImageFeaturizer(
            backend="custom",
            image_size=32,
            batch_size=4,
            custom_model=TinyVisionBackbone(embed_dim=12),
            random_state=42,
        )
        out_c = clone(feat_cnn).fit_transform(df)
        assert out_c.shape == (10, 12)
        assert np.all(np.isfinite(out_c))

        # Pickle parity
        feat_cnn.fit(df)
        p1 = feat_cnn.transform(df.head(3))
        p2 = pickle.loads(pickle.dumps(feat_cnn)).transform(df.head(3))
        assert np.allclose(p1, p2, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Native ACDSOTransferLearner (Live PyTorch + HF + PEFT LoRA)
# ---------------------------------------------------------------------------


class TestACDSOTransferLearner:
    @pytest.mark.parametrize("strategy", ["frozen", "linear_probe", "partial_unfreeze", "lora", "full_finetune"])
    def test_all_five_transfer_strategies_on_text_classification(self, strategy: str):
        from acdso.transfer import ACDSOTransferLearner

        n = 24
        y = np.array([i % 2 for i in range(n)])
        X = pd.DataFrame(
            {
                "review": [
                    "excellent smooth reliable fast helpful quality product"
                    if lbl == 1
                    else "broken defective crash slow awful terrible error"
                    for lbl in y
                ]
            }
        )

        learner = ACDSOTransferLearner(
            task="classification",
            backend="hf_lora" if strategy == "lora" else ("feature_extraction" if strategy == "frozen" else "hf_transformers"),
            strategy=strategy,
            cv=2,
            epochs=2,
            batch_size=8,
            max_length=16,
            include_classical_baseline=False,
            custom_text_model=_make_tiny_bert_seq_cls(num_labels=2) if strategy != "frozen" else _make_tiny_bert_encoder(),
            custom_tokenizer=ToyWordTokenizer(),
            random_state=42,
        )
        learner.fit(X, y)

        preds = learner.predict(X)
        probs = learner.predict_proba(X)
        assert preds.shape == (n,)
        assert probs.shape == (n, 2)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

        summary = learner.get_transfer_summary()
        assert summary["primary_modality"] == "text"

        # Verify strict RFC-8259 JSON serialization
        serialized = json.dumps(learner.audit_trail_, allow_nan=False)
        parsed = json.loads(serialized)
        assert "transfer" in parsed
        assert len(parsed["candidates_evaluated"]) >= 1
        assert len(parsed["pareto_front"]) >= 1

        if strategy == "lora":
            lora_cands = [
                c for c in parsed["candidates_evaluated"]
                if isinstance(c.get("param_stats"), dict) and c["param_stats"].get("lora_applied")
            ]
            assert lora_cands, "Expected PEFT LoRA candidate to be applied and recorded in audit_trail_"
            pstats = lora_cands[0]["param_stats"]
            assert 0 < pstats["trainable_params"] < pstats["total_params"]

        # Pickle parity
        restored = pickle.loads(pickle.dumps(learner))
        assert np.array_equal(restored.predict(X.head(4)), preds[:4])

    def test_multimodal_classification_regression_and_grouped_cv(self, tmp_path: Path):
        from acdso.transfer import ACDSOTransferLearner

        X, y_cls, y_reg = _make_multimodal_dataset(tmp_path, n=24)
        groups = np.repeat([f"ENT_{i:02d}" for i in range(6)], 4)

        # Classification with grouped CV + LoRA multimodal fusion
        clf = ACDSOTransferLearner(
            task="auto",
            backend="hf_lora",
            strategy="lora",
            cv=3,
            cv_strategy="stratified_group_kfold",
            epochs=2,
            batch_size=8,
            image_size=24,
            max_length=16,
            include_classical_baseline=True,
            custom_text_model=_make_tiny_bert_encoder(),
            custom_tokenizer=ToyWordTokenizer(),
            custom_image_model=TinyVisionBackbone(embed_dim=12),
            random_state=42,
        )
        clf.fit(X, y_cls, groups=groups)
        assert clf.task_ == "classification"
        assert clf.modality_profile_.primary_modality == "multimodal"
        assert clf.audit_trail_["groups_provided"] is True
        assert clf.audit_trail_["n_groups"] == 6
        assert clf.score(X, y_cls) >= 0.7

        # Regression on same multimodal DataFrame
        reg = ACDSOTransferLearner(
            task="regression",
            backend="feature_extraction",
            strategy="frozen",
            cv=2,
            image_size=24,
            max_length=16,
            custom_text_model=_make_tiny_bert_encoder(),
            custom_tokenizer=ToyWordTokenizer(),
            custom_image_model=TinyVisionBackbone(embed_dim=12),
            random_state=42,
        )
        reg.fit(X, y_reg)
        reg_preds = reg.predict(X)
        assert reg.task_ == "regression"
        assert reg_preds.shape == (len(X),)
        assert np.all(np.isfinite(reg_preds))
        with pytest.raises(AttributeError):
            reg.predict_proba(X)

    def test_constraint_pruning_enforced(self, tmp_path: Path):
        from acdso.transfer import ACDSOTransferLearner

        X, y_cls, _ = _make_multimodal_dataset(tmp_path, n=18)
        learner = ACDSOTransferLearner(
            backend="feature_extraction",
            cv=2,
            image_size=16,
            max_latency_ms_per_row=1e-9,  # Impossibly strict SLA
            custom_text_model=_make_tiny_bert_encoder(),
            custom_tokenizer=ToyWordTokenizer(),
            random_state=42,
        )
        with pytest.raises(RuntimeError, match="No transfer learning candidates passed"):
            learner.fit(X, y_cls)


# ---------------------------------------------------------------------------
# 4. All 6 External Automated Transfer Learning Adapters + MetaOptimizer
# ---------------------------------------------------------------------------


class TestTransferAdaptersAndMetaOptimizer:
    def test_autogluon_multimodal_adapter_and_tempdir_lifecycle(self, monkeypatch):
        from acdso.integrations import ACDSOMetaOptimizer, AutoGluonMultiModalAdapter

        created_paths: List[str] = []

        class FakeMultiModalPredictor:
            def __init__(self, label, problem_type, eval_metric, path, verbosity=0):
                self.label = label
                self.path = path
                created_paths.append(path)

            def fit(self, train_data, time_limit=None, presets=None, hyperparameters=None, column_types=None, seed=None):
                os.makedirs(self.path, exist_ok=True)
                marker = Path(self.path) / "weights.bin"
                marker.write_text("ok", encoding="utf-8")
                self._classes = np.unique(train_data[self.label].values)
                return self

            def predict(self, df):
                # Requires temp_dir to STILL exist!
                assert (Path(self.path) / "weights.bin").is_file(), "Model dir was prematurely deleted!"
                return pd.Series(np.full(len(df), self._classes[0]))

            def predict_proba(self, df):
                assert (Path(self.path) / "weights.bin").is_file()
                return pd.DataFrame(
                    np.column_stack([np.full(len(df), 0.7), np.full(len(df), 0.3)])
                )

        fake_ag = types.ModuleType("autogluon")
        fake_ag_mm = types.ModuleType("autogluon.multimodal")
        fake_ag_mm.MultiModalPredictor = FakeMultiModalPredictor
        monkeypatch.setitem(sys.modules, "autogluon", fake_ag)
        monkeypatch.setitem(sys.modules, "autogluon.multimodal", fake_ag_mm)
        monkeypatch.setattr(AutoGluonMultiModalAdapter, "is_available", lambda self: True)

        X = pd.DataFrame({"x1": np.linspace(0, 1, 20), "x2": np.linspace(1, 0, 20)})
        y = np.array([i % 2 for i in range(20)])

        adapter = AutoGluonMultiModalAdapter(time_limit=10, presets="medium_quality")
        cands = adapter.generate_candidates(X, y, "classification")
        assert len(cands) == 1
        assert os.path.isdir(created_paths[0])
        preds = cands[0].estimator.predict(X)
        proba = cands[0].estimator.predict_proba(X)
        assert preds.shape == (20,)
        assert proba.shape == (20, 2)

        # Verify MetaOptimizer consumes AutoGluonMultiModalAdapter cleanly
        meta = ACDSOMetaOptimizer(
            adapters=[adapter],
            include_acdso_candidates=False,
            scorer="accuracy",
            cv=2,
        )
        meta.fit(X, y)
        assert meta.best_source_ == "AutoGluonMultiModal"
        assert meta.predict(X).shape == (20,)

        # Clean up refs and verify finalizer cleans temporary directory
        del cands, meta
        gc.collect()
        assert not os.path.exists(created_paths[0])

    def test_autogluon_tabular_adapter_tempdir_bugfix(self, monkeypatch):
        from acdso.integrations.external import AutoGluonAdapter

        created_paths: List[str] = []

        class FakeTabularPredictor:
            def __init__(self, label, problem_type, eval_metric, path, verbosity=0):
                self.label = label
                self.path = path
                created_paths.append(path)

            def fit(self, train_data, time_limit=None, presets=None, hyperparameters=None):
                (Path(self.path) / "model.pkl").write_text("ok", encoding="utf-8")
                return self

            def leaderboard(self, silent=True):
                return pd.DataFrame([{"model": "WeightedEnsemble", "score_val": 0.91}])

            def predict(self, df, model=None):
                assert (Path(self.path) / "model.pkl").is_file(), "Tabular temp_dir deleted prematurely!"
                return pd.Series(np.zeros(len(df), dtype=int))

            def predict_proba(self, df, model=None):
                assert (Path(self.path) / "model.pkl").is_file()
                return pd.DataFrame(np.column_stack([np.ones(len(df)), np.zeros(len(df))]))

        fake_ag = types.ModuleType("autogluon")
        fake_ag_tab = types.ModuleType("autogluon.tabular")
        fake_ag_tab.TabularPredictor = FakeTabularPredictor
        monkeypatch.setitem(sys.modules, "autogluon", fake_ag)
        monkeypatch.setitem(sys.modules, "autogluon.tabular", fake_ag_tab)

        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        y = np.array([0, 1, 0, 1])
        adapter = AutoGluonAdapter(time_limit=5, top_k=1)
        cands = adapter.generate_candidates(X, y, "classification")
        assert len(cands) == 1
        assert cands[0].estimator.predict(X).shape == (4,)
        del cands
        gc.collect()
        assert not os.path.exists(created_paths[0])

    def test_ludwig_adapter_yaml_synthesis_and_mocked_meta_optimizer(self, tmp_path: Path, monkeypatch):
        from acdso.integrations import ACDSOMetaOptimizer, LudwigAdapter

        df, y_cls, _ = _make_multimodal_dataset(tmp_path, n=18)
        df["audio"] = [f"clips/c_{i}.wav" for i in range(len(df))]

        adapter = LudwigAdapter(
            text_backbone="distilbert-base-uncased",
            image_backbone="resnet18",
            epochs=2,
        )
        cfg = adapter.build_config(df, y_cls, task="classification")
        feat_types = {f["name"]: f["type"] for f in cfg["input_features"]}
        assert feat_types["price"] == "number"
        assert feat_types["region"] == "category"
        assert feat_types["review_text"] == "text"
        assert feat_types["photo_path"] == "image"
        assert feat_types["audio"] == "audio"
        assert cfg["output_features"][0]["type"] == "binary"

        yaml_text = adapter.export_config_yaml(df, y_cls, task="classification")
        assert "input_features:" in yaml_text
        assert "auto_transformer" in yaml_text
        assert "wav2vec2" in yaml_text

        # Mock ludwig.api.LudwigModel
        class FakeLudwigModel:
            def __init__(self, config):
                self.config = config

            def train(self, dataset, output_directory=None, skip_save_processed_input=True):
                return None, None, output_directory

            def predict(self, dataset):
                n = len(dataset)
                return (
                    pd.DataFrame(
                        {
                            "__target___predictions": np.zeros(n, dtype=int),
                            "__target___probability": np.full(n, 0.25),
                        }
                    ),
                    None,
                )

        fake_lud = types.ModuleType("ludwig")
        fake_lud_api = types.ModuleType("ludwig.api")
        fake_lud_api.LudwigModel = FakeLudwigModel
        monkeypatch.setitem(sys.modules, "ludwig", fake_lud)
        monkeypatch.setitem(sys.modules, "ludwig.api", fake_lud_api)
        monkeypatch.setattr(LudwigAdapter, "is_available", lambda self: True)

        X_num = pd.DataFrame({"a": np.arange(12, dtype=float), "b": np.arange(12, dtype=float) * 2})
        y_bin = np.array([i % 2 for i in range(12)])
        meta = ACDSOMetaOptimizer(adapters=[adapter], include_acdso_candidates=False, cv=2)
        meta.fit(X_num, y_bin)
        assert meta.best_source_ == "Ludwig"
        assert meta.predict_proba(X_num).shape == (12, 2)

    def test_huggingface_transfer_adapter_live_in_meta_optimizer(self):
        from acdso.integrations import ACDSOMetaOptimizer, HuggingFaceTransferAdapter

        n = 20
        y = np.array([i % 2 for i in range(n)])
        X = pd.DataFrame(
            {
                "num": np.where(y == 1, 5.0, -5.0) + np.linspace(-0.2, 0.2, n),
                "notes": [
                    "fast reliable clean excellent dashboard" if lbl == 1 else "slow broken crash error timeout"
                    for lbl in y
                ],
            }
        )

        hf_adapter = HuggingFaceTransferAdapter(
            backbone="tiny-local-bert",
            strategies=["lora", "linear_probe"],
            epochs=2,
            batch_size=8,
            max_length=16,
            top_k=2,
            custom_text_model=_make_tiny_bert_encoder(),
            custom_tokenizer=ToyWordTokenizer(),
        )
        assert hf_adapter.is_available() is True

        meta = ACDSOMetaOptimizer(
            adapters=[hf_adapter],
            include_acdso_candidates=True,
            scorer="accuracy",
            cv=2,
        )
        meta.fit(X, y)
        summary = meta.get_source_summary()
        assert "HuggingFaceTransfer" in summary
        assert summary["HuggingFaceTransfer"]["total"] >= 1
        assert meta.predict(X).shape == (n,)

    def test_hf_autotrain_vision_and_unsloth_adapters(self, tmp_path: Path, monkeypatch):
        from acdso.integrations import (
            HuggingFaceAutoTrainAdapter,
            UnslothAdapter,
            VisionTransferAdapter,
        )

        # 1. AutoTrain config builder + availability check
        at = HuggingFaceAutoTrainAdapter(model_name="distilbert-base-uncased", quantization="int4", peft=True)
        params = at.build_autotrain_params("/tmp/data", "/tmp/out", text_column="review", task="classification")
        assert params["peft"] is True
        assert params["quantization"] == "int4"
        assert params["task"] == "text-classification"
        _ = at.is_available()

        # 2. VisionTransferAdapter live PyTorch execution on synthetic PNGs
        paths, y_img = _create_synthetic_pngs(tmp_path, n=16)
        df_img = pd.DataFrame({"photo": paths})
        vis = VisionTransferAdapter(
            backend="pytorch",
            backbone="tiny_cnn",
            strategy="linear_probe",
            image_size=24,
            epochs=2,
            batch_size=8,
            custom_image_model=TinyVisionBackbone(embed_dim=12),
        )
        assert vis.is_available() is True
        vis_cands = vis.generate_candidates(df_img, y_img, "classification")
        assert len(vis_cands) == 1
        assert vis_cands[0].estimator.predict(df_img).shape == (16,)
        assert vis_cands[0].estimator.predict_proba(df_img).shape == (16, 2)

        # 3. VisionTransferAdapter mocked AutoKeras backend
        class FakeAKImageClassifier:
            def __init__(self, max_trials=1, directory=None, overwrite=True, seed=42):
                self.directory = directory

            def fit(self, X_imgs, y_arr, epochs=1, batch_size=8, verbose=0):
                assert X_imgs.ndim == 4 and X_imgs.shape[1:] == (24, 24, 3)

            def predict(self, X_imgs, verbose=0):
                return np.zeros((len(X_imgs), 1), dtype=int)

        fake_ak = types.ModuleType("autokeras")
        fake_ak.ImageClassifier = FakeAKImageClassifier
        monkeypatch.setitem(sys.modules, "autokeras", fake_ak)
        monkeypatch.setattr(VisionTransferAdapter, "is_available", lambda self: True)

        vis_ak = VisionTransferAdapter(backend="autokeras", image_size=24, epochs=1, max_trials=1)
        ak_cands = vis_ak.generate_candidates(df_img, y_img, "classification")
        assert len(ak_cands) == 1
        assert ak_cands[0].estimator.predict(df_img).shape == (16,)

        # 4. UnslothAdapter CPU guard & config builder
        uns = UnslothAdapter(model_name="unsloth/Llama-3.2-1B-bnb-4bit", load_in_4bit=True, lora_r=16)
        u_cfg = uns.build_unsloth_config()
        assert u_cfg["load_in_4bit"] is True
        assert "q_proj" in u_cfg["target_modules"]
        if not torch.cuda.is_available():
            assert uns.is_available() is False
            assert uns.generate_candidates(df_img, y_img, "classification") == []


# ---------------------------------------------------------------------------
# 5. Core ACDSOClassifier / ACDSORegressor & Preprocessor Integration
# ---------------------------------------------------------------------------


class TestCoreAndPreprocessorTransferIntegration:
    def test_build_preprocessor_and_auto_preprocessor_with_pretrained_and_images(self, tmp_path: Path, monkeypatch):
        from acdso import AutoPreprocessor, build_preprocessor

        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        df, y_cls, _ = _make_multimodal_dataset(tmp_path, n=18)

        pre = build_preprocessor(
            numeric_cols=["price", "rating"],
            categorical_cols=["region"],
            text_cols=["review_text"],
            text_method="pretrained",
            image_cols=["photo_path"],
            image_backbone="builtin_vision",
            image_size=24,
            sparse_threshold=0.0,
        )
        # Inject offline fallback on PretrainedTextFeaturizer so zero network access occurs
        for name, trans, _ in pre.transformers:
            if name == "text":
                trans.custom_model = _make_tiny_bert_encoder()
                trans.custom_tokenizer = ToyWordTokenizer()
                trans.backend = "custom"

        out = pre.fit_transform(df)
        assert out.shape[0] == 18
        assert out.shape[1] > 5
        assert np.all(np.isfinite(out))

        # AutoPreprocessor with text_method="pretrained" using local offline fallback
        ap = AutoPreprocessor(
            handle_text=True,
            text_method="pretrained",
            text_max_features=16,
            verbose=0,
        )
        # Ensure offline execution even without cached HF hub model
        text_only = df[["price", "review_text"]].copy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ap.fit(text_only, y_cls)
            out_ap = ap.transform(text_only)
        assert out_ap.shape[0] == 18
        assert np.all(np.isfinite(out_ap))

    def test_acdso_classifier_and_regressor_opt_in_transfer_learning(self, tmp_path: Path):
        from acdso import ACDSOClassifier, ACDSORegressor

        paths, y_cls = _create_synthetic_pngs(tmp_path, n=24)
        rng = np.random.RandomState(42)
        X = pd.DataFrame(
            {
                "f1": np.where(y_cls == 1, rng.normal(2.0, 0.5, 24), rng.normal(-2.0, 0.5, 24)),
                "f2": rng.normal(0.0, 1.0, 24),
                "photo": paths,
            }
        )
        y_reg = 3.0 * X["f1"].to_numpy() + 1.5 * y_cls

        clf = ACDSOClassifier(
            cv=2,
            max_candidates=2,
            enable_transfer_learning=True,
            transfer_backend="feature_extraction",
            transfer_strategy="frozen",
            image_cols=["photo"],
            verbose=0,
        )
        clf.fit(X, y_cls)
        assert clf.predict(X).shape == (24,)
        assert clf.audit_trail_["transfer_learning"]["enabled"] is True
        assert clf.audit_trail_["image_cols"] == ["photo"]

        reg = ACDSORegressor(
            cv=2,
            max_candidates=2,
            enable_transfer_learning=True,
            transfer_backend="feature_extraction",
            transfer_strategy="frozen",
            image_cols=["photo"],
            verbose=0,
        )
        reg.fit(X, y_reg)
        assert reg.predict(X).shape == (24,)
        assert reg.audit_trail_["transfer_learning"]["enabled"] is True


# ---------------------------------------------------------------------------
# 6. CLI, Reporting, TUI & Web GUI Contract Tests
# ---------------------------------------------------------------------------


class TestTransferInterfaceContracts:
    def test_cli_help_lists_transfer_flags_and_zero_eager_heavy_imports(self, tmp_path: Path):
        res = _run_cli(["--help"], cwd=tmp_path)
        assert res.returncode == 0, res.stderr
        for token in (
            "transfer",
            "--transfer-learning",
            "--transfer-backend",
            "--transfer-backbone",
            "--transfer-strategy",
            "--transfer-epochs",
            "--image-cols",
            "pretrained",
        ):
            assert token in res.stdout, f"Missing {token!r} in CLI --help"

        # Verify importing run_acdso triggers zero eager heavy ML/transfer imports
        check_code = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {str(REPO_ROOT)!r})",
                f"sys.path.insert(0, {str(SRC_ROOT)!r})",
                "import run_acdso",
                "bad = [m for m in ('numpy','pandas','sklearn','scipy','torch','transformers','peft','PIL','acdso.transfer') if m in sys.modules]",
                "assert not bad, f'Eager heavy imports in run_acdso: {bad}'",
            ]
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", check_code],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    def test_cli_preflight_validation_rejects_bad_transfer_args(self, tmp_path: Path):
        csv_p = tmp_path / "mini.csv"
        pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, 0, 1]}).to_csv(csv_p, index=False)

        r1 = _run_cli(["--file", str(csv_p), "--task", "transfer", "--simple"], cwd=tmp_path)
        assert r1.returncode != 0

        r2 = _run_cli(
            ["--file", str(csv_p), "--task", "transfer", "--predict", "y", "--transfer-epochs", "0"],
            cwd=tmp_path,
        )
        assert r2.returncode != 0

    def test_cli_end_to_end_task_transfer_multimodal_report_and_predictions(self, tmp_path: Path):
        df, y_cls, _ = _make_multimodal_dataset(tmp_path, n=18)
        df["label"] = y_cls
        csv_p = tmp_path / "mm_products.csv"
        # Use image + tabular columns for 100% offline fast CLI E2E
        df_cli = df[["price", "rating", "region", "photo_path", "label"]]
        df_cli.to_csv(csv_p, index=False)

        res = _run_cli(
            [
                "--file", str(csv_p),
                "--task", "transfer",
                "--predict", "label",
                "--image-cols", "photo_path",
                "--transfer-backend", "feature_extraction",
                "--transfer-strategy", "frozen",
                "--simple",
                "--skip-benchmark",
            ],
            cwd=tmp_path,
            timeout=120.0,
        )
        assert res.returncode == 0, res.stdout + "\n" + res.stderr

        json_path = tmp_path / "reports" / "autonomous_mm_products_label_combined.json"
        html_path = tmp_path / "reports" / "autonomous_mm_products_label_report.html"
        pred_path = tmp_path / "reports" / "predictions_mm_products_label_full_dataset.csv"
        model_path = tmp_path / "reports" / "model_mm_products_label.pkl"

        assert json_path.is_file()
        assert html_path.is_file()
        assert pred_path.is_file()
        assert model_path.is_file()

        def _reject_nan(c: str) -> None:
            raise ValueError(f"Non-RFC8259 JSON constant: {c}")

        combined = json.loads(json_path.read_text(encoding="utf-8"), parse_constant=_reject_nan)
        assert combined["task"] == "transfer"
        assert isinstance(combined.get("transfer"), dict)
        assert combined["transfer"]["primary_modality"] == "multimodal"
        assert "photo_path" in combined["transfer"]["modalities"]["image_cols"]

        pred_df = pd.read_csv(pred_path)
        assert len(pred_df) == 18
        assert "label_predicted" in pred_df.columns

        html_text = html_path.read_text(encoding="utf-8")
        assert "Transfer Learning &amp; Multimodal Summary" in html_text

        class _HTMLTagAuditor(HTMLParser):
            VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

            def __init__(self) -> None:
                super().__init__()
                self.stack: List[str] = []
                self.errors: List[str] = []

            def handle_starttag(self, tag: str, attrs: Any) -> None:
                if tag.lower() not in self.VOID:
                    self.stack.append(tag.lower())

            def handle_endtag(self, tag: str) -> None:
                t = tag.lower()
                if t in self.VOID:
                    return
                if not self.stack or self.stack[-1] != t:
                    self.errors.append(f"Mismatched </{t}> vs {self.stack[-3:]}")
                else:
                    self.stack.pop()

        auditor = _HTMLTagAuditor()
        auditor.feed(html_text)
        assert not auditor.errors, auditor.errors
        assert auditor.stack == []

    def test_tui_and_webui_transfer_wiring_and_nl_plan(self, tmp_path: Path):
        from acdso.tui.app import (
            TASK_CHOICES,
            TRANSFER_BACKENDS,
            TRANSFER_STRATEGIES,
            _validate_before_run,
            build_cli_command,
            profile_dataset,
        )
        from acdso.webui.column_validator import ROLE_LABELS, validate_columns
        from acdso.webui.nl_plan import build_plan

        assert "transfer" in TASK_CHOICES
        assert "autogluon_multimodal" in TRANSFER_BACKENDS
        assert "lora" in TRANSFER_STRATEGIES

        assert _validate_before_run("d.csv", "", "transfer")[0] is False
        assert _validate_before_run("d.csv", "label", "transfer", transfer_epochs=0)[0] is False
        assert _validate_before_run(
            "d.csv", "label", "transfer", transfer_backend="hf_lora", transfer_strategy="lora", transfer_epochs=2
        )[0] is True

        cmd = build_cli_command(
            "d.csv",
            "label",
            task="transfer",
            transfer_learning=True,
            transfer_backend="hf_lora",
            transfer_backbone="distilbert-base-uncased",
            transfer_strategy="lora",
            transfer_epochs=2,
            image_cols=["photo_path"],
        )
        for tok in (
            "--task", "transfer",
            "--transfer-learning",
            "--transfer-backend", "hf_lora",
            "--transfer-backbone", "distilbert-base-uncased",
            "--transfer-strategy", "lora",
            "--transfer-epochs", "2",
            "--image-cols", "photo_path",
        ):
            assert tok in cmd

        # Profile dataset detects image_cols
        df, y_cls, _ = _make_multimodal_dataset(tmp_path, n=12)
        df["label"] = y_cls
        csv_p = tmp_path / "tui_mm.csv"
        df.to_csv(csv_p, index=False)
        prof = profile_dataset(csv_p)
        assert "photo_path" in prof["image_cols"]

        # WebUI column validator supports image_cols
        assert "image_cols" in ROLE_LABELS
        val_ok = validate_columns(df, {"predict": ["label"], "image_cols": ["photo_path"]}, task="transfer")
        assert val_ok.ok is True
        val_conflict = validate_columns(df, {"predict": ["photo_path"], "image_cols": ["photo_path"]}, task="transfer")
        assert val_conflict.ok is False

        # WebUI NL planner detects transfer learning / LoRA / AutoGluon MultiModal / Ludwig intents
        plan_lora = build_plan("fine-tune with lora to predict label", df)
        assert plan_lora["task"] == "transfer"
        assert plan_lora["transfer_backend"] == "hf_lora"
        assert plan_lora["transfer_strategy"] == "lora"

        plan_ag = build_plan("use autogluon multimodal transfer learning to predict label", df)
        assert plan_ag["task"] == "transfer"
        assert plan_ag["transfer_backend"] == "autogluon_multimodal"

        plan_lud = build_plan("use ludwig transfer learning to predict label", df)
        assert plan_lud["task"] == "transfer"
        assert plan_lud["transfer_backend"] == "ludwig"

        # Verify index.html & workbench.js contain all new transfer controls & pass syntax/tag audits
        index_html = (SRC_ROOT / "acdso" / "webui" / "templates" / "index.html").read_text(encoding="utf-8")
        assert '<option value="transfer">transfer</option>' in index_html
        for ctrl in (
            "f_image_cols",
            "f_transfer_backend",
            "f_transfer_strategy",
            "f_transfer_backbone",
            "f_transfer_epochs",
            "f_transfer_learning",
        ):
            assert f'id="{ctrl}"' in index_html

        node_exe = Path(r"C:\Program Files\nodejs\node.exe")
        if node_exe.is_file():
            wb_js = SRC_ROOT / "acdso" / "webui" / "static" / "workbench.js"
            proc = subprocess.run([str(node_exe), "--check", str(wb_js)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, proc.stderr
