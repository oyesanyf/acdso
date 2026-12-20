# Automated Transfer Learning & Multimodal Fine-Tuning Guide

ACDSO integrates **automated transfer learning and multimodal fine-tuning** directly into its risk-optimized, multi-objective AutoML engine. Rather than optimizing accuracy in isolation, ACDSO evaluates pretrained and fine-tuned models alongside classical baselines across **predictive performance, training time, peak memory, inference latency, and data/model risk**, pruning candidates that violate production guardrails and selecting the optimal Pareto knee-point.

---

## Supported Backends & Frameworks

| Ecosystem | ACDSO Class / Backend | Modalities | Highlights | Install Extra |
|---|---|---|---|---|
| **Native PyTorch + HF + PEFT** | `ACDSOTransferLearner` (`hf_transformers`, `hf_lora`, `feature_extraction`) | Text, Image, Tabular, Multimodal | Works out-of-the-box with `torch` + `transformers` + `peft`; frozen feature extraction, linear probe, gradual unfreezing, automatic LoRA injection, multimodal fusion | `pip install acdso[transfer]` |
| **AutoGluon MultiModal** | `AutoGluonMultiModalAdapter` (`autogluon_multimodal`) | Text, Image, Mixed Tabular | Amazon AutoGluon `MultiModalPredictor`: automatic Hugging Face & `timm` backbone selection, preprocessing, HPO, ensembling | `pip install acdso[autogluon-multimodal]` |
| **Ludwig (Declarative YAML)** | `LudwigAdapter` (`ludwig`) | Tabular, Text, Image, Audio | Auto-synthesizes Ludwig YAML configs wiring pretrained encoders (`auto_transformer`, `timm`, `wav2vec2`); YAML export works offline without Ludwig installed | `pip install acdso[ludwig]` |
| **Hugging Face AutoTrain** | `HuggingFaceAutoTrainAdapter` (`hf_autotrain`) | Text, LLMs | Low-code foundation model fine-tuning with sensible defaults, quantization (`int4`/`int8`), and LoRA adapters | `pip install acdso[autotrain]` |
| **Vision Transfer** | `VisionTransferAdapter` (`vision`, `autokeras`) | Image | Automates resizing, ImageNet normalization, head replacement, and freeze/unfreeze scheduling on PyTorch (`timm`/`torchvision`/HF) and TensorFlow/Keras (`autokeras`/`keras.applications`) | `pip install acdso[vision-transfer]` or `pip install acdso[autokeras]` |
| **Unsloth** | `UnslothAdapter` (`unsloth`) | Text / LLMs | CUDA-accelerated 4-bit QLoRA / LoRA adaptation via `FastLanguageModel` | `pip install acdso[unsloth]` |

Check which backends are ready in your environment (zero eager deep-learning imports):

```python
from acdso import get_available_transfer_backends

print(get_available_transfer_backends())
```

---

## Quick Start: Native Automated Transfer Learning

### 1. Multimodal Classification or Regression with `ACDSOTransferLearner`

```python
import pandas as pd
from acdso import ACDSOTransferLearner

# Mix numeric, categorical, free-text, and image path columns seamlessly
learner = ACDSOTransferLearner(
    task="auto",                  # infers classification vs regression
    backend="auto",               # auto-selects best available backend
    strategy="auto",              # frozen, linear_probe, partial_unfreeze, lora, full_finetune
    cv=3,
    preference="balanced",
    max_latency_ms_per_row=25.0,  # enforce production latency SLA
    include_classical_baseline=True,
    verbose=1,
)

learner.fit(X_train, y_train, groups=entity_ids)  # leakage-free grouped CV supported!
preds = learner.predict(X_test)
print(learner.get_transfer_summary())
print(learner.pareto_front_)
```

### 2. Opt-in Transfer Learning Inside `ACDSOClassifier` / `ACDSORegressor`

```python
from acdso import ACDSOClassifier

clf = ACDSOClassifier(
    enable_transfer_learning=True,
    transfer_backend="auto",
    transfer_strategy="lora",
    text_method="pretrained",
    cv=3,
)
clf.fit(X_train, y_train)
```

### 3. Pretrained Text & Image Featurizers in Custom Scikit-Learn Pipelines

```python
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from acdso import PretrainedTextFeaturizer, PretrainedImageFeaturizer, build_preprocessor

# Pretrained text embeddings (Hugging Face or Sentence-Transformers)
text_pipe = Pipeline([
    ("embed", PretrainedTextFeaturizer(model_name="distilbert-base-uncased", output_dim=64)),
    ("clf", LogisticRegression(max_iter=1000)),
])

# Pretrained vision features (timm / torchvision / HF / Keras / offline builtin_vision)
img_pipe = Pipeline([
    ("vision", PretrainedImageFeaturizer(model_name="resnet18", image_size=224, output_dim=64)),
    ("clf", LogisticRegression(max_iter=1000)),
])

# Unified tabular + pretrained text + image ColumnTransformer
pre = build_preprocessor(
    numeric_cols=["price", "rating"],
    categorical_cols=["category"],
    text_cols=["review_text"],
    text_method="pretrained",
    image_cols=["product_image_path"],
)
```

---

## Using External Automated Transfer Learning Frameworks with `ACDSOMetaOptimizer`

Compare AutoGluon MultiModal, Ludwig, Hugging Face Transformers/PEFT, AutoTrain, Vision/AutoKeras, and Unsloth head-to-head under ACDSO's unified Pareto & risk layer:

```python
from acdso.integrations import (
    ACDSOMetaOptimizer,
    AutoGluonMultiModalAdapter,
    LudwigAdapter,
    HuggingFaceTransferAdapter,
    HuggingFaceAutoTrainAdapter,
    VisionTransferAdapter,
    UnslothAdapter,
)

adapters = [
    AutoGluonMultiModalAdapter(time_limit=300, presets="medium_quality"),
    LudwigAdapter(text_backbone="distilbert-base-uncased", epochs=5),
    HuggingFaceTransferAdapter(backbone="distilbert-base-uncased", strategies=["lora", "linear_probe"]),
    HuggingFaceAutoTrainAdapter(model_name="distilbert-base-uncased", peft=True, quantization="int4"),
    VisionTransferAdapter(backend="auto", backbone="resnet18", strategy="partial_unfreeze"),
    UnslothAdapter(model_name="unsloth/Llama-3.2-1B-bnb-4bit", load_in_4bit=True),
]

meta = ACDSOMetaOptimizer(
    adapters=adapters,
    include_acdso_candidates=True,
    scorer="f1",
    max_latency_ms_per_row=20.0,
    preference="safe",
    verbose=1,
)
meta.fit(X_train, y_train)
print(meta.best_source_, meta.audit_trail_["selected"])
```

### Exporting a Declarative Ludwig YAML Config (Zero Extra Dependencies)

```python
from acdso import LudwigAdapter

adapter = LudwigAdapter(text_backbone="distilbert-base-uncased", image_backbone="resnet18")
yaml_str = adapter.export_config_yaml(X_train, y_train, task="classification")
print(yaml_str)
```

---

## CLI, TUI, and Web GUI Usage

### Dedicated Transfer Learning Task (`--task transfer`)

```bash
# Auto-detect modalities (tabular + text + image paths), train, predict, and generate HTML/JSON reports
python run_acdso.py --file dataset.csv --task transfer --predict label --simple

# Explicit backend, backbone, strategy, and image columns
python run_acdso.py --file products.csv --task transfer --predict category \
  --image-cols photo_path --text-cols description \
  --transfer-backend hf_lora --transfer-backbone distilbert-base-uncased \
  --transfer-strategy lora --transfer-epochs 3 --simple
```

### Adding Transfer Learning Candidates to Standard AutoML Runs

```bash
python run_acdso.py --file reviews.csv --predict sentiment \
  --transfer-learning --nlp-method pretrained --transfer-strategy frozen --simple
```

All transfer learning flags (`--task transfer`, `--transfer-learning`, `--transfer-backend`, `--transfer-backbone`, `--transfer-strategy`, `--transfer-epochs`, `--image-cols`, `--nlp-method pretrained`) are also wired into the interactive **TUI** (`python run_acdso.py --tui`) and **Web GUI** (`python start.py`), including plain-English natural-language planning (`"fine-tune with LoRA to predict sentiment"`).
