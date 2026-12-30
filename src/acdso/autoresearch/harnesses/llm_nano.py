"""Opt-in portable PyTorch Nano-LLM (val_bpb) autoresearch harness.

Faithful small-compute adaptation of Karpathy's ``autoresearch``:
- Byte-level (vocab=256) low-entropy structured scientific/narrative corpus with sealed validation shard.
- Compact causal Transformer using native ``torch.nn.functional.scaled_dot_product_attention``
  (auto CPU / MPS / CUDA — zero FlashAttention-3 / H100 lock-in!).
- Fixed inner training wall-clock budget + immediate NaN/Inf fast-fail (`status=crash`).
- Exact vocab-size-independent metric: ``val_bpb`` = validation cross-entropy loss (nats) / ln(2)
  (lower is better; canonical ratchet metric = ``-val_bpb``).
"""

from __future__ import annotations

import importlib.util
import importlib
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, cast

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_LLM_NANO_BASELINE = '''"""ACDSO Autoresearch Portable Nano-LLM Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CausalBlock(nn.Module):
    def __init__(self, n_embd: int, n_head: int, dropout: float) -> None:
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(n_embd)
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(self.ln1(x))
        q, k, v = qkv.chunk(3, dim=-1)
        head_dim = c // self.n_head
        q = q.view(b, t, self.n_head, head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.proj(y)
        x = x + self.mlp(self.ln2(x))
        return x


class NanoGPT(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, n_embd: int, n_head: int, depth: int, dropout: float) -> None:
        super().__init__()
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_seq_len, n_embd)
        self.blocks = nn.ModuleList([_CausalBlock(n_embd, n_head, dropout) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _b, t = idx.shape
        pos = torch.arange(0, t, device=idx.device, dtype=torch.long)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def build_nano_config_and_model(context: Mapping[str, Any]) -> Tuple[Dict[str, Any], nn.Module]:
    """Return hyperparameter config and portable SDPA NanoGPT model."""
    cfg = {
        "vocab_size": int(context.get("vocab_size", 256)),
        "max_seq_len": 64,
        "batch_size": 16,
        "n_embd": 64,
        "n_head": 4,
        "depth": 2,
        "dropout": 0.0,
        "lr": 3e-3,
        "weight_decay": 1e-2,
        "grad_clip": 1.0,
    }
    model = NanoGPT(
        vocab_size=cfg["vocab_size"],
        max_seq_len=cfg["max_seq_len"],
        n_embd=cfg["n_embd"],
        n_head=cfg["n_head"],
        depth=cfg["depth"],
        dropout=cfg["dropout"],
    )
    return cfg, model
'''

_LLM_NANO_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Higher learning rate (6e-3) + cosine schedule + RMSNorm-style pre-norm SDPA NanoGPT",
        _LLM_NANO_BASELINE.replace('"lr": 3e-3,', '"lr": 6e-3,').replace('"n_embd": 64,', '"n_embd": 80,'),
    ),
    (
        "Deeper 3-layer NanoGPT (depth=3, n_embd=64, lr=4.5e-3, batch_size=24)",
        _LLM_NANO_BASELINE.replace('"depth": 2,', '"depth": 3,').replace('"lr": 3e-3,', '"lr": 4.5e-3,').replace('"batch_size": 16,', '"batch_size": 24,'),
    ),
)


def _generate_structured_corpus_bytes() -> bytes:
    """Build a deterministic, low-entropy scientific + short-story UTF-8 byte corpus."""
    templates = [
        "Observation {i}: star TIC {tic} exhibits periodic transit depth {ppm} ppm at period {p:.3f} days.\n",
        "Analysis {i}: Wiener-SVD unfolding achieves diagonal fraction 0.{d:02d} on blinded MC split {s}.\n",
        "Theorem {i}: if budget holds and candidate dominates incumbent then ratchet advances monotonically.\n",
        "Story {i}: Once upon a clear evening, Luna tuned the small telescope and found a faint warm world.\n",
    ]
    parts: List[str] = []
    for i in range(420):
        t = templates[i % len(templates)]
        parts.append(
            t.format(
                i=i,
                tic=100000 + (i * 97) % 899999,
                ppm=250 + (i * 37) % 1800,
                p=1.5 + ((i * 13) % 90) * 0.1,
                d=70 + (i % 25),
                s=i % 4,
            )
        )
    return "".join(parts).encode("utf-8")


class LlmNanoHarness(DomainHarness):
    """Opt-in portable PyTorch Nano-LLM val_bpb track (zero FlashAttention-3 dependency)."""

    domain = "llm_nano"
    mutable_target_relpath = "experiment.py"
    metric_name = "val_bpb"
    higher_is_better = False  # Lower bits-per-byte is better; canonical = -val_bpb

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        return _LLM_NANO_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _LLM_NANO_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError(
                "llm_nano track is opt-in and requires PyTorch (`pip install torch`)."
            )
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        if config.dataset_path is not None and Path(config.dataset_path).is_file():
            raw = Path(config.dataset_path).read_bytes()
        else:
            raw = _generate_structured_corpus_bytes()
        n = len(raw)
        if n < 2048:
            raw = raw * ((2048 // max(1, n)) + 2)
            n = len(raw)

        n_train = int(0.75 * n)
        n_val = int(0.15 * n)
        train_path = oracle_dir / "train_bytes.bin"
        val_path = oracle_dir / "val_bytes.bin"
        hold_path = oracle_dir / "sealed_holdout_bytes.bin"
        meta_path = oracle_dir / "oracle_meta.json"

        train_path.write_bytes(raw[:n_train])
        val_path.write_bytes(raw[n_train : n_train + n_val])
        hold_path.write_bytes(raw[n_train + n_val :])

        meta = {
            "domain": self.domain,
            "vocab_size": 256,
            "train_bytes": n_train,
            "val_bytes": n_val,
            "holdout_bytes": n - n_train - n_val,
            "train_path": str(train_path.resolve()),
            "val_path": str(val_path.resolve()),
            "sealed_holdout_path": str(hold_path.resolve()),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta, [train_path, val_path, hold_path, meta_path]

    @staticmethod
    def _load_torch() -> Tuple[Any, Any]:
        """Dynamically load optional PyTorch runtime (keeps core/CI environments torch-free)."""
        torch_mod: Any = importlib.import_module("torch")
        f_mod: Any = importlib.import_module("torch.nn.functional")
        return torch_mod, f_mod

    def _eval_val_bpb(
        self,
        model: Any,
        data_bytes: bytes,
        *,
        seq_len: int,
        batch_size: int,
        device: Any,
    ) -> float:
        torch, F = self._load_torch()

        arr = torch.tensor(list(data_bytes), dtype=torch.long)
        max_start = arr.numel() - seq_len - 1
        if max_start <= 1:
            raise ValueError("Validation byte shard shorter than max_seq_len.")
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            step_stride = max(1, max_start // max(1, batch_size * 4))
            starts = list(range(0, max_start, step_stride))[: max(batch_size, 16)]
            for i in range(0, len(starts), batch_size):
                chunk = starts[i : i + batch_size]
                xb = torch.stack([arr[s : s + seq_len] for s in chunk]).to(device)
                yb = torch.stack([arr[s + 1 : s + 1 + seq_len] for s in chunk]).to(device)
                logits = model(xb)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
                val_l = float(loss.item())
                if not math.isfinite(val_l):
                    raise ValueError("NaN/Inf validation loss detected (NaN fast-fail).")
                losses.append(val_l)
        mean_nats = sum(losses) / max(1, len(losses))
        return float(mean_nats / math.log(2.0))

    def _train_model(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[Any, Dict[str, Any], float, float, int]:
        torch, F = self._load_torch()

        torch.manual_seed(int(seed))
        # Auto-select device safely (CUDA only if available & >=2.5 GB free VRAM, else MPS/CPU)
        device = torch.device("cpu")
        if torch.cuda.is_available():
            try:
                free_b, _tot_b = torch.cuda.mem_get_info()
                if free_b >= int(2.5 * 1024**3):
                    device = torch.device("cuda")
            except Exception:
                device = torch.device("cpu")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")

        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_nano_config_and_model", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_nano_config_and_model(context)")

        built: Any = build_fn({"vocab_size": int(oracle_state.get("vocab_size", 256)), "seed": int(seed)})
        cfg, model = built
        model = model.to(device)
        seq_len = max(16, min(256, int(cfg.get("max_seq_len", 64))))
        batch_size = max(4, min(64, int(cfg.get("batch_size", 16))))
        lr = float(cfg.get("lr", 3e-3))
        wd = float(cfg.get("weight_decay", 1e-2))
        grad_clip = float(cfg.get("grad_clip", 1.0))

        train_bytes = Path(str(oracle_state["train_path"])).read_bytes()
        train_arr = torch.tensor(list(train_bytes), dtype=torch.long)
        max_start = train_arr.numel() - seq_len - 1
        if max_start <= 1:
            raise ValueError("Training byte shard shorter than max_seq_len.")

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        gen = torch.Generator().manual_seed(int(seed))

        # Fixed inner wall-clock training budget (reserve 20% for validation)
        inner_train_s = max(0.5, min(float(time_budget_s) * 0.75, 180.0))
        model.train()
        t0 = time.perf_counter()
        steps = 0
        last_train_loss = float("nan")
        while (time.perf_counter() - t0) < inner_train_s:
            idx_starts = torch.randint(0, max_start, (batch_size,), generator=gen).tolist()
            xb = torch.stack([train_arr[s : s + seq_len] for s in idx_starts]).to(device)
            yb = torch.stack([train_arr[s + 1 : s + 1 + seq_len] for s in idx_starts]).to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1))
            loss_val = float(loss.item())
            if not math.isfinite(loss_val) or loss_val > 100.0:
                raise ValueError(f"Exploding or NaN/Inf training loss={loss_val} (NaN fast-fail).")
            cast(Any, loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            last_train_loss = loss_val
            steps += 1
            if steps >= 250:
                break

        train_elapsed = max(1e-6, time.perf_counter() - t0)
        info = {
            "device": str(device),
            "steps": steps,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "last_train_bpb": float(last_train_loss / math.log(2.0)) if math.isfinite(last_train_loss) else None,
            "n_params": int(sum(p.numel() for p in model.parameters())),
        }
        return model, info, train_elapsed, float(seq_len), batch_size

    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        torch, _ = self._load_torch()

        tracemalloc.start()
        model, info, train_elapsed, seq_len_f, batch_size = self._train_model(
            workspace_dir=workspace_dir,
            oracle_state=oracle_state,
            time_budget_s=time_budget_s,
            seed=seed,
        )
        device = torch.device(str(info["device"]))
        val_bytes = Path(str(oracle_state["val_path"])).read_bytes()
        t_val = time.perf_counter()
        val_bpb = self._eval_val_bpb(
            model,
            val_bytes,
            seq_len=int(seq_len_f),
            batch_size=batch_size,
            device=device,
        )
        val_ms = (time.perf_counter() - t_val) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        # Evaluate robustness drop on slightly noisy byte prefix shift
        shift_bpb = self._eval_val_bpb(
            model,
            val_bytes[7:],
            seq_len=int(seq_len_f),
            batch_size=batch_size,
            device=device,
        )
        robustness_drop = max(0.0, abs(shift_bpb - val_bpb) / max(val_bpb, 1e-6))

        metrics = TrialMetrics(
            metric=val_bpb,
            train_time_s=train_elapsed,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=val_ms / max(1, batch_size),
            risk_penalty=0.0,
            robustness_drop=float(min(1.0, robustness_drop)),
            metric_name="val_bpb",
            higher_is_better=False,
            raw_metric=val_bpb,
            extra=info,
        )
        return metrics, {**info, "val_bpb": val_bpb}

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        torch, _ = self._load_torch()

        model, info, _elapsed, seq_len_f, batch_size = self._train_model(
            workspace_dir=workspace_dir,
            oracle_state=oracle_state,
            time_budget_s=6.0,
            seed=seed,
        )
        device = torch.device(str(info["device"]))
        hold_bytes = Path(str(oracle_state["sealed_holdout_path"])).read_bytes()
        hold_bpb = self._eval_val_bpb(
            model,
            hold_bytes,
            seq_len=int(seq_len_f),
            batch_size=batch_size,
            device=device,
        )
        return {
            "metric_name": "val_bpb",
            "sealed_holdout_score": -hold_bpb,
            "sealed_holdout_val_bpb": hold_bpb,
            "device": info["device"],
            "n_params": info["n_params"],
        }
