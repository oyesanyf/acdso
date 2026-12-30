"""Native Multi-Model Local Open-Weight LLM Fusion Cognitive Layer for ACDSO.

Provides genuine 3-stage multi-model consensus deliberation (Proposers -> Adversarial Critic ->
Consensus Synthesizer) across diverse locally installed Ollama open-weight model families
(e.g. Qwen, Gemma, GLM, DeepSeek, Mistral) and optional private self-hosted OpenAI-compatible
backends (vLLM / SGLang via ``ACDSO_FUSION_OPENAI_URL``), with zero external cloud egress.

High-level cognitive tasks supported:
1. Proposing the highest-leverage next scientific questions & concrete swarm directives.
2. Reading papers & collaborator emails/notes to extract physics requirements & action checklists.
3. Diagnosing unexpected detector or data-quality quirks (calibration artifact vs physics signal).
4. Synthesizing AST-validated & optionally sandbox-verified Python adapters for new file schemas.
5. Drafting plain-language slide decks (e.g. 12 slides) with critic-audited numeric grounding.

Safety & Scientific Governance Invariants:
- Strict 400ms probe timeout on ``/api/tags`` and ``/v1/models`` (zero UI/daemon stalls).
- Dynamic model selection strictly against runtime FREE RAM and FREE GPU VRAM (anti-OOM).
- Fail-closed zero external cloud egress (refuses public SaaS LLM API hostnames).
- Mandatory AST static safety validation before any generated schema adapter is verified.
- LLM Fusion NEVER overrides ACDSO's fail-closed Gates 0-2 or blinding locks; all ambiguous
  detector quirks and generated adapters carry explicit human-in-the-loop review flags.
"""

from __future__ import annotations

import ast
import email
from email import policy as email_policy
import importlib
import ipaddress
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from acdso._subprocess import no_window_creationflags
from acdso.swarm.blackboard import sanitize_clean_text, strict_json_dumps, utc_now_iso

DEFAULT_OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
DEFAULT_PROBE_TIMEOUT_SEC: float = 0.4
DEFAULT_CHAT_TIMEOUT_SEC: float = 90.0
DEFAULT_DEEP_CHAT_TIMEOUT_SEC: float = 240.0

# Fail-closed guard blocking accidental external cloud API egress
BLOCKED_EXTERNAL_CLOUD_HOSTS: frozenset[str] = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "api.cohere.ai",
        "api.cohere.com",
        "api.mistral.ai",
        "api.groq.com",
        "openrouter.ai",
        "api.together.xyz",
        "api.deepseek.com",
        "api.fireworks.ai",
        "api.perplexity.ai",
        "api.x.ai",
        "api-inference.huggingface.co",
        "router.huggingface.co",
        "api.replicate.com",
        "api.cerebras.ai",
        "api.sambanova.ai",
        "dashscope.aliyuncs.com",
        "api.moonshot.cn",
        "open.bigmodel.cn",
        "api.siliconflow.cn",
        "integrate.api.nvidia.com",
        "models.inference.ai.azure.com",
    }
)

_BLOCKED_CLOUD_SUFFIXES: Tuple[str, ...] = (
    ".openai.azure.com",
    ".amazonaws.com",
    ".googleapis.com",
    ".huggingface.co",
    ".inference.ai.azure.com",
)

_ALLOWED_PRIVATE_HOST_SUFFIXES: Tuple[str, ...] = (
    ".localhost",
    ".local",
    ".internal",
    ".lan",
    ".home.arpa",
    ".ts.net",
    ".private",
    ".corp",
    ".localdomain",
)

# Model substrings always skipped for text reasoning / consensus deliberation
EXCLUDED_MODEL_SUBSTRINGS: Tuple[str, ...] = (
    "embed",
    "rerank",
    "moondream",
    "llava",
    "-coder",
    "coder:",
    "codellama",
    "starcoder",
    "translategemma",
    "-vl",
    ":vl",
    "vision",
    "whisper",
    "clip",
    "bakllava",
    "minicpm-v",
    "bge-",
    "mxbai",
    "nomic-embed",
    "all-minilm",
    "snowflake-arctic-embed",
)

# Family diversity ordering for multi-family panels
FAMILY_PRIORITY_ORDER: Tuple[str, ...] = (
    "qwen",
    "gemma",
    "glm",
    "deepseek",
    "mistral",
    "kimi",
    "ling",
    "llama",
    "phi",
    "command",
    "yi",
)

# Pure-data allowlisted imports for synthesized schema adapters
ALLOWED_ADAPTER_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "datetime",
        "decimal",
        "fractions",
        "functools",
        "itertools",
        "json",
        "math",
        "numbers",
        "numpy",
        "pandas",
        "re",
        "statistics",
        "typing",
    }
)

FORBIDDEN_ADAPTER_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "memoryview",
    }
)

FORBIDDEN_ADAPTER_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "memoryview",
        "format_map",
        "system",
        "popen",
        "Popen",
        "run",
        "call",
        "check_output",
        "check_call",
        "spawn",
        "spawnl",
        "spawnv",
        "execv",
        "execve",
        "execl",
        "fork",
        "unlink",
        "remove",
        "rmdir",
        "rmtree",
        "chmod",
        "chown",
        "connect",
        "urlopen",
        "request",
        "load",
        "loads_unsafe",
        "loadtxt",
        "savetxt",
        "genfromtxt",
        "fromfile",
        "tofile",
        "save",
        "savez",
        "savez_compressed",
        "memmap",
        "read_csv",
        "to_csv",
        "read_pickle",
        "to_pickle",
        "read_json",
        "to_json",
        "read_parquet",
        "to_parquet",
        "read_html",
        "to_html",
        "read_sql",
        "to_sql",
        "read_excel",
        "to_excel",
        "read_hdf",
        "to_hdf",
        "read_feather",
        "to_feather",
        "read_table",
        "read_fwf",
        "read_clipboard",
        "to_clipboard",
        "ctypes",
        "ctypeslib",
        "f2py",
        "distutils",
    }
)

FORBIDDEN_INTROSPECTION_ATTRS: frozenset[str] = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "tb_frame",
        "tb_next",
        "f_back",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_code",
        "f_trace",
        "co_code",
        "co_consts",
        "func_globals",
        "func_code",
        "im_func",
        "im_self",
    }
)

ALLOWED_ADAPTER_SUBMODULES: frozenset[str] = frozenset(
    {
        "collections.abc",
        "numpy.typing",
    }
)

FORBIDDEN_DUNDER_ATTRS: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__base__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__class__",
        "__dict__",
        "__import__",
        "__loader__",
        "__spec__",
        "__closure__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__traceback__",
        "__cause__",
        "__context__",
    }
)

# Directives that LLM Fusion is strictly forbidden from auto-posting
FORBIDDEN_AUTONOMOUS_DIRECTIVES: frozenset[str] = frozenset(
    {
        "unblind",
        "force_unblind",
        "override_gate",
        "bypass_gate",
        "bypass_blinding",
        "disable_blinding",
        "skip_gate0",
        "skip_gate1",
        "skip_gate2",
        "disable_vetting",
    }
)

_MODEL_PARAM_B_RE = re.compile(r"(?::|[-_])(\d+(?:\.\d+)?)b(?:\b|[-_])", re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:python|py|json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?(?![A-Za-z_])")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9_]{3,}")
DEFAULT_GITHUB_REPO_URL: str = "https://github.com/oyesanyf/acdso"

_META_COMMENTARY_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(?im)^\s*in summary,\s*the key steps to continue(?:\s+are)?\s*[:,-]?\s*"),
    re.compile(r"(?i)(?:,?\s*and\s+)?aligns with best practices\.?"),
    re.compile(r"(?i)as an ai(?: language model)?,?\s*"),
    re.compile(r"(?im)^\s*(?:here is|below is)\s+(?:the|your)\s+(?:requested|structured|plain[- ]language)[^:\n]{0,80}:\s*"),
    re.compile(r"(?im)^\s*certainly!?\s*"),
    re.compile(r"(?im)^\s*sure!?\s*here(?:'s| is)[^:\n]{0,80}:\s*"),
)


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return default
    return fval if math.isfinite(fval) else default


def strip_meta_commentary(text: str) -> str:
    """Strip <think> blocks and forbidden meta-commentary filler cleanly."""
    cleaned = _THINK_BLOCK_RE.sub("", sanitize_clean_text(str(text)))
    for pat in _META_COMMENTARY_PATTERNS:
        cleaned = pat.sub("", cleaned)
    return cleaned.strip()


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON object from raw LLM text (fenced or inline)."""
    cleaned = strip_meta_commentary(raw_text)
    if not cleaned:
        return None
    # 1. Direct parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items()}
    except json.JSONDecodeError:
        pass

    # 2. Fenced blocks
    for match in _CODE_FENCE_RE.finditer(cleaned):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return {str(k): v for k, v in parsed.items()}
        except json.JSONDecodeError:
            continue

    # 3. Balanced brace scan
    start_idx = cleaned.find("{")
    while start_idx != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start_idx, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    snippet = cleaned[start_idx : idx + 1]
                    try:
                        parsed = json.loads(snippet)
                        if isinstance(parsed, dict):
                            return {str(k): v for k, v in parsed.items()}
                    except json.JSONDecodeError:
                        break
        start_idx = cleaned.find("{", start_idx + 1)
    return None


def _extract_python_code(raw_text: str) -> str:
    """Extract Python source code from an LLM response (fenced or raw)."""
    cleaned = strip_meta_commentary(raw_text)
    matches = list(_CODE_FENCE_RE.finditer(cleaned))
    if matches:
        return matches[0].group(1).strip()
    return cleaned.strip()


def _read_workspace_dotenv(workspace_root: Optional[Path]) -> Dict[str, str]:
    """Read key=value pairs from a local workspace ``.env`` file (read-only, zero system mutations)."""
    if workspace_root is None:
        return {}
    env_path = Path(workspace_root) / ".env"
    if not env_path.is_file():
        return {}
    out: Dict[str, str] = {}
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip().strip('"').strip("'")
            if k:
                out[k] = v
    except OSError:
        return {}
    return out


def measure_runtime_free_memory() -> Tuple[float, float]:
    """Measure runtime FREE/available system RAM (GB) and GPU VRAM (MB). Never uses total RAM."""
    free_ram_gb = 4.0
    try:
        psutil_mod = importlib.import_module("psutil")
        vm = psutil_mod.virtual_memory()
        free_ram_gb = float(vm.available) / (1024.0**3)
    except Exception:
        pass

    free_vram_mb = 0.0
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is not None:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1.5,
                creationflags=no_window_creationflags(),
            )
            if proc.returncode == 0:
                vals: List[float] = []
                for ln in proc.stdout.splitlines():
                    parsed = _safe_float(ln.strip())
                    if parsed is not None and parsed >= 0.0:
                        vals.append(parsed)
                if vals:
                    free_vram_mb = max(vals)
        except Exception:
            pass
    return free_ram_gb, free_vram_mb


def is_external_cloud_url(url: str) -> bool:
    """Fail-closed check returning True unless ``url`` is an HTTP(S) local/private self-hosted endpoint.

    Blocks non-HTTP(S) schemes (e.g. ``file://``, ``ftp://``), cloud metadata/link-local SSRF
    ranges (``169.254.0.0/16``, ``fe80::/10``, ``0.0.0.0``, ``::``), known cloud LLM APIs,
    and all publicly routable IP addresses or internet domains.
    """
    try:
        parsed = urllib.parse.urlparse(url.strip())
        scheme = (parsed.scheme or "").lower()
        host = (parsed.hostname or "").lower().strip(".")
    except Exception:
        return True
    if scheme not in ("http", "https") or not host:
        return True
    if host in BLOCKED_EXTERNAL_CLOUD_HOSTS:
        return True
    for blocked in BLOCKED_EXTERNAL_CLOUD_HOSTS:
        if host.endswith("." + blocked):
            return True
    for blocked_suf in _BLOCKED_CLOUD_SUFFIXES:
        if host.endswith(blocked_suf):
            return True

    # Strip IPv6 zone identifier (e.g. fe80::1%eth0) before mathematical IP parsing
    host_ip_cand = host.split("%", 1)[0]
    ip_obj: Optional[Union[ipaddress.IPv4Address, ipaddress.IPv6Address]] = None
    try:
        ip_obj = ipaddress.ip_address(host_ip_cand)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
            ip_obj = ip_obj.ipv4_mapped
        # Explicitly reject unspecified, link-local/cloud-metadata, and multicast first
        if ip_obj.is_unspecified or ip_obj.is_link_local or ip_obj.is_multicast:
            return True
        # Check loopback BEFORE is_reserved (Python's IPv6Address('::1').is_reserved is True)
        if ip_obj.is_loopback:
            return False
        if ip_obj.is_reserved:
            return True
        if isinstance(ip_obj, ipaddress.IPv4Address):
            cgnat_net = ipaddress.IPv4Network("100.64.0.0/10")
            if ip_obj in cgnat_net:
                return False
            return not ip_obj.is_private
        # IPv6: allow only ULA (fc00::/7); loopback/link-local/unspecified handled above
        ula_net = ipaddress.IPv6Network("fc00::/7")
        return ip_obj not in ula_net

    # Non-IP hostname: allow ONLY localhost, single-label internal hostnames, or explicit private suffixes
    if host == "localhost" or host == "host.docker.internal":
        return False
    if "." not in host:
        return False
    for allowed_suf in _ALLOWED_PRIVATE_HOST_SUFFIXES:
        if host.endswith(allowed_suf):
            return False
    return True


def infer_model_family(model_name: str) -> str:
    """Map a local or self-hosted model identifier to its canonical open-weight family."""
    low = str(model_name).strip().lower()
    # Handle org/model syntax from vLLM/SGLang (e.g. deepseek-ai/DeepSeek-V4)
    base = low.rsplit("/", 1)[-1]
    base_no_tag = base.split(":", 1)[0]
    for fam, prefixes in (
        ("qwen", ("qwen",)),
        ("gemma", ("gemma",)),
        ("glm", ("glm", "chatglm")),
        ("deepseek", ("deepseek",)),
        ("mistral", ("mistral", "mixtral")),
        ("kimi", ("kimi", "moonshot")),
        ("ling", ("ling",)),
        ("llama", ("llama", "meta-llama")),
        ("phi", ("phi",)),
        ("command", ("command",)),
        ("yi", ("yi-", "yi")),
    ):
        for pfx in prefixes:
            if base_no_tag.startswith(pfx) or pfx in base_no_tag:
                return fam
    tok = re.split(r"[:\-_/.]+", base_no_tag)[0]
    return tok or "unknown"


def is_model_excluded(model_name: str) -> Tuple[bool, Optional[str]]:
    """Return ``(True, reason)`` if ``model_name`` is an embedding, vision, or -coder model."""
    low = str(model_name).strip().lower()
    for sub in EXCLUDED_MODEL_SUBSTRINGS:
        if sub in low:
            return True, f"excluded_modality_or_suffix:{sub}"
    return False, None


def estimate_model_params_b(model_name: str, size_bytes: Optional[int] = None) -> Optional[float]:
    """Estimate model parameter count (billions) from name tag or quantized byte size."""
    low = str(model_name).strip().lower()
    match = _MODEL_PARAM_B_RE.search(low)
    if match is not None:
        val = _safe_float(match.group(1))
        if val is not None and val > 0.0:
            return val
    if size_bytes is not None and size_bytes > 0:
        size_gb = float(size_bytes) / (1024.0**3)
        # Q4_K_M quantization averages ~0.62-0.68 GB per billion parameters
        return round(max(0.5, size_gb / 0.65), 1)
    if "mistral:latest" in low or low == "mistral":
        return 7.0
    if "flash" in low and "glm" in low:
        return 9.0
    if "mini" in low:
        return 3.8
    return None


@dataclass(frozen=True)
class ModelSpec:
    """Single candidate model participating in the multi-family fusion panel."""

    name: str
    family: str
    backend: str  # "ollama" | "openai_compatible"
    endpoint_url: str
    params_b: Optional[float] = None
    size_gb: Optional[float] = None
    api_key: Optional[str] = None

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "backend": self.backend,
            "endpoint_url": self.endpoint_url,
            "params_b": self.params_b,
            "size_gb": self.size_gb,
        }


@dataclass
class FusionPanel:
    """Selected diverse multi-family model panel for 3-stage deliberation."""

    tier: str
    free_ram_gb: float
    free_vram_mb: float
    hard_max_params_b: float
    preferred_max_params_b: float
    proposers: List[ModelSpec] = field(default_factory=list)
    critic: Optional[ModelSpec] = None
    synthesizer: Optional[ModelSpec] = None
    rejected_models: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def distinct_families(self) -> List[str]:
        seen: List[str] = []
        for m in self.all_models:
            if m.family not in seen:
                seen.append(m.family)
        return seen

    @property
    def all_models(self) -> List[ModelSpec]:
        out: List[ModelSpec] = []
        seen_keys: Set[Tuple[str, str]] = set()
        for m in [*self.proposers, self.critic, self.synthesizer]:
            if m is None:
                continue
            key = (m.backend, m.name)
            if key not in seen_keys:
                seen_keys.add(key)
                out.append(m)
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tier": self.tier,
            "free_ram_gb": round(self.free_ram_gb, 2),
            "free_vram_mb": round(self.free_vram_mb, 1),
            "hard_max_params_b": self.hard_max_params_b,
            "preferred_max_params_b": self.preferred_max_params_b,
            "proposers": [m.to_public_dict() for m in self.proposers],
            "critic": self.critic.to_public_dict() if self.critic is not None else None,
            "synthesizer": self.synthesizer.to_public_dict() if self.synthesizer is not None else None,
            "distinct_families": self.distinct_families,
            "panel_size": len(self.all_models),
            "rejected_models": list(self.rejected_models),
        }


@dataclass
class FusionConfig:
    """Runtime configuration for ``LocalLLMFusionEngine``."""

    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    probe_timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC
    chat_timeout_sec: float = DEFAULT_CHAT_TIMEOUT_SEC
    deep_chat_timeout_sec: Optional[float] = None
    allow_ollama: bool = True
    openai_base_url: Optional[str] = None
    openai_models: Tuple[str, ...] = ()
    openai_api_key: Optional[str] = None
    workspace_root: Optional[Path] = None
    parallel: bool = False  # Default False for single-GPU VRAM swap efficiency
    max_proposers: int = 3
    temperature: float = 0.2

    def resolve_openai_backend(self) -> Tuple[Optional[str], Tuple[str, ...], Optional[str]]:
        """Resolve optional private self-hosted OpenAI-compatible backend from config/env/.env."""
        dotenv = _read_workspace_dotenv(self.workspace_root)
        url = (
            self.openai_base_url
            or os.environ.get("ACDSO_FUSION_OPENAI_URL", "").strip()
            or dotenv.get("ACDSO_FUSION_OPENAI_URL", "").strip()
            or None
        )
        raw_models = (
            ",".join(self.openai_models)
            if self.openai_models
            else (
                os.environ.get("ACDSO_FUSION_OPENAI_MODELS", "").strip()
                or dotenv.get("ACDSO_FUSION_OPENAI_MODELS", "").strip()
            )
        )
        models = tuple(m.strip() for m in raw_models.split(",") if m.strip())
        api_key = (
            self.openai_api_key
            or os.environ.get("ACDSO_FUSION_OPENAI_KEY", "").strip()
            or dotenv.get("ACDSO_FUSION_OPENAI_KEY", "").strip()
            or None
        )
        return url, models, api_key


def compute_memory_budget_params_b(
    free_ram_gb: float,
    free_vram_mb: float,
    tier: str = "fast_gpu",
) -> Tuple[float, float]:
    """Compute ``(preferred_max_params_b, hard_max_params_b)`` strictly from runtime FREE memory."""
    if free_ram_gb >= 48.0 or free_vram_mb >= 24576.0:
        hard_max = 34.0
    elif free_ram_gb >= 24.0 or free_vram_mb >= 14336.0:
        hard_max = 16.0
    elif free_ram_gb >= 12.0 or free_vram_mb >= 4608.0:
        hard_max = 10.0
    elif free_ram_gb >= 6.0 or free_vram_mb >= 2048.0:
        hard_max = 4.0
    else:
        hard_max = 2.0

    tier_norm = str(tier).strip().lower()
    if tier_norm == "deep":
        return hard_max, hard_max

    # fast_gpu tier prefers models fitting cleanly inside <= 10B GPU/workstation budget
    # (never downgrading to 1.5B-3B on >=12 GB free RAM hosts when Ollama already holds one model in VRAM)
    if free_vram_mb >= 24576.0:
        pref_max = min(hard_max, 34.0)
    elif free_vram_mb >= 14336.0:
        pref_max = min(hard_max, 16.0)
    else:
        pref_max = min(hard_max, 10.0)
    return pref_max, hard_max


def select_diverse_fusion_panel(
    candidates: Sequence[ModelSpec],
    *,
    free_ram_gb: float,
    free_vram_mb: float,
    tier: str = "fast_gpu",
    max_proposers: int = 3,
    preferred_families: Sequence[str] = (),
) -> FusionPanel:
    """Select a diverse multi-family panel (2-3 families) obeying runtime free RAM/VRAM anti-OOM limits."""
    tier_norm = "deep" if str(tier).strip().lower() == "deep" else "fast_gpu"
    pref_max, hard_max = compute_memory_budget_params_b(free_ram_gb, free_vram_mb, tier_norm)

    eligible: List[ModelSpec] = []
    rejected: List[Dict[str, Any]] = []

    # In fast_gpu mode, enforce tier ceiling so 32B models aren't dragged into CPU swap when 7B-9B fit GPU
    effective_local_cap = pref_max if tier_norm == "fast_gpu" else hard_max
    max_local_size_gb = max(1.8, free_ram_gb * 0.65)
    if tier_norm == "fast_gpu" and free_vram_mb >= 4608.0:
        vram_soft_gb = max(6.4, (free_vram_mb / 1024.0) * 1.05)
    else:
        vram_soft_gb = max_local_size_gb

    for spec in candidates:
        excluded, reason = is_model_excluded(spec.name)
        if excluded:
            rejected.append({"model": spec.name, "backend": spec.backend, "reason": reason})
            continue

        if spec.backend == "ollama":
            if spec.params_b is None and spec.size_gb is None and free_ram_gb < 12.0:
                rejected.append(
                    {
                        "model": spec.name,
                        "backend": spec.backend,
                        "reason": "oom_unknown_model_size_under_low_ram",
                    }
                )
                continue
            if spec.params_b is not None:
                if spec.params_b > hard_max:
                    rejected.append(
                        {
                            "model": spec.name,
                            "backend": spec.backend,
                            "reason": f"oom_exceeds_hard_memory_cap:{spec.params_b}b>{hard_max}b",
                        }
                    )
                    continue
                if spec.params_b > effective_local_cap:
                    rejected.append(
                        {
                            "model": spec.name,
                            "backend": spec.backend,
                            "reason": f"exceeds_tier_{tier_norm}_cap:{spec.params_b}b>{effective_local_cap}b",
                        }
                    )
                    continue
            if spec.size_gb is not None and spec.size_gb > max_local_size_gb:
                rejected.append(
                    {
                        "model": spec.name,
                        "backend": spec.backend,
                        "reason": f"oom_size_exceeds_free_ram:{spec.size_gb:.2f}gb>{max_local_size_gb:.2f}gb",
                    }
                )
                continue
        eligible.append(spec)

    # Group eligible candidates by canonical family and rank best representative per family
    by_family: Dict[str, List[ModelSpec]] = {}
    for spec in eligible:
        by_family.setdefault(spec.family, []).append(spec)

    def _model_rank(m: ModelSpec) -> Tuple[int, int, float, str]:
        p = m.params_b if m.params_b is not None else 7.0
        fits_vram = 1 if (m.backend != "ollama" or m.size_gb is None or m.size_gb <= vram_soft_gb) else 0
        # Prefer qwen2.5 over older qwen tags, gemma2/gemma4/goedel cleanly
        modern_bonus = 1 if any(k in m.name.lower() for k in ("qwen2.5", "gemma4", "gemma2", "glm4", "deepseek-r1", "goedel")) else 0
        if tier_norm == "deep":
            return (modern_bonus, fits_vram, p, m.name)
        # fast_gpu: prefer VRAM-fitting 7B-9B models first
        distance_from_sweet = -abs(p - min(pref_max, 8.0))
        return (fits_vram, modern_bonus, distance_from_sweet, m.name)

    best_per_family: Dict[str, ModelSpec] = {}
    for fam, specs in by_family.items():
        ranked = sorted(specs, key=_model_rank, reverse=True)
        best_per_family[fam] = ranked[0]

    pref_fam_tuple = tuple(str(f).strip().lower() for f in preferred_families if str(f).strip())

    def _family_order_key(fam: str) -> Tuple[int, int, int, str]:
        spec = best_per_family[fam]
        # Give configured self-hosted OpenAI-compatible families strong inclusion priority alongside Ollama
        backend_prio = 0 if spec.backend == "ollama" else 1
        if fam in pref_fam_tuple:
            return (0, pref_fam_tuple.index(fam), backend_prio, fam)
        idx = FAMILY_PRIORITY_ORDER.index(fam) if fam in FAMILY_PRIORITY_ORDER else len(FAMILY_PRIORITY_ORDER)
        return (1, idx, backend_prio, fam)

    ordered_families = sorted(best_per_family.keys(), key=_family_order_key)
    limit = max(2, min(4, int(max_proposers)))

    selected_proposers: List[ModelSpec] = []
    # Ensure at least one self-hosted openai_compatible model joins if configured & distinct
    openai_fams = [f for f in ordered_families if best_per_family[f].backend == "openai_compatible"]
    ollama_fams = [f for f in ordered_families if best_per_family[f].backend == "ollama"]

    if openai_fams and ollama_fams:
        for f in ollama_fams[: max(1, limit - 1)]:
            selected_proposers.append(best_per_family[f])
        for f in openai_fams:
            if len(selected_proposers) >= limit:
                break
            selected_proposers.append(best_per_family[f])
        # Fill any remaining slot from ollama
        for f in ollama_fams[max(1, limit - 1) :]:
            if len(selected_proposers) >= limit:
                break
            selected_proposers.append(best_per_family[f])
    else:
        for f in ordered_families[:limit]:
            selected_proposers.append(best_per_family[f])

    critic: Optional[ModelSpec] = None
    synthesizer: Optional[ModelSpec] = None
    if selected_proposers:
        synthesizer = selected_proposers[0]
        if len(selected_proposers) >= 3:
            critic = selected_proposers[2]
        elif len(selected_proposers) == 2:
            critic = selected_proposers[1]
        else:
            critic = selected_proposers[0]

    return FusionPanel(
        tier=tier_norm,
        free_ram_gb=free_ram_gb,
        free_vram_mb=free_vram_mb,
        hard_max_params_b=hard_max,
        preferred_max_params_b=pref_max,
        proposers=selected_proposers,
        critic=critic,
        synthesizer=synthesizer,
        rejected_models=rejected,
    )


def probe_ollama_detailed(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    *,
    timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """Probe local Ollama ``/api/tags`` with a strict <=400ms timeout and return model specs."""
    t0 = time.monotonic()
    effective_timeout = min(0.4, max(0.05, float(timeout_sec)))
    if is_external_cloud_url(base_url):
        return {
            "reachable": False,
            "models": [],
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": "Blocked external cloud URL under Zero External Cloud Egress policy.",
        }
    url = base_url.rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        models_out: List[Dict[str, Any]] = []
        for m in payload.get("models", []):
            if not isinstance(m, Mapping) or not m.get("name"):
                continue
            name = sanitize_clean_text(str(m["name"])).strip()
            size_raw = m.get("size")
            size_bytes = (
                int(size_raw)
                if isinstance(size_raw, (int, float)) and not isinstance(size_raw, bool) and size_raw > 0
                else None
            )
            size_gb = round(float(size_bytes) / (1024.0**3), 2) if size_bytes is not None else None
            params_b = estimate_model_params_b(name, size_bytes=size_bytes)
            models_out.append(
                {
                    "name": name,
                    "family": infer_model_family(name),
                    "params_b": params_b,
                    "size_gb": size_gb,
                }
            )
        return {
            "reachable": True,
            "models": models_out,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "reachable": False,
            "models": [],
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": sanitize_clean_text(str(exc)),
        }


def _normalize_openai_endpoint(base_url: str) -> str:
    stripped = base_url.strip().rstrip("/")
    if stripped.endswith("/chat/completions"):
        return stripped[: -len("/chat/completions")]
    if stripped.endswith("/v1"):
        return stripped
    return stripped + "/v1"


def probe_openai_compatible_backend(
    base_url: Optional[str],
    *,
    configured_models: Sequence[str] = (),
    api_key: Optional[str] = None,
    timeout_sec: float = DEFAULT_PROBE_TIMEOUT_SEC,
) -> Dict[str, Any]:
    """Probe an optional private self-hosted OpenAI-compatible endpoint (<=400ms timeout)."""
    t0 = time.monotonic()
    if not base_url:
        return {
            "configured": False,
            "reachable": False,
            "endpoint_url": None,
            "models": [],
            "elapsed_ms": 0.0,
            "error": None,
        }
    if is_external_cloud_url(base_url):
        return {
            "configured": True,
            "reachable": False,
            "endpoint_url": sanitize_clean_text(base_url),
            "models": [],
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": "Blocked external cloud LLM host under Zero External Cloud Egress policy.",
        }

    norm_ep = _normalize_openai_endpoint(base_url)
    effective_timeout = min(0.4, max(0.05, float(timeout_sec)))
    headers: Dict[str, str] = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    url = norm_ep + "/models"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        discovered: List[str] = []
        data_rows = payload.get("data") if isinstance(payload, Mapping) else None
        if isinstance(data_rows, list):
            for item in data_rows:
                if isinstance(item, Mapping) and item.get("id"):
                    discovered.append(sanitize_clean_text(str(item["id"])).strip())
        chosen_names = list(configured_models) if configured_models else discovered
        if configured_models and discovered:
            disc_set = set(discovered)
            filtered = [m for m in configured_models if m in disc_set]
            chosen_names = filtered if filtered else list(configured_models)
        models_out = [
            {
                "name": m,
                "family": infer_model_family(m),
                "params_b": estimate_model_params_b(m),
                "size_gb": None,
            }
            for m in chosen_names
            if m
        ]
        return {
            "configured": True,
            "reachable": True,
            "endpoint_url": norm_ep,
            "models": models_out,
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": None,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "configured": True,
            "reachable": False,
            "endpoint_url": norm_ep,
            "models": [],
            "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            "error": sanitize_clean_text(str(exc)),
        }


# ---------------------------------------------------------------------------
# AST Safety Validator & Sandboxed Verification for Synthesized Schema Adapters
# ---------------------------------------------------------------------------


_FORMAT_TRAVERSAL_RE = re.compile(r"\{[^}:!]*[\.\[][^{}]*\}")


def _is_allowed_adapter_module(mod_name: str) -> bool:
    """Allow only exact top-level pure-data modules or explicitly allowlisted pure submodules."""
    if mod_name == "__future__":
        return True
    parts = [p for p in mod_name.split(".") if p]
    if not parts:
        return False
    if any(p.startswith("_") for p in parts):
        return False
    if len(parts) == 1:
        return parts[0] in ALLOWED_ADAPTER_IMPORTS
    return mod_name in ALLOWED_ADAPTER_SUBMODULES


def validate_adapter_code_ast(code: str) -> Dict[str, Any]:
    """Statically validate synthesized Python adapter code via ``ast.parse`` (fail-closed)."""
    clean_code = _extract_python_code(code)
    violations: List[str] = []
    function_names: List[str] = []

    if not clean_code.strip():
        return {
            "valid": False,
            "clean_code": "",
            "function_names": [],
            "adapt_entrypoints": [],
            "violations": ["empty_adapter_code"],
        }

    try:
        tree = ast.parse(clean_code)
    except SyntaxError as exc:
        return {
            "valid": False,
            "clean_code": clean_code,
            "function_names": [],
            "adapt_entrypoints": [],
            "violations": [f"syntax_error:line_{exc.lineno}:{sanitize_clean_text(str(exc.msg))}"],
        }

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            function_names.append(node.name)
        elif isinstance(node, ast.AsyncFunctionDef):
            violations.append(f"async_function_disallowed:{node.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_adapter_module(alias.name):
                    violations.append(f"forbidden_import:{alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level != 0 or not _is_allowed_adapter_module(mod):
                violations.append(f"forbidden_import_from:{mod or '.'}")
            for alias in node.names:
                if alias.name == "*" or (mod != "__future__" and alias.name.startswith("_")):
                    violations.append(f"forbidden_import_symbol:{mod}.{alias.name}")
                elif alias.name in FORBIDDEN_ADAPTER_CALLS or alias.name in FORBIDDEN_ADAPTER_ATTR_CALLS:
                    violations.append(f"forbidden_import_symbol:{mod}.{alias.name}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_ADAPTER_CALLS or node.id in FORBIDDEN_DUNDER_ATTRS:
                violations.append(f"forbidden_identifier:{node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_DUNDER_ATTRS or node.attr.startswith("_"):
                violations.append(f"forbidden_dunder_attribute:{node.attr}")
            if node.attr in FORBIDDEN_INTROSPECTION_ATTRS:
                violations.append(f"forbidden_introspection_attribute:{node.attr}")
            if node.attr in FORBIDDEN_ADAPTER_ATTR_CALLS or node.attr in FORBIDDEN_ADAPTER_CALLS:
                violations.append(f"forbidden_attribute_access:{node.attr}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id in FORBIDDEN_ADAPTER_CALLS:
                    violations.append(f"forbidden_call:{fn.id}")
                elif fn.id == "type" and len(node.args) > 1:
                    violations.append("forbidden_dynamic_type_creation")
            elif isinstance(fn, ast.Attribute):
                if fn.attr in FORBIDDEN_ADAPTER_ATTR_CALLS or fn.attr in FORBIDDEN_ADAPTER_CALLS:
                    violations.append(f"forbidden_method_call:{fn.attr}")
                elif fn.attr == "format":
                    if isinstance(fn.value, ast.Constant) and isinstance(fn.value.value, str):
                        if _FORMAT_TRAVERSAL_RE.search(fn.value.value):
                            violations.append("forbidden_format_attribute_traversal")
                    else:
                        violations.append("forbidden_dynamic_format_call")

    adapt_fns = [fn for fn in function_names if fn.startswith("adapt_")]
    if not adapt_fns:
        violations.append("missing_required_adapt_entrypoint_function")

    # Deduplicate violations preserving order
    dedup_violations: List[str] = []
    for v in violations:
        if v not in dedup_violations:
            dedup_violations.append(v)

    return {
        "valid": len(dedup_violations) == 0,
        "clean_code": clean_code,
        "function_names": function_names,
        "adapt_entrypoints": adapt_fns,
        "violations": dedup_violations,
    }


def _build_sandbox_harness(clean_code: str, sample_rows: Sequence[Mapping[str, Any]], entrypoint: str) -> str:
    """Build an isolated Python verification harness restricting builtins & imports without leaking host builtins."""
    code_json = strict_json_dumps(clean_code)
    rows_json = strict_json_dumps(list(sample_rows))
    allowed_json = strict_json_dumps(sorted(ALLOWED_ADAPTER_IMPORTS))
    allowed_sub_json = strict_json_dumps(sorted(ALLOWED_ADAPTER_SUBMODULES))
    return (
        "def _run_isolated():\n"
        "    import builtins as _b\n"
        "    import json as _json\n"
        "    try:\n"
        "        import resource as _res\n"
        "        _res.setrlimit(_res.RLIMIT_CPU, (15, 15))\n"
        "    except Exception:\n"
        "        pass\n"
        f"    allowed_top = set({allowed_json})\n"
        f"    allowed_sub = set({allowed_sub_json})\n"
        "    _real_import = _b.__import__\n"
        "    _real_exec = _b.exec\n"
        "    _real_compile = _b.compile\n"
        "    _real_print = _b.print\n"
        "    _real_hasattr = _b.hasattr\n"
        "    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "        mod_str = str(name)\n"
        "        if level == 0 and mod_str == '__future__':\n"
        "            return _real_import(name, globals, locals, fromlist, level)\n"
        "        parts = [p for p in mod_str.split('.') if p]\n"
        "        if level != 0 or not parts or any(p.startswith('_') for p in parts):\n"
        "            raise ImportError(f'Sandbox blocked import: {mod_str}')\n"
        "        if len(parts) == 1:\n"
        "            if parts[0] not in allowed_top:\n"
        "                raise ImportError(f'Sandbox blocked import: {mod_str}')\n"
        "        elif mod_str not in allowed_sub:\n"
        "            raise ImportError(f'Sandbox blocked submodule import: {mod_str}')\n"
        "        return _real_import(name, globals, locals, fromlist, level)\n"
        "    safe_builtins = {\n"
        "        '__import__': _safe_import,\n"
        "        'abs': _b.abs, 'all': _b.all, 'any': _b.any, 'bool': _b.bool, 'dict': _b.dict, 'enumerate': _b.enumerate,\n"
        "        'filter': _b.filter, 'float': _b.float, 'frozenset': _b.frozenset, 'int': _b.int, 'isinstance': _b.isinstance,\n"
        "        'len': _b.len, 'list': _b.list, 'map': _b.map, 'max': _b.max, 'min': _b.min, 'pow': _b.pow, 'range': _b.range,\n"
        "        'repr': _b.repr, 'reversed': _b.reversed, 'round': _b.round, 'set': _b.set, 'slice': _b.slice, 'sorted': _b.sorted,\n"
        "        'str': _b.str, 'sum': _b.sum, 'tuple': _b.tuple, 'zip': _b.zip,\n"
        "        'Exception': _b.Exception, 'ValueError': _b.ValueError, 'TypeError': _b.TypeError, 'KeyError': _b.KeyError,\n"
        "        'RuntimeError': _b.RuntimeError, 'None': None, 'True': True, 'False': False,\n"
        "    }\n"
        "    del _b\n"
        "    ns = {'__builtins__': safe_builtins}\n"
        f"    src_code = {code_json}\n"
        f"    sample_rows = {rows_json}\n"
        "    _real_exec(_real_compile(src_code, '<acdso_schema_adapter>', 'exec'), ns, ns)\n"
        f"    fn = ns[{strict_json_dumps(entrypoint)}]\n"
        "    out = fn(sample_rows)\n"
        "    if _real_hasattr(out, 'to_dict'):\n"
        "        out_serial = out.to_dict(orient='records')\n"
        "    else:\n"
        "        out_serial = out\n"
        "    row_cnt = len(out_serial) if _real_hasattr(out_serial, '__len__') else 1\n"
        "    sample_out = out_serial[:5] if isinstance(out_serial, list) else out_serial\n"
        "    _real_print(_json.dumps({'ok': True, 'row_count': row_cnt, 'sample_output': sample_out}, allow_nan=False))\n"
        "_run_isolated()\n"
    )


_DOCKER_UNAVAILABLE_MARKERS: Tuple[str, ...] = (
    "cannot connect to the docker daemon",
    "error during connect",
    "pipe/docker_engine",
    "dockerdesktoplinuxengine",
    "unable to find image",
    "no such image",
    "pull access denied",
    "executable file not found",
    "is the docker daemon running",
)


def verify_adapter_sandboxed(
    code: str,
    *,
    sample_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    target_contract: str = "tabular",
    use_docker: bool = False,
    timeout_sec: float = 10.0,
) -> Dict[str, Any]:
    """Verify an AST-validated schema adapter against sample rows in an isolated sandbox."""
    ast_check = validate_adapter_code_ast(code)
    if not ast_check["valid"]:
        return {
            "sandbox_verified": False,
            "sandbox_backend": "rejected_ast",
            "target_contract": target_contract,
            "ast_valid": False,
            "safety_violations": ast_check["violations"],
            "sandbox_output": None,
            "error": "Adapter failed AST safety validation; sandbox execution refused.",
            "approval_status": "REJECTED_UNSAFE_AST",
        }

    entrypoint = str(ast_check["adapt_entrypoints"][0])
    rows = list(sample_rows) if sample_rows else [{"_sample": 1.0}]
    harness = _build_sandbox_harness(str(ast_check["clean_code"]), rows, entrypoint)
    eff_timeout = max(2.0, min(30.0, float(timeout_sec)))

    docker_fallback_reason: Optional[str] = None
    if use_docker:
        docker_bin = shutil.which("docker")
        if docker_bin is not None:
            try:
                proc = subprocess.run(
                    [
                        docker_bin,
                        "run",
                        "--rm",
                        "--network=none",
                        "--memory=512m",
                        "--cpus=1",
                        "--pids-limit=64",
                        "--read-only",
                        "-i",
                        "python:3.11-slim",
                        "python",
                        "-I",
                        "-",
                    ],
                    input=harness,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=eff_timeout,
                    creationflags=no_window_creationflags(),
                )
                if proc.returncode == 0:
                    parsed = json.loads(proc.stdout.strip().splitlines()[-1])
                    return {
                        "sandbox_verified": bool(parsed.get("ok")),
                        "sandbox_backend": "docker",
                        "target_contract": target_contract,
                        "ast_valid": True,
                        "safety_violations": [],
                        "sandbox_output": parsed,
                        "error": None,
                        "approval_status": "PENDING_HUMAN_REVIEW",
                    }
                combined_err = sanitize_clean_text((proc.stderr or proc.stdout or f"exit {proc.returncode}")[-500:])
                low_err = combined_err.lower()
                if any(marker in low_err for marker in _DOCKER_UNAVAILABLE_MARKERS):
                    docker_fallback_reason = combined_err[:300]
                else:
                    # Fail closed: container ran and adapter failed/OOM'd; NEVER re-run untrusted code on host
                    return {
                        "sandbox_verified": False,
                        "sandbox_backend": "docker",
                        "target_contract": target_contract,
                        "ast_valid": True,
                        "safety_violations": [],
                        "sandbox_output": None,
                        "error": combined_err,
                        "approval_status": "PENDING_HUMAN_REVIEW",
                    }
            except subprocess.TimeoutExpired:
                # Fail closed: container execution timed out; NEVER re-run untrusted code on host
                return {
                    "sandbox_verified": False,
                    "sandbox_backend": "docker",
                    "target_contract": target_contract,
                    "ast_valid": True,
                    "safety_violations": [],
                    "sandbox_output": None,
                    "error": f"Docker sandbox execution timed out after {eff_timeout:.1f}s.",
                    "approval_status": "PENDING_HUMAN_REVIEW",
                }
            except Exception as exc:  # noqa: BLE001
                docker_fallback_reason = sanitize_clean_text(str(exc))
        else:
            docker_fallback_reason = "docker_cli_not_found"

    # Isolated Python subprocess fallback (python -I, clean minimal environment, temp cwd)
    minimal_env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    for safe_key in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "HOME"):
        val = os.environ.get(safe_key)
        if val:
            minimal_env[safe_key] = val

    with tempfile.TemporaryDirectory(prefix="acdso_adapter_sbx_") as tmp_dir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-"],
                input=harness,
                cwd=tmp_dir,
                env=minimal_env,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=eff_timeout,
                creationflags=no_window_creationflags(),
            )
        except subprocess.TimeoutExpired:
            return {
                "sandbox_verified": False,
                "sandbox_backend": "python_isolated",
                "target_contract": target_contract,
                "ast_valid": True,
                "safety_violations": [],
                "sandbox_output": None,
                "docker_fallback_reason": docker_fallback_reason,
                "error": f"Sandbox execution timed out after {eff_timeout:.1f}s.",
                "approval_status": "PENDING_HUMAN_REVIEW",
            }

    if proc.returncode != 0:
        err_msg = sanitize_clean_text((proc.stderr or proc.stdout or f"exit {proc.returncode}")[-500:])
        return {
            "sandbox_verified": False,
            "sandbox_backend": "python_isolated",
            "target_contract": target_contract,
            "ast_valid": True,
            "safety_violations": [],
            "sandbox_output": None,
            "docker_fallback_reason": docker_fallback_reason,
            "error": err_msg,
            "approval_status": "PENDING_HUMAN_REVIEW",
        }

    try:
        last_line = proc.stdout.strip().splitlines()[-1]
        parsed_out = json.loads(last_line)
    except Exception as exc:  # noqa: BLE001
        return {
            "sandbox_verified": False,
            "sandbox_backend": "python_isolated",
            "target_contract": target_contract,
            "ast_valid": True,
            "safety_violations": [],
            "sandbox_output": sanitize_clean_text(proc.stdout[-400:]),
            "docker_fallback_reason": docker_fallback_reason,
            "error": f"Invalid sandbox JSON output: {exc}",
            "approval_status": "PENDING_HUMAN_REVIEW",
        }

    return {
        "sandbox_verified": bool(parsed_out.get("ok")),
        "sandbox_backend": "python_isolated",
        "target_contract": target_contract,
        "ast_valid": True,
        "safety_violations": [],
        "sandbox_output": parsed_out,
        "docker_fallback_reason": docker_fallback_reason,
        "error": None,
        "approval_status": "PENDING_HUMAN_REVIEW",
    }


# ---------------------------------------------------------------------------
# Numeric Grounding Audit & Agreement Metrics
# ---------------------------------------------------------------------------


def _collect_source_numbers(obj: Any, acc: Set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        fval = float(obj)
        if math.isfinite(fval):
            acc.add(fval)
            acc.add(abs(fval))
        return
    if isinstance(obj, str):
        for m in _NUMBER_RE.finditer(obj):
            fv = _safe_float(m.group(0))
            if fv is not None:
                acc.add(fv)
                acc.add(abs(fv))
        return
    if isinstance(obj, Mapping):
        for v in obj.values():
            _collect_source_numbers(v, acc)
        return
    if isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_source_numbers(item, acc)


_STRUCTURAL_LABEL_RE = re.compile(
    r"\b(?:slide|slides|gate|gates|stage|stages|target|targets|phase|tier|step)\s+\d+(?:\s*[-–]\s*\d+)?\b"
    r"|\b\d+[- ]slide\b|\b24/7\b|\(\d+\)",
    re.IGNORECASE,
)


def audit_slide_numeric_grounding(
    slides: Sequence[Mapping[str, Any]],
    source_evidence: Mapping[str, Any],
) -> Dict[str, Any]:
    """Verify every quantitative number cited in slides against ``source_evidence``."""
    source_nums: Set[float] = set()
    _collect_source_numbers(source_evidence, source_nums)

    verified: List[float] = []
    ungrounded: List[Dict[str, Any]] = []

    def _matches_source(val: float, context_after: str) -> bool:
        aval = abs(val)
        ctx = context_after.lower()
        allowed_scales: List[float] = []
        if "%" in ctx[:6] or "percent" in ctx[:14]:
            allowed_scales.append(1e2)
        if "ppm" in ctx[:10]:
            allowed_scales.append(1e6)
        if re.match(r"^\s*(?:mev|kev|ms|mm|khz)\b", ctx):
            allowed_scales.append(1e3)
        if re.match(r"^\s*(?:gev|km|mhz)\b", ctx):
            allowed_scales.append(1e-3)

        for s in source_nums:
            asrc = abs(s)
            if asrc == 0.0 and aval == 0.0:
                return True
            # Direct match within 1.5% relative tolerance or 1e-6 absolute
            if abs(aval - asrc) <= max(1e-6, 0.015 * max(aval, asrc)):
                return True
            # Unit-conditioned scaling only when matching unit token follows the cited number
            for scale in allowed_scales:
                scaled = asrc * scale
                if abs(aval - scaled) <= max(1e-6, 0.015 * max(aval, scaled)):
                    return True
        return False

    for slide in slides:
        snum = int(slide.get("slide_number") or 0)
        parts: List[str] = [
            str(slide.get("title") or ""),
            str(slide.get("key_takeaway") or ""),
            str(slide.get("speaker_notes") or ""),
        ]
        bullets = slide.get("bullets")
        if isinstance(bullets, list):
            parts.extend(str(b) for b in bullets)
        blob = _URL_RE.sub(" ", " ".join(parts))
        blob = _STRUCTURAL_LABEL_RE.sub(" ", blob)
        for m in _NUMBER_RE.finditer(blob):
            fv = _safe_float(m.group(0))
            if fv is None:
                continue
            ctx_after = blob[m.end() : m.end() + 18]
            if _matches_source(fv, ctx_after):
                verified.append(fv)
            else:
                ungrounded.append({"slide_number": snum, "value": fv, "token": m.group(0)})

    total_checked = len(verified) + len(ungrounded)
    ratio = 1.0 if total_checked == 0 else round(float(len(verified)) / float(total_checked), 4)
    return {
        "verified_number_count": len(verified),
        "ungrounded_number_count": len(ungrounded),
        "grounding_ratio": ratio,
        "ungrounded_numbers": ungrounded[:30],
    }


def _compute_proposal_agreement_score(
    proposals: Sequence[Mapping[str, Any]],
    critic_parsed: Optional[Mapping[str, Any]],
) -> float:
    """Compute a deterministic [0, 1] consensus score across Stage 1 proposals + Stage 2 critic."""
    ok_props = [p for p in proposals if p.get("ok") and p.get("raw_text")]
    if not ok_props:
        return 0.0
    if len(ok_props) == 1:
        base_sim = 0.75
    else:
        token_sets: List[Set[str]] = []
        for p in ok_props:
            txt = str(p.get("raw_text") or "").lower()
            token_sets.append(set(_TOKEN_RE.findall(txt)))
        sims: List[float] = []
        for i in range(len(token_sets)):
            for j in range(i + 1, len(token_sets)):
                union = token_sets[i] | token_sets[j]
                if not union:
                    sims.append(1.0)
                else:
                    sims.append(float(len(token_sets[i] & token_sets[j])) / float(len(union)))
        # Jaccard on technical prose naturally centers ~0.25-0.65; map smoothly into [0.35, 1.0]
        raw_j = sum(sims) / float(len(sims)) if sims else 0.5
        base_sim = min(1.0, 0.35 + raw_j * 1.1)

    if isinstance(critic_parsed, Mapping):
        c_conf = _safe_float(critic_parsed.get("confidence"))
        disagreements = critic_parsed.get("disagreements")
        n_dis = len(disagreements) if isinstance(disagreements, list) else 0
        num_issues = critic_parsed.get("numeric_issues")
        n_num = len(num_issues) if isinstance(num_issues, list) else 0
        if c_conf is not None and 0.0 <= c_conf <= 1.0:
            base_sim = 0.6 * base_sim + 0.4 * c_conf
        base_sim -= min(0.35, 0.06 * n_dis + 0.08 * n_num)

    return round(max(0.0, min(1.0, base_sim)), 4)


# ---------------------------------------------------------------------------
# LocalLLMFusionEngine: 3-Stage Multi-Model Consensus Engine
# ---------------------------------------------------------------------------


class LocalLLMFusionEngine:
    """Multi-family open-weight local LLM fusion engine (Proposers -> Critic -> Synthesizer)."""

    def __init__(
        self,
        config: Optional[FusionConfig] = None,
        *,
        memory_measurer: Optional[Callable[[], Tuple[float, float]]] = None,
    ) -> None:
        self.config: FusionConfig = config or FusionConfig()
        self._measure_memory: Callable[[], Tuple[float, float]] = (
            memory_measurer if memory_measurer is not None else measure_runtime_free_memory
        )

    def probe_status(
        self,
        *,
        tier: str = "fast_gpu",
        preferred_families: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Probe live Ollama + optional self-hosted OpenAI backends (400ms timeout) & select panel."""
        free_ram_gb, free_vram_mb = self._measure_memory()
        candidates: List[ModelSpec] = []

        ollama_probe: Dict[str, Any]
        if self.config.allow_ollama:
            ollama_probe = probe_ollama_detailed(
                self.config.ollama_base_url,
                timeout_sec=self.config.probe_timeout_sec,
            )
            if ollama_probe["reachable"]:
                for m in ollama_probe["models"]:
                    candidates.append(
                        ModelSpec(
                            name=str(m["name"]),
                            family=str(m["family"]),
                            backend="ollama",
                            endpoint_url=self.config.ollama_base_url.rstrip("/"),
                            params_b=_safe_float(m.get("params_b")),
                            size_gb=_safe_float(m.get("size_gb")),
                        )
                    )
        else:
            ollama_probe = {"reachable": False, "models": [], "elapsed_ms": 0.0, "error": "disabled_by_config"}

        oai_url, oai_models, oai_key = self.config.resolve_openai_backend()
        openai_probe = probe_openai_compatible_backend(
            oai_url,
            configured_models=oai_models,
            api_key=oai_key,
            timeout_sec=self.config.probe_timeout_sec,
        )
        if openai_probe["reachable"] and openai_probe.get("endpoint_url"):
            for m in openai_probe["models"]:
                candidates.append(
                    ModelSpec(
                        name=str(m["name"]),
                        family=str(m["family"]),
                        backend="openai_compatible",
                        endpoint_url=str(openai_probe["endpoint_url"]),
                        params_b=_safe_float(m.get("params_b")),
                        size_gb=None,
                        api_key=oai_key,
                    )
                )

        panel = select_diverse_fusion_panel(
            candidates,
            free_ram_gb=free_ram_gb,
            free_vram_mb=free_vram_mb,
            tier=tier,
            max_proposers=self.config.max_proposers,
            preferred_families=preferred_families,
        )
        ready = len(panel.proposers) > 0
        return {
            "timestamp_utc": utc_now_iso(),
            "ready": ready,
            "multi_family_fusion_ready": len(panel.distinct_families) >= 2,
            "tier": panel.tier,
            "free_ram_gb": round(free_ram_gb, 2),
            "free_vram_mb": round(free_vram_mb, 1),
            "ollama": ollama_probe,
            "openai_compatible": openai_probe,
            "panel": panel.to_dict(),
            "_panel_obj": panel,
        }

    def get_status(
        self,
        *,
        tier: str = "fast_gpu",
        preferred_families: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Return JSON-safe live status of local Ollama, optional self-hosted backend, and fusion panel."""
        raw = self.probe_status(tier=tier, preferred_families=preferred_families)
        return {k: v for k, v in raw.items() if not k.startswith("_")}

    def _effective_chat_timeout(self, spec: ModelSpec, tier: str) -> float:
        base = max(1.0, float(self.config.chat_timeout_sec))
        is_large = str(tier).strip().lower() == "deep" or (spec.params_b is not None and spec.params_b > 12.0)
        if not is_large:
            return base
        if self.config.deep_chat_timeout_sec is not None:
            return max(1.0, float(self.config.deep_chat_timeout_sec))
        if abs(base - DEFAULT_CHAT_TIMEOUT_SEC) < 1e-9:
            return DEFAULT_DEEP_CHAT_TIMEOUT_SEC
        return base

    def _call_chat_model(
        self,
        spec: ModelSpec,
        system_prompt: str,
        user_prompt: str,
        *,
        expect_json: bool = True,
        tier: str = "fast_gpu",
        num_predict: int = 2048,
    ) -> Dict[str, Any]:
        t0 = time.monotonic()
        timeout_s = self._effective_chat_timeout(spec, tier)
        if is_external_cloud_url(spec.endpoint_url):
            return {
                "ok": False,
                "model": spec.name,
                "family": spec.family,
                "backend": spec.backend,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "raw_text": "",
                "parsed_json": None,
                "error": "Blocked external cloud URL under Zero External Cloud Egress policy.",
            }
        try:
            if spec.backend == "ollama":
                url = spec.endpoint_url.rstrip("/") + "/api/chat"
                payload: Dict[str, Any] = {
                    "model": spec.name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": float(self.config.temperature),
                        "num_predict": max(256, int(num_predict)),
                    },
                }
                if expect_json:
                    payload["format"] = "json"
                headers = {"Content-Type": "application/json", "Accept": "application/json"}
                req = urllib.request.Request(
                    url,
                    data=strict_json_dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                msg = data.get("message") if isinstance(data, Mapping) else {}
                raw_text = str(msg.get("content") or "") if isinstance(msg, Mapping) else ""
            elif spec.backend == "openai_compatible":
                url = spec.endpoint_url.rstrip("/") + "/chat/completions"
                payload = {
                    "model": spec.name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": float(self.config.temperature),
                }
                headers = {"Content-Type": "application/json", "Accept": "application/json"}
                if spec.api_key:
                    headers["Authorization"] = f"Bearer {spec.api_key}"
                req = urllib.request.Request(
                    url,
                    data=strict_json_dumps(payload).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                choices = data.get("choices") if isinstance(data, Mapping) else []
                raw_text = ""
                if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
                    cmsg = choices[0].get("message")
                    if isinstance(cmsg, Mapping):
                        raw_text = str(cmsg.get("content") or "")
            else:
                raise ValueError(f"Unsupported backend: {spec.backend}")

            cleaned = strip_meta_commentary(raw_text)
            parsed = _extract_json_object(cleaned) if expect_json else None
            return {
                "ok": bool(cleaned),
                "model": spec.name,
                "family": spec.family,
                "backend": spec.backend,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "raw_text": cleaned,
                "parsed_json": parsed,
                "error": None if cleaned else "empty_response",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "ok": False,
                "model": spec.name,
                "family": spec.family,
                "backend": spec.backend,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 2),
                "raw_text": "",
                "parsed_json": None,
                "error": sanitize_clean_text(str(exc)),
            }

    def _run_3stage_deliberation(
        self,
        *,
        task_name: str,
        system_prompt: str,
        user_prompt: str,
        evidence_summary: str,
        output_schema_hint: str,
        tier: str,
        fallback_fn: Callable[[], Dict[str, Any]],
        requires_human_review: bool = False,
        review_reason: str = "",
        preferred_families: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Execute Stage 1 (Proposers) -> Stage 2 (Critic) -> Stage 3 (Synthesizer) with offline fallback."""
        status = self.probe_status(tier=tier, preferred_families=preferred_families)
        panel: FusionPanel = status["_panel_obj"]
        mem_telemetry = {
            "free_ram_gb": status["free_ram_gb"],
            "free_vram_mb": status["free_vram_mb"],
            "tier": panel.tier,
        }

        if not panel.proposers:
            fallback_result = fallback_fn()
            return {
                "task": task_name,
                "backend": "deterministic_fallback",
                "participating_models": [],
                "participating_families": [],
                "agreement_score": 1.0,
                "agreements": ["Deterministic domain heuristic executed (no local LLM backend reachable)."],
                "disagreements": [],
                "latencies_ms": {},
                "memory_telemetry": mem_telemetry,
                "panel": panel.to_dict(),
                "stages": {"proposers": [], "critic": None, "synthesizer": None},
                "result": fallback_result,
                "human_oversight": {
                    "overrides_gates": False,
                    "overrides_blinding": False,
                    "requires_human_review": bool(requires_human_review),
                    "review_reason": review_reason,
                },
                "timestamp_utc": utc_now_iso(),
            }

        # Stage 1: Independent proposals across distinct open-weight families
        stage_num_predict = 4096 if task_name == "draft_plain_language_slides" else 2048
        proposer_outputs: List[Dict[str, Any]] = []
        if self.config.parallel and len(panel.proposers) > 1:
            with ThreadPoolExecutor(max_workers=min(3, len(panel.proposers))) as pool:
                futs = [
                    pool.submit(
                        self._call_chat_model,
                        spec,
                        system_prompt,
                        user_prompt,
                        expect_json=True,
                        tier=panel.tier,
                        num_predict=stage_num_predict,
                    )
                    for spec in panel.proposers
                ]
                for fut in as_completed(futs):
                    proposer_outputs.append(fut.result())
            # Preserve deterministic proposer panel ordering
            order_map = {(s.backend, s.name): idx for idx, s in enumerate(panel.proposers)}
            proposer_outputs.sort(key=lambda r: order_map.get((str(r["backend"]), str(r["model"])), 999))
        else:
            for spec in panel.proposers:
                proposer_outputs.append(
                    self._call_chat_model(
                        spec,
                        system_prompt,
                        user_prompt,
                        expect_json=True,
                        tier=panel.tier,
                        num_predict=stage_num_predict,
                    )
                )

        ok_proposers = [p for p in proposer_outputs if p["ok"]]
        if not ok_proposers:
            fallback_result = fallback_fn()
            return {
                "task": task_name,
                "backend": "deterministic_fallback",
                "participating_models": [],
                "participating_families": [],
                "agreement_score": 1.0,
                "agreements": ["Deterministic fallback used after all local model chat calls failed."],
                "disagreements": [f"{p['model']}: {p['error']}" for p in proposer_outputs if p.get("error")],
                "latencies_ms": {f"proposer:{p['model']}": p["latency_ms"] for p in proposer_outputs},
                "memory_telemetry": mem_telemetry,
                "panel": panel.to_dict(),
                "stages": {"proposers": proposer_outputs, "critic": None, "synthesizer": None},
                "result": fallback_result,
                "human_oversight": {
                    "overrides_gates": False,
                    "overrides_blinding": False,
                    "requires_human_review": bool(requires_human_review),
                    "review_reason": review_reason,
                },
                "timestamp_utc": utc_now_iso(),
            }

        # Stage 2: Adversarial Critic pass from a distinct model family
        critic_spec = panel.critic or panel.proposers[-1]
        critic_system = (
            "You are an adversarial scientific referee auditing proposals from multiple models. "
            "Verify physics rigor, conservation laws, detector systematics, and numeric grounding "
            "strictly against the provided source evidence. Never invent numbers. "
            "Return ONLY a strict JSON object with keys: agreements (list[str]), disagreements (list[str]), "
            "numeric_issues (list[str]), physics_risks (list[str]), critic_verdict "
            "('approve'|'revise'|'flag_human_review'), confidence (0.0-1.0), revision_instructions (str)."
        )
        proposals_digest = strict_json_dumps(
            [
                {
                    "model": p["model"],
                    "family": p["family"],
                    "proposal": p["parsed_json"] if p["parsed_json"] is not None else p["raw_text"][:2000],
                }
                for p in ok_proposers
            ]
        )
        critic_user = (
            f"Task: {task_name}\n"
            f"Source Evidence:\n{evidence_summary[:5000]}\n\n"
            f"Independent Proposals:\n{proposals_digest[:6000]}\n\n"
            "Identify agreements, disagreements, unsupported numbers, and edge cases."
        )
        critic_out = self._call_chat_model(
            critic_spec,
            critic_system,
            critic_user,
            expect_json=True,
            tier=panel.tier,
            num_predict=2048,
        )
        critic_parsed = critic_out.get("parsed_json") if isinstance(critic_out.get("parsed_json"), Mapping) else None

        # Stage 3: Consensus Synthesizer merging proposals + critic audit
        synth_spec = panel.synthesizer or panel.proposers[0]
        synth_system = (
            "You are the Consensus Synthesizer for the ACDSO scientific discovery swarm. "
            "Merge the verified agreements from the independent proposals while addressing EVERY "
            "objection raised by the adversarial critic. Strip all meta-commentary. "
            "NEVER override ACDSO Gates 0-2 or blinding locks. Return ONLY strict JSON matching the schema."
        )
        synth_user = (
            f"Task: {task_name}\n"
            f"Required JSON Schema:\n{output_schema_hint}\n\n"
            f"Source Evidence:\n{evidence_summary[:4000]}\n\n"
            f"Stage 1 Proposals:\n{proposals_digest[:5000]}\n\n"
            f"Stage 2 Critic Audit:\n{strict_json_dumps(critic_parsed if critic_parsed is not None else critic_out.get('raw_text', ''))[:2500]}\n\n"
            "Produce the final strict JSON object."
        )
        synth_out = self._call_chat_model(
            synth_spec,
            synth_system,
            synth_user,
            expect_json=True,
            tier=panel.tier,
            num_predict=stage_num_predict,
        )

        # Pick best parsed JSON result (Stage 3 -> best Stage 1 -> deterministic fallback)
        merged_result: Dict[str, Any]
        if isinstance(synth_out.get("parsed_json"), dict):
            merged_result = dict(synth_out["parsed_json"])
        else:
            valid_prop_jsons = [p["parsed_json"] for p in ok_proposers if isinstance(p.get("parsed_json"), dict)]
            merged_result = dict(valid_prop_jsons[0]) if valid_prop_jsons else fallback_fn()

        # Collect telemetry & participating models/families
        participating_models: List[str] = []
        participating_families: List[str] = []
        backends_used: Set[str] = set()
        latencies_ms: Dict[str, float] = {}

        for stage_label, rec in [
            *[(f"proposer:{p['model']}", p) for p in proposer_outputs],
            (f"critic:{critic_out['model']}", critic_out),
            (f"synthesizer:{synth_out['model']}", synth_out),
        ]:
            latencies_ms[stage_label] = float(rec["latency_ms"])
            if rec.get("ok"):
                mname = str(rec["model"])
                mfam = str(rec["family"])
                backends_used.add(str(rec["backend"]))
                if mname not in participating_models:
                    participating_models.append(mname)
                if mfam not in participating_families:
                    participating_families.append(mfam)

        if "ollama" in backends_used and "openai_compatible" in backends_used:
            backend_label = "hybrid_open_weight_fusion"
        elif backends_used == {"openai_compatible"}:
            backend_label = "self_hosted_openai_fusion"
        else:
            backend_label = "ollama_multi_model_fusion"

        agreements = (
            [sanitize_clean_text(str(a)) for a in critic_parsed.get("agreements", []) if str(a).strip()]
            if isinstance(critic_parsed, Mapping) and isinstance(critic_parsed.get("agreements"), list)
            else [f"Consensus synthesized across {len(participating_models)} models ({', '.join(participating_families)})."]
        )
        disagreements = (
            [sanitize_clean_text(str(d)) for d in critic_parsed.get("disagreements", []) if str(d).strip()]
            if isinstance(critic_parsed, Mapping) and isinstance(critic_parsed.get("disagreements"), list)
            else []
        )
        critic_verdict = (
            str(critic_parsed.get("critic_verdict") or "")
            if isinstance(critic_parsed, Mapping)
            else ""
        )
        human_needed = bool(
            requires_human_review
            or critic_verdict.lower() == "flag_human_review"
            or len(disagreements) > 0
        )
        agreement_score = _compute_proposal_agreement_score(proposer_outputs, critic_parsed)

        return {
            "task": task_name,
            "backend": backend_label,
            "participating_models": participating_models,
            "participating_families": participating_families,
            "agreement_score": agreement_score,
            "agreements": agreements,
            "disagreements": disagreements,
            "latencies_ms": latencies_ms,
            "memory_telemetry": mem_telemetry,
            "panel": panel.to_dict(),
            "stages": {
                "proposers": [
                    {
                        "model": p["model"],
                        "family": p["family"],
                        "backend": p["backend"],
                        "ok": p["ok"],
                        "latency_ms": p["latency_ms"],
                        "error": p["error"],
                    }
                    for p in proposer_outputs
                ],
                "critic": {
                    "model": critic_out["model"],
                    "family": critic_out["family"],
                    "backend": critic_out["backend"],
                    "ok": critic_out["ok"],
                    "latency_ms": critic_out["latency_ms"],
                    "verdict": critic_verdict or "unknown",
                    "numeric_issues": (
                        list(critic_parsed.get("numeric_issues", []))
                        if isinstance(critic_parsed, Mapping) and isinstance(critic_parsed.get("numeric_issues"), list)
                        else []
                    ),
                    "physics_risks": (
                        list(critic_parsed.get("physics_risks", []))
                        if isinstance(critic_parsed, Mapping) and isinstance(critic_parsed.get("physics_risks"), list)
                        else []
                    ),
                },
                "synthesizer": {
                    "model": synth_out["model"],
                    "family": synth_out["family"],
                    "backend": synth_out["backend"],
                    "ok": synth_out["ok"],
                    "latency_ms": synth_out["latency_ms"],
                },
            },
            "result": merged_result,
            "human_oversight": {
                "overrides_gates": False,
                "overrides_blinding": False,
                "requires_human_review": human_needed,
                "review_reason": review_reason
                or ("Multi-model critic flagged disagreements or human review." if human_needed else ""),
            },
            "timestamp_utc": utc_now_iso(),
        }

    # ------------------------------------------------------------------
    # Task 1: Deciding Which Scientific Question to Ask Next
    # ------------------------------------------------------------------

    def propose_next_scientific_questions(
        self,
        blackboard_snapshot: Mapping[str, Any],
        recent_papers: Sequence[Mapping[str, Any]] = (),
        *,
        domain: str = "both",
        tier: str = "fast_gpu",
        max_questions: int = 5,
    ) -> Dict[str, Any]:
        """Propose prioritized next scientific questions & safe swarm directives from blackboard state."""
        dom = str(domain).strip().lower()
        n_q = max(1, min(10, int(max_questions)))

        astro = blackboard_snapshot.get("astro_summary", {})
        minerva = blackboard_snapshot.get("minerva_summary", {})
        astro_audited = int(astro.get("candidates_audited", 0) or 0) if isinstance(astro, Mapping) else 0
        astro_promoted = int(astro.get("candidates_promoted", 0) or 0) if isinstance(astro, Mapping) else 0
        astro_novel = int(astro.get("novel_promoted", 0) or 0) if isinstance(astro, Mapping) else 0
        next_tess_sector = int(astro.get("next_tess_sector", 1) or 1) if isinstance(astro, Mapping) else 1
        minerva_pot_data = float(minerva.get("total_pot_data", 0.0) or 0.0) if isinstance(minerva, Mapping) else 0.0
        minerva_pot_mc = float(minerva.get("total_pot_mc", 0.0) or 0.0) if isinstance(minerva, Mapping) else 0.0
        minerva_events = int(minerva.get("events_selected_total", 0) or 0) if isinstance(minerva, Mapping) else 0
        minerva_ms_count = (
            len(minerva.get("recent_milestones", []))
            if isinstance(minerva, Mapping) and isinstance(minerva.get("recent_milestones"), list)
            else 0
        )

        compact_evidence: Dict[str, Any] = {
            "domain": dom,
            "astro_summary": {
                "candidates_audited": astro_audited,
                "candidates_promoted": astro_promoted,
                "novel_promoted": astro_novel,
                "next_tess_sector": next_tess_sector,
            },
            "minerva_summary": {
                "total_pot_data": minerva_pot_data,
                "total_pot_mc": minerva_pot_mc,
                "events_selected_total": minerva_events,
                "recent_milestones_count": minerva_ms_count,
            },
            "recent_papers": [
                {
                    "arxiv_id": p.get("arxiv_id"),
                    "title": p.get("title"),
                    "track": p.get("relevance_track"),
                }
                for p in list(recent_papers)[:8]
            ],
        }

        def _fallback() -> Dict[str, Any]:
            questions: List[Dict[str, Any]] = []
            if dom in ("both", "minerva", "all"):
                questions.append(
                    {
                        "rank": len(questions) + 1,
                        "domain": "minerva",
                        "question": (
                            "Does proton-multiplicity migration in the higher-resonance window "
                            "(1.4 <= W_exp < 1.8 GeV) remain stable across Wiener-SVD (+A_C) and "
                            "D'Agostini unfolding as Playlist 1A-1B MC statistics accumulate?"
                        ),
                        "rationale": (
                            f"Current MC POT={minerva_pot_mc:.3e}, DATA POT={minerva_pot_data:.3e}; checking W-window "
                            "closure while blinded protects Gate 2 before any data unblinding."
                        ),
                        "falsifiable_check": "Run split-half closure & alternate FSI reweight chi2/ndf < 1.5.",
                        "recommended_directive": {
                            "target_agent": "minerva_physicist",
                            "directive": "analyze_milestone",
                            "payload": {"playlist": "minervame1A", "focus": "w_window_1p4_1p8_closure"},
                        },
                    }
                )
                questions.append(
                    {
                        "rank": len(questions) + 1,
                        "domain": "minerva",
                        "question": (
                            "Are passive nuclear Targets 1-5 (Fe, Pb, C) plastic-sideband subtraction "
                            "scale factors consistent between upstream and downstream CH scintillator planes?"
                        ),
                        "rationale": "Nuclear-target bleed-through systematics dominate A-dependence ratios.",
                        "falsifiable_check": "Compare US vs DS plastic sideband normalization across Targets 1-5.",
                        "recommended_directive": {
                            "target_agent": "minerva_harvester",
                            "directive": "queue_playlist",
                            "payload": {"playlist": "minervame1B", "stream_type": "MC", "max_subruns": 10},
                        },
                    }
                )
            if dom in ("both", "astro", "all"):
                questions.append(
                    {
                        "rank": len(questions) + 1,
                        "domain": "astro",
                        "question": (
                            f"Which bright (Tmag < 12.5) M- and K-dwarf targets in TESS Sector {next_tess_sector} "
                            "exhibit multi-transit signals passing Gate 0-2 odd/even and centroid vetting?"
                        ),
                        "rationale": (
                            f"Audited {astro_audited} candidates so far; prioritizing bright red/orange dwarfs "
                            "maximizes transit depth SNR and suppresses blended eclipsing binaries."
                        ),
                        "falsifiable_check": "Require SNR >= 7.1, SDE >= 6.5, odd/even < 3 sigma, centroid < 3 sigma.",
                        "recommended_directive": {
                            "target_agent": "astro_hunter",
                            "directive": "focus_sector",
                            "payload": {"sector": next_tess_sector, "tmag_max": 12.5},
                        },
                    }
                )
            return {
                "domain": dom,
                "questions": questions[:n_q],
                "plain_language_briefing": (
                    "Prioritizing blinded MINERvA 1.4-1.8 GeV higher-resonance unfolding closure, "
                    "passive nuclear target sideband verification, and bright TESS multi-transit vetting."
                ),
            }

        schema_hint = (
            '{"domain": str, "questions": [{"rank": int, "domain": "minerva"|"astro", '
            '"question": str, "rationale": str, "falsifiable_check": str, '
            '"recommended_directive": {"target_agent": str, "directive": str, "payload": dict}}], '
            '"plain_language_briefing": str}'
        )
        system_prompt = (
            "You are a senior experimental physicist & exoplanet astrophysicist advising the ACDSO 24/7 swarm. "
            "Propose high-leverage, falsifiable next scientific questions grounded strictly in the provided "
            "blackboard state and arXiv papers. NEVER suggest overriding ACDSO Gates 0-2 or unblinding prematurely. "
            "Return ONLY strict JSON."
        )
        user_prompt = (
            f"Domain focus: {dom}. Propose up to {n_q} prioritized next scientific questions and safe directives.\n"
            f"Blackboard & Literature Telemetry:\n{strict_json_dumps(compact_evidence, indent=2)}\n\n"
            f"Required JSON schema:\n{schema_hint}"
        )

        out = self._run_3stage_deliberation(
            task_name="propose_next_scientific_questions",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_summary=strict_json_dumps(compact_evidence),
            output_schema_hint=schema_hint,
            tier=tier,
            fallback_fn=_fallback,
            requires_human_review=False,
        )

        # Normalize & filter out any unsafe directive attempting to bypass gates or blinding
        res = out["result"]
        raw_qs = res.get("questions")
        if not isinstance(raw_qs, list) or not raw_qs:
            res = _fallback()
            out["result"] = res
            raw_qs = res["questions"]

        safe_questions: List[Dict[str, Any]] = []
        blocked_directives: List[str] = []
        for idx, q in enumerate(raw_qs[:n_q], start=1):
            if not isinstance(q, Mapping):
                continue
            item = dict(q)
            item.setdefault("rank", idx)
            rec_dir = item.get("recommended_directive")
            if isinstance(rec_dir, Mapping):
                d_name = str(rec_dir.get("directive") or "").strip().lower()
                if d_name in FORBIDDEN_AUTONOMOUS_DIRECTIVES or "unblind" in d_name or "bypass" in d_name:
                    blocked_directives.append(d_name)
                    item["recommended_directive"] = None
            safe_questions.append(item)
        res["questions"] = safe_questions
        if blocked_directives:
            res["blocked_unsafe_directives"] = blocked_directives
        return out

    # ------------------------------------------------------------------
    # Task 2: Reading Papers & Collaborator Emails / Notes
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_document_text(path: Path) -> str:
        """Extract real text from PDF, DOCX, EML, or plain-text collaborator documents."""
        suf = path.suffix.lower()
        if suf == ".pdf":
            pypdf_mod = importlib.import_module("pypdf")
            reader = pypdf_mod.PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages[:25])
        if suf == ".docx":
            with zipfile.ZipFile(path, "r") as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            paragraphs: List[str] = []
            for p_el in root.iter():
                if p_el.tag.endswith("}p") or p_el.tag == "p":
                    texts = [
                        (t_el.text or "")
                        for t_el in p_el.iter()
                        if (t_el.tag.endswith("}t") or t_el.tag == "t") and t_el.text
                    ]
                    if texts:
                        paragraphs.append("".join(texts))
            return "\n".join(paragraphs)
        if suf == ".eml":
            msg = email.message_from_bytes(path.read_bytes(), policy=email_policy.default)
            header_lines = [
                f"{hdr}: {msg.get(hdr, '')}"
                for hdr in ("Subject", "From", "To", "Date")
                if msg.get(hdr)
            ]
            body_parts: List[str] = []
            parts = list(msg.walk()) if msg.is_multipart() else [msg]
            for part in parts:
                if part.is_multipart():
                    continue
                if part.get_content_type() != "text/plain":
                    continue
                if part.get_content_disposition() == "attachment":
                    continue
                raw_payload = part.get_payload(decode=True)
                if isinstance(raw_payload, (bytes, bytearray)):
                    charset = part.get_content_charset() or "utf-8"
                    decoded = bytes(raw_payload).decode(charset, errors="replace").strip()
                    if decoded:
                        body_parts.append(decoded)
            return "\n".join(header_lines + [""] + body_parts).strip()
        return path.read_text(encoding="utf-8", errors="replace")

    def analyze_papers_and_emails(
        self,
        texts_or_paths: Sequence[Union[str, Path]],
        *,
        context_goal: str = "",
        tier: str = "fast_gpu",
    ) -> Dict[str, Any]:
        """Read real papers/emails/notes (text or local files) and extract physics requirements & checklists."""
        documents: List[Dict[str, Any]] = []
        read_errors: List[str] = []

        for idx, item in enumerate(texts_or_paths):
            if isinstance(item, Path):
                if not item.is_file():
                    read_errors.append(f"{item}: file_not_found")
                    continue
                suf = item.suffix.lower()
                try:
                    text = self._extract_document_text(item)
                    documents.append(
                        {
                            "source": str(item),
                            "kind": suf.lstrip(".") or "file",
                            "content": sanitize_clean_text(text)[:8000],
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    read_errors.append(f"{item}: {sanitize_clean_text(str(exc))}")
                continue

            raw_str = str(item).strip()
            if not raw_str:
                continue
            # Treat string as local file path only if single-line and exists on disk
            as_path = Path(raw_str) if ("\n" not in raw_str and len(raw_str) < 260) else None
            if as_path is not None and as_path.is_file():
                suf = as_path.suffix.lower()
                try:
                    text = self._extract_document_text(as_path)
                    documents.append(
                        {
                            "source": str(as_path),
                            "kind": suf.lstrip(".") or "file",
                            "content": sanitize_clean_text(text)[:8000],
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    read_errors.append(f"{as_path}: {sanitize_clean_text(str(exc))}")
            else:
                documents.append(
                    {
                        "source": f"inline_text_{idx + 1}",
                        "kind": "inline",
                        "content": sanitize_clean_text(raw_str)[:8000],
                    }
                )

        combined_text = "\n\n---\n\n".join(f"[{d['source']}]\n{d['content']}" for d in documents)

        def _fallback() -> Dict[str, Any]:
            reqs: List[str] = []
            actions: List[str] = []
            quantities: List[str] = []
            for doc in documents:
                for raw_line in doc["content"].splitlines():
                    ln = raw_line.strip()
                    if not ln:
                        continue
                    low = ln.lower()
                    if any(k in low for k in ("must", "require", "gate", "blind", "cut", "threshold", "covariance", "wiener", "target", "w_exp", "centroid")):
                        if len(reqs) < 12:
                            reqs.append(ln[:240])
                    if any(k in low for k in ("todo", "action", "please", "check", "verify", "compare", "run ", "send", "update")):
                        if len(actions) < 12:
                            actions.append(ln[:240])
                    for m in _NUMBER_RE.finditer(ln):
                        tok = m.group(0)
                        if tok not in quantities and len(quantities) < 20:
                            quantities.append(tok)
            if not reqs and documents:
                reqs.append(f"Reviewed {len(documents)} source document(s); no explicit requirement markers parsed.")
            if not actions and documents:
                actions.append("Cross-check extracted document claims against current ACDSO blackboard diagnostics.")
            return {
                "sources_analyzed": [d["source"] for d in documents],
                "read_errors": read_errors,
                "context_goal": sanitize_clean_text(context_goal),
                "physics_requirements": reqs,
                "action_checklist": actions,
                "key_quantities": quantities,
                "open_questions": [],
                "plain_summary": f"Parsed {len(documents)} document(s) extracting {len(reqs)} requirements and {len(actions)} action items.",
            }

        if not documents:
            out_empty = _fallback()
            return {
                "task": "analyze_papers_and_emails",
                "backend": "deterministic_fallback",
                "participating_models": [],
                "participating_families": [],
                "agreement_score": 1.0,
                "agreements": ["No readable documents supplied."],
                "disagreements": read_errors,
                "latencies_ms": {},
                "memory_telemetry": {},
                "stages": {"proposers": [], "critic": None, "synthesizer": None},
                "result": out_empty,
                "human_oversight": {"overrides_gates": False, "overrides_blinding": False, "requires_human_review": False, "review_reason": ""},
                "timestamp_utc": utc_now_iso(),
            }

        schema_hint = (
            '{"sources_analyzed": [str], "physics_requirements": [str], '
            '"action_checklist": [str], "key_quantities": [str], '
            '"open_questions": [str], "plain_summary": str}'
        )
        system_prompt = (
            "You are a scientific research analyst extracting exact physics requirements, systematic constraints, "
            "and concrete action checklists from arXiv papers and collaborator emails/notes. "
            "Ground every extracted requirement and quantity strictly in the input text. Return ONLY strict JSON."
        )
        user_prompt = (
            f"Context Goal: {sanitize_clean_text(context_goal) or 'Extract physics requirements & concrete action checklist.'}\n\n"
            f"Documents:\n{combined_text[:9000]}\n\n"
            f"Required JSON schema:\n{schema_hint}"
        )
        out = self._run_3stage_deliberation(
            task_name="analyze_papers_and_emails",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_summary=combined_text[:6000],
            output_schema_hint=schema_hint,
            tier=tier,
            fallback_fn=_fallback,
            requires_human_review=False,
        )
        res = out["result"]
        res.setdefault("sources_analyzed", [d["source"] for d in documents])
        if read_errors:
            res["read_errors"] = read_errors
        return out

    # ------------------------------------------------------------------
    # Task 3: Diagnosing Unexpected Detector or Data-Quality Quirks
    # ------------------------------------------------------------------

    def diagnose_detector_quirk(
        self,
        anomaly_summary: str,
        diagnostics_json: Optional[Mapping[str, Any]] = None,
        *,
        domain: str = "minerva",
        tier: str = "fast_gpu",
    ) -> Dict[str, Any]:
        """Diagnose an unexpected detector or data-quality quirk with explicit human-in-the-loop review."""
        clean_summary = sanitize_clean_text(str(anomaly_summary)).strip()
        diag_dict: Dict[str, Any] = dict(diagnostics_json) if isinstance(diagnostics_json, Mapping) else {}
        dom = str(domain).strip().lower()

        def _fallback() -> Dict[str, Any]:
            low = (clean_summary + " " + strict_json_dumps(diag_dict)).lower()
            hypotheses: List[Dict[str, Any]] = []
            checks: List[str] = []
            affected_gates: List[str] = []

            if "watertarget" in low or "h2o" in low:
                hypotheses.append(
                    {
                        "hypothesis": "MINERvA Playlist 1A was recorded with the water target drained (empty WaterTarget_H2O).",
                        "classification": "detector_configuration_known_fact",
                        "likelihood": "high",
                    }
                )
                checks.append("Verify playlist water-target fill log (filled starting minervame1E/1F) and exclude WaterTarget_H2O from 1A nuclear ratios.")
                affected_gates.append("Gate 0")
            if "mc_cvweight_totalxsec" in low or "cvweight" in low or "1.0" in low:
                hypotheses.append(
                    {
                        "hypothesis": "Legacy/base GENIE anatuple carries unity central-value weight (mc_cvweight_totalXsec == 1.0) requiring explicit MnvTune-v1/2p2h/RPA reweighting.",
                        "classification": "calibration_or_software_artifact",
                        "likelihood": "high",
                    }
                )
                checks.append("Inspect inspect_mc_tune_branches() for RPA/2p2h/non-res-pion weight branches and verify flux-averaged normalization against published inclusive xsec.")
                affected_gates.extend(["Gate 0", "Gate 1"])
            if "masteranadev_sec_protons" in low or "prong_part_score" in low:
                hypotheses.append(
                    {
                        "hypothesis": "Proton score / secondary proton multiplicity branch schema mismatch across MasterAnaDev tuple versions.",
                        "classification": "calibration_or_software_artifact",
                        "likelihood": "high",
                    }
                )
                checks.append("Audit branch availability via audit_root_tree_branches() and cross-check proton efficiency map vs truth KE/theta.")
                affected_gates.extend(["Gate 0", "Gate 2"])
            if "momentum" in low or "dump" in low or "alias" in low:
                hypotheses.append(
                    {
                        "hypothesis": "TESS reaction-wheel momentum dump cadence (~2.5-3.1 days) aliasing into BLS periodogram peak.",
                        "classification": "detector_hardware_quirk",
                        "likelihood": "high",
                    }
                )
                checks.append("Mask TESS QUALITY flag bit 5 (Reaction Wheel Desaturation) cadences and re-run BLS periodogram.")
                affected_gates.extend(["Gate 0", "Gate 1"])
            if "odd" in low or "even" in low or "eclipsing" in low or "centroid" in low:
                hypotheses.append(
                    {
                        "hypothesis": "Blended background eclipsing binary (BEB) producing odd/even depth asymmetry or photocenter centroid shift.",
                        "classification": "astrophysical_false_positive",
                        "likelihood": "high",
                    }
                )
                checks.append("Inspect in-transit vs out-of-transit difference image centroid and odd/even depth sigma at 2x orbital period.")
                affected_gates.extend(["Gate 1", "Gate 2"])

            if not hypotheses:
                hypotheses.append(
                    {
                        "hypothesis": f"Unclassified {dom} anomaly requiring differential test between calibration/software artifact and genuine physics effect.",
                        "classification": "ambiguous_requires_human_review",
                        "likelihood": "medium",
                    }
                )
                checks.append("Run split-half consistency check, inspect raw metadata/quality flags, and compare against control sidebands before touching any gate.")
                affected_gates.append("Gate 0")

            return {
                "domain": dom,
                "anomaly_summary": clean_summary,
                "hypotheses": hypotheses,
                "falsifiable_next_checks": checks,
                "affected_gates": sorted(set(affected_gates)),
                "requires_human_review": True,
                "overrides_gates": False,
                "overrides_blinding": False,
            }

        schema_hint = (
            '{"domain": str, "anomaly_summary": str, '
            '"hypotheses": [{"hypothesis": str, "classification": "calibration_or_software_artifact"|"detector_hardware_quirk"|"astrophysical_false_positive"|"genuine_physics_signal"|"ambiguous_requires_human_review", "likelihood": "high"|"medium"|"low"}], '
            '"falsifiable_next_checks": [str], "affected_gates": [str], '
            '"requires_human_review": true, "overrides_gates": false, "overrides_blinding": false}'
        )
        system_prompt = (
            "You are a senior detector physicist diagnosing unexpected data-quality or physics anomalies "
            "for MINERvA (Fermilab neutrino-nucleus scattering) and NASA TESS/Kepler exoplanet transit vetting. "
            "Verified experiment facts to consider when relevant: "
            "(1) MINERvA Playlist minervame1A ran with WaterTarget_H2O drained (empty; filled in later playlists like 1E/1F); "
            "(2) Legacy/base GENIE anatuples have mc_cvweight_totalXsec == 1.0 requiring explicit MnvTune-v1/2p2h/RPA reweighting; "
            "(3) MasterAnaDev_sec_protons_* vs prong_part_score branch names vary across tuple versions; "
            "(4) TESS reaction-wheel momentum dumps (~2.5-3.1 days, QUALITY bit 5) can alias into BLS peaks; "
            "(5) Odd/even transit depth asymmetry or photocenter centroid shift indicates a blended eclipsing binary (BEB). "
            "Explicitly separate calibration/software artifacts from genuine physics signals, propose concrete "
            "falsifiable checks, and ALWAYS require human review before changing cuts or gates. "
            "NEVER override ACDSO Gates 0-2 or blinding locks. Return ONLY strict JSON."
        )
        evidence_payload = {"domain": dom, "anomaly_summary": clean_summary, "diagnostics": diag_dict}
        user_prompt = (
            f"Diagnose this {dom} quirk:\n{strict_json_dumps(evidence_payload, indent=2)}\n\n"
            f"Required JSON schema:\n{schema_hint}"
        )

        out = self._run_3stage_deliberation(
            task_name="diagnose_detector_quirk",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_summary=strict_json_dumps(evidence_payload),
            output_schema_hint=schema_hint,
            tier=tier,
            fallback_fn=_fallback,
            requires_human_review=True,
            review_reason="Detector/data-quality quirk diagnosis requires physicist sign-off before altering cuts or gates.",
        )
        # Enforce immutable scientific oversight invariants regardless of LLM response
        res = out["result"]
        res["domain"] = dom
        res["anomaly_summary"] = clean_summary
        res["requires_human_review"] = True
        res["overrides_gates"] = False
        res["overrides_blinding"] = False
        out["human_oversight"]["requires_human_review"] = True
        out["human_oversight"]["overrides_gates"] = False
        out["human_oversight"]["overrides_blinding"] = False
        return out

    # ------------------------------------------------------------------
    # Task 4: Writing AST-Validated & Sandboxed Adapters for New Schemas
    # ------------------------------------------------------------------

    def _build_deterministic_adapter(
        self,
        schema_sample: Mapping[str, Any],
        target_contract: str,
    ) -> str:
        """Synthesize a strictly-typed, pure-Python AST-safe adapter from real schema metadata."""
        contract = str(target_contract).strip().lower()
        raw_cols = schema_sample.get("columns") or schema_sample.get("branches") or schema_sample.get("fields") or {}
        col_names: List[str] = []
        if isinstance(raw_cols, Mapping):
            col_names = [sanitize_clean_text(str(k)) for k in raw_cols.keys()]
        elif isinstance(raw_cols, list):
            for item in raw_cols:
                if isinstance(item, Mapping) and item.get("name"):
                    col_names.append(sanitize_clean_text(str(item["name"])))
                elif isinstance(item, str):
                    col_names.append(sanitize_clean_text(item))

        lower_to_orig = {c.lower(): c for c in col_names}

        def _pick(candidates: Sequence[str], default_key: str) -> str:
            for cand in candidates:
                if cand in lower_to_orig:
                    return lower_to_orig[cand]
            for cand in candidates:
                for low_k, orig_k in lower_to_orig.items():
                    if cand in low_k:
                        return orig_k
            return default_key

        if contract == "lightcurve":
            t_src = _pick(("time_btjd", "btjd", "time", "bjd", "mjd"), col_names[0] if col_names else "time")
            f_src = _pick(("pdcsap_flux", "sap_flux", "flux", "mag"), col_names[1] if len(col_names) > 1 else "flux")
            c_src = _pick(("mom_centr1", "centroid", "centroid_offset", "x_centroid"), "centroid")
            return (
                "from __future__ import annotations\n"
                "import math\n"
                "from typing import Any, Dict, List, Mapping, Optional, Sequence\n\n"
                "def _to_finite_float(val: Any) -> Optional[float]:\n"
                "    if val is None:\n"
                "        return None\n"
                "    try:\n"
                "        f = float(val)\n"
                "    except (TypeError, ValueError):\n"
                "        return None\n"
                "    return f if math.isfinite(f) else None\n\n"
                "def adapt_lightcurve(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Optional[float]]]:\n"
                '    """Adapt raw lightcurve rows into the canonical ACDSO lightcurve contract."""\n'
                "    adapted: List[Dict[str, Optional[float]]] = []\n"
                "    for row in rows:\n"
                f"        t_val = _to_finite_float(row.get({t_src!r}))\n"
                f"        f_val = _to_finite_float(row.get({f_src!r}))\n"
                f"        c_val = _to_finite_float(row.get({c_src!r}))\n"
                "        if t_val is None or f_val is None or f_val <= 0.0:\n"
                "            continue\n"
                "        adapted.append({'time_btjd': t_val, 'flux': f_val, 'centroid': c_val})\n"
                "    return adapted\n"
            )

        if contract == "anatuple":
            w_src = _pick(("w_exp", "w_exp_gev", "w_reco", "w"), "w_exp_gev")
            vz_src = _pick(("vtx_z", "vtx_z_mm", "mc_vtx_z", "z_mm"), "vtx_z_mm")
            pt_src = _pick(("muon_pt", "pt_mu", "pt", "p_t"), "muon_pt_gev")
            np_src = _pick(("n_protons", "sec_protons", "proton_mult", "n_p"), "n_protons")
            return (
                "from __future__ import annotations\n"
                "import math\n"
                "from typing import Any, Dict, List, Mapping, Optional, Sequence\n\n"
                "def _to_finite_float(val: Any, default: float = 0.0) -> float:\n"
                "    try:\n"
                "        f = float(val)\n"
                "    except (TypeError, ValueError):\n"
                "        return default\n"
                "    return f if math.isfinite(f) else default\n\n"
                "def adapt_anatuple(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:\n"
                '    """Adapt raw neutrino anatuple rows into the canonical ACDSO physics schema."""\n'
                "    adapted: List[Dict[str, Any]] = []\n"
                "    for row in rows:\n"
                f"        w_val = _to_finite_float(row.get({w_src!r}), 0.0)\n"
                f"        vz_val = _to_finite_float(row.get({vz_src!r}), 0.0)\n"
                f"        pt_val = _to_finite_float(row.get({pt_src!r}), 0.0)\n"
                f"        np_raw = row.get({np_src!r}, 0)\n"
                "        try:\n"
                "            np_val = max(0, int(np_raw))\n"
                "        except (TypeError, ValueError):\n"
                "            np_val = 0\n"
                "        adapted.append({\n"
                "            'w_exp_gev': w_val,\n"
                "            'vtx_z_mm': vz_val,\n"
                "            'muon_pt_gev': pt_val,\n"
                "            'n_protons': np_val,\n"
                "            'in_higher_resonance_window': bool(1.4 <= w_val < 1.8),\n"
                "        })\n"
                "    return adapted\n"
            )

        # Generic strictly-typed tabular contract adapter
        safe_fields = col_names[:30]
        return (
            "from __future__ import annotations\n"
            "import math\n"
            "from typing import Any, Dict, List, Mapping, Sequence\n\n"
            f"EXPECTED_FIELDS = {safe_fields!r}\n\n"
            "def _clean_scalar(val: Any) -> Any:\n"
            "    if isinstance(val, float) and not math.isfinite(val):\n"
            "        return None\n"
            "    return val\n\n"
            "def adapt_tabular(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:\n"
            '    """Adapt raw schema rows into a sanitized, strictly-typed ACDSO tabular batch."""\n'
            "    adapted: List[Dict[str, Any]] = []\n"
            "    for row in rows:\n"
            "        keys = EXPECTED_FIELDS if EXPECTED_FIELDS else list(row.keys())\n"
            "        record: Dict[str, Any] = {str(k): _clean_scalar(row.get(k)) for k in keys}\n"
            "        adapted.append(record)\n"
            "    return adapted\n"
        )

    @staticmethod
    def _synthesize_sample_rows_from_schema(schema_sample: Mapping[str, Any]) -> List[Dict[str, Any]]:
        """Build a deterministic type-accurate sample row from declared schema columns for sandbox smoke testing."""
        raw_cols = schema_sample.get("columns") or schema_sample.get("branches") or schema_sample.get("fields") or {}
        row: Dict[str, Any] = {}
        if isinstance(raw_cols, Mapping):
            for k, dtype in raw_cols.items():
                key = sanitize_clean_text(str(k))
                dt_low = str(dtype).lower()
                if "int" in dt_low:
                    row[key] = 1
                elif "bool" in dt_low:
                    row[key] = True
                elif "str" in dt_low or "char" in dt_low or "obj" in dt_low:
                    row[key] = "sample"
                else:
                    row[key] = 1.5
        elif isinstance(raw_cols, list):
            for item in raw_cols:
                if isinstance(item, Mapping) and item.get("name"):
                    key = sanitize_clean_text(str(item["name"]))
                    dt_low = str(item.get("dtype") or item.get("type") or "float").lower()
                    row[key] = 1 if "int" in dt_low else ("sample" if "str" in dt_low else 1.5)
                elif isinstance(item, str):
                    row[sanitize_clean_text(item)] = 1.5
        return [row] if row else [{"_sample": 1.0}]

    def generate_schema_adapter(
        self,
        schema_sample: Mapping[str, Any],
        *,
        target_contract: str = "tabular",
        tier: str = "fast_gpu",
        verify_sandbox: bool = False,
        sample_rows: Optional[Sequence[Mapping[str, Any]]] = None,
        use_docker: bool = False,
    ) -> Dict[str, Any]:
        """Synthesize an AST-validated (and optionally sandbox-verified) Python adapter for a new schema."""
        contract = str(target_contract).strip().lower()
        if contract not in ("lightcurve", "anatuple", "tabular"):
            contract = "tabular"
        det_code = self._build_deterministic_adapter(schema_sample, contract)

        def _fallback() -> Dict[str, Any]:
            return {
                "target_contract": contract,
                "adapter_code": det_code,
                "notes": f"Deterministic AST-safe {contract} adapter synthesized from schema metadata.",
            }

        schema_hint = (
            '{"target_contract": "lightcurve"|"anatuple"|"tabular", '
            '"adapter_code": str, "notes": str}'
        )
        system_prompt = (
            "You are a senior Python scientific data engineer writing strictly-typed, zero-mock Python 3.9+ "
            "schema adapters. Define a pure function named 'adapt_lightcurve', 'adapt_anatuple', or 'adapt_tabular' "
            "taking 'rows: Sequence[Mapping[str, Any]]' and returning 'List[Dict[str, Any]]'. "
            "STRICT SECURITY RULES: Only import from typing, math, statistics, datetime, dataclasses, json, re, "
            "collections, itertools, functools, numpy, pandas. NEVER use eval, exec, compile, open, os, sys, "
            "subprocess, socket, urllib, ctypes, importlib, or dunder reflection. Return ONLY strict JSON."
        )
        user_prompt = (
            f"Target contract: {contract}\n"
            f"Input schema sample:\n{strict_json_dumps(schema_sample, indent=2)}\n\n"
            f"Required JSON schema:\n{schema_hint}"
        )

        out = self._run_3stage_deliberation(
            task_name="generate_schema_adapter",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_summary=strict_json_dumps({"target_contract": contract, "schema_sample": schema_sample}),
            output_schema_hint=schema_hint,
            tier=tier,
            fallback_fn=_fallback,
            requires_human_review=True,
            review_reason="Synthesized schema adapters require human code review before production registration.",
        )

        res = out["result"]
        candidate_code = str(res.get("adapter_code") or "")
        ast_report = validate_adapter_code_ast(candidate_code)
        used_safe_fallback = False
        rejected_llm_violations: List[str] = []

        if not ast_report["valid"]:
            rejected_llm_violations = list(ast_report["violations"])
            used_safe_fallback = True
            candidate_code = det_code
            ast_report = validate_adapter_code_ast(candidate_code)

        res["target_contract"] = contract
        res["adapter_code"] = ast_report["clean_code"]
        res["ast_valid"] = bool(ast_report["valid"])
        res["safety_violations"] = list(ast_report["violations"])
        res["rejected_llm_safety_violations"] = rejected_llm_violations
        res["used_safe_fallback"] = used_safe_fallback
        res["approval_status"] = "PENDING_HUMAN_REVIEW"

        if verify_sandbox:
            eff_sample_rows = (
                list(sample_rows)
                if sample_rows
                else self._synthesize_sample_rows_from_schema(schema_sample)
            )
            sbx = verify_adapter_sandboxed(
                ast_report["clean_code"],
                sample_rows=eff_sample_rows,
                target_contract=contract,
                use_docker=use_docker,
            )
            res["sandbox_verified"] = bool(sbx["sandbox_verified"])
            res["sandbox_backend"] = sbx["sandbox_backend"]
            res["sandbox_output"] = sbx["sandbox_output"]
            res["sandbox_error"] = sbx.get("error")
        else:
            res["sandbox_verified"] = False
            res["sandbox_backend"] = "not_requested"
            res["sandbox_output"] = None
            res["sandbox_error"] = None

        out["human_oversight"]["requires_human_review"] = True
        return out

    # ------------------------------------------------------------------
    # Task 5: Explaining Findings in Plain-Language Slides
    # ------------------------------------------------------------------

    def draft_plain_language_slides(
        self,
        results_json: Mapping[str, Any],
        *,
        n_slides: int = 12,
        audience: str = "experimental physicists",
        tier: str = "fast_gpu",
        github_repo_url: str = DEFAULT_GITHUB_REPO_URL,
        github_report_url: Optional[str] = None,
        publish_branch: str = "autonomous/discoveries",
    ) -> Dict[str, Any]:
        """Draft an ``n_slides`` plain-language slide deck with critic & numeric-grounding verification."""
        target_slides = max(3, min(30, int(n_slides)))
        clean_audience = sanitize_clean_text(str(audience)).strip() or "experimental physicists"
        evidence_clean: Dict[str, Any] = json.loads(strict_json_dumps(dict(results_json)))

        repo_url = sanitize_clean_text(str(github_repo_url)).strip().rstrip("/") or DEFAULT_GITHUB_REPO_URL
        branch_clean = sanitize_clean_text(str(publish_branch)).strip().strip("/") or "autonomous/discoveries"
        inferred_report_url = sanitize_clean_text(str(github_report_url)).strip() if github_report_url else ""
        inferred_main_url = f"{repo_url}/tree/main"
        existing_gh = evidence_clean.get("github_urls")
        if isinstance(existing_gh, Mapping):
            if not inferred_report_url and existing_gh.get("report_tree"):
                inferred_report_url = sanitize_clean_text(str(existing_gh["report_tree"]))
            if existing_gh.get("report_main_tree"):
                inferred_main_url = sanitize_clean_text(str(existing_gh["report_main_tree"]))
        elif not inferred_report_url and evidence_clean.get("repo_report_rel"):
            rel = sanitize_clean_text(str(evidence_clean["repo_report_rel"])).strip("/")
            inferred_report_url = f"{repo_url}/tree/{branch_clean}/{rel}"
            inferred_main_url = f"{repo_url}/tree/main/{rel}"
        if not inferred_report_url:
            inferred_report_url = f"{repo_url}/tree/{branch_clean}"
        slide_github_urls: Dict[str, str] = {
            "repository": repo_url,
            "report_url": inferred_report_url,
            "main_branch_url": inferred_main_url,
        }

        def _flatten_metrics(obj: Any, prefix: str = "") -> List[Tuple[str, Any]]:
            items: List[Tuple[str, Any]] = []
            if isinstance(obj, Mapping):
                for k, v in obj.items():
                    key = f"{prefix}.{k}" if prefix else str(k)
                    if isinstance(v, (int, float, str, bool)) or v is None:
                        items.append((key, v))
                    elif isinstance(v, Mapping):
                        items.extend(_flatten_metrics(v, key))
            return items

        flat_metrics = _flatten_metrics(evidence_clean)

        def _fallback() -> Dict[str, Any]:
            slide_titles = [
                "Executive Overview & Scientific Objective",
                "Dataset Scope & Acquisition Telemetry",
                "Method & Fail-Closed Verification Architecture",
                "Gate 0 Readiness & Schema / Branch Integrity",
                "Gate 1 Control-Region & Benchmark Consistency",
                "Gate 2 Unfolding Closure / False-Positive Rejection",
                "Key Quantitative Measurements",
                "Detector & Systematic Diagnostics",
                "Blinding State & Novelty Classification",
                "Multi-Model Consensus & Uncertainty Accounting",
                "Limitations & Open Scientific Questions",
                "Immediate Next Steps & Human Review Checklist",
            ]
            slides: List[Dict[str, Any]] = []
            chunk_size = max(1, (len(flat_metrics) + target_slides - 1) // target_slides)
            for idx in range(target_slides):
                title = (
                    slide_titles[idx]
                    if idx < len(slide_titles)
                    else f"Supporting Analysis Detail ({idx + 1})"
                )
                slice_items = flat_metrics[idx * chunk_size : (idx + 1) * chunk_size]
                bullets = [f"{k}: {v}" for k, v in slice_items[:4]]
                if not bullets:
                    bullets = ["Grounded strictly in the verified ACDSO summary evidence payload."]
                slides.append(
                    {
                        "slide_number": idx + 1,
                        "title": title,
                        "key_takeaway": f"{title} tailored for {clean_audience}.",
                        "bullets": bullets,
                        "speaker_notes": f"Walk {clean_audience} through verified figures for {title.lower()}.",
                    }
                )
            return {
                "audience": clean_audience,
                "n_slides": target_slides,
                "slides": slides,
            }

        schema_hint = (
            '{"audience": str, "n_slides": int, "slides": [{"slide_number": int, '
            '"title": str, "key_takeaway": str, "bullets": [str], "speaker_notes": str}]}'
        )
        system_prompt = (
            f"You are preparing a crisp {target_slides}-slide scientific presentation for {clean_audience}. "
            "Use plain, rigorous language. NEVER invent or extrapolate any number not present in the "
            "provided evidence JSON. Strip all meta-commentary. Return ONLY strict JSON."
        )
        user_prompt = (
            f"Draft exactly {target_slides} slides for audience '{clean_audience}' from this verified evidence JSON:\n"
            f"{strict_json_dumps(evidence_clean, indent=2)[:8000]}\n\n"
            f"Required JSON schema:\n{schema_hint}"
        )

        out = self._run_3stage_deliberation(
            task_name="draft_plain_language_slides",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            evidence_summary=strict_json_dumps(evidence_clean),
            output_schema_hint=schema_hint,
            tier=tier,
            fallback_fn=_fallback,
            requires_human_review=False,
        )

        res = out["result"]
        raw_slides = res.get("slides")
        cleaned_slides: List[Dict[str, Any]] = []
        if isinstance(raw_slides, list):
            for idx, s in enumerate(raw_slides[:target_slides], start=1):
                if not isinstance(s, Mapping):
                    continue
                raw_bullets = s.get("bullets")
                bullets_list = (
                    [strip_meta_commentary(str(b)) for b in raw_bullets if strip_meta_commentary(str(b))]
                    if isinstance(raw_bullets, list)
                    else []
                )
                cleaned_slides.append(
                    {
                        "slide_number": idx,
                        "title": strip_meta_commentary(str(s.get("title") or f"Slide {idx}")),
                        "key_takeaway": strip_meta_commentary(str(s.get("key_takeaway") or "")),
                        "bullets": bullets_list,
                        "speaker_notes": strip_meta_commentary(str(s.get("speaker_notes") or "")),
                    }
                )

        # Pad to exact target_slides cleanly from deterministic slides if LLM returned fewer
        if len(cleaned_slides) < target_slides:
            fb_slides = _fallback()["slides"]
            for idx in range(len(cleaned_slides), target_slides):
                pad = dict(fb_slides[idx])
                pad["slide_number"] = idx + 1
                cleaned_slides.append(pad)

        # Ensure prominent clickable GitHub URLs appear on Slide 1 and final Slide
        if cleaned_slides:
            first_bullets = cleaned_slides[0].setdefault("bullets", [])
            if isinstance(first_bullets, list) and not any(repo_url in str(b) for b in first_bullets):
                first_bullets.append(f"GitHub Repository: {repo_url}")
            if isinstance(first_bullets, list) and not any(inferred_report_url in str(b) for b in first_bullets):
                first_bullets.append(f"Published Report: {inferred_report_url}")
            last_bullets = cleaned_slides[-1].setdefault("bullets", [])
            if isinstance(last_bullets, list) and not any(repo_url in str(b) for b in last_bullets):
                last_bullets.append(f"Full Repository & Code: {repo_url}")
            if isinstance(last_bullets, list) and not any(inferred_report_url in str(b) for b in last_bullets):
                last_bullets.append(f"Direct Report Artifacts: {inferred_report_url}")
            if (
                inferred_main_url != inferred_report_url
                and isinstance(last_bullets, list)
                and not any(inferred_main_url in str(b) for b in last_bullets)
            ):
                last_bullets.append(f"Main Branch Reference: {inferred_main_url}")

        grounding = audit_slide_numeric_grounding(cleaned_slides, evidence_clean)
        res["audience"] = clean_audience
        res["n_slides"] = len(cleaned_slides)
        res["slides"] = cleaned_slides
        res["github_urls"] = slide_github_urls
        res["numeric_grounding"] = grounding

        if grounding["ungrounded_number_count"] > 0:
            out["human_oversight"]["requires_human_review"] = True
            out["human_oversight"]["review_reason"] = (
                f"Slide numeric audit flagged {grounding['ungrounded_number_count']} ungrounded number(s)."
            )
        return out

    def deliberate_proposal(
        self,
        *,
        task_name: str,
        system_prompt: str,
        user_prompt: str,
        evidence_summary: str,
        output_schema_hint: str = "",
        tier: str = "fast_gpu",
        expect_json: bool = True,
        preferred_families: Sequence[str] = (),
        fallback_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        num_predict: int = 2048,
    ) -> Dict[str, Any]:
        """Public domain-aware local LLM deliberation entry for ACDSO Autoresearch.

        Supports:
        - ``preferred_families`` (e.g. ``("goedel", "deepseek", "qwen")`` for ``formal_lean`` so
          ``Goedel-Prover-V2-8B-GGUF`` is prioritized first when installed locally).
        - ``expect_json=False`` for Lean 4 proof synthesis where Ollama JSON grammar forcing
          would corrupt tactic blocks; extracts fenced ``lean4``/``lean``/``python`` code cleanly.
        - Strict 400ms Ollama probe, runtime free RAM/VRAM sizing, and zero external cloud egress.
        """
        def _default_fallback() -> Dict[str, Any]:
            return {"code": "", "description": "deterministic_fallback", "hypothesis": ""}

        fb = fallback_fn if fallback_fn is not None else _default_fallback

        if expect_json:
            return self._run_3stage_deliberation(
                task_name=task_name,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                evidence_summary=evidence_summary,
                output_schema_hint=output_schema_hint,
                tier=tier,
                fallback_fn=fb,
                requires_human_review=False,
                preferred_families=preferred_families,
            )

        # Raw code / Lean proof synthesis path (expect_json=False, no JSON grammar forcing)
        status = self.probe_status(tier=tier, preferred_families=preferred_families)
        panel: FusionPanel = status["_panel_obj"]
        mem_telemetry = {
            "free_ram_gb": status["free_ram_gb"],
            "free_vram_mb": status["free_vram_mb"],
            "tier": panel.tier,
        }
        if not panel.proposers:
            return {
                "task": task_name,
                "backend": "deterministic_fallback",
                "participating_models": [],
                "participating_families": [],
                "latencies_ms": {},
                "memory_telemetry": mem_telemetry,
                "panel": panel.to_dict(),
                "result": fb(),
                "timestamp_utc": utc_now_iso(),
            }

        proposer_outputs: List[Dict[str, Any]] = []
        if self.config.parallel and len(panel.proposers) > 1:
            with ThreadPoolExecutor(max_workers=min(3, len(panel.proposers))) as pool:
                futs = [
                    pool.submit(
                        self._call_chat_model,
                        spec,
                        system_prompt,
                        user_prompt,
                        expect_json=False,
                        tier=panel.tier,
                        num_predict=num_predict,
                    )
                    for spec in panel.proposers
                ]
                for fut in as_completed(futs):
                    proposer_outputs.append(fut.result())
            order_map = {(s.backend, s.name): idx for idx, s in enumerate(panel.proposers)}
            proposer_outputs.sort(key=lambda r: order_map.get((str(r["backend"]), str(r["model"])), 999))
        else:
            for spec in panel.proposers:
                proposer_outputs.append(
                    self._call_chat_model(
                        spec,
                        system_prompt,
                        user_prompt,
                        expect_json=False,
                        tier=panel.tier,
                        num_predict=num_predict,
                    )
                )

        ok_outputs = [p for p in proposer_outputs if p["ok"]]
        if not ok_outputs:
            return {
                "task": task_name,
                "backend": "deterministic_fallback",
                "participating_models": [str(p["model"]) for p in proposer_outputs],
                "participating_families": sorted({str(p["family"]) for p in proposer_outputs}),
                "latencies_ms": {str(p["model"]): float(p["latency_ms"]) for p in proposer_outputs},
                "memory_telemetry": mem_telemetry,
                "panel": panel.to_dict(),
                "result": fb(),
                "timestamp_utc": utc_now_iso(),
            }

        # Pick first preferred-family proposer response that contains a fenced Lean/Python block or raw text
        fence_re = re.compile(r"```(?:lean4|lean|python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
        chosen = ok_outputs[0]
        extracted_code = ""
        for cand in ok_outputs:
            m = fence_re.search(str(cand["raw_text"]))
            if m and m.group(1).strip():
                chosen = cand
                extracted_code = m.group(1).strip()
                break
        if not extracted_code:
            extracted_code = str(chosen["raw_text"]).strip()

        return {
            "task": task_name,
            "backend": "local_llm_fusion_raw",
            "participating_models": [str(p["model"]) for p in ok_outputs],
            "participating_families": sorted({str(p["family"]) for p in ok_outputs}),
            "selected_model": str(chosen["model"]),
            "selected_family": str(chosen["family"]),
            "latencies_ms": {str(p["model"]): float(p["latency_ms"]) for p in ok_outputs},
            "memory_telemetry": mem_telemetry,
            "panel": panel.to_dict(),
            "result": {
                "code": extracted_code,
                "description": f"Proposed by {chosen['model']} ({chosen['family']})",
                "raw_text": str(chosen["raw_text"]),
            },
            "timestamp_utc": utc_now_iso(),
        }
