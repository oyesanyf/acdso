"""Fail-closed domain-profiled AST & Lean hygiene policy for ACDSO Autoresearch.

Validates every proposed experiment file BEFORE execution inside the OS containment
sandbox:
- Python domains (`tabular`, `timeseries`, `physics_pinn`, `physics_symbolic`,
  `astro_detrend`, `minerva_mc_unfolding`, `llm_nano`): enforces strict per-domain
  import allowlists, blocks all forbidden submodules/I/O/network/process/ctypes/pickle
  escapes, blocks frame/traceback/dunder/format-traversal/dynamic-type escapes, and
  requires the canonical domain entrypoint function.
- `formal_lean`: delegates to ``acdso.formal.lean_bridge._scan_file_hygiene`` (zero
  ``sorry``/``admit``/``sorryAx``/``native_decide``/``unsafe``/custom ``axiom``) AND
  verifies that the locked theorem signature header was not altered.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from acdso.autoresearch.spec import DOMAIN_NAMES, sanitize_clean_text

BASE_ALLOWED_IMPORTS: FrozenSet[str] = frozenset(
    {
        "__future__",
        "collections",
        "dataclasses",
        "functools",
        "itertools",
        "json",
        "math",
        "numbers",
        "numpy",
        "pandas",
        "re",
        "scipy",
        "statistics",
        "typing",
    }
)

DOMAIN_ALLOWED_IMPORTS: Dict[str, FrozenSet[str]] = {
    "tabular": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
    "timeseries": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "statsmodels", "acdso"}),
    "physics_pinn": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
    "physics_symbolic": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
    "astro_detrend": BASE_ALLOWED_IMPORTS | frozenset({"acdso"}),
    "minerva_mc_unfolding": BASE_ALLOWED_IMPORTS | frozenset({"acdso"}),
    "llm_nano": BASE_ALLOWED_IMPORTS | frozenset({"torch"}),
    "formal_lean": frozenset(),
    "anomaly": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
    "clustering": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
    "ranking": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
    "decision_causal": BASE_ALLOWED_IMPORTS | frozenset({"sklearn", "acdso"}),
}

# Allowed acdso submodules per domain (anything else inside acdso.* is rejected)
DOMAIN_ALLOWED_ACDSO_PREFIXES: Dict[str, Tuple[str, ...]] = {
    "tabular": ("acdso.auto_preprocessing", "acdso.utils"),
    "timeseries": ("acdso.timeseries.models", "acdso.timeseries.features"),
    "physics_pinn": ("acdso.physics.pinn", "acdso.physics.units"),
    "physics_symbolic": ("acdso.physics.symbolic", "acdso.physics.units"),
    "astro_detrend": ("acdso.astro.detrend", "acdso.astro.io"),
    "minerva_mc_unfolding": ("acdso.physics.unfolding",),
    "llm_nano": (),
    "formal_lean": (),
    "anomaly": ("acdso.anomaly", "acdso.utils"),
    "clustering": ("acdso.clustering", "acdso.utils"),
    "ranking": ("acdso.ranking", "acdso.utils"),
    "decision_causal": ("acdso.decision", "acdso.utils"),
}

DOMAIN_REQUIRED_ENTRYPOINTS: Dict[str, str] = {
    "tabular": "build_pipeline",
    "timeseries": "build_forecaster",
    "physics_pinn": "build_physics_model",
    "physics_symbolic": "build_physics_model",
    "astro_detrend": "detrend_candidate",
    "minerva_mc_unfolding": "build_unfolding_strategy",
    "llm_nano": "build_nano_config_and_model",
    "formal_lean": "",
    "anomaly": "build_anomaly_detector",
    "clustering": "build_clusterer",
    "ranking": "build_ranker",
    "decision_causal": "build_causal_estimator",
}

FORBIDDEN_SUBMODULE_PREFIXES: Tuple[str, ...] = (
    "numpy.ctypeslib",
    "numpy.distutils",
    "numpy.f2py",
    "numpy.testing",
    "numpy.lib.npyio",
    "scipy.io",
    "pandas.io",
    "sklearn.datasets",
    "sklearn.utils._testing",
    "torch.hub",
    "torch.serialization",
    "torch.package",
    "torch.jit",
    "torch.distributed",
    "torch.utils.cpp_extension",
    "torch.utils.model_zoo",
    "torch.utils.collect_env",
    "torch.multiprocessing",
    "torch.onnx",
    "torch.export",
    "acdso.swarm",
    "acdso.mcp",
    "acdso.webui",
    "acdso.autoresearch",
    "acdso.formal",
)

FORBIDDEN_CALL_NAMES: FrozenSet[str] = frozenset(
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
        "object",
    }
)

FORBIDDEN_ATTR_CALLS: FrozenSet[str] = frozenset(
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
        "loads",
        "loads_unsafe",
        "dump",
        "dumps",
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
        "read_excel",
        "to_excel",
        "read_sql",
        "to_sql",
        "read_feather",
        "to_feather",
        "read_hdf",
        "to_hdf",
        "read_stata",
        "to_stata",
        "read_xml",
        "to_xml",
        "read_clipboard",
        "to_clipboard",
        "load_state_dict_from_url",
        "download_url_to_file",
    }
)

FORBIDDEN_ATTR_NAMES: FrozenSet[str] = frozenset(
    {
        "__class__",
        "__bases__",
        "__base__",
        "__mro__",
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__func__",
        "__self__",
        "__dict__",
        "__module__",
        "__import__",
        "__loader__",
        "__spec__",
        "__reduce__",
        "__reduce_ex__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__traceback__",
        "__cause__",
        "__context__",
        "__init_subclass__",
        "__set_name__",
        "tb_frame",
        "tb_next",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "gi_frame",
        "gi_code",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "ctypeslib",
    }
)

_FORMAT_TRAVERSAL_RE = re.compile(r"\{[^{}]*(?:\.__|\[__|__[a-zA-Z0-9_]+__)[^{}]*\}")


@dataclass(frozen=True)
class AstPolicyResult:
    """Result of static AST or Lean hygiene verification."""

    valid: bool
    domain: str
    code_sha256: str
    required_entrypoint: str
    violations: Tuple[str, ...] = ()
    imports_found: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "domain": self.domain,
            "code_sha256": self.code_sha256,
            "required_entrypoint": self.required_entrypoint,
            "violations": list(self.violations),
            "imports_found": list(self.imports_found),
        }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_forbidden_submodule(full_name: str) -> bool:
    for pref in FORBIDDEN_SUBMODULE_PREFIXES:
        if full_name == pref or full_name.startswith(pref + "."):
            return True
    return False


def _is_import_allowed(full_name: str, domain: str) -> Tuple[bool, str]:
    if _is_forbidden_submodule(full_name):
        return False, f"Forbidden submodule import: {full_name!r}"
    top = full_name.split(".", 1)[0]
    allowed_tops = DOMAIN_ALLOWED_IMPORTS.get(domain, BASE_ALLOWED_IMPORTS)
    if top not in allowed_tops:
        return False, f"Import {full_name!r} is not in allowlist for domain {domain!r}"
    if top == "acdso":
        allowed_prefixes = DOMAIN_ALLOWED_ACDSO_PREFIXES.get(domain, ())
        if not any(
            full_name == p or full_name.startswith(p + ".") for p in allowed_prefixes
        ):
            return (
                False,
                f"acdso import {full_name!r} is outside allowed prefixes {allowed_prefixes!r} for {domain!r}",
            )
    return True, ""


def validate_lean_experiment_source(
    code: str,
    *,
    locked_signatures: Sequence[str] = (),
) -> AstPolicyResult:
    """Validate a Lean 4 candidate file using ``acdso.formal.lean_bridge._scan_file_hygiene``."""
    from acdso.formal.lean_bridge import _scan_file_hygiene

    cleaned = sanitize_clean_text(code)
    digest = _sha256_text(cleaned)
    violations: List[str] = []

    if not cleaned.strip():
        return AstPolicyResult(
            valid=False,
            domain="formal_lean",
            code_sha256=digest,
            required_entrypoint="",
            violations=("Empty Lean 4 source file.",),
        )

    import tempfile

    with tempfile.TemporaryDirectory(prefix="acdso_lean_hygiene_") as td:
        tmp_lean = Path(td) / "Candidate.lean"
        tmp_lean.write_text(cleaned, encoding="utf-8")
        _thms, sorry_count, forbidden, custom_axioms = _scan_file_hygiene(
            tmp_lean, "Candidate.lean"
        )

    if sorry_count > 0:
        violations.append(f"Lean source contains {sorry_count} forbidden sorry/admit token(s).")
    for item in forbidden:
        violations.append(
            f"Forbidden Lean token {item['token']!r} at line {item['line']}: {item['context']}"
        )
    for ax in custom_axioms:
        violations.append(f"Custom Lean axiom declaration forbidden: {ax!r}")

    norm_lines = [" ".join(ln.strip().split()) for ln in cleaned.splitlines()]
    joined_norm = "\n".join(norm_lines)
    for sig in locked_signatures:
        sig_norm = " ".join(sig.strip().split())
        if sig_norm and sig_norm not in joined_norm:
            violations.append(f"Locked theorem signature missing or modified: {sig_norm!r}")

    return AstPolicyResult(
        valid=len(violations) == 0,
        domain="formal_lean",
        code_sha256=digest,
        required_entrypoint="",
        violations=tuple(violations),
    )


def validate_experiment_code_ast(
    code: str,
    domain: str = "tabular",
    *,
    locked_signatures: Sequence[str] = (),
    require_entrypoint: bool = True,
) -> AstPolicyResult:
    """Fail-closed AST validation of candidate autoresearch code for a specific domain."""
    if domain not in DOMAIN_NAMES:
        return AstPolicyResult(
            valid=False,
            domain=domain,
            code_sha256=_sha256_text(code),
            required_entrypoint="",
            violations=(f"Unsupported autoresearch domain: {domain!r}",),
        )
    if domain == "formal_lean":
        return validate_lean_experiment_source(code, locked_signatures=locked_signatures)

    cleaned = sanitize_clean_text(code)
    digest = _sha256_text(cleaned)
    req_ep = DOMAIN_REQUIRED_ENTRYPOINTS.get(domain, "")
    violations: List[str] = []
    imports_found: Set[str] = set()

    if not cleaned.strip():
        return AstPolicyResult(
            valid=False,
            domain=domain,
            code_sha256=digest,
            required_entrypoint=req_ep,
            violations=("Empty experiment source code.",),
        )

    try:
        tree = ast.parse(cleaned)
    except SyntaxError as exc:
        return AstPolicyResult(
            valid=False,
            domain=domain,
            code_sha256=digest,
            required_entrypoint=req_ep,
            violations=(f"Python syntax error at line {exc.lineno}: {exc.msg}",),
        )

    top_level_funcs: Set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef):
            top_level_funcs.add(stmt.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                imports_found.add(mod)
                ok, msg = _is_import_allowed(mod, domain)
                if not ok:
                    violations.append(msg)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append("Relative imports are forbidden in autoresearch experiments.")
                continue
            mod = node.module or ""
            if not mod:
                violations.append("Empty module in ImportFrom is forbidden.")
                continue
            imports_found.add(mod)
            ok, msg = _is_import_allowed(mod, domain)
            if not ok:
                violations.append(msg)
            for alias in node.names:
                if alias.name == "*":
                    violations.append(f"Wildcard import from {mod!r} is forbidden.")
                else:
                    sub = f"{mod}.{alias.name}"
                    if _is_forbidden_submodule(sub):
                        violations.append(f"Forbidden imported symbol: {sub!r}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTR_NAMES:
                violations.append(f"Forbidden attribute access: .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_ATTR_NAMES:
                violations.append(f"Forbidden dunder/frame identifier: {node.id}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname in FORBIDDEN_CALL_NAMES:
                    violations.append(f"Forbidden builtin call: {fname}()")
                elif fname == "type" and len(node.args) >= 2:
                    violations.append("Dynamic 3-argument type() class construction is forbidden.")
            elif isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if attr in FORBIDDEN_ATTR_CALLS:
                    violations.append(f"Forbidden method/attribute call: .{attr}()")
                elif attr == "format":
                    # Inspect format template if static or reject dynamic format traversal
                    if isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, str):
                        if _FORMAT_TRAVERSAL_RE.search(node.func.value.value):
                            violations.append("Format-string dunder attribute traversal is forbidden.")
                    else:
                        violations.append("Dynamic non-literal .format() calls are forbidden.")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _FORMAT_TRAVERSAL_RE.search(node.value):
                violations.append("String literal contains forbidden format-traversal sequence.")

    if require_entrypoint and req_ep and req_ep not in top_level_funcs:
        violations.append(
            f"Missing required top-level entrypoint function `{req_ep}(...)` for domain {domain!r}."
        )

    return AstPolicyResult(
        valid=len(violations) == 0,
        domain=domain,
        code_sha256=digest,
        required_entrypoint=req_ep,
        violations=tuple(dict.fromkeys(violations)),
        imports_found=tuple(sorted(imports_found)),
    )
