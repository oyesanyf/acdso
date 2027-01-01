"""Python-to-Lean 4 proof-state extraction, interactive stepping, and project hygiene verification."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

from acdso._rust_accel import get_rust_core
from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.formal.types import (
    LeanInteractiveStep,
    LeanVerificationReport,
    ProofStateRecord,
    ProofStepRecord,
    ToolchainCapability,
)

_STANDARD_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_LEAN_KEYWORDS = frozenset({
    "theorem",
    "lemma",
    "def",
    "example",
    "private",
    "protected",
    "noncomputable",
    "partial",
    "unsafe",
    "by",
    "let",
    "have",
    "show",
    "from",
    "fun",
    "match",
    "with",
    "if",
    "then",
    "else",
    "do",
    "return",
    "where",
    "in",
    "for",
    "unless",
    "mut",
    "open",
    "import",
    "namespace",
    "section",
    "end",
    "variable",
    "universe",
    "Type",
    "Prop",
    "Sort",
    "true",
    "false",
    "sorry",
    "admit",
})

_DECL_START_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(theorem|lemma|def|example)\b(.*)$"
)
_BLOCK_BOUNDARY_RE = re.compile(
    r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(?:theorem|lemma|def|example|structure|inductive|class|instance|axiom|abbrev|"
    r"namespace|section|end|open|variable|universe|set_option|#print|#check|#eval)\b"
)
_AXIOM_DECL_RE = re.compile(
    r"^\s*(?:private\s+|protected\s+)?axiom\s+([A-Za-z_][A-Za-z0-9_']*)\b",
    re.MULTILINE,
)
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.']*)\b")
_AXIOMS_OUTPUT_RE = re.compile(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]")

_FORBIDDEN_TOKEN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("sorry", re.compile(r"\bsorry\b")),
    ("admit", re.compile(r"\badmit\b")),
    ("sorryAx", re.compile(r"\bsorryAx\b")),
    ("native_decide", re.compile(r"\bnative_decide\b")),
    ("unsafe", re.compile(r"\bunsafe\b")),
    ("implemented_by", re.compile(r"@\[\s*implemented_by\b")),
    ("extern", re.compile(r"@\[\s*extern\b")),
)
_FORBIDDEN_STEP_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = _FORBIDDEN_TOKEN_PATTERNS + (
    ("axiom", re.compile(r"\baxiom\b")),
)


@dataclass
class _ParsedDecl:
    theorem_name: str
    declaration_kind: Literal["theorem", "lemma", "def", "example"]
    statement: str
    start_line: int
    end_line: int
    has_by: bool
    by_line_idx: Optional[int]
    header_prefix_with_by: str
    tactics: List[Tuple[int, str, str]]  # (line_no_1idx, stripped_tactic, raw_line)
    dependencies: List[str]
    has_sorry: bool
    custom_axioms: List[str]


def _candidate_elan_bin_dirs() -> List[Path]:
    dirs: List[Path] = []
    elan_home = os.environ.get("ELAN_HOME", "").strip()
    if elan_home:
        dirs.append(Path(elan_home) / "bin")
    dirs.append(Path.home() / ".elan" / "bin")
    if os.name == "nt":
        userprofile = os.environ.get("USERPROFILE", "").strip()
        if userprofile:
            dirs.append(Path(userprofile) / ".elan" / "bin")

    unique: List[Path] = []
    seen: set[str] = set()
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _resolve_binary(name: str, env_override: str) -> Optional[str]:
    override = os.environ.get(env_override, "").strip()
    if override:
        p = Path(override)
        if p.is_file():
            return str(p)
        return shutil.which(override)

    found = shutil.which(name)
    if found:
        return found

    exe_names = [f"{name}.exe", name] if os.name == "nt" else [name]
    for bin_dir in _candidate_elan_bin_dirs():
        if not bin_dir.is_dir():
            continue
        for exe in exe_names:
            cand = bin_dir / exe
            if cand.is_file():
                return str(cand)
    return None


def _build_process_env(
    lean_path: Optional[str],
    lake_path: Optional[str],
    elan_path: Optional[str],
) -> Dict[str, str]:
    """Return a process-scoped env copy with discovered Elan/Lean dirs prepended to PATH."""
    env = os.environ.copy()
    extra_dirs: List[str] = []
    for p_str in (lean_path, lake_path, elan_path):
        if p_str:
            parent = str(Path(p_str).resolve().parent)
            if parent not in extra_dirs:
                extra_dirs.append(parent)
    for d in _candidate_elan_bin_dirs():
        if d.is_dir():
            d_str = str(d)
            if d_str not in extra_dirs:
                extra_dirs.append(d_str)

    if extra_dirs:
        cur_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join(extra_dirs + ([cur_path] if cur_path else []))
    return env


def _probe_version(binary_path: str, env: Dict[str, str], timeout_s: float = 5.0) -> Optional[str]:
    try:
        proc = subprocess.run(
            [binary_path, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        if proc.returncode == 0:
            out = (proc.stdout or proc.stderr).strip().splitlines()
            return out[0].strip() if out else None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _detect_leangate_binary() -> Optional[str]:
    override = os.environ.get("ACDSO_LEANGATE_BIN", "").strip()
    if override:
        p = Path(override)
        if p.is_file():
            return str(p)
        return shutil.which(override)
    return shutil.which("leangate")


def detect_lean_toolchain() -> ToolchainCapability:
    """Detect Lean 4, Lake, leangate, and Rust core availability without mutating system PATH."""
    lean_path = _resolve_binary("lean", "ACDSO_LEAN_BIN")
    lake_path = _resolve_binary("lake", "ACDSO_LAKE_BIN")
    elan_path = _resolve_binary("elan", "ACDSO_ELAN_BIN")
    proc_env = _build_process_env(lean_path, lake_path, elan_path)

    lean_version = _probe_version(lean_path, proc_env) if lean_path else None
    lake_version = _probe_version(lake_path, proc_env) if lake_path else None

    lean_available = lean_path is not None
    lake_available = lake_path is not None

    leangate_bin = _detect_leangate_binary()
    leangate_pkg = importlib.util.find_spec("leangate") is not None
    leangate_available = (leangate_bin is not None) or leangate_pkg

    rust_core_available = get_rust_core() is not None
    mode: Literal["lean_toolchain", "native_fallback"] = (
        "lean_toolchain" if lean_available else "native_fallback"
    )

    return ToolchainCapability(
        lean_available=lean_available,
        lake_available=lake_available,
        lean_path=lean_path,
        lake_path=lake_path,
        lean_version=lean_version,
        lake_version=lake_version,
        leangate_available=leangate_available,
        rust_core_available=rust_core_available,
        execution_mode=mode,
    )


def _strip_comments_and_strings_preserve_lines(source: str) -> str:
    """Replace Lean 4 comments (`--`, nested `/- ... -/`) and string literals with spaces, preserving newlines."""
    out: List[str] = []
    n = len(source)
    i = 0
    block_depth = 0
    in_line_comment = False
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
                continue
            if ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if in_string:
            if ch == "\\" and i + 1 < n:
                out.append(" ")
                out.append("\n" if nxt == "\n" else " ")
                i += 2
                continue
            if ch == '"':
                in_string = False
                out.append(" ")
                i += 1
                continue
            out.append("\n" if ch == "\n" else " ")
            i += 1
            continue

        if ch == "-" and nxt == "-":
            in_line_comment = True
            out.append("  ")
            i += 2
            continue
        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue
        if ch == '"':
            in_string = True
            out.append(" ")
            i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _find_lean_dir_for_file(file_path: Path) -> Optional[Path]:
    resolved = file_path.resolve()
    for parent in [resolved.parent, *resolved.parents]:
        if (parent / "lakefile.lean").is_file() or (parent / "lakefile.toml").is_file() or (
            parent / "lean-toolchain"
        ).is_file():
            return parent
    return None


def _resolve_lean_project_dir(lean_dir: Optional[Union[str, Path]] = None) -> Path:
    if lean_dir is not None:
        return Path(lean_dir).resolve()
    env_dir = os.environ.get("ACDSO_LEAN_DIR", "").strip()
    if env_dir:
        return Path(env_dir).resolve()
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "lean"
        if cand.is_dir():
            return cand.resolve()
    return (Path.cwd() / "lean").resolve()


def _parse_lean_declarations(source: str) -> List[_ParsedDecl]:
    clean = _strip_comments_and_strings_preserve_lines(source)
    raw_lines = source.splitlines()
    clean_lines = clean.splitlines()
    n_lines = len(clean_lines)

    file_axioms = _AXIOM_DECL_RE.findall(clean)
    decl_starts: List[Tuple[int, Literal["theorem", "lemma", "def", "example"], str]] = []

    for idx, line in enumerate(clean_lines):
        m = _DECL_START_RE.match(line)
        if m:
            kind_raw = m.group(1)
            kind: Literal["theorem", "lemma", "def", "example"]
            if kind_raw == "lemma":
                kind = "lemma"
            elif kind_raw == "def":
                kind = "def"
            elif kind_raw == "example":
                kind = "example"
            else:
                kind = "theorem"
            rest = m.group(2).strip()
            if kind == "example":
                name = f"example_line_{idx + 1}"
            else:
                id_m = re.match(r"([A-Za-z_][A-Za-z0-9_.']*)", rest)
                name = id_m.group(1) if id_m else f"{kind}_line_{idx + 1}"
            decl_starts.append((idx, kind, name))

    parsed: List[_ParsedDecl] = []
    for pos, (start_idx, kind, name) in enumerate(decl_starts):
        next_start = decl_starts[pos + 1][0] if pos + 1 < len(decl_starts) else n_lines
        end_idx = next_start
        for k in range(start_idx + 1, next_start):
            if _BLOCK_BOUNDARY_RE.match(clean_lines[k]):
                end_idx = k
                break

        block_clean = "\n".join(clean_lines[start_idx:end_idx])
        has_sorry = bool(re.search(r"\b(?:sorry|admit)\b", block_clean))

        # Locate top-level `:=` (outside (), {}, [], ⟨⟩) and optional `by`
        assign_line_idx: Optional[int] = None
        assign_col: Optional[int] = None
        depth = 0
        for k in range(start_idx, end_idx):
            cline = clean_lines[k]
            i_ch = 0
            line_len = len(cline)
            while i_ch < line_len:
                ch = cline[i_ch]
                if ch in "({[⟨":
                    depth += 1
                elif ch in ")}]⟩":
                    if depth > 0:
                        depth -= 1
                elif depth == 0 and ch == ":" and i_ch + 1 < line_len and cline[i_ch + 1] == "=":
                    assign_line_idx = k
                    assign_col = i_ch
                    break
                i_ch += 1
            if assign_line_idx is not None:
                break

        if assign_line_idx is not None and assign_col is not None:
            stmt_parts: List[str] = []
            for k in range(start_idx, assign_line_idx + 1):
                seg = raw_lines[k][:assign_col] if k == assign_line_idx else raw_lines[k]
                stmt_parts.append(seg.strip())
            statement = " ".join(p for p in stmt_parts if p)
        else:
            statement = " ".join(raw_lines[k].strip() for k in range(start_idx, end_idx) if raw_lines[k].strip())

        has_by = False
        by_line_idx: Optional[int] = None
        header_prefix_with_by = ""
        tactics: List[Tuple[int, str, str]] = []

        if assign_line_idx is not None and assign_col is not None:
            after_assign_clean = clean_lines[assign_line_idx][assign_col + 2 :]
            by_m = re.match(r"^\s*by\b(.*)$", after_assign_clean)
            if by_m:
                has_by = True
                by_line_idx = assign_line_idx
                by_pos = clean_lines[assign_line_idx].find("by", assign_col + 2)
                header_lines = raw_lines[:assign_line_idx] + [
                    raw_lines[assign_line_idx][: by_pos + 2]
                ]
                header_prefix_with_by = "\n".join(header_lines)
                inline_tac = by_m.group(1).strip()
                if inline_tac:
                    tactics.append((assign_line_idx + 1, inline_tac, f"  {inline_tac}"))
                tac_start = assign_line_idx + 1
            else:
                tac_start = assign_line_idx + 1
                if not after_assign_clean.strip() and tac_start < end_idx:
                    nxt_by = re.match(r"^\s*by\b(.*)$", clean_lines[tac_start])
                    if nxt_by:
                        has_by = True
                        by_line_idx = tac_start
                        by_pos = clean_lines[tac_start].find("by")
                        header_lines = raw_lines[:tac_start] + [raw_lines[tac_start][: by_pos + 2]]
                        header_prefix_with_by = "\n".join(header_lines)
                        inline_tac = nxt_by.group(1).strip()
                        if inline_tac:
                            tactics.append((tac_start + 1, inline_tac, f"  {inline_tac}"))
                        tac_start += 1

            if has_by:
                raw_tac_entries: List[Tuple[int, int, str, str]] = []
                for k in range(tac_start, end_idx):
                    cleaned = clean_lines[k].strip()
                    if not cleaned:
                        continue
                    indent_len = len(raw_lines[k]) - len(raw_lines[k].lstrip(" "))
                    raw_tac_entries.append((k + 1, indent_len, cleaned, raw_lines[k]))

                if raw_tac_entries:
                    base_indent = min(entry[1] for entry in raw_tac_entries)
                    grouped_clean: List[str] = []
                    grouped_raw: List[str] = []
                    grouped_line = raw_tac_entries[0][0]
                    for line_no, indent_len, cleaned, raw_line in raw_tac_entries:
                        if indent_len <= base_indent and grouped_clean:
                            tactics.append(
                                (grouped_line, "\n".join(grouped_clean), "\n".join(grouped_raw))
                            )
                            grouped_clean = [cleaned]
                            grouped_raw = [raw_line]
                            grouped_line = line_no
                        else:
                            if not grouped_clean:
                                grouped_line = line_no
                            grouped_clean.append(cleaned)
                            grouped_raw.append(raw_line)
                    if grouped_clean:
                        tactics.append(
                            (grouped_line, "\n".join(grouped_clean), "\n".join(grouped_raw))
                        )

        tokens = _IDENT_RE.findall(block_clean)
        deps_set: set[str] = set()
        for tok in tokens:
            base = tok.split(".")[0]
            if tok != name and tok not in _LEAN_KEYWORDS and base not in _LEAN_KEYWORDS:
                deps_set.add(tok)

        used_axioms = [ax for ax in file_axioms if ax in deps_set]

        parsed.append(
            _ParsedDecl(
                theorem_name=name,
                declaration_kind=kind,
                statement=statement,
                start_line=start_idx + 1,
                end_line=end_idx,
                has_by=has_by,
                by_line_idx=by_line_idx,
                header_prefix_with_by=header_prefix_with_by,
                tactics=tactics,
                dependencies=sorted(deps_set),
                has_sorry=has_sorry,
                custom_axioms=sorted(set(used_axioms)),
            )
        )

    return parsed


def _parse_goals_from_data(data: str) -> List[str]:
    text = data.strip()
    if not text or text == "no goals":
        return []
    if text.startswith("unsolved goals"):
        text = text[len("unsolved goals") :].strip()
    if not text or text == "no goals":
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    return blocks


def _run_lean_json_stdin(
    code: str,
    cap: ToolchainCapability,
    lean_dir: Optional[Path],
    timeout_s: float = 15.0,
) -> Tuple[int, List[Dict[str, Any]], str]:
    """Execute ephemeral Lean 4 check via stdin (`--json --stdin`) without touching disk files."""
    if not cap.lean_path:
        return -1, [], "lean binary not found"

    proc_env = _build_process_env(cap.lean_path, cap.lake_path, None)
    build_lib = (lean_dir / ".lake" / "build" / "lib" / "lean") if lean_dir is not None else None
    has_built_lib = build_lib is not None and build_lib.is_dir()
    if has_built_lib and build_lib is not None:
        existing_lp = proc_env.get("LEAN_PATH", "")
        proc_env["LEAN_PATH"] = (
            f"{build_lib}{os.pathsep}{existing_lp}" if existing_lp else str(build_lib)
        )

    use_lake_env = (
        cap.lake_available
        and cap.lake_path is not None
        and lean_dir is not None
        and ((lean_dir / "lakefile.lean").is_file() or (lean_dir / "lakefile.toml").is_file())
    )

    cmd: List[str]
    if has_built_lib:
        cmd = [cap.lean_path, "--json", "--stdin"]
    elif use_lake_env and cap.lake_path is not None:
        cmd = [cap.lake_path, "env", cap.lean_path, "--json", "--stdin"]
    else:
        cmd = [cap.lean_path, "--json", "--stdin"]

    cwd = str(lean_dir) if (lean_dir is not None and lean_dir.is_dir()) else None
    try:
        proc = subprocess.run(
            cmd,
            input=code,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=proc_env,
            cwd=cwd,
            timeout=timeout_s,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return -1, [], str(exc)

    # If `lake env` failed due to unbuilt imports/lake config, retry direct `lean --json --stdin`
    if not has_built_lib and use_lake_env and proc.returncode != 0 and not proc.stdout.strip() and "unknown" in proc.stderr.lower():
        try:
            proc = subprocess.run(
                [cap.lean_path, "--json", "--stdin"],
                input=code,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=proc_env,
                cwd=cwd,
                timeout=timeout_s,
                check=False,
                creationflags=no_window_creationflags(),
                startupinfo=no_window_startupinfo(),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return -1, [], str(exc)

    messages: List[Dict[str, Any]] = []
    for raw_line in proc.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                messages.append(obj)
        except json.JSONDecodeError:
            continue

    return proc.returncode, messages, proc.stderr


def _extract_compiler_steps_for_decl(
    decl: _ParsedDecl,
    cap: ToolchainCapability,
    lean_dir: Optional[Path],
    timeout_s: float = 15.0,
) -> Optional[List[ProofStepRecord]]:
    """Run ephemeral stdin Lean 4 compiler trace for a single `:= by` declaration."""
    if not decl.has_by or not decl.header_prefix_with_by or not decl.tactics:
        return None

    # Only inject per-tactic `trace_state` when all tactic lines are simple sequential tactics
    can_instrument_all = all(
        not tac.startswith(("·", "|", "case ", ".")) for _, tac, _ in decl.tactics
    )
    if can_instrument_all:
        lines: List[str] = [decl.header_prefix_with_by]
        base_lines = len(decl.header_prefix_with_by.splitlines())
        probe_line_to_idx: Dict[int, int] = {}
        cur_line = base_lines

        for idx, (_, _, raw_tac) in enumerate(decl.tactics):
            first_line = raw_tac.splitlines()[0] if raw_tac else ""
            indent_m = re.match(r"^(\s*)", first_line)
            indent = indent_m.group(1) if indent_m and indent_m.group(1) else "  "
            cur_line += 1
            probe_line_to_idx[cur_line] = idx
            lines.append(f"{indent}trace_state")
            tac_lines = raw_tac.splitlines()
            for tline in tac_lines:
                cur_line += 1
                lines.append(tline if tline.strip() else f"{indent}")

        code = "\n".join(lines) + "\n"

        rc, msgs, _ = _run_lean_json_stdin(code, cap, lean_dir, timeout_s=timeout_s)
        errors = [m for m in msgs if m.get("severity") == "error"]
        if not errors:
            goals_at_step: Dict[int, List[str]] = {}
            for m in msgs:
                if m.get("severity") == "information":
                    pos = m.get("pos")
                    if isinstance(pos, dict):
                        ln = int(pos.get("line", -1))
                        if ln in probe_line_to_idx:
                            step_i = probe_line_to_idx[ln]
                            goals_at_step[step_i] = _parse_goals_from_data(str(m.get("data", "")))

            if goals_at_step:
                records: List[ProofStepRecord] = []
                n_tacs = len(decl.tactics)
                for idx, (orig_line, tac_txt, _) in enumerate(decl.tactics):
                    g_before = goals_at_step.get(idx, [])
                    if idx + 1 < n_tacs:
                        g_after = goals_at_step.get(idx + 1, [])
                    else:
                        g_after = [] if (rc == 0 and not decl.has_sorry) else g_before
                    status: Literal["progressed", "solved", "error", "static_parsed"] = (
                        "solved" if (idx == n_tacs - 1 and not g_after and rc == 0 and not decl.has_sorry) else "progressed"
                    )
                    records.append(
                        ProofStepRecord(
                            step_index=idx,
                            tactic=tac_txt,
                            line_number=orig_line,
                            goals_before=g_before,
                            goals_after=g_after,
                            status=status,
                        )
                    )
                return records

    # Fallback: probe initial goal via `trace_state; sorry`
    probe_init = f"{decl.header_prefix_with_by}\n  trace_state\n  sorry\n"
    _, init_msgs, _ = _run_lean_json_stdin(probe_init, cap, lean_dir, timeout_s=timeout_s)
    init_errors = [m for m in init_msgs if m.get("severity") == "error"]
    if init_errors:
        return None

    init_goals: List[str] = []
    for m in init_msgs:
        if m.get("severity") == "information":
            parsed = _parse_goals_from_data(str(m.get("data", "")))
            if parsed:
                init_goals = parsed
                break

    if not init_goals:
        return None

    records_fallback: List[ProofStepRecord] = []
    n_tacs = len(decl.tactics)
    for idx, (orig_line, tac_txt, _) in enumerate(decl.tactics):
        fb_before = init_goals if idx == 0 else []
        fb_after: List[str] = []
        status_fb: Literal["progressed", "solved", "error", "static_parsed"] = (
            "solved" if (idx == n_tacs - 1 and not decl.has_sorry) else "progressed"
        )
        records_fallback.append(
            ProofStepRecord(
                step_index=idx,
                tactic=tac_txt,
                line_number=orig_line,
                goals_before=fb_before,
                goals_after=fb_after,
                status=status_fb,
            )
        )
    return records_fallback


def extract_proof_states(
    source_or_path: Union[str, Path],
    use_lean_repl: bool = True,
    lean_dir: Optional[Union[str, Path]] = None,
) -> List[ProofStateRecord]:
    """Extract structured declaration and proof-step records from a Lean 4 file or source string."""
    resolved_lean_dir: Optional[Path] = Path(lean_dir).resolve() if lean_dir is not None else None
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str)
        and "\n" not in source_or_path
        and Path(source_or_path).is_file()
    ):
        p = Path(source_or_path)
        source_text = p.read_text(encoding="utf-8")
        file_path_str = str(p)
        if resolved_lean_dir is None:
            resolved_lean_dir = _find_lean_dir_for_file(p)
    else:
        source_text = str(source_or_path)
        file_path_str = "<inline>"

    decls = _parse_lean_declarations(source_text)
    cap: Optional[ToolchainCapability] = detect_lean_toolchain() if use_lean_repl else None

    records: List[ProofStateRecord] = []
    for decl in decls:
        compiler_steps: Optional[List[ProofStepRecord]] = None
        if cap is not None and cap.lean_available and decl.has_by and decl.tactics:
            compiler_steps = _extract_compiler_steps_for_decl(decl, cap, resolved_lean_dir)

        if compiler_steps is not None:
            steps = compiler_steps
            goal_source: Literal["lean_compiler", "static_ast_analysis"] = "lean_compiler"
        else:
            steps = [
                ProofStepRecord(
                    step_index=idx,
                    tactic=tac_txt,
                    line_number=orig_line,
                    goals_before=[decl.statement] if idx == 0 else [],
                    goals_after=[],
                    status="static_parsed",
                )
                for idx, (orig_line, tac_txt, _) in enumerate(decl.tactics)
            ]
            goal_source = "static_ast_analysis"

        records.append(
            ProofStateRecord(
                file_path=file_path_str,
                theorem_name=decl.theorem_name,
                declaration_kind=decl.declaration_kind,
                statement=decl.statement,
                tactics=[tac for _, tac, _ in decl.tactics],
                proof_steps=steps,
                dependencies=decl.dependencies,
                has_sorry=decl.has_sorry,
                custom_axioms=decl.custom_axioms,
                goal_source=goal_source,
            )
        )

    return records


def export_proof_dataset(
    lean_dir: Optional[Union[str, Path]] = None,
    output_jsonl_path: Optional[Union[str, Path]] = None,
    use_lean_repl: bool = True,
) -> List[Dict[str, Any]]:
    """Extract proof-state records across a Lean 4 project and optionally write UTF-8 JSONL."""
    project_dir = _resolve_lean_project_dir(lean_dir).resolve()
    if not project_dir.is_dir():
        raise FileNotFoundError(f"Lean project directory does not exist: {project_dir}")

    lean_files = sorted(
        p for p in project_dir.rglob("*.lean") if ".lake" not in p.parts
    )

    dataset: List[Dict[str, Any]] = []
    for lf in lean_files:
        recs = extract_proof_states(lf, use_lean_repl=use_lean_repl, lean_dir=project_dir)
        for rec in recs:
            dataset.append(rec.to_dict())

    if output_jsonl_path is not None:
        out_path = Path(output_jsonl_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            for item in dataset:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    return dataset


class LeanInteractiveEnv:
    """Interactive tactic-stepping environment backed by Lean 4 stdin or static fallback."""

    def __init__(
        self,
        lean_dir: Optional[Union[str, Path]] = None,
        source_file: Optional[Union[str, Path]] = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.lean_dir: Path = _resolve_lean_project_dir(lean_dir)
        self.source_file: Optional[Path] = Path(source_file) if source_file is not None else None
        self.timeout_s: float = float(timeout_s)
        self._cap: Optional[ToolchainCapability] = None
        self._active_decl: Optional[_ParsedDecl] = None
        self._applied_tactics: List[str] = []
        self._current_goals: List[str] = []
        self._step_index: int = 0
        self._theorem_name: str = ""

    def _find_declaration(self, theorem_name: str) -> _ParsedDecl:
        candidates: List[Path] = []
        if self.source_file is not None:
            p = self.source_file
            if not p.is_file() and (self.lean_dir / p).is_file():
                p = self.lean_dir / p
            if not p.is_file():
                raise FileNotFoundError(f"Lean source file not found: {self.source_file}")
            candidates = [p]
        else:
            if not self.lean_dir.is_dir():
                raise FileNotFoundError(f"Lean directory not found: {self.lean_dir}")
            candidates = sorted(
                p for p in self.lean_dir.rglob("*.lean") if ".lake" not in p.parts
            )

        for path in candidates:
            src = path.read_text(encoding="utf-8")
            for decl in _parse_lean_declarations(src):
                if decl.theorem_name == theorem_name:
                    return decl
        raise ValueError(f"Theorem {theorem_name!r} not found in Lean sources.")

    def reset(self, theorem_name: str) -> LeanInteractiveStep:
        """Reset the environment to the initial goal state of `theorem_name`."""
        self._cap = detect_lean_toolchain()
        decl = self._find_declaration(theorem_name)
        self._active_decl = decl
        self._theorem_name = theorem_name
        self._applied_tactics = []
        self._step_index = 0

        if self._cap.lean_available and decl.header_prefix_with_by:
            probe_buf = f"{decl.header_prefix_with_by}\n  trace_state\n  sorry\n"
            _, msgs, stderr_txt = _run_lean_json_stdin(
                probe_buf, self._cap, self.lean_dir, timeout_s=self.timeout_s
            )
            errors = [
                str(m.get("data", ""))
                for m in msgs
                if m.get("severity") == "error"
            ]
            goals: List[str] = []
            for m in msgs:
                if m.get("severity") == "information":
                    parsed = _parse_goals_from_data(str(m.get("data", "")))
                    if parsed:
                        goals = parsed
                        break

            self._current_goals = goals
            err_str = "; ".join(errors) if (errors and not goals) else None
            if err_str is None and not goals and stderr_txt.strip() and "error" in stderr_txt.lower():
                err_str = stderr_txt.strip()

            return LeanInteractiveStep(
                step_index=0,
                tactic="",
                goals=list(goals),
                reward=-1.0 if err_str else 0.0,
                done=False,
                error=err_str,
                goal_source="lean_compiler",
                info={
                    "theorem_name": theorem_name,
                    "lean_available": True,
                    "statement": decl.statement,
                },
            )

        static_goals = [decl.statement] if decl.statement else []
        self._current_goals = static_goals
        return LeanInteractiveStep(
            step_index=0,
            tactic="",
            goals=list(static_goals),
            reward=0.0,
            done=False,
            error=None,
            goal_source="static_ast_analysis",
            info={
                "theorem_name": theorem_name,
                "lean_available": False,
                "statement": decl.statement,
            },
        )

    def step(self, tactic: str) -> LeanInteractiveStep:
        """Apply one tactic against the active theorem and return the resulting proof state."""
        if self._active_decl is None or self._cap is None:
            raise RuntimeError("LeanInteractiveEnv.reset(theorem_name) must be called before step().")

        tac = tactic.strip()
        self._step_index += 1
        cur_goal_source: Literal["lean_compiler", "static_ast_analysis"] = (
            "lean_compiler" if self._cap.lean_available else "static_ast_analysis"
        )
        if not tac:
            return LeanInteractiveStep(
                step_index=self._step_index,
                tactic=tac,
                goals=list(self._current_goals),
                reward=-1.0,
                done=False,
                error="Tactic string must be non-empty.",
                goal_source=cur_goal_source,
                info={"theorem_name": self._theorem_name, "lean_available": self._cap.lean_available},
            )

        clean_tac = _strip_comments_and_strings_preserve_lines(tac)
        forbidden_hits = [
            tok_name
            for tok_name, pat in _FORBIDDEN_STEP_PATTERNS
            if pat.search(clean_tac)
        ]
        if forbidden_hits:
            return LeanInteractiveStep(
                step_index=self._step_index,
                tactic=tac,
                goals=list(self._current_goals),
                reward=-1.0,
                done=False,
                error=f"Forbidden tactic rejected: {', '.join(forbidden_hits)}",
                goal_source=cur_goal_source,
                info={"theorem_name": self._theorem_name, "lean_available": self._cap.lean_available},
            )

        if not (self._cap.lean_available and self._active_decl.header_prefix_with_by):
            return LeanInteractiveStep(
                step_index=self._step_index,
                tactic=tac,
                goals=list(self._current_goals),
                reward=0.0,
                done=False,
                error=None,
                goal_source="static_ast_analysis",
                info={
                    "theorem_name": self._theorem_name,
                    "lean_available": False,
                    "static_tactics": [t for _, t, _ in self._active_decl.tactics],
                },
            )

        candidate = self._applied_tactics + [tac]
        tac_block = "\n".join(f"  {t}" for t in candidate)

        # 1. Check whether candidate tactics complete the proof cleanly without sorry
        complete_buf = f"{self._active_decl.header_prefix_with_by}\n{tac_block}\n"
        rc_done, msgs_done, _ = _run_lean_json_stdin(
            complete_buf, self._cap, self.lean_dir, timeout_s=self.timeout_s
        )
        done_sorry = [
            str(m.get("data", "")).strip()
            for m in msgs_done
            if "uses 'sorry'" in str(m.get("data", "")).lower()
            or re.search(r"\bsorry\b", str(m.get("data", "")).lower()) is not None
        ]
        if done_sorry:
            return LeanInteractiveStep(
                step_index=self._step_index,
                tactic=tac,
                goals=list(self._current_goals),
                reward=-1.0,
                done=False,
                error=f"Proof step rejected: diagnostic reported sorry ({'; '.join(done_sorry)})",
                goal_source="lean_compiler",
                info={"theorem_name": self._theorem_name, "lean_available": True},
            )
        done_errors = [m for m in msgs_done if m.get("severity") == "error"]
        done_unsolved = [
            m
            for m in msgs_done
            if "unsolved goals" in str(m.get("data", "")).lower()
        ]
        if rc_done == 0 and not done_errors and not done_unsolved:
            self._applied_tactics = candidate
            self._current_goals = []
            return LeanInteractiveStep(
                step_index=self._step_index,
                tactic=tac,
                goals=[],
                reward=1.0,
                done=True,
                error=None,
                goal_source="lean_compiler",
                info={"theorem_name": self._theorem_name, "lean_available": True},
            )

        # 2. Otherwise probe remaining goals with ephemeral `trace_state` + `sorry`
        probe_buf = f"{self._active_decl.header_prefix_with_by}\n{tac_block}\n  trace_state\n  sorry\n"
        _, msgs_probe, _ = _run_lean_json_stdin(
            probe_buf, self._cap, self.lean_dir, timeout_s=self.timeout_s
        )
        probe_errors = [
            str(m.get("data", "")).strip()
            for m in msgs_probe
            if m.get("severity") == "error"
        ]
        if probe_errors:
            return LeanInteractiveStep(
                step_index=self._step_index,
                tactic=tac,
                goals=list(self._current_goals),
                reward=-1.0,
                done=False,
                error="; ".join(probe_errors),
                goal_source="lean_compiler",
                info={"theorem_name": self._theorem_name, "lean_available": True},
            )

        goals: List[str] = []
        for m in msgs_probe:
            if m.get("severity") == "information":
                parsed = _parse_goals_from_data(str(m.get("data", "")))
                if parsed:
                    goals = parsed
        self._applied_tactics = candidate
        self._current_goals = goals
        is_done = len(goals) == 0
        return LeanInteractiveStep(
            step_index=self._step_index,
            tactic=tac,
            goals=list(goals),
            reward=1.0 if is_done else 0.0,
            done=is_done,
            error=None,
            goal_source="lean_compiler",
            info={"theorem_name": self._theorem_name, "lean_available": True},
        )


def _scan_file_hygiene(
    file_path: Path,
    rel_name: str,
) -> Tuple[List[str], int, List[Dict[str, Any]], List[str]]:
    source = file_path.read_text(encoding="utf-8")
    clean = _strip_comments_and_strings_preserve_lines(source)
    clean_lines = clean.splitlines()
    raw_lines = source.splitlines()

    sorry_count = 0
    forbidden: List[Dict[str, Any]] = []

    for line_idx, cline in enumerate(clean_lines):
        line_no = line_idx + 1
        raw_ctx = raw_lines[line_idx].strip() if line_idx < len(raw_lines) else ""
        for tok_name, pat in _FORBIDDEN_TOKEN_PATTERNS:
            matches = list(pat.finditer(cline))
            if matches:
                if tok_name in ("sorry", "admit"):
                    sorry_count += len(matches)
                for _ in matches:
                    forbidden.append(
                        {
                            "file": rel_name,
                            "line": line_no,
                            "token": tok_name,
                            "context": raw_ctx,
                        }
                    )

        ax_m = _AXIOM_DECL_RE.match(cline)
        if ax_m:
            forbidden.append(
                {
                    "file": rel_name,
                    "line": line_no,
                    "token": f"axiom:{ax_m.group(1)}",
                    "context": raw_ctx,
                }
            )

    decls = _parse_lean_declarations(source)
    theorems = [d.theorem_name for d in decls if d.declaration_kind in ("theorem", "lemma")]
    custom_axioms = _AXIOM_DECL_RE.findall(clean)
    return theorems, sorry_count, forbidden, custom_axioms


def _parse_axioms_output(text: str) -> List[str]:
    """Return any non-standard axioms found in `#print axioms` output."""
    non_standard: List[str] = []
    for m in _AXIOMS_OUTPUT_RE.finditer(text):
        raw_list = m.group(2).strip()
        if not raw_list:
            continue
        for item in raw_list.split(","):
            ax = item.strip()
            if ax and ax not in _STANDARD_LEAN_AXIOMS and ax not in non_standard:
                non_standard.append(ax)
    return non_standard


def verify_lean_project(
    lean_dir: Optional[Union[str, Path]] = None,
    run_lake_build: bool = True,
    use_leangate_cli: bool = True,
) -> LeanVerificationReport:
    """Verify Lean 4 project hygiene, optional `lake build`, `#print axioms`, and `leangate` hooks."""
    project_dir = _resolve_lean_project_dir(lean_dir).resolve()
    cap = detect_lean_toolchain()

    files_checked: List[str] = []
    theorems_verified: List[str] = []
    sorry_count = 0
    forbidden_tokens: List[Dict[str, Any]] = []
    custom_axioms: List[str] = []
    diagnostics: List[str] = []

    if project_dir.is_dir():
        lean_files = sorted(
            p for p in project_dir.rglob("*.lean") if ".lake" not in p.parts
        )
        for lf in lean_files:
            rel = lf.relative_to(project_dir).as_posix()
            files_checked.append(rel)
            thms, s_cnt, forb, axs = _scan_file_hygiene(lf, rel)
            theorems_verified.extend(thms)
            sorry_count += s_cnt
            forbidden_tokens.extend(forb)
            for ax in axs:
                if ax not in custom_axioms:
                    custom_axioms.append(ax)
    else:
        diagnostics.append(f"Lean directory not found: {project_dir}")

    lean_compiled = False
    lean_stdout = ""
    lean_stderr = ""
    mode: Literal["lean_toolchain_and_hygiene", "native_hygiene_only"] = "native_hygiene_only"

    proc_env = _build_process_env(cap.lean_path, cap.lake_path, None)
    has_lakefile = project_dir.is_dir() and (
        (project_dir / "lakefile.lean").is_file() or (project_dir / "lakefile.toml").is_file()
    )

    if (
        run_lake_build
        and cap.lean_available
        and cap.lake_available
        and cap.lake_path is not None
        and has_lakefile
    ):
        mode = "lean_toolchain_and_hygiene"
        try:
            proc = subprocess.run(
                [cap.lake_path, "build"],
                cwd=str(project_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=proc_env,
                timeout=120.0,
                check=False,
                creationflags=no_window_creationflags(),
                startupinfo=no_window_startupinfo(),
            )
            lean_stdout = proc.stdout or ""
            lean_stderr = proc.stderr or ""
            lean_compiled = proc.returncode == 0
            if not lean_compiled:
                diagnostics.append(f"lake build exited with code {proc.returncode}")
        except (OSError, subprocess.SubprocessError) as exc:
            lean_compiled = False
            diagnostics.append(f"lake build failed: {exc}")

        # Audit `#print axioms` output when build succeeds
        if lean_compiled and cap.lean_path is not None:
            combined_out = f"{lean_stdout}\n{lean_stderr}"
            axiom_audit_file = (project_dir / "AcdsoFormal" / "AxiomAudit.lean").resolve()
            if axiom_audit_file.is_file():
                try:
                    audit_rel = axiom_audit_file.relative_to(project_dir).as_posix()
                    ax_proc = subprocess.run(
                        [cap.lake_path, "env", cap.lean_path, audit_rel],
                        cwd=str(project_dir),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        env=proc_env,
                        timeout=30.0,
                        check=False,
                        creationflags=no_window_creationflags(),
                        startupinfo=no_window_startupinfo(),
                    )
                    ax_out = f"{ax_proc.stdout}\n{ax_proc.stderr}"
                    combined_out = f"{combined_out}\n{ax_out}"
                    if ax_out.strip():
                        lean_stdout = f"{lean_stdout}\n{ax_proc.stdout}".strip()
                    if ax_proc.returncode != 0:
                        lean_compiled = False
                        diagnostics.append(
                            f"AxiomAudit.lean exited with code {ax_proc.returncode}"
                        )
                except (OSError, subprocess.SubprocessError) as exc:
                    diagnostics.append(f"AxiomAudit execution error: {exc}")

            for non_std_ax in _parse_axioms_output(combined_out):
                if non_std_ax not in custom_axioms:
                    custom_axioms.append(non_std_ax)

            if "sorryAx" in combined_out and "sorryAx" not in custom_axioms:
                custom_axioms.append("sorryAx")

    if use_leangate_cli and cap.leangate_available:
        leangate_bin = _detect_leangate_binary()
        if leangate_bin is not None:
            try:
                lg_proc = subprocess.run(
                    [leangate_bin, "--version"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=proc_env,
                    timeout=10.0,
                    check=False,
                    creationflags=no_window_creationflags(),
                    startupinfo=no_window_startupinfo(),
                )
                lg_msg = (lg_proc.stdout or lg_proc.stderr).strip()
                if lg_msg:
                    diagnostics.append(f"leangate CLI: {lg_msg}")
            except (OSError, subprocess.SubprocessError) as exc:
                diagnostics.append(f"leangate CLI probe error: {exc}")
        else:
            diagnostics.append("leangate Python module available")

    lake_required = (
        run_lake_build
        and cap.lean_available
        and cap.lake_available
        and has_lakefile
    )
    passed = (
        len(files_checked) > 0
        and sorry_count == 0
        and len(forbidden_tokens) == 0
        and len(custom_axioms) == 0
        and ((not lake_required) or lean_compiled)
    )

    return LeanVerificationReport(
        passed=passed,
        mode=mode,
        lean_compiled=lean_compiled,
        files_checked=files_checked,
        theorems_verified=theorems_verified,
        sorry_count=sorry_count,
        forbidden_tokens=forbidden_tokens,
        custom_axioms=custom_axioms,
        diagnostics=diagnostics,
        lean_stdout=lean_stdout,
        lean_stderr=lean_stderr,
        capability=cap,
    )


__all__ = [
    "detect_lean_toolchain",
    "extract_proof_states",
    "export_proof_dataset",
    "LeanInteractiveEnv",
    "verify_lean_project",
]
