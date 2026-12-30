"""Isolated Git ratchet workspace & SHA-256 oracle integrity verification.

Supports two backends:
1. **Default — Standalone Per-Session Local Git Repo**:
   Created at ``<local_root>/autoresearch/sessions/<session_id>/workspace/`` via
   ``git init`` on branch ``autoresearch/<domain>/<session_id>`` with zero remote and
   an isolated empty ``core.hooksPath``. Works 100% identically inside Windows MSI,
   macOS PKG, Linux DEB, pip library installs, and hermetic pytest runs — with ZERO
   ``.git`` lock contention against ``d:\\harfile\\acdso`` or ``.githooks/post-commit``.
2. **Opt-In — Repository Worktree Backend** (``use_worktree_mode=True``):
   Verifies ``verify_repository_boundary(repo_root, expected_remote_slug)`` before
   creating an isolated worktree and sets ``ACDSO_SKIP_POST_COMMIT=1`` on trial commits.

Hard mechanical gates enforced on every trial:
- Pre-trial AND post-trial SHA-256 verification of all immutable oracle/dataset files.
- Strict ``git diff --name-only`` + ``git status --porcelain`` single-file gate
  ensuring ONLY ``mutable_target_relpath`` was modified.
- Clean UTF-8 ``git commit -F`` commits on ``keep`` and exact rollback on ``discard`` /
  ``crash`` / ``timeout`` / ``policy_violation`` without ever deleting ``results.tsv``.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from acdso._subprocess import no_window_creationflags
from acdso.autoresearch.spec import sanitize_clean_text


class GitRatchetError(RuntimeError):
    """Raised when Git ratchet initialization, commit, or rollback fails."""


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using streaming 64 KiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_oracle_manifest(paths: Sequence[Path]) -> Dict[str, str]:
    """Build a canonical ``{resolved_posix_path: sha256}`` manifest for immutable files."""
    manifest: Dict[str, str] = {}
    for p in paths:
        rp = p.resolve()
        if rp.is_file():
            manifest[rp.as_posix()] = compute_file_sha256(rp)
    return manifest


def manifest_digest(manifest: Mapping[str, str]) -> str:
    """Deterministic aggregate SHA-256 over an oracle manifest."""
    h = hashlib.sha256()
    for k in sorted(manifest.keys()):
        h.update(f"{k}={manifest[k]}\n".encode("utf-8"))
    return h.hexdigest()


def verify_oracle_manifest(manifest: Mapping[str, str]) -> Tuple[bool, List[str]]:
    """Verify every immutable oracle/dataset file still matches its locked SHA-256 digest."""
    drifts: List[str] = []
    for raw_path, expected_sha in sorted(manifest.items()):
        p = Path(raw_path)
        if not p.is_file():
            drifts.append(f"Immutable oracle file missing: {raw_path}")
            continue
        actual_sha = compute_file_sha256(p)
        if actual_sha != expected_sha:
            drifts.append(
                f"Immutable oracle tampered ({raw_path}): expected {expected_sha[:12]}, got {actual_sha[:12]}"
            )
    return len(drifts) == 0, drifts


def _run_git(
    cwd: Path,
    args: Sequence[str],
    *,
    extra_env: Optional[Mapping[str, str]] = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["ACDSO_SKIP_POST_COMMIT"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
        creationflags=no_window_creationflags(),
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        raise GitRatchetError(f"git {' '.join(args)} failed in {cwd}: {detail}")
    return proc


class GitRatchetWorkspace:
    """Manages an isolated Git ratchet repository (standalone by default, opt-in worktree)."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        branch_name: str,
        mutable_target_relpath: str,
        use_worktree_mode: bool = False,
        repo_root: Optional[Path] = None,
        expected_remote_slug: str = "oyesanyf/acdso",
    ) -> None:
        self.workspace_dir: Path = workspace_dir.resolve()
        self.branch_name: str = sanitize_clean_text(branch_name).replace(" ", "_")
        self.mutable_target_relpath: str = Path(mutable_target_relpath).as_posix()
        self.use_worktree_mode: bool = bool(use_worktree_mode)
        self.repo_root: Optional[Path] = repo_root.resolve() if repo_root is not None else None
        self.expected_remote_slug: str = expected_remote_slug
        self._empty_hooks_dir: Path = self.workspace_dir.parent / ".empty_git_hooks"

    @property
    def target_path(self) -> Path:
        return self.workspace_dir / self.mutable_target_relpath

    def initialize(
        self,
        *,
        initial_files: Mapping[str, str],
        commit_message: str = "chore(autoresearch): initialize baseline workspace",
    ) -> str:
        """Initialize the isolated Git workspace and commit initial files."""
        self.workspace_dir.parent.mkdir(parents=True, exist_ok=True)
        self._empty_hooks_dir.mkdir(parents=True, exist_ok=True)

        if self.use_worktree_mode:
            if self.repo_root is None:
                raise GitRatchetError("use_worktree_mode=True requires repo_root.")
            from acdso.swarm.publisher import verify_repository_boundary

            verify_repository_boundary(
                self.repo_root,
                expected_remote_slug=self.expected_remote_slug,
            )
            if not (self.workspace_dir / ".git").exists():
                if self.workspace_dir.exists():
                    shutil.rmtree(self.workspace_dir)
                _run_git(
                    self.repo_root,
                    ["worktree", "add", "-B", self.branch_name, str(self.workspace_dir), "HEAD"],
                )
        else:
            self.workspace_dir.mkdir(parents=True, exist_ok=True)
            if not (self.workspace_dir / ".git").exists():
                proc = _run_git(self.workspace_dir, ["init", "-b", self.branch_name], check=False)
                if proc.returncode != 0:
                    _run_git(self.workspace_dir, ["init"])
                    _run_git(self.workspace_dir, ["checkout", "-B", self.branch_name])

        _run_git(self.workspace_dir, ["config", "user.name", "ACDSO Autoresearch"])
        _run_git(self.workspace_dir, ["config", "user.email", "acdso-autoresearch@local"])
        _run_git(self.workspace_dir, ["config", "commit.gpgsign", "false"])
        _run_git(self.workspace_dir, ["config", "core.longpaths", "true"])
        _run_git(self.workspace_dir, ["config", "core.hooksPath", str(self._empty_hooks_dir)])

        gitignore_path = self.workspace_dir / ".gitignore"
        gitignore_lines = [
            "results.tsv",
            "__pycache__/",
            "*.pyc",
            "*.pyo",
            "*.log",
            ".acdso_tmp/",
            "sandbox_tmp_*/",
        ]
        if not gitignore_path.is_file():
            gitignore_path.write_text("\n".join(gitignore_lines) + "\n", encoding="utf-8")

        to_stage: List[str] = [".gitignore"]
        for rel, content in initial_files.items():
            rel_posix = Path(rel).as_posix()
            dst = self.workspace_dir / rel_posix
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(sanitize_clean_text(content), encoding="utf-8")
            to_stage.append(rel_posix)

        if not self.has_head():
            _run_git(self.workspace_dir, ["add", "--", *sorted(set(to_stage))])
            self._commit_with_file(commit_message)
        else:
            # Ensure initial files are committed cleanly if changed
            status = _run_git(self.workspace_dir, ["status", "--porcelain"]).stdout.strip()
            if status:
                _run_git(self.workspace_dir, ["add", "--", *sorted(set(to_stage))])
                self._commit_with_file(commit_message)

        return self.head_sha()

    def has_head(self) -> bool:
        proc = _run_git(self.workspace_dir, ["rev-parse", "--verify", "HEAD"], check=False)
        return proc.returncode == 0

    def head_sha(self) -> str:
        if not self.has_head():
            return "uncommitted"
        return _run_git(self.workspace_dir, ["rev-parse", "HEAD"]).stdout.strip()

    def read_target(self) -> str:
        return self.target_path.read_text(encoding="utf-8")

    def write_target(self, content: str) -> None:
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        self.target_path.write_text(sanitize_clean_text(content), encoding="utf-8")

    def verify_single_file_diff(self) -> Tuple[bool, List[str]]:
        """Enforce Karpathy's single-mutable-file invariant via ``git diff`` & ``git status``."""
        changed: List[str] = []
        diff_proc = _run_git(self.workspace_dir, ["diff", "--name-only", "HEAD"])
        for ln in diff_proc.stdout.splitlines():
            p = ln.strip().replace("\\", "/")
            if p and p not in changed:
                changed.append(p)

        untracked_proc = _run_git(
            self.workspace_dir,
            ["ls-files", "--others", "--exclude-standard"],
        )
        for ln in untracked_proc.stdout.splitlines():
            p = ln.strip().replace("\\", "/")
            if p and p not in changed:
                changed.append(p)

        disallowed = [
            p
            for p in changed
            if p != self.mutable_target_relpath and p != "results.tsv"
        ]
        return len(disallowed) == 0, disallowed

    def _commit_with_file(self, message: str) -> str:
        clean_msg = sanitize_clean_text(message).strip() or "chore(autoresearch): ratchet update"
        with tempfile.TemporaryDirectory(prefix="acdso_gitmsg_") as td:
            msg_file = Path(td) / "COMMIT_MSG.txt"
            msg_file.write_text(clean_msg + "\n", encoding="utf-8")
            _run_git(self.workspace_dir, ["commit", "-F", str(msg_file)])
        return self.head_sha()

    def commit_keep(self, message: str) -> str:
        """Verify single-file invariant, stage ONLY ``mutable_target_relpath``, and commit."""
        ok, disallowed = self.verify_single_file_diff()
        if not ok:
            raise GitRatchetError(
                f"Single-file diff invariant violated; unexpected modified/untracked files: {disallowed}"
            )
        _run_git(self.workspace_dir, ["add", "--", self.mutable_target_relpath])
        # Check if anything actually changed relative to HEAD
        staged = _run_git(self.workspace_dir, ["diff", "--cached", "--name-only"]).stdout.strip()
        if not staged:
            return self.head_sha()
        return self._commit_with_file(message)

    def rollback_discard(self) -> str:
        """Revert ``mutable_target_relpath`` to HEAD and remove stray untracked files (preserving results.tsv)."""
        if self.has_head():
            _run_git(self.workspace_dir, ["checkout", "HEAD", "--", self.mutable_target_relpath], check=False)
            # Revert any accidentally modified tracked file too
            _run_git(self.workspace_dir, ["checkout", "HEAD", "--", "."], check=False)
        untracked = _run_git(
            self.workspace_dir,
            ["ls-files", "--others", "--exclude-standard"],
            check=False,
        ).stdout.splitlines()
        for rel in untracked:
            rel_clean = rel.strip().replace("\\", "/")
            if not rel_clean or rel_clean == "results.tsv" or rel_clean == ".gitignore":
                continue
            target = (self.workspace_dir / rel_clean).resolve()
            try:
                target.relative_to(self.workspace_dir)
            except ValueError:
                continue
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            elif target.is_file():
                target.unlink(missing_ok=True)
        return self.head_sha()
