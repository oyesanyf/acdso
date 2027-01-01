"""Dual Local + Repository Report Publisher with Strict Repository Boundary Guard.

Writes every verified scientific report (strict RFC 8259 JSON, Markdown, standalone
HTML5, and publication PNG/SVG figures) to BOTH:
1. Local persistent archive: ``<local_root>/reports/<track>/<run_id>/``
2. Git repository archive: ``<repo_root>/reports/runs/autonomous_24x7/<track>/<run_id>/``
   plus ``<repo_root>/docs/autonomous_discoveries/DISCOVERY_LOG.md``,
   ``latest_digest.json``, and ``latest_digest.html``.

Safety invariants:
- Fail-closed repository boundary verification (``git rev-parse --show-toplevel`` and
  ``git remote get-url origin``) before any git staging, commit, or push.
- Refuses raw astronomical/HEP binaries (``.fits``, ``.root``, ``.sqlite3``, etc.) and
  any artifact exceeding 15 MB from entering the Git repository.
- Commits and pushes via a dedicated local publish worktree on branch
  ``autonomous/discoveries`` (zero git-index contention with ``main`` or active user
  worktrees, never force-pushes, UTF-8 ``git commit -F`` with zero backticks/controls).
"""

from __future__ import annotations

import html as html_lib
import os
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from acdso._subprocess import no_window_creationflags, no_window_startupinfo
from acdso.swarm.blackboard import (
    DEFAULT_LOCAL_SWARM_ROOT,
    sanitize_clean_text,
    strict_json_dumps,
    utc_now_iso,
)

REPO_REPORTS_REL = Path("reports") / "runs" / "autonomous_24x7"
REPO_DOCS_REL = Path("docs") / "autonomous_discoveries"
DEFAULT_PUBLISH_BRANCH = "autonomous/discoveries"
DEFAULT_EXPECTED_REMOTE_SLUG = "oyesanyf/acdso"

FORBIDDEN_REPO_SUFFIXES = frozenset(
    {
        ".fits",
        ".fit",
        ".fts",
        ".root",
        ".sqlite3",
        ".sqlite",
        ".db",
        ".wal",
        ".shm",
        ".h5",
        ".hdf5",
        ".tar",
        ".gz",
        ".zip",
    }
)
ALLOWED_FIGURE_SUFFIXES = frozenset({".png", ".svg", ".jpg", ".jpeg", ".webp"})
MAX_REPO_FILE_BYTES: int = 15 * 1024 * 1024  # 15 MiB hard cap per repo artifact

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9._-]+")


class RepositoryBoundaryError(RuntimeError):
    """Raised when repository-root, origin-remote, or artifact safety guards fail."""


def resolve_default_repo_root() -> Path:
    """Resolve the ACDSO repository root from env override or package location."""
    env_override = os.environ.get("ACDSO_REPO_ROOT", "").strip()
    if env_override:
        return Path(env_override).resolve()
    # src/acdso/swarm/publisher.py -> parents[3] == repository root
    candidate = Path(__file__).resolve().parents[3]
    return candidate


def _sanitize_token(raw: str, fallback: str = "run") -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", sanitize_clean_text(str(raw)).strip()).strip("._-")
    return cleaned[:96] if cleaned else fallback


def _run_git(
    repo_dir: Path,
    args: Sequence[str],
    *,
    check: bool = True,
    timeout_sec: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(repo_dir)] + [str(a) for a in args]
    return subprocess.run(
        cmd,
        check=check,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        creationflags=no_window_creationflags(),
        startupinfo=no_window_startupinfo(),
    )


def _normalize_remote_for_slug_match(url: str) -> str:
    norm = url.strip().replace("\\", "/").lower()
    if norm.endswith(".git"):
        norm = norm[:-4]
    return norm


def verify_repository_boundary(
    repo_root: Path,
    expected_remote_slug: str = DEFAULT_EXPECTED_REMOTE_SLUG,
) -> Tuple[Path, str]:
    """Fail-closed check that ``repo_root`` is the exact git toplevel for ``expected_remote_slug``."""
    resolved_root = Path(repo_root).resolve()
    if not resolved_root.exists():
        raise RepositoryBoundaryError(f"Repository root does not exist: {resolved_root}")

    try:
        top_proc = _run_git(resolved_root, ["rev-parse", "--show-toplevel"], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError) as exc:
        raise RepositoryBoundaryError(
            f"Directory is not a valid git repository: {resolved_root} ({exc})"
        ) from exc

    actual_top = Path(top_proc.stdout.strip()).resolve()
    if os.path.normcase(str(actual_top)) != os.path.normcase(str(resolved_root)):
        raise RepositoryBoundaryError(
            f"Repository boundary mismatch: expected toplevel '{resolved_root}', "
            f"but git resolved parent/other repo '{actual_top}'."
        )

    try:
        rem_proc = _run_git(resolved_root, ["remote", "get-url", "origin"], check=True)
    except (subprocess.CalledProcessError, OSError) as exc:
        raise RepositoryBoundaryError(
            f"Repository '{resolved_root}' has no configured 'origin' remote ({exc})."
        ) from exc

    remote_url = rem_proc.stdout.strip()
    slug = expected_remote_slug.strip().replace("\\", "/").lower().strip("/")
    norm_remote = _normalize_remote_for_slug_match(remote_url)
    # Match "/<slug>" or ":<slug>" at end of remote URL (or exact slug match)
    matched = bool(
        slug
        and (
            norm_remote == slug
            or norm_remote.endswith(f"/{slug}")
            or norm_remote.endswith(f":{slug}")
            or f"/{slug}/" in norm_remote
        )
    )
    if not matched:
        raise RepositoryBoundaryError(
            f"Remote origin boundary violation: expected slug '{expected_remote_slug}', "
            f"but origin is '{remote_url}'."
        )
    return actual_top, remote_url


def validate_repo_artifact(path: Path) -> None:
    """Reject forbidden binary suffixes (FITS/ROOT/SQLite) or oversized (>15 MiB) files."""
    lower_name = path.name.lower()
    suffixes = {s.lower() for s in path.suffixes}
    bad_suffix = suffixes.intersection(FORBIDDEN_REPO_SUFFIXES)
    if bad_suffix or any(lower_name.endswith(s) for s in FORBIDDEN_REPO_SUFFIXES):
        raise RepositoryBoundaryError(
            f"Refusing to place forbidden binary/database artifact into repository: '{path.name}'"
        )
    if path.is_file():
        size = path.stat().st_size
        if size > MAX_REPO_FILE_BYTES:
            raise RepositoryBoundaryError(
                f"Refusing to place oversized artifact into repository: '{path.name}' "
                f"({size} bytes > {MAX_REPO_FILE_BYTES} byte limit)."
            )


def build_github_urls(
    repo_slug: str = DEFAULT_EXPECTED_REMOTE_SLUG,
    publish_branch: str = DEFAULT_PUBLISH_BRANCH,
    repo_rel_path: str = "",
) -> Dict[str, str]:
    """Build clickable GitHub repository, branch, report-folder, and discovery-log URLs."""
    slug = sanitize_clean_text(str(repo_slug)).strip().strip("/") or DEFAULT_EXPECTED_REMOTE_SLUG
    branch = sanitize_clean_text(str(publish_branch)).strip().strip("/") or DEFAULT_PUBLISH_BRANCH
    rel = sanitize_clean_text(str(repo_rel_path)).replace("\\", "/").strip("/")
    repo_url = f"https://github.com/{slug}"
    branch_url = f"{repo_url}/tree/{branch}"
    main_branch_url = f"{repo_url}/tree/main"
    discovery_log_url = f"{repo_url}/blob/{branch}/{REPO_DOCS_REL.as_posix()}/DISCOVERY_LOG.md"
    urls: Dict[str, str] = {
        "repository": repo_url,
        "publish_branch": branch_url,
        "main_branch": main_branch_url,
        "discovery_log": discovery_log_url,
    }
    if rel:
        urls["report_tree"] = f"{repo_url}/tree/{branch}/{rel}"
        urls["report_readme"] = f"{repo_url}/blob/{branch}/{rel}/README.md"
        urls["report_summary_json"] = f"{repo_url}/blob/{branch}/{rel}/summary.json"
        urls["report_main_tree"] = f"{repo_url}/tree/main/{rel}"
    return urls


def _render_standalone_report_html(
    *,
    title: str,
    track: str,
    run_id: str,
    timestamp_utc: str,
    summary_data: Mapping[str, Any],
    markdown_body: str,
    figure_rel_paths: Sequence[str],
    github_urls: Optional[Mapping[str, str]] = None,
) -> str:
    esc_title = html_lib.escape(sanitize_clean_text(title))
    esc_track = html_lib.escape(sanitize_clean_text(track))
    esc_run_id = html_lib.escape(sanitize_clean_text(run_id))
    esc_ts = html_lib.escape(sanitize_clean_text(timestamp_utc))
    esc_md = html_lib.escape(sanitize_clean_text(markdown_body))
    esc_json = html_lib.escape(strict_json_dumps(summary_data, indent=2))

    gh = dict(github_urls) if github_urls is not None else build_github_urls()
    gh_links: List[str] = []
    for label, key in (
        ("GitHub Repository", "repository"),
        ("Published Report on GitHub", "report_tree"),
        ("Report README", "report_readme"),
        ("Main Branch Path", "report_main_tree"),
        ("Discovery Log", "discovery_log"),
    ):
        u = gh.get(key)
        if u:
            esc_u = html_lib.escape(u)
            gh_links.append(
                f"<a class='gh-link' href='{esc_u}' target='_blank' rel='noopener noreferrer'>{label}</a>"
            )
    gh_bar_html = f"<nav class='gh-links'>{''.join(gh_links)}</nav>" if gh_links else ""

    metric_rows: List[str] = []
    for key, val in summary_data.items():
        if isinstance(val, (dict, list)) and len(strict_json_dumps(val)) > 160:
            continue
        metric_rows.append(
            f"<tr><th>{html_lib.escape(str(key))}</th>"
            f"<td><code>{html_lib.escape(strict_json_dumps(val))}</code></td></tr>"
        )
    metrics_html = "\n".join(metric_rows) or "<tr><td colspan='2'>No scalar summary metrics.</td></tr>"

    figures_html_parts: List[str] = []
    for rel in figure_rel_paths:
        esc_rel = html_lib.escape(rel)
        figures_html_parts.append(
            f"<figure><img src='{esc_rel}' alt='{esc_rel}' loading='lazy'/>"
            f"<figcaption>{esc_rel}</figcaption></figure>"
        )
    figures_section = (
        f"<section><h2>Diagnostic Figures</h2><div class='figures'>{''.join(figures_html_parts)}</div></section>"
        if figures_html_parts
        else ""
    )

    return (
        "<!DOCTYPE html>\n"
        "<html lang='en'>\n"
        "<head>\n"
        "  <meta charset='utf-8'/>\n"
        "  <meta name='viewport' content='width=device-width, initial-scale=1'/>\n"
        f"  <title>{esc_title} — ACDSO 24/7 Discovery Swarm</title>\n"
        "  <style>\n"
        "    :root { color-scheme: dark; --bg: #0d1117; --card: #161b22; --fg: #e6edf3; --muted: #8b949e; --accent: #58a6ff; --border: #30363d; }\n"
        "    body { margin: 0; padding: 2rem; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--fg); line-height: 1.55; }\n"
        "    main { max-width: 1080px; margin: 0 auto; }\n"
        "    header { border-bottom: 1px solid var(--border); padding-bottom: 1rem; margin-bottom: 1.5rem; }\n"
        "    .meta { color: var(--muted); font-size: 0.9rem; }\n"
        "    .badge { display: inline-block; padding: 0.15rem 0.55rem; border-radius: 999px; background: #1f6feb33; color: var(--accent); font-weight: 600; font-size: 0.8rem; margin-right: 0.5rem; }\n"
        "    .gh-links { display: flex; flex-wrap: wrap; gap: 0.6rem; margin-top: 0.75rem; }\n"
        "    .gh-link { display: inline-block; padding: 0.3rem 0.7rem; border-radius: 6px; border: 1px solid var(--border); background: var(--card); color: var(--accent); text-decoration: none; font-size: 0.85rem; font-weight: 500; }\n"
        "    .gh-link:hover { border-color: var(--accent); text-decoration: underline; }\n"
        "    section { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; margin-bottom: 1.25rem; }\n"
        "    table { width: 100%; border-collapse: collapse; }\n"
        "    th, td { text-align: left; padding: 0.45rem 0.65rem; border-bottom: 1px solid var(--border); vertical-align: top; }\n"
        "    th { color: var(--muted); width: 28%; }\n"
        "    pre { background: #090d12; border: 1px solid var(--border); border-radius: 8px; padding: 1rem; overflow-x: auto; white-space: pre-wrap; }\n"
        "    .figures { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }\n"
        "    figure { margin: 0; background: #090d12; padding: 0.75rem; border-radius: 8px; border: 1px solid var(--border); }\n"
        "    figure img { max-width: 100%; height: auto; display: block; border-radius: 4px; }\n"
        "    figcaption { color: var(--muted); font-size: 0.85rem; margin-top: 0.4rem; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        "  <header>\n"
        f"    <div><span class='badge'>{esc_track}</span><span class='meta'>Run ID: {esc_run_id} | UTC: {esc_ts}</span></div>\n"
        f"    <h1>{esc_title}</h1>\n"
        f"    {gh_bar_html}\n"
        "  </header>\n"
        "  <section>\n"
        "    <h2>Key Scientific Metrics</h2>\n"
        f"    <table><tbody>{metrics_html}</tbody></table>\n"
        "  </section>\n"
        f"  {figures_section}\n"
        "  <section>\n"
        "    <h2>Narrative Report</h2>\n"
        f"    <pre>{esc_md}</pre>\n"
        "  </section>\n"
        "  <section>\n"
        "    <h2>Strict RFC 8259 JSON Payload</h2>\n"
        f"    <pre>{esc_json}</pre>\n"
        "  </section>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


@dataclass
class PublishResult:
    """Structured outcome of publishing a report locally, to the repo, and optionally to git."""

    run_id: str
    track: str
    title: str
    local_report_dir: Path
    repo_report_dir: Path
    files_written_local: List[str] = field(default_factory=list)
    files_written_repo: List[str] = field(default_factory=list)
    discovery_log_path: Optional[Path] = None
    digest_json_path: Optional[Path] = None
    digest_html_path: Optional[Path] = None
    git_committed: bool = False
    git_pushed: bool = False
    git_commit_sha: Optional[str] = None
    git_branch: Optional[str] = None
    git_message: str = ""
    github_repo_url: str = ""
    github_report_url: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "track": self.track,
            "title": self.title,
            "local_report_dir": str(self.local_report_dir),
            "repo_report_dir": str(self.repo_report_dir),
            "files_written_local": list(self.files_written_local),
            "files_written_repo": list(self.files_written_repo),
            "discovery_log_path": str(self.discovery_log_path) if self.discovery_log_path is not None else None,
            "digest_json_path": str(self.digest_json_path) if self.digest_json_path is not None else None,
            "digest_html_path": str(self.digest_html_path) if self.digest_html_path is not None else None,
            "git_committed": self.git_committed,
            "git_pushed": self.git_pushed,
            "git_commit_sha": self.git_commit_sha,
            "git_branch": self.git_branch,
            "git_message": self.git_message,
            "github_repo_url": self.github_repo_url,
            "github_report_url": self.github_report_url,
        }


class SwarmReportPublisher:
    """Publishes verified swarm reports to local disk AND repository archive + optional Git branch."""

    def __init__(
        self,
        *,
        local_root: Optional[Path] = None,
        repo_root: Optional[Path] = None,
        expected_remote_slug: str = DEFAULT_EXPECTED_REMOTE_SLUG,
        publish_branch: str = DEFAULT_PUBLISH_BRANCH,
        publish_worktree_dir: Optional[Path] = None,
        auto_git_commit: bool = True,
        auto_git_push: bool = True,
        use_publish_worktree: bool = True,
    ) -> None:
        self.local_root: Path = Path(local_root) if local_root is not None else DEFAULT_LOCAL_SWARM_ROOT
        self.repo_root: Path = Path(repo_root).resolve() if repo_root is not None else resolve_default_repo_root()
        self.expected_remote_slug: str = str(expected_remote_slug)
        self.publish_branch: str = str(publish_branch)
        self.publish_worktree_dir: Path = (
            Path(publish_worktree_dir)
            if publish_worktree_dir is not None
            else (self.local_root / "repo_publish_worktree")
        )
        self.auto_git_commit: bool = bool(auto_git_commit)
        self.auto_git_push: bool = bool(auto_git_push)
        self.use_publish_worktree: bool = bool(use_publish_worktree)
        self._lock = threading.RLock()

    @property
    def local_reports_root(self) -> Path:
        return self.local_root / "reports"

    @property
    def repo_reports_root(self) -> Path:
        return self.repo_root / REPO_REPORTS_REL

    @property
    def repo_docs_root(self) -> Path:
        return self.repo_root / REPO_DOCS_REL

    def verify_boundary(self) -> Tuple[Path, str]:
        """Verify repository toplevel and remote origin slug before any git operation."""
        return verify_repository_boundary(self.repo_root, self.expected_remote_slug)

    def _update_discovery_log(
        self,
        *,
        timestamp_utc: str,
        track: str,
        run_id: str,
        title: str,
        summary_text: str,
        repo_report_rel: str,
        local_report_dir: Path,
    ) -> Path:
        self.repo_docs_root.mkdir(parents=True, exist_ok=True)
        self.local_reports_root.mkdir(parents=True, exist_ok=True)
        log_path = self.repo_docs_root / "DISCOVERY_LOG.md"
        local_log_path = self.local_reports_root / "DISCOVERY_LOG.md"

        gh_urls = build_github_urls(
            self.expected_remote_slug,
            self.publish_branch,
            repo_report_rel,
        )
        header = (
            "# ACDSO 24/7 Autonomous Scientific Discovery Log\n\n"
            f"- **GitHub Repository**: [{gh_urls['repository']}]({gh_urls['repository']})\n"
            f"- **Autonomous Discoveries Branch**: [{gh_urls['publish_branch']}]({gh_urls['publish_branch']})\n"
            f"- **Main Branch**: [{gh_urls['main_branch']}]({gh_urls['main_branch']})\n\n"
            "Append-only audit log of verified exoplanet detections, MINERvA cross-section "
            "milestones, and literature synthesis digests saved locally and in the repository.\n\n"
            "| UTC Timestamp | Track | Run ID | Title | Summary | GitHub Report | Local Archive |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
        )
        if not log_path.is_file():
            log_path.write_text(header, encoding="utf-8")

        def _md_cell(text: str) -> str:
            return sanitize_clean_text(text).replace("|", "/").replace("\r", " ").replace("\n", " ").strip()

        report_gh = gh_urls.get("report_tree", gh_urls["repository"])
        row = (
            f"| {_md_cell(timestamp_utc)} "
            f"| {_md_cell(track)} "
            f"| {_md_cell(run_id)} "
            f"| {_md_cell(title)} "
            f"| {_md_cell(summary_text)[:220]} "
            f"| [{_md_cell(run_id)}]({report_gh}) ([README](../../{repo_report_rel}/README.md)) "
            f"| {_md_cell(str(local_report_dir))} |\n"
        )
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(row)
        shutil.copy2(log_path, local_log_path)
        return log_path

    def _write_latest_digest_files(
        self,
        *,
        timestamp_utc: str,
        track: str,
        run_id: str,
        title: str,
        summary_data: Mapping[str, Any],
        html_doc: str,
        github_urls: Optional[Mapping[str, str]] = None,
    ) -> Tuple[Path, Path]:
        self.repo_docs_root.mkdir(parents=True, exist_ok=True)
        self.local_reports_root.mkdir(parents=True, exist_ok=True)

        digest_json_path = self.repo_docs_root / "latest_digest.json"
        digest_html_path = self.repo_docs_root / "latest_digest.html"
        local_digest_json = self.local_reports_root / "latest_digest.json"
        local_digest_html = self.local_reports_root / "latest_digest.html"

        digest_payload: Dict[str, Any] = {
            "updated_at_utc": timestamp_utc,
            "latest_track": track,
            "latest_run_id": run_id,
            "latest_title": sanitize_clean_text(title),
            "github_urls": dict(github_urls) if github_urls is not None else build_github_urls(
                self.expected_remote_slug, self.publish_branch
            ),
            "summary": dict(summary_data),
        }
        digest_text = strict_json_dumps(digest_payload, indent=2) + "\n"
        digest_json_path.write_text(digest_text, encoding="utf-8")
        digest_html_path.write_text(sanitize_clean_text(html_doc), encoding="utf-8")
        local_digest_json.write_text(digest_text, encoding="utf-8")
        local_digest_html.write_text(sanitize_clean_text(html_doc), encoding="utf-8")
        return digest_json_path, digest_html_path

    def publish_report(
        self,
        *,
        track: str,
        run_id: str,
        title: str,
        summary_data: Mapping[str, Any],
        markdown_body: str,
        html_body: Optional[str] = None,
        figures: Sequence[Path] = (),
        log_entry_summary: Optional[str] = None,
        commit_and_push: Optional[bool] = None,
    ) -> PublishResult:
        """Write a verified report to BOTH local archive and repo archive, and optionally commit/push."""
        with self._lock:
            safe_track = _sanitize_token(track, "general")
            safe_run_id = _sanitize_token(run_id, "run")
            ts = utc_now_iso()

            local_dir = self.local_reports_root / safe_track / safe_run_id
            repo_dir = self.repo_reports_root / safe_track / safe_run_id
            local_dir.mkdir(parents=True, exist_ok=True)
            repo_dir.mkdir(parents=True, exist_ok=True)

            files_local: List[str] = []
            files_repo: List[str] = []
            figure_rel_paths: List[str] = []

            # Copy figures safely (refusing forbidden binaries or >15 MiB for repo copy)
            if figures:
                local_fig_dir = local_dir / "figures"
                repo_fig_dir = repo_dir / "figures"
                for src in figures:
                    src_path = Path(src)
                    if not src_path.is_file():
                        continue
                    local_fig_dir.mkdir(parents=True, exist_ok=True)
                    dst_local = local_fig_dir / src_path.name
                    shutil.copy2(src_path, dst_local)
                    files_local.append(str(dst_local))

                    if src_path.suffix.lower() in ALLOWED_FIGURE_SUFFIXES:
                        validate_repo_artifact(src_path)
                        repo_fig_dir.mkdir(parents=True, exist_ok=True)
                        dst_repo = repo_fig_dir / src_path.name
                        shutil.copy2(src_path, dst_repo)
                        files_repo.append(str(dst_repo))
                        figure_rel_paths.append(f"figures/{src_path.name}")

            # 1. Strict RFC 8259 JSON summary (with clickable GitHub URLs)
            repo_rel = f"{REPO_REPORTS_REL.as_posix()}/{safe_track}/{safe_run_id}"
            gh_urls = build_github_urls(self.expected_remote_slug, self.publish_branch, repo_rel)
            json_payload = {
                "run_id": safe_run_id,
                "track": safe_track,
                "title": sanitize_clean_text(title),
                "published_at_utc": ts,
                "local_report_dir": str(local_dir),
                "repo_report_rel": repo_rel,
                "github_urls": gh_urls,
                "figures": figure_rel_paths,
                "data": dict(summary_data),
            }
            json_text = strict_json_dumps(json_payload, indent=2) + "\n"
            for target_dir, tracker in ((local_dir, files_local), (repo_dir, files_repo)):
                p_json = target_dir / "summary.json"
                p_json.write_text(json_text, encoding="utf-8")
                validate_repo_artifact(p_json)
                tracker.append(str(p_json))

            # 2. Markdown README (with prominent clickable GitHub URLs)
            clean_md = sanitize_clean_text(markdown_body).strip()
            md_doc = (
                f"# {sanitize_clean_text(title)}\n\n"
                f"- **GitHub Repository**: [{gh_urls['repository']}]({gh_urls['repository']})\n"
                f"- **Published Report (GitHub)**: [{gh_urls['report_tree']}]({gh_urls['report_tree']})\n"
                f"- **Main Branch Reference**: [{gh_urls['report_main_tree']}]({gh_urls['report_main_tree']})\n"
                f"- **Discovery Log (GitHub)**: [{gh_urls['discovery_log']}]({gh_urls['discovery_log']})\n"
                f"- **Track**: {safe_track}\n"
                f"- **Run ID**: {safe_run_id}\n"
                f"- **Published (UTC)**: {ts}\n\n"
                f"{clean_md}\n"
            )
            for target_dir, tracker in ((local_dir, files_local), (repo_dir, files_repo)):
                p_md = target_dir / "README.md"
                p_md.write_text(md_doc, encoding="utf-8")
                validate_repo_artifact(p_md)
                tracker.append(str(p_md))

            # 3. Standalone HTML report (with clickable GitHub navigation links)
            if html_body is not None:
                html_doc = sanitize_clean_text(html_body)
                if gh_urls["repository"] not in html_doc:
                    gh_banner = (
                        "<div class='acdso-gh-banner' style='padding:0.6rem 1rem;background:#161b22;"
                        "border-bottom:1px solid #30363d;font-family:system-ui,sans-serif;font-size:0.9rem;'>"
                        f"<a href='{html_lib.escape(gh_urls['repository'])}' target='_blank' rel='noopener noreferrer'>GitHub Repository</a> | "
                        f"<a href='{html_lib.escape(gh_urls['report_tree'])}' target='_blank' rel='noopener noreferrer'>Published Report on GitHub</a> | "
                        f"<a href='{html_lib.escape(gh_urls['report_main_tree'])}' target='_blank' rel='noopener noreferrer'>Main Branch Path</a> | "
                        f"<a href='{html_lib.escape(gh_urls['discovery_log'])}' target='_blank' rel='noopener noreferrer'>Discovery Log</a>"
                        "</div>\n"
                    )
                    body_match = re.search(r"<body[^>]*>", html_doc, flags=re.IGNORECASE)
                    if body_match is not None:
                        ins = body_match.end()
                        html_doc = html_doc[:ins] + "\n" + gh_banner + html_doc[ins:]
                    else:
                        html_doc = gh_banner + html_doc
            else:
                html_doc = _render_standalone_report_html(
                    title=title,
                    track=safe_track,
                    run_id=safe_run_id,
                    timestamp_utc=ts,
                    summary_data=summary_data,
                    markdown_body=clean_md,
                    figure_rel_paths=figure_rel_paths,
                    github_urls=gh_urls,
                )
            for target_dir, tracker in ((local_dir, files_local), (repo_dir, files_repo)):
                p_html = target_dir / "report.html"
                p_html.write_text(html_doc, encoding="utf-8")
                validate_repo_artifact(p_html)
                tracker.append(str(p_html))

            # 4. Update DISCOVERY_LOG.md and latest_digest.{json,html}
            log_summary = log_entry_summary or title
            log_path = self._update_discovery_log(
                timestamp_utc=ts,
                track=safe_track,
                run_id=safe_run_id,
                title=title,
                summary_text=log_summary,
                repo_report_rel=repo_rel,
                local_report_dir=local_dir,
            )
            digest_json, digest_html = self._write_latest_digest_files(
                timestamp_utc=ts,
                track=safe_track,
                run_id=safe_run_id,
                title=title,
                summary_data=summary_data,
                html_doc=html_doc,
                github_urls=gh_urls,
            )

            result = PublishResult(
                run_id=safe_run_id,
                track=safe_track,
                title=sanitize_clean_text(title),
                local_report_dir=local_dir,
                repo_report_dir=repo_dir,
                files_written_local=files_local,
                files_written_repo=files_repo,
                discovery_log_path=log_path,
                digest_json_path=digest_json,
                digest_html_path=digest_html,
                github_repo_url=gh_urls["repository"],
                github_report_url=gh_urls["report_tree"],
            )

            should_commit = self.auto_git_commit if commit_and_push is None else bool(commit_and_push)
            if should_commit:
                msg = f"chore(swarm): publish {safe_track} report {safe_run_id}"
                git_res = self.commit_and_push_reports(
                    commit_message=msg,
                    push=self.auto_git_push if commit_and_push is None else bool(commit_and_push and self.auto_git_push),
                )
                result.git_committed = bool(git_res.get("committed"))
                result.git_pushed = bool(git_res.get("pushed"))
                result.git_commit_sha = (
                    str(git_res["commit_sha"]) if git_res.get("commit_sha") is not None else None
                )
                result.git_branch = str(git_res["branch"]) if git_res.get("branch") is not None else None
                result.git_message = str(git_res.get("message") or "")
            return result

    def publish_digest(
        self,
        snapshot: Mapping[str, Any],
        *,
        executive_summary: str = "",
        commit_and_push: Optional[bool] = None,
    ) -> PublishResult:
        """Publish a combined swarm status & discovery digest locally and in the repository."""
        ts_compact = datetime_compact_utc()
        run_id = f"digest_{ts_compact}"
        astro = snapshot.get("astro_summary", {})
        minerva = snapshot.get("minerva_summary", {})
        lit = snapshot.get("literature_summary", {})

        md_lines = [
            "## Executive Summary",
            executive_summary.strip() or "Autonomous 24/7 discovery swarm periodic status digest.",
            "",
            "## Exoplanet Track (TESS/Kepler)",
            f"- Candidates audited: {astro.get('candidates_audited', 0)}",
            f"- Promoted candidates: {astro.get('candidates_promoted', 0)}",
            f"- Novel promoted candidates: {astro.get('novel_promoted', 0)}",
            f"- Next TESS sector cursor: {astro.get('next_tess_sector', 1)}",
            "",
            "## MINERvA Physics Track",
            f"- Total DATA POT: {minerva.get('total_pot_data', 0.0):.3e}",
            f"- Total MC POT: {minerva.get('total_pot_mc', 0.0):.3e}",
            f"- Selected events: {minerva.get('events_selected_total', 0)}",
            f"- Recorded milestones: {len(minerva.get('recent_milestones', []))}",
            "",
            "## Literature Watch (arXiv)",
            f"- Papers indexed: {lit.get('papers_indexed', 0)}",
        ]
        summary_compact: Dict[str, Any] = {
            "astro_candidates_audited": astro.get("candidates_audited", 0),
            "astro_candidates_promoted": astro.get("candidates_promoted", 0),
            "astro_novel_promoted": astro.get("novel_promoted", 0),
            "minerva_total_pot_data": minerva.get("total_pot_data", 0.0),
            "minerva_total_pot_mc": minerva.get("total_pot_mc", 0.0),
            "minerva_events_selected": minerva.get("events_selected_total", 0),
            "arxiv_papers_indexed": lit.get("papers_indexed", 0),
            "executive_summary": executive_summary.strip(),
            "snapshot": dict(snapshot),
        }
        return self.publish_report(
            track="digest",
            run_id=run_id,
            title="ACDSO 24/7 Swarm Scientific Digest",
            summary_data=summary_compact,
            markdown_body="\n".join(md_lines),
            log_entry_summary=(
                f"Astro promoted={astro.get('candidates_promoted', 0)}; "
                f"MINERvA events={minerva.get('events_selected_total', 0)}; "
                f"arXiv={lit.get('papers_indexed', 0)}"
            ),
            commit_and_push=commit_and_push,
        )

    def _ensure_publish_worktree(self) -> Path:
        """Create or reuse a lightweight git worktree on ``self.publish_branch``."""
        wt_dir = self.publish_worktree_dir.resolve()
        repo_common = _run_git(self.repo_root, ["rev-parse", "--git-common-dir"], check=False)
        repo_common_norm = (
            os.path.normcase(str((self.repo_root / repo_common.stdout.strip()).resolve()))
            if repo_common.returncode == 0 and repo_common.stdout.strip()
            else ""
        )
        # Check if worktree already exists, belongs to this repository, and is on the target branch
        if wt_dir.exists() and (wt_dir / ".git").exists():
            cur = _run_git(wt_dir, ["branch", "--show-current"], check=False)
            wt_common = _run_git(wt_dir, ["rev-parse", "--git-common-dir"], check=False)
            wt_common_norm = (
                os.path.normcase(str((wt_dir / wt_common.stdout.strip()).resolve()))
                if wt_common.returncode == 0 and wt_common.stdout.strip()
                else ""
            )
            if (
                cur.returncode == 0
                and cur.stdout.strip() == self.publish_branch
                and (not repo_common_norm or wt_common_norm == repo_common_norm)
            ):
                return wt_dir

        wt_dir.parent.mkdir(parents=True, exist_ok=True)
        # Prune any stale worktree entries first
        _run_git(self.repo_root, ["worktree", "prune"], check=False)

        # Check whether publish_branch already exists locally
        branch_check = _run_git(
            self.repo_root,
            ["show-ref", "--verify", "--quiet", f"refs/heads/{self.publish_branch}"],
            check=False,
        )
        if wt_dir.exists() and not (wt_dir / ".git").exists():
            shutil.rmtree(wt_dir, ignore_errors=True)

        if branch_check.returncode == 0:
            # Check if publish_branch is already checked out in another worktree
            wt_list = _run_git(self.repo_root, ["worktree", "list", "--porcelain"], check=False)
            existing_wt = _find_worktree_for_branch(wt_list.stdout, self.publish_branch)
            if existing_wt is not None and existing_wt.exists():
                return existing_wt
            _run_git(self.repo_root, ["worktree", "add", str(wt_dir), self.publish_branch], check=True)
        else:
            # Best-effort fetch of remote publish branch before deciding to fork from HEAD
            _run_git(
                self.repo_root,
                ["fetch", "origin", self.publish_branch],
                check=False,
                timeout_sec=30.0,
            )
            # Check if origin/<publish_branch> exists; otherwise branch from HEAD
            rem_check = _run_git(
                self.repo_root,
                ["show-ref", "--verify", "--quiet", f"refs/remotes/origin/{self.publish_branch}"],
                check=False,
            )
            if rem_check.returncode == 0:
                _run_git(
                    self.repo_root,
                    [
                        "worktree",
                        "add",
                        "-b",
                        self.publish_branch,
                        str(wt_dir),
                        f"origin/{self.publish_branch}",
                    ],
                    check=True,
                )
            else:
                _run_git(
                    self.repo_root,
                    ["worktree", "add", "-b", self.publish_branch, str(wt_dir), "HEAD"],
                    check=True,
                )
        return wt_dir

    def _sync_allowed_reports_into_worktree(self, target_wt: Path) -> List[str]:
        """Copy ONLY validated report & discovery-log files from ``repo_root`` to ``target_wt``."""
        synced: List[str] = []
        for rel_root in (REPO_REPORTS_REL, REPO_DOCS_REL):
            src_root = self.repo_root / rel_root
            if not src_root.exists():
                continue
            for src_file in sorted(src_root.rglob("*")):
                if not src_file.is_file():
                    continue
                validate_repo_artifact(src_file)
                rel_path = src_file.relative_to(self.repo_root)
                dst_file = target_wt / rel_path
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dst_file)
                synced.append(rel_path.as_posix())
        return synced

    def commit_and_push_reports(
        self,
        *,
        commit_message: str,
        push: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Verify repository boundary, stage ONLY allowed report dirs, commit via UTF-8 file, and push."""
        with self._lock:
            self.verify_boundary()
            should_push = self.auto_git_push if push is None else bool(push)

            cur_branch_proc = _run_git(self.repo_root, ["branch", "--show-current"], check=False)
            cur_branch = cur_branch_proc.stdout.strip() if cur_branch_proc.returncode == 0 else ""

            if self.use_publish_worktree and cur_branch != self.publish_branch:
                git_dir = self._ensure_publish_worktree()
                self._sync_allowed_reports_into_worktree(git_dir)
                active_branch = self.publish_branch
            else:
                git_dir = self.repo_root
                active_branch = cur_branch or self.publish_branch

            # Stage ONLY the two allowed report trees (never touch unrelated working tree edits)
            stage_paths: List[str] = []
            for rel_root in (REPO_REPORTS_REL, REPO_DOCS_REL):
                candidate_dir = git_dir / rel_root
                if candidate_dir.exists():
                    for fpath in candidate_dir.rglob("*"):
                        if fpath.is_file():
                            validate_repo_artifact(fpath)
                    stage_paths.append(rel_root.as_posix())

            if not stage_paths:
                return {
                    "committed": False,
                    "pushed": False,
                    "commit_sha": None,
                    "branch": active_branch,
                    "message": "No report directories present to stage.",
                }

            _run_git(git_dir, ["add", "--"] + stage_paths, check=True)

            # Audit staged paths strictly before committing
            staged_proc = _run_git(git_dir, ["diff", "--cached", "--name-only"], check=True)
            staged_files = [ln.strip() for ln in staged_proc.stdout.splitlines() if ln.strip()]
            if not staged_files:
                return {
                    "committed": False,
                    "pushed": False,
                    "commit_sha": None,
                    "branch": active_branch,
                    "message": "No new report changes to commit.",
                }

            allowed_prefixes = (
                REPO_REPORTS_REL.as_posix() + "/",
                REPO_DOCS_REL.as_posix() + "/",
            )
            for rel_str in staged_files:
                norm_rel = rel_str.replace("\\", "/")
                if not norm_rel.startswith(allowed_prefixes):
                    _run_git(git_dir, ["reset", "--"] + stage_paths, check=False)
                    raise RepositoryBoundaryError(
                        f"Refused to commit out-of-scope staged file: '{norm_rel}'"
                    )
                staged_path = git_dir / norm_rel
                if staged_path.exists():
                    validate_repo_artifact(staged_path)

            # Clean UTF-8 commit message file (zero backticks, zero control chars)
            clean_msg = sanitize_clean_text(commit_message).replace("`", "'").strip()
            if not clean_msg:
                clean_msg = "chore(swarm): publish autonomous discovery report"

            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".txt",
                prefix="acdso_commit_",
                delete=False,
            ) as tmp_fh:
                tmp_fh.write(clean_msg + "\n")
                tmp_msg_path = Path(tmp_fh.name)

            try:
                _run_git(git_dir, ["commit", "-F", str(tmp_msg_path)], check=True)
            finally:
                try:
                    tmp_msg_path.unlink()
                except OSError:
                    pass

            sha_proc = _run_git(git_dir, ["rev-parse", "HEAD"], check=True)
            commit_sha = sha_proc.stdout.strip()

            pushed = False
            push_note = "Committed locally."
            if should_push:
                push_proc = _run_git(
                    git_dir,
                    ["push", "-u", "origin", active_branch],
                    check=False,
                    timeout_sec=120.0,
                )
                if push_proc.returncode == 0:
                    pushed = True
                    push_note = f"Committed and pushed to origin/{active_branch}."
                else:
                    # Safe rebase retry only inside dedicated publish worktree (never --force)
                    if git_dir != self.repo_root:
                        pull_proc = _run_git(
                            git_dir,
                            ["pull", "--rebase", "origin", active_branch],
                            check=False,
                            timeout_sec=120.0,
                        )
                        if pull_proc.returncode == 0:
                            retry_proc = _run_git(
                                git_dir,
                                ["push", "-u", "origin", active_branch],
                                check=False,
                                timeout_sec=120.0,
                            )
                            if retry_proc.returncode == 0:
                                pushed = True
                                sha_proc2 = _run_git(git_dir, ["rev-parse", "HEAD"], check=False)
                                if sha_proc2.returncode == 0:
                                    commit_sha = sha_proc2.stdout.strip()
                                push_note = f"Rebased and pushed to origin/{active_branch}."
                            else:
                                push_note = f"Committed locally; push failed: {retry_proc.stderr.strip()[:300]}"
                        else:
                            _run_git(git_dir, ["rebase", "--abort"], check=False)
                            push_note = f"Committed locally; push failed: {push_proc.stderr.strip()[:300]}"
                    else:
                        push_note = f"Committed locally; push failed: {push_proc.stderr.strip()[:300]}"

            return {
                "committed": True,
                "pushed": pushed,
                "commit_sha": commit_sha,
                "branch": active_branch,
                "staged_files": staged_files,
                "message": push_note,
            }


def _find_worktree_for_branch(porcelain_output: str, branch_name: str) -> Optional[Path]:
    target_ref = f"refs/heads/{branch_name}"
    current_wt: Optional[Path] = None
    for raw_line in porcelain_output.splitlines():
        line = raw_line.strip()
        if line.startswith("worktree "):
            current_wt = Path(line[len("worktree ") :].strip())
        elif line == f"branch {target_ref}" and current_wt is not None:
            return current_wt
    return None


def datetime_compact_utc() -> str:
    """Return compact UTC timestamp ``YYYYMMDD_HHMMSS_fff`` for collision-free run IDs."""
    iso = utc_now_iso()
    base = iso[:19].replace("-", "").replace(":", "").replace("T", "_")
    frac = iso[20:23] if len(iso) >= 23 and iso[19] == "." else "000"
    return f"{base}_{frac}"
