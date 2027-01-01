#!/usr/bin/env python3
"""Stage a self-contained, relocatable ACDSO bundle for Windows, macOS, and Linux installers.

Strictly enforces Zero-Touch PATH hygiene: never mutates user/system PATH or
Windows Registry; packages the native Rust `acdso-launcher`, compiled
`acdso._rust_core` extension (when built), ACDSO Python source + WebUI assets,
optional embedded Python runtime, and SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

EXCLUDE_DIR_NAMES = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".git",
        ".lake",
        "target",
        "dist",
        "build",
        "uploads",
        "reports",
    }
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_tree_filtered(src: Path, dst: Path) -> int:
    count = 0
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIR_NAMES and not d.endswith(".egg-info")]
        rel = Path(root).relative_to(src)
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            if name.endswith((".pyc", ".pyo", ".wixpdb")):
                continue
            src_f = Path(root) / name
            dst_f = target_dir / name
            shutil.copy2(src_f, dst_f)
            count += 1
    return count


def _find_launcher(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    exe_name = "acdso-launcher.exe" if os.name == "nt" else "acdso-launcher"
    for cand in (
        REPO_ROOT / "target" / "release" / exe_name,
        REPO_ROOT / "target" / "debug" / exe_name,
    ):
        if cand.is_file():
            return cand
    return None


def _find_rust_ext() -> Path | None:
    src_acdso = REPO_ROOT / "src" / "acdso"
    for pattern in ("_rust_core*.pyd", "_rust_core*.so"):
        matches = sorted(src_acdso.glob(pattern))
        if matches:
            return matches[0]
    rel_dir = REPO_ROOT / "target" / "release"
    if os.name == "nt":
        dll = rel_dir / "_rust_core.dll"
        if dll.is_file():
            return dll
    elif sys.platform == "darwin":
        dylib = rel_dir / "lib_rust_core.dylib"
        if dylib.is_file():
            return dylib
    else:
        so = rel_dir / "lib_rust_core.so"
        if so.is_file():
            return so
    return None


def build_bundle(
    output_dir: Path,
    launcher_path: str | None = None,
    runtime_dir: str | None = None,
    require_launcher: bool = True,
    dry_run: bool = False,
) -> dict[str, object]:
    launcher = _find_launcher(launcher_path)
    if require_launcher and launcher is None:
        raise FileNotFoundError(
            "Native acdso-launcher binary not found. Run `cargo build --release -p acdso-launcher` first."
        )

    rust_ext = _find_rust_ext()
    sys_name = platform.system().lower()
    arch_name = platform.machine().lower() or "x86_64"

    plan = {
        "os": sys_name,
        "arch": arch_name,
        "output_dir": str(output_dir),
        "launcher": str(launcher) if launcher else None,
        "rust_ext": str(rust_ext) if rust_ext else None,
        "runtime_dir": runtime_dir,
        "dry_run": dry_run,
    }
    if dry_run:
        return plan

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Native Rust launcher executables at bundle root (CLI + zero-console GUI subsystem)
    if launcher is not None:
        dst_launcher = output_dir / launcher.name
        shutil.copy2(launcher, dst_launcher)
        if os.name != "nt":
            dst_launcher.chmod(0o755)
        gui_name = "acdso-gui.exe" if os.name == "nt" else "acdso-gui"
        gui_cand = launcher.parent / gui_name
        if gui_cand.is_file():
            dst_gui = output_dir / gui_name
            shutil.copy2(gui_cand, dst_gui)
            if os.name != "nt":
                dst_gui.chmod(0o755)

    # 2. Core Python scripts, requirements, docs, bootstrapper, and src/acdso package (incl. WebUI)
    for top_file in ("start.py", "run_acdso.py", "pyproject.toml", "requirements.txt", "README.md", "LICENSE"):
        fp = REPO_ROOT / top_file
        if fp.is_file():
            shutil.copy2(fp, output_dir / top_file)

    for rel_file in (
        "docs/requirements.txt",
        "docs/INSTALLATION.md",
        "packaging/bootstrap_deps.py",
        "packaging/assets/acdso.ico",
        "packaging/assets/acdso-256.png",
        "packaging/assets/acdso-512.png",
        "packaging/assets/acdso.svg",
        "scripts/acdso_swarm_daemon.py",
        "scripts/acdso_autoresearch.py",
        "scripts/run_deep_vet.py",
        "scripts/run_astro_canary.py",
        "scripts/sync_swarm_findings.py",
        "scripts/provision_lean_toolchain.py",
        "scripts/astro_transit_benchmark.py",
        "scripts/minerva_multiplicity_report.py",
        "scripts/minerva_phase2_mc_check.py",
        "scripts/run_minerva_technote_crosschecks.py",
        "scripts/run_root6_mat_parity_and_nuisance.py",
        "scripts/verify_root6_harvester_docker.py",
    ):
        fp = REPO_ROOT / rel_file
        if fp.is_file():
            dst_f = output_dir / rel_file
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp, dst_f)

    copied_src = _copy_tree_filtered(REPO_ROOT / "src" / "acdso", output_dir / "src" / "acdso")

    # 3. Ensure compiled Rust extension sits inside staged src/acdso/_rust_core.{pyd,so}
    if rust_ext is not None:
        ext_suffix = ".pyd" if os.name == "nt" else ".so"
        target_name = rust_ext.name if rust_ext.name.startswith("_rust_core") and rust_ext.suffix in (".pyd", ".so") else f"_rust_core{ext_suffix}"
        shutil.copy2(rust_ext, output_dir / "src" / "acdso" / target_name)

    # 4. Optional relocatable Python runtime directory
    copied_runtime = 0
    if runtime_dir:
        rt_src = Path(runtime_dir)
        if not rt_src.is_dir():
            raise FileNotFoundError(f"Requested runtime_dir does not exist: {rt_src}")
        copied_runtime = _copy_tree_filtered(rt_src, output_dir / "runtime")

    # 5. Deterministic SHA256SUMS.txt manifest
    manifest_lines: list[str] = []
    for fpath in sorted(output_dir.rglob("*")):
        if fpath.is_file() and fpath.name != "SHA256SUMS.txt":
            rel = fpath.relative_to(output_dir).as_posix()
            manifest_lines.append(f"{_sha256_file(fpath)}  {rel}")
    (output_dir / "SHA256SUMS.txt").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    plan["copied_src_files"] = copied_src
    plan["copied_runtime_files"] = copied_runtime
    plan["manifest_entries"] = len(manifest_lines)
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage a self-contained ACDSO distribution bundle.")
    parser.add_argument(
        "--output",
        "-o",
        default=str(REPO_ROOT / "dist" / "bundle" / f"{platform.system().lower()}-{platform.machine().lower()}"),
        help="Destination staging directory.",
    )
    parser.add_argument("--launcher", default=None, help="Explicit path to acdso-launcher binary.")
    parser.add_argument("--runtime-dir", default=None, help="Optional relocatable Python runtime directory to bundle.")
    parser.add_argument("--allow-missing-launcher", action="store_true", help="Permit staging without compiled launcher.")
    parser.add_argument("--dry-run", action="store_true", help="Print staging plan without writing files.")
    args = parser.parse_args(argv)

    result = build_bundle(
        output_dir=Path(args.output),
        launcher_path=args.launcher,
        runtime_dir=args.runtime_dir,
        require_launcher=not args.allow_missing_launcher,
        dry_run=bool(args.dry_run),
    )
    print(f"[build_bundle] staged: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
