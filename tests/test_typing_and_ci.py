"""Tests for Python static typing configuration (mypy/pyright), PEP 561 py.typed,
cold-import latency & zero import-time subprocesses, dependency isolation,
Rust zero-unsafe hygiene, and Cross-OS CI / Windows MSI Zero-Touch PATH invariants.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


class TestLazyImportAndZeroSubprocessInvariants:
    """Ensure `import acdso`, `acdso.formal`, and `acdso.contracts` stay fast and subprocess-free."""

    def test_cold_import_latency_and_zero_eager_heavy_imports(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(SRC_DIR)
        code = (
            "import subprocess, sys, time\n"
            "orig_run = subprocess.run\n"
            "orig_popen = subprocess.Popen\n"
            "calls = []\n"
            "def _tracked_run(*a, **kw):\n"
            "    calls.append(('run', a))\n"
            "    return orig_run(*a, **kw)\n"
            "class _TrackedPopen(orig_popen):\n"
            "    def __init__(self, *a, **kw):\n"
            "        calls.append(('Popen', a))\n"
            "        super().__init__(*a, **kw)\n"
            "subprocess.run = _tracked_run\n"
            "subprocess.Popen = _TrackedPopen\n"
            "t0 = time.perf_counter()\n"
            "import acdso\n"
            "dt_root = time.perf_counter() - t0\n"
            "heavy = [m for m in ('numpy', 'pandas', 'scipy', 'sklearn', 'acdso.formal', 'acdso.contracts', 'acdso.physics', 'acdso.autoresearch') if m in sys.modules]\n"
            "assert not heavy, f'Eager imports on import acdso: {heavy}'\n"
            "assert dt_root < 1.0, f'Cold import acdso took {dt_root:.3f}s'\n"
            "import acdso.formal\n"
            "assert not calls, f'Subprocess spawned during import: {calls}'\n"
            "assert 'numpy' not in sys.modules and 'pandas' not in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_import_contracts_does_not_spawn_subprocesses(self):
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(SRC_DIR)
        code = (
            "import numpy, pandas, subprocess\n"
            "calls = []\n"
            "orig_run = subprocess.run\n"
            "orig_popen = subprocess.Popen\n"
            "def _tracked_run(*a, **kw):\n"
            "    calls.append(('run', a))\n"
            "    return orig_run(*a, **kw)\n"
            "class _TrackedPopen(orig_popen):\n"
            "    def __init__(self, *a, **kw):\n"
            "        calls.append(('Popen', a))\n"
            "        super().__init__(*a, **kw)\n"
            "subprocess.run = _tracked_run\n"
            "subprocess.Popen = _TrackedPopen\n"
            "import acdso.contracts, acdso.physics\n"
            "assert not calls, f'Subprocess spawned during import acdso.contracts/physics: {calls}'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


class TestStaticTypingAndPackagingIsolation:
    """Verify PEP 561 py.typed, pyproject.toml / pyrightconfig.json, and live mypy/pyright when installed."""

    def test_pep561_marker_and_dependency_isolation(self):
        py_typed = SRC_DIR / "acdso" / "py.typed"
        assert py_typed.is_file(), "PEP 561 marker src/acdso/py.typed missing"

        with open(REPO_ROOT / "pyproject.toml", "rb") as f:
            pyproj = tomllib.load(f)

        core_deps = " ".join(pyproj["project"]["dependencies"]).lower()
        docs_req = (REPO_ROOT / "docs" / "requirements.txt").read_text(encoding="utf-8").lower()
        for optional_pkg in ("pandera", "great-expectations", "mypy", "pyright", "polars", "lean-dojo"):
            assert optional_pkg not in core_deps, f"{optional_pkg} leaked into core dependencies"
            assert optional_pkg not in docs_req, f"{optional_pkg} leaked into docs/requirements.txt"

        extras = pyproj["project"]["optional-dependencies"]
        for key in ("contracts", "typing", "formal"):
            assert key in extras

        mypy_overrides = pyproj["tool"]["mypy"]["overrides"]
        strict_modules = set()
        for ov in mypy_overrides:
            if ov.get("strict"):
                strict_modules.update(ov.get("module", []))
        assert {"acdso.contracts.*", "acdso.formal.*", "acdso.autoresearch.*", "acdso._rust_accel"}.issubset(strict_modules)

        pyright_cfg = json.loads((REPO_ROOT / "pyrightconfig.json").read_text(encoding="utf-8"))
        assert pyright_cfg["pythonVersion"] == "3.9"
        assert "src/acdso/contracts" in pyright_cfg["include"]
        assert "src/acdso/formal" in pyright_cfg["include"]
        assert "src/acdso/autoresearch" in pyright_cfg["include"]
        assert "src/acdso/_rust_accel.py" in pyright_cfg["include"]

    def test_mypy_passes_when_installed(self):
        if importlib.util.find_spec("mypy") is None:
            pytest.skip("mypy not installed in active Python environment")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR)
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "mypy",
                "src/acdso/contracts",
                "src/acdso/formal",
                "src/acdso/physics",
                "src/acdso/autoresearch",
                "src/acdso/_rust_accel.py",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"mypy failed:\n{proc.stdout}\n{proc.stderr}"

    def test_pyright_passes_when_installed(self):
        pyright_exe = shutil.which("pyright")
        has_pyright_mod = importlib.util.find_spec("pyright") is not None
        if not pyright_exe and not has_pyright_mod:
            pytest.skip("pyright not installed in active Python environment")
        cmd = [sys.executable, "-m", "pyright"] if has_pyright_mod else [pyright_exe]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(SRC_DIR)
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"pyright failed:\n{proc.stdout}\n{proc.stderr}"


class TestRustHygieneCIAndBundleInclusion:
    """Audit zero-unsafe Rust core, CI workflow gates, and bundle staging of new packages."""

    def test_acdso_core_rs_contains_zero_unsafe_blocks(self):
        core_src = REPO_ROOT / "crates" / "acdso-core-rs" / "src"
        rs_files = sorted(core_src.glob("*.rs"))
        assert len(rs_files) >= 5
        for rs_file in rs_files:
            text = rs_file.read_text(encoding="utf-8")
            # Strip line comments before scanning for `unsafe` keyword
            code_only = "\n".join(
                line for line in text.splitlines() if not line.lstrip().startswith("//")
            )
            assert not re.search(r"\bunsafe\b", code_only), (
                f"Forbidden `unsafe` keyword found in {rs_file.name}"
            )

    def test_ci_workflow_runs_typing_rust_and_zero_touch_path_checks(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        for required in (
            "ubuntu-latest",
            "macos-latest",
            "windows-latest",
            "cargo fmt --all -- --check",
            "cargo clippy --workspace --all-targets -- -D warnings",
            "cargo test --workspace",
            "python -m mypy src/acdso/contracts src/acdso/formal src/acdso/physics src/acdso/_rust_accel.py",
            "python -m pyright",
            "ZERO-TOUCH PATH VIOLATION",
        ):
            assert required in ci_text, f"Missing CI check: {required}"

        wxs_text = (REPO_ROOT / "packaging" / "windows" / "acdso.wxs").read_text(encoding="utf-8")
        assert not re.search(r"<\s*Environment\b", wxs_text, re.IGNORECASE)

    def test_bundle_staging_includes_py_typed_formal_and_contracts(self, tmp_path: Path):
        spec = importlib.util.spec_from_file_location(
            "acdso_build_bundle_m5", REPO_ROOT / "packaging" / "build_bundle.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        dry = mod.build_bundle(output_dir=tmp_path / "dry", require_launcher=False, dry_run=True)
        assert dry["dry_run"] is True

        stage_out = tmp_path / "staged"
        mod.build_bundle(output_dir=stage_out, require_launcher=False, dry_run=False)
        assert (stage_out / "src" / "acdso" / "py.typed").is_file()
        assert (stage_out / "src" / "acdso" / "formal" / "lean_bridge.py").is_file()
        assert (stage_out / "src" / "acdso" / "contracts" / "validator.py").is_file()
        assert (stage_out / "src" / "acdso" / "autoresearch" / "engine.py").is_file()
        assert (stage_out / "src" / "acdso" / "autoresearch" / "programs" / "tabular.md").is_file()
        assert (stage_out / "scripts" / "acdso_autoresearch.py").is_file()
