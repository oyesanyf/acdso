"""Tests for Cross-OS packaging, Windows MSI Zero-Touch PATH invariants, and Solo-Developer boundary guards."""

from __future__ import annotations

import importlib.util
import re
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_build_bundle():
    spec = importlib.util.spec_from_file_location(
        "acdso_build_bundle", REPO_ROOT / "packaging" / "build_bundle.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_bundle


build_bundle = _load_build_bundle()
WXS_PATH = REPO_ROOT / "packaging" / "windows" / "acdso.wxs"
MSI_BUILD_SCRIPT = REPO_ROOT / "packaging" / "windows" / "build_msi.ps1"
MACOS_SCRIPT = REPO_ROOT / "packaging" / "macos" / "build_macos.sh"
LINUX_SCRIPT = REPO_ROOT / "packaging" / "linux" / "build_linux.sh"
DESKTOP_FILE = REPO_ROOT / "packaging" / "linux" / "acdso.desktop"
SOLO_SHIP_SCRIPT = REPO_ROOT / "scripts" / "solo_pr_ship.ps1"
AUTO_REVIEW_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "auto-review-bot.yml"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "ci.yml"
RELEASE_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"


class TestWindowsMsiInvariants:
    def test_wxs_is_valid_xml_per_user_and_zero_touch_path(self):
        assert WXS_PATH.is_file()
        raw = WXS_PATH.read_text(encoding="utf-8")

        # Strict Zero-Touch PATH invariant: zero <Environment> tags anywhere
        assert not re.search(r"<\s*Environment\b", raw, re.IGNORECASE), (
            "Forbidden <Environment> tag detected in packaging/windows/acdso.wxs"
        )
        assert "HKCU\\Environment" not in raw
        assert "Session Manager\\Environment" not in raw

        root = ET.fromstring(raw)
        ns = {"w": "http://wixtoolset.org/schemas/v4/wxs"}
        pkg = root.find("w:Package", ns)
        assert pkg is not None
        assert pkg.attrib.get("Scope") == "perUser"
        assert pkg.attrib.get("UpgradeCode")

        # Verify BOTH CLI launcher (acdso-launcher.exe) and zero-console GUI launcher (acdso-gui.exe)
        files = root.findall(".//w:File", ns)
        file_ids = {f.attrib.get("Id") for f in files}
        assert "AcdsoLauncherExe" in file_ids
        assert "AcdsoGuiExe" in file_ids

        # Verify Start Menu & Desktop shortcuts target zero-console acdso-gui.exe with real custom icon
        icons = root.findall(".//w:Icon", ns)
        assert any(ic.attrib.get("Id") == "AcdsoAppIcon.ico" for ic in icons)
        props = root.findall(".//w:Property", ns)
        assert any(
            p.attrib.get("Id") == "ARPPRODUCTICON" and p.attrib.get("Value") == "AcdsoAppIcon.ico"
            for p in props
        )

        shortcuts = root.findall(".//w:Shortcut", ns)
        shortcut_ids = {s.attrib.get("Id") for s in shortcuts}
        assert "StartMenuAcdsoWebUI" in shortcut_ids
        assert "DesktopAcdsoWebUI" in shortcut_ids
        for sid in ("StartMenuAcdsoWebUI", "DesktopAcdsoWebUI"):
            sc = next(s for s in shortcuts if s.attrib.get("Id") == sid)
            assert sc.attrib.get("Target") == "[#AcdsoGuiExe]"
            assert sc.attrib.get("Icon") == "AcdsoAppIcon.ico"

        # Verify automatic dependency bootstrapper AND browser launch use zero-console acdso-gui.exe
        cas = root.findall(".//w:CustomAction", ns)
        bootstrap_ca = next((c for c in cas if c.attrib.get("Id") == "BootstrapAcdsoDeps"), None)
        assert bootstrap_ca is not None
        assert bootstrap_ca.attrib.get("FileRef") == "AcdsoGuiExe"
        assert "--bootstrap-deps" in (bootstrap_ca.attrib.get("ExeCommand") or "")
        assert bootstrap_ca.attrib.get("Execute") == "deferred"

        seq_customs = root.findall(".//w:InstallExecuteSequence/w:Custom", ns)
        assert any(
            c.attrib.get("Action") == "BootstrapAcdsoDeps" and c.attrib.get("After") == "InstallFiles"
            for c in seq_customs
        )

        launch_ca = next((c for c in cas if c.attrib.get("Id") == "LaunchAcdsoWebUI"), None)
        assert launch_ca is not None
        assert launch_ca.attrib.get("FileRef") == "AcdsoGuiExe"
        assert launch_ca.attrib.get("Return") == "asyncNoWait"

        publishes = root.findall(".//w:Publish", ns)
        assert any(
            p.attrib.get("Dialog") == "ExitDialog"
            and p.attrib.get("Control") == "Finish"
            and p.attrib.get("Value") == "LaunchAcdsoWebUI"
            for p in publishes
        )

    def test_build_msi_script_enforces_zero_touch_path_guard(self):
        text = MSI_BUILD_SCRIPT.read_text(encoding="utf-8")
        assert "Environment" in text
        assert "LaunchAcdsoWebUI" in text
        assert "setx" not in text.lower()


class TestCrossOsPackagingAndBundle:
    def test_bundle_staging_dry_run_and_full_stage(self, tmp_path: Path):
        plan = build_bundle(
            output_dir=tmp_path / "dry",
            require_launcher=False,
            dry_run=True,
        )
        assert plan["dry_run"] is True
        assert not (tmp_path / "dry").exists()

        stage_out = tmp_path / "staged"
        res = build_bundle(
            output_dir=stage_out,
            require_launcher=False,
            dry_run=False,
        )
        assert (stage_out / "start.py").is_file()
        assert (stage_out / "run_acdso.py").is_file()
        assert (stage_out / "requirements.txt").is_file()
        assert (stage_out / "docs" / "requirements.txt").is_file()
        assert (stage_out / "docs" / "INSTALLATION.md").is_file()
        assert (stage_out / "packaging" / "bootstrap_deps.py").is_file()
        assert (stage_out / "packaging" / "assets" / "acdso.ico").is_file()
        assert (stage_out / "packaging" / "assets" / "acdso-256.png").is_file()
        assert (stage_out / "scripts" / "acdso_swarm_daemon.py").is_file()
        assert (stage_out / "scripts" / "run_deep_vet.py").is_file()
        assert (stage_out / "src" / "acdso" / "webui" / "templates" / "index.html").is_file()
        assert (stage_out / "src" / "acdso" / "webui" / "static" / "acdso.ico").is_file()
        assert (stage_out / "src" / "acdso" / "webui" / "static" / "cli_parity.js").is_file()
        assert (stage_out / "SHA256SUMS.txt").is_file()
        assert int(res["manifest_entries"]) > 20

        # Verify multi-resolution ICO binary header (00 00 01 00 + >= 4 icon entries)
        ico_bytes = (REPO_ROOT / "packaging" / "assets" / "acdso.ico").read_bytes()
        assert ico_bytes[:4] == b"\x00\x00\x01\x00"
        icon_count = int.from_bytes(ico_bytes[4:6], "little")
        assert icon_count >= 4
        assert (REPO_ROOT / "crates" / "acdso-launcher" / "build.rs").is_file()

    def test_docs_requirements_and_auto_bootstrap_hooks(self, monkeypatch):
        docs_req = REPO_ROOT / "docs" / "requirements.txt"
        docs_install = REPO_ROOT / "docs" / "INSTALLATION.md"
        bootstrap_py = REPO_ROOT / "packaging" / "bootstrap_deps.py"
        assert docs_req.is_file()
        assert docs_install.is_file()
        assert bootstrap_py.is_file()

        req_text = docs_req.read_text(encoding="utf-8").lower()
        for pkg in ("numpy", "pandas", "scikit-learn", "scipy", "flask", "waitress", "textual", "rich", "pyarrow", "openpyxl", "pillow"):
            assert pkg in req_text, f"Missing {pkg} in docs/requirements.txt"

        # Verify macOS & Linux installers include automatic post-install dependency hooks
        macos_text = MACOS_SCRIPT.read_text(encoding="utf-8")
        assert "postinstall" in macos_text
        assert "--bootstrap-deps" in macos_text

        linux_text = LINUX_SCRIPT.read_text(encoding="utf-8")
        assert "DEBIAN/postinst" in linux_text
        assert "%post" in linux_text
        assert "--bootstrap-deps" in linux_text

        # Verify bootstrap_deps.py check-only & env skip work cleanly without mutating env
        spec = importlib.util.spec_from_file_location("acdso_bootstrap_deps", bootstrap_py)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        res = mod.bootstrap_dependencies(app_root=REPO_ROOT, check_only=True, quiet=True)
        assert res["ok"] is True
        assert res["requirements"].endswith("requirements.txt")

        monkeypatch.setenv("ACDSO_SKIP_AUTO_INSTALL", "1")
        skipped = mod.bootstrap_dependencies(app_root=REPO_ROOT, quiet=True)
        assert skipped["ok"] is True
        assert skipped["action"] == "skipped_by_env"

    def test_linux_desktop_and_cross_os_scripts_present(self):
        assert MACOS_SCRIPT.is_file()
        assert LINUX_SCRIPT.is_file()
        assert DESKTOP_FILE.is_file()

        desktop = DESKTOP_FILE.read_text(encoding="utf-8")
        assert "[Desktop Entry]" in desktop
        assert "Exec=/opt/acdso/acdso-launcher --web" in desktop
        assert "Icon=/opt/acdso/packaging/assets/acdso-256.png" in desktop
        assert "Terminal=false" in desktop


class TestSoloDeveloperAndWorkflowInvariants:
    def test_solo_pr_ship_enforces_acdso_repository_boundary(self):
        text = SOLO_SHIP_SCRIPT.read_text(encoding="utf-8")
        assert "oyesanyf/acdso" in text
        assert "git rev-parse --show-toplevel" in text
        assert "git remote get-url origin" in text
        assert "--body-file" in text
        # Must NEVER contain fallback slugs to foreign repositories
        for foreign in ("OshoosiClaw", "MusicFusion", "QuorumRAG", "AgentOctopus"):
            assert foreign not in text

    def test_github_workflows_exist_and_cover_all_three_os(self):
        for wf in (AUTO_REVIEW_WORKFLOW, CI_WORKFLOW, RELEASE_WORKFLOW):
            assert wf.is_file(), f"Missing workflow: {wf}"

        ci_text = CI_WORKFLOW.read_text(encoding="utf-8")
        for os_name in ("ubuntu-latest", "macos-latest", "windows-latest"):
            assert os_name in ci_text
        assert "cargo test --workspace" in ci_text
        assert "ZERO-TOUCH PATH VIOLATION" in ci_text

        bot_text = AUTO_REVIEW_WORKFLOW.read_text(encoding="utf-8")
        assert "ZERO-TOUCH PATH VIOLATION" in bot_text
        assert "oyesanyf" in bot_text


class TestTuiWebUiUnification:
    def test_webui_exposes_shortcuts_dialog_dense_mode_and_rust_health(self):
        from acdso.webui import create_app

        app = create_app()
        client = app.test_client()

        html = client.get("/").get_data(as_text=True)
        assert 'id="shortcutsDialog"' in html
        assert 'closedby="any"' in html
        assert 'id="denseModeBtn"' in html
        assert 'id="rustBadge"' in html

        health = client.get("/api/health").get_json()
        assert health["ok"] is True
        assert "rust_backend" in health
        assert isinstance(health["rust_backend"]["available"], bool)

    def test_launch_tui_defaults_to_webui_and_preserves_terminal_fallback(self, monkeypatch):
        import acdso.tui as tui_pkg
        import acdso.webui as webui_pkg

        called: dict[str, object] = {}

        def _fake_webui_run(argv=None):
            called["webui_argv"] = list(argv or [])
            return 0

        monkeypatch.setattr(webui_pkg, "run", _fake_webui_run)
        monkeypatch.delenv("ACDSO_TUI_TERMINAL", raising=False)
        monkeypatch.setattr(tui_pkg, "_is_headless_ssh", lambda: False)

        rc = tui_pkg.launch_tui(port=5099, no_browser=True)
        assert rc == 0
        assert called["webui_argv"] == ["--host", "127.0.0.1", "--port", "5099", "--no-browser"]

        # Verify --terminal still routes to terminal TUI
        import acdso.tui.app as tui_app

        monkeypatch.setattr(tui_app, "has_textual", lambda: False)
        monkeypatch.setattr(tui_app.FallbackTerminalUI, "run", lambda self: 42)
        assert tui_pkg.launch_tui(terminal=True) == 42

