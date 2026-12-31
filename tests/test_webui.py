"""Tests for the ACDSO Web GUI backend and frontend workbench."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
UPLOADS_SAMPLES = REPO_ROOT / "uploads"
REPORTS_SAMPLES = REPO_ROOT / "reports"
NODE_EXE = Path(shutil.which("node") or r"C:\Program Files\nodejs\node.exe")


@pytest.fixture(autouse=True)
def isolated_webui_dirs(tmp_path, monkeypatch):
    """Isolate UPLOAD_DIR, REPORTS_DIR, and LOG_DIR so tests never pollute the repo."""
    import acdso.webui.app as webui_app

    up_dir = tmp_path / "uploads"
    rep_dir = tmp_path / "reports"
    log_dir = rep_dir / "webui_logs"
    up_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(webui_app, "UPLOAD_DIR", up_dir)
    monkeypatch.setattr(webui_app, "REPORTS_DIR", rep_dir)
    monkeypatch.setattr(webui_app, "LOG_DIR", log_dir)
    webui_app._invalidate_reports_cache()
    yield {"uploads": up_dir, "reports": rep_dir, "logs": log_dir}
    webui_app._invalidate_reports_cache()


@pytest.fixture
def client():
    from acdso.webui import create_app

    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _upload_sample(client, filename: str) -> dict:
    src = UPLOADS_SAMPLES / filename
    data = {"file": (io.BytesIO(src.read_bytes()), filename)}
    resp = client.post("/api/upload", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200, resp.get_data(as_text=True)
    return resp.get_json()


def _upload_bytes(client, filename: str, content: bytes) -> dict:
    data = {"file": (io.BytesIO(content), filename)}
    resp = client.post("/api/upload", data=data, content_type="multipart/form-data")
    return {"status": resp.status_code, "json": resp.get_json()}


class TestWebUIStartupAndAssets:
    def test_start_py_check_dependencies_avoids_importing_pandas(self):
        code = (
            f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
            "import start; start._check_dependencies(auto_install=False); "
            "assert 'pandas' not in sys.modules, 'pandas imported eagerly'; "
            "assert 'numpy' not in sys.modules, 'numpy imported eagerly'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    def test_webui_submodules_defer_heavy_ml_imports_and_create_app_fast(self):
        code = "\n".join([
            "import sys, time",
            "t0 = time.perf_counter()",
            "import acdso.webui",
            "import acdso.webui.column_validator",
            "import acdso.webui.forecast",
            "import acdso.webui.nl_plan",
            "import acdso.webui.app as wa",
            "t1 = time.perf_counter()",
            "for m in ('pandas', 'numpy', 'sklearn', 'scipy'):",
            "    assert m not in sys.modules, f'{m} eagerly imported'",
            "app = wa.create_app()",
            "t2 = time.perf_counter()",
            "for m in ('pandas', 'numpy', 'sklearn', 'scipy'):",
            "    assert m not in sys.modules, f'{m} imported during create_app()'",
            "total_ms = (t2 - t0) * 1000",
            "print(f'total_ms={total_ms:.2f} create_app_ms={(t2-t1)*1000:.2f}')",
            "assert (t2 - t1) < 0.5, f'create_app took {(t2-t1)*1000:.1f}ms'",
        ])
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout

    def test_wsgi_lazy_app_attribute(self):
        import acdso.webui.app as webui_app

        assert hasattr(webui_app.app, "test_client")
        assert webui_app.app is webui_app.app

    def test_index_renders_guided_workbench_without_contrast_or_encoding_issues(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        css_resp = client.get("/static/workbench.css")
        assert css_resp.status_code == 200
        css = css_resp.get_data(as_text=True)
        charts_resp = client.get("/static/charts.js")
        assert charts_resp.status_code == 200
        charts_js = charts_resp.get_data(as_text=True)
        wb_resp = client.get("/static/workbench.js")
        assert wb_resp.status_code == 200
        wb_js = wb_resp.get_data(as_text=True)

        bundle = "\n".join((html, css, charts_js, wb_js))
        for token in (
            'meta name="color-scheme"',
            "/static/workbench.css",
            "/static/charts.js",
            "/static/workbench.js",
            "recentUploads",
            "targetPickerList",
            "goalPredictBtn",
            "goalTrainBtn",
            "runMode",
            "advancedFlags",
            "pipelineStepper",
            "reportInspector",
            "queueIfBusy",
            "compareRunsBtn",
            ".msg.warn",
            "safeFetchJson",
            "syncDecisionOptsVisibility",
            'data-match="data loading"',
            "state.columnsBlocked = false;",
            "EventSource",
            "renderParetoPlotHtml",
            "enhanceSortableTable",
        ):
            assert token in bundle, f"Missing workbench token {token!r}"
        assert "#c33" not in bundle.lower()
        assert "\ufffd" not in bundle

    def test_index_script_passes_node_syntax_check(self, client, tmp_path):
        if not NODE_EXE.is_file():
            pytest.skip("Node.js not installed at expected path")
        html = client.get("/").get_data(as_text=True)
        match = re.search(r"<script>(.*?)</script>", html, re.DOTALL)
        assert match is not None, "Could not find bootstrap <script> block in index.html"
        charts_js = client.get("/static/charts.js").get_data(as_text=True)
        wb_js = client.get("/static/workbench.js").get_data(as_text=True)

        for name, content in (
            ("bootstrap.js", match.group(1)),
            ("charts.js", charts_js),
            ("workbench.js", wb_js),
        ):
            js_file = tmp_path / name
            js_file.write_text(content, encoding="utf-8")
            proc = subprocess.run(
                [str(NODE_EXE), "--check", str(js_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert proc.returncode == 0, f"{name}: {proc.stderr or proc.stdout}"


class TestWebUIUploadsAndPersistence:
    def test_upload_real_tips_csv_and_persist_across_app_restarts(self, client):
        uploaded = _upload_sample(client, "tips_0cccb3b1499e.csv")
        assert uploaded["rows"] == 244
        assert len(uploaded["columns"]) == 7
        assert len(uploaded["preview"]) == 10
        assert uploaded["size_bytes"] > 0
        assert "column_stats" in uploaded
        stats_by_name = {s["name"]: s for s in uploaded["column_stats"]}
        assert stats_by_name["total_bill"]["role_hint"] == "numeric"
        assert stats_by_name["total_bill"]["predictable"] is True

        # New app instance simulates server restart reading .uploads_index.json
        from acdso.webui import create_app

        restarted = create_app().test_client()
        listed = restarted.get("/api/uploads").get_json()["uploads"]
        assert any(u["upload_id"] == uploaded["upload_id"] for u in listed)

        detail = restarted.get(f"/api/uploads/{uploaded['upload_id']}")
        assert detail.status_code == 200
        djson = detail.get_json()
        assert djson["rows"] == 244
        assert len(djson["preview"]) == 10

    def test_upload_rejects_missing_or_bad_extension(self, client):
        r_empty = client.post("/api/upload", data={}, content_type="multipart/form-data")
        assert r_empty.status_code == 400
        r_bad = _upload_bytes(client, "malware.exe", b"MZ")
        assert r_bad["status"] == 400
        assert "Unsupported file type" in r_bad["json"]["error"]

    def test_upload_explains_every_excluded_column(self, client):
        csv_text = (
            "record_id,dt,const_col,empty_col\n"
            "1,2026-01-01,same,\n"
            "2,2026-01-02,same,\n"
            "3,2026-01-03,same,\n"
        )
        res = _upload_bytes(client, "all_excluded.csv", csv_text.encode("utf-8"))
        assert res["status"] == 200
        j = res["json"]
        assert j["predictable_columns"] == []
        excl = j["excluded_columns"]
        assert excl["record_id"]["reason"] in ("id_like", "unique_non_float")
        assert excl["dt"]["reason"] == "datetime"
        assert excl["const_col"]["reason"] == "constant"
        assert excl["empty_col"]["reason"] == "all_null"

    def test_lazy_discovery_of_existing_upload_files_without_index(self, isolated_webui_dirs):
        from acdso.webui import create_app

        src = UPLOADS_SAMPLES / "tips_0cccb3b1499e.csv"
        dest = isolated_webui_dirs["uploads"] / "tips_abc123def456.csv"
        dest.write_bytes(src.read_bytes())

        c = create_app().test_client()
        listed = c.get("/api/uploads").get_json()["uploads"]
        entry = next(u for u in listed if u["upload_id"] == "abc123def456")
        assert entry["needs_inspect"] is True
        assert entry["columns"] == []

        detail = c.get("/api/uploads/abc123def456")
        assert detail.status_code == 200
        dj = detail.get_json()
        assert dj["needs_inspect"] is False
        assert dj["rows"] == 244
        assert len(dj["columns"]) == 7


class TestWebUISuggestionsAndValidation:
    def test_suggest_target_real_datasets_fast_and_zero_warnings(self, client):
        for fn in (
            "tips_0cccb3b1499e.csv",
            "scratch_domains_92b347bb484a.csv",
            "yearJFrog-data-transfer-20250821-20260814_146d8b6117aa.csv",
        ):
            up = _upload_sample(client, fn)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", UserWarning)
                t0 = time.perf_counter()
                resp = client.post("/api/suggest-target", json={"upload_id": up["upload_id"]})
                cold_ms = (time.perf_counter() - t0) * 1000
                t1 = time.perf_counter()
                resp_warm = client.post("/api/suggest-target", json={"upload_id": up["upload_id"]})
                warm_ms = (time.perf_counter() - t1) * 1000

            assert resp.status_code == 200
            assert resp_warm.status_code == 200
            assert not caught, f"Unexpected warnings on {fn}: {[str(w.message) for w in caught]}"
            assert cold_ms < 500.0, f"Cold suggest-target too slow on {fn}: {cold_ms:.1f}ms"
            assert warm_ms < 25.0, f"Cached suggest-target too slow on {fn}: {warm_ms:.1f}ms"
            data = resp.get_json()
            assert data["cached"] is False
            assert resp_warm.get_json()["cached"] is True
            assert len(data["suggestions"]) >= 1
            for s in data["suggestions"]:
                assert s["column"] in up["predictable_columns"]

    def test_suggest_target_wide_100_col_csv_sub_500ms(self, client):
        import numpy as np
        import pandas as pd

        rng = np.random.default_rng(7)
        cols = {f"f_{i}": rng.normal(size=1200) for i in range(99)}
        cols["target_revenue"] = 2.0 * cols["f_0"] - 1.5 * cols["f_1"] + rng.normal(scale=0.1, size=1200)
        buf = io.BytesIO()
        pd.DataFrame(cols).to_csv(buf, index=False)
        up = _upload_bytes(client, "wide100.csv", buf.getvalue())["json"]

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            t0 = time.perf_counter()
            resp = client.post("/api/suggest-target", json={"upload_id": up["upload_id"]})
            ms = (time.perf_counter() - t0) * 1000
        assert resp.status_code == 200
        assert not caught
        assert ms < 500.0, f"100-col suggest-target took {ms:.1f}ms"

    def test_suggest_horizon_real_jfrog_and_bounded_reads(self, client):
        up = _upload_sample(client, "yearJFrog-data-transfer-20250821-20260814_146d8b6117aa.csv")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            resp = client.post(
                "/api/suggest-horizon",
                json={
                    "upload_id": up["upload_id"],
                    "datetime_col": "Date",
                    "target_col": "Total Data Transfer (B)",
                },
            )
        assert resp.status_code == 200
        assert not caught, f"Unexpected warnings: {[str(w.message) for w in caught]}"
        data = resp.get_json()
        assert data["grain"] == "M"
        assert isinstance(data["horizon"], int) and data["horizon"] >= 1

        # Cached hit
        resp2 = client.post(
            "/api/suggest-horizon",
            json={
                "upload_id": up["upload_id"],
                "datetime_col": "Date",
                "target_col": "Total Data Transfer (B)",
            },
        )
        assert resp2.get_json()["cached"] is True

        # Unknown column returns 400
        bad = client.post(
            "/api/suggest-horizon",
            json={"upload_id": up["upload_id"], "datetime_col": "NoSuchCol", "target_col": "Total Data Transfer (B)"},
        )
        assert bad.status_code == 400

    def test_validate_columns_blocks_conflicts_and_allows_valid(self, client):
        up = _upload_sample(client, "tips_0cccb3b1499e.csv")
        uid = up["upload_id"]

        # Same-column dual role
        r_dual = client.post("/api/validate-columns", json={"upload_id": uid, "predict": ["tip"], "exclude": ["tip"]})
        assert r_dual.status_code == 200
        assert r_dual.get_json()["ok"] is False

        # Predict vs target mismatch
        r_mismatch = client.post(
            "/api/validate-columns",
            json={"upload_id": uid, "predict": ["tip"], "target": ["total_bill"]},
        )
        assert r_mismatch.status_code == 200
        j_mm = r_mismatch.get_json()
        assert j_mm["ok"] is False
        assert any(i["severity"] == "block" for i in j_mm["issues"])

        # Exclude leaves zero features
        all_other = [c for c in up["columns"] if c != "tip"]
        r_nofeat = client.post(
            "/api/validate-columns",
            json={"upload_id": uid, "predict": ["tip"], "exclude": all_other},
        )
        assert r_nofeat.get_json()["ok"] is False

        # Valid selection
        r_ok = client.post(
            "/api/validate-columns",
            json={"upload_id": uid, "predict": ["tip"], "exclude": ["smoker"]},
        )
        assert r_ok.get_json()["ok"] is True

    def test_nl_plan_real_scratch_domains_and_numeric_time_guard(self, client):
        up = _upload_sample(client, "scratch_domains_92b347bb484a.csv")
        resp = client.post(
            "/api/nl-plan",
            json={"upload_id": up["upload_id"], "prompt": "predict ai_provider_label from domain features"},
        )
        assert resp.status_code == 200
        plan = resp.get_json()
        assert plan["predict"] == ["ai_provider_label"]

        # Numeric column with "time" substring must not become datetime_col
        lines = ["Date,lifetime_value,response_time_ms,label"]
        for i in range(30):
            lines.append(f"2026-01-{(i % 28) + 1:02d},{100 + i},{10 + (i % 5)},{i % 2}")
        up2 = _upload_bytes(client, "nl_guard.csv", "\n".join(lines).encode("utf-8"))["json"]
        resp2 = client.post("/api/nl-plan", json={"upload_id": up2["upload_id"], "prompt": "predict label"})
        assert resp2.status_code == 200
        dt = resp2.get_json()["datetime_col"]
        assert dt == ["Date"], f"Unexpected datetime_col: {dt}"


class TestWebUIForecast:
    def test_forecast_real_jfrog_csv_and_cleanup(self, client):
        up = _upload_sample(client, "yearJFrog-data-transfer-20250821-20260814_146d8b6117aa.csv")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            resp = client.post(
                "/api/forecast",
                json={
                    "upload_id": up["upload_id"],
                    "date_col": "Date",
                    "value_col": "Total Data Transfer (B)",
                    "agg": "sum",
                    "horizon": 3,
                },
            )
        assert resp.status_code == 200
        assert not caught
        data = resp.get_json()
        assert len(data["forecast"]) == 3
        assert len(data["history"]) >= 12
        assert data["chosen_method"]
        csv_path = data["csv_path"]

        art = client.get(f"/api/artifact?path={csv_path}")
        assert art.status_code == 200
        art.close()

        del_resp = client.delete(f"/api/reports?path={csv_path}")
        assert del_resp.status_code == 200

    def test_forecast_count_on_non_numeric_and_invalid_bounds_400(self, client):
        up = _upload_sample(client, "yearJFrog-data-transfer-20250821-20260814_146d8b6117aa.csv")
        uid = up["upload_id"]

        ok_count = client.post(
            "/api/forecast",
            json={"upload_id": uid, "date_col": "Date", "value_col": "Service", "agg": "count", "horizon": 2},
        )
        assert ok_count.status_code == 200

        for bad_payload in (
            {"upload_id": uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "horizon": 0},
            {"upload_id": uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "horizon": -3},
            {"upload_id": uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "horizon": 99},
            {"upload_id": uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "horizon": True},
            {"upload_id": uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "grain": "INVALID"},
            {"upload_id": uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "agg": "median"},
            {"upload_id": uid, "date_col": "Total Data Transfer (B)", "value_col": "Number Of Files Transferred", "horizon": 2},
            {"upload_id": uid, "date_col": "Date", "value_col": "NoSuchCol", "horizon": 2},
        ):
            bad = client.post("/api/forecast", json=bad_payload)
            assert bad.status_code == 400, f"Expected 400 for {bad_payload}, got {bad.status_code}"

    def test_forecast_long_filename_and_value_col_bounded_in_deep_reports_dir(self, tmp_path, monkeypatch):
        import acdso.webui.app as webui_app
        from acdso.webui import create_app

        deep_rep = tmp_path
        while len(str(deep_rep.resolve())) < 175:
            rem = 185 - len(str(deep_rep.resolve())) - 9
            if rem <= 3:
                break
            deep_rep = deep_rep / ("d" * min(40, rem))
        deep_rep = deep_rep / "reports"
        deep_rep.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(webui_app, "REPORTS_DIR", deep_rep)
        monkeypatch.setattr(webui_app, "LOG_DIR", deep_rep / "webui_logs")

        app = create_app()
        app.config["TESTING"] = False
        c = app.test_client()

        long_fname = f"telemetry_export_2025_2026_us_east_{'x' * 125}.csv"
        long_col = f"Cumulative_Data_Transfer_Metric_{'Y' * 55}"
        assert len(long_fname) > 150
        assert len(long_col) > 80

        rows = [f"Date,{long_col}"] + [f"2025-0{i}-01,{100 * i}" for i in range(1, 7)]
        up = _upload_bytes(c, long_fname, ("\n".join(rows) + "\n").encode("utf-8"))
        assert up["status"] == 200, up
        uid = up["json"]["upload_id"]

        resp = c.post(
            "/api/forecast",
            json={"upload_id": uid, "date_col": "Date", "value_col": long_col, "horizon": 2},
        )
        assert resp.status_code == 200, resp.get_data(as_text=True)
        assert resp.content_type.startswith("application/json")
        data = resp.get_json()
        csv_path = data["csv_path"]
        assert csv_path.startswith("forecast_") and csv_path.endswith(".csv")
        assert webui_app._run_key(csv_path) is not None

        full_path = deep_rep / csv_path
        assert full_path.is_file()
        assert len(str(full_path.resolve())) < 260

        art = c.get(f"/api/artifact?path={csv_path}")
        assert art.status_code == 200
        art.close()

        del_resp = c.delete(f"/api/reports?path={csv_path}")
        assert del_resp.status_code == 200


class TestWebUIRunJobsProgressAndStop:
    def test_run_rejects_invalid_inputs_400(self, client):
        r_no_file = client.post("/api/run", json={})
        assert r_no_file.status_code == 400

        up = _upload_sample(client, "tips_0cccb3b1499e.csv")
        uid = up["upload_id"]

        for bad_payload in (
            {"upload_id": uid},
            {"upload_id": uid, "predict": ["tip"], "target": ["total_bill"]},
            {"upload_id": uid, "predict": ["tip"], "horizon": 0},
            {"upload_id": uid, "predict": ["tip"], "horizon": -2},
            {"upload_id": uid, "predict": ["tip"], "budget": -1.5},
            {"upload_id": uid, "predict": ["tip"], "time_budget": 0},
            {"upload_id": uid, "predict": ["no_such_column"]},
        ):
            resp = client.post("/api/run", json=bad_payload)
            assert resp.status_code == 400, f"Expected 400 for {bad_payload}, got {resp.status_code}"

    def test_job_progress_streaming_conflict_and_stop(self, client, tmp_path, monkeypatch):
        import acdso.webui.app as webui_app

        dummy_runner = tmp_path / "dummy_runner.py"
        dummy_runner.write_text(
            "import sys, time\n"
            "print('[ACDSO_PROGRESS] {\"phase\": 2, \"total\": 6, \"name\": \"Auto EDA\", \"status\": \"running\", \"detail\": \"profiling\"}', flush=True)\n"
            "print('[ACDSO_PROGRESS] invalid json line', flush=True)\n"
            "if '--horizon' in sys.argv:\n"
            "    time.sleep(10)\n"
            "print('[ACDSO_PROGRESS] {\"phase\": 6, \"total\": 6, \"name\": \"Report\", \"status\": \"done\", \"detail\": \"complete\"}', flush=True)\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(webui_app, "RUNNER", dummy_runner)

        up = _upload_sample(client, "tips_0cccb3b1499e.csv")
        uid = up["upload_id"]

        # Start slow run (horizon=5 triggers sleep) so we can verify progress, 409, and stop
        r_start = client.post("/api/run", json={"upload_id": uid, "predict": ["tip"], "horizon": 5})
        assert r_start.status_code == 200, r_start.get_data(as_text=True)
        job_id = r_start.get_json()["job_id"]

        # Wait briefly for progress line to stream
        prog = None
        for _ in range(30):
            js = client.get(f"/api/job/{job_id}").get_json()
            if js.get("progress"):
                prog = js["progress"]
                break
            time.sleep(0.05)

        assert prog is not None
        assert prog["phase"] == 2
        assert prog["total"] == 6
        assert prog["percent"] == 33
        assert prog["name"] == "Auto EDA"
        assert any("[phase 2/6] Auto EDA (running) - profiling" in ln for ln in js["lines"])
        assert all('{"phase":' not in ln for ln in js["lines"])
        assert any("invalid json line" in ln for ln in js["lines"])

        # /api/health exposes active_job
        health = client.get("/api/health").get_json()
        assert health["active_job"] == job_id

        # Concurrent run returns 409
        r_conflict = client.post("/api/run", json={"upload_id": uid, "predict": ["tip"]})
        assert r_conflict.status_code == 409

        # Stop via /api/stop/<id> alias
        r_stop = client.post(f"/api/stop/{job_id}")
        assert r_stop.status_code == 200
        assert r_stop.get_json()["status"] == "cancelled"

        # Wait until pump finishes
        for _ in range(30):
            if client.get(f"/api/job/{job_id}").get_json()["status"] != "running":
                break
            time.sleep(0.05)

        # Verify jobs list includes progress
        jobs = client.get("/api/jobs").get_json()["jobs"]
        assert any(j["job_id"] == job_id and j["progress"] is not None for j in jobs)


class TestWebUIReportSummaryAndSecurity:
    def test_reports_listing_skips_webui_logs_and_invalidates_on_delete(self, client, isolated_webui_dirs):
        rep = isolated_webui_dirs["reports"]
        logs = isolated_webui_dirs["logs"]
        (logs / "run_secret.log").write_text("log", encoding="utf-8")
        (rep / "sample_123456.json").write_text('{"summary": {}}', encoding="utf-8")

        listed = client.get("/api/reports").get_json()["reports"]
        paths = [r["path"] for r in listed]
        assert "sample_123456.json" in paths
        assert all("webui_logs" not in p and not p.endswith(".log") for p in paths)

        del_r = client.delete("/api/reports?path=sample_123456.json")
        assert del_r.status_code == 200
        listed2 = client.get("/api/reports").get_json()["reports"]
        assert all(r["path"] != "sample_123456.json" for r in listed2)

    def test_report_summary_combined_audit_and_csv(self, client, isolated_webui_dirs):
        rep = isolated_webui_dirs["reports"]
        real_combined = REPORTS_SAMPLES / "autonomous_AI_list_ea6b78f6968f_Application_combined.json"
        if real_combined.is_file():
            (rep / real_combined.name).write_bytes(real_combined.read_bytes())
            resp = client.get(f"/api/report-summary?path={real_combined.name}")
            assert resp.status_code == 200
            data = resp.get_json()
            assert data["kind"] == "combined"
            assert "eda_html" not in data
            assert "console_output" not in data
            assert len(data["phases"]) == 9
            assert data["eda_report"]["quality_score"] == pytest.approx(52.7)

        audit_payload = {
            "risk_report": {"task": "classification", "vif_max": 2.4, "notes": ["Low risk"]},
            "candidates_evaluated": [{"model_name": "LightGBM", "metric": 0.91, "train_time_s": 1.2}],
            "pareto_front": [{"model_name": "LightGBM"}],
            "selected": {"model_name": "LightGBM", "metric": 0.91},
        }
        (rep / "audit_demo.json").write_text(json.dumps(audit_payload), encoding="utf-8")
        r_audit = client.get("/api/report-summary?path=audit_demo.json")
        assert r_audit.status_code == 200
        aj = r_audit.get_json()
        assert aj["kind"] == "audit"
        assert aj["selected_model"]["model_name"] == "LightGBM"
        assert len(aj["pareto_front"]) == 1

        csv_rows = ["a,b,target_predicted"] + [f"{i},{i*2},{i%2}" for i in range(120)]
        (rep / "predictions_demo_target_full_dataset.csv").write_text("\n".join(csv_rows), encoding="utf-8")
        r_csv = client.get("/api/report-summary?path=predictions_demo_target_full_dataset.csv&limit=50")
        assert r_csv.status_code == 200
        cj = r_csv.get_json()
        assert cj["kind"] == "csv"
        assert cj["total_rows"] == 120
        assert len(cj["rows"]) == 50
        assert "target_predicted" in cj["prediction_stats"]

    def test_report_summary_blocks_traversal_and_webui_logs(self, client, isolated_webui_dirs):
        (isolated_webui_dirs["logs"] / "run_1.log").write_text("x", encoding="utf-8")
        assert client.get("/api/report-summary?path=../start.py").status_code == 403
        assert client.get("/api/report-summary?path=../../etc/passwd").status_code == 403
        assert client.get("/api/report-summary?path=webui_logs/run_1.log").status_code == 403
        assert client.get("/api/report-summary?path=does_not_exist.json").status_code == 404
        assert client.get("/api/report-summary").status_code == 400


class TestWebUIHardeningRegressions:
    def test_parse_progress_line_and_pump_survive_inf_nan_bool(self, client, tmp_path, monkeypatch):
        import acdso.webui.app as webui_app

        # Direct unit checks on _parse_progress_line
        for bad_line in (
            '[ACDSO_PROGRESS] {"phase": 1e309, "total": 6, "name": "InfPhase"}',
            '[ACDSO_PROGRESS] {"phase": -1e309, "total": 6, "name": "NegInf"}',
            '[ACDSO_PROGRESS] {"phase": Infinity, "total": 6, "name": "Infinity"}',
            '[ACDSO_PROGRESS] {"phase": NaN, "total": 6, "name": "NaNPhase"}',
            '[ACDSO_PROGRESS] {"phase": true, "total": 6, "name": "BoolPhase"}',
            '[ACDSO_PROGRESS] {"phase": 2, "total": false, "name": "BoolTotal"}',
            '[ACDSO_PROGRESS] {"phase": "not-a-num", "total": 6, "name": "StrPhase"}',
            '[ACDSO_PROGRESS] [1, 2, 3]',
        ):
            assert webui_app._parse_progress_line(bad_line) is None, f"Should reject {bad_line}"

        # None phase/total handled cleanly without crash
        parsed_none = webui_app._parse_progress_line(
            '[ACDSO_PROGRESS] {"phase": null, "total": null, "name": "Init", "status": "running"}'
        )
        assert parsed_none == {
            "phase": 0,
            "total": 0,
            "name": "Init",
            "status": "running",
            "percent": 0,
            "detail": "",
        }

        # End-to-end JobManager._pump survives malformed lines and keeps processing subsequent lines
        fuzz_runner = tmp_path / "fuzz_runner.py"
        fuzz_runner.write_text(
            "print('starting', flush=True)\n"
            "print('[ACDSO_PROGRESS] {\"phase\": 1e309, \"total\": 6, \"name\": \"InfPhase\"}', flush=True)\n"
            "print('[ACDSO_PROGRESS] {\"phase\": NaN, \"total\": 6, \"name\": \"NaNPhase\"}', flush=True)\n"
            "print('[ACDSO_PROGRESS] {\"phase\": true, \"total\": 6, \"name\": \"BoolPhase\"}', flush=True)\n"
            "print('[ACDSO_PROGRESS] {\"phase\": 3, \"total\": 6, \"name\": \"AutoML Training\", \"status\": \"running\"}', flush=True)\n"
            "print('[ACDSO_PROGRESS] {\"phase\": 6, \"total\": 6, \"name\": \"Report Generation\", \"status\": \"done\"}', flush=True)\n"
            "print('finished_all_lines', flush=True)\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(webui_app, "RUNNER", fuzz_runner)

        up = _upload_sample(client, "tips_0cccb3b1499e.csv")
        r = client.post("/api/run", json={"upload_id": up["upload_id"], "predict": ["tip"]})
        assert r.status_code == 200
        job_id = r.get_json()["job_id"]

        js = None
        for _ in range(40):
            js = client.get(f"/api/job/{job_id}").get_json()
            if js["status"] != "running":
                break
            time.sleep(0.05)

        assert js is not None
        assert js["status"] == "finished"
        assert js["progress"]["phase"] == 6
        assert js["progress"]["percent"] == 100
        assert js["progress"]["name"] == "Report Generation"
        assert any("finished_all_lines" in ln for ln in js["lines"])
        assert any("[phase 6/6] Report Generation (done)" in ln for ln in js["lines"])

    def test_artifact_returns_json_on_400_403_404(self, isolated_webui_dirs):
        from acdso.webui import create_app

        app = create_app()
        app.config["TESTING"] = False
        c = app.test_client()

        (isolated_webui_dirs["logs"] / "run_x.log").write_text("secret", encoding="utf-8")

        for path, expected_status in (
            ("", 400),
            (".", 403),
            ("../start.py", 403),
            ("webui_logs/run_x.log", 403),
            ("missing_artifact.json", 404),
        ):
            url = "/api/artifact" if path == "" else f"/api/artifact?path={path}"
            resp = c.get(url)
            assert resp.status_code == expected_status, f"path={path!r} -> {resp.status_code}"
            assert resp.content_type.startswith("application/json"), (
                f"Expected JSON error for {path!r}, got {resp.content_type}"
            )
            body = resp.get_json()
            assert isinstance(body, dict) and body.get("error")

    def test_post_routes_return_400_json_on_non_dict_and_non_iterable_payloads(self):
        from acdso.webui import create_app

        app = create_app()
        app.config["TESTING"] = False
        c = app.test_client()

        up = _upload_sample(c, "tips_0cccb3b1499e.csv")
        uid = up["upload_id"]

        endpoints = (
            "/api/run",
            "/api/validate-columns",
            "/api/suggest-target",
            "/api/suggest-horizon",
            "/api/nl-plan",
            "/api/forecast",
        )
        for ep in endpoints:
            for raw_payload in ("[1, 2, 3]", '"hello"', "123", "true", "null", "{bad json"):
                resp = c.post(ep, data=raw_payload, content_type="application/json")
                assert resp.status_code == 400, f"{ep} with {raw_payload!r} -> {resp.status_code}"
                assert resp.content_type.startswith("application/json")
                assert isinstance(resp.get_json(), dict) and resp.get_json().get("error")

        # Non-iterable / non-string role fields must return 400 JSON, never 500
        for ep in ("/api/run", "/api/validate-columns"):
            for bad_body in (
                {"upload_id": uid, "predict": 123},
                {"upload_id": uid, "predict": ["tip"], "exclude": 123},
                {"upload_id": uid, "target": {"a": 1}},
                {"upload_id": uid, "predict": True},
                {"upload_id": [1, 2], "predict": ["tip"]},
            ):
                resp = c.post(ep, json=bad_body)
                assert resp.status_code == 400, f"{ep} with {bad_body!r} -> {resp.status_code}"
                assert resp.content_type.startswith("application/json")
                assert isinstance(resp.get_json(), dict) and resp.get_json().get("error")

        # Forecast filters validation & scalar filter safety (use JFrog dates + Service filter)
        up_jf = _upload_sample(c, "yearJFrog-data-transfer-20250821-20260814_146d8b6117aa.csv")
        jf_uid = up_jf["upload_id"]

        for bad_fc in (
            {"upload_id": jf_uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "filters": {"Service": 123}},
            {"upload_id": jf_uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "filters": [1, 2]},
            {"upload_id": jf_uid, "date_col": "Date", "value_col": "Total Data Transfer (B)", "filters": {"Service": {"bad": 1}}},
            {"upload_id": jf_uid, "date_col": 123, "value_col": "Total Data Transfer (B)"},
        ):
            resp = c.post("/api/forecast", json=bad_fc)
            assert resp.status_code == 400, f"/api/forecast {bad_fc!r} -> {resp.status_code}"
            assert resp.content_type.startswith("application/json")
            assert isinstance(resp.get_json(), dict) and resp.get_json().get("error")

        # Scalar string filter should work cleanly (no 500)
        ok_scalar = c.post(
            "/api/forecast",
            json={
                "upload_id": jf_uid,
                "date_col": "Date",
                "value_col": "Total Data Transfer (B)",
                "filters": {"Service": "Artifactory"},
                "horizon": 2,
            },
        )
        assert ok_scalar.status_code == 200, ok_scalar.get_data(as_text=True)

    def test_forecast_write_oserror_returns_json_500(self, monkeypatch):
        import acdso.webui.app as webui_app
        from acdso.webui import create_app

        app = create_app()
        app.config["TESTING"] = False
        c = app.test_client()

        csv_bytes = (
            b"Date,val\n"
            b"2025-01-01,10\n"
            b"2025-02-01,12\n"
            b"2025-03-01,15\n"
            b"2025-04-01,18\n"
        )
        up = _upload_bytes(c, "disk_full_test.csv", csv_bytes)
        assert up["status"] == 200, up
        uid = up["json"]["upload_id"]

        def _raise_disk_full(*_args, **_kwargs):
            raise OSError("simulated disk full")

        monkeypatch.setattr(webui_app, "_write_forecast_csv", _raise_disk_full)

        resp = c.post(
            "/api/forecast",
            json={"upload_id": uid, "date_col": "Date", "value_col": "val", "horizon": 2},
        )
        assert resp.status_code == 500
        assert resp.content_type.startswith("application/json")
        body_text = resp.get_data(as_text=True)
        assert "<html" not in body_text.lower()
        body = resp.get_json()
        assert isinstance(body, dict) and "simulated disk full" in body.get("error", "")

        # Scoped /api/* handler preserves 404/405 HTTPException codes as JSON while non-/api/ routes keep HTML
        missing_resp = c.get("/api/does_not_exist_xyz")
        assert missing_resp.status_code == 404
        assert missing_resp.content_type.startswith("application/json")
        assert "<html" not in missing_resp.get_data(as_text=True).lower()
        missing_body = missing_resp.get_json()
        assert isinstance(missing_body, dict) and missing_body.get("error")

        method_resp = c.get("/api/upload")
        assert method_resp.status_code == 405
        assert method_resp.content_type.startswith("application/json")
        assert "<html" not in method_resp.get_data(as_text=True).lower()
        method_body = method_resp.get_json()
        assert isinstance(method_body, dict) and method_body.get("error")

        page_missing_resp = c.get("/nonexistent_page_xyz")
        assert page_missing_resp.status_code == 404
        assert page_missing_resp.content_type.startswith("text/html")

        def _raise_index_err(*_args, **_kwargs):
            raise OSError("simulated index error")

        monkeypatch.setattr(webui_app, "_save_upload_index", _raise_index_err)
        up_fail = c.post(
            "/api/upload",
            data={"file": (io.BytesIO(csv_bytes), "idx_fail.csv")},
            content_type="multipart/form-data",
        )
        assert up_fail.status_code == 500
        assert up_fail.content_type.startswith("application/json")
        assert "simulated index error" in (up_fail.get_json() or {}).get("error", "")

        def _raise_unexpected(*_args, **_kwargs):
            raise RuntimeError("simulated unexpected boom")

        monkeypatch.setattr(webui_app, "_all_report_files", _raise_unexpected)
        rep_fail = c.get("/api/reports")
        assert rep_fail.status_code == 500
        assert rep_fail.content_type.startswith("application/json")
        assert "<html" not in rep_fail.get_data(as_text=True).lower()
        assert "simulated unexpected boom" in (rep_fail.get_json() or {}).get("error", "")

    def test_upload_index_oserror_rollback_leaves_no_leftover_files_and_empty_uploads(
        self, isolated_webui_dirs, monkeypatch
    ):
        import acdso.webui.app as webui_app
        from acdso.webui import create_app

        app = create_app()
        app.config["TESTING"] = False
        c = app.test_client()

        csv_bytes = b"Date,val\n2025-01-01,10\n2025-02-01,12\n"

        def _raise_index_err(*_args, **_kwargs):
            raise OSError("simulated index error")

        monkeypatch.setattr(webui_app, "_save_upload_index", _raise_index_err)
        up_fail = c.post(
            "/api/upload",
            data={"file": (io.BytesIO(csv_bytes), "rollback_check.csv")},
            content_type="multipart/form-data",
        )
        assert up_fail.status_code == 500
        assert up_fail.content_type.startswith("application/json")
        assert "<html" not in up_fail.get_data(as_text=True).lower()
        assert "simulated index error" in (up_fail.get_json() or {}).get("error", "")

        leftover_csvs = list(isolated_webui_dirs["uploads"].glob("*.csv"))
        assert leftover_csvs == [], f"Expected zero leftover .csv files, found: {leftover_csvs}"

        listed = c.get("/api/uploads")
        assert listed.status_code == 200
        assert listed.get_json() == {"uploads": []}

    def test_concurrent_uploads_and_index_listing_thread_safe(self):
        from concurrent.futures import ThreadPoolExecutor

        from acdso.webui import create_app

        app = create_app()
        csv_bytes = (UPLOADS_SAMPLES / "tips_0cccb3b1499e.csv").read_bytes()
        errors = []

        def worker(idx: int):
            c = app.test_client()
            try:
                up = _upload_bytes(c, f"tips_thread_{idx}.csv", csv_bytes)
                assert up["status"] == 200
                lst = c.get("/api/uploads")
                assert lst.status_code == 200
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(worker, range(12)))
        assert not errors, f"Concurrent upload/list errors: {errors}"

    def test_nl_plan_rejects_categorical_time_column_as_datetime(self):
        """A categorical column named 'time' (e.g. Lunch/Dinner) must not be tagged datetime_col."""
        import pandas as pd

        from acdso.webui.nl_plan import build_plan

        tips_like = pd.DataFrame({
            "total_bill": [16.99, 10.34, 21.01, 23.68, 24.59, 25.29],
            "tip": [1.01, 1.66, 3.50, 3.31, 3.61, 4.71],
            "sex": ["Female", "Male", "Male", "Male", "Female", "Male"],
            "smoker": ["No", "No", "No", "No", "No", "No"],
            "day": ["Sun", "Sun", "Sun", "Sun", "Sun", "Sun"],
            "time": ["Dinner", "Lunch", "Dinner", "Lunch", "Dinner", "Dinner"],
            "size": [2, 3, 3, 2, 4, 4],
        })
        plan = build_plan("predict tip", tips_like)
        assert plan["predict"] == ["tip"]
        assert plan["datetime_col"] == []

        ts_df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-04-01"],
            "Price": [100.0, 105.0, 102.5, 110.0],
        })
        ts_plan = build_plan("predict Price", ts_df)
        assert ts_plan["predict"] == ["Price"]
        assert ts_plan["datetime_col"] == ["Date"]


class TestWebUISSEQueueAndCompare:
    """Verify SSE streaming, opt-in FIFO job queue, compare-reports API, and charts.js."""

    def test_sse_stream_emits_log_progress_status_and_done(self, client, monkeypatch, tmp_path):
        import acdso.webui.app as webui_app

        stub = tmp_path / "sse_stub.py"
        stub.write_text(
            "import json, sys, time\n"
            "print('[ACDSO_PROGRESS] ' + json.dumps({'phase': 1, 'total': 2, 'name': 'Data Loading', 'status': 'running', 'detail': ''}), flush=True)\n"
            "print('hello sse line', flush=True)\n"
            "time.sleep(0.1)\n"
            "print('[ACDSO_PROGRESS] ' + json.dumps({'phase': 2, 'total': 2, 'name': 'Report', 'status': 'done', 'detail': 'ok'}), flush=True)\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(webui_app, "RUNNER", stub)
        up = _upload_sample(client, "tips_0cccb3b1499e.csv")
        r = client.post("/api/run", json={"upload_id": up["upload_id"], "predict": ["tip"]})
        assert r.status_code == 200
        jid = r.get_json()["job_id"]

        stream_resp = client.get(f"/api/job/{jid}/stream?cursor=0&max_seconds=15")
        assert stream_resp.status_code == 200
        assert stream_resp.mimetype == "text/event-stream"
        # PEP 3333: WSGI apps must never emit hop-by-hop headers (Waitress enforces this strictly)
        hop_by_hop = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade"}
        emitted_hdrs = {k.lower() for k in stream_resp.headers.keys()}
        assert emitted_hdrs.isdisjoint(hop_by_hop), f"Hop-by-hop headers emitted: {emitted_hdrs & hop_by_hop}"
        body = stream_resp.get_data(as_text=True)
        assert "event: log" in body
        assert "hello sse line" in body
        assert "event: progress" in body
        assert "event: done" in body

    def test_fifo_queue_auto_promotes_and_supports_cancel(self, client, monkeypatch, tmp_path):
        import acdso.webui.app as webui_app

        stub = tmp_path / "queue_stub.py"
        stub.write_text(
            "import sys, time\n"
            "print('job args:', sys.argv[1:], flush=True)\n"
            "time.sleep(0.6)\n"
            "print('job done', flush=True)\n",
            encoding="utf-8",
        )
        monkeypatch.setattr(webui_app, "RUNNER", stub)
        up = _upload_sample(client, "tips_0cccb3b1499e.csv")
        uid = up["upload_id"]

        # Job 1 starts immediately
        r1 = client.post("/api/run", json={"upload_id": uid, "predict": ["tip"]})
        assert r1.status_code == 200
        j1 = r1.get_json()["job_id"]

        # Default (queue=False) still rejects with 409 + queueable=True
        r_conflict = client.post("/api/run", json={"upload_id": uid, "predict": ["tip"]})
        assert r_conflict.status_code == 409
        assert r_conflict.get_json().get("queueable") is True

        # Enqueue Job 2 & Job 3
        r2 = client.post("/api/run", json={"upload_id": uid, "predict": ["tip"], "queue": True})
        assert r2.status_code == 202
        j2 = r2.get_json()["job_id"]
        assert r2.get_json()["queue_position"] == 1

        r3 = client.post("/api/run", json={"upload_id": uid, "predict": ["smoker"], "queue": True})
        assert r3.status_code == 202
        j3 = r3.get_json()["job_id"]
        assert r3.get_json()["queue_position"] == 2

        q_list = client.get("/api/queue").get_json()
        assert len(q_list["queue"]) == 2

        # Cancel Job 3 while still queued
        r_del = client.delete(f"/api/queue/{j3}")
        assert r_del.status_code == 200
        assert client.get(f"/api/job/{j3}").get_json()["status"] == "cancelled"

        # Wait for Job 1 and auto-promoted Job 2 to both finish cleanly
        deadline = time.time() + 10.0
        while time.time() < deadline:
            s1 = client.get(f"/api/job/{j1}").get_json()["status"]
            s2 = client.get(f"/api/job/{j2}").get_json()["status"]
            if s1 == "finished" and s2 == "finished":
                break
            time.sleep(0.15)
        assert client.get(f"/api/job/{j1}").get_json()["status"] == "finished"
        assert client.get(f"/api/job/{j2}").get_json()["status"] == "finished"

    def test_compare_reports_deltas_and_traversal_guard(self, client, isolated_webui_dirs):
        rep_dir = isolated_webui_dirs["reports"]
        r1_path = rep_dir / "exp_base_combined.json"
        r2_path = rep_dir / "exp_challenger_combined.json"
        r1_path.write_text(
            json.dumps({
                "target": "tip",
                "task": "regression",
                "selected_model": {"name": "Ridge", "metrics": {"metric": 0.40, "train_time_s": 0.5, "peak_mem_mb": 2.0, "risk_penalty": 0.2}},
                "dataset_info": {"rows": 244, "columns": 7},
                "candidates_evaluated": [{"name": "Ridge", "metric": 0.40}],
                "pareto_front": [{"name": "Ridge"}],
            }),
            encoding="utf-8",
        )
        r2_path.write_text(
            json.dumps({
                "target": "tip",
                "task": "regression",
                "selected_model": {"name": "StackingEnsemble", "metrics": {"metric": 0.46, "train_time_s": 0.9, "peak_mem_mb": 3.5, "risk_penalty": 0.15}},
                "dataset_info": {"rows": 244, "columns": 7},
                "candidates_evaluated": [{"name": "Ridge", "metric": 0.40}, {"name": "StackingEnsemble", "metric": 0.46}],
                "pareto_front": [{"name": "Ridge"}, {"name": "StackingEnsemble"}],
            }),
            encoding="utf-8",
        )

        # Path traversal rejected with 403
        bad = client.post("/api/compare-reports", json={"paths": ["exp_base_combined.json", "../run_acdso.py"]})
        assert bad.status_code == 403

        # Valid comparison computes exact deltas
        ok = client.post("/api/compare-reports", json={"paths": ["exp_base_combined.json", "exp_challenger_combined.json"]})
        assert ok.status_code == 200
        body = ok.get_json()
        assert len(body["reports"]) == 2
        assert abs(body["reports"][1]["deltas"]["metric"] - 0.06) < 1e-6
        assert abs(body["reports"][1]["deltas"]["risk_penalty"] - (-0.05)) < 1e-6

    def test_charts_js_visualizations_and_xss_safety_in_node(self, client, tmp_path):
        if not NODE_EXE.is_file():
            pytest.skip("Node.js not installed")
        charts_js = client.get("/static/charts.js").get_data(as_text=True)
        driver = tmp_path / "charts_test.js"
        driver.write_text(
            charts_js
            + "\n"
            + r"""
const assert = require('assert');
const C = globalThis.ACDSOCharts;
const paretoHtml = C.renderParetoPlotHtml(
  [
    { name: 'Ridge<script>', metric: 0.42, train_time_s: 0.1, peak_mem_mb: 1.2, risk_penalty: 0.15 },
    { name: 'StackingEnsemble', metric: 0.48, train_time_s: 0.8, peak_mem_mb: 4.5, risk_penalty: 0.12 },
  ],
  [{ name: 'Ridge<script>' }, { name: 'StackingEnsemble' }],
  'StackingEnsemble',
  'train_time_s'
);
assert(paretoHtml.includes('<svg'), 'Pareto SVG missing');
assert(!paretoHtml.includes('<script>'), 'XSS leaked into Pareto SVG');

const fiHtml = C.renderFeatureImportanceHtml([
  { feature_name: 'total_bill', importance_mean: 0.72 },
  { feature_name: 'size', importance_mean: 0.19 },
]);
assert(fiHtml.includes('total_bill') && fiHtml.includes('<svg'), 'Feature importance SVG missing');

const diagHtml = C.renderPredictionDiagnosticsHtml(
  { sample_values: [{ row: 0, actual: 2.0, predicted: 2.2 }, { row: 1, actual: 5.0, predicted: 4.8 }] },
  'regression'
);
assert(diagHtml.includes('Actual vs. Predicted') && diagHtml.includes('<svg'), 'Diagnostics SVG missing');

const cmpHtml = C.renderRunComparisonHtml({
  reports: [
    { path: 'a.json', target: 'tip', selected_model: 'Ridge', metric: 0.4, train_time_s: 0.1, peak_mem_mb: 1.0, risk_penalty: 0.2, deltas: { metric: 0 } },
    { path: 'b.json', target: 'tip', selected_model: 'Stacking', metric: 0.45, train_time_s: 0.5, peak_mem_mb: 2.0, risk_penalty: 0.15, deltas: { metric: 0.05, train_time_s: 0.4, peak_mem_mb: 1.0, risk_penalty: -0.05 } },
  ],
});
assert(cmpHtml.includes('+0.0500') && cmpHtml.includes('Stacking'), 'Compare table missing deltas');
console.log('CHARTS_OK');
""",
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(NODE_EXE), str(driver)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
        assert "CHARTS_OK" in proc.stdout


class TestWebUIFolderPhysicsAndAutoConfigure:
    """Verify folder selection, Physics/HEP workbench, auto-created CLI flags, and report export."""

    def _make_hep_folder(self, base: Path) -> Path:
        hep = base / "minerva_sample"
        (hep / "flux").mkdir(parents=True, exist_ok=True)
        (hep / "channels" / "NukeCC1pip").mkdir(parents=True, exist_ok=True)
        (hep / "opendata_root").mkdir(parents=True, exist_ok=True)
        # Real numeric flux table
        (hep / "flux" / "minerva_me_numu_flux.txt").write_text(
            "0.0 1.0 0.0020\n"
            "1.0 2.0 0.0085\n"
            "2.0 4.0 0.0140\n"
            "4.0 6.0 0.0110\n"
            "6.0 10.0 0.0030\n",
            encoding="utf-8",
        )
        # Real NukeCC1pip W_exp + 4x4 covariance matrix
        (hep / "channels" / "NukeCC1pip" / "NukeCC1pip_CH_Wexp.txt").write_text(
            "1.0 1.20e-40 1.2e-41\n"
            "1.1 3.40e-40 2.8e-41\n"
            "1.2 4.10e-40 3.1e-41\n"
            "1.3 2.50e-40 2.2e-41\n"
            "1.4 0.0 0.0\n",
            encoding="utf-8",
        )
        (hep / "channels" / "NukeCC1pip" / "NukeCC1pip_CH_Wexp_cov_total.txt").write_text(
            "1.44e-82 0.30e-82 0.20e-82 0.10e-82\n"
            "0.30e-82 7.84e-82 0.90e-82 0.40e-82\n"
            "0.20e-82 0.90e-82 9.61e-82 0.70e-82\n"
            "0.10e-82 0.40e-82 0.70e-82 4.84e-82\n",
            encoding="utf-8",
        )
        # Also include a real tabular CSV inside the folder
        (hep / "minerva_ptmu_summary.csv").write_text(
            "ptmu_gev,dsigma_dpt,err_tot\n"
            "0.15,2.45e-39,2.1e-40\n"
            "0.32,4.10e-39,3.2e-40\n"
            "0.48,3.60e-39,2.9e-40\n"
            "0.70,2.15e-39,1.9e-40\n"
            "1.05,0.95e-39,1.1e-40\n"
            "1.75,0.22e-39,0.4e-40\n",
            encoding="utf-8",
        )
        return hep

    def test_load_folder_and_auto_configure_hep_and_local_file_traversal_guard(self, client, tmp_path):
        hep = self._make_hep_folder(tmp_path)

        # Reject missing folder & NUL byte cleanly
        assert client.post("/api/load-folder", json={"path": str(tmp_path / "does_not_exist")}).status_code == 400
        assert client.post("/api/load-folder", json={"path": "C:\\bad\x00path"}).status_code == 400

        # Load real HEP folder in-place (zero-copy)
        r = client.post("/api/load-folder", json={"path": str(hep)})
        assert r.status_code == 200, r.get_data(as_text=True)
        body = r.get_json()
        assert body["dataset_kind"] == "minerva_hep"
        assert body["total_files"] == 4
        assert "flux" in body["subdirs"] and "channels" in body["subdirs"]
        auto_cfg = body["auto_config"]
        assert auto_cfg["ok"] is True
        assert auto_cfg["flags"]["task"] == "physics"
        assert auto_cfg["flags"]["physics_mode"] == "minerva_hep"
        assert auto_cfg["flags"]["unfolding"] == "wiener_svd"
        assert auto_cfg["flags"]["plots"] is True
        assert auto_cfg["flags"]["gate0_advisory"] is True
        assert "--task physics" in auto_cfg["command"]
        assert "--dataset-dir" in auto_cfg["command"]
        assert "--plots" in auto_cfg["command"]

        fid = body["folder_id"]
        # Listed via GET /api/folders and GET /api/folders/<id>
        assert any(f["folder_id"] == fid for f in client.get("/api/folders").get_json()["folders"])
        assert client.get(f"/api/folders/{fid}").status_code == 200

        # Traversal outside loaded folder MUST return 403
        bad_trav = client.post("/api/load-local-file", json={"folder_id": fid, "relative_path": "../secret.csv"})
        assert bad_trav.status_code == 403

        # Valid CSV inside loaded folder loads zero-copy and auto-configures physics uncertainty mode
        ok_local = client.post(
            "/api/load-local-file",
            json={"folder_id": fid, "relative_path": "minerva_ptmu_summary.csv"},
        )
        assert ok_local.status_code == 200, ok_local.get_data(as_text=True)
        lj = ok_local.get_json()
        assert lj["is_local"] is True
        assert lj["auto_config"]["flags"]["task"] == "physics"
        assert lj["auto_config"]["flags"]["physics_mode"] == "uncertainty"
        assert lj["auto_config"]["flags"]["plots"] is True

    def test_upload_folder_multipart_and_auto_configure_tabular_datasets(self, client):
        # Browser folder upload (multipart webkitdirectory simulation)
        data = {
            "files": [
                (io.BytesIO(b"ptmu_gev,dsigma_dpt,err_tot\n0.2,1.2,0.1\n0.5,2.4,0.2\n0.9,1.1,0.1\n1.4,0.4,0.05\n"), "sample.csv"),
                (io.BytesIO(b"0.0 1.0 0.005\n1.0 2.0 0.012\n2.0 4.0 0.008\n"), "numi_flux.txt"),
            ],
            "paths": [
                "my_exp/channels/sample.csv",
                "my_exp/flux/numi_flux.txt",
            ],
        }
        ru = client.post("/api/upload-folder", data=data, content_type="multipart/form-data")
        assert ru.status_code == 200, ru.get_data(as_text=True)
        uj = ru.get_json()
        assert uj["source"] == "uploaded"
        assert uj["total_files"] == 2
        assert uj["auto_config"]["flags"]["task"] == "physics"

        # Auto-configure on standard regression CSV (tips)
        up_tips = _upload_sample(client, "tips_0cccb3b1499e.csv")
        ac_tips = client.post("/api/auto-configure", json={"upload_id": up_tips["upload_id"]})
        assert ac_tips.status_code == 200
        tj = ac_tips.get_json()
        assert tj["ok"] is True
        assert tj["flags"]["task"] in ("regression", "classification", "auto")
        assert len(tj["flags"]["predict"]) == 1
        assert "--predict" in tj["command"]

        # Auto-configure on survival dataset
        surv_csv = (
            b"age,biomarker,duration,event\n"
            b"45,1.2,12.5,1\n"
            b"52,2.1,24.0,0\n"
            b"61,0.8,8.2,1\n"
            b"39,1.9,30.1,0\n"
            b"57,2.4,15.3,1\n"
        )
        up_surv = _upload_bytes(client, "clinical_survival.csv", surv_csv)
        assert up_surv["status"] == 200
        ac_surv = client.post("/api/auto-configure", json={"upload_id": up_surv["json"]["upload_id"]})
        assert ac_surv.status_code == 200
        sj = ac_surv.get_json()
        assert sj["flags"]["task"] == "survival"
        assert sj["flags"]["time_col"] == "duration"
        assert sj["flags"]["event_col"] == "event"
        assert "--task survival" in sj["command"]

    def test_physics_cli_folder_run_generates_json_html_markdown_and_inspector_summary(
        self, client, isolated_webui_dirs, tmp_path
    ):
        from acdso.physics.cli_runner import run_physics_cli
        import acdso.webui.app as webui_app

        hep = self._make_hep_folder(tmp_path)
        rep_dir = isolated_webui_dirs["reports"]

        # Verify build_argv produces exact Physics CLI flags
        argv = webui_app.build_argv(
            {
                "task": "physics",
                "physics_mode": "minerva_hep",
                "unfolding": "wiener_svd",
                "plots": True,
                "gate0_advisory": True,
            },
            data_file=None,
            dataset_dir=hep,
        )
        assert "--dataset-dir" in argv and str(hep) in argv
        assert "--task" in argv and "physics" in argv
        assert "--physics-mode" in argv and "minerva_hep" in argv
        assert "--plots" in argv
        assert "--gate0-advisory" in argv

        # Execute real Physics/HEP CLI runner and confirm JSON + HTML + Markdown reports + plots exist
        payload = run_physics_cli(
            dataset_dir=hep,
            physics_mode="minerva_hep",
            unfolding="wiener_svd",
            plots=True,
            lean_audit=False,
            gate0_advisory=True,
            reports_dir=rep_dir,
        )
        assert payload["kind"] == "physics"
        assert payload["task"] == "physics"
        assert payload["run_folder"].startswith("runs/physics_")
        assert (rep_dir / payload["html_report_path"]).is_file()
        assert (rep_dir / payload["markdown_report_path"]).is_file()
        combined_jsons = list((rep_dir / "runs").rglob("physics_*_combined.json"))
        assert len(combined_jsons) == 1
        rel_json = combined_jsons[0].relative_to(rep_dir).as_posix()

        # Verify /api/report-summary returns kind="physics" with full structured physics payload
        r_sum = client.get(f"/api/report-summary?path={rel_json}")
        assert r_sum.status_code == 200, r_sum.get_data(as_text=True)
        sj = r_sum.get_json()
        assert sj["kind"] == "physics"
        assert sj["task"] == "physics"
        assert sj["physics"]["physics_mode"] == "minerva_hep"
        assert sj["physics"]["html_report_path"] == payload["html_report_path"]
        assert sj["physics"]["gate_runner"]["audit"]["blinded"] is True

        # Verify standalone HTML report is viewable inline via /api/artifact
        r_html = client.get(f"/api/artifact?path={payload['html_report_path']}&inline=1")
        assert r_html.status_code == 200
        assert "ACDSO Physics / HEP Report" in r_html.get_data(as_text=True)

    def test_workbench_ui_contains_folder_physics_and_auto_config_controls(self, client):
        html = client.get("/").get_data(as_text=True)
        wb_js = client.get("/static/workbench.js").get_data(as_text=True)
        for token in (
            "folderPathInput",
            "pickFolderBtn",
            "loadFolderBtn",
            "uploadFolderBtn",
            "folderInput",
            "webkitdirectory",
            "goalPhysicsBtn",
            "physicsOptsWrap",
            "f_physics_mode",
            "f_unfolding",
            "f_dataset_dir",
            "f_plots",
            "f_lean_audit",
            "f_gate0_advisory",
            "autoConfigBtn",
            "autoConfigCmdBtn",
            "copyCmdBtn",
            "autoConfigBanner",
        ):
            assert token in html, f"Missing HTML token {token!r}"
        for token in (
            "applyLoadedFolder",
            "applyAutoConfig",
            "runAutoConfigure",
            "/api/load-folder",
            "/api/upload-folder",
            "/api/pick-folder",
            "/api/auto-configure",
            "d.kind === 'physics'",
        ):
            assert token in wb_js, f"Missing JS token {token!r}"


class TestWebUIIconsAndFullCliParity:
    def test_custom_icons_security_headers_and_workspace_tabs(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"
        assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
        html = resp.get_data(as_text=True)
        for token in (
            "/static/acdso.ico",
            "/static/acdso-icon.svg",
            "/static/cli_parity.js",
            'id="workspaceTablist"',
            'id="ws-tab-swarm"',
            'id="ws-tab-candidates"',
            'id="ws-tab-cli"',
            'id="swarmStartBtn"',
            'id="swarmRunOnceBtn"',
            'id="deepVetRunBtn"',
            'id="cliRunBtn"',
        ):
            assert token in html, f"Missing CLI-parity HTML token {token!r}"

        fav = client.get("/favicon.ico")
        assert fav.status_code == 200
        assert fav.data[:4] == b"\x00\x00\x01\x00"

        svg_resp = client.get("/static/acdso-icon.svg")
        assert svg_resp.status_code == 200
        assert "<svg" in svg_resp.get_data(as_text=True)

        cli_js_resp = client.get("/static/cli_parity.js")
        assert cli_js_resp.status_code == 200
        if NODE_EXE.is_file():
            chk = subprocess.run(
                [str(NODE_EXE), "--check", str(REPO_ROOT / "src" / "acdso" / "webui" / "static" / "cli_parity.js")],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert chk.returncode == 0, chk.stderr

    def test_swarm_candidates_directives_logs_minerva_and_cli_runner(self, client, tmp_path, monkeypatch):
        from acdso.swarm.blackboard import SwarmBlackboard

        swarm_root = tmp_path / "swarm_test_root"
        swarm_root.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("ACDSO_SWARM_ROOT", str(swarm_root))

        # Seed blackboard with 1 promoted benchmark and 1 rejected EB + log file
        log_file = swarm_root / "logs" / "swarm_daemon.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_file.write_text("[08:00:00] [ASTRO] Scanning TIC 150428135\n[08:00:10] [VET] PROMOTED\n", encoding="utf-8")

        with SwarmBlackboard(swarm_root / "swarm_blackboard.sqlite3") as bb:
            c1 = bb.record_planet_candidate(
                {
                    "tic_id": 150428135,
                    "target_name": "TOI-700",
                    "sector": 1,
                    "period_days": 16.051,
                    "depth_ppm": 650.0,
                    "snr": 18.4,
                    "n_transits": 4,
                    "gate0_pass": True,
                    "gate1_pass": True,
                    "gate2_pass": True,
                    "promoted": True,
                    "novelty_status": "KNOWN_CONFIRMED",
                    "exofop_match": "TOI-700 c",
                    "audit_json": {"packet": {"tic_id": 150428135, "gaia_ruwe": 1.01}, "vetting": {"failure_reasons": []}},
                }
            )
            bb.record_planet_candidate(
                {
                    "tic_id": 232541676,
                    "target_name": "TIC 232541676",
                    "sector": 14,
                    "period_days": 14.37,
                    "depth_ppm": 170.0,
                    "snr": 10.7,
                    "n_transits": 5,
                    "gate0_pass": True,
                    "gate1_pass": False,
                    "gate2_pass": False,
                    "promoted": False,
                    "novelty_status": "FALSE_POSITIVE_SYSTEMATIC_NON_PERSISTENT",
                    "audit_json": {
                        "packet": {"tic_id": 232541676, "non_persistent_oos_flag": True},
                        "vetting": {"failure_reasons": ["gate1:non_persistent_out_of_sample_sectors"]},
                    },
                }
            )

        # 1. Status + Logs
        st = client.get("/api/swarm/status")
        assert st.status_code == 200
        st_data = st.get_json()
        assert st_data["ok"] is True
        assert st_data["blackboard"]["astro_summary"]["candidates_audited"] == 2

        lg = client.get("/api/swarm/logs?lines=10")
        assert lg.status_code == 200
        assert lg.get_json()["count"] == 2

        # 2. Candidates filtering & detail
        all_c = client.get("/api/swarm/candidates?filter=all").get_json()
        assert all_c["count"] == 2
        prom_c = client.get("/api/swarm/candidates?filter=promoted").get_json()
        assert prom_c["count"] == 1 and prom_c["candidates"][0]["tic_id"] == 150428135
        rej_c = client.get("/api/swarm/candidates?filter=rejected&q=232541676").get_json()
        assert rej_c["count"] == 1 and rej_c["candidates"][0]["non_persistent_oos_flag"] is True
        det = client.get(f"/api/swarm/candidates/{c1}")
        assert det.status_code == 200 and det.get_json()["candidate"]["tic_id"] == 150428135

        # 3. Directives (focus_sector & vet_star) + breaker reset + dry-run autostart
        d_resp = client.post(
            "/api/swarm/directive",
            json={
                "target_agent": "astro_hunter",
                "directive": "focus_sector",
                "payload": {"sector_min": 75, "sector_max": 90, "tmag_max": 11.5, "skip_known_planets": True},
            },
        )
        assert d_resp.status_code == 200
        assert d_resp.get_json()["applied"]["focus_sector_min"] == 75

        v_resp = client.post(
            "/api/swarm/directive",
            json={"target_agent": "astro_hunter", "directive": "vet_star", "payload": {"tic_id": 261136679}},
        )
        assert v_resp.status_code == 200
        assert v_resp.get_json()["applied"]["enqueued_tic"] == 261136679

        br_resp = client.post("/api/swarm/reset-breaker", json={"track": "all"})
        assert br_resp.status_code == 200 and "astro" in br_resp.get_json()["reset"]

        as_resp = client.post("/api/swarm/autostart", json={"action": "install", "dry_run": True})
        assert as_resp.status_code == 200 and as_resp.get_json()["dry_run"] is True

        # 4. MINERvA status & CLI entrypoints
        m_resp = client.get("/api/swarm/minerva")
        assert m_resp.status_code == 200 and m_resp.get_json()["ok"] is True

        eps_resp = client.get("/api/cli/entrypoints")
        assert eps_resp.status_code == 200
        ep_ids = {e["id"] for e in eps_resp.get_json()["entrypoints"]}
        assert "run_acdso.py" in ep_ids
        assert "scripts/acdso_swarm_daemon.py" in ep_ids
        assert "scripts/run_deep_vet.py" in ep_ids

        # 5. CLI Runner rejects arbitrary/unallowlisted paths and invalid deep-vet TIC IDs
        bad_ep = client.post("/api/cli/run", json={"entrypoint": "../evil.py", "args": ""})
        assert bad_ep.status_code == 400
        bad_tic = client.post("/api/astro/deep-vet", json={"tic_id": "not_a_number"})
        assert bad_tic.status_code == 400

        # 6. CLI Runner executes real allowlisted swarm status summary through JobManager
        run_resp = client.post(
            "/api/cli/run",
            json={
                "entrypoint": "scripts/acdso_swarm_daemon.py",
                "args": f'--status --summary --local-root "{swarm_root}"',
            },
        )
        assert run_resp.status_code == 200
        jid = run_resp.get_json()["job_id"]
        deadline = time.monotonic() + 20.0
        final = None
        while time.monotonic() < deadline:
            jr = client.get(f"/api/job/{jid}").get_json()
            if jr["status"] in ("finished", "failed", "cancelled"):
                final = jr
                break
            time.sleep(0.15)
        assert final is not None
        assert final["status"] == "finished", final
        assert final["returncode"] == 0
        joined = "\n".join(final["lines"])
        assert "ACDSO 24/7 Planet Hunter Status" in joined

        # 7. /api/health reports latest_job even after completion for page-leave session recovery
        h_resp = client.get("/api/health")
        assert h_resp.status_code == 200
        h_data = h_resp.get_json()
        assert h_data["latest_job"] is not None
        assert h_data["latest_job"]["job_id"] == jid
        assert h_data["latest_job"]["status"] == "finished"

    def test_live_daemon_activity_summary_and_ui_session_persistence(self, client, tmp_path, monkeypatch):
        import os
        from acdso.webui import create_app

        # 1. Verify live daemon activity elements & Autoresearch live panel exist in HTML + CSS
        html = client.get("/").get_data(as_text=True)
        css = client.get("/static/workbench.css").get_data(as_text=True)
        for token in (
            'id="headerDiscoveryAlert"',
            'id="candTabBadge"',
            'id="kpiPromotedTile"',
            'id="swarmDiscoveryBanner"',
            'id="swarmDaemonLivePill"',
            'id="swarmLiveActivityBox"',
            'id="swarmActivityPhase"',
            'id="swarmActivityClock"',
            'id="swarmActivityFill"',
            'id="swarmActiveTargets"',
            'id="arLiveCard"',
            'id="arJobStatus"',
            'id="arProgressFill"',
            'id="arLiveLog"',
        ):
            assert token in html, f"Missing live status HTML token {token!r}"
        assert "prefers-reduced-motion: reduce" in css
        assert ".daemon-live-strip" in css
        assert "@keyframes acdso-found-flash" in css
        assert ".discovery-found-flash" in css

        # 2. Seed a live PID + daemon_state.json + active scanning/deep-vetting/promoted log tail
        swarm_root = tmp_path / "live_swarm_root"
        (swarm_root / "logs").mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("ACDSO_SWARM_ROOT", str(swarm_root))
        (swarm_root / "swarm_daemon.pid").write_text(f"{os.getpid()}\n", encoding="utf-8")
        (swarm_root / "daemon_state.json").write_text(
            json.dumps(
                {
                    "status": "running",
                    "pid": os.getpid(),
                    "started_at_utc": "2026-12-30T13:18:22+00:00",
                    "updated_at_utc": "2026-12-31T01:31:40+00:00",
                    "tracks": ["astro", "sentinel"],
                    "cycles_completed": 122,
                    "last_cycle_elapsed_sec": 367.7,
                }
            ),
            encoding="utf-8",
        )
        (swarm_root / "logs" / "swarm_daemon.log").write_text(
            "\n".join(
                [
                    "[19:31:40] [CYCLE 122] Done in 367.7s | Audited=765 | Promoted=4 (novel=2) | Queued=31 | Next Sector=66",
                    "[19:31:40] [ASTRO] Scanning TIC 316283624 (TIC 316283624, Sector 65)...",
                    "[19:31:40] [ASTRO] Scanning TIC 440868083 (TIC 440868083, Sector 65)...",
                    "[19:31:40] [ASTRO] Scanning TIC 150428135 (TOI-700, Sector 65)...",
                    "[19:32:01] [ASTRO] Deep-vetting TIC 440868083 (P=10.5d, depth=900ppm, SNR=12.1, n_tr=5)...",
                    "[19:32:05] [VET] TIC 150428135 (TOI-700) -> PROMOTED (NOVEL_CANDIDATE)",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        lg = client.get("/api/swarm/logs?lines=50")
        assert lg.status_code == 200
        act = lg.get_json()["activity"]
        assert act["running"] is True
        assert act["current_cycle"] == 123
        assert act["scanning_in_cycle"] == 3
        assert act["deep_vetting_in_cycle"] == 1
        assert act["promoted_in_cycle"] == 1
        assert act["phase_percent"] >= 12
        assert "Deep-vetting" in act["current_phase"]
        stages = {t["tic_id"]: t["stage"] for t in act["active_targets"]}
        assert stages[316283624] == "scanning"
        assert stages[440868083] == "deep_vetting"
        assert stages[150428135] == "promoted"

        st = client.get("/api/swarm/status")
        assert st.status_code == 200
        st_json = st.get_json()
        assert st_json["activity"]["current_cycle"] == 123
        assert isinstance(st_json["latest_promoted"], list)

        # 3. Verify server-backed UI session persists across app restarts and rejects oversized payloads
        put_r = client.put(
            "/api/ui-session",
            json={
                "session": {
                    "activeWorkspace": "swarm",
                    "candFilter": "novel",
                    "workbench": {"uploadId": "abc123", "goalMode": "predict"},
                }
            },
        )
        assert put_r.status_code == 200
        assert put_r.get_json()["ok"] is True

        restarted_client = create_app().test_client()
        get_r = restarted_client.get("/api/ui-session")
        assert get_r.status_code == 200
        sess = get_r.get_json()["session"]
        assert sess["activeWorkspace"] == "swarm"
        assert sess["candFilter"] == "novel"
        assert sess["workbench"]["uploadId"] == "abc123"

        # Internal session file must stay hidden from /api/reports and /api/report-summary
        rep_paths = [r["path"] for r in restarted_client.get("/api/reports").get_json()["reports"]]
        assert ".webui_session.json" not in rep_paths
        assert restarted_client.get("/api/report-summary?path=.webui_session.json").status_code == 403

        too_big = client.put("/api/ui-session", json={"session": {"blob": "x" * 70_000}})
        assert too_big.status_code == 413

        # 4. Verify /api/swarm/run-once accepts comma-separated autoresearch track presets
        bad_tr = client.post("/api/swarm/run-once", json={"tracks": "not_a_real_track"})
        assert bad_tr.status_code == 400



