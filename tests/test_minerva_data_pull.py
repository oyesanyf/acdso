"""Offline unit tests for scripts/pull_minerva_phase2_data.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest


def _load_pull_module() -> Any:
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "pull_minerva_phase2_data.py"
    spec = importlib.util.spec_from_file_location("pull_minerva_phase2_data", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parse_playlist_and_url_translation(tmp_path: Path) -> None:
    mod = _load_pull_module()
    pl = tmp_path / "playlist.txt"
    pl.write_text(
        "# comment\n\n"
        "root://fndcadoor.fnal.gov:1095/pnfs/fnal.gov/usr/minerva/persistent/OpenData/file1.root\n",
        encoding="utf-8",
    )
    uris = mod.parse_playlist_uris(pl)
    assert len(uris) == 1
    assert uris[0].startswith("root://fndcadoor.fnal.gov:1095/")

    webdav = mod.xrootd_to_webdav_urls(uris[0])
    assert webdav[0] == "https://fndcadoor.fnal.gov:2880/pnfs/fnal.gov/usr/minerva/persistent/OpenData/file1.root"
    assert any("fndca1.fnal.gov:2880" in u for u in webdav)

    osdf = mod.xrootd_to_osdf_urls(uris[0])
    assert "osdf:///fermilab/minerva/persistent/OpenData/file1.root" in osdf


def test_disk_space_precheck(tmp_path: Path) -> None:
    mod = _load_pull_module()
    free = mod.ensure_free_disk_space(tmp_path, 1024)
    assert free >= 1024
    with pytest.raises(RuntimeError, match="Insufficient free disk space"):
        mod.ensure_free_disk_space(tmp_path, 10**18)


def test_download_file_atomic_and_cleanup_on_error(tmp_path: Path) -> None:
    mod = _load_pull_module()

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/ok.bin":
                body = b"MINERVA_DATA_OK"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dest = tmp_path / "ok.bin"
        out = mod.download_file_atomic(
            f"http://127.0.0.1:{port}/ok.bin",
            dest,
            min_free_bytes=1024,
        )
        assert out == dest
        assert dest.read_bytes() == b"MINERVA_DATA_OK"
        assert not (tmp_path / "ok.bin.part").exists()

        bad_dest = tmp_path / "bad.bin"
        with pytest.raises(Exception):
            mod.download_file_atomic(
                f"http://127.0.0.1:{port}/missing.bin",
                bad_dest,
                min_free_bytes=1024,
            )
        assert not bad_dest.exists()
        assert not (tmp_path / "bad.bin.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_audit_nuclear_tables_offline(tmp_path: Path) -> None:
    mod = _load_pull_module()
    channels = tmp_path / "channels"
    for fam in mod.REQUIRED_CHANNEL_FAMILIES:
        fam_dir = channels / fam
        fam_dir.mkdir(parents=True, exist_ok=True)
        (fam_dir / f"{fam}_sample.csv").write_text("1,2,3\n", encoding="utf-8")

    manifest = mod.audit_and_fetch_nuclear_tables(channels, fetch_missing=False)
    assert manifest["all_families_present"] is True
    assert manifest["fetched_files"] == []
    assert (channels / "nuclear_tables_manifest.json").is_file()


def test_pull_fails_loudly_when_unreachable(tmp_path: Path) -> None:
    mod = _load_pull_module()
    pl = tmp_path / "bad_playlist.txt"
    pl.write_text("https://127.0.0.1:9/nonexistent.root\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    channels = tmp_path / "channels"
    with pytest.raises(RuntimeError, match="Failed to pull or stream real MINERvA MC"):
        mod.pull_minerva_phase2_data(
            playlist_path=pl,
            output_dir=out_dir,
            channels_dir=channels,
            allow_docker_fallback=False,
            fetch_missing_tables=False,
            timeout_sec=5,
        )


def test_inspect_mc_provenance_detects_genie_base_vs_mnvtune(tmp_path: Path) -> None:
    uproot = pytest.importorskip("uproot")
    np = pytest.importorskip("numpy")
    mod = _load_pull_module()

    root_base = tmp_path / "mc_genie_base.root"
    with uproot.recreate(str(root_base)) as rf:
        rf["Meta"] = {"POT_Used": np.array([1.23e18]), "POT_Total": np.array([1.25e18])}
        rf["MasterAnaDev"] = {
            "mc_incomingE": np.array([3500.0, 4200.0]),
            "mc_intType": np.array([1, 2]),
            "mc_targetZ": np.array([6, 26]),
            "wgt": np.array([0.92, 1.05]),
            "mc_cvweight_totalXsec": np.array([1.0, 1.0]),
        }
        rf["Truth"] = {"mc_incomingE": np.array([3500.0, 4200.0, 5000.0])}

    prov_base = mod.inspect_mc_provenance(
        root_base,
        source_uri="root://example/mc.root",
        transport_backend="unit_test",
        is_subset=True,
        is_branch_filtered=True,
        requested_entry_stop=2,
    )
    assert prov_base["genie_base_mc_present"] is True
    assert prov_base["cv_flux_weights_present"] is True
    assert prov_base["mnvtune_v1_weights_present"] is False
    assert prov_base["masteranadev_entries"] == 2
    assert prov_base["truth_entries"] == 3
    assert prov_base["pot_used"] == pytest.approx(1.23e18)

    root_tuned = tmp_path / "mc_mnvtune.root"
    with uproot.recreate(str(root_tuned)) as rf:
        rf["Meta"] = {"POT_Used": np.array([1.23e18])}
        rf["MasterAnaDev"] = {
            "mc_incomingE": np.array([3500.0, 4200.0]),
            "mc_intType": np.array([1, 2]),
            "mc_targetZ": np.array([6, 26]),
            "wgt": np.array([0.92, 1.05]),
            "mc_cvweight_totalXsec": np.array([1.12, 0.88]),
        }

    prov_tuned = mod.inspect_mc_provenance(
        root_tuned,
        source_uri="root://example/mc.root",
        transport_backend="unit_test",
        is_subset=False,
        is_branch_filtered=False,
        requested_entry_stop=None,
    )
    assert prov_tuned["mnvtune_v1_weights_present"] is True


def test_batch_worker_script_and_manifest_upgrade_branches() -> None:
    mod = _load_pull_module()
    assert "mc_wgt_ppfx1_Total" in mod.MINERVA_CORE_RECO_BRANCHES
    assert "MasterAnaDev_proton_T_fromdEdx" in mod.MINERVA_CORE_RECO_BRANCHES
    assert "MasterAnaDev_sec_protons_T_fromdEdx" in mod.MINERVA_CORE_RECO_BRANCHES
    assert "truth_genie_wgt_MaRES" in mod.MINERVA_CORE_TRUTH_BRANCHES
    assert "truth_genie_wgt_FrAbs_N" in mod.MINERVA_CORE_TRUTH_BRANCHES

    script = mod._build_batch_worker_script(
        [{"uri": "root://example/a.root", "out_final": "/out/a.root"}],
        entry_stop=None,
        truth_entry_stop=None,
        reco_branches=("vtx",),
        truth_branches=("mc_incomingE",),
        timeout_sec=120,
        workers=2,
    )
    assert "ProcessPoolExecutor" in script
    assert "BATCH_META_JSON:" in script
    assert "os.replace(out_part, out_final)" in script


def test_atomic_manifest_preservation_and_bounded_expansion_guards(tmp_path: Path) -> None:
    uproot = pytest.importorskip("uproot")
    np = pytest.importorskip("numpy")
    mod = _load_pull_module()

    out_dir = tmp_path / "opendata_root"
    out_dir.mkdir(parents=True, exist_ok=True)
    prior_root = out_dir / "MasterAnaDev_data_AnaTuple_run00006000_Playlist.root"
    prior_root.write_bytes(b"PRIOR_STUB")
    prior_uri = "root://fndcadoor.fnal.gov:1095/pnfs/fnal.gov/usr/minerva/MasterAnaDev_data_AnaTuple_run00006000_Playlist.root"

    # Write prior manifest atomically
    manifest_path = out_dir / mod.DEFAULT_DATA_MANIFEST_NAME
    mod._write_json_atomic(
        manifest_path,
        {
            "sample_type": "data",
            "data_files": [
                {
                    "file_uri": prior_uri,
                    "local_path": str(prior_root),
                    "masteranadev_entries": 100,
                    "truth_entries": 0,
                    "pot_used": 1.0e17,
                    "pot_total": 1.0e17,
                    "bytes": 10,
                }
            ],
            "empty_subruns": [],
        },
    )
    assert manifest_path.is_file()
    assert not (out_dir / (mod.DEFAULT_DATA_MANIFEST_NAME + ".part")).exists()

    # Pull a new cached subrun via playlist_batch with max_files=1 and verify prior manifest entry is preserved
    new_root = out_dir / "MasterAnaDev_data_AnaTuple_run00006038_Playlist.root"
    with uproot.recreate(str(new_root)) as rf:
        rf["Meta"] = {"POT_Used": np.array([2.0e17]), "POT_Total": np.array([2.0e17])}
        rf["MasterAnaDev"] = {"vtx": np.array([[0.0, 0.0, 7000.0, 0.0]])}

    d_pl = tmp_path / "data_pl.txt"
    d_pl.write_text(
        "root://fndcadoor.fnal.gov:1095/pnfs/fnal.gov/usr/minerva/MasterAnaDev_data_AnaTuple_run00006038_Playlist.root\n",
        encoding="utf-8",
    )
    merged = mod.pull_minerva_playlist_batch(
        playlist_path=d_pl,
        output_dir=out_dir,
        sample_type="data",
        max_files=1,
        preserve_existing_manifest=True,
    )
    assert merged["n_files_pulled"] == 2
    uris_in_man = {r["file_uri"] for r in merged["data_files"]}
    assert prior_uri in uris_in_man

    # Bounded expansion budget & probe-only guards
    m_pl = tmp_path / "mc_pl.txt"
    m_pl.write_text(
        "root://fndcadoor.fnal.gov:1095/pnfs/fnal.gov/usr/minerva/MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root\n",
        encoding="utf-8",
    )
    probe_only = mod.expand_playlist_1a_bounded(
        data_playlist_path=d_pl,
        mc_playlist_path=m_pl,
        output_dir=out_dir,
        max_new_data=0,
        max_new_mc=0,
        min_free_bytes=1024,
    )
    assert probe_only["skipped_reason"] == "probe_only_zero_new_files_requested"

    over_budget = mod.expand_playlist_1a_bounded(
        data_playlist_path=d_pl,
        mc_playlist_path=m_pl,
        output_dir=out_dir,
        max_new_data=0,
        max_new_mc=1,
        max_bytes_budget=1024 * 1024,  # 1 MB << ~5 GB MC estimate
        min_free_bytes=1024,
    )
    assert "exceeds max_bytes_budget" in str(over_budget["skipped_reason"])

    # Missing Docker image returns clean unreachable probe dict
    probe_res = mod.probe_xrootd_opendata_playlists(docker_image="nonexistent-image:0.0", timeout_sec=5)
    assert probe_res["reachable"] is False


