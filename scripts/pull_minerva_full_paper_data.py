#!/usr/bin/env python3
"""Pull expanded Playlist 1A (DATA + extra MC) and water-filled Playlist 1P (DATA + MC).

Read-only with respect to C:\\dataset\\minerva\\opendata_root\\ (never mutates existing
sibling cache). Writes new branch-filtered subruns atomically via ``.part`` into:
- ``C:\\dataset\\minerva\\opendata_root_full\\`` (expanded Playlist 1A DATA + extra MC)
- ``C:\\dataset\\minerva\\opendata_root_water\\`` (water-filled Playlist 1P DATA + MC)

Enforces >= 80 GB free disk headroom on C: and records full SHA-256 provenance manifests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from acdso._subprocess import no_window_creationflags, no_window_startupinfo  # noqa: E402
from pull_minerva_phase2_data import (  # noqa: E402
    DEFAULT_DOCKER_XROOTD_IMAGE,
    DEFAULT_PLAYLIST_1A_DATA_ALL,
    DEFAULT_PLAYLIST_1A_MC_ALL,
    MINERVA_CORE_RECO_BRANCHES,
    MINERVA_CORE_TRUTH_BRANCHES,
    ensure_free_disk_space,
    parse_playlist_uris,
)

DEFAULT_EXISTING_DIR = Path(r"C:\dataset\minerva\opendata_root")
DEFAULT_FULL_DIR = Path(r"C:\dataset\minerva\opendata_root_full")
DEFAULT_WATER_DIR = Path(r"C:\dataset\minerva\opendata_root_water")
MIN_FREE_BYTES_HEADROOM = 80 * 1024 * 1024 * 1024  # Strict >= 80 GB headroom
XROOTD_HOST = "root://fndcadoor.fnal.gov:1095"
XROOTD_BASE = "/pnfs/fnal.gov/usr/minerva/persistent/OpenData/MediumEnergy_FHC"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(dict(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(part, path)
    return path


def discover_remote_me_playlists(
    *,
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
    timeout_sec: int = 240,
) -> Dict[str, Any]:
    """Probe Fermilab OpenData XRootD for Playlists 1A-1G & 1L-1P and verify H2O Z=8 occupancy."""
    code = f"""
import json
import numpy as np
import uproot
from XRootD import client

HOST = {XROOTD_HOST!r}
BASE = {XROOTD_BASE!r}
fs = client.FileSystem(HOST)
playlists = ["1A","1B","1C","1D","1E","1F","1G","1L","1M","1N","1O","1P"]
out = {{"host": HOST, "base": BASE, "reachable": False, "playlists": {{}}, "errors": []}}
st0, _ = fs.dirlist(BASE, timeout=20)
out["reachable"] = bool(st0.ok)
if not st0.ok:
    out["errors"].append(str(st0.message))
    print("DISCOVERY_JSON:" + json.dumps(out))
    raise SystemExit(0)

for pl in playlists:
    dp = f"{{BASE}}/Data/Playlist{{pl}}"
    mp = f"{{BASE}}/MC/StandardMC/Playlist{{pl}}"
    sd, ld = fs.dirlist(dp, timeout=20)
    sm, lm = fs.dirlist(mp, timeout=20)
    d_files = sorted(f"{{HOST}}{{dp}}/{{e.name}}" for e in ld if e.name.endswith(".root") and e.name.startswith("MasterAnaDev_")) if (sd.ok and ld) else []
    m_files = sorted(f"{{HOST}}{{mp}}/{{e.name}}" for e in lm if e.name.endswith(".root") and e.name.startswith("MasterAnaDev_")) if (sm.ok and lm) else []
    rec = {{
        "data_count": len(d_files),
        "mc_count": len(m_files),
        "data_uris": d_files,
        "mc_uris": m_files,
    }}
    if m_files and pl in ("1A", "1L", "1M", "1N", "1O", "1P"):
        try:
            with uproot.open(m_files[0], timeout=30) as rf:
                arr = rf["MasterAnaDev"].arrays(["vtx", "mc_targetZ"], entry_stop=30000, library="np")
                vz = np.asarray(arr["vtx"], dtype=np.float64)[:, 2]
                tz = np.rint(np.asarray(arr["mc_targetZ"], dtype=np.float64)).astype(np.int64)
                wtr = (vz >= 5170.0) & (vz <= 5420.0)
                n_wtr = int(np.sum(wtr))
                n_z8 = int(np.sum(wtr & (tz == 8)))
                n_z6 = int(np.sum(wtr & (tz == 6)))
                rec["water_probe_entries"] = int(len(vz))
                rec["water_z_window_entries"] = n_wtr
                rec["water_z8_entries"] = n_z8
                rec["water_z6_entries"] = n_z6
                rec["water_z8_fraction"] = float(n_z8 / n_wtr) if n_wtr > 0 else 0.0
                rec["water_filled_detected"] = bool(n_z8 > 20)
        except Exception as exc:
            rec["water_probe_error"] = str(exc)
    out["playlists"][pl] = rec

print("DISCOVERY_JSON:" + json.dumps(out))
"""
    with tempfile.TemporaryDirectory(prefix="acdso_discover_me_") as tmp_dir:
        sp = Path(tmp_dir) / "discover.py"
        sp.write_text(code, encoding="utf-8")
        proc = subprocess.run(
            ["docker", "run", "--rm", "-v", f"{tmp_dir}:/work:ro", docker_image, "python3", "/work/discover.py"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("DISCOVERY_JSON:"):
                parsed = json.loads(line.split("DISCOVERY_JSON:", 1)[1])
                parsed["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
                return dict(parsed)
        raise RuntimeError(f"XRootD discovery failed (exit {proc.returncode}): {(proc.stderr or proc.stdout)[-800:]}")


def pull_batch_docker(
    uri_dest_pairs: Sequence[Tuple[str, Path]],
    *,
    workers: int = 12,
    timeout_sec: int = 3600,
    docker_image: str = DEFAULT_DOCKER_XROOTD_IMAGE,
) -> List[Dict[str, Any]]:
    """Stream remote ROOT subruns in parallel inside Docker with graceful empty-subrun handling."""
    if not uri_dest_pairs:
        return []
    out_dir = uri_dest_pairs[0][1].parent
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_free_disk_space(out_dir, MIN_FREE_BYTES_HEADROOM)

    jobs = [{"uri": u, "out_final": f"/out/{d.name}"} for u, d in uri_dest_pairs]
    cfg = {
        "jobs": jobs,
        "reco_branches": list(MINERVA_CORE_RECO_BRANCHES),
        "truth_branches": list(MINERVA_CORE_TRUTH_BRANCHES),
        "workers": max(1, int(workers)),
        "max_retries": 2,
    }
    cfg_json = json.dumps(cfg)
    worker_code = f"""
import concurrent.futures, json, os, time
import numpy as np
import uproot

CFG = json.loads({cfg_json!r})

def _pull_one(job):
    uri = job["uri"]
    out_final = job["out_final"]
    out_part = out_final + ".part"
    fname = os.path.basename(out_final)
    reco_req = CFG["reco_branches"]
    truth_req = CFG["truth_branches"]
    last_err = None
    for attempt in range(1, CFG["max_retries"] + 1):
        t0 = time.time()
        try:
            if os.path.exists(out_part):
                os.remove(out_part)
            with uproot.open(uri, timeout=90) as rf:
                if "MasterAnaDev" not in rf:
                    return {{"ok": False, "empty": True, "uri": uri, "filename": fname, "reason": "no_MasterAnaDev"}}
                mad_tree = rf["MasterAnaDev"]
                n_reco = int(mad_tree.num_entries)
                pot_used = None
                pot_total = None
                meta_dict = {{}}
                if "Meta" in rf:
                    raw_meta = rf["Meta"].arrays(library="np")
                    if "POT_Used" in raw_meta and len(raw_meta["POT_Used"]) > 0:
                        pot_used = float(np.asarray(raw_meta["POT_Used"]).ravel()[0])
                    if "POT_Total" in raw_meta and len(raw_meta["POT_Total"]) > 0:
                        pot_total = float(np.asarray(raw_meta["POT_Total"]).ravel()[0])
                    for mk, mv in raw_meta.items():
                        meta_dict[mk] = np.asarray(mv, dtype=np.float64).copy()
                if n_reco == 0:
                    print(f"[EMPTY] {{fname}} reco=0 pot={{pot_used}}", flush=True)
                    return {{"ok": True, "empty": True, "uri": uri, "filename": fname, "masteranadev_entries": 0, "truth_entries": 0, "pot_used": pot_used, "pot_total": pot_total}}
                mad_avail = [b for b in reco_req if b in mad_tree]
                has_truth = "Truth" in rf
                tr_tree = rf["Truth"] if has_truth else None
                n_truth = int(tr_tree.num_entries) if tr_tree is not None else 0
                tr_avail = [b for b in truth_req if b in tr_tree] if tr_tree is not None else []
                with uproot.recreate(out_part) as out:
                    if meta_dict:
                        out["Meta"] = meta_dict
                    first_m = True
                    for chunk in mad_tree.iterate(mad_avail, step_size=30000, library="ak"):
                        d = {{k: chunk[k] for k in chunk.fields}}
                        if first_m:
                            out["MasterAnaDev"] = d
                            first_m = False
                        else:
                            out["MasterAnaDev"].extend(d)
                    if tr_tree is not None and n_truth > 0:
                        first_t = True
                        for chunk in tr_tree.iterate(tr_avail, step_size=60000, library="ak"):
                            d = {{k: chunk[k] for k in chunk.fields}}
                            if first_t:
                                out["Truth"] = d
                                first_t = False
                            else:
                                out["Truth"].extend(d)
            if not os.path.isfile(out_part) or os.path.getsize(out_part) == 0:
                raise RuntimeError("empty_output")
            os.replace(out_part, out_final)
            elapsed = time.time() - t0
            sz_mb = os.path.getsize(out_final) / (1024 * 1024)
            print(f"[OK] {{fname}} reco={{n_reco}} truth={{n_truth}} {{sz_mb:.1f}}MB {{elapsed:.1f}}s", flush=True)
            return {{
                "ok": True,
                "empty": False,
                "uri": uri,
                "filename": fname,
                "masteranadev_entries": n_reco,
                "truth_entries": n_truth,
                "pot_used": pot_used,
                "pot_total": pot_total,
                "bytes": int(os.path.getsize(out_final)),
                "elapsed_sec": round(elapsed, 2),
            }}
        except Exception as exc:
            last_err = str(exc)
            if os.path.exists(out_part):
                try:
                    os.remove(out_part)
                except OSError:
                    pass
            print(f"[RETRY {{attempt}}] {{fname}}: {{last_err}}", flush=True)
            time.sleep(2.0 * attempt)
    return {{"ok": False, "empty": False, "uri": uri, "filename": fname, "error": last_err}}

if __name__ == "__main__":
    jobs = CFG["jobs"]
    n_w = min(CFG["workers"], max(1, len(jobs)))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w) as ex:
        results = list(ex.map(_pull_one, jobs))
    print("BATCH_RESULTS_JSON:" + json.dumps(results), flush=True)
"""
    with tempfile.TemporaryDirectory(prefix="acdso_full_pull_") as tmp_dir:
        sp = Path(tmp_dir) / "pull_batch.py"
        sp.write_text(worker_code, encoding="utf-8")
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{tmp_dir}:/work:ro",
                "-v",
                f"{out_dir}:/out",
                docker_image,
                "python3",
                "/work/pull_batch.py",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            check=False,
            creationflags=no_window_creationflags(),
            startupinfo=no_window_startupinfo(),
        )
        for line in (proc.stdout or "").splitlines():
            if line.startswith("BATCH_RESULTS_JSON:"):
                return list(json.loads(line.split("BATCH_RESULTS_JSON:", 1)[1]))
            if line.startswith(("[OK]", "[EMPTY]", "[RETRY")):
                print(line, flush=True)
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-1500:]
        raise RuntimeError(f"Docker pull batch failed (exit {proc.returncode}): {tail}")


def inspect_local_root_summary(path: Path, uri: str, sample_type: str) -> Optional[Dict[str, Any]]:
    import numpy as np
    import uproot

    if not path.is_file() or path.stat().st_size == 0:
        return None
    with uproot.open(str(path)) as rf:
        if "MasterAnaDev" not in rf:
            return None
        reco_t: Any = rf["MasterAnaDev"]
        n_reco = int(reco_t.num_entries)
        if n_reco <= 0:
            return None
        truth_t: Any = rf["Truth"] if "Truth" in rf else None
        n_truth = int(truth_t.num_entries) if truth_t is not None else 0
        pot_used = 0.0
        pot_total = 0.0
        if "Meta" in rf:
            meta_t: Any = rf["Meta"]
            ma = meta_t.arrays(library="np")
            if "POT_Used" in ma and len(ma["POT_Used"]) > 0:
                pot_used = float(np.asarray(ma["POT_Used"]).ravel()[0])
            if "POT_Total" in ma and len(ma["POT_Total"]) > 0:
                pot_total = float(np.asarray(ma["POT_Total"]).ravel()[0])
    return {
        "file_uri": uri,
        "local_path": str(path),
        "filename": path.name,
        "sample_type": sample_type,
        "masteranadev_entries": n_reco,
        "truth_entries": n_truth,
        "pot_used": pot_used,
        "pot_total": pot_total,
        "bytes": int(path.stat().st_size),
        "sha256": _sha256(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pull expanded Playlist 1A and water-filled Playlist 1P Open Data.")
    parser.add_argument("--existing-dir", type=Path, default=DEFAULT_EXISTING_DIR)
    parser.add_argument("--full-dir", type=Path, default=DEFAULT_FULL_DIR)
    parser.add_argument("--water-dir", type=Path, default=DEFAULT_WATER_DIR)
    parser.add_argument("--max-1a-data", type=int, default=253, help="Total target Playlist 1A DATA URIs to cover (max 253).")
    parser.add_argument("--extra-1a-mc", type=int, default=2, help="Additional Playlist 1A MC subruns to pull beyond existing 10.")
    parser.add_argument("--water-playlist", type=str, default="1P", help="Water-filled ME playlist (1L, 1M, 1N, 1O, 1P).")
    parser.add_argument("--max-water-data", type=int, default=40, help="Max water-filled DATA subruns to pull.")
    parser.add_argument("--max-water-mc", type=int, default=3, help="Max water-filled MC subruns to pull.")
    parser.add_argument("--data-workers", type=int, default=12)
    parser.add_argument("--mc-workers", type=int, default=3)
    args = parser.parse_args()

    args.full_dir.mkdir(parents=True, exist_ok=True)
    args.water_dir.mkdir(parents=True, exist_ok=True)
    free_gb = ensure_free_disk_space(args.full_dir, MIN_FREE_BYTES_HEADROOM) / (1024 ** 3)
    print(f"[DISK] Free headroom on target drive: {free_gb:.2f} GB (required >= 80 GB)", flush=True)

    # 1. Discover remote ME playlists & water-fill status
    print("[STEP 1] Probing Fermilab OpenData XRootD ME Playlists (1A-1G, 1L-1P)...", flush=True)
    disc = discover_remote_me_playlists()
    _write_json_atomic(args.water_dir / "water_playlist_discovery_manifest.json", disc)
    for pl, info in sorted((disc.get("playlists") or {}).items()):
        wf = info.get("water_filled_detected")
        z8f = info.get("water_z8_fraction")
        print(
            f"  Playlist{pl}: data={info.get('data_count')} mc={info.get('mc_count')} "
            f"water_filled={wf} z8_frac={z8f}",
            flush=True,
        )

    # 2. Expanded Playlist 1A DATA pull (reusing existing read-only cache in opendata_root)
    print("[STEP 2] Expanding Playlist 1A DATA exposure...", flush=True)
    data_1a_uris = parse_playlist_uris(DEFAULT_PLAYLIST_1A_DATA_ALL)[: int(args.max_1a_data)]
    existing_map: Dict[str, Path] = {}
    for d in (args.existing_dir, args.full_dir):
        if d.is_dir():
            for p in d.glob("MasterAnaDev_data_*.root"):
                if p.is_file() and p.stat().st_size > 0 and p.name not in existing_map:
                    existing_map[p.name] = p

    # Note: Playlist 1A has run00006047 and run00006061 known empty from manifest; still try all missing
    to_pull_1a_data: List[Tuple[str, Path]] = []
    for uri in data_1a_uris:
        fname = Path(urlparse(uri).path).name
        if fname not in existing_map:
            to_pull_1a_data.append((uri, args.full_dir / fname))
    print(
        f"  Playlist 1A DATA: requested={len(data_1a_uris)}, already_cached={len(data_1a_uris) - len(to_pull_1a_data)}, "
        f"to_pull={len(to_pull_1a_data)}",
        flush=True,
    )
    empty_1a: List[Dict[str, Any]] = []
    failed_1a: List[Dict[str, Any]] = []
    if to_pull_1a_data:
        # Process in chunks of 60 so progress prints and partial progress is durable
        for i in range(0, len(to_pull_1a_data), 60):
            batch = to_pull_1a_data[i : i + 60]
            print(f"  Pulling 1A DATA batch {i + 1}..{i + len(batch)} of {len(to_pull_1a_data)}...", flush=True)
            res = pull_batch_docker(batch, workers=int(args.data_workers), timeout_sec=1800)
            for item in res:
                if item.get("empty"):
                    empty_1a.append(item)
                elif not item.get("ok"):
                    failed_1a.append(item)
                else:
                    existing_map[str(item["filename"])] = args.full_dir / str(item["filename"])

    # Build combined Playlist 1A DATA manifest (preserving existing read-only paths + new full_dir paths)
    data_1a_records: List[Dict[str, Any]] = []
    for uri in data_1a_uris:
        fname = Path(urlparse(uri).path).name
        lp = existing_map.get(fname)
        if lp is not None and lp.is_file():
            rec = inspect_local_root_summary(lp, uri, "data")
            if rec is not None:
                data_1a_records.append(rec)
    man_1a_data = {
        "playlist": "Playlist1A",
        "sample_type": "data",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_uris_requested": len(data_1a_uris),
        "n_files_populated": len(data_1a_records),
        "n_empty_subruns": len(empty_1a),
        "n_failed": len(failed_1a),
        "aggregate_masteranadev_entries": sum(int(r["masteranadev_entries"]) for r in data_1a_records),
        "aggregate_pot_used": sum(float(r["pot_used"]) for r in data_1a_records),
        "aggregate_pot_total": sum(float(r["pot_total"]) for r in data_1a_records),
        "aggregate_bytes": sum(int(r["bytes"]) for r in data_1a_records),
        "files": data_1a_records,
        "empty_subruns": empty_1a,
        "failed_files": failed_1a,
    }
    _write_json_atomic(args.full_dir / "playlist1a_data_expanded_manifest.json", man_1a_data)
    print(
        f"  [1A DATA DONE] populated={len(data_1a_records)}, entries={man_1a_data['aggregate_masteranadev_entries']:,}, "
        f"POT_Used={man_1a_data['aggregate_pot_used']:.4e}",
        flush=True,
    )

    # 3. Optional extra Playlist 1A MC subruns
    mc_1a_uris = parse_playlist_uris(DEFAULT_PLAYLIST_1A_MC_ALL)
    mc_existing_map: Dict[str, Path] = {}
    for d in (args.existing_dir, args.full_dir):
        if d.is_dir():
            for p in d.glob("MasterAnaDev_mc_*.root"):
                if p.is_file() and p.stat().st_size > 0 and p.name not in mc_existing_map:
                    # Exclude single-file subset run00110040 if we only want full playlist subruns
                    if "run00110040" not in p.name:
                        mc_existing_map[p.name] = p

    if int(args.extra_1a_mc) > 0:
        missing_mc = [
            (u, args.full_dir / Path(urlparse(u).path).name)
            for u in mc_1a_uris
            if Path(urlparse(u).path).name not in mc_existing_map
        ][: int(args.extra_1a_mc)]
        if missing_mc:
            print(f"[STEP 3] Pulling {len(missing_mc)} additional Playlist 1A MC subruns...", flush=True)
            res_mc = pull_batch_docker(missing_mc, workers=min(int(args.mc_workers), len(missing_mc)), timeout_sec=2400)
            for item in res_mc:
                if item.get("ok") and not item.get("empty"):
                    mc_existing_map[str(item["filename"])] = args.full_dir / str(item["filename"])

    mc_1a_records: List[Dict[str, Any]] = []
    for uri in mc_1a_uris:
        fname = Path(urlparse(uri).path).name
        lp = mc_existing_map.get(fname)
        if lp is not None and lp.is_file():
            rec = inspect_local_root_summary(lp, uri, "mc")
            if rec is not None:
                mc_1a_records.append(rec)
    man_1a_mc = {
        "playlist": "Playlist1A",
        "sample_type": "mc",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_files_populated": len(mc_1a_records),
        "aggregate_masteranadev_entries": sum(int(r["masteranadev_entries"]) for r in mc_1a_records),
        "aggregate_truth_entries": sum(int(r["truth_entries"]) for r in mc_1a_records),
        "aggregate_pot_used": sum(float(r["pot_used"]) for r in mc_1a_records),
        "aggregate_pot_total": sum(float(r["pot_total"]) for r in mc_1a_records),
        "aggregate_bytes": sum(int(r["bytes"]) for r in mc_1a_records),
        "files": mc_1a_records,
    }
    _write_json_atomic(args.full_dir / "playlist1a_mc_expanded_manifest.json", man_1a_mc)
    print(
        f"  [1A MC DONE] populated={len(mc_1a_records)}, reco={man_1a_mc['aggregate_masteranadev_entries']:,}, "
        f"truth={man_1a_mc['aggregate_truth_entries']:,}, POT_Used={man_1a_mc['aggregate_pot_used']:.4e}",
        flush=True,
    )

    # 4. Water-filled ME Playlist pull (Playlist 1P default)
    wpl = str(args.water_playlist)
    w_info = (disc.get("playlists") or {}).get(wpl) or {}
    w_data_uris = list(w_info.get("data_uris") or [])[: int(args.max_water_data)]
    w_mc_uris = list(w_info.get("mc_uris") or [])[: int(args.max_water_mc)]
    print(
        f"[STEP 4] Pulling Water-Filled Playlist{wpl}: {len(w_data_uris)} DATA + {len(w_mc_uris)} MC subruns...",
        flush=True,
    )

    w_data_pairs = [
        (u, args.water_dir / Path(urlparse(u).path).name)
        for u in w_data_uris
        if not (args.water_dir / Path(urlparse(u).path).name).is_file()
    ]
    if w_data_pairs:
        pull_batch_docker(w_data_pairs, workers=int(args.data_workers), timeout_sec=1800)

    w_mc_pairs = [
        (u, args.water_dir / Path(urlparse(u).path).name)
        for u in w_mc_uris
        if not (args.water_dir / Path(urlparse(u).path).name).is_file()
    ]
    if w_mc_pairs:
        pull_batch_docker(w_mc_pairs, workers=min(int(args.mc_workers), len(w_mc_pairs)), timeout_sec=2400)

    w_data_recs = []
    for u in w_data_uris:
        lp = args.water_dir / Path(urlparse(u).path).name
        rec = inspect_local_root_summary(lp, u, "data")
        if rec is not None:
            w_data_recs.append(rec)
    w_mc_recs = []
    for u in w_mc_uris:
        lp = args.water_dir / Path(urlparse(u).path).name
        rec = inspect_local_root_summary(lp, u, "mc")
        if rec is not None:
            w_mc_recs.append(rec)

    man_w_data = {
        "playlist": f"Playlist{wpl}",
        "water_filled": True,
        "sample_type": "data",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_files_populated": len(w_data_recs),
        "aggregate_masteranadev_entries": sum(int(r["masteranadev_entries"]) for r in w_data_recs),
        "aggregate_pot_used": sum(float(r["pot_used"]) for r in w_data_recs),
        "aggregate_bytes": sum(int(r["bytes"]) for r in w_data_recs),
        "files": w_data_recs,
    }
    man_w_mc = {
        "playlist": f"Playlist{wpl}",
        "water_filled": True,
        "sample_type": "mc",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "n_files_populated": len(w_mc_recs),
        "aggregate_masteranadev_entries": sum(int(r["masteranadev_entries"]) for r in w_mc_recs),
        "aggregate_truth_entries": sum(int(r["truth_entries"]) for r in w_mc_recs),
        "aggregate_pot_used": sum(float(r["pot_used"]) for r in w_mc_recs),
        "aggregate_bytes": sum(int(r["bytes"]) for r in w_mc_recs),
        "files": w_mc_recs,
    }
    _write_json_atomic(args.water_dir / f"playlist{wpl.lower()}_water_data_manifest.json", man_w_data)
    _write_json_atomic(args.water_dir / f"playlist{wpl.lower()}_water_mc_manifest.json", man_w_mc)
    free_after_gb = shutil.disk_usage(args.full_dir).free / (1024 ** 3)
    print(
        f"  [WATER Playlist{wpl} DONE] DATA={len(w_data_recs)} (POT={man_w_data['aggregate_pot_used']:.4e}), "
        f"MC={len(w_mc_recs)} (POT={man_w_mc['aggregate_pot_used']:.4e}), FreeDisk={free_after_gb:.2f} GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
