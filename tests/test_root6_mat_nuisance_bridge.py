"""Hermetic zero-mock unit, contract & optional live-Docker tests for ROOT6/MAT and NUISANCE bridges.

All unit/contract tests run cleanly on all 6 GitHub Actions CI jobs without requiring
Docker or local Fermilab datasets. Optional live-Docker tests automatically verify
real `acdso-minerva-mat:latest` and `acdso-nuisance-gen:latest` execution when present
on a Docker-enabled workstation.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

from acdso.physics import (
    CH_GENIE_TARGET_SPEC,
    DEFAULT_NUISANCE_DOCKER_IMAGE,
    DEFAULT_ROOT6_DOCKER_IMAGE,
    SUPPORTED_NUISANCE_GENERATORS,
    GeneratorRunProvenance,
    MultiplicityGridSpec,
    build_docker_nuisance_command,
    build_docker_root6_harvester_command,
    build_nuisance_card_xml,
    compare_generators_with_wiener_ac,
    compare_root6_cpp_vs_python_parity,
    compute_published_minerva_channel_chi2,
    detect_nuisance_environment,
    detect_root6_docker_image,
    detect_root6_environment,
    extract_flattree_truth_predictions_from_arrays,
    fold_truth_predictions_with_response,
    normalize_docker_host_path,
    parse_nuiscomp_root_output,
    rebin_flux_to_uniform_grid,
    run_root6_cpp_harvester,
    run_root6_docker_harvester,
    stage_rntuple_to_ttree_if_needed,
    unfold_wiener_svd,
    verify_docker_cpp_blinding_enforcement,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_UPROOT = importlib.util.find_spec("uproot") is not None
REAL_DATA_RUN10066 = Path(r"C:\dataset\minerva\opendata_root\MasterAnaDev_data_AnaTuple_run00010066_Playlist.root")
REAL_MC_RUN110000 = Path(r"C:\dataset\minerva\opendata_root\MasterAnaDev_mc_AnaTuple_run00110000_Playlist.root")
REAL_MC_RUN110040 = Path(r"C:\dataset\minerva\opendata_root\MasterAnaDev_mc_AnaTuple_run00110040_Playlist.root")


class TestDockerfilesAndZeroSubprocessHygiene:
    """Audit Dockerfiles, C++17 MAT sources, and cold-import / zero-subprocess invariants."""

    def test_dockerfiles_present_and_follow_hep_invariants(self):
        df_mat = REPO_ROOT / "docker" / "Dockerfile.minerva-mat"
        df_nuis = REPO_ROOT / "docker" / "Dockerfile.nuisance-gen"
        assert df_mat.is_file(), "docker/Dockerfile.minerva-mat missing"
        assert df_nuis.is_file(), "docker/Dockerfile.nuisance-gen missing"

        mat_txt = df_mat.read_text(encoding="utf-8")
        assert "FROM rootproject/root:" in mat_txt
        assert "https://github.com/MinervaExpt/MAT.git" in mat_txt
        assert "https://github.com/MinervaExpt/MAT-MINERvA.git" in mat_txt
        assert "-DPLOTUTILS_DIR=/opt/minerva" in mat_txt
        assert "minerva_multiplicity_harvester" in mat_txt
        assert "pyroot_used" in mat_txt

        nuis_txt = df_nuis.read_text(encoding="utf-8")
        assert "nuisancemc/nuisance:" in nuis_txt
        assert "nuisancemc/genie:" in nuis_txt
        assert "nuiscomp" in nuis_txt
        assert "nuisflat" in nuis_txt

        cpp_txt = (REPO_ROOT / "cpp" / "root6_minerva_harvester" / "minerva_multiplicity_harvester.cpp").read_text(
            encoding="utf-8"
        )
        assert "PlotUtils::MnvH1D" in cpp_txt
        assert "PlotUtils::MnvH2D" in cpp_txt
        assert "HAVE_PLOTUTILS" in cpp_txt
        assert "HAVE_MAT_MINERVA" in cpp_txt
        assert "BLINDING_VIOLATION" in cpp_txt

    def test_root6_reports_and_script_link_to_main_not_deleted_feature_branch(self):
        rel_targets = (
            Path("docs/root6_mat_nuisance/README.md"),
            Path("reports/runs/root6_mat_nuisance_2026-12-28/README.md"),
            Path("scripts/run_root6_mat_parity_and_nuisance.py"),
        )
        for rel in rel_targets:
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert "/blob/feat/root6-mat-nuisance-docker/" not in txt, (
                f"Dead feature-branch GitHub link found in {rel}"
            )
            assert "/blob/main/docker/Dockerfile.minerva-mat" in txt
            assert "/blob/main/src/acdso/physics/nuisance_bridge.py" in txt

    def test_default_detection_never_spawns_docker_subprocesses(self, monkeypatch):
        calls: list[Any] = []

        def _forbid_run(*args: Any, **kwargs: Any) -> Any:
            calls.append((args, kwargs))
            raise AssertionError(f"Unexpected subprocess call: {args}")

        monkeypatch.setattr(subprocess, "run", _forbid_run)
        # With probe_external=False, neither root6_bridge nor nuisance_bridge may invoke Docker
        nuis_env = detect_nuisance_environment(repo_root=REPO_ROOT, probe_external=False)
        assert nuis_env["dockerfile_present"] is True
        assert nuis_env["docker_available"] is False
        assert tuple(nuis_env["supported_generators"]) == SUPPORTED_NUISANCE_GENERATORS
        assert "GENIE_3_AR23" in nuis_env["supported_generators"]
        assert "NuWro_21_09" in nuis_env["supported_generators"]
        assert "NEUT_5" in nuis_env["supported_generators"]
        assert not calls

    def test_import_nuisance_bridge_is_subprocess_free(self):
        code = (
            "import platform, subprocess, sys\n"
            "# Warm stdlib platform & third-party scientific imports first (on Windows Python 3.11,\n"
            "# platform._syscmd_ver invokes 'ver' once during numpy/scipy/sklearn initialization).\n"
            "platform.platform()\n"
            "import numpy, pandas, scipy, sklearn  # noqa: F401\n"
            "calls = []\n"
            "orig_run = subprocess.run\n"
            "def _tr(*a, **kw):\n"
            "    calls.append(a)\n"
            "    return orig_run(*a, **kw)\n"
            "subprocess.run = _tr\n"
            "import acdso.physics.root6_bridge, acdso.physics.nuisance_bridge\n"
            "acdso.physics.root6_bridge.detect_root6_environment(probe_external=False)\n"
            "acdso.physics.nuisance_bridge.detect_nuisance_environment(probe_external=False)\n"
            "assert not calls, f'Subprocess spawned on import/default detect: {calls}'\n"
        )
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"


class TestRoot6DockerCommandAndParity:
    """Verify Docker command generation, read-only input mounts, blinding enforcement, and parity checks."""

    def test_build_docker_root6_command_mounts_inputs_ro_and_output_rw(self, tmp_path: Path):
        in_dir_a = tmp_path / "data_a"
        in_dir_b = tmp_path / "data_b"
        out_dir = tmp_path / "out"
        in_dir_a.mkdir()
        in_dir_b.mkdir()
        out_dir.mkdir()
        f1 = in_dir_a / "run1.root"
        f2 = in_dir_a / "run2.root"
        f3 = in_dir_b / "run3.root"

        argv, meta = build_docker_root6_harvester_command(
            input_files=[f1, f2, f3],
            output_dir=out_dir,
            region="all",
            max_events=2500,
            enable_mt=False,
        )
        assert argv[:3] == ["docker", "run", "--rm"]
        assert DEFAULT_ROOT6_DOCKER_IMAGE in argv
        assert "--no-mt" in argv
        assert "--max-events" in argv and "2500" in argv
        assert "--region" in argv and "all" in argv
        assert "--unblind-multiplicity" not in argv

        # Distinct host input directories deduplicated and mounted strictly read-only (:ro)
        assert len(meta["readonly_input_mounts"]) == 2
        v_flags = [argv[i + 1] for i in range(len(argv) - 1) if argv[i] == "-v"]
        ro_mounts = [m for m in v_flags if m.endswith(":ro")]
        rw_mounts = [m for m in v_flags if m.endswith(":rw")]
        assert len(ro_mounts) == 2
        assert len(rw_mounts) == 1
        assert rw_mounts[0].endswith(":/out:rw")
        # Same host directory files share /in_0
        assert meta["container_inputs"][0] == "/in_0/run1.root"
        assert meta["container_inputs"][1] == "/in_0/run2.root"
        assert meta["container_inputs"][2] == "/in_1/run3.root"

    def test_docker_command_fail_closed_blinding_and_validation(self, tmp_path: Path):
        f1 = tmp_path / "run.root"
        with pytest.raises(ValueError, match="blinding"):
            build_docker_root6_harvester_command(
                input_files=[f1],
                output_dir=tmp_path / "out",
                unblind_multiplicity=True,
                gates_verified=False,
            )
        with pytest.raises(ValueError, match="region"):
            build_docker_root6_harvester_command(
                input_files=[f1],
                output_dir=tmp_path / "out",
                region="bogus_region",
            )
        with pytest.raises(ValueError, match="input_files"):
            build_docker_root6_harvester_command(input_files=[], output_dir=tmp_path / "out")

        # Verified unblinding passes BOTH flags cleanly
        argv_ok, _ = build_docker_root6_harvester_command(
            input_files=[f1],
            output_dir=tmp_path / "out",
            unblind_multiplicity=True,
            gates_verified=True,
        )
        assert "--unblind-multiplicity" in argv_ok
        assert "--gates-verified" in argv_ok

        # Explicit blinding probe passes only --unblind-multiplicity (for testing C++ exit code 2)
        argv_probe, _ = build_docker_root6_harvester_command(
            input_files=[f1],
            output_dir=tmp_path / "out",
            unblind_multiplicity=True,
            gates_verified=False,
            allow_unverified_blinding_probe=True,
        )
        assert "--unblind-multiplicity" in argv_probe
        assert "--gates-verified" not in argv_probe

    def test_normalize_docker_host_path_no_backslashes(self, tmp_path: Path):
        norm = normalize_docker_host_path(tmp_path / "sub")
        assert "\\" not in norm
        assert norm.endswith("/sub")

    def test_run_root6_cpp_harvester_rejects_invalid_backend(self, tmp_path: Path):
        with pytest.raises(ValueError, match="backend"):
            run_root6_cpp_harvester(
                input_files=[tmp_path / "a.root"],
                output_dir=tmp_path / "out",
                backend="pyroot",
            )

    def test_compare_root6_cpp_vs_python_parity_exact_and_mismatch(self):
        base: Dict[str, Any] = {
            "meta_pot": {"POT_Used": 2.049772192e17, "POT_Total": 2.049774826e17},
            "cutflow": {"total_events": 6304, "after_muon_pz_1p5_to_60gev": 843},
            "detector_region_census": {
                "Tracker_CH": {"all_events": 1656, "selected_events": 843},
                "PlasticSideband_US": {"all_events": 191, "selected_events": 0},
            },
            "inclusive_pt_counts": {"counts": [69, 125, 148, 245, 156, 83]},
            "enu_spectrum_gev": {"reco_counts": [1, 11, 60, 75, 132, 155, 90, 110, 38, 48, 45, 73]},
            "recoil_e_spectrum_gev": {"counts": [86, 112, 81, 56, 97, 67, 69, 54, 70, 28, 24, 45]},
            "w_exp_regions": {
                "n_valid_w_events": 843,
                "delta_region_lt_1p4_gev": 200,
                "higher_res_region_1p4_to_1p8_gev": 143,
                "sis_dis_region_ge_1p8_gev": 500,
            },
        }
        rep_ok = compare_root6_cpp_vs_python_parity(base, base)
        assert rep_ok["all_passed"] is True
        assert rep_ok["checks"]["inclusive_pt_counts"]["max_abs_bin_delta"] == 0

        perturbed = json.loads(json.dumps(base))
        perturbed["inclusive_pt_counts"]["counts"][2] += 1
        rep_diff = compare_root6_cpp_vs_python_parity(base, perturbed)
        assert rep_diff["all_passed"] is False
        assert rep_diff["checks"]["inclusive_pt_counts"]["passed"] is False
        assert rep_diff["checks"]["inclusive_pt_counts"]["max_abs_bin_delta"] == 1

    @pytest.mark.skipif(not HAS_UPROOT, reason="uproot not installed")
    def test_stage_rntuple_returns_native_ttree_unchanged(self, tmp_path: Path):
        import uproot

        ttree_path = tmp_path / "classic_ttree.root"
        with uproot.recreate(str(ttree_path)) as rf:
            rf.mktree("MasterAnaDev", {"muon_theta": np.array([0.1, 0.2], dtype=np.float64)})
        eff, staged = stage_rntuple_to_ttree_if_needed(ttree_path, tmp_path / "stage")
        assert staged is False
        assert eff == ttree_path

    @pytest.mark.skipif(not HAS_UPROOT, reason="uproot not installed")
    def test_stage_rntuple_unique_filenames_for_duplicate_basenames(self, tmp_path: Path):
        import uproot

        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        f_a = dir_a / "subrun.root"
        f_b = dir_b / "subrun.root"
        with uproot.recreate(str(f_a)) as rf:
            rf.mkrntuple("MasterAnaDev", {"muon_theta": np.full(7, 0.1, dtype=np.float64)})
        with uproot.recreate(str(f_b)) as rf:
            rf.mkrntuple("MasterAnaDev", {"muon_theta": np.full(19, 0.2, dtype=np.float64)})

        stage_dir = tmp_path / "stage"
        s_a, was_a = stage_rntuple_to_ttree_if_needed(f_a, stage_dir)
        s_b, was_b = stage_rntuple_to_ttree_if_needed(f_b, stage_dir)
        assert was_a is True and was_b is True
        assert s_a != s_b, "Duplicate-basename RNTuple files collided in staging_dir"
        with uproot.open(str(s_a)) as rf_a, uproot.open(str(s_b)) as rf_b:
            t_a: Any = rf_a["MasterAnaDev"]
            t_b: Any = rf_b["MasterAnaDev"]
            assert int(t_a.num_entries) == 7
            assert int(t_b.num_entries) == 19

    def test_parse_playlist_txt_for_docker_backend(self, tmp_path: Path):
        from acdso.physics.root6_bridge import _parse_playlist_txt

        pl = tmp_path / "playlist.txt"
        f1 = tmp_path / "run1.root"
        f2 = tmp_path / "sub" / "run2.root"
        pl.write_text(f"# Comment line\n\n{f1}\nsub/run2.root\n", encoding="utf-8")
        parsed = _parse_playlist_txt(pl)
        assert parsed == [f1, f2.resolve()]

        empty_pl = tmp_path / "empty.txt"
        empty_pl.write_text("# only comments\n\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no input ROOT"):
            _parse_playlist_txt(empty_pl)


class TestNuisanceBridgeContractsAndPhysics:
    """Verify NUISANCE XML card generation, FlatTree truth extraction, GEANT4 folding, and Wiener-SVD A_C chi2."""

    def test_build_nuisance_card_xml_and_docker_command(self, tmp_path: Path):
        xml = build_nuisance_card_xml(
            [
                ("MINERvA_CC0pi_XSec_1Dpt_nu", "GENIE:/out/ar23_prep.root"),
                ("MINERvA_CC1pip_XSec_1Dpmu_nu_2017", "NuWro:/out/nuwro_prep.root"),
            ],
            config_overrides={"VERBOSITY": 2},
        )
        assert "<nuisance>" in xml and "</nuisance>" in xml
        assert 'MINERvA_CC0pi_XSec_1Dpt_nu' in xml
        assert 'VERBOSITY="2"' in xml

        with pytest.raises(ValueError, match="sample"):
            build_nuisance_card_xml([])

        cmd = build_docker_nuisance_command(
            container_cmd=["nuiscomp", "-c", "/out/card.xml", "-o", "/out/out.root"],
            readonly_mounts={tmp_path / "flux": "/flux"},
            readwrite_mounts={tmp_path / "out": "/out"},
        )
        assert cmd[:3] == ["docker", "run", "--rm"]
        assert DEFAULT_NUISANCE_DOCKER_IMAGE in cmd
        assert any(tok.endswith(":/flux:ro") for tok in cmd)
        assert any(tok.endswith(":/out:rw") for tok in cmd)
        assert "1000060120[0.923077],1000010010[0.076923]" == CH_GENIE_TARGET_SPEC

    def test_flattree_truth_extraction_cross_section_normalization_and_sum_rule(self):
        rng = np.random.RandomState(42)
        n_ev = 2000
        # Physical MINERvA ME kinematics: E_nu ~ 6 GeV, theta_mu < 18 deg, p_z in (2, 12) GeV
        enu = rng.uniform(3.0, 12.0, size=n_ev)
        cc = np.ones(n_ev, dtype=np.int32)
        pdg_nu = np.full(n_ev, 14, dtype=np.int32)
        mode = rng.choice([1, 2, 11, 26, 16], size=n_ev, p=[0.28, 0.12, 0.25, 0.32, 0.03])
        theta_rad = rng.uniform(0.02, 0.28, size=n_ev)  # < 16 deg (all pass theta < 20 deg)
        pmu = rng.uniform(2.2, 8.0, size=n_ev)
        e_lep = np.sqrt(pmu * pmu + 0.1056583755 ** 2)
        cos_lep = np.cos(theta_rad)
        q2 = rng.uniform(0.1, 2.0, size=n_ev)
        w_true = rng.uniform(0.95, 2.5, size=n_ev)
        # Exact total flux-averaged xsec = 2.8e-38 cm^2/nucleon -> fScaleFactor = 2.8e-38 / n_ev
        fscale = np.full(n_ev, 2.8e-38 / float(n_ev), dtype=np.float64)

        fs_pdg = []
        fs_e = []
        fs_px = []
        fs_py = []
        fs_pz = []
        for i in range(n_ev):
            # Alternate 0, 1, 2, 3 protons with forward theta (<40 deg) and T_p > 150 MeV
            n_p = i % 4
            pdgs, es, pxs, pys, pzs = [], [], [], [], []
            for _ in range(n_p):
                e_p = 0.938272013 + 0.25  # 250 MeV KE > 125 MeV threshold
                p_p = math.sqrt(e_p * e_p - 0.938272013 ** 2)
                pdgs.append(2212)
                es.append(e_p)
                pxs.append(0.2 * p_p)
                pys.append(0.0)
                pzs.append(math.sqrt(1.0 - 0.04) * p_p)
            fs_pdg.append(pdgs)
            fs_e.append(es)
            fs_px.append(pxs)
            fs_py.append(pys)
            fs_pz.append(pzs)

        pred = extract_flattree_truth_predictions_from_arrays(
            enu_true=enu,
            cc=cc,
            pdg_nu=pdg_nu,
            mode=mode,
            e_lep=e_lep,
            cos_lep=cos_lep,
            q2=q2,
            w_true=w_true,
            f_scale_factor=fscale,
            fs_pdg=fs_pdg,
            fs_e=fs_e,
            fs_px=fs_px,
            fs_py=fs_py,
            fs_pz=fs_pz,
        )
        assert math.isclose(pred["inclusive_xsec_cm2_per_nucleon"], 2.8e-38, rel_tol=1e-9)
        assert pred["n_events_selected_cc_minerva"] == n_ev
        # Exact multiplicity-to-inclusive conservation sum rule: sum_{N_p} d^2 sigma / (dp_T dN_p) == d sigma / dp_T
        np_24 = np.asarray(pred["dsigma_dpt_np_24"], dtype=np.float64).reshape(4, 6)
        inc_6 = np.asarray(pred["dsigma_dpt_inclusive"], dtype=np.float64)
        assert np.allclose(np.sum(np_24, axis=0), inc_6, rtol=1e-12, atol=1e-50)
        # Uniform 25% across N_p = 0, 1, 2, >=3
        for m_lbl in ("0", "1", "2", ">=3"):
            assert math.isclose(pred["np_multiplicity_fractions"][m_lbl], 0.25, abs_tol=1e-9)
        # Mode fractions sum to 1.0
        assert math.isclose(sum(pred["interaction_mode_fractions"].values()), 1.0, rel_tol=1e-9)

    def test_fold_response_and_wiener_svd_ac_model_comparison(self):
        grid = MultiplicityGridSpec.minerva_default(multiplicity_name="N_p")
        n = grid.n_cells
        # Well-conditioned 24x24 block-diagonal detector response matrix
        R = 0.72 * np.eye(n, dtype=np.float64)
        for i in range(n - 1):
            R[i, i + 1] = 0.04
            R[i + 1, i] = 0.04

        true_model_a = np.linspace(1.2e-39, 0.4e-39, n, dtype=np.float64)
        true_model_b = true_model_a * 1.18  # +18% scale shift (same shape!)
        true_model_c = true_model_a * np.linspace(0.75, 1.35, n, dtype=np.float64)  # shape distortion

        folded_a = fold_truth_predictions_with_response(
            true_model_a,
            response_matrix=R,
            bin_widths=grid.cell_widths,
            integrated_flux_cm2_per_pot=6.256e-8,
            n_target_nucleons=3.23e30,
            pot_used=2.05e17,
        )
        reco_a = np.asarray(folded_a["folded_reco_signal_yields"], dtype=np.float64)
        assert folded_a["total_folded_reco_events"] > 0.0
        assert reco_a.shape == (n,)

        cov_reco = np.diag(np.maximum(reco_a, 1.0)) + np.outer(0.04 * reco_a, 0.04 * reco_a)
        prior_yields = np.asarray(folded_a["expected_truth_yields"], dtype=np.float64)
        wsvd = unfold_wiener_svd(reco_a, R, measured_cov=cov_reco, signal_prior=prior_yields)

        # Compare models in A_C-smeared cross-section space
        assert wsvd.covariance is not None
        assert wsvd.smearing_matrix is not None
        exposure = float(folded_a["exposure_nucleon_pot_cm2"])
        scale_vec = 1.0 / (grid.cell_widths * exposure)
        meas_xsec = wsvd.unfolded * scale_vec
        meas_cov = wsvd.covariance * np.outer(scale_vec, scale_vec)
        ac_xsec = np.diag(scale_vec) @ wsvd.smearing_matrix @ np.diag(1.0 / scale_vec)

        comp = compare_generators_with_wiener_ac(
            measured_xsec=meas_xsec,
            measured_cov=meas_cov,
            ac_smearing_matrix=ac_xsec,
            generator_truth_xsecs={
                "Model_Exact": true_model_a,
                "Model_ScaleShift": true_model_b,
                "Model_ShapeTilt": true_model_c,
            },
            bin_widths=grid.cell_widths,
        )
        ranking = comp["ranking_by_abs_chi2"]
        assert ranking[0]["generator"] == "Model_Exact"
        assert ranking[0]["abs_chi2"] < 1e-10
        # Pure +18% scale shift vs 4% correlated + Poisson covariance gives > 2 sigma abs chi2,
        # while Peelle-free shape-only chi2 vanishes identically!
        by_name = {r["generator"]: r for r in ranking}
        assert by_name["Model_ScaleShift"]["abs_chi2"] > 4.0
        assert by_name["Model_ScaleShift"]["shape_chi2"] < 1e-8
        assert by_name["Model_ShapeTilt"]["shape_chi2"] > 1.0

        # Published channel helper
        pub_comp = compute_published_minerva_channel_chi2(
            channel_name="MINERvA_CC0pi_XSec_1Dpt_nu",
            published_xsec=true_model_a[:6],
            published_cov=np.diag((0.08 * true_model_a[:6]) ** 2),
            generator_predictions={"Exact": true_model_a[:6], "Shifted": true_model_b[:6]},
            bin_widths=grid.kinematic_widths,
        )
        assert pub_comp["ac_smearing_applied"] is False
        assert pub_comp["ranking_by_abs_chi2"][0]["generator"] == "Exact"

        prov = GeneratorRunProvenance(
            model_id="GENIE_3_AR23",
            generator="GENIE 3.04.00",
            tune="AR23_20i_00_000",
            docker_image=DEFAULT_NUISANCE_DOCKER_IMAGE,
            docker_image_id="sha256:test",
            nuisance_git_sha="f218ea40",
            root_version="6.30.04",
            flux_file="MINERvA_ME_NuMu_Flux_Nuclear_Targets_Constrained.root",
            flux_hist_key="flux_ch",
            target_composition="CH",
            n_events_requested=10000,
            n_events_generated=10000,
            inclusive_xsec_cm2_per_nucleon=2.88e-38,
            selected_cc_xsec_cm2_per_nucleon=1.95e-38,
        ).to_dict()
        assert prov["synthetic_or_mock"] is False
        json.dumps(prov, allow_nan=False)

    @pytest.mark.skipif(not HAS_UPROOT, reason="uproot not installed")
    def test_parse_nuiscomp_root_output_aligns_1e76_covariance_units(self, tmp_path: Path):
        import uproot

        # Build a realistic NUISANCE nuiscomp output ROOT file where *_data / *_MC are in cm^2
        # (~1e-39) while *_COV is in NUISANCE's (1e-38)^2 = 1e-76 unit convention!
        out_root = tmp_path / "nuiscomp_unit_test.root"
        edges = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
        d_vals = np.array([2.0e-39, 5.0e-39, 4.0e-39, 1.5e-39], dtype=np.float64)
        # Standard uproot 2-tuple TH1D stores Poisson errors sqrt(d_vals); scale COV by 1e+76 (NUISANCE 1e-38^2 units)
        d_errs = np.sqrt(d_vals)
        m_vals = d_vals + d_errs  # Exact +1 sigma shift on every uncorrelated bin -> exact chi2 == 4.0
        cov_1e38 = np.diag((d_errs * 1e38) ** 2)

        with uproot.recreate(str(out_root)) as rf:
            rf["MINERvA_TEST_data"] = (d_vals, edges)
            rf["MINERvA_TEST_MC"] = (m_vals, edges)
            rf["MINERvA_TEST_COV"] = (cov_1e38, np.arange(5, dtype=np.float64), np.arange(5, dtype=np.float64))

        parsed = parse_nuiscomp_root_output(out_root)
        assert parsed["n_channels"] == 1
        ch = parsed["channels"]["MINERvA_TEST"]
        assert ch["ndim"] == 1
        assert ch["covariance_source"] == "nuiscomp_full_covariance"
        assert math.isclose(ch["covariance_unit_scale_applied"], 1e-76, rel_tol=1e-12)
        assert math.isclose(ch["chi2_summary"]["absolute"]["chi2"], 4.0, rel_tol=1e-9)

        # Even if *_COV diagonal differs by 0.5% from d_err^2 (as in MINERvA_CC0pi_XSec_1Dpt_nu),
        # unit alignment must snap to exact 1e-76 rather than rescaling by the noisy ratio!
        out_root_rounded = tmp_path / "nuiscomp_rounded_err.root"
        cov_1e38_perturbed = np.diag(((d_errs * 1.005) * 1e38) ** 2)
        expected_chi2 = float(np.sum((d_errs / (d_errs * 1.005)) ** 2))
        with uproot.recreate(str(out_root_rounded)) as rf:
            rf["MINERvA_ROUNDED_data"] = (d_vals, edges)
            rf["MINERvA_ROUNDED_MC"] = (m_vals, edges)
            rf["MINERvA_ROUNDED_COV"] = (cov_1e38_perturbed, np.arange(5, dtype=np.float64), np.arange(5, dtype=np.float64))
        parsed_r = parse_nuiscomp_root_output(out_root_rounded)
        ch_r = parsed_r["channels"]["MINERvA_ROUNDED"]
        assert ch_r["covariance_unit_scale_applied"] == 1e-76
        assert math.isclose(ch_r["chi2_summary"]["absolute"]["chi2"], expected_chi2, rel_tol=1e-9)

    @pytest.mark.skipif(not HAS_UPROOT, reason="uproot not installed")
    def test_parse_nuiscomp_supports_2d_th2d_and_1d_projection_channels(self, tmp_path: Path):
        import uproot

        out_2d = tmp_path / "nuiscomp_2d_test.root"
        x_edges = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        y_edges = np.array([1.5, 3.0, 5.0, 8.0], dtype=np.float64)
        d_2d = np.array([[1.0e-39, 2.0e-39, 1.5e-39], [0.8e-39, 1.2e-39, 0.5e-39]], dtype=np.float64)
        d_err_2d = np.sqrt(d_2d)
        m_2d = d_2d + d_err_2d  # Exact +1 sigma shift in all 6 cells -> exact chi2 == 6.0
        cov_2d_1e38 = np.diag((d_err_2d.ravel(order="C") * 1e38) ** 2)

        with uproot.recreate(str(out_2d)) as rf:
            rf["MINERvA_2D_PURE_data"] = (d_2d, x_edges, y_edges)
            rf["MINERvA_2D_PURE_MC"] = (m_2d, x_edges, y_edges)
            rf["MINERvA_2D_PURE_COV"] = (
                cov_2d_1e38,
                np.arange(7, dtype=np.float64),
                np.arange(7, dtype=np.float64),
            )
            # Also test 2D channel paired with NUISANCE active-bin *_data_1D / *_MC_1D projections
            rf["MINERvA_2D_PROJ_data"] = (d_2d, x_edges, y_edges)
            rf["MINERvA_2D_PROJ_MC"] = (m_2d, x_edges, y_edges)
            d1 = np.array([1.0e-39, 2.0e-39, 1.5e-39, 0.8e-39], dtype=np.float64)
            m1 = d1 + np.sqrt(d1)
            rf["MINERvA_2D_PROJ_data_1D"] = (d1, np.arange(5, dtype=np.float64))
            rf["MINERvA_2D_PROJ_MC_1D"] = (m1, np.arange(5, dtype=np.float64))
            rf["MINERvA_2D_PROJ_COV"] = (
                np.diag((np.sqrt(d1) * 1e38) ** 2),
                np.arange(5, dtype=np.float64),
                np.arange(5, dtype=np.float64),
            )

        parsed = parse_nuiscomp_root_output(out_2d)
        assert parsed["n_channels"] == 2
        ch_pure = parsed["channels"]["MINERvA_2D_PURE"]
        assert ch_pure["ndim"] == 2
        assert ch_pure["n_bins"] == 6
        assert ch_pure["shape_2d"] == [2, 3]
        assert ch_pure["x_edges"] == [0.0, 0.5, 1.0]
        assert ch_pure["y_edges"] == [1.5, 3.0, 5.0, 8.0]
        assert ch_pure["covariance_unit_scale_applied"] == 1e-76
        assert math.isclose(ch_pure["chi2_summary"]["absolute"]["chi2"], 6.0, rel_tol=1e-9)

        ch_proj = parsed["channels"]["MINERvA_2D_PROJ"]
        assert ch_proj["ndim"] == 2
        assert ch_proj["n_bins"] == 4
        assert ch_proj["covariance_unit_scale_applied"] == 1e-76
        assert math.isclose(ch_proj["chi2_summary"]["absolute"]["chi2"], 4.0, rel_tol=1e-9)

    @pytest.mark.skipif(not HAS_UPROOT, reason="uproot not installed")
    def test_rebin_flux_to_uniform_grid_conserves_integral_and_mean_energy(self, tmp_path: Path):
        import uproot

        # Variable bin widths mimicking MINERvA flux_ch (0.5, 0.1, 0.5, 1.0 GeV)
        var_edges = np.array([0.0, 0.5, 1.0, 1.1, 1.2, 1.3, 1.8, 2.8], dtype=np.float64)
        var_density = np.array([1.0e-5, 2.0e-5, 5.0e-5, 6.0e-5, 4.0e-5, 3.0e-5, 1.5e-5], dtype=np.float64)
        in_flux = tmp_path / "var_flux.root"
        out_flux = tmp_path / "uniform_flux.root"
        with uproot.recreate(str(in_flux)) as rf:
            rf["flux_ch"] = (var_density, var_edges)

        meta = rebin_flux_to_uniform_grid(in_flux, out_flux, flux_hist="flux_ch", step_gev=0.1)
        assert meta["rebinned"] is True
        assert meta["n_bins_uniform"] == 28
        assert math.isclose(meta["integral_uniform"], meta["integral_orig"], rel_tol=1e-12)
        assert math.isclose(meta["mean_e_uniform_density_gev"], meta["mean_e_orig_gev"], rel_tol=1e-12)
        assert math.isclose(meta["mean_e_uniform_rate_gev"], meta["mean_e_orig_gev"], rel_tol=1e-12)

    def test_prl131_nukecc1pip_retains_boundary_pmu_with_pz_below_1p5(self):
        # Muon with p_mu = 1.52 GeV/c and theta = 12.5 deg -> pz = 1.484 < 1.5 GeV/c!
        # Must fail inclusive pz > 1.5 cut YET pass PRL 131, 011801 (1.5 < p_mu < 20, theta < 13, W < 1.4, 1 pi+)
        pmu = 1.52
        th_rad = math.radians(12.5)
        e_mu = math.sqrt(pmu * pmu + 0.1056583755 ** 2)
        e_pi = 0.13957039 + 0.120  # 120 MeV KE in (35, 350) MeV
        pred = extract_flattree_truth_predictions_from_arrays(
            enu_true=np.array([3.5]),
            cc=np.array([1]),
            pdg_nu=np.array([14]),
            mode=np.array([11]),
            e_lep=np.array([e_mu]),
            cos_lep=np.array([math.cos(th_rad)]),
            q2=np.array([0.25]),
            w_true=np.array([1.23]),
            f_scale_factor=np.array([1.0e-39]),
            fs_pdg=[[211]],
            fs_e=[[e_pi]],
            fs_px=[[0.05]],
            fs_py=[[0.0]],
            fs_pz=[[0.20]],
        )
        assert pred["n_events_selected_cc_minerva"] == 0
        assert pred["n_events_me_cc1pip_w14"] == 1
        assert float(np.sum(pred["dsigma_dpt_me_cc1pip_w14"])) > 0.0


class TestOptionalLiveDockerIntegration:
    """Live Docker integration tests (executed on local Docker workstation; skipped cleanly in CI)."""

    def test_live_docker_root6_mat_blinding_and_data_harvest(self, tmp_path: Path):
        d_info = detect_root6_docker_image(DEFAULT_ROOT6_DOCKER_IMAGE, timeout_s=3.0)
        if not d_info["available"] or not REAL_DATA_RUN10066.is_file():
            pytest.skip("Local Docker image acdso-minerva-mat:latest or real Playlist 1A DATA not present")

        env = detect_root6_environment(repo_root=REPO_ROOT, probe_external=True)
        assert env["root6_docker_available"] is True
        assert env["harvester_ready"] is True

        blind = verify_docker_cpp_blinding_enforcement(
            input_file=REAL_DATA_RUN10066,
            output_dir=tmp_path / "blind",
        )
        assert blind["passed"] is True
        assert blind["exit_code"] == 2
        assert blind["output_files_suppressed"] is True

        res = run_root6_docker_harvester(
            input_files=[REAL_DATA_RUN10066],
            output_dir=tmp_path / "data_run",
            region="tracker_ch",
        )
        assert res["plotutils_mat_enabled"] is True
        assert res["mat_minerva_linked"] is True
        assert res["cutflow"]["total_events"] == 6304
        assert res["cutflow"]["after_muon_pz_1p5_to_60gev"] == 843
        assert res["blinded"] is True
        assert res["reco_24_counts"] is None
        assert len(res["harvested_histograms"].get("_mnvh_objects", [])) >= 7

    def test_live_docker_heterogeneous_multifile_playlist_and_proton_theta_deg(self, tmp_path: Path):
        d_info = detect_root6_docker_image(DEFAULT_ROOT6_DOCKER_IMAGE, timeout_s=3.0)
        if not d_info["available"] or not REAL_MC_RUN110000.is_file() or not REAL_MC_RUN110040.is_file():
            pytest.skip("Local Docker image acdso-minerva-mat:latest or real Playlist 1A MC files not present")
        import uproot

        # 1. Heterogeneous multi-file run via playlist_txt on backend="docker"
        # run00110000 (186,434 events, has MasterAnaDev_proton_T_fromdEdx) + run00110040 (100,000 events, no proton_T)
        pl = tmp_path / "hetero_playlist.txt"
        pl.write_text(f"# heterogeneous test\n{REAL_MC_RUN110000}\n{REAL_MC_RUN110040}\n", encoding="utf-8")
        res_multi = run_root6_cpp_harvester(
            playlist_txt=pl,
            output_dir=tmp_path / "multi_mc",
            backend="docker",
            max_events=210000,
        )
        assert res_multi["files_processed"] == 2
        assert res_multi["cutflow"]["total_events"] == 210000
        assert res_multi["blinded"] is False
        assert isinstance(res_multi["reco_24_counts"], list) and len(res_multi["reco_24_counts"]) == 24

        # 2. Synthetic unblinded DATA verifying degree proton theta (1.5 deg NOT dropped!),
        # missing recoil parity (enu_reco not filled), and h_reco_24 JSON + histogram parsing
        syn_data = tmp_path / "syn_deg_unblind.root"
        n_syn = 10
        with uproot.recreate(str(syn_data)) as rf:
            rf.mktree("Meta", {"POT_Used": np.array([1.0e17]), "POT_Total": np.array([1.0e17])})
            rf.mktree(
                "MasterAnaDev",
                {
                    "vtx": np.tile(np.array([[100.0, 50.0, 7000.0]]), (n_syn, 1)),
                    "isMinosMatchTrack": np.ones(n_syn, dtype=np.int32),
                    "MasterAnaDev_minos_trk_qp": np.full(n_syn, -0.2, dtype=np.float64),
                    "phys_n_dead_discr_pair_upstream_prim_track_proj": np.zeros(n_syn, dtype=np.int32),
                    "MasterAnaDev_leptonE": np.tile(np.array([[300.0, 0.0, 4000.0, 4012.6]]), (n_syn, 1)),
                    "muon_theta": np.full(n_syn, 0.075, dtype=np.float64),
                    "MasterAnaDev_proton_T_fromdEdx": np.full(n_syn, 300.0, dtype=np.float64),
                    "MasterAnaDev_proton_score1": np.full(n_syn, 0.85, dtype=np.float64),
                    "MasterAnaDev_proton_theta_fromdEdx": np.array([1.5] + [25.0] * 9, dtype=np.float64),
                },
            )
        res_syn = run_root6_docker_harvester(
            input_files=[syn_data],
            output_dir=tmp_path / "syn_out",
            unblind_multiplicity=True,
            gates_verified=True,
        )
        assert res_syn["blinded"] is False
        assert sum(res_syn["reco_24_counts"][0:6]) == 0
        assert sum(res_syn["reco_24_counts"][6:12]) == 10
        assert "h_reco_24" in res_syn["harvested_histograms"]
        assert math.isclose(res_syn["harvested_histograms"]["h_reco_24"]["integral"], 10.0)
        assert sum(res_syn["enu_spectrum_gev"]["reco_counts"]) == 0
