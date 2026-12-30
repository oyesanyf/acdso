"""Strictly blinded MINERvA MC-only unfolding & Wiener-SVD A_C autoresearch harness.

Mechanically enforces blinding:
- Raises ``BlindingViolationError`` if any real-data path or unblind directive is supplied.
- Evaluates candidates through BOTH ``unfold_wiener_svd`` (+ ``wiener_svd_model_chi2`` +
  ``A_C`` diagonal fidelity & smoothness) AND ``run_gate2_closure_suite`` on blinded
  MC split-half & alternate-generator reweighted fake data.
"""

from __future__ import annotations

import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple, cast

import numpy as np

from acdso.autoresearch.harnesses.base import DomainHarness, load_experiment_module
from acdso.autoresearch.spec import AutoresearchConfig, TrialMetrics


_MINERVA_BASELINE = '''"""ACDSO Autoresearch Blinded MINERvA MC Unfolding Candidate (mutable experiment.py)."""

from __future__ import annotations

from typing import Any, Dict, Mapping


def build_unfolding_strategy(context: Mapping[str, Any]) -> Dict[str, Any]:
    """Return Wiener-SVD + D'Agostini unfolding hyperparameters (MC-only blinded)."""
    return {
        "reg_order": 2,
        "boundary_eps": 1e-3,
        "norm_prior_to_data": True,
        "dagostini_iterations": [2, 3, 4, 6],
    }
'''

_MINERVA_MUTATIONS: Tuple[Tuple[str, str], ...] = (
    (
        "Wiener-SVD reg_order=1 (first-derivative smoothness) with boundary_eps=5e-4",
        '''from __future__ import annotations
from typing import Any, Dict, Mapping


def build_unfolding_strategy(context: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "reg_order": 1,
        "boundary_eps": 5e-4,
        "norm_prior_to_data": True,
        "dagostini_iterations": [2, 3, 4, 6],
    }
''',
    ),
    (
        "Wiener-SVD reg_order=0 (Tikhonov identity curvature) with boundary_eps=1e-4",
        '''from __future__ import annotations
from typing import Any, Dict, Mapping


def build_unfolding_strategy(context: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "reg_order": 0,
        "boundary_eps": 1e-4,
        "norm_prior_to_data": True,
        "dagostini_iterations": [2, 4, 6, 8],
    }
''',
    ),
    (
        "Wiener-SVD reg_order=2 (second-derivative curvature) with unnormalized prior & boundary_eps=1e-4",
        '''from __future__ import annotations
from typing import Any, Dict, Mapping


def build_unfolding_strategy(context: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "reg_order": 2,
        "boundary_eps": 1e-4,
        "norm_prior_to_data": False,
        "dagostini_iterations": [2, 3, 4, 5, 6],
    }
''',
    ),
)


def _assert_blinded_mc_only(config: AutoresearchConfig) -> None:
    """Fail-closed blinding check raising ``BlindingViolationError`` on any real-data / unblind request."""
    from acdso.physics.cross_section_gates import BlindingViolationError

    extra = config.extra_params or {}
    if bool(extra.get("unblind")) or bool(extra.get("allow_real_data")):
        raise BlindingViolationError(
            "minerva_mc_unfolding is strictly blinded MC-only; unblinding or real-data evaluation is forbidden.",
            blocking_gates=("gate0_blinding_lock", "gate1", "gate2"),
        )
    if config.dataset_path is not None:
        lower = str(config.dataset_path).lower()
        if any(tok in lower for tok in ("data_", "real_data", "minervame1a_data", "unblind")):
            raise BlindingViolationError(
                f"Blocked real-data path {str(config.dataset_path)!r} in blinded MC-only minerva_mc_unfolding track.",
                blocking_gates=("gate0_blinding_lock",),
            )


def _build_blinded_mc_ensembles(seed: int) -> Dict[str, np.ndarray[Any, Any]]:
    """Construct realistic 24-cell MINERvA (6 p_T x 4 multiplicity) blinded MC response & split-halves."""
    rng = np.random.default_rng(int(seed))
    n_cells = 24
    # Smooth physically motivated p_T x multiplicity truth spectrum (MC)
    pt_shape = np.array([1400.0, 2200.0, 1950.0, 1250.0, 620.0, 280.0], dtype=np.float64)
    mult_weights = np.array([0.42, 0.34, 0.16, 0.08], dtype=np.float64)
    truth_total = np.outer(mult_weights, pt_shape).ravel()

    # Banded migration kernel preserving high diagonal fraction (~0.72) across adjacent p_T & multiplicity bins
    K = np.zeros((n_cells, n_cells), dtype=np.float64)
    for j in range(n_cells):
        K[j, j] = 0.72
        if j - 1 >= 0:
            K[j - 1, j] += 0.11
        if j + 1 < n_cells:
            K[j + 1, j] += 0.11
        if j - 6 >= 0:
            K[j - 6, j] += 0.03
        if j + 6 < n_cells:
            K[j + 6, j] += 0.03
    # Efficiency factor ~0.82
    col_sums = np.sum(K, axis=0)
    R_true = K * (0.82 / np.maximum(col_sums, 1e-12))[None, :]

    truth_a = rng.poisson(0.5 * truth_total).astype(np.float64)
    truth_b = rng.poisson(0.5 * truth_total).astype(np.float64)
    mig_a = rng.poisson(np.maximum(R_true * truth_a[None, :], 0.0)).astype(np.float64)
    mig_b = rng.poisson(np.maximum(R_true * truth_b[None, :], 0.0)).astype(np.float64)

    # Alternate-generator MC reweight (e.g., 2p2h + FSI tilt) for validation & sealed holdout
    idx = np.arange(n_cells, dtype=np.float64) / float(n_cells)
    alt_truth_val = truth_total * (0.92 + 0.22 * idx)
    alt_reco_val = rng.poisson(np.maximum(R_true @ alt_truth_val, 1.0)).astype(np.float64)

    alt_truth_hold = truth_total * (1.08 - 0.18 * idx + 0.08 * np.sin(2.0 * np.pi * idx))
    alt_reco_hold = rng.poisson(np.maximum(R_true @ alt_truth_hold, 1.0)).astype(np.float64)

    syst_err = 0.06 * truth_total + 15.0
    return {
        "truth_total": truth_a + truth_b,
        "mig_total": mig_a + mig_b,
        "truth_a": truth_a,
        "mig_a": mig_a,
        "truth_b": truth_b,
        "mig_b": mig_b,
        "alt_truth_val": alt_truth_val,
        "alt_reco_val": alt_reco_val,
        "alt_truth_hold": alt_truth_hold,
        "alt_reco_hold": alt_reco_hold,
        "syst_err": syst_err,
    }


class MinervaMCUnfoldingHarness(DomainHarness):
    """Strictly blinded MC-only Wiener-SVD (+A_C) & Gate 2 unfolding closure harness."""

    domain = "minerva_mc_unfolding"
    mutable_target_relpath = "experiment.py"
    metric_name = "wiener_ac_closure_score"
    higher_is_better = True

    def baseline_experiment_code(self, config: AutoresearchConfig) -> str:
        _assert_blinded_mc_only(config)
        return _MINERVA_BASELINE

    def deterministic_candidates(self, config: AutoresearchConfig) -> Sequence[Tuple[str, str]]:
        return _MINERVA_MUTATIONS

    def prepare_oracle_assets(
        self,
        session_dir: Path,
        config: AutoresearchConfig,
    ) -> Tuple[Dict[str, Any], List[Path]]:
        _assert_blinded_mc_only(config)
        oracle_dir = session_dir / "oracle"
        oracle_dir.mkdir(parents=True, exist_ok=True)
        mc = _build_blinded_mc_ensembles(config.seed)
        mc_path = oracle_dir / "blinded_mc_ensembles.npz"
        meta_path = oracle_dir / "oracle_meta.json"
        cast(Any, np.savez)(mc_path, **mc)
        meta = {
            "domain": self.domain,
            "blinded_mc_only": True,
            "mc_path": str(mc_path.resolve()),
            "n_cells": int(mc["truth_total"].size),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta, [mc_path, meta_path]

    def evaluate_in_worker(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        time_budget_s: float,
        seed: int,
    ) -> Tuple[TrialMetrics, Dict[str, Any]]:
        from acdso.physics.unfolding import (
            MultiplicityGridSpec,
            build_response_matrix,
            run_gate2_closure_suite,
            unfold_wiener_svd,
            wiener_svd_model_chi2,
        )

        mc = np.load(Path(str(oracle_state["mc_path"])))
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath)
        build_fn = getattr(mod, "build_unfolding_strategy", None)
        if not callable(build_fn):
            raise ValueError("experiment.py must define callable build_unfolding_strategy(context)")

        strat = build_fn({"n_cells": int(oracle_state.get("n_cells", 24)), "seed": int(seed)})
        if not isinstance(strat, Mapping):
            raise ValueError("build_unfolding_strategy(context) must return a mapping.")

        reg_order = int(strat.get("reg_order", 2))
        if reg_order not in (0, 1, 2):
            raise ValueError(f"reg_order must be 0, 1, or 2; got {reg_order}")
        boundary_eps = float(strat.get("boundary_eps", 1e-3))
        if not (1e-8 <= boundary_eps <= 1.0):
            raise ValueError(f"boundary_eps out of bounds [1e-8, 1.0]: {boundary_eps}")
        norm_prior = bool(strat.get("norm_prior_to_data", True))
        dag_iters = [max(1, min(20, int(k))) for k in strat.get("dagostini_iterations", [2, 3, 4, 6])]

        grid = MultiplicityGridSpec.minerva_default()
        tracemalloc.start()
        t0 = time.perf_counter()

        # 1. Wiener-SVD (+A_C) on independent split-half B using response from Half A
        R_a, _ = build_response_matrix(mc["mig_a"], mc["truth_a"])
        reco_b = np.sum(mc["mig_b"], axis=1)
        cov_b = np.diag(np.maximum(reco_b, 1.0))
        wsvd_split = unfold_wiener_svd(
            reco_b,
            R_a,
            measured_cov=cov_b,
            signal_prior=mc["truth_a"],
            reg_order=reg_order,
            grid=grid,
            boundary_eps=boundary_eps,
            norm_prior_to_data=norm_prior,
        )
        assert wsvd_split.covariance is not None and wsvd_split.smearing_matrix is not None
        split_chi2_res = wiener_svd_model_chi2(
            wsvd_split.unfolded,
            mc["truth_b"],
            wsvd_split.covariance,
            wsvd_split.smearing_matrix,
        )
        split_red_chi2 = float(split_chi2_res["absolute"]["reduced_chi2"])

        # 2. Wiener-SVD (+A_C) on alternate-generator reweighted MC using nominal response
        R_nom, _ = build_response_matrix(mc["mig_total"], mc["truth_total"])
        cov_alt = np.diag(np.maximum(mc["alt_reco_val"], 1.0))
        wsvd_alt = unfold_wiener_svd(
            mc["alt_reco_val"],
            R_nom,
            measured_cov=cov_alt,
            signal_prior=mc["truth_total"],
            reg_order=reg_order,
            grid=grid,
            boundary_eps=boundary_eps,
            norm_prior_to_data=norm_prior,
        )
        assert wsvd_alt.covariance is not None and wsvd_alt.smearing_matrix is not None
        alt_chi2_res = wiener_svd_model_chi2(
            wsvd_alt.unfolded,
            mc["alt_truth_val"],
            wsvd_alt.covariance,
            wsvd_alt.smearing_matrix,
        )
        alt_red_chi2 = float(alt_chi2_res["absolute"]["reduced_chi2"])

        # 3. A_C smearing matrix diagonal fidelity & row-sum conservation
        A_C = np.asarray(wsvd_alt.smearing_matrix, dtype=np.float64)
        ac_diag_mean = float(np.mean(np.diag(A_C)))
        ac_offdiag_l1 = float(np.mean(np.sum(np.abs(A_C - np.diag(np.diag(A_C))), axis=1)))

        # 4. Official Gate 2 closure suite cross-check (D'Agostini + split-half + alternate model)
        g2_rep = run_gate2_closure_suite(
            mc["mig_total"],
            mc["truth_total"],
            split_half=(mc["mig_a"], mc["truth_a"], mc["mig_b"], mc["truth_b"]),
            alternate_models={"alt_2p2h_fsi": (mc["alt_reco_val"], mc["alt_truth_val"])},
            syst_errors=mc["syst_err"],
            grid=grid,
            iteration_candidates=dag_iters,
            seed=int(seed),
        )

        train_time_s = max(1e-6, time.perf_counter() - t0)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mem_mb = float(peak_bytes) / (1024.0 * 1024.0)

        if not (math.isfinite(split_red_chi2) and math.isfinite(alt_red_chi2) and math.isfinite(ac_diag_mean)):
            raise ValueError("Non-finite Wiener-SVD unfolding telemetry.")

        # Higher score = tighter chi2/ndof near 1.0, higher A_C diagonal fidelity, lower off-diagonal smearing
        chi2_dev = abs(split_red_chi2 - 1.0) + abs(alt_red_chi2 - 1.0)
        score = float(ac_diag_mean - 0.15 * chi2_dev - 0.25 * ac_offdiag_l1)
        risk_penalty = float(min(1.0, (0.0 if g2_rep.passed else 0.45) + 0.05 * max(0.0, alt_red_chi2 - 1.5)))
        robustness_drop = float(min(1.0, max(0.0, abs(alt_red_chi2 - split_red_chi2) * 0.1)))
        lat_ms = (train_time_s * 1000.0) / max(1, int(mc["truth_total"].size))

        metrics = TrialMetrics(
            metric=score,
            train_time_s=train_time_s,
            peak_mem_mb=peak_mem_mb,
            latency_ms_per_row=lat_ms,
            risk_penalty=risk_penalty,
            robustness_drop=robustness_drop,
            metric_name=self.metric_name,
            higher_is_better=True,
            extra={
                "blinded_mc_only": True,
                "reg_order": reg_order,
                "boundary_eps": boundary_eps,
                "split_half_reduced_chi2": split_red_chi2,
                "alt_model_reduced_chi2": alt_red_chi2,
                "ac_diag_mean": ac_diag_mean,
                "ac_offdiag_l1": ac_offdiag_l1,
                "gate2_closure_passed": bool(g2_rep.passed),
            },
        )
        return metrics, {
            "split_half_reduced_chi2": split_red_chi2,
            "alt_model_reduced_chi2": alt_red_chi2,
            "ac_diag_mean": ac_diag_mean,
            "gate2_closure_passed": bool(g2_rep.passed),
        }

    def evaluate_sealed_holdout(
        self,
        *,
        workspace_dir: Path,
        oracle_state: Mapping[str, Any],
        seed: int,
    ) -> Dict[str, Any]:
        from acdso.physics.unfolding import (
            MultiplicityGridSpec,
            build_response_matrix,
            unfold_wiener_svd,
            wiener_svd_model_chi2,
        )

        mc = np.load(Path(str(oracle_state["mc_path"])))
        mod = load_experiment_module(workspace_dir / self.mutable_target_relpath, "_acdso_ar_holdout_minerva")
        strat = mod.build_unfolding_strategy({"n_cells": int(oracle_state.get("n_cells", 24)), "seed": int(seed)})
        grid = MultiplicityGridSpec.minerva_default()
        R_nom, _ = build_response_matrix(mc["mig_total"], mc["truth_total"])
        cov_h = np.diag(np.maximum(mc["alt_reco_hold"], 1.0))
        wsvd_h = unfold_wiener_svd(
            mc["alt_reco_hold"],
            R_nom,
            measured_cov=cov_h,
            signal_prior=mc["truth_total"],
            reg_order=int(strat.get("reg_order", 2)),
            grid=grid,
            boundary_eps=float(strat.get("boundary_eps", 1e-3)),
            norm_prior_to_data=bool(strat.get("norm_prior_to_data", True)),
        )
        assert wsvd_h.covariance is not None and wsvd_h.smearing_matrix is not None
        chi2_h = wiener_svd_model_chi2(
            wsvd_h.unfolded,
            mc["alt_truth_hold"],
            wsvd_h.covariance,
            wsvd_h.smearing_matrix,
        )
        A_C = np.asarray(wsvd_h.smearing_matrix, dtype=np.float64)
        ac_diag = float(np.mean(np.diag(A_C)))
        red_chi2 = float(chi2_h["absolute"]["reduced_chi2"])
        return {
            "metric_name": self.metric_name,
            "blinded_mc_only": True,
            "sealed_holdout_score": float(ac_diag - 0.15 * abs(red_chi2 - 1.0)),
            "holdout_reduced_chi2": red_chi2,
            "holdout_ac_diag_mean": ac_diag,
        }
