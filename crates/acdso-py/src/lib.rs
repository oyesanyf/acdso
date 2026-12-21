//! PyO3 native extension module (`acdso._rust_core`) exposing Rayon-parallelized
//! Rust numerical & streaming kernels from `acdso-core-rs` to Python.

// PyO3 0.22 #[pyfunction] macro generates PyErr -> PyErr `.into()` conversions.
#![allow(clippy::useless_conversion)]

use std::borrow::Cow;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use acdso_core_rs::metrics as rs_metrics;
use acdso_core_rs::pareto::{self as rs_pareto, CandidateMetrics};
use acdso_core_rs::risk as rs_risk;
use acdso_core_rs::stream as rs_stream;

fn array1_f64_cow<'a>(arr: &'a PyReadonlyArray1<'a, f64>) -> Cow<'a, [f64]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn array1_i64_cow<'a>(arr: &'a PyReadonlyArray1<'a, i64>) -> Cow<'a, [i64]> {
    match arr.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(arr.as_array().iter().copied().collect()),
    }
}

fn array2_f64_row_major<'a>(arr: &'a PyReadonlyArray2<'a, f64>) -> (Cow<'a, [f64]>, usize, usize) {
    let shape = arr.shape();
    let n_rows = shape[0];
    let n_cols = shape[1];
    match arr.as_slice() {
        Ok(s) => (Cow::Borrowed(s), n_rows, n_cols),
        Err(_) => {
            let view = arr.as_array();
            let mut out = Vec::with_capacity(n_rows * n_cols);
            for r in 0..n_rows {
                for c in 0..n_cols {
                    out.push(view[[r, c]]);
                }
            }
            (Cow::Owned(out), n_rows, n_cols)
        }
    }
}

/// Return diagnostic metadata about the native Rust extension.
#[pyfunction]
fn rust_backend_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new_bound(py);
    info.set_item("engine", "acdso-core-rs")?;
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("rayon_threads", rayon::current_num_threads())?;
    info.set_item("available", true)?;
    Ok(info.unbind())
}

/// Return non-dominated indices matching `acdso.pareto.pareto_front`.
#[pyfunction]
fn pareto_front_indices(
    py: Python<'_>,
    objectives: Vec<Vec<f64>>,
    directions: Vec<bool>,
) -> Vec<usize> {
    py.allow_threads(|| rs_pareto::pareto_front_indices(&objectives, &directions))
}

/// Return selected knee-point index matching `acdso.pareto.knee_point_selection`.
///
/// Each element of `candidates` is `(name, metric, train_time_s, peak_mem_mb,
/// latency_ms_per_row, risk_penalty, robustness_drop)`.
#[pyfunction]
#[pyo3(signature = (candidates, preference="balanced"))]
fn knee_point_index(
    py: Python<'_>,
    candidates: Vec<(String, f64, f64, f64, f64, f64, f64)>,
    preference: &str,
) -> PyResult<usize> {
    let pref = preference.to_string();
    let metrics: Vec<CandidateMetrics> = candidates
        .into_iter()
        .map(
            |(
                name,
                metric,
                train_time_s,
                peak_mem_mb,
                latency_ms_per_row,
                risk_penalty,
                robustness_drop,
            )| CandidateMetrics {
                name,
                metric,
                train_time_s,
                peak_mem_mb,
                latency_ms_per_row,
                risk_penalty,
                robustness_drop,
            },
        )
        .collect();

    py.allow_threads(|| rs_pareto::knee_point_index(&metrics, &pref))
        .map_err(PyValueError::new_err)
}

/// Rayon-parallelized VIF calculation matching `acdso.risk._vif_numeric`.
///
/// Returns `(vif_max, vifs_for_kept_cols, high_vif_col_indices)`.
#[pyfunction]
fn compute_vif_numeric(
    py: Python<'_>,
    data: PyReadonlyArray2<'_, f64>,
) -> (f64, Vec<f64>, Vec<usize>) {
    let (buf, n_rows, n_cols) = array2_f64_row_major(&data);
    let owned = buf.into_owned();
    py.allow_threads(|| rs_risk::compute_vif_numeric(&owned, n_rows, n_cols))
}

/// Rayon-parallelized pairwise Pearson correlation filter (`|r| >= threshold`).
#[pyfunction]
#[pyo3(signature = (data, threshold=0.8))]
fn pearson_corr_pairs(
    py: Python<'_>,
    data: PyReadonlyArray2<'_, f64>,
    threshold: f64,
) -> Vec<(usize, usize, f64)> {
    let (buf, n_rows, n_cols) = array2_f64_row_major(&data);
    let owned = buf.into_owned();
    py.allow_threads(|| rs_risk::pearson_corr_pairs(&owned, n_rows, n_cols, threshold))
}

/// O(n log n) Harrell's concordance index matching `acdso.survival.concordance_index`.
#[pyfunction]
fn concordance_index(
    py: Python<'_>,
    event_times: PyReadonlyArray1<'_, f64>,
    predicted_scores: PyReadonlyArray1<'_, f64>,
    event_observed: PyReadonlyArray1<'_, i64>,
) -> f64 {
    let t = array1_f64_cow(&event_times).into_owned();
    let s = array1_f64_cow(&predicted_scores).into_owned();
    let e = array1_i64_cow(&event_observed).into_owned();
    py.allow_threads(|| rs_metrics::concordance_index(&t, &s, &e))
}

/// Rayon-parallelized tie-aware grouped NDCG@k matching `acdso.ranking.ndcg_at_k`.
#[pyfunction]
#[pyo3(signature = (y_true, y_score, group_codes=None, k=None))]
fn ndcg_at_k(
    py: Python<'_>,
    y_true: PyReadonlyArray1<'_, f64>,
    y_score: PyReadonlyArray1<'_, f64>,
    group_codes: Option<PyReadonlyArray1<'_, i64>>,
    k: Option<usize>,
) -> f64 {
    let rel = array1_f64_cow(&y_true).into_owned();
    let scr = array1_f64_cow(&y_score).into_owned();
    let codes = group_codes.map(|g| array1_i64_cow(&g).into_owned());
    py.allow_threads(|| rs_metrics::ndcg_at_k_grouped(&rel, &scr, codes.as_deref(), k))
}

/// Rayon-parallelized Euclidean Silhouette score.
#[pyfunction]
fn silhouette_score(
    py: Python<'_>,
    data: PyReadonlyArray2<'_, f64>,
    labels: PyReadonlyArray1<'_, i64>,
) -> PyResult<f64> {
    let (buf, n_rows, n_cols) = array2_f64_row_major(&data);
    let owned = buf.into_owned();
    let lbl = array1_i64_cow(&labels).into_owned();
    py.allow_threads(|| rs_metrics::silhouette_score_euclidean(&owned, n_rows, n_cols, &lbl))
        .map_err(PyValueError::new_err)
}

/// Rayon-parallelized Davies-Bouldin clustering score.
#[pyfunction]
fn davies_bouldin_score(
    py: Python<'_>,
    data: PyReadonlyArray2<'_, f64>,
    labels: PyReadonlyArray1<'_, i64>,
) -> PyResult<f64> {
    let (buf, n_rows, n_cols) = array2_f64_row_major(&data);
    let owned = buf.into_owned();
    let lbl = array1_i64_cow(&labels).into_owned();
    py.allow_threads(|| rs_metrics::davies_bouldin_score(&owned, n_rows, n_cols, &lbl))
        .map_err(PyValueError::new_err)
}

/// Constant-memory streaming CSV profiler for out-of-core scale.
#[pyfunction]
#[pyo3(signature = (path, buf_bytes=262144))]
fn stream_profile_csv(py: Python<'_>, path: &str, buf_bytes: usize) -> PyResult<Py<PyDict>> {
    let owned_path = path.to_string();
    let prof = py
        .allow_threads(|| rs_stream::stream_profile_csv(&owned_path, buf_bytes))
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new_bound(py);
    out.set_item("path", prof.path)?;
    out.set_item("rows", prof.rows)?;
    out.set_item("cols", prof.cols)?;

    let cols_list = PyList::empty_bound(py);
    for col in prof.columns {
        let d = PyDict::new_bound(py);
        d.set_item("name", col.name)?;
        d.set_item("total_count", col.total_count)?;
        d.set_item("missing_count", col.missing_count)?;
        d.set_item("numeric_count", col.numeric_count)?;
        d.set_item("inferred_numeric", col.inferred_numeric)?;
        d.set_item("mean", col.mean)?;
        d.set_item("std", col.std)?;
        d.set_item("min", col.min)?;
        d.set_item("max", col.max)?;
        d.set_item("n_unique_approx", col.n_unique_approx)?;
        d.set_item("unique_capped", col.unique_capped)?;
        cols_list.append(d)?;
    }
    out.set_item("columns", cols_list)?;
    Ok(out.unbind())
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rust_backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(pareto_front_indices, m)?)?;
    m.add_function(wrap_pyfunction!(knee_point_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_vif_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(pearson_corr_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(concordance_index, m)?)?;
    m.add_function(wrap_pyfunction!(ndcg_at_k, m)?)?;
    m.add_function(wrap_pyfunction!(silhouette_score, m)?)?;
    m.add_function(wrap_pyfunction!(davies_bouldin_score, m)?)?;
    m.add_function(wrap_pyfunction!(stream_profile_csv, m)?)?;
    Ok(())
}
