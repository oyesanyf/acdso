//! PyO3 native extension module (`acdso._rust_core`) exposing Rayon-parallelized
//! Rust numerical, formal-verification, DP sampling, and contract kernels from
//! `acdso-core-rs` to Python.

// PyO3 #[pyfunction] macro can generate PyErr -> PyErr `.into()` conversions.
#![allow(clippy::useless_conversion)]
#![allow(clippy::too_many_arguments)]

use std::borrow::Cow;

use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use acdso_core_rs::contracts::{
    self as rs_contracts, ColumnConstraintSpec, ColumnDType, DTypeExpectation, TypedColumn,
    TypedColumnData, TypedTable,
};
use acdso_core_rs::formal as rs_formal;
use acdso_core_rs::metrics as rs_metrics;
use acdso_core_rs::pareto::{self as rs_pareto, CandidateMetrics};
use acdso_core_rs::physics as rs_physics;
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

fn dict_opt<'py, T>(d: &Bound<'py, PyDict>, key: &str) -> PyResult<Option<T>>
where
    for<'a> T: FromPyObject<'a, 'py>,
    for<'a> <T as FromPyObject<'a, 'py>>::Error: Into<PyErr>,
{
    match d.get_item(key)? {
        Some(v) if !v.is_none() => v.extract::<T>().map(Some).map_err(Into::into),
        _ => Ok(None),
    }
}

type PyTypedColumnInput<'py> = (String, String, Bound<'py, PyAny>, Option<Vec<bool>>);

fn parse_typed_table(columns: Vec<PyTypedColumnInput<'_>>) -> PyResult<TypedTable> {
    let mut parsed_cols = Vec::with_capacity(columns.len());
    for (name, dtype_str, values_any, valid_opt) in columns {
        let dtype = ColumnDType::parse_strict(&dtype_str).map_err(PyValueError::new_err)?;
        let data = match dtype {
            ColumnDType::Int64 => {
                let vals: Vec<i64> =
                    if let Ok(arr) = values_any.extract::<PyReadonlyArray1<'_, i64>>() {
                        array1_i64_cow(&arr).into_owned()
                    } else {
                        values_any.extract::<Vec<i64>>()?
                    };
                let valid = valid_opt.unwrap_or_else(|| vec![true; vals.len()]);
                TypedColumnData::Int64 {
                    values: vals,
                    valid,
                }
            }
            ColumnDType::DatetimeEpoch => {
                let vals: Vec<i64> =
                    if let Ok(arr) = values_any.extract::<PyReadonlyArray1<'_, i64>>() {
                        array1_i64_cow(&arr).into_owned()
                    } else {
                        values_any.extract::<Vec<i64>>()?
                    };
                let valid = valid_opt.unwrap_or_else(|| vec![true; vals.len()]);
                TypedColumnData::DatetimeEpoch {
                    values: vals,
                    valid,
                }
            }
            ColumnDType::Float64 => {
                let vals: Vec<f64> =
                    if let Ok(arr) = values_any.extract::<PyReadonlyArray1<'_, f64>>() {
                        array1_f64_cow(&arr).into_owned()
                    } else {
                        values_any.extract::<Vec<f64>>()?
                    };
                let valid = valid_opt.unwrap_or_else(|| vec![true; vals.len()]);
                TypedColumnData::Float64 {
                    values: vals,
                    valid,
                }
            }
            ColumnDType::Bool => {
                let vals: Vec<bool> =
                    if let Ok(arr) = values_any.extract::<PyReadonlyArray1<'_, bool>>() {
                        match arr.as_slice() {
                            Ok(s) => s.to_vec(),
                            Err(_) => arr.as_array().iter().copied().collect(),
                        }
                    } else {
                        values_any.extract::<Vec<bool>>()?
                    };
                let valid = valid_opt.unwrap_or_else(|| vec![true; vals.len()]);
                TypedColumnData::Bool {
                    values: vals,
                    valid,
                }
            }
            ColumnDType::Utf8 => {
                let raw_vals: Vec<Option<String>> = values_any.extract::<Vec<Option<String>>>()?;
                let n = raw_vals.len();
                let mut vals = Vec::with_capacity(n);
                let mut auto_valid = Vec::with_capacity(n);
                for opt_s in raw_vals {
                    match opt_s {
                        Some(s) => {
                            vals.push(s);
                            auto_valid.push(true);
                        }
                        None => {
                            vals.push(String::new());
                            auto_valid.push(false);
                        }
                    }
                }
                let valid = match valid_opt {
                    Some(mask) => {
                        if mask.len() != auto_valid.len() {
                            return Err(PyValueError::new_err(format!(
                                "Column '{name}' valid mask length ({}) != value length ({})",
                                mask.len(),
                                auto_valid.len()
                            )));
                        }
                        mask.into_iter()
                            .zip(auto_valid)
                            .map(|(m, a)| m && a)
                            .collect()
                    }
                    None => auto_valid,
                };
                TypedColumnData::Utf8 {
                    values: vals,
                    valid,
                }
            }
        };
        parsed_cols.push(TypedColumn { name, data });
    }
    TypedTable::try_new(parsed_cols).map_err(PyValueError::new_err)
}

fn parse_constraint_specs(specs: Vec<Bound<'_, PyDict>>) -> PyResult<Vec<ColumnConstraintSpec>> {
    let mut out = Vec::with_capacity(specs.len());
    for d in specs {
        let name: String = dict_opt(&d, "name")?
            .ok_or_else(|| PyValueError::new_err("Each column spec dict must include 'name'"))?;
        let dtype = match dict_opt::<String>(&d, "dtype")? {
            Some(s) => Some(DTypeExpectation::parse(&s).map_err(PyValueError::new_err)?),
            None => None,
        };
        let reference_values = match d.get_item("reference_values")? {
            Some(v) if !v.is_none() => {
                if let Ok(arr) = v.extract::<PyReadonlyArray1<'_, f64>>() {
                    Some(array1_f64_cow(&arr).into_owned())
                } else {
                    Some(v.extract::<Vec<f64>>()?)
                }
            }
            _ => None,
        };

        out.push(ColumnConstraintSpec {
            name,
            dtype,
            required: dict_opt::<bool>(&d, "required")?.unwrap_or(true),
            nullable: dict_opt::<bool>(&d, "nullable")?.unwrap_or(true),
            max_missing_ratio: dict_opt::<f64>(&d, "max_missing_ratio")?,
            allow_inf: dict_opt::<bool>(&d, "allow_inf")?.unwrap_or(false),
            min_value: dict_opt::<f64>(&d, "min_value")?,
            max_value: dict_opt::<f64>(&d, "max_value")?,
            allowed_values: dict_opt::<Vec<String>>(&d, "allowed_values")?,
            unique: dict_opt::<bool>(&d, "unique")?.unwrap_or(false),
            mean_range: dict_opt::<(f64, f64)>(&d, "mean_range")?,
            std_range: dict_opt::<(f64, f64)>(&d, "std_range")?,
            reference_values,
            ks_alpha: dict_opt::<f64>(&d, "ks_alpha")?,
            max_psi: dict_opt::<f64>(&d, "max_psi")?,
            max_js_divergence: dict_opt::<f64>(&d, "max_js_divergence")?,
            n_bins: dict_opt::<usize>(&d, "n_bins")?.unwrap_or(10),
        });
    }
    Ok(out)
}

/// Return diagnostic metadata about the native Rust extension.
#[pyfunction]
fn rust_backend_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);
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
    py.detach(|| rs_pareto::pareto_front_indices(&objectives, &directions))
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

    py.detach(|| rs_pareto::knee_point_index(&metrics, &pref))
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
    py.detach(|| rs_risk::compute_vif_numeric(&owned, n_rows, n_cols))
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
    py.detach(|| rs_risk::pearson_corr_pairs(&owned, n_rows, n_cols, threshold))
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
    py.detach(|| rs_metrics::concordance_index(&t, &s, &e))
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
    py.detach(|| rs_metrics::ndcg_at_k_grouped(&rel, &scr, codes.as_deref(), k))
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
    py.detach(|| rs_metrics::silhouette_score_euclidean(&owned, n_rows, n_cols, &lbl))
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
    py.detach(|| rs_metrics::davies_bouldin_score(&owned, n_rows, n_cols, &lbl))
        .map_err(PyValueError::new_err)
}

/// Constant-memory streaming CSV profiler for out-of-core scale.
#[pyfunction]
#[pyo3(signature = (path, buf_bytes=262144))]
fn stream_profile_csv(py: Python<'_>, path: &str, buf_bytes: usize) -> PyResult<Py<PyDict>> {
    let owned_path = path.to_string();
    let prof = py
        .detach(|| rs_stream::stream_profile_csv(&owned_path, buf_bytes))
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("path", prof.path)?;
    out.set_item("rows", prof.rows)?;
    out.set_item("cols", prof.cols)?;

    let cols_list = PyList::empty(py);
    for col in prof.columns {
        let d = PyDict::new(py);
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

// ---------------------------------------------------------------------------
// Formal Verification, DP Sampling & Data-Pipeline Contract Exports
// ---------------------------------------------------------------------------

/// Sample exact CKS20 Discrete Gaussian noise `N_Z(0, sigma^2)` with DP budget certificate.
#[pyfunction]
#[pyo3(signature = (count, sigma, sensitivity=1.0, delta=1e-5, rdp_alpha=None, seed=None))]
fn sample_discrete_gaussian(
    py: Python<'_>,
    count: usize,
    sigma: f64,
    sensitivity: f64,
    delta: f64,
    rdp_alpha: Option<f64>,
    seed: Option<u64>,
) -> PyResult<Py<PyDict>> {
    let res = py
        .detach(|| {
            rs_formal::sample_discrete_gaussian_certified(
                count,
                sigma,
                sensitivity,
                delta,
                rdp_alpha,
                seed,
            )
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("samples", res.samples)?;
    out.set_item("sigma", res.sigma)?;
    out.set_item("sensitivity", res.sensitivity)?;
    out.set_item("delta", res.delta)?;
    out.set_item("rdp_alpha", res.rdp_alpha)?;
    out.set_item("rdp_epsilon", res.rdp_epsilon)?;
    out.set_item("dp_epsilon", res.dp_epsilon)?;
    out.set_item("empirical_mean", res.empirical_mean)?;
    out.set_item("empirical_variance", res.empirical_variance)?;
    out.set_item("theoretical_variance_upper", res.theoretical_variance_upper)?;
    out.set_item("acceptance_rate", res.acceptance_rate)?;
    out.set_item("lean_theorem_ref", res.lean_theorem_ref)?;
    out.set_item("backend", res.backend)?;
    out.set_item("certificate_sha256", res.certificate_sha256)?;
    Ok(out.unbind())
}

/// Compute Rényi-DP optimal alpha* and `(eps, delta)`-DP budget for Discrete Gaussian noise.
#[pyfunction]
#[pyo3(signature = (sigma, sensitivity=1.0, delta=1e-5, rdp_alpha=None))]
fn compute_dp_privacy_budget(
    py: Python<'_>,
    sigma: f64,
    sensitivity: f64,
    delta: f64,
    rdp_alpha: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let res = py
        .detach(|| rs_formal::compute_dp_privacy_budget(sigma, sensitivity, delta, rdp_alpha))
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("sigma", res.sigma)?;
    out.set_item("sensitivity", res.sensitivity)?;
    out.set_item("delta", res.delta)?;
    out.set_item("rdp_alpha", res.rdp_alpha)?;
    out.set_item("rdp_epsilon", res.rdp_epsilon)?;
    out.set_item("dp_epsilon", res.dp_epsilon)?;
    out.set_item("theoretical_variance_upper", res.theoretical_variance_upper)?;
    out.set_item("lean_theorem_ref", res.lean_theorem_ref)?;
    out.set_item("backend", res.backend)?;
    out.set_item("certificate_sha256", res.certificate_sha256)?;
    Ok(out.unbind())
}

/// Evaluate SLT generalization gap, minimax rate, and Weyl stability certificate.
#[pyfunction]
#[pyo3(signature = (
    n_samples,
    n_features,
    hypothesis_complexity,
    empirical_risk,
    confidence_delta=0.05,
    value_range=1.0,
    min_singular_value=1.0,
    perturbation_frobenius=0.0
))]
fn compute_slt_certificate(
    py: Python<'_>,
    n_samples: usize,
    n_features: usize,
    hypothesis_complexity: f64,
    empirical_risk: f64,
    confidence_delta: f64,
    value_range: f64,
    min_singular_value: f64,
    perturbation_frobenius: f64,
) -> PyResult<Py<PyDict>> {
    let cert = py
        .detach(|| {
            rs_formal::compute_slt_certificate(
                n_samples,
                n_features,
                hypothesis_complexity,
                empirical_risk,
                confidence_delta,
                value_range,
                min_singular_value,
                perturbation_frobenius,
            )
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("n_samples", cert.n_samples)?;
    out.set_item("n_features", cert.n_features)?;
    out.set_item("hypothesis_complexity", cert.hypothesis_complexity)?;
    out.set_item("empirical_risk", cert.empirical_risk)?;
    out.set_item("confidence_delta", cert.confidence_delta)?;
    out.set_item("value_range", cert.value_range)?;
    out.set_item("generalization_gap_bound", cert.generalization_gap_bound)?;
    out.set_item("risk_upper_bound", cert.risk_upper_bound)?;
    out.set_item("minimax_rate_bound", cert.minimax_rate_bound)?;
    out.set_item("min_singular_value", cert.min_singular_value)?;
    out.set_item("perturbation_frobenius", cert.perturbation_frobenius)?;
    out.set_item(
        "perturbed_stability_margin",
        cert.perturbed_stability_margin,
    )?;
    out.set_item("matrix_stable", cert.matrix_stable)?;
    out.set_item("certified", cert.certified)?;
    out.set_item("lean_theorem_ref", cert.lean_theorem_ref)?;
    out.set_item("backend", cert.backend)?;
    out.set_item("certificate_sha256", cert.certificate_sha256)?;
    Ok(out.unbind())
}

/// Validate a 1D float64 array for NaN/Inf/bounds and compute Welford moments and quartiles.
#[pyfunction]
#[pyo3(signature = (values, min_value=None, max_value=None))]
fn validate_numeric_column(
    py: Python<'_>,
    values: PyReadonlyArray1<'_, f64>,
    min_value: Option<f64>,
    max_value: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let owned = array1_f64_cow(&values).into_owned();
    let s = py.detach(|| rs_contracts::validate_numeric_column_slice(&owned, min_value, max_value));

    let out = PyDict::new(py);
    out.set_item("total_count", s.total_count)?;
    out.set_item("finite_count", s.finite_count)?;
    out.set_item("nan_count", s.nan_count)?;
    out.set_item("inf_count", s.inf_count)?;
    out.set_item("out_of_range_count", s.out_of_range_count)?;
    out.set_item("mean", s.mean)?;
    out.set_item("std", s.std)?;
    out.set_item("min", s.min)?;
    out.set_item("max", s.max)?;
    out.set_item("q25", s.q25)?;
    out.set_item("median", s.median)?;
    out.set_item("q75", s.q75)?;
    Ok(out.unbind())
}

/// Validate a typed columnar table against contract specs via Rayon-parallelized Rust kernels.
#[pyfunction]
#[pyo3(signature = (columns, specs, allow_extra=true, strict_order=false))]
fn validate_typed_table_schema(
    py: Python<'_>,
    columns: Vec<PyTypedColumnInput<'_>>,
    specs: Vec<Bound<'_, PyDict>>,
    allow_extra: bool,
    strict_order: bool,
) -> PyResult<Py<PyDict>> {
    let table = parse_typed_table(columns)?;
    let parsed_specs = parse_constraint_specs(specs)?;

    let report = py
        .detach(|| table.validate_and_project(&parsed_specs, allow_extra, strict_order))
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("passed", report.passed)?;
    out.set_item("n_rows", report.n_rows)?;
    out.set_item("n_cols", report.n_cols)?;

    let viols = PyList::empty(py);
    for v in report.violations {
        let vd = PyDict::new(py);
        vd.set_item("column", v.column)?;
        vd.set_item("rule", v.rule)?;
        vd.set_item("message", v.message)?;
        vd.set_item("count", v.count)?;
        viols.append(vd)?;
    }
    out.set_item("violations", viols)?;
    out.set_item("projected_columns", report.projected_columns)?;
    Ok(out.unbind())
}

/// Project typed numeric/bool/datetime columns into a flat row-major finite `f64` matrix.
#[pyfunction]
fn execute_typed_numeric_projection(
    py: Python<'_>,
    columns: Vec<PyTypedColumnInput<'_>>,
    feature_columns: Vec<String>,
) -> PyResult<(Vec<f64>, usize, usize, Vec<String>)> {
    let table = parse_typed_table(columns)?;
    let cols_out = feature_columns.clone();
    let (flat, n_rows, n_cols) = py
        .detach(|| table.to_f64_row_major(&feature_columns))
        .map_err(PyValueError::new_err)?;
    Ok((flat, n_rows, n_cols, cols_out))
}

/// Two-sample Kolmogorov-Smirnov test returning `(d_stat, p_value)`.
#[pyfunction]
fn ks_two_sample(
    py: Python<'_>,
    sample_a: PyReadonlyArray1<'_, f64>,
    sample_b: PyReadonlyArray1<'_, f64>,
) -> PyResult<(f64, f64)> {
    let a = array1_f64_cow(&sample_a).into_owned();
    let b = array1_f64_cow(&sample_b).into_owned();
    py.detach(|| rs_contracts::ks_two_sample_statistic(&a, &b))
        .map_err(PyValueError::new_err)
}

/// Quantile-binned Population Stability Index (PSI) and Jensen-Shannon divergence.
#[pyfunction]
#[pyo3(signature = (reference, current, n_bins=10))]
fn distribution_drift_metrics(
    py: Python<'_>,
    reference: PyReadonlyArray1<'_, f64>,
    current: PyReadonlyArray1<'_, f64>,
    n_bins: usize,
) -> PyResult<Py<PyDict>> {
    let r = array1_f64_cow(&reference).into_owned();
    let c = array1_f64_cow(&current).into_owned();
    let (psi, js, bins_used) = py
        .detach(|| rs_contracts::psi_and_js_divergence(&r, &c, n_bins))
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    out.set_item("psi", psi)?;
    out.set_item("js_divergence", js)?;
    out.set_item("n_bins", bins_used)?;
    Ok(out.unbind())
}

/// Symplectic 1D harmonic oscillator integrator (Velocity Verlet or 4th-order Yoshida).
#[pyfunction]
#[pyo3(signature = (q0, p0, omega, dt, steps, method="yoshida4"))]
fn symplectic_integrate_harmonic(
    py: Python<'_>,
    q0: f64,
    p0: f64,
    omega: f64,
    dt: f64,
    steps: usize,
    method: &str,
) -> PyResult<Py<PyDict>> {
    let m = method.to_string();
    let traj = py
        .detach(|| rs_physics::symplectic_integrate_harmonic(q0, p0, omega, dt, steps, &m))
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("times", traj.times)?;
    out.set_item("q", traj.q)?;
    out.set_item("p", traj.p)?;
    out.set_item("energy", traj.energy)?;
    out.set_item("initial_energy", traj.initial_energy)?;
    out.set_item("max_abs_energy_drift", traj.max_abs_energy_drift)?;
    out.set_item("max_rel_energy_drift", traj.max_rel_energy_drift)?;
    Ok(out.unbind())
}

/// Symplectic 2D gravitational Kepler orbit integrator (Velocity Verlet or 4th-order Yoshida).
#[pyfunction]
#[pyo3(signature = (qx0, qy0, px0, py0, mu, dt, steps, method="yoshida4"))]
fn symplectic_integrate_kepler(
    py: Python<'_>,
    qx0: f64,
    qy0: f64,
    px0: f64,
    py0: f64,
    mu: f64,
    dt: f64,
    steps: usize,
    method: &str,
) -> PyResult<Py<PyDict>> {
    let m = method.to_string();
    let traj = py
        .detach(|| rs_physics::symplectic_integrate_kepler(qx0, qy0, px0, py0, mu, dt, steps, &m))
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("times", traj.times)?;
    out.set_item("qx", traj.qx)?;
    out.set_item("qy", traj.qy)?;
    out.set_item("px", traj.px)?;
    out.set_item("py", traj.py)?;
    out.set_item("energy", traj.energy)?;
    out.set_item("angular_momentum", traj.angular_momentum)?;
    out.set_item("initial_energy", traj.initial_energy)?;
    out.set_item("initial_angular_momentum", traj.initial_angular_momentum)?;
    out.set_item("max_rel_energy_drift", traj.max_rel_energy_drift)?;
    out.set_item("max_abs_ang_mom_drift", traj.max_abs_ang_mom_drift)?;
    Ok(out.unbind())
}

/// Rayon-parallel batch postfix (RPN) symbolic expression evaluator.
#[pyfunction]
fn eval_rpn_batch(
    py: Python<'_>,
    data: PyReadonlyArray2<'_, f64>,
    programs: Vec<Vec<(u8, f64)>>,
) -> PyResult<Vec<Vec<f64>>> {
    let (buf, n_rows, n_cols) = array2_f64_row_major(&data);
    let owned = buf.into_owned();
    py.detach(|| rs_physics::eval_rpn_batch(&owned, n_rows, n_cols, &programs))
        .map_err(PyValueError::new_err)
}

/// Heteroscedastic weighted chi-squared, reduced chi-squared, weighted MSE, and weighted R^2.
#[pyfunction]
#[pyo3(signature = (y_true, y_pred, y_err, n_params=1))]
fn weighted_chi2_stats(
    py: Python<'_>,
    y_true: PyReadonlyArray1<'_, f64>,
    y_pred: PyReadonlyArray1<'_, f64>,
    y_err: PyReadonlyArray1<'_, f64>,
    n_params: usize,
) -> PyResult<Py<PyDict>> {
    let yt = array1_f64_cow(&y_true).into_owned();
    let yp = array1_f64_cow(&y_pred).into_owned();
    let ye = array1_f64_cow(&y_err).into_owned();
    let st = py
        .detach(|| rs_physics::weighted_chi2_stats(&yt, &yp, &ye, n_params))
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("chi2", st.chi2)?;
    out.set_item("dof", st.dof)?;
    out.set_item("reduced_chi2", st.reduced_chi2)?;
    out.set_item("weighted_mse", st.weighted_mse)?;
    out.set_item("weighted_r2", st.weighted_r2)?;
    out.set_item("n_valid", st.n_valid)?;
    Ok(out.unbind())
}

/// Exact 6-objective fixed-point integer Pareto dominance matching Lean 4 `Autoresearch.lean`.
#[pyfunction]
fn autoresearch_dominates_fp(a: Vec<i64>, b: Vec<i64>) -> PyResult<bool> {
    if a.len() != 6 || b.len() != 6 {
        return Err(PyValueError::new_err(
            "autoresearch_dominates_fp requires 6-element fixed-point vectors",
        ));
    }
    let aa: [i64; 6] = [a[0], a[1], a[2], a[3], a[4], a[5]];
    let bb: [i64; 6] = [b[0], b[1], b[2], b[3], b[4], b[5]];
    Ok(rs_pareto::autoresearch_dominates_fp(&aa, &bb))
}

/// Exact 6-objective fixed-point non-dominated frontier indices (Rayon-parallelized).
#[pyfunction]
fn autoresearch_frontier_indices_fp(py: Python<'_>, points: Vec<Vec<i64>>) -> PyResult<Vec<usize>> {
    let mut fixed = Vec::with_capacity(points.len());
    for pt in points {
        if pt.len() != 6 {
            return Err(PyValueError::new_err(
                "Each fixed-point vector in autoresearch_frontier_indices_fp must have length 6",
            ));
        }
        fixed.push([pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]]);
    }
    Ok(py.detach(|| rs_pareto::autoresearch_frontier_indices_fp(&fixed)))
}

#[pymodule]
fn _rust_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rust_backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(pareto_front_indices, m)?)?;
    m.add_function(wrap_pyfunction!(autoresearch_dominates_fp, m)?)?;
    m.add_function(wrap_pyfunction!(autoresearch_frontier_indices_fp, m)?)?;
    m.add_function(wrap_pyfunction!(knee_point_index, m)?)?;
    m.add_function(wrap_pyfunction!(compute_vif_numeric, m)?)?;
    m.add_function(wrap_pyfunction!(pearson_corr_pairs, m)?)?;
    m.add_function(wrap_pyfunction!(concordance_index, m)?)?;
    m.add_function(wrap_pyfunction!(ndcg_at_k, m)?)?;
    m.add_function(wrap_pyfunction!(silhouette_score, m)?)?;
    m.add_function(wrap_pyfunction!(davies_bouldin_score, m)?)?;
    m.add_function(wrap_pyfunction!(stream_profile_csv, m)?)?;
    m.add_function(wrap_pyfunction!(sample_discrete_gaussian, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dp_privacy_budget, m)?)?;
    m.add_function(wrap_pyfunction!(compute_slt_certificate, m)?)?;
    m.add_function(wrap_pyfunction!(validate_numeric_column, m)?)?;
    m.add_function(wrap_pyfunction!(validate_typed_table_schema, m)?)?;
    m.add_function(wrap_pyfunction!(execute_typed_numeric_projection, m)?)?;
    m.add_function(wrap_pyfunction!(ks_two_sample, m)?)?;
    m.add_function(wrap_pyfunction!(distribution_drift_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(symplectic_integrate_harmonic, m)?)?;
    m.add_function(wrap_pyfunction!(symplectic_integrate_kepler, m)?)?;
    m.add_function(wrap_pyfunction!(eval_rpn_batch, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_chi2_stats, m)?)?;
    Ok(())
}
