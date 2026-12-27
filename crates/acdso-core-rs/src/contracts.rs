//! Pure-Rust Rayon-parallelized typed columnar contracts, schema validation,
//! deterministic numeric projection, and statistical drift kernels.
//!
//! 100% pure Rust with zero `unsafe` blocks.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Compile-Time Typed Columnar Schema & Table
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ColumnDType {
    Int64,
    Float64,
    Bool,
    Utf8,
    DatetimeEpoch,
}

impl ColumnDType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Int64 => "int64",
            Self::Float64 => "float64",
            Self::Bool => "bool",
            Self::Utf8 => "utf8",
            Self::DatetimeEpoch => "datetime_epoch",
        }
    }

    pub fn parse_strict(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "int" | "int64" | "i64" => Ok(Self::Int64),
            "float" | "float64" | "f64" => Ok(Self::Float64),
            "bool" | "boolean" => Ok(Self::Bool),
            "string" | "str" | "utf8" | "categorical" => Ok(Self::Utf8),
            "datetime" | "datetime_epoch" | "timestamp" => Ok(Self::DatetimeEpoch),
            other => Err(format!("Unsupported ColumnDType '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DTypeExpectation {
    Any,
    Numeric,
    Exact(ColumnDType),
}

impl DTypeExpectation {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "any" => Ok(Self::Any),
            "numeric" | "number" => Ok(Self::Numeric),
            other => Ok(Self::Exact(ColumnDType::parse_strict(other)?)),
        }
    }

    pub fn matches(&self, actual: ColumnDType) -> bool {
        match self {
            Self::Any => true,
            Self::Numeric => matches!(actual, ColumnDType::Int64 | ColumnDType::Float64),
            Self::Exact(expected) => actual == *expected,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub enum TypedColumnData {
    Int64 {
        values: Vec<i64>,
        valid: Vec<bool>,
    },
    Float64 {
        values: Vec<f64>,
        valid: Vec<bool>,
    },
    Bool {
        values: Vec<bool>,
        valid: Vec<bool>,
    },
    Utf8 {
        values: Vec<String>,
        valid: Vec<bool>,
    },
    DatetimeEpoch {
        values: Vec<i64>,
        valid: Vec<bool>,
    },
}

impl TypedColumnData {
    pub fn dtype(&self) -> ColumnDType {
        match self {
            Self::Int64 { .. } => ColumnDType::Int64,
            Self::Float64 { .. } => ColumnDType::Float64,
            Self::Bool { .. } => ColumnDType::Bool,
            Self::Utf8 { .. } => ColumnDType::Utf8,
            Self::DatetimeEpoch { .. } => ColumnDType::DatetimeEpoch,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Int64 { values, .. } => values.len(),
            Self::Float64 { values, .. } => values.len(),
            Self::Bool { values, .. } => values.len(),
            Self::Utf8 { values, .. } => values.len(),
            Self::DatetimeEpoch { values, .. } => values.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn valid_len(&self) -> usize {
        match self {
            Self::Int64 { valid, .. }
            | Self::Float64 { valid, .. }
            | Self::Bool { valid, .. }
            | Self::Utf8 { valid, .. }
            | Self::DatetimeEpoch { valid, .. } => valid.len(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TypedColumn {
    pub name: String,
    pub data: TypedColumnData,
}

#[derive(Debug, Clone, Serialize)]
pub struct ColumnConstraintSpec {
    pub name: String,
    pub dtype: Option<DTypeExpectation>,
    pub required: bool,
    pub nullable: bool,
    pub max_missing_ratio: Option<f64>,
    pub allow_inf: bool,
    pub min_value: Option<f64>,
    pub max_value: Option<f64>,
    pub allowed_values: Option<Vec<String>>,
    pub unique: bool,
    pub mean_range: Option<(f64, f64)>,
    pub std_range: Option<(f64, f64)>,
    pub reference_values: Option<Vec<f64>>,
    pub ks_alpha: Option<f64>,
    pub max_psi: Option<f64>,
    pub max_js_divergence: Option<f64>,
    pub n_bins: usize,
}

impl Default for ColumnConstraintSpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            dtype: None,
            required: true,
            nullable: true,
            max_missing_ratio: None,
            allow_inf: false,
            min_value: None,
            max_value: None,
            allowed_values: None,
            unique: false,
            mean_range: None,
            std_range: None,
            reference_values: None,
            ks_alpha: None,
            max_psi: None,
            max_js_divergence: None,
            n_bins: 10,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ContractViolationRecord {
    pub column: String,
    pub rule: String,
    pub message: String,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct TypedTableValidationReport {
    pub passed: bool,
    pub n_rows: usize,
    pub n_cols: usize,
    pub violations: Vec<ContractViolationRecord>,
    pub projected_columns: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TypedTable {
    columns: Vec<TypedColumn>,
    n_rows: usize,
}

impl TypedTable {
    /// Construct a `TypedTable`, enforcing uniform row counts and unique column names.
    pub fn try_new(columns: Vec<TypedColumn>) -> Result<Self, String> {
        let mut seen = HashSet::with_capacity(columns.len());
        let mut expected_rows: Option<usize> = None;

        for col in &columns {
            if col.name.is_empty() {
                return Err("Column name cannot be empty".to_string());
            }
            if !seen.insert(col.name.as_str()) {
                return Err(format!("Duplicate column name '{}'", col.name));
            }
            let len = col.data.len();
            let vlen = col.data.valid_len();
            if len != vlen {
                return Err(format!(
                    "Column '{}' value length ({len}) != valid mask length ({vlen})",
                    col.name
                ));
            }
            match expected_rows {
                None => expected_rows = Some(len),
                Some(r) if r != len => {
                    return Err(format!(
                        "Column '{}' row count ({len}) != table row count ({r})",
                        col.name
                    ));
                }
                _ => {}
            }
        }

        Ok(Self {
            n_rows: expected_rows.unwrap_or(0),
            columns,
        })
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub fn n_cols(&self) -> usize {
        self.columns.len()
    }

    pub fn columns(&self) -> &[TypedColumn] {
        &self.columns
    }

    pub fn column(&self, name: &str) -> Option<&TypedColumn> {
        self.columns.iter().find(|c| c.name == name)
    }

    /// Validate schema and column constraints in parallel via Rayon and compute projected columns.
    pub fn validate_and_project(
        &self,
        specs: &[ColumnConstraintSpec],
        allow_extra: bool,
        strict_order: bool,
    ) -> Result<TypedTableValidationReport, String> {
        let mut col_map: HashMap<&str, usize> = HashMap::with_capacity(self.columns.len());
        for (idx, col) in self.columns.iter().enumerate() {
            col_map.insert(col.name.as_str(), idx);
        }

        let mut spec_map: HashMap<&str, &ColumnConstraintSpec> =
            HashMap::with_capacity(specs.len());
        for spec in specs {
            if spec_map.insert(spec.name.as_str(), spec).is_some() {
                return Err(format!(
                    "Duplicate constraint spec for column '{}'",
                    spec.name
                ));
            }
        }

        let mut violations = Vec::new();

        // 1. Missing required columns
        for spec in specs {
            if spec.required && !col_map.contains_key(spec.name.as_str()) {
                violations.push(ContractViolationRecord {
                    column: spec.name.clone(),
                    rule: "missing_column".to_string(),
                    message: format!("Required column '{}' is missing from table", spec.name),
                    count: 1,
                });
            }
        }

        // 2. Extra columns when disallowed
        if !allow_extra {
            for col in &self.columns {
                if !spec_map.contains_key(col.name.as_str()) {
                    violations.push(ContractViolationRecord {
                        column: col.name.clone(),
                        rule: "extra_column".to_string(),
                        message: format!("Unexpected extra column '{}' is not in schema", col.name),
                        count: 1,
                    });
                }
            }
        }

        // 3. Strict column ordering when requested
        if strict_order {
            let expected_present: Vec<&str> = specs
                .iter()
                .filter(|s| col_map.contains_key(s.name.as_str()))
                .map(|s| s.name.as_str())
                .collect();
            let actual_present: Vec<&str> = self
                .columns
                .iter()
                .filter(|c| spec_map.contains_key(c.name.as_str()))
                .map(|c| c.name.as_str())
                .collect();
            if expected_present != actual_present {
                violations.push(ContractViolationRecord {
                    column: "__table__".to_string(),
                    rule: "column_order".to_string(),
                    message: format!(
                        "Column order mismatch: expected {:?}, got {:?}",
                        expected_present, actual_present
                    ),
                    count: 1,
                });
            }
        }

        // 4. Parallel per-column constraint validation
        let col_violations: Vec<Vec<ContractViolationRecord>> = specs
            .par_iter()
            .filter_map(|spec| {
                col_map
                    .get(spec.name.as_str())
                    .map(|&idx| (spec, &self.columns[idx]))
            })
            .map(|(spec, col)| validate_column_against_spec(col, spec, self.n_rows))
            .collect();

        for mut cv in col_violations {
            violations.append(&mut cv);
        }

        // Build deterministic projected column list
        let mut projected_columns = Vec::with_capacity(self.columns.len());
        let mut used = HashSet::with_capacity(self.columns.len());
        for spec in specs {
            if col_map.contains_key(spec.name.as_str()) && used.insert(spec.name.as_str()) {
                projected_columns.push(spec.name.clone());
            }
        }
        if allow_extra {
            for col in &self.columns {
                if used.insert(col.name.as_str()) {
                    projected_columns.push(col.name.clone());
                }
            }
        }

        let passed = violations.is_empty();
        Ok(TypedTableValidationReport {
            passed,
            n_rows: self.n_rows,
            n_cols: self.columns.len(),
            violations,
            projected_columns,
        })
    }

    /// Project `feature_cols` into a flat row-major finite `f64` buffer `(flat, n_rows, n_cols)`.
    ///
    /// Rejects unknown columns, `Utf8` columns, null entries, and non-finite `f64` values.
    pub fn to_f64_row_major(
        &self,
        feature_cols: &[String],
    ) -> Result<(Vec<f64>, usize, usize), String> {
        if feature_cols.is_empty() {
            return Err("feature_cols must not be empty".to_string());
        }
        let mut selected: Vec<&TypedColumn> = Vec::with_capacity(feature_cols.len());
        for name in feature_cols {
            let col = self
                .column(name)
                .ok_or_else(|| format!("Projection column '{name}' not found in TypedTable"))?;
            if col.data.dtype() == ColumnDType::Utf8 {
                return Err(format!(
                    "Cannot project Utf8 column '{name}' into finite f64 matrix"
                ));
            }
            selected.push(col);
        }

        let n_rows = self.n_rows;
        let n_cols = selected.len();

        // Pre-validate nulls / non-finite entries in parallel across selected columns.
        selected.par_iter().try_for_each(|col| match &col.data {
            TypedColumnData::Int64 { valid, .. } | TypedColumnData::DatetimeEpoch { valid, .. } => {
                if let Some(r) = valid.iter().position(|&v| !v) {
                    Err(format!(
                        "Null value at row {r} in column '{}' during numeric projection",
                        col.name
                    ))
                } else {
                    Ok(())
                }
            }
            TypedColumnData::Bool { valid, .. } => {
                if let Some(r) = valid.iter().position(|&v| !v) {
                    Err(format!(
                        "Null value at row {r} in column '{}' during numeric projection",
                        col.name
                    ))
                } else {
                    Ok(())
                }
            }
            TypedColumnData::Float64 { values, valid } => {
                for (r, (&val, &ok)) in values.iter().zip(valid.iter()).enumerate() {
                    if !ok {
                        return Err(format!(
                            "Null value at row {r} in column '{}' during numeric projection",
                            col.name
                        ));
                    }
                    if !val.is_finite() {
                        return Err(format!(
                            "Non-finite value at row {r} in column '{}' during numeric projection",
                            col.name
                        ));
                    }
                }
                Ok(())
            }
            TypedColumnData::Utf8 { .. } => Err(format!(
                "Cannot project Utf8 column '{}' into finite f64 matrix",
                col.name
            )),
        })?;

        let mut flat = vec![0.0_f64; n_rows * n_cols];
        if n_rows >= 4096 {
            let chunk_rows = 1024;
            flat.par_chunks_mut(chunk_rows * n_cols)
                .enumerate()
                .for_each(|(blk_idx, slice)| {
                    let row_start = blk_idx * chunk_rows;
                    let rows_in_blk = slice.len() / n_cols;
                    for local_r in 0..rows_in_blk {
                        let r = row_start + local_r;
                        let dst = &mut slice[local_r * n_cols..(local_r + 1) * n_cols];
                        for (c, col) in selected.iter().enumerate() {
                            dst[c] = extract_f64_unchecked(&col.data, r);
                        }
                    }
                });
        } else {
            for r in 0..n_rows {
                let dst = &mut flat[r * n_cols..(r + 1) * n_cols];
                for (c, col) in selected.iter().enumerate() {
                    dst[c] = extract_f64_unchecked(&col.data, r);
                }
            }
        }

        Ok((flat, n_rows, n_cols))
    }
}

#[inline]
fn extract_f64_unchecked(data: &TypedColumnData, row: usize) -> f64 {
    match data {
        TypedColumnData::Int64 { values, .. } | TypedColumnData::DatetimeEpoch { values, .. } => {
            values[row] as f64
        }
        TypedColumnData::Float64 { values, .. } => values[row],
        TypedColumnData::Bool { values, .. } => {
            if values[row] {
                1.0
            } else {
                0.0
            }
        }
        TypedColumnData::Utf8 { .. } => 0.0,
    }
}

fn validate_column_against_spec(
    col: &TypedColumn,
    spec: &ColumnConstraintSpec,
    n_rows: usize,
) -> Vec<ContractViolationRecord> {
    let mut violations = Vec::new();
    let actual_dtype = col.data.dtype();

    if let Some(expected) = spec.dtype {
        if !expected.matches(actual_dtype) {
            violations.push(ContractViolationRecord {
                column: col.name.clone(),
                rule: "dtype".to_string(),
                message: format!(
                    "Column '{}' expected dtype {:?}, got {}",
                    col.name,
                    expected,
                    actual_dtype.as_str()
                ),
                count: 1,
            });
        }
    }

    // Count missing (null or NaN for Float64) and Inf
    let (missing_count, inf_count, finite_numeric) = match &col.data {
        TypedColumnData::Float64 { values, valid } => {
            let mut missing = 0_usize;
            let mut infs = 0_usize;
            let mut fin = Vec::with_capacity(values.len());
            for (&val, &ok) in values.iter().zip(valid.iter()) {
                if !ok || val.is_nan() {
                    missing += 1;
                } else if val.is_infinite() {
                    infs += 1;
                } else {
                    fin.push(val);
                }
            }
            (missing, infs, Some(fin))
        }
        TypedColumnData::Int64 { values, valid } => {
            let mut missing = 0_usize;
            let mut fin = Vec::with_capacity(values.len());
            for (&val, &ok) in values.iter().zip(valid.iter()) {
                if !ok {
                    missing += 1;
                } else {
                    fin.push(val as f64);
                }
            }
            (missing, 0, Some(fin))
        }
        TypedColumnData::DatetimeEpoch { values, valid } => {
            let mut missing = 0_usize;
            let mut fin = Vec::with_capacity(values.len());
            for (&val, &ok) in values.iter().zip(valid.iter()) {
                if !ok {
                    missing += 1;
                } else {
                    fin.push(val as f64);
                }
            }
            (missing, 0, Some(fin))
        }
        TypedColumnData::Bool { valid, .. } | TypedColumnData::Utf8 { valid, .. } => {
            let missing = valid.iter().filter(|&&ok| !ok).count();
            (missing, 0, None)
        }
    };

    if !spec.nullable && missing_count > 0 {
        violations.push(ContractViolationRecord {
            column: col.name.clone(),
            rule: "nullable".to_string(),
            message: format!(
                "Non-nullable column '{}' contains {missing_count} missing values",
                col.name
            ),
            count: missing_count,
        });
    }

    if let Some(max_ratio) = spec.max_missing_ratio {
        let ratio = if n_rows == 0 {
            0.0
        } else {
            (missing_count as f64) / (n_rows as f64)
        };
        if ratio > max_ratio {
            violations.push(ContractViolationRecord {
                column: col.name.clone(),
                rule: "max_missing_ratio".to_string(),
                message: format!(
                    "Column '{}' missing ratio {ratio:.4} exceeds limit {max_ratio:.4}",
                    col.name
                ),
                count: missing_count,
            });
        }
    }

    if !spec.allow_inf && inf_count > 0 {
        violations.push(ContractViolationRecord {
            column: col.name.clone(),
            rule: "allow_inf".to_string(),
            message: format!("Column '{}' contains {inf_count} infinite values", col.name),
            count: inf_count,
        });
    }

    if let Some(ref allowed) = spec.allowed_values {
        let allowed_set: HashSet<&str> = allowed.iter().map(String::as_str).collect();
        let bad_count = count_disallowed_values(&col.data, &allowed_set);
        if bad_count > 0 {
            violations.push(ContractViolationRecord {
                column: col.name.clone(),
                rule: "allowed_values".to_string(),
                message: format!(
                    "Column '{}' has {bad_count} values outside allowed set",
                    col.name
                ),
                count: bad_count,
            });
        }
    }

    if spec.unique {
        let dup_count = count_duplicate_valid_values(&col.data);
        if dup_count > 0 {
            violations.push(ContractViolationRecord {
                column: col.name.clone(),
                rule: "unique".to_string(),
                message: format!(
                    "Unique column '{}' contains {dup_count} duplicate values",
                    col.name
                ),
                count: dup_count,
            });
        }
    }

    if let Some(ref fin) = finite_numeric {
        if let Some(min_v) = spec.min_value {
            let below = fin.iter().filter(|&&v| v < min_v).count();
            if below > 0 {
                violations.push(ContractViolationRecord {
                    column: col.name.clone(),
                    rule: "min_value".to_string(),
                    message: format!(
                        "Column '{}' has {below} values below min_value {min_v}",
                        col.name
                    ),
                    count: below,
                });
            }
        }
        if let Some(max_v) = spec.max_value {
            let above = fin.iter().filter(|&&v| v > max_v).count();
            if above > 0 {
                violations.push(ContractViolationRecord {
                    column: col.name.clone(),
                    rule: "max_value".to_string(),
                    message: format!(
                        "Column '{}' has {above} values above max_value {max_v}",
                        col.name
                    ),
                    count: above,
                });
            }
        }

        if !fin.is_empty() && (spec.mean_range.is_some() || spec.std_range.is_some()) {
            let (mean, std) = welford_mean_std(fin);
            if let Some((lo, hi)) = spec.mean_range {
                if !mean.is_finite() || mean < lo || mean > hi {
                    violations.push(ContractViolationRecord {
                        column: col.name.clone(),
                        rule: "mean_range".to_string(),
                        message: format!(
                            "Column '{}' mean {mean:.6} outside expected [{lo}, {hi}]",
                            col.name
                        ),
                        count: 1,
                    });
                }
            }
            if let Some((lo, hi)) = spec.std_range {
                if !std.is_finite() || std < lo || std > hi {
                    violations.push(ContractViolationRecord {
                        column: col.name.clone(),
                        rule: "std_range".to_string(),
                        message: format!(
                            "Column '{}' std {std:.6} outside expected [{lo}, {hi}]",
                            col.name
                        ),
                        count: 1,
                    });
                }
            }
        }

        if let Some(ref ref_vals) = spec.reference_values {
            if !fin.is_empty() && !ref_vals.is_empty() {
                if let Some(alpha) = spec.ks_alpha {
                    if let Ok((d_stat, p_val)) = ks_two_sample_statistic(ref_vals, fin) {
                        if p_val < alpha {
                            violations.push(ContractViolationRecord {
                                column: col.name.clone(),
                                rule: "ks_drift".to_string(),
                                message: format!(
                                    "Column '{}' KS drift detected (D={d_stat:.4}, p={p_val:.4e} < alpha={alpha:.4e})",
                                    col.name
                                ),
                                count: 1,
                            });
                        }
                    }
                }
                if spec.max_psi.is_some() || spec.max_js_divergence.is_some() {
                    let bins = spec.n_bins.max(2);
                    if let Ok((psi, js, _)) = psi_and_js_divergence(ref_vals, fin, bins) {
                        if let Some(max_psi) = spec.max_psi {
                            if psi > max_psi {
                                violations.push(ContractViolationRecord {
                                    column: col.name.clone(),
                                    rule: "max_psi".to_string(),
                                    message: format!(
                                        "Column '{}' PSI {psi:.4} exceeds max_psi {max_psi:.4}",
                                        col.name
                                    ),
                                    count: 1,
                                });
                            }
                        }
                        if let Some(max_js) = spec.max_js_divergence {
                            if js > max_js {
                                violations.push(ContractViolationRecord {
                                    column: col.name.clone(),
                                    rule: "max_js_divergence".to_string(),
                                    message: format!(
                                        "Column '{}' JS divergence {js:.4} exceeds max_js_divergence {max_js:.4}",
                                        col.name
                                    ),
                                    count: 1,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    violations
}

fn count_disallowed_values(data: &TypedColumnData, allowed: &HashSet<&str>) -> usize {
    match data {
        TypedColumnData::Utf8 { values, valid } => values
            .iter()
            .zip(valid.iter())
            .filter(|(v, &ok)| ok && !allowed.contains(v.as_str()))
            .count(),
        TypedColumnData::Int64 { values, valid }
        | TypedColumnData::DatetimeEpoch { values, valid } => {
            let allowed_ints: HashSet<i64> = allowed
                .iter()
                .filter_map(|s| {
                    let trimmed = s.trim();
                    if let Ok(iv) = trimmed.parse::<i64>() {
                        Some(iv)
                    } else if let Ok(fv) = trimmed.parse::<f64>() {
                        if fv.is_finite()
                            && fv.fract() == 0.0
                            && fv >= (i64::MIN as f64)
                            && fv < 9_223_372_036_854_775_808.0
                        {
                            Some(fv as i64)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                })
                .collect();
            values
                .iter()
                .zip(valid.iter())
                .filter(|(&v, &ok)| ok && !allowed_ints.contains(&v))
                .count()
        }
        TypedColumnData::Float64 { values, valid } => {
            let allowed_floats: HashSet<u64> = allowed
                .iter()
                .filter_map(|s| s.trim().parse::<f64>().ok())
                .filter(|f| f.is_finite())
                .map(|f| {
                    if f == 0.0 {
                        0.0_f64.to_bits()
                    } else {
                        f.to_bits()
                    }
                })
                .collect();
            values
                .iter()
                .zip(valid.iter())
                .filter(|(&v, &ok)| {
                    if !ok || v.is_nan() {
                        return false;
                    }
                    if !v.is_finite() {
                        return true;
                    }
                    let norm = if v == 0.0 {
                        0.0_f64.to_bits()
                    } else {
                        v.to_bits()
                    };
                    !allowed_floats.contains(&norm)
                })
                .count()
        }
        TypedColumnData::Bool { values, valid } => values
            .iter()
            .zip(valid.iter())
            .filter(|(&v, &ok)| {
                if !ok {
                    return false;
                }
                let s1 = if v { "true" } else { "false" };
                let s2 = if v { "True" } else { "False" };
                !allowed.contains(s1) && !allowed.contains(s2)
            })
            .count(),
    }
}

fn count_duplicate_valid_values(data: &TypedColumnData) -> usize {
    match data {
        TypedColumnData::Utf8 { values, valid } => {
            let mut seen = HashSet::with_capacity(values.len());
            let mut dups = 0_usize;
            for (v, &ok) in values.iter().zip(valid.iter()) {
                if ok && !seen.insert(v.as_str()) {
                    dups += 1;
                }
            }
            dups
        }
        TypedColumnData::Int64 { values, valid }
        | TypedColumnData::DatetimeEpoch { values, valid } => {
            let mut seen = HashSet::with_capacity(values.len());
            let mut dups = 0_usize;
            for (&v, &ok) in values.iter().zip(valid.iter()) {
                if ok && !seen.insert(v) {
                    dups += 1;
                }
            }
            dups
        }
        TypedColumnData::Float64 { values, valid } => {
            let mut seen = HashSet::with_capacity(values.len());
            let mut dups = 0_usize;
            for (&v, &ok) in values.iter().zip(valid.iter()) {
                if ok && v.is_finite() {
                    let norm = if v == 0.0 {
                        0.0_f64.to_bits()
                    } else {
                        v.to_bits()
                    };
                    if !seen.insert(norm) {
                        dups += 1;
                    }
                }
            }
            dups
        }
        TypedColumnData::Bool { values, valid } => {
            let mut seen = [false; 2];
            let mut dups = 0_usize;
            for (&v, &ok) in values.iter().zip(valid.iter()) {
                if ok {
                    let idx = usize::from(v);
                    if seen[idx] {
                        dups += 1;
                    } else {
                        seen[idx] = true;
                    }
                }
            }
            dups
        }
    }
}

// ---------------------------------------------------------------------------
// Numeric Column Validation Kernel
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct NumericColumnSummary {
    pub total_count: usize,
    pub finite_count: usize,
    pub nan_count: usize,
    pub inf_count: usize,
    pub out_of_range_count: usize,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub q25: Option<f64>,
    pub median: Option<f64>,
    pub q75: Option<f64>,
}

#[derive(Clone, Copy)]
struct ChunkStats {
    finite_count: usize,
    nan_count: usize,
    inf_count: usize,
    out_of_range_count: usize,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
}

impl ChunkStats {
    fn empty() -> Self {
        Self {
            finite_count: 0,
            nan_count: 0,
            inf_count: 0,
            out_of_range_count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
        }
    }

    fn merge(self, other: Self) -> Self {
        if self.finite_count == 0 {
            return Self {
                nan_count: self.nan_count + other.nan_count,
                inf_count: self.inf_count + other.inf_count,
                out_of_range_count: self.out_of_range_count + other.out_of_range_count,
                ..other
            };
        }
        if other.finite_count == 0 {
            return Self {
                nan_count: self.nan_count + other.nan_count,
                inf_count: self.inf_count + other.inf_count,
                out_of_range_count: self.out_of_range_count + other.out_of_range_count,
                ..self
            };
        }

        // Chan's parallel variance combination formula.
        let (mean, m2) = if !self.mean.is_finite()
            || !other.mean.is_finite()
            || !self.m2.is_finite()
            || !other.m2.is_finite()
            || self.m2 < 0.0
            || other.m2 < 0.0
        {
            (
                if self.mean.is_finite() && other.mean.is_finite() {
                    let n_a = self.finite_count as f64;
                    let n_b = other.finite_count as f64;
                    let delta = other.mean - self.mean;
                    self.mean + delta * (n_b / (n_a + n_b))
                } else {
                    f64::NAN
                },
                f64::NAN,
            )
        } else {
            let n_a = self.finite_count as f64;
            let n_b = other.finite_count as f64;
            let n_ab = n_a + n_b;
            let delta = other.mean - self.mean;
            let mean = self.mean + delta * (n_b / n_ab);
            let m2 = self.m2 + other.m2 + delta * delta * (n_a * n_b / n_ab);
            (mean, m2)
        };

        Self {
            finite_count: self.finite_count + other.finite_count,
            nan_count: self.nan_count + other.nan_count,
            inf_count: self.inf_count + other.inf_count,
            out_of_range_count: self.out_of_range_count + other.out_of_range_count,
            mean,
            m2,
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }
}

fn scan_chunk(slice: &[f64], min_val: Option<f64>, max_val: Option<f64>) -> ChunkStats {
    let mut acc = ChunkStats::empty();
    for &v in slice {
        if v.is_nan() {
            acc.nan_count += 1;
        } else if v.is_infinite() {
            acc.inf_count += 1;
        } else {
            acc.finite_count += 1;
            let k = acc.finite_count as f64;
            let d1 = v - acc.mean;
            acc.mean += d1 / k;
            let d2 = v - acc.mean;
            acc.m2 += d1 * d2;
            if v < acc.min {
                acc.min = v;
            }
            if v > acc.max {
                acc.max = v;
            }
            let below = min_val.is_some_and(|lo| v < lo);
            let above = max_val.is_some_and(|hi| v > hi);
            if below || above {
                acc.out_of_range_count += 1;
            }
        }
    }
    acc
}

fn welford_mean_std(vals: &[f64]) -> (f64, f64) {
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (idx, &v) in vals.iter().enumerate() {
        let k = (idx + 1) as f64;
        let d1 = v - mean;
        mean += d1 / k;
        let d2 = v - mean;
        m2 += d1 * d2;
    }
    let std = if vals.len() <= 1 {
        0.0
    } else if mean.is_finite() && m2.is_finite() && m2 >= 0.0 {
        (m2 / ((vals.len() - 1) as f64)).sqrt()
    } else {
        f64::NAN
    };
    (mean, std)
}

#[inline]
fn linear_quantile_in_place(buf: &mut [f64], q: f64) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return buf[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - (lo as f64);
    let (_, lo_ref, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_val = *lo_ref;
    if lo == hi {
        lo_val
    } else {
        let hi_val = right.iter().copied().fold(f64::INFINITY, f64::min);
        let diff = hi_val - lo_val;
        if diff.is_finite() {
            lo_val + frac * diff
        } else {
            (1.0 - frac) * lo_val + frac * hi_val
        }
    }
}

/// Validate a numeric slice (`NaN`, `Inf`, bounds, Welford mean/std, O(n) quartiles).
pub fn validate_numeric_column_slice(
    values: &[f64],
    min_val: Option<f64>,
    max_val: Option<f64>,
) -> NumericColumnSummary {
    let total_count = values.len();
    if total_count == 0 {
        return NumericColumnSummary {
            total_count: 0,
            finite_count: 0,
            nan_count: 0,
            inf_count: 0,
            out_of_range_count: 0,
            mean: None,
            std: None,
            min: None,
            max: None,
            q25: None,
            median: None,
            q75: None,
        };
    }

    let stats = if total_count >= 16_384 {
        values
            .par_chunks(4096)
            .map(|chunk| scan_chunk(chunk, min_val, max_val))
            .reduce(ChunkStats::empty, ChunkStats::merge)
    } else {
        scan_chunk(values, min_val, max_val)
    };

    if stats.finite_count == 0 {
        return NumericColumnSummary {
            total_count,
            finite_count: 0,
            nan_count: stats.nan_count,
            inf_count: stats.inf_count,
            out_of_range_count: stats.out_of_range_count,
            mean: None,
            std: None,
            min: None,
            max: None,
            q25: None,
            median: None,
            q75: None,
        };
    }

    let mut finite_vals = Vec::with_capacity(stats.finite_count);
    for &v in values {
        if v.is_finite() {
            finite_vals.push(v);
        }
    }

    let mean_opt = stats.mean.is_finite().then_some(stats.mean);
    let std_opt = if stats.finite_count == 1 {
        Some(0.0)
    } else if stats.mean.is_finite() && stats.m2.is_finite() && stats.m2 >= 0.0 {
        let s = (stats.m2 / ((stats.finite_count - 1) as f64)).sqrt();
        s.is_finite().then_some(s)
    } else {
        None
    };

    let q25 = linear_quantile_in_place(&mut finite_vals, 0.25);
    let median = linear_quantile_in_place(&mut finite_vals, 0.50);
    let q75 = linear_quantile_in_place(&mut finite_vals, 0.75);

    NumericColumnSummary {
        total_count,
        finite_count: stats.finite_count,
        nan_count: stats.nan_count,
        inf_count: stats.inf_count,
        out_of_range_count: stats.out_of_range_count,
        mean: mean_opt,
        std: std_opt,
        min: stats.min.is_finite().then_some(stats.min),
        max: stats.max.is_finite().then_some(stats.max),
        q25: q25.is_finite().then_some(q25),
        median: median.is_finite().then_some(median),
        q75: q75.is_finite().then_some(q75),
    }
}

// ---------------------------------------------------------------------------
// Two-Sample Kolmogorov-Smirnov & PSI / JS Divergence Kernels
// ---------------------------------------------------------------------------

/// Compute two-sample Kolmogorov-Smirnov statistic `D_{n,m}` and asymptotic `p_value`.
pub fn ks_two_sample_statistic(sample_a: &[f64], sample_b: &[f64]) -> Result<(f64, f64), String> {
    let mut a: Vec<f64> = sample_a.iter().copied().filter(|v| v.is_finite()).collect();
    let mut b: Vec<f64> = sample_b.iter().copied().filter(|v| v.is_finite()).collect();
    if a.is_empty() || b.is_empty() {
        return Err("Both samples must contain at least one finite value".to_string());
    }

    rayon::join(
        || a.par_sort_unstable_by(f64::total_cmp),
        || b.par_sort_unstable_by(f64::total_cmp),
    );

    let n = a.len();
    let m = b.len();
    let n_f = n as f64;
    let m_f = m as f64;

    let mut i = 0_usize;
    let mut j = 0_usize;
    let mut max_d = 0.0_f64;

    while i < n && j < m {
        let va = a[i];
        let vb = b[j];
        let cur = if va <= vb { va } else { vb };
        while i < n && a[i] == cur {
            i += 1;
        }
        while j < m && b[j] == cur {
            j += 1;
        }
        let d = ((i as f64) / n_f - (j as f64) / m_f).abs();
        if d > max_d {
            max_d = d;
        }
    }
    if i < n {
        let d = (1.0 - (j as f64) / m_f).abs();
        if d > max_d {
            max_d = d;
        }
    }
    if j < m {
        let d = ((i as f64) / n_f - 1.0).abs();
        if d > max_d {
            max_d = d;
        }
    }

    let d_stat = max_d.clamp(0.0, 1.0);
    if d_stat <= 0.0 {
        return Ok((0.0, 1.0));
    }

    let en = ((n_f * m_f) / (n_f + m_f)).sqrt();
    let lambda = (en + 0.12 + 0.11 / en) * d_stat;
    let p_value = if lambda <= 0.0 {
        1.0
    } else {
        let mut sum = 0.0_f64;
        for k in 1..=100 {
            let kf = k as f64;
            let term = (-2.0 * kf * kf * lambda * lambda).exp();
            if term < 1e-16 {
                break;
            }
            if k % 2 == 1 {
                sum += term;
            } else {
                sum -= term;
            }
        }
        (2.0 * sum).clamp(0.0, 1.0)
    };

    Ok((d_stat, p_value))
}

/// Compute quantile-binned Population Stability Index (PSI) and Jensen-Shannon divergence.
///
/// Returns `(psi, js_divergence, actual_bins)`.
pub fn psi_and_js_divergence(
    reference: &[f64],
    current: &[f64],
    n_bins: usize,
) -> Result<(f64, f64, usize), String> {
    if n_bins == 0 {
        return Err("n_bins must be >= 1".to_string());
    }
    let mut ref_fin: Vec<f64> = reference
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let cur_fin: Vec<f64> = current.iter().copied().filter(|v| v.is_finite()).collect();
    if ref_fin.is_empty() || cur_fin.is_empty() {
        return Err("Both reference and current arrays must contain finite values".to_string());
    }

    ref_fin.par_sort_unstable_by(f64::total_cmp);

    // Interior quantile cut points (excluding min and max) so bins span (-inf, +inf).
    let mut cuts = Vec::with_capacity(n_bins.saturating_sub(1));
    let n_ref = ref_fin.len();
    for b in 1..n_bins {
        let q = (b as f64) / (n_bins as f64);
        let pos = q * ((n_ref - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        let frac = pos - (lo as f64);
        let span = ref_fin[hi] - ref_fin[lo];
        let edge = if span.is_finite() {
            ref_fin[lo] + frac * span
        } else {
            (1.0 - frac) * ref_fin[lo] + frac * ref_fin[hi]
        };
        if cuts.last().is_none_or(|&prev: &f64| edge > prev + 1e-12) {
            cuts.push(edge);
        }
    }

    // Fallback to equal-width interior edges across [min, max] if reference is constant
    // or quantile interior cuts collapsed.
    let ref_is_constant = ref_fin[n_ref - 1] <= ref_fin[0] + 1e-12;
    if ref_is_constant || (n_bins >= 3 && cuts.len() < 2) {
        cuts.clear();
        let cur_min = cur_fin.iter().copied().fold(f64::INFINITY, f64::min);
        let cur_max = cur_fin.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lo = ref_fin[0].min(cur_min);
        let hi = ref_fin[n_ref - 1].max(cur_max);
        if lo.is_finite() && hi.is_finite() && hi > lo + 1e-12 && (hi - lo).is_finite() {
            let width = hi - lo;
            for b in 1..n_bins {
                cuts.push(lo + width * ((b as f64) / (n_bins as f64)));
            }
        }
    }

    let actual_bins = cuts.len() + 1;
    let bin_counts = |vals: &[f64]| -> Vec<usize> {
        if vals.len() >= 8192 {
            vals.par_chunks(2048)
                .map(|chunk| {
                    let mut local = vec![0_usize; actual_bins];
                    for &v in chunk {
                        let b = cuts.partition_point(|&c| v > c);
                        local[b] += 1;
                    }
                    local
                })
                .reduce(
                    || vec![0_usize; actual_bins],
                    |mut a, b| {
                        for i in 0..actual_bins {
                            a[i] += b[i];
                        }
                        a
                    },
                )
        } else {
            let mut counts = vec![0_usize; actual_bins];
            for &v in vals {
                let b = cuts.partition_point(|&c| v > c);
                counts[b] += 1;
            }
            counts
        }
    };

    let (ref_counts, cur_counts) = rayon::join(|| bin_counts(&ref_fin), || bin_counts(&cur_fin));
    let eps = 1e-6_f64;
    let ref_denom = (ref_fin.len() as f64) + eps * (actual_bins as f64);
    let cur_denom = (cur_fin.len() as f64) + eps * (actual_bins as f64);

    let mut psi = 0.0_f64;
    let mut js = 0.0_f64;
    for i in 0..actual_bins {
        let p = ((ref_counts[i] as f64) + eps) / ref_denom;
        let q = ((cur_counts[i] as f64) + eps) / cur_denom;
        let m = 0.5 * (p + q);
        psi += (q - p) * (q / p).ln();
        js += 0.5 * (p * (p / m).ln() + q * (q / m).ln());
    }

    Ok((psi.max(0.0), js.max(0.0), actual_bins))
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_table() -> TypedTable {
        TypedTable::try_new(vec![
            TypedColumn {
                name: "age".to_string(),
                data: TypedColumnData::Int64 {
                    values: vec![20, 30, 40, 50],
                    valid: vec![true, true, true, true],
                },
            },
            TypedColumn {
                name: "income".to_string(),
                data: TypedColumnData::Float64 {
                    values: vec![40_000.0, 55_000.0, 70_000.0, 85_000.0],
                    valid: vec![true, true, true, true],
                },
            },
            TypedColumn {
                name: "active".to_string(),
                data: TypedColumnData::Bool {
                    values: vec![true, false, true, true],
                    valid: vec![true, true, true, true],
                },
            },
            TypedColumn {
                name: "region".to_string(),
                data: TypedColumnData::Utf8 {
                    values: vec![
                        "east".to_string(),
                        "west".to_string(),
                        "east".to_string(),
                        "north".to_string(),
                    ],
                    valid: vec![true, true, true, true],
                },
            },
        ])
        .unwrap()
    }

    #[test]
    fn test_typed_table_try_new_rejects_mismatched_rows_and_dups() {
        let mismatch = TypedTable::try_new(vec![
            TypedColumn {
                name: "a".to_string(),
                data: TypedColumnData::Int64 {
                    values: vec![1, 2],
                    valid: vec![true, true],
                },
            },
            TypedColumn {
                name: "b".to_string(),
                data: TypedColumnData::Int64 {
                    values: vec![1],
                    valid: vec![true],
                },
            },
        ]);
        assert!(mismatch.is_err());

        let dup = TypedTable::try_new(vec![
            TypedColumn {
                name: "a".to_string(),
                data: TypedColumnData::Int64 {
                    values: vec![1],
                    valid: vec![true],
                },
            },
            TypedColumn {
                name: "a".to_string(),
                data: TypedColumnData::Int64 {
                    values: vec![2],
                    valid: vec![true],
                },
            },
        ]);
        assert!(dup.is_err());
    }

    #[test]
    fn test_validate_and_project_success_and_violations() {
        let table = sample_table();
        let specs = vec![
            ColumnConstraintSpec {
                name: "age".to_string(),
                dtype: Some(DTypeExpectation::Exact(ColumnDType::Int64)),
                nullable: false,
                min_value: Some(18.0),
                max_value: Some(90.0),
                unique: true,
                ..Default::default()
            },
            ColumnConstraintSpec {
                name: "income".to_string(),
                dtype: Some(DTypeExpectation::Numeric),
                nullable: false,
                min_value: Some(0.0),
                ..Default::default()
            },
            ColumnConstraintSpec {
                name: "region".to_string(),
                dtype: Some(DTypeExpectation::Exact(ColumnDType::Utf8)),
                allowed_values: Some(vec![
                    "east".to_string(),
                    "west".to_string(),
                    "north".to_string(),
                ]),
                ..Default::default()
            },
        ];

        let report = table.validate_and_project(&specs, true, false).unwrap();
        assert!(report.passed, "expected pass, got {:?}", report.violations);
        assert_eq!(report.n_rows, 4);
        assert_eq!(report.n_cols, 4);
        assert_eq!(
            report.projected_columns,
            vec!["age", "income", "region", "active"]
        );

        let strict_fail = table.validate_and_project(&specs, false, true).unwrap();
        assert!(!strict_fail.passed);
        assert!(strict_fail
            .violations
            .iter()
            .any(|v| v.rule == "extra_column" && v.column == "active"));

        let (mat, nr, nc) = table
            .to_f64_row_major(&[
                "age".to_string(),
                "income".to_string(),
                "active".to_string(),
            ])
            .unwrap();
        assert_eq!((nr, nc), (4, 3));
        assert_eq!(mat[0], 20.0);
        assert_eq!(mat[1], 40_000.0);
        assert_eq!(mat[2], 1.0);
        assert_eq!(mat[5], 0.0);

        assert!(table.to_f64_row_major(&["region".to_string()]).is_err());
    }

    #[test]
    fn test_validate_numeric_column_slice_summary() {
        let vals = [1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN, f64::INFINITY, 100.0];
        let s = validate_numeric_column_slice(&vals, Some(0.0), Some(10.0));
        assert_eq!(s.total_count, 8);
        assert_eq!(s.finite_count, 6);
        assert_eq!(s.nan_count, 1);
        assert_eq!(s.inf_count, 1);
        assert_eq!(s.out_of_range_count, 1);
        assert!((s.min.unwrap() - 1.0).abs() < 1e-12);
        assert!((s.max.unwrap() - 100.0).abs() < 1e-12);
        assert!((s.median.unwrap() - 3.5).abs() < 1e-12);

        let empty_nan = validate_numeric_column_slice(&[f64::NAN], None, None);
        assert!(empty_nan.mean.is_none());
        assert!(empty_nan.median.is_none());
    }

    #[test]
    fn test_ks_two_sample_and_drift_metrics() {
        let a: Vec<f64> = (0..500).map(|i| (i as f64) / 500.0).collect();
        let b_same: Vec<f64> = (0..500).map(|i| (i as f64 + 0.5) / 500.0).collect();
        let b_shifted: Vec<f64> = (0..500).map(|i| 3.0 + (i as f64) / 500.0).collect();

        let (d_same, p_same) = ks_two_sample_statistic(&a, &b_same).unwrap();
        assert!(d_same < 0.05 && p_same > 0.5);

        let (d_shift, p_shift) = ks_two_sample_statistic(&a, &b_shifted).unwrap();
        assert!((d_shift - 1.0).abs() < 1e-12);
        assert!(p_shift < 1e-10);

        let (psi_same, js_same, bins_same) = psi_and_js_divergence(&a, &b_same, 10).unwrap();
        assert_eq!(bins_same, 10);
        assert!(psi_same < 0.01 && js_same < 0.01);

        let (psi_shift, js_shift, _) = psi_and_js_divergence(&a, &b_shifted, 10).unwrap();
        assert!(psi_shift > 1.0 && js_shift > 0.3);
    }

    #[test]
    fn test_parallel_contract_paths_and_drift_violations() {
        let n = 20_000_usize;
        let vals: Vec<f64> = (0..n).map(|i| (i as f64) * 0.01).collect();
        let summary = validate_numeric_column_slice(&vals, Some(0.0), Some(100.0));
        assert_eq!(summary.total_count, n);
        assert_eq!(summary.finite_count, n);
        assert!(summary.out_of_range_count > 0);
        assert!(summary.mean.unwrap() > 90.0);

        let drifted: Vec<f64> = (0..n).map(|i| 500.0 + (i as f64) * 0.01).collect();
        let table = TypedTable::try_new(vec![TypedColumn {
            name: "feat".to_string(),
            data: TypedColumnData::Float64 {
                values: drifted,
                valid: vec![true; n],
            },
        }])
        .unwrap();

        let (mat, nr, nc) = table.to_f64_row_major(&["feat".to_string()]).unwrap();
        assert_eq!((nr, nc), (n, 1));
        assert_eq!(mat.len(), n);

        let specs = vec![ColumnConstraintSpec {
            name: "feat".to_string(),
            dtype: Some(DTypeExpectation::Exact(ColumnDType::Float64)),
            nullable: false,
            mean_range: Some((0.0, 150.0)),
            reference_values: Some(vals),
            ks_alpha: Some(0.01),
            max_psi: Some(0.2),
            max_js_divergence: Some(0.1),
            ..Default::default()
        }];
        let rep = table.validate_and_project(&specs, true, false).unwrap();
        assert!(!rep.passed);
        assert!(rep.violations.iter().any(|v| v.rule == "mean_range"));
        assert!(rep.violations.iter().any(|v| v.rule == "ks_drift"));
        assert!(rep.violations.iter().any(|v| v.rule == "max_psi"));
        assert!(rep.violations.iter().any(|v| v.rule == "max_js_divergence"));
    }

    #[test]
    fn test_extreme_1e308_finite_guard_float_allowed_values_and_n_bins() {
        // 1. Extreme [1e308, -1e308] must return None on overflowed mean/std (never Some(0.0) or inf)
        let extreme = validate_numeric_column_slice(&[1e308, -1e308], None, None);
        assert_eq!(extreme.finite_count, 2);
        assert!(
            extreme.mean.is_none(),
            "expected mean=None, got {:?}",
            extreme.mean
        );
        assert!(
            extreme.std.is_none(),
            "expected std=None, got {:?}",
            extreme.std
        );
        assert_eq!(extreme.median, Some(0.0));

        // 1b. Int64 allowed_values matches float-formatted integer strings ["1.0", "2.0"]
        let int_table = TypedTable::try_new(vec![TypedColumn {
            name: "code".to_string(),
            data: TypedColumnData::Int64 {
                values: vec![1, 2, 1],
                valid: vec![true, true, true],
            },
        }])
        .unwrap();
        let int_ok_spec = vec![ColumnConstraintSpec {
            name: "code".to_string(),
            allowed_values: Some(vec!["1.0".to_string(), "2.0".to_string()]),
            ..Default::default()
        }];
        assert!(
            int_table
                .validate_and_project(&int_ok_spec, true, false)
                .unwrap()
                .passed
        );
        let int_bad_spec = vec![ColumnConstraintSpec {
            name: "code".to_string(),
            allowed_values: Some(vec!["1.0".to_string()]),
            ..Default::default()
        }];
        let int_bad_rep = int_table
            .validate_and_project(&int_bad_spec, true, false)
            .unwrap();
        assert!(!int_bad_rep.passed);
        assert!(int_bad_rep
            .violations
            .iter()
            .any(|v| v.rule == "allowed_values" && v.count == 1));

        // 2. Float64 allowed_values matches "1.0" / "2"
        let table = TypedTable::try_new(vec![TypedColumn {
            name: "score".to_string(),
            data: TypedColumnData::Float64 {
                values: vec![1.0, 2.0, -0.0],
                valid: vec![true, true, true],
            },
        }])
        .unwrap();
        let ok_spec = vec![ColumnConstraintSpec {
            name: "score".to_string(),
            allowed_values: Some(vec!["1.0".to_string(), "2".to_string(), "0.0".to_string()]),
            ..Default::default()
        }];
        assert!(
            table
                .validate_and_project(&ok_spec, true, false)
                .unwrap()
                .passed
        );

        let bad_spec = vec![ColumnConstraintSpec {
            name: "score".to_string(),
            allowed_values: Some(vec!["1.0".to_string()]),
            ..Default::default()
        }];
        let bad_rep = table.validate_and_project(&bad_spec, true, false).unwrap();
        assert!(!bad_rep.passed);
        assert!(bad_rep
            .violations
            .iter()
            .any(|v| v.rule == "allowed_values" && v.count == 2));

        // 3. n_bins respected and collapsed quantile fallback detects constant-shifted arrays
        let (psi_const, js_const, bins_const) =
            psi_and_js_divergence(&[0.0; 20], &[10.0; 20], 5).unwrap();
        assert_eq!(bins_const, 5);
        assert!(psi_const > 1.0 && js_const > 0.3);

        let shifted_table = TypedTable::try_new(vec![TypedColumn {
            name: "x".to_string(),
            data: TypedColumnData::Float64 {
                values: vec![10.0; 20],
                valid: vec![true; 20],
            },
        }])
        .unwrap();
        let bin_spec = vec![ColumnConstraintSpec {
            name: "x".to_string(),
            reference_values: Some(vec![0.0; 20]),
            max_psi: Some(0.1),
            max_js_divergence: Some(0.05),
            n_bins: 5,
            ..Default::default()
        }];
        let bin_rep = shifted_table
            .validate_and_project(&bin_spec, true, false)
            .unwrap();
        assert!(!bin_rep.passed);
        assert!(bin_rep.violations.iter().any(|v| v.rule == "max_psi"));
        assert!(bin_rep
            .violations
            .iter()
            .any(|v| v.rule == "max_js_divergence"));
    }
}
