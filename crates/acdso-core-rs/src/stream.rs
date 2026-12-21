//! Constant-memory streaming CSV profiler for out-of-core scale (tens of millions of rows).
//!
//! Computes exact row counts, missing counts, Welford online mean/std, min/max,
//! numeric parse ratios, and bounded unique-value counts in O(n_cols) RAM.

use std::collections::HashSet;
use std::fs::File;
use std::io::BufReader;

use serde::Serialize;

const MAX_TRACKED_UNIQUES: usize = 10_000;

#[derive(Debug, Clone, Serialize)]
pub struct ColumnStreamStats {
    pub name: String,
    pub total_count: u64,
    pub missing_count: u64,
    pub numeric_count: u64,
    pub inferred_numeric: bool,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub n_unique_approx: usize,
    pub unique_capped: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct CsvStreamProfile {
    pub path: String,
    pub rows: u64,
    pub cols: usize,
    pub columns: Vec<ColumnStreamStats>,
}

struct ColAccum {
    name: String,
    total_count: u64,
    missing_count: u64,
    numeric_count: u64,
    mean: f64,
    m2: f64,
    min: f64,
    max: f64,
    uniques: HashSet<String>,
    unique_capped: bool,
}

impl ColAccum {
    fn new(name: String) -> Self {
        Self {
            name,
            total_count: 0,
            missing_count: 0,
            numeric_count: 0,
            mean: 0.0,
            m2: 0.0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            uniques: HashSet::new(),
            unique_capped: false,
        }
    }

    #[inline]
    fn update(&mut self, raw: &str) {
        self.total_count += 1;
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("na")
            || trimmed.eq_ignore_ascii_case("nan")
            || trimmed.eq_ignore_ascii_case("null")
            || trimmed.eq_ignore_ascii_case("none")
        {
            self.missing_count += 1;
            return;
        }

        if !self.unique_capped && !self.uniques.contains(trimmed) {
            if self.uniques.len() >= MAX_TRACKED_UNIQUES {
                self.unique_capped = true;
            } else {
                self.uniques.insert(trimmed.to_string());
            }
        }

        if let Ok(v) = trimmed.parse::<f64>() {
            if v.is_finite() {
                self.numeric_count += 1;
                let n = self.numeric_count as f64;
                let delta = v - self.mean;
                self.mean += delta / n;
                let delta2 = v - self.mean;
                self.m2 += delta * delta2;
                if v < self.min {
                    self.min = v;
                }
                if v > self.max {
                    self.max = v;
                }
            }
        }
    }

    fn finish(self) -> ColumnStreamStats {
        let non_missing = self.total_count.saturating_sub(self.missing_count);
        let inferred_numeric = non_missing > 0 && self.numeric_count == non_missing;
        let (mean, std, min, max) = if self.numeric_count > 0 {
            let var = if self.numeric_count > 1 {
                self.m2 / ((self.numeric_count - 1) as f64)
            } else {
                0.0
            };
            (
                Some(self.mean),
                Some(var.max(0.0).sqrt()),
                Some(self.min),
                Some(self.max),
            )
        } else {
            (None, None, None, None)
        };

        ColumnStreamStats {
            name: self.name,
            total_count: self.total_count,
            missing_count: self.missing_count,
            numeric_count: self.numeric_count,
            inferred_numeric,
            mean,
            std,
            min,
            max,
            n_unique_approx: self.uniques.len(),
            unique_capped: self.unique_capped,
        }
    }
}

/// Stream-profile a CSV file in bounded memory (`buf_bytes` I/O buffer).
pub fn stream_profile_csv(path: &str, buf_bytes: usize) -> Result<CsvStreamProfile, String> {
    let file = File::open(path).map_err(|e| format!("Cannot open CSV '{path}': {e}"))?;
    let cap = buf_bytes.clamp(16 * 1024, 4 * 1024 * 1024);
    let reader = BufReader::with_capacity(cap, file);
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(reader);

    let headers = rdr
        .headers()
        .map_err(|e| format!("Failed reading CSV headers from '{path}': {e}"))?;
    let mut accums: Vec<ColAccum> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| {
            let clean = h.trim();
            let name = if clean.is_empty() {
                format!("col_{i}")
            } else {
                clean.to_string()
            };
            ColAccum::new(name)
        })
        .collect();

    let n_cols = accums.len();
    let mut rows = 0_u64;
    let mut record = csv::StringRecord::new();

    while rdr
        .read_record(&mut record)
        .map_err(|e| format!("CSV read error at row {rows}: {e}"))?
    {
        rows += 1;
        for (c, acc) in accums.iter_mut().enumerate() {
            let val = record.get(c).unwrap_or("");
            acc.update(val);
        }
    }

    Ok(CsvStreamProfile {
        path: path.to_string(),
        rows,
        cols: n_cols,
        columns: accums.into_iter().map(ColAccum::finish).collect(),
    })
}
