//! Pareto dominance, Pareto frontier extraction, and knee-point selection.
//!
//! Matches `src/acdso/pareto.py` semantics (including NaN handling, `log1p` scaling,
//! noise-resistant minimum scale floors, preference weights, chord distance, and
//! deterministic tie breaking) while accelerating large candidate pools via Rayon.

use rayon::prelude::*;

/// Candidate objective summary passed into `knee_point_index`.
#[derive(Debug, Clone)]
pub struct CandidateMetrics {
    pub name: String,
    pub metric: f64,
    pub train_time_s: f64,
    pub peak_mem_mb: f64,
    pub latency_ms_per_row: f64,
    pub risk_penalty: f64,
    pub robustness_drop: f64,
}

/// Check if objective vector `a` Pareto-dominates `b`.
/// `directions[i] == true` means maximize; `false` means minimize.
#[inline]
pub fn dominates(a: &[f64], b: &[f64], directions: &[bool]) -> bool {
    let n_obj = a.len().min(b.len()).min(directions.len());
    let mut better_or_equal = true;
    let mut strictly_better = false;

    for i in 0..n_obj {
        let va = a[i];
        let vb = b[i];
        let a_nan = va.is_nan();
        let b_nan = vb.is_nan();

        if a_nan && b_nan {
            continue;
        }
        if a_nan {
            better_or_equal = false;
            break;
        }
        if b_nan {
            strictly_better = true;
            continue;
        }

        if directions[i] {
            if va < vb {
                better_or_equal = false;
                break;
            }
            if va > vb {
                strictly_better = true;
            }
        } else {
            if va > vb {
                better_or_equal = false;
                break;
            }
            if va < vb {
                strictly_better = true;
            }
        }
    }

    better_or_equal && strictly_better
}

/// Return indices of all non-dominated candidates, preserving original order.
pub fn pareto_front_indices(objectives: &[Vec<f64>], directions: &[bool]) -> Vec<usize> {
    let n = objectives.len();
    if n == 0 {
        return Vec::new();
    }
    if n < 64 {
        let mut front = Vec::with_capacity(n);
        for i in 0..n {
            let mut dom = false;
            for j in 0..n {
                if i != j && dominates(&objectives[j], &objectives[i], directions) {
                    dom = true;
                    break;
                }
            }
            if !dom {
                front.push(i);
            }
        }
        return front;
    }

    let flags: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| {
            for j in 0..n {
                if i != j && dominates(&objectives[j], &objectives[i], directions) {
                    return false;
                }
            }
            true
        })
        .collect();

    flags
        .into_iter()
        .enumerate()
        .filter_map(|(i, keep)| if keep { Some(i) } else { None })
        .collect()
}

fn round_decimals(val: f64, decimals: i32) -> f64 {
    let factor = 10_f64.powi(decimals);
    (val * factor).round() / factor
}

fn normalize_vec(x: &[f64], higher_better: bool, min_scale: f64) -> Vec<f64> {
    let n = x.len();
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut any_finite = false;

    for &v in x {
        if v.is_finite() {
            any_finite = true;
            if v < x_min {
                x_min = v;
            }
            if v > x_max {
                x_max = v;
            }
        }
    }

    let mut z = vec![0.5_f64; n];
    if any_finite {
        let span = x_max - x_min;
        let const_tol = 1e-12 * x_min.abs().max(x_max.abs());
        if span <= const_tol {
            z.fill(1.0);
        } else {
            let scale = span.max(min_scale);
            for (i, &v) in x.iter().enumerate() {
                if v.is_finite() {
                    let raw = if higher_better {
                        1.0 - (x_max - v) / scale
                    } else {
                        1.0 - (v - x_min) / scale
                    };
                    z[i] = raw.clamp(0.0, 1.0);
                }
            }
        }
    }

    for (i, &v) in x.iter().enumerate() {
        if !v.is_finite() {
            if v.is_nan() {
                z[i] = 0.5;
            } else if v.is_sign_positive() {
                z[i] = if higher_better { 1.0 } else { 0.0 };
            } else {
                z[i] = if higher_better { 0.0 } else { 1.0 };
            }
        }
    }

    z
}

#[derive(Debug, Clone)]
struct TieKey<'a> {
    metric: f64,
    risk: f64,
    rob: f64,
    mem: f64,
    lat: f64,
    time: f64,
    name: &'a str,
}

fn cmp_f64_total(a: f64, b: f64) -> std::cmp::Ordering {
    // NaN never expected in TieKey (mapped to +inf), use total_cmp for determinism
    a.total_cmp(&b)
}

fn cmp_tie_key(a: &TieKey<'_>, b: &TieKey<'_>) -> std::cmp::Ordering {
    cmp_f64_total(a.metric, b.metric)
        .then_with(|| cmp_f64_total(a.risk, b.risk))
        .then_with(|| cmp_f64_total(a.rob, b.rob))
        .then_with(|| cmp_f64_total(a.mem, b.mem))
        .then_with(|| cmp_f64_total(a.lat, b.lat))
        .then_with(|| cmp_f64_total(a.time, b.time))
        .then_with(|| a.name.cmp(b.name))
}

fn q_val(v: f64, decimals: i32) -> f64 {
    if !v.is_finite() {
        f64::INFINITY
    } else {
        round_decimals(v, decimals)
    }
}

fn q_metric(v: f64, m_tie_scale: f64) -> f64 {
    if v.is_nan() {
        f64::INFINITY
    } else if v.is_infinite() {
        -v
    } else {
        -round_decimals(v / m_tie_scale, 8)
    }
}

/// Select the optimal knee-point index from `front` matching `src/acdso/pareto.py`.
pub fn knee_point_index(front: &[CandidateMetrics], preference: &str) -> Result<usize, String> {
    if front.is_empty() {
        return Err("Pareto front is empty; cannot select knee point.".to_string());
    }
    if front.len() == 1 {
        return Ok(0);
    }

    // Prefer finite-metric (and ideally all-finite) candidates
    let finite_metric_idx: Vec<usize> = front
        .iter()
        .enumerate()
        .filter_map(|(i, c)| if c.metric.is_finite() { Some(i) } else { None })
        .collect();

    let active_idx: Vec<usize> = if !finite_metric_idx.is_empty() {
        let all_finite: Vec<usize> = finite_metric_idx
            .iter()
            .copied()
            .filter(|&i| {
                let c = &front[i];
                c.metric.is_finite()
                    && c.train_time_s.is_finite()
                    && c.peak_mem_mb.is_finite()
                    && c.latency_ms_per_row.is_finite()
                    && c.risk_penalty.is_finite()
                    && c.robustness_drop.is_finite()
            })
            .collect();
        if !all_finite.is_empty() {
            all_finite
        } else {
            finite_metric_idx
        }
    } else {
        (0..front.len()).collect()
    };

    if active_idx.len() == 1 {
        return Ok(active_idx[0]);
    }

    let n = active_idx.len();
    let mut m = Vec::with_capacity(n);
    let mut t = Vec::with_capacity(n);
    let mut mem = Vec::with_capacity(n);
    let mut lat = Vec::with_capacity(n);
    let mut r = Vec::with_capacity(n);
    let mut rob = Vec::with_capacity(n);

    for &orig in &active_idx {
        let c = &front[orig];
        m.push(c.metric);
        t.push(c.train_time_s.max(0.0).ln_1p());
        mem.push(c.peak_mem_mb.max(0.0).ln_1p());
        lat.push(c.latency_ms_per_row.max(0.0).ln_1p());
        r.push(c.risk_penalty);
        rob.push(c.robustness_drop);
    }

    let mut max_abs_m = 0.0_f64;
    let mut max_fin_m = f64::NEG_INFINITY;
    let mut any_fin_m = false;
    for &v in &m {
        if v.is_finite() {
            any_fin_m = true;
            if v.abs() > max_abs_m {
                max_abs_m = v.abs();
            }
            if v > max_fin_m {
                max_fin_m = v;
            }
        }
    }

    let (m_floor, m_tie_scale) = if any_fin_m {
        let floor = if max_fin_m <= 0.0 {
            0.01 * max_abs_m.max(1e-12)
        } else {
            0.01 * max_abs_m.max(1.0)
        };
        let tie_s = if max_abs_m > 0.0 {
            max_abs_m.max(1e-30)
        } else {
            1.0
        };
        (floor, tie_s)
    } else {
        (0.01, 1.0)
    };

    let mb = normalize_vec(&m, true, m_floor);
    let tb = normalize_vec(&t, false, 1.00);
    let memb = normalize_vec(&mem, false, 0.25);
    let latb = normalize_vec(&lat, false, 1.50);
    let rb = normalize_vec(&r, false, 0.03);
    let robb = normalize_vec(&rob, false, 0.02);

    let pref_norm = preference.trim().to_ascii_lowercase();
    let (pref, w_t, w_mem, w_lat, w_r, w_rob, w_ben, w_cost) = match pref_norm.as_str() {
        "accuracy" | "metric" => ("accuracy", 0.15, 0.10, 0.10, 0.30, 0.35, 0.90, 0.10),
        "speed" | "fast" => ("speed", 0.35, 0.15, 0.30, 0.10, 0.10, 0.35, 0.65),
        "low_risk" | "safe" => ("low_risk", 0.10, 0.10, 0.10, 0.35, 0.35, 0.55, 0.45),
        _ => ("balanced", 0.25, 0.15, 0.15, 0.20, 0.25, 0.60, 0.40),
    };

    let benefit = mb;
    let costrisk: Vec<f64> = (0..n)
        .map(|i| {
            1.0 - (w_t * tb[i] + w_mem * memb[i] + w_lat * latb[i] + w_r * rb[i] + w_rob * robb[i])
        })
        .collect();

    let tie_keys: Vec<TieKey<'_>> = active_idx
        .iter()
        .map(|&orig| {
            let c = &front[orig];
            TieKey {
                metric: q_metric(c.metric, m_tie_scale),
                risk: q_val(c.risk_penalty, 3),
                rob: q_val(c.robustness_drop, 4),
                mem: q_val(c.peak_mem_mb, 1),
                lat: q_val(c.latency_ms_per_row, 1),
                time: q_val(c.train_time_s, 1),
                name: c.name.as_str(),
            }
        })
        .collect();

    let best_from_candidates = |indices: &[usize]| -> usize {
        *indices
            .iter()
            .min_by(|&&a, &&b| cmp_tie_key(&tie_keys[a], &tie_keys[b]))
            .unwrap()
    };

    if pref != "balanced" {
        let scores: Vec<f64> = (0..n)
            .map(|i| w_ben * benefit[i] - w_cost * costrisk[i])
            .collect();
        let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let near_best: Vec<usize> = scores
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| if s >= max_s - 0.015 { Some(i) } else { None })
            .collect();
        return Ok(active_idx[best_from_candidates(&near_best)]);
    }

    // Extreme anchors (deterministic)
    let a_idx = (0..n)
        .min_by(|&i, &j| {
            cmp_f64_total(
                -round_decimals(benefit[i], 12),
                -round_decimals(benefit[j], 12),
            )
            .then_with(|| {
                cmp_f64_total(
                    round_decimals(costrisk[i], 12),
                    round_decimals(costrisk[j], 12),
                )
            })
            .then_with(|| cmp_tie_key(&tie_keys[i], &tie_keys[j]))
        })
        .unwrap();

    let b_idx = (0..n)
        .min_by(|&i, &j| {
            cmp_f64_total(
                round_decimals(costrisk[i], 12),
                round_decimals(costrisk[j], 12),
            )
            .then_with(|| {
                cmp_f64_total(
                    -round_decimals(benefit[i], 12),
                    -round_decimals(benefit[j], 12),
                )
            })
            .then_with(|| cmp_tie_key(&tie_keys[i], &tie_keys[j]))
        })
        .unwrap();

    if n >= 3 && a_idx != b_idx {
        let ax = benefit[a_idx];
        let ay = costrisk[a_idx];
        let db = benefit[b_idx] - ax;
        let dc = costrisk[b_idx] - ay;
        let ab_norm = db.hypot(dc);
        if db.abs() >= 0.05 && dc.abs() >= 0.08 && ab_norm >= 0.05 {
            let cross_u = db * (0.0 - ay) - dc * (1.0 - ax);
            let orient = if cross_u >= 0.0 { 1.0 } else { -1.0 };
            let sdists: Vec<f64> = (0..n)
                .map(|i| orient * (db * (costrisk[i] - ay) - dc * (benefit[i] - ax)) / ab_norm)
                .collect();
            let max_sd = sdists.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if max_sd > 0.01 {
                let near_best: Vec<usize> = sdists
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &sd)| if sd >= max_sd - 0.015 { Some(i) } else { None })
                    .collect();
                return Ok(active_idx[best_from_candidates(&near_best)]);
            }
        }
    }

    let udists: Vec<f64> = (0..n)
        .map(|i| (w_ben * (1.0 - benefit[i]).powi(2) + w_cost * costrisk[i].powi(2)).sqrt())
        .collect();
    let min_u = udists.iter().copied().fold(f64::INFINITY, f64::min);
    let near_best: Vec<usize> = udists
        .iter()
        .enumerate()
        .filter_map(|(i, &u)| if u <= min_u + 0.015 { Some(i) } else { None })
        .collect();
    Ok(active_idx[best_from_candidates(&near_best)])
}

/// Exact 6-objective fixed-point integer Pareto dominance matching
/// `lean/AcdsoFormal/Autoresearch.lean` (`AcdsoFormal.Pareto.dominatesBool`).
///
/// Tuple layout: `[metric, train_time, peak_mem, latency, risk_penalty, robustness_drop]`
/// where `metric` is maximized and the 5 cost/risk dimensions are minimized.
#[inline]
pub fn autoresearch_dominates_fp(a: &[i64; 6], b: &[i64; 6]) -> bool {
    let weakly_better = b[0] <= a[0]
        && a[1] <= b[1]
        && a[2] <= b[2]
        && a[3] <= b[3]
        && a[4] <= b[4]
        && a[5] <= b[5];
    if !weakly_better {
        return false;
    }
    b[0] < a[0] || a[1] < b[1] || a[2] < b[2] || a[3] < b[3] || a[4] < b[4] || a[5] < b[5]
}

/// Exact 5-bound fixed-point budget feasibility check matching
/// `lean/AcdsoFormal/Autoresearch.lean` (`arFeasibleBool`).
///
/// `bounds` layout: `[max_train_time, max_peak_mem, max_latency, max_risk_penalty, max_robustness_drop]`.
#[inline]
pub fn autoresearch_feasible_fp(cand: &[i64; 6], bounds: &[i64; 5]) -> bool {
    cand[1] <= bounds[0]
        && cand[2] <= bounds[1]
        && cand[3] <= bounds[2]
        && cand[4] <= bounds[3]
        && cand[5] <= bounds[4]
}

/// Return indices of all non-dominated 6-objective fixed-point candidates (preserving order).
/// Parallelized with Rayon for large candidate pools (`n >= 64`).
pub fn autoresearch_frontier_indices_fp(points: &[[i64; 6]]) -> Vec<usize> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n < 64 {
        let mut front = Vec::with_capacity(n);
        for i in 0..n {
            let mut dom = false;
            for j in 0..n {
                if i != j && autoresearch_dominates_fp(&points[j], &points[i]) {
                    dom = true;
                    break;
                }
            }
            if !dom {
                front.push(i);
            }
        }
        return front;
    }
    let flags: Vec<bool> = (0..n)
        .into_par_iter()
        .map(|i| {
            for j in 0..n {
                if i != j && autoresearch_dominates_fp(&points[j], &points[i]) {
                    return false;
                }
            }
            true
        })
        .collect();
    flags
        .into_iter()
        .enumerate()
        .filter_map(|(i, keep)| if keep { Some(i) } else { None })
        .collect()
}

#[cfg(test)]
mod autoresearch_fp_tests {
    use super::*;

    #[test]
    fn test_fixed_point_dominance_and_frontier_lean_parity() {
        let a = [900_000, 1_000_000, 50_000_000, 500_000, 100_000, 20_000];
        let b = [850_000, 1_500_000, 60_000_000, 800_000, 150_000, 40_000];
        let c = [950_000, 5_000_000, 80_000_000, 900_000, 120_000, 30_000];

        // Irreflexive, asymmetric, transitive
        assert!(!autoresearch_dominates_fp(&a, &a));
        assert!(autoresearch_dominates_fp(&a, &b));
        assert!(!autoresearch_dominates_fp(&b, &a));
        assert!(!autoresearch_dominates_fp(&a, &c));
        assert!(!autoresearch_dominates_fp(&c, &a));

        let bounds = [10_000_000, 100_000_000, 2_000_000, 500_000, 100_000];
        assert!(autoresearch_feasible_fp(&a, &bounds));
        let infeasible = [990_000, 20_000_000, 50_000_000, 500_000, 100_000, 20_000];
        assert!(!autoresearch_feasible_fp(&infeasible, &bounds));

        let front = autoresearch_frontier_indices_fp(&[a, b, c]);
        assert_eq!(front, vec![0, 2]);
    }
}
