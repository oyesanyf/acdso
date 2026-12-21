//! Rayon-parallelized evaluation kernels for Survival (Harrell's C-index),
//! Learning-to-Rank (`NDCG@k`), and Clustering (Silhouette & Davies-Bouldin).

use rayon::prelude::*;
use std::collections::HashMap;

struct FenwickTree {
    size: usize,
    tree: Vec<i64>,
}

impl FenwickTree {
    fn new(size: usize) -> Self {
        Self {
            size,
            tree: vec![0_i64; size + 1],
        }
    }

    #[inline]
    fn add(&mut self, mut idx: usize, delta: i64) {
        while idx <= self.size {
            self.tree[idx] += delta;
            idx += idx.isolate_lowest_one();
        }
    }

    #[inline]
    fn query(&self, mut idx: usize) -> i64 {
        let mut s = 0_i64;
        while idx > 0 {
            s += self.tree[idx];
            idx -= idx.isolate_lowest_one();
        }
        s
    }
}

/// Harrell's concordance index in O(n log n) via a descending-time Fenwick tree.
/// Matches `src/acdso/survival.py::concordance_index` bit-for-bit.
pub fn concordance_index(
    event_times: &[f64],
    predicted_scores: &[f64],
    event_observed: &[i64],
) -> f64 {
    let n = event_times.len();
    if n < 2 || n != predicted_scores.len() || n != event_observed.len() {
        return 0.5;
    }
    if !event_observed.contains(&1) {
        return 0.5;
    }

    // Rank-compress predicted_scores (1-based)
    let mut score_idx: Vec<usize> = (0..n).collect();
    score_idx.sort_by(|&a, &b| predicted_scores[a].total_cmp(&predicted_scores[b]));

    let mut ranks_1b = vec![0_usize; n];
    let mut cur_rank = 1_usize;
    ranks_1b[score_idx[0]] = 1;
    for k in 1..n {
        if predicted_scores[score_idx[k]].total_cmp(&predicted_scores[score_idx[k - 1]])
            != std::cmp::Ordering::Equal
        {
            cur_rank += 1;
        }
        ranks_1b[score_idx[k]] = cur_rank;
    }

    let mut bit = FenwickTree::new(cur_rank);
    let mut freq = vec![0_i64; cur_rank + 1];

    // Descending time order (stable)
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        event_times[b]
            .total_cmp(&event_times[a])
            .then_with(|| a.cmp(&b))
    });

    let mut concordant = 0.0_f64;
    let mut comparable = 0_i64;
    let mut total_in_tree = 0_i64;

    let mut start = 0;
    while start < n {
        let t_val = event_times[order[start]];
        let mut end = start + 1;
        while end < n && event_times[order[end]].total_cmp(&t_val) == std::cmp::Ordering::Equal {
            end += 1;
        }
        let block = &order[start..end];

        // 1) Censored subjects at time t enter risk set first
        for &j in block {
            if event_observed[j] == 0 {
                let r = ranks_1b[j];
                bit.add(r, 1);
                freq[r] += 1;
                total_in_tree += 1;
            }
        }

        // 2) Query events at time t against all j currently in the tree
        for &i in block {
            if event_observed[i] == 1 {
                let r = ranks_1b[i];
                let n_lt = bit.query(r - 1);
                let n_eq = freq[r];
                concordant += (n_lt as f64) + 0.5 * (n_eq as f64);
                comparable += total_in_tree;
            }
        }

        // 3) Insert events at time t after querying
        for &i in block {
            if event_observed[i] == 1 {
                let r = ranks_1b[i];
                bit.add(r, 1);
                freq[r] += 1;
                total_in_tree += 1;
            }
        }

        start = end;
    }

    if comparable == 0 {
        0.5
    } else {
        concordant / (comparable as f64)
    }
}

/// Tie-aware exponential-gain NDCG@k for a single query group (`src/acdso/ranking.py`).
pub fn query_ndcg_at_k(rel: &[f64], scr: &[f64], k: Option<usize>) -> f64 {
    let m = rel.len();
    if m == 0 || m != scr.len() {
        return 0.0;
    }
    let eff_k = match k {
        Some(kv) => kv.min(m),
        None => m,
    };
    if eff_k < 1 {
        return 0.0;
    }

    let mut ideal = rel.to_vec();
    ideal.sort_by(|a, b| b.total_cmp(a));
    let mut idcg = 0.0_f64;
    for (rank, &val) in ideal.iter().enumerate().take(eff_k) {
        let disc = ((rank as f64) + 2.0).log2();
        idcg += (2.0_f64.powf(val) - 1.0) / disc;
    }
    if !idcg.is_finite() || idcg <= 0.0 {
        return 0.0;
    }

    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| scr[b].total_cmp(&scr[a]).then_with(|| a.cmp(&b)));

    let s_sorted: Vec<f64> = order.iter().map(|&idx| scr[idx]).collect();
    let mut gains: Vec<f64> = order
        .iter()
        .map(|&idx| 2.0_f64.powf(rel[idx]) - 1.0)
        .collect();

    let mut i = 0;
    while i < m {
        let mut j = i + 1;
        while j < m && (s_sorted[j] - s_sorted[i]).abs() <= 1e-12 {
            j += 1;
        }
        if j - i > 1 {
            let avg = gains[i..j].iter().sum::<f64>() / ((j - i) as f64);
            for g in &mut gains[i..j] {
                *g = avg;
            }
        }
        i = j;
    }

    let mut dcg = 0.0_f64;
    for (rank, &g) in gains.iter().enumerate().take(eff_k) {
        let disc = ((rank as f64) + 2.0).log2();
        dcg += g / disc;
    }

    let val = dcg / idcg;
    if !val.is_finite() {
        0.0
    } else {
        val.clamp(0.0, 1.0)
    }
}

/// Mean per-query NDCG@k parallelized across query groups.
pub fn ndcg_at_k_grouped(
    rel: &[f64],
    scr: &[f64],
    group_codes: Option<&[i64]>,
    k: Option<usize>,
) -> f64 {
    let Some(codes) = group_codes else {
        return query_ndcg_at_k(rel, scr, k);
    };
    let n = rel.len();
    if n == 0 || n != scr.len() || n != codes.len() {
        return 0.0;
    }

    let mut buckets: HashMap<i64, (Vec<f64>, Vec<f64>)> = HashMap::new();
    for i in 0..n {
        let entry = buckets.entry(codes[i]).or_default();
        entry.0.push(rel[i]);
        entry.1.push(scr[i]);
    }
    let groups_vec: Vec<(Vec<f64>, Vec<f64>)> = buckets.into_values().collect();
    if groups_vec.is_empty() {
        return 0.0;
    }

    let sum: f64 = groups_vec
        .par_iter()
        .map(|(r, s)| query_ndcg_at_k(r, s, k))
        .sum();
    sum / (groups_vec.len() as f64)
}

#[inline]
fn sq_euclidean(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for k in 0..a.len() {
        let d = a[k] - b[k];
        s += d * d;
    }
    s
}

/// Rayon-parallelized Euclidean Silhouette score for clustering evaluation.
pub fn silhouette_score_euclidean(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    labels: &[i64],
) -> Result<f64, String> {
    if n_rows < 2 || n_cols == 0 || data.len() < n_rows * n_cols || labels.len() != n_rows {
        return Err("Invalid dimensions for silhouette_score_euclidean".to_string());
    }

    let mut cluster_members: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, &lbl) in labels.iter().enumerate() {
        cluster_members.entry(lbl).or_default().push(i);
    }
    let n_clusters = cluster_members.len();
    if n_clusters < 2 || n_clusters >= n_rows {
        return Err(format!(
            "Number of labels ({n_clusters}) must be in [2, n_samples - 1]"
        ));
    }

    let clusters: Vec<(i64, Vec<usize>)> = cluster_members.into_iter().collect();

    let total: f64 = (0..n_rows)
        .into_par_iter()
        .map(|i| {
            let my_lbl = labels[i];
            let row_i = &data[i * n_cols..(i + 1) * n_cols];
            let mut a_i = 0.0_f64;
            let mut b_i = f64::INFINITY;
            let mut singleton = false;

            for (lbl, members) in &clusters {
                if *lbl == my_lbl {
                    if members.len() <= 1 {
                        singleton = true;
                    } else {
                        let mut sum_d = 0.0_f64;
                        for &j in members {
                            if j != i {
                                sum_d +=
                                    sq_euclidean(row_i, &data[j * n_cols..(j + 1) * n_cols]).sqrt();
                            }
                        }
                        a_i = sum_d / ((members.len() - 1) as f64);
                    }
                } else {
                    let mut sum_d = 0.0_f64;
                    for &j in members {
                        sum_d += sq_euclidean(row_i, &data[j * n_cols..(j + 1) * n_cols]).sqrt();
                    }
                    let mean_d = sum_d / (members.len() as f64);
                    if mean_d < b_i {
                        b_i = mean_d;
                    }
                }
            }

            if singleton {
                return 0.0;
            }
            let denom = a_i.max(b_i);
            if denom <= 0.0 {
                0.0
            } else {
                (b_i - a_i) / denom
            }
        })
        .sum();

    Ok(total / (n_rows as f64))
}

/// Rayon-parallelized Davies-Bouldin clustering index (lower is better).
pub fn davies_bouldin_score(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    labels: &[i64],
) -> Result<f64, String> {
    if n_rows < 2 || n_cols == 0 || data.len() < n_rows * n_cols || labels.len() != n_rows {
        return Err("Invalid dimensions for davies_bouldin_score".to_string());
    }

    let mut cluster_members: HashMap<i64, Vec<usize>> = HashMap::new();
    for (i, &lbl) in labels.iter().enumerate() {
        cluster_members.entry(lbl).or_default().push(i);
    }
    let k = cluster_members.len();
    if k < 2 || k >= n_rows {
        return Err(format!(
            "Number of labels ({k}) must be in [2, n_samples - 1]"
        ));
    }

    let clusters: Vec<Vec<usize>> = cluster_members.into_values().collect();
    let centroids_and_s: Vec<(Vec<f64>, f64)> = clusters
        .par_iter()
        .map(|members| {
            let mut centroid = vec![0.0_f64; n_cols];
            for &i in members {
                let row = &data[i * n_cols..(i + 1) * n_cols];
                for c in 0..n_cols {
                    centroid[c] += row[c];
                }
            }
            let inv = 1.0 / (members.len() as f64);
            for v in &mut centroid {
                *v *= inv;
            }
            let mut scatter = 0.0_f64;
            for &i in members {
                scatter += sq_euclidean(&data[i * n_cols..(i + 1) * n_cols], &centroid).sqrt();
            }
            (centroid, scatter * inv)
        })
        .collect();

    let mut total_r = 0.0_f64;
    for i in 0..k {
        let mut max_rij = 0.0_f64;
        for j in 0..k {
            if i == j {
                continue;
            }
            let dist = sq_euclidean(&centroids_and_s[i].0, &centroids_and_s[j].0).sqrt();
            let rij = if dist <= 1e-15 {
                0.0
            } else {
                (centroids_and_s[i].1 + centroids_and_s[j].1) / dist
            };
            if rij > max_rij {
                max_rij = rij;
            }
        }
        total_r += max_rij;
    }

    Ok(total_r / (k as f64))
}
