//! Rayon-parallelized VIF multicollinearity & Pearson correlation kernels.
//!
//! Pure Rust numerical linear algebra (Cholesky with Jacobi eigendecomposition fallback)
//! so builds remain 100% hermetic across Windows, macOS, and Linux with zero external BLAS links.

use rayon::prelude::*;

/// Compute median of a non-empty finite slice (mutates `buf` via `select_nth_unstable`).
fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let cmp = |a: &f64, b: &f64| a.total_cmp(b);
    let (_, hi, _) = buf.select_nth_unstable_by(mid, cmp);
    let hi_val = *hi;
    if n % 2 == 1 {
        hi_val
    } else {
        let lo_val = buf[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo_val + hi_val)
    }
}

/// Cholesky factorization `A = L * L^T` for symmetric positive-definite `d x d` row-major matrix.
fn cholesky(a: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0_f64; d * d];
    for i in 0..d {
        for j in 0..=i {
            let mut sum = a[i * d + j];
            for k in 0..j {
                sum -= l[i * d + k] * l[j * d + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return None;
                }
                l[i * d + j] = sum.sqrt();
            } else {
                let diag = l[j * d + j];
                if diag.abs() <= 1e-15 {
                    return None;
                }
                l[i * d + j] = sum / diag;
            }
        }
    }
    Some(l)
}

/// Compute diagonal of `(L * L^T)^-1` via forward substitution `L * X = I`.
fn cholesky_inv_diag(l: &[f64], d: usize) -> Vec<f64> {
    // Column j of inv(L) only depends on rows >= j, parallelizable across j
    (0..d)
        .into_par_iter()
        .map(|j| {
            let mut col = vec![0.0_f64; d];
            col[j] = 1.0 / l[j * d + j];
            let mut sq_sum = col[j] * col[j];
            for i in (j + 1)..d {
                let mut sum = 0.0_f64;
                for k in j..i {
                    sum += l[i * d + k] * col[k];
                }
                let val = -sum / l[i * d + i];
                col[i] = val;
                sq_sum += val * val;
            }
            sq_sum
        })
        .collect()
}

/// Fallback symmetric Jacobi eigendecomposition for singular/near-singular correlation matrices.
fn jacobi_vifs(corr: &[f64], d: usize, reg: f64) -> Vec<f64> {
    let mut a = corr.to_vec();
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }

    let max_sweeps = 64 * d.max(1);
    for _ in 0..max_sweeps {
        let mut p = 0;
        let mut q = 1;
        let mut max_off = 0.0_f64;
        for i in 0..d {
            for j in (i + 1)..d {
                let val = a[i * d + j].abs();
                if val > max_off {
                    max_off = val;
                    p = i;
                    q = j;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
        let app = a[p * d + p];
        let aqq = a[q * d + q];
        let apq = a[p * d + q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;

        for k in 0..d {
            if k != p && k != q {
                let akp = a[k * d + p];
                let akq = a[k * d + q];
                let np = c * akp - s * akq;
                let nq = s * akp + c * akq;
                a[k * d + p] = np;
                a[p * d + k] = np;
                a[k * d + q] = nq;
                a[q * d + k] = nq;
            }
        }
        a[p * d + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q * d + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p * d + q] = 0.0;
        a[q * d + p] = 0.0;

        for k in 0..d {
            let vkp = v[k * d + p];
            let vkq = v[k * d + q];
            v[k * d + p] = c * vkp - s * vkq;
            v[k * d + q] = s * vkp + c * vkq;
        }
    }

    let inv_eig: Vec<f64> = (0..d).map(|i| 1.0 / a[i * d + i].max(reg)).collect();
    (0..d)
        .map(|i| {
            let mut s = 0.0;
            for j in 0..d {
                let vij = v[i * d + j];
                s += vij * vij * inv_eig[j];
            }
            s
        })
        .collect()
}

/// Compute VIF statistics matching `src/acdso/risk.py::_vif_numeric`.
///
/// `data` is row-major (`n_rows x n_cols`).
/// Returns `(vif_max, vifs_for_kept_cols, high_vif_original_col_indices)`.
pub fn compute_vif_numeric(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
) -> (f64, Vec<f64>, Vec<usize>) {
    if n_rows < 3 || n_cols < 2 || data.len() < n_rows * n_cols {
        return (1.0, Vec::new(), Vec::new());
    }

    // Parallel per-column extraction, median imputation, and standardization
    let std_cols: Vec<Option<(usize, Vec<f64>)>> = (0..n_cols)
        .into_par_iter()
        .map(|c| {
            let mut finite_vals = Vec::with_capacity(n_rows);
            for r in 0..n_rows {
                let v = data[r * n_cols + c];
                if v.is_finite() {
                    finite_vals.push(v);
                }
            }
            let med = if finite_vals.is_empty() {
                0.0
            } else {
                median_in_place(&mut finite_vals)
            };

            let mut col = Vec::with_capacity(n_rows);
            let mut sum = 0.0_f64;
            for r in 0..n_rows {
                let v = data[r * n_cols + c];
                let clean = if v.is_finite() { v } else { med };
                col.push(clean);
                sum += clean;
            }
            let mean = sum / (n_rows as f64);
            let mut var_sum = 0.0_f64;
            for v in &mut col {
                *v -= mean;
                var_sum += *v * *v;
            }
            let std = (var_sum / (n_rows as f64)).sqrt();
            if std <= 1e-12 || !std.is_finite() {
                return None;
            }
            let inv_std = 1.0 / std;
            for v in &mut col {
                *v *= inv_std;
            }
            Some((c, col))
        })
        .collect();

    let kept: Vec<(usize, Vec<f64>)> = std_cols.into_iter().flatten().collect();
    let d = kept.len();
    if d < 2 {
        return (1.0, Vec::new(), Vec::new());
    }

    let inv_n = 1.0 / (n_rows as f64);
    let pairs: Vec<(usize, usize)> = (0..d)
        .flat_map(|i| ((i + 1)..d).map(move |j| (i, j)))
        .collect();

    let pair_corrs: Vec<(usize, usize, f64)> = pairs
        .into_par_iter()
        .map(|(i, j)| {
            let ci = &kept[i].1;
            let cj = &kept[j].1;
            let mut dot = 0.0_f64;
            for k in 0..n_rows {
                dot += ci[k] * cj[k];
            }
            (i, j, dot * inv_n)
        })
        .collect();

    let mut corr = vec![0.0_f64; d * d];
    for i in 0..d {
        corr[i * d + i] = 1.0;
    }
    for (i, j, val) in pair_corrs {
        corr[i * d + j] = val;
        corr[j * d + i] = val;
    }

    let reg = 1e-6_f64;
    let mut corr_reg = corr.clone();
    for i in 0..d {
        corr_reg[i * d + i] += reg;
    }

    let raw_vifs = match cholesky(&corr_reg, d) {
        Some(l) => cholesky_inv_diag(&l, d),
        None => jacobi_vifs(&corr, d, reg),
    };

    let mut vifs = Vec::with_capacity(d);
    let mut high = Vec::new();
    let mut vif_max = 1.0_f64;
    for (k_idx, &v) in raw_vifs.iter().enumerate() {
        let clamped = if v.is_finite() {
            v.clamp(1.0, 1e6)
        } else {
            1e6
        };
        vifs.push(clamped);
        if clamped > vif_max {
            vif_max = clamped;
        }
        if clamped >= 10.0 {
            high.push(kept[k_idx].0);
        }
    }

    (vif_max, vifs, high)
}

/// Compute pairwise Pearson correlations whose `|r| >= threshold` in parallel.
pub fn pearson_corr_pairs(
    data: &[f64],
    n_rows: usize,
    n_cols: usize,
    threshold: f64,
) -> Vec<(usize, usize, f64)> {
    if n_rows < 3 || n_cols < 2 || data.len() < n_rows * n_cols {
        return Vec::new();
    }

    let pairs: Vec<(usize, usize)> = (0..n_cols)
        .flat_map(|i| ((i + 1)..n_cols).map(move |j| (i, j)))
        .collect();

    let mut out: Vec<(usize, usize, f64)> = pairs
        .into_par_iter()
        .filter_map(|(i, j)| {
            let mut n = 0_usize;
            let mut sx = 0.0_f64;
            let mut sy = 0.0_f64;
            for r in 0..n_rows {
                let x = data[r * n_cols + i];
                let y = data[r * n_cols + j];
                if x.is_finite() && y.is_finite() {
                    sx += x;
                    sy += y;
                    n += 1;
                }
            }
            if n < 3 {
                return None;
            }
            let mx = sx / (n as f64);
            let my = sy / (n as f64);
            let mut num = 0.0_f64;
            let mut dx2 = 0.0_f64;
            let mut dy2 = 0.0_f64;
            for r in 0..n_rows {
                let x = data[r * n_cols + i];
                let y = data[r * n_cols + j];
                if x.is_finite() && y.is_finite() {
                    let dx = x - mx;
                    let dy = y - my;
                    num += dx * dy;
                    dx2 += dx * dx;
                    dy2 += dy * dy;
                }
            }
            let denom = (dx2 * dy2).sqrt();
            if denom <= 1e-15 {
                return None;
            }
            let corr = (num / denom).clamp(-1.0, 1.0);
            if corr.abs() >= threshold {
                Some((i, j, corr))
            } else {
                None
            }
        })
        .collect();

    out.sort_by(|a, b| {
        b.2.abs()
            .total_cmp(&a.2.abs())
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });
    out
}
