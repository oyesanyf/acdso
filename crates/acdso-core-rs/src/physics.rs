//! Rayon-parallelized native Rust physics kernels for ACDSO.
//!
//! Strictly zero-`unsafe` implementation providing:
//! - Symplectic Hamiltonian integrators (2nd-order Velocity Verlet and 4th-order
//!   Yoshida) for separable mechanical/orbital systems with exact energy &
//!   angular-momentum drift diagnostics.
//! - Parallel postfix (RPN) symbolic expression batch evaluation for symbolic
//!   regression / closed-form equation discovery.
//! - Heteroscedastic weighted goodness-of-fit (`chi2`, reduced `chi2_nu`,
//!   weighted `R^2`) for measurement error bars.

use rayon::prelude::*;

/// Output of a 1D symplectic harmonic oscillator integration.
#[derive(Debug, Clone)]
pub struct HarmonicTrajectory {
    pub times: Vec<f64>,
    pub q: Vec<f64>,
    pub p: Vec<f64>,
    pub energy: Vec<f64>,
    pub initial_energy: f64,
    pub max_abs_energy_drift: f64,
    pub max_rel_energy_drift: f64,
}

/// Output of a 2D symplectic Kepler two-body orbital integration.
#[derive(Debug, Clone)]
pub struct KeplerTrajectory {
    pub times: Vec<f64>,
    pub qx: Vec<f64>,
    pub qy: Vec<f64>,
    pub px: Vec<f64>,
    pub py: Vec<f64>,
    pub energy: Vec<f64>,
    pub angular_momentum: Vec<f64>,
    pub initial_energy: f64,
    pub initial_angular_momentum: f64,
    pub max_rel_energy_drift: f64,
    pub max_abs_ang_mom_drift: f64,
}

/// Weighted goodness-of-fit diagnostics under per-row measurement error bars.
#[derive(Debug, Clone)]
pub struct WeightedChi2Stats {
    pub chi2: f64,
    pub dof: usize,
    pub reduced_chi2: f64,
    pub weighted_mse: f64,
    pub weighted_r2: f64,
    pub n_valid: usize,
}

/// Yoshida 4th-order symplectic splitting coefficients (1990).
fn yoshida4_coeffs() -> ([f64; 4], [f64; 3]) {
    let cbrt2 = 2.0_f64.cbrt();
    let w1 = 1.0 / (2.0 - cbrt2);
    let w0 = -cbrt2 * w1;
    let c = [w1 / 2.0, (w0 + w1) / 2.0, (w0 + w1) / 2.0, w1 / 2.0];
    let d = [w1, w0, w1];
    (c, d)
}

#[inline]
fn harmonic_energy(q: f64, p: f64, omega2: f64) -> f64 {
    0.5 * (p * p + omega2 * q * q)
}

/// Symplectic integration of the 1D harmonic oscillator `H(q, p) = 0.5 * (p^2 + omega^2 * q^2)`.
///
/// Supported methods: `"verlet"` (2nd-order Velocity Verlet) and `"yoshida4"` (4th-order Yoshida).
pub fn symplectic_integrate_harmonic(
    q0: f64,
    p0: f64,
    omega: f64,
    dt: f64,
    steps: usize,
    method: &str,
) -> Result<HarmonicTrajectory, String> {
    if !q0.is_finite() || !p0.is_finite() || !omega.is_finite() || omega <= 0.0 {
        return Err("q0, p0 must be finite and omega must be finite and > 0".to_string());
    }
    if !dt.is_finite() || dt <= 0.0 {
        return Err("dt must be finite and > 0".to_string());
    }
    if steps == 0 {
        return Err("steps must be >= 1".to_string());
    }
    let m_norm = method.trim().to_ascii_lowercase();
    if m_norm != "verlet" && m_norm != "yoshida4" {
        return Err(format!(
            "Unsupported symplectic method '{method}'; expected 'verlet' or 'yoshida4'"
        ));
    }

    let omega2 = omega * omega;
    let total = steps + 1;
    let mut times = Vec::with_capacity(total);
    let mut qs = Vec::with_capacity(total);
    let mut ps = Vec::with_capacity(total);
    let mut energies = Vec::with_capacity(total);

    let mut q = q0;
    let mut p = p0;
    let e0 = harmonic_energy(q, p, omega2);
    let mut max_abs_drift = 0.0_f64;

    times.push(0.0);
    qs.push(q);
    ps.push(p);
    energies.push(e0);

    let (yc, yd) = yoshida4_coeffs();

    for step in 1..=steps {
        if m_norm == "verlet" {
            let p_half = p - 0.5 * dt * omega2 * q;
            q += dt * p_half;
            p = p_half - 0.5 * dt * omega2 * q;
        } else {
            // 4th-order Yoshida drift-kick composition
            q += yc[0] * dt * p;
            p -= yd[0] * dt * omega2 * q;
            q += yc[1] * dt * p;
            p -= yd[1] * dt * omega2 * q;
            q += yc[2] * dt * p;
            p -= yd[2] * dt * omega2 * q;
            q += yc[3] * dt * p;
        }
        let e = harmonic_energy(q, p, omega2);
        let drift = (e - e0).abs();
        if drift > max_abs_drift {
            max_abs_drift = drift;
        }
        times.push((step as f64) * dt);
        qs.push(q);
        ps.push(p);
        energies.push(e);
    }

    let max_rel_drift = if e0.abs() > 1e-15 {
        max_abs_drift / e0.abs()
    } else {
        max_abs_drift
    };

    Ok(HarmonicTrajectory {
        times,
        q: qs,
        p: ps,
        energy: energies,
        initial_energy: e0,
        max_abs_energy_drift: max_abs_drift,
        max_rel_energy_drift: max_rel_drift,
    })
}

#[inline]
fn kepler_accel(qx: f64, qy: f64, mu: f64) -> (f64, f64) {
    let r2 = qx * qx + qy * qy;
    let r = r2.sqrt().max(1e-12);
    let inv_r3 = mu / (r * r * r);
    (-inv_r3 * qx, -inv_r3 * qy)
}

#[inline]
fn kepler_energy(qx: f64, qy: f64, px: f64, py: f64, mu: f64) -> f64 {
    let r = (qx * qx + qy * qy).sqrt().max(1e-12);
    0.5 * (px * px + py * py) - mu / r
}

/// Symplectic integration of the 2D gravitational Kepler problem `H = 0.5*|p|^2 - mu/|q|`.
///
/// Preserves both symplectic structure (bounded oscillatory energy error) and exact
/// angular momentum `L = qx*py - qy*px` to machine precision.
#[allow(clippy::too_many_arguments)]
pub fn symplectic_integrate_kepler(
    qx0: f64,
    qy0: f64,
    px0: f64,
    py0: f64,
    mu: f64,
    dt: f64,
    steps: usize,
    method: &str,
) -> Result<KeplerTrajectory, String> {
    if ![qx0, qy0, px0, py0, mu, dt].iter().all(|v| v.is_finite()) {
        return Err("All Kepler initial state and parameters must be finite".to_string());
    }
    if mu <= 0.0 || dt <= 0.0 || steps == 0 {
        return Err("mu > 0, dt > 0, and steps >= 1 are required".to_string());
    }
    if qx0 * qx0 + qy0 * qy0 <= 1e-24 {
        return Err("Initial orbital radius must be strictly positive".to_string());
    }
    let m_norm = method.trim().to_ascii_lowercase();
    if m_norm != "verlet" && m_norm != "yoshida4" {
        return Err(format!(
            "Unsupported symplectic method '{method}'; expected 'verlet' or 'yoshida4'"
        ));
    }

    let total = steps + 1;
    let mut times = Vec::with_capacity(total);
    let mut qxs = Vec::with_capacity(total);
    let mut qys = Vec::with_capacity(total);
    let mut pxs = Vec::with_capacity(total);
    let mut pys = Vec::with_capacity(total);
    let mut energies = Vec::with_capacity(total);
    let mut ang_moms = Vec::with_capacity(total);

    let (mut qx, mut qy, mut px, mut py) = (qx0, qy0, px0, py0);
    let e0 = kepler_energy(qx, qy, px, py, mu);
    let l0 = qx * py - qy * px;
    let mut max_e_drift = 0.0_f64;
    let mut max_l_drift = 0.0_f64;

    times.push(0.0);
    qxs.push(qx);
    qys.push(qy);
    pxs.push(px);
    pys.push(py);
    energies.push(e0);
    ang_moms.push(l0);

    let (yc, yd) = yoshida4_coeffs();

    for step in 1..=steps {
        if m_norm == "verlet" {
            let (ax, ay) = kepler_accel(qx, qy, mu);
            let px_half = px + 0.5 * dt * ax;
            let py_half = py + 0.5 * dt * ay;
            qx += dt * px_half;
            qy += dt * py_half;
            let (ax2, ay2) = kepler_accel(qx, qy, mu);
            px = px_half + 0.5 * dt * ax2;
            py = py_half + 0.5 * dt * ay2;
        } else {
            qx += yc[0] * dt * px;
            qy += yc[0] * dt * py;
            let (ax0, ay0) = kepler_accel(qx, qy, mu);
            px += yd[0] * dt * ax0;
            py += yd[0] * dt * ay0;

            qx += yc[1] * dt * px;
            qy += yc[1] * dt * py;
            let (ax1, ay1) = kepler_accel(qx, qy, mu);
            px += yd[1] * dt * ax1;
            py += yd[1] * dt * ay1;

            qx += yc[2] * dt * px;
            qy += yc[2] * dt * py;
            let (ax2, ay2) = kepler_accel(qx, qy, mu);
            px += yd[2] * dt * ax2;
            py += yd[2] * dt * ay2;

            qx += yc[3] * dt * px;
            qy += yc[3] * dt * py;
        }

        let e = kepler_energy(qx, qy, px, py, mu);
        let l = qx * py - qy * px;
        let ed = (e - e0).abs();
        let ld = (l - l0).abs();
        if ed > max_e_drift {
            max_e_drift = ed;
        }
        if ld > max_l_drift {
            max_l_drift = ld;
        }

        times.push((step as f64) * dt);
        qxs.push(qx);
        qys.push(qy);
        pxs.push(px);
        pys.push(py);
        energies.push(e);
        ang_moms.push(l);
    }

    let max_rel_e = if e0.abs() > 1e-15 {
        max_e_drift / e0.abs()
    } else {
        max_e_drift
    };

    Ok(KeplerTrajectory {
        times,
        qx: qxs,
        qy: qys,
        px: pxs,
        py: pys,
        energy: energies,
        angular_momentum: ang_moms,
        initial_energy: e0,
        initial_angular_momentum: l0,
        max_rel_energy_drift: max_rel_e,
        max_abs_ang_mom_drift: max_l_drift,
    })
}

/// RPN bytecode instruction for parallel symbolic expression evaluation.
///
/// Encoding as `(opcode: u8, payload: f64)`:
/// - `0`: push feature column `payload as usize`
/// - `1`: push constant `payload`
/// - `2`: add (`a + b`)
/// - `3`: sub (`a - b`)
/// - `4`: mul (`a * b`)
/// - `5`: protected div (`a / b` if `|b| > 1e-12` else `NaN`)
/// - `6`: sin(`a`)
/// - `7`: cos(`a`)
/// - `8`: exp(`a.clamp(-40.0, 40.0)`)
/// - `9`: ln(`a`) if `a > 1e-12` else `NaN`
/// - `10`: sqrt(`a`) if `a >= 0.0` else `NaN`
/// - `11`: square (`a * a`)
/// - `12`: negate (`-a`)
fn eval_rpn_single(
    data_flat: &[f64],
    n_rows: usize,
    n_cols: usize,
    program: &[(u8, f64)],
) -> Result<Vec<f64>, String> {
    if program.is_empty() {
        return Err("Empty RPN program".to_string());
    }
    let mut out = vec![f64::NAN; n_rows];
    let mut stack = Vec::with_capacity(16);

    for (r, out_slot) in out.iter_mut().enumerate().take(n_rows) {
        stack.clear();
        let row_offset = r * n_cols;
        let mut valid = true;
        for &(op, val) in program {
            match op {
                0 => {
                    let idx = val as usize;
                    if idx >= n_cols {
                        return Err(format!(
                            "Feature index {idx} out of bounds (n_cols={n_cols})"
                        ));
                    }
                    stack.push(data_flat[row_offset + idx]);
                }
                1 => stack.push(val),
                2 => {
                    let b = stack.pop().ok_or("RPN stack underflow on add")?;
                    let a = stack.pop().ok_or("RPN stack underflow on add")?;
                    stack.push(a + b);
                }
                3 => {
                    let b = stack.pop().ok_or("RPN stack underflow on sub")?;
                    let a = stack.pop().ok_or("RPN stack underflow on sub")?;
                    stack.push(a - b);
                }
                4 => {
                    let b = stack.pop().ok_or("RPN stack underflow on mul")?;
                    let a = stack.pop().ok_or("RPN stack underflow on mul")?;
                    stack.push(a * b);
                }
                5 => {
                    let b = stack.pop().ok_or("RPN stack underflow on div")?;
                    let a = stack.pop().ok_or("RPN stack underflow on div")?;
                    if b.abs() <= 1e-12 {
                        valid = false;
                        break;
                    }
                    stack.push(a / b);
                }
                6 => {
                    let a = stack.pop().ok_or("RPN stack underflow on sin")?;
                    stack.push(a.sin());
                }
                7 => {
                    let a = stack.pop().ok_or("RPN stack underflow on cos")?;
                    stack.push(a.cos());
                }
                8 => {
                    let a = stack.pop().ok_or("RPN stack underflow on exp")?;
                    if a.abs() > 50.0 {
                        valid = false;
                        break;
                    }
                    stack.push(a.exp());
                }
                9 => {
                    let a = stack.pop().ok_or("RPN stack underflow on ln")?;
                    if a <= 1e-12 {
                        valid = false;
                        break;
                    }
                    stack.push(a.ln());
                }
                10 => {
                    let a = stack.pop().ok_or("RPN stack underflow on sqrt")?;
                    if a < 0.0 {
                        valid = false;
                        break;
                    }
                    stack.push(a.sqrt());
                }
                11 => {
                    let a = stack.pop().ok_or("RPN stack underflow on sq")?;
                    stack.push(a * a);
                }
                12 => {
                    let a = stack.pop().ok_or("RPN stack underflow on neg")?;
                    stack.push(-a);
                }
                _ => return Err(format!("Unsupported RPN opcode {op}")),
            }
        }
        if valid && stack.len() == 1 && stack[0].is_finite() {
            *out_slot = stack[0];
        } else if valid && stack.len() != 1 {
            return Err(format!(
                "Malformed RPN program: final stack size {} != 1",
                stack.len()
            ));
        }
    }
    Ok(out)
}

/// Evaluate a batch of RPN symbolic expression programs in parallel using Rayon.
pub fn eval_rpn_batch(
    data_flat: &[f64],
    n_rows: usize,
    n_cols: usize,
    programs: &[Vec<(u8, f64)>],
) -> Result<Vec<Vec<f64>>, String> {
    if data_flat.len() != n_rows * n_cols {
        return Err(format!(
            "data_flat length {} does not match n_rows*n_cols ({}*{}={})",
            data_flat.len(),
            n_rows,
            n_cols,
            n_rows * n_cols
        ));
    }
    programs
        .par_iter()
        .map(|prog| eval_rpn_single(data_flat, n_rows, n_cols, prog))
        .collect()
}

/// Compute heteroscedastic weighted chi-squared, reduced chi-squared, weighted MSE, and weighted R^2.
pub fn weighted_chi2_stats(
    y_true: &[f64],
    y_pred: &[f64],
    y_err: &[f64],
    n_params: usize,
) -> Result<WeightedChi2Stats, String> {
    let n = y_true.len();
    if y_pred.len() != n || y_err.len() != n {
        return Err("y_true, y_pred, and y_err must have identical lengths".to_string());
    }
    if n == 0 {
        return Err("Empty observation vector".to_string());
    }

    let mut chi2 = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    let mut n_valid = 0usize;

    for i in 0..n {
        let yt = y_true[i];
        let yp = y_pred[i];
        let ye = y_err[i];
        if !yt.is_finite() || !yp.is_finite() || !ye.is_finite() || ye <= 0.0 {
            continue;
        }
        let inv_var = 1.0 / (ye * ye);
        let resid = yt - yp;
        chi2 += resid * resid * inv_var;
        w_sum += inv_var;
        wy_sum += inv_var * yt;
        n_valid += 1;
    }

    if n_valid == 0 || w_sum <= 0.0 {
        return Err("No valid finite observations with strictly positive y_err".to_string());
    }

    let y_bar_w = wy_sum / w_sum;
    let mut wss_tot = 0.0_f64;
    for i in 0..n {
        let yt = y_true[i];
        let yp = y_pred[i];
        let ye = y_err[i];
        if !yt.is_finite() || !yp.is_finite() || !ye.is_finite() || ye <= 0.0 {
            continue;
        }
        let inv_var = 1.0 / (ye * ye);
        let d = yt - y_bar_w;
        wss_tot += d * d * inv_var;
    }

    let dof = n_valid.saturating_sub(n_params).max(1);
    let reduced_chi2 = chi2 / (dof as f64);
    let weighted_mse = chi2 / w_sum;
    let weighted_r2 = if wss_tot > 1e-18 {
        1.0 - (chi2 / wss_tot)
    } else if chi2 <= 1e-18 {
        1.0
    } else {
        0.0
    };

    Ok(WeightedChi2Stats {
        chi2,
        dof,
        reduced_chi2,
        weighted_mse,
        weighted_r2,
        n_valid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_symplectic_harmonic_verlet_and_yoshida4_energy_conservation() {
        let traj_v = symplectic_integrate_harmonic(1.0, 0.0, 2.0, 0.01, 2000, "verlet").unwrap();
        let traj_y = symplectic_integrate_harmonic(1.0, 0.0, 2.0, 0.01, 2000, "yoshida4").unwrap();
        assert_eq!(traj_v.q.len(), 2001);
        assert_eq!(traj_y.q.len(), 2001);
        assert!(traj_v.max_rel_energy_drift < 1e-3);
        assert!(
            traj_y.max_rel_energy_drift < 1e-7,
            "Yoshida4 drift too large: {}",
            traj_y.max_rel_energy_drift
        );
        assert!(traj_y.max_rel_energy_drift < traj_v.max_rel_energy_drift);
    }

    #[test]
    fn test_symplectic_kepler_conserves_energy_and_angular_momentum() {
        // Eccentric orbit e = 0.5 at perihelion r = 0.5, v = sqrt(3)
        let traj = symplectic_integrate_kepler(
            0.5,
            0.0,
            0.0,
            3.0_f64.sqrt(),
            1.0,
            0.005,
            2000,
            "yoshida4",
        )
        .unwrap();
        assert_eq!(traj.qx.len(), 2001);
        assert!(
            traj.max_rel_energy_drift < 1e-6,
            "Kepler energy drift too large: {}",
            traj.max_rel_energy_drift
        );
        assert!(
            traj.max_abs_ang_mom_drift < 1e-11,
            "Kepler angular momentum drift too large: {}",
            traj.max_abs_ang_mom_drift
        );
    }

    #[test]
    fn test_eval_rpn_batch_gravity_and_trigonometric() {
        // Columns: m1, m2, r
        let data = vec![2.0, 3.0, 2.0, 4.0, 5.0, 2.0, 1.0, 10.0, 5.0];
        // Program 0: (m1 * m2) / (r^2)
        let p0 = vec![(0, 0.0), (0, 1.0), (4, 0.0), (0, 2.0), (11, 0.0), (5, 0.0)];
        // Program 1: sin(m1) + 2.5
        let p1 = vec![(0, 0.0), (6, 0.0), (1, 2.5), (2, 0.0)];
        let res = eval_rpn_batch(&data, 3, 3, &[p0, p1]).unwrap();
        assert!((res[0][0] - 1.5).abs() < 1e-12);
        assert!((res[0][1] - 5.0).abs() < 1e-12);
        assert!((res[0][2] - 0.4).abs() < 1e-12);
        assert!((res[1][0] - (2.0_f64.sin() + 2.5)).abs() < 1e-12);
    }

    #[test]
    fn test_weighted_chi2_stats_exact() {
        let yt = [1.0, 2.0, 3.0, 4.0];
        let yp = [1.1, 1.9, 3.2, 3.8];
        let ye = [0.1, 0.1, 0.2, 0.2];
        let st = weighted_chi2_stats(&yt, &yp, &ye, 2).unwrap();
        // chi2 = (0.1/0.1)^2 + (-0.1/0.1)^2 + (0.2/0.2)^2 + (-0.2/0.2)^2 = 4.0
        assert!((st.chi2 - 4.0).abs() < 1e-12);
        assert_eq!(st.dof, 2);
        assert!((st.reduced_chi2 - 2.0).abs() < 1e-12);
        assert!(st.weighted_r2 > 0.95);
    }
}
