//! Information Impact (integrated mutual information, $\mu_i$), Asymptotic
//! Information ($\omega_i$), causal impact ($\gamma_i$), Panzeri-Treves decay
//! bias correction, and dynamical node-role classification.
//!
//! References
//! ----------
//! - van Elteren, C., Quax, R., & Sloot, P. M. A. (2022).
//!   The dynamic importance of nodes is poorly predicted by static structural features.
//!   Physica A: Statistical Mechanics and its Applications, 593, 126889.
//!   <https://arxiv.org/abs/1904.06654>
//! - van Elteren, C., Quax, R., & Sloot, P. M. A. (2024).
//!   Cascades Towards Noise-Induced Transitions on Networks Revealed Using Information Flows.
//!   Entropy, 26(12), 1050.
//!   <https://doi.org/10.3390/e26121050>

use crate::core_math::{LOG_2, compensated_sum, count_mi_bits, kl_cell, kl_cell_with_delta};
use crate::discrete::mi_bias_nats;
use crate::gaussian;
use crate::knn;
use crate::mixed;
use crate::neural::{self, FlowConfig, TrainConfig};
use ndarray::{Array2, Array3, ArrayView2, ArrayView3};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::HashMap;

// =========================================================================
// Fit output structures
// =========================================================================

#[derive(Clone, Debug)]
pub struct DecayFit {
    /// Integrated transient information above the asymptotic floor ($\mu$).
    pub impact: f64,
    /// Persistent asymptotic information floor ($\omega = \lim_{\Delta \to \infty} \hat{I}(\Delta)$).
    pub asymptotic: f64,
    /// Fitted parameters:
    /// - `"double_exp"`: `[omega, b, c, d, e]` for `omega + b*exp(-c*t) + d*exp(-e*t)`
    /// - `"single_exp"`: `[omega, b, c]` for `omega + b*exp(-c*t)`
    /// - `"numerical"`: `[omega]`
    pub params: Vec<f64>,
    /// Fitted curve evaluated at the input lags.
    pub fitted: Vec<f64>,
    /// Mean squared residual between observed and fitted curves.
    pub mse: f64,
}

#[derive(Clone, Debug)]
pub struct InformationImpactResult {
    /// Per-node information impact ($\mu_i$), length `n_targets`.
    pub impact: Vec<f64>,
    /// Per-node asymptotic information ($\omega_i$), length `n_targets`.
    pub asymptotic: Vec<f64>,
    /// Per-node dynamical role $\tilde{\mu}_i - \tilde{\omega}_i \in [-1, 1]$
    /// (positive = initiator, negative = stabilizer).
    pub roles: Vec<f64>,
    /// Observed lagged mutual information curves, shape `(n_targets, n_lags)`.
    pub mi_curves: Array2<f64>,
    /// Fitted decay curves, shape `(n_targets, n_lags)`.
    pub fitted_curves: Array2<f64>,
    /// Per-node fit MSE, length `n_targets`.
    pub mse: Vec<f64>,
    /// Per-node fitted parameters.
    pub params: Vec<Vec<f64>>,
    /// Lags evaluated.
    pub lags: Vec<f64>,
}

// =========================================================================
// Exact small-system Non-Negative Least Squares (1x1, 2x2, 3x3) for VarPro
// =========================================================================

fn solve_2x2(a00: f64, a01: f64, a11: f64, b0: f64, b1: f64) -> Option<(f64, f64)> {
    let det = a00 * a11 - a01 * a01;
    if det <= 1e-18 * (a00 * a11).max(1.0) {
        return None;
    }
    Some(((a11 * b0 - a01 * b1) / det, (-a01 * b0 + a00 * b1) / det))
}

fn solve_3x3(a: &[[f64; 3]; 3], b: &[f64; 3]) -> Option<[f64; 3]> {
    // Symmetric positive definite 3x3 Cholesky
    let l00 = a[0][0];
    if l00 <= 1e-18 {
        return None;
    }
    let l00 = l00.sqrt();
    let l10 = a[1][0] / l00;
    let l20 = a[2][0] / l00;
    let d11 = a[1][1] - l10 * l10;
    if d11 <= 1e-18 * a[1][1].max(1.0) {
        return None;
    }
    let l11 = d11.sqrt();
    let l21 = (a[2][1] - l20 * l10) / l11;
    let d22 = a[2][2] - l20 * l20 - l21 * l21;
    if d22 <= 1e-18 * a[2][2].max(1.0) {
        return None;
    }
    let l22 = d22.sqrt();

    let y0 = b[0] / l00;
    let y1 = (b[1] - l10 * y0) / l11;
    let y2 = (b[2] - l20 * y0 - l21 * y1) / l22;

    let x2 = y2 / l22;
    let x1 = (y1 - l21 * x2) / l11;
    let x0 = (y0 - l10 * x1 - l20 * x2) / l00;
    Some([x0, x1, x2])
}

/// Exact global NNLS for `min_{x >= 0} ||Phi * x - y||^2` with 2 columns `[phi0, phi1]`.
fn nnls_2(phi0: &[f64], phi1: &[f64], y: &[f64]) -> ([f64; 2], f64) {
    let n = y.len();
    let mut g00 = 0.0;
    let mut g01 = 0.0;
    let mut g11 = 0.0;
    let mut c0 = 0.0;
    let mut c1 = 0.0;
    let mut yy = 0.0;
    for i in 0..n {
        let p0 = phi0[i];
        let p1 = phi1[i];
        let yi = y[i];
        g00 += p0 * p0;
        g01 += p0 * p1;
        g11 += p1 * p1;
        c0 += p0 * yi;
        c1 += p1 * yi;
        yy += yi * yi;
    }

    let eval_sse = |x: [f64; 2]| -> f64 {
        let q = x[0] * (g00 * x[0] + 2.0 * g01 * x[1] - 2.0 * c0)
            + x[1] * (g11 * x[1] - 2.0 * c1);
        // The Gram expression loses all precision near an exact fit.
        if yy + q < 1e-8 * yy {
            (0..y.len())
                .map(|i| (y[i] - x[0] * phi0[i] - x[1] * phi1[i]).powi(2))
                .sum()
        } else {
            yy + q
        }
    };

    let mut best_x = [0.0, 0.0];
    let mut best_sse = yy;

    // Active set {0}
    if g00 > 1e-18 && c0 > 0.0 {
        let x = [c0 / g00, 0.0];
        let sse = eval_sse(x);
        if sse < best_sse {
            best_sse = sse;
            best_x = x;
        }
    }
    // Active set {1}
    if g11 > 1e-18 && c1 > 0.0 {
        let x = [0.0, c1 / g11];
        let sse = eval_sse(x);
        if sse < best_sse {
            best_sse = sse;
            best_x = x;
        }
    }
    // Active set {0, 1}
    if let Some((x0, x1)) = solve_2x2(g00, g01, g11, c0, c1) {
        if x0 >= 0.0 && x1 >= 0.0 {
            let x = [x0, x1];
            let sse = eval_sse(x);
            if sse + 1e-26 * yy < best_sse {
                best_x = x;
            }
        }
    }

    // The Gram form suffices to select the active set. The nonlinear
    // search compares nearby rates, where subtracting nearly equal
    // sums of squares limits the precision of the minimizing rate.
    let [a, b] = best_x;
    let sse = (0..n)
        .map(|i| (y[i] - a * phi0[i] - b * phi1[i]).powi(2))
        .sum();
    (best_x, sse)
}

/// Exact global NNLS for `min_{x >= 0} ||Phi * x - y||^2` with 3 columns `[phi0, phi1, phi2]`.
fn nnls_3(phi0: &[f64], phi1: &[f64], phi2: &[f64], y: &[f64]) -> ([f64; 3], f64) {
    let n = y.len();
    let mut g = [[0.0; 3]; 3];
    let mut c = [0.0; 3];
    let mut yy = 0.0;
    for i in 0..n {
        let p = [phi0[i], phi1[i], phi2[i]];
        let yi = y[i];
        yy += yi * yi;
        for r in 0..3 {
            c[r] += p[r] * yi;
            for col in 0..3 {
                g[r][col] += p[r] * p[col];
            }
        }
    }

    let eval_sse = |x: [f64; 3]| -> f64 {
        let mut q = 0.0;
        for r in 0..3 {
            let mut gx = 0.0;
            for col in 0..3 {
                gx += g[r][col] * x[col];
            }
            q += x[r] * (gx - 2.0 * c[r]);
        }
        if yy + q < 1e-8 * yy {
            (0..y.len())
                .map(|i| (y[i] - x[0] * phi0[i] - x[1] * phi1[i] - x[2] * phi2[i]).powi(2))
                .sum()
        } else {
            yy + q
        }
    };

    let mut best_x = [0.0; 3];
    let mut best_sse = yy;
    let eps_tie = 1e-26 * yy;

    // 1-variable subsets (prefer simpler constant fit first on exact ties)
    for r in 0..3 {
        if g[r][r] > 1e-18 && c[r] > 0.0 {
            let mut x = [0.0; 3];
            x[r] = c[r] / g[r][r];
            let sse = eval_sse(x);
            if sse + eps_tie < best_sse {
                best_sse = sse;
                best_x = x;
            }
        }
    }

    // 2-variable subsets
    for &(i, j) in &[(0, 1), (0, 2), (1, 2)] {
        if let Some((xi, xj)) = solve_2x2(g[i][i], g[i][j], g[j][j], c[i], c[j]) {
            if xi >= 0.0 && xj >= 0.0 {
                let mut x = [0.0; 3];
                x[i] = xi;
                x[j] = xj;
                let sse = eval_sse(x);
                if sse + eps_tie < best_sse {
                    best_sse = sse;
                    best_x = x;
                }
            }
        }
    }

    // 3-variable subset
    if let Some(x) = solve_3x3(&g, &c) {
        if x[0] >= 0.0 && x[1] >= 0.0 && x[2] >= 0.0 {
            let sse = eval_sse(x);
            if sse + eps_tie < best_sse {
                best_x = x;
            }
        }
    }

    let [a, b, d] = best_x;
    let sse = (0..n)
        .map(|i| (y[i] - a * phi0[i] - b * phi1[i] - d * phi2[i]).powi(2))
        .sum();
    (best_x, sse)
}

// =========================================================================
// Variable-Projection Exponential Decay Fitter
// =========================================================================

// The solver works on peak-normalized curves. A residual coefficient
// below this resolution cannot justify an infinite persistent effect,
// or a full-scale contrast between otherwise equal fitted parameters.
const FIT_RESOLUTION: f64 = 1e-12;

fn resolved_floor(coefficient: f64, peak: f64) -> f64 {
    if coefficient <= FIT_RESOLUTION {
        0.0
    } else {
        coefficient * peak
    }
}

/// Prony's two-root recurrence for a sum of two exponentials. With
/// y_j = b r^j + d s^j, y_(j+2) = (r+s)y_(j+1) - rs y_j.
/// Solving on differences also allows an unknown constant floor.
/// Every candidate is evaluated on the complete curve by the caller.
fn recurrence_fit(y: &[f64], step: f64, floor: bool) -> Option<(f64, f64, [f64; 3])> {
    let at = |i: usize| y[i];
    let [u, v, w, z] = [0, 1, 2, 3].map(|i| if floor { at(i) - at(i + 1) } else { at(i) });
    let det = u.mul_add(w, -(v * v)) - v.mul_add(v, -(v * v));
    if u <= 0.0 || det <= 0.0 {
        return None;
    }
    let sum = (u.mul_add(z, -(v * w)) - v.mul_add(w, -(v * w))) / det;
    // (r-s)^2 = (r+s-2v/u)^2 + 4(uw-v²)/u².
    let gap = (sum - 2.0 * v / u).hypot(2.0 * det.sqrt() / u);
    let (r, s) = (0.5 * (sum + gap), 0.5 * (sum - gap));
    if !(0.0 < s && s < r && r < 1.0) {
        return None;
    }
    let mut b = (-s).mul_add(u, v) / (r - s);
    let mut d = u - b;
    if floor {
        b /= 1.0 - r;
        d /= 1.0 - s;
    }
    let omega = if floor { at(0) - b - d } else { 0.0 };
    if b < 0.0 || d < 0.0 || omega < 0.0 {
        return None;
    }
    let scale = 1.0 / step;
    Some((-r.ln() * scale, -s.ln() * scale, [omega, b, d]))
}

// On irregular lags a floor-free fit has the form
// y(t) = y(0) exp(-ct) [p + (1-p) exp(-qt)]. Subtracting the secant
// log slopes at two times cancels c. Three such slopes determine q
// and p by nested scalar root searches, even when the modes overlap.
fn irregular_decay_fit(times: [f64; 3], y: [f64; 4]) -> Option<(f64, f64, [f64; 3])> {
    fn root(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> Option<f64>) -> Option<f64> {
        let (a, b) = (f(lo)?, f(hi)?);
        if a == 0.0 {
            return Some(lo);
        }
        if b == 0.0 {
            return Some(hi);
        }
        if !a.is_finite() || !b.is_finite() || a.signum() == b.signum() {
            return None;
        }
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if mid == lo || mid == hi {
                break;
            }
            let value = f(mid)?;
            if value == 0.0 {
                return Some(mid);
            }
            if value.signum() == a.signum() {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Some(0.5 * (lo + hi))
    }

    let [a, b, d] = times;
    if !(0.0 < a && a < b && b < d) || y.iter().any(|&v| v <= 0.0) {
        return None;
    }
    let [u, v, w] = [0, 1, 2].map(|i| (y[i + 1] / y[0]).ln() / times[i]);
    if !(u < v && v < w && w < 0.0) {
        return None;
    }
    let h = |t: f64, p: f64, q: f64| {
        if q * t < 0.5 {
            ((1.0 - p) * (-q * t).exp_m1()).ln_1p() / t
        } else {
            (p + (1.0 - p) * (-q * t).exp()).ln() / t
        }
    };
    // At fixed p, h(b)-h(a) increases in q from 0 to
    // log(p)*(1/b-1/a). This gives an upper bound on p.
    let upper = ((v - u) / (1.0 / b - 1.0 / a)).exp() * (1.0 - f64::EPSILON.sqrt());
    if upper <= FIT_RESOLUTION {
        return None;
    }
    let gap = |p| root(0.0, 64.0 / a, |q| Some(h(b, p, q) - h(a, p, q) - (v - u)));
    let p = root(FIT_RESOLUTION, upper, |p| {
        let q = gap(p)?;
        Some(h(d, p, q) - h(a, p, q) - (w - u))
    })?;
    let q = gap(p)?;
    let c = h(a, p, q) - u;
    Some((c, c + q, [0.0, y[0] * p, y[0] * (1.0 - p)]))
}

// Solve the linearized two-mode fit using Givens rotations directly on
// the Jacobian. Squaring its condition number can lose the floor when
// the rates nearly coincide. The rate columns are divided by the
// negative amplitudes, leaving t exp(-ct) and t exp(-et).
fn decay_step(u: &[f64], y: &[f64], c: f64, e: f64, x: [f64; 3]) -> Option<[f64; 5]> {
    let mut r = [[0.0_f64; 6]; 5];
    for (&t, &v) in u.iter().zip(y) {
        let a = (-c * t).exp();
        let b = (-e * t).exp();
        let residual = (-x[2]).mul_add(b, (-x[1]).mul_add(a, v)) - x[0];
        let mut row = [a, t * a, b, t * b, 1.0, residual];
        for (i, upper) in r.iter_mut().enumerate() {
            if row[i] == 0.0 {
                continue;
            }
            let norm = upper[i].hypot(row[i]);
            let (cos, sin) = (upper[i] / norm, row[i] / norm);
            upper[i] = norm;
            for j in i + 1..6 {
                (upper[j], row[j]) = (cos * upper[j] + sin * row[j], cos * row[j] - sin * upper[j]);
            }
        }
    }
    if (0..5).any(|i| r[i][i] <= 16.0 * f64::EPSILON) {
        return None;
    }
    let mut delta = [0.0; 5];
    for i in (0..5).rev() {
        let rest = (i + 1..5).map(|j| r[i][j] * delta[j]).sum::<f64>();
        delta[i] = (r[i][5] - rest) / r[i][i];
    }
    Some(delta)
}

// Two close fits can have the same residual norm to working precision
// and still differ in their fitted floor. At an interior minimum refine
// the normal equations directly, without changing the model or moving
// outside the bounds of the search.
fn refine_decay(u: &[f64], y: &[f64], max_rate: f64, c: &mut f64, e: &mut f64, x: &mut [f64; 3]) {
    let cost = |c: f64, e: f64, v: [f64; 3]| {
        compensated_sum(u.iter().zip(y).map(|(&t, &obs)| {
            ((-v[2]).mul_add((-e * t).exp(), (-v[1]).mul_add((-c * t).exp(), obs)) - v[0]).powi(2)
        }))
    };
    if u.len() < 5 || x[1] == 0.0 || x[2] == 0.0 {
        return;
    }
    let mut err = cost(*c, *e, *x);
    for _ in 0..12 {
        if err < 1e-29 * u.len() as f64 {
            break;
        }
        let Some([db, dc, dd, de, dw]) = decay_step(u, y, *c, *e, *x) else {
            break;
        };
        let a = *c - dc / x[1];
        let b = *e - de / x[2];
        let v = [x[0] + dw, x[1] + db, x[2] + dd];
        if !(1.5..=max_rate).contains(&a)
            || !(1.5..=max_rate).contains(&b)
            || v.iter().any(|&v| v <= 0.0)
            || dc.abs() > 0.05 * x[1] * *c
            || de.abs() > 0.05 * x[2] * *e
        {
            break;
        }
        let next = cost(a, b, v);
        let precision = 8.0 * f64::EPSILON * (err * u.len() as f64).sqrt();
        if !next.is_finite() || next > err + precision {
            break;
        }
        err = next;
        if (*c, *e, *x) == (a, b, v) {
            break;
        }
        (*c, *e, *x) = (a, b, v);
    }
}

/// Fit an information decay curve $I(\Delta)$ over non-negative lags and
/// extract both Information Impact ($\mu$) and Asymptotic Information ($\omega$).
///
/// Models:
/// - `"double_exp"` (default): $\hat{I}(\Delta) = \omega + b e^{-c \Delta} + d e^{-e \Delta}$
/// - `"single_exp"`: $\hat{I}(\Delta) = \omega + b e^{-c \Delta}$
/// - `"numerical"` / `"trapz"`: non-parametric tail floor + trapezoidal integration
///
/// Horizons:
/// - `"infinite"` (default): integrates transient excess over $[\Delta_0, \infty)$
/// - `"finite"`: integrates transient excess over $[\Delta_0, \Delta_{\max}]$
/// - "discrete_infinite" and "discrete_finite": unit-step sums including the first lag
fn validate_decay_spec(lags: &[f64], model: &str, horizon: &str) -> Result<(), String> {
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    if !matches!(model, "double_exp" | "single_exp" | "numerical" | "trapz") {
        return Err(
            "model must be 'double_exp', 'single_exp', 'numerical', or 'trapz'.".into(),
        );
    }
    if !matches!(
        horizon,
        "infinite" | "finite" | "discrete_infinite" | "discrete_finite"
    ) {
        return Err("Use 'infinite', 'finite', 'discrete_infinite' or 'discrete_finite'.".into());
    }
    if lags.iter().any(|&t| !t.is_finite() || t < 0.0) || lags.windows(2).any(|w| w[0] >= w[1]) {
        return Err(
            "Fit requires finite values and strictly increasing nonnegative finite lags.".into(),
        );
    }
    let discrete = horizon.starts_with("discrete_");
    let numerical = matches!(model, "numerical" | "trapz");
    if discrete && lags.iter().any(|t| t.fract() != 0.0) {
        return Err("Discrete sums require integer lags.".into());
    }
    if numerical
        && discrete
        && (horizon == "discrete_infinite" || lags.windows(2).any(|w| w[1] - w[0] != 1.0))
    {
        return Err("Numerical discrete sums need a finite horizon and consecutive lags.".into());
    }
    Ok(())
}

pub fn fit_decay_curve(
    lags: &[f64],
    values: &[f64],
    model: &str,
    horizon: &str,
) -> Result<DecayFit, String> {
    let n = lags.len();
    if n == 0 || n != values.len() {
        return Err("lags and values must be non-empty and have the same length.".into());
    }
    validate_decay_spec(lags, model, horizon)?;
    if values.iter().any(|v| !v.is_finite()) {
        return Err(
            "Fit requires finite values and strictly increasing nonnegative finite lags.".into(),
        );
    }
    let discrete = horizon.starts_with("discrete_");
    let numerical = matches!(model, "numerical" | "trapz");

    // Clamp tiny negative estimation noise to 0 for physical MI curves.
    let y: Vec<f64> = values.iter().map(|&v| v.max(0.0)).collect();
    let t0 = lags[0];
    let t_max = lags[n - 1];
    let span = t_max - t0;

    if numerical {
        let tail_len = (n / 5).max(1);
        let tail_start = n - tail_len;
        let (omega, correction) =
            crate::core_math::row_center(ndarray::ArrayView1::from(&y[tail_start..]));
        let excess = |v: f64| (v - omega) - correction;
        let mut area = 0.0;
        for i in 1..n {
            let dt = (lags[i] - lags[i - 1]).max(0.0);
            let y0 = excess(y[i - 1]).max(0.0);
            let y1 = excess(y[i]).max(0.0);
            area += 0.5 * dt * (y0 + y1);
        }
        if discrete {
            area = compensated_sum(y.iter().copied().map(excess));
        }
        let fitted = y.clone();
        return Ok(DecayFit {
            impact: area,
            asymptotic: omega,
            params: vec![omega],
            fitted,
            mse: 0.0,
        });
    }

    // Handle constant / flat / length-1 curves cleanly.
    let y_min = y.iter().cloned().fold(f64::INFINITY, f64::min);
    let y_max = y.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if n < 2 || y_min == y_max {
        let omega = y_max;
        let params = if model == "single_exp" {
            vec![omega, 0.0, 1.0]
        } else {
            vec![omega, 0.0, 1.0, 0.0, 2.0]
        };
        return Ok(DecayFit {
            impact: 0.0,
            asymptotic: omega,
            params,
            fitted: vec![omega; n],
            mse: 0.0,
        });
    }

    // Work in dimensionless units. The search grid and all NNLS
    // comparisons must be invariant to units of time and information.
    let u: Vec<f64> = lags.iter().map(|&t| (t - t0) / span).collect();
    let y: Vec<f64> = y.into_iter().map(|v| v / y_max).collect();
    let y_mean = y.iter().sum::<f64>() / n as f64;
    let mse = |values: &[f64]| {
        values
            .iter()
            .zip(&y)
            .map(|(&f, &v)| (f - v * y_max).powi(2))
            .sum::<f64>()
            / n as f64
    };
    let original_amplitude = |amp: f64, rate: f64| {
        let shift = t0 * rate;
        if amp == 0.0 || t0 == 0.0 {
            amp
        } else if shift > f64::MAX.ln() {
            (amp.ln() + shift).exp()
        } else {
            amp * shift.exp()
        }
    };

    // The amplitudes refer to the first observed lag. Finite unit-step sums
    // include both endpoints. exp_m1 retains precision for slow modes.
    let transient = |amp: f64, rate: f64| {
        let duration = t_max - t0;
        match horizon {
            "discrete_infinite" => amp / -(-rate).exp_m1(),
            "discrete_finite" => amp * (-rate * (duration + 1.0)).exp_m1() / (-rate).exp_m1(),
            "infinite" => amp / rate,
            _ => amp * -(-rate * duration).exp_m1() / rate,
        }
    };
    let ones = vec![1.0; n];
    // Require transient decay modes to decay by at least 1 - e^-1.5 (~78%) over the
    // observed lag window so unresolved slow drifts stay in the asymptotic floor omega
    // rather than becoming collinear with omega and blowing up b / c.
    let log_c_min = 1.5_f64.ln();
    // Above this limit the transient is below exp(-25) at the
    // second sample, even for irregularly spaced observations.
    let log_c_max = (25.0 * n as f64)
        .ln()
        .max(25.0_f64.ln() - u[1].ln())
        .min(700.0);

    // The best single rate provides a starting point when the second mode is weak.
    let (single_log_rate, single_x) = {
        let mut phi1 = vec![0.0; n];
        let mut eval_single = |log_c: f64| -> (f64, [f64; 2]) {
            let c = log_c.exp();
            for i in 0..n {
                phi1[i] = (-c * u[i]).exp();
            }
            let (x, sse) = nnls_2(&ones, &phi1, &y);
            (sse, x)
        };

        // Coarse log-grid search (64 points)
        let n_grid = 64usize;
        let mut best_log_c = 0.5 * (log_c_min + log_c_max);
        let mut best_sse = f64::INFINITY;
        let mut best_x = [y_mean, 0.0];
        for g in 0..n_grid {
            let lc = log_c_min + (log_c_max - log_c_min) * (g as f64) / ((n_grid - 1) as f64);
            let (sse, x) = eval_single(lc);
            if sse < best_sse {
                best_sse = sse;
                best_log_c = lc;
                best_x = x;
            }
        }

        // Golden-section local refinement around the grid minimum
        let step = (log_c_max - log_c_min) / ((n_grid - 1) as f64);
        let mut a = (best_log_c - 1.5 * step).max(log_c_min);
        let mut b = (best_log_c + 1.5 * step).min(log_c_max);
        let phi_g = 0.6180339887498949;
        let mut x1 = b - phi_g * (b - a);
        let mut x2 = a + phi_g * (b - a);
        let (mut f1, mut v1) = eval_single(x1);
        let (mut f2, mut v2) = eval_single(x2);
        for _ in 0..65 {
            if f1 < f2 {
                b = x2;
                x2 = x1;
                f2 = f1;
                v2 = v1;
                x1 = b - phi_g * (b - a);
                let (ff, vv) = eval_single(x1);
                f1 = ff;
                v1 = vv;
            } else {
                a = x1;
                x1 = x2;
                f1 = f2;
                v1 = v2;
                x2 = a + phi_g * (b - a);
                let (ff, vv) = eval_single(x2);
                f2 = ff;
                v2 = vv;
            }
        }
        if f1 < best_sse {
            best_sse = f1;
            best_log_c = x1;
            best_x = v1;
        }
        if f2 < best_sse {
            best_log_c = x2;
            best_x = v2;
        }

        (best_log_c, best_x)
    };
    if model == "single_exp" {
        let best_x = single_x;
        let best_log_c = single_log_rate;
        let omega = resolved_floor(best_x[0], y_max);
        let b_amp = best_x[1] * y_max;
        let c = best_log_c.exp();
        let c_rate = c / span;
        let fitted: Vec<f64> = u
            .iter()
            .map(|&ui| omega + b_amp * (-c * ui).exp())
            .collect();
        let mse = mse(&fitted);
        let impact = transient(b_amp, c_rate);
        let b_orig = original_amplitude(b_amp, c_rate);
        return Ok(DecayFit {
            impact,
            asymptotic: omega,
            params: vec![omega, b_orig, c_rate],
            fitted,
            mse,
        });
    }

    // "double_exp": omega + b * exp(-c * u) + d * exp(-e * u) with c < e
    let mut phi1 = vec![0.0; n];
    let mut phi2 = vec![0.0; n];
    let mut eval_double = |lc: f64, le: f64| -> (f64, [f64; 3]) {
        let c = lc.exp();
        let e = le.exp();
        for i in 0..n {
            phi1[i] = (-c * u[i]).exp();
            phi2[i] = (-e * u[i]).exp();
        }
        let (x, sse) = nnls_3(&ones, &phi1, &phi2, &y);
        (sse, x)
    };

    // 2D log-grid search over c < e (28 grid points per axis => 378 pairs, super fast)
    let n_grid = 28usize;
    let step = (log_c_max - log_c_min) / ((n_grid - 1) as f64);
    let mut grid: Vec<f64> = (0..n_grid).map(|g| log_c_min + step * g as f64).collect();
    grid.push(single_log_rate);
    grid.sort_unstable_by(f64::total_cmp);

    // Precompute basis vectors for all grid points to make the 2D scan almost instant.
    let basis: Vec<Vec<f64>> = grid
        .iter()
        .map(|&lc| {
            let rate = lc.exp();
            u.iter().map(|&ui| (-rate * ui).exp()).collect()
        })
        .collect();

    let mut best_lc = grid[0];
    let mut best_le = grid[n_grid - 1];
    let mut best_sse = f64::INFINITY;
    let mut best_x = [y_mean, 0.0, 0.0];

    for i in 0..grid.len() {
        for j in (i + 1)..grid.len() {
            let (x, sse) = nnls_3(&ones, &basis[i], &basis[j], &y);
            if sse < best_sse {
                best_sse = sse;
                best_lc = grid[i];
                best_le = grid[j];
                best_x = x;
            }
        }
    }

    // Four equally spaced observations suffice even if some other
    // lags are missing. Try increasing spacings for fast and slow modes.
    // The final residual always uses every observation.
    let mut min_step = 0.0;
    for i in 1..n {
        let step = u[i];
        let tol = 32.0 * f64::EPSILON;
        if 3.0 * step > 1.0 + tol {
            break;
        }
        if step < min_step || step == 0.0 {
            continue;
        }
        let mut sample = [y[0], y[i], 0.0, 0.0, 0.0];
        let mut found = 2;
        for (k, v) in sample.iter_mut().enumerate().skip(2) {
            let time = k as f64 * step;
            let j = u.partition_point(|&t| t < time - tol);
            if j == n || (u[j] - time).abs() > tol {
                break;
            }
            *v = y[j];
            found += 1;
        }
        if found < 4 {
            continue;
        }
        min_step = 1.5 * step;
        for floor in [false, true] {
            if floor && found < 5 {
                continue;
            }
            if let Some((c, e, x)) = recurrence_fit(&sample, step, floor)
                .filter(|(c, e, _)| *c >= 1.5 && e.ln() <= log_c_max)
            {
                let sse = u
                    .iter()
                    .zip(&y)
                    .map(|(&t, &v)| {
                        (v - x[0] - x[1] * (-c * t).exp() - x[2] * (-e * t).exp()).powi(2)
                    })
                    .sum::<f64>();
                if sse < best_sse {
                    (best_sse, best_lc, best_le, best_x) = (sse, c.ln(), e.ln(), x);
                }
            }
        }
    }

    // The two rates covary strongly when the modes overlap. Follow that
    // valley with a bounded Nelder-Mead simplex in log rates. Independent
    // coordinate steps can stall even on noiseless two-exponential curves.
    // Reflect at the boundaries so the simplex cannot collapse onto an
    // edge while the minimizer is still inside the feasible region.
    let range = log_c_max - log_c_min;
    let bound = |v: f64| log_c_max - ((v - log_c_min).rem_euclid(2.0 * range) - range).abs();
    let mut trial = |lc: f64, le: f64| {
        let (sse, x) = eval_double(bound(lc), bound(le));
        (sse, lc, le, x)
    };
    // A very fast rate can match the first point and be indistinguishable
    // from even faster ones. Restart around the best single rate as well.
    for (lc, le, width) in [
        (best_lc, best_le, 0.5 * step),
        (single_log_rate - 0.05, single_log_rate + 0.05, 0.04),
    ] {
        if best_sse < 1e-30 {
            break;
        }
        let mut simplex = [trial(lc, le), trial(lc + width, le), trial(lc, le + width)];
        for _ in 0..600 {
            simplex.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let [best, mid, worst] = simplex;
            if best.0 < 1e-30
                || simplex[1..]
                    .iter()
                    .all(|v| (v.1 - best.1).abs().max((v.2 - best.2).abs()) < 2e-14)
            {
                break;
            }
            let lc = 0.5 * (best.1 + mid.1);
            let le = 0.5 * (best.2 + mid.2);
            let mut along = |t: f64| trial(lc + t * (lc - worst.1), le + t * (le - worst.2));
            let reflected = along(1.0);
            if reflected.0 < best.0 {
                let expanded = along(2.0);
                simplex[2] = if expanded.0 < reflected.0 {
                    expanded
                } else {
                    reflected
                };
            } else if reflected.0 < mid.0 {
                simplex[2] = reflected;
            } else {
                let contracted = along(if reflected.0 < worst.0 { 0.5 } else { -0.5 });
                if contracted.0 < reflected.0.min(worst.0) {
                    simplex[2] = contracted;
                } else {
                    for v in &mut simplex[1..] {
                        *v = trial(0.5 * (best.1 + v.1), 0.5 * (best.2 + v.2));
                    }
                }
            }
        }
        simplex.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        if simplex[0].0 < best_sse {
            (best_sse, best_lc, best_le, best_x) = simplex[0];
            best_lc = bound(best_lc);
            best_le = bound(best_le);
        }
    }
    // At the boundary between a transient and a persistent effect, test
    // both zero and the linearized floor on arbitrary grids. Require a
    // smaller residual on the entire curve, including unused lags.
    if n >= 4 && best_sse < 1e-8 * n as f64 {
        for attempt in 0..5 {
            let prev_sse = best_sse;
            let floor = if attempt == 0 {
                if best_x[0] <= FIT_RESOLUTION && prev_sse <= 1e-29 * n as f64 {
                    break;
                }
                0.0
            } else {
                if n < 5 || best_sse <= 1e-29 * n as f64 {
                    break;
                }
                let Some(step) = decay_step(&u, &y, best_lc.exp(), best_le.exp(), best_x) else {
                    break;
                };
                let w = best_x[0] + step[4];
                if w <= FIT_RESOLUTION || w >= y[n - 1] {
                    break;
                }
                w
            };
            let mut last = n - 1;
            while last >= 3 {
                let (i, j) = (last / 3, 2 * last / 3);
                let times = [u[i], u[j], u[last]];
                let values = [0, i, j, last].map(|k| y[k] - floor);
                last /= 2;
                let Some((c, e, mut x)) = irregular_decay_fit(times, values) else {
                    continue;
                };
                if c < 1.5 || e.ln() > log_c_max {
                    continue;
                }
                x[0] = floor;
                let sse = u
                    .iter()
                    .zip(&y)
                    .map(|(&t, &v)| {
                        (v - x[0] - x[1] * (-c * t).exp() - x[2] * (-e * t).exp()).powi(2)
                    })
                    .sum::<f64>();
                if sse < best_sse {
                    (best_sse, best_lc, best_le, best_x) = (sse, c.ln(), e.ln(), x);
                }
            }
            if attempt > 0 && prev_sse == best_sse {
                break;
            }
        }
    }
    if best_lc > best_le {
        std::mem::swap(&mut best_lc, &mut best_le);
        best_x.swap(1, 2);
    }

    let mut c = best_lc.exp();
    let mut e = best_le.exp();
    refine_decay(&u, &y, log_c_max.exp(), &mut c, &mut e, &mut best_x);
    let omega = resolved_floor(best_x[0], y_max);
    let b_amp = best_x[1] * y_max;
    let d_amp = best_x[2] * y_max;
    let c_rate = c / span;
    let e_rate = e / span;

    let fitted: Vec<f64> = u
        .iter()
        .map(|&ui| omega + b_amp * (-c * ui).exp() + d_amp * (-e * ui).exp())
        .collect();
    let mse = mse(&fitted);
    let impact = transient(b_amp, c_rate) + transient(d_amp, e_rate);
    let b_orig = original_amplitude(b_amp, c_rate);
    let d_orig = original_amplitude(d_amp, e_rate);

    Ok(DecayFit {
        impact,
        asymptotic: omega,
        params: vec![omega, b_orig, c_rate, d_orig, e_rate],
        fitted,
        mse,
    })
}

fn role_scale<'a>(
    values: impl Iterator<Item = &'a f64>,
    resolution: f64,
) -> Result<impl Fn(f64) -> f64, String> {
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &v in values {
        if !v.is_finite() {
            return Err("Node roles require finite impact and asymptotic information.".into());
        }
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let range = hi - lo;
    Ok(move |v| {
        if range <= resolution * hi.abs().max(lo.abs()) {
            0.0
        } else if range.is_infinite() {
            // Opposite signs at the limits of f64 can overflow a finite difference.
            (v / 2.0 - lo / 2.0) / (hi / 2.0 - lo / 2.0)
        } else {
            (v - lo) / range
        }
    })
}

/// Compute dynamical node roles $\text{Role}(i) = \tilde{\mu}_i - \tilde{\omega}_i \in [-1, 1]$
/// following van Elteren, Quax & Sloot (2024, Entropy 26(12), 1050).
///
/// Positive values indicate initiator nodes (high transient information impact,
/// low asymptotic persistence); negative values indicate stabilizer nodes (high
/// asymptotic memory, low transient impact).
pub fn node_roles(impact: &[f64], asymptotic: &[f64]) -> Result<Vec<f64>, String> {
    roles_at_resolution(impact, asymptotic, 0.0)
}

fn roles_at_resolution(
    impact: &[f64],
    asymptotic: &[f64],
    resolution: f64,
) -> Result<Vec<f64>, String> {
    if impact.len() != asymptotic.len() {
        return Err("impact and asymptotic must have the same length.".into());
    }
    let mu = role_scale(impact.iter(), resolution)?;
    let omega = role_scale(asymptotic.iter(), resolution)?;
    Ok(impact
        .iter()
        .zip(asymptotic)
        .map(|(&m, &w)| mu(m) - omega(w))
        .collect())
}

/// Equal decay profiles have equal transient integrals. A constant
/// offset changes only the floor if its nonnegativity constraint is
/// inactive on both fits or the lower profile is already fitted exactly
/// at zero floor. Respect that identity before role normalization,
/// which would otherwise magnify fitting noise to a full-scale contrast.
fn match_transients(curves: &ArrayView2<f64>, fits: &mut [DecayFit]) {
    let n = fits.len();
    let mut order: Vec<_> = (0..n).collect();
    let peak: Vec<_> = curves
        .rows()
        .into_iter()
        .map(|row| row.iter().copied().fold(0.0, f64::max))
        .collect();
    let span: Vec<_> = curves
        .rows()
        .into_iter()
        .zip(&peak)
        .map(|(row, &hi)| hi - row.iter().copied().fold(f64::INFINITY, f64::min).max(0.0))
        .collect();
    // Reject dissimilar profiles using the range before comparing lags.
    order.sort_unstable_by(|&i, &j| {
        span[i]
            .total_cmp(&span[j])
            .then_with(|| peak[i].total_cmp(&peak[j]))
            .then_with(|| {
                curves
                    .row(i)
                    .iter()
                    .zip(curves.row(j))
                    .map(|(x, y)| x.total_cmp(y))
                    .find(|c| !c.is_eq())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
    });
    let mut matched = vec![false; n];
    let max_tol = 128.0 * f64::EPSILON * peak.iter().copied().fold(0.0, f64::max);
    for (pos, &i) in order.iter().enumerate() {
        if matched[i] {
            continue;
        }
        let mut group = vec![i];
        let mut lowest = i;
        for &j in &order[pos + 1..] {
            if span[j] - span[i] > 2.0 * max_tol {
                break;
            }
            if matched[j] {
                continue;
            }
            // Never merge a constant curve (span == 0) with a non-constant decaying curve,
            // and bound the shift tolerance relative to the smaller transient amplitude so
            // a large constant/high-floor curve cannot transitively swallow smaller decays.
            if (span[i] == 0.0) != (span[j] == 0.0) {
                continue;
            }
            let min_span = span[i].min(span[j]);
            let eps = if min_span == 0.0 {
                0.0
            } else {
                (128.0 * f64::EPSILON * peak[i].max(peak[j])).min(1e-3 * min_span)
            };
            let delta = peak[j] - peak[i];
            let offset = if delta.abs() <= eps { 0.0 } else { delta };
            if !curves
                .row(i)
                .iter()
                .zip(curves.row(j))
                .all(|(&x, &y)| ((y.max(0.0) - x.max(0.0)) - offset).abs() <= eps)
            {
                continue;
            }
            if offset != 0.0 {
                let low = if delta < 0.0 { j } else { i };
                let high = if delta < 0.0 { i } else { j };
                let tolerance = FIT_RESOLUTION * peak[high];
                // A noisy curve can hit the lower bound while its
                // translate has an unconstrained optimum. Only share a
                // boundary fit if lifting it explains the other curve.
                if fits[low].asymptotic == 0.0
                    && fits[low].mse.sqrt() > tolerance
                    && (fits[high].asymptotic - delta.abs()).abs() > tolerance
                {
                    continue;
                }
            }
            group.push(j);
            if peak[j] < peak[lowest] {
                lowest = j;
            }
            matched[j] = true;
        }
        for j in group {
            if j == lowest {
                continue;
            }
            let delta = peak[j] - peak[lowest];
            let offset = if delta <= 128.0 * f64::EPSILON * peak[j] {
                0.0
            } else {
                delta
            };
            let mut shared = fits[lowest].clone();
            shared.asymptotic += offset;
            shared.params[0] = shared.asymptotic;
            for y in &mut shared.fitted {
                *y += offset;
            }
            shared.mse = shared
                .fitted
                .iter()
                .zip(curves.row(j))
                .map(|(v, y)| (v - y.max(0.0)).powi(2))
                .sum::<f64>()
                / curves.ncols() as f64;
            fits[j] = shared;
        }
    }
}

/// Fit an entire matrix of decay curves `(n_targets, n_lags)` in parallel.
pub fn fit_information_decay_matrix(
    mi_curves: &ArrayView2<f64>,
    lags: &[f64],
    model: &str,
    horizon: &str,
) -> Result<InformationImpactResult, String> {
    let (n_targets, n_lags) = mi_curves.dim();
    if n_lags != lags.len() {
        return Err("mi_curves.shape[1] must equal len(lags).".into());
    }
    validate_decay_spec(lags, model, horizon)?;
    let mut fits = (0..n_targets)
        .into_par_iter()
        .map(|i| fit_decay_curve(lags, &mi_curves.row(i).to_vec(), model, horizon))
        .collect::<Result<Vec<_>, _>>()?;
    if n_targets > 1 {
        match_transients(mi_curves, &mut fits);
    }

    let mut impact = Vec::with_capacity(n_targets);
    let mut asymptotic = Vec::with_capacity(n_targets);
    let mut mse = Vec::with_capacity(n_targets);
    let mut params = Vec::with_capacity(n_targets);
    let mut fitted_curves = Array2::<f64>::zeros((n_targets, n_lags));

    for (i, f) in fits.into_iter().enumerate() {
        impact.push(f.impact);
        asymptotic.push(f.asymptotic);
        mse.push(f.mse);
        params.push(f.params);
        for l in 0..n_lags {
            fitted_curves[[i, l]] = f.fitted[l];
        }
    }
    let roles = roles_at_resolution(&impact, &asymptotic, FIT_RESOLUTION)?;

    Ok(InformationImpactResult {
        impact,
        asymptotic,
        roles,
        mi_curves: mi_curves.to_owned(),
        fitted_curves,
        mse,
        params,
        lags: lags.to_vec(),
    })
}

// =========================================================================
// Direct port of cvanelteren/information_impact primitives
// =========================================================================

// I(A;B) = sum_a p(a) D(P(B|a) || P(B)). Evaluating the KL terms
// directly preserves the tail of a decay as the conditionals converge.
fn channel_information_bits(
    weights: &[f64],
    marginal: &mut [f64],
    shared: Option<&[f64]>,
    conditional: impl Fn(usize, usize) -> f64,
) -> f64 {
    let active = weights
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, w)| w > 0.0);
    compensated_sum(marginal.iter_mut().enumerate().map(|(b, q)| {
        // A common mass plus the nonnegative residual in each row.
        // Use the residuals directly to avoid subtracting two nearly
        // equal probabilities at long lags.
        let base = active
            .clone()
            .map(|(a, _)| conditional(a, b))
            .fold(f64::INFINITY, f64::min);
        let excess = |a| conditional(a, b) - base;
        let mean = compensated_sum(active.clone().map(|(a, w)| w * excess(a)));
        let common = shared.map_or(0.0, |row| row[b]) + base;
        *q = common + mean;
        if *q == 0.0 {
            return 0.0;
        }
        compensated_sum(active.clone().map(|(a, w)| {
            let r = excess(a);
            w * kl_cell_with_delta(common + r, *q, r - mean).1
        }))
    })) / LOG_2
}

fn probability_total(values: impl Iterator<Item = f64>) -> Result<f64, String> {
    let total = compensated_sum(values.map(|p| if p >= 0.0 { p } else { f64::NAN }));
    if !total.is_finite() {
        return Err("Probabilities must be finite and nonnegative.".into());
    }
    if (total - 1.0).abs() > 1e-7 {
        return Err("Probabilities must sum to one.".into());
    }
    Ok(total)
}

fn tensor_totals(p: &ArrayView3<f64>) -> Result<Array2<f64>, String> {
    if p.is_empty() {
        return Err("Probability tensors must be nonempty.".into());
    }
    let mut totals = Array2::zeros((p.dim().0, p.dim().1));
    for (total, row) in totals.iter_mut().zip(p.lanes(ndarray::Axis(2))) {
        *total = probability_total(row.iter().copied())?;
    }
    Ok(totals)
}

/// Conditional-snapshot MI as in `imi.infcy.mutualInformation(conditional, snapshots)`.
///
/// Given `conditionals` — a slice of `n_snapshots` 3D arrays each of shape
/// `(n_lags, n_nodes, n_states)` giving $P(S_i(t+\Delta) = x \mid \mathbf{S}(t) = s)$ —
/// and `snapshot_probs` giving $P(\mathbf{S}(t) = s)$, returns:
/// - `px`: marginal node distributions $P(S_i(t+\Delta) = x)$ of shape `(n_lags, n_nodes, n_states)`
/// - `mi`: lagged mutual information $I(S_i(t+\Delta); \mathbf{S}(t))$ in **bits** of shape `(n_lags, n_nodes)`.
pub fn mutual_information_decay_from_conditional(
    conditionals: &[ArrayView3<f64>],
    snapshot_probs: &[f64],
) -> Result<(Array3<f64>, Array2<f64>), String> {
    if conditionals.is_empty() || conditionals.len() != snapshot_probs.len() {
        return Err("conditionals and snapshot_probs must be non-empty and match in length.".into());
    }
    let total = probability_total(snapshot_probs.iter().copied())?;
    let weights: Vec<f64> = snapshot_probs.iter().map(|&p| p / total).collect();
    let active = snapshot_probs
        .iter()
        .position(|&w| w > 0.0)
        .ok_or("At least one snapshot must have positive mass.")?;
    let (n_lags, n_nodes, n_states) = conditionals[active].dim();
    let mut px = Array3::<f64>::zeros((n_lags, n_nodes, n_states));
    let mut totals = Vec::with_capacity(conditionals.len());
    for cond in conditionals {
        if cond.dim() != (n_lags, n_nodes, n_states) {
            return Err("All conditional tensors must share shape (n_lags, n_nodes, n_states).".into());
        }
        totals.push(tensor_totals(cond)?);
    }

    let mut mi = Array2::<f64>::zeros((n_lags, n_nodes));
    let mut row = vec![0.0; n_states];
    for d in 0..n_lags {
        for node in 0..n_nodes {
            mi[[d, node]] = channel_information_bits(&weights, &mut row, None, |a, b| {
                conditionals[a][[d, node, b]] / totals[a][[d, node]]
            });
            for (st, &p) in row.iter().enumerate() {
                px[[d, node, st]] = p;
            }
        }
    }
    Ok((px, mi))
}

/// Bayesian support estimate of Panzeri & Treves (1996), exact port of
/// `imi.utils.stats.pt_bayescount`.
pub fn pt_bayescount(probs: &[f64], nt: usize) -> f64 {
    let Ok(total) = probability_total(probs.iter().copied()) else {
        return f64::NAN;
    };
    if nt == 0 {
        return f64::NAN;
    }
    let dim = probs.len() as f64;
    let nt_f = nt as f64;
    let pr_nz: Vec<f64> = probs
        .iter()
        .copied()
        .filter(|&p| p > 0.0)
        .map(|p| p / total)
        .collect();
    let mut r_naive = pr_nz.len() as f64;
    if r_naive < dim {
        let prob_occ = |p: f64| -> f64 {
            if p >= 1.0 {
                1.0
            } else if p <= 0.0 {
                0.0
            } else {
                -(nt_f * (-p).ln_1p()).exp_m1()
            }
        };
        let mut r_expected: f64 = pr_nz.iter().map(|&p| prob_occ(p)).sum();
        let mut delta_r_prev = dim;
        let mut delta_r = (r_naive - r_expected).abs();
        let mut xtr = 0.0;
        let p_unocc = -(-(r_naive / nt_f).ln_1p() / nt_f).exp_m1();
        let occ_unocc = r_naive / (nt_f + r_naive);
        while delta_r < delta_r_prev && (r_naive + xtr) < dim {
            xtr += 1.0;
            let gamma = xtr * p_unocc;
            let scale = (1.0 - gamma) / (nt_f + r_naive);
            let mut sum_occ = 0.0;
            for &p in &pr_nz {
                let p_bayes = scale * (p * nt_f + 1.0);
                sum_occ += prob_occ(p_bayes);
            }
            r_expected = sum_occ + xtr * occ_unocc;
            delta_r_prev = delta_r;
            delta_r = (r_naive - r_expected).abs();
        }
        r_naive = r_naive + xtr - 1.0;
        if delta_r < delta_r_prev {
            r_naive += 1.0;
        }
    }
    r_naive
}

/// Panzeri & Treves (1996), Eq. (6), in bits. Each snapshot has `repeats` trials.
pub fn panzeri_treves_decay_bias(
    px: &ArrayView3<f64>,
    conditionals: &[ArrayView3<f64>],
    repeats: usize,
) -> Result<Array2<f64>, String> {
    if repeats == 0 || conditionals.is_empty() {
        return Err("Require a positive repeat count and at least one snapshot.".into());
    }
    let total = repeats
        .checked_mul(conditionals.len())
        .ok_or("Trial count overflow.")?;
    tensor_totals(px)?;
    let (n_lags, n_nodes, n_states) = px.dim();
    let mut rs = Array2::<f64>::zeros((n_lags, n_nodes));
    for cond in conditionals {
        tensor_totals(cond)?;
        if cond.dim() != (n_lags, n_nodes, n_states) {
            return Err("Conditional tensor shape mismatch with px.".into());
        }
        for d in 0..n_lags {
            for node in 0..n_nodes {
                let slice: Vec<f64> = (0..n_states).map(|s| cond[[d, node, s]]).collect();
                rs[[d, node]] += pt_bayescount(&slice, repeats) - 1.0;
            }
        }
    }
    let denom = 2.0 * (total as f64) * 2.0_f64.ln();
    let mut bias = Array2::<f64>::zeros((n_lags, n_nodes));
    for d in 0..n_lags {
        for node in 0..n_nodes {
            let slice: Vec<f64> = (0..n_states).map(|s| px[[d, node, s]]).collect();
            let r_s = pt_bayescount(&slice, total) - 1.0;
            bias[[d, node]] = (rs[[d, node]] - r_s) / denom;
        }
    }
    Ok(bias)
}

/// Standard Hellinger distance along the state axis (last axis) of two
/// `(n_lags, n_nodes, n_states)` probability tensors:
/// $H(P, Q) = \frac{1}{\sqrt{2}} \|\sqrt{P} - \sqrt{Q}\|_2 \in [0, 1]$.
pub fn hellinger_distance_curve(
    p1: &ArrayView3<f64>,
    p2: &ArrayView3<f64>,
) -> Result<Array2<f64>, String> {
    if p1.dim() != p2.dim() {
        return Err("p1 and p2 must have identical shapes.".into());
    }
    let (n_lags, n_nodes, n_states) = p1.dim();
    let totals_p1 = tensor_totals(p1)?;
    let totals_p2 = tensor_totals(p2)?;
    let mut out = Array2::<f64>::zeros((n_lags, n_nodes));
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for d in 0..n_lags {
        for node in 0..n_nodes {
            let mut norm = 0.0_f64;
            for st in 0..n_states {
                let x = p1[[d, node, st]] / totals_p1[[d, node]];
                let y = p2[[d, node, st]] / totals_p2[[d, node]];
                if x != y {
                    // sqrt(x) and sqrt(y) can round to the same float.
                    norm = norm.hypot((x - y) / (x.sqrt() + y.sqrt()));
                }
            }
            out[[d, node]] = norm * inv_sqrt2;
        }
    }
    Ok(out)
}

/// Interventional causal impact ($\gamma$) comparing nudged/intervened distributions
/// $P_{\text{nudge}}(\Delta)$ against unperturbed control distributions $P_{\text{ctrl}}(\Delta)$,
/// following van Elteren, Quax & Sloot (2022) & `imi/utils/pipeline.py`.
///
/// Computes per-lag KL divergence $D_{\text{KL}}(P_{\text{nudge}}(\Delta) \| P_{\text{ctrl}}(\Delta))$
/// (in bits if `bits=true`, nats if `bits=false`) summed across nodes, and fits the decay curve.
pub fn causal_impact(
    p_nudge: &ArrayView3<f64>,
    p_ctrl: &ArrayView3<f64>,
    lags: Option<&[f64]>,
    model: &str,
    horizon: &str,
    bits: bool,
) -> Result<(DecayFit, Array2<f64>, Vec<f64>), String> {
    if p_nudge.dim() != p_ctrl.dim() {
        return Err("p_nudge and p_ctrl must have identical shapes (n_lags, n_nodes, n_states).".into());
    }
    let (n_lags, n_nodes, n_states) = p_nudge.dim();
    let totals_p_nudge = tensor_totals(p_nudge)?;
    let totals_p_ctrl = tensor_totals(p_ctrl)?;
    let lag_vec: Vec<f64> = match lags {
        Some(l) => {
            if l.len() != n_lags {
                return Err("len(lags) must match p_nudge.shape[0].".into());
            }
            l.to_vec()
        }
        None => (0..n_lags).map(|i| i as f64).collect(),
    };
    let scale = if bits { 1.0 / 2.0_f64.ln() } else { 1.0 };
    let mut kl_per_node = Array2::<f64>::zeros((n_lags, n_nodes));
    let mut kl_total = vec![0.0; n_lags];

    for d in 0..n_lags {
        let mut tot = 0.0;
        for node in 0..n_nodes {
            let mut kl = 0.0;
            for st in 0..n_states {
                let p1 = p_nudge[[d, node, st]] / totals_p_nudge[[d, node]];
                let p2 = p_ctrl[[d, node, st]] / totals_p_ctrl[[d, node]];
                if p1 > 0.0 && p2 == 0.0 {
                    return Err("Infinite KL divergence outside control support prevents a finite decay fit.".into());
                }
                kl += kl_cell(p1, p2).1;
            }
            kl_per_node[[d, node]] = kl;
            tot += kl;
        }
        kl_total[d] = tot;
    }

    let mut fit = fit_decay_curve(&lag_vec, &kl_total, model, horizon)?;
    // Eq. (7) sums the full divergence, including any persistent effect.
    if horizon == "discrete_finite" {
        fit.impact = if matches!(model, "numerical" | "trapz") {
            kl_total.iter().sum()
        } else {
            fit.impact + fit.asymptotic * (lag_vec[n_lags - 1] - lag_vec[0] + 1.0)
        };
    } else if horizon == "discrete_infinite" && fit.asymptotic > 0.0 {
        fit.impact = f64::INFINITY;
    }
    // Fit only once in natural units. Convert information-valued
    // coefficients at the end so changing log base cannot select a
    // different optimum or change whether the causal sum diverges.
    if bits {
        fit.impact *= scale;
        fit.asymptotic *= scale;
        fit.mse *= scale * scale;
        for i in [0, 1, 3] {
            if let Some(v) = fit.params.get_mut(i) {
                *v *= scale;
            }
        }
        for v in fit
            .fitted
            .iter_mut()
            .chain(kl_total.iter_mut())
            .chain(kl_per_node.iter_mut())
        {
            *v *= scale;
        }
    }
    Ok((fit, kl_per_node, kl_total))
}

// =========================================================================
// Helper: validate mode and resolve target/source indices & lags
// =========================================================================

fn validate_mode(mode: &str) -> Result<(), String> {
    if matches!(mode, "system_to_node" | "node_to_system" | "sink" | "source") {
        Ok(())
    } else {
        Err("mode must be 'system_to_node' (alias 'sink') or 'node_to_system' (alias 'source').".into())
    }
}

fn decay_indices(n: usize, selection: Option<&[usize]>) -> Result<Vec<usize>, String> {
    let rows = selection.map_or_else(|| (0..n).collect(), |v| v.to_vec());
    let mut seen = vec![false; n];
    for &row in &rows {
        if row >= n || seen[row] {
            return Err("Decay indices must be distinct and within the data rows.".into());
        }
        seen[row] = true;
    }
    if rows.is_empty() {
        return Err("Select at least one source and one target.".into());
    }
    Ok(rows)
}

fn nonnegative_mi(mi: f64) -> Result<f64, String> {
    if !mi.is_finite() {
        return Err(
            "Non-finite lagged MI. Check the data, rank and available samples at each lag.".into(),
        );
    }
    Ok(mi.max(0.0))
}

fn is_source_mode(mode: &str) -> bool {
    matches!(mode, "node_to_system" | "source")
}

// =========================================================================
// 1. DISCRETE time-series information decay / impact / asymptotic info (bits)
// =========================================================================

/// Compute lagged mutual information curves from discrete multivariate time-series
/// `data` of shape `(n_vars, n_samples)` in **bits**.
///
/// - `mode="system_to_node"` (`"sink"`): $I(S_i(t + \Delta); \mathbf{S}_{\text{source}}(t))$
/// - `mode="node_to_system"` (`"source"`): $I(\mathbf{S}_{\text{source}}(t + \Delta); S_i(t))$
pub fn discrete_information_decay(
    data: &ArrayView2<i64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    bias_correction: bool,
) -> Result<Array2<f64>, String> {
    validate_mode(mode)?;
    let (n_vars, n_samples) = data.dim();
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let max_lag = *lags.iter().max().unwrap();
    if max_lag >= n_samples.saturating_sub(1) {
        return Err("max(lags) must be smaller than n_samples - 1.".into());
    }
    let targets = decay_indices(n_vars, target_idxs)?;
    let sources = decay_indices(n_vars, source_idxs)?;
    let source_mode = is_source_mode(mode);
    let n_targets = targets.len();
    let n_lags = lags.len();
    let d_src = sources.len();

    // Parallel over (target_pos, lag_pos)
    let pairs: Vec<(usize, usize)> = (0..n_targets)
        .flat_map(|ti| (0..n_lags).map(move |li| (ti, li)))
        .collect();

    let vals: Vec<f64> = pairs
        .par_iter()
        .map(|&(ti, li)| {
            let lag = lags[li];
            let node = targets[ti];
            let m = n_samples - lag;
            let mut counts: FxHashMap<Vec<i64>, usize> = FxHashMap::default();
            let mut cx: FxHashMap<Vec<i64>, usize> = FxHashMap::default();
            let mut cy: FxHashMap<i64, usize> = FxHashMap::default();
            for t in 0..m {
                let mut sx = Vec::with_capacity(d_src);
                let sy = if source_mode {
                    for &s in &sources {
                        sx.push(data[[s, t + lag]]);
                    }
                    data[[node, t]]
                } else {
                    for &s in &sources {
                        sx.push(data[[s, t]]);
                    }
                    data[[node, t + lag]]
                };
                *cx.entry(sx.clone()).or_insert(0) += 1;
                *cy.entry(sy).or_insert(0) += 1;
                sx.push(sy);
                *counts.entry(sx).or_insert(0) += 1;
            }
            let mut mi = count_mi_bits(
                m,
                counts.iter().map(|(state, &count)| {
                    let (node, system) = state.split_last().unwrap();
                    (count, cx[system], cy[node])
                }),
            );
            if bias_correction {
                let bias = mi_bias_nats(counts.len(), cx.len(), cy.len(), m) / 2.0_f64.ln();
                mi = (mi - bias).max(0.0);
            }
            mi
        })
        .collect();

    let mut out = Array2::<f64>::zeros((n_targets, n_lags));
    for ((ti, li), v) in pairs.into_iter().zip(vals.into_iter()) {
        out[[ti, li]] = v;
    }
    Ok(out)
}

pub fn discrete_information_impact(
    data: &ArrayView2<i64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    model: &str,
    horizon: &str,
    bias_correction: bool,
) -> Result<InformationImpactResult, String> {
    let curves = discrete_information_decay(data, lags, target_idxs, source_idxs, mode, bias_correction)?;
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();
    fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)
}

// =========================================================================
// 2. GAUSSIAN time-series information decay / impact / asymptotic info (nats)
// =========================================================================

pub fn gaussian_information_decay(
    data: &ArrayView2<f64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
) -> Result<Array2<f64>, String> {
    validate_mode(mode)?;
    let (n_vars, n_samples) = data.dim();
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let max_lag = *lags.iter().max().unwrap();
    if max_lag >= n_samples.saturating_sub(2) {
        return Err("max(lags) must be smaller than n_samples - 2.".into());
    }
    let targets = decay_indices(n_vars, target_idxs)?;
    let sources = decay_indices(n_vars, source_idxs)?;
    let source_mode = is_source_mode(mode);
    let n_targets = targets.len();
    let n_lags = lags.len();
    let d_src = sources.len();
    let src_local: Vec<usize> = (0..d_src).collect();
    let tgt_local: Vec<usize> = vec![d_src];

    // Check lag == 0 singularity when target is inside sources
    for &lag in lags {
        if lag == 0 {
            for &t in &targets {
                if sources.contains(&t) {
                    return Err(
                        "Continuous Gaussian lagged MI is infinite at lag=0 when a target is contained in source_idxs; start lags at 1.".into(),
                    );
                }
            }
        }
    }

    let pairs: Vec<(usize, usize)> = (0..n_targets)
        .flat_map(|ti| (0..n_lags).map(move |li| (ti, li)))
        .collect();

    let vals: Result<Vec<f64>, String> = pairs
        .par_iter()
        .map(|&(ti, li)| {
            let lag = lags[li];
            let node = targets[ti];
            let m = n_samples - lag;
            let mut stacked = Array2::<f64>::zeros((d_src + 1, m));
            for t in 0..m {
                if source_mode {
                    for (si, &s) in sources.iter().enumerate() {
                        stacked[[si, t]] = data[[s, t + lag]];
                    }
                    stacked[[d_src, t]] = data[[node, t]];
                } else {
                    for (si, &s) in sources.iter().enumerate() {
                        stacked[[si, t]] = data[[s, t]];
                    }
                    stacked[[d_src, t]] = data[[node, t + lag]];
                }
            }
            let mi = gaussian::empirical::Decomposition::lagged_information(
                &stacked.view(),
                &src_local,
                &tgt_local,
            )
            .map_err(|_| "Non-finite or rank-deficient Gaussian estimate at a requested lag.")?;
            nonnegative_mi(mi)
        })
        .collect();

    let mut out = Array2::<f64>::zeros((n_targets, n_lags));
    for ((ti, li), v) in pairs.into_iter().zip(vals?) {
        out[[ti, li]] = v;
    }
    Ok(out)
}

pub fn gaussian_information_impact(
    data: &ArrayView2<f64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    model: &str,
    horizon: &str,
) -> Result<InformationImpactResult, String> {
    let curves = gaussian_information_decay(data, lags, target_idxs, source_idxs, mode)?;
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();
    fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)
}

// =========================================================================
// 3. KNN time-series information decay / impact / asymptotic info (nats)
// =========================================================================

pub fn knn_information_decay(
    data: &ArrayView2<f64>,
    lags: &[usize],
    k: usize,
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    algorithm: usize,
    p: f64,
) -> Result<Array2<f64>, String> {
    validate_mode(mode)?;
    let (n_vars, n_samples) = data.dim();
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let max_lag = *lags.iter().max().unwrap();
    // At the longest lag each point still needs k other observations.
    knn::check_parameters(n_samples.saturating_sub(max_lag), k, p)?;
    let targets = decay_indices(n_vars, target_idxs)?;
    let sources = decay_indices(n_vars, source_idxs)?;
    for &lag in lags {
        if lag == 0 {
            for &t in &targets {
                if sources.contains(&t) {
                    return Err(
                        "Continuous KNN lagged MI is infinite at lag=0 when a target is contained in source_idxs; start lags at 1.".into(),
                    );
                }
            }
        }
    }

    let source_mode = is_source_mode(mode);
    let n_targets = targets.len();
    let n_lags = lags.len();
    let d_src = sources.len();
    let src_local: Vec<usize> = (0..d_src).collect();
    let tgt_local: Vec<usize> = vec![d_src];

    let mut out = Array2::<f64>::zeros((n_targets, n_lags));
    for (ti, &node) in targets.iter().enumerate() {
        for (li, &lag) in lags.iter().enumerate() {
            let m = n_samples - lag;
            let mut stacked = Array2::<f64>::zeros((d_src + 1, m));
            for t in 0..m {
                if source_mode {
                    for (si, &s) in sources.iter().enumerate() {
                        stacked[[si, t]] = data[[s, t + lag]];
                    }
                    stacked[[d_src, t]] = data[[node, t]];
                } else {
                    for (si, &s) in sources.iter().enumerate() {
                        stacked[[si, t]] = data[[s, t]];
                    }
                    stacked[[d_src, t]] = data[[node, t + lag]];
                }
            }
            let (_, mi) = knn::mutual_information(
                &src_local,
                &tgt_local,
                k,
                &stacked.view(),
                algorithm,
                p,
            )?;
            out[[ti, li]] = nonnegative_mi(mi)?;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn knn_information_impact(
    data: &ArrayView2<f64>,
    lags: &[usize],
    k: usize,
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    model: &str,
    horizon: &str,
    algorithm: usize,
    p: f64,
) -> Result<InformationImpactResult, String> {
    let curves = knn_information_decay(data, lags, k, target_idxs, source_idxs, mode, algorithm, p)?;
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();
    fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)
}

// =========================================================================
// 4. NEURAL time-series information decay / impact / asymptotic info (nats)
//    Note: neural convention is `(n_samples, n_features)`.
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn neural_information_decay(
    data: &ArrayView2<f64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<Array2<f64>, String> {
    validate_mode(mode)?;
    let (n_samples, n_vars) = data.dim();
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let max_lag = *lags.iter().max().unwrap();
    if max_lag >= n_samples.saturating_sub(4) {
        return Err("max(lags) is too large for n_samples.".into());
    }
    let targets = decay_indices(n_vars, target_idxs)?;
    let sources = decay_indices(n_vars, source_idxs)?;
    for &lag in lags {
        if lag == 0 {
            for &t in &targets {
                if sources.contains(&t) {
                    return Err(
                        "Continuous neural lagged MI is infinite at lag=0 when a target is contained in source_idxs; start lags at 1.".into(),
                    );
                }
            }
        }
    }

    let source_mode = is_source_mode(mode);
    let n_targets = targets.len();
    let n_lags = lags.len();
    let d_src = sources.len();
    let src_local: Vec<usize> = (0..d_src).collect();
    let tgt_local: Vec<usize> = vec![d_src];

    let mut out = Array2::<f64>::zeros((n_targets, n_lags));
    for (ti, &node) in targets.iter().enumerate() {
        for (li, &lag) in lags.iter().enumerate() {
            let m = n_samples - lag;
            let mut stacked = Array2::<f64>::zeros((m, d_src + 1));
            for t in 0..m {
                if source_mode {
                    for (si, &s) in sources.iter().enumerate() {
                        stacked[[t, si]] = data[[t + lag, s]];
                    }
                    stacked[[t, d_src]] = data[[t, node]];
                } else {
                    for (si, &s) in sources.iter().enumerate() {
                        stacked[[t, si]] = data[[t, s]];
                    }
                    stacked[[t, d_src]] = data[[t + lag, node]];
                }
            }
            let (_, mi) = neural::mutual_information(
                &src_local,
                &tgt_local,
                &stacked.view(),
                None,
                flow_cfg,
                train_cfg,
            );
            out[[ti, li]] = nonnegative_mi(mi)?;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn neural_information_impact(
    data: &ArrayView2<f64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    model: &str,
    horizon: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<InformationImpactResult, String> {
    let curves = neural_information_decay(data, lags, target_idxs, source_idxs, mode, flow_cfg, train_cfg)?;
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();
    fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)
}

// =========================================================================
// 5. MIXED time-series information decay / impact / asymptotic info (nats)
//    Indices 0..n_disc address discrete_vars; n_disc..n_disc+n_cont address continuous_vars.
// =========================================================================

#[allow(clippy::too_many_arguments)]
pub fn mixed_information_decay(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    continuous_estimator: &str,
    k: usize,
) -> Result<Array2<f64>, String> {
    validate_mode(mode)?;
    let (n_d, n_samples) = discrete_vars.dim();
    let (n_c, n_samples_c) = continuous_vars.dim();
    if n_samples != n_samples_c {
        return Err("discrete_vars and continuous_vars must have the same number of samples.".into());
    }
    let n_total = n_d + n_c;
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let max_lag = *lags.iter().max().unwrap();
    // The mixed estimator sets the effective k separately in each
    // selected class. A purely discrete pair needs no neighbors at all.
    if max_lag >= n_samples.saturating_sub(1) {
        return Err("At least two aligned samples are required at every lag.".into());
    }
    let targets = decay_indices(n_total, target_idxs)?;
    let sources = decay_indices(n_total, source_idxs)?;
    for &lag in lags {
        if lag == 0 {
            for &t in &targets {
                if t >= n_d && sources.contains(&t) {
                    return Err(
                        "Mixed lagged MI is infinite at lag=0 for continuous targets inside source_idxs; start lags at 1.".into(),
                    );
                }
            }
        }
    }

    let source_mode = is_source_mode(mode);
    if continuous_vars.iter().any(|v| !v.is_finite()) {
        return Err("Continuous observations must be finite.".into());
    }
    let n_targets = targets.len();
    let n_lags = lags.len();

    let src_disc: Vec<usize> = sources.iter().copied().filter(|&i| i < n_d).collect();
    let src_cont: Vec<usize> = sources.iter().copied().filter(|&i| i >= n_d).map(|i| i - n_d).collect();

    let mut out = Array2::<f64>::zeros((n_targets, n_lags));
    for (ti, &node) in targets.iter().enumerate() {
        let tgt_is_disc = node < n_d;
        for (li, &lag) in lags.iter().enumerate() {
            let m = n_samples - lag;
            if lag == 0 && tgt_is_disc && sources.contains(&node) {
                // Conditioning on a vector that includes the label reveals
                // it exactly. No continuous density needs to be fitted.
                out[[ti, li]] = mixed::subset_entropy(
                    &[node],
                    discrete_vars,
                    continuous_vars,
                    continuous_estimator,
                    k,
                )?
                .1;
                continue;
            }
            // The law here consists of the selected system at one time and
            // the selected node at the other. Fit both marginals on this pair.
            let total_d = src_disc.len() + if tgt_is_disc { 1 } else { 0 };
            let total_c = src_cont.len() + if tgt_is_disc { 0 } else { 1 };
            let mut d_mat = Array2::<i64>::zeros((total_d, m));
            let mut c_mat = Array2::<f64>::zeros((total_c, m));

            for t in 0..m {
                let (t_src, t_tgt) = if source_mode { (t + lag, t) } else { (t, t + lag) };
                for (di, &sd) in src_disc.iter().enumerate() {
                    d_mat[[di, t]] = discrete_vars[[sd, t_src]];
                }
                for (ci, &sc) in src_cont.iter().enumerate() {
                    c_mat[[ci, t]] = continuous_vars[[sc, t_src]];
                }
                if tgt_is_disc {
                    d_mat[[src_disc.len(), t]] = discrete_vars[[node, t_tgt]];
                } else {
                    c_mat[[src_cont.len(), t]] = continuous_vars[[node - n_d, t_tgt]];
                }
            }

            let mut idxs_src = Vec::with_capacity(src_disc.len() + src_cont.len());
            for di in 0..src_disc.len() {
                idxs_src.push(di);
            }
            for ci in 0..src_cont.len() {
                idxs_src.push(total_d + ci);
            }
            let idx_tgt = if tgt_is_disc {
                vec![src_disc.len()]
            } else {
                vec![total_d + src_cont.len()]
            };

            let (_, mi) = mixed::subset_mutual_information(
                &idxs_src,
                &idx_tgt,
                &d_mat.view(),
                &c_mat.view(),
                continuous_estimator,
                k,
            )?;
            out[[ti, li]] = nonnegative_mi(mi)?;
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn mixed_information_impact(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    model: &str,
    horizon: &str,
    continuous_estimator: &str,
    k: usize,
) -> Result<InformationImpactResult, String> {
    let curves = mixed_information_decay(
        discrete_vars,
        continuous_vars,
        lags,
        target_idxs,
        source_idxs,
        mode,
        continuous_estimator,
        k,
    )?;
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();
    fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)
}

/// Compute dynamical node roles across macrostate partitions following Eq. (4) of
/// van Elteren, Quax & Sloot (2024, Entropy 26(12), 1050):
///
/// $$r_i = \max_{\langle S \rangle} \mu^*(s_i \mid \langle S \rangle)
///       - \max_{\langle S \rangle} \omega^*(s_i \mid \langle S \rangle) \in [-1, 1]$$
///
/// where `impact` and `asymptotic` have shape `(n_partitions, n_nodes)` and are
/// min-max normalized to `[0, 1]` before taking the maximum over partitions.
pub fn node_roles_partitioned(
    impact: &ArrayView2<f64>,
    asymptotic: &ArrayView2<f64>,
) -> Result<Vec<f64>, String> {
    partitioned_roles(impact, asymptotic, 0.0)
}

fn partitioned_roles(
    impact: &ArrayView2<f64>,
    asymptotic: &ArrayView2<f64>,
    resolution: f64,
) -> Result<Vec<f64>, String> {
    if impact.dim() != asymptotic.dim() {
        return Err("impact and asymptotic must have identical shapes (n_partitions, n_nodes).".into());
    }
    let (n_part, n_nodes) = impact.dim();
    if n_part == 0 || n_nodes == 0 {
        return Ok(Vec::new());
    }
    // Global min-max scaling commutes with the column maxima.
    let mu = role_scale(impact.iter(), resolution)?;
    let omega = role_scale(asymptotic.iter(), resolution)?;
    Ok((0..n_nodes)
        .map(|i| {
            let m = impact
                .column(i)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            let w = asymptotic
                .column(i)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            mu(m) - omega(w)
        })
        .collect())
}

/// Result of macrostate-partitioned (conditional) Information Impact & Asymptotic Information
/// following Eqs. (3)-(4) of van Elteren, Quax & Sloot (2024, Entropy 26(12), 1050).
#[derive(Debug, Clone)]
pub struct PartitionedImpactResult {
    pub partitions: Vec<i64>,
    /// Shape `(n_partitions, n_nodes)`
    pub impact: Array2<f64>,
    /// Shape `(n_partitions, n_nodes)`
    pub asymptotic: Array2<f64>,
    /// Shape `(n_nodes,)` following Eq. (4)
    pub roles: Vec<f64>,
    /// Shape `(n_partitions, n_nodes, n_lags)`
    pub mi_curves: Array3<f64>,
    /// Shape `(n_partitions, n_nodes, n_lags)`
    pub fitted_curves: Array3<f64>,
    /// Shape `(n_partitions, n_nodes)`
    pub mse: Array2<f64>,
    pub lags: Vec<f64>,
}

/// Grassmann-Taksar-Heyman state reduction. Summing off-diagonal
/// probabilities preserves small escape rates even when 1-P[i,i] rounds
/// to zero. Leave one representative of each closed class in the chain
/// and propagate uniform starting mass to obtain its absorption weight.
fn stationary_distribution(p: &Array2<f64>) -> Vec<f64> {
    // A chain of small transitions can underflow even if its stationary
    // probabilities are well balanced. Retry in log coordinates *before*
    // a lost path is mistaken for a second closed communicating class.
    reduce_chain::<false>(p)
        .unwrap_or_else(|| reduce_chain::<true>(p).expect("log weights retain all positive paths"))
}

fn reduce_chain<const LOG: bool>(p: &Array2<f64>) -> Option<Vec<f64>> {
    let zero = if LOG { f64::NEG_INFINITY } else { 0.0 };
    let encode = |v: f64| if LOG { v.ln() } else { v };
    let add = |a: f64, b: f64| {
        if !LOG {
            a + b
        } else if a == zero || b == zero {
            a.max(b)
        } else {
            a.max(b) + (-(a - b).abs()).exp().ln_1p()
        }
    };
    let mul = |a: f64, b: f64| {
        if LOG {
            Some(a + b)
        } else if a == 0.0 || b == 0.0 || a == 1.0 || b == 1.0 {
            Some(a * b)
        } else {
            let v = a * b;
            v.is_normal().then_some(v)
        }
    };
    let div = |a: f64, b: f64| {
        if LOG {
            Some(a - b)
        } else {
            let v = a / b;
            (v.is_normal() || a == 0.0).then_some(v)
        }
    };
    let n = p.nrows();
    let mut q = p.mapv(encode);
    let mut mass = vec![encode(1.0 / n as f64); n];
    let mut exit = vec![zero; n];
    let mut destinations = Vec::new();
    for k in (0..n).rev() {
        destinations.clear();
        // States above k have been eliminated unless they are absorbing
        // representatives. The upper triangle retains back-solve weights.
        for j in 0..n {
            if (j < k || (j > k && exit[j] == zero)) && q[[k, j]] > zero {
                destinations.push(j);
                exit[k] = add(exit[k], q[[k, j]]);
            }
        }
        for &j in &destinations {
            let prob = div(q[[k, j]], exit[k])?;
            mass[j] = add(mass[j], mul(mass[k], prob)?);
            q[[k, j]] = prob;
        }
        for i in 0..k {
            let incoming = q[[i, k]];
            if incoming > zero {
                for &j in &destinations {
                    if i != j {
                        q[[i, j]] = add(q[[i, j]], mul(incoming, q[[k, j]])?);
                    }
                }
            }
        }
    }

    // Within a closed class, balance incoming and outgoing probability at
    // k, normalizing at every step to avoid overflow for small exit rates.
    let mut pi = vec![zero; n];
    let mut class = vec![None; n];
    for k in 0..n {
        if exit[k] == zero {
            class[k] = Some(k);
            pi[k] = encode(1.0);
            continue;
        }
        let mut incoming = zero;
        for i in 0..k {
            if pi[i] > zero && q[[i, k]] > zero {
                incoming = add(incoming, mul(pi[i], q[[i, k]])?);
                class[k] = class[i];
            }
        }
        if class[k].is_some() {
            let total = add(incoming, exit[k]);
            pi[k] = div(incoming, total)?;
            let retain = div(exit[k], total)?;
            for i in 0..k {
                if class[i] == class[k] {
                    pi[i] = mul(pi[i], retain)?;
                }
            }
        }
    }
    for i in 0..n {
        if let Some(root) = class[i] {
            pi[i] = mul(pi[i], mass[root])?;
        }
        if LOG {
            pi[i] = pi[i].exp();
        }
    }
    // At stationarity pi = pi P. One evaluation in the original basis
    // gives exactly equal weights for identical incoming columns, even
    // when the eliminations visited the two states in different orders.
    // Otherwise an ulp of asymmetry can give an independent node a role.
    let mut projected = Vec::with_capacity(n);
    for (j, col) in p.columns().into_iter().enumerate() {
        let scale = crate::core_math::binary_unit(pi[j]);
        let sum = compensated_sum(
            col.iter()
                .zip(&pi)
                .filter(|&(&v, _)| v > 0.0)
                .map(|(&v, &w)| (w / scale) * v),
        );
        projected.push(sum * scale);
    }
    let total = compensated_sum(projected.iter().copied());
    for w in &mut projected {
        *w /= total;
    }
    Some(projected)
}

/// Normalize accepted row-sum roundoff before propagating to long lags.
fn markov_initial(
    p: &ArrayView2<f64>,
    initial: Option<&[f64]>,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let (m, m2) = p.dim();
    if m == 0 || m != m2 {
        return Err("transition_matrix must be a non-empty square matrix.".into());
    }
    let mut p = p.to_owned();
    for mut row in p.rows_mut() {
        let total = probability_total(row.iter().copied())?;
        if total != 1.0 {
            row /= total;
        }
    }
    let pi = if let Some(d) = initial {
        if d.len() != m || d.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err("initial_dist requires one nonnegative finite weight per state.".into());
        }
        let scale = d.iter().copied().fold(0.0, f64::max);
        if scale == 0.0 {
            return Err("initial_dist must have positive mass.".into());
        }
        let scale = crate::core_math::binary_unit(scale);
        let total = compensated_sum(d.iter().map(|&v| v / scale));
        d.iter().map(|&v| (v / scale) / total).collect()
    } else {
        stationary_distribution(&p)
    };
    Ok((p, pi))
}

/// A bidirectional edge from r to each other state fixes the candidate
/// stationary ratios pi_i / pi_r = P_ri / P_ir. Detailed balance then
/// reduces to the cycle condition on every triangle through r. This is
/// a sufficient test only. If inconclusive we propagate forwards.
fn reversible_via_hub(p: &Array2<f64>) -> bool {
    use crate::core_math::cycle_product;
    let n = p.nrows();
    let Some(r) = (0..n).find(|&r| (0..n).all(|i| i == r || (p[[r, i]] > 0.0 && p[[i, r]] > 0.0)))
    else {
        return false;
    };
    (0..n).all(|i| {
        i == r
            || (0..i).all(|j| {
                j == r
                    || cycle_product(p[[r, i]], p[[i, j]], p[[j, r]])
                        == cycle_product(p[[r, j]], p[[j, i]], p[[i, r]])
            })
    })
}

/// Exact Markov-chain information decay curves (in **bits**) via matrix-vector propagation
/// (van Elteren, Quax & Sloot 2024, Appendix A.5).
///
/// - `transition_matrix`: `(n_states, n_states)` row-stochastic matrix $P_{uv} = P(S^{t+1}=v \mid S^t=u)$.
/// - `state_table`: `(n_states, n_nodes)` discrete state of each node in each system configuration.
/// - `initial_dist`: optional initial state distribution $p(S^\tau)$ (defaults to stationary $\pi P = \pi$).
/// - `mode="node_to_system"` (default, Eqs. 2-3): exact $I(s_i^\tau : S^{\tau + \Delta})$.
/// - `mode="system_to_node"` (`"sink"`): exact $I(s_i^{\tau + \Delta} : S^\tau)$.
pub fn exact_markov_information_decay(
    transition_matrix: &ArrayView2<f64>,
    state_table: &ArrayView2<i64>,
    initial_dist: Option<&[f64]>,
    lags: &[usize],
    mode: &str,
) -> Result<Array2<f64>, String> {
    validate_mode(mode)?;
    let (m, m2) = transition_matrix.dim();
    if m == 0 || m != m2 {
        return Err("transition_matrix must be a non-empty square matrix.".into());
    }
    let (m_tbl, n_nodes) = state_table.dim();
    if m_tbl != m || n_nodes == 0 {
        return Err("state_table must have shape (n_states, n_nodes) with n_nodes >= 1.".into());
    }
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let (transition_matrix, pi0) = markov_initial(transition_matrix, initial_dist)?;

    let max_lag = *lags.iter().max().unwrap();
    let mut lag_map: HashMap<usize, Vec<usize>> = HashMap::new();
    for (li, &lag) in lags.iter().enumerate() {
        lag_map.entry(lag).or_default().push(li);
    }

    // Remap each node's alphabet to 0..A_i
    let mut node_codes: Vec<Vec<usize>> = Vec::with_capacity(n_nodes);
    let mut node_cards: Vec<usize> = Vec::with_capacity(n_nodes);
    for i in 0..n_nodes {
        let mut uniq: Vec<i64> = (0..m).map(|u| state_table[[u, i]]).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut map = HashMap::with_capacity(uniq.len());
        for (idx, &v) in uniq.iter().enumerate() {
            map.insert(v, idx);
        }
        node_codes.push((0..m).map(|u| map[&state_table[[u, i]]]).collect());
        node_cards.push(uniq.len());
    }

    let n_lags = lags.len();
    let mut out = Array2::<f64>::zeros((n_nodes, n_lags));

    // Reversibility at stationarity equates the two directions.
    // Backward propagation starts with exact indicators and cannot
    // seed a spurious slow mode from rounded conditional weights.
    let reversible = initial_dist.is_none() && reversible_via_hub(&transition_matrix);
    if is_source_mode(mode) && !reversible {
        // Parallel across nodes: propagate v_{i,a}^(t) = v_{i,a}^(0) P^t
        // Split off the common mass of every transition row. This is
        // exact for an iid kernel, including when P has non-dyadic entries.
        let mut kernel = transition_matrix;
        let mut base = vec![0.0; m];
        for (v, mut col) in kernel.columns_mut().into_iter().enumerate() {
            base[v] = col.iter().copied().fold(f64::INFINITY, f64::min);
            col -= base[v];
        }
        let rows: Vec<Vec<f64>> = (0..n_nodes)
            .into_par_iter()
            .map(|i| {
                let n_a = node_cards[i];
                let codes = &node_codes[i];
                let mut groups = vec![Vec::new(); n_a];
                for u in 0..m {
                    groups[codes[u]].push(pi0[u]);
                }
                let p_a: Vec<_> = groups.into_iter().map(compensated_sum).collect();
                // Sum joint masses before the first conditional division.
                // Binary scaling keeps small source classes representable.
                let units: Vec<_> = p_a.iter().map(|&p| crate::core_math::binary_unit(p)).collect();
                let mut mass: Vec<_> = p_a.iter().zip(&units).map(|(p,u)| p/u).collect();
                let mut vecs: Vec<Vec<f64>> = vec![vec![0.0; m]; n_a];
                for u in 0..m {
                    let a = codes[u];
                    vecs[a][u] = pi0[u] / units[a];
                }
                let mut buf = vec![crate::core_math::CompensatedSum::default(); m];
                let mut shared = vec![0.0; m];
                let mut marginal = vec![0.0; m];
                let mut row_out = vec![0.0; n_lags];
                for t in 0..=max_lag {
                    if let Some(indices) = lag_map.get(&t) {
                        let mi = channel_information_bits(&p_a, &mut marginal, Some(&shared), |a, v| vecs[a][v] / mass[a]);
                        for &li in indices {
                            row_out[li] = mi;
                        }
                    }
                    if t < max_lag {
                        // If C_a = shared + R_a, then C_a P = base +
                        // shared K + R_a K, where K = P - 1 base^T.
                        // Remove the column minima from R K at each
                        // step. Even if the rows agree to machine
                        // precision we retain their tiny differences.
                        let propagate = |row: &mut [f64], scale: f64, tmp: &mut [crate::core_math::CompensatedSum]| {
                            tmp.fill(crate::core_math::CompensatedSum::default());
                            for (u,&w) in row.iter().enumerate() {
                                if w != 0.0 {
                                    for (out,&v) in tmp.iter_mut().zip(kernel.row(u)) {
                                        *out += w*v;
                                    }
                                }
                            }
                            for (out, val) in row.iter_mut().zip(tmp) {
                                *out = val.total()/scale;
                            }
                        };
                        propagate(&mut shared, 1.0, &mut buf);
                        for a in 0..n_a {
                            if p_a[a] == 0.0 {
                                continue;
                            }
                            propagate(&mut vecs[a], mass[a], &mut buf);
                            mass[a] = 1.0;
                        }
                        for v in 0..m {
                            let common = (0..n_a).filter(|&a| p_a[a]>0.0)
                                .map(|a| vecs[a][v]).fold(f64::INFINITY, f64::min);
                            shared[v] += base[v] + common;
                            for a in 0..n_a {
                                if p_a[a] > 0.0 {
                                    vecs[a][v] -= common;
                                }
                            }
                        }
                    }
                }
                row_out
            })
            .collect();

        for (i, row) in rows.into_iter().enumerate() {
            for (li, val) in row.into_iter().enumerate() {
                out[[i, li]] = val;
            }
        }
    } else {
        // mode = "system_to_node" ("sink"): w_{i,a}^(t+1) = P w_{i,a}^(t)
        let rows: Vec<Vec<f64>> = (0..n_nodes)
            .into_par_iter()
            .map(|i| {
                let n_a = node_cards[i];
                let codes = &node_codes[i];
                let mut cols: Vec<Vec<f64>> = vec![vec![0.0; m]; n_a];
                for u in 0..m {
                    cols[codes[u]][u] = 1.0;
                }
                let mut buf = vec![0.0; m];
                let mut marg = vec![0.0; n_a];
                let mut shared = vec![0.0; n_a];
                let mut row_out = vec![0.0; n_lags];
                for t in 0..=max_lag {
                    if let Some(indices) = lag_map.get(&t) {
                        let mi =
                            channel_information_bits(&pi0, &mut marg, Some(&shared), |u, a| {
                                cols[a][u]
                            });
                        for &li in indices {
                            row_out[li] = mi;
                        }
                    }
                    if t < max_lag {
                        for a in 0..n_a {
                            // P preserves a constant column, so propagate
                            // only what distinguishes the starting states.
                            for u in 0..m {
                                buf[u] = compensated_sum(
                                    (0..m).map(|v| transition_matrix[[u, v]] * cols[a][v]),
                                );
                            }
                            let common = buf.iter().copied().fold(f64::INFINITY, f64::min);
                            shared[a] += common;
                            for x in &mut buf {
                                *x -= common;
                            }
                            std::mem::swap(&mut cols[a], &mut buf);
                        }
                    }
                }
                row_out
            })
            .collect();

        for (i, row) in rows.into_iter().enumerate() {
            for (li, val) in row.into_iter().enumerate() {
                out[[i, li]] = val;
            }
        }
    }

    Ok(out)
}

/// Exact Markov-chain Information Impact & Asymptotic Information (in bits).
#[allow(clippy::too_many_arguments)]
pub fn exact_markov_information_impact(
    transition_matrix: &ArrayView2<f64>,
    state_table: &ArrayView2<i64>,
    initial_dist: Option<&[f64]>,
    lags: &[usize],
    mode: &str,
    model: &str,
    horizon: &str,
) -> Result<InformationImpactResult, String> {
    let curves = exact_markov_information_decay(
        transition_matrix,
        state_table,
        initial_dist,
        lags,
        mode,
    )?;
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();
    fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)
}

/// Exact macrostate-partitioned Markov Information Impact, Asymptotic Information, and
/// Eq. (4) initiator/stabilizer roles following van Elteren, Quax & Sloot (2024, Entropy 26(12), 1050).
#[allow(clippy::too_many_arguments)]
pub fn exact_markov_partitioned_information_impact(
    transition_matrix: &ArrayView2<f64>,
    state_table: &ArrayView2<i64>,
    partition: &[i64],
    initial_dist: Option<&[f64]>,
    lags: &[usize],
    mode: &str,
    model: &str,
    horizon: &str,
) -> Result<PartitionedImpactResult, String> {
    let (m, _) = transition_matrix.dim();
    let (_, n_nodes) = state_table.dim();
    if partition.len() != m {
        return Err("partition length must equal n_states.".into());
    }
    let (_, pi_full) = markov_initial(transition_matrix, initial_dist)?;

    let mut uniq_parts: Vec<i64> = partition.to_vec();
    uniq_parts.sort_unstable();
    uniq_parts.dedup();

    // Retain partitions with positive probability mass
    let mut kept_parts = Vec::new();
    let mut cond_dists = Vec::new();
    for &gamma in &uniq_parts {
        let mut d = vec![0.0; m];
        let mut mass = 0.0;
        for u in 0..m {
            if partition[u] == gamma {
                d[u] = pi_full[u];
                mass += pi_full[u];
            }
        }
        if mass > 0.0 {
            for x in &mut d {
                *x /= mass;
            }
            kept_parts.push(gamma);
            cond_dists.push(d);
        }
    }
    if kept_parts.is_empty() {
        return Err("No partition has positive probability mass.".into());
    }

    let n_p = kept_parts.len();
    let n_lags = lags.len();
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();

    let mut impact = Array2::<f64>::zeros((n_p, n_nodes));
    let mut asymptotic = Array2::<f64>::zeros((n_p, n_nodes));
    let mut mse = Array2::<f64>::zeros((n_p, n_nodes));
    let mut mi_curves = Array3::<f64>::zeros((n_p, n_nodes, n_lags));
    let mut fitted_curves = Array3::<f64>::zeros((n_p, n_nodes, n_lags));

    for (pi_idx, dist_g) in cond_dists.iter().enumerate() {
        let res = exact_markov_information_impact(
            transition_matrix,
            state_table,
            Some(dist_g),
            lags,
            mode,
            model,
            horizon,
        )?;
        for i in 0..n_nodes {
            impact[[pi_idx, i]] = res.impact[i];
            asymptotic[[pi_idx, i]] = res.asymptotic[i];
            mse[[pi_idx, i]] = res.mse[i];
            for l in 0..n_lags {
                mi_curves[[pi_idx, i, l]] = res.mi_curves[[i, l]];
                fitted_curves[[pi_idx, i, l]] = res.fitted_curves[[i, l]];
            }
        }
    }

    let roles = partitioned_roles(&impact.view(), &asymptotic.view(), FIT_RESOLUTION)?;
    Ok(PartitionedImpactResult {
        partitions: kept_parts,
        impact,
        asymptotic,
        roles,
        mi_curves,
        fitted_curves,
        mse,
        lags: lags_f,
    })
}

/// Time-series macrostate-partitioned discrete Information Impact & Asymptotic Information
/// following Eqs. (3)-(4) of van Elteren, Quax & Sloot (2024, Entropy 26(12), 1050).
///
/// For each macrostate partition value $\gamma$ in `partition` (length `n_samples`),
/// evaluates $I(s_i^\tau : S^{\tau+\Delta} \mid \langle S^\tau \rangle = \gamma)$ (in bits)
/// over all initial indices $\tau$ satisfying `partition[tau] == gamma`.
#[allow(clippy::too_many_arguments)]
pub fn discrete_partitioned_information_impact(
    data: &ArrayView2<i64>,
    partition: &[i64],
    lags: &[usize],
    target_idxs: Option<&[usize]>,
    source_idxs: Option<&[usize]>,
    mode: &str,
    model: &str,
    horizon: &str,
    bias_correction: bool,
    min_samples: usize,
) -> Result<PartitionedImpactResult, String> {
    validate_mode(mode)?;
    let (n_vars, n_samples) = data.dim();
    if partition.len() != n_samples {
        return Err("partition length must equal n_samples.".into());
    }
    if lags.is_empty() {
        return Err("lags must be non-empty.".into());
    }
    let max_lag = *lags.iter().max().unwrap();
    if max_lag >= n_samples.saturating_sub(2) {
        return Err("max(lags) is too large for n_samples.".into());
    }
    let targets = decay_indices(n_vars, target_idxs)?;
    let sources = decay_indices(n_vars, source_idxs)?;
    let source_mode = is_source_mode(mode);
    let n_targets = targets.len();
    let n_lags = lags.len();
    let lags_f: Vec<f64> = lags.iter().map(|&l| l as f64).collect();

    // Group valid initial indices tau by partition label
    let mut part_indices: HashMap<i64, Vec<usize>> = HashMap::new();
    for t in 0..(n_samples - max_lag) {
        part_indices.entry(partition[t]).or_default().push(t);
    }
    let mut kept_parts: Vec<i64> = part_indices
        .iter()
        .filter(|(_, v)| v.len() >= min_samples.max(2))
        .map(|(&k, _)| k)
        .collect();
    kept_parts.sort_unstable();
    if kept_parts.is_empty() {
        return Err("No macrostate partition meets min_samples.".into());
    }

    let n_p = kept_parts.len();
    let mut impact = Array2::<f64>::zeros((n_p, n_targets));
    let mut asymptotic = Array2::<f64>::zeros((n_p, n_targets));
    let mut mse = Array2::<f64>::zeros((n_p, n_targets));
    let mut mi_curves = Array3::<f64>::zeros((n_p, n_targets, n_lags));
    let mut fitted_curves = Array3::<f64>::zeros((n_p, n_targets, n_lags));

    for (pi_idx, &gamma) in kept_parts.iter().enumerate() {
        let taus = &part_indices[&gamma];
        let mut curves = Array2::<f64>::zeros((n_targets, n_lags));
        let n_eff = taus.len();

        for (li, &lag) in lags.iter().enumerate() {
            // Map system-state tuple at t_sys across tau in taus to compact IDs
            let mut sys_map: HashMap<Vec<i64>, usize> = HashMap::new();
            let mut sys_ids = Vec::with_capacity(n_eff);
            let mut sys_counts: Vec<usize> = Vec::new();
            for &tau in taus {
                let t_sys = if source_mode { tau + lag } else { tau };
                let mut key = Vec::with_capacity(sources.len());
                for &s in &sources {
                    key.push(data[[s, t_sys]]);
                }
                let id = if let Some(&existing) = sys_map.get(&key) {
                    sys_counts[existing] += 1;
                    existing
                } else {
                    let next = sys_counts.len();
                    sys_map.insert(key, next);
                    sys_counts.push(1);
                    next
                };
                sys_ids.push(id);
            }
            let r_sys = sys_counts.len();

            for (ti, &node) in targets.iter().enumerate() {
                let mut node_counts: FxHashMap<i64, usize> = FxHashMap::default();
                let mut joint_counts: FxHashMap<(i64, usize), usize> = FxHashMap::default();
                for (k_idx, &tau) in taus.iter().enumerate() {
                    let t_node = if source_mode { tau } else { tau + lag };
                    let nv = data[[node, t_node]];
                    *node_counts.entry(nv).or_insert(0) += 1;
                    *joint_counts.entry((nv, sys_ids[k_idx])).or_insert(0) += 1;
                }
                let mut mi = count_mi_bits(
                    n_eff,
                    joint_counts
                        .iter()
                        .map(|(&(node, sid), &count)| (count, node_counts[&node], sys_counts[sid])),
                );
                if bias_correction {
                    let r_node = node_counts.len();
                    let r_joint = joint_counts.len();
                    let bias = mi_bias_nats(r_joint, r_node, r_sys, n_eff) / 2.0_f64.ln();
                    mi = (mi - bias).max(0.0);
                }
                curves[[ti, li]] = mi.max(0.0);
            }
        }

        let res = fit_information_decay_matrix(&curves.view(), &lags_f, model, horizon)?;
        for ti in 0..n_targets {
            impact[[pi_idx, ti]] = res.impact[ti];
            asymptotic[[pi_idx, ti]] = res.asymptotic[ti];
            mse[[pi_idx, ti]] = res.mse[ti];
            for li in 0..n_lags {
                mi_curves[[pi_idx, ti, li]] = res.mi_curves[[ti, li]];
                fitted_curves[[pi_idx, ti, li]] = res.fitted_curves[[ti, li]];
            }
        }
    }

    let roles = partitioned_roles(&impact.view(), &asymptotic.view(), FIT_RESOLUTION)?;
    Ok(PartitionedImpactResult {
        partitions: kept_parts,
        impact,
        asymptotic,
        roles,
        mi_curves,
        fitted_curves,
        mse,
        lags: lags_f,
    })
}

// =========================================================================
// Unit tests
// =========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn stationary_weights_survive_rounded_self_loops() {
        for jump in [1e-18, 1e-120, 1e-310] {
            let transition = ndarray::array![[1., 2. * jump], [jump, 1.]];
            let weights = stationary_distribution(&transition);
            assert!((weights[0] - 1. / 3.).abs() < 1e-14);
            assert!((weights[1] - 2. / 3.).abs() < 1e-14);
        }
    }

    #[test]
    fn test_varpro_double_and_single_exp_exact() {
        let lags: Vec<f64> = (0..45).map(|i| i as f64).collect();

        // Exact double exponential: omega = 0.15, b = 0.6, c = 0.5, d = 0.25, e = 0.08
        // True impact = 0.6 / 0.5 + 0.25 / 0.08 = 4.325
        let y_dbl: Vec<f64> = lags
            .iter()
            .map(|&t| 0.15 + 0.6 * (-0.5 * t).exp() + 0.25 * (-0.08 * t).exp())
            .collect();
        let fit = fit_decay_curve(&lags, &y_dbl, "double_exp", "infinite").unwrap();
        assert!((fit.asymptotic - 0.15).abs() < 1e-4, "omega={}", fit.asymptotic);
        assert!((fit.impact - 4.325).abs() < 1e-3, "impact={}", fit.impact);
        assert!(fit.mse < 1e-10, "mse={}", fit.mse);

        // Exact single exponential: omega = 0.2, b = 0.8, c = 0.3 => impact = 0.8 / 0.3
        let y_sgl: Vec<f64> = lags
            .iter()
            .map(|&t| 0.2 + 0.8 * (-0.3 * t).exp())
            .collect();
        let fit_s = fit_decay_curve(&lags, &y_sgl, "single_exp", "infinite").unwrap();
        assert!((fit_s.asymptotic - 0.2).abs() < 1e-5);
        assert!((fit_s.impact - (0.8 / 0.3)).abs() < 1e-4);
        assert!(fit_s.mse < 1e-12);

        // Constant persistent curve: omega = 0.4, impact = 0.0
        let y_const = vec![0.4; lags.len()];
        let fit_c = fit_decay_curve(&lags, &y_const, "double_exp", "infinite").unwrap();
        assert!((fit_c.asymptotic - 0.4).abs() < 1e-12);
        assert!(fit_c.impact.abs() < 1e-12);
    }

    #[test]
    fn test_gaussian_ar1_information_impact_and_asymptotic() {
        // Two independent AR(1) nodes: node 0 fast (a=0.4), node 1 slow (a=0.85)
        // Analytic MI(lag): -0.5 * ln(1 - a^(2*lag))
        // Both are stationary ergodic => asymptotic omega ~ 0, slow node has larger impact!
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let t_len = 15_000;
        let mut data = Array2::<f64>::zeros((2, t_len));
        let mut norm = || -> f64 {
            let u1: f64 = rng.random::<f64>().max(1e-15);
            let u2: f64 = rng.random::<f64>();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        };
        for t in 1..t_len {
            data[[0, t]] = 0.4 * data[[0, t - 1]] + norm();
            data[[1, t]] = 0.85 * data[[1, t - 1]] + norm();
        }
        let lags: Vec<usize> = (1..=20).collect();
        let res = gaussian_information_impact(
            &data.view(),
            &lags,
            None,
            None,
            "system_to_node",
            "double_exp",
            "infinite",
        )
        .unwrap();

        // Check lag=1 analytic values
        let mi0_1 = -0.5 * (1.0 - 0.4_f64.powi(2)).ln();
        let mi1_1 = -0.5 * (1.0 - 0.85_f64.powi(2)).ln();
        assert!((res.mi_curves[[0, 0]] - mi0_1).abs() < 0.03);
        assert!((res.mi_curves[[1, 0]] - mi1_1).abs() < 0.03);
        // Slow node carries much higher integrated information impact than fast node
        assert!(res.impact[1] > 4.0 * res.impact[0]);
        // Both ergodic AR(1) processes decay to near-zero asymptotic floor
        assert!(res.asymptotic[0] < 0.02);
        assert!(res.asymptotic[1] < 0.02);
    }

    #[test]
    fn test_node_roles_initiator_vs_stabilizer() {
        // Node 0: high impact, low asymptotic (initiator => role = +1)
        // Node 1: low impact, high asymptotic (stabilizer => role = -1)
        // Node 2: balanced intermediate => role = 0
        let roles = node_roles(&[10.0, 2.0, 6.0], &[0.1, 0.9, 0.5]).unwrap();
        assert!((roles[0] - 1.0).abs() < 1e-12);
        assert!((roles[1] + 1.0).abs() < 1e-12);
        assert!(roles[2].abs() < 1e-12);
    }
}
