use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use num_complex::Complex64;
use std::f64::consts::{LN_2, PI};

pub const LN_TWO_PI: f64 = 1.8378770664093453; // ln(2*pi)
pub const LN_TWO_PI_E: f64 = 2.8378770664093453; // ln(2*pi*e)
pub const TWO_PI: f64 = 2.0 * PI;
pub const INV_LN_2: f64 = std::f64::consts::LOG2_E;
pub const LOG_2: f64 = LN_2;

/// Local log ratio and the nonnegative KL summand p log(p/q) - p + q,
/// both in nats. The linear terms sum to zero over two probability laws.
/// A zero posterior weight contributes q and has no local score.
pub(crate) fn kl_cell(p: f64, q: f64) -> (f64, f64) {
    if p == 0.0 {
        return (0.0, q);
    }
    let diff = p - q;
    if diff.abs() <= 0.5 * q {
        let x = diff / q;
        let lr = x.ln_1p();
        let term = if x.abs() < 1e-3 {
            // (1+x) log(1+x) - x, through x^6.
            q * x * x * (0.5 + x * (-1.0 / 6.0 + x * (1.0 / 12.0 + x * (-0.05 + x / 30.0))))
        } else {
            p.mul_add(lr, -diff)
        };
        (lr, term)
    } else {
        // Use the ratio directly for well-separated masses when representable.
        // Subtracting two large logs can lose even an exact ratio of two.
        let ratio = p / q;
        let lr = if ratio.is_normal() {
            ratio.ln()
        } else {
            p.ln() - q.ln()
        };
        (lr, p.mul_add(lr, -diff))
    }
}

/// High-precision digamma function psi(x) = d/dx ln(Gamma(x)), accurate to ~1e-15.
pub fn digamma(mut x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        // Reflection formula: psi(x) = psi(1 - x) - pi / tan(pi * x)
        let r = PI * x;
        return digamma(1.0 - x) - PI / r.tan();
    }
    let mut result = 0.0;
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result += x.ln() - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2
                                            * (1.0 / 132.0
                                                - inv2 * (691.0 / 32760.0 - inv2 / 12.0))))));
    result
}

/// High-precision error function erf(x) using Cody's rational Chebyshev approximation (~1e-15).
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return -erf(-x);
    }
    if x > 6.0 {
        return 1.0;
    }
    // Use complementary erfc for x >= 0.5
    if x >= 0.5 {
        return 1.0 - erfc(x);
    }
    // Taylor series converges rapidly for |x| < 0.5
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..25 {
        term *= -x2 / (n as f64);
        sum += term / (2 * n + 1) as f64;
        if term.abs() < 1e-17 {
            break;
        }
    }
    sum * (2.0 / PI.sqrt())
}

/// High-precision complementary error function erfc(x), accurate to ~1e-15.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 0.5 {
        return 1.0 - erf(x);
    }
    if x > 27.0 {
        return 0.0;
    }
    // Cody (1969) rational approximations for erfc
    if x <= 4.0 {
        // Cody (1969) coefficients in descending degree order (x^8 down to x^0)
        const P: [f64; 9] = [
            2.15311535474403846e-8,
            5.64188496988670089e-1,
            8.88314979438837594e0,
            6.61191906371416295e1,
            2.98635138197400131e2,
            8.81952221241769090e2,
            1.71204761263407058e3,
            2.05107837782607147e3,
            1.23033935479799725e3,
        ];
        const Q: [f64; 9] = [
            1.0,
            1.57449261107098347e1,
            1.17693950891312499e2,
            5.37181101862009858e2,
            1.62138957456669019e3,
            3.29079923573345963e3,
            4.36261909014324716e3,
            3.43936767414372164e3,
            1.23033935480374942e3,
        ];
        let mut p = P[0];
        let mut q = Q[0];
        for i in 1..9 {
            p = p * x + P[i];
            q = q * x + Q[i];
        }
        (-x * x).exp() * (p / q)
    } else {
        const P: [f64; 6] = [
            1.63153871373020978e-2,
            3.05326634961232344e-1,
            3.60344899949804439e-1,
            1.25781726111229246e-1,
            1.60837851487422766e-2,
            6.58749161529837803e-4,
        ];
        const Q: [f64; 6] = [
            1.0,
            2.56852019228982242e0,
            1.87295284992346047e0,
            5.27905102951428412e-1,
            6.05183413124413191e-2,
            2.33520497626869185e-3,
        ];
        let z = 1.0 / (x * x);
        let mut p = P[0];
        let mut q = Q[0];
        for i in 1..6 {
            p = p * z + P[i];
            q = q * z + Q[i];
        }
        let ratio = (1.0 / PI.sqrt() - z * p / q) / x;
        (-x * x).exp() * ratio
    }
}

/// Inverse standard normal CDF (Acklam's approximation + 1 Halley step -> machine precision).
pub fn norm_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }
    if p == 0.5 {
        return 0.0;
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    let p_low = 0.02425;
    let p_high = 1.0 - p_low;

    let mut x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= p_high {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // One Halley refinement step for full IEEE-754 accuracy
    let cdf = 0.5 * erfc(-x / std::f64::consts::SQRT_2);
    let err = cdf - p;
    let pdf = (-0.5 * x * x).exp() / TWO_PI.sqrt();
    if pdf > 0.0 {
        let u = err / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    x
}

/// 1-based average ranks matching `scipy.stats.rankdata(x, method="average")`.
pub fn rankdata_average(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));

    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && x[order[j]] == x[order[i]] {
            j += 1;
        }
        // Average of 1-based ranks (i+1)..=j is 0.5 * ((i + 1) + j)
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Quantile-discretize continuous data of shape (n_vars, n_samples) into 0..n_bins.
pub fn quantile_discretize(data: &ArrayView2<f64>, n_bins: usize) -> Array2<i64> {
    let (n_vars, n_samples) = data.dim();
    let mut out = Array2::<i64>::zeros((n_vars, n_samples));
    let nb = n_bins.max(2);
    for v in 0..n_vars {
        let row: Vec<f64> = (0..n_samples).map(|t| data[[v, t]]).collect();
        let ranks = rankdata_average(&row);
        for t in 0..n_samples {
            let u = (ranks[t] - 0.5) / (n_samples as f64);
            let b = (u * (nb as f64)).floor() as usize;
            out[[v, t]] = b.min(nb - 1) as i64;
        }
    }
    out
}

/// Compute covariance matrix of `data` (n_vars x n_samples) with given `ddof`.
pub fn cov_matrix(data: &ArrayView2<f64>, ddof: f64) -> Array2<f64> {
    let (n_vars, n_samples) = data.dim();
    let mut means = vec![0.0; n_vars];
    for i in 0..n_vars {
        let mut s = 0.0;
        for t in 0..n_samples {
            s += data[[i, t]];
        }
        means[i] = s / (n_samples as f64);
    }

    let denom = (n_samples as f64) - ddof;
    let mut cov = Array2::<f64>::zeros((n_vars, n_vars));
    for i in 0..n_vars {
        let mi = means[i];
        for j in i..n_vars {
            let mj = means[j];
            let mut acc = 0.0;
            for t in 0..n_samples {
                acc += (data[[i, t]] - mi) * (data[[j, t]] - mj);
            }
            let val = acc / denom;
            cov[[i, j]] = val;
            cov[[j, i]] = val;
        }
    }
    cov
}

/// Extract square submatrix cov[idxs, idxs].
pub fn submatrix(mat: &ArrayView2<f64>, idxs: &[usize]) -> Array2<f64> {
    let k = idxs.len();
    let mut out = Array2::<f64>::zeros((k, k));
    for (r, &ri) in idxs.iter().enumerate() {
        for (c, &ci) in idxs.iter().enumerate() {
            out[[r, c]] = mat[[ri, ci]];
        }
    }
    out
}

/// Extract rectangular submatrix mat[rows, cols].
pub fn submatrix_rect(mat: &ArrayView2<f64>, rows: &[usize], cols: &[usize]) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((rows.len(), cols.len()));
    for (r, &ri) in rows.iter().enumerate() {
        for (c, &ci) in cols.iter().enumerate() {
            out[[r, c]] = mat[[ri, ci]];
        }
    }
    out
}

/// Extract selected rows from data (n_vars x n_samples).
pub fn subrows(data: &ArrayView2<f64>, idxs: &[usize]) -> Array2<f64> {
    let n_samples = data.ncols();
    let mut out = Array2::<f64>::zeros((idxs.len(), n_samples));
    for (r, &ri) in idxs.iter().enumerate() {
        for t in 0..n_samples {
            out[[r, t]] = data[[ri, t]];
        }
    }
    out
}

/// Lower triangular Cholesky factorization A = L L^T.
pub fn cholesky_lower(a: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err("Matrix must be square for Cholesky".into());
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[[i, j]];
            for k in 0..j {
                sum -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err("Matrix is not positive definite".into());
                }
                l[[i, j]] = sum.sqrt();
            } else {
                l[[i, j]] = sum / l[[j, j]];
            }
        }
    }
    Ok(l)
}

/// Invert a lower triangular matrix L (returns L^{-1}).
pub fn invert_lower_triangular(l: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = l.nrows();
    let mut inv = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        let diag = l[[i, i]];
        if diag == 0.0 || !diag.is_finite() {
            return Err("Singular triangular matrix".into());
        }
        inv[[i, i]] = 1.0 / diag;
        for j in 0..i {
            let mut s = 0.0;
            for k in j..i {
                s += l[[i, k]] * inv[[k, j]];
            }
            inv[[i, j]] = -s / diag;
        }
    }
    Ok(inv)
}

/// LU decomposition with partial pivoting. Returns (lu_combined, piv, sign).
pub fn lu_decomp(a: &ArrayView2<f64>) -> (Array2<f64>, Vec<usize>, f64) {
    let n = a.nrows();
    let mut lu = a.to_owned();
    let mut piv: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;

    for k in 0..n {
        let mut max_row = k;
        let mut max_val = lu[[k, k]].abs();
        for i in (k + 1)..n {
            let v = lu[[i, k]].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_row != k {
            piv.swap(k, max_row);
            sign = -sign;
            for j in 0..n {
                let tmp = lu[[k, j]];
                lu[[k, j]] = lu[[max_row, j]];
                lu[[max_row, j]] = tmp;
            }
        }
        let pivot = lu[[k, k]];
        if pivot.abs() == 0.0 {
            continue;
        }
        for i in (k + 1)..n {
            let factor = lu[[i, k]] / pivot;
            lu[[i, k]] = factor;
            for j in (k + 1)..n {
                let lkj = lu[[k, j]];
                lu[[i, j]] -= factor * lkj;
            }
        }
    }
    (lu, piv, sign)
}

/// Sign and log(|det(A)|) matching `np.linalg.slogdet`.
pub fn slogdet(a: &ArrayView2<f64>) -> (f64, f64) {
    let n = a.nrows();
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        let v = a[[0, 0]];
        if v == 0.0 {
            return (0.0, f64::NEG_INFINITY);
        }
        return (v.signum(), v.abs().ln());
    }
    // Fast path for symmetric positive definite (very common for covariance matrices)
    if let Ok(l) = cholesky_lower(a) {
        // Verify symmetry quickly
        let mut sym = true;
        for i in 0..n {
            for j in (i + 1)..n {
                if (a[[i, j]] - a[[j, i]]).abs() > 1e-10 * (1.0 + a[[i, j]].abs()) {
                    sym = false;
                    break;
                }
            }
            if !sym {
                break;
            }
        }
        if sym {
            let mut logdet = 0.0;
            for i in 0..n {
                logdet += 2.0 * l[[i, i]].ln();
            }
            return (1.0, logdet);
        }
    }
    let (lu, _, mut sign) = lu_decomp(a);
    let mut logdet = 0.0;
    for i in 0..n {
        let d = lu[[i, i]];
        if d == 0.0 {
            return (0.0, f64::NEG_INFINITY);
        }
        if d < 0.0 {
            sign = -sign;
        }
        logdet += d.abs().ln();
    }
    (sign, logdet)
}

/// Solve A x = b using LU with partial pivoting.
pub fn solve_vec(a: &ArrayView2<f64>, b: &ArrayView1<f64>) -> Result<Array1<f64>, String> {
    let n = a.nrows();
    let (lu, piv, _) = lu_decomp(a);
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut sum = b[piv[i]];
        for j in 0..i {
            sum -= lu[[i, j]] * y[j];
        }
        y[i] = sum;
    }
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let diag = lu[[i, i]];
        if diag == 0.0 || !diag.is_finite() {
            return Err("Singular matrix in linear solve".into());
        }
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu[[i, j]] * x[j];
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Solve A X = B using LU with partial pivoting.
pub fn solve_mat(a: &ArrayView2<f64>, b: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    let m = b.ncols();
    let (lu, piv, _) = lu_decomp(a);
    let mut x = Array2::<f64>::zeros((n, m));
    let mut y = vec![0.0; n];

    for col in 0..m {
        for i in 0..n {
            let mut sum = b[[piv[i], col]];
            for j in 0..i {
                sum -= lu[[i, j]] * y[j];
            }
            y[i] = sum;
        }
        for i in (0..n).rev() {
            let diag = lu[[i, i]];
            if diag == 0.0 || !diag.is_finite() {
                return Err("Singular matrix in matrix solve".into());
            }
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= lu[[i, j]] * x[[j, col]];
            }
            x[[i, col]] = sum / diag;
        }
    }
    Ok(x)
}

/// Invert a general square matrix via LU.
pub fn invert_matrix(a: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    let eye = Array2::<f64>::eye(n);
    solve_mat(a, &eye.view())
}

/// Cyclic Jacobi symmetric eigendecomposition: returns (eigenvalues, V) with A = V diag(w) V^T.
pub fn jacobi_symmetric_eigen(a: &ArrayView2<f64>) -> (Vec<f64>, Array2<f64>) {
    let n = a.nrows();
    let mut d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            d[[i, j]] = 0.5 * (a[[i, j]] + a[[j, i]]);
        }
    }
    let mut v = Array2::<f64>::eye(n);
    if n <= 1 {
        let vals = if n == 1 { vec![d[[0, 0]]] } else { vec![] };
        return (vals, v);
    }

    let tol = f64::EPSILON * d.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let max_sweeps = 100;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[[p, q]].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[[p, q]];
                if apq.abs() <= tol {
                    continue;
                }
                let app = d[[p, p]];
                let aqq = d[[q, q]];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d[[p, p]] = app - t * apq;
                d[[q, q]] = aqq + t * apq;
                d[[p, q]] = 0.0;
                d[[q, p]] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let drp = d[[r, p]];
                        let drq = d[[r, q]];
                        let nrp = c * drp - s * drq;
                        let nrq = s * drp + c * drq;
                        d[[r, p]] = nrp;
                        d[[p, r]] = nrp;
                        d[[r, q]] = nrq;
                        d[[q, r]] = nrq;
                    }
                    let vrp = v[[r, p]];
                    let vrq = v[[r, q]];
                    v[[r, p]] = c * vrp - s * vrq;
                    v[[r, q]] = s * vrp + c * vrq;
                }
            }
        }
    }

    let evals: Vec<f64> = (0..n).map(|i| d[[i, i]]).collect();
    (evals, v)
}

/// Multivariate normal logpdf for samples `x` (shape: n_vars x n_samples) with `mean` and `cov`.
/// Supports singular covariance matrices (`allow_singular=true`) matching scipy.stats.multivariate_normal.
pub fn multivariate_normal_logpdf(
    x: &ArrayView2<f64>,
    mean: &[f64],
    cov: &ArrayView2<f64>,
    allow_singular: bool,
) -> Result<Vec<f64>, String> {
    let (k, n_samples) = x.dim();
    if cov.nrows() != k || cov.ncols() != k || mean.len() != k {
        return Err("Dimension mismatch in multivariate_normal_logpdf".into());
    }
    if !finite_symmetric(cov) {
        return Err("Gaussian covariance must be finite and symmetric".into());
    }

    // Fast path: Cholesky for non-singular SPD covariance
    if let Ok(l) = cholesky_lower(cov) {
        let mut logdet = 0.0;
        let mut well_conditioned = true;
        for i in 0..k {
            if l[[i, i]] <= cov[[i, i]].sqrt() * 1e-12 {
                well_conditioned = false;
                break;
            }
            logdet += 2.0 * l[[i, i]].ln();
        }
        if well_conditioned {
            let const_term = -0.5 * ((k as f64) * LN_TWO_PI + logdet);
            let mut out = vec![0.0; n_samples];
            let mut z = vec![0.0; k];
            for t in 0..n_samples {
                // Forward substitution L z = (x_t - mean)
                let mut maha = 0.0;
                for i in 0..k {
                    let mut s = x[[i, t]] - mean[i];
                    for j in 0..i {
                        s -= l[[i, j]] * z[j];
                    }
                    let zi = s / l[[i, i]];
                    z[i] = zi;
                    maha += zi * zi;
                }
                out[t] = const_term - 0.5 * maha;
            }
            return Ok(out);
        }
    }

    if !allow_singular {
        return Err("Singular covariance matrix".into());
    }

    // Pseudoinverse path via Jacobi symmetric eigendecomposition (matches scipy _PSD)
    let (evals, evecs) = jacobi_symmetric_eigen(cov);
    let max_ev = evals.iter().cloned().fold(0.0_f64, f64::max);
    let eps = 1e6 * f64::EPSILON * max_ev;
    if evals.iter().any(|&v| v < -eps) {
        return Err("Gaussian covariance must be positive semidefinite".into());
    }
    let kept: Vec<(usize, f64)> = evals
        .iter()
        .enumerate()
        .filter(|&(_, &ev)| ev > eps)
        .map(|(i, &ev)| (i, ev))
        .collect();
    let rank = kept.len();
    let log_pdet: f64 = kept.iter().map(|&(_, ev)| ev.ln()).sum();
    let const_term = -0.5 * ((rank as f64) * LN_TWO_PI + log_pdet);

    let mut out = vec![0.0; n_samples];
    for t in 0..n_samples {
        let mut maha = 0.0;
        for &(col, ev) in &kept {
            let mut proj = 0.0;
            for i in 0..k {
                proj += (x[[i, t]] - mean[i]) * evecs[[i, col]];
            }
            maha += (proj * proj) / ev;
        }
        // A degenerate Gaussian has zero density outside its affine support.
        let off_support = evals.iter().enumerate().any(|(col, &ev)| {
            if ev > eps {
                return false;
            }
            let proj: f64 = (0..k)
                .map(|i| (x[[i, t]] - mean[i]) * evecs[[i, col]])
                .sum();
            proj.abs() > 1e-8 * max_ev.sqrt()
        });
        out[t] = if off_support {
            f64::NEG_INFINITY
        } else {
            const_term - 0.5 * maha
        };
    }
    Ok(out)
}

pub(crate) fn finite_symmetric(a: &ArrayView2<f64>) -> bool {
    let n = a.nrows();
    a.ncols() == n && a.iter().all(|v| v.is_finite()) && (0..n).all(|i| {
        (0..i).all(|j| {
            let scale = a[[i, i]].abs().sqrt() * a[[j, j]].abs().sqrt();
            (a[[i, j]] - a[[j, i]]).abs() <= 1e-10 * scale
        })
    })
}

/// Complex LU with partial pivoting returning `(sign_unit_complex, log_abs_det)`.
pub fn complex_slogdet(a: &ArrayView2<Complex64>) -> (Complex64, f64) {
    let n = a.nrows();
    if n == 0 {
        return (Complex64::new(1.0, 0.0), 0.0);
    }
    if n == 1 {
        let v = a[[0, 0]];
        let norm = v.norm();
        if norm == 0.0 {
            return (Complex64::new(0.0, 0.0), f64::NEG_INFINITY);
        }
        return (v / norm, norm.ln());
    }
    let mut lu = a.to_owned();
    let mut sign = Complex64::new(1.0, 0.0);
    for k in 0..n {
        let mut max_row = k;
        let mut max_val = lu[[k, k]].norm();
        for i in (k + 1)..n {
            let v = lu[[i, k]].norm();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_row != k {
            sign = -sign;
            for j in 0..n {
                let tmp = lu[[k, j]];
                lu[[k, j]] = lu[[max_row, j]];
                lu[[max_row, j]] = tmp;
            }
        }
        let pivot = lu[[k, k]];
        if pivot.norm() == 0.0 {
            return (Complex64::new(0.0, 0.0), f64::NEG_INFINITY);
        }
        for i in (k + 1)..n {
            let factor = lu[[i, k]] / pivot;
            lu[[i, k]] = factor;
            for j in (k + 1)..n {
                let lkj = lu[[k, j]];
                lu[[i, j]] -= factor * lkj;
            }
        }
    }
    let mut logdet = 0.0;
    for i in 0..n {
        let d = lu[[i, i]];
        let norm = d.norm();
        if norm == 0.0 {
            return (Complex64::new(0.0, 0.0), f64::NEG_INFINITY);
        }
        sign *= d / norm;
        logdet += norm.ln();
    }
    (sign, logdet)
}

/// Composite Simpson's rule matching `scipy.integrate.simpson(y, x=x)` for uniformly spaced x.
pub fn simpson_uniform(y: &[f64], dx: f64) -> f64 {
    let n = y.len();
    if n < 2 {
        return 0.0;
    }
    if n == 2 {
        return 0.5 * dx * (y[0] + y[1]);
    }
    // For odd n: standard Simpson's 1/3 rule over n-1 intervals.
    // For even n: scipy uses average of (Simpson on 0..n-1 + trapezoidal on last) and
    // (trapezoidal on first + Simpson on 1..n) — wait: scipy >= 1.12 uses the
    // quadratic end-interval formula:
    //   last_interval = (dx / 12) * (-y[n-3] + 8*y[n-2] + 5*y[n-1])
    //   summed with Simpson on 0..n-2, averaged with the symmetric version on 1..n!
    let simpson_odd = |slice: &[f64]| -> f64 {
        let m = slice.len();
        let mut s = slice[0] + slice[m - 1];
        for i in 1..(m - 1) {
            s += if i % 2 == 1 {
                4.0 * slice[i]
            } else {
                2.0 * slice[i]
            };
        }
        s * dx / 3.0
    };

    if n % 2 == 1 {
        simpson_odd(y)
    } else {
        // Matches scipy.integrate.simpson (>= 1.12): composite Simpson on 0..n-1
        // plus Cartwright's parabolic correction for the last interval.
        simpson_odd(&y[..(n - 1)])
            + (dx / 12.0) * (-y[n - 3] + 8.0 * y[n - 2] + 5.0 * y[n - 1])
    }
}

/// Exact binomial coefficient C(n, k).
pub fn binom(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res: u128 = 1;
    for i in 0..k {
        res = res * ((n - i) as u128) / ((i + 1) as u128);
    }
    res
}

/// Generate all k-combinations of `items` in lexicographical order.
pub fn combinations<T: Copy>(items: &[T], k: usize) -> Vec<Vec<T>> {
    let mut result = Vec::new();
    let mut current = Vec::with_capacity(k);
    fn backtrack<T: Copy>(
        items: &[T],
        k: usize,
        start: usize,
        current: &mut Vec<T>,
        result: &mut Vec<Vec<T>>,
    ) {
        if current.len() == k {
            result.push(current.clone());
            return;
        }
        let needed = k - current.len();
        if items.len() - start < needed {
            return;
        }
        for i in start..=(items.len() - needed) {
            current.push(items[i]);
            backtrack(items, k, i + 1, current, result);
            current.pop();
        }
    }
    backtrack(items, k, 0, &mut current, &mut result);
    result
}

/// Generate all nonempty subsets of `items` ordered by size 1..=len.
pub fn powerset_nonempty<T: Copy>(items: &[T]) -> Vec<Vec<T>> {
    let mut res = Vec::new();
    for k in 1..=items.len() {
        res.extend(combinations(items, k));
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kl_cell_keeps_ratios_and_quadratic_terms() {
        assert_eq!(kl_cell(0.0, 0.25), (0.0, 0.25));
        assert_eq!(kl_cell(0.25, 0.125).0, LOG_2);
        assert_eq!(kl_cell(1.0, f64::from_bits(1)).0, -f64::from_bits(1).ln());
        let x = 2.0_f64.powi(-40);
        let (lr, shifted) = kl_cell((1.0 + x) / 2.0, 0.5);
        assert_eq!(lr, x.ln_1p());
        assert!((shifted / (x * x / 4.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_digamma_known_values() {
        // psi(1) = -gamma = -0.5772156649015329
        assert!((digamma(1.0) + 0.5772156649015329).abs() < 1e-13);
        // psi(2) = 1 - gamma
        assert!((digamma(2.0) - (1.0 - 0.5772156649015329)).abs() < 1e-13);
        // psi(0.5) = -gamma - 2 ln 2
        assert!((digamma(0.5) - (-0.5772156649015329 - 2.0 * LN_2)).abs() < 1e-13);
        // psi(100) ~ 4.600161852738087
        assert!((digamma(100.0) - 4.6001618527380874).abs() < 1e-12);
    }

    #[test]
    fn test_norm_ppf_and_erf() {
        assert!((erf(0.0)).abs() < 1e-15);
        assert!((erf(1.0) - 0.8427007929497149).abs() < 1e-14);
        assert!((norm_ppf(0.5)).abs() < 1e-15);
        assert!((norm_ppf(0.975) - 1.959963984540054).abs() < 1e-12);
        assert!((norm_ppf(0.001) + 3.090232306167813).abs() < 1e-12);
    }

    #[test]
    fn test_linalg_basic() {
        let a = Array2::from_shape_vec((2, 2), vec![4.0, 2.0, 2.0, 3.0]).unwrap();
        let (s, ld) = slogdet(&a.view());
        assert_eq!(s, 1.0);
        assert!((ld - 8.0_f64.ln()).abs() < 1e-13);

        let inv = invert_matrix(&a.view()).unwrap();
        let prod = a.dot(&inv);
        assert!((prod[[0, 0]] - 1.0).abs() < 1e-13);
        assert!((prod[[1, 1]] - 1.0).abs() < 1e-13);
        assert!(prod[[0, 1]].abs() < 1e-13);
    }

    #[test]
    fn test_rankdata_average() {
        let r = rankdata_average(&[3.0, 1.0, 2.0, 1.0]);
        assert_eq!(r, vec![4.0, 1.5, 3.0, 1.5]);
    }
}
