use crate::core_math::{
    binom, cholesky_lower, combinations, cov_matrix, invert_lower_triangular,
    invert_matrix, multivariate_normal_logpdf, norm_ppf, powerset_nonempty, rankdata_average,
    slogdet, submatrix, submatrix_rect, subrows,
    LN_TWO_PI_E, TWO_PI,
};
use crate::discrete::IDepResult;
use crate::lattices::{
    build_product_lattice, build_single_lattice, mobius_inversion_scalar, mobius_inversion_vec,
    Atom, ProductAtom,
};
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};
use num_complex::Complex64;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use rustfft::FftPlanner;

// =========================================================================
// Utilities
// =========================================================================

pub fn covariance_to_correlation(cov: &ArrayView2<f64>) -> Array2<f64> {
    let n = cov.nrows();
    let inv_std: Vec<f64> = (0..n).map(|i| 1.0 / cov[[i, i]].sqrt()).collect();
    let mut corr = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            corr[[i, j]] = cov[[i, j]] * inv_std[i] * inv_std[j];
        }
    }
    corr
}

pub fn correlation_to_mutual_information(cov: &ArrayView2<f64>) -> Array2<f64> {
    let n = cov.nrows();
    let mut mi = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            if i == j {
                mi[[i, j]] = f64::NAN;
            } else {
                let r = cov[[i, j]];
                mi[[i, j]] = -(-r * r).ln_1p() / 2.0;
            }
        }
    }
    mi
}

pub fn copula_transform(x: &ArrayView2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (n_vars, n_samples) = x.dim();
    let mut z = Array2::<f64>::zeros((n_vars, n_samples));
    let nf = n_samples as f64;
    for i in 0..n_vars {
        let row: Vec<f64> = (0..n_samples).map(|t| x[[i, t]]).collect();
        let ranks = rankdata_average(&row);
        for t in 0..n_samples {
            let u = (ranks[t] - 0.5) / nf;
            z[[i, t]] = norm_ppf(u);
        }
    }
    let cov_z = cov_matrix(&z.view(), 1.0);
    let r = covariance_to_correlation(&cov_z.view());
    (z, r)
}

pub fn resolve_cov(cov: Option<&ArrayView2<f64>>, data: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    match cov {
        None => Ok(cov_matrix(data, 0.0)),
        Some(c) => {
            if c.nrows() != data.nrows() || c.ncols() != data.nrows() {
                return Err(
                    "The data and given covariance matrix must have the same dimensionality".into(),
                );
            }
            Ok(c.to_owned())
        }
    }
}

fn resolve_idxs(idxs: Option<&[usize]>, n: usize) -> Vec<usize> {
    match idxs {
        Some(s) => s.to_vec(),
        None => (0..n).collect(),
    }
}

// =========================================================================
// Shannon measures (nats)
// =========================================================================

// A finite log |det| alone can make an indefinite matrix look like a covariance.
fn covariance_logdet(cov: &ArrayView2<f64>) -> f64 {
    let n = cov.nrows();
    if !crate::core_math::finite_symmetric(cov) {
        return f64::NAN;
    }
    if let Ok(l) = cholesky_lower(cov) {
        return 2.0 * l.diag().iter().map(|d| d.ln()).sum::<f64>();
    }
    if slogdet(cov).0 == 0.0 {
        let (ev, _) = crate::core_math::jacobi_symmetric_eigen(cov);
        let tol = f64::EPSILON * n as f64 * ev.iter().copied().fold(0.0, f64::max);
        if ev.iter().all(|&x| x >= -tol) {
            return f64::NEG_INFINITY;
        }
    }
    f64::NAN
}

pub fn differential_entropy(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if cov.nrows() != cov.ncols() || idxs_.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    let sub = submatrix(cov, &idxs_);
    let k = idxs_.len() as f64;
    let logdet = covariance_logdet(&sub.view());
    0.5 * (k * LN_TWO_PI_E + logdet)
}

pub fn local_differential_entropy(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let cov_full = resolve_cov(cov, data)?;
    if idxs_.iter().any(|&i| i >= data.nrows()) || data.ncols() == 0 {
        return Err("Invalid index or empty Gaussian sample".into());
    }
    let sub_data = subrows(data, &idxs_);
    let sub_cov = submatrix(&cov_full.view(), &idxs_);
    let k = idxs_.len();
    let n_samples = data.ncols();
    if k == 1 && sub_cov[[0, 0]] == 0.0 {
        let mean = sub_data.row(0).sum() / n_samples as f64;
        return Ok(sub_data.mapv(|v| if v == mean { f64::NEG_INFINITY } else { f64::INFINITY }));
    }

    let mut mean = vec![0.0; k];
    for i in 0..k {
        let mut s = 0.0;
        for t in 0..n_samples {
            s += sub_data[[i, t]];
        }
        mean[i] = s / (n_samples as f64);
    }

    let logp = multivariate_normal_logpdf(&sub_data.view(), &mean, &sub_cov.view(), true)?;
    let neg_logp: Vec<f64> = logp.into_iter().map(|v| -v).collect();
    Array2::from_shape_vec((1, n_samples), neg_logp).map_err(|e| e.to_string())
}

pub fn local_differential_entropy_1d(data: &ArrayView1<f64>) -> Array1<f64> {
    let n = data.len();
    let mean = data.iter().sum::<f64>() / (n as f64);
    let var = data.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n as f64);
    let std = var.sqrt();
    if std == 0.0 {
        return Array1::from_elem(n, f64::NEG_INFINITY);
    }
    let const_term = 0.5 * TWO_PI.ln() + std.ln();
    Array1::from_iter(data.iter().map(|&v| {
        let z = (v - mean) / std;
        const_term + 0.5 * z * z
    }))
}

pub fn conditional_entropy(idxs_x: &[usize], idxs_y: &[usize], cov: &ArrayView2<f64>) -> f64 {
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    differential_entropy(cov, Some(&joint)) - differential_entropy(cov, Some(idxs_y))
}

pub fn local_conditional_entropy(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Array2<f64>, String> {
    let cov_ = resolve_cov(cov, data)?;
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    let h_y = local_differential_entropy(data, Some(&cov_.view()), Some(idxs_y))?;
    let h_joint = local_differential_entropy(data, Some(&cov_.view()), Some(&joint))?;
    Ok(h_joint - h_y)
}

pub fn mutual_information(idxs_x: &[usize], idxs_y: &[usize], cov: &ArrayView2<f64>) -> f64 {
    conditional_mutual_information(idxs_x, idxs_y, &[], cov)
}

pub fn local_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Array2<f64>, String> {
    let cov_ = resolve_cov(cov, data)?;
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    let h_x = local_differential_entropy(data, Some(&cov_.view()), Some(idxs_x))?;
    let h_y = local_differential_entropy(data, Some(&cov_.view()), Some(idxs_y))?;
    let h_joint = local_differential_entropy(data, Some(&cov_.view()), Some(&joint))?;
    Ok(h_x + h_y - h_joint)
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    cov: &ArrayView2<f64>,
) -> f64 {
    // I(X;Y|Z) = D(P || P(Z)P(X|Z)P(Y|Z)). Put Z first so the shared
    // part of the X,Y covariance is the dot product of their Z columns.
    let order = [idxs_z, idxs_x, idxs_y].concat();
    if cov.nrows() != cov.ncols() || order.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    let mut model = submatrix(cov, &order);
    if !crate::core_math::finite_symmetric(&model.view()) {
        return f64::NAN;
    }
    let Ok(lp) = cholesky_lower(&model.view()) else {
        // Retain the extended-real entropy convention for singular laws.
        return conditional_entropy(idxs_x, idxs_z, cov) + conditional_entropy(idxs_y, idxs_z, cov)
            - conditional_entropy(&order[idxs_z.len()..], idxs_z, cov);
    };
    let z = idxs_z.len();
    let y = z + idxs_x.len();
    for i in z..y {
        for j in y..order.len() {
            let shared = (0..z).map(|k| lp[[i, k]] * lp[[j, k]]).sum::<f64>();
            model[[i, j]] = shared;
            model[[j, i]] = shared;
        }
    }
    let Ok(lq) = cholesky_lower(&model.view()) else {
        return f64::NAN;
    };
    kl_from_factors(lp, &lq, None)
}

pub fn local_conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Array2<f64>, String> {
    let cov_ = resolve_cov(cov, data)?;
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    let h_xz = local_conditional_entropy(idxs_x, idxs_z, data, Some(&cov_.view()))?;
    let h_yz = local_conditional_entropy(idxs_y, idxs_z, data, Some(&cov_.view()))?;
    let h_xyz = local_conditional_entropy(&joint, idxs_z, data, Some(&cov_.view()))?;
    Ok(h_xz + h_yz - h_xyz)
}

// B = Lq⁻¹ Lp, u = Lq⁻¹ (mq - mp). The trace is ||B||² and the log
// determinant ratio is -2 sum(log Bii). Group the diagonal terms so
// neither a small shift nor weak dependence vanishes in a subtraction of d.
fn kl_from_factors(mut b: Array2<f64>, lq: &Array2<f64>, mut shift: Option<Array1<f64>>) -> f64 {
    let mut sum = 0.0;
    for i in 0..b.nrows() {
        if let Some(u) = &mut shift {
            let prev = (0..i).map(|j| lq[[i, j]] * u[j]).sum::<f64>();
            u[i] = (u[i] - prev) / lq[[i, i]];
            sum += u[i] * u[i];
        }
        for j in 0..i {
            let prev = (j..i).map(|k| lq[[i, k]] * b[[k, j]]).sum::<f64>();
            let bij = (b[[i, j]] - prev) / lq[[i, i]];
            b[[i, j]] = bij;
            sum += bij * bij;
        }
        let scale = b[[i, i]] / lq[[i, i]];
        b[[i, i]] = scale;
        let x = scale - 1.0;
        sum += if x.abs() < 1e-4 {
            // Taylor series of (1+x)^2 - 1 - 2 log(1+x) through x^6.
            x * x * (2.0 + x * (-2.0 / 3.0 + x * (0.5 + x * (-0.4 + x / 3.0))))
        } else if scale < 0.5 {
            scale * scale - 1.0 - 2.0 * scale.ln()
        } else {
            x * x + 2.0 * (x - x.ln_1p())
        };
    }
    0.5 * sum
}

pub fn kullback_leibler_divergence(
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    mu_posterior: Option<&ArrayView1<f64>>,
    mu_prior: Option<&ArrayView1<f64>>,
) -> Result<f64, String> {
    let k = cov_posterior.nrows();
    if cov_prior.dim() != (k, k)
        || cov_posterior.ncols() != k
        || mu_posterior.is_some_and(|m| m.len() != k || m.iter().any(|v| !v.is_finite()))
        || mu_prior.is_some_and(|m| m.len() != k || m.iter().any(|v| !v.is_finite()))
    {
        return Err("Gaussian KL needs matching dimensions and finite means".into());
    }
    if !crate::core_math::finite_symmetric(cov_posterior)
        || !crate::core_math::finite_symmetric(cov_prior)
    {
        return Err("Gaussian KL needs finite, symmetric covariance matrices".into());
    }
    let lp = cholesky_lower(cov_posterior)?;
    let lq = cholesky_lower(cov_prior)?;
    let d = match (mu_posterior, mu_prior) {
        (Some(mp), Some(mq)) => Some(mq.to_owned() - mp.to_owned()),
        (Some(mp), None) => Some(-mp.to_owned()),
        (None, Some(mq)) => Some(mq.to_owned()),
        (None, None) => None,
    };
    Ok(kl_from_factors(lp, &lq, d))
}

pub fn local_kullback_leibler_divergence(
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    data: &ArrayView2<f64>,
) -> Result<Array2<f64>, String> {
    let h_post = local_differential_entropy(data, Some(cov_posterior), None)?;
    let h_prior = local_differential_entropy(data, Some(cov_prior), None)?;
    Ok(h_prior - h_post)
}

// =========================================================================
// Multivariate MI (nats)
// =========================================================================

pub fn total_correlation(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if idxs_.len() <= 1 {
        return 0.0;
    }
    if cov.nrows() != cov.ncols() || idxs_.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    let mut corr = submatrix(cov, &idxs_);
    if corr.diag().iter().any(|&v| v != 1.0) {
        if corr.diag().iter().any(|&v| v <= 0.0 || !v.is_finite()) {
            return f64::NAN;
        }
        corr = covariance_to_correlation(&corr.view());
        corr.diag_mut().fill(1.0);
    }
    if !crate::core_math::finite_symmetric(&corr.view()) {
        return f64::NAN;
    }
    let Ok(l) = cholesky_lower(&corr.view()) else {
        return -covariance_logdet(&corr.view()) / 2.0;
    };
    // R² for the regression on preceding coordinates is the sum of the
    // squared off-diagonal entries in the corresponding Cholesky row.
    (1..l.nrows())
        .map(|i| {
            let r2 = (0..i).map(|j| l[[i, j]].powi(2)).sum::<f64>();
            if r2 < 0.5 {
                -0.5 * (-r2).ln_1p()
            } else {
                -l[[i, i]].ln()
            }
        })
        .sum()
}

pub fn local_total_correlation(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let cov_ = resolve_cov(cov, data)?;
    if idxs_.len() <= 1 {
        return Ok(Array2::zeros((1, data.ncols())));
    }
    let whole = local_differential_entropy(data, Some(&cov_.view()), Some(&idxs_))?;
    let n_samples = data.ncols();
    let mut sum_parts = Array2::<f64>::zeros((1, n_samples));
    for &idx in &idxs_ {
        // All marginal and joint densities must use the same reference model.
        sum_parts += &local_differential_entropy(data, Some(&cov_.view()), Some(&[idx]))?;
    }
    Ok(sum_parts - whole)
}

pub fn delta_k(k: i64, cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    let n = idxs_.len();
    let whole = ((n as i64 - k) as f64) * total_correlation(cov, Some(&idxs_));
    let mut sum_parts = 0.0;
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        sum_parts += total_correlation(cov, Some(&rem));
    }
    whole - sum_parts
}

pub fn local_delta_k(
    k: i64,
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let cov_ = resolve_cov(cov, data)?;
    let n = idxs_.len();
    let whole = local_total_correlation(data, Some(&cov_.view()), Some(&idxs_))?
        * ((n as i64 - k) as f64);
    let mut sum_parts = Array2::<f64>::zeros(whole.raw_dim());
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        sum_parts += &local_total_correlation(data, Some(&cov_.view()), Some(&rem))?;
    }
    Ok(whole - sum_parts)
}

pub fn s_information(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    delta_k(0, cov, idxs)
}

pub fn local_s_information(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    local_delta_k(0, data, cov, idxs)
}

pub fn dual_total_correlation(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    delta_k(1, cov, idxs)
}

pub fn local_dual_total_correlation(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    local_delta_k(1, data, cov, idxs)
}

pub fn o_information(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    -delta_k(2, cov, idxs)
}

pub fn local_o_information(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    Ok(-local_delta_k(2, data, cov, idxs)?)
}

pub fn description_complexity(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let n = idxs.map(|s| s.len()).unwrap_or_else(|| cov.nrows()) as f64;
    dual_total_correlation(cov, idxs) / n
}

pub fn local_description_complexity(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let n = idxs.map(|s| s.len()).unwrap_or_else(|| data.nrows()) as f64;
    Ok(local_delta_k(1, data, cov, idxs)? / n)
}

pub fn co_information(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if idxs_.len() == 1 {
        return differential_entropy(cov, Some(&idxs_));
    }
    // At order >= 2 the coefficient of each individual entropy vanishes
    // by inclusion-exclusion. Sum signed TCs to retain weak dependence.
    let mut co = 0.0;
    for k in 2..=idxs_.len() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for s in combinations(&idxs_, k) {
            co += sign * total_correlation(cov, Some(&s));
        }
    }
    co
}

pub fn local_co_information(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let cov_ = resolve_cov(cov, data)?;
    if idxs_.iter().any(|&i| i >= data.nrows()) {
        return Err("Invalid index for Gaussian co-information".into());
    }
    let sub_d = subrows(data, &idxs_);
    let sub_c = submatrix(&cov_.view(), &idxs_);
    let sources = local_precompute_sources(&sub_d.view(), Some(&sub_c.view()))?;
    let mut co = Array2::<f64>::zeros((1, data.ncols()));
    for (src, vals) in &sources {
        let sign = if src.len() % 2 == 1 { -1.0 } else { 1.0 };
        co -= &(vals * sign);
    }
    Ok(co)
}

pub fn tse_complexity(num_samples: usize, cov: &ArrayView2<f64>, seed: u64) -> f64 {
    let n = cov.nrows();
    let tc_whole = total_correlation(cov, None);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let all_idxs: Vec<usize> = (0..n).collect();

    let mut sum_diff = 0.0;
    for k in 1..n {
        let null_tc = (k as f64 / n as f64) * tc_whole;
        let b = binom(n, k);
        let subsets: Vec<Vec<usize>> = if b > (num_samples as u128) {
            let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
            for _ in 0..num_samples {
                let mut pool = all_idxs.clone();
                pool.shuffle(&mut rng);
                let mut sub = pool[..k].to_vec();
                sub.sort_unstable();
                seen.insert(sub);
            }
            seen.into_iter().collect()
        } else {
            combinations(&all_idxs, k)
        };
        let exp_tc: f64 = subsets
            .iter()
            .map(|sub| total_correlation(cov, Some(sub)))
            .sum::<f64>()
            / (subsets.len() as f64);
        sum_diff += null_tc - exp_tc;
    }
    sum_diff
}

/// Gaussian Maximum-Entropy Covariance consistent with marginal constraints or order k
/// (Speed & Kiiveri 1986 Gaussian Iterative Proportional Scaling).
pub fn constrained_maximum_entropy_covariance(
    cov: &ArrayView2<f64>,
    marginal_constraints: Option<&[Vec<usize>]>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> Result<Array2<f64>, String> {
    if marginal_constraints.is_some() == order.is_some() {
        return Err("Give just one: fixed constraints or marginal order.".into());
    }
    let n = cov.nrows();
    if let Some(ord) = order {
        if ord == 0 || ord > n {
            return Err(format!("order must be in 1..={}, got {}", n, ord));
        }
        if ord == 1 {
            let mut diag = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                diag[[i, i]] = cov[[i, i]];
            }
            return Ok(diag);
        }
        // For order >= 2, all pairwise covariances are constrained, which uniquely determines
        // the entire multivariate Gaussian covariance matrix!
        return Ok(cov.to_owned());
    }

    let cliques = marginal_constraints.unwrap();
    if !tol.is_finite() || tol <= 0.0 || max_iters == 0 {
        return Err("Require a positive tolerance and iteration count".into());
    }
    if cliques.iter().any(|c| c.iter().enumerate().any(|(i, &v)| v >= n || c[..i].contains(&v))) {
        return Err("Each marginal must contain distinct, in-range indices".into());
    }
    if !covariance_logdet(cov).is_finite() {
        return Err("Gaussian IPS needs a positive definite covariance".into());
    }
    // Initialize with diagonal independent Gaussian (precision K = diag(1/var_i))
    let mut k_mat = Array2::<f64>::zeros((n, n));
    let mut sigma_cur = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        sigma_cur[[i, i]] = cov[[i, i]];
        k_mat[[i, i]] = 1.0 / cov[[i, i]];
    }

    for _ in 0..max_iters {
        for c in cliques {
            if c.is_empty() {
                continue;
            }
            let target_cc = submatrix(cov, c);
            let cur_cc = submatrix(&sigma_cur.view(), c);
            let inv_target = invert_matrix(&target_cc.view())?;
            let inv_cur = invert_matrix(&cur_cc.view())?;
            for (r, &ri) in c.iter().enumerate() {
                for (col, &ci) in c.iter().enumerate() {
                    k_mat[[ri, ci]] += inv_target[[r, col]] - inv_cur[[r, col]];
                }
            }
            // Enforce exact symmetry
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (k_mat[[i, j]] + k_mat[[j, i]]);
                    k_mat[[i, j]] = avg;
                    k_mat[[j, i]] = avg;
                }
            }
            sigma_cur = invert_matrix(&k_mat.view())?;
        }
        if cliques.iter().all(|c| c.iter().all(|&i| c.iter().all(|&j| {
            (sigma_cur[[i, j]] - cov[[i, j]]).abs() <= tol
        }))) {
            return Ok(sigma_cur);
        }
    }
    Err("Gaussian IPS did not match all constrained marginals within tolerance".into())
}

/// Gaussian Connected Information profile (Schneidman et al. 2003).
/// For multivariate Gaussians, I_C^(2) = TC(X) and I_C^(k) = 0 for all k >= 3.
pub fn connected_information(
    cov: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    maximum_order: Option<usize>,
) -> Result<Vec<f64>, String> {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    let n = idxs_.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    // Every order >= 2 fixes the full Gaussian covariance. Subtracting
    // the joint entropy from the independent entropy can round a small
    // positive TC to zero. Use the Cholesky evaluation directly.
    let tc = total_correlation(cov, Some(&idxs_));
    if tc.is_nan() {
        return Err("Gaussian connected information needs a valid covariance and indices".into());
    }
    let mut profile = vec![0.0; max_ord - 1];
    profile[0] = tc;
    Ok(profile)
}

// =========================================================================
// Decompositions (PED, PID, GID, Phi-ID, I_dep)
// =========================================================================

pub fn local_precompute_sources(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    let cov_ = resolve_cov(cov, data)?;
    let n = data.nrows();
    let all_idxs: Vec<usize> = (0..n).collect();
    let subsets = powerset_nonempty(&all_idxs);
    let mut out = FxHashMap::default();
    for s in subsets {
        let h = local_differential_entropy(data, Some(&cov_.view()), Some(&s))?;
        out.insert(s, h);
    }
    Ok(out)
}

pub fn hmin_differential_redundancy(
    atom: &Atom,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
) -> Vec<f64> {
    let first = &sources[&atom[0]];
    let n_samples = first.ncols();
    let mut h_min = vec![f64::INFINITY; n_samples];
    for s in atom {
        let vals = &sources[s];
        for t in 0..n_samples {
            if vals[[0, t]] < h_min[t] {
                h_min[t] = vals[[0, t]];
            }
        }
    }
    h_min
}

pub fn mmi_differential_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    cov: &ArrayView2<f64>,
) -> f64 {
    let mut mn = f64::INFINITY;
    for a in atom {
        let idxs_x: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
        let mi = mutual_information(&idxs_x, target, cov);
        if mi < mn {
            mn = mi;
        }
    }
    mn
}

pub fn mmi_differential_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    cov: &ArrayView2<f64>,
) -> f64 {
    let mut mn = f64::INFINITY;
    for a in &atom.0 {
        let idxs_x: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
        for b in &atom.1 {
            let idxs_y: Vec<usize> = b.iter().map(|&y| target[y]).collect();
            let mi = mutual_information(&idxs_x, &idxs_y, cov);
            if mi < mn {
                mn = mi;
            }
        }
    }
    mn
}

pub fn ipm_differential_redundancy_pid(
    atom: &Atom,
    num_inputs: usize,
    num_target: usize,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
) -> Vec<f64> {
    let target_local: Vec<usize> = (num_inputs..num_inputs + num_target).collect();
    let mn_inputs = hmin_differential_redundancy(atom, sources);
    let h_target = &sources[&target_local];
    let joint_atom: Atom = atom
        .iter()
        .map(|s| {
            let mut v = s.clone();
            v.extend_from_slice(&target_local);
            v.sort_unstable();
            v
        })
        .collect();
    let mn_joint = hmin_differential_redundancy(&joint_atom, sources);
    let n = mn_inputs.len();
    (0..n)
        .map(|t| mn_inputs[t] + h_target[[0, t]] - mn_joint[t])
        .collect()
}

pub fn ipm_differential_redundancy_phiid(
    atom: &ProductAtom,
    num_inputs: usize,
    num_target: usize,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
) -> Vec<f64> {
    let target_local: Vec<usize> = (num_inputs..num_inputs + num_target).collect();
    let atom_targets: Atom = atom
        .1
        .iter()
        .map(|b| b.iter().map(|&i| target_local[i]).collect())
        .collect();
    let mn_inputs = hmin_differential_redundancy(&atom.0, sources);
    let mn_target = hmin_differential_redundancy(&atom_targets, sources);
    let n = mn_inputs.len();
    let mut mn_joint = vec![f64::INFINITY; n];
    for s1 in &atom.0 {
        for s2 in &atom_targets {
            let mut key = s1.clone();
            key.extend_from_slice(s2);
            key.sort_unstable();
            let vals = &sources[&key];
            for t in 0..n {
                if vals[[0, t]] < mn_joint[t] {
                    mn_joint[t] = vals[[0, t]];
                }
            }
        }
    }
    (0..n)
        .map(|t| mn_inputs[t] + mn_target[t] - mn_joint[t])
        .collect()
}

pub fn partial_entropy_decomposition(
    data: &ArrayView2<f64>,
    inputs: Option<&[usize]>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_idxs(inputs, data.nrows());
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    let cov_ = resolve_cov(cov, data)?;
    let sub_d = subrows(data, &idxs);
    let sub_c = submatrix(&cov_.view(), &idxs);
    let sources = local_precompute_sources(&sub_d.view(), Some(&sub_c.view()))?;
    let lattice = build_single_lattice(num_inputs)?;

    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let n_samples = data.ncols();

    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for (atom, vals) in lattice.atoms.into_iter().zip(pi.into_iter()) {
        let mean = vals.iter().sum::<f64>() / (n_samples as f64);
        let arr = Array2::from_shape_vec((1, n_samples), vals).map_err(|e| e.to_string())?;
        ptw.push((atom.clone(), arr));
        avg.push((atom, mean));
    }
    Ok((ptw, avg))
}

pub enum ContinuousPidOutput {
    Mmi(Vec<(Atom, f64)>),
    Ipm(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>),
}

pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: Option<&ArrayView2<f64>>,
    cov: Option<&ArrayView2<f64>>,
    redundancy_function: &str,
) -> Result<ContinuousPidOutput, String> {
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Currently, nthwise only supports PIDs on 2, 3, and 4 inputs.".into());
    }
    let lattice = build_single_lattice(num_inputs)?;

    if redundancy_function == "mmi" {
        let cov_owned: Array2<f64> = match (cov, data) {
            (Some(c), _) => c.to_owned(),
            (None, Some(d)) => cov_matrix(d, 0.0),
            (None, None) => return Err("Either data or cov must be provided.".into()),
        };
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| mmi_differential_redundancy_pid(atom, inputs, target, &cov_owned.view()))
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPidOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let d = data.ok_or("You must provide data for the ipm redundancy function.")?;
    let cov_ = resolve_cov(cov, d)?;
    let mut joint = Vec::with_capacity(inputs.len() + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let sub_d = subrows(d, &joint);
    let sub_c = submatrix(&cov_.view(), &joint);
    let sources = local_precompute_sources(&sub_d.view(), Some(&sub_c.view()))?;

    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_pid(atom, inputs.len(), target.len(), &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let n_samples = d.ncols();
    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for (atom, vals) in lattice.atoms.into_iter().zip(pi.into_iter()) {
        let mean = vals.iter().sum::<f64>() / (n_samples as f64);
        let arr = Array2::from_shape_vec((1, n_samples), vals).map_err(|e| e.to_string())?;
        ptw.push((atom.clone(), arr));
        avg.push((atom, mean));
    }
    Ok(ContinuousPidOutput::Ipm(ptw, avg))
}

pub enum ContinuousPhiIdOutput {
    Mmi(Vec<(ProductAtom, f64)>),
    Ipm(Vec<(ProductAtom, Array2<f64>)>, Vec<(ProductAtom, f64)>),
}

pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: Option<&ArrayView2<f64>>,
    cov: Option<&ArrayView2<f64>>,
    redundancy_function: &str,
) -> Result<ContinuousPhiIdOutput, String> {
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    let num_target = target.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Currently, nthwise only supports Phi-IDs on 2, 3, and 4 inputs.".into());
    }
    if !(2..=3).contains(&num_target) {
        return Err("Currently, nthwise only supports Phi-IDs on 2 and 3 targets.".into());
    }
    let l1 = build_single_lattice(num_inputs)?;
    let l2 = build_single_lattice(num_target)?;
    let lattice = build_product_lattice(&l1, &l2);

    if redundancy_function == "mmi" {
        let cov_owned: Array2<f64> = match (cov, data) {
            (Some(c), _) => c.to_owned(),
            (None, Some(d)) => cov_matrix(d, 0.0),
            (None, None) => return Err("Either data or cov must be provided.".into()),
        };
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| mmi_differential_redundancy_phiid(atom, inputs, target, &cov_owned.view()))
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPhiIdOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let d = data.ok_or("You must provide data for the ipm redundancy function.")?;
    let cov_ = resolve_cov(cov, d)?;
    let mut joint = Vec::with_capacity(num_inputs + num_target);
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let sub_d = subrows(d, &joint);
    let sub_c = submatrix(&cov_.view(), &joint);
    let sources = local_precompute_sources(&sub_d.view(), Some(&sub_c.view()))?;

    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_phiid(atom, num_inputs, num_target, &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let n_samples = d.ncols();
    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for (atom, vals) in lattice.atoms.into_iter().zip(pi.into_iter()) {
        let mean = vals.iter().sum::<f64>() / (n_samples as f64);
        let arr = Array2::from_shape_vec((1, n_samples), vals).map_err(|e| e.to_string())?;
        ptw.push((atom.clone(), arr));
        avg.push((atom, mean));
    }
    Ok(ContinuousPhiIdOutput::Ipm(ptw, avg))
}

pub fn generalized_information_decomposition(
    inputs: &[usize],
    data: &ArrayView2<f64>,
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let (ptw_prior, _) = partial_entropy_decomposition(data, Some(inputs), Some(cov_prior))?;
    let (ptw_post, _) = partial_entropy_decomposition(data, Some(inputs), Some(cov_posterior))?;
    let n_samples = data.ncols() as f64;
    let mut ptw = Vec::with_capacity(ptw_prior.len());
    let mut avg = Vec::with_capacity(ptw_prior.len());
    for ((atom, pr), (_, po)) in ptw_prior.into_iter().zip(ptw_post.into_iter()) {
        let diff = pr - po;
        let mean = diff.iter().sum::<f64>() / n_samples;
        ptw.push((atom.clone(), diff));
        avg.push((atom, mean));
    }
    Ok((ptw, avg))
}

pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    cov: Option<&ArrayView2<f64>>,
    data: Option<&ArrayView2<f64>>,
) -> Result<IDepResult, String> {
    let cov_owned: Array2<f64> = match (cov, data) {
        (Some(c), _) => c.to_owned(),
        (None, Some(d)) => cov_matrix(d, 0.0),
        (None, None) => return Err("Either cov or data must be provided.".into()),
    };
    let c = cov_owned.view();
    let (n0, n1, nt) = (input_0.len(), input_1.len(), target.len());

    let c00 = submatrix(&c, input_0);
    let c11 = submatrix(&c, input_1);
    let ctt = submatrix(&c, target);
    let c01 = submatrix_rect(&c, input_0, input_1);
    let c0t = submatrix_rect(&c, input_0, target);
    let c1t = submatrix_rect(&c, input_1, target);

    // Lower Cholesky L -> inv(L) = inv(U)^T where U = L^T
    let l00 = cholesky_lower(&c00.view())?;
    let l11 = cholesky_lower(&c11.view())?;
    let ltt = cholesky_lower(&ctt.view())?;

    let inv_l00 = invert_lower_triangular(&l00.view())?;
    let inv_l11 = invert_lower_triangular(&l11.view())?;
    let inv_ltt = invert_lower_triangular(&ltt.view())?;

    // P = inv(U00)^T C01 inv(U11) = inv(L00) C01 inv(L11)^T
    let p_mat = inv_l00.dot(&c01).dot(&inv_l11.t());
    let q_mat = inv_l00.dot(&c0t).dot(&inv_ltt.t());
    let r_mat = inv_l11.dot(&c1t).dot(&inv_ltt.t());

    let mut x01 = Vec::with_capacity(n0 + n1);
    x01.extend_from_slice(input_0);
    x01.extend_from_slice(input_1);

    let mi_x0_y = mutual_information(input_0, target, &c);
    let mi_x1_y = mutual_information(input_1, target, &c);
    let mi_x01_y = mutual_information(&x01, target, &c);

    let edge_b = mi_x0_y;

    let eye_n1 = Array2::<f64>::eye(n1);
    let eye_nt = Array2::<f64>::eye(nt);
    let num_mat = &eye_n1 - &r_mat.dot(&q_mat.t()).dot(&q_mat).dot(&r_mat.t());
    let den1_mat = &eye_nt - &q_mat.t().dot(&q_mat);
    let den2_mat = &eye_nt - &r_mat.t().dot(&r_mat);

    let edge_i = 0.5
        * (slogdet(&num_mat.view()).1
            - slogdet(&den1_mat.view()).1
            - slogdet(&den2_mat.view()).1)
        - mi_x1_y;

    let total_dim = n0 + n1 + nt;
    let mut sigma_z = Array2::<f64>::eye(total_dim);
    for i in 0..n0 {
        for j in 0..n1 {
            sigma_z[[i, n0 + j]] = p_mat[[i, j]];
            sigma_z[[n0 + j, i]] = p_mat[[i, j]];
        }
        for j in 0..nt {
            sigma_z[[i, n0 + n1 + j]] = q_mat[[i, j]];
            sigma_z[[n0 + n1 + j, i]] = q_mat[[i, j]];
        }
    }
    for i in 0..n1 {
        for j in 0..nt {
            sigma_z[[n0 + i, n0 + n1 + j]] = r_mat[[i, j]];
            sigma_z[[n0 + n1 + j, n0 + i]] = r_mat[[i, j]];
        }
    }

    let ptp_mat = &eye_n1 - &p_mat.t().dot(&p_mat);
    let k_num = 0.5 * slogdet(&ptp_mat.view()).1;
    let k_den = 0.5 * slogdet(&sigma_z.view()).1;
    let edge_k = k_num - k_den - mi_x1_y;

    let unq0 = edge_b.min(edge_i).min(edge_k);
    let red = mi_x0_y - unq0;
    let unq1 = mi_x1_y - red;
    let syn = mi_x01_y - mi_x1_y - unq0;

    Ok(IDepResult {
        unq0,
        unq1,
        red,
        syn,
    })
}

// =========================================================================
// NEW: Alpha-Synergy Decomposition for Gaussian (Varley 2024)
// =========================================================================

pub fn alpha_synergistic_entropy(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, f64), String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    if num_samples == Some(0) {
        return Err("num_samples must be positive".into());
    }
    if alpha == 0 || alpha > n {
        return Err(format!("alpha must be in 1..={}, got {}", n, alpha));
    }
    let cov_ = resolve_cov(cov, data)?;
    let n_samples = data.ncols();
    let h_whole = local_differential_entropy(data, Some(&cov_.view()), Some(&idxs_))?;

    if alpha == n {
        let avg = h_whole.iter().sum::<f64>() / (n_samples as f64);
        return Ok((h_whole, avg));
    }

    let local_all: Vec<usize> = (0..n).collect();
    let subsets: Vec<Vec<usize>> = match num_samples {
        None => combinations(&local_all, alpha),
        Some(ns) => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
            for _ in 0..ns {
                let mut pool = local_all.clone();
                pool.shuffle(&mut rng);
                let mut sub = pool[..alpha].to_vec();
                sub.sort_unstable();
                seen.insert(sub);
            }
            seen.into_iter().collect()
        }
    };
    let num_src = subsets.len() as f64;
    let init = match definition {
        "min" => f64::INFINITY,
        "max" => f64::NEG_INFINITY,
        _ => 0.0,
    };
    let mut agg = Array2::<f64>::from_elem((1, n_samples), init);

    for sub in &subsets {
        let src_set: FxHashSet<usize> = sub.iter().copied().collect();
        let comp_idxs: Vec<usize> = (0..n)
            .filter(|i| !src_set.contains(i))
            .map(|i| idxs_[i])
            .collect();
        let h_comp = local_differential_entropy(data, Some(&cov_.view()), Some(&comp_idxs))?;
        for t in 0..n_samples {
            let h_cond = h_whole[[0, t]] - h_comp[[0, t]];
            match definition {
                "min" => {
                    if h_cond < agg[[0, t]] {
                        agg[[0, t]] = h_cond;
                    }
                }
                "max" => {
                    if h_cond > agg[[0, t]] {
                        agg[[0, t]] = h_cond;
                    }
                }
                _ => {
                    agg[[0, t]] += h_cond / num_src;
                }
            }
        }
    }
    let avg = agg.iter().sum::<f64>() / (n_samples as f64);
    Ok((agg, avg))
}

pub fn partial_entropy_spectra(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    let n_samples = data.ncols();
    let cov_ = resolve_cov(cov, data)?;

    let mut spectra = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0; n_samples];
    let mut avg_spec = Vec::with_capacity(n);

    for alpha in 1..=n {
        let (syn_a, _) = alpha_synergistic_entropy(
            data,
            Some(&cov_.view()),
            Some(&idxs_),
            alpha,
            num_samples,
            definition,
            seed.wrapping_add(alpha as u64),
        )?;
        let mut s_sum = 0.0;
        for t in 0..n_samples {
            let val = syn_a[[0, t]] - cum[t];
            spectra[[alpha - 1, t]] = val;
            cum[t] = syn_a[[0, t]];
            s_sum += val;
        }
        avg_spec.push(s_sum / (n_samples as f64));
    }
    Ok((spectra, avg_spec))
}

pub fn partial_kullback_leibler_spectra(
    data: &ArrayView2<f64>,
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let (prior_s, prior_a) =
        partial_entropy_spectra(data, Some(cov_prior), idxs, num_samples, definition, seed)?;
    let (post_s, post_a) =
        partial_entropy_spectra(data, Some(cov_posterior), idxs, num_samples, definition, seed)?;
    let diff_s = prior_s - post_s;
    let diff_a: Vec<f64> = prior_a.iter().zip(post_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
}

pub fn partial_total_correlation_spectra(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let cov_ = resolve_cov(cov, data)?;
    let mut cov_prior = Array2::<f64>::zeros(cov_.raw_dim());
    for i in 0..cov_.nrows() {
        cov_prior[[i, i]] = cov_[[i, i]];
    }
    partial_kullback_leibler_spectra(
        data,
        &cov_.view(),
        &cov_prior.view(),
        idxs,
        num_samples,
        definition,
        seed,
    )
}

pub fn partial_information_spectra(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let cov_ = resolve_cov(cov, data)?;
    let n = inputs.len();
    let n_samples = data.ncols();

    // Unconditional input spectra
    let (uncond_s, _) =
        partial_entropy_spectra(data, Some(&cov_.view()), Some(inputs), num_samples, definition, seed)?;

    // Target-conditioned input spectra: h(x^a | x^{-a}, y) = h(x, y) - h(x^{-a}, y)
    let mut joint = Vec::with_capacity(n + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let h_joint = local_differential_entropy(data, Some(&cov_.view()), Some(&joint))?;
    let h_target = local_differential_entropy(data, Some(&cov_.view()), Some(target))?;

    let local_all: Vec<usize> = (0..n).collect();
    let mut cond_s = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0; n_samples];

    for alpha in 1..=n {
        let mut agg = if alpha == n {
            &h_joint - &h_target
        } else {
            let subsets: Vec<Vec<usize>> = match num_samples {
                None => combinations(&local_all, alpha),
                Some(ns) => {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(alpha as u64));
                    let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
                    for _ in 0..ns {
                        let mut pool = local_all.clone();
                        pool.shuffle(&mut rng);
                        let mut sub = pool[..alpha].to_vec();
                        sub.sort_unstable();
                        seen.insert(sub);
                    }
                    seen.into_iter().collect()
                }
            };
            let num_src = subsets.len() as f64;
            let init = match definition {
                "min" => f64::INFINITY,
                "max" => f64::NEG_INFINITY,
                _ => 0.0,
            };
            let mut a_arr = Array2::<f64>::from_elem((1, n_samples), init);
            for sub in &subsets {
                let src_set: FxHashSet<usize> = sub.iter().copied().collect();
                let mut comp_y: Vec<usize> = (0..n)
                    .filter(|i| !src_set.contains(i))
                    .map(|i| inputs[i])
                    .collect();
                comp_y.extend_from_slice(target);
                let h_comp_y = local_differential_entropy(data, Some(&cov_.view()), Some(&comp_y))?;
                for t in 0..n_samples {
                    let h_cond = h_joint[[0, t]] - h_comp_y[[0, t]];
                    match definition {
                        "min" => {
                            if h_cond < a_arr[[0, t]] {
                                a_arr[[0, t]] = h_cond;
                            }
                        }
                        "max" => {
                            if h_cond > a_arr[[0, t]] {
                                a_arr[[0, t]] = h_cond;
                            }
                        }
                        _ => {
                            a_arr[[0, t]] += h_cond / num_src;
                        }
                    }
                }
            }
            a_arr
        };
        for t in 0..n_samples {
            let val = agg[[0, t]] - cum[t];
            cond_s[[alpha - 1, t]] = val;
            cum[t] = agg[[0, t]];
        }
        let _ = &mut agg;
    }

    let ptw = uncond_s - cond_s;
    let avg: Vec<f64> = (0..n)
        .map(|i| ptw.row(i).iter().sum::<f64>() / (n_samples as f64))
        .collect();
    Ok((ptw, avg))
}

// =========================================================================
// Temporal Spectral Rates (Pure Rust Welch CSD via rustfft!)
// =========================================================================

pub fn fftfreqs_hz(nperseg: usize, fs: f64) -> Vec<f64> {
    let m = nperseg as isize;
    let half = m / 2;
    let scale = fs / (nperseg as f64);
    let mut freqs = Vec::with_capacity(nperseg);
    // fftshift(fftfreq(nperseg, d=1/fs)):
    // For even m: -m/2 .. m/2 - 1
    // For odd m:  -(m-1)/2 .. (m-1)/2
    let start = -half;
    for k in 0..nperseg {
        freqs.push(((start + (k as isize)) as f64) * scale);
    }
    freqs
}

/// Construct Welch cross-spectral density tensor `S` of shape `(nperseg, N, N)` and `omega` of length `nperseg`,
/// matching `scipy.signal.csd(..., return_onesided=False, fs=fs, nperseg=nperseg)` with periodic Hann window,
/// 50% overlap, and constant detrending per segment!
pub fn construct_csd_tensor(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Array3<Complex64>, Vec<f64>) {
    let n_ch = idxs.len();
    let n_samples = data.ncols();
    let m = nperseg.min(n_samples);
    let noverlap = m / 2;
    let step = (m - noverlap).max(1);
    let n_segs = if n_samples >= m {
        (n_samples - m) / step + 1
    } else {
        1
    };

    // Periodic Hann window (scipy.signal.get_window('hann', m, fftbins=True))
    let window: Vec<f64> = (0..m)
        .map(|k| 0.5 - 0.5 * (TWO_PI * (k as f64) / (m as f64)).cos())
        .collect();
    let win_energy: f64 = window.iter().map(|w| w * w).sum();
    let scale = 1.0 / (fs * win_energy * (n_segs as f64));

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(m);

    // Compute segment FFTs for all channels in parallel over segments
    // Store per-channel per-segment spectra: shape (n_segs, n_ch, m)
    // Better yet: accumulate CSD per segment chunk using rayon fold/reduce to avoid storing huge spectra!
    let half_shift = (m + 1) / 2; // fftshift puts [half_shift..m] before [0..half_shift]

    // Accumulate upper triangle (i, j) with j <= i across segments in parallel
    let n_pairs = n_ch * (n_ch + 1) / 2;
    let csd_accum: Vec<Complex64> = (0..n_segs)
        .into_par_iter()
        .fold(
            || vec![Complex64::new(0.0, 0.0); n_pairs * m],
            |mut acc, seg| {
                let start = seg * step;
                let mut ch_ffts: Vec<Vec<Complex64>> = Vec::with_capacity(n_ch);
                for &ch in idxs {
                    let mut mean = 0.0;
                    for k in 0..m {
                        mean += data[[ch, start + k]];
                    }
                    mean /= m as f64;
                    let mut buf: Vec<Complex64> = (0..m)
                        .map(|k| Complex64::new((data[[ch, start + k]] - mean) * window[k], 0.0))
                        .collect();
                    fft.process(&mut buf);
                    ch_ffts.push(buf);
                }

                let mut pair_idx = 0;
                for i in 0..n_ch {
                    for j in 0..=i {
                        let base = pair_idx * m;
                        let fi = &ch_ffts[i];
                        let fj = &ch_ffts[j];
                        for f in 0..m {
                            // scipy.signal.csd(x_i, x_j): conj(FFT(x_i)) * FFT(x_j)
                            acc[base + f] += fi[f].conj() * fj[f];
                        }
                        pair_idx += 1;
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![Complex64::new(0.0, 0.0); n_pairs * m],
            |mut a, b| {
                for k in 0..a.len() {
                    a[k] += b[k];
                }
                a
            },
        );

    let mut s_tensor = Array3::<Complex64>::zeros((m, n_ch, n_ch));
    let mut pair_idx = 0;
    for i in 0..n_ch {
        for j in 0..=i {
            let base = pair_idx * m;
            for f in 0..m {
                // fftshift mapping: src index in unshifted FFT -> dst index in shifted array
                // For even m: src (f + m/2) % m goes to dst f
                // In general, numpy.fft.fftshift puts [half_shift..m] at 0..(m-half_shift)
                // and [0..half_shift] at (m-half_shift)..m.
                let src = (f + half_shift) % m;
                let val = csd_accum[base + src] * scale;
                if i == j {
                    s_tensor[[f, i, i]] = Complex64::new(val.re, 0.0);
                } else {
                    s_tensor[[f, i, j]] = val;
                    s_tensor[[f, j, i]] = val.conj();
                }
            }
            pair_idx += 1;
        }
    }

    let freqs = fftfreqs_hz(m, fs);
    let omega: Vec<f64> = freqs.into_iter().map(|f| TWO_PI * f / fs).collect();
    (s_tensor, omega)
}

// The shifted FFT grid has m distinct bins on a circle. Integrate the closing
// interval too: periodic trapezoidal quadrature divided by 2π is the mean.
fn spectral_mean(ptw: Vec<f64>) -> (Vec<f64>, f64) {
    let avg = ptw.iter().sum::<f64>() / ptw.len() as f64;
    (ptw, avg)
}

// Each Welch bin is a Gram matrix. Reject a numerically rank-deficient bin
// instead of using log(abs(det)) of a round-off residual. Scaling each pivot
// relative to its own channel keeps the check independent of physical units.
fn spectral_logdet(s: &ArrayView2<Complex64>) -> f64 {
    let n = s.nrows();
    let mut l = Array2::<Complex64>::zeros((n, n));
    let mut logdet = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let mut r = s[[i, j]];
            for k in 0..j {
                r -= l[[i, k]] * l[[j, k]].conj();
            }
            if i == j {
                if r.re <= f64::EPSILON * n as f64 * s[[i, i]].re {
                    return f64::NEG_INFINITY;
                }
                l[[i, i]] = Complex64::new(r.re.sqrt(), 0.0);
                logdet += r.re.ln();
            } else {
                l[[i, j]] = r / l[[j, j]].re;
            }
        }
    }
    logdet
}

pub fn differential_entropy_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let n = idxs.len() as f64;
    let (s, omega) = construct_csd_tensor(idxs, data, fs, nperseg);
    let m = omega.len();
    // The CSD is a density per Hz. For dω/(2π) = df/fs use fs * S_Hz.
    let const_term = n * (LN_TWO_PI_E + fs.ln());
    let ptw: Vec<f64> = (0..m)
        .into_par_iter()
        .map(|f| {
            let mat = s.index_axis(ndarray::Axis(0), f);
            let logdet = spectral_logdet(&mat);
            0.5 * (const_term + logdet)
        })
        .collect();
    spectral_mean(ptw)
}

pub fn mutual_information_rate(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let nx = idxs_x.len();
    let ny = idxs_y.len();
    let mut idxs_all = Vec::with_capacity(nx + ny);
    idxs_all.extend_from_slice(idxs_x);
    idxs_all.extend_from_slice(idxs_y);

    let (s, omega) = construct_csd_tensor(&idxs_all, data, fs, nperseg);
    let m = omega.len();

    let ptw: Vec<f64> = (0..m)
        .into_par_iter()
        .map(|f| {
            let mat = s.index_axis(ndarray::Axis(0), f);
            let mut sx = Array2::<Complex64>::zeros((nx, nx));
            for i in 0..nx {
                for j in 0..nx {
                    sx[[i, j]] = mat[[i, j]];
                }
            }
            let mut sy = Array2::<Complex64>::zeros((ny, ny));
            for i in 0..ny {
                for j in 0..ny {
                    sy[[i, j]] = mat[[nx + i, nx + j]];
                }
            }
            let lx = spectral_logdet(&sx.view());
            let ly = spectral_logdet(&sy.view());
            let lxy = spectral_logdet(&mat);
            0.5 * (lx + ly - lxy)
        })
        .collect();
    spectral_mean(ptw)
}

fn tc_rate_from_csd(s: &Array3<Complex64>, sub_idxs: &[usize]) -> Vec<f64> {
    let m = s.shape()[0];
    let k = sub_idxs.len();
    (0..m)
        .into_par_iter()
        .map(|f| {
            let mut sub = Array2::<Complex64>::zeros((k, k));
            let mut sum_diag = 0.0;
            for (r, &ri) in sub_idxs.iter().enumerate() {
                sum_diag += s[[f, ri, ri]].re.ln();
                for (c, &ci) in sub_idxs.iter().enumerate() {
                    sub[[r, c]] = s[[f, ri, ci]];
                }
            }
            let whole = spectral_logdet(&sub.view());
            0.5 * (sum_diag - whole)
        })
        .collect()
}

pub fn total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let (s, _) = construct_csd_tensor(idxs, data, fs, nperseg);
    let all_local: Vec<usize> = (0..idxs.len()).collect();
    let ptw = tc_rate_from_csd(&s, &all_local);
    spectral_mean(ptw)
}

pub fn k_wms_rate(
    idxs: &[usize],
    k: i64,
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let n = idxs.len();
    let (s, omega) = construct_csd_tensor(idxs, data, fs, nperseg);
    let m = omega.len();
    let all_local: Vec<usize> = (0..n).collect();
    let tc_whole = tc_rate_from_csd(&s, &all_local);
    let coeff = (n as i64 - k) as f64;
    let mut ptw: Vec<f64> = tc_whole.into_iter().map(|v| v * coeff).collect();
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        let tc_r = tc_rate_from_csd(&s, &rem);
        for f in 0..m {
            ptw[f] -= tc_r[f];
        }
    }
    spectral_mean(ptw)
}

pub fn s_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    k_wms_rate(idxs, 0, data, fs, nperseg)
}

pub fn dual_total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    k_wms_rate(idxs, 1, data, fs, nperseg)
}

pub fn o_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let (ptw, avg) = k_wms_rate(idxs, 2, data, fs, nperseg);
    (ptw.into_iter().map(|v| -v).collect(), -avg)
}

// =========================================================================
// Optimization (Simulated Annealing & Irreducible Synergy)
// =========================================================================

pub fn irreducible_synergy(cov: &ArrayView2<f64>, inputs: &[usize]) -> Result<bool, String> {
    let val = o_information(cov, Some(inputs));
    if !val.is_finite() || val >= 0.0 {
        return Err("This only works for initially synergy-dominated subsets.".into());
    }
    let n = inputs.len();
    for i in 0..n {
        let reduced: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| inputs[j]).collect();
        let score = o_information(cov, Some(&reduced));
        if !score.is_finite() {
            return Err("Undefined O-information after removing a variable.".into());
        }
        if score < val {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub fn simulated_annealing_with_fn<F>(
    cov: &ArrayView2<f64>,
    mut func: F,
    size: usize,
    mut temperature: f64,
    cooling_rate: f64,
    min_temperature: f64,
    iters_per_temperature: usize,
    convergence_window: usize,
    convergence_threshold: f64,
    seed: u64,
) -> Result<(Vec<usize>, f64, Vec<f64>), String>
where
    F: FnMut(&ArrayView2<f64>, &[usize]) -> Result<f64, String>,
{
    if !temperature.is_finite()
        || temperature <= 0.0
        || !min_temperature.is_finite()
        || min_temperature <= 0.0
        || !(0.0 < cooling_rate && cooling_rate < 1.0)
    {
        return Err("Temperatures must be finite and positive with 0 < cooling_rate < 1.".into());
    }
    let n_total = cov.nrows();
    if size == 0 || size >= n_total {
        return Err("size must be in 1..cov.nrows()".into());
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut all: Vec<usize> = (0..n_total).collect();
    all.shuffle(&mut rng);
    let mut chosen: Vec<usize> = all[..size].to_vec();
    chosen.sort_unstable();
    let mut available: Vec<usize> = all[size..].to_vec();
    available.sort_unstable();

    let mut value = func(cov, &chosen)?;
    if !value.is_finite() {
        return Err("The annealing objective must be finite.".into());
    }
    let mut best_value = value;
    let mut best_set = chosen.clone();

    let mut cache: FxHashMap<Vec<usize>, f64> = FxHashMap::default();
    cache.insert(chosen.clone(), value);

    let mut values = Vec::new();
    let mut counter = 0usize;

    while temperature > min_temperature {
        for _ in 0..iters_per_temperature {
            let ci = rng.random_range(0..chosen.len());
            let ai = rng.random_range(0..available.len());
            let out_el = chosen[ci];
            let in_el = available[ai];

            let mut candidate = chosen.clone();
            candidate[ci] = in_el;
            candidate.sort_unstable();

            let new_value = if let Some(&cached) = cache.get(&candidate) {
                cached
            } else {
                let v = func(cov, &candidate)?;
                if !v.is_finite() {
                    return Err("The annealing objective must be finite.".into());
                }
                cache.insert(candidate.clone(), v);
                v
            };

            let diff = (new_value - value) / (value.abs() + 1e-9);
            if new_value > best_value {
                best_value = new_value;
                best_set = candidate.clone();
            }

            if diff > 0.0 || rng.random::<f64>() < (diff / temperature).exp() {
                chosen = candidate;
                available[ai] = out_el;
                available.sort_unstable();
                value = new_value;
            }
        }

        values.push(value);
        counter += 1;

        if counter > convergence_window {
            let slice = &values[counter - convergence_window..counter];
            let mean = slice.iter().sum::<f64>() / (convergence_window as f64);
            let var = slice
                .iter()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / (convergence_window as f64);
            let std = var.sqrt();
            if std < convergence_threshold {
                if value < best_value {
                    chosen = best_set.clone();
                    let best_hash: FxHashSet<usize> = chosen.iter().copied().collect();
                    available = (0..n_total).filter(|i| !best_hash.contains(i)).collect();
                    value = best_value;
                } else {
                    break;
                }
            }
        }
        let next = temperature * cooling_rate;
        if next >= temperature {
            break;
        }
        temperature = next;
    }

    Ok((best_set, best_value, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn equicorr(n: usize, rho: f64) -> Array2<f64> {
        let mut c = Array2::from_elem((n, n), rho);
        for i in 0..n {
            c[[i, i]] = 1.0;
        }
        c
    }

    #[test]
    fn test_gaussian_analytic_measures() {
        let cov = equicorr(4, 0.5);
        let tc = total_correlation(&cov.view(), None);
        let dtc = dual_total_correlation(&cov.view(), None);
        let o = o_information(&cov.view(), None);
        let s = s_information(&cov.view(), None);

        let tc_analytic = -1.5 * (0.5_f64).ln() - 0.5 * (2.5_f64).ln();
        assert!((tc - tc_analytic).abs() < 1e-12);
        assert!((tc - dtc - o).abs() < 1e-12);
        assert!((tc + dtc - s).abs() < 1e-12);

        // Connected information for Gaussian: [TC, 0, 0]
        let ci = connected_information(&cov.view(), None, None).unwrap();
        assert_eq!(ci.len(), 3);
        assert!((ci[0] - tc).abs() < 1e-12);
        assert!(ci[1].abs() < 1e-12);
        assert!(ci[2].abs() < 1e-12);
    }

    #[test]
    fn test_gaussian_maxent_markov_chain() {
        // Constrain pairs (0,1) and (1,2), leave (0,2) free -> Markov chain 0 - 1 - 2
        let cov = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, 0.6, 0.1, 0.6, 1.0, 0.5, 0.1, 0.5, 1.0],
        )
        .unwrap();
        let me = constrained_maximum_entropy_covariance(
            &cov.view(),
            Some(&[vec![0, 1], vec![1, 2]]),
            None,
            1000,
            1e-12,
        )
        .unwrap();
        // Exact Markov property: cov_02 = cov_01 * cov_12 / cov_11 = 0.30
        assert!((me[[0, 2]] - 0.3).abs() < 1e-9);
        assert!((me[[0, 1]] - 0.6).abs() < 1e-9);
        assert!((me[[1, 2]] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_gaussian_idep_kay_ince() {
        let cov = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, -0.2, 0.7, -0.2, 1.0, -0.7, 0.7, -0.7, 1.0],
        )
        .unwrap();
        let res = idep_partial_information_decomposition(&[0], &[1], &[2], Some(&cov.view()), None)
            .unwrap();
        let bits = 1.0 / std::f64::consts::LN_2;
        assert!((res.unq0 * bits - 0.2877).abs() < 1e-3);
        assert!((res.unq1 * bits - 0.2877).abs() < 1e-3);
        assert!((res.red * bits - 0.1981).abs() < 1e-3);
        assert!((res.syn * bits - 0.4504).abs() < 1e-3);
    }
}
