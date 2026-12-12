use crate::core_math::{
    binom, combinations, digamma, powerset_nonempty, quantile_discretize, subrows, LOG_2,
};
use crate::discrete::{self, IDepResult};
use crate::gaussian::{
    hmin_differential_redundancy, ipm_differential_redundancy_phiid,
    ipm_differential_redundancy_pid, ContinuousPhiIdOutput, ContinuousPidOutput,
};
use crate::kdtree::{KdTree, lp_distance};
use crate::lattices::{
    build_product_lattice, build_single_lattice, mobius_inversion_scalar, mobius_inversion_vec,
    Atom,
};
use ndarray::{Array2, ArrayView2};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};

fn resolve_idxs(idxs: Option<&[usize]>, n: usize) -> Vec<usize> {
    match idxs {
        Some(s) => s.to_vec(),
        None => (0..n).collect(),
    }
}

fn box_muller_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-300);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

// =========================================================================
// Shannon measures (nats)
// =========================================================================

// log Γ(x) for x >= 1. Shift to the range where the Stirling expansion
// through x^(-13) is accurate to double precision.
fn log_gamma(mut x: f64) -> f64 {
    let mut offset = 0.0;
    while x < 10.0 {
        offset -= x.ln();
        x += 1.0;
    }
    let z = 1.0 / (x * x);
    let correction = [
        1.0 / 12.0,
        -1.0 / 360.0,
        1.0 / 1260.0,
        -1.0 / 1680.0,
        1.0 / 1188.0,
        -691.0 / 360360.0,
        1.0 / 156.0,
    ]
    .into_iter()
    .rev()
    .fold(0.0, |v, c| v * z + c);
    offset + (x - 0.5) * x.ln() - x + 0.5 * crate::core_math::LN_TWO_PI + correction / x
}

/// Volume of the unit-radius Lp ball in logarithmic units.
pub(crate) fn log_ball_volume(d: f64, p: f64) -> f64 {
    if p.is_infinite() || d <= 1.0 {
        return d * LOG_2;
    }
    d * (LOG_2 + log_gamma(1.0 + 1.0 / p)) - log_gamma(1.0 + d / p)
}

pub fn differential_entropy(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    p: f64,
    noise_level: f64,
    seed: u64,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let d = idxs_.len() as f64;
    let log_volume = log_ball_volume(d, p);
    let n = data.ncols();
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let mut sub = subrows(data, &idxs_);
    if noise_level > 0.0 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for v in sub.iter_mut() {
            *v += box_muller_normal(&mut rng) * noise_level;
        }
    }

    let tree = KdTree::from_cols(&sub.view());
    let (dists, _) = tree.query_batch_knn(&sub.view(), k + 1, p);

    let mut ptw = Array2::<f64>::zeros((1, n));
    let mut sum = 0.0;
    for i in 0..n {
        let val = -psi_k + psi_n + log_volume + d * dists[[i, k]].ln();
        ptw[[0, i]] = val;
        sum += val;
    }
    (ptw, sum / (n as f64))
}

/// Shared-radius conditional entropy uses the volume of the Lp ball in X.
pub fn conditional_entropy(
    idxs_x: &[usize],
    idxs_y: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    p: f64,
) -> (Array2<f64>, f64) {
    let n = data.ncols();
    let d_x = idxs_x.len() as f64;
    let log_volume = log_ball_volume(d_x, p);
    let psi_k = digamma(k as f64);

    let mut idxs_xy = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    let sub_xy = subrows(data, &idxs_xy);
    let tree_xy = KdTree::from_cols(&sub_xy.view());
    let (dists_xy, _) =
        tree_xy.query_product_knn(&sub_xy.view(), k + 1, p, idxs_x.len(), idxs_xy.len());
    let eps: Vec<f64> = (0..n).map(|i| dists_xy[[i, k]]).collect();

    let sub_y = subrows(data, idxs_y);
    let tree_y = KdTree::from_cols(&sub_y.view());
    let counts_y = tree_y.count_within_radii(&sub_y.view(), &eps, true, true, p);

    let mut ptw = Array2::<f64>::zeros((1, n));
    let mut sum = 0.0;
    for i in 0..n {
        let val = digamma((counts_y[i] + 1) as f64) - psi_k + log_volume + d_x * eps[i].ln();
        ptw[[0, i]] = val;
        sum += val;
    }
    (ptw, sum / (n as f64))
}

pub fn mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    algorithm: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    match algorithm {
        1 => Ok(mutual_information_1(idxs_x, idxs_y, k, data, p)),
        2 => Ok(mutual_information_2(idxs_x, idxs_y, k, data, p)),
        _ => Err("Algorithm must be 1 or 2.".into()),
    }
}

pub fn mutual_information_1(
    idxs_x: &[usize],
    idxs_y: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    p: f64,
) -> (Array2<f64>, f64) {
    let n = data.ncols();
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let mut idxs_xy = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    // Note: matches upstream knn/shannon.py line 186 (joint query uses Chebyshev p=inf by default)
    let sub_xy = subrows(data, &idxs_xy);
    let tree_xy = KdTree::from_cols(&sub_xy.view());
    let (dists_xy, _) =
        tree_xy.query_product_knn(&sub_xy.view(), k + 1, p, idxs_x.len(), idxs_xy.len());
    let eps: Vec<f64> = (0..n).map(|i| dists_xy[[i, k]]).collect();

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k + psi_n);
    for idxs in [idxs_x, idxs_y] {
        let sub = subrows(data, idxs);
        let tree = KdTree::from_cols(&sub.view());
        let counts = tree.count_within_radii(&sub.view(), &eps, true, true, p);
        for i in 0..n {
            ptw[[0, i]] -= digamma((counts[i] + 1) as f64);
        }
    }
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn mutual_information_2(
    idxs_x: &[usize],
    idxs_y: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    p: f64,
) -> (Array2<f64>, f64) {
    let n = data.ncols();
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let mut idxs_xy = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    let sub_xy = subrows(data, &idxs_xy);
    let tree_xy = KdTree::from_cols(&sub_xy.view());
    let (_, indices) =
        tree_xy.query_product_knn(&sub_xy.view(), k + 1, p, idxs_x.len(), idxs_xy.len());

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k - (1.0 / (k as f64)) + psi_n);
    for idxs in [idxs_x, idxs_y] {
        let sub = subrows(data, idxs);
        let d = idxs.len();
        let mut eps = vec![f64::NEG_INFINITY; n];
        let mut a = vec![0.0; d];
        let mut b = vec![0.0; d];
        for i in 0..n {
            for dim in 0..d {
                a[dim] = sub[[dim, i]];
            }
            for j in 1..=k {
                let nb = indices[[i, j]];
                for dim in 0..d {
                    b[dim] = sub[[dim, nb]];
                }
                let norm = lp_distance(&a, &b, p);
                if norm > eps[i] {
                    eps[i] = norm;
                }
            }
        }
        let tree = KdTree::from_cols(&sub.view());
        let counts = tree.count_within_radii(&sub.view(), &eps, false, true, p);
        for i in 0..n {
            ptw[[0, i]] -= digamma(counts[i] as f64);
        }
    }
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    p: f64,
) -> (Array2<f64>, f64) {
    let n = data.ncols();
    let psi_k = digamma(k as f64);

    let mut idxs_xz = Vec::with_capacity(idxs_x.len() + idxs_z.len());
    idxs_xz.extend_from_slice(idxs_x);
    idxs_xz.extend_from_slice(idxs_z);

    let mut idxs_yz = Vec::with_capacity(idxs_y.len() + idxs_z.len());
    idxs_yz.extend_from_slice(idxs_y);
    idxs_yz.extend_from_slice(idxs_z);

    let mut idxs_joint = Vec::with_capacity(idxs_x.len() + idxs_y.len() + idxs_z.len());
    idxs_joint.extend_from_slice(idxs_x);
    idxs_joint.extend_from_slice(idxs_y);
    idxs_joint.extend_from_slice(idxs_z);

    let sub_joint = subrows(data, &idxs_joint);
    let tree_joint = KdTree::from_cols(&sub_joint.view());
    let (dists, _) = tree_joint.query_product_knn(
        &sub_joint.view(),
        k + 1,
        p,
        idxs_x.len(),
        idxs_x.len() + idxs_y.len(),
    );
    let eps: Vec<f64> = (0..n).map(|i| dists[[i, k]]).collect();

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k);
    for (ci, idxs) in [idxs_z, idxs_xz.as_slice(), idxs_yz.as_slice()]
        .iter()
        .enumerate()
    {
        let sub = subrows(data, idxs);
        let tree = KdTree::from_cols(&sub.view());
        let counts =
            tree.count_product_radii(&sub.view(), &eps, true, true, p, idxs.len() - idxs_z.len());
        for i in 0..n {
            let psi_c = digamma((counts[i] + 1) as f64);
            if ci == 0 {
                ptw[[0, i]] += psi_c;
            } else {
                ptw[[0, i]] -= psi_c;
            }
        }
    }
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn kullback_leibler_divergence(
    posterior_data: &ArrayView2<f64>,
    prior_data: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> Result<(Vec<f64>, f64), String> {
    if posterior_data.nrows() != prior_data.nrows() {
        return Err("The data must have the same number of dimensions.".into());
    }
    let d = posterior_data.nrows() as f64;
    let n = posterior_data.ncols();
    let m = prior_data.ncols();
    if k == 0 || k >= n || k > m || p.is_nan() || p < 1.0 {
        return Err("Require 1 <= k < n_posterior, k <= n_prior and p >= 1".into());
    }

    let tree_p = KdTree::from_cols(posterior_data);
    let tree_q = KdTree::from_cols(prior_data);

    let (dists_within, _) = tree_p.query_batch_knn(posterior_data, k + 1, p);
    let (dists_between, _) = tree_q.query_batch_knn(posterior_data, k, p);

    let log_ratio_nm = ((m as f64) / ((n - 1) as f64)).ln();
    let mut ptw = Vec::with_capacity(n);
    let mut sum = 0.0;
    for i in 0..n {
        let rho = dists_within[[i, k]];
        let nu = dists_between[[i, k - 1]];
        check_wkv_radii(rho, nu)?;
        let val = d * (nu.ln() - rho.ln()) + log_ratio_nm;
        ptw.push(val);
        sum += val;
    }
    Ok((ptw, sum / (n as f64)))
}

// =========================================================================
// Multivariate MI (nats)
// =========================================================================

pub fn total_correlation(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    algorithm: usize,
) -> Result<(Array2<f64>, f64), String> {
    match algorithm {
        1 => Ok(total_correlation_1(data, k, idxs)),
        2 => Ok(total_correlation_2(data, k, idxs)),
        _ => Err("Algorithm must be 1 or 2.".into()),
    }
}

pub fn total_correlation_1(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len();
    let n = data.ncols();
    if m <= 1 {
        return (Array2::<f64>::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let sub_all = subrows(data, &idxs_);
    let tree_all = KdTree::from_cols(&sub_all.view());
    let (dists, _) = tree_all.query_batch_knn(&sub_all.view(), k + 1, f64::INFINITY);
    let eps: Vec<f64> = (0..n).map(|i| dists[[i, k]]).collect();

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k + ((m - 1) as f64) * psi_n);
    for &idx in &idxs_ {
        let sub = subrows(data, &[idx]);
        let tree = KdTree::from_cols(&sub.view());
        let counts = tree.count_within_radii(&sub.view(), &eps, true, true, f64::INFINITY);
        for i in 0..n {
            ptw[[0, i]] -= digamma((counts[i] + 1) as f64);
        }
    }
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn total_correlation_2(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len();
    let n = data.ncols();
    if m <= 1 {
        return (Array2::<f64>::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let sub_all = subrows(data, &idxs_);
    let tree_all = KdTree::from_cols(&sub_all.view());
    let (_, indices) = tree_all.query_batch_knn(&sub_all.view(), k + 1, f64::INFINITY);

    let mut ptw = Array2::<f64>::from_elem(
        (1, n),
        psi_k - (((m - 1) as f64) / (k as f64)) + ((m - 1) as f64) * psi_n,
    );

    for &idx in &idxs_ {
        let sub = subrows(data, &[idx]);
        let mut eps = vec![f64::NEG_INFINITY; n];
        for i in 0..n {
            let vi = sub[[0, i]];
            for j in 1..=k {
                let nb = indices[[i, j]];
                let d = (vi - sub[[0, nb]]).abs();
                if d > eps[i] {
                    eps[i] = d;
                }
            }
        }
        let tree = KdTree::from_cols(&sub.view());
        let counts = tree.count_within_radii(&sub.view(), &eps, false, true, f64::INFINITY);
        for i in 0..n {
            ptw[[0, i]] -= digamma(counts[i] as f64);
        }
    }
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn dual_total_correlation(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len();
    let n = data.ncols();
    if m <= 1 {
        return (Array2::<f64>::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let sub_all = subrows(data, &idxs_);
    let tree_all = KdTree::from_cols(&sub_all.view());
    let (dists, _) = tree_all.query_batch_knn(&sub_all.view(), k + 1, f64::INFINITY);
    let eps: Vec<f64> = (0..n).map(|i| dists[[i, k]]).collect();

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k - psi_n);
    let denom = (m - 1) as f64;
    for i in 0..m {
        let rem: Vec<usize> = (0..m).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        let sub_rem = subrows(data, &rem);
        let tree_rem = KdTree::from_cols(&sub_rem.view());
        let counts = tree_rem.count_within_radii(&sub_rem.view(), &eps, true, true, f64::INFINITY);
        for t in 0..n {
            ptw[[0, t]] -= (digamma((counts[t] + 1) as f64) - psi_n) / denom;
        }
    }
    ptw *= denom;
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn s_information(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len();
    let n = data.ncols();
    if m <= 1 {
        return (Array2::<f64>::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let sub_all = subrows(data, &idxs_);
    let tree_all = KdTree::from_cols(&sub_all.view());
    let (dists, _) = tree_all.query_batch_knn(&sub_all.view(), k + 1, f64::INFINITY);
    let eps: Vec<f64> = (0..n).map(|i| dists[[i, k]]).collect();

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k - psi_n);
    let mf = m as f64;
    for d in 0..m {
        let sub_small = subrows(data, &[idxs_[d]]);
        let tree_small = KdTree::from_cols(&sub_small.view());
        let counts_small =
            tree_small.count_within_radii(&sub_small.view(), &eps, true, true, f64::INFINITY);

        let big_idxs: Vec<usize> = (0..m).filter(|&j| j != d).map(|j| idxs_[j]).collect();
        let sub_big = subrows(data, &big_idxs);
        let tree_big = KdTree::from_cols(&sub_big.view());
        let counts_big =
            tree_big.count_within_radii(&sub_big.view(), &eps, true, true, f64::INFINITY);

        for t in 0..n {
            ptw[[0, t]] -= (digamma((counts_big[t] + 1) as f64) - psi_n) / mf;
            ptw[[0, t]] -= (digamma((counts_small[t] + 1) as f64) - psi_n) / mf;
        }
    }
    ptw *= mf;
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

pub fn o_information(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len();
    let n = data.ncols();
    if m <= 2 {
        return (Array2::<f64>::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let sub_all = subrows(data, &idxs_);
    let tree_all = KdTree::from_cols(&sub_all.view());
    let (dists, _) = tree_all.query_batch_knn(&sub_all.view(), k + 1, f64::INFINITY);
    let eps: Vec<f64> = (0..n).map(|i| dists[[i, k]]).collect();

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k - psi_n);
    let denom = (m - 2) as f64;
    for d in 0..m {
        let sub_small = subrows(data, &[idxs_[d]]);
        let tree_small = KdTree::from_cols(&sub_small.view());
        let counts_small =
            tree_small.count_within_radii(&sub_small.view(), &eps, true, true, f64::INFINITY);

        let big_idxs: Vec<usize> = (0..m).filter(|&j| j != d).map(|j| idxs_[j]).collect();
        let sub_big = subrows(data, &big_idxs);
        let tree_big = KdTree::from_cols(&sub_big.view());
        let counts_big =
            tree_big.count_within_radii(&sub_big.view(), &eps, true, true, f64::INFINITY);

        for t in 0..n {
            ptw[[0, t]] -= (digamma((counts_big[t] + 1) as f64) - psi_n) / denom;
            ptw[[0, t]] += (digamma((counts_small[t] + 1) as f64) - psi_n) / denom;
        }
    }
    ptw *= 2.0 - (m as f64);
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

/// NEW: Description complexity C(X) = DTC(X) / N.
pub fn description_complexity(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len() as f64;
    let (ptw, avg) = dual_total_correlation(data, k, Some(&idxs_));
    (ptw / m, avg / m)
}

/// NEW: Joint-radius KSG Co-information.
/// Cancels all volume bias terms; reduces identically to KSG-1 MI for m=2 and KSG O-info for m=3.
pub fn co_information(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    p: f64,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let m = idxs_.len();
    let n = data.ncols();
    if m == 1 {
        return differential_entropy(data, k, Some(&idxs_), p, 0.0, 0);
    }
    // Every group here is scalar. The product of the scalar balls uses
    // the maximum distance for all p, just as in two-scalar KSG-1.
    let p = f64::INFINITY;

    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let sub_all = subrows(data, &idxs_);
    let tree_all = KdTree::from_cols(&sub_all.view());
    let (dists, _) = tree_all.query_batch_knn(&sub_all.view(), k + 1, p);
    let eps: Vec<f64> = (0..n).map(|i| dists[[i, k]]).collect();

    let top_sign = if m % 2 == 0 { 1.0 } else { -1.0 };
    let mut ptw = Array2::<f64>::from_elem((1, n), top_sign * psi_k + psi_n);

    // Sum over all nonempty proper subsets xi of idxs_
    for sz in 1..m {
        let sign = if sz % 2 == 0 { 1.0 } else { -1.0 };
        for sub_idxs in combinations(&idxs_, sz) {
            let sub = subrows(data, &sub_idxs);
            let tree = KdTree::from_cols(&sub.view());
            let counts = tree.count_within_radii(&sub.view(), &eps, true, true, p);
            for t in 0..n {
                ptw[[0, t]] += sign * digamma((counts[t] + 1) as f64);
            }
        }
    }
    let avg = ptw.iter().sum::<f64>() / (n as f64);
    (ptw, avg)
}

/// NEW: Tononi-Sporns-Edelman complexity using KNN total correlation.
pub fn tse_complexity(
    data: &ArrayView2<f64>,
    k: usize,
    num_samples: usize,
    idxs: Option<&[usize]>,
    algorithm: usize,
    seed: u64,
) -> Result<f64, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    if num_samples == 0 {
        return Err("num_samples must be positive".into());
    }
    let tc_whole = total_correlation(data, k, Some(&idxs_), algorithm)?.1;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);

    let mut sum_diff = 0.0;
    for sz in 1..n {
        let null_tc = (sz as f64 / n as f64) * tc_whole;
        let b = binom(n, sz);
        let subsets: Vec<Vec<usize>> = if b > (num_samples as u128) {
            let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
            for _ in 0..num_samples {
                let mut pool = idxs_.clone();
                pool.shuffle(&mut rng);
                let mut sub = pool[..sz].to_vec();
                sub.sort_unstable();
                seen.insert(sub);
            }
            seen.into_iter().collect()
        } else {
            combinations(&idxs_, sz)
        };
        let mut tcs = 0.0;
        for sub in &subsets {
            tcs += total_correlation(data, k, Some(sub), algorithm)?.1;
        }
        let exp_tc = tcs / (subsets.len() as f64);
        sum_diff += null_tc - exp_tc;
    }
    Ok(sum_diff)
}

/// NEW: Connected Information for KNN via quantile-copula IPF calibrated to KNN total correlation.
pub fn connected_information(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    maximum_order: Option<usize>,
    n_bins: Option<usize>,
) -> Result<Vec<f64>, String> {
    if n_bins.is_some_and(|n| n < 2) {
        return Err("n_bins must be at least 2.".into());
    }
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    let tc_native = total_correlation_1(data, k, Some(&idxs_)).1;
    if n == 2 {
        return Ok(vec![tc_native]);
    }
    let sub = subrows(data, &idxs_);
    let n_samples = sub.ncols();
    let bins = n_bins.unwrap_or_else(|| {
        ((n_samples as f64 / 25.0).powf(1.0 / (n as f64)).floor() as usize).clamp(3, 8)
    });
    let q_arr = quantile_discretize(&sub.view(), bins);
    let q_dist = discrete::construct_joint_distribution(&q_arr.view());
    let ci_disc_bits = discrete::connected_information(&q_dist, Some(max_ord))?;
    let tc_disc_nats = discrete::total_correlation(&q_dist).1 * LOG_2;

    if tc_disc_nats > 1e-9 && tc_native > 0.0 {
        let scale = tc_native / tc_disc_nats;
        Ok(ci_disc_bits.into_iter().map(|v| v * LOG_2 * scale).collect())
    } else {
        Ok(ci_disc_bits.into_iter().map(|v| v * LOG_2).collect())
    }
}

// =========================================================================
// NEW: Decompositions (PED, PID, GID, Phi-ID, I_dep) for KNN
// =========================================================================

pub fn local_precompute_sources(
    data: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> FxHashMap<Vec<usize>, Array2<f64>> {
    let n = data.nrows();
    let all_idxs: Vec<usize> = (0..n).collect();
    let subsets = powerset_nonempty(&all_idxs);
    let mut out = FxHashMap::default();
    for s in subsets {
        let (ptw, _) = differential_entropy(data, k, Some(&s), p, 0.0, 0);
        out.insert(s, ptw);
    }
    out
}

pub fn partial_entropy_decomposition(
    data: &ArrayView2<f64>,
    k: usize,
    inputs: Option<&[usize]>,
    p: f64,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_idxs(inputs, data.nrows());
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    let sub = subrows(data, &idxs);
    let sources = local_precompute_sources(&sub.view(), k, p);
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

pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    redundancy_function: &str,
    algorithm: usize,
    p: f64,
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
        // Cache MI for every nonempty subset of inputs
        let mut mi_cache: FxHashMap<Vec<usize>, f64> = FxHashMap::default();
        let local_all: Vec<usize> = (0..num_inputs).collect();
        for s in powerset_nonempty(&local_all) {
            let real_x: Vec<usize> = s.iter().map(|&x| inputs[x]).collect();
            let mi = mutual_information(&real_x, target, k, data, algorithm, p)?.1;
            mi_cache.insert(s, mi);
        }
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                atom.iter()
                    .map(|a| mi_cache[a])
                    .fold(f64::INFINITY, f64::min)
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPidOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let mut joint = Vec::with_capacity(num_inputs + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let sub = subrows(data, &joint);
    let sources = local_precompute_sources(&sub.view(), k, p);
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_pid(atom, num_inputs, target.len(), &sources))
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
    Ok(ContinuousPidOutput::Ipm(ptw, avg))
}

pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    redundancy_function: &str,
    algorithm: usize,
    p: f64,
) -> Result<ContinuousPhiIdOutput, String> {
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    let num_target = target.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Phi-ID supports 2, 3, or 4 inputs.".into());
    }
    if !(2..=3).contains(&num_target) {
        return Err("Phi-ID supports 2 or 3 targets.".into());
    }
    let l1 = build_single_lattice(num_inputs)?;
    let l2 = build_single_lattice(num_target)?;
    let lattice = build_product_lattice(&l1, &l2);

    if redundancy_function == "mmi" {
        let mut mi_cache: FxHashMap<(Vec<usize>, Vec<usize>), f64> = FxHashMap::default();
        let in_subs = powerset_nonempty(&(0..num_inputs).collect::<Vec<_>>());
        let tgt_subs = powerset_nonempty(&(0..num_target).collect::<Vec<_>>());
        for a in &in_subs {
            let rx: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
            for b in &tgt_subs {
                let ry: Vec<usize> = b.iter().map(|&y| target[y]).collect();
                let mi = mutual_information(&rx, &ry, k, data, algorithm, p)?.1;
                mi_cache.insert((a.clone(), b.clone()), mi);
            }
        }
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                let mut mn = f64::INFINITY;
                for a in &atom.0 {
                    for b in &atom.1 {
                        let v = mi_cache[&(a.clone(), b.clone())];
                        if v < mn {
                            mn = v;
                        }
                    }
                }
                mn
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPhiIdOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let mut joint = Vec::with_capacity(num_inputs + num_target);
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let sub = subrows(data, &joint);
    let sources = local_precompute_sources(&sub.view(), k, p);
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_phiid(atom, num_inputs, num_target, &sources))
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
    Ok(ContinuousPhiIdOutput::Ipm(ptw, avg))
}

/// Helper: compute paired WKV local entropies `(h_post, h_prior)` on posterior samples
/// for every nonempty subset, such that `h_prior[S] - h_post[S] == d_kl_WKV(P_S || Q_S)`.
fn check_wkv_radii(rho: f64, nu: f64) -> Result<(), String> {
    if rho <= 0.0 || nu <= 0.0 || !rho.is_finite() || !nu.is_finite() {
        return Err(
            "KNN divergence requires positive finite within- and cross-sample radii".into(),
        );
    }
    Ok(())
}

fn wkv_local_entropies_subset(
    post_sub: &ArrayView2<f64>,
    prior_sub: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let d = post_sub.nrows() as f64;
    let log_volume = log_ball_volume(d, p);
    let n = post_sub.ncols();
    let m = prior_sub.ncols();
    if k == 0 || k >= n || k > m || p.is_nan() || p < 1.0 {
        return Err("Require 1 <= k < n_posterior, k <= n_prior and p >= 1".into());
    }
    let psi_k = digamma(k as f64);
    let ln_n1 = ((n - 1) as f64).ln();
    let ln_m = (m as f64).ln();

    let tree_p = KdTree::from_cols(post_sub);
    let tree_q = KdTree::from_cols(prior_sub);
    let (dists_p, _) = tree_p.query_batch_knn(post_sub, k + 1, p);
    let (dists_q, _) = tree_q.query_batch_knn(post_sub, k, p);

    let mut h_p = Array2::<f64>::zeros((1, n));
    let mut h_q = Array2::<f64>::zeros((1, n));
    for i in 0..n {
        check_wkv_radii(dists_p[[i, k]], dists_q[[i, k - 1]])?;
        h_p[[0, i]] = -psi_k + ln_n1 + log_volume + d * dists_p[[i, k]].ln();
        h_q[[0, i]] = -psi_k + ln_m + log_volume + d * dists_q[[i, k - 1]].ln();
    }
    Ok((h_p, h_q))
}

/// NEW: Generalized Information Decomposition for KNN (exact sum == KNN KL divergence!).
pub fn generalized_information_decomposition(
    inputs: &[usize],
    posterior_data: &ArrayView2<f64>,
    prior_data: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("GID supports 2, 3, or 4 inputs.".into());
    }
    if posterior_data.nrows() != prior_data.nrows() {
        return Err("Posterior and prior data must have the same number of variables.".into());
    }
    let post_sub = subrows(posterior_data, inputs);
    let prior_sub = subrows(prior_data, inputs);

    let local_all: Vec<usize> = (0..num_inputs).collect();
    let subsets = powerset_nonempty(&local_all);
    let mut src_post = FxHashMap::default();
    let mut src_prior = FxHashMap::default();
    for s in subsets {
        let ps = subrows(&post_sub.view(), &s);
        let qs = subrows(&prior_sub.view(), &s);
        let (hp, hq) = wkv_local_entropies_subset(&ps.view(), &qs.view(), k, p)?;
        src_post.insert(s.clone(), hp);
        src_prior.insert(s, hq);
    }

    let lattice = build_single_lattice(num_inputs)?;
    let tot_post: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &src_post))
        .collect();
    let tot_prior: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &src_prior))
        .collect();

    let pi_post = mobius_inversion_vec(&lattice, &tot_post);
    let pi_prior = mobius_inversion_vec(&lattice, &tot_prior);
    let n_samples = posterior_data.ncols();

    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for ((atom, pr), po) in lattice
        .atoms
        .into_iter()
        .zip(pi_prior.into_iter())
        .zip(pi_post.into_iter())
    {
        let diff: Vec<f64> = pr.into_iter().zip(po.into_iter()).map(|(a, b)| a - b).collect();
        let mean = diff.iter().sum::<f64>() / (n_samples as f64);
        let arr = Array2::from_shape_vec((1, n_samples), diff).map_err(|e| e.to_string())?;
        ptw.push((atom.clone(), arr));
        avg.push((atom, mean));
    }
    Ok((ptw, avg))
}

/// NEW: I_dep Partial Information Decomposition for KNN.
#[allow(clippy::too_many_arguments)]
pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    algorithm: usize,
    p: f64,
    n_bins: Option<usize>,
    seed: u64,
) -> Result<IDepResult, String> {
    if n_bins.is_some_and(|n| n < 2) {
        return Err("n_bins must be at least 2.".into());
    }
    let n0 = input_0.len();
    let n1 = input_1.len();
    let nt = target.len();
    let n_samples = data.ncols();

    let mut x01 = Vec::with_capacity(n0 + n1);
    x01.extend_from_slice(input_0);
    x01.extend_from_slice(input_1);

    let mi_x0_y = mutual_information(input_0, target, k, data, algorithm, p)?.1;
    let mi_x1_y = mutual_information(input_1, target, k, data, algorithm, p)?.1;
    let mi_x01_y = mutual_information(&x01, target, k, data, algorithm, p)?.1;

    let edge_b = mi_x0_y;

    // Edge i: sample X1' ~ P(X1 | Y) via KNN conditional resampling in Y-space
    let sub_y = subrows(data, target);
    let tree_y = KdTree::from_cols(&sub_y.view());
    let k_res = k.max(5).min(n_samples - 1);
    let (_, nb_y) = tree_y.query_batch_knn(&sub_y.view(), k_res + 1, p);

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_repeats = 3usize;
    let mut mi_q_0y_1y_sum = 0.0;
    let local_x01: Vec<usize> = (0..n0 + n1).collect();
    let local_t: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();

    for _ in 0..n_repeats {
        let mut resampled = Array2::<f64>::zeros((n0 + n1 + nt, n_samples));
        for t in 0..n_samples {
            for r in 0..n0 {
                resampled[[r, t]] = data[[input_0[r], t]];
            }
            let nb_slot = rng.random_range(1..=k_res);
            let donor = nb_y[[t, nb_slot]];
            for r in 0..n1 {
                resampled[[n0 + r, t]] = data[[input_1[r], donor]];
            }
            for r in 0..nt {
                resampled[[n0 + n1 + r, t]] = data[[target[r], t]];
            }
        }
        mi_q_0y_1y_sum +=
            mutual_information(&local_x01, &local_t, k, &resampled.view(), algorithm, p)?.1;
    }
    let mi_q_0y_1y = mi_q_0y_1y_sum / (n_repeats as f64);
    let edge_i = mi_q_0y_1y - mi_x1_y;

    // Edge k: I_{Q_pair}(X0, X1; Y) = I(X0, X1; Y) - I_C^(3)(macro X0, macro X1, macro Y)
    let mut all_vars = Vec::with_capacity(n0 + n1 + nt);
    all_vars.extend_from_slice(input_0);
    all_vars.extend_from_slice(input_1);
    all_vars.extend_from_slice(target);
    let sub_all = subrows(data, &all_vars);
    let bins = n_bins.unwrap_or_else(|| {
        ((n_samples as f64 / 30.0).powf(1.0 / (all_vars.len() as f64)).floor() as usize).clamp(3, 6)
    });
    let q_arr = quantile_discretize(&sub_all.view(), bins);
    let q_dist = discrete::construct_joint_distribution(&q_arr.view());

    // Collapse to 3 macro variables and compute discrete I_C^(3)
    let loc0: Vec<usize> = (0..n0).collect();
    let loc1: Vec<usize> = (n0..n0 + n1).collect();
    let loct: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();

    let mut map0: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut map1: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut mapt: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut macro_map: FxHashMap<Vec<i64>, f64> = FxHashMap::default();
    for (s, &prob) in q_dist.states.iter().zip(q_dist.probs.iter()) {
        let s0 = discrete::reduce_state(s, &loc0);
        let id0 = {
            let nxt = map0.len() as i64;
            *map0.entry(s0).or_insert(nxt)
        };
        let s1 = discrete::reduce_state(s, &loc1);
        let id1 = {
            let nxt = map1.len() as i64;
            *map1.entry(s1).or_insert(nxt)
        };
        let st = discrete::reduce_state(s, &loct);
        let idt = {
            let nxt = mapt.len() as i64;
            *mapt.entry(st).or_insert(nxt)
        };
        *macro_map.entry(vec![id0, id1, idt]).or_insert(0.0) += prob;
    }
    let p3 = discrete::DiscreteDist::from_map(macro_map);
    let mi_disc_p = discrete::mutual_information(&[0, 1], &[2], &p3).1;
    let q_pair =
        discrete::constrained_maximum_entropy_distributions(&p3, None, Some(2), 10_000, 1e-8)?;
    let mi_disc_qpair = discrete::mutual_information(&[0, 1], &[2], &q_pair).1;

    let ic3_est = if mi_disc_p > 1e-9 && mi_x01_y > 0.0 {
        let frac = ((mi_disc_p - mi_disc_qpair) / mi_disc_p).clamp(0.0, 1.0);
        frac * mi_x01_y
    } else {
        0.0
    };
    let mi_q_pair = mi_x01_y - ic3_est;
    let edge_k = mi_q_pair - mi_x1_y;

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
// NEW: Alpha-Synergy Decomposition for KNN
// =========================================================================

pub fn alpha_synergistic_entropy(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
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
    let n_samples = data.ncols();
    let (h_whole, avg_whole) = differential_entropy(data, k, Some(&idxs_), p, 0.0, 0);
    if alpha == n {
        return Ok((h_whole, avg_whole));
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
        let (h_comp, _) = differential_entropy(data, k, Some(&comp_idxs), p, 0.0, 0);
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
    k: usize,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    let n_samples = data.ncols();
    let mut spectra = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0; n_samples];
    let mut avg_spec = Vec::with_capacity(n);

    for alpha in 1..=n {
        let (syn_a, _) = alpha_synergistic_entropy(
            data,
            k,
            Some(&idxs_),
            alpha,
            num_samples,
            definition,
            p,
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

fn spectra_from_source_map(
    n: usize,
    n_samples: usize,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let full: Vec<usize> = (0..n).collect();
    if num_samples == Some(0) {
        return Err("num_samples must be positive".into());
    }
    let h_whole = &sources[&full];
    let mut spectra = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0; n_samples];
    let mut avg_spec = Vec::with_capacity(n);

    for alpha in 1..=n {
        let syn_a = if alpha == n {
            h_whole.clone()
        } else {
            let subsets: Vec<Vec<usize>> = match num_samples {
                None => combinations(&full, alpha),
                Some(ns) => {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(alpha as u64));
                    let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
                    for _ in 0..ns {
                        let mut pool = full.clone();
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
                let comp: Vec<usize> = (0..n).filter(|i| !src_set.contains(i)).collect();
                let h_comp = &sources[&comp];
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
            agg
        };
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

#[allow(clippy::too_many_arguments)]
pub fn partial_kullback_leibler_spectra(
    posterior_data: &ArrayView2<f64>,
    prior_data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    if posterior_data.nrows() != prior_data.nrows() {
        return Err("Posterior and prior data must have the same number of variables.".into());
    }
    let idxs_ = resolve_idxs(idxs, posterior_data.nrows());
    let n = idxs_.len();
    let n_samples = posterior_data.ncols();
    let post_sub = subrows(posterior_data, &idxs_);
    let prior_sub = subrows(prior_data, &idxs_);

    let local_all: Vec<usize> = (0..n).collect();
    let mut src_post = FxHashMap::default();
    let mut src_prior = FxHashMap::default();
    for s in powerset_nonempty(&local_all) {
        let ps = subrows(&post_sub.view(), &s);
        let qs = subrows(&prior_sub.view(), &s);
        let (hp, hq) = wkv_local_entropies_subset(&ps.view(), &qs.view(), k, p)?;
        src_post.insert(s.clone(), hp);
        src_prior.insert(s, hq);
    }

    let (pr_s, pr_a) =
        spectra_from_source_map(n, n_samples, &src_prior, num_samples, definition, seed)?;
    let (po_s, po_a) =
        spectra_from_source_map(n, n_samples, &src_post, num_samples, definition, seed)?;
    let diff_s = pr_s - po_s;
    let diff_a: Vec<f64> = pr_a.iter().zip(po_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
}

pub fn partial_total_correlation_spectra(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    let n_samples = data.ncols();
    let (post_s, post_a) =
        partial_entropy_spectra(data, k, Some(&idxs_), num_samples, definition, p, seed)?;

    // Independent product-of-marginals prior: h_prior(S) = sum_{i in S} h(x_i)
    let marg_1d: Vec<Array2<f64>> = idxs_
        .iter()
        .map(|&idx| differential_entropy(data, k, Some(&[idx]), p, 0.0, 0).0)
        .collect();
    let full: Vec<usize> = (0..n).collect();
    let mut prior_sources = FxHashMap::default();
    for s in powerset_nonempty(&full) {
        let mut h = Array2::<f64>::zeros((1, n_samples));
        for &i in &s {
            h += &marg_1d[i];
        }
        prior_sources.insert(s, h);
    }
    let (pr_s, pr_a) =
        spectra_from_source_map(n, n_samples, &prior_sources, num_samples, definition, seed)?;
    let diff_s = pr_s - post_s;
    let diff_a: Vec<f64> = pr_a.iter().zip(post_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
}

#[allow(clippy::too_many_arguments)]
pub fn partial_information_spectra(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    num_samples: Option<usize>,
    definition: &str,
    p: f64,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let n = inputs.len();
    let n_samples = data.ncols();
    let (uncond_s, _) =
        partial_entropy_spectra(data, k, Some(inputs), num_samples, definition, p, seed)?;

    let mut joint = Vec::with_capacity(n + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let (h_joint, _) = differential_entropy(data, k, Some(&joint), p, 0.0, 0);
    let (h_target, _) = differential_entropy(data, k, Some(target), p, 0.0, 0);

    let full: Vec<usize> = (0..n).collect();
    let mut cond_s = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0; n_samples];

    for alpha in 1..=n {
        let agg = if alpha == n {
            &h_joint - &h_target
        } else {
            let subsets: Vec<Vec<usize>> = match num_samples {
                None => combinations(&full, alpha),
                Some(ns) => {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(alpha as u64));
                    let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
                    for _ in 0..ns {
                        let mut pool = full.clone();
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
                let (h_comp_y, _) = differential_entropy(data, k, Some(&comp_y), p, 0.0, 0);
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
    }

    let ptw = uncond_s - cond_s;
    let avg: Vec<f64> = (0..n)
        .map(|i| ptw.row(i).iter().sum::<f64>() / (n_samples as f64))
        .collect();
    Ok((ptw, avg))
}

// =========================================================================
// Temporal: Sample Entropy, Cross Sample Entropy + NEW KSG Information Rates
// =========================================================================

/// Subtract the common offset before summing, then scale before squaring.
/// A constant row represents the same standardized template at every time.
fn standardize_templates(series: &mut [f64]) {
    let origin = series[0];
    let scale = series.iter().map(|&v| (v - origin).abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        series.fill(0.0);
        return;
    }
    for v in series.iter_mut() {
        *v = if scale.is_finite() {
            (*v - origin) / scale
        } else {
            // Opposite signs can make the range exceed the largest float.
            *v / f64::MAX
        };
    }
    let n = series.len() as f64;
    let mean = series.iter().sum::<f64>() / n;
    let std = (series.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
    for v in series {
        *v = (*v - mean) / std;
    }
}

pub fn sample_entropy(
    idx: usize,
    data: &ArrayView2<f64>,
    m: usize,
    r: f64,
    normalize_r: bool,
    norm: f64,
) -> f64 {
    let total = data.ncols();
    if total <= m {
        return f64::INFINITY;
    }
    let n = total - m;
    let mut series = data.row(idx).to_vec();
    if normalize_r && r > 0.0 {
        standardize_templates(&mut series);
    }

    let mut embed_small = Vec::with_capacity(n * m);
    for i in 0..n {
        embed_small.extend_from_slice(&series[i..i + m]);
    }
    let mut embed_big = Vec::with_capacity(n * (m + 1));
    for i in 0..n {
        embed_big.extend_from_slice(&series[i..i + m + 1]);
    }

    let tree_small = KdTree::from_row_major(embed_small.clone(), n, m);
    let tree_big = KdTree::from_row_major(embed_big.clone(), n, m + 1);

    let counts_small = tree_small.count_neighbors_from_rows(&embed_small, n, r, norm) - (n as u64);
    let counts_big = tree_big.count_neighbors_from_rows(&embed_big, n, r, norm) - (n as u64);

    if counts_big == 0 || counts_small == 0 {
        f64::INFINITY
    } else {
        (-((counts_big as f64) / (counts_small as f64)).ln()).max(0.0)
    }
}

pub fn cross_sample_entropy(
    idx_x: usize,
    idx_y: usize,
    data: &ArrayView2<f64>,
    m: usize,
    r: f64,
    norm: f64,
) -> f64 {
    let total = data.ncols();
    if total <= m {
        return f64::INFINITY;
    }
    let n = total - m;

    let mut sx = data.row(idx_x).to_vec();
    let mut sy = data.row(idx_y).to_vec();
    standardize_templates(&mut sx);
    standardize_templates(&mut sy);

    let mut ex_small = Vec::with_capacity(n * m);
    let mut ey_small = Vec::with_capacity(n * m);
    let mut ex_big = Vec::with_capacity(n * (m + 1));
    let mut ey_big = Vec::with_capacity(n * (m + 1));

    for i in 0..n {
        ex_small.extend_from_slice(&sx[i..i + m]);
        ey_small.extend_from_slice(&sy[i..i + m]);
        ex_big.extend_from_slice(&sx[i..i + m + 1]);
        ey_big.extend_from_slice(&sy[i..i + m + 1]);
    }

    let tree_y_small = KdTree::from_row_major(ey_small, n, m);
    let tree_y_big = KdTree::from_row_major(ey_big, n, m + 1);

    let b = tree_y_small.count_neighbors_from_rows(&ex_small, n, r, norm);
    let a = tree_y_big.count_neighbors_from_rows(&ex_big, n, r, norm);

    if a == 0 || b == 0 {
        f64::INFINITY
    } else {
        (-((a as f64) / (b as f64)).ln()).max(0.0)
    }
}

/// Build delay-embedded matrix of shape `((1 + lag) * len(idxs), T - lag)`:
/// rows `0..d` = present `X_t`, rows `d..d*(1+lag)` = past `(X_{t-1}, ..., X_{t-lag})`.
fn delay_embed(idxs: &[usize], data: &ArrayView2<f64>, lag: usize) -> Result<Array2<f64>, String> {
    let total = data.ncols();
    if lag == 0 || lag >= total.saturating_sub(1) {
        return Err("lag must be >= 1 and < n_samples - 1".into());
    }
    let d = idxs.len();
    let n = total - lag;
    let mut out = Array2::<f64>::zeros((d * (1 + lag), n));
    for t in 0..n {
        let cur = t + lag;
        for (i, &ch) in idxs.iter().enumerate() {
            out[[i, t]] = data[[ch, cur]];
            for l in 1..=lag {
                out[[l * d + i, t]] = data[[ch, cur - l]];
            }
        }
    }
    Ok(out)
}

/// NEW: KSG Differential Entropy Rate h_rate(X) = H(X_t | X_{t-1}, ..., X_{t-lag}).
pub fn differential_entropy_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    let emb = delay_embed(idxs, data, lag)?;
    if k == 0 || k >= emb.ncols() {
        return Err("Require 1 <= k < n_samples - lag".into());
    }
    let d = idxs.len();
    let present: Vec<usize> = (0..d).collect();
    let past: Vec<usize> = (d..d * (1 + lag)).collect();
    Ok(conditional_entropy(&present, &past, k, &emb.view(), p))
}

/// NEW: KSG Mutual Information Rate I_rate(X; Y) = h_rate(X) + h_rate(Y) - h_rate(X, Y).
pub fn mutual_information_rate(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    let (hx_p, hx_a) = differential_entropy_rate(idxs_x, data, k, lag, p)?;
    let (hy_p, hy_a) = differential_entropy_rate(idxs_y, data, k, lag, p)?;
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    let (hxy_p, hxy_a) = differential_entropy_rate(&joint, data, k, lag, p)?;
    Ok((hx_p + hy_p - hxy_p, hx_a + hy_a - hxy_a))
}

/// NEW: KSG Total Correlation Rate TC_rate(X) = sum_i h_rate(X_i) - h_rate(X).
pub fn total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    let (h_all_p, h_all_a) = differential_entropy_rate(idxs, data, k, lag, p)?;
    let mut sum_p = Array2::<f64>::zeros(h_all_p.raw_dim());
    let mut sum_a = 0.0;
    for &i in idxs {
        let (hi_p, hi_a) = differential_entropy_rate(&[i], data, k, lag, p)?;
        sum_p += &hi_p;
        sum_a += hi_a;
    }
    Ok((sum_p - h_all_p, sum_a - h_all_a))
}

fn delta_k_rate(
    order_k: i64,
    idxs: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    let n = idxs.len();
    if n < 2 {
        let emb = delay_embed(idxs, data, lag)?;
        return Ok((Array2::zeros((1, emb.ncols())), 0.0));
    }
    let mut marg_p = Vec::with_capacity(n);
    let mut marg_a = Vec::with_capacity(n);
    for &i in idxs {
        let (hp, ha) = differential_entropy_rate(&[i], data, k, lag, p)?;
        marg_p.push(hp);
        marg_a.push(ha);
    }
    let mut sum_marg_p = Array2::<f64>::zeros(marg_p[0].raw_dim());
    let mut sum_marg_a = 0.0;
    for i in 0..n {
        sum_marg_p += &marg_p[i];
        sum_marg_a += marg_a[i];
    }

    let (h_whole_p, h_whole_a) = differential_entropy_rate(idxs, data, k, lag, p)?;
    let tc_whole_p = &sum_marg_p - &h_whole_p;
    let tc_whole_a = sum_marg_a - h_whole_a;

    let coeff = (n as i64 - order_k) as f64;
    let mut ptw = tc_whole_p * coeff;
    let mut avg = tc_whole_a * coeff;

    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs[j]).collect();
        let (hr_p, hr_a) = differential_entropy_rate(&rem, data, k, lag, p)?;
        let tc_r_p = &sum_marg_p - &marg_p[i] - &hr_p;
        let tc_r_a = (sum_marg_a - marg_a[i]) - hr_a;
        ptw -= &tc_r_p;
        avg -= tc_r_a;
    }
    Ok((ptw, avg))
}

pub fn dual_total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    delta_k_rate(1, idxs, data, k, lag, p)
}

pub fn s_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    delta_k_rate(0, idxs, data, k, lag, p)
}

pub fn o_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    k: usize,
    lag: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    let (ptw, avg) = delta_k_rate(2, idxs, data, k, lag, p)?;
    Ok((-ptw, -avg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_knn_matches_upstream_reference_values() {
        let n = 100;
        let mut data = Array2::<f64>::zeros((3, n));
        for i in 0..n {
            data[[0, i]] = i as f64;
            data[[1, i]] = (n - 1 - i) as f64;
            data[[2, i]] = (i % 2) as f64;
        }

        let h1 = differential_entropy(&data.view(), 1, Some(&[0]), f64::INFINITY, 0.0, 0).1;
        assert!((h1 - 5.870524698081722).abs() < 1e-6);

        let h4 = differential_entropy(&data.view(), 4, Some(&[0]), f64::INFINITY, 0.0, 0).1;
        assert!((h4 - 4.752310791249405).abs() < 1e-6);

        let mi1 = mutual_information_1(&[0], &[1], 1, &data.view(), f64::INFINITY).1;
        assert!((mi1 - 5.177377517639623).abs() < 1e-6);

        let mi2 = mutual_information_2(&[0], &[1], 1, &data.view(), f64::INFINITY).1;
        assert!((mi2 - 2.2173775176396227).abs() < 1e-6);

        let cmi = conditional_mutual_information(&[0], &[1], &[2], 1, &data.view(), f64::INFINITY).1;
        assert!((cmi - 4.479205338329424).abs() < 1e-6);

        let tc = total_correlation_1(&data.view(), 1, None).1;
        assert!((tc - 5.875549696949821).abs() < 1e-6);

        let dtc = dual_total_correlation(&data.view(), 1, None).1;
        assert!((dtc - 5.1773775176396235).abs() < 1e-6);

        let o = o_information(&data.view(), 1, None).1;
        assert!((o - 0.6981721793101983).abs() < 1e-6);

        let s = s_information(&data.view(), 1, None).1;
        assert!((s - 11.052927214589442).abs() < 1e-6);

        // Co-information for m=3 MUST equal O-information identically!
        let co3 = co_information(&data.view(), 1, None, f64::INFINITY).1;
        assert!((co3 - o).abs() < 1e-12);

        // Co-information for m=2 MUST equal KSG-1 MI identically!
        let co2 = co_information(&data.view(), 1, Some(&[0, 1]), f64::INFINITY).1;
        assert!((co2 - mi1).abs() < 1e-12);
    }
}
