use crate::core_math::{
    LOG_2, combinations, digamma, is_identity_idxs, powerset_nonempty, quantile_discretize,
    subrows, tse_subsets,
};
use crate::discrete::{self, IDepResult};
use crate::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use crate::kdtree::{KdTree, lp_distance};
use crate::lattices::{
    Atom, HminSource, atom_row, build_product_lattice, build_single_lattice, hmin_atoms, ipm_atoms,
    mobius_inversion_scalar,
};
use crate::spectra::Spectrum;
use ndarray::{Array2, ArrayView2};
use rand::seq::{IndexedRandom, IteratorRandom, SliceRandom};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::FxHashMap;

mod templates;
#[cfg(feature = "gpu")]
pub(crate) use templates::max_gap;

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

const BAD_RADII: &str = "Continuous KNN estimates require positive finite k-th neighbor radii";

pub(crate) fn require_finite(value: f64) -> Result<(), String> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(BAD_RADII.into())
    }
}

// KSG needs a positive *joint* radius even though its final expression
// contains only counts. Keep individual failures visible in the raw
// pointwise API and propagate them through checked estimators.
fn finish_ksg(mut local: Array2<f64>, radii: ndarray::ArrayView1<f64>) -> (Array2<f64>, f64) {
    let mut sum = 0.0;
    for (v, &r) in local.iter_mut().zip(radii) {
        if r <= 0.0 || !r.is_finite() {
            *v = f64::NAN;
        }
        sum += *v;
    }
    (local, sum / radii.len() as f64)
}

fn checked_estimate(result: (Array2<f64>, f64)) -> Result<(Array2<f64>, f64), String> {
    require_finite(result.1)?;
    Ok(result)
}

#[cfg(feature = "python")]
pub(crate) fn differential_entropy_checked_all(
    data: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    check_parameters(data.ncols(), k, p)?;
    if data.nrows() == 0 {
        return Err("KNN requires finite data with at least one variable".into());
    }
    let tree = KdTree::from_cols(data);
    if !tree.all_finite() {
        return Err("KNN requires finite data with at least one variable".into());
    }
    let n = data.ncols();
    let d = data.nrows() as f64;
    let log_volume = log_ball_volume(d, p);
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);
    let dists = tree.kth_distances_in_tree_order(&tree, k + 1, p);
    let orig = tree.orig_indices();

    let shift = -psi_k + psi_n + log_volume;
    let mut ptw_vec = vec![0.0_f64; n];
    let mut sum = 0.0_f64;
    if n >= 8192 {
        use rayon::prelude::*;
        let vals: Vec<f64> = dists.par_iter().map(|&r| shift + d * r.ln()).collect();
        for (&idx, &val) in orig.iter().zip(&vals) {
            ptw_vec[idx] = val;
            sum += val;
        }
    } else {
        for (&idx, &r) in orig.iter().zip(&dists) {
            let val = shift + d * r.ln();
            ptw_vec[idx] = val;
            sum += val;
        }
    }
    let avg = sum / (n as f64);
    if !avg.is_finite() {
        return Err("Entropy requires positive finite k-th neighbor radii".into());
    }
    let ptw = Array2::from_shape_vec((1, n), ptw_vec).expect("1 x n shape");
    Ok((ptw, avg))
}

pub fn differential_entropy(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
    p: f64,
    noise_level: f64,
    seed: u64,
) -> (Array2<f64>, f64) {
    let n = data.ncols();
    let d_len = match idxs {
        Some(s) => s.len(),
        None => data.nrows(),
    };
    if d_len == 0 {
        return (Array2::zeros((1, n)), 0.0);
    }
    let d = d_len as f64;
    let log_volume = log_ball_volume(d, p);
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let use_view = noise_level <= 0.0
        && match idxs {
            None => true,
            Some(s) => is_identity_idxs(s, data.nrows()),
        };

    let tree = if use_view {
        KdTree::from_cols(data)
    } else {
        let idxs_ = resolve_idxs(idxs, data.nrows());
        let mut sub = subrows(data, &idxs_);
        if noise_level > 0.0 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for v in sub.iter_mut() {
                *v += box_muller_normal(&mut rng) * noise_level;
            }
        }
        KdTree::from_cols(&sub.view())
    };
    let dists = tree.kth_distances_in_tree_order(&tree, k + 1, p);
    let orig = tree.orig_indices();

    let shift = -psi_k + psi_n + log_volume;
    let mut ptw_vec = vec![0.0_f64; n];
    let mut sum = 0.0_f64;
    if n >= 8192 {
        use rayon::prelude::*;
        let vals: Vec<f64> = dists.par_iter().map(|&r| shift + d * r.ln()).collect();
        for (&idx, &val) in orig.iter().zip(&vals) {
            ptw_vec[idx] = val;
            sum += val;
        }
    } else {
        for (&idx, &r) in orig.iter().zip(&dists) {
            let val = shift + d * r.ln();
            ptw_vec[idx] = val;
            sum += val;
        }
    }
    let ptw = Array2::from_shape_vec((1, n), ptw_vec).expect("1 x n shape");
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
    if idxs_x.is_empty() {
        return (Array2::zeros((1, n)), 0.0);
    }
    if idxs_y.is_empty() {
        return differential_entropy(data, k, Some(idxs_x), p, 0.0, 0);
    }
    let d_x = idxs_x.len() as f64;
    let log_volume = log_ball_volume(d_x, p);
    let psi_k = digamma(k as f64);

    let mut idxs_xy = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    let sub_xy = subrows(data, &idxs_xy);
    let tree_xy = KdTree::from_cols(&sub_xy.view());
    let eps = tree_xy.kth_product_distances(k + 1, p, idxs_x.len(), idxs_xy.len());

    let sub_y = subrows(data, idxs_y);
    let counts_y = KdTree::marginal_counts(&sub_y.view(), &eps, true, p);

    let mut ptw = Array2::<f64>::zeros((1, n));
    let mut sum = 0.0;
    for i in 0..n {
        let val = digamma((counts_y[i] + 1) as f64) - psi_k + log_volume + d_x * eps[i].ln();
        ptw[[0, i]] = val;
        sum += val;
    }
    (ptw, sum / (n as f64))
}

pub(crate) fn check_parameters(n: usize, k: usize, p: f64) -> Result<(), String> {
    if k == 0 || k >= n || p.is_nan() || p < 1.0 {
        return Err("Require 1 <= k < n_samples and p >= 1".into());
    }
    Ok(())
}

/// Rust and Python callers, including the lag estimators, use the same
/// metric, sample size and group restrictions before building any tree.
pub(crate) fn check_query(
    data: &ArrayView2<f64>,
    k: usize,
    p: f64,
    groups: &[&[usize]],
) -> Result<(), String> {
    check_parameters(data.ncols(), k, p)?;
    if data.nrows() == 0 || data.iter().any(|x| !x.is_finite()) {
        return Err("KNN requires finite data with at least one variable".into());
    }
    let mut seen = vec![false; data.nrows()];
    for group in groups {
        for &i in *group {
            if i >= data.nrows() || seen[i] {
                return Err("Select distinct, in-range variables".into());
            }
            seen[i] = true;
        }
    }
    Ok(())
}

pub fn mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    algorithm: usize,
    p: f64,
) -> Result<(Array2<f64>, f64), String> {
    check_query(data, k, p, &[idxs_x, idxs_y])?;
    match algorithm {
        1 => checked_estimate(mutual_information_1(idxs_x, idxs_y, k, data, p)),
        2 => checked_estimate(mutual_information_2(idxs_x, idxs_y, k, data, p)),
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
    if idxs_x.is_empty() || idxs_y.is_empty() {
        return (Array2::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let mut idxs_xy = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    // Note: matches upstream knn/shannon.py line 186 (joint query uses Chebyshev p=inf by default)
    let tree_xy = if is_identity_idxs(&idxs_xy, data.nrows()) {
        KdTree::from_cols(data)
    } else {
        let sub_xy = subrows(data, &idxs_xy);
        KdTree::from_cols(&sub_xy.view())
    };
    let eps = tree_xy.kth_product_distances(k + 1, p, idxs_x.len(), idxs_xy.len());

    let count_group = |idxs: &[usize]| -> Vec<usize> {
        if idxs.len() == 1 {
            KdTree::marginal_counts_1d(data.row(idxs[0]), &eps, true)
        } else {
            let sub = subrows(data, idxs);
            KdTree::marginal_counts(&sub.view(), &eps, true, p)
        }
    };
    let (counts_x, counts_y) = rayon::join(|| count_group(idxs_x), || count_group(idxs_y));

    let base = psi_k + psi_n;
    let vals: Vec<f64> = if n >= 4096 {
        (0..n)
            .into_par_iter()
            .map(|i| base - digamma((counts_x[i] + 1) as f64) - digamma((counts_y[i] + 1) as f64))
            .collect()
    } else {
        (0..n)
            .map(|i| base - digamma((counts_x[i] + 1) as f64) - digamma((counts_y[i] + 1) as f64))
            .collect()
    };
    let ptw = Array2::from_shape_vec((1, n), vals).expect("1 x n shape");
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
}

pub fn mutual_information_2(
    idxs_x: &[usize],
    idxs_y: &[usize],
    k: usize,
    data: &ArrayView2<f64>,
    p: f64,
) -> (Array2<f64>, f64) {
    let n = data.ncols();
    if idxs_x.is_empty() || idxs_y.is_empty() {
        return (Array2::zeros((1, n)), 0.0);
    }
    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let mut idxs_xy = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    let sub_xy = subrows(data, &idxs_xy);
    let tree_xy = KdTree::from_cols(&sub_xy.view());
    let (distances, indices) =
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
        let counts = KdTree::marginal_counts(&sub.view(), &eps, false, p);
        for i in 0..n {
            ptw[[0, i]] -= digamma(counts[i] as f64);
        }
    }
    finish_ksg(ptw, distances.column(k))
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
    if idxs_x.is_empty() || idxs_y.is_empty() {
        return (Array2::zeros((1, n)), 0.0);
    }
    if idxs_z.is_empty() {
        return mutual_information_1(idxs_x, idxs_y, k, data, p);
    }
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
    let eps =
        tree_joint.kth_product_distances(k + 1, p, idxs_x.len(), idxs_x.len() + idxs_y.len());

    let mut ptw = Array2::<f64>::from_elem((1, n), psi_k);
    for (ci, idxs) in [idxs_z, idxs_xz.as_slice(), idxs_yz.as_slice()]
        .iter()
        .enumerate()
    {
        let sub = subrows(data, idxs);
        let counts = KdTree::product_counts(&sub.view(), &eps, p, idxs.len() - idxs_z.len());
        for i in 0..n {
            let psi_c = digamma((counts[i] + 1) as f64);
            if ci == 0 {
                ptw[[0, i]] += psi_c;
            } else {
                ptw[[0, i]] -= psi_c;
            }
        }
    }
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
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

    let (tree_p, tree_q) = rayon::join(
        || KdTree::from_cols(posterior_data),
        || KdTree::from_cols(prior_data),
    );
    if !tree_p.all_finite() || !tree_q.all_finite() {
        return Err("KNN divergence requires finite data.".into());
    }

    let dists_within = tree_p.kth_distances_in_tree_order(&tree_p, k + 1, p);
    let dists_between = tree_q.kth_distances_in_tree_order(&tree_p, k, p);
    let orig = tree_p.orig_indices();

    let log_ratio_nm = ((m as f64) / ((n - 1) as f64)).ln();
    let mut ptw = vec![0.0_f64; n];
    let mut sum = 0.0_f64;
    if n >= 8192 {
        use rayon::prelude::*;
        let vals: Result<Vec<f64>, String> = dists_within
            .par_iter()
            .zip(&dists_between)
            .map(|(&rho, &nu)| {
                check_wkv_radii(rho, nu)?;
                Ok(d * (nu.ln() - rho.ln()) + log_ratio_nm)
            })
            .collect();
        let vals = vals?;
        for (&idx, &val) in orig.iter().zip(&vals) {
            ptw[idx] = val;
            sum += val;
        }
    } else {
        for i in 0..n {
            let rho = dists_within[i];
            let nu = dists_between[i];
            check_wkv_radii(rho, nu)?;
            let val = d * (nu.ln() - rho.ln()) + log_ratio_nm;
            ptw[orig[i]] = val;
            sum += val;
        }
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
    check_query(data, k, f64::INFINITY, &[idxs.unwrap_or_default()])?;
    match algorithm {
        1 => checked_estimate(total_correlation_1(data, k, idxs)),
        2 => checked_estimate(total_correlation_2(data, k, idxs)),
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

    let tree_all = if is_identity_idxs(&idxs_, data.nrows()) {
        KdTree::from_cols(data)
    } else {
        let sub_all = subrows(data, &idxs_);
        KdTree::from_cols(&sub_all.view())
    };
    let eps = tree_all.kth_distances(&tree_all, k + 1, f64::INFINITY);

    let all_counts: Vec<Vec<usize>> = idxs_
        .par_iter()
        .map(|&idx| KdTree::marginal_counts_1d(data.row(idx), &eps, true))
        .collect();
    let base = psi_k + ((m - 1) as f64) * psi_n;
    let vals: Vec<f64> = if n >= 4096 {
        (0..n)
            .into_par_iter()
            .map(|i| {
                let mut v = base;
                for counts in &all_counts {
                    v -= digamma((counts[i] + 1) as f64);
                }
                v
            })
            .collect()
    } else {
        (0..n)
            .map(|i| {
                let mut v = base;
                for counts in &all_counts {
                    v -= digamma((counts[i] + 1) as f64);
                }
                v
            })
            .collect()
    };
    let ptw = Array2::from_shape_vec((1, n), vals).expect("1 x n shape");
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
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

    let (distances, indices) = if is_identity_idxs(&idxs_, data.nrows()) {
        let tree_all = KdTree::from_cols(data);
        tree_all.query_batch_knn(data, k + 1, f64::INFINITY)
    } else {
        let sub_all = subrows(data, &idxs_);
        let tree_all = KdTree::from_cols(&sub_all.view());
        tree_all.query_batch_knn(&sub_all.view(), k + 1, f64::INFINITY)
    };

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
        let counts = KdTree::marginal_counts(&sub.view(), &eps, false, f64::INFINITY);
        for i in 0..n {
            ptw[[0, i]] -= digamma(counts[i] as f64);
        }
    }
    finish_ksg(ptw, distances.column(k))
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

    let tree_all = if is_identity_idxs(&idxs_, data.nrows()) {
        KdTree::from_cols(data)
    } else {
        let sub_all = subrows(data, &idxs_);
        KdTree::from_cols(&sub_all.view())
    };
    let eps = tree_all.kth_distances(&tree_all, k + 1, f64::INFINITY);

    let all_counts: Vec<Vec<usize>> = (0..m)
        .into_par_iter()
        .map(|i| {
            let rem: Vec<usize> = (0..m).filter(|&j| j != i).map(|j| idxs_[j]).collect();
            if rem.len() == 1 {
                KdTree::marginal_counts_1d(data.row(rem[0]), &eps, true)
            } else {
                let sub_rem = subrows(data, &rem);
                KdTree::marginal_counts(&sub_rem.view(), &eps, true, f64::INFINITY)
            }
        })
        .collect();
    let denom = (m - 1) as f64;
    let base = psi_k - psi_n;
    let vals: Vec<f64> = if n >= 4096 {
        (0..n)
            .into_par_iter()
            .map(|t| {
                let mut v = base;
                for counts in &all_counts {
                    v -= (digamma((counts[t] + 1) as f64) - psi_n) / denom;
                }
                v * denom
            })
            .collect()
    } else {
        (0..n)
            .map(|t| {
                let mut v = base;
                for counts in &all_counts {
                    v -= (digamma((counts[t] + 1) as f64) - psi_n) / denom;
                }
                v * denom
            })
            .collect()
    };
    let ptw = Array2::from_shape_vec((1, n), vals).expect("1 x n shape");
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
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

    let tree_all = if is_identity_idxs(&idxs_, data.nrows()) {
        KdTree::from_cols(data)
    } else {
        let sub_all = subrows(data, &idxs_);
        KdTree::from_cols(&sub_all.view())
    };
    let eps = tree_all.kth_distances(&tree_all, k + 1, f64::INFINITY);

    let mf = m as f64;
    let pairs: Vec<(Vec<usize>, Vec<usize>)> = (0..m)
        .into_par_iter()
        .map(|d| {
            rayon::join(
                || KdTree::marginal_counts_1d(data.row(idxs_[d]), &eps, true),
                || {
                    let big_idxs: Vec<usize> =
                        (0..m).filter(|&j| j != d).map(|j| idxs_[j]).collect();
                    if big_idxs.len() == 1 {
                        KdTree::marginal_counts_1d(data.row(big_idxs[0]), &eps, true)
                    } else {
                        let sub_big = subrows(data, &big_idxs);
                        KdTree::marginal_counts(&sub_big.view(), &eps, true, f64::INFINITY)
                    }
                },
            )
        })
        .collect();
    let base = psi_k - psi_n;
    let vals: Vec<f64> = if n >= 4096 {
        (0..n)
            .into_par_iter()
            .map(|t| {
                let mut v = base;
                for (counts_small, counts_big) in &pairs {
                    v -= (digamma((counts_big[t] + 1) as f64) - psi_n) / mf;
                    v -= (digamma((counts_small[t] + 1) as f64) - psi_n) / mf;
                }
                v * mf
            })
            .collect()
    } else {
        (0..n)
            .map(|t| {
                let mut v = base;
                for (counts_small, counts_big) in &pairs {
                    v -= (digamma((counts_big[t] + 1) as f64) - psi_n) / mf;
                    v -= (digamma((counts_small[t] + 1) as f64) - psi_n) / mf;
                }
                v * mf
            })
            .collect()
    };
    let ptw = Array2::from_shape_vec((1, n), vals).expect("1 x n shape");
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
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

    let tree_all = if is_identity_idxs(&idxs_, data.nrows()) {
        KdTree::from_cols(data)
    } else {
        let sub_all = subrows(data, &idxs_);
        KdTree::from_cols(&sub_all.view())
    };
    let eps = tree_all.kth_distances(&tree_all, k + 1, f64::INFINITY);

    let denom = (m - 2) as f64;
    let pairs: Vec<(Vec<usize>, Vec<usize>)> = (0..m)
        .into_par_iter()
        .map(|d| {
            rayon::join(
                || KdTree::marginal_counts_1d(data.row(idxs_[d]), &eps, true),
                || {
                    let big_idxs: Vec<usize> =
                        (0..m).filter(|&j| j != d).map(|j| idxs_[j]).collect();
                    let sub_big = subrows(data, &big_idxs);
                    KdTree::marginal_counts(&sub_big.view(), &eps, true, f64::INFINITY)
                },
            )
        })
        .collect();
    let base = psi_k - psi_n;
    let scale = 2.0 - (m as f64);
    let vals: Vec<f64> = if n >= 4096 {
        (0..n)
            .into_par_iter()
            .map(|t| {
                let mut v = base;
                for (counts_small, counts_big) in &pairs {
                    v -= (digamma((counts_big[t] + 1) as f64) - psi_n) / denom;
                    v += (digamma((counts_small[t] + 1) as f64) - psi_n) / denom;
                }
                v * scale
            })
            .collect()
    } else {
        (0..n)
            .map(|t| {
                let mut v = base;
                for (counts_small, counts_big) in &pairs {
                    v -= (digamma((counts_big[t] + 1) as f64) - psi_n) / denom;
                    v += (digamma((counts_small[t] + 1) as f64) - psi_n) / denom;
                }
                v * scale
            })
            .collect()
    };
    let ptw = Array2::from_shape_vec((1, n), vals).expect("1 x n shape");
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
}

/// NEW: Description complexity C(X) = DTC(X) / N.
pub fn description_complexity(
    data: &ArrayView2<f64>,
    k: usize,
    idxs: Option<&[usize]>,
) -> (Array2<f64>, f64) {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    if idxs_.is_empty() {
        return (Array2::zeros((1, data.ncols())), 0.0);
    }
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
    if m == 0 {
        return (Array2::zeros((1, n)), 0.0);
    }
    if m == 1 {
        return differential_entropy(data, k, Some(&idxs_), p, 0.0, 0);
    }
    // Every group here is scalar. The product of the scalar balls uses
    // the maximum distance for all p, just as in two-scalar KSG-1.
    let p = f64::INFINITY;

    let psi_k = digamma(k as f64);
    let psi_n = digamma(n as f64);

    let tree_all = if is_identity_idxs(&idxs_, data.nrows()) {
        KdTree::from_cols(data)
    } else {
        let sub_all = subrows(data, &idxs_);
        KdTree::from_cols(&sub_all.view())
    };
    let eps = tree_all.kth_distances(&tree_all, k + 1, p);

    let top_sign = if m % 2 == 0 { 1.0 } else { -1.0 };
    let mut ptw = Array2::<f64>::from_elem((1, n), top_sign * psi_k + psi_n);

    // Sum over all nonempty proper subsets xi of idxs_
    for sz in 1..m {
        let sign = if sz % 2 == 0 { 1.0 } else { -1.0 };
        for sub_idxs in combinations(&idxs_, sz) {
            let sub = subrows(data, &sub_idxs);
            let counts = KdTree::marginal_counts(&sub.view(), &eps, true, p);
            for t in 0..n {
                ptw[[0, t]] += sign * digamma((counts[t] + 1) as f64);
            }
        }
    }
    finish_ksg(ptw, ndarray::ArrayView1::from(&eps))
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
        let subsets = tse_subsets(&idxs_, sz, num_samples, &mut rng);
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
    let tc_native = total_correlation(data, k, Some(&idxs_), 1)?.1;
    discrete::calibrated_profile(n, data.ncols(), max_ord, n_bins, tc_native, |bins| {
        quantile_discretize(&subrows(data, &idxs_).view(), bins)
    })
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
    precompute_subsets(powerset_nonempty(&all_idxs), data, k, p)
}

fn precompute_subsets(
    subsets: Vec<Vec<usize>>,
    data: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> FxHashMap<Vec<usize>, Array2<f64>> {
    let mut out = FxHashMap::default();
    for s in subsets {
        let (ptw, _) = differential_entropy(data, k, Some(&s), p, 0.0, 0);
        out.insert(s, ptw);
    }
    out
}

pub(crate) fn checked_local_sources(
    data: &ArrayView2<f64>,
    k: usize,
    p: f64,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    crate::core_math::check_subset_size(data.nrows(), None)?;
    let sources = local_precompute_sources(data, k, p);
    validate_sources(sources)
}

fn validate_sources(
    sources: FxHashMap<Vec<usize>, Array2<f64>>,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    if sources.values().any(|a| a.iter().any(|v| !v.is_finite())) {
        return Err(BAD_RADII.into());
    }
    Ok(sources)
}

pub fn partial_entropy_decomposition(
    data: &ArrayView2<f64>,
    k: usize,
    inputs: Option<&[usize]>,
    p: f64,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_idxs(inputs, data.nrows());
    check_query(data, k, p, &[&idxs])?;
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    hmin_atoms(
        &idxs,
        |ids| {
            let h = differential_entropy(data, k, Some(ids), p, 0.0, 0).0;
            if h.iter().any(|v| !v.is_finite()) {
                return Err(BAD_RADII.into());
            }
            Ok(HminSource::entropy(crate::spectra::scores(h)))
        },
        atom_row,
    )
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
    if !matches!(algorithm, 1 | 2) {
        return Err("KSG algorithm must be 1 or 2".into());
    }
    if target.is_empty() {
        return Err("PID requires at least one target variable".into());
    }
    check_query(data, k, p, &[inputs, target])?;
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
    let sources = validate_sources(precompute_subsets(
        crate::core_math::pid_subsets(num_inputs, target.len()),
        &sub.view(),
        k,
        p,
    ))?;
    let sources = sources
        .into_iter()
        .map(|(k, h)| (k, crate::spectra::scores(h)))
        .collect();
    let fixed = vec![(0..target.len()).collect()];
    let (ptw, avg) = ipm_atoms(&lattice, &sources, num_inputs, |a| (a, &fixed))?;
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
    if !matches!(algorithm, 1 | 2) {
        return Err("KSG algorithm must be 1 or 2".into());
    }
    check_query(data, k, p, &[inputs, target])?;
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
    let sources = checked_local_sources(&sub.view(), k, p)?;
    let sources = sources
        .into_iter()
        .map(|(k, h)| (k, crate::spectra::scores(h)))
        .collect();
    let (ptw, avg) = ipm_atoms(&lattice, &sources, num_inputs, |a| (&a.0, &a.1))?;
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
    if post_sub.iter().any(|v| !v.is_finite()) || prior_sub.iter().any(|v| !v.is_finite()) {
        return Err("KNN divergence requires finite data.".into());
    }
    let psi_k = digamma(k as f64);
    let ln_n1 = ((n - 1) as f64).ln();
    let ln_m = (m as f64).ln();

    let tree_p = KdTree::from_cols(post_sub);
    let tree_q = KdTree::from_cols(prior_sub);
    let dists_p = tree_p.kth_distances(&tree_p, k + 1, p);
    let dists_q = tree_q.kth_distances(&tree_p, k, p);

    let mut h_p = Array2::<f64>::zeros((1, n));
    let mut h_q = Array2::<f64>::zeros((1, n));
    for i in 0..n {
        check_wkv_radii(dists_p[i], dists_q[i])?;
        h_p[[0, i]] = -psi_k + ln_n1 + log_volume + d * dists_p[i].ln();
        h_q[[0, i]] = -psi_k + ln_m + log_volume + d * dists_q[i].ln();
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
    check_query(posterior_data, k, p, &[inputs])?;
    if prior_data.iter().any(|v| !v.is_finite()) {
        return Err("KNN divergence requires finite data.".into());
    }
    hmin_atoms(
        inputs,
        |ids| {
            let x = subrows(posterior_data, ids);
            let y = subrows(prior_data, ids);
            let (post, prior) = wkv_local_entropies_subset(&x.view(), &y.view(), k, p)?;
            Ok(HminSource::paired(
                crate::spectra::scores(post),
                crate::spectra::scores(prior),
            ))
        },
        atom_row,
    )
}

/// Randomly swap nearby observations without reusing any observation.
/// Insert an unmatched observation after one of its neighbors in the
/// resulting permutation. A singleton class can only donate to itself.
pub(crate) fn permuted_neighbors(pools: &[Vec<usize>], rng: &mut impl Rng) -> Vec<usize> {
    let n = pools.len();
    let mut donors: Vec<_> = (0..n).collect();
    let mut order = donors.clone();
    order.shuffle(rng);
    for i in order {
        if donors[i] != i {
            continue;
        }
        let pool = &pools[i];
        let j = pool
            .iter()
            .filter(|&&j| donors[j] == j)
            .choose(rng)
            .or_else(|| pool.choose(rng));
        if let Some(&j) = j {
            donors.swap(i, j);
        }
    }
    donors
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
    if input_0.is_empty() || input_1.is_empty() || target.is_empty() {
        return Err("I_dep requires nonempty input and target groups".into());
    }
    check_query(data, k, p, &[input_0, input_1, target])?;
    let n_samples = data.ncols();
    let mi_x0_y = mutual_information(input_0, target, k, data, algorithm, p)?.1;
    let mi_x1_y = mutual_information(input_1, target, k, data, algorithm, p)?.1;
    let (weak, strong) = if mi_x0_y < mi_x1_y || (mi_x0_y == mi_x1_y && input_0 < input_1) {
        (input_0, input_1)
    } else {
        (input_1, input_0)
    };
    let (n0, n1, nt) = (weak.len(), strong.len(), target.len());
    let x01 = [weak, strong].concat();
    let mi_x01_y = mutual_information(&x01, target, k, data, algorithm, p)?.1;
    let other = mi_x0_y.max(mi_x1_y);
    let observed = mi_x01_y - other;
    if mi_x0_y.min(mi_x1_y) == 0.0 {
        return Ok(IDepResult {
            unq0: mi_x0_y,
            unq1: mi_x1_y,
            red: 0.0,
            syn: observed,
        });
    }

    // Estimate the conditional-product edge with a local permutation
    // of the weaker predictor. Keep the stronger source with Y, so the
    // marginal subtracted from the joint MI belongs to the same draw.
    let sub_y = subrows(data, target);
    let tree_y = KdTree::from_cols(&sub_y.view());
    let k_res = k.max(5).min(n_samples - 1);
    let (_, nb_y) = tree_y.query_batch_knn(&sub_y.view(), k_res + 1, p);
    let pools: Vec<Vec<usize>> = nb_y
        .rows()
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .copied()
                .filter(|&j| j != i)
                .take(k_res)
                .collect()
        })
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_repeats = 3usize;
    let mut edge_sum = 0.0;
    let local_x01: Vec<usize> = (0..n0 + n1).collect();
    let local_t: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();
    let all_vars = [weak, strong, target].concat();
    let sub_all = subrows(data, &all_vars);
    let mut resampled = sub_all.clone();
    for _ in 0..n_repeats {
        for (t, donor) in permuted_neighbors(&pools, &mut rng).into_iter().enumerate() {
            for r in 0..n0 {
                resampled[[r, t]] = sub_all[[r, donor]];
            }
        }
        edge_sum +=
            mutual_information(&local_x01, &local_t, k, &resampled.view(), algorithm, p)?.1 - other;
    }
    let edge_i = edge_sum / n_repeats as f64;

    // Edge k: I_{Q_pair}(X0, X1; Y) = I(X0, X1; Y) - I_C^(3)(macro X0, macro X1, macro Y)
    let bins = n_bins.unwrap_or_else(|| {
        ((n_samples as f64 / 30.0).powf(1.0 / (all_vars.len() as f64)).floor() as usize).clamp(3, 6)
    });
    let q_arr = quantile_discretize(&sub_all.view(), bins);
    let loss = discrete::binned_dependency_loss(&q_arr.view(), n0, n1, mi_x01_y)?;
    IDepResult::from_sampled_edges(mi_x0_y, mi_x1_y, observed, edge_i, loss)
}

// =========================================================================
// Alpha-synergy decomposition for KNN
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
    let selected = resolve_idxs(idxs, data.nrows());
    check_query(data, k, p, &[&selected])?;
    let ids = &selected;
    let spectrum = Spectrum::new(ids, data.ncols(), num_samples, definition, seed)?;
    spectrum.alpha(alpha, |s| {
        checked_estimate(differential_entropy(data, k, Some(s), p, 0.0, 0))
            .map(|r| crate::spectra::scores(r.0))
    })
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
    let selected = resolve_idxs(idxs, data.nrows());
    check_query(data, k, p, &[&selected])?;
    let ids = &selected;
    let spectrum = Spectrum::new(ids, data.ncols(), num_samples, definition, seed)?;
    spectrum.entropy(|s| {
        checked_estimate(differential_entropy(data, k, Some(s), p, 0.0, 0))
            .map(|r| crate::spectra::scores(r.0))
    })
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
    let ids = resolve_idxs(idxs, posterior_data.nrows());
    check_query(posterior_data, k, p, &[&ids])?;
    if prior_data.iter().any(|v| !v.is_finite()) {
        return Err("KNN divergence requires finite data.".into());
    }
    let spectrum = Spectrum::new(&ids, posterior_data.ncols(), num_samples, definition, seed)?;
    spectrum.divergence(|s| {
        let post = subrows(posterior_data, s);
        let prior = subrows(prior_data, s);
        wkv_local_entropies_subset(&post.view(), &prior.view(), k, p)
            .map(|(hp, hq)| (crate::spectra::scores(hp), crate::spectra::scores(hq)))
    })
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
    let selected = resolve_idxs(idxs, data.nrows());
    check_query(data, k, p, &[&selected])?;
    let ids = &selected;
    let spectrum = Spectrum::new(ids, data.ncols(), num_samples, definition, seed)?;
    spectrum.total_correlation(|s| {
        checked_estimate(differential_entropy(data, k, Some(s), p, 0.0, 0))
            .map(|r| crate::spectra::scores(r.0))
    })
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
    check_query(data, k, p, &[inputs, target])?;
    let ids = inputs;
    let spectrum = Spectrum::new(ids, data.ncols(), num_samples, definition, seed)?;
    spectrum.information(target, |s| {
        checked_estimate(differential_entropy(data, k, Some(s), p, 0.0, 0))
            .map(|r| crate::spectra::scores(r.0))
    })
}

// =========================================================================
// Temporal: Sample Entropy, Cross Sample Entropy + NEW KSG Information Rates
// =========================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sampen_m2_block4_avx2(
    s1: &[f64],
    s2: &[f64],
    q1: [f64; 4],
    q2: [f64; 4],
    r: f64,
) -> (u64, u64) {
    use std::arch::x86_64::*;
    debug_assert_eq!(s1.len(), s2.len());
    let len = s1.len();
    let mut j = 0usize;
    let mut cm = 0u64;
    let mut cm1 = 0u64;
    let sign_mask = _mm256_set1_pd(-0.0);
    let rv = _mm256_set1_pd(r);
    let q1_0 = _mm256_set1_pd(q1[0]);
    let q1_1 = _mm256_set1_pd(q1[1]);
    let q1_2 = _mm256_set1_pd(q1[2]);
    let q1_3 = _mm256_set1_pd(q1[3]);
    let q2_0 = _mm256_set1_pd(q2[0]);
    let q2_1 = _mm256_set1_pd(q2[1]);
    let q2_2 = _mm256_set1_pd(q2[2]);
    let q2_3 = _mm256_set1_pd(q2[3]);
    let p1 = s1.as_ptr();
    let p2 = s2.as_ptr();
    while j + 4 <= len {
        let v1 = unsafe { _mm256_loadu_pd(p1.add(j)) };
        let v2 = unsafe { _mm256_loadu_pd(p2.add(j)) };

        let b1_0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q1_0, v1)),
            rv,
        )) as u32;
        let b2_0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q2_0, v2)),
            rv,
        )) as u32;
        let b1_1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q1_1, v1)),
            rv,
        )) as u32;
        let b2_1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q2_1, v2)),
            rv,
        )) as u32;
        let b1_2 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q1_2, v1)),
            rv,
        )) as u32;
        let b2_2 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q2_2, v2)),
            rv,
        )) as u32;
        let b1_3 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q1_3, v1)),
            rv,
        )) as u32;
        let b2_3 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(
            _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q2_3, v2)),
            rv,
        )) as u32;

        let m_pack = b1_0 | (b1_1 << 4) | (b1_2 << 8) | (b1_3 << 12);
        let m1_pack = (b1_0 & b2_0)
            | ((b1_1 & b2_1) << 4)
            | ((b1_2 & b2_2) << 8)
            | ((b1_3 & b2_3) << 12);
        cm += m_pack.count_ones() as u64;
        cm1 += m1_pack.count_ones() as u64;
        j += 4;
    }
    while j < len {
        let v1 = s1[j];
        let v2 = s2[j];
        for lane in 0..4 {
            if (q1[lane] - v1).abs() <= r {
                cm += 1;
                if (q2[lane] - v2).abs() <= r {
                    cm1 += 1;
                }
            }
        }
        j += 1;
    }
    (cm, cm1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sampen_m2_avx2(
    s1: &[f64],
    s2: &[f64],
    q1: f64,
    q2: f64,
    r: f64,
) -> (u64, u64) {
    use std::arch::x86_64::*;
    debug_assert_eq!(s1.len(), s2.len());
    let len = s1.len();
    let mut i = 0usize;
    let mut cm = 0u64;
    let mut cm1 = 0u64;
    let sign_mask = _mm256_set1_pd(-0.0);
    let q1v = _mm256_set1_pd(q1);
    let q2v = _mm256_set1_pd(q2);
    let rv = _mm256_set1_pd(r);
    let p1 = s1.as_ptr();
    let p2 = s2.as_ptr();
    while i + 4 <= len {
        let v1 = unsafe { _mm256_loadu_pd(p1.add(i)) };
        let v2 = unsafe { _mm256_loadu_pd(p2.add(i)) };
        let d1 = _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q1v, v1));
        let d2 = _mm256_andnot_pd(sign_mask, _mm256_sub_pd(q2v, v2));
        let m1 = _mm256_cmp_pd::<_CMP_LE_OQ>(d1, rv);
        let m2 = _mm256_cmp_pd::<_CMP_LE_OQ>(d2, rv);
        let bits1 = _mm256_movemask_pd(m1) as u32;
        let bits2 = _mm256_movemask_pd(m2) as u32;
        cm += bits1.count_ones() as u64;
        cm1 += (bits1 & bits2).count_ones() as u64;
        i += 4;
    }
    while i < len {
        if (q1 - s1[i]).abs() <= r {
            cm += 1;
            if (q2 - s2[i]).abs() <= r {
                cm1 += 1;
            }
        }
        i += 1;
    }
    (cm, cm1)
}

fn scan_sampen_m2_scalar(s1: &[f64], s2: &[f64], q1: f64, q2: f64, r: f64) -> (u64, u64) {
    let mut cm = 0u64;
    let mut cm1 = 0u64;
    for i in 0..s1.len() {
        if (q1 - s1[i]).abs() <= r {
            cm += 1;
            if (q2 - s2[i]).abs() <= r {
                cm1 += 1;
            }
        }
    }
    (cm, cm1)
}

/// Exact sorted-1D sliding-window counter for Chebyshev (`L_inf`) Sample Entropy with `m == 2`.
/// Exploits symmetry (`j > i` halves pair count) and linear AVX2 memory streaming.
/// Returns `None` on heavily degenerate/clustered inputs so the KD-tree handles repeated leaves.
fn sample_entropy_cheb_m2_window(series: &[f64], n: usize, r: f64) -> Option<(u64, u64)> {
    if n < 256 || !r.is_finite() || r < 0.0 {
        return None;
    }
    assert!(n <= u32::MAX as usize);
    let mut order: Vec<u32> = (0..n as u32).collect();
    order.par_sort_unstable_by(|&a, &b| series[a as usize].total_cmp(&series[b as usize]));

    let mut s0 = Vec::with_capacity(n);
    let mut s1 = Vec::with_capacity(n);
    let mut s2 = Vec::with_capacity(n);
    for &idx in &order {
        let i = idx as usize;
        s0.push(series[i]);
        s1.push(series[i + 1]);
        s2.push(series[i + 2]);
    }

    // Probe average window size on 16 quantiles; fall back to KD-tree if overly dense.
    let mut probe_sum = 0usize;
    for p in 0..16 {
        let i = p * n / 16;
        let x0 = s0[i];
        let hi = i + s0[i..].partition_point(|&v| v - x0 <= r);
        probe_sum += hi - i;
    }
    if s0[0] == s0[n - 1] || probe_sum / 16 > (n / 3).max(256) {
        return None;
    }

    let use_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    const CHUNK: usize = 64;
    let n_chunks = n.div_ceil(CHUNK);
    let (half_m, half_m1) = (0..n_chunks)
        .into_par_iter()
        .map(|ci| {
            let start = ci * CHUNK;
            let end = (start + CHUNK).min(n);
            let mut hi = start + s0[start..].partition_point(|&v| v - s0[start] <= r);
            let mut cm = 0u64;
            let mut cm1 = 0u64;
            let mut i = start;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                while i + 4 <= end {
                    // `hi0` is the common right bound for all 4 rows `i..i+4` (since s0 is sorted).
                    while hi < n && s0[hi] - s0[i] <= r {
                        hi += 1;
                    }
                    let hi0 = hi;
                    // Intra-block pairs `(a, b)` with `i <= a < b < i + 4`.
                    for a in i..i + 4 {
                        for b in (a + 1)..(i + 4) {
                            if s0[b] - s0[a] <= r && (s1[a] - s1[b]).abs() <= r {
                                cm += 1;
                                if (s2[a] - s2[b]).abs() <= r {
                                    cm1 += 1;
                                }
                            }
                        }
                    }
                    // Shared window `[i + 4 .. hi0)` scanned once for all 4 rows (4x less L2 traffic).
                    let common_lo = i + 4;
                    if common_lo < hi0 {
                        let q1 = [s1[i], s1[i + 1], s1[i + 2], s1[i + 3]];
                        let q2 = [s2[i], s2[i + 1], s2[i + 2], s2[i + 3]];
                        // SAFETY: `is_x86_feature_detected!("avx2")` verified above.
                        let (dm, dm1) = unsafe {
                            scan_sampen_m2_block4_avx2(&s1[common_lo..hi0], &s2[common_lo..hi0], q1, q2, r)
                        };
                        cm += dm;
                        cm1 += dm1;
                    }
                    // Tail extensions `[hi0 .. hi_k)` for rows `i+1, i+2, i+3`.
                    let mut hi_k = hi0;
                    for a in (i + 1)..(i + 4) {
                        let xa = s0[a];
                        while hi_k < n && s0[hi_k] - xa <= r {
                            hi_k += 1;
                        }
                        let tail_lo = hi0.max(i + 4);
                        if tail_lo < hi_k {
                            // SAFETY: `is_x86_feature_detected!("avx2")` verified above.
                            let (dm, dm1) = unsafe {
                                scan_sampen_m2_avx2(&s1[tail_lo..hi_k], &s2[tail_lo..hi_k], s1[a], s2[a], r)
                            };
                            cm += dm;
                            cm1 += dm1;
                        }
                    }
                    hi = hi_k;
                    i += 4;
                }
            }
            while i < end {
                let x0 = s0[i];
                while hi < n && s0[hi] - x0 <= r {
                    hi += 1;
                }
                let lo = i + 1;
                if lo < hi {
                    let (dm, dm1) = {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            // SAFETY: `is_x86_feature_detected!("avx2")` verified above.
                            unsafe { scan_sampen_m2_avx2(&s1[lo..hi], &s2[lo..hi], s1[i], s2[i], r) }
                        } else {
                            scan_sampen_m2_scalar(&s1[lo..hi], &s2[lo..hi], s1[i], s2[i], r)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            scan_sampen_m2_scalar(&s1[lo..hi], &s2[lo..hi], s1[i], s2[i], r)
                        }
                    };
                    cm += dm;
                    cm1 += dm1;
                }
                i += 1;
            }
            (cm, cm1)
        })
        .reduce(|| (0u64, 0u64), |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1));

    Some((half_m * 2, half_m1 * 2))
}

/// Sample entropy of one row, in nats. Invalid row indices, a zero
/// template length, an invalid norm or nonfinite observations return
/// NaN. No matching templates gives positive infinity.
pub fn sample_entropy(
    idx: usize,
    data: &ArrayView2<f64>,
    m: usize,
    r: f64,
    normalize_r: bool,
    norm: f64,
) -> f64 {
    let total = data.ncols();
    if idx >= data.nrows() || m == 0 || norm.is_nan() || norm < 1.0 {
        return f64::NAN;
    }
    let mut series = data.row(idx).to_vec();
    if series.iter().any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    if total <= m || r.is_nan() || r < 0.0 {
        return f64::INFINITY;
    }
    let n = total - m;
    let r = if normalize_r && r > 0.0 {
        templates::sample_radius(&mut series, r)
    } else {
        r
    };

    if norm.is_infinite() && m == 2 {
        if let Some((counts_small, counts_big)) = sample_entropy_cheb_m2_window(&series, n, r) {
            return if counts_big == 0 || counts_small == 0 {
                f64::INFINITY
            } else {
                (-((counts_big as f64) / (counts_small as f64)).ln()).max(0.0)
            };
        }
    }

    let mut embed_small = Vec::with_capacity(n * m);
    for i in 0..n {
        embed_small.extend_from_slice(&series[i..i + m]);
    }

    let (counts_small, counts_big) = if norm.is_infinite() && r.is_finite() {
        let tree_small = KdTree::for_counts(embed_small, n, m, norm);
        let (raw_small, raw_big) = tree_small.count_self_pairs_chebyshev_ext(&series[m..m + n], r);
        (
            raw_small.saturating_sub(n as u64),
            raw_big.saturating_sub(n as u64),
        )
    } else {
        let mut embed_big = Vec::with_capacity(n * (m + 1));
        for i in 0..n {
            embed_big.extend_from_slice(&series[i..i + m + 1]);
        }
        let (tree_small, tree_big) = rayon::join(
            || KdTree::for_counts(embed_small, n, m, norm),
            || KdTree::for_counts(embed_big, n, m + 1, norm),
        );
        let (raw_small, raw_big) = rayon::join(
            || tree_small.count_self_pairs(r, norm),
            || tree_big.count_self_pairs(r, norm),
        );
        (
            raw_small.saturating_sub(n as u64),
            raw_big.saturating_sub(n as u64),
        )
    };

    if counts_big == 0 || counts_small == 0 {
        f64::INFINITY
    } else {
        (-((counts_big as f64) / (counts_small as f64)).ln()).max(0.0)
    }
}

/// Cross-sample entropy of two rows, with the same invalid-input and
/// empty-match conventions as [`sample_entropy`].
pub fn cross_sample_entropy(
    idx_x: usize,
    idx_y: usize,
    data: &ArrayView2<f64>,
    m: usize,
    r: f64,
    norm: f64,
) -> f64 {
    let total = data.ncols();
    if idx_x >= data.nrows() || idx_y >= data.nrows() || m == 0 || norm.is_nan() || norm < 1.0 {
        return f64::NAN;
    }
    let mut sx = data.row(idx_x).to_vec();
    let mut sy = data.row(idx_y).to_vec();
    if sx.iter().chain(&sy).any(|v| !v.is_finite()) {
        return f64::NAN;
    }
    if total <= m || r.is_nan() || r < 0.0 {
        return f64::INFINITY;
    }
    let n = total - m;
    let ball = templates::cross_ball(&mut sx, &mut sy, r, norm);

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

    let (tree_y_small, tree_y_big) = rayon::join(
        || KdTree::for_counts(ey_small, n, m, norm),
        || KdTree::for_counts(ey_big, n, m + 1, norm),
    );

    let count = |tree: &KdTree, rows: &[f64]| match &ball {
        templates::Metric::Raw => tree.count_neighbors_from_rows(rows, n, r, norm),
        templates::Metric::Scaled(metric) => tree.count_rows(rows, n, r, metric),
        templates::Metric::Fine(metric) => tree.count_rows(rows, n, r, metric),
    };
    let b = count(&tree_y_small, &ex_small);
    let a = count(&tree_y_big, &ex_big);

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
    if idxs.iter().any(|&ch| ch >= data.nrows()) {
        return Err("Select distinct, in-range variables".into());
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
    check_parameters(data.ncols().saturating_sub(lag), k, p)?;
    check_query(data, k, p, &[idxs])?;
    let emb = delay_embed(idxs, data, lag)?;
    let d = idxs.len();
    let present: Vec<usize> = (0..d).collect();
    let past: Vec<usize> = (d..d * (1 + lag)).collect();
    checked_estimate(conditional_entropy(&present, &past, k, &emb.view(), p))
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
        check_parameters(data.ncols().saturating_sub(lag), k, p)?;
        check_query(data, k, p, &[idxs])?;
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
    if n == 2 && order_k == 2 {
        return Ok((Array2::zeros(h_whole_p.raw_dim()), 0.0));
    }
    let tc_whole_p = &sum_marg_p - &h_whole_p;
    let tc_whole_a = sum_marg_a - h_whole_a;

    let coeff = n as f64 - order_k as f64;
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
    fn local_donors_form_a_permutation_inside_each_class() {
        // All three outer samples prefer the same neighbor, so
        // resampling independently would duplicate an observation.
        let pools = vec![
            vec![1, 2, 3],
            vec![0],
            vec![0],
            vec![0],
            vec![5],
            vec![4],
            vec![6],
        ];
        for seed in 0..50 {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut donors = permuted_neighbors(&pools, &mut rng);
            assert!((0..6).all(|i| donors[i] != i));
            assert_eq!(donors[4..], [5, 4, 6]);
            donors.sort_unstable();
            assert_eq!(donors, (0..7).collect::<Vec<_>>());
        }
    }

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

    #[test]
    fn sample_entropy_window_matches_bruteforce_and_degenerate_inputs() {
        let mut state = 0x9e3779b97f4a7c15_u64;
        for &n in &[256usize, 257, 320, 323] {
            let mut series = Vec::with_capacity(n + 2);
            for _ in 0..(n + 2) {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                series.push(u * 2.0 - 1.0);
            }
            for &r in &[0.0, 0.05, 0.25] {
                let (got_m, got_m1) =
                    sample_entropy_cheb_m2_window(&series, n, r).expect("window fast path");
                let mut exp_m = 0u64;
                let mut exp_m1 = 0u64;
                for i in 0..n {
                    for j in (i + 1)..n {
                        if (series[i] - series[j]).abs() <= r
                            && (series[i + 1] - series[j + 1]).abs() <= r
                        {
                            exp_m += 2;
                            if (series[i + 2] - series[j + 2]).abs() <= r {
                                exp_m1 += 2;
                            }
                        }
                    }
                }
                assert_eq!((got_m, got_m1), (exp_m, exp_m1), "mismatch at n={n}, r={r}");
            }
        }

        // All-duplicate series must fall back to KD-tree (return None from window path)
        let dup = vec![1.25_f64; 514];
        assert!(sample_entropy_cheb_m2_window(&dup, 512, 0.1).is_none());
        let dup_arr = Array2::from_shape_vec((1, 514), dup).unwrap();
        let se = sample_entropy(0, &dup_arr.view(), 2, 0.1, false, f64::INFINITY);
        assert!((se - 0.0).abs() < 1e-12);
    }
}
