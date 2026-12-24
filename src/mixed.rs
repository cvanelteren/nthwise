mod ratios;

use crate::core_math::CompensatedSum;
use crate::core_math::{
    LOG_2, cholesky_logpdf_parts, digamma, powerset_nonempty, quantile_discretize, row_center,
    scaled_cov_matrix, subrows, tse_subsets,
};
use crate::discrete::{self, IDepResult};
use crate::gaussian::{self, ContinuousPhiIdOutput, ContinuousPidOutput, empirical};
use crate::kdtree::KdTree;
use crate::knn;
use crate::lattices::{
    Atom, HminSource, atom_row, build_product_lattice, build_single_lattice, hmin_atoms, ipm_atoms,
    mobius_inversion_scalar,
};
use crate::neural::{self, FlowConfig, TrainConfig};
use crate::spectra::{Scores, Spectrum};
use ndarray::{Array2, ArrayView2};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

fn validate_estimator(est: &str) -> Result<(), String> {
    if !matches!(est, "gaussian" | "gaussian_mixture" | "knn" | "neural") {
        return Err("Choose 'gaussian', 'gaussian_mixture', 'knn', or 'neural'.".into());
    }
    Ok(())
}

fn group_discrete_states(discrete_vars: &ArrayView2<i64>) -> Vec<(Vec<i64>, Vec<usize>)> {
    let (n_d, n_samples) = discrete_vars.dim();
    match n_d {
        0 => vec![(Vec::new(), (0..n_samples).collect())],
        1 => {
            let mut map: FxHashMap<i64, Vec<usize>> = FxHashMap::default();
            if let Some(row) = discrete_vars.row(0).as_slice() {
                for (t, &v) in row.iter().enumerate() {
                    map.entry(v).or_default().push(t);
                }
            } else {
                for t in 0..n_samples {
                    map.entry(discrete_vars[[0, t]]).or_default().push(t);
                }
            }
            let mut pairs: Vec<(i64, Vec<usize>)> = map.into_iter().collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            pairs.into_iter().map(|(k, v)| (vec![k], v)).collect()
        }
        2 => {
            let mut map: FxHashMap<[i64; 2], Vec<usize>> = FxHashMap::default();
            for t in 0..n_samples {
                let key = [discrete_vars[[0, t]], discrete_vars[[1, t]]];
                map.entry(key).or_default().push(t);
            }
            let mut pairs: Vec<([i64; 2], Vec<usize>)> = map.into_iter().collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            pairs.into_iter().map(|(k, v)| (k.to_vec(), v)).collect()
        }
        3 => {
            let mut map: FxHashMap<[i64; 3], Vec<usize>> = FxHashMap::default();
            for t in 0..n_samples {
                let key = [
                    discrete_vars[[0, t]],
                    discrete_vars[[1, t]],
                    discrete_vars[[2, t]],
                ];
                map.entry(key).or_default().push(t);
            }
            let mut pairs: Vec<([i64; 3], Vec<usize>)> = map.into_iter().collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            pairs.into_iter().map(|(k, v)| (k.to_vec(), v)).collect()
        }
        _ => {
            let mut map: FxHashMap<Vec<i64>, Vec<usize>> = FxHashMap::default();
            let mut buf = vec![0i64; n_d];
            for t in 0..n_samples {
                for v in 0..n_d {
                    buf[v] = discrete_vars[[v, t]];
                }
                if let Some(cols) = map.get_mut(&buf) {
                    cols.push(t);
                } else {
                    map.insert(buf.clone(), vec![t]);
                }
            }
            let mut groups: Vec<(Vec<i64>, Vec<usize>)> = map.into_iter().collect();
            groups.sort_by(|a, b| a.0.cmp(&b.0));
            groups
        }
    }
}

fn group_discrete_indices(discrete_vars: &ArrayView2<i64>) -> Vec<Vec<usize>> {
    let (n_d, n_samples) = discrete_vars.dim();
    match n_d {
        0 => vec![(0..n_samples).collect()],
        1 => {
            let mut map: FxHashMap<i64, Vec<usize>> = FxHashMap::default();
            if let Some(row) = discrete_vars.row(0).as_slice() {
                for (t, &v) in row.iter().enumerate() {
                    map.entry(v).or_default().push(t);
                }
            } else {
                for t in 0..n_samples {
                    map.entry(discrete_vars[[0, t]]).or_default().push(t);
                }
            }
            let mut pairs: Vec<(i64, Vec<usize>)> = map.into_iter().collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            pairs.into_iter().map(|(_, v)| v).collect()
        }
        2 => {
            let mut map: FxHashMap<[i64; 2], Vec<usize>> = FxHashMap::default();
            for t in 0..n_samples {
                let key = [discrete_vars[[0, t]], discrete_vars[[1, t]]];
                map.entry(key).or_default().push(t);
            }
            let mut pairs: Vec<([i64; 2], Vec<usize>)> = map.into_iter().collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            pairs.into_iter().map(|(_, v)| v).collect()
        }
        3 => {
            let mut map: FxHashMap<[i64; 3], Vec<usize>> = FxHashMap::default();
            for t in 0..n_samples {
                let key = [
                    discrete_vars[[0, t]],
                    discrete_vars[[1, t]],
                    discrete_vars[[2, t]],
                ];
                map.entry(key).or_default().push(t);
            }
            let mut pairs: Vec<([i64; 3], Vec<usize>)> = map.into_iter().collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            pairs.into_iter().map(|(_, v)| v).collect()
        }
        _ => group_discrete_states(discrete_vars)
            .into_iter()
            .map(|(_, cols)| cols)
            .collect(),
    }
}

fn gather_row_major(c: &ArrayView2<f64>, cols: &[usize]) -> Vec<f64> {
    let dim = c.nrows();
    let n = cols.len();
    let mut pts = vec![0.0_f64; n * dim];
    match dim {
        1 => {
            if let Some(r0) = c.row(0).as_slice() {
                for (i, &col) in cols.iter().enumerate() {
                    pts[i] = r0[col];
                }
            } else {
                for (i, &col) in cols.iter().enumerate() {
                    pts[i] = c[[0, col]];
                }
            }
        }
        2 => {
            if let (Some(r0), Some(r1)) = (c.row(0).as_slice(), c.row(1).as_slice()) {
                for (i, &col) in cols.iter().enumerate() {
                    pts[i * 2] = r0[col];
                    pts[i * 2 + 1] = r1[col];
                }
            } else {
                for (i, &col) in cols.iter().enumerate() {
                    pts[i * 2] = c[[0, col]];
                    pts[i * 2 + 1] = c[[1, col]];
                }
            }
        }
        3 => {
            if let (Some(r0), Some(r1), Some(r2)) = (
                c.row(0).as_slice(),
                c.row(1).as_slice(),
                c.row(2).as_slice(),
            ) {
                for (i, &col) in cols.iter().enumerate() {
                    let base = i * 3;
                    pts[base] = r0[col];
                    pts[base + 1] = r1[col];
                    pts[base + 2] = r2[col];
                }
            } else {
                for (i, &col) in cols.iter().enumerate() {
                    let base = i * 3;
                    pts[base] = c[[0, col]];
                    pts[base + 1] = c[[1, col]];
                    pts[base + 2] = c[[2, col]];
                }
            }
        }
        _ => {
            for (i, &col) in cols.iter().enumerate() {
                let base = i * dim;
                for d in 0..dim {
                    pts[base + d] = c[[d, col]];
                }
            }
        }
    }
    pts
}

fn knn_diff_ent_from_tree(tree: &KdTree, k: usize) -> Result<(Vec<f64>, f64), String> {
    let n = tree.n_points();
    let dim = tree.dim();
    if dim == 0 {
        return Ok((vec![0.0; n], 0.0));
    }
    if n < 2 {
        return Err("Each discrete state needs at least two continuous observations".into());
    }
    if k == 0 {
        return Err("k must be positive".into());
    }
    let k_eff = k.min(n - 1);
    let dists = tree.kth_distances_in_tree_order(tree, k_eff + 1, f64::INFINITY);
    let orig = tree.orig_indices();
    let df = dim as f64;
    let shift = -digamma(k_eff as f64) + digamma(n as f64) + df * LOG_2;
    let mut ptw = vec![0.0_f64; n];
    let mut sum = 0.0_f64;
    if n >= 8192 {
        let vals: Vec<f64> = dists.par_iter().map(|&r| shift + df * r.ln()).collect();
        for (&idx, &val) in orig.iter().zip(&vals) {
            ptw[idx] = val;
            sum += val;
        }
    } else {
        for (&idx, &r) in orig.iter().zip(&dists) {
            let val = shift + df * r.ln();
            ptw[idx] = val;
            sum += val;
        }
    }
    let avg = sum / (n as f64);
    if !avg.is_finite() {
        return Err("KNN entropy requires positive, finite neighbor radii in every state".into());
    }
    Ok((ptw, avg))
}

fn select_discrete_rows(d: &ArrayView2<i64>, idxs: &[usize]) -> Array2<i64> {
    let n_samples = d.ncols();
    let mut out = Array2::<i64>::zeros((idxs.len(), n_samples));
    for (r, &orig) in idxs.iter().enumerate() {
        for t in 0..n_samples {
            out[[r, t]] = d[[orig, t]];
        }
    }
    out
}

fn gather_continuous_cols(c: &ArrayView2<f64>, cols: &[usize]) -> Array2<f64> {
    let n_c = c.nrows();
    let mut out = Array2::<f64>::zeros((n_c, cols.len()));
    for (ci, &col) in cols.iter().enumerate() {
        for r in 0..n_c {
            out[[r, ci]] = c[[r, col]];
        }
    }
    out
}

fn gaussian_scores(fit: &ArrayView2<f64>, eval: &ArrayView2<f64>) -> Result<Scores, String> {
    if fit.ncols() <= fit.nrows() {
        return Err("Each Gaussian state needs more samples than continuous dimensions".into());
    }
    if let Some(units) = crate::core_math::covariance_units(fit) {
        let x = crate::core_math::in_units(fit, &units);
        let y = crate::core_math::in_units(eval, &units);
        let log_volume: f64 = units.iter().map(|s| s.ln()).sum();
        let mut scores = gaussian_scores(&x.view(), &y.view())?;
        for score in &mut scores {
            *score += -log_volume;
        }
        return Ok(scores);
    }
    let cov = scaled_cov_matrix(fit, 0.0);
    let factor = crate::core_math::covariance_cholesky(&cov.view());
    if !factor
        .as_ref()
        .is_ok_and(|l| !crate::core_math::refine_residuals(&cov.view(), l))
    {
        return empirical::Sample::full(fit, &cov)?.logpdf(fit, eval);
    }
    let l = factor?;
    // Use the *training* center for both arrays. Rounding the mean
    // to the nearest observation can change a translated class density.
    let mut centered = eval.to_owned();
    for (row, mut query) in fit.rows().into_iter().zip(centered.rows_mut()) {
        let (origin, shift) = row_center(row);
        query.mapv_inplace(|v| (v - origin) - shift);
    }
    Ok(cholesky_logpdf_parts(
        &centered.view(),
        &vec![0.0; fit.nrows()],
        &cov.view(),
        &l,
    ))
}

// Marginalize a single conditional-Gaussian model. For each query (d_S, c_T)
// sum p(d) N(c_T | d) over the complete discrete states projecting to d_S.
// The same operation scores the prior on posterior observations for GID.
fn mixture_surprisal(
    fit_d: &ArrayView2<i64>,
    fit_c: &ArrayView2<f64>,
    eval_d: &ArrayView2<i64>,
    eval_c: &ArrayView2<f64>,
    d_idxs: &[usize],
    c_idxs: &[usize],
) -> Result<Scores, String> {
    let eval_proj = select_discrete_rows(eval_d, d_idxs);
    let queries: FxHashMap<_, _> = group_discrete_states(&eval_proj.view())
        .into_iter()
        .collect();
    let fit = subrows(fit_c, c_idxs);
    let eval = subrows(eval_c, c_idxs);
    let mut logp = vec![CompensatedSum::from(f64::NEG_INFINITY); eval.ncols()];
    let mut supported = FxHashSet::default();
    for (state, cols) in group_discrete_states(fit_d) {
        let projected: Vec<_> = d_idxs.iter().map(|&i| state[i]).collect();
        let Some(query_cols) = queries.get(&projected) else { continue };
        supported.insert(projected);
        let component = gather_continuous_cols(&fit.view(), &cols);
        let observations = gather_continuous_cols(&eval.view(), query_cols);
        let scores = gaussian_scores(&component.view(), &observations.view())?;
        let weight = (cols.len() as f64 / fit.ncols() as f64).ln();
        for (&col, mut score) in query_cols.iter().zip(scores) {
            score += weight;
            if score.total() != f64::NEG_INFINITY {
                let diff = score.difference(logp[col]);
                if diff > 0.0 {
                    logp[col] = score;
                }
                logp[col] += (-diff.abs()).exp().ln_1p();
            }
        }
    }
    if supported.len() != queries.len() {
        return Err("The discrete support of the prior must include the posterior".into());
    }
    Ok(logp.into_iter().map(|x| -x).collect())
}

fn continuous_entropy(
    c_vars: &ArrayView2<f64>,
    estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let n = c_vars.ncols();
    if c_vars.iter().any(|v| !v.is_finite()) {
        return Err("Continuous observations must be finite.".into());
    }
    if c_vars.nrows() == 0 {
        return Ok((Array2::zeros((1, n)), 0.0));
    }
    if n < 2 {
        return Err("Each discrete state needs at least two continuous observations".into());
    }
    match estimator {
        "gaussian" | "gaussian_mixture" => {
            let scores = gaussian_scores(c_vars, c_vars)?;
            let ptw = -crate::spectra::row(scores);
            let avg = ptw.iter().sum::<f64>() / (n as f64);
            Ok((ptw, avg))
        }
        "knn" => {
            if k == 0 {
                return Err("k must be positive".into());
            }
            let k_eff = k.min(n - 1);
            let result = knn::differential_entropy(
                c_vars,
                k_eff,
                None,
                f64::INFINITY,
                0.0,
                0,
            );
            if !result.1.is_finite() {
                return Err(
                    "KNN entropy requires positive, finite neighbor radii in every state".into(),
                );
            }
            Ok(result)
        }
        "neural" => {
            let data_t = c_vars.t().to_owned();
            let all_cols: Vec<usize> = (0..c_vars.nrows()).collect();
            let (ptw_1d, avg, _) = neural::differential_entropy(
                &all_cols,
                &data_t.view(),
                None,
                &FlowConfig::default(),
                &TrainConfig::default(),
            );
            let ptw =
                Array2::from_shape_vec((1, n), ptw_1d.to_vec()).map_err(|e| e.to_string())?;
            Ok((ptw, avg))
        }
        _ => Err(format!("Unknown continuous estimator: {}", estimator)),
    }
}

// A density fitted on the same continuous axis twice is singular.
// Repeated discrete labels, on the other hand, describe one event.
fn check_continuous_axes(ids: &[usize], nd: usize) -> Result<(), String> {
    let mut seen = FxHashSet::default();
    if ids.iter().any(|&i| i >= nd && !seen.insert(i)) {
        return Err("Select distinct continuous coordinates for a mixed density".into());
    }
    Ok(())
}

// A repeated label is the same discrete event. It cannot count toward
// the number of mixture components that have been conditioned on.
fn split_coordinates(ids: &[usize], n_d: usize) -> (Vec<usize>, Vec<usize>) {
    let (mut d, mut c) = (Vec::new(), Vec::new());
    for &i in ids {
        if i < n_d {
            d.push(i);
        } else {
            c.push(i - n_d);
        }
    }
    d.sort_unstable();
    d.dedup();
    (d, c)
}

/// Core mixed subset entropy in nats for unified variable indices `idxs`
/// where `0..n_d` are discrete rows and `n_d..(n_d+n_c)` are continuous rows.
pub fn subset_entropy(
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    validate_estimator(continuous_estimator)?;
    let n_d = discrete_vars.nrows();
    let n_samples = if n_d > 0 {
        discrete_vars.ncols()
    } else {
        continuous_vars.ncols()
    };
    if n_samples == 0 || discrete_vars.ncols() != continuous_vars.ncols() {
        return Err("The discrete and continuous variables must have the same number of samples.".into());
    }
    if continuous_vars.iter().any(|v| !v.is_finite()) {
        return Err("Continuous observations must be finite.".into());
    }

    if idxs.iter().any(|&i| i >= n_d + continuous_vars.nrows()) {
        return Err("Mixed variable index out of range".into());
    }
    check_continuous_axes(idxs, n_d)?;
    let (d_idxs, c_idxs) = split_coordinates(idxs, n_d);

    if d_idxs.is_empty() && c_idxs.is_empty() {
        return Ok((Array2::<f64>::zeros((1, n_samples)), 0.0));
    }
    if continuous_estimator == "gaussian_mixture" && !c_idxs.is_empty() && d_idxs.len() < n_d {
        let h = mixture_surprisal(
            discrete_vars,
            continuous_vars,
            discrete_vars,
            continuous_vars,
            &d_idxs,
            &c_idxs,
        )?;
        let h = crate::spectra::row(h);
        let avg = h.sum() / n_samples as f64;
        return Ok((h, avg));
    }
    if d_idxs.is_empty() {
        let c_sub = subrows(continuous_vars, &c_idxs);
        return continuous_entropy(&c_sub.view(), continuous_estimator, k);
    }
    if c_idxs.is_empty() {
        let d_sub = select_discrete_rows(discrete_vars, &d_idxs);
        let groups = group_discrete_states(&d_sub.view());
        let nf = n_samples as f64;
        let mut ptw = Array2::<f64>::zeros((1, n_samples));
        let mut avg = 0.0;
        for (_, cols) in groups {
            let p = (cols.len() as f64) / nf;
            let h = -p.ln();
            avg += p * h;
            for col in cols {
                ptw[[0, col]] = h;
            }
        }
        return Ok((ptw, avg));
    }

    let d_sub = select_discrete_rows(discrete_vars, &d_idxs);
    let c_sub = subrows(continuous_vars, &c_idxs);
    shannon_entropy(&d_sub.view(), &c_sub.view(), continuous_estimator, k)
}

// =========================================================================
// Shannon Measures (nats, 100% compatible with upstream mixed/shannon.py)
// =========================================================================

pub fn shannon_entropy(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    if discrete_vars.ncols() == 0 || discrete_vars.ncols() != continuous_vars.ncols() {
        return Err(
            "The discrete and continuous variables must have the same number of samples.".into(),
        );
    }
    if continuous_vars.iter().any(|v| !v.is_finite()) {
        return Err("Continuous observations must be finite.".into());
    }
    validate_estimator(continuous_estimator)?;

    let n_samples = continuous_vars.ncols();
    let nf = n_samples as f64;
    let groups = group_discrete_indices(discrete_vars);

    if continuous_estimator == "knn" {
        if continuous_vars.nrows() == 0 {
            let mut ptw = vec![0.0_f64; n_samples];
            let mut avg = 0.0;
            for cols in groups {
                let prob = (cols.len() as f64) / nf;
                let neg_log_p = -prob.ln();
                avg += prob * neg_log_p;
                for col in cols {
                    ptw[col] = neg_log_p;
                }
            }
            return Ok((
                Array2::from_shape_vec((1, n_samples), ptw).expect("1 x n shape"),
                avg,
            ));
        }
        if k == 0 {
            return Err("k must be positive".into());
        }
        if groups.iter().any(|g| g.len() < 2) {
            return Err("Each discrete state needs at least two continuous observations".into());
        }
        let n_c = continuous_vars.nrows();
        let group_results: Vec<(Vec<f64>, f64)> = groups
            .par_iter()
            .map(|cols| {
                let pts = gather_row_major(continuous_vars, cols);
                let tree = KdTree::from_row_major(pts, cols.len(), n_c);
                knn_diff_ent_from_tree(&tree, k)
            })
            .collect::<Result<Vec<_>, String>>()?;

        let mut ptw = vec![0.0_f64; n_samples];
        let mut avg = 0.0;
        let mut cond_ent = 0.0;
        for (cols, (ptw_cond, avg_cond)) in groups.into_iter().zip(group_results) {
            let prob = (cols.len() as f64) / nf;
            let neg_log_p = -prob.ln();
            avg += prob * neg_log_p;
            cond_ent += prob * avg_cond;
            for (&col, &hc) in cols.iter().zip(&ptw_cond) {
                ptw[col] = neg_log_p + hc;
            }
        }
        avg += cond_ent;
        return Ok((
            Array2::from_shape_vec((1, n_samples), ptw).expect("1 x n shape"),
            avg,
        ));
    }

    let mut ptw = Array2::<f64>::zeros((1, n_samples));
    let mut avg = 0.0;
    let mut cond_ent = 0.0;

    for cols in groups {
        let prob = (cols.len() as f64) / nf;
        let neg_log_p = -prob.ln();
        avg += prob * neg_log_p;

        let c_cond = gather_continuous_cols(continuous_vars, &cols);
        let (ptw_cond, avg_cond) = continuous_entropy(&c_cond.view(), continuous_estimator, k)?;

        cond_ent += prob * avg_cond;
        for (pos, &col) in cols.iter().enumerate() {
            ptw[[0, col]] = neg_log_p + ptw_cond[[0, pos]];
        }
    }
    avg += cond_ent;
    Ok((ptw, avg))
}

pub fn conditional_entropy(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    conditional: &str,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    if discrete_vars.ncols() != continuous_vars.ncols() {
        return Err(
            "The discrete and continuous variables must have the same number of samples.".into(),
        );
    }
    if conditional != "discrete" && conditional != "continuous" {
        return Err("Please specify whether the conditioning variable is 'discrete' or 'continuous'.".into());
    }
    validate_estimator(continuous_estimator)?;

    if conditional == "continuous" && continuous_estimator == "gaussian_mixture" {
        resolve_mixed_idxs(None, discrete_vars, continuous_vars)?;
        return ratios::label_given_continuous(discrete_vars, continuous_vars);
    }
    let (ptw_joint, avg_joint) =
        shannon_entropy(discrete_vars, continuous_vars, continuous_estimator, k)?;

    let nd = discrete_vars.nrows();
    let group: Vec<_> = if conditional == "continuous" {
        (nd..nd + continuous_vars.nrows()).collect()
    } else {
        (0..nd).collect()
    };
    let (ptw_marg, avg_marg) = subset_entropy(
        &group,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;

    Ok((ptw_joint - ptw_marg, avg_joint - avg_marg))
}

pub fn mutual_information(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    if continuous_estimator == "knn" {
        return knn_mutual_information_dc(discrete_vars, continuous_vars, k);
    }
    let nd = discrete_vars.nrows();
    let d: Vec<_> = (0..nd).collect();
    let c: Vec<_> = (nd..nd + continuous_vars.nrows()).collect();
    subset_mutual_information(
        &d,
        &c,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )
}

/// Fast direct `I(D; C) = H(C) - H(C | D)` for KNN mixed mutual information.
/// Avoids computing/cancelling `H(D)`, skips redundant `subrows`/`Array2` copies,
/// groups discrete states without per-sample `Vec<i64>` allocations, and runs
/// `H(C)` in parallel with all conditional `H(C | D = d)` trees via Rayon.
fn knn_mutual_information_dc(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let n_d = discrete_vars.nrows();
    let n_c = continuous_vars.nrows();
    let n_samples = continuous_vars.ncols();
    if n_samples == 0 || discrete_vars.ncols() != n_samples {
        return Err("Supply the same positive sample count in both arrays".into());
    }
    if k == 0 {
        return Err("k must be positive".into());
    }
    if n_d == 0 || n_c == 0 {
        return Ok((Array2::zeros((1, n_samples)), 0.0));
    }

    let groups = group_discrete_indices(discrete_vars);
    if groups.iter().any(|g| g.len() < 2) {
        if continuous_vars.iter().any(|v| !v.is_finite()) {
            return Err("Continuous observations must be finite.".into());
        }
        return Err("Each discrete state needs at least two continuous observations".into());
    }

    let (res_c, res_groups) = rayon::join(
        || {
            let tree = KdTree::from_cols(continuous_vars);
            if !tree.all_finite() {
                return Err("Continuous observations must be finite.".into());
            }
            knn_diff_ent_from_tree(&tree, k)
        },
        || {
            groups
                .par_iter()
                .map(|cols| {
                    let pts = gather_row_major(continuous_vars, cols);
                    let tree = KdTree::from_row_major(pts, cols.len(), n_c);
                    if !tree.all_finite() {
                        return Err("Continuous observations must be finite.".into());
                    }
                    knn_diff_ent_from_tree(&tree, k)
                })
                .collect::<Result<Vec<_>, String>>()
        },
    );

    let (mut ptw_c, avg_c) = res_c?;
    let group_entropies = res_groups?;
    let nf = n_samples as f64;
    let mut cond_ent = 0.0_f64;
    for (cols, (ptw_cond, avg_cond)) in groups.iter().zip(group_entropies) {
        let prob = (cols.len() as f64) / nf;
        cond_ent += prob * avg_cond;
        for (&col, &hc) in cols.iter().zip(&ptw_cond) {
            ptw_c[col] -= hc;
        }
    }
    let ptw = Array2::from_shape_vec((1, n_samples), ptw_c).expect("1 x n shape");
    Ok((ptw, avg_c - cond_ent))
}

/// NEW: Mutual information between arbitrary unified subsets `idxs_x` and `idxs_y`
/// (where `0..n_d` are discrete and `n_d..(n_d+n_c)` are continuous).
pub fn subset_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    conditional_mutual_information(
        idxs_x,
        idxs_y,
        &[],
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )
}

/// NEW: Conditional Mutual Information I(X; Y | Z) for mixed discrete-continuous variables.
pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    validate_estimator(continuous_estimator)?;
    // A coordinate fixed by Z carries no additional information.
    // Preserve the supplied axis order for the remaining density fits.
    let remove_given = |group: &[usize]| {
        group
            .iter()
            .copied()
            .filter(|i| !idxs_z.contains(i))
            .collect::<Vec<_>>()
    };
    let x = remove_given(idxs_x);
    let y = remove_given(idxs_y);
    let idxs_x = x.as_slice();
    let idxs_y = y.as_slice();
    let xyz = [idxs_x, idxs_y, idxs_z].concat();
    resolve_mixed_idxs(Some(&xyz), discrete_vars, continuous_vars)?;
    if continuous_estimator == "knn" && k == 0 {
        return Err("k must be positive".into());
    }
    if idxs_x.is_empty() || idxs_y.is_empty() {
        return Ok((Array2::zeros((1, continuous_vars.ncols())), 0.0));
    }
    if xyz.iter().all(|&i| i < discrete_vars.nrows()) {
        return Ok(ratios::discrete_cmi(discrete_vars, idxs_x, idxs_y, idxs_z));
    }
    let xz = [idxs_x, idxs_z].concat();
    let yz = [idxs_y, idxs_z].concat();
    let size = |group: &[usize]| {
        group
            .iter()
            .filter(|&&i| i >= discrete_vars.nrows())
            .count()
    };
    let nz = size(idxs_z);
    let ids = [idxs_z, idxs_x, idxs_y].concat();
    if let Some(g) = gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &ids)? {
        let nxz = nz + size(idxs_x);
        let z: Vec<_> = (0..nz).collect();
        let x: Vec<_> = (nz..nxz).collect();
        let y: Vec<_> = (nxz..g.data.nrows()).collect();
        return g.conditional_information(&x, &y, &z);
    }
    if matches!(continuous_estimator, "gaussian" | "gaussian_mixture") {
        return ratios::gaussian_cmi(
            discrete_vars,
            continuous_vars,
            idxs_x,
            idxs_y,
            idxs_z,
            continuous_estimator == "gaussian_mixture",
        );
    }

    if continuous_estimator == "knn" && idxs_z.is_empty() {
        let n_d = discrete_vars.nrows();
        let x_all_d = idxs_x.iter().all(|&i| i < n_d);
        let y_all_c = idxs_y.iter().all(|&i| i >= n_d);
        let x_all_c = idxs_x.iter().all(|&i| i >= n_d);
        let y_all_d = idxs_y.iter().all(|&i| i < n_d);
        if (x_all_d && y_all_c) || (x_all_c && y_all_d) {
            let (d_sel, c_sel) = if x_all_d {
                (idxs_x, idxs_y)
            } else {
                (idxs_y, idxs_x)
            };
            let (d_idxs, _) = split_coordinates(d_sel, n_d);
            let (_, c_idxs) = split_coordinates(c_sel, n_d);
            let d_sub = select_discrete_rows(discrete_vars, &d_idxs);
            let c_sub = subrows(continuous_vars, &c_idxs);
            return knn_mutual_information_dc(&d_sub.view(), &c_sub.view(), k);
        }
    }

    let (hxz_p, hxz_a) = subset_entropy(&xz, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hyz_p, hyz_a) = subset_entropy(&yz, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hz_p, hz_a) = subset_entropy(idxs_z, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hxyz_p, hxyz_a) =
        subset_entropy(&xyz, discrete_vars, continuous_vars, continuous_estimator, k)?;
    Ok((hxz_p + hyz_p - hz_p - hxyz_p, hxz_a + hyz_a - hz_a - hxyz_a))
}

/// Compute paired local entropies `(h_post, h_prior)` on posterior samples for a unified subset `idxs`,
/// such that `h_prior - h_post == local KL divergence` and `mean(h_prior - h_post) == D_KL(P || Q)`.
// Two local surprisals and an optional analytic mean of their contrast.
type PairedScores = (Scores, Scores, Option<f64>);

fn fitted_gaussian_pair(
    cp: &ArrayView2<f64>,
    cq: &ArrayView2<f64>,
) -> Result<PairedScores, String> {
    let post: Scores = gaussian_scores(cp, cp)?.into_iter().map(|x| -x).collect();
    let (mut prior, mean) = ratios::GaussianReference::new(*cq)?.ratio(cp)?;
    for (h, &hp) in prior.iter_mut().zip(&post) {
        *h += hp;
    }
    Ok((post, prior, Some(mean)))
}

fn paired_local_entropies_subset(
    idxs: &[usize],
    d_post: &ArrayView2<i64>,
    c_post: &ArrayView2<f64>,
    d_prior: &ArrayView2<i64>,
    c_prior: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<PairedScores, String> {
    validate_estimator(continuous_estimator)?;
    let n_d = d_post.nrows();
    let n_post = c_post.ncols();
    let n_prior = c_prior.ncols();
    if d_prior.nrows() != n_d
        || c_post.nrows() != c_prior.nrows()
        || d_post.ncols() != n_post
        || d_prior.ncols() != n_prior
        || n_post == 0
        || n_prior == 0
        || idxs.iter().any(|&i| i >= n_d + c_post.nrows())
    {
        return Err("Supply matching sets of variables and nonempty paired samples".into());
    }
    if c_post.iter().any(|v| !v.is_finite()) || c_prior.iter().any(|v| !v.is_finite()) {
        return Err("Continuous observations must be finite.".into());
    }

    check_continuous_axes(idxs, n_d)?;
    let (d_idxs, c_idxs) = split_coordinates(idxs, n_d);

    if continuous_estimator == "gaussian_mixture" && !c_idxs.is_empty() && d_idxs.len() < n_d {
        return Ok((
            mixture_surprisal(d_post, c_post, d_post, c_post, &d_idxs, &c_idxs)?,
            mixture_surprisal(d_prior, c_prior, d_post, c_post, &d_idxs, &c_idxs)?,
            None,
        ));
    }
    let eval_cont_pair = |cp: &ArrayView2<f64>,
                          cq: &ArrayView2<f64>|
     -> Result<PairedScores, String> {
        let dim = cp.nrows();
        let np = cp.ncols();
        let nq = cq.ncols();
        if dim == 0 {
            return Ok((
                vec![CompensatedSum::default(); np],
                vec![CompensatedSum::default(); np],
                Some(0.0),
            ));
        }
        if np < 2 || (continuous_estimator != "knn" && nq < 2) {
            return Err("Too few observations to estimate a conditional density".into());
        }
        match continuous_estimator {
            "gaussian" | "gaussian_mixture" => fitted_gaussian_pair(cp, cq),
            "knn" => {
                if k == 0 {
                    return Err("k must be positive".into());
                }
                let k_p = k.min(np - 1);
                let k_q = k.min(nq);
                let tree_p = KdTree::from_cols(cp);
                let tree_q = KdTree::from_cols(cq);
                let dp = tree_p.kth_distances(&tree_p, k_p + 1, f64::INFINITY);
                let dq = tree_q.kth_distances(&tree_p, k_q, f64::INFINITY);
                let psi_kp = digamma(k_p as f64);
                let psi_kq = digamma(k_q as f64);
                if dp.iter().chain(&dq).any(|&r| r <= 0.0 || !r.is_finite()) {
                    return Err(
                        "KNN divergence requires positive within- and cross-sample radii".into(),
                    );
                }
                let ln_np1 = ((np - 1) as f64).ln();
                let ln_nq = (nq as f64).ln();
                let df = dim as f64;
                let hp: Vec<f64> = (0..np)
                    .map(|i| -psi_kp + ln_np1 + df * (LOG_2 + dp[i].ln()))
                    .collect();
                let hq: Vec<f64> = (0..np)
                    .map(|i| -psi_kq + ln_nq + df * (LOG_2 + dq[i].ln()))
                    .collect();
                Ok((
                    hp.into_iter().map(CompensatedSum::from).collect(),
                    hq.into_iter().map(CompensatedSum::from).collect(),
                    None,
                ))
            }
            "neural" => {
                let cp_t = cp.t().to_owned();
                let cq_t = cq.t().to_owned();
                let all: Vec<usize> = (0..dim).collect();
                let score = |data: &Array2<f64>| {
                    neural::entropy_parts(
                        &all,
                        &data.view(),
                        &cp_t.view(),
                        &FlowConfig::default(),
                        &TrainConfig::default(),
                    )
                    .0
                };
                Ok((score(&cp_t), score(&cq_t), None))
            }
            _ => Err(format!("Unknown estimator {}", continuous_estimator)),
        }
    };

    if d_idxs.is_empty() {
        let cp = subrows(c_post, &c_idxs);
        let cq = subrows(c_prior, &c_idxs);
        return eval_cont_pair(&cp.view(), &cq.view());
    }

    let dp_sub = select_discrete_rows(d_post, &d_idxs);
    let dq_sub = select_discrete_rows(d_prior, &d_idxs);
    let groups_p = group_discrete_states(&dp_sub.view());
    let groups_q_map: FxHashMap<Vec<i64>, Vec<usize>> =
        group_discrete_states(&dq_sub.view()).into_iter().collect();

    let mut h_post = vec![CompensatedSum::default(); n_post];
    let mut h_prior = vec![CompensatedSum::default(); n_post];
    let np_f = n_post as f64;
    let nq_f = n_prior as f64;

    let cp_all = if !c_idxs.is_empty() {
        Some(subrows(c_post, &c_idxs))
    } else {
        None
    };
    let cq_all = if !c_idxs.is_empty() {
        Some(subrows(c_prior, &c_idxs))
    } else {
        None
    };

    // Chain rule for joint KL. Accumulate shifted scalar KL cells,
    // including the full mass of classes present only in the prior.
    let mut mean = Some(CompensatedSum::default());
    let mut prior_only = n_prior;
    for (state, cols_p) in groups_p {
        let cols_q = groups_q_map.get(&state).ok_or_else(|| {
            "The discrete support of the prior must be a superset of the posterior.".to_string()
        })?;
        let p_prob = (cols_p.len() as f64) / np_f;
        let q_prob = (cols_q.len() as f64) / nq_f;
        let hd_p = -p_prob.ln();
        let hd_q = -q_prob.ln();
        prior_only -= cols_q.len();
        if let Some(value) = &mut mean {
            *value += crate::core_math::kl_cell(p_prob, q_prob).1;
        }

        if let (Some(cp_a), Some(cq_a)) = (&cp_all, &cq_all) {
            let cp_cond = gather_continuous_cols(&cp_a.view(), &cols_p);
            let cq_cond = gather_continuous_cols(&cq_a.view(), cols_q);
            let (hc_p, hc_q, conditional) = eval_cont_pair(&cp_cond.view(), &cq_cond.view())?;
            mean = mean.zip(conditional).map(|(mut v, d)| {
                v += p_prob * d;
                v
            });
            for (pos, &col) in cols_p.iter().enumerate() {
                h_post[col] = hc_p[pos];
                h_post[col] += hd_p;
                h_prior[col] = hc_q[pos];
                h_prior[col] += hd_q;
            }
        } else {
            for &col in &cols_p {
                h_post[col] += hd_p;
                h_prior[col] += hd_q;
            }
        }
    }

    Ok((
        h_post,
        h_prior,
        mean.map(|v| v.total() + prior_only as f64 / nq_f),
    ))
}

/// NEW: Kullback-Leibler Divergence D_KL(P(D, C) || Q(D, C)) for mixed discrete-continuous data.
pub fn kullback_leibler_divergence(
    discrete_posterior: &ArrayView2<i64>,
    continuous_posterior: &ArrayView2<f64>,
    discrete_prior: &ArrayView2<i64>,
    continuous_prior: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    if discrete_posterior.nrows() != discrete_prior.nrows()
        || continuous_posterior.nrows() != continuous_prior.nrows()
    {
        return Err("Posterior and prior must have the same number of variables.".into());
    }
    let total_vars = discrete_posterior.nrows() + continuous_posterior.nrows();
    let all_idxs: Vec<usize> = (0..total_vars).collect();
    let (hp, hq, mean) = paired_local_entropies_subset(
        &all_idxs,
        discrete_posterior,
        continuous_posterior,
        discrete_prior,
        continuous_prior,
        continuous_estimator,
        k,
    )?;
    let ptw = Array2::from_shape_fn((1, hp.len()), |(_, t)| hq[t].difference(hp[t]));
    let avg = mean.unwrap_or_else(|| {
        crate::core_math::compensated_sum(ptw.iter().copied()) / ptw.ncols() as f64
    });
    Ok((ptw, avg))
}

// =========================================================================
// NEW: Multivariate MI for Mixed (TC, DTC, S, O, Co, Desc, TSE, Connected Info)
// =========================================================================

fn resolve_mixed_idxs(
    idxs: Option<&[usize]>,
    d: &ArrayView2<i64>,
    c: &ArrayView2<f64>,
) -> Result<Vec<usize>, String> {
    let n = d.nrows() + c.nrows();
    if d.ncols() != c.ncols() || c.ncols() == 0 {
        return Err("Supply the same positive sample count in both arrays".into());
    }
    let ids = idxs.map_or_else(|| (0..n).collect(), |s| s.to_vec());
    if ids.iter().any(|&i| i >= n) {
        return Err("Mixed variable index out of range".into());
    }
    if idxs.is_some() {
        check_continuous_axes(&ids, d.nrows())?;
    }
    Ok(ids)
}

// A pooled fit uses only selected labels. A mixture retains even
// unselected labels unless the entire discrete law has one class.
fn gaussian_rows(estimator: &str, discrete: &ArrayView2<i64>, ids: &[usize]) -> Option<Vec<usize>> {
    let n_d = discrete.nrows();
    let constant = |i: usize| discrete.row(i).iter().all(|&v| v == discrete[[i, 0]]);
    let single_class = match estimator {
        "gaussian" => ids.iter().all(|&i| i >= n_d || constant(i)),
        "gaussian_mixture" => (0..n_d).all(constant),
        _ => false,
    };
    if !single_class || ids.iter().all(|&i| i < n_d) {
        return None;
    }
    Some(ids.iter().filter_map(|&i| i.checked_sub(n_d)).collect())
}

// For ratios the coordinate units cancel. A joint Gaussian with no
// varying class label admits direct covariance formulas, which also
// preserve weak dependence lost in differences of fitted entropies.
struct GaussianRatio {
    data: Array2<f64>,
    cov: Array2<f64>,
    sample: Option<empirical::Sample>,
}

impl GaussianRatio {
    fn new(mut data: Array2<f64>) -> Result<Self, String> {
        if data.ncols() <= data.nrows() {
            return Err("Each Gaussian state needs more samples than continuous dimensions".into());
        }
        if let Some(units) = crate::core_math::covariance_units(&data.view()) {
            data = crate::core_math::in_units(&data.view(), &units);
        }
        let cov = scaled_cov_matrix(&data.view(), 0.0);
        let sample = if empirical::needs_refinement(&cov) {
            let sample = empirical::Sample::full(&data.view(), &cov)?;
            sample.validate()?;
            Some(sample)
        } else {
            None
        };
        Ok(Self { data, cov, sample })
    }

    // A rounded covariance is an accurate shortcut only if the residual
    // directions can tolerate the loss of the low parts of the moments.
    fn precomputed(&self) -> Option<ArrayView2<'_, f64>> {
        self.sample.is_none().then(|| self.cov.view())
    }

    fn information(&self, x: &[usize], y: &[usize], z: &[usize]) -> Result<f64, String> {
        match &self.sample {
            Some(s) => s.information(x, y, z),
            None => Ok(gaussian::conditional_mutual_information(
                x,
                y,
                z,
                &self.cov.view(),
            )),
        }
    }

    fn conditional_information(
        &self,
        x: &[usize],
        y: &[usize],
        z: &[usize],
    ) -> Result<(Array2<f64>, f64), String> {
        let point = gaussian::local_conditional_mutual_information(
            x,
            y,
            z,
            &self.data.view(),
            self.precomputed().as_ref(),
        )?;
        Ok((point, self.information(x, y, z)?))
    }

    fn total(&self, ids: Option<&[usize]>) -> Result<f64, String> {
        match &self.sample {
            Some(s) => match ids {
                Some(ids) => s.total_correlation(ids),
                None => s.total_correlation(&(0..self.data.nrows()).collect::<Vec<_>>()),
            },
            None => Ok(gaussian::total_correlation(&self.cov.view(), ids)),
        }
    }

    fn mean(&self, point: &Array2<f64>, ordinary: impl FnOnce() -> f64) -> f64 {
        if self.sample.is_some() {
            // In a Gaussian MLE the sample mean of each fitted quadratic
            // equals the dimension. This applies to every marginal too.
            crate::core_math::compensated_sum(point.iter().copied()) / point.len() as f64
        } else {
            ordinary()
        }
    }
}

fn gaussian_ratio(
    estimator: &str,
    d: &ArrayView2<i64>,
    c: &ArrayView2<f64>,
    ids: &[usize],
) -> Result<Option<GaussianRatio>, String> {
    let Some(rows) = gaussian_rows(estimator, d, ids) else {
        return Ok(None);
    };
    GaussianRatio::new(subrows(c, &rows)).map(Some)
}

pub fn total_correlation(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    let n_samples = continuous_vars.ncols();
    if idxs_.len() <= 1 {
        return Ok((Array2::<f64>::zeros((1, n_samples)), 0.0));
    }
    if let Some(g) = gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &idxs_)? {
        let point =
            gaussian::local_total_correlation(&g.data.view(), g.precomputed().as_ref(), None)?;
        return Ok((point, g.total(None)?));
    }
    if ratios::applies(continuous_estimator, &idxs_, discrete_vars.nrows()) {
        return ratios::chain(&idxs_, n_samples, None, |x, y, z| {
            conditional_mutual_information(
                x,
                y,
                z,
                discrete_vars,
                continuous_vars,
                continuous_estimator,
                k,
            )
        });
    }
    let (h_all_p, h_all_a) = subset_entropy(
        &idxs_,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let mut sum_p = Array2::<f64>::zeros((1, n_samples));
    let mut sum_a = 0.0;
    for &i in &idxs_ {
        let (hi_p, hi_a) = subset_entropy(
            &[i],
            discrete_vars,
            continuous_vars,
            continuous_estimator,
            k,
        )?;
        sum_p += &hi_p;
        sum_a += hi_a;
    }
    Ok((sum_p - h_all_p, sum_a - h_all_a))
}

pub fn delta_k(
    order_k: i64,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    let n = idxs_.len();
    let n_samples = continuous_vars.ncols();
    if let Some(g) = gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &idxs_)? {
        // Each constant contributes one extra unchanged leave-one-out TC.
        let point =
            gaussian::local_delta_k(order_k, &g.data.view(), g.precomputed().as_ref(), None)?;
        let avg = g.mean(&point, || gaussian::delta_k(order_k, &g.cov.view(), None));
        return Ok((point, avg));
    }
    if ratios::applies(continuous_estimator, &idxs_, discrete_vars.nrows()) {
        return ratios::chain(&idxs_, n_samples, Some(order_k), |x, y, z| {
            conditional_mutual_information(
                x,
                y,
                z,
                discrete_vars,
                continuous_vars,
                continuous_estimator,
                k,
            )
        });
    }

    let mut marg_p = Vec::with_capacity(n);
    let mut marg_a = Vec::with_capacity(n);
    for &i in &idxs_ {
        let (hp, ha) = subset_entropy(&[i], discrete_vars, continuous_vars, continuous_estimator, k)?;
        marg_p.push(hp);
        marg_a.push(ha);
    }
    let mut sum_marg_p = Array2::<f64>::zeros((1, n_samples));
    let mut sum_marg_a = 0.0;
    for i in 0..n {
        sum_marg_p += &marg_p[i];
        sum_marg_a += marg_a[i];
    }

    let (h_whole_p, h_whole_a) =
        subset_entropy(&idxs_, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let tc_whole_p = &sum_marg_p - &h_whole_p;
    let tc_whole_a = sum_marg_a - h_whole_a;

    let coeff = n as f64 - order_k as f64;
    let mut ptw = tc_whole_p * coeff;
    let mut avg = tc_whole_a * coeff;

    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        let (hr_p, hr_a) =
            subset_entropy(&rem, discrete_vars, continuous_vars, continuous_estimator, k)?;
        let tc_r_p = &sum_marg_p - &marg_p[i] - &hr_p;
        let tc_r_a = (sum_marg_a - marg_a[i]) - hr_a;
        ptw -= &tc_r_p;
        avg -= tc_r_a;
    }
    Ok((ptw, avg))
}

pub fn s_information(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    delta_k(0, discrete_vars, continuous_vars, idxs, continuous_estimator, k)
}

pub fn dual_total_correlation(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    delta_k(1, discrete_vars, continuous_vars, idxs, continuous_estimator, k)
}

pub fn o_information(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let (ptw, avg) = delta_k(2, discrete_vars, continuous_vars, idxs, continuous_estimator, k)?;
    Ok((-ptw, -avg))
}

pub fn description_complexity(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    if idxs_.is_empty() {
        return Err("Description complexity needs at least one variable".into());
    }
    let n = idxs_.len() as f64;
    let (ptw, avg) = dual_total_correlation(
        discrete_vars,
        continuous_vars,
        Some(&idxs_),
        continuous_estimator,
        k,
    )?;
    Ok((ptw / n, avg / n))
}

pub fn co_information(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    crate::core_math::check_subset_size(idxs_.len(), None)?;
    let n_samples = continuous_vars.ncols();
    let model = if idxs_.len() > 1 {
        gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &idxs_)?
    } else {
        None
    };
    if let Some(g) = model {
        if g.data.nrows() < idxs_.len() {
            return Ok((Array2::zeros((1, n_samples)), 0.0));
        }
        let point = gaussian::local_co_information(&g.data.view(), g.precomputed().as_ref(), None)?;
        let avg = g.mean(&point, || gaussian::co_information(&g.cov.view(), None));
        return Ok((point, avg));
    }
    if idxs_.len() >= 2 && ratios::applies(continuous_estimator, &idxs_, discrete_vars.nrows()) {
        return ratios::co_information(&idxs_, n_samples, |x, y, z| {
            conditional_mutual_information(
                x,
                y,
                z,
                discrete_vars,
                continuous_vars,
                continuous_estimator,
                k,
            )
        });
    }
    let mut co_p = Array2::<f64>::zeros((1, n_samples));
    let mut co_a = 0.0;
    for s in powerset_nonempty(&idxs_) {
        let sign = if s.len() % 2 == 1 { -1.0 } else { 1.0 };
        let (hp, ha) = subset_entropy(&s, discrete_vars, continuous_vars, continuous_estimator, k)?;
        co_p -= &(hp * sign);
        co_a -= sign * ha;
    }
    Ok((co_p, co_a))
}

#[allow(clippy::too_many_arguments)]
pub fn tse_complexity(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    num_samples: usize,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> Result<f64, String> {
    if num_samples == 0 {
        return Err("num_samples must be positive".into());
    }
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    let n = idxs_.len();
    if let Some(g) = gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &idxs_)? {
        if g.data.nrows() == n && g.sample.is_none() {
            return Ok(gaussian::tse_complexity(num_samples, &g.cov.view(), seed));
        }
        let tc = g.total(None)?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut cur = 0;
        let coords: Vec<_> = idxs_
            .iter()
            .map(|&i| {
                (i >= discrete_vars.nrows()).then(|| {
                    cur += 1;
                    cur - 1
                })
            })
            .collect();
        let mut value = 0.0;
        let all: Vec<_> = (0..n).collect();
        for order in 1..n {
            let sets = tse_subsets(&all, order, num_samples, &mut rng);
            let sum: f64 = sets
                .iter()
                .map(|s| {
                    let active: Vec<_> = s.iter().filter_map(|&i| coords[i]).collect();
                    g.total(Some(&active))
                })
                .sum::<Result<_, String>>()?;
            value += order as f64 / n as f64 * tc - sum / sets.len() as f64;
        }
        return Ok(value);
    }
    if ratios::applies(continuous_estimator, &idxs_, discrete_vars.nrows()) {
        let tc = |s: &[usize]| {
            total_correlation(
                discrete_vars,
                continuous_vars,
                Some(s),
                continuous_estimator,
                k,
            )
            .map(|pair| pair.1)
        };
        let whole = tc(&idxs_)?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut value = CompensatedSum::default();
        for size in 1..n {
            let sets = tse_subsets(&idxs_, size, num_samples, &mut rng);
            let mut sum = CompensatedSum::default();
            for s in &sets {
                sum += tc(s)?;
            }
            value += size as f64 / n as f64 * whole;
            value += -sum.divided(sets.len() as f64);
        }
        return Ok(value.total());
    }
    let mut h_marg: FxHashMap<usize, f64> = FxHashMap::default();
    for &i in &idxs_ {
        let (_, ha) = subset_entropy(&[i], discrete_vars, continuous_vars, continuous_estimator, k)?;
        h_marg.insert(i, ha);
    }
    let h_whole = subset_entropy(&idxs_, discrete_vars, continuous_vars, continuous_estimator, k)?.1;
    let tc_whole: f64 = idxs_.iter().map(|i| h_marg[i]).sum::<f64>() - h_whole;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sum_diff = 0.0;
    for sz in 1..n {
        let null_tc = (sz as f64 / n as f64) * tc_whole;
        let subsets = tse_subsets(&idxs_, sz, num_samples, &mut rng);
        let exp_tc = if sz == 1 {
            0.0
        } else {
            let mut s = 0.0;
            for sub in &subsets {
                let h_s =
                    subset_entropy(sub, discrete_vars, continuous_vars, continuous_estimator, k)?.1;
                s += sub.iter().map(|i| h_marg[i]).sum::<f64>() - h_s;
            }
            s / (subsets.len() as f64)
        };
        sum_diff += null_tc - exp_tc;
    }
    Ok(sum_diff)
}

fn build_mixed_discretized_array(
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    n_bins: usize,
) -> Array2<i64> {
    let n_d = discrete_vars.nrows();
    let n_samples = continuous_vars.ncols();
    let c_disc = quantile_discretize(continuous_vars, n_bins);
    let mut out = Array2::<i64>::zeros((idxs.len(), n_samples));
    for (r, &idx) in idxs.iter().enumerate() {
        if idx < n_d {
            for t in 0..n_samples {
                out[[r, t]] = discrete_vars[[idx, t]];
            }
        } else {
            let ci = idx - n_d;
            for t in 0..n_samples {
                out[[r, t]] = c_disc[[ci, t]];
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub fn connected_information(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    maximum_order: Option<usize>,
    continuous_estimator: &str,
    k: usize,
    n_bins: Option<usize>,
) -> Result<Vec<f64>, String> {
    if n_bins.is_some_and(|n| n < 2) {
        return Err("n_bins must be at least 2.".into());
    }
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    let n = idxs_.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    if idxs_.iter().all(|&i| i < discrete_vars.nrows()) {
        let selected = discrete_vars.select(ndarray::Axis(0), &idxs_);
        let law = discrete::construct_joint_distribution(&selected.view());
        let bits = discrete::connected_information(&law, Some(max_ord))?;
        return Ok(bits.into_iter().map(|x| x * LOG_2).collect());
    }
    if let Some(g) = gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &idxs_)? {
        // The pair constraints determine the Gaussian law. Constant
        // labels add no interactions but still count toward max_ord.
        let mut ci = vec![0.0; max_ord - 1];
        ci[0] = g.total(None)?;
        return Ok(ci);
    }
    let tc_native = total_correlation(
        discrete_vars,
        continuous_vars,
        Some(&idxs_),
        continuous_estimator,
        k,
    )?
    .1;
    discrete::calibrated_profile(
        n,
        continuous_vars.ncols(),
        max_ord,
        n_bins,
        tc_native,
        |bins| build_mixed_discretized_array(&idxs_, discrete_vars, continuous_vars, bins),
    )
}

// =========================================================================
// NEW: Decompositions (PED, PID, GID, Phi-ID, I_dep) for Mixed
// =========================================================================

pub fn local_precompute_sources(
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    crate::core_math::check_subset_size(idxs.len(), None)?;
    let local_all: Vec<usize> = (0..idxs.len()).collect();
    precompute_subsets(
        powerset_nonempty(&local_all),
        idxs,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )
}

fn precompute_subsets(
    subsets: Vec<Vec<usize>>,
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    let mut out = FxHashMap::default();
    for s in subsets {
        let mapped: Vec<usize> = s.iter().map(|&i| idxs[i]).collect();
        let (ptw, _) =
            subset_entropy(&mapped, discrete_vars, continuous_vars, continuous_estimator, k)?;
        out.insert(s, ptw);
    }
    Ok(out)
}

pub fn partial_entropy_decomposition(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    inputs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_mixed_idxs(inputs, discrete_vars, continuous_vars)?;
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    hmin_atoms(
        &idxs,
        |ids| {
            let h = subset_entropy(ids, discrete_vars, continuous_vars, continuous_estimator, k)?.0;
            Ok(HminSource::entropy(crate::spectra::scores(h)))
        },
        atom_row,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    redundancy_function: &str,
    continuous_estimator: &str,
    k: usize,
) -> Result<ContinuousPidOutput, String> {
    if target.is_empty() {
        return Err("PID requires at least one target variable".into());
    }
    crate::core_math::check_indices(
        discrete_vars.nrows() + continuous_vars.nrows(),
        &[inputs, target],
    )?;
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PID supports 2, 3, or 4 inputs.".into());
    }
    let lattice = build_single_lattice(num_inputs)?;

    if redundancy_function == "mmi" {
        let mut mi_cache: FxHashMap<Vec<usize>, f64> = FxHashMap::default();
        for s in powerset_nonempty(&(0..num_inputs).collect::<Vec<_>>()) {
            let rx: Vec<usize> = s.iter().map(|&x| inputs[x]).collect();
            let mi = subset_mutual_information(
                &rx,
                target,
                discrete_vars,
                continuous_vars,
                continuous_estimator,
                k,
            )?
            .1;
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
    resolve_mixed_idxs(Some(&joint), discrete_vars, continuous_vars)?;
    if let Some(rows) = continuous_gaussian_rows(continuous_estimator, discrete_vars, &joint) {
        let (x, y) = rows.split_at(num_inputs);
        return gaussian::partial_information_decomposition(
            x,
            y,
            Some(continuous_vars),
            None,
            redundancy_function,
        );
    }
    let fixed = vec![(0..target.len()).collect()];
    if ratios::applies(continuous_estimator, &joint, discrete_vars.nrows()) {
        let (ptw, avg) = ratios::ipm(
            &lattice,
            (inputs, target),
            &fixed,
            (discrete_vars, continuous_vars),
            (continuous_estimator, k),
            |a| (a, &fixed),
        )?;
        return Ok(ContinuousPidOutput::Ipm(ptw, avg));
    }
    let sources = precompute_subsets(
        crate::core_math::pid_subsets(num_inputs, target.len()),
        &joint,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let sources = sources
        .into_iter()
        .map(|(k, h)| (k, crate::spectra::scores(h)))
        .collect();
    let (ptw, avg) = ipm_atoms(&lattice, &sources, num_inputs, |a| (a, &fixed))?;
    Ok(ContinuousPidOutput::Ipm(ptw, avg))
}

#[allow(clippy::too_many_arguments)]
pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    redundancy_function: &str,
    continuous_estimator: &str,
    k: usize,
) -> Result<ContinuousPhiIdOutput, String> {
    crate::core_math::check_indices(
        discrete_vars.nrows() + continuous_vars.nrows(),
        &[inputs, target],
    )?;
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
                let mi = subset_mutual_information(
                    &rx,
                    &ry,
                    discrete_vars,
                    continuous_vars,
                    continuous_estimator,
                    k,
                )?
                .1;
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
    resolve_mixed_idxs(Some(&joint), discrete_vars, continuous_vars)?;
    if let Some(rows) = continuous_gaussian_rows(continuous_estimator, discrete_vars, &joint) {
        let (x, y) = rows.split_at(num_inputs);
        return gaussian::integrated_information_decomposition(
            x,
            y,
            Some(continuous_vars),
            None,
            redundancy_function,
        );
    }
    if ratios::applies(continuous_estimator, &joint, discrete_vars.nrows()) {
        let targets = powerset_nonempty(&(0..num_target).collect::<Vec<_>>());
        let (ptw, avg) = ratios::ipm(
            &lattice,
            (inputs, target),
            &targets,
            (discrete_vars, continuous_vars),
            (continuous_estimator, k),
            |a| (&a.0, &a.1),
        )?;
        return Ok(ContinuousPhiIdOutput::Ipm(ptw, avg));
    }
    let sources = local_precompute_sources(
        &joint,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let sources = sources
        .into_iter()
        .map(|(k, h)| (k, crate::spectra::scores(h)))
        .collect();
    let (ptw, avg) = ipm_atoms(&lattice, &sources, num_inputs, |a| (&a.0, &a.1))?;
    Ok(ContinuousPhiIdOutput::Ipm(ptw, avg))
}

#[allow(clippy::too_many_arguments)]
pub fn generalized_information_decomposition(
    inputs: Option<&[usize]>,
    discrete_posterior: &ArrayView2<i64>,
    continuous_posterior: &ArrayView2<f64>,
    discrete_prior: &ArrayView2<i64>,
    continuous_prior: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_mixed_idxs(inputs, discrete_posterior, continuous_posterior)?;
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("GID supports 2, 3, or 4 inputs.".into());
    }
    hmin_atoms(
        &idxs,
        |ids| {
            let (post, prior, _) = paired_local_entropies_subset(
                ids,
                discrete_posterior,
                continuous_posterior,
                discrete_prior,
                continuous_prior,
                continuous_estimator,
                k,
            )?;
            Ok(HminSource::paired(post, prior))
        },
        atom_row,
    )
}

/// NEW: I_dep Partial Information Decomposition for Mixed discrete-continuous systems.
#[allow(clippy::too_many_arguments)]
pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
    n_bins: Option<usize>,
    seed: u64,
) -> Result<IDepResult, String> {
    if n_bins.is_some_and(|n| n < 2) {
        return Err("n_bins must be at least 2.".into());
    }
    let n_d = discrete_vars.nrows();
    let n_samples = continuous_vars.ncols();
    validate_estimator(continuous_estimator)?;
    let ids = [input_0, input_1, target].concat();
    resolve_mixed_idxs(Some(&ids), discrete_vars, continuous_vars)?;
    if input_0.is_empty()
        || input_1.is_empty()
        || target.is_empty()
        || ids.iter().enumerate().any(|(i, v)| ids[..i].contains(v))
    {
        return Err("I_dep requires nonempty, disjoint groups".into());
    }
    if let Some(g) = gaussian_ratio(continuous_estimator, discrete_vars, continuous_vars, &ids)? {
        let count = |s: &[usize]| s.iter().filter(|&&i| i >= n_d).count();
        let n0 = count(input_0);
        let n01 = n0 + count(input_1);
        let a: Vec<_> = (0..n0).collect();
        let b: Vec<_> = (n0..n01).collect();
        let y: Vec<_> = (n01..g.data.nrows()).collect();
        if a.is_empty() || b.is_empty() || y.is_empty() {
            return Ok(IDepResult {
                unq0: g.information(&a, &y, &[])?,
                unq1: g.information(&b, &y, &[])?,
                red: 0.0,
                syn: 0.0,
            });
        }
        return gaussian::idep_partial_information_decomposition(
            &a,
            &b,
            &y,
            g.precomputed().as_ref(),
            Some(&g.data.view()),
        );
    }
    if ids.iter().all(|&i| i < n_d) {
        // Discrete selections have an exact dependency-lattice solution.
        let dist = discrete::construct_joint_distribution(discrete_vars);
        let pid =
            discrete::idep_partial_information_decomposition(input_0, input_1, target, &dist)?;
        return Ok(IDepResult {
            unq0: pid.unq0 * LOG_2,
            unq1: pid.unq1 * LOG_2,
            syn: pid.syn * LOG_2,
            red: pid.red * LOG_2,
        });
    }
    let mi_x0_y = subset_mutual_information(
        input_0,
        target,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?
    .1;
    let mi_x1_y = subset_mutual_information(
        input_1,
        target,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?
    .1;
    // Keep the better measured source and target together. A tie uses
    // the same orientation even when the caller swaps the two groups.
    let (weak, strong) = if mi_x0_y < mi_x1_y || (mi_x0_y == mi_x1_y && input_0 < input_1) {
        (input_0, input_1)
    } else {
        (input_1, input_0)
    };
    let x01 = [weak, strong].concat();
    let mi_x01_y = subset_mutual_information(
        &x01,
        target,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?
    .1;
    let weak_mi = mi_x0_y.min(mi_x1_y);
    let observed = mi_x01_y - mi_x0_y.max(mi_x1_y);
    if weak_mi == 0.0 {
        // A predictor with no information on its own can still contribute
        // synergy. Both unique-to-that-source and redundant MI are zero.
        return Ok(IDepResult {
            unq0: mi_x0_y,
            unq1: mi_x1_y,
            red: 0.0,
            syn: observed,
        });
    }

    // Approximate the conditional product P(A|Y)P(B|Y)P(Y).
    let tgt_d: Vec<usize> = target.iter().copied().filter(|&i| i < n_d).collect();
    let tgt_c: Vec<usize> = target
        .iter()
        .copied()
        .filter(|&i| i >= n_d)
        .map(|i| i - n_d)
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_repeats = 3usize;
    let mut edge_sum = 0.0;

    // Precompute donor pools per sample
    let groups_y: Vec<Vec<usize>> = if tgt_d.is_empty() {
        vec![(0..n_samples).collect()]
    } else {
        let dy = select_discrete_rows(discrete_vars, &tgt_d);
        group_discrete_states(&dy.view())
            .into_iter()
            .map(|(_, cols)| cols)
            .collect()
    };

    // For each group, if tgt_c is non-empty, build a KD-tree over continuous target values in that group
    let mut donor_lists: Vec<Vec<usize>> = vec![Vec::new(); n_samples];
    if !tgt_c.is_empty() {
        let target_rows = subrows(continuous_vars, &tgt_c);
        for cols in &groups_y {
            let cy = gather_continuous_cols(&target_rows.view(), cols);
            let k_res = k.max(5).min(cols.len().saturating_sub(1)).max(1);
            if cols.len() <= 1 {
                donor_lists[cols[0]] = vec![cols[0]];
            } else {
                let tree = KdTree::from_cols(&cy.view());
                let (_, nbs) = tree.query_batch_knn(&cy.view(), k_res + 1, f64::INFINITY);
                for (pos, &col) in cols.iter().enumerate() {
                    donor_lists[col] = nbs
                        .row(pos)
                        .iter()
                        .copied()
                        .filter(|&i| i != pos)
                        .take(k_res)
                        .map(|i| cols[i])
                        .collect();
                }
            }
        }
    }

    for _ in 0..n_repeats {
        let mut d_res = discrete_vars.to_owned();
        let mut c_res = continuous_vars.to_owned();
        let mut donors: Vec<_> = (0..n_samples).collect();
        if tgt_c.is_empty() {
            // A permutation within each class preserves both source-target
            // marginals exactly, including their empirical sample counts.
            for cols in &groups_y {
                let mut perm = cols.clone();
                perm.shuffle(&mut rng);
                for (&t, donor) in cols.iter().zip(perm) {
                    donors[t] = donor;
                }
            }
        } else {
            donors = knn::permuted_neighbors(&donor_lists, &mut rng);
        }
        for (t, donor) in donors.into_iter().enumerate() {
            for &idx in weak {
                if idx < n_d {
                    d_res[[idx, t]] = discrete_vars[[idx, donor]];
                } else {
                    c_res[[idx - n_d, t]] = continuous_vars[[idx - n_d, donor]];
                }
            }
        }
        // Measure the edge entirely in the simulated law. In particular,
        // nearest-neighbor draws need not reproduce the original margins.
        edge_sum += conditional_mutual_information(
            weak,
            target,
            strong,
            &d_res.view(),
            &c_res.view(),
            continuous_estimator,
            k,
        )?
        .1;
    }
    let edge_i = edge_sum / n_repeats as f64;

    // Edge k: I_{Q_pair} = mi_x01_y - I_C^(3)(macro X0, macro X1, macro Y)
    let all_vars = [weak, strong, target].concat();
    let bins = n_bins.unwrap_or_else(|| {
        ((n_samples as f64 / 30.0)
            .powf(1.0 / (all_vars.len() as f64))
            .floor() as usize)
            .clamp(3, 6)
    });
    let q_arr = build_mixed_discretized_array(&all_vars, discrete_vars, continuous_vars, bins);
    let loss = discrete::binned_dependency_loss(&q_arr.view(), weak.len(), strong.len(), mi_x01_y)?;
    IDepResult::from_sampled_edges(mi_x0_y, mi_x1_y, observed, edge_i, loss)
}

// =========================================================================
// Alpha-synergy decomposition for Mixed
// =========================================================================

// Forward a continuous projection only when no latent class label
// remains. Constant discrete variables still count as sources in a
// spectrum, so only this all-continuous case can drop the label rows.
fn continuous_gaussian_rows(
    estimator: &str,
    discrete: &ArrayView2<i64>,
    ids: &[usize],
) -> Option<Vec<usize>> {
    if ids.iter().any(|&i| i < discrete.nrows()) {
        return None;
    }
    gaussian_rows(estimator, discrete, ids)
}

#[allow(clippy::too_many_arguments)]
pub fn alpha_synergistic_entropy(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, f64), String> {
    let selected = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    if let Some(rows) = continuous_gaussian_rows(continuous_estimator, discrete_vars, &selected) {
        return gaussian::alpha_synergistic_entropy(
            continuous_vars,
            None,
            Some(&rows),
            alpha,
            num_samples,
            definition,
            seed,
        );
    }
    let ids = &selected;
    let spectrum = Spectrum::new(ids, continuous_vars.ncols(), num_samples, definition, seed)?;
    spectrum.alpha(alpha, |s| {
        subset_entropy(s, discrete_vars, continuous_vars, continuous_estimator, k)
            .map(|r| crate::spectra::scores(r.0))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn partial_entropy_spectra(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let selected = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    if let Some(rows) = continuous_gaussian_rows(continuous_estimator, discrete_vars, &selected) {
        return gaussian::partial_entropy_spectra(
            continuous_vars,
            None,
            Some(&rows),
            num_samples,
            definition,
            seed,
        );
    }
    let ids = &selected;
    let spectrum = Spectrum::new(ids, continuous_vars.ncols(), num_samples, definition, seed)?;
    spectrum.entropy(|s| {
        subset_entropy(s, discrete_vars, continuous_vars, continuous_estimator, k)
            .map(|r| crate::spectra::scores(r.0))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn partial_kullback_leibler_spectra(
    discrete_posterior: &ArrayView2<i64>,
    continuous_posterior: &ArrayView2<f64>,
    discrete_prior: &ArrayView2<i64>,
    continuous_prior: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let ids = resolve_mixed_idxs(idxs, discrete_posterior, continuous_posterior)?;
    let spectrum = Spectrum::new(
        &ids,
        continuous_posterior.ncols(),
        num_samples,
        definition,
        seed,
    )?;
    spectrum.divergence(|s| {
        paired_local_entropies_subset(
            s,
            discrete_posterior,
            continuous_posterior,
            discrete_prior,
            continuous_prior,
            continuous_estimator,
            k,
        )
        .map(|(p, q, _)| (p, q))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn partial_total_correlation_spectra(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let selected = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    if let Some(rows) = continuous_gaussian_rows(continuous_estimator, discrete_vars, &selected) {
        return gaussian::partial_total_correlation_spectra(
            continuous_vars,
            None,
            Some(&rows),
            num_samples,
            definition,
            seed,
        );
    }
    let ids = &selected;
    let spectrum = Spectrum::new(ids, continuous_vars.ncols(), num_samples, definition, seed)?;
    spectrum.total_correlation(|s| {
        subset_entropy(s, discrete_vars, continuous_vars, continuous_estimator, k)
            .map(|r| crate::spectra::scores(r.0))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn partial_information_spectra(
    inputs: &[usize],
    target: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    num_samples: Option<usize>,
    definition: &str,
    continuous_estimator: &str,
    k: usize,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let joint = [inputs, target].concat();
    resolve_mixed_idxs(Some(&joint), discrete_vars, continuous_vars)?;
    if let Some(rows) = continuous_gaussian_rows(continuous_estimator, discrete_vars, &joint) {
        let (x, y) = rows.split_at(inputs.len());
        return gaussian::partial_information_spectra(
            x,
            y,
            continuous_vars,
            None,
            num_samples,
            definition,
            seed,
        );
    }
    let ids = inputs;
    let spectrum = Spectrum::new(ids, continuous_vars.ncols(), num_samples, definition, seed)?;
    spectrum.information(target, |s| {
        subset_entropy(s, discrete_vars, continuous_vars, continuous_estimator, k)
            .map(|r| crate::spectra::scores(r.0))
    })
}

// =========================================================================
// NEW: Temporal Information Rates for Mixed Discrete-Continuous Time Series
// =========================================================================

struct MixedWindow {
    d: Array2<i64>,
    c: Array2<f64>,
    // Original variable and history offset of each embedded row.
    rows: Vec<(usize, usize)>,
}

impl MixedWindow {
    fn select(&self, ids: &[usize], offset: impl Fn(usize) -> bool) -> Vec<usize> {
        self.rows
            .iter()
            .enumerate()
            .filter_map(|(i, &(v, t))| (offset(t) && ids.contains(&v)).then_some(i))
            .collect()
    }

    fn information(
        &self,
        x: &[usize],
        y: &[usize],
        z: &[usize],
        method: &str,
        k: usize,
    ) -> Result<(Array2<f64>, f64), String> {
        let cmi = |a: &[usize], b: &[usize], given: &[usize]| {
            conditional_mutual_information(a, b, given, &self.d.view(), &self.c.view(), method, k)
        };
        let all = |g: &[usize]| self.select(g, |_| true);
        let past = |g: &[usize]| self.select(g, |t| t > 0);
        let now = |g: &[usize]| self.select(g, |t| t == 0);
        if z.is_empty() {
            // I(X+,Y+) - I(X-,Y-) by the chain rule, where + includes
            // the current observation and - contains only past values.
            let (a, ma) = cmi(&now(x), &all(y), &past(x))?;
            let (b, mb) = cmi(&past(x), &now(y), &past(y))?;
            Ok((a + b, ma + mb))
        } else {
            // The conditioning set also gains its current value. The
            // difference in conditional information can have either sign.
            let (a, ma) = cmi(&all(x), &all(y), &all(z))?;
            let (b, mb) = cmi(&past(x), &past(y), &past(z))?;
            Ok((a - b, ma - mb))
        }
    }
}

fn delay_embed_mixed(
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    mixture: bool,
) -> Result<MixedWindow, String> {
    let n_d = discrete_vars.nrows();
    let total = continuous_vars.ncols();
    if idxs.iter().any(|&i| i >= n_d + continuous_vars.nrows()) {
        return Err("Mixed variable index out of range".into());
    }
    if lag == 0 || lag >= total.saturating_sub(1) {
        return Err("lag must be >= 1 and < n_samples - 1".into());
    }
    let n = total - lag;
    let d_sel: Vec<usize> = idxs.iter().copied().filter(|&i| i < n_d).collect();
    let c_sel: Vec<usize> = idxs
        .iter()
        .copied()
        .filter(|&i| i >= n_d)
        .map(|i| i - n_d)
        .collect();

    // Both H(present,past) and H(past) are projections of the same
    // time-window law. Retain the latent labels when a mixture density
    // is required, even if the requested marginal is continuous only.
    let d_fit: Vec<_> = if mixture && !c_sel.is_empty() {
        (0..n_d).collect()
    } else {
        d_sel.clone()
    };
    let kd = d_fit.len();
    let kc = c_sel.len();
    let mut d_emb = Array2::<i64>::zeros((kd * (1 + lag), n));
    let mut c_emb = Array2::<f64>::zeros((kc * (1 + lag), n));

    for t in 0..n {
        let cur = t + lag;
        for (i, &row) in d_fit.iter().enumerate() {
            d_emb[[i, t]] = discrete_vars[[row, cur]];
            for l in 1..=lag {
                d_emb[[l * kd + i, t]] = discrete_vars[[row, cur - l]];
            }
        }
        for (i, &row) in c_sel.iter().enumerate() {
            c_emb[[i, t]] = continuous_vars[[row, cur]];
            for l in 1..=lag {
                c_emb[[l * kc + i, t]] = continuous_vars[[row, cur - l]];
            }
        }
    }

    let mut rows = Vec::with_capacity(d_emb.nrows() + c_emb.nrows());
    for t in 0..=lag {
        rows.extend(d_fit.iter().map(|&i| (i, t)));
    }
    for t in 0..=lag {
        rows.extend(c_sel.iter().map(|&i| (i + n_d, t)));
    }
    Ok(MixedWindow {
        d: d_emb,
        c: c_emb,
        rows,
    })
}

pub fn shannon_entropy_rate(
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    let window = delay_embed_mixed(
        &idxs_,
        discrete_vars,
        continuous_vars,
        lag,
        continuous_estimator == "gaussian_mixture",
    )?;
    let entropy = |s: &[usize]| {
        subset_entropy(
            s,
            &window.d.view(),
            &window.c.view(),
            continuous_estimator,
            k,
        )
    };
    let (h_all_p, h_all_a) = entropy(&window.select(&idxs_, |_| true))?;
    let (h_past_p, h_past_a) = entropy(&window.select(&idxs_, |t| t > 0))?;
    Ok((h_all_p - h_past_p, h_all_a - h_past_a))
}

#[allow(clippy::too_many_arguments)]
pub fn mutual_information_rate(
    idxs_x: &[usize],
    idxs_y: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let joint = [idxs_x, idxs_y].concat();
    if ratios::applies(continuous_estimator, &joint, discrete_vars.nrows()) {
        resolve_mixed_idxs(Some(&joint), discrete_vars, continuous_vars)?;
        let window = delay_embed_mixed(
            &joint,
            discrete_vars,
            continuous_vars,
            lag,
            continuous_estimator == "gaussian_mixture",
        )?;
        return window.information(idxs_x, idxs_y, &[], continuous_estimator, k);
    }
    let (hx_p, hx_a) = shannon_entropy_rate(
        Some(idxs_x),
        discrete_vars,
        continuous_vars,
        lag,
        continuous_estimator,
        k,
    )?;
    let (hy_p, hy_a) = shannon_entropy_rate(
        Some(idxs_y),
        discrete_vars,
        continuous_vars,
        lag,
        continuous_estimator,
        k,
    )?;
    let (hxy_p, hxy_a) = shannon_entropy_rate(
        Some(&joint),
        discrete_vars,
        continuous_vars,
        lag,
        continuous_estimator,
        k,
    )?;
    Ok((hx_p + hy_p - hxy_p, hx_a + hy_a - hxy_a))
}

pub fn total_correlation_rate(
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    if idxs_.len() >= 2 && ratios::applies(continuous_estimator, &idxs_, discrete_vars.nrows()) {
        let window = delay_embed_mixed(
            &idxs_,
            discrete_vars,
            continuous_vars,
            lag,
            continuous_estimator == "gaussian_mixture",
        )?;
        return ratios::chain(&idxs_, window.c.ncols(), None, |x, y, z| {
            window.information(x, y, z, continuous_estimator, k)
        });
    }
    let (h_all_p, h_all_a) = shannon_entropy_rate(
        Some(&idxs_),
        discrete_vars,
        continuous_vars,
        lag,
        continuous_estimator,
        k,
    )?;
    let mut sum_p = Array2::<f64>::zeros(h_all_p.raw_dim());
    let mut sum_a = 0.0;
    for &i in &idxs_ {
        let (hi_p, hi_a) = shannon_entropy_rate(
            Some(&[i]),
            discrete_vars,
            continuous_vars,
            lag,
            continuous_estimator,
            k,
        )?;
        sum_p += &hi_p;
        sum_a += hi_a;
    }
    Ok((sum_p - h_all_p, sum_a - h_all_a))
}

fn delta_k_rate(
    order_k: i64,
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars)?;
    if idxs_.len() >= 2 && ratios::applies(continuous_estimator, &idxs_, discrete_vars.nrows()) {
        let window = delay_embed_mixed(
            &idxs_,
            discrete_vars,
            continuous_vars,
            lag,
            continuous_estimator == "gaussian_mixture",
        )?;
        return ratios::chain(&idxs_, window.c.ncols(), Some(order_k), |x, y, z| {
            window.information(x, y, z, continuous_estimator, k)
        });
    }
    let n = idxs_.len();
    let mut marg_p = Vec::with_capacity(n);
    let mut marg_a = Vec::with_capacity(n);
    for &i in &idxs_ {
        let (hp, ha) = shannon_entropy_rate(
            Some(&[i]),
            discrete_vars,
            continuous_vars,
            lag,
            continuous_estimator,
            k,
        )?;
        marg_p.push(hp);
        marg_a.push(ha);
    }
    if n == 0 {
        return Err("Select at least one variable".into());
    }
    let mut sum_marg_p = Array2::<f64>::zeros(marg_p[0].raw_dim());
    let mut sum_marg_a = 0.0;
    for i in 0..n {
        sum_marg_p += &marg_p[i];
        sum_marg_a += marg_a[i];
    }
    let (h_whole_p, h_whole_a) = shannon_entropy_rate(
        Some(&idxs_),
        discrete_vars,
        continuous_vars,
        lag,
        continuous_estimator,
        k,
    )?;
    let tc_whole_p = &sum_marg_p - &h_whole_p;
    let tc_whole_a = sum_marg_a - h_whole_a;

    let coeff = n as f64 - order_k as f64;
    let mut ptw = tc_whole_p * coeff;
    let mut avg = tc_whole_a * coeff;

    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        let (hr_p, hr_a) = shannon_entropy_rate(
            Some(&rem),
            discrete_vars,
            continuous_vars,
            lag,
            continuous_estimator,
            k,
        )?;
        let tc_r_p = &sum_marg_p - &marg_p[i] - &hr_p;
        let tc_r_a = (sum_marg_a - marg_a[i]) - hr_a;
        ptw -= &tc_r_p;
        avg -= tc_r_a;
    }
    Ok((ptw, avg))
}

pub fn dual_total_correlation_rate(
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    delta_k_rate(1, idxs, discrete_vars, continuous_vars, lag, continuous_estimator, k)
}

pub fn s_information_rate(
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    delta_k_rate(0, idxs, discrete_vars, continuous_vars, lag, continuous_estimator, k)
}

pub fn o_information_rate(
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let (ptw, avg) =
        delta_k_rate(2, idxs, discrete_vars, continuous_vars, lag, continuous_estimator, k)?;
    Ok((-ptw, -avg))
}
