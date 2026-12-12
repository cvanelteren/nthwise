use crate::core_math::{
    binom, combinations, cov_matrix, digamma, multivariate_normal_logpdf, powerset_nonempty,
    quantile_discretize, subrows, LOG_2,
};
use crate::discrete::{self, IDepResult};
use crate::gaussian::{
    hmin_differential_redundancy, ipm_differential_redundancy_phiid,
    ipm_differential_redundancy_pid, ContinuousPhiIdOutput, ContinuousPidOutput,
};
use crate::kdtree::KdTree;
use crate::knn;
use crate::lattices::{
    build_product_lattice, build_single_lattice, mobius_inversion_scalar, mobius_inversion_vec,
    Atom,
};
use crate::neural::{self, FlowConfig, TrainConfig};
use ndarray::{Array2, ArrayView2};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};

fn validate_estimator(est: &str) -> Result<(), String> {
    if !matches!(est, "gaussian" | "gaussian_mixture" | "knn" | "neural") {
        return Err("Choose 'gaussian', 'gaussian_mixture', 'knn', or 'neural'.".into());
    }
    Ok(())
}

fn group_discrete_states(discrete_vars: &ArrayView2<i64>) -> Vec<(Vec<i64>, Vec<usize>)> {
    let (n_d, n_samples) = discrete_vars.dim();
    let mut map: FxHashMap<Vec<i64>, Vec<usize>> = FxHashMap::default();
    for t in 0..n_samples {
        let mut s = Vec::with_capacity(n_d);
        for v in 0..n_d {
            s.push(discrete_vars[[v, t]]);
        }
        map.entry(s).or_default().push(t);
    }
    let mut groups: Vec<(Vec<i64>, Vec<usize>)> = map.into_iter().collect();
    groups.sort_by(|a, b| a.0.cmp(&b.0));
    groups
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

fn gaussian_scores(fit: &ArrayView2<f64>, eval: &ArrayView2<f64>) -> Result<Vec<f64>, String> {
    if fit.ncols() <= fit.nrows() {
        return Err("Each Gaussian state needs more samples than continuous dimensions".into());
    }
    let mean: Vec<_> = fit
        .rows()
        .into_iter()
        .map(|r| r.sum() / fit.ncols() as f64)
        .collect();
    let cov = cov_matrix(fit, 0.0);
    multivariate_normal_logpdf(eval, &mean, &cov.view(), false)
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
) -> Result<Array2<f64>, String> {
    let eval_proj = select_discrete_rows(eval_d, d_idxs);
    let queries: FxHashMap<_, _> = group_discrete_states(&eval_proj.view())
        .into_iter()
        .collect();
    let fit = subrows(fit_c, c_idxs);
    let eval = subrows(eval_c, c_idxs);
    let mut logp = Array2::from_elem((1, eval.ncols()), f64::NEG_INFINITY);
    let mut supported = FxHashSet::default();
    for (state, cols) in group_discrete_states(fit_d) {
        let projected: Vec<_> = d_idxs.iter().map(|&i| state[i]).collect();
        let Some(query_cols) = queries.get(&projected) else { continue };
        supported.insert(projected);
        let component = gather_continuous_cols(&fit.view(), &cols);
        let observations = gather_continuous_cols(&eval.view(), query_cols);
        let scores = gaussian_scores(&component.view(), &observations.view())?;
        let weight = (cols.len() as f64 / fit.ncols() as f64).ln();
        for (&col, score) in query_cols.iter().zip(scores) {
            let x = logp[[0, col]];
            let y = weight + score;
            if y != f64::NEG_INFINITY {
                logp[[0, col]] = x.max(y) + (-(x - y).abs()).exp().ln_1p();
            }
        }
    }
    if supported.len() != queries.len() {
        return Err("The discrete support of the prior must include the posterior".into());
    }
    Ok(-logp)
}

fn continuous_entropy(
    c_vars: &ArrayView2<f64>,
    estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let n = c_vars.ncols();
    if c_vars.nrows() == 0 {
        return Ok((Array2::zeros((1, n)), 0.0));
    }
    if n < 2 {
        return Err("Each discrete state needs at least two continuous observations".into());
    }
    match estimator {
        "gaussian" | "gaussian_mixture" => {
            let scores = gaussian_scores(c_vars, c_vars)?;
            let ptw = -Array2::from_shape_vec((1, n), scores).map_err(|e| e.to_string())?;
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

    if idxs.iter().any(|&i| i >= n_d + continuous_vars.nrows()) {
        return Err("Mixed variable index out of range".into());
    }
    let d_idxs: Vec<usize> = idxs.iter().copied().filter(|&i| i < n_d).collect();
    let c_idxs: Vec<usize> = idxs
        .iter()
        .copied()
        .filter(|&i| i >= n_d)
        .map(|i| i - n_d)
        .collect();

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
    validate_estimator(continuous_estimator)?;

    let n_samples = continuous_vars.ncols();
    let nf = n_samples as f64;
    let groups = group_discrete_states(discrete_vars);

    let mut ptw = Array2::<f64>::zeros((1, n_samples));
    let mut avg = 0.0;
    let mut cond_ent = 0.0;

    for (_, cols) in groups {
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
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    let (hx_p, hx_a) = subset_entropy(idxs_x, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hy_p, hy_a) = subset_entropy(idxs_y, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hxy_p, hxy_a) =
        subset_entropy(&joint, discrete_vars, continuous_vars, continuous_estimator, k)?;
    Ok((hx_p + hy_p - hxy_p, hx_a + hy_a - hxy_a))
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
    let mut xz = Vec::with_capacity(idxs_x.len() + idxs_z.len());
    xz.extend_from_slice(idxs_x);
    xz.extend_from_slice(idxs_z);
    let mut yz = Vec::with_capacity(idxs_y.len() + idxs_z.len());
    yz.extend_from_slice(idxs_y);
    yz.extend_from_slice(idxs_z);
    let mut xyz = Vec::with_capacity(idxs_x.len() + idxs_y.len() + idxs_z.len());
    xyz.extend_from_slice(idxs_x);
    xyz.extend_from_slice(idxs_y);
    xyz.extend_from_slice(idxs_z);

    let (hxz_p, hxz_a) = subset_entropy(&xz, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hyz_p, hyz_a) = subset_entropy(&yz, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hz_p, hz_a) = subset_entropy(idxs_z, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (hxyz_p, hxyz_a) =
        subset_entropy(&xyz, discrete_vars, continuous_vars, continuous_estimator, k)?;
    Ok((hxz_p + hyz_p - hz_p - hxyz_p, hxz_a + hyz_a - hz_a - hxyz_a))
}

/// Compute paired local entropies `(h_post, h_prior)` on posterior samples for a unified subset `idxs`,
/// such that `h_prior - h_post == local KL divergence` and `mean(h_prior - h_post) == D_KL(P || Q)`.
fn paired_local_entropies_subset(
    idxs: &[usize],
    d_post: &ArrayView2<i64>,
    c_post: &ArrayView2<f64>,
    d_prior: &ArrayView2<i64>,
    c_prior: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, Array2<f64>), String> {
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

    let d_idxs: Vec<usize> = idxs.iter().copied().filter(|&i| i < n_d).collect();
    let c_idxs: Vec<usize> = idxs
        .iter()
        .copied()
        .filter(|&i| i >= n_d)
        .map(|i| i - n_d)
        .collect();

    if continuous_estimator == "gaussian_mixture" && !c_idxs.is_empty() && d_idxs.len() < n_d {
        return Ok((
            mixture_surprisal(d_post, c_post, d_post, c_post, &d_idxs, &c_idxs)?,
            mixture_surprisal(d_prior, c_prior, d_post, c_post, &d_idxs, &c_idxs)?,
        ));
    }
    let eval_cont_pair = |cp: &ArrayView2<f64>, cq: &ArrayView2<f64>| -> Result<(Vec<f64>, Vec<f64>), String> {
        let dim = cp.nrows();
        let np = cp.ncols();
        let nq = cq.ncols();
        if dim == 0 {
            return Ok((vec![0.0; np], vec![0.0; np]));
        }
        if np < 2 || (continuous_estimator != "knn" && nq < 2) {
            return Err("Too few observations to estimate a conditional density".into());
        }
        match continuous_estimator {
            "gaussian" | "gaussian_mixture" => {
                let lp = gaussian_scores(cp, cp)?;
                let lq = gaussian_scores(cq, cp)?;
                Ok((lp.into_iter().map(|v| -v).collect(), lq.into_iter().map(|v| -v).collect()))
            }
            "knn" => {
                if k == 0 {
                    return Err("k must be positive".into());
                }
                let k_p = k.min(np - 1);
                let k_q = k.min(nq);
                let tree_p = KdTree::from_cols(cp);
                let tree_q = KdTree::from_cols(cq);
                let (dp, _) = tree_p.query_batch_knn(cp, k_p + 1, f64::INFINITY);
                let (dq, _) = tree_q.query_batch_knn(cp, k_q, f64::INFINITY);
                let psi_kp = digamma(k_p as f64);
                let psi_kq = digamma(k_q as f64);
                if (0..np).any(|i| dp[[i, k_p]] <= 0.0 || dq[[i, k_q - 1]] <= 0.0) {
                    return Err(
                        "KNN divergence requires positive within- and cross-sample radii".into(),
                    );
                }
                let ln_np1 = ((np - 1) as f64).ln();
                let ln_nq = (nq as f64).ln();
                let df = dim as f64;
                let hp: Vec<f64> = (0..np)
                    .map(|i| -psi_kp + ln_np1 + df * (LOG_2 + dp[[i, k_p]].ln()))
                    .collect();
                let hq: Vec<f64> = (0..np)
                    .map(|i| -psi_kq + ln_nq + df * (LOG_2 + dq[[i, k_q - 1]].ln()))
                    .collect();
                Ok((hp, hq))
            }
            "neural" => {
                let cp_t = cp.t().to_owned();
                let cq_t = cq.t().to_owned();
                let all: Vec<usize> = (0..dim).collect();
                let (hp_1d, _, _) = neural::differential_entropy(
                    &all,
                    &cp_t.view(),
                    Some(&cp_t.view()),
                    &FlowConfig::default(),
                    &TrainConfig::default(),
                );
                let (hq_1d, _, _) = neural::differential_entropy(
                    &all,
                    &cq_t.view(),
                    Some(&cp_t.view()),
                    &FlowConfig::default(),
                    &TrainConfig::default(),
                );
                Ok((hp_1d.to_vec(), hq_1d.to_vec()))
            }
            _ => Err(format!("Unknown estimator {}", continuous_estimator)),
        }
    };

    if d_idxs.is_empty() {
        let cp = subrows(c_post, &c_idxs);
        let cq = subrows(c_prior, &c_idxs);
        let (hp, hq) = eval_cont_pair(&cp.view(), &cq.view())?;
        return Ok((
            Array2::from_shape_vec((1, n_post), hp).map_err(|e| e.to_string())?,
            Array2::from_shape_vec((1, n_post), hq).map_err(|e| e.to_string())?,
        ));
    }

    let dp_sub = select_discrete_rows(d_post, &d_idxs);
    let dq_sub = select_discrete_rows(d_prior, &d_idxs);
    let groups_p = group_discrete_states(&dp_sub.view());
    let groups_q_map: FxHashMap<Vec<i64>, Vec<usize>> =
        group_discrete_states(&dq_sub.view()).into_iter().collect();

    let mut h_post = Array2::<f64>::zeros((1, n_post));
    let mut h_prior = Array2::<f64>::zeros((1, n_post));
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

    for (state, cols_p) in groups_p {
        let cols_q = groups_q_map.get(&state).ok_or_else(|| {
            "The discrete support of the prior must be a superset of the posterior.".to_string()
        })?;
        let p_prob = (cols_p.len() as f64) / np_f;
        let q_prob = (cols_q.len() as f64) / nq_f;
        let hd_p = -p_prob.ln();
        let hd_q = -q_prob.ln();

        if let (Some(cp_a), Some(cq_a)) = (&cp_all, &cq_all) {
            let cp_cond = gather_continuous_cols(&cp_a.view(), &cols_p);
            let cq_cond = gather_continuous_cols(&cq_a.view(), cols_q);
            let (hc_p, hc_q) = eval_cont_pair(&cp_cond.view(), &cq_cond.view())?;
            for (pos, &col) in cols_p.iter().enumerate() {
                h_post[[0, col]] = hd_p + hc_p[pos];
                h_prior[[0, col]] = hd_q + hc_q[pos];
            }
        } else {
            for &col in &cols_p {
                h_post[[0, col]] = hd_p;
                h_prior[[0, col]] = hd_q;
            }
        }
    }

    Ok((h_post, h_prior))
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
    let (hp, hq) = paired_local_entropies_subset(
        &all_idxs,
        discrete_posterior,
        continuous_posterior,
        discrete_prior,
        continuous_prior,
        continuous_estimator,
        k,
    )?;
    let ptw = hq - hp;
    let avg = ptw.iter().sum::<f64>() / (ptw.ncols() as f64);
    Ok((ptw, avg))
}

// =========================================================================
// NEW: Multivariate MI for Mixed (TC, DTC, S, O, Co, Desc, TSE, Connected Info)
// =========================================================================

fn resolve_mixed_idxs(
    idxs: Option<&[usize]>,
    d: &ArrayView2<i64>,
    c: &ArrayView2<f64>,
) -> Vec<usize> {
    match idxs {
        Some(s) => s.to_vec(),
        None => (0..(d.nrows() + c.nrows())).collect(),
    }
}

pub fn total_correlation(
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n_samples = continuous_vars.ncols();
    if idxs_.len() <= 1 {
        return Ok((Array2::<f64>::zeros((1, n_samples)), 0.0));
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n = idxs_.len();
    let n_samples = continuous_vars.ncols();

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

    let coeff = (n as i64 - order_k) as f64;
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n_samples = continuous_vars.ncols();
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n = idxs_.len();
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n = idxs_.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    let tc_native =
        total_correlation(discrete_vars, continuous_vars, Some(&idxs_), continuous_estimator, k)?.1;
    if n == 2 {
        return Ok(vec![tc_native]);
    }
    let n_samples = continuous_vars.ncols();
    let bins = n_bins.unwrap_or_else(|| {
        ((n_samples as f64 / 25.0).powf(1.0 / (n as f64)).floor() as usize).clamp(3, 8)
    });
    let q_arr = build_mixed_discretized_array(&idxs_, discrete_vars, continuous_vars, bins);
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
// NEW: Decompositions (PED, PID, GID, Phi-ID, I_dep) for Mixed
// =========================================================================

pub fn local_precompute_sources(
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    continuous_estimator: &str,
    k: usize,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    let local_all: Vec<usize> = (0..idxs.len()).collect();
    let mut out = FxHashMap::default();
    for s in powerset_nonempty(&local_all) {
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
    let idxs = resolve_mixed_idxs(inputs, discrete_vars, continuous_vars);
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    let sources = local_precompute_sources(
        &idxs,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let lattice = build_single_lattice(num_inputs)?;
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let n_samples = continuous_vars.ncols();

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
    let sources = local_precompute_sources(
        &joint,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_pid(atom, num_inputs, target.len(), &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let n_samples = continuous_vars.ncols();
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
    let sources = local_precompute_sources(
        &joint,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_phiid(atom, num_inputs, num_target, &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let n_samples = continuous_vars.ncols();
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
    let idxs = resolve_mixed_idxs(inputs, discrete_posterior, continuous_posterior);
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("GID supports 2, 3, or 4 inputs.".into());
    }
    let local_all: Vec<usize> = (0..num_inputs).collect();
    let mut src_post = FxHashMap::default();
    let mut src_prior = FxHashMap::default();
    for s in powerset_nonempty(&local_all) {
        let mapped: Vec<usize> = s.iter().map(|&i| idxs[i]).collect();
        let (hp, hq) = paired_local_entropies_subset(
            &mapped,
            discrete_posterior,
            continuous_posterior,
            discrete_prior,
            continuous_prior,
            continuous_estimator,
            k,
        )?;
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
    let n_samples = continuous_posterior.ncols();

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
    if input_0
        .iter()
        .chain(input_1)
        .chain(target)
        .all(|&i| i < n_d)
    {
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
    let mut x01 = Vec::with_capacity(input_0.len() + input_1.len());
    x01.extend_from_slice(input_0);
    x01.extend_from_slice(input_1);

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
    let mi_x01_y = subset_mutual_information(
        &x01,
        target,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?
    .1;
    let edge_b = mi_x0_y;

    // Edge i: resample input_1 conditioned on target
    let tgt_d: Vec<usize> = target.iter().copied().filter(|&i| i < n_d).collect();
    let tgt_c: Vec<usize> = target
        .iter()
        .copied()
        .filter(|&i| i >= n_d)
        .map(|i| i - n_d)
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n_repeats = 3usize;
    let mut mi_q_sum = 0.0;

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
    for cols in &groups_y {
        if tgt_c.is_empty() {
            // Purely discrete target: any sample in the same class is an exact conditional draw!
            for &col in cols {
                donor_lists[col] = cols.clone();
            }
        } else {
            let cy = gather_continuous_cols(&subrows(continuous_vars, &tgt_c).view(), cols);
            let k_res = k.max(5).min(cols.len().saturating_sub(1)).max(1);
            if cols.len() <= 1 {
                donor_lists[cols[0]] = vec![cols[0]];
            } else {
                let tree = KdTree::from_cols(&cy.view());
                let (_, nbs) = tree.query_batch_knn(&cy.view(), k_res + 1, f64::INFINITY);
                for (pos, &col) in cols.iter().enumerate() {
                    let mut list = Vec::with_capacity(k_res);
                    for j in 1..=k_res {
                        list.push(cols[nbs[[pos, j]]]);
                    }
                    donor_lists[col] = list;
                }
            }
        }
    }

    for _ in 0..n_repeats {
        let mut d_res = discrete_vars.to_owned();
        let mut c_res = continuous_vars.to_owned();
        for t in 0..n_samples {
            let pool = &donor_lists[t];
            let donor = pool[rng.random_range(0..pool.len())];
            for &idx in input_1 {
                if idx < n_d {
                    d_res[[idx, t]] = discrete_vars[[idx, donor]];
                } else {
                    c_res[[idx - n_d, t]] = continuous_vars[[idx - n_d, donor]];
                }
            }
        }
        mi_q_sum += subset_mutual_information(
            &x01,
            target,
            &d_res.view(),
            &c_res.view(),
            continuous_estimator,
            k,
        )?
        .1;
    }
    let mi_q_0y_1y = mi_q_sum / (n_repeats as f64);
    let edge_i = mi_q_0y_1y - mi_x1_y;

    // Edge k: I_{Q_pair} = mi_x01_y - I_C^(3)(macro X0, macro X1, macro Y)
    let mut all_vars = Vec::with_capacity(input_0.len() + input_1.len() + target.len());
    all_vars.extend_from_slice(input_0);
    all_vars.extend_from_slice(input_1);
    all_vars.extend_from_slice(target);
    let bins = n_bins.unwrap_or_else(|| {
        ((n_samples as f64 / 30.0)
            .powf(1.0 / (all_vars.len() as f64))
            .floor() as usize)
            .clamp(3, 6)
    });
    let q_arr = build_mixed_discretized_array(&all_vars, discrete_vars, continuous_vars, bins);
    let q_dist = discrete::construct_joint_distribution(&q_arr.view());

    let (n0, n1, nt) = (input_0.len(), input_1.len(), target.len());
    let loc0: Vec<usize> = (0..n0).collect();
    let loc1: Vec<usize> = (n0..n0 + n1).collect();
    let loct: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();
    let mut map0: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut map1: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut mapt: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut macro_map: FxHashMap<Vec<i64>, f64> = FxHashMap::default();
    for (s, &prob) in q_dist.states.iter().zip(q_dist.probs.iter()) {
        let id0 = {
            let nxt = map0.len() as i64;
            *map0.entry(discrete::reduce_state(s, &loc0)).or_insert(nxt)
        };
        let id1 = {
            let nxt = map1.len() as i64;
            *map1.entry(discrete::reduce_state(s, &loc1)).or_insert(nxt)
        };
        let idt = {
            let nxt = mapt.len() as i64;
            *mapt.entry(discrete::reduce_state(s, &loct)).or_insert(nxt)
        };
        *macro_map.entry(vec![id0, id1, idt]).or_insert(0.0) += prob;
    }
    let p3 = discrete::DiscreteDist::from_map(macro_map);
    let mi_disc_p = discrete::mutual_information(&[0, 1], &[2], &p3).1;
    let q_pair =
        discrete::constrained_maximum_entropy_distributions(&p3, None, Some(2), 10_000, 1e-8)?;
    let mi_disc_qpair = discrete::mutual_information(&[0, 1], &[2], &q_pair).1;

    let ic3_est = if mi_disc_p > 1e-9 && mi_x01_y > 0.0 {
        ((mi_disc_p - mi_disc_qpair) / mi_disc_p).clamp(0.0, 1.0) * mi_x01_y
    } else {
        0.0
    };
    let edge_k = (mi_x01_y - ic3_est) - mi_x1_y;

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
// NEW: Alpha-Synergy Decomposition for Mixed
// =========================================================================

fn spectra_from_sources(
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
    if num_samples == Some(0) || n == 0 {
        return Err("Select variables and a positive num_samples".into());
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
                    let hc = h_whole[[0, t]] - h_comp[[0, t]];
                    match definition {
                        "min" => {
                            if hc < agg[[0, t]] {
                                agg[[0, t]] = hc;
                            }
                        }
                        "max" => {
                            if hc > agg[[0, t]] {
                                agg[[0, t]] = hc;
                            }
                        }
                        _ => {
                            agg[[0, t]] += hc / num_src;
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
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n = idxs_.len();
    if num_samples == Some(0) {
        return Err("num_samples must be positive".into());
    }
    if alpha == 0 || alpha > n {
        return Err(format!("alpha must be in 1..={}, got {}", n, alpha));
    }
    let n_samples = continuous_vars.ncols();
    let (h_whole, avg_whole) =
        subset_entropy(&idxs_, discrete_vars, continuous_vars, continuous_estimator, k)?;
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
        let comp: Vec<usize> = (0..n)
            .filter(|i| !src_set.contains(i))
            .map(|i| idxs_[i])
            .collect();
        let (h_comp, _) =
            subset_entropy(&comp, discrete_vars, continuous_vars, continuous_estimator, k)?;
        for t in 0..n_samples {
            let hc = h_whole[[0, t]] - h_comp[[0, t]];
            match definition {
                "min" => {
                    if hc < agg[[0, t]] {
                        agg[[0, t]] = hc;
                    }
                }
                "max" => {
                    if hc > agg[[0, t]] {
                        agg[[0, t]] = hc;
                    }
                }
                _ => {
                    agg[[0, t]] += hc / num_src;
                }
            }
        }
    }
    let avg = agg.iter().sum::<f64>() / (n_samples as f64);
    Ok((agg, avg))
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n_samples = continuous_vars.ncols();
    let sources = local_precompute_sources(
        &idxs_,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    spectra_from_sources(idxs_.len(), n_samples, &sources, num_samples, definition, seed)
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_posterior, continuous_posterior);
    let n = idxs_.len();
    let n_samples = continuous_posterior.ncols();
    let full: Vec<usize> = (0..n).collect();
    let mut src_post = FxHashMap::default();
    let mut src_prior = FxHashMap::default();
    for s in powerset_nonempty(&full) {
        let mapped: Vec<usize> = s.iter().map(|&i| idxs_[i]).collect();
        let (hp, hq) = paired_local_entropies_subset(
            &mapped,
            discrete_posterior,
            continuous_posterior,
            discrete_prior,
            continuous_prior,
            continuous_estimator,
            k,
        )?;
        src_post.insert(s.clone(), hp);
        src_prior.insert(s, hq);
    }
    let (pr_s, pr_a) =
        spectra_from_sources(n, n_samples, &src_prior, num_samples, definition, seed)?;
    let (po_s, po_a) =
        spectra_from_sources(n, n_samples, &src_post, num_samples, definition, seed)?;
    let diff_s = pr_s - po_s;
    let diff_a: Vec<f64> = pr_a.iter().zip(po_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let n = idxs_.len();
    let n_samples = continuous_vars.ncols();
    let post_sources = local_precompute_sources(
        &idxs_,
        discrete_vars,
        continuous_vars,
        continuous_estimator,
        k,
    )?;
    let full: Vec<usize> = (0..n).collect();
    let mut prior_sources = FxHashMap::default();
    for s in powerset_nonempty(&full) {
        let mut h = Array2::<f64>::zeros((1, n_samples));
        for &i in &s {
            h += &post_sources[&vec![i]];
        }
        prior_sources.insert(s, h);
    }
    let (pr_s, pr_a) =
        spectra_from_sources(n, n_samples, &prior_sources, num_samples, definition, seed)?;
    let (po_s, po_a) =
        spectra_from_sources(n, n_samples, &post_sources, num_samples, definition, seed)?;
    let diff_s = pr_s - po_s;
    let diff_a: Vec<f64> = pr_a.iter().zip(po_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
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
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let n = inputs.len();
    let n_samples = continuous_vars.ncols();
    let (uncond_s, _) = partial_entropy_spectra(
        discrete_vars,
        continuous_vars,
        Some(inputs),
        num_samples,
        definition,
        continuous_estimator,
        k,
        seed,
    )?;

    let mut joint = Vec::with_capacity(n + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let (h_joint, _) =
        subset_entropy(&joint, discrete_vars, continuous_vars, continuous_estimator, k)?;
    let (h_target, _) =
        subset_entropy(target, discrete_vars, continuous_vars, continuous_estimator, k)?;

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
                let (h_cy, _) = subset_entropy(
                    &comp_y,
                    discrete_vars,
                    continuous_vars,
                    continuous_estimator,
                    k,
                )?;
                for t in 0..n_samples {
                    let hc = h_joint[[0, t]] - h_cy[[0, t]];
                    match definition {
                        "min" => {
                            if hc < a_arr[[0, t]] {
                                a_arr[[0, t]] = hc;
                            }
                        }
                        "max" => {
                            if hc > a_arr[[0, t]] {
                                a_arr[[0, t]] = hc;
                            }
                        }
                        _ => {
                            a_arr[[0, t]] += hc / num_src;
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
// NEW: Temporal Information Rates for Mixed Discrete-Continuous Time Series
// =========================================================================

fn delay_embed_mixed(
    idxs: &[usize],
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
) -> Result<(Array2<i64>, Array2<f64>, Vec<usize>, Vec<usize>), String> {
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

    let kd = d_sel.len();
    let kc = c_sel.len();
    let mut d_emb = Array2::<i64>::zeros((kd * (1 + lag), n));
    let mut c_emb = Array2::<f64>::zeros((kc * (1 + lag), n));

    for t in 0..n {
        let cur = t + lag;
        for (i, &row) in d_sel.iter().enumerate() {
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

    let d_total_rows = kd * (1 + lag);
    let mut all_idxs = Vec::with_capacity((kd + kc) * (1 + lag));
    let mut past_idxs = Vec::with_capacity((kd + kc) * lag);
    for i in 0..d_total_rows {
        all_idxs.push(i);
        if i >= kd {
            past_idxs.push(i);
        }
    }
    for i in 0..(kc * (1 + lag)) {
        all_idxs.push(d_total_rows + i);
        if i >= kc {
            past_idxs.push(d_total_rows + i);
        }
    }

    Ok((d_emb, c_emb, all_idxs, past_idxs))
}

pub fn shannon_entropy_rate(
    idxs: Option<&[usize]>,
    discrete_vars: &ArrayView2<i64>,
    continuous_vars: &ArrayView2<f64>,
    lag: usize,
    continuous_estimator: &str,
    k: usize,
) -> Result<(Array2<f64>, f64), String> {
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
    let (d_emb, c_emb, all_idxs, past_idxs) =
        delay_embed_mixed(&idxs_, discrete_vars, continuous_vars, lag)?;
    let (h_all_p, h_all_a) = subset_entropy(
        &all_idxs,
        &d_emb.view(),
        &c_emb.view(),
        continuous_estimator,
        k,
    )?;
    let (h_past_p, h_past_a) = subset_entropy(
        &past_idxs,
        &d_emb.view(),
        &c_emb.view(),
        continuous_estimator,
        k,
    )?;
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
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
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
    let idxs_ = resolve_mixed_idxs(idxs, discrete_vars, continuous_vars);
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

    let coeff = (n as i64 - order_k) as f64;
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
