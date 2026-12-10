use crate::core_math::{binom, combinations, digamma, powerset_nonempty, LOG_2};
use crate::lattices::{
    build_product_lattice, build_single_lattice, mobius_inversion_scalar, Atom, ProductAtom,
};
use ndarray::ArrayView2;
use rand::seq::SliceRandom;
use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};

pub type State = Vec<i64>;

#[derive(Clone, Debug)]
pub struct DiscreteDist {
    pub n_vars: usize,
    pub states: Vec<State>,
    pub probs: Vec<f64>,
    pub index: FxHashMap<State, usize>,
}

impl DiscreteDist {
    pub fn from_pairs(pairs: Vec<(State, f64)>) -> Self {
        let n_vars = pairs.first().map(|(s, _)| s.len()).unwrap_or(0);
        let mut states = Vec::with_capacity(pairs.len());
        let mut probs = Vec::with_capacity(pairs.len());
        let mut index = FxHashMap::default();
        for (s, p) in pairs {
            if let Some(&idx) = index.get(&s) {
                probs[idx] += p;
            } else {
                let idx = states.len();
                index.insert(s.clone(), idx);
                states.push(s);
                probs.push(p);
            }
        }
        Self {
            n_vars,
            states,
            probs,
            index,
        }
    }

    pub fn from_map(map: FxHashMap<State, f64>) -> Self {
        let mut pairs: Vec<(State, f64)> = map.into_iter().collect();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        Self::from_pairs(pairs)
    }

    pub fn get(&self, state: &[i64]) -> Option<f64> {
        self.index.get(state).map(|&i| self.probs[i])
    }

    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    pub fn clean(&self) -> Self {
        let pairs: Vec<(State, f64)> = self
            .states
            .iter()
            .zip(self.probs.iter())
            .filter(|&(_, &p)| p > 0.0)
            .map(|(s, &p)| (s.clone(), p))
            .collect();
        Self::from_pairs(pairs)
    }
}

#[derive(Clone, Debug)]
pub struct IDepResult {
    pub unq0: f64,
    pub unq1: f64,
    pub red: f64,
    pub syn: f64,
}

// =========================================================================
// Utilities
// =========================================================================

pub fn reduce_state(state: &[i64], idxs: &[usize]) -> State {
    idxs.iter().map(|&i| state[i]).collect()
}

pub fn get_marginal_distribution(idxs: &[usize], dist: &DiscreteDist) -> DiscreteDist {
    let mut map: FxHashMap<State, f64> = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        let r = reduce_state(s, idxs);
        *map.entry(r).or_insert(0.0) += p;
    }
    DiscreteDist::from_map(map)
}

pub fn marginalize_out(idxs: &[usize], dist: &DiscreteDist) -> DiscreteDist {
    let excl: FxHashSet<usize> = idxs.iter().copied().collect();
    let keep: Vec<usize> = (0..dist.n_vars).filter(|i| !excl.contains(i)).collect();
    get_marginal_distribution(&keep, dist)
}

pub fn get_all_marginal_distributions(dist: &DiscreteDist) -> Vec<(Vec<usize>, DiscreteDist)> {
    let all_idxs: Vec<usize> = (0..dist.n_vars).collect();
    let subsets = powerset_nonempty(&all_idxs);
    subsets
        .into_iter()
        .map(|s| {
            let m = get_marginal_distribution(&s, dist);
            (s, m)
        })
        .collect()
}

pub fn product_distribution(a: &DiscreteDist, b: &DiscreteDist) -> DiscreteDist {
    let mut pairs = Vec::with_capacity(a.len() * b.len());
    for (sa, &pa) in a.states.iter().zip(a.probs.iter()) {
        for (sb, &pb) in b.states.iter().zip(b.probs.iter()) {
            let mut s = Vec::with_capacity(sa.len() + sb.len());
            s.extend_from_slice(sa);
            s.extend_from_slice(sb);
            pairs.push((s, pa * pb));
        }
    }
    DiscreteDist::from_pairs(pairs)
}

pub fn construct_joint_distribution(data: &ArrayView2<i64>) -> DiscreteDist {
    let (n_vars, n_samples) = data.dim();
    let mut counts: FxHashMap<State, u64> = FxHashMap::default();
    for t in 0..n_samples {
        let mut s = Vec::with_capacity(n_vars);
        for v in 0..n_vars {
            s.push(data[[v, t]]);
        }
        *counts.entry(s).or_insert(0) += 1;
    }
    let total = n_samples as f64;
    let map: FxHashMap<State, f64> = counts
        .into_iter()
        .map(|(s, c)| (s, (c as f64) / total))
        .collect();
    DiscreteDist::from_map(map)
}

pub fn generate_closed_distribution(n: usize, seed: u64) -> DiscreteDist {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let total_states = 1usize << n;
    let mut candidates: Vec<usize> = (0..total_states).collect();
    candidates.shuffle(&mut rng);

    let mut support: Vec<usize> = Vec::new();
    for cand in candidates {
        let valid = support
            .iter()
            .all(|&s| (s ^ cand).count_ones() >= 2);
        if valid {
            support.push(cand);
        }
    }

    let mut weights: Vec<f64> = (0..support.len()).map(|_| rng.random::<f64>()).collect();
    let sum_w: f64 = weights.iter().sum();
    for w in &mut weights {
        *w /= sum_w;
    }

    let pairs: Vec<(State, f64)> = support
        .into_iter()
        .zip(weights)
        .map(|(bits, p)| {
            let s: State = (0..n)
                .map(|i| ((bits >> (n - 1 - i)) & 1) as i64)
                .collect();
            (s, p)
        })
        .collect();
    DiscreteDist::from_pairs(pairs)
}

// =========================================================================
// Shannon measures (bits)
// =========================================================================

pub fn shannon_entropy(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        if p > 0.0 {
            let h = -p.log2();
            ptw.insert(s.clone(), h);
            avg += p * h;
        }
    }
    (ptw, avg)
}

pub fn conditional_entropy(
    idxs_x: &[usize],
    idxs_y: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State), f64>, f64) {
    let nx = idxs_x.len();
    let mut idxs_xy = Vec::with_capacity(nx + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    let marginal_xy = get_marginal_distribution(&idxs_xy, dist);
    let marginal_y = get_marginal_distribution(idxs_y, dist);

    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p_xy) in marginal_xy.states.iter().zip(marginal_xy.probs.iter()) {
        if p_xy > 0.0 {
            let sy = &s[nx..];
            let p_y = marginal_y.get(sy).unwrap_or(1.0);
            let h = -(p_xy / p_y).log2();
            ptw.insert((s[..nx].to_vec(), sy.to_vec()), h);
            avg += p_xy * h;
        }
    }
    (ptw, avg)
}

pub fn mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State), f64>, f64) {
    let nx = idxs_x.len();
    let mut idxs_xy = Vec::with_capacity(nx + idxs_y.len());
    idxs_xy.extend_from_slice(idxs_x);
    idxs_xy.extend_from_slice(idxs_y);

    let marginal_xy = get_marginal_distribution(&idxs_xy, dist);
    let marginal_x = get_marginal_distribution(idxs_x, dist);
    let marginal_y = get_marginal_distribution(idxs_y, dist);

    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p_xy) in marginal_xy.states.iter().zip(marginal_xy.probs.iter()) {
        if p_xy > 0.0 {
            let sx = &s[..nx];
            let sy = &s[nx..];
            let p_x = marginal_x.get(sx).unwrap();
            let p_y = marginal_y.get(sy).unwrap();
            let mi = (p_xy / (p_x * p_y)).log2();
            ptw.insert((sx.to_vec(), sy.to_vec()), mi);
            avg += p_xy * mi;
        }
    }
    (ptw, avg)
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State, State), f64>, f64) {
    let nx = idxs_x.len();
    let mut joint = Vec::with_capacity(nx + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);

    let (ptw_xz, avg_xz) = conditional_entropy(idxs_x, idxs_z, dist);
    let (ptw_yz, avg_yz) = conditional_entropy(idxs_y, idxs_z, dist);
    let (ptw_xyz, avg_xyz) = conditional_entropy(&joint, idxs_z, dist);

    let avg = avg_xz + avg_yz - avg_xyz;
    let mut ptw = FxHashMap::default();
    for ((sxy, sz), &h_xyz) in &ptw_xyz {
        let sx = sxy[..nx].to_vec();
        let sy = sxy[nx..].to_vec();
        let h_xz = ptw_xz[&(sx.clone(), sz.clone())];
        let h_yz = ptw_yz[&(sy.clone(), sz.clone())];
        ptw.insert((sx, sy, sz.clone()), h_xz + h_yz - h_xyz);
    }
    (ptw, avg)
}

pub fn kullback_leibler_divergence(
    posterior: &DiscreteDist,
    prior: &DiscreteDist,
) -> Result<(FxHashMap<State, f64>, f64), String> {
    for (s, &p) in posterior.states.iter().zip(posterior.probs.iter()) {
        if p > 0.0 && prior.get(s).unwrap_or(0.0) <= 0.0 {
            return Err("The support set of the prior must be a superset of the posterior".into());
        }
    }
    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p) in posterior.states.iter().zip(posterior.probs.iter()) {
        if p > 0.0 {
            let q = prior.get(s).unwrap();
            let lr = (p / q).log2();
            ptw.insert(s.clone(), lr);
            avg += p * lr;
        }
    }
    Ok((ptw, avg))
}

// =========================================================================
// Multivariate MI (bits)
// =========================================================================

pub fn total_correlation(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let n = dist.n_vars;
    let marginals: Vec<FxHashMap<i64, f64>> = (0..n)
        .map(|j| {
            let mut m = FxHashMap::default();
            for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
                *m.entry(s[j]).or_insert(0.0) += p;
            }
            m
        })
        .collect();

    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        if p > 0.0 {
            let mut log_q = 0.0;
            for j in 0..n {
                log_q += marginals[j][&s[j]].log2();
            }
            let val = p.log2() - log_q;
            ptw.insert(s.clone(), val);
            avg += p * val;
        }
    }
    (ptw, avg)
}

pub fn delta_k(k: i64, dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let n = dist.n_vars;
    let marginals: Vec<FxHashMap<i64, f64>> = (0..n)
        .map(|j| {
            let mut m = FxHashMap::default();
            for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
                *m.entry(s[j]).or_insert(0.0) += p;
            }
            m
        })
        .collect();

    let n_states = dist.len();
    let mut ptw_tc = vec![0.0; n_states];
    let mut avg_tc = 0.0;
    for (idx, (s, &p)) in dist.states.iter().zip(dist.probs.iter()).enumerate() {
        if p > 0.0 {
            let mut log_q = 0.0;
            for j in 0..n {
                log_q += marginals[j][&s[j]].log2();
            }
            let val = p.log2() - log_q;
            ptw_tc[idx] = val;
            avg_tc += p * val;
        }
    }

    let coeff = (n as i64 - k) as f64;
    let avg_whole = coeff * avg_tc;
    let mut avg_sum_parts = 0.0;
    let mut ptw_sum_parts = vec![0.0; n_states];

    for i in 0..n {
        let residuals: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        let mut reduced_to_full: FxHashMap<State, Vec<usize>> = FxHashMap::default();
        let mut reduced_prob: FxHashMap<State, f64> = FxHashMap::default();
        for (idx, (s, &p)) in dist.states.iter().zip(dist.probs.iter()).enumerate() {
            let r = reduce_state(s, &residuals);
            reduced_to_full.entry(r.clone()).or_default().push(idx);
            *reduced_prob.entry(r).or_insert(0.0) += p;
        }
        let mut avg_r = 0.0;
        for (sr, &pr) in &reduced_prob {
            if pr > 0.0 {
                let mut log_q = 0.0;
                for (m, &orig_j) in residuals.iter().enumerate() {
                    log_q += marginals[orig_j][&sr[m]].log2();
                }
                let val = pr.log2() - log_q;
                avg_r += pr * val;
                if let Some(full_idxs) = reduced_to_full.get(sr) {
                    for &fi in full_idxs {
                        ptw_sum_parts[fi] += val;
                    }
                }
            }
        }
        avg_sum_parts += avg_r;
    }

    let mut ptw = FxHashMap::default();
    for (idx, s) in dist.states.iter().enumerate() {
        ptw.insert(s.clone(), coeff * ptw_tc[idx] - ptw_sum_parts[idx]);
    }
    (ptw, avg_whole - avg_sum_parts)
}

pub fn s_information(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    delta_k(0, dist)
}

pub fn dual_total_correlation(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    delta_k(1, dist)
}

pub fn o_information(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let (mut ptw, avg) = delta_k(2, dist);
    for v in ptw.values_mut() {
        *v = -*v;
    }
    (ptw, -avg)
}

pub fn description_complexity(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let n = dist.n_vars as f64;
    let (mut ptw, avg) = delta_k(1, dist);
    for v in ptw.values_mut() {
        *v /= n;
    }
    (ptw, avg / n)
}

pub fn co_information(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let marginals = get_all_marginal_distributions(dist);
    let h_marginals: Vec<(Vec<usize>, FxHashMap<State, f64>)> = marginals
        .into_iter()
        .map(|(src, m)| (src, shannon_entropy(&m).0))
        .collect();

    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        if p > 0.0 {
            let mut val = 0.0;
            for (src, hm) in &h_marginals {
                let sign = if src.len() % 2 == 1 { -1.0 } else { 1.0 };
                let rs = reduce_state(s, src);
                val -= sign * hm[&rs];
            }
            ptw.insert(s.clone(), val);
            avg += p * val;
        }
    }
    (ptw, avg)
}

pub fn tse_complexity(dist: &DiscreteDist, num_samples: usize, seed: u64) -> f64 {
    let n = dist.n_vars;
    let tc_whole = total_correlation(dist).1;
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
        let mut tcs = 0.0;
        for sub in &subsets {
            let marg = get_marginal_distribution(sub, dist);
            tcs += total_correlation(&marg).1;
        }
        let exp_tc = tcs / (subsets.len() as f64);
        sum_diff += null_tc - exp_tc;
    }
    sum_diff
}

// =========================================================================
// Optimization: Constrained Maximum Entropy Distributions (Fast IPF)
// =========================================================================

pub fn constrained_maximum_entropy_distributions(
    dist: &DiscreteDist,
    marginal_constraints: Option<&[Vec<usize>]>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> Result<DiscreteDist, String> {
    if marginal_constraints.is_some() == order.is_some() {
        return Err("Give just one: fixed constraints or marginal order.".into());
    }

    let n = dist.n_vars;
    let all_idxs: Vec<usize> = (0..n).collect();
    let constraints: Vec<Vec<usize>> = match (marginal_constraints, order) {
        (Some(mc), None) => mc.to_vec(),
        (None, Some(ord)) => combinations(&all_idxs, ord),
        _ => unreachable!(),
    };

    // Extract sorted alphabets for each variable from first-order marginals
    let mut first_order_marginals: Vec<FxHashMap<i64, f64>> = Vec::with_capacity(n);
    let mut alphabets: Vec<Vec<i64>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut m: FxHashMap<i64, f64> = FxHashMap::default();
        for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
            if p > 0.0 {
                *m.entry(s[i]).or_insert(0.0) += p;
            }
        }
        let mut vals: Vec<i64> = m.keys().copied().collect();
        vals.sort_unstable();
        alphabets.push(vals);
        first_order_marginals.push(m);
    }

    // Build Cartesian product state grid
    let total_grid: usize = alphabets.iter().map(|a| a.len()).product();
    let mut grid_states: Vec<State> = Vec::with_capacity(total_grid);
    let mut strides = vec![1usize; n];
    for i in (0..n.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * alphabets[i + 1].len();
    }
    for idx in 0..total_grid {
        let mut s = Vec::with_capacity(n);
        let mut rem = idx;
        for i in 0..n {
            let d = rem / strides[i];
            rem %= strides[i];
            s.push(alphabets[i][d]);
        }
        grid_states.push(s);
    }

    if order == Some(1) {
        let pairs: Vec<(State, f64)> = grid_states
            .into_iter()
            .map(|s| {
                let mut p = 1.0;
                for i in 0..n {
                    p *= first_order_marginals[i][&s[i]];
                }
                (s, p)
            })
            .collect();
        return Ok(DiscreteDist::from_pairs(pairs));
    }

    // Precompute compact index mappings for each constraint
    struct ConstraintPlan {
        n_bins: usize,
        target_probs: Vec<f64>,
        state_to_bin: Vec<usize>,
    }

    let mut plans: Vec<ConstraintPlan> = Vec::with_capacity(constraints.len());
    for c in &constraints {
        let target_marg = get_marginal_distribution(c, dist);
        // Map every unique reduced state appearing in the Cartesian grid to a bin id
        let mut bin_map: FxHashMap<State, usize> = FxHashMap::default();
        let mut state_to_bin = Vec::with_capacity(total_grid);
        for s in &grid_states {
            let r = reduce_state(s, c);
            let next_id = bin_map.len();
            let id = *bin_map.entry(r).or_insert(next_id);
            state_to_bin.push(id);
        }
        let n_bins = bin_map.len();
        let mut target_probs = vec![0.0; n_bins];
        for (r, &bin_id) in &bin_map {
            target_probs[bin_id] = target_marg.get(r).unwrap_or(0.0);
        }
        plans.push(ConstraintPlan {
            n_bins,
            target_probs,
            state_to_bin,
        });
    }

    let mut q = vec![1.0 / (total_grid as f64); total_grid];
    let mut prev = vec![0.0; total_grid];
    let mut cur_marg: Vec<f64> = Vec::new();
    let mut scales: Vec<f64> = Vec::new();

    for _ in 0..max_iters {
        prev.copy_from_slice(&q);
        for plan in &plans {
            cur_marg.clear();
            cur_marg.resize(plan.n_bins, 0.0);
            for (si, &prob) in q.iter().enumerate() {
                cur_marg[plan.state_to_bin[si]] += prob;
            }
            scales.clear();
            scales.resize(plan.n_bins, 0.0);
            for b in 0..plan.n_bins {
                if cur_marg[b] > 0.0 {
                    scales[b] = plan.target_probs[b] / cur_marg[b];
                } else {
                    scales[b] = 0.0;
                }
            }
            let mut sum_q = 0.0;
            for (si, prob) in q.iter_mut().enumerate() {
                *prob *= scales[plan.state_to_bin[si]];
                sum_q += *prob;
            }
            if sum_q > 0.0 {
                let inv = 1.0 / sum_q;
                for prob in &mut q {
                    *prob *= inv;
                }
            }
        }
        let diff: f64 = prev
            .iter()
            .zip(q.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        if diff < tol {
            break;
        }
    }

    let pairs: Vec<(State, f64)> = grid_states.into_iter().zip(q).collect();
    Ok(DiscreteDist::from_pairs(pairs))
}

pub fn connected_information(
    dist: &DiscreteDist,
    maximum_order: Option<usize>,
) -> Result<Vec<f64>, String> {
    let max_ord = maximum_order.unwrap_or(dist.n_vars);
    let mut entropies = Vec::with_capacity(max_ord);
    for order in 1..=max_ord {
        let maxent = constrained_maximum_entropy_distributions(
            dist,
            None,
            Some(order),
            10_000,
            1e-6,
        )?;
        entropies.push(shannon_entropy(&maxent).1);
    }
    let profile: Vec<f64> = (1..entropies.len())
        .map(|i| entropies[i - 1] - entropies[i])
        .collect();
    Ok(profile)
}

// =========================================================================
// Decompositions (PED, PID, GID, Phi-ID, Representational Complexity, I_dep)
// =========================================================================

/// For each state index `si` in `dist`, map subset (sorted `Vec<usize>`) -> local entropy `-log2(p)`.
pub fn local_precompute_sources(
    dist: &DiscreteDist,
) -> FxHashMap<State, FxHashMap<Vec<usize>, f64>> {
    let all_idxs: Vec<usize> = (0..dist.n_vars).collect();
    let subsets = powerset_nonempty(&all_idxs);
    let marginals: Vec<(Vec<usize>, DiscreteDist)> = subsets
        .into_iter()
        .map(|s| {
            let m = get_marginal_distribution(&s, dist);
            (s, m)
        })
        .collect();

    let mut out = FxHashMap::default();
    for s in &dist.states {
        let mut entry = FxHashMap::default();
        for (src, marg) in &marginals {
            let p = marg.get(&reduce_state(s, src)).unwrap_or(0.0);
            let h = if p > 0.0 { -p.log2() } else { 0.0 };
            entry.insert(src.clone(), h);
        }
        out.insert(s.clone(), entry);
    }
    out
}

pub fn hmin_discrete_redundancy(
    atom: &Atom,
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    if dist.get(state).unwrap_or(0.0) == 0.0 {
        return 0.0;
    }
    let state_sources = &sources[state];
    atom.iter()
        .map(|a| {
            let mut key = a.clone();
            key.sort_unstable();
            key.dedup();
            state_sources[&key]
        })
        .fold(f64::INFINITY, f64::min)
}

pub fn hsx_discrete_redundancy(atom: &Atom, state: &[i64], dist: &DiscreteDist) -> f64 {
    if dist.get(state).unwrap_or(0.0) == 0.0 {
        return 0.0;
    }
    let mut union_prob = 0.0;
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        let matches_any = atom
            .iter()
            .any(|src| src.iter().all(|&idx| s[idx] == state[idx]));
        if matches_any {
            union_prob += p;
        }
    }
    -union_prob.log2()
}

pub fn mmi_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
) -> f64 {
    let mut mn = f64::INFINITY;
    for a in atom {
        let idxs_x: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
        let (_, mi) = mutual_information(&idxs_x, target, dist);
        if mi < mn {
            mn = mi;
        }
    }
    mn
}

pub fn mmi_discrete_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
) -> f64 {
    let mut mn = f64::INFINITY;
    for a in &atom.0 {
        let idxs_x: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
        for b in &atom.1 {
            let idxs_y: Vec<usize> = b.iter().map(|&y| target[y]).collect();
            let (_, mi) = mutual_information(&idxs_x, &idxs_y, dist);
            if mi < mn {
                mn = mi;
            }
        }
    }
    mn
}

fn sorted_union(a: &[usize], b: &[usize]) -> Vec<usize> {
    let mut v = Vec::with_capacity(a.len() + b.len());
    v.extend_from_slice(a);
    v.extend_from_slice(b);
    v.sort_unstable();
    v.dedup();
    v
}

pub fn ipm_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    let atom_inputs: Atom = atom
        .iter()
        .map(|a| a.iter().map(|&x| inputs[x]).collect())
        .collect();
    let mn_inputs = hmin_discrete_redundancy(&atom_inputs, state, sources, dist);
    let mut t_key = target.to_vec();
    t_key.sort_unstable();
    t_key.dedup();
    let h_target = sources[state][&t_key];
    let joint_atom: Atom = atom_inputs
        .iter()
        .map(|a| sorted_union(a, target))
        .collect();
    let mn_joint = hmin_discrete_redundancy(&joint_atom, state, sources, dist);
    mn_inputs + h_target - mn_joint
}

pub fn ipm_discrete_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    let atom_inputs: Atom = atom
        .0
        .iter()
        .map(|a| a.iter().map(|&x| inputs[x]).collect())
        .collect();
    let atom_target: Atom = atom
        .1
        .iter()
        .map(|b| b.iter().map(|&y| target[y]).collect())
        .collect();
    let mn_inputs = hmin_discrete_redundancy(&atom_inputs, state, sources, dist);
    let mn_target = hmin_discrete_redundancy(&atom_target, state, sources, dist);
    let mut mn_joint = f64::INFINITY;
    let state_sources = &sources[state];
    for s1 in &atom_inputs {
        for s2 in &atom_target {
            let key = sorted_union(s1, s2);
            mn_joint = mn_joint.min(state_sources[&key]);
        }
    }
    mn_inputs + mn_target - mn_joint
}

pub fn isx_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    let atom_inputs: Atom = atom
        .iter()
        .map(|a| a.iter().map(|&x| inputs[x]).collect())
        .collect();
    let sx_inputs = hsx_discrete_redundancy(&atom_inputs, state, dist);
    let mut t_key = target.to_vec();
    t_key.sort_unstable();
    t_key.dedup();
    let h_target = sources[state][&t_key];
    let joint_atom: Atom = atom_inputs
        .iter()
        .map(|a| sorted_union(a, target))
        .collect();
    let sx_joint = hsx_discrete_redundancy(&joint_atom, state, dist);
    sx_inputs + h_target - sx_joint
}

pub fn isx_discrete_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    dist: &DiscreteDist,
) -> f64 {
    let atom_inputs: Atom = atom
        .0
        .iter()
        .map(|a| a.iter().map(|&x| inputs[x]).collect())
        .collect();
    let atom_target: Atom = atom
        .1
        .iter()
        .map(|b| b.iter().map(|&y| target[y]).collect())
        .collect();
    let sx_inputs = hsx_discrete_redundancy(&atom_inputs, state, dist);
    let sx_target = hsx_discrete_redundancy(&atom_target, state, dist);
    let mut atom_joint = Vec::with_capacity(atom_inputs.len() * atom_target.len());
    for s1 in &atom_inputs {
        for s2 in &atom_target {
            atom_joint.push(sorted_union(s1, s2));
        }
    }
    let sx_joint = hsx_discrete_redundancy(&atom_joint, state, dist);
    sx_inputs + sx_target - sx_joint
}

pub fn partial_entropy_decomposition(
    dist: &DiscreteDist,
    redundancy_function: &str,
) -> Result<(FxHashMap<State, Vec<(Atom, f64)>>, Vec<(Atom, f64)>), String> {
    let n = dist.n_vars;
    if !(2..=4).contains(&n) {
        return Err(
            "Currently, nthwise only supports PEDs on 2, 3, and 4-dimensional distributions."
                .into(),
        );
    }
    if redundancy_function != "hsx" && redundancy_function != "hmin" {
        return Err(
            "The available redundancy functions are Varley's h_sx and Finn and Lizier's h_min."
                .into(),
        );
    }

    let lattice = build_single_lattice(n)?;
    let sources = if redundancy_function == "hmin" {
        Some(local_precompute_sources(dist))
    } else {
        None
    };

    let n_nodes = lattice.atoms.len();
    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<State, Vec<(Atom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                if redundancy_function == "hsx" {
                    hsx_discrete_redundancy(atom, state, dist)
                } else {
                    hmin_discrete_redundancy(atom, state, sources.as_ref().unwrap(), dist)
                }
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        for i in 0..n_nodes {
            avg_vals[i] += prob * pi[i];
        }
        let pairs: Vec<(Atom, f64)> = lattice
            .atoms
            .iter()
            .cloned()
            .zip(pi.into_iter())
            .collect();
        ptw.insert(state.clone(), pairs);
    }

    let avg: Vec<(Atom, f64)> = lattice
        .atoms
        .into_iter()
        .zip(avg_vals.into_iter())
        .collect();
    Ok((ptw, avg))
}

pub type DiscretePidResult = (
    Option<FxHashMap<(State, State), Vec<(Atom, f64)>>>,
    Vec<(Atom, f64)>,
);

fn imin_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
) -> f64 {
    let target_marg = get_marginal_distribution(target, dist);
    // Precompute specific information I_spec(source_subset; T = t) for each source in atom
    let mut specs: Vec<FxHashMap<State, f64>> = Vec::with_capacity(atom.len());
    for src in atom {
        let global_src: Vec<usize> = src.iter().map(|&i| inputs[i]).collect();
        let src_marg = get_marginal_distribution(&global_src, dist);
        let mut joint_idxs = global_src.clone();
        joint_idxs.extend_from_slice(target);
        let joint_marg = get_marginal_distribution(&joint_idxs, dist);
        let ns = global_src.len();

        let mut map: FxHashMap<State, f64> = FxHashMap::default();
        for (st, &p_st) in joint_marg.states.iter().zip(joint_marg.probs.iter()) {
            if p_st <= 0.0 {
                continue;
            }
            let s_part = &st[..ns];
            let t_part = &st[ns..];
            let p_s = src_marg.get(s_part).unwrap_or(0.0);
            let p_t = target_marg.get(t_part).unwrap_or(0.0);
            if p_s > 0.0 && p_t > 0.0 {
                let contrib = (p_st / p_t) * (p_st / (p_s * p_t)).log2();
                *map.entry(t_part.to_vec()).or_insert(0.0) += contrib;
            }
        }
        specs.push(map);
    }

    let mut total = 0.0;
    for (t_state, &p_t) in target_marg.states.iter().zip(target_marg.probs.iter()) {
        if p_t <= 0.0 {
            continue;
        }
        let mut mn = f64::INFINITY;
        for sp in &specs {
            let v = *sp.get(t_state).unwrap_or(&0.0);
            if v < mn {
                mn = v;
            }
        }
        if mn.is_finite() {
            total += p_t * mn;
        }
    }
    total
}

pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
    redundancy_function: &str,
) -> Result<DiscretePidResult, String> {
    if !matches!(redundancy_function, "mmi" | "imin" | "ipm" | "isx") {
        return Err(
            "The available redundancy functions are 'mmi', 'imin', 'ipm', and 'isx'.".into(),
        );
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Currently, nthwise only supports PIDs on 2, 3, and 4 inputs.".into());
    }

    let lattice = build_single_lattice(num_inputs)?;
    let n_nodes = lattice.atoms.len();

    if redundancy_function == "mmi" || redundancy_function == "imin" {
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                if redundancy_function == "mmi" {
                    mmi_discrete_redundancy_pid(atom, inputs, target, dist)
                } else {
                    imin_discrete_redundancy_pid(atom, inputs, target, dist)
                }
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        let avg = lattice.atoms.into_iter().zip(pi).collect();
        return Ok((None, avg));
    }

    let sources = local_precompute_sources(dist);
    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<(State, State), Vec<(Atom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                if redundancy_function == "isx" {
                    isx_discrete_redundancy_pid(atom, inputs, target, state, &sources, dist)
                } else {
                    ipm_discrete_redundancy_pid(atom, inputs, target, state, &sources, dist)
                }
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        let state_inputs = reduce_state(state, inputs);
        let state_targets = reduce_state(state, target);
        for i in 0..n_nodes {
            avg_vals[i] += prob * pi[i];
        }
        let pairs = lattice.atoms.iter().cloned().zip(pi).collect();
        ptw.insert((state_inputs, state_targets), pairs);
    }

    let avg = lattice.atoms.into_iter().zip(avg_vals).collect();
    Ok((Some(ptw), avg))
}

pub type DiscretePhiIdResult = (
    Option<FxHashMap<(State, State), Vec<(ProductAtom, f64)>>>,
    Vec<(ProductAtom, f64)>,
);

pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
    redundancy_function: &str,
) -> Result<DiscretePhiIdResult, String> {
    if !matches!(redundancy_function, "mmi" | "ipm" | "isx") {
        return Err(
            "The available redundancy functions are 'mmi', 'ipm', and 'isx'.".into(),
        );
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
    let n_nodes = lattice.atoms.len();

    if redundancy_function == "mmi" {
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| mmi_discrete_redundancy_phiid(atom, inputs, target, dist))
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        let avg = lattice.atoms.into_iter().zip(pi).collect();
        return Ok((None, avg));
    }

    let sources = if redundancy_function == "ipm" {
        Some(local_precompute_sources(dist))
    } else {
        None
    };

    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<(State, State), Vec<(ProductAtom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                if redundancy_function == "isx" {
                    isx_discrete_redundancy_phiid(atom, inputs, target, state, dist)
                } else {
                    ipm_discrete_redundancy_phiid(
                        atom,
                        inputs,
                        target,
                        state,
                        sources.as_ref().unwrap(),
                        dist,
                    )
                }
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        let state_inputs = reduce_state(state, inputs);
        let state_targets = reduce_state(state, target);
        for i in 0..n_nodes {
            avg_vals[i] += prob * pi[i];
        }
        let pairs = lattice.atoms.iter().cloned().zip(pi).collect();
        ptw.insert((state_inputs, state_targets), pairs);
    }

    let avg = lattice.atoms.into_iter().zip(avg_vals).collect();
    Ok((Some(ptw), avg))
}

pub fn generalized_information_decomposition(
    posterior: &DiscreteDist,
    prior: &DiscreteDist,
    redundancy_function: &str,
) -> Result<(FxHashMap<State, Vec<(Atom, f64)>>, Vec<(Atom, f64)>), String> {
    for (s, &p) in posterior.states.iter().zip(posterior.probs.iter()) {
        if p > 0.0 && prior.get(s).unwrap_or(0.0) <= 0.0 {
            return Err(
                "The support set of the prior must be a superset of the support set of the posterior."
                    .into(),
            );
        }
    }
    let rf = redundancy_function.to_lowercase();
    let (ptw_prior, avg_prior) = partial_entropy_decomposition(prior, &rf)?;
    let (ptw_post, _) = partial_entropy_decomposition(posterior, &rf)?;

    let atoms: Vec<Atom> = avg_prior.iter().map(|(a, _)| a.clone()).collect();
    let n_nodes = atoms.len();
    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<State, Vec<(Atom, f64)>> = FxHashMap::default();

    for (state, &prob) in posterior.states.iter().zip(posterior.probs.iter()) {
        let pr = &ptw_prior[state];
        let po = &ptw_post[state];
        let mut diffs = Vec::with_capacity(n_nodes);
        for i in 0..n_nodes {
            let d = pr[i].1 - po[i].1;
            avg_vals[i] += prob * d;
            diffs.push((atoms[i].clone(), d));
        }
        ptw.insert(state.clone(), diffs);
    }
    let avg = atoms.into_iter().zip(avg_vals).collect();
    Ok((ptw, avg))
}

pub fn representational_complexity(avg: &[(Atom, f64)], use_max: bool) -> f64 {
    let mut rc = 0.0;
    let mut total = 0.0;
    for (atom, val) in avg {
        let comp = if use_max {
            atom.iter().map(|s| s.len()).max().unwrap_or(0)
        } else {
            atom.iter().map(|s| s.len()).min().unwrap_or(0)
        };
        rc += val * (comp as f64);
        total += val;
    }
    rc / total
}

/// Exact I_dep Partial Information Decomposition for discrete distributions
/// (James, Emenheiser & Crutchfield 2018; Kay & Ince 2018).
pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
) -> Result<IDepResult, String> {
    // Collapse (input_0, input_1, target) into 3 macro-variables (0, 1, 2)
    let mut map0: FxHashMap<State, i64> = FxHashMap::default();
    let mut map1: FxHashMap<State, i64> = FxHashMap::default();
    let mut mapt: FxHashMap<State, i64> = FxHashMap::default();

    let mut macro_map: FxHashMap<State, f64> = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        if p <= 0.0 {
            continue;
        }
        let s0 = reduce_state(s, input_0);
        let n0 = map0.len() as i64;
        let id0 = *map0.entry(s0).or_insert(n0);

        let s1 = reduce_state(s, input_1);
        let n1 = map1.len() as i64;
        let id1 = *map1.entry(s1).or_insert(n1);

        let st = reduce_state(s, target);
        let nt = mapt.len() as i64;
        let idt = *mapt.entry(st).or_insert(nt);

        *macro_map.entry(vec![id0, id1, idt]).or_insert(0.0) += p;
    }
    let p3 = DiscreteDist::from_map(macro_map);

    let mi_x0_y = mutual_information(&[0], &[2], &p3).1;
    let mi_x1_y = mutual_information(&[1], &[2], &p3).1;
    let mi_x01_y = mutual_information(&[0, 1], &[2], &p3).1;

    // Edge b: I(X0; Y)
    let edge_b = mi_x0_y;

    // Edge i: Q_{0Y, 1Y}(a, b, c) = P(a, c) * P(b, c) / P(c)
    let p_0y = get_marginal_distribution(&[0, 2], &p3);
    let p_1y = get_marginal_distribution(&[1, 2], &p3);
    let p_y = get_marginal_distribution(&[2], &p3);

    // Group p_0y and p_1y by y for fast exact construction
    let mut x0_by_y: FxHashMap<i64, Vec<(i64, f64)>> = FxHashMap::default();
    for (s, &p) in p_0y.states.iter().zip(p_0y.probs.iter()) {
        if p > 0.0 {
            x0_by_y.entry(s[1]).or_default().push((s[0], p));
        }
    }
    let mut x1_by_y: FxHashMap<i64, Vec<(i64, f64)>> = FxHashMap::default();
    for (s, &p) in p_1y.states.iter().zip(p_1y.probs.iter()) {
        if p > 0.0 {
            x1_by_y.entry(s[1]).or_default().push((s[0], p));
        }
    }

    let mut q_0y_1y_pairs: Vec<(State, f64)> = Vec::new();
    for (sy, &py) in p_y.states.iter().zip(p_y.probs.iter()) {
        if py <= 0.0 {
            continue;
        }
        let y = sy[0];
        if let (Some(xs0), Some(xs1)) = (x0_by_y.get(&y), x1_by_y.get(&y)) {
            for &(x0, p0y) in xs0 {
                for &(x1, p1y) in xs1 {
                    q_0y_1y_pairs.push((vec![x0, x1, y], (p0y * p1y) / py));
                }
            }
        }
    }
    let q_0y_1y = DiscreteDist::from_pairs(q_0y_1y_pairs);
    let mi_q_0y_1y = mutual_information(&[0, 1], &[2], &q_0y_1y).1;
    let edge_i = mi_q_0y_1y - mi_x1_y;

    // Edge k: Q_pair = MaxEnt preserving all pairwise marginals (order = 2)
    let q_pair =
        constrained_maximum_entropy_distributions(&p3, None, Some(2), 50_000, 1e-12)?;
    let mi_q_pair = mutual_information(&[0, 1], &[2], &q_pair).1;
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
// Alpha-Synergy Decomposition (Varley 2024)
// =========================================================================

pub fn alpha_synergistic_entropy(
    dist: &DiscreteDist,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<FxHashMap<State, f64>, String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let n = dist.n_vars;
    let init_val = match definition {
        "min" => f64::INFINITY,
        "max" => f64::NEG_INFINITY,
        _ => 0.0,
    };
    let mut alpha_syns: FxHashMap<State, f64> = dist
        .states
        .iter()
        .map(|s| (s.clone(), init_val))
        .collect();

    let all_idxs: Vec<usize> = (0..n).collect();
    let sources: Vec<Vec<usize>> = match num_samples {
        None => combinations(&all_idxs, alpha),
        Some(ns) => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
            for _ in 0..ns {
                let mut pool = all_idxs.clone();
                pool.shuffle(&mut rng);
                let mut sub = pool[..alpha].to_vec();
                sub.sort_unstable();
                seen.insert(sub);
            }
            seen.into_iter().collect()
        }
    };
    let num_sources = sources.len();

    for source in &sources {
        let src_set: FxHashSet<usize> = source.iter().copied().collect();
        let complement: Vec<usize> = (0..n).filter(|i| !src_set.contains(i)).collect();
        let mut idxs = Vec::with_capacity(n);
        idxs.extend_from_slice(source);
        idxs.extend_from_slice(&complement);

        let (ptw, _) = conditional_entropy(source, &complement, dist);
        for ((s_src, s_comp), &h) in &ptw {
            let mut full = vec![0i64; n];
            for (pos, &val) in s_src.iter().chain(s_comp.iter()).enumerate() {
                full[idxs[pos]] = val;
            }
            if let Some(entry) = alpha_syns.get_mut(&full) {
                match definition {
                    "min" => {
                        if h < *entry {
                            *entry = h;
                        }
                    }
                    "max" => {
                        if h > *entry {
                            *entry = h;
                        }
                    }
                    _ => {
                        *entry += h / (num_sources as f64);
                    }
                }
            }
        }
    }
    Ok(alpha_syns)
}

pub fn partial_entropy_spectra(
    dist: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    let n = dist.n_vars;
    let mut spectra: FxHashMap<State, Vec<f64>> = dist
        .states
        .iter()
        .map(|s| (s.clone(), Vec::with_capacity(n)))
        .collect();

    for alpha in 1..=n {
        let syns = alpha_synergistic_entropy(
            dist,
            alpha,
            num_samples,
            definition,
            seed.wrapping_add(alpha as u64),
        )?;
        for (state, val) in syns {
            let vec = spectra.get_mut(&state).unwrap();
            let prev_sum: f64 = vec.iter().sum();
            vec.push(val - prev_sum);
        }
    }
    Ok(spectra)
}

pub fn partial_kullback_leibler_spectra(
    posterior: &DiscreteDist,
    prior: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    let prior_spec = partial_entropy_spectra(prior, num_samples, definition, seed)?;
    let post_spec = partial_entropy_spectra(posterior, num_samples, definition, seed)?;
    let mut out = FxHashMap::default();
    for s in &posterior.states {
        let pr = &prior_spec[s];
        let po = &post_spec[s];
        let diff: Vec<f64> = pr.iter().zip(po.iter()).map(|(a, b)| a - b).collect();
        out.insert(s.clone(), diff);
    }
    Ok(out)
}

pub fn partial_total_correlation_spectra(
    dist: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    let prior = constrained_maximum_entropy_distributions(dist, None, Some(1), 10_000, 1e-6)?;
    partial_kullback_leibler_spectra(dist, &prior, num_samples, definition, seed)
}

pub fn partial_information_spectra(
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let n = inputs.len();
    let marg_inputs = get_marginal_distribution(inputs, dist);
    let marg_targets = get_marginal_distribution(target, dist);
    let input_spectra = partial_entropy_spectra(&marg_inputs, num_samples, definition, seed)?;

    let mut avg = vec![0.0; n];
    for (t_key, &p_y) in marg_targets.states.iter().zip(marg_targets.probs.iter()) {
        if p_y <= 0.0 {
            continue;
        }
        let mut cond_map: FxHashMap<State, f64> = FxHashMap::default();
        for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
            if reduce_state(s, target) == *t_key && p > 0.0 {
                *cond_map.entry(reduce_state(s, inputs)).or_insert(0.0) += p / p_y;
            }
        }
        let cond_dist = DiscreteDist::from_map(cond_map);
        let cond_spectra = partial_entropy_spectra(&cond_dist, num_samples, definition, seed)?;
        let mut ptw = vec![0.0; n];
        for (in_key, c_spec) in &cond_spectra {
            let in_spec = &input_spectra[in_key];
            let p_cond = cond_dist.get(in_key).unwrap_or(0.0);
            for i in 0..n {
                ptw[i] += p_cond * (in_spec[i] - c_spec[i]);
            }
        }
        for i in 0..n {
            avg[i] += ptw[i] * p_y;
        }
    }
    Ok(avg)
}

// =========================================================================
// Temporal: Lempel-Ziv Complexity (O(N) Trie!)
// =========================================================================

pub fn lempel_ziv_complexity(seq: &[u64], return_dict: bool) -> (f64, Option<Vec<Vec<u64>>>) {
    let n = seq.len();
    if n == 0 {
        return (0.0, if return_dict { Some(Vec::new()) } else { None });
    }
    // Trie: each node has transitions symbol -> child_node_id.
    // Root is node 0 (empty phrase). Every non-root node represents a unique phrase in dictionary.
    let mut children: Vec<FxHashMap<u64, usize>> = vec![FxHashMap::default()];
    let mut phrases: Option<Vec<Vec<u64>>> = if return_dict {
        Some(Vec::new())
    } else {
        None
    };

    let mut i = 0;
    while i < n {
        let mut node = 0usize;
        let mut j = i;
        while j < n {
            if let Some(&next_node) = children[node].get(&seq[j]) {
                node = next_node;
                j += 1;
            } else {
                let new_id = children.len();
                children.push(FxHashMap::default());
                children[node].insert(seq[j], new_id);
                if let Some(ref mut ps) = phrases {
                    ps.push(seq[i..=j].to_vec());
                }
                j += 1;
                break;
            }
        }
        // If j == n and the trailing suffix was already in the trie, dictionary.add is a no-op
        // (matches upstream `while j <= N and tuples[i:j] in dictionary: j += 1; dictionary.add(tuples[i:j])`).
        i = j;
    }

    let c = (children.len() - 1) as f64; // exclude root
    let complexity = if c > 0.0 { (c * c.log2()) / (n as f64) } else { 0.0 };
    (complexity, phrases)
}

fn pair_sequences(x: &[u64], y: &[u64]) -> Vec<u64> {
    let len = x.len().min(y.len());
    let mut map: FxHashMap<(u64, u64), u64> = FxHashMap::default();
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let next_id = map.len() as u64;
        let id = *map.entry((x[i], y[i])).or_insert(next_id);
        out.push(id);
    }
    out
}

pub fn lempel_ziv_mutual_information(x: &[u64], y: &[u64]) -> f64 {
    let joint = pair_sequences(x, y);
    lempel_ziv_complexity(x, false).0 + lempel_ziv_complexity(y, false).0
        - lempel_ziv_complexity(&joint, false).0
}

pub fn conditional_lempel_ziv_complexity(x: &[u64], y: &[u64]) -> f64 {
    let joint = pair_sequences(x, y);
    lempel_ziv_complexity(&joint, false).0 - lempel_ziv_complexity(y, false).0
}

fn encode_columns(data: &ArrayView2<i64>, rows: &[usize]) -> Vec<u64> {
    let n_samples = data.ncols();
    let mut map: FxHashMap<Vec<i64>, u64> = FxHashMap::default();
    let mut out = Vec::with_capacity(n_samples);
    let mut buf = Vec::with_capacity(rows.len());
    for t in 0..n_samples {
        buf.clear();
        for &r in rows {
            buf.push(data[[r, t]]);
        }
        if let Some(&id) = map.get(&buf) {
            out.push(id);
        } else {
            let id = map.len() as u64;
            map.insert(buf.clone(), id);
            out.push(id);
        }
    }
    out
}

pub fn lempel_ziv_total_correlation(data: &ArrayView2<i64>) -> f64 {
    let n_vars = data.nrows();
    let mut sum_marginals = 0.0;
    for i in 0..n_vars {
        let row_enc = encode_columns(data, &[i]);
        sum_marginals += lempel_ziv_complexity(&row_enc, false).0;
    }
    let all_rows: Vec<usize> = (0..n_vars).collect();
    let joint_enc = encode_columns(data, &all_rows);
    sum_marginals - lempel_ziv_complexity(&joint_enc, false).0
}

pub fn lempel_ziv_delta_k(k: i64, data: &ArrayView2<i64>) -> f64 {
    let n = data.nrows();
    let h_marg: Vec<f64> = (0..n)
        .map(|i| lempel_ziv_complexity(&encode_columns(data, &[i]), false).0)
        .collect();
    let sum_marg: f64 = h_marg.iter().sum();
    let all_rows: Vec<usize> = (0..n).collect();
    let tc_whole = sum_marg - lempel_ziv_complexity(&encode_columns(data, &all_rows), false).0;
    let mut sum_parts = 0.0;
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        let tc_r = (sum_marg - h_marg[i])
            - lempel_ziv_complexity(&encode_columns(data, &rem), false).0;
        sum_parts += tc_r;
    }
    ((n as i64 - k) as f64) * tc_whole - sum_parts
}

pub fn cross_lempel_ziv_complexity(x: &[u64], y: &[u64]) -> f64 {
    // Match upstream exact dictionary & parsing loop (syntropy/discrete/temporal.py:238-256)
    let (_, dict_opt) = lempel_ziv_complexity(y, true);
    let mut dict: FxHashSet<Vec<u64>> = dict_opt.unwrap_or_default().into_iter().collect();
    let n_x = x.len();
    if n_x <= 1 {
        return 0.0;
    }
    let mut i = 0usize;
    let mut c = 0usize;
    while i < n_x - 1 {
        let mut j = i + 1;
        while j <= n_x {
            let end = (j + 1).min(n_x);
            if dict.contains(&x[i..end]) {
                j += 1;
            } else {
                break;
            }
        }
        let end = (j + 1).min(n_x);
        dict.insert(x[i..end].to_vec());
        c += 1;
        i = j;
    }
    let cf = c as f64;
    if cf > 0.0 {
        cf * cf.log2() / (n_x as f64)
    } else {
        0.0
    }
}

// =========================================================================
// Finite-sample bias-corrected discrete estimators (nats!)
// =========================================================================

fn count_columns(data: &ArrayView2<i64>) -> (Vec<(State, u64)>, usize) {
    let (n_vars, n_samples) = data.dim();
    let mut counts: FxHashMap<State, u64> = FxHashMap::default();
    for t in 0..n_samples {
        let mut s = Vec::with_capacity(n_vars);
        for v in 0..n_vars {
            s.push(data[[v, t]]);
        }
        *counts.entry(s).or_insert(0) += 1;
    }
    let mut items: Vec<(State, u64)> = counts.into_iter().collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    (items, n_samples)
}

pub enum DirichletPrior<'a> {
    Named(&'a str),
    Custom(&'a [f64]),
}

pub fn dirichlet_probabilities(
    data: &ArrayView2<i64>,
    prior: DirichletPrior<'_>,
    alphabet: Option<&[State]>,
) -> Result<DiscreteDist, String> {
    let (observed, n_samples) = count_columns(data);
    let obs_map: FxHashMap<State, u64> = observed.iter().cloned().collect();

    let (states, counts): (Vec<State>, Vec<f64>) = match alphabet {
        None => (
            observed.iter().map(|(s, _)| s.clone()).collect(),
            observed.iter().map(|&(_, c)| c as f64).collect(),
        ),
        Some(alpha_states) => (
            alpha_states.to_vec(),
            alpha_states
                .iter()
                .map(|s| *obs_map.get(s).unwrap_or(&0) as f64)
                .collect(),
        ),
    };

    let k = states.len();
    let alpha_vec: Vec<f64> = match prior {
        DirichletPrior::Named(name) => {
            let a = match name {
                "mle" => 0.0,
                "laplace" => 1.0,
                "jeffreys" => 0.5,
                "perks" => 1.0 / (k as f64),
                _ => return Err(format!("Unknown Dirichlet prior: {}", name)),
            };
            vec![a; k]
        }
        DirichletPrior::Custom(v) => {
            if v.len() != k {
                return Err(format!(
                    "Length of prior ({}) must match number of states ({})",
                    v.len(),
                    k
                ));
            }
            v.to_vec()
        }
    };

    let alpha_sum: f64 = alpha_vec.iter().sum();
    let denom = (n_samples as f64) + alpha_sum;
    let pairs: Vec<(State, f64)> = states
        .into_iter()
        .zip(counts)
        .zip(alpha_vec)
        .filter_map(|((s, c), a)| {
            let p = (c + a) / denom;
            if p > 0.0 {
                Some((s, p))
            } else {
                None
            }
        })
        .collect();
    Ok(DiscreteDist::from_pairs(pairs))
}

pub fn plugin_probabilities(data: &ArrayView2<i64>) -> DiscreteDist {
    dirichlet_probabilities(data, DirichletPrior::Named("mle"), None).unwrap()
}

pub fn miller_madow_entropy(data: &ArrayView2<i64>) -> f64 {
    let n = data.ncols() as f64;
    let dist = plugin_probabilities(data);
    let (_, ent_bits) = shannon_entropy(&dist);
    let ent_nats = ent_bits * LOG_2;
    let k = dist.len() as f64;
    ent_nats + (k - 1.0) / (2.0 * n)
}

pub fn grassberger_entropy(data: &ArrayView2<i64>) -> f64 {
    let (counts, n_samples) = count_columns(data);
    let nf = n_samples as f64;
    let psi_n = digamma(nf);
    let mut ent = 0.0;
    for (_, c) in counts {
        let cf = c as f64;
        ent += (cf / nf) * (digamma(cf) - psi_n);
    }
    -ent
}

pub fn chao_shen_entropy(data: &ArrayView2<i64>) -> f64 {
    let (counts, n_samples) = count_columns(data);
    if n_samples == 0 {
        return 0.0;
    }
    let nf = n_samples as f64;
    let f1 = counts.iter().filter(|&&(_, c)| c == 1).count() as f64;
    let cov = 1.0 - f1 / nf;
    if cov <= 0.0 {
        return 0.0;
    }
    let mut h = 0.0;
    for (_, c) in counts {
        let p_adj = cov * (c as f64) / nf;
        if p_adj > 0.0 {
            h -= p_adj * p_adj.ln();
        }
    }
    h
}

pub fn dirichlet_entropy(
    data: &ArrayView2<i64>,
    alphabet: Option<&[State]>,
    alpha: Option<f64>,
) -> f64 {
    let (observed, _) = count_columns(data);
    let obs_map: FxHashMap<State, u64> = observed.iter().cloned().collect();
    let counts: Vec<f64> = match alphabet {
        None => observed.iter().map(|&(_, c)| c as f64).collect(),
        Some(al) => al
            .iter()
            .map(|s| *obs_map.get(s).unwrap_or(&0) as f64)
            .collect(),
    };
    let k = counts.len() as f64;
    let n: f64 = counts.iter().sum();
    let a = alpha.unwrap_or(1.0 / k);
    let denom = n + k * a;
    let sum_term: f64 = counts
        .iter()
        .map(|&c| {
            let av = c + a;
            av * digamma(av + 1.0)
        })
        .sum();
    digamma(denom + 1.0) - sum_term / denom
}

pub fn panzeri_treves_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<i64>,
) -> f64 {
    let nx = idxs_x.len();
    let ny = idxs_y.len();
    let n_samples = data.ncols();
    let mut joint_idxs = Vec::with_capacity(nx + ny);
    joint_idxs.extend_from_slice(idxs_x);
    joint_idxs.extend_from_slice(idxs_y);

    let mut sub = ndarray::Array2::<i64>::zeros((nx + ny, n_samples));
    for (r, &orig_r) in joint_idxs.iter().enumerate() {
        for t in 0..n_samples {
            sub[[r, t]] = data[[orig_r, t]];
        }
    }
    let joint_dist = plugin_probabilities(&sub.view());
    let local_x: Vec<usize> = (0..nx).collect();
    let local_y: Vec<usize> = (nx..nx + ny).collect();
    let r = get_marginal_distribution(&local_x, &joint_dist).len() as f64;
    let c = get_marginal_distribution(&local_y, &joint_dist).len() as f64;
    let (_, mi_bits) = mutual_information(&local_x, &local_y, &joint_dist);
    mi_bits * LOG_2 - ((r - 1.0) * (c - 1.0)) / (2.0 * (n_samples as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn xor_dist() -> DiscreteDist {
        DiscreteDist::from_pairs(vec![
            (vec![0, 0, 0], 0.25),
            (vec![0, 1, 1], 0.25),
            (vec![1, 0, 1], 0.25),
            (vec![1, 1, 0], 0.25),
        ])
    }

    fn giant_bit() -> DiscreteDist {
        DiscreteDist::from_pairs(vec![(vec![0, 0, 0], 0.5), (vec![1, 1, 1], 0.5)])
    }

    fn and_dist() -> DiscreteDist {
        DiscreteDist::from_pairs(vec![
            (vec![0, 0, 0], 0.25),
            (vec![0, 1, 0], 0.25),
            (vec![1, 0, 0], 0.25),
            (vec![1, 1, 1], 0.25),
        ])
    }

    #[test]
    fn test_xor_and_giant_bit_measures() {
        let xor = xor_dist();
        let gb = giant_bit();

        assert!((total_correlation(&xor).1 - 1.0).abs() < 1e-12);
        assert!((o_information(&xor).1 + 1.0).abs() < 1e-12);
        assert!((total_correlation(&gb).1 - 2.0).abs() < 1e-12);
        assert!((o_information(&gb).1 - 1.0).abs() < 1e-12);

        let ci_xor = connected_information(&xor, None).unwrap();
        assert!(ci_xor[0].abs() < 1e-5);
        assert!((ci_xor[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_discrete_idep() {
        let xor = xor_dist();
        let res_xor = idep_partial_information_decomposition(&[0], &[1], &[2], &xor).unwrap();
        assert!(res_xor.red.abs() < 1e-6);
        assert!(res_xor.unq0.abs() < 1e-6);
        assert!(res_xor.unq1.abs() < 1e-6);
        assert!((res_xor.syn - 1.0).abs() < 1e-6);

        let gb = giant_bit();
        let res_gb = idep_partial_information_decomposition(&[0], &[1], &[2], &gb).unwrap();
        assert!((res_gb.red - 1.0).abs() < 1e-6);
        assert!(res_gb.unq0.abs() < 1e-6);
        assert!(res_gb.unq1.abs() < 1e-6);
        assert!(res_gb.syn.abs() < 1e-6);

        let and = and_dist();
        let res_and = idep_partial_information_decomposition(&[0], &[1], &[2], &and).unwrap();
        let mi_total = mutual_information(&[0, 1], &[2], &and).1;
        assert!((res_and.red + res_and.unq0 + res_and.unq1 + res_and.syn - mi_total).abs() < 1e-9);
        assert!((res_and.unq0 - res_and.unq1).abs() < 1e-6);
        assert!(res_and.red >= -1e-9 && res_and.unq0 >= -1e-9 && res_and.syn >= -1e-9);
    }

    #[test]
    fn test_lzc_triangular() {
        for k in 3..20 {
            let t_k: usize = (1..k).sum();
            let seq = vec![1u64; t_k];
            let (c, d) = lempel_ziv_complexity(&seq, true);
            assert_eq!(d.unwrap().len(), k - 1);
            let expected = ((k - 1) as f64) * ((k - 1) as f64).log2() / (t_k as f64);
            assert!((c - expected).abs() < 1e-12);
        }
    }
}
