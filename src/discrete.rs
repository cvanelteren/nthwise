use crate::core_math::{binom, combinations, digamma, kl_cell, powerset_nonempty, LOG_2};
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
        let mut index = FxHashMap::with_capacity_and_hasher(pairs.len(), Default::default());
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
        // The keys are already unique. Preserve the canonical order
        // without checking every key a second time for duplicates.
        let mut pairs: Vec<_> = map.into_iter().collect();
        pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let (states, probs): (Vec<_>, Vec<_>) = pairs.into_iter().unzip();
        let index = states.iter().cloned().enumerate().map(|(i, s)| (s, i)).collect();
        Self {
            n_vars: states.first().map_or(0, Vec::len),
            states,
            probs,
            index,
        }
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

fn marginal_probabilities(idxs: &[usize], dist: &DiscreteDist) -> FxHashMap<State, f64> {
    let mut map = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        let r = reduce_state(s, idxs);
        *map.entry(r).or_insert(0.0) += p;
    }
    map
}

pub fn get_marginal_distribution(idxs: &[usize], dist: &DiscreteDist) -> DiscreteDist {
    DiscreteDist::from_map(marginal_probabilities(idxs, dist))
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

// Accumulate KL against an implicit product law on just the supplied
// states. If some cells are absent, sum(p-q) over the supplied cells
// equals the omitted product mass, since both laws sum to one.
#[derive(Default)]
struct ProductKl {
    shifted: f64,
    omitted: f64,
}

impl ProductKl {
    fn add(&mut self, p: f64, q: f64, log_q: impl FnOnce() -> f64) -> f64 {
        let (lr, term) = if p > 0.0 && q < f64::MIN_POSITIVE {
            // A positive product may round to zero even with finite log q.
            let lr = p.ln() - log_q();
            (lr, p.mul_add(lr, q - p))
        } else {
            kl_cell(p, q)
        };
        self.shifted += term;
        self.omitted += p - q;
        lr / LOG_2
    }

    fn bits(self, complete: bool, missing_mass: impl FnOnce() -> f64) -> f64 {
        let missing = if complete {
            0.0
        } else if self.omitted.abs() + self.shifted < 1e-4 {
            // Near independence the residual itself can lose all its
            // significant digits, even when p and q are dyadic.
            missing_mass()
        } else {
            self.omitted.max(0.0)
        };
        (self.shifted + missing) / LOG_2
    }
}

// Sum the product mass outside a sparse table without expanding the
// Cartesian grid. Every missing row has a first absent prefix. At each
// factor, multiply the mass of each present prefix by the probability of
// drawing a symbol that would take it outside the table.
fn missing_product_mass(dist: &DiscreteDist, ends: impl IntoIterator<Item = usize>) -> f64 {
    let mut prefix_mass = vec![1.0; dist.len()];
    let mut missing = 0.0;
    let mut start = 0;
    for end in ends {
        let mut marginal = FxHashMap::default();
        for (s, &p) in dist.states.iter().zip(&dist.probs) {
            *marginal.entry(&s[start..end]).or_insert(0.0) += p;
        }
        let mut sorted: Vec<_> = marginal.into_iter().collect();
        sorted.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut rank = FxHashMap::default();
        let mut tail = vec![0.0; sorted.len() + 1];
        for (i, &(symbol, p)) in sorted.iter().enumerate().rev() {
            rank.insert(symbol, i);
            tail[i] = p + tail[i + 1];
        }
        let mut prefixes = FxHashMap::default();
        for (s, mass) in dist.states.iter().zip(&mut prefix_mass) {
            let i = rank[&s[start..end]];
            prefixes
                .entry(&s[..start])
                .or_insert_with(|| (*mass, FxHashSet::default()))
                .1
                .insert(i);
            *mass *= sorted[i].1;
        }
        for (mass, seen) in prefixes.into_values() {
            let k = seen.len();
            if k == sorted.len() {
                continue;
            }
            // Split after the k largest weights. Seen tail weights can
            // never outweigh the missed head weights. This both avoids
            // cancellation and limits work per prefix to O(k).
            let head: f64 = (0..k)
                .filter(|i| !seen.contains(i))
                .map(|i| sorted[i].1)
                .sum();
            let used: f64 = seen.iter().filter(|&&i| i >= k).map(|&i| sorted[i].1).sum();
            missing += mass * ((head - used) + tail[k]);
        }
        start = end;
    }
    missing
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
    // Keep the joint iteration order from get_marginal_distribution.
    // Individual marginals only need probability lookups, so they can
    // skip sorting and building a second index.
    let projected;
    let marginal_xy = if idxs_xy.iter().copied().eq(0..dist.n_vars) && dist.states.is_sorted() {
        dist
    } else {
        projected = get_marginal_distribution(&idxs_xy, dist);
        &projected
    };
    let marginal_x = marginal_probabilities(idxs_x, dist);
    let marginal_y = marginal_probabilities(idxs_y, dist);

    let mut ptw = FxHashMap::default();
    let mut avg = ProductKl::default();
    for (s, &p_xy) in marginal_xy.states.iter().zip(&marginal_xy.probs) {
        let (sx, sy) = s.split_at(nx);
        let p_x = marginal_x[sx];
        let p_y = marginal_y[sy];
        let mi = avg.add(p_xy, p_x * p_y, || p_x.ln() + p_y.ln());
        if p_xy > 0.0 {
            ptw.insert((sx.to_vec(), sy.to_vec()), mi);
        }
    }
    let complete = marginal_x.len().checked_mul(marginal_y.len()) == Some(marginal_xy.len());
    (ptw, avg.bits(complete, || missing_product_mass(marginal_xy, [nx, idxs_xy.len()])))
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State, State), f64>, f64) {
    // I(X;Y|Z) is an average of conditional KL divergences. Subtracting
    // nearly equal conditional entropies erases weak associations.
    let mut groups: FxHashMap<State, Vec<(State, f64)>> = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(&dist.probs) {
        groups
            .entry(reduce_state(s, idxs_z))
            .or_default()
            .push((s.clone(), p));
    }
    let mut avg = 0.0;
    let mut ptw = FxHashMap::default();
    for (sz, mut rows) in groups {
        let mass: f64 = rows.iter().map(|(_, p)| p).sum();
        if mass == 0.0 {
            continue;
        }
        for (_, p) in &mut rows {
            *p /= mass;
        }
        let (local, mi) = mutual_information(idxs_x, idxs_y, &DiscreteDist::from_pairs(rows));
        avg += mass * mi;
        for ((sx, sy), value) in local {
            ptw.insert((sx, sy, sz.clone()), value);
        }
    }
    (ptw, avg)
}

fn check_support(posterior: &DiscreteDist, prior: &DiscreteDist) -> Result<(), String> {
    for (s, &p) in posterior.states.iter().zip(posterior.probs.iter()) {
        if p > 0.0 && prior.get(s).unwrap_or(0.0) <= 0.0 {
            return Err("The support set of the prior must be a superset of the posterior".into());
        }
    }
    Ok(())
}

pub fn kullback_leibler_divergence(
    posterior: &DiscreteDist,
    prior: &DiscreteDist,
) -> Result<(FxHashMap<State, f64>, f64), String> {
    check_support(posterior, prior)?;
    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &q) in prior.states.iter().zip(&prior.probs) {
        let p = posterior.get(s).unwrap_or(0.0);
        let (lr, term) = kl_cell(p, q);
        avg += term;
        if p > 0.0 {
            ptw.insert(s.clone(), lr / LOG_2);
        }
    }
    Ok((ptw, avg / LOG_2))
}

// =========================================================================
// Multivariate MI (bits)
// =========================================================================

fn univariate_marginals(dist: &DiscreteDist) -> Vec<FxHashMap<i64, f64>> {
    (0..dist.n_vars)
        .map(|j| {
            let mut m = FxHashMap::default();
            for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
                *m.entry(s[j]).or_insert(0.0) += p;
            }
            m
        })
        .collect()
}

// Marginals already have an index for each state. Consumers can reuse
// those indices for local scores or skip storing scores for scalar results.
fn visit_total_correlation(dist: &DiscreteDist, mut score: impl FnMut(usize, f64)) -> f64 {
    let marginals = univariate_marginals(dist);
    let mut avg = ProductKl::default();
    for (i, (s, &p)) in dist.states.iter().zip(&dist.probs).enumerate() {
        let factors = || marginals.iter().zip(s).map(|(m, x)| m[x]);
        let val = avg.add(p, factors().product(), || factors().map(f64::ln).sum());
        if p > 0.0 {
            score(i, val);
        }
    }
    let grid = marginals
        .iter()
        .try_fold(1usize, |v, m| v.checked_mul(m.len()));
    avg.bits(grid == Some(dist.len()), || missing_product_mass(dist, 1..=dist.n_vars))
}

fn mean_total_correlation(dist: &DiscreteDist) -> f64 {
    visit_total_correlation(dist, |_, _| {})
}

pub fn total_correlation(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let mut ptw = FxHashMap::default();
    let avg = visit_total_correlation(dist, |i, value| {
        ptw.insert(dist.states[i].clone(), value);
    });
    (ptw, avg)
}

pub fn delta_k(k: i64, dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let n = dist.n_vars;
    let (mut ptw, tc) = total_correlation(dist);
    let coeff = n as f64 - k as f64;
    let mut avg = coeff * tc;
    for v in ptw.values_mut() {
        *v *= coeff;
    }
    let mut key = Vec::with_capacity(n);
    let mut scores = Vec::new();
    for i in 0..n {
        let residual: Vec<_> = (0..n).filter(|&j| j != i).collect();
        let reduced = get_marginal_distribution(&residual, dist);
        scores.resize(reduced.len(), 0.0);
        avg -= visit_total_correlation(&reduced, |j, value| scores[j] = value);
        for (s, v) in &mut ptw {
            key.clear();
            key.extend_from_slice(&s[..i]);
            key.extend_from_slice(&s[i + 1..]);
            *v -= scores[reduced.index[&key]];
        }
    }
    (ptw, avg)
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
    if dist.n_vars < 2 {
        return shannon_entropy(dist);
    }
    // Singleton entropies cancel. Expressing the sum in terms of TC
    // preserves small interaction terms (see co_information_tc in Lean).
    let (mut ptw, mut avg) = total_correlation(dist);
    if dist.n_vars % 2 == 1 {
        avg = -avg;
        for v in ptw.values_mut() {
            *v = -*v;
        }
    }
    let all: Vec<_> = (0..dist.n_vars).collect();
    let mut key = Vec::with_capacity(dist.n_vars);
    let mut scores = Vec::new();
    for k in 2..dist.n_vars {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for group in combinations(&all, k) {
            let reduced = get_marginal_distribution(&group, dist);
            scores.resize(reduced.len(), 0.0);
            avg += sign * visit_total_correlation(&reduced, |j, value| scores[j] = value);
            for (s, v) in &mut ptw {
                key.clear();
                key.extend(group.iter().map(|&i| s[i]));
                *v += sign * scores[reduced.index[&key]];
            }
        }
    }
    (ptw, avg)
}

pub fn tse_complexity(dist: &DiscreteDist, num_samples: usize, seed: u64) -> f64 {
    let n = dist.n_vars;
    let tc_whole = mean_total_correlation(dist);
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
            tcs += mean_total_correlation(&marg);
        }
        let exp_tc = tcs / (subsets.len() as f64);
        sum_diff += null_tc - exp_tc;
    }
    sum_diff
}

// =========================================================================
// Optimization: Constrained Maximum Entropy Distributions (Fast IPF)
// =========================================================================

// With all (n-1)-marginals fixed on a binary grid, any perturbation flips
// sign across each edge. Hence q = p + t on even cells and p - t on odd
// cells. The entropy derivative vanishes when the two parity products agree.
// The feasible interval can collapse to a point, e.g. for the AND gate.
fn binary_maxent(p: &[f64]) -> Vec<f64> {
    let parity = |i: usize| (i.count_ones() & 1) as usize;
    let mut minima = [f64::INFINITY; 2];
    for (i, &v) in p.iter().enumerate() {
        let k = parity(i);
        minima[k] = minima[k].min(v);
    }
    let width = minima[0] + minima[1];
    let half = width / 2.0;
    if half == 0.0 {
        return p.to_vec();
    }

    // At either endpoint the smallest cell of one parity vanishes. Solve
    // directly for its distance from the nearer endpoint. Computing p_i ± t
    // would discard that cell when the optimum is many ulps closer to the
    // endpoint than to zero, even when its probability is representable.
    let mut offsets: Vec<_> = p
        .iter()
        .enumerate()
        .map(|(i, v)| v - minima[parity(i)])
        .collect();
    let log_ratio = |side: usize, distance: f64| {
        let mut sum = 0.0;
        for (i, &v) in offsets.iter().enumerate() {
            if parity(i) == side {
                sum += (v + distance).ln();
            } else {
                sum -= (v + (width - distance)).ln();
            }
        }
        sum
    };
    let side = usize::from(log_ratio(0, half) < 0.0);
    let (mut lo, mut hi) = (0.0, half);
    let distance = loop {
        let mid = (lo + hi) / 2.0;
        if mid == lo || mid == hi {
            break hi;
        }
        let ratio = log_ratio(side, mid);
        if ratio == 0.0 {
            break mid;
        } else if ratio < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    };
    for (i, v) in offsets.iter_mut().enumerate() {
        *v += if parity(i) == side {
            distance
        } else {
            width - distance
        };
    }
    offsets
}

struct ConstraintPlan {
    n_bins: usize,
    target_probs: Vec<f64>,
    state_to_bin: Vec<usize>,
}

// IPF may converge as slowly as 1/iterations for boundary solutions. Take
// an occasional damped Newton step in the same log-linear model. Denote the
// stacked marginalization operator by A and current masses by q. We want
// A diag(q) d = A(p-q), d in range(Aᵀ). Applying Aᵀ diag(1/Aq) gives a
// self-adjoint system in the q-weighted inner product. Its matrix-vector
// product uses only marginal sums, without building a dense Hessian.
fn accelerate_ipf(q: &mut [f64], plans: &[ConstraintPlan], observed: &[f64]) {
    let n = q.len();
    let mut residual = vec![0.0; n];
    let masses: Vec<_> = plans.iter().map(|plan| {
        let mut marginal = vec![0.0; plan.n_bins];
        for (&b, &x) in plan.state_to_bin.iter().zip(q.iter()) {
            marginal[b] += x;
        }
        for (i, &b) in plan.state_to_bin.iter().enumerate() {
            if marginal[b] > 0.0 && q[i] > 0.0 {
                residual[i] += (plan.target_probs[b] - marginal[b]) / marginal[b];
            }
        }
        marginal
    }).collect();
    let dot = |x: &[f64], y: &[f64]| -> f64 {
        (0..n).map(|i| q[i] * x[i] * y[i]).sum()
    };
    let mut d = vec![0.0; n];
    let mut search = residual.clone();
    let initial = dot(&residual, &residual);
    let mut r2 = initial;
    let mut action = vec![0.0; n];
    let mut sums = vec![0.0; n];
    for _ in 0..n.min(128) {
        if r2 <= initial * 1e-22 || !r2.is_finite() {
            break;
        }
        action.fill(0.0);
        for (plan, marginal) in plans.iter().zip(&masses) {
            sums[..plan.n_bins].fill(0.0);
            for (i, &b) in plan.state_to_bin.iter().enumerate() {
                sums[b] += q[i] * search[i];
            }
            for (i, &b) in plan.state_to_bin.iter().enumerate() {
                if q[i] > 0.0 {
                    action[i] += sums[b] / marginal[b];
                }
            }
        }
        let denom = dot(&search, &action);
        if denom <= 0.0 || !denom.is_finite() {
            break;
        }
        let alpha = r2 / denom;
        for i in 0..n {
            d[i] += alpha * search[i];
            residual[i] -= alpha * action[i];
        }
        let next = dot(&residual, &residual);
        for i in 0..n {
            search[i] = residual[i] + (next / r2) * search[i];
        }
        r2 = next;
    }

    // Backtrack until KL(p || q) decreases. Multiplication by exp(step*d)
    // preserves all structural zeros and the log-linear form on the support.
    let slope: f64 = (0..n).map(|i| (observed[i] - q[i]) * d[i]).sum();
    if !slope.is_finite() || slope <= 0.0 {
        return;
    }
    let target: f64 = (0..n).map(|i| observed[i] * d[i]).sum();
    let mut step = 1.0;
    for _ in 0..32 {
        let mut delta = 0.0;
        for i in 0..n {
            delta += q[i] * (step * d[i]).exp_m1();
        }
        if delta.is_finite() && delta > -1.0 && delta.ln_1p() <= step * (target - 0.01 * slope) {
            for i in 0..n {
                action[i] = q[i] * (step * d[i]).exp() / (1.0 + delta);
            }
            if (0..n).all(|i| action[i].is_finite() && (observed[i] == 0.0 || action[i] > 0.0)) {
                q.copy_from_slice(&action);
                return;
            }
        }
        step *= 0.5;
    }
}

fn check_maxent_law(dist: &DiscreteDist) -> Result<(), String> {
    let n = dist.n_vars;
    if n == 0
        || dist.states.len() != dist.probs.len()
        || dist.states.iter().any(|s| s.len() != n)
        || dist.probs.iter().any(|&v| !v.is_finite() || v < 0.0)
        || (dist.probs.iter().sum::<f64>() - 1.0).abs() > 1e-7
    {
        return Err("Maximum entropy needs a normalized law over one or more variables.".into());
    }
    Ok(())
}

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

    check_maxent_law(dist)?;
    let n = dist.n_vars;
    if order.is_some_and(|k| k == 0 || k > n) {
        return Err("Marginal order must be between 1 and the number of variables.".into());
    }
    if max_iters == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err("max_iters and tol must be positive, with finite tol.".into());
    }
    if marginal_constraints.is_some_and(|cs| cs.iter().any(|c| {
        c.iter().enumerate().any(|(i, &j)| j >= n || c[..i].contains(&j))
    })) {
        return Err("Each constraint must contain distinct, in-range variables.".into());
    }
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
    let total_grid = alphabets
        .iter()
        .try_fold(1usize, |v, a| v.checked_mul(a.len()))
        .ok_or("Maximum entropy grid is too large")?;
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

    let fixed_joint = constraints.iter().any(|c| c.len() == n);
    let all_facets = n >= 2 && alphabets.iter().all(|a| a.len() == 2) &&
        (0..n).all(|i| constraints.iter().any(|c| c.len() == n - 1 && !c.contains(&i)));
    if fixed_joint || all_facets {
        let p: Vec<_> = grid_states
            .iter()
            .map(|s| dist.get(s).unwrap_or(0.0))
            .collect();
        let q = if fixed_joint { p } else { binary_maxent(&p) };
        return Ok(DiscreteDist::from_pairs(
            grid_states.into_iter().zip(q).collect(),
        ));
    }

    // Precompute compact index mappings for each constraint.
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
    let mut cur_marg: Vec<f64> = Vec::new();
    let mut scales: Vec<f64> = Vec::new();

    let mut observed = None;
    for sweep in 1..=max_iters {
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
        if sweep >= 16 && sweep % 4 == 0 {
            let p = observed.get_or_insert_with(|| {
                grid_states
                    .iter()
                    .map(|s| dist.get(s).unwrap_or(0.0))
                    .collect::<Vec<_>>()
            });
            accelerate_ipf(&mut q, &plans, p);
        }
        // A small change between iterates does not certify feasibility,
        // particularly on the boundary of the simplex.
        let feasible = plans.iter().all(|plan| {
            cur_marg.clear();
            cur_marg.extend_from_slice(&plan.target_probs);
            for (si, &prob) in q.iter().enumerate() {
                cur_marg[plan.state_to_bin[si]] -= prob;
            }
            cur_marg.iter().map(|r| r.abs()).sum::<f64>() <= tol
        });
        if feasible {
            return Ok(DiscreteDist::from_pairs(
                grid_states.into_iter().zip(q).collect(),
            ));
        }
    }
    Err("IPF did not match all constrained marginals within tolerance".into())
}

pub fn connected_information(
    dist: &DiscreteDist,
    maximum_order: Option<usize>,
) -> Result<Vec<f64>, String> {
    let max_ord = maximum_order.unwrap_or(dist.n_vars);
    if !(1..=dist.n_vars).contains(&max_ord) {
        return Err("maximum_order must be between 1 and the number of variables.".into());
    }
    check_maxent_law(dist)?;
    // The projected distributions share all univariate marginals, hence
    // H(Q_{k-1}) - H(Q_k) = TC(Q_k) - TC(Q_{k-1}). The endpoints are
    // the product (TC = 0) and the original law, neither needs a grid.
    let mut previous = 0.0;
    let mut profile = Vec::with_capacity(max_ord - 1);
    for order in 2..=max_ord {
        let tc = if order == dist.n_vars {
            mean_total_correlation(dist)
        } else {
            let q =
                constrained_maximum_entropy_distributions(dist, None, Some(order), 10_000, 1e-10)?;
            mean_total_correlation(&q)
        };
        profile.push(tc - previous);
        previous = tc;
    }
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
    -union_probability(atom, state, dist).log2()
}

fn union_probability(atom: &Atom, state: &[i64], dist: &DiscreteDist) -> f64 {
    let mut union_prob = 0.0;
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        let matches_any = atom
            .iter()
            .any(|src| src.iter().all(|&idx| s[idx] == state[idx]));
        if matches_any {
            union_prob += p;
        }
    }
    union_prob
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

// Compile an antichain pair into global indices once for all observations.
// A single PID target is the antichain containing that whole target.
struct Events {
    left: Atom,
    right: Atom,
    joint: Atom,
}

impl Events {
    fn new(left: &Atom, right: Option<&Atom>, inputs: &[usize], target: &[usize]) -> Self {
        let project = |group: &Atom, ids: &[usize]| -> Atom {
            group
                .iter()
                .map(|g| {
                    let mut v: Vec<_> = g.iter().map(|&i| ids[i]).collect();
                    v.sort_unstable();
                    v.dedup();
                    v
                })
                .collect()
        };
        let left = project(left, inputs);
        let right = match right {
            None => vec![sorted_union(target, &[])],
            Some(group) => project(group, target),
        };
        let mut joint = Vec::with_capacity(left.len() * right.len());
        for a in &left {
            for b in &right {
                joint.push(sorted_union(a, b));
            }
        }
        Self { left, right, joint }
    }

    fn score_from_surprisals(&self, h: impl Fn(&Atom) -> f64) -> f64 {
        h(&self.left) + h(&self.right) - h(&self.joint)
    }

    fn score(&self, mass: impl Fn(&Atom) -> f64) -> f64 {
        let (p, x, y) = (mass(&self.joint), mass(&self.left), mass(&self.right));
        if x * y < f64::MIN_POSITIVE {
            p.log2() - x.log2() - y.log2()
        } else {
            kl_cell(p, x * y).0 / LOG_2
        }
    }
}

// Taking the minimum of surprisals corresponds to taking the largest
// matching probability. Keep these masses in probability space until
// the log ratio, and only compute the marginals used by the lattice.
fn event_marginals(
    events: &[Events],
    dist: &DiscreteDist,
    kind: &str,
) -> Option<FxHashMap<Vec<usize>, DiscreteDist>> {
    if kind != "ipm" {
        return None;
    }
    let mut result = FxHashMap::default();
    for event in events {
        for group in event.left.iter().chain(&event.right).chain(&event.joint) {
            result
                .entry(group.clone())
                .or_insert_with(|| get_marginal_distribution(group, dist));
        }
    }
    Some(result)
}

fn event_scores(
    events: &[Events],
    state: &[i64],
    dist: &DiscreteDist,
    marginals: Option<&FxHashMap<Vec<usize>, DiscreteDist>>,
) -> Vec<f64> {
    let mass = |atom: &Atom| {
        if let Some(cache) = marginals {
            atom.iter()
                .map(|group| cache[group].get(&reduce_state(state, group)).unwrap())
                .fold(0.0, f64::max)
        } else {
            union_probability(atom, state, dist)
        }
    };
    events.iter().map(|event| event.score(mass)).collect()
}

pub fn ipm_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    Events::new(atom, None, inputs, target)
        .score_from_surprisals(|g| hmin_discrete_redundancy(g, state, sources, dist))
}

pub fn ipm_discrete_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    Events::new(&atom.0, Some(&atom.1), inputs, target)
        .score_from_surprisals(|g| hmin_discrete_redundancy(g, state, sources, dist))
}

pub fn isx_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    _sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    if dist.get(state).unwrap_or(0.0) == 0.0 {
        return 0.0;
    }
    Events::new(atom, None, inputs, target).score(|g| union_probability(g, state, dist))
}

pub fn isx_discrete_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    dist: &DiscreteDist,
) -> f64 {
    if dist.get(state).unwrap_or(0.0) == 0.0 {
        return 0.0;
    }
    Events::new(&atom.0, Some(&atom.1), inputs, target).score(|g| union_probability(g, state, dist))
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
        if prob == 0.0 {
            continue;
        }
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

        let mut terms: FxHashMap<State, (ProductKl, usize)> = FxHashMap::default();
        for (st, &p_st) in joint_marg.states.iter().zip(joint_marg.probs.iter()) {
            let s_part = &st[..ns];
            let t_part = &st[ns..];
            let p_s = src_marg.get(s_part).unwrap_or(0.0);
            let p_t = target_marg.get(t_part).unwrap_or(0.0);
            if p_t > 0.0 {
                let (kl, count) = terms.entry(t_part.to_vec()).or_default();
                kl.add(p_st / p_t, p_s, || p_s.ln());
                *count += 1;
            }
        }
        let mut map = FxHashMap::default();
        for (t, (kl, count)) in terms {
            let value = kl.bits(count == src_marg.len(), || {
                src_marg
                    .states
                    .iter()
                    .zip(&src_marg.probs)
                    .filter_map(|(s, &p)| {
                        let mut joint = s.clone();
                        joint.extend_from_slice(&t);
                        joint_marg.get(&joint).is_none().then_some(p)
                    })
                    .sum()
            });
            map.insert(t, value);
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

    let events: Vec<_> = lattice
        .atoms
        .iter()
        .map(|a| Events::new(a, None, inputs, target))
        .collect();
    let marginals = event_marginals(&events, dist, redundancy_function);
    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<(State, State), Vec<(Atom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        if prob == 0.0 {
            continue;
        }
        let total = event_scores(&events, state, dist, marginals.as_ref());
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

    let events: Vec<_> = lattice
        .atoms
        .iter()
        .map(|(a, b)| Events::new(a, Some(b), inputs, target))
        .collect();
    let marginals = event_marginals(&events, dist, redundancy_function);

    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<(State, State), Vec<(ProductAtom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        if prob == 0.0 {
            continue;
        }
        let total = event_scores(&events, state, dist, marginals.as_ref());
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
    check_support(posterior, prior)?;
    let rf = redundancy_function.to_lowercase();
    let (ptw_prior, avg_prior) = partial_entropy_decomposition(prior, &rf)?;
    let (ptw_post, _) = partial_entropy_decomposition(posterior, &rf)?;

    let atoms: Vec<Atom> = avg_prior.iter().map(|(a, _)| a.clone()).collect();
    let n_nodes = atoms.len();
    let mut avg_vals = vec![0.0; n_nodes];
    let mut ptw: FxHashMap<State, Vec<(Atom, f64)>> = FxHashMap::default();

    for (state, &prob) in posterior.states.iter().zip(posterior.probs.iter()) {
        if prob == 0.0 {
            continue;
        }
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
    if total == 0.0 || !total.is_finite() {
        f64::NAN
    } else {
        rc / total
    }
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
                    q_0y_1y_pairs.push((vec![x0, x1, y], (p0y / py) * p1y));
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
    alpha_scores(dist, alpha, num_samples, definition, seed, None)
}

// Evaluate on the observed support, optionally under the product of the
// marginals. Both laws must use identical subsets for a sampled TC spectrum.
fn alpha_scores(
    dist: &DiscreteDist,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
    product: Option<&[FxHashMap<i64, f64>]>,
) -> Result<FxHashMap<State, f64>, String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let n = dist.n_vars;
    if !(1..=n).contains(&alpha) || num_samples == Some(0) {
        return Err("Require 1 <= alpha <= n_vars and a positive sample count.".into());
    }
    let init_val = match definition {
        "min" => f64::INFINITY,
        "max" => f64::NEG_INFINITY,
        _ => 0.0,
    };
    let mut alpha_syns: FxHashMap<State, f64> = dist
        .states
        .iter()
        .zip(&dist.probs)
        .filter(|&(_, &p)| p > 0.0)
        .map(|(s, _)| (s.clone(), init_val))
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
    let update = |entry: &mut f64, h: f64| match definition {
        "min" => *entry = entry.min(h),
        "max" => *entry = entry.max(h),
        _ => *entry += h / num_sources as f64,
    };

    for source in &sources {
        if let Some(marginals) = product {
            // Independence makes the conditional surprisal a sum over
            // just the selected variables. Their product can underflow.
            for (state, entry) in &mut alpha_syns {
                let h = source
                    .iter()
                    .map(|&i| -marginals[i][&state[i]].log2())
                    .sum();
                update(entry, h);
            }
            continue;
        }
        let complement: Vec<_> = (0..n)
            .filter(|i| source.binary_search(i).is_err())
            .collect();
        let margin = get_marginal_distribution(&complement, dist);
        for (s, &p) in dist.states.iter().zip(&dist.probs) {
            if let Some(entry) = alpha_syns.get_mut(s) {
                let mass = margin.get(&reduce_state(s, &complement)).unwrap();
                update(entry, -(p / mass).log2());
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
    entropy_orders(dist, num_samples, definition, seed, None)
}

fn entropy_orders(
    dist: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
    product: Option<&[FxHashMap<i64, f64>]>,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    let n = dist.n_vars;
    let mut spectra: FxHashMap<State, Vec<f64>> = dist
        .states
        .iter()
        .zip(&dist.probs)
        .filter(|&(_, &p)| p > 0.0)
        .map(|(s, _)| (s.clone(), Vec::with_capacity(n)))
        .collect();

    for alpha in 1..=n {
        let syns = alpha_scores(
            dist,
            alpha,
            num_samples,
            definition,
            seed.wrapping_add(alpha as u64),
            product,
        )?;
        for (state, val) in syns {
            spectra.get_mut(&state).unwrap().push(val);
        }
    }
    for values in spectra.values_mut() {
        for i in (1..n).rev() {
            values[i] -= values[i - 1];
        }
    }
    Ok(spectra)
}

fn spectrum_difference(
    prior: &FxHashMap<State, Vec<f64>>,
    mut posterior: FxHashMap<State, Vec<f64>>,
) -> FxHashMap<State, Vec<f64>> {
    for (state, bins) in &mut posterior {
        for (v, &q) in bins.iter_mut().zip(&prior[state]) {
            *v = q - *v;
        }
    }
    posterior
}

pub fn partial_kullback_leibler_spectra(
    posterior: &DiscreteDist,
    prior: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    check_support(posterior, prior)?;
    let prior_spec = partial_entropy_spectra(prior, num_samples, definition, seed)?;
    let post_spec = partial_entropy_spectra(posterior, num_samples, definition, seed)?;
    Ok(spectrum_difference(&prior_spec, post_spec))
}

pub fn partial_total_correlation_spectra(
    dist: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    let marginals = univariate_marginals(dist);
    let post = partial_entropy_spectra(dist, num_samples, definition, seed)?;
    let prior = entropy_orders(dist, num_samples, definition, seed, Some(&marginals))?;
    Ok(spectrum_difference(&prior, post))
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

/// Extend a prefix-closed LZ78 dictionary. A suffix that is already a phrase
/// creates no entry. Each symbol is consumed exactly once, including the
/// symbol that distinguishes a new phrase from its longest known prefix.
fn extend_lz78(
    seq: &[u64],
    children: &mut Vec<FxHashMap<u64, usize>>,
    mut phrases: Option<&mut Vec<Vec<u64>>>,
) {
    let mut node = 0;
    let mut start = 0;
    for (j, &symbol) in seq.iter().enumerate() {
        if let Some(&next) = children[node].get(&symbol) {
            node = next;
        } else {
            let new_id = children.len();
            children.push(FxHashMap::default());
            children[node].insert(symbol, new_id);
            if let Some(ref mut ps) = phrases {
                ps.push(seq[start..=j].to_vec());
            }
            start = j + 1;
            node = 0;
        }
    }
}

fn lz78_rate(count: usize, n: usize) -> f64 {
    if count == 0 {
        return 0.0;
    }
    let c = count as f64;
    c * c.log2() / n as f64
}

pub fn lempel_ziv_complexity(seq: &[u64], return_dict: bool) -> (f64, Option<Vec<Vec<u64>>>) {
    let n = seq.len();
    // Trie: each node has transitions symbol -> child_node_id.
    // Root is node 0 (empty phrase). Every non-root node represents a unique phrase in dictionary.
    let mut children: Vec<FxHashMap<u64, usize>> = vec![FxHashMap::default()];
    let mut phrases = return_dict.then(Vec::new);
    extend_lz78(seq, &mut children, phrases.as_mut());
    (lz78_rate(children.len() - 1, n), phrases)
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
    if x.len() != y.len() {
        return f64::NAN;
    }
    let joint = pair_sequences(x, y);
    lempel_ziv_complexity(x, false).0 + lempel_ziv_complexity(y, false).0
        - lempel_ziv_complexity(&joint, false).0
}

pub fn conditional_lempel_ziv_complexity(x: &[u64], y: &[u64]) -> f64 {
    if x.len() != y.len() {
        return f64::NAN;
    }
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
    if n <= 1 {
        return 0.0;
    }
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

/// LZ78 rate for the new phrases in x after seeding the dictionary with y.
pub fn cross_lempel_ziv_complexity(x: &[u64], y: &[u64]) -> f64 {
    let mut children = vec![FxHashMap::default()];
    extend_lz78(y, &mut children, None);
    let initial = children.len();
    extend_lz78(x, &mut children, None);
    lz78_rate(children.len() - initial, x.len())
}

/// Experimental overlapping parser retained for reproducing syntropy results.
pub fn syntropy_cross_lempel_ziv_complexity(x: &[u64], y: &[u64]) -> f64 {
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

/// Align pseudocounts with observations without dropping any empirical mass.
fn dirichlet_counts(
    data: &ArrayView2<i64>,
    alphabet: Option<&[State]>,
) -> Result<(Vec<State>, Vec<f64>), String> {
    let (observed, n_samples) = count_columns(data);
    if n_samples == 0 {
        return Err("At least one sample is required.".into());
    }
    let Some(states) = alphabet else {
        return Ok(observed.into_iter().map(|(s, n)| (s, n as f64)).unzip());
    };
    let support: FxHashSet<_> = states.iter().collect();
    if support.len() != states.len()
        || states.iter().any(|s| s.len() != data.nrows())
        || observed.iter().any(|(s, _)| !support.contains(s))
    {
        return Err("The alphabet must contain distinct states covering all observations.".into());
    }
    let obs_map: FxHashMap<State, u64> = observed.into_iter().collect();
    let counts = states
        .iter()
        .map(|s| *obs_map.get(s).unwrap_or(&0) as f64)
        .collect();
    Ok((states.to_vec(), counts))
}

pub fn dirichlet_probabilities(
    data: &ArrayView2<i64>,
    prior: DirichletPrior<'_>,
    alphabet: Option<&[State]>,
) -> Result<DiscreteDist, String> {
    let (states, counts) = dirichlet_counts(data, alphabet)?;
    let n_samples = data.ncols();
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
    if !alpha_sum.is_finite() || alpha_vec.iter().any(|&a| a < 0.0) {
        return Err("Dirichlet pseudocounts must be nonnegative and finite.".into());
    }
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
    construct_joint_distribution(data)
}

pub fn miller_madow_entropy(data: &ArrayView2<i64>) -> f64 {
    if data.ncols() == 0 {
        return f64::NAN;
    }
    let n = data.ncols() as f64;
    let dist = plugin_probabilities(data);
    let (_, ent_bits) = shannon_entropy(&dist);
    let ent_nats = ent_bits * LOG_2;
    let k = dist.len() as f64;
    ent_nats + (k - 1.0) / (2.0 * n)
}

pub fn grassberger_entropy(data: &ArrayView2<i64>) -> f64 {
    let (counts, n_samples) = count_columns(data);
    if n_samples == 0 {
        return f64::NAN;
    }
    let nf = n_samples as f64;
    // Grassberger, physics/0307138, note [14] gives the fixed-N
    // binomial version of Eq. (23), replacing ln(N) with psi(N).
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
        return f64::NAN;
    }
    let nf = n_samples as f64;
    let f1 = counts.iter().filter(|&&(_, c)| c == 1).count() as f64;
    // For all singletons use the 1/N coverage convention of entropy.ChaoShen.
    let cov = (nf - f1).max(1.0) / nf;
    let mut h = 0.0;
    for (_, c) in counts {
        let p_adj = cov * (c as f64) / nf;
        if p_adj > 0.0 {
            // Horvitz-Thompson inclusion probability 1 - (1 - p_adj)^N.
            let observed = -(nf * (-p_adj).ln_1p()).exp_m1();
            h -= p_adj * p_adj.ln() / observed;
        }
    }
    h
}

pub fn dirichlet_entropy(
    data: &ArrayView2<i64>,
    alphabet: Option<&[State]>,
    alpha: Option<f64>,
) -> f64 {
    let Ok((_, counts)) = dirichlet_counts(data, alphabet) else {
        return f64::NAN;
    };
    if alpha.is_some_and(|a| !a.is_finite() || a < 0.0) {
        return f64::NAN;
    }
    let k = counts.len() as f64;
    let n: f64 = counts.iter().sum();
    let a = alpha.unwrap_or(1.0 / k);
    let denom = n + k * a;
    let sum_term: f64 = counts
        .iter()
        .map(|&c| {
            let av = c + a;
            (av / denom) * digamma(av + 1.0)
        })
        .sum();
    digamma(denom + 1.0) - sum_term
}

/// First-order MI bias in nats with observed support (Panzeri & Treves, Eq. 6).
/// Only under full support does the numerator reduce to (r - 1)(c - 1).
pub(crate) fn mi_bias_nats(joint: usize, x: usize, y: usize, samples: usize) -> f64 {
    (joint as f64 - x as f64 - y as f64 + 1.0) / (2.0 * samples as f64)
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
    let r = get_marginal_distribution(&local_x, &joint_dist).len();
    let c = get_marginal_distribution(&local_y, &joint_dist).len();
    let (_, mi_bits) = mutual_information(&local_x, &local_y, &joint_dist);
    mi_bits * LOG_2 - mi_bias_nats(joint_dist.len(), r, c, n_samples)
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
    fn local_interaction_scores_follow_the_projected_state_order() {
        // Relabel XOR, shuffle its rows, split one atom and include
        // a state outside the support with zero probability.
        let dist = DiscreteDist::from_pairs(vec![
            (vec![2, -1, 2], 0.125),
            (vec![8, 1, 1], 0.0),
            (vec![-4, 1, 2], 0.25),
            (vec![2, 1, -1], 0.25),
            (vec![2, -1, 2], 0.125),
            (vec![-4, -1, -1], 0.25),
        ]);
        for (scores, mean) in [o_information(&dist), co_information(&dist)] {
            assert_eq!(scores.len(), 4);
            assert!(!scores.contains_key(&[8, 1, 1][..]));
            assert!(scores.values().all(|v| (v + 1.0).abs() < 1e-14));
            assert!((mean + 1.0).abs() < 1e-14);
        }
        assert_eq!(mean_total_correlation(&dist), total_correlation(&dist).1);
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
