mod precise;

use crate::core_math::{
    CompensatedSum, LOG_2, alpha_subsets, combinations, compensated_sum, digamma, kl_cell,
    kl_cell_with_delta, powerset_nonempty, tse_subsets,
};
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

    fn tail(&self, i: usize) -> f64 {
        compensated_sum(self.probs[..i].iter().chain(&self.probs[i + 1..]).copied())
    }

    fn surprisal(&self, i: usize) -> f64 {
        // At most one cell can exceed 1/2. Its mass may round to one
        // even though the other outcomes have positive probability.
        if self.probs[i] > 0.5 {
            -(-self.tail(i)).ln_1p() / LOG_2
        } else {
            -self.probs[i].log2()
        }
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

impl IDepResult {
    // Sampled approximations can overshoot the exact edge bounds. Project
    // only the two fitted edges, preserving the three measured MI totals.
    // If those totals themselves are inconsistent, finite-sample signed
    // atoms are unavoidable and remain visible.
    pub(crate) fn from_sampled_edges(
        a: f64,
        b: f64,
        observed: f64,
        conditional: f64,
        loss: f64,
    ) -> Result<Self, String> {
        if [a, b, observed, conditional, loss]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(
                "I_dep requires finite mutual information and conditional information".into(),
            );
        }
        let weak = a.min(b);
        let unique = weak
            .min(observed)
            .min(conditional.max(0.0))
            .min((observed - loss).max(0.0));
        let red = weak - unique;
        let (unq0, unq1) = if unique >= 0.0 {
            ((a - weak) + unique, (b - weak) + unique)
        } else if a <= b {
            (unique, b - red)
        } else {
            (a - red, unique)
        };
        Ok(Self {
            unq0,
            unq1,
            red,
            syn: observed - unique,
        })
    }

    /// Evaluate the James et al. edges from the less informative source.
    /// In the completion with independent predictors given Y, the i edge
    /// equals I(X;Y) - I(X;Z). The k edge is I(X;Y|Z) in the pairwise
    /// completion. Both avoid subtracting the other source's (possibly
    /// much larger) MI from the joint MI.
    pub(crate) fn from_dependency_edges(
        a: f64,
        b: f64,
        shared: f64,
        pair_cmi: f64,
        observed_cmi: f64,
    ) -> Result<Self, String> {
        if [a, b, shared, pair_cmi, observed_cmi]
            .iter()
            .any(|v| !v.is_finite())
        {
            return Err(
                "I_dep requires finite mutual information and conditional information".into(),
            );
        }
        let weak = a.min(b);
        // The observed law satisfies all pairwise constraints. Its CMI
        // bounds the minimum attainable here, up to numerical fit error.
        let cap = pair_cmi.min(observed_cmi);
        let red = shared.max(weak - cap).min(weak);
        let unique = (weak - shared).max(0.0).min(cap);
        // The difference between the two unique atoms is a - b.
        // Near-duplicate predictors can share almost all their MI,
        // so subtracting the rounded redundancy would lose either atom.
        let (unq0, unq1) = ((a - weak) + unique, (b - weak) + unique);
        Ok(Self {
            unq0,
            unq1,
            red,
            syn: observed_cmi - unique,
        })
    }
}

// =========================================================================
// Utilities
// =========================================================================

pub fn reduce_state(state: &[i64], idxs: &[usize]) -> State {
    idxs.iter().map(|&i| state[i]).collect()
}

fn marginal_parts<T: Default + std::ops::AddAssign<f64>>(
    idxs: &[usize],
    dist: &DiscreteDist,
) -> FxHashMap<State, T> {
    let mut map: FxHashMap<State, T> = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        let r = reduce_state(s, idxs);
        *map.entry(r).or_default() += p;
    }
    map
}

fn marginal_probabilities(idxs: &[usize], dist: &DiscreteDist) -> FxHashMap<State, f64> {
    marginal_parts::<CompensatedSum>(idxs, dist)
        .into_iter()
        .map(|(key, value)| (key, value.total()))
        .collect()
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
    try_generate_closed_distribution(n, seed).expect("Binary state space too large")
}

/// Fallible variant for callers that accept a user supplied dimension.
pub fn try_generate_closed_distribution(n: usize, seed: u64) -> Result<DiscreteDist, String> {
    let too_large = "The binary state space is too large to enumerate";
    if n >= usize::BITS as usize {
        return Err(too_large.into());
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let total_states = 1usize << n;
    let mut candidates = Vec::new();
    candidates
        .try_reserve_exact(total_states)
        .map_err(|_| too_large)?;
    candidates.extend(0..total_states);
    candidates.shuffle(&mut rng);

    // Greedy packing in the shuffled order, marking just the Hamming-1
    // neighbors instead of scanning the entire support for every candidate.
    let mut support: Vec<usize> = Vec::new();
    let mut blocked = vec![false; total_states];
    for cand in candidates {
        if !blocked[cand] {
            support.push(cand);
            for bit in 0..n {
                blocked[cand ^ (1 << bit)] = true;
            }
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
    Ok(DiscreteDist::from_pairs(pairs))
}

// =========================================================================
// Shannon measures (bits)
// =========================================================================

pub fn shannon_entropy(dist: &DiscreteDist) -> (FxHashMap<State, f64>, f64) {
    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (i, (s, &p)) in dist.states.iter().zip(&dist.probs).enumerate() {
        if p > 0.0 {
            let h = dist.surprisal(i);
            ptw.insert(s.clone(), h);
            avg += p * h;
        }
    }
    (ptw, avg)
}

// A marginal and its cells are summed in different orders, so two
// balanced outcomes can *both* round above half the marginal. Only
// use the complement near probability one, well clear of that tie.
// The same test must determine which masses are included in the tail.
fn use_complement(p: f64, mass: f64) -> bool {
    p > 0.75 * mass
}

fn conditional_surprisal(p: f64, mass: f64, tail: f64) -> f64 {
    if use_complement(p, mass) {
        -(-tail / mass).ln_1p() / LOG_2
    } else {
        -(p / mass).log2()
    }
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
    let mut tails = vec![0.0; marginal_y.len()];
    for (s, &p) in marginal_xy.states.iter().zip(&marginal_xy.probs) {
        let i = marginal_y.index[&s[nx..]];
        if !use_complement(p, marginal_y.probs[i]) {
            tails[i] += p;
        }
    }

    let mut ptw = FxHashMap::default();
    let mut avg = 0.0;
    for (s, &p_xy) in marginal_xy.states.iter().zip(marginal_xy.probs.iter()) {
        if p_xy > 0.0 {
            let sy = &s[nx..];
            let i = marginal_y.index[sy];
            let p_y = marginal_y.probs[i];
            let h = conditional_surprisal(p_xy, p_y, tails[i]);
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
    shifted: CompensatedSum,
    omitted: CompensatedSum,
}

impl ProductKl {
    fn add(&mut self, p: f64, q: f64, log_q: impl FnOnce() -> f64) -> f64 {
        self.add_delta(p, q, p - q, log_q)
    }

    fn add_delta(&mut self, p: f64, q: f64, delta: f64, log_q: impl FnOnce() -> f64) -> f64 {
        let (lr, term) = if p > 0.0 && q < f64::MIN_POSITIVE {
            // A positive product may round to zero even with finite log q.
            let lr = p.ln() - log_q();
            (lr, p.mul_add(lr, q - p))
        } else {
            kl_cell_with_delta(p, q, delta)
        };
        self.shifted += term;
        self.omitted += delta;
        lr / LOG_2
    }

    fn bits(self, complete: bool, missing_mass: impl FnOnce() -> f64) -> f64 {
        let omitted = self.omitted.total();
        let shifted = self.shifted.total();
        let missing = if complete {
            0.0
        } else if omitted.abs() + shifted < 1e-4 {
            // Near independence the residual itself can lose all its
            // significant digits, even when p and q are dyadic.
            missing_mass()
        } else {
            omitted.max(0.0)
        };
        (shifted + missing) / LOG_2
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

// A nearly certain row or column can round to probability one. In
// that case compute p(x,y)-p(x)p(y) via the opposite row or column.
// Each tail is accumulated once, including for large sparse alphabets.
struct RarePair<'a> {
    x: Option<&'a [i64]>,
    y: Option<&'a [i64]>,
    a: f64,
    b: f64,
    neither: f64,
    not_x: FxHashMap<&'a [i64], CompensatedSum>,
    not_y: FxHashMap<&'a [i64], CompensatedSum>,
}

impl<'a> RarePair<'a> {
    fn new(
        joint: &'a DiscreteDist,
        nx: usize,
        mx: &'a FxHashMap<State, f64>,
        my: &'a FxHashMap<State, f64>,
    ) -> Option<Self> {
        let common = |m: &'a FxHashMap<State, f64>| {
            m.iter()
                .find_map(|(s, &p)| (p > 0.999).then_some(s.as_slice()))
        };
        let (x, y) = (common(mx), common(my));
        if x.is_none() && y.is_none() {
            return None;
        }
        let mut a = CompensatedSum::default();
        let mut b = CompensatedSum::default();
        let mut neither = CompensatedSum::default();
        let mut not_x = FxHashMap::default();
        let mut not_y = FxHashMap::default();
        for (s, &p) in joint.states.iter().zip(&joint.probs) {
            let (u, v) = s.split_at(nx);
            let outside_x = x.is_some_and(|k| k != u);
            let outside_y = y.is_some_and(|k| k != v);
            if outside_x {
                a += p;
                *not_x.entry(v).or_insert_with(CompensatedSum::default) += p;
            }
            if outside_y {
                b += p;
                *not_y.entry(u).or_insert_with(CompensatedSum::default) += p;
            }
            if outside_x && outside_y {
                neither += p;
            }
        }
        Some(Self {
            x,
            y,
            a: a.total(),
            b: b.total(),
            neither: neither.total(),
            not_x,
            not_y,
        })
    }

    fn delta(&self, x: &[i64], y: &[i64], p: f64, px: f64, py: f64) -> f64 {
        match (self.x == Some(x), self.y == Some(y)) {
            (true, true) => (-self.a).mul_add(self.b, self.neither),
            (true, false) => self
                .a
                .mul_add(py, -self.not_x.get(y).copied().unwrap_or_default().total()),
            (false, true) => self
                .b
                .mul_add(px, -self.not_y.get(x).copied().unwrap_or_default().total()),
            (false, false) => p - px * py,
        }
    }
}

pub fn mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State), f64>, f64) {
    mi_scores::<true>(idxs_x, idxs_y, dist)
}

// Average-only PID scores use the same summation and precision checks.
// Avoid allocating a separate pair of state vectors for every local value.
pub(crate) fn mean_mi(x: &[usize], y: &[usize], dist: &DiscreteDist) -> f64 {
    mi_scores::<false>(x, y, dist).1
}

fn mi_scores<const LOCAL: bool>(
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
    let rare = RarePair::new(marginal_xy, nx, &marginal_x, &marginal_y);

    let mut ptw = FxHashMap::default();
    let mut avg = ProductKl::default();
    for (s, &p_xy) in marginal_xy.states.iter().zip(&marginal_xy.probs) {
        let (sx, sy) = s.split_at(nx);
        let p_x = marginal_x[sx];
        let p_y = marginal_y[sy];
        let delta = rare
            .as_ref()
            .map_or_else(|| p_xy - p_x * p_y, |r| r.delta(sx, sy, p_xy, p_x, p_y));
        let mi = avg.add_delta(p_xy, p_x * p_y, delta, || p_x.ln() + p_y.ln());
        if LOCAL && p_xy > 0.0 {
            ptw.insert((sx.to_vec(), sy.to_vec()), mi);
        }
    }
    let table_complete = marginal_x.len().checked_mul(marginal_y.len()) == Some(marginal_xy.len());
    let mean = avg.bits(table_complete, || {
        missing_product_mass(marginal_xy, [nx, idxs_xy.len()])
    });
    let positive_x = marginal_x.values().filter(|&&p| p > 0.0).count();
    let positive_y = marginal_y.values().filter(|&&p| p > 0.0).count();
    let positive_xy = marginal_xy.probs.iter().filter(|&&p| p > 0.0).count();
    let positive_complete = positive_x.checked_mul(positive_y) == Some(positive_xy);
    if mean < 1e-10 && positive_complete {
        match block_relation(marginal_xy, nx, dist) {
            Relation::Independent => {
                for score in ptw.values_mut() {
                    *score = 0.0;
                }
                return (ptw, 0.0);
            }
            Relation::Weak => return precise::mi(dist, idxs_x, idxs_y),
            Relation::General => {}
        }
    }
    (ptw, mean)
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State, State), f64>, f64) {
    cmi_scores::<true>(idxs_x, idxs_y, idxs_z, dist)
}

fn cmi_scores<const LOCAL: bool>(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    dist: &DiscreteDist,
) -> (FxHashMap<(State, State, State), f64>, f64) {
    // I(X;Y|Z) is an average of conditional KL divergences. Subtracting
    // nearly equal conditional entropies erases weak associations.
    let mut groups: FxHashMap<State, Vec<(State, f64)>> = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(&dist.probs) {
        if p == 0.0 {
            continue;
        }
        groups
            .entry(reduce_state(s, idxs_z))
            .or_default()
            .push((s.clone(), p));
    }
    let mut avg = 0.0;
    let mut ptw = FxHashMap::default();
    for (sz, mut rows) in groups {
        let mass = compensated_sum(rows.iter().map(|(_, p)| *p));
        if mass == 0.0 {
            continue;
        }
        for (_, p) in &mut rows {
            *p /= mass;
        }
        let (local, mi) = mi_scores::<LOCAL>(idxs_x, idxs_y, &DiscreteDist::from_pairs(rows));
        avg += mass * mi;
        if LOCAL {
            for ((sx, sy), value) in local {
                ptw.insert((sx, sy, sz.clone()), value);
            }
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
            let local = if p > 0.999 && q > 0.999 {
                let a = posterior.tail(posterior.index[s]);
                let b = prior.tail(prior.index[s]);
                ((b - a) / q).ln_1p()
            } else {
                lr
            };
            ptw.insert(s.clone(), local / LOG_2);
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
            let mut m: FxHashMap<i64, CompensatedSum> = FxHashMap::default();
            for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
                *m.entry(s[j]).or_default() += p;
            }
            m.into_iter().map(|(k, v)| (k, v.total())).collect()
        })
        .collect()
}

// A product distribution has a complete positive grid and rank one
// in every split of a coordinate from the remaining variables. A quick
// check against the univariate product lets ordinary tables exit early.
fn product_relation(dist: &DiscreteDist, m: &[FxHashMap<i64, f64>]) -> Relation {
    use Relation::*;
    let grid = m.iter().try_fold(1usize, |n, law| {
        n.checked_mul(law.values().filter(|&&w| w > 0.0).count())
    });
    if grid != Some(dist.probs.iter().filter(|&&w| w > 0.0).count()) {
        return General;
    }
    let Some(i) = dist.probs.iter().position(|&w| w > 0.0) else {
        return General;
    };
    let (base, t) = (&dist.states[i], dist.probs[i]);
    let mut relation = Independent;
    let mut reference = base.clone();
    let mut row = base.clone();
    for (s, &w) in dist.states.iter().zip(&dist.probs) {
        if w == 0.0 {
            continue;
        }
        let q: f64 = m.iter().zip(s).map(|(law, x)| law[x]).product();
        if (w - q).abs() > 1e-4 * w || !w.is_normal() {
            return General;
        }
        if relation == Weak {
            continue;
        }
        row.clone_from(s);
        for j in 0..s.len() {
            if s[j] == base[j] {
                continue;
            }
            reference[j] = s[j];
            row[j] = base[j];
            let u = dist.get(&reference).unwrap_or_default();
            let v = dist.get(&row).unwrap_or_default();
            reference[j] = base[j];
            row[j] = s[j];
            if !product_within_roundoff(t, w, u, v, false) {
                relation = Weak;
                break;
            }
        }
    }
    relation
}

// Marginals already have an index for each state. Consumers can reuse
// those indices for local scores or skip storing scores for scalar results.
fn visit_total_correlation(dist: &DiscreteDist, mut score: impl FnMut(usize, f64)) -> f64 {
    let marginals = univariate_marginals(dist);
    match product_relation(dist, &marginals) {
        Relation::Independent => {
            for (i, &w) in dist.probs.iter().enumerate() {
                if w > 0.0 {
                    score(i, 0.0);
                }
            }
            return 0.0;
        }
        Relation::Weak => return precise::total_correlation(dist, score),
        Relation::General => {}
    }
    if marginals
        .iter()
        .any(|m| m.len() > 1 && m.values().any(|&p| p > 0.999))
    {
        // TC = sum_i I(X_i ; X_<i) pointwise as well as on average.
        // This form lets each factor use the same rare-cell identities
        // without expanding the full product of marginal supports.
        let mut vals = vec![CompensatedSum::default(); dist.len()];
        let mut total = CompensatedSum::default();
        let all: Vec<_> = (0..dist.n_vars).collect();
        for j in 1..dist.n_vars {
            let (mi, mean) = mutual_information(&all[..j], &[j], dist);
            total += mean;
            for (s, v) in dist.states.iter().zip(&mut vals) {
                if let Some(value) = mi.get(&(s[..j].to_vec(), vec![s[j]])) {
                    *v += *value;
                }
            }
        }
        for (i, v) in vals.into_iter().enumerate() {
            if dist.probs[i] > 0.0 {
                score(i, v.total());
            }
        }
        return total.total();
    }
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
    if tc == 0.0 && ptw.values().all(|&v| v == 0.0) {
        return (ptw, 0.0);
    }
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
    if dist.n_vars == 0 {
        let ptw = dist
            .states
            .iter()
            .zip(&dist.probs)
            .filter(|&(_, &p)| p > 0.0)
            .map(|(s, _)| (s.clone(), 0.0))
            .collect();
        return (ptw, 0.0);
    }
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
    if avg == 0.0 && ptw.values().all(|&v| v == 0.0) {
        return (ptw, 0.0);
    }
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
    if tc_whole == 0.0 {
        return 0.0;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let all_idxs: Vec<usize> = (0..n).collect();

    let mut sum_diff = 0.0;
    for k in 1..n {
        let null_tc = (k as f64 / n as f64) * tc_whole;
        let subsets = tse_subsets(&all_idxs, k, num_samples, &mut rng);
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

impl ConstraintPlan {
    // Scale each bin to its prescribed mass. Keep the current iterate
    // intact until the projection is known to fit in floating point.
    fn project(&self, q: &[f64], next: &mut [f64], work: &mut [f64]) -> bool {
        let scale = &mut work[..self.n_bins];
        scale.fill(0.0);
        for (&b, &v) in self.state_to_bin.iter().zip(q) {
            scale[b] += v;
        }
        for (sum, &target) in scale.iter_mut().zip(&self.target_probs) {
            if target > 0.0 {
                *sum = target / *sum;
            }
        }
        let mut total = 0.0;
        for ((out, &v), &b) in next.iter_mut().zip(q).zip(&self.state_to_bin) {
            *out = v * scale[b];
            if v > 0.0 && !out.is_normal() {
                return false;
            }
            total += *out;
        }
        for v in next {
            *v /= total;
        }
        true
    }

    // A positive state can vanish transiently while matching two rare
    // margins, then be required by a third. Normalize each bin in log
    // space, retaining log(q) even when exp(log(q)) rounds to zero.
    fn project_log(&self, log_q: &mut [f64], q: &mut [f64], work: &mut [f64]) {
        let (maxima, sums) = work.split_at_mut(self.n_bins);
        maxima.fill(f64::NEG_INFINITY);
        let sums = &mut sums[..self.n_bins];
        sums.fill(0.0);
        for (&b, &v) in self.state_to_bin.iter().zip(log_q.iter()) {
            maxima[b] = maxima[b].max(v);
        }
        for (&b, &v) in self.state_to_bin.iter().zip(log_q.iter()) {
            if v.is_finite() {
                sums[b] += (v - maxima[b]).exp();
            }
        }
        let mut total = CompensatedSum::default();
        for ((&b, v), prob) in self.state_to_bin.iter().zip(log_q.iter_mut()).zip(q.iter_mut()) {
            if v.is_finite() {
                let fraction = (*v - maxima[b]) - sums[b].ln();
                *v = self.target_probs[b].ln() + fraction;
                *prob = v.exp();
                total += *prob;
            }
        }
        let total = total.total();
        if total > 0.0 && total.is_finite() && total != 1.0 {
            let log_total = total.ln();
            for (v, prob) in log_q.iter_mut().zip(q.iter_mut()) {
                if v.is_finite() {
                    *v -= log_total;
                    *prob /= total;
                }
            }
        }
    }

    fn satisfied(&self, q: &[f64], work: &mut [f64], tol: f64) -> bool {
        let masses = &mut work[..self.n_bins];
        masses.fill(0.0);
        for (&b, &v) in self.state_to_bin.iter().zip(q) {
            masses[b] += v;
        }
        let mut l1 = 0.0;
        for (&target, &mass) in self.target_probs.iter().zip(masses.iter()) {
            let error = (mass - target).abs();
            if target > 0.0 && (mass == 0.0 || error > tol.sqrt() * target) {
                return false;
            }
            l1 += error;
        }
        l1 <= tol
    }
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

struct MaxEntSolution {
    dist: DiscreteDist,
    // Finite log-probabilities for states whose exp(log_q) underflowed to 0.0 in binary64.
    underflow_logs: FxHashMap<State, f64>,
}

fn kl_against_maxent(posterior: &DiscreteDist, prior: &MaxEntSolution) -> Result<f64, String> {
    if prior.underflow_logs.is_empty() {
        return kullback_leibler_divergence(posterior, &prior.dist).map(|(_, avg)| avg);
    }
    let mut sum = CompensatedSum::default();
    for (s, &p) in posterior.states.iter().zip(&posterior.probs) {
        if p <= 0.0 {
            continue;
        }
        let q = prior.dist.get(s).unwrap_or(0.0);
        if q > 0.0 {
            sum += kl_cell(p, q).1;
        } else if let Some(&log_q) = prior.underflow_logs.get(s) {
            sum += p * (p.ln() - log_q) - p;
        } else {
            return Err(
                "The support set of the prior must be a superset of the posterior".into(),
            );
        }
    }
    for (s, &q) in prior.dist.states.iter().zip(&prior.dist.probs) {
        if q > 0.0 && posterior.get(s).unwrap_or(0.0) == 0.0 {
            sum += q;
        }
    }
    Ok((sum.total() / LOG_2).max(0.0))
}

pub fn constrained_maximum_entropy_distributions(
    dist: &DiscreteDist,
    marginal_constraints: Option<&[Vec<usize>]>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> Result<DiscreteDist, String> {
    solve_maxent(dist, marginal_constraints, order, max_iters, tol).map(|sol| sol.dist)
}

fn solve_maxent(
    dist: &DiscreteDist,
    marginal_constraints: Option<&[Vec<usize>]>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> Result<MaxEntSolution, String> {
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
    if let Some(k) = order {
        crate::core_math::check_subset_size(n, Some(k))?;
    }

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
    let mut grid_states: Vec<State> = Vec::new();
    grid_states
        .try_reserve_exact(total_grid)
        .map_err(|_| "Maximum entropy grid is too large")?;
    let all_idxs: Vec<usize> = (0..n).collect();
    let constraints: Vec<Vec<usize>> = match (marginal_constraints, order) {
        (Some(mc), None) => mc.to_vec(),
        (None, Some(ord)) => combinations(&all_idxs, ord),
        _ => unreachable!(),
    };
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
        return Ok(MaxEntSolution {
            dist: DiscreteDist::from_pairs(pairs),
            underflow_logs: FxHashMap::default(),
        });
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
        return Ok(MaxEntSolution {
            dist: DiscreteDist::from_pairs(grid_states.into_iter().zip(q).collect()),
            underflow_logs: FxHashMap::default(),
        });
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

    // A zero marginal forces every incident joint cell to zero. Start
    // uniformly on the remaining support so that a zero in a later
    // constraint cannot absorb rare mass in an earlier projection.
    let mut q = vec![1.0_f64; total_grid];
    for plan in &plans {
        for (prob, &b) in q.iter_mut().zip(&plan.state_to_bin) {
            if plan.target_probs[b] == 0.0 {
                *prob = 0.0;
            }
        }
    }
    let count = q.iter().sum::<f64>();
    for prob in &mut q {
        *prob /= count;
    }
    let mut next = vec![0.0; total_grid];
    let mut work = vec![0.0; 2 * plans.iter().map(|plan| plan.n_bins).max().unwrap_or(0)];
    let mut logs = None;
    let mut observed = None;
    for sweep in 1..=max_iters {
        for plan in &plans {
            if logs.is_none() && plan.project(&q, &mut next, &mut work) {
                std::mem::swap(&mut q, &mut next);
            } else {
                let log_q =
                    logs.get_or_insert_with(|| q.iter().map(|v| v.ln()).collect::<Vec<_>>());
                plan.project_log(log_q, &mut q, &mut work);
            }
        }
        if logs.is_none() && sweep >= 16 && sweep % 4 == 0 {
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
        let feasible = plans.iter().all(|plan| plan.satisfied(&q, &mut work, tol));
        if feasible {
            let mut underflow_logs = FxHashMap::default();
            if let Some(ref log_q) = logs {
                for ((s, &prob), &lp) in grid_states.iter().zip(&q).zip(log_q) {
                    if prob == 0.0 && lp.is_finite() {
                        underflow_logs.insert(s.clone(), lp);
                    }
                }
            }
            return Ok(MaxEntSolution {
                dist: DiscreteDist::from_pairs(grid_states.into_iter().zip(q).collect()),
                underflow_logs,
            });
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
    if max_ord == 1 {
        return Ok(Vec::new());
    }
    let marginals = univariate_marginals(dist);
    // A constant coordinate cannot add an interaction. Removing it also
    // avoids enumerating many copies of the same marginal constraint.
    let active: Vec<_> = marginals
        .iter()
        .enumerate()
        .filter_map(|(i, m)| (m.values().filter(|&&w| w > 0.0).count() > 1).then_some(i))
        .collect();
    if active.len() < 2 {
        return Ok(vec![0.0; max_ord - 1]);
    }
    if active.len() < dist.n_vars {
        let law = get_marginal_distribution(&active, dist);
        let mut profile = connected_information(&law, Some(max_ord.min(active.len())))?;
        profile.resize(max_ord - 1, 0.0);
        return Ok(profile);
    }
    match product_relation(dist, &marginals) {
        Relation::Independent => return Ok(vec![0.0; max_ord - 1]),
        Relation::Weak => return precise::connected(dist, max_ord),
        Relation::General => {}
    }
    // D(P || Q_k) is the information remaining above order k. Unlike
    // TC(Q_k), its first variation vanishes at the constrained optimum.
    // Measuring a small residual directly avoids subtracting two large
    // total correlations with slightly different fitted marginals.
    let mut remaining = mean_total_correlation(dist);
    let mut previous: Option<MaxEntSolution> = None;
    let mut profile = Vec::with_capacity(max_ord - 1);
    for order in 2..=max_ord {
        if order == dist.n_vars || remaining == 0.0 {
            profile.push(remaining);
            remaining = 0.0;
            continue;
        }
        let q = solve_maxent(dist, None, Some(order), 10_000, 1e-10)?;
        let residual = kl_against_maxent(dist, &q)?;
        if residual > 0.99 * remaining {
            // Conversely, if the gain itself is small, compute the
            // adjacent projection divergence. A gain cannot exceed the
            // remaining TC, even when two fits agree within solver error.
            let gain = match &previous {
                None => mean_total_correlation(&q.dist),
                Some(prior) => kl_against_maxent(&q.dist, prior)?,
            };
            let gain = gain.min(remaining);
            profile.push(gain);
            remaining -= gain;
        } else {
            profile.push(remaining - residual);
            remaining = residual;
        }
        previous = Some(q);
    }
    Ok(profile)
}

/// The histogram supplies estimates of the *shares* at each order.
/// For partial profiles the denominator still includes all orders.
pub(crate) fn calibrated_profile(
    n: usize,
    samples: usize,
    max_order: usize,
    n_bins: Option<usize>,
    native: f64,
    quantize: impl Fn(usize) -> ndarray::Array2<i64>,
) -> Result<Vec<f64>, String> {
    if n == 2 {
        // A single order is just the original (possibly signed) estimate.
        return Ok(vec![native]);
    }
    if native == 0.0 {
        return Ok(vec![0.0; max_order - 1]);
    }
    if !native.is_finite() || native < 0.0 {
        return Err("Cannot calibrate connected information to a negative or nonfinite total correlation estimate".into());
    }
    let mut bins = n_bins.unwrap_or_else(|| {
        ((samples as f64 / 25.0).powf(1.0 / n as f64).floor() as usize).clamp(3, 8)
    });
    loop {
        let q = construct_joint_distribution(&quantize(bins).view());
        let total = mean_total_correlation(&q);
        // Keep the IPF residual small compared to the normalizing mass.
        // Independence on one quantile grid need not survive refinement.
        if total * LOG_2 > 1e-9 {
            let profile = connected_information(&q, Some(max_order))?;
            return Ok(profile.into_iter().map(|x| (x / total) * native).collect());
        }
        if n_bins.is_some() || bins == 8 {
            return Err("Binned total correlation is too small to calibrate connected information. Try a different n_bins".into());
        }
        bins = (2 * bins).min(8);
    }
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
    let marginals: Vec<_> = subsets
        .into_iter()
        .map(|s| {
            let m = get_marginal_distribution(&s, dist);
            (s, shannon_entropy(&m).0)
        })
        .collect();

    let mut out = FxHashMap::default();
    for (s, &p) in dist.states.iter().zip(&dist.probs) {
        if p <= 0.0 {
            continue;
        }
        let mut entry = FxHashMap::default();
        for (src, marg) in &marginals {
            let h = marg.get(&reduce_state(s, src)).copied().unwrap_or(0.0);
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
    let (p, tail) = union_masses(atom, state, dist);
    conditional_surprisal(p, 1.0, tail)
}

fn matches_event(atom: &[Vec<usize>], state: &[i64], other: &[i64]) -> bool {
    atom.iter()
        .any(|src| src.iter().all(|&i| other[i] == state[i]))
}

fn union_masses(atom: &Atom, state: &[i64], dist: &DiscreteDist) -> (f64, f64) {
    let (mut union_prob, mut tail) = (CompensatedSum::default(), CompensatedSum::default());
    for (s, &p) in dist.states.iter().zip(dist.probs.iter()) {
        if matches_event(atom, state, s) {
            union_prob += p;
        } else {
            tail += p;
        }
    }
    (union_prob.total(), tail.total())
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
        let mi = mean_mi(&idxs_x, target, dist);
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
            let mi = mean_mi(&idxs_x, &idxs_y, dist);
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
        Self::from_groups(left, right)
    }

    fn from_groups(left: Atom, right: Atom) -> Self {
        let mut joint = Vec::with_capacity(left.len() * right.len());
        for a in &left {
            for b in &right {
                joint.push(sorted_union(a, b));
            }
        }
        Self { left, right, joint }
    }

    fn score_ipm(&self, state: &[i64], dist: &DiscreteDist) -> f64 {
        event_marginals(std::slice::from_ref(self), dist, "ipm")
            .unwrap()
            .score(self, state)
    }

    fn score_from_surprisals(
        &self,
        state: &[i64],
        sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
        dist: &DiscreteDist,
    ) -> f64 {
        if dist.get(state).unwrap_or(0.0) == 0.0 {
            return 0.0;
        }
        let h = |g| hmin_discrete_redundancy(g, state, sources, dist);
        let (x, y, z) = (h(&self.left), h(&self.right), h(&self.joint));
        let v = compensated_sum([x, y, -z]);
        // Rounding each precomputed surprisal can mask a small log ratio.
        if v.abs() <= 1e-5 * z {
            self.score_ipm(state, dist)
        } else {
            v
        }
    }

    fn score_isx(&self, state: &[i64], dist: &DiscreteDist) -> f64 {
        // The intersection of the two unions defines a 2 by 2 table.
        // Its determinant is P(XY) P(total) - P(X) P(Y), without a
        // subtraction of nearly equal probabilities when X or Y is common.
        let mut cells = [EventMass::default(); 4];
        for (s, &w) in dist.states.iter().zip(&dist.probs) {
            let u = usize::from(matches_event(&self.left, state, s));
            let v = usize::from(matches_event(&self.right, state, s));
            cells[2 * u + v] += w;
        }
        let [neither, only_y, only_x, both] = cells;
        let p = both.total() * compensated_sum(cells.map(EventMass::total));
        let x = both.total() + only_x.total();
        let y = both.total() + only_y.total();
        let q = x * y;
        if p < f64::MIN_POSITIVE || q < f64::MIN_POSITIVE {
            return both.total().log2() - x.log2() - y.log2();
        }
        let delta = event_determinant(both, neither, only_x, only_y);
        kl_cell_with_delta(p, q, delta).0 / LOG_2
    }
}

#[cfg(feature = "python")]
pub(crate) fn information_redundancy(
    left: Atom,
    right: Atom,
    state: &[i64],
    dist: &DiscreteDist,
    isx: bool,
) -> f64 {
    if dist.get(state).unwrap_or(0.0) == 0.0 {
        return 0.0;
    }
    let event = Events::from_groups(left, right);
    if isx {
        event.score_isx(state, dist)
    } else {
        event.score_ipm(state, dist)
    }
}

// A very small probability can break a tie between two common
// marginals. If a rounded bulk sum has already filled the error term,
// even compensated addition alone can lose such a cell. Keep a second
// sum for masses below the precision of the normalized law.
#[derive(Clone, Copy, Default)]
struct EventMass {
    bulk: CompensatedSum,
    tail: CompensatedSum,
}

impl std::ops::AddAssign<f64> for EventMass {
    fn add_assign(&mut self, p: f64) {
        if p <= f64::EPSILON {
            self.tail += p;
        } else {
            self.bulk += p;
        }
    }
}

impl std::ops::AddAssign<EventMass> for EventMass {
    #[inline]
    fn add_assign(&mut self, rhs: EventMass) {
        self.bulk += rhs.bulk;
        self.tail += rhs.tail;
    }
}

impl EventMass {
    fn total(self) -> f64 {
        let mut sum = self.bulk;
        sum += self.tail;
        sum.total()
    }

    fn difference(self, other: Self) -> f64 {
        self.bulk.difference(other.bulk) + self.tail.difference(other.tail)
    }

    fn tail_product(self, other: Self) -> CompensatedSum {
        let mut sum = self.bulk.times(other.tail);
        sum += self.tail.times(other.bulk);
        sum += self.tail.times(other.tail);
        sum
    }

    fn sum(dist: &DiscreteDist) -> Self {
        let mut total = Self::default();
        for &p in &dist.probs {
            total += p;
        }
        total
    }
}

fn event_determinant(a: EventMass, b: EventMass, c: EventMass, d: EventMass) -> f64 {
    let mut delta = a.bulk.times(b.bulk).difference(c.bulk.times(d.bulk));
    if [a, b, c, d].iter().any(|m| m.tail.total() > 0.0) {
        delta += a.tail_product(b).difference(c.tail_product(d));
    }
    delta
}

fn selected_information(xy: EventMass, x: EventMass, y: EventMass, total: EventMass) -> f64 {
    let p = xy.total() * total.total();
    let q = x.total() * y.total();
    if p < f64::MIN_POSITIVE || q < f64::MIN_POSITIVE {
        return xy.total().log2() + total.total().log2() - x.total().log2() - y.total().log2();
    }
    let delta = event_determinant(xy, total, x, y);
    kl_cell_with_delta(p, q, delta).0 / LOG_2
}

struct IpmMarginals {
    events: FxHashMap<Vec<usize>, FxHashMap<State, EventMass>>,
    pairs: FxHashMap<(Vec<usize>, Vec<usize>), FxHashMap<(State, State), f64>>,
    total: EventMass,
}

impl IpmMarginals {
    fn score(&self, event: &Events, state: &[i64]) -> f64 {
        let mass = |g: &Vec<usize>| self.events[g][&reduce_state(state, g)];
        let best = |groups: &Atom| {
            groups
                .iter()
                .enumerate()
                .map(|(i, g)| (i, mass(g)))
                .max_by(|a, b| a.1.difference(b.1).total_cmp(&0.0))
                .unwrap()
        };
        let x = best(&event.left).1;
        let y = best(&event.right).1;
        let (k, xy) = best(&event.joint);
        if x.total() <= 0.999 && y.total() <= 0.999 {
            return selected_information(xy, x, y, self.total);
        }
        // A constant constituent wins its side and the joint at once.
        if event
            .left
            .iter()
            .chain(&event.right)
            .any(|g| self.events[g].len() == 1)
        {
            return 0.0;
        }
        // For the winning joint event (A,B), I_pm = i(A;B) minus
        // the two marginal surprisal gaps. Cache the pair scores, so
        // a common label never requires a full table scan per state.
        let a = &event.left[k / event.right.len()];
        let b = &event.right[k % event.right.len()];
        let i =
            self.pairs[&(a.clone(), b.clone())][&(reduce_state(state, a), reduce_state(state, b))];
        let gap = |p: EventMass, q: EventMass| {
            kl_cell_with_delta(p.total(), q.total(), p.difference(q)).0 / LOG_2
        };
        compensated_sum([i, gap(mass(a), x), gap(mass(b), y)])
    }
}

fn event_marginals(events: &[Events], dist: &DiscreteDist, kind: &str) -> Option<IpmMarginals> {
    if kind != "ipm" {
        return None;
    }
    let mut laws = FxHashMap::default();
    let mut pairs = FxHashMap::default();
    let mut dominant = FxHashSet::default();
    for event in events {
        for group in event.left.iter().chain(&event.right).chain(&event.joint) {
            laws.entry(group.clone()).or_insert_with(|| {
                let masses = marginal_parts::<EventMass>(group, dist);
                if masses.values().any(|v| v.total() > 0.999) {
                    dominant.insert(group.clone());
                }
                masses
            });
        }
        let sides = || event.left.iter().chain(&event.right);
        if sides().any(|g| dominant.contains(g)) && sides().all(|g| laws[g].len() > 1) {
            for a in &event.left {
                for b in &event.right {
                    pairs
                        .entry((a.clone(), b.clone()))
                        .or_insert_with(|| mutual_information(a, b, dist).0);
                }
            }
        }
    }
    Some(IpmMarginals {
        events: laws,
        pairs,
        total: EventMass::sum(dist),
    })
}

fn event_scores(
    events: &[Events],
    state: &[i64],
    dist: &DiscreteDist,
    marginals: Option<&IpmMarginals>,
) -> Vec<f64> {
    match marginals {
        Some(cache) => events.iter().map(|e| cache.score(e, state)).collect(),
        None => events.iter().map(|e| e.score_isx(state, dist)).collect(),
    }
}

pub fn ipm_discrete_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    Events::new(atom, None, inputs, target).score_from_surprisals(state, sources, dist)
}

pub fn ipm_discrete_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    state: &[i64],
    sources: &FxHashMap<State, FxHashMap<Vec<usize>, f64>>,
    dist: &DiscreteDist,
) -> f64 {
    Events::new(&atom.0, Some(&atom.1), inputs, target).score_from_surprisals(state, sources, dist)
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
    Events::new(atom, None, inputs, target).score_isx(state, dist)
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
    Events::new(&atom.0, Some(&atom.1), inputs, target).score_isx(state, dist)
}

pub type DiscreteEntropyResult = (FxHashMap<State, Vec<(Atom, f64)>>, Vec<(Atom, f64)>);

/// Fast indexed discrete PED for PyO3: avoids cloning `n_states * n_atoms` `Atom`
/// trees when the caller maps each atom position once to a shared Python tuple key.
#[cfg(feature = "python")]
pub(crate) fn partial_entropy_decomposition_indexed(
    posterior: &DiscreteDist,
    redundancy_function: &str,
) -> Result<(Vec<(State, Vec<f64>)>, &'static [Atom], Vec<f64>), String> {
    if !(2..=4).contains(&posterior.n_vars) {
        return Err("PED and GID require 2, 3 or 4 variables.".into());
    }
    let union = match redundancy_function {
        "hsx" => true,
        "hmin" => false,
        _ => {
            return Err(
                "The available redundancy functions are Varley's h_sx and Finn and Lizier's h_min."
                    .into(),
            );
        }
    };
    let cached = crate::lattices::cached_single_lattice(posterior.n_vars)?;
    let n_vars = posterior.n_vars;
    let n_atoms = cached.lattice.atoms.len();
    let n_masks = 1usize << n_vars;
    let p_total = EventMass::sum(posterior);
    let p_total_val = p_total.total();
    let edges = &cached.ped_inverse_edges;
    let mut unit = EventMass::default();
    unit += 1.0;

    let mut avg = vec![CompensatedSum::default(); n_atoms];
    let mut ptw = Vec::with_capacity(posterior.states.len());
    let mut masses = vec![EventMass::default(); n_atoms];
    let mut scores = vec![CompensatedSum::default(); n_atoms];

    for (state, &prob) in posterior.states.iter().zip(&posterior.probs) {
        if prob == 0.0 {
            continue;
        }
        let mut mask_mass = [EventMass::default(); 16];
        for (s, &ps) in posterior.states.iter().zip(&posterior.probs) {
            let mut eq = 0usize;
            for k in 0..n_vars {
                if s[k] == state[k] {
                    eq |= 1usize << k;
                }
            }
            mask_mass[eq] += ps;
        }

        if union {
            for (a, &u_mask) in cached.atom_union_masks.iter().enumerate() {
                let mut m_acc = EventMass::default();
                let mut bits = u_mask;
                while bits != 0 {
                    let idx = bits.trailing_zeros() as usize;
                    m_acc += mask_mass[idx];
                    bits &= bits - 1;
                }
                masses[a] = m_acc;
                let v = m_acc.total();
                scores[a] = if v > 0.5 {
                    CompensatedSum::from(-(-p_total.difference(m_acc) / p_total_val).ln_1p() / LOG_2)
                } else {
                    CompensatedSum::from(-v.log2())
                };
            }
        } else {
            let mut src_mass = [EventMass::default(); 16];
            for sm in 1..n_masks {
                let mut acc = EventMass::default();
                for eq in 0..n_masks {
                    if (eq & sm) == sm {
                        acc += mask_mass[eq];
                    }
                }
                src_mass[sm] = acc;
            }
            for (a, srcs) in cached.atom_source_masks.iter().enumerate() {
                let mut best = src_mass[srcs[0] + 1];
                for &s_idx in &srcs[1..] {
                    let cand = src_mass[s_idx + 1];
                    if cand.difference(best) > 0.0 {
                        best = cand;
                    }
                }
                masses[a] = best;
                let v = best.total();
                scores[a] = if v > 0.5 {
                    CompensatedSum::from(-(-p_total.difference(best) / p_total_val).ln_1p() / LOG_2)
                } else {
                    CompensatedSum::from(-v.log2())
                };
            }
        }

        for &(i, j, direct) in edges {
            let below = scores[j];
            if direct && (scores[i].total() - below.total()).abs() < 1e-3 {
                scores[i] =
                    CompensatedSum::from(event_contrast(masses[j], unit, masses[i], unit).bits());
            } else {
                scores[i] += -below;
            }
        }
        let prob_cs = CompensatedSum::from(prob);
        for (mean, &v) in avg.iter_mut().zip(&scores) {
            *mean += v.times(prob_cs);
        }
        ptw.push((state.clone(), scores.iter().map(|v| v.total()).collect()));
    }
    let avg_out: Vec<f64> = avg.into_iter().map(CompensatedSum::total).collect();
    Ok((ptw, cached.lattice.atoms.as_slice(), avg_out))
}

pub fn partial_entropy_decomposition(
    dist: &DiscreteDist,
    redundancy_function: &str,
) -> Result<DiscreteEntropyResult, String> {
    entropy_atoms(dist, None, redundancy_function)
}

struct EntropyEvents<'a> {
    dist: &'a DiscreteDist,
    total: EventMass,
    marginals: FxHashMap<Vec<usize>, FxHashMap<State, EventMass>>,
}

impl<'a> EntropyEvents<'a> {
    fn new(dist: &'a DiscreteDist) -> Self {
        let keys = powerset_nonempty(&(0..dist.n_vars).collect::<Vec<_>>());
        let marginals = keys
            .into_iter()
            .map(|k| {
                let masses = marginal_parts(&k, dist);
                (k, masses)
            })
            .collect();
        Self {
            dist,
            total: EventMass::sum(dist),
            marginals,
        }
    }

    fn probability(&self, atom: &Atom, state: &State, union: bool) -> EventMass {
        if union && atom.len() > 1 {
            let mut out = EventMass::default();
            for (s, &p) in self.dist.states.iter().zip(&self.dist.probs) {
                if matches_event(atom, state, s) {
                    out += p;
                }
            }
            out
        } else {
            atom.iter()
                .map(|a| self.marginals[a][&reduce_state(state, a)])
                .max_by(|a, b| a.difference(*b).total_cmp(&0.0))
                .unwrap()
        }
    }
}

// log((a / n) / (b / m)). Keep both the linear part and the first
// nonlinear correction, since the linear terms can cancel on averaging.
fn event_contrast(a: EventMass, n: EventMass, b: EventMass, m: EventMass) -> CompensatedSum {
    let mut q = b.bulk.times(n.bulk);
    let mut delta = a.bulk.times(m.bulk);
    delta += -q;
    if [a, n, b, m].iter().any(|v| v.tail.total() != 0.0) {
        let mut extra = a.tail_product(m);
        let tail = b.tail_product(n);
        extra += -tail;
        delta += extra;
        q += tail;
    }
    if q.total().is_normal() && delta.total().abs() <= 1e-3 * q.total() {
        let mut ratio = delta.quotient(q);
        let x = ratio.total();
        ratio += x * x * (-0.5 + x * (1. / 3. + x * (-0.25 + x * (0.2 - x / 6.))));
        ratio
    } else {
        CompensatedSum::from(kl_cell_with_delta(a.total() * m.total(), q.total(), delta.total()).0)
    }
}

fn entropy_atoms(
    posterior: &DiscreteDist,
    prior: Option<&DiscreteDist>,
    redundancy_function: &str,
) -> Result<DiscreteEntropyResult, String> {
    if !(2..=4).contains(&posterior.n_vars) {
        return Err("PED and GID require 2, 3 or 4 variables.".into());
    }
    let union =
        match redundancy_function {
            "hsx" => true,
            "hmin" => false,
            _ => return Err(
                "The available redundancy functions are Varley's h_sx and Finn and Lizier's h_min."
                    .into(),
            ),
        };
    let cached = crate::lattices::cached_single_lattice(posterior.n_vars)?;
    let lattice = &cached.lattice;
    let mut unit = EventMass::default();
    unit += 1.0;

    // Fast path for discrete PED (`prior.is_none()`): avoid building 15 marginal
    // HashMaps and O(S * 166 * |atom|) scans by grouping state probabilities by
    // their `n_vars`-bit equality mask (<= 16 buckets) and using precomputed
    // `atom_union_masks` / `atom_source_masks` from `CachedSingleLattice`.
    if prior.is_none() {
        let n_vars = posterior.n_vars;
        let n_atoms = lattice.atoms.len();
        let n_masks = 1usize << n_vars;
        let p_total = EventMass::sum(posterior);
        let p_total_val = p_total.total();
        let edges = &cached.ped_inverse_edges;

        let mut avg = vec![CompensatedSum::default(); n_atoms];
        let mut ptw = FxHashMap::with_capacity_and_hasher(posterior.states.len(), Default::default());
        let mut masses = vec![EventMass::default(); n_atoms];
        let mut scores = vec![CompensatedSum::default(); n_atoms];

        for (state, &prob) in posterior.states.iter().zip(&posterior.probs) {
            if prob == 0.0 {
                continue;
            }
            let mut mask_mass = [EventMass::default(); 16];
            for (s, &ps) in posterior.states.iter().zip(&posterior.probs) {
                let mut eq = 0usize;
                for k in 0..n_vars {
                    if s[k] == state[k] {
                        eq |= 1usize << k;
                    }
                }
                mask_mass[eq] += ps;
            }

            if union {
                for (a, &u_mask) in cached.atom_union_masks.iter().enumerate() {
                    let mut m_acc = EventMass::default();
                    let mut bits = u_mask;
                    while bits != 0 {
                        let idx = bits.trailing_zeros() as usize;
                        m_acc += mask_mass[idx];
                        bits &= bits - 1;
                    }
                    masses[a] = m_acc;
                    let v = m_acc.total();
                    scores[a] = if v > 0.5 {
                        CompensatedSum::from(-(-p_total.difference(m_acc) / p_total_val).ln_1p() / LOG_2)
                    } else {
                        CompensatedSum::from(-v.log2())
                    };
                }
            } else {
                // Precompute all 2^n - 1 source marginal masses for this state via superset sum.
                let mut src_mass = [EventMass::default(); 16];
                for sm in 1..n_masks {
                    let mut acc = EventMass::default();
                    for eq in 0..n_masks {
                        if (eq & sm) == sm {
                            acc += mask_mass[eq];
                        }
                    }
                    src_mass[sm] = acc;
                }
                for (a, srcs) in cached.atom_source_masks.iter().enumerate() {
                    let mut best = src_mass[srcs[0] + 1];
                    for &s_idx in &srcs[1..] {
                        let cand = src_mass[s_idx + 1];
                        if cand.difference(best) > 0.0 {
                            best = cand;
                        }
                    }
                    masses[a] = best;
                    let v = best.total();
                    scores[a] = if v > 0.5 {
                        CompensatedSum::from(-(-p_total.difference(best) / p_total_val).ln_1p() / LOG_2)
                    } else {
                        CompensatedSum::from(-v.log2())
                    };
                }
            }

            for &(i, j, direct) in edges {
                let below = scores[j];
                if direct && (scores[i].total() - below.total()).abs() < 1e-3 {
                    scores[i] =
                        CompensatedSum::from(event_contrast(masses[j], unit, masses[i], unit).bits());
                } else {
                    scores[i] += -below;
                }
            }
            let prob_cs = CompensatedSum::from(prob);
            for (mean, &v) in avg.iter_mut().zip(&scores) {
                *mean += v.times(prob_cs);
            }
            let row: Vec<(Atom, f64)> = lattice
                .atoms
                .iter()
                .cloned()
                .zip(scores.iter().map(|v| v.total()))
                .collect();
            ptw.insert(state.clone(), row);
        }
        let avg_out: Vec<(Atom, f64)> = lattice
            .atoms
            .iter()
            .cloned()
            .zip(avg.into_iter().map(CompensatedSum::total))
            .collect();
        return Ok((ptw, avg_out));
    }

    // Before the first subtraction on a pair of nodes, the two
    // cumulative PED values are log probabilities. A rare cell can
    // distinguish the events even when the rounded entropies tie.
    let edges: Vec<_> = cached
        .inverse_edges
        .iter()
        .map(|&(i, j)| (i, j, false))
        .collect();
    let p = EntropyEvents::new(posterior);
    let q = prior.map(EntropyEvents::new);
    let mut avg = vec![CompensatedSum::default(); lattice.atoms.len()];
    let mut ptw = FxHashMap::default();
    // PED can evaluate base-two logs directly, giving integer bits
    // for dyadic powers. GID keeps its log1p expansion in nats until
    // the last conversion so the signed first-order terms can cancel.
    let bits = |values: Vec<CompensatedSum>| {
        let in_bits = if q.is_some() {
            CompensatedSum::bits
        } else {
            CompensatedSum::total
        };
        lattice
            .atoms
            .iter()
            .cloned()
            .zip(values.into_iter().map(in_bits))
            .collect()
    };
    let mut masses = vec![EventMass::default(); lattice.atoms.len()];
    for (state, &prob) in posterior.states.iter().zip(&posterior.probs) {
        if prob == 0.0 {
            continue;
        }
        let mut scores = Vec::with_capacity(lattice.atoms.len());
        for (atom, mass) in lattice.atoms.iter().zip(&mut masses) {
            let a = p.probability(atom, state, union);
            *mass = a;
            let value = if let Some(q) = &q {
                let b = q.probability(atom, state, union);
                event_contrast(a, p.total, b, q.total)
            } else {
                let v = a.total();
                if v > 0.5 {
                    CompensatedSum::from(
                        -(-p.total.difference(a) / p.total.total()).ln_1p() / LOG_2,
                    )
                } else {
                    CompensatedSum::from(-v.log2())
                }
            };
            scores.push(value);
        }
        for &(i, j, direct) in &edges {
            let below = scores[j];
            if direct && (scores[i].total() - below.total()).abs() < 1e-3 {
                scores[i] =
                    CompensatedSum::from(event_contrast(masses[j], unit, masses[i], unit).bits());
            } else {
                scores[i] += -below;
            }
        }
        for (mean, &v) in avg.iter_mut().zip(&scores) {
            *mean += v.times(CompensatedSum::from(prob));
        }
        ptw.insert(state.clone(), bits(scores));
    }
    Ok((ptw, bits(avg)))
}

type InformationAtoms<A> = (
    Option<FxHashMap<(State, State), Vec<(A, f64)>>>,
    Vec<(A, f64)>,
);
pub type DiscretePidResult = InformationAtoms<Atom>;

// The redundancy lattice depends only on the number of sources. A four-input
// lattice contains 166 atoms but just 15 different nonempty source subsets.
// Share only their indices between calls. Every probability and score belongs
// to the current (possibly reordered or projected) input law.
struct PidPlan {
    lattice: crate::lattices::Lattice<Atom>,
    sources: Vec<Vec<usize>>,
    members: Vec<Vec<usize>>,
    inverse: Vec<(usize, usize)>,
}

impl PidPlan {
    fn get(n: usize) -> &'static Self {
        use std::sync::OnceLock;
        static PLANS: [OnceLock<PidPlan>; 3] = [const { OnceLock::new() }; 3];
        // The public entry point checks the supported range before indexing.
        PLANS[n - 2].get_or_init(|| {
            let lattice = build_single_lattice(n).expect("validated PID source count");
            let mut sources = Vec::new();
            let mut indices = FxHashMap::default();
            let members = lattice
                .atoms
                .iter()
                .map(|atom| {
                    atom.iter()
                        .map(|source| {
                            *indices.entry(source).or_insert_with(|| {
                                sources.push(source.clone());
                                sources.len() - 1
                            })
                        })
                        .collect()
                })
                .collect();
            let inverse = crate::lattices::inverse_edges(&lattice);
            Self {
                lattice,
                sources,
                members,
                inverse,
            }
        })
    }

    fn mmi(&self, target: &[usize], dist: &DiscreteDist) -> Vec<f64> {
        let mi: Vec<_> = self
            .sources
            .iter()
            .map(|source| mean_mi(source, target, dist))
            .collect();
        self.members
            .iter()
            .map(|atom| atom.iter().map(|&i| mi[i]).fold(f64::INFINITY, f64::min))
            .collect()
    }

    fn imin(&self, target: &[usize], dist: &DiscreteDist) -> Vec<f64> {
        let targets = get_marginal_distribution(target, dist);
        let specs: Vec<_> = self
            .sources
            .iter()
            .map(|src| specific_information(src, target, dist, &targets))
            .collect();
        // I_min takes the minimum separately at each target outcome. MMI
        // above takes it after averaging over the target.
        let mut totals = vec![0.0; self.members.len()];
        for (t, &p) in targets.probs.iter().enumerate() {
            if p <= 0.0 {
                continue;
            }
            for (atom, total) in self.members.iter().zip(&mut totals) {
                let min = atom
                    .iter()
                    .map(|&i| specs[i][t])
                    .fold(f64::INFINITY, f64::min);
                if min.is_finite() {
                    *total += p * min;
                }
            }
        }
        totals
    }
}

fn specific_information(
    source: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
    targets: &DiscreteDist,
) -> Vec<f64> {
    let src_marg = get_marginal_distribution(source, dist);
    let joint_marg = get_marginal_distribution(&[source, target].concat(), dist);
    let mut terms: Vec<(ProductKl, usize)> =
        (0..targets.len()).map(|_| Default::default()).collect();
    for (state, &p_st) in joint_marg.states.iter().zip(&joint_marg.probs) {
        let (s, t) = state.split_at(source.len());
        let i = targets.index[t];
        let p_t = targets.probs[i];
        if p_t > 0.0 {
            let p_s = src_marg.get(s).unwrap_or(0.0);
            let (kl, count) = &mut terms[i];
            kl.add(p_st / p_t, p_s, || p_s.ln());
            *count += 1;
        }
    }
    terms
        .into_iter()
        .zip(&targets.states)
        .map(|((kl, count), t)| {
            if count == 0 {
                return 0.0;
            }
            kl.bits(count == src_marg.len(), || {
                src_marg
                    .states
                    .iter()
                    .zip(&src_marg.probs)
                    .filter_map(|(s, &p)| {
                        let mut joint = s.clone();
                        joint.extend_from_slice(t);
                        joint_marg.get(&joint).is_none().then_some(p)
                    })
                    .sum()
            })
        })
        .collect()
}

// The inputs and targets define the event space. Summing out unused
// coordinates first also prevents multiple full states overwriting the
// same local score with different roundoff in their probability tails.
fn pid_law<'a>(
    inputs: &[usize],
    target: &[usize],
    dist: &'a DiscreteDist,
) -> std::borrow::Cow<'a, DiscreteDist> {
    let ids = inputs.iter().chain(target).copied();
    if ids.clone().eq(0..dist.n_vars) {
        std::borrow::Cow::Borrowed(dist)
    } else {
        std::borrow::Cow::Owned(get_marginal_distribution(&ids.collect::<Vec<_>>(), dist))
    }
}

// Check the determinant of two probability rows within the uncertainty
// of rounding each cell to its nearest binary64 value. This matters for
// empirical probabilities such as 1/192. A fixed absolute epsilon would
// erase information carried by genuinely rare events.
fn product_within_roundoff(x: f64, y: f64, a: f64, b: f64, projected: bool) -> bool {
    let (p, q) = (x * y, a * b);
    if !p.is_normal() || !q.is_normal() {
        return crate::core_math::same_product(x, y, a, b);
    }
    if (p - q).abs() > 4.0 * f64::EPSILON * p.max(q) {
        return false;
    }
    let det = (p - q) + (x.mul_add(y, -p) - a.mul_add(b, -q));
    // All four masses are strictly positive.
    let ulp = |v: f64| f64::from_bits(v.to_bits() + 1) - v;
    // If a table entry sums several supplied probabilities, each
    // summand already carries up to half an ulp of input rounding.
    // The errors have the same absolute bound as their positive sum
    // times eps/2. Propagate that bound through both products.
    let input_error = if projected {
        f64::EPSILON * (p + q)
    } else {
        0.0
    };
    det.abs() <= 0.5 * (ulp(x) * y + ulp(y) * x + ulp(a) * b + ulp(b) * a) + input_error
}

// For a product law every source event is independent of every target
// event. Test rank one on the observed table before computing logarithms.
#[derive(PartialEq)]
enum Relation {
    Independent,
    Weak,
    General,
}

fn block_relation(dist: &DiscreteDist, split: usize, original: &DiscreteDist) -> Relation {
    use Relation::*;
    let mut independent = true;
    let Some(i) = dist.probs.iter().position(|&p| p > 0.0) else {
        return General;
    };
    let (x0, y0) = dist.states[i].split_at(split);
    let (mut rows, mut cols, mut cells) = (0usize, 0usize, 0usize);
    let mut buffer = dist.states[i].clone();
    let positive_orig = original.probs.iter().filter(|&&p| p > 0.0).count();
    let positive_dist = dist.probs.iter().filter(|&&p| p > 0.0).count();
    let collapsed = positive_dist < positive_orig;
    for (state, &p) in dist.states.iter().zip(&dist.probs) {
        if p == 0.0 {
            continue;
        }
        let (x, y) = state.split_at(split);
        cells += 1;
        rows += usize::from(y == y0);
        cols += usize::from(x == x0);
        if x == x0 || y == y0 {
            continue;
        }
        buffer[..split].copy_from_slice(x);
        buffer[split..].copy_from_slice(y0);
        let a = dist.get(&buffer).unwrap_or(0.0);
        buffer[..split].copy_from_slice(x0);
        buffer[split..].copy_from_slice(y);
        let b = dist.get(&buffer).unwrap_or(0.0);
        if !product_within_roundoff(p, dist.probs[i], a, b, collapsed) {
            independent = false;
            let (u, v) = (p * dist.probs[i], a * b);
            if !u.is_normal() || !v.is_normal() || (u - v).abs() > 1e-4 * u.max(v) {
                return General;
            }
        }
    }
    if rows.checked_mul(cols) != Some(cells) {
        return General;
    }
    // A positive extra cell can disappear when two states coalesce. A
    // rank-one test on just the rounded projection would miss its effect.
    let hidden = collapsed && original.probs.iter().any(|&p| p > 0.0 && p <= f64::EPSILON);
    if rows == 1 || cols == 1 || (independent && !hidden) {
        Independent
    } else {
        Weak
    }
}

fn independent_atoms<A: Clone>(
    atoms: Vec<A>,
    dist: &DiscreteDist,
    split: usize,
    local: bool,
) -> InformationAtoms<A> {
    let zero: Vec<_> = atoms.into_iter().map(|atom| (atom, 0.0)).collect();
    let pointwise = local.then(|| {
        dist.states
            .iter()
            .zip(&dist.probs)
            .filter(|&(_, &p)| p > 0.0)
            .map(|(s, _)| ((s[..split].to_vec(), s[split..].to_vec()), zero.clone()))
            .collect()
    });
    (pointwise, zero)
}

pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
    redundancy_function: &str,
) -> Result<DiscretePidResult, String> {
    crate::core_math::check_indices(dist.n_vars, &[inputs, target])?;
    if target.is_empty() {
        return Err("PID requires at least one target variable".into());
    }
    if !matches!(redundancy_function, "mmi" | "imin" | "ipm" | "isx") {
        return Err(
            "The available redundancy functions are 'mmi', 'imin', 'ipm', and 'isx'.".into(),
        );
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Currently, nthwise only supports PIDs on 2, 3, and 4 inputs.".into());
    }

    let plan = PidPlan::get(num_inputs);
    let lattice = &plan.lattice;
    let n_nodes = lattice.atoms.len();
    let law = pid_law(inputs, target, dist);
    let ids: Vec<_> = (0..law.n_vars).collect();
    let relation = block_relation(&law, num_inputs, dist);
    if relation == Relation::Independent {
        return Ok(independent_atoms(
            lattice.atoms.clone(),
            &law,
            num_inputs,
            matches!(redundancy_function, "ipm" | "isx"),
        ));
    }
    let events = || {
        let (inputs, target) = ids.split_at(num_inputs);
        lattice
            .atoms
            .iter()
            .map(|a| Events::new(a, None, inputs, target))
            .collect::<Vec<_>>()
    };
    if relation == Relation::Weak {
        return Ok(precise::decomposition(
            dist,
            inputs,
            target,
            lattice,
            &events(),
            redundancy_function,
        ));
    }
    let dist = law.as_ref();
    let (inputs, target) = ids.split_at(num_inputs);

    if redundancy_function == "mmi" || redundancy_function == "imin" {
        let total = if redundancy_function == "mmi" {
            plan.mmi(target, dist)
        } else {
            plan.imin(target, dist)
        };
        let pi = mobius_inversion_scalar(lattice, &total);
        let avg = lattice.atoms.iter().cloned().zip(pi).collect();
        return Ok((None, avg));
    }

    let events = events();
    let marginals = event_marginals(&events, dist, redundancy_function);
    let mut avg_vals = vec![CompensatedSum::default(); n_nodes];
    let mut ptw: FxHashMap<(State, State), Vec<(Atom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        if prob == 0.0 {
            continue;
        }
        let total = event_scores(&events, state, dist, marginals.as_ref());
        let pi = crate::lattices::invert_covers(&plan.inverse, &total);
        let state_inputs = reduce_state(state, inputs);
        let state_targets = reduce_state(state, target);
        for i in 0..n_nodes {
            avg_vals[i] += prob * pi[i];
        }
        let pairs = lattice.atoms.iter().cloned().zip(pi).collect();
        ptw.insert((state_inputs, state_targets), pairs);
    }

    let avg = lattice
        .atoms
        .iter()
        .cloned()
        .zip(avg_vals.into_iter().map(CompensatedSum::total))
        .collect();
    Ok((Some(ptw), avg))
}

pub type DiscretePhiIdResult = InformationAtoms<ProductAtom>;

pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
    redundancy_function: &str,
) -> Result<DiscretePhiIdResult, String> {
    crate::core_math::check_indices(dist.n_vars, &[inputs, target])?;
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
    let law = pid_law(inputs, target, dist);
    let ids: Vec<_> = (0..law.n_vars).collect();
    let relation = block_relation(&law, num_inputs, dist);
    if relation == Relation::Independent {
        return Ok(independent_atoms(
            lattice.atoms,
            &law,
            num_inputs,
            matches!(redundancy_function, "ipm" | "isx"),
        ));
    }
    let events = || {
        let (inputs, target) = ids.split_at(num_inputs);
        lattice
            .atoms
            .iter()
            .map(|(a, b)| Events::new(a, Some(b), inputs, target))
            .collect::<Vec<_>>()
    };
    if relation == Relation::Weak {
        return Ok(precise::decomposition(
            dist,
            inputs,
            target,
            &lattice,
            &events(),
            redundancy_function,
        ));
    }
    let dist = law.as_ref();
    let (inputs, target) = ids.split_at(num_inputs);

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

    let events = events();
    let inverse = crate::lattices::inverse_edges(&lattice);
    let marginals = event_marginals(&events, dist, redundancy_function);

    let mut avg_vals = vec![CompensatedSum::default(); n_nodes];
    let mut ptw: FxHashMap<(State, State), Vec<(ProductAtom, f64)>> = FxHashMap::default();

    for (state, &prob) in dist.states.iter().zip(dist.probs.iter()) {
        if prob == 0.0 {
            continue;
        }
        let total = event_scores(&events, state, dist, marginals.as_ref());
        let pi = crate::lattices::invert_covers(&inverse, &total);
        let state_inputs = reduce_state(state, inputs);
        let state_targets = reduce_state(state, target);
        for i in 0..n_nodes {
            avg_vals[i] += prob * pi[i];
        }
        let pairs = lattice.atoms.iter().cloned().zip(pi).collect();
        ptw.insert((state_inputs, state_targets), pairs);
    }

    let avg = lattice
        .atoms
        .into_iter()
        .zip(avg_vals.into_iter().map(CompensatedSum::total))
        .collect();
    Ok((Some(ptw), avg))
}

pub fn generalized_information_decomposition(
    posterior: &DiscreteDist,
    prior: &DiscreteDist,
    redundancy_function: &str,
) -> Result<DiscreteEntropyResult, String> {
    check_support(posterior, prior)?;
    entropy_atoms(posterior, Some(prior), &redundancy_function.to_lowercase())
}

pub fn representational_complexity(avg: &[(Atom, f64)], use_max: bool) -> f64 {
    let scale = avg.iter().map(|(_, v)| v.abs()).fold(0.0, f64::max);
    if scale == 0.0 || avg.iter().any(|(_, v)| !v.is_finite()) {
        return f64::NAN;
    }
    let mut rc = CompensatedSum::default();
    let mut total = CompensatedSum::default();
    let mut magnitude = CompensatedSum::default();
    for (atom, val) in avg {
        let comp = if use_max {
            atom.iter().map(|s| s.len()).max().unwrap_or(0)
        } else {
            atom.iter().map(|s| s.len()).min().unwrap_or(0)
        };
        let weight = val / scale;
        rc += weight * (comp as f64);
        total += weight;
        magnitude += weight.abs();
    }
    let total = total.total();
    if total.abs() <= 16.0 * f64::EPSILON * magnitude.total() {
        f64::NAN
    } else {
        rc.total() / total
    }
}

/// Treat each source and the target as one variable on the dependency
/// lattice, even if a group contains multiple coordinates.
fn grouped_law(dist: &DiscreteDist, groups: [&[usize]; 3]) -> DiscreteDist {
    let mut labels: [FxHashMap<State, i64>; 3] = Default::default();
    let mut masses: FxHashMap<State, CompensatedSum> = FxHashMap::default();
    for (state, &p) in dist.states.iter().zip(&dist.probs) {
        if p <= 0.0 {
            continue;
        }
        let key = labels
            .iter_mut()
            .zip(groups)
            .map(|(table, group)| {
                let code = table.len() as i64;
                *table.entry(reduce_state(state, group)).or_insert(code)
            })
            .collect();
        *masses.entry(key).or_default() += p;
    }
    DiscreteDist::from_map(masses.into_iter().map(|(k, v)| (k, v.total())).collect())
}

// Grouping three singleton variables is a no-op if the law is already
// sorted, has positive support and uses consecutive labels in order of
// first appearance. Otherwise keep the canonical relabeling above.
fn canonical_triple(dist: &DiscreteDist) -> bool {
    let mut next = [0; 3];
    dist.n_vars == 3
        && dist.states.is_sorted()
        && dist.probs.iter().all(|&p| p > 0.0)
        && dist.states.iter().all(|row| {
            row.iter().zip(&mut next).all(|(&x, n)| {
                if x < 0 || x > *n {
                    return false;
                }
                if x == *n {
                    *n += 1;
                }
                true
            })
        })
}

/// Estimate the loss of joint MI at the pairwise maximum-entropy edge
/// using the fraction lost in the binned, three-variable distribution.
pub(crate) fn binned_dependency_loss(
    rows: &ArrayView2<i64>,
    n0: usize,
    n1: usize,
    native: f64,
) -> Result<f64, String> {
    if native <= 0.0 {
        return Ok(0.0);
    }
    let ids: Vec<_> = (0..rows.nrows()).collect();
    let (a, rest) = ids.split_at(n0);
    let (b, y) = rest.split_at(n1);
    let law = grouped_law(&construct_joint_distribution(rows), [a, b, y]);
    let joint = mutual_information(&[0, 1], &[2], &law).1;
    if joint <= 1e-9 {
        return Ok(0.0);
    }
    let q = constrained_maximum_entropy_distributions(&law, None, Some(2), 10_000, 1e-10)?;
    let pair = mutual_information(&[0, 1], &[2], &q).1;
    Ok(((joint - pair) / joint).clamp(0.0, 1.0) * native)
}

/// Exact I_dep Partial Information Decomposition for discrete distributions
/// (James, Emenheiser & Crutchfield 2018; Kay & Ince 2018).
pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    dist: &DiscreteDist,
) -> Result<IDepResult, String> {
    crate::core_math::check_indices(dist.n_vars, &[input_0, input_1, target])?;
    if input_0.is_empty() || input_1.is_empty() || target.is_empty() {
        return Err("I_dep requires nonempty input and target groups".into());
    }
    let grouped;
    let p3 = if input_0 == [0] && input_1 == [1] && target == [2] && canonical_triple(dist) {
        dist
    } else {
        grouped = grouped_law(dist, [input_0, input_1, target]);
        &grouped
    };
    match block_relation(p3, 2, dist) {
        Relation::Independent => return IDepResult::from_dependency_edges(0., 0., 0., 0., 0.),
        Relation::Weak => return precise::idep(dist, input_0, input_1, target),
        Relation::General => {}
    }
    let mi_x0_y = mean_mi(input_0, target, dist);
    let mi_x1_y = mean_mi(input_1, target, dist);
    // Edge i: Q_{0Y, 1Y}(a, b, c) = P(a, c) * P(b, c) / P(c)
    let p_0y = get_marginal_distribution(&[0, 2], p3);
    let p_1y = get_marginal_distribution(&[1, 2], p3);
    let p_y = get_marginal_distribution(&[2], p3);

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
    let shared = mean_mi(&[0], &[1], &q_0y_1y);
    let (weak, other) = if mi_x0_y <= mi_x1_y { (0, 1) } else { (1, 0) };
    let q_pair = constrained_maximum_entropy_distributions(p3, None, Some(2), 50_000, 1e-12)?;
    let cmi = |d: &DiscreteDist| cmi_scores::<false>(&[weak], &[2], &[other], d).1;
    IDepResult::from_dependency_edges(mi_x0_y, mi_x1_y, shared, cmi(&q_pair), cmi(p3))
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
    if num_samples.is_none() {
        crate::core_math::check_subset_size(n, Some(alpha))?;
    }
    if !(1..=n).contains(&alpha) || num_samples == Some(0) {
        return Err("Require 1 <= alpha <= n_vars and a positive sample count.".into());
    }
    if alpha == n && product.is_none() {
        return Ok(shannon_entropy(dist).0);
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

    let sources = alpha_subsets(n, alpha, num_samples, seed);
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
                let h = source.iter().map(|&i| marginals[i][&state[i]]).sum();
                update(entry, h);
            }
            continue;
        }
        let complement: Vec<_> = (0..n)
            .filter(|i| source.binary_search(i).is_err())
            .collect();
        let margin = get_marginal_distribution(&complement, dist);
        let mut tails = vec![0.0; margin.len()];
        let groups: Vec<_> = dist
            .states
            .iter()
            .zip(&dist.probs)
            .map(|(s, &p)| {
                let i = margin.index[&reduce_state(s, &complement)];
                if !use_complement(p, margin.probs[i]) {
                    tails[i] += p;
                }
                i
            })
            .collect();
        for ((s, &p), i) in dist.states.iter().zip(&dist.probs).zip(groups) {
            if let Some(entry) = alpha_syns.get_mut(s) {
                update(entry, conditional_surprisal(p, margin.probs[i], tails[i]));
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

fn check_spectra(n: usize, num_samples: Option<usize>, definition: &str) -> Result<(), String> {
    if !matches!(definition, "min" | "max" | "avg") || num_samples == Some(0) {
        return Err("Choose min, max or avg and a positive sample count".into());
    }
    if n == 0 {
        return Err("Entropy spectra require at least one variable".into());
    }
    if num_samples.is_none() {
        crate::core_math::check_subset_size(n, None)?;
    }
    Ok(())
}

fn entropy_orders(
    dist: &DiscreteDist,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
    product: Option<&[FxHashMap<i64, f64>]>,
) -> Result<FxHashMap<State, Vec<f64>>, String> {
    let n = dist.n_vars;
    check_spectra(n, num_samples, definition)?;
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
    check_spectra(posterior.n_vars, num_samples, definition)?;
    if posterior
        .states
        .iter()
        .zip(&posterior.probs)
        .all(|(s, &p)| p == 0.0 || (p - prior.get(s).unwrap_or_default()).abs() <= 1e-4 * p)
    {
        return Ok(precise::local_spectra(
            posterior,
            Some(prior),
            num_samples,
            definition,
            seed,
        ));
    }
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
    let mut marginals = univariate_marginals(dist);
    check_spectra(dist.n_vars, num_samples, definition)?;
    match product_relation(dist, &marginals) {
        Relation::Independent => {
            return Ok(dist
                .states
                .iter()
                .zip(&dist.probs)
                .filter(|&(_, &w)| w > 0.0)
                .map(|(s, _)| (s.clone(), vec![0.0; dist.n_vars]))
                .collect());
        }
        Relation::Weak => {
            return Ok(precise::local_spectra(
                dist,
                None,
                num_samples,
                definition,
                seed,
            ));
        }
        Relation::General => {}
    }
    for m in &mut marginals {
        let tail = m
            .values()
            .filter(|&&p| !use_complement(p, 1.0))
            .sum::<f64>();
        for p in m.values_mut() {
            *p = conditional_surprisal(*p, 1.0, tail);
        }
    }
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
    crate::core_math::check_indices(dist.n_vars, &[inputs, target])?;
    if !matches!(definition, "min" | "max" | "avg") || num_samples == Some(0) {
        return Err("Choose min, max or avg and a positive sample count".into());
    }
    let n = inputs.len();
    if num_samples.is_none() {
        crate::core_math::check_subset_size(n, None)?;
    }
    if n == 0 || target.is_empty() {
        return Err("Information spectra require nonempty input and target groups".into());
    }
    // Cumulative order a is I(X;Y) - R_a. For each complement C of
    // size n-a, H(x_A|x_C) = -log p(x) + log p(x_C). Thus min/max
    // choose the corresponding extremum of the complement *mass*.
    // Conditional on Y choose afresh, using p(x_C,y) / p(y). Working
    // with ratios avoids subtracting two nearly equal entropy spectra.
    let mut previous = mutual_information(inputs, target, dist).1;
    if previous < 1e-10 {
        let law = pid_law(inputs, target, dist);
        match block_relation(&law, n, dist) {
            Relation::Independent => return Ok(vec![0.0; n]),
            Relation::Weak => {
                return Ok(precise::spectra(
                    dist,
                    inputs,
                    target,
                    num_samples,
                    definition,
                    seed,
                ));
            }
            Relation::General => {}
        }
    }
    let mut bins = Vec::with_capacity(n);
    let py = marginal_parts::<EventMass>(target, dist);
    let norm = EventMass::sum(dist);
    for a in 1..n {
        let sources = alpha_subsets(n, a, num_samples, seed.wrapping_add(a as u64));
        let complements = sources.iter().map(|source| {
            (0..n)
                .filter(|i| source.binary_search(i).is_err())
                .map(|i| inputs[i])
                .collect::<Vec<_>>()
        });
        let remaining = if definition == "avg" {
            // Linearity of expectation gives the mean complement MI.
            complements
                .map(|c| mutual_information(&c, target, dist).1)
                .sum::<f64>()
                / sources.len() as f64
        } else {
            let choose_min = definition == "min";
            let mut init = EventMass::default();
            if choose_min {
                init += f64::INFINITY;
            }
            let choose = |prev: EventMass, new: EventMass| {
                if (new.difference(prev) < 0.0) == choose_min {
                    new
                } else {
                    prev
                }
            };
            let mut best = vec![(init, init); dist.len()];
            // If all selected complements give the same masses, R_a
            // reduces to a single KL expectation (e.g. redundant copies).
            let mut first = None;
            let mut identical = true;
            for complement in complements {
                let mut both = complement.clone();
                both.extend_from_slice(target);
                let px = marginal_parts::<EventMass>(&complement, dist);
                let pxy = marginal_parts::<EventMass>(&both, dist);
                for (s, (u, v)) in dist.states.iter().zip(&mut best) {
                    let key = reduce_state(s, &both);
                    let x = px[&key[..complement.len()]];
                    let xy = pxy[&key];
                    if first.is_some() && (u.difference(x) != 0.0 || v.difference(xy) != 0.0) {
                        identical = false;
                    }
                    *u = choose(*u, x);
                    *v = choose(*v, xy);
                }
                first.get_or_insert(complement);
            }
            if identical {
                let remaining = mutual_information(&first.unwrap(), target, dist).1;
                bins.push(previous - remaining);
                previous = remaining;
                continue;
            }
            compensated_sum(
                dist.states
                    .iter()
                    .zip(&dist.probs)
                    .zip(best)
                    .filter(|&((_, &p), _)| p > 0.0)
                    .map(|((s, &p), (x, xy))| {
                        let y = py[&reduce_state(s, target)];
                        p * selected_information(xy, x, y, norm)
                    }),
            )
        };
        bins.push(previous - remaining);
        previous = remaining;
    }
    // The full order has an empty complement, so R_n is exactly zero.
    bins.push(previous);
    Ok(bins)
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

fn lz78_count_fast(seq: &[u64]) -> usize {
    let n = seq.len();
    if n == 0 {
        return 0;
    }
    let mut max_sym = 0u64;
    for &s in seq {
        if s > max_sym {
            max_sym = s;
        }
    }
    if max_sym < 64 {
        let alpha = (max_sym as usize) + 1;
        // Flat dense transition table: 0 means empty, node_id >= 1 means child node.
        let est_nodes = (n / 4).max(16);
        let mut table: Vec<u32> = Vec::with_capacity(est_nodes * alpha);
        table.resize(alpha, 0);
        let mut n_nodes = 1usize;
        let mut node = 0usize;
        for &sym in seq {
            let slot = node * alpha + (sym as usize);
            let next = table[slot];
            if next != 0 {
                node = next as usize;
            } else {
                let new_id = n_nodes;
                table[slot] = new_id as u32;
                n_nodes += 1;
                table.resize(n_nodes * alpha, 0);
                node = 0;
            }
        }
        return n_nodes - 1;
    }
    let mut edges: FxHashMap<(u32, u64), u32> =
        FxHashMap::with_capacity_and_hasher((n / 3).max(16), Default::default());
    let mut n_nodes = 1u32;
    let mut node = 0u32;
    for &sym in seq {
        if let Some(&next) = edges.get(&(node, sym)) {
            node = next;
        } else {
            let new_id = n_nodes;
            edges.insert((node, sym), new_id);
            n_nodes += 1;
            node = 0;
        }
    }
    (n_nodes - 1) as usize
}

pub fn lempel_ziv_complexity(seq: &[u64], return_dict: bool) -> (f64, Option<Vec<Vec<u64>>>) {
    let n = seq.len();
    if !return_dict {
        return (lz78_rate(lz78_count_fast(seq), n), None);
    }
    // Trie: each node has transitions symbol -> child_node_id.
    // Root is node 0 (empty phrase). Every non-root node represents a unique phrase in dictionary.
    let mut children: Vec<FxHashMap<u64, usize>> = vec![FxHashMap::default()];
    let mut phrases = Some(Vec::new());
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
    match rows.len() {
        1 => {
            let r0 = rows[0];
            let mut out = Vec::with_capacity(n_samples);
            let mut min_v = i64::MAX;
            let mut max_v = i64::MIN;
            for t in 0..n_samples {
                let v = data[[r0, t]];
                if v < min_v { min_v = v; }
                if v > max_v { max_v = v; }
            }
            if n_samples > 0 && min_v >= 0 && max_v < 64 {
                for t in 0..n_samples {
                    out.push(data[[r0, t]] as u64);
                }
                return out;
            }
            let mut map: FxHashMap<i64, u64> = FxHashMap::default();
            for t in 0..n_samples {
                let v = data[[r0, t]];
                let next_id = map.len() as u64;
                let id = *map.entry(v).or_insert(next_id);
                out.push(id);
            }
            out
        }
        2 => {
            let (r0, r1) = (rows[0], rows[1]);
            let mut map: FxHashMap<[i64; 2], u64> = FxHashMap::default();
            let mut out = Vec::with_capacity(n_samples);
            for t in 0..n_samples {
                let key = [data[[r0, t]], data[[r1, t]]];
                let next_id = map.len() as u64;
                let id = *map.entry(key).or_insert(next_id);
                out.push(id);
            }
            out
        }
        3 => {
            let (r0, r1, r2) = (rows[0], rows[1], rows[2]);
            let mut out = Vec::with_capacity(n_samples);
            let mut small = true;
            for t in 0..n_samples {
                let (v0, v1, v2) = (data[[r0, t]], data[[r1, t]], data[[r2, t]]);
                if (v0 as u64) >= 4 || (v1 as u64) >= 4 || (v2 as u64) >= 4 {
                    small = false;
                    break;
                }
                out.push((v0 as u64) | ((v1 as u64) << 2) | ((v2 as u64) << 4));
            }
            if small {
                return out;
            }
            out.clear();
            let mut map: FxHashMap<[i64; 3], u64> = FxHashMap::default();
            for t in 0..n_samples {
                let key = [data[[r0, t]], data[[r1, t]], data[[r2, t]]];
                let next_id = map.len() as u64;
                let id = *map.entry(key).or_insert(next_id);
                out.push(id);
            }
            out
        }
        _ => {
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
    }
}

pub fn lempel_ziv_total_correlation(data: &ArrayView2<i64>) -> f64 {
    use rayon::prelude::*;
    let n_vars = data.nrows();
    if n_vars <= 1 {
        return 0.0;
    }
    let all_rows: Vec<usize> = (0..n_vars).collect();
    let (sum_marginals, joint_lz) = rayon::join(
        || {
            let margs: Vec<f64> = (0..n_vars)
                .into_par_iter()
                .map(|i| lempel_ziv_complexity(&encode_columns(data, &[i]), false).0)
                .collect();
            margs.into_iter().sum::<f64>()
        },
        || lempel_ziv_complexity(&encode_columns(data, &all_rows), false).0,
    );
    sum_marginals - joint_lz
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
    (n as f64 - k as f64) * tc_whole - sum_parts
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

    if alpha_vec.iter().any(|&a| !a.is_finite() || a < 0.0) {
        return Err("Dirichlet pseudocounts must be nonnegative and finite.".into());
    }
    let mut scale = 1.0;
    let mut denom = n_samples as f64 + alpha_vec.iter().sum::<f64>();
    if !denom.is_finite() {
        scale = alpha_vec.iter().copied().fold(0.0, f64::max);
        denom = n_samples as f64 / scale + alpha_vec.iter().map(|a| a / scale).sum::<f64>();
    }
    let pairs: Vec<(State, f64)> = states
        .into_iter()
        .zip(counts)
        .zip(alpha_vec)
        .filter_map(|((s, c), a)| {
            let p = ((c + a) / scale) / denom;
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

/// psi(x+d)-psi(x), for x >= 1 and d >= 0. Apply the recurrence to
/// both arguments, then difference the asymptotic series term by term.
/// A tiny d can be lost even before the two digammas are subtracted.
fn digamma_increment(mut x: f64, d: f64) -> f64 {
    if d == 0.0 {
        return 0.0;
    }
    if d > 0.25 * x && x < 16.0 {
        return digamma(x + d) - digamma(x);
    }
    let mut increment = 0.0;
    while x < 16.0 {
        increment += (d / x) / (x + d);
        x += 1.0;
    }
    let log_ratio = (d / x).ln_1p();
    let difference = |power: i32| -(-f64::from(power) * log_ratio).exp_m1() * x.recip().powi(power);
    increment + log_ratio + 0.5 * difference(1) + difference(2) / 12.0 - difference(4) / 120.0
        + difference(6) / 252.0
        - difference(8) / 240.0
        + difference(10) / 132.0
        - 691.0 * difference(12) / 32760.0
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
    // At overflow a symmetric prior dominates every sample count by
    // hundreds of orders of magnitude. The uniform limit is exact in f64.
    if denom.is_infinite() {
        return k.ln();
    }
    counts
        .iter()
        .map(|&c| {
            let av = c + a;
            let rest = (n - c) + (k - 1.0) * a;
            (av / denom) * digamma_increment(av + 1.0, rest)
        })
        .sum()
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
    if n_samples == 0 || idxs_x.iter().chain(idxs_y).any(|&i| i >= data.nrows()) {
        return f64::NAN;
    }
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

    #[test]
    fn pid_plan_scores_each_distinct_source_once() {
        for n in 2..=4 {
            let plan = PidPlan::get(n);
            assert!(std::ptr::eq(plan, PidPlan::get(n)));
            let mut sources = plan.sources.clone();
            sources.sort();
            sources.dedup();
            assert_eq!(sources.len(), (1 << n) - 1);
            assert_eq!(sources.len(), plan.sources.len());
            assert_eq!(plan.members.len(), plan.lattice.atoms.len());
            for (ids, atom) in plan.members.iter().zip(&plan.lattice.atoms) {
                assert!(ids.iter().map(|&i| &plan.sources[i]).eq(atom));
            }
        }
    }

    #[test]
    fn complexity_resolves_signal_relative_to_signed_atoms() {
        let rc =
            |a, b| representational_complexity(&[(vec![vec![0]], a), (vec![vec![0, 1]], b)], false);
        assert_eq!(rc(f64::MAX, f64::MAX), 1.5);
        assert_eq!(rc(f64::from_bits(1), f64::from_bits(1)), 1.5);
        assert!(rc(1., -1. + f64::EPSILON).is_nan());
        assert!(rc(1., -1. + 1e-12).is_finite());
    }

    #[test]
    fn binary_support_matches_pairwise_greedy_packing() {
        for n in 1..=9 {
            for seed in [0, 476, u64::MAX] {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                let mut candidates: Vec<usize> = (0..1 << n).collect();
                candidates.shuffle(&mut rng);
                let mut support: Vec<usize> = Vec::new();
                for x in candidates {
                    if support.iter().all(|&y| (x ^ y).count_ones() >= 2) {
                        support.push(x);
                    }
                }
                let result = try_generate_closed_distribution(n, seed).unwrap();
                let observed: Vec<_> = result
                    .states
                    .iter()
                    .map(|s| s.iter().fold(0usize, |v, &b| (v << 1) | b as usize))
                    .collect();
                assert_eq!(observed, support);
                assert!((result.probs.iter().sum::<f64>() - 1.0).abs() < 1e-14);
            }
        }
        assert!(try_generate_closed_distribution(usize::BITS as usize, 0).is_err());
    }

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
