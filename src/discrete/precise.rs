//! Projection and averaging near independence. A small cell of mass r
//! can change common local scores by O(r) and their mean by only O(r^2).
//! Keep the input weights in a common binary unit until the final division.
use super::{DiscreteDist, Events, InformationAtoms, State, matches_event, reduce_state};
use crate::core_math::{fixed::Fixed, moments::Row};
use crate::lattices::{Lattice, inverse_edges};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use rustc_hash::FxHashMap;

type Table = FxHashMap<State, BigInt>;
type Marginals = FxHashMap<Vec<usize>, Table>;

struct Law {
    cells: Table,
    total: BigInt,
    log: Fixed,
}

fn ratio(num: BigInt, den: &BigInt) -> f64 {
    BigRational::new_raw(num, den.clone()).to_f64().unwrap()
}

impl Law {
    fn new(dist: &DiscreteDist, x: &[usize], y: &[usize]) -> Self {
        let ids = [x, y].concat();
        let (weights, total) = Row::new(ndarray::ArrayView1::from(&dist.probs)).into_weights();
        let mut cells = Table::default();
        for (s, w) in dist.states.iter().zip(weights) {
            if !w.is_zero() {
                *cells.entry(reduce_state(s, &ids)).or_default() += w;
            }
        }
        // Four orders of the finest input unit, plus guard bits to
        // round the result. Stop beyond the smallest binary64 subnormal.
        let bits = (4 * total.bits() as usize + 128).clamp(224, 1280);
        Self {
            cells,
            total,
            log: Fixed::new(bits),
        }
    }

    fn marginal(&self, ids: &[usize]) -> Table {
        let mut table = Table::default();
        for (s, w) in &self.cells {
            *table.entry(reduce_state(s, ids)).or_default() += w;
        }
        table
    }

    fn denominator(&self) -> BigInt {
        &self.log.ln2 * &self.total
    }

    fn score(&self, e: &Events, s: &[i64], cache: &Marginals, isx: bool) -> BigInt {
        if isx {
            let (mut x, mut y, mut both) = (BigInt::zero(), BigInt::zero(), BigInt::zero());
            for (row, w) in &self.cells {
                let left = matches_event(&e.left, s, row);
                let right = matches_event(&e.right, s, row);
                if left {
                    x += w;
                }
                if right {
                    y += w;
                }
                if left && right {
                    both += w;
                }
            }
            return self.log.log(both * &self.total, x * y);
        }
        let best = |groups: &[Vec<usize>]| {
            groups
                .iter()
                .map(|g| &cache[g][&reduce_state(s, g)])
                .max()
                .unwrap()
        };
        self.log
            .log(best(&e.joint) * &self.total, best(&e.left) * best(&e.right))
    }

    // The target probability is already in every term. The same
    // weighted specific informations serve both I_min and MMI.
    fn specific(&self, x: &[usize], y: &[usize], cache: &Marginals) -> Table {
        let mut both = x.to_vec();
        both.extend_from_slice(y);
        let mut result = Table::default();
        for (s, w) in &cache[&both] {
            let (a, b) = s.split_at(x.len());
            let lr = self.log.log(w * &self.total, &cache[x][a] * &cache[y][b]);
            *result.entry(b.to_vec()).or_default() += w * lr;
        }
        result
    }
}

pub(super) fn mi(
    dist: &DiscreteDist,
    x: &[usize],
    y: &[usize],
) -> (FxHashMap<(State, State), f64>, f64) {
    let law = Law::new(dist, x, y);
    let mx = law.marginal(&(0..x.len()).collect::<Vec<_>>());
    let my = law.marginal(&(x.len()..x.len() + y.len()).collect::<Vec<_>>());
    let mut scores = FxHashMap::default();
    let mut sum = BigInt::zero();
    for (s, w) in &law.cells {
        let (a, b) = s.split_at(x.len());
        let lr = law.log.log(w * &law.total, &mx[a] * &my[b]);
        sum += w * &lr;
        scores.insert((a.to_vec(), b.to_vec()), ratio(lr, &law.log.ln2));
    }
    (scores, ratio(sum, &law.denominator()))
}

pub(super) fn decomposition<A: Clone>(
    dist: &DiscreteDist,
    x: &[usize],
    y: &[usize],
    lattice: &Lattice<A>,
    events: &[Events],
    kind: &str,
) -> InformationAtoms<A> {
    let law = Law::new(dist, x, y);
    let mut cache = Marginals::default();
    if kind != "isx" {
        for e in events {
            for g in e.left.iter().chain(&e.right).chain(&e.joint) {
                cache.entry(g.clone()).or_insert_with(|| law.marginal(g));
            }
        }
    }
    let edges = inverse_edges(lattice);
    let invert = |mut scores: Vec<BigInt>| {
        for &(i, j) in &edges {
            scores[i] = &scores[i] - &scores[j];
        }
        scores
    };
    let pairs = |scores: Vec<BigInt>, den: &BigInt| {
        lattice
            .atoms
            .iter()
            .cloned()
            .zip(scores.into_iter().map(|v| ratio(v, den)))
            .collect()
    };
    let mut totals = vec![BigInt::zero(); events.len()];
    let local = if kind == "mmi" || kind == "imin" {
        let mut specific = FxHashMap::default();
        for e in events {
            for a in &e.left {
                for b in &e.right {
                    specific.entry((a, b)).or_insert_with(|| {
                        let map = law.specific(a, b, &cache);
                        (map.values().sum::<BigInt>(), map)
                    });
                }
            }
        }
        for (v, e) in totals.iter_mut().zip(events) {
            if kind == "mmi" {
                *v = e
                    .left
                    .iter()
                    .flat_map(|a| e.right.iter().map(move |b| (a, b)))
                    .map(|pair| &specific[&pair].0)
                    .min()
                    .unwrap()
                    .clone();
            } else {
                let b = &e.right[0];
                *v = cache[b]
                    .keys()
                    .map(|t| {
                        e.left
                            .iter()
                            .map(|a| &specific[&(a, b)].1[t])
                            .min()
                            .unwrap()
                    })
                    .sum();
            }
        }
        None
    } else {
        let mut local = FxHashMap::default();
        for (s, w) in &law.cells {
            let scores: Vec<_> = events
                .iter()
                .map(|e| law.score(e, s, &cache, kind == "isx"))
                .collect();
            for (v, value) in totals.iter_mut().zip(&scores) {
                *v += w * value;
            }
            let (a, b) = s.split_at(x.len());
            local.insert(
                (a.to_vec(), b.to_vec()),
                pairs(invert(scores), &law.log.ln2),
            );
        }
        Some(local)
    };
    (local, pairs(invert(totals), &law.denominator()))
}

impl Law {
    /// Weighted conditional information before conversion to bits. Empty
    /// conditioning gives an unconditional score with the same denominator.
    fn information(&self, x: &[usize], y: &[usize], z: &[usize]) -> BigInt {
        let xz = [x, z].concat();
        let yz = [y, z].concat();
        let xyz = [x, y, z].concat();
        let (mx, my, mz, mxy) = (
            self.marginal(&xz),
            self.marginal(&yz),
            self.marginal(z),
            self.marginal(&xyz),
        );
        self.cells
            .iter()
            .map(|(s, w)| {
                let p = &mxy[&reduce_state(s, &xyz)] * &mz[&reduce_state(s, z)];
                let q = &mx[&reduce_state(s, &xz)] * &my[&reduce_state(s, &yz)];
                w * self.log.log(p, q)
            })
            .sum()
    }
}

pub(super) fn spectra(
    dist: &DiscreteDist,
    x: &[usize],
    y: &[usize],
    samples: Option<usize>,
    kind: &str,
    seed: u64,
) -> Vec<f64> {
    let law = Law::new(dist, x, y);
    let n = x.len();
    let inputs: Vec<_> = (0..n).collect();
    let target: Vec<_> = (n..n + y.len()).collect();
    let py = law.marginal(&target);
    let den = law.denominator();
    let mut previous = law.information(&inputs, &target, &[]);
    let mut bins = Vec::with_capacity(n);
    for a in 1..n {
        let sources = super::alpha_subsets(n, a, samples, seed.wrapping_add(a as u64));
        let complements = sources.iter().map(|g| {
            (0..n)
                .filter(|i| g.binary_search(i).is_err())
                .collect::<Vec<_>>()
        });
        let next = if kind == "avg" {
            complements
                .map(|g| law.information(&g, &target, &[]))
                .sum::<BigInt>()
                / sources.len()
        } else {
            // Extrema must be chosen separately before and after conditioning.
            let initial = if kind == "min" {
                law.total.clone()
            } else {
                BigInt::zero()
            };
            let mut selected = vec![(initial.clone(), initial); law.cells.len()];
            let better =
                |new: &BigInt, old: &BigInt| if kind == "min" { new < old } else { new > old };
            for g in complements {
                let both = [g.as_slice(), &target].concat();
                let (mx, mxy) = (law.marginal(&g), law.marginal(&both));
                for (s, (u, v)) in law.cells.keys().zip(&mut selected) {
                    let k = reduce_state(s, &both);
                    let (p, q) = (&mx[&k[..g.len()]], &mxy[&k]);
                    if better(p, u) {
                        u.clone_from(p);
                    }
                    if better(q, v) {
                        v.clone_from(q);
                    }
                }
            }
            law.cells
                .iter()
                .zip(selected)
                .map(|((s, w), (p, q))| w * law.log.log(q * &law.total, p * &py[&s[n..]]))
                .sum()
        };
        bins.push(ratio(previous - &next, &den));
        previous = next;
    }
    bins.push(ratio(previous, &den));
    bins
}

/// Index the rows sharing one of the requested marginals.
struct Margin {
    labels: Vec<usize>,
    expected: Vec<BigInt>,
}

impl Margin {
    fn new(law: &Law, ids: &[usize]) -> Self {
        let mut keys = FxHashMap::default();
        let mut expected = Vec::new();
        let labels = law
            .cells
            .iter()
            .map(|(s, w)| {
                let i = *keys.entry(reduce_state(s, ids)).or_insert_with(|| {
                    expected.push(BigInt::zero());
                    expected.len() - 1
                });
                expected[i] += w << law.log.bits;
                i
            })
            .collect();
        Self { labels, expected }
    }

    fn sums(&self, cells: &[BigInt]) -> Vec<BigInt> {
        let mut current = vec![BigInt::zero(); self.expected.len()];
        for (w, &j) in cells.iter().zip(&self.labels) {
            current[j] += w;
        }
        current
    }

    fn fit(&self, cells: &mut [BigInt], tol: &BigInt) -> bool {
        let current = self.sums(cells);
        if current
            .iter()
            .zip(&self.expected)
            .all(|(a, b)| (a - b).magnitude() <= tol.magnitude())
        {
            return true;
        }
        for (w, &j) in cells.iter_mut().zip(&self.labels) {
            *w = (&*w * &self.expected[j] + (&current[j] >> 1)) / &current[j];
        }
        false
    }
}

impl Law {
    /// Newton correction in log probabilities, as in accelerate_ipf.
    /// Nearly interchangeable sources can make plain IPF arbitrarily
    /// slow. Each search direction is a sum of marginal potentials.
    fn accelerate(&self, cells: &mut [BigInt], margins: &[Margin]) {
        let n = cells.len();
        let zero = BigInt::zero();
        let mut residual = vec![zero.clone(); n];
        let sums: Vec<_> = margins
            .iter()
            .map(|m| {
                let mass = m.sums(cells);
                for (r, &j) in residual.iter_mut().zip(&m.labels) {
                    *r += ((&m.expected[j] - &mass[j]) << self.log.bits) / &mass[j];
                }
                mass
            })
            .collect();
        let dot = |u: &[BigInt], v: &[BigInt]| -> BigInt {
            (0..n).map(|i| &cells[i] * &u[i] * &v[i]).sum()
        };
        let mut search = residual.clone();
        let mut step = vec![zero.clone(); n];
        let mut action = step.clone();
        let mut norm = dot(&residual, &residual);
        let end = norm.bits().saturating_sub(self.log.bits as u64);
        for _ in 0..(2 * n).min(128) {
            if norm.bits() <= end {
                break;
            }
            action.fill(zero.clone());
            let weighted: Vec<_> = cells.iter().zip(&search).map(|(w, s)| w * s).collect();
            for (m, mass) in margins.iter().zip(&sums) {
                let v = m.sums(&weighted);
                for (a, &j) in action.iter_mut().zip(&m.labels) {
                    *a += &v[j] / &mass[j];
                }
            }
            let den = dot(&search, &action);
            if den <= zero {
                break;
            }
            for i in 0..n {
                step[i] += (&search[i] * &norm) / &den;
                residual[i] -= (&action[i] * &norm) / &den;
            }
            let next = dot(&residual, &residual);
            for i in 0..n {
                search[i] = &residual[i] + (&search[i] * &next) / &norm;
            }
            norm = next;
        }
        // Keep the correction small. Accept it only if the largest
        // absolute marginal error decreases.
        if step.iter().any(|d| d.bits() + 3 > self.log.bits as u64) {
            return;
        }
        let updated: Vec<_> = cells
            .iter()
            .zip(&step)
            .map(|(w, d)| self.log.tilt(w, d))
            .collect();
        let error = |values: &[BigInt]| {
            margins
                .iter()
                .flat_map(|m| {
                    m.sums(values)
                        .into_iter()
                        .zip(&m.expected)
                        .map(|(a, b)| (a - b).into_parts().1)
                })
                .max()
        };
        if error(&updated) < error(cells) {
            cells.clone_from_slice(&updated);
        }
    }

    fn with_cells(&self, cells: Table) -> Self {
        Self {
            total: cells.values().sum(),
            cells,
            log: Fixed::new(self.log.bits),
        }
    }

    fn independent_given_target(&self, a: &[usize], b: &[usize], y: &[usize]) -> Self {
        let py = self.marginal(y);
        let given = |g: &[usize]| {
            let mut rows: FxHashMap<State, Vec<(State, BigInt)>> = FxHashMap::default();
            for (s, w) in self.marginal(&[g, y].concat()) {
                let (x, t) = s.split_at(g.len());
                rows.entry(t.to_vec()).or_default().push((x.to_vec(), w));
            }
            rows
        };
        let (left, right) = (given(a), given(b));
        let mut cells = Table::default();
        for (t, wt) in py {
            for (u, p) in &left[&t] {
                for (v, q) in &right[&t] {
                    let joint = ((p * q) << self.log.bits) / &wt;
                    *cells
                        .entry([u.as_slice(), v.as_slice()].concat())
                        .or_default() += joint;
                }
            }
        }
        self.with_cells(cells)
    }

    /// The weak branch requires full support between the joint predictor
    /// and the target. P(AB)P(Y) therefore has the right support. Its
    /// log-density is already a sum of pair potentials, so iterative
    /// proportional fitting converges to the pairwise entropy maximizer.
    fn pairwise(&self, a: &[usize], b: &[usize], y: &[usize]) -> Result<Self, String> {
        let ab = [a, b].concat();
        let px = self.marginal(&ab);
        let py = self.marginal(y);
        let cells: Vec<_> = self
            .cells
            .keys()
            .map(|s| {
                let (x, t) = s.split_at(ab.len());
                ((&px[x] * &py[t]) << self.log.bits) / &self.total
            })
            .collect();
        self.fit(cells, [[a, y].concat(), [b, y].concat(), ab])
    }

    fn fit(
        &self,
        mut cells: Vec<BigInt>,
        groups: impl IntoIterator<Item = Vec<usize>>,
    ) -> Result<Self, String> {
        let margins: Vec<_> = groups
            .into_iter()
            .map(|ids| Margin::new(self, &ids))
            .collect();
        // Reserve 64 guard bits for rounded Newton and marginal updates.
        // Require at least 160 bits of absolute mass accuracy, increasing
        // with the range of the original weights to cover tiny signals.
        let tol = &self.total << 64;
        for sweep in 0..50_000 {
            if sweep >= 8 && sweep % 4 == 0 {
                self.accelerate(&mut cells, &margins);
            }
            let mut fitted = true;
            for m in &margins {
                fitted &= m.fit(&mut cells, &tol);
            }
            if fitted {
                return Ok(self.with_cells(self.cells.keys().cloned().zip(cells).collect()));
            }
        }
        Err("Maximum entropy fit did not resolve the weak dependency".into())
    }
}

pub(super) fn idep(
    dist: &DiscreteDist,
    x0: &[usize],
    x1: &[usize],
    target: &[usize],
) -> Result<super::IDepResult, String> {
    let inputs = [x0, x1].concat();
    let law = Law::new(dist, &inputs, target);
    let a: Vec<_> = (0..x0.len()).collect();
    let b: Vec<_> = (x0.len()..inputs.len()).collect();
    let y: Vec<_> = (inputs.len()..inputs.len() + target.len()).collect();
    let mi = |p: &Law, u: &[usize], v: &[usize], z: &[usize]| p.information(u, v, z) / &p.total;
    let left = mi(&law, &a, &y, &[]);
    let right = mi(&law, &b, &y, &[]);
    let (u, v, weak) = if left <= right {
        (&a, &b, &left)
    } else {
        (&b, &a, &right)
    };
    let observed = mi(&law, u, &y, v);
    let red = if weak.is_zero() || observed.is_zero() {
        weak.clone()
    } else {
        let shared = mi(&law.independent_given_target(&a, &b, &y), &a, &b, &[]);
        let cap = mi(&law.pairwise(&a, &b, &y)?, u, &y, v);
        shared
            .max(weak - cap.min(observed.clone()))
            .min(weak.clone())
    };
    let bits = |value| ratio(value, &law.log.ln2);
    Ok(super::IDepResult {
        syn: bits(observed - (weak - &red)),
        unq0: bits(left - &red),
        unq1: bits(right - &red),
        red: bits(red),
    })
}

impl Law {
    fn product(&self, columns: usize) -> Table {
        let margins: Vec<_> = (0..columns).map(|i| self.marginal(&[i])).collect();
        self.cells
            .keys()
            .map(|s| {
                (
                    s.clone(),
                    margins.iter().zip(s).map(|(m, &x)| &m[&[x][..]]).product(),
                )
            })
            .collect()
    }

    fn tc(&self, n: usize, mut visit: impl FnMut(&State, &BigInt)) -> BigInt {
        let product = self.product(n);
        let unit = self.total.pow((n - 1) as u32);
        let mut sum = BigInt::zero();
        for (s, w) in &self.cells {
            let score = self.log.log(w * &unit, product[s].clone());
            sum += w * &score;
            visit(s, &score);
        }
        sum / &self.total
    }
}

pub(super) fn total_correlation(dist: &DiscreteDist, mut score: impl FnMut(usize, f64)) -> f64 {
    let ids: Vec<_> = (0..dist.n_vars).collect();
    let law = Law::new(dist, &ids, &[]);
    let value = law.tc(ids.len(), |s, v| {
        score(dist.index[s], ratio(v.clone(), &law.log.ln2))
    });
    ratio(value, &law.log.ln2)
}

pub(super) fn connected(dist: &DiscreteDist, last: usize) -> Result<Vec<f64>, String> {
    let ids: Vec<_> = (0..dist.n_vars).collect();
    let n = ids.len();
    let law = Law::new(dist, &ids, &[]);
    let product = law.product(n);
    let unit = law.total.pow((n - 1) as u32);
    let initial: Vec<_> = law
        .cells
        .keys()
        .map(|s| (&product[s] << law.log.bits) / &unit)
        .collect();
    let mut previous = BigInt::zero();
    let mut profile = Vec::new();
    for k in 2..=last {
        let next = if k == n {
            law.tc(n, |_, _| {})
        } else {
            // The product is the order-one maximum entropy fit. Starting
            // there preserves all lower-order constraints at convergence.
            law.fit(initial.clone(), super::combinations(&ids, k))?
                .tc(n, |_, _| {})
        };
        profile.push(ratio(&next - previous, &law.log.ln2));
        previous = next;
    }
    Ok(profile)
}

/// Difference of two local entropy spectra. Take each conditional
/// surprisal difference as a log ratio before rounding either entropy.
pub(super) fn local_spectra(
    posterior: &DiscreteDist,
    prior: Option<&DiscreteDist>,
    samples: Option<usize>,
    kind: &str,
    seed: u64,
) -> FxHashMap<State, Vec<f64>> {
    let n = posterior.n_vars;
    let ids: Vec<_> = (0..n).collect();
    let mut p = Law::new(posterior, &ids, &[]);
    let q = match prior {
        Some(prior) => Law::new(prior, &ids, &[]),
        None => p.with_cells(p.product(n)),
    };
    if q.log.bits > p.log.bits {
        p.log = Fixed::new(q.log.bits);
    }
    let mut bins: FxHashMap<_, _> = p
        .cells
        .keys()
        .map(|s| (s.clone(), Vec::with_capacity(n)))
        .collect();
    let mut previous = vec![BigInt::zero(); p.cells.len()];
    for a in 1..=n {
        let sources = super::alpha_subsets(n, a, samples, seed.wrapping_add(a as u64));
        let mut selected = vec![(BigInt::zero(), BigInt::zero()); p.cells.len()];
        for (i, g) in sources.iter().enumerate() {
            let c: Vec<_> = (0..n).filter(|j| g.binary_search(j).is_err()).collect();
            let pm = p.marginal(&c);
            let qm = q.marginal(&c);
            let better = |new: &BigInt, old: &BigInt| {
                i == 0 || if kind == "min" { new < old } else { new > old }
            };
            for ((s, weight), (u, v)) in p.cells.iter().zip(&mut selected) {
                let key = reduce_state(s, &c);
                let (x, y) = (&pm[&key], &qm[&key]);
                if kind == "avg" {
                    *u += p.log.log(weight * y, &q.cells[s] * x);
                } else {
                    if better(x, u) {
                        u.clone_from(x);
                    }
                    if better(y, v) {
                        v.clone_from(y);
                    }
                }
            }
        }
        for (((s, w), (u, v)), prev) in p.cells.iter().zip(selected).zip(&mut previous) {
            let value = if kind == "avg" {
                u / sources.len()
            } else {
                p.log.log(w * v, &q.cells[s] * u)
            };
            bins.get_mut(s)
                .unwrap()
                .push(ratio(&value - &*prev, &p.log.ln2));
            *prev = value;
        }
    }
    bins
}
