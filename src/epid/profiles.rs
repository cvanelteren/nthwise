//! Conditional profiles for ACIB. Common low-cardinality data use flat
//! arrays. For sparse tables only observed (remainder, source, target)
//! triples are stored. Smoothing still covers the full target alphabet.

use super::{
    cmi_and_mi_from_counts, compare_costs, conditional_log_probability, conditional_probability,
};
use crate::core_math::{CompensatedSum, INV_LN_2, kl_cell};
use std::collections::BTreeMap;

// The linear terms cancel over complete rows. Keeping them until then
// makes each summand nonnegative, so assignment can stop early. Use
// the precomputed logs only when the two masses are well separated.
#[inline]
fn divergence(p: f64, q: f64, log_p: f64, log_q: f64) -> f64 {
    if p == q && log_p == log_q {
        0.0
    } else if p == 0.0 {
        q
    } else if q == 0.0 && log_q.is_finite() {
        // q underflowed to 0.0 in binary64 even though alpha > 0 keeps log_q finite.
        // Use p * (log(p/q) + q/p - 1) = p * (d + exp(-d) - 1), which is always >= 0.
        let d = log_p - log_q;
        p * (d + (-d).exp_m1())
    } else if (p - q).abs() <= 0.5 * q {
        kl_cell(p, q).1
    } else {
        p.mul_add(log_p - log_q, q - p)
    }
}

fn js_cell(p: f64, q: f64, u: f64, v: f64) -> f64 {
    if p == q {
        return 0.0;
    }
    // Rescale by max(p, q) so u * p + v * q cannot underflow to 0.0 on subnormals.
    let scale = p.max(q);
    let ps = p / scale;
    let qs = q / scale;
    let m = u * ps + v * qs;
    scale * (u * kl_cell(ps, m).1 + v * kl_cell(qs, m).1)
}

pub(super) fn kl_bits(p: &[f64], q: &[f64], log_p: &[f64], log_q: &[f64]) -> f64 {
    let mut kl = 0.0;
    for i in 0..p.len() {
        kl += divergence(p[i], q[i], log_p[i], log_q[i]);
    }
    kl * INV_LN_2
}

pub(super) trait Profiles: Sized {
    fn total(&self, z: usize) -> u64;
    fn aggregate(&self, labels: &[usize], k: usize) -> Self;
    fn information(&self, n: f64) -> (f64, f64);
    fn assignment_cost(&self, z: usize, prototypes: &Self, c: usize, best: f64) -> f64;
    fn closest(
        &self,
        z: usize,
        prototypes: &Self,
        order: impl Iterator<Item = (usize, usize)> + Clone,
    ) -> usize {
        closest_by_kl(self, z, prototypes, order)
    }
    // Initial farthest-first seeding uses equal weights. Candidate merges
    // use source frequencies in the two clusters and in the whole sample.
    fn distance(&self, a: usize, b: usize, merge_total: Option<f64>) -> f64;

    fn weights(&self, a: usize, b: usize, na: u64, nb: u64, n: Option<f64>) -> (f64, f64, f64) {
        let (x, y) = (na as f64, nb as f64);
        match n {
            Some(m) if x + y > 0.0 => ((x + y) / m, x / (x + y), y / (x + y)),
            Some(_) => (0.0, 0.0, 0.0),
            None => (
                0.5 * (x / self.total(a) as f64 + y / self.total(b) as f64),
                0.5,
                0.5,
            ),
        }
    }
}

// On ties the initial assignment keeps the first seed, and subsequent
// refinement keeps the previous cluster. Infinite distances are possible
// with unsmoothed profiles.
fn closest_by_kl<P: Profiles>(
    states: &P,
    z: usize,
    prototypes: &P,
    order: impl Iterator<Item = (usize, usize)>,
) -> usize {
    let mut best = None;
    let mut bound = f64::INFINITY;
    for (label, c) in order {
        let cost = states.assignment_cost(z, prototypes, c, bound);
        if best.is_none() || compare_costs(cost, bound).is_lt() {
            best = Some(label);
            bound = cost;
        }
    }
    best.expect("at least one cluster")
}

pub(super) struct Dense {
    ns: usize,
    ny: usize,
    alpha: f64,
    counts: Vec<u64>,
    totals: Vec<u64>,
    source_counts: Vec<u64>,
    probabilities: Vec<f64>,
    logs: Vec<f64>,
    weighted: Vec<f64>,
}

impl Dense {
    pub(super) fn new(
        (nz, ns, ny): (usize, usize, usize),
        alpha: f64,
        samples: impl Iterator<Item = (usize, usize, usize)>,
    ) -> Self {
        let mut counts = vec![0; nz * ns * ny];
        for (z, s, y) in samples {
            counts[(z * ns + s) * ny + y] += 1;
        }
        Self::from_counts(counts, ns, ny, alpha)
    }

    fn from_counts(counts: Vec<u64>, ns: usize, ny: usize, alpha: f64) -> Self {
        let source_counts: Vec<u64> = counts
            .chunks_exact(ny)
            .map(|row| row.iter().sum())
            .collect();
        let totals: Vec<u64> = source_counts
            .chunks_exact(ns)
            .map(|row| row.iter().sum())
            .collect();
        let mut probabilities = Vec::with_capacity(counts.len());
        let mut logs = Vec::with_capacity(counts.len());
        for (row, &total) in counts.chunks_exact(ny).zip(&source_counts) {
            for &value in row {
                probabilities.push(conditional_probability(value, total, ny, alpha));
                logs.push(conditional_log_probability(value, total, ny, alpha));
            }
        }
        let weighted = probabilities
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let row = i / ny;
                p * (source_counts[row] as f64 / totals[row / ns] as f64)
            })
            .collect();
        Self {
            ns,
            ny,
            alpha,
            counts,
            totals,
            source_counts,
            probabilities,
            logs,
            weighted,
        }
    }
}

impl Profiles for Dense {
    fn total(&self, z: usize) -> u64 {
        self.totals[z]
    }

    fn aggregate(&self, labels: &[usize], k: usize) -> Self {
        let stride = self.ns * self.ny;
        let mut counts = vec![0; k * stride];
        for (row, &label) in self.counts.chunks_exact(stride).zip(labels) {
            for (dst, src) in counts[label * stride..].iter_mut().zip(row) {
                *dst += src;
            }
        }
        Self::from_counts(counts, self.ns, self.ny, self.alpha)
    }

    fn information(&self, n: f64) -> (f64, f64) {
        cmi_and_mi_from_counts(&self.counts, self.ns, self.ny, n)
    }

    fn closest(
        &self,
        z: usize,
        prototypes: &Self,
        order: impl Iterator<Item = (usize, usize)> + Clone,
    ) -> usize {
        // The entropy of this state is the same for every prototype.
        // Rank them by cross entropy using precomputed log probabilities.
        // When the two best costs overlap at floating-point precision,
        // compare the small, nonnegative KL terms directly.
        let len = self.ns * self.ny;
        let row = &self.weighted[z * len..(z + 1) * len];
        let mut which = 0;
        let mut best = f64::INFINITY;
        let mut runner_up = f64::INFINITY;
        for (label, c) in order.clone() {
            let log_q = &prototypes.logs[c * len..(c + 1) * len];
            let mut cost = 0.;
            for (&p, &log) in row.iter().zip(log_q) {
                if p > 0.0 {
                    cost -= p * log;
                }
            }
            if cost < best {
                (which, runner_up, best) = (label, best, cost);
            } else {
                runner_up = runner_up.min(cost);
            }
        }
        let separation = 128. * f64::EPSILON * (len as f64 + 1.) * (1. + best.abs());
        if runner_up - best > separation {
            which
        } else {
            closest_by_kl(self, z, prototypes, order)
        }
    }

    fn assignment_cost(&self, z: usize, prototypes: &Self, c: usize, best: f64) -> f64 {
        let mut cost = 0.0;
        for s in 0..self.ns {
            let count = self.source_counts[z * self.ns + s];
            if count == 0 {
                continue;
            }
            let i = (z * self.ns + s) * self.ny;
            let j = (c * self.ns + s) * self.ny;
            let d = kl_bits(
                &self.probabilities[i..i + self.ny],
                &prototypes.probabilities[j..j + self.ny],
                &self.logs[i..i + self.ny],
                &prototypes.logs[j..j + self.ny],
            );
            cost += count as f64 / self.total(z) as f64 * d;
            if cost >= best {
                break;
            }
        }
        cost
    }

    fn distance(&self, a: usize, b: usize, merge_total: Option<f64>) -> f64 {
        let mut cost = 0.0;
        for s in 0..self.ns {
            let i = a * self.ns + s;
            let j = b * self.ns + s;
            let (w, u, v) = self.weights(
                a,
                b,
                self.source_counts[i],
                self.source_counts[j],
                merge_total,
            );
            if w > 0.0 && u > 0.0 && v > 0.0 {
                let pa = &self.probabilities[i * self.ny..(i + 1) * self.ny];
                let pb = &self.probabilities[j * self.ny..(j + 1) * self.ny];
                let js: f64 = pa.iter().zip(pb).map(|(&x, &y)| js_cell(x, y, u, v)).sum();
                cost += w * (js * INV_LN_2);
            }
        }
        cost
    }
}

#[derive(Default)]
struct Row {
    total: u64,
    bins: BTreeMap<usize, u64>,
}

pub(super) struct Sparse {
    ny: usize,
    alpha: f64,
    totals: Vec<u64>,
    rows: Vec<BTreeMap<usize, Row>>,
}

impl Sparse {
    fn empty(k: usize, ny: usize, alpha: f64) -> Self {
        Self {
            ny,
            alpha,
            totals: vec![0; k],
            rows: (0..k).map(|_| BTreeMap::new()).collect(),
        }
    }

    pub(super) fn new(
        (nz, _, ny): (usize, usize, usize),
        alpha: f64,
        samples: impl Iterator<Item = (usize, usize, usize)>,
    ) -> Self {
        let mut states = Self::empty(nz, ny, alpha);
        for (z, s, y) in samples {
            states.totals[z] += 1;
            let row = states.rows[z].entry(s).or_default();
            row.total += 1;
            *row.bins.entry(y).or_default() += 1;
        }
        states
    }

    // Visit the union of observed targets, then the common background
    // cell with its multiplicity. A missing source row is uniform.
    fn target_sum(
        &self,
        a: &Row,
        b: &Row,
        term: impl Fn(u64, u64, u64, u64) -> f64,
    ) -> f64 {
        let mut value = 0.0;
        let mut left = self.ny;
        for (&y, &x) in &a.bins {
            let count = b.bins.get(&y).copied().unwrap_or(0);
            value += term(x, a.total, count, b.total);
            left -= 1;
        }
        for (&y, &x) in &b.bins {
            if !a.bins.contains_key(&y) {
                value += term(0, a.total, x, b.total);
                left -= 1;
            }
        }
        if left > 0 {
            value += left as f64 * term(0, a.total, 0, b.total);
        }
        value
    }
}

impl Profiles for Sparse {
    fn total(&self, z: usize) -> u64 {
        self.totals[z]
    }

    fn aggregate(&self, labels: &[usize], k: usize) -> Self {
        let mut clusters = Self::empty(k, self.ny, self.alpha);
        for (state, &label) in self.rows.iter().zip(labels) {
            for (&s, row) in state {
                clusters.totals[label] += row.total;
                let dst = clusters.rows[label].entry(s).or_default();
                dst.total += row.total;
                for (&y, &count) in &row.bins {
                    *dst.bins.entry(y).or_default() += count;
                }
            }
        }
        clusters
    }

    fn information(&self, n: f64) -> (f64, f64) {
        let mut target = vec![0_u64; self.ny];
        for rows in &self.rows {
            for row in rows.values() {
                for (&y, &count) in &row.bins {
                    target[y] += count;
                }
            }
        }
        let (mut cmi, mut mi) = (CompensatedSum::default(), CompensatedSum::default());
        for (rows, &nz) in self.rows.iter().zip(&self.totals) {
            let mut zy = BTreeMap::new();
            for row in rows.values() {
                for (&y, &count) in &row.bins {
                    *zy.entry(y).or_insert(0_u64) += count;
                }
            }
            // kl_cell(0, q) = q. For each row the absent targets have
            // total mass given by the missing marginal count. Subtract
            // counts before division so that even a single missing event
            // contributes exactly its share of the expected mass.
            for row in rows.values() {
                let mut missing = nz;
                for (&y, &count) in &row.bins {
                    missing -= zy[&y];
                    let expected = row.total as f64 * zy[&y] as f64 / nz as f64;
                    cmi += kl_cell(count as f64, expected).1;
                }
                cmi += row.total as f64 * missing as f64 / nz as f64;
            }
            let mut missing = n as u64;
            for (y, count) in zy {
                missing -= target[y];
                let expected = nz as f64 * target[y] as f64 / n;
                mi += kl_cell(count as f64, expected).1;
            }
            mi += nz as f64 * missing as f64 / n;
        }
        (cmi.total() * (INV_LN_2 / n), mi.total() * (INV_LN_2 / n))
    }

    fn assignment_cost(&self, z: usize, prototypes: &Self, c: usize, best: f64) -> f64 {
        let mut cost = 0.0;
        let absent = Row::default();
        for (&s, row) in &self.rows[z] {
            let other = prototypes.rows[c].get(&s).unwrap_or(&absent);
            let d = self.target_sum(row, other, |ca, na, cb, nb| {
                let p = conditional_probability(ca, na, self.ny, self.alpha);
                let q = conditional_probability(cb, nb, self.ny, self.alpha);
                let lp = conditional_log_probability(ca, na, self.ny, self.alpha);
                let lq = conditional_log_probability(cb, nb, self.ny, self.alpha);
                divergence(p, q, lp, lq)
            });
            cost += row.total as f64 / self.total(z) as f64 * (d * INV_LN_2);
            if cost >= best {
                break;
            }
        }
        cost
    }

    fn distance(&self, a: usize, b: usize, merge_total: Option<f64>) -> f64 {
        let empty = Row::default();
        let distance = |p: &Row, q: &Row| {
            let (w, u, v) = self.weights(a, b, p.total, q.total, merge_total);
            if u == 0.0 || v == 0.0 {
                return 0.0;
            }
            let d = self.target_sum(p, q, |ca, na, cb, nb| {
                let x = conditional_probability(ca, na, self.ny, self.alpha);
                let y = conditional_probability(cb, nb, self.ny, self.alpha);
                js_cell(x, y, u, v)
            });
            w * (d * INV_LN_2)
        };
        let mut cost = 0.0;
        for (s, p) in &self.rows[a] {
            cost += distance(p, self.rows[b].get(s).unwrap_or(&empty));
        }
        for (s, q) in &self.rows[b] {
            if !self.rows[a].contains_key(s) {
                cost += distance(&empty, q);
            }
        }
        cost
    }
}
