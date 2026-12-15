//! Embedding-based Partial Information Decomposition (ePID) via the
//! Agglomerative Conditional Information Bottleneck (ACIB).
//!
//! Reference:
//! - Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026).
//!   *Scalable partial information decomposition for symptom networks via
//!   supervised embeddings*. arXiv:2609.13203.
//! - Gondek, D., & Hofmann, T. (2003). Conditional information bottleneck clustering.
//! - Slonim, N., & Tishby, N. (1999). Agglomerative information bottleneck.

use crate::core_math::{CompensatedSum, INV_LN_2, kl_cell};
use crate::discrete::{self, DiscreteDist};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::HashMap;

mod profiles;
use profiles::{Dense, Profiles, Sparse};

/// Result of compressing a multivariate discrete remainder $Z_{i \to k}$
/// with the Agglomerative Conditional Information Bottleneck (ACIB).
#[derive(Debug, Clone)]
pub struct AcibResult {
    pub embedding: Vec<i64>,
    pub k_realized: usize,
    pub n_unique_remainder: usize,
    pub cmi_full: f64,
    pub cmi_embedded: f64,
    pub relative_cmi_loss: f64,
    pub mi_rem_full: f64,
    pub mi_rem_embedded: f64,
}

/// Result of a single ordered pair `(source -> target)` ePID decomposition.
#[derive(Debug, Clone)]
pub struct EpidPairResult {
    pub source_idx: usize,
    pub target_idx: usize,
    pub redundant: f64,
    pub unique_source: f64,
    pub unique_remainder: f64,
    pub synergistic: f64,
    pub total_mi: f64,
    pub target_entropy: f64,
    pub share_redundant: f64,
    pub share_unique_source: f64,
    pub share_unique_remainder: f64,
    pub share_synergistic: f64,
    pub cmi: f64,
    pub ncmi: f64,
    pub cmi_embedded: f64,
    pub relative_cmi_loss: f64,
    pub k_realized: usize,
    pub embedding: Vec<i64>,
}

/// Result of running ePID across all ordered pairs `(i, k)` of a `p`-variable discrete system.
#[derive(Debug, Clone)]
pub struct EpidNetworkResult {
    pub redundant: Array2<f64>,
    pub unique_source: Array2<f64>,
    pub unique_remainder: Array2<f64>,
    pub synergistic: Array2<f64>,
    pub total_mi: Array2<f64>,
    pub share_redundant: Array2<f64>,
    pub share_unique_source: Array2<f64>,
    pub share_unique_remainder: Array2<f64>,
    pub share_synergistic: Array2<f64>,
    pub cmi: Array2<f64>,
    pub ncmi: Array2<f64>,
    pub k_realized: Array2<i64>,
}

/// Remap an integer slice to contiguous IDs `0..n_unique` ordered deterministically
/// by ascending original value.
fn remap_1d(vals: &[i64]) -> (Vec<usize>, usize) {
    let mut uniq: Vec<i64> = vals.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    let mut map = FxHashMap::with_capacity_and_hasher(uniq.len(), Default::default());
    for (idx, &v) in uniq.iter().enumerate() {
        map.insert(v, idx);
    }
    let mapped = vals.iter().map(|v| map[v]).collect();
    (mapped, uniq.len())
}

/// Remap columns of `mat` (shape `(n_vars, n_samples)`) into contiguous joint state IDs `0..M`
/// ordered deterministically by lexicographic tuple order.
fn remap_joint_columns(mat: &ArrayView2<i64>) -> (Vec<usize>, usize) {
    let (n_vars, n_samples) = mat.dim();
    let mut map = FxHashMap::default();
    let mut ids = Vec::with_capacity(n_samples);
    let mut key = vec![0; n_vars];
    for t in 0..n_samples {
        for v in 0..n_vars {
            key[v] = mat[[v, t]];
        }
        let id = match map.get(&key) {
            Some(&id) => id,
            None => {
                let id = map.len();
                map.insert(key.clone(), id);
                id
            }
        };
        ids.push(id);
    }

    // Only distinct states need owned keys. Rank them once by tuple order.
    let mut states: Vec<_> = map.into_iter().collect();
    states.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut rank = vec![0; states.len()];
    for (new_id, (_, old_id)) in states.into_iter().enumerate() {
        rank[old_id] = new_id;
    }
    for id in &mut ids {
        *id = rank[*id];
    }
    (ids, rank.len())
}

/// Frequency-based cardinality cap (Hourican et al. Section 2.5.2):
/// retains the `max_card - 1` most frequent values (ties broken by ascending value)
/// and pools all rarer values into a single "other" category.
pub fn cap_cardinality(vals: &[i64], max_card: usize) -> Vec<i64> {
    if max_card < 2 || vals.is_empty() {
        return vals.to_vec();
    }
    let mut freq: FxHashMap<i64, usize> = FxHashMap::default();
    for &v in vals {
        *freq.entry(v).or_insert(0) += 1;
    }
    if freq.len() <= max_card {
        return vals.to_vec();
    }
    let mut items: Vec<(i64, usize)> = freq.into_iter().collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let keep = max_card - 1;
    let mut remap = FxHashMap::with_capacity_and_hasher(items.len(), Default::default());
    for (rank, &(val, _)) in items.iter().enumerate() {
        if rank < keep {
            remap.insert(val, rank as i64);
        } else {
            remap.insert(val, keep as i64);
        }
    }
    vals.iter().map(|v| remap[v]).collect()
}

// Keep the same tie rules even if summing over the observed cells first
// changes a distance by a few ulps. Compare relative to the costs so a
// weak signal remains distinguishable from a genuine zero.
fn compare_costs(a: f64, b: f64) -> std::cmp::Ordering {
    if a.is_finite() && b.is_finite() && (a - b).abs() <= 64.0 * f64::EPSILON * a.abs().max(b.abs())
    {
        std::cmp::Ordering::Equal
    } else {
        a.total_cmp(&b)
    }
}

fn relative_change(reference: f64, estimate: f64) -> f64 {
    if compare_costs(reference, estimate).is_eq() {
        0.0
    } else {
        (reference - estimate).abs() / reference
    }
}

/// At zero smoothing a completely unobserved source row has no empirical
/// conditional law. The symmetric prior's limit for this row is uniform.
fn conditional_probability(count: u64, total: u64, n_y: usize, alpha: f64) -> f64 {
    if total == 0 {
        1.0 / n_y as f64
    } else {
        (count as f64 + alpha) / (total as f64 + alpha * n_y as f64)
    }
}

/// Exact log conditional probability without subnormal underflow to zero
/// when `alpha > 0` is tiny (e.g., `5e-324`).
fn conditional_log_probability(count: u64, total: u64, n_y: usize, alpha: f64) -> f64 {
    if total == 0 {
        -(n_y as f64).ln()
    } else {
        let num = count as f64 + alpha;
        if num == 0.0 {
            f64::NEG_INFINITY
        } else {
            num.ln() - (total as f64 + alpha * n_y as f64).ln()
        }
    }
}

/// Compute plug-in conditional mutual information $I(X; Y \mid C)$ and mutual information
/// $I(C; Y)$ (both in bits) directly from a cluster count tensor of shape `(n_clusters, n_s, n_y)`.
fn cmi_and_mi_from_counts(counts: &[u64], n_s: usize, n_y: usize, n_total: f64) -> (f64, f64) {
    let stride_c = n_s * n_y;
    let n_c = counts.len() / stride_c;

    let mut ny_tot = vec![0u64; n_y];
    let mut cy = vec![0u64; n_c * n_y];
    let mut ncs = vec![0u64; n_s];
    let mut cmi = CompensatedSum::default();
    for c in 0..n_c {
        let base = c * stride_c;
        let ncy = &mut cy[c * n_y..(c + 1) * n_y];
        let mut nc = 0u64;
        ncs.fill(0);
        for (s, ns) in ncs.iter_mut().enumerate() {
            for y in 0..n_y {
                let cnt = counts[base + s * n_y + y];
                nc += cnt;
                *ns += cnt;
                ncy[y] += cnt;
                ny_tot[y] += cnt;
            }
        }
        if nc == 0 {
            continue;
        }
        // Compare observed counts to the independent table within each
        // cluster. The shifted KL includes the zero cells and avoids
        // subtracting nearly equal entropies when testing a merge.
        for (s, &ns) in ncs.iter().enumerate().filter(|&(_, &ns)| ns != 0) {
            for (y, &ny) in ncy.iter().enumerate().filter(|&(_, &ny)| ny != 0) {
                let expected = ns as f64 * ny as f64 / nc as f64;
                cmi += kl_cell(counts[base + s * n_y + y] as f64, expected).1;
            }
        }
    }
    let mut mi = CompensatedSum::default();
    for row in cy.chunks_exact(n_y) {
        let nc = row.iter().sum::<u64>();
        for (&observed, &ny) in row.iter().zip(&ny_tot) {
            let expected = nc as f64 * ny as f64 / n_total;
            mi += kl_cell(observed as f64, expected).1;
        }
    }
    let to_bits = INV_LN_2 / n_total;
    (cmi.total() * to_bits, mi.total() * to_bits)
}

/// Agglomerative Conditional Information Bottleneck (ACIB) supervised discrete embedding
/// (Hourican et al. 2026, Section 2.5.2 & Appendix B.1).
///
/// Compresses the multivariate discrete remainder `remainder` (shape `(n_rem, n_samples)`)
/// into a deterministic low-cardinality discrete variable `E` preserving conditional
/// information about `target` given `source`.
#[allow(clippy::too_many_arguments)]
pub fn acib_embedding(
    source: &[i64],
    target: &[i64],
    remainder: &ArrayView2<i64>,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
) -> Result<AcibResult, String> {
    let (n_rem, n_samples) = remainder.dim();
    if source.len() != n_samples || target.len() != n_samples {
        return Err("source, target, and remainder must have identical n_samples.".into());
    }
    if n_samples == 0 {
        return Err("Empty sample array.".into());
    }
    if n_rem == 0 {
        return Err("remainder must contain at least one variable.".into());
    }
    if k_min < 1 || k_max < k_min {
        return Err("Require 1 <= k_min <= k_max.".into());
    }
    if alpha < 0.0 || !alpha.is_finite() {
        return Err("alpha must be finite and >= 0.".into());
    }
    if loss_tol < 0.0 || !loss_tol.is_finite() {
        return Err("loss_tol must be finite and >= 0.".into());
    }

    let (s_ids, n_s) = remap_1d(source);
    let (y_ids, n_y) = remap_1d(target);
    if !(alpha * n_y as f64).is_finite() {
        return Err("The total target pseudocount must be finite.".into());
    }
    let (z_ids, n_z) = remap_joint_columns(remainder);

    let samples = (0..n_samples).map(|t| (z_ids[t], s_ids[t], y_ids[t]));
    let dims = (n_z, n_s, n_y);
    // Keep dense storage for small tables and bound its cost linearly in
    // the sample size. Large alphabets must not allocate a cubic tensor
    // before the embedding or the optional frequency cap can take effect.
    let cells = n_z.saturating_mul(n_s).saturating_mul(n_y);
    let params = Clustering {
        k_min,
        k_max,
        max_iter,
        loss_tol,
    };
    if cells <= n_samples.saturating_mul(8).max(4096) {
        Ok(params.run(Dense::new(dims, alpha, samples), &z_ids, n_z))
    } else {
        Ok(params.run(Sparse::new(dims, alpha, samples), &z_ids, n_z))
    }
}

struct Clustering {
    k_min: usize,
    k_max: usize,
    max_iter: usize,
    loss_tol: f64,
}

impl Clustering {
    fn run(&self, states: impl Profiles, z_ids: &[usize], n_z: usize) -> AcibResult {
        let Self {
            k_min,
            k_max,
            max_iter,
            loss_tol,
        } = *self;
        let n_total = z_ids.len() as f64;
        let (cmi_full, mi_rem_full) = states.information(n_total);
        // If the remainder already has <= k_min unique joint states, return it directly.
        if n_z <= k_min {
            let embedding: Vec<i64> = z_ids.iter().map(|&z| z as i64).collect();
            return AcibResult {
                embedding,
                k_realized: n_z,
                n_unique_remainder: n_z,
                cmi_full,
                cmi_embedded: cmi_full,
                relative_cmi_loss: 0.0,
                mi_rem_full,
                mi_rem_embedded: mi_rem_full,
            };
        }

        // =========================================================================
        // Phase 1: k-CIB initialization & conditional-KL refinement (if n_z > k_max)
        // =========================================================================
        let mut z_to_c: Vec<usize> = vec![0; n_z];
        let k_curr = n_z.min(k_max);

        if n_z > k_max {
            // Deterministic farthest-first seeding starting from the most frequent remainder state
            let mut seeds = Vec::with_capacity(k_max);
            let first_seed = (0..n_z)
                .max_by(|&a, &b| {
                    states
                        .total(a)
                        .cmp(&states.total(b))
                        .then_with(|| b.cmp(&a))
                })
                .unwrap_or(0);
            seeds.push(first_seed);

            let mut min_dist = vec![f64::INFINITY; n_z];
            for z in 0..n_z {
                min_dist[z] = states.distance(z, first_seed, None);
            }
            min_dist[first_seed] = -1.0;

            for _ in 1..k_max {
                let next_seed = (0..n_z)
                    .max_by(|&a, &b| {
                        compare_costs(min_dist[a], min_dist[b])
                            .then_with(|| states.total(a).cmp(&states.total(b)))
                    })
                    .unwrap();
                seeds.push(next_seed);
                min_dist[next_seed] = -1.0;
                for z in 0..n_z {
                    if min_dist[z] >= 0.0 {
                        let d = states.distance(z, next_seed, None);
                        if d < min_dist[z] {
                            min_dist[z] = d;
                        }
                    }
                }
            }

            // Initial assignment
            for (z, cluster) in z_to_c.iter_mut().enumerate() {
                *cluster = states.closest(z, &states, seeds.iter().copied().enumerate());
            }

            // A seed has zero distance to its own prototype. Keep that assignment
            // on ties, otherwise even K distinct seeds can collapse to one label.
            for (c, &seed_z) in seeds.iter().enumerate() {
                z_to_c[seed_z] = c;
            }

            // Alternating conditional-KL assignment and prototype updates
            let mut members = vec![0_usize; k_curr];
            for _ in 0..max_iter {
                members.fill(0);
                for &label in &z_to_c {
                    members[label] += 1;
                }
                let prototypes = states.aggregate(&z_to_c, k_curr);
                let mut changed = false;
                for (z, cluster) in z_to_c.iter_mut().enumerate() {
                    let current = *cluster;
                    // Cardinality reduction belongs to the loss-checked merge phase.
                    if members[current] == 1 {
                        continue;
                    }
                    let order =
                        std::iter::once(current).chain((0..k_curr).filter(|&c| c != current));
                    let best_c = states.closest(z, &prototypes, order.map(|c| (c, c)));
                    if best_c != current {
                        members[current] -= 1;
                        members[best_c] += 1;
                        *cluster = best_c;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }

            // Canonical order by first joint state, independently of seed order.
            let mut used_map: Vec<Option<usize>> = vec![None; k_curr];
            let mut next_id = 0usize;
            for z in 0..n_z {
                let old = z_to_c[z];
                let new_c = match used_map[old] {
                    Some(id) => id,
                    None => {
                        let id = next_id;
                        next_id += 1;
                        used_map[old] = Some(id);
                        id
                    }
                };
                z_to_c[z] = new_c;
            }
            debug_assert_eq!(k_curr, next_id);
        } else {
            for z in 0..n_z {
                z_to_c[z] = z;
            }
        }

        // Build cluster contingency table for Phase 2
        let mut clusters = if n_z == k_curr {
            states
        } else {
            states.aggregate(&z_to_c, k_curr)
        };
        let (mut cmi_curr, mut mi_rem_curr) = clusters.information(n_total);
        let mut n_active = k_curr;
        while n_active > k_min {
            let mut best_pair = (0, 1);
            let mut best_cost = f64::INFINITY;
            for a in 0..n_active {
                for b in a + 1..n_active {
                    let cost = clusters.distance(a, b, Some(n_total));
                    if compare_costs(cost, best_cost).is_lt() {
                        best_cost = cost;
                        best_pair = (a, b);
                    }
                }
            }
            // Merge b into a, keeping all other labels in their previous order.
            let (a, b) = best_pair;
            let labels: Vec<_> = (0..n_active)
                .map(|i| if i == b { a } else { i - usize::from(i > b) })
                .collect();
            let trial = clusters.aggregate(&labels, n_active - 1);
            let (cmi_trial, mi_rem_trial) = trial.information(n_total);
            let rel_loss = if cmi_full > 1e-12 {
                relative_change(cmi_full, cmi_trial)
            } else if mi_rem_full > 1e-12 {
                // Local convention motivated by Appendix C when the B.1 denominator vanishes.
                relative_change(mi_rem_full, mi_rem_trial)
            } else {
                0.0
            };

            if compare_costs(rel_loss, loss_tol).is_gt() {
                break;
            }
            for label in &mut z_to_c {
                *label = labels[*label];
            }
            clusters = trial;
            cmi_curr = cmi_trial;
            mi_rem_curr = mi_rem_trial;
            n_active -= 1;
        }

        let embedding = z_ids.iter().map(|&z| z_to_c[z] as i64).collect();
        let relative_cmi_loss = if cmi_full > 1e-12 {
            relative_change(cmi_full, cmi_curr)
        } else if cmi_curr > 1e-12 {
            // Coarsening the conditioning set can introduce an association.
            f64::INFINITY
        } else {
            0.0
        };

        AcibResult {
            embedding,
            k_realized: n_active,
            n_unique_remainder: n_z,
            cmi_full,
            cmi_embedded: cmi_curr,
            relative_cmi_loss,
            mi_rem_full,
            mi_rem_embedded: mi_rem_curr,
        }
    }
}

/// Build an exact empirical `DiscreteDist` (in bits) over `(source, embedding, target)`.
fn empirical_3var_dist(s: &[i64], e: &[i64], y: &[i64]) -> DiscreteDist {
    let n = s.len();
    let n_f = n as f64;
    let mut counts: FxHashMap<[i64; 3], u64> = FxHashMap::default();
    for t in 0..n {
        *counts.entry([s[t], e[t], y[t]]).or_insert(0) += 1;
    }
    let mut pairs: Vec<(Vec<i64>, f64)> = counts
        .into_iter()
        .map(|(k, c)| (k.to_vec(), (c as f64) / n_f))
        .collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    DiscreteDist::from_pairs(pairs)
}

/// Compute two-source PID `(redundant, unique_source, unique_remainder, synergistic, total_mi)`
/// in bits for `(S=0, E=1; Y=2)` using any supported redundancy measure.
fn two_source_pid_bits(
    dist: &DiscreteDist,
    redundancy: &str,
) -> Result<(f64, f64, f64, f64, f64), String> {
    let (_, i_sy) = discrete::mutual_information(&[0], &[2], dist);
    let (_, i_ey) = discrete::mutual_information(&[1], &[2], dist);
    let (_, i_sey) = discrete::mutual_information(&[0, 1], &[2], dist);

    match redundancy {
        "mmi" | "immi" => {
            let red = i_sy.min(i_ey);
            let strong = i_sy.max(i_ey);
            let unq_s = (i_sy - red).max(0.0);
            let unq_e = (i_ey - red).max(0.0);
            let syn = (i_sey - strong).max(0.0);
            Ok((red, unq_s, unq_e, syn, i_sey))
        }
        "irr" | "rescaled" => {
            // Goodwell & Kumar (2017) rescaled redundancy I_rr
            let ms = discrete::get_marginal_distribution(&[0], dist);
            let me = discrete::get_marginal_distribution(&[1], dist);
            let (_, h_s) = discrete::shannon_entropy(&ms);
            let (_, h_e) = discrete::shannon_entropy(&me);
            let (_, i_se) = discrete::mutual_information(&[0], &[1], dist);
            let weak = i_sy.min(i_ey);
            let strong = i_sy.max(i_ey);
            let cmi_weak = (i_sey - strong).max(0.0);
            let i_min_bound = (weak - cmi_weak).max(0.0);
            let i_max_bound = weak;
            let denom = h_s.min(h_e);
            let is_norm = if denom > 1e-15 {
                (i_se / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let red = i_min_bound + is_norm * (i_max_bound - i_min_bound);
            let unq_s = (i_sy - red).max(0.0);
            let unq_e = (i_ey - red).max(0.0);
            let syn = (cmi_weak - (weak - red)).max(0.0);
            Ok((red, unq_s, unq_e, syn, i_sey))
        }
        "imin" | "wb" | "williams_beer" | "ipm" | "isx" => {
            let rf = match redundancy {
                "imin" | "wb" | "williams_beer" => "imin",
                other => other,
            };
            let (_, avg_vec) =
                discrete::partial_information_decomposition(&[0, 1], &[2], dist, rf)?;
            let mut red = 0.0;
            let mut unq_s = 0.0;
            let mut unq_e = 0.0;
            let mut syn = 0.0;
            for (atom, val) in avg_vec {
                if atom == vec![vec![0], vec![1]] {
                    red = val;
                } else if atom == vec![vec![0]] {
                    unq_s = val;
                } else if atom == vec![vec![1]] {
                    unq_e = val;
                } else if atom == vec![vec![0, 1]] {
                    syn = val;
                }
            }
            Ok((red, unq_s, unq_e, syn, i_sey))
        }
        "idep" => {
            let res = discrete::idep_partial_information_decomposition(&[0], &[1], &[2], dist)?;
            Ok((res.red, res.unq0, res.unq1, res.syn, i_sey))
        }
        _ => Err(format!(
            "Unknown ePID redundancy measure '{}'. Supported: 'mmi', 'imin', 'irr', 'ipm', 'isx', 'idep'.",
            redundancy
        )),
    }
}

/// Compute plug-in discrete mutual information $I(X; Y)$ (in bits) between two 1D slices.
fn mi_1d_bits(x: &[i64], y: &[i64]) -> f64 {
    let mut cx: FxHashMap<i64, usize> = FxHashMap::default();
    let mut cy: FxHashMap<i64, usize> = FxHashMap::default();
    let mut cxy: FxHashMap<(i64, i64), usize> = FxHashMap::default();
    for i in 0..x.len() {
        *cx.entry(x[i]).or_insert(0) += 1;
        *cy.entry(y[i]).or_insert(0) += 1;
        *cxy.entry((x[i], y[i])).or_insert(0) += 1;
    }
    crate::core_math::count_mi_bits(
        x.len(),
        cxy.into_iter().map(|((a, b), c)| (c, cx[&a], cy[&b])),
    )
}

/// Compute Shannon entropy $H(X)$ in bits of a 1D discrete vector.
fn entropy_1d_bits(x: &[i64]) -> f64 {
    let n = x.len() as f64;
    let mut cx: FxHashMap<i64, u64> = FxHashMap::default();
    for &v in x {
        *cx.entry(v).or_insert(0) += 1;
    }
    let mut counts: Vec<u64> = cx.into_values().collect();
    counts.sort_unstable();
    counts
        .into_iter()
        .map(|count| {
            let p = count as f64 / n;
            -p * p.log2()
        })
        .sum()
}

/// Embedding-based Partial Information Decomposition (ePID) for a single ordered pair
/// `(source_idx -> target_idx)` of a discrete dataset `data` of shape `(n_vars, n_samples)`.
///
/// Follows Hourican, Dignum, Quax & Roy (2026, arXiv:2609.13203):
/// 1. Selects the remainder variables `Z_{i -> k}` (either all other variables, explicit
///    `remainder_idxs`, or a library option to rank variables by marginal MI with `target`).
/// 2. Compresses `Z_{i -> k}` into a discrete embedding `E_{i -> k}` via ACIB.
/// 3. Optionally caps each of `(source, embedding, target)` to `max_cardinality` categories.
/// 4. Computes two-source PID on `(source, E_{i -> k}; target)` and target-entropy-normalized
///    effect sizes `nCMI` and atom shares.
#[allow(clippy::too_many_arguments)]
pub fn epid_pair(
    data: &ArrayView2<i64>,
    source_idx: usize,
    target_idx: usize,
    remainder_idxs: Option<&[usize]>,
    max_remainder_vars: Option<usize>,
    redundancy: &str,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    max_cardinality: Option<usize>,
) -> Result<EpidPairResult, String> {
    let (n_vars, n_samples) = data.dim();
    if source_idx >= n_vars || target_idx >= n_vars {
        return Err("source_idx or target_idx out of bounds.".into());
    }
    if source_idx == target_idx {
        return Err("source_idx and target_idx must be distinct.".into());
    }
    if n_vars < 3 && remainder_idxs.is_none() {
        return Err(
            "ePID requires at least 3 variables (source, target, and >=1 remainder).".into(),
        );
    }

    let source_vec: Vec<i64> = (0..n_samples).map(|t| data[[source_idx, t]]).collect();
    let target_vec: Vec<i64> = (0..n_samples).map(|t| data[[target_idx, t]]).collect();

    let mut rem_idxs: Vec<usize> = match remainder_idxs {
        Some(r) => {
            let mut selected = vec![false; n_vars];
            for &idx in r {
                if idx >= n_vars || idx == source_idx || idx == target_idx || selected[idx] {
                    return Err("remainder_idxs must be distinct valid variable indices excluding source_idx and target_idx.".into());
                }
                selected[idx] = true;
            }
            r.to_vec()
        }
        None => (0..n_vars)
            .filter(|&v| v != source_idx && v != target_idx)
            .collect(),
    };
    if rem_idxs.is_empty() {
        return Err("Remainder variable set is empty.".into());
    }

    // Optional context cap changes the conditioning set for both CMI and embedding.
    if let Some(cap) = max_remainder_vars {
        if cap == 0 {
            return Err("max_remainder_vars must be positive.".into());
        }
        if rem_idxs.len() > cap {
            let mut scored: Vec<(usize, f64)> = rem_idxs
                .iter()
                .map(|&v| {
                    let col: Vec<i64> = (0..n_samples).map(|t| data[[v, t]]).collect();
                    (v, mi_1d_bits(&col, &target_vec))
                })
                .collect();
            scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            // Resolve ties after sorting. Approximate equality is not a
            // transitive comparator, so compare to the leader of each run.
            let mut first = 0;
            while first < scored.len() {
                let mut end = first + 1;
                while end < scored.len() && compare_costs(scored[first].1, scored[end].1).is_eq() {
                    end += 1;
                }
                scored[first..end].sort_unstable_by_key(|v| v.0);
                first = end;
            }
            rem_idxs = scored.into_iter().take(cap).map(|(v, _)| v).collect();
            rem_idxs.sort_unstable();
        }
    }

    let mut rem_mat = Array2::<i64>::zeros((rem_idxs.len(), n_samples));
    for (ri, &v) in rem_idxs.iter().enumerate() {
        for t in 0..n_samples {
            rem_mat[[ri, t]] = data[[v, t]];
        }
    }

    let acib = acib_embedding(
        &source_vec,
        &target_vec,
        &rem_mat.view(),
        k_max,
        k_min,
        alpha,
        loss_tol,
        max_iter,
    )?;

    let (s_pid, e_pid, y_pid) = match max_cardinality {
        Some(cap) => (
            cap_cardinality(&source_vec, cap),
            cap_cardinality(&acib.embedding, cap),
            cap_cardinality(&target_vec, cap),
        ),
        None => (
            source_vec.clone(),
            acib.embedding.clone(),
            target_vec.clone(),
        ),
    };

    let dist = empirical_3var_dist(&s_pid, &e_pid, &y_pid);
    let (red, unq_s, unq_e, syn, total_mi) = two_source_pid_bits(&dist, redundancy)?;

    let h_y = entropy_1d_bits(&y_pid);
    let h_y_raw = if y_pid == target_vec {
        h_y
    } else {
        entropy_1d_bits(&target_vec)
    };
    let ncmi = if h_y_raw > 1e-15 {
        acib.cmi_full / h_y_raw
    } else {
        0.0
    };

    Ok(EpidPairResult {
        source_idx,
        target_idx,
        redundant: red,
        unique_source: unq_s,
        unique_remainder: unq_e,
        synergistic: syn,
        total_mi,
        target_entropy: h_y,
        share_redundant: if h_y > 1e-15 { red / h_y } else { 0.0 },
        share_unique_source: if h_y > 1e-15 { unq_s / h_y } else { 0.0 },
        share_unique_remainder: if h_y > 1e-15 { unq_e / h_y } else { 0.0 },
        share_synergistic: if h_y > 1e-15 { syn / h_y } else { 0.0 },
        cmi: acib.cmi_full,
        ncmi,
        cmi_embedded: acib.cmi_embedded,
        relative_cmi_loss: acib.relative_cmi_loss,
        k_realized: acib.k_realized,
        embedding: acib.embedding,
    })
}

/// Run ePID across all `p * (p - 1)` ordered `(source -> target)` pairs in parallel using Rayon.
#[allow(clippy::too_many_arguments)]
pub fn epid_network(
    data: &ArrayView2<i64>,
    max_remainder_vars: Option<usize>,
    redundancy: &str,
    k_max: usize,
    k_min: usize,
    alpha: f64,
    loss_tol: f64,
    max_iter: usize,
    max_cardinality: Option<usize>,
) -> Result<EpidNetworkResult, String> {
    let (p, _n_samples) = data.dim();
    if p < 3 {
        return Err("epid_network requires at least 3 variables.".into());
    }
    let mut pairs = Vec::with_capacity(p * (p - 1));
    for i in 0..p {
        for k in 0..p {
            if i != k {
                pairs.push((i, k));
            }
        }
    }

    let results: Result<Vec<EpidPairResult>, String> = pairs
        .into_par_iter()
        .map(|(i, k)| {
            let mut pair = epid_pair(
                data,
                i,
                k,
                None,
                max_remainder_vars,
                redundancy,
                k_max,
                k_min,
                alpha,
                loss_tol,
                max_iter,
                max_cardinality,
            )?;
            // Only scalar summaries enter the network matrices. Release
            // each sample-sized embedding as soon as its pair is complete.
            pair.embedding = Vec::new();
            Ok(pair)
        })
        .collect();
    let results = results?;

    let mut redundant = Array2::<f64>::zeros((p, p));
    let mut unique_source = Array2::<f64>::zeros((p, p));
    let mut unique_remainder = Array2::<f64>::zeros((p, p));
    let mut synergistic = Array2::<f64>::zeros((p, p));
    let mut total_mi = Array2::<f64>::zeros((p, p));
    let mut share_redundant = Array2::<f64>::zeros((p, p));
    let mut share_unique_source = Array2::<f64>::zeros((p, p));
    let mut share_unique_remainder = Array2::<f64>::zeros((p, p));
    let mut share_synergistic = Array2::<f64>::zeros((p, p));
    let mut cmi = Array2::<f64>::zeros((p, p));
    let mut ncmi = Array2::<f64>::zeros((p, p));
    let mut k_realized = Array2::<i64>::zeros((p, p));

    for r in results {
        let i = r.source_idx;
        let k = r.target_idx;
        redundant[[i, k]] = r.redundant;
        unique_source[[i, k]] = r.unique_source;
        unique_remainder[[i, k]] = r.unique_remainder;
        synergistic[[i, k]] = r.synergistic;
        total_mi[[i, k]] = r.total_mi;
        share_redundant[[i, k]] = r.share_redundant;
        share_unique_source[[i, k]] = r.share_unique_source;
        share_unique_remainder[[i, k]] = r.share_unique_remainder;
        share_synergistic[[i, k]] = r.share_synergistic;
        cmi[[i, k]] = r.cmi;
        ncmi[[i, k]] = r.ncmi;
        k_realized[[i, k]] = r.k_realized as i64;
    }

    Ok(EpidNetworkResult {
        redundant,
        unique_source,
        unique_remainder,
        synergistic,
        total_mi,
        share_redundant,
        share_unique_source,
        share_unique_remainder,
        share_synergistic,
        cmi,
        ncmi,
        k_realized,
    })
}

/// Conservative antichain amalgamation rule (Hourican et al. 2026, Appendix B.6):
/// maps any multivariate PID lattice atoms into 4 focal-vs-remainder atoms
/// `(unique_source, unique_remainder, redundant, synergistic)`.
pub fn amalgamate_multivariate_pid(
    atoms: &HashMap<Vec<Vec<usize>>, f64>,
    focal_idx: usize,
) -> (f64, f64, f64, f64) {
    let mut unq_a = 0.0;
    let mut unq_b = 0.0;
    let mut red = 0.0;
    let mut syn = 0.0;

    for (antichain, &val) in atoms {
        let mut has_a = false;
        let mut has_b = false;
        for subset in antichain {
            let contains_focal = subset.contains(&focal_idx);
            let contains_other = subset.iter().any(|&v| v != focal_idx);
            if contains_focal && !contains_other {
                has_a = true;
            } else if !contains_focal && contains_other {
                has_b = true;
            }
        }
        match (has_a, has_b) {
            (true, false) => unq_a += val,
            (false, true) => unq_b += val,
            (true, true) => red += val,
            (false, false) => syn += val,
        }
    }
    (unq_a, unq_b, red, syn)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn dense_and_sparse_bottlenecks_agree() {
        let mut rng = ChaCha8Rng::seed_from_u64(724);
        for i in 0..96 {
            let (nz, ns, ny) = (
                rng.random_range(5..24),
                rng.random_range(1..15),
                rng.random_range(2..51),
            );
            let n = rng.random_range(30..220);
            let alpha = [0.0, 0.01, 0.5, 2.0, 1e5, 1e-8][i % 6];
            let data: Vec<_> = (0..n)
                .map(|j| {
                    (
                        if j < nz { j } else { rng.random_range(0..nz) },
                        rng.random_range(0..ns),
                        rng.random_range(0..ny),
                    )
                })
                .collect();
            let z: Vec<_> = data.iter().map(|t| t.0).collect();
            let dense = Dense::new((nz, ns, ny), alpha, data.iter().copied());
            let sparse = Sparse::new((nz, ns, ny), alpha, data.iter().copied());
            let close = |x: f64, y: f64| {
                assert!(x == y || (x - y).abs() < 1e-12, "trial {i}: {x} vs {y}");
            };
            for a in 0..nz {
                for b in 0..nz {
                    for phase in [None, Some(n as f64)] {
                        close(dense.distance(a, b, phase), sparse.distance(a, b, phase));
                    }
                    close(
                        dense.assignment_cost(a, &dense, b, f64::INFINITY),
                        sparse.assignment_cost(a, &sparse, b, f64::INFINITY),
                    );
                }
            }
            let policy = Clustering {
                k_min: 2,
                k_max: 6,
                loss_tol: [0., 0.1, 1., 1.5][(i / 6) % 4],
                max_iter: 5,
            };
            let a = policy.run(dense, &z, nz);
            let b = policy.run(sparse, &z, nz);
            close(a.cmi_full, b.cmi_full);
            close(a.mi_rem_full, b.mi_rem_full);
            assert_eq!(
                a.embedding, b.embedding,
                "inconsistent assignment on trial {i}"
            );
            close(a.cmi_embedded, b.cmi_embedded);
            close(a.mi_rem_embedded, b.mi_rem_embedded);
        }
    }

    #[test]
    fn cached_kl_preserves_zero_mass_and_missing_support() {
        let p = [0.25_f64, 0.0, 0.75];
        let q = [0.5_f64, 0.0, 0.5];
        let d = profiles::kl_bits(&p, &q, &p.map(f64::ln), &q.map(f64::ln));
        let expected = 0.75 * 1.5_f64.log2() - 0.25;
        assert!((d - expected).abs() < 1e-15);
        let missing = [1.0_f64, 0.0, 0.0];
        assert_eq!(
            profiles::kl_bits(&p, &missing, &p.map(f64::ln), &missing.map(f64::ln)),
            f64::INFINITY
        );
    }

    #[test]
    fn joint_ids_keep_lexicographic_order_with_duplicate_columns() {
        let z = ndarray::array![[5, -2, 5, 5, -2], [1, 9, -1, 1, 9]];
        assert_eq!(remap_joint_columns(&z.view()), (vec![2, 0, 1, 2, 0], 3));
    }

    #[test]
    fn test_epid_xor_and_redundant_copy() {
        // 4 binary variables: X0, X1 independent uniform, X2 = X0 ^ X1 (synergistic), X3 = X1 (redundant copy)
        // Target = X2, focal = X0, remainder = {X1, X3}:
        // ACIB should compress {X1, X3} cleanly into 2 states (since X3 == X1) and recover
        // pure synergy = 1.0 bit, zero redundancy, zero unique!
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let n = 8_000;
        let mut data = Array2::<i64>::zeros((4, n));
        for t in 0..n {
            let x0 = rng.random_range(0..=1i64);
            let x1 = rng.random_range(0..=1i64);
            data[[0, t]] = x0;
            data[[1, t]] = x1;
            data[[2, t]] = x0 ^ x1;
            data[[3, t]] = x1;
        }
        let res = epid_pair(
            &data.view(),
            0,
            2,
            None,
            None,
            "mmi",
            12,
            2,
            0.5,
            0.05,
            40,
            Some(5),
        )
        .unwrap();
        assert_eq!(res.k_realized, 2);
        assert!(res.synergistic > 0.98, "syn={}", res.synergistic);
        assert!(res.redundant < 0.02, "red={}", res.redundant);
        assert!(res.unique_source < 0.02, "unq_s={}", res.unique_source);
        assert!(
            res.unique_remainder < 0.02,
            "unq_e={}",
            res.unique_remainder
        );
        assert!(res.relative_cmi_loss < 1e-6);
    }

    #[test]
    fn test_epid_pure_redundancy_fallback() {
        // X0 = X1 = X2 = X3 = Y (all identical fair bits) -> CMI = 0, MI = 1 bit, pure redundancy!
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let n = 4_000;
        let mut data = Array2::<i64>::zeros((4, n));
        for t in 0..n {
            let b = rng.random_range(0..=1i64);
            for v in 0..4 {
                data[[v, t]] = b;
            }
        }
        let res = epid_pair(
            &data.view(),
            0,
            3,
            None,
            None,
            "mmi",
            12,
            2,
            0.5,
            0.05,
            40,
            Some(5),
        )
        .unwrap();
        assert!(res.redundant > 0.98, "red={}", res.redundant);
        assert!(res.synergistic.abs() < 0.02);
        assert!(res.unique_source.abs() < 0.02);
        assert!(res.unique_remainder.abs() < 0.02);
    }
}
