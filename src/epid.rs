//! Embedding-based Partial Information Decomposition (ePID) via the
//! Agglomerative Conditional Information Bottleneck (ACIB).
//!
//! Reference:
//! - Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026).
//!   *Scalable partial information decomposition for symptom networks via
//!   supervised embeddings*. arXiv:2609.13203.
//! - Gondek, D., & Hofmann, T. (2003). Conditional information bottleneck clustering.
//! - Slonim, N., & Tishby, N. (1999). Agglomerative information bottleneck.

use crate::discrete::{self, DiscreteDist};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::HashMap;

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

/// Weighted Jensen-Shannon divergence (in bits) between two discrete distributions `p` and `q`
/// with weights `w1, w2` summing to 1.
#[inline]
fn weighted_js_bits(p: &[f64], q: &[f64], w1: f64, w2: f64) -> f64 {
    let mut js = 0.0;
    for i in 0..p.len() {
        let pi = p[i];
        let qi = q[i];
        let m = w1 * pi + w2 * qi;
        if m > 0.0 {
            if pi > 0.0 {
                js += w1 * pi * (pi / m).log2();
            }
            if qi > 0.0 {
                js += w2 * qi * (qi / m).log2();
            }
        }
    }
    js.max(0.0)
}

/// KL divergence $D_{\text{KL}}(p \| q)$ in bits.
#[inline]
fn kl_bits(p: &[f64], log_p: &[f64], log_q: &[f64]) -> f64 {
    let mut kl = 0.0;
    for i in 0..p.len() {
        let pi = p[i];
        if pi > 0.0 {
            // With zero smoothing a missing target gives infinite divergence.
            kl += pi * (log_p[i] - log_q[i]);
        }
    }
    kl.max(0.0)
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

/// Compute plug-in conditional mutual information $I(X; Y \mid C)$ and mutual information
/// $I(C; Y)$ (both in bits) directly from a cluster count tensor of shape `(n_clusters, n_s, n_y)`.
fn cmi_and_mi_from_counts(
    counts: &[u64],
    active: &[bool],
    n_s: usize,
    n_y: usize,
    n_total: f64,
) -> (f64, f64) {
    let stride_c = n_s * n_y;
    let n_c = active.len();

    let mut ny_tot = vec![0u64; n_y];
    let mut cmi = 0.0;
    let mut h_y_given_c = 0.0;

    let mut ncs = vec![0u64; n_s];
    let mut ncy = vec![0u64; n_y];
    for c in 0..n_c {
        if !active[c] {
            continue;
        }
        let base = c * stride_c;
        let mut nc = 0u64;
        ncs.fill(0);
        ncy.fill(0);
        for s in 0..n_s {
            let row = base + s * n_y;
            for y in 0..n_y {
                let cnt = counts[row + y];
                if cnt > 0 {
                    nc += cnt;
                    ncs[s] += cnt;
                    ncy[y] += cnt;
                    ny_tot[y] += cnt;
                }
            }
        }
        if nc == 0 {
            continue;
        }
        let nc_f = nc as f64;
        let pc = nc_f / n_total;

        // H(Y | C = c)
        let mut hyc = 0.0;
        for y in 0..n_y {
            if ncy[y] > 0 {
                let py = (ncy[y] as f64) / nc_f;
                hyc -= py * py.log2();
            }
        }
        h_y_given_c += pc * hyc;

        // I(S; Y | C = c) = sum_{s,y} p(s,y|c) log2( p(s,y|c) / (p(s|c) p(y|c)) )
        let mut ic = 0.0;
        for s in 0..n_s {
            if ncs[s] == 0 {
                continue;
            }
            let row = base + s * n_y;
            let ps_c = (ncs[s] as f64) / nc_f;
            for y in 0..n_y {
                let cnt = counts[row + y];
                if cnt > 0 {
                    let psy_c = (cnt as f64) / nc_f;
                    let py_c = (ncy[y] as f64) / nc_f;
                    ic += psy_c * (psy_c / (ps_c * py_c)).log2();
                }
            }
        }
        cmi += pc * ic;
    }

    let mut h_y = 0.0;
    for y in 0..n_y {
        if ny_tot[y] > 0 {
            let py = (ny_tot[y] as f64) / n_total;
            h_y -= py * py.log2();
        }
    }
    let mi_cy = (h_y - h_y_given_c).max(0.0);
    (cmi.max(0.0), mi_cy)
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

    let stride = n_s * n_y;
    let mut z_counts = vec![0u64; n_z * stride];
    let mut z_ns = vec![0u64; n_z * n_s];
    let mut z_tot = vec![0u64; n_z];

    for t in 0..n_samples {
        let z = z_ids[t];
        let s = s_ids[t];
        let y = y_ids[t];
        z_counts[z * stride + s * n_y + y] += 1;
        z_ns[z * n_s + s] += 1;
        z_tot[z] += 1;
    }

    let n_total = n_samples as f64;
    let all_z_active = vec![true; n_z];
    let (cmi_full, mi_rem_full) = cmi_and_mi_from_counts(&z_counts, &all_z_active, n_s, n_y, n_total);

    // If the remainder already has <= k_min unique joint states, return it directly.
    if n_z <= k_min {
        let embedding: Vec<i64> = z_ids.iter().map(|&z| z as i64).collect();
        return Ok(AcibResult {
            embedding,
            k_realized: n_z,
            n_unique_remainder: n_z,
            cmi_full,
            cmi_embedded: cmi_full,
            relative_cmi_loss: 0.0,
            mi_rem_full,
            mi_rem_embedded: mi_rem_full,
        });
    }

    // Precompute smoothed conditional target distributions q_z(y | s) and source weights w_z(s)
    let mut q_z = vec![0.0f64; n_z * stride];
    let mut w_z = vec![0.0f64; n_z * n_s];
    for z in 0..n_z {
        let zt = z_tot[z] as f64;
        for s in 0..n_s {
            let nzs = z_ns[z * n_s + s];
            w_z[z * n_s + s] = nzs as f64 / zt;
            let base = z * stride + s * n_y;
            for y in 0..n_y {
                q_z[base + y] = conditional_probability(z_counts[base + y], nzs, n_y, alpha);
            }
        }
    }

    // Conditional JS distance between two remainder states (for deterministic farthest-first seeding)
    let state_cond_js = |z1: usize, z2: usize| -> f64 {
        let mut d = 0.0;
        for s in 0..n_s {
            let w1 = w_z[z1 * n_s + s];
            let w2 = w_z[z2 * n_s + s];
            let ws = 0.5 * (w1 + w2);
            if ws > 0.0 {
                let p1 = &q_z[z1 * stride + s * n_y..z1 * stride + (s + 1) * n_y];
                let p2 = &q_z[z2 * stride + s * n_y..z2 * stride + (s + 1) * n_y];
                d += ws * weighted_js_bits(p1, p2, 0.5, 0.5);
            }
        }
        d
    };

    // =========================================================================
    // Phase 1: k-CIB initialization & conditional-KL refinement (if n_z > k_max)
    // =========================================================================
    let mut z_to_c: Vec<usize> = vec![0; n_z];
    let k_curr = n_z.min(k_max);

    if n_z > k_max {
        // Deterministic farthest-first seeding starting from the most frequent remainder state
        let mut seeds = Vec::with_capacity(k_max);
        let first_seed = (0..n_z)
            .max_by(|&a, &b| z_tot[a].cmp(&z_tot[b]).then_with(|| b.cmp(&a)))
            .unwrap_or(0);
        seeds.push(first_seed);

        let mut min_dist = vec![f64::INFINITY; n_z];
        for z in 0..n_z {
            min_dist[z] = state_cond_js(z, first_seed);
        }
        min_dist[first_seed] = -1.0;

        for _ in 1..k_max {
            let next_seed = (0..n_z)
                .max_by(|&a, &b| {
                    min_dist[a]
                        .partial_cmp(&min_dist[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| z_tot[a].cmp(&z_tot[b]))
                })
                .unwrap();
            seeds.push(next_seed);
            min_dist[next_seed] = -1.0;
            for z in 0..n_z {
                if min_dist[z] >= 0.0 {
                    let d = state_cond_js(z, next_seed);
                    if d < min_dist[z] {
                        min_dist[z] = d;
                    }
                }
            }
        }

        // Each state is compared with every prototype on every iteration.
        // Cache the logarithms while preserving the original per-cell
        // subtraction, summation order and treatment of zero probabilities.
        let log_q_z: Vec<_> = q_z.iter().map(|p| p.log2()).collect();
        let mut log_q_c = Vec::with_capacity(k_curr * stride);
        for &seed in &seeds {
            log_q_c.extend_from_slice(&log_q_z[seed * stride..(seed + 1) * stride]);
        }
        let assignment_cost = |z: usize, log_c: &[f64], best: f64| {
            let mut cost = 0.0;
            for s in 0..n_s {
                let w = w_z[z * n_s + s];
                if w > 0.0 {
                    let i = z * stride + s * n_y;
                    let j = s * n_y;
                    cost += w * kl_bits(
                        &q_z[i..i + n_y],
                        &log_q_z[i..i + n_y],
                        &log_c[j..j + n_y],
                    );
                    // Each weighted KL term is nonnegative. Ties keep the incumbent.
                    if cost >= best {
                        break;
                    }
                }
            }
            cost
        };

        // Initial assignment
        for (z, cluster) in z_to_c.iter_mut().enumerate() {
            let mut best_c = 0;
            let mut best_cost = f64::INFINITY;
            for (c, log_c) in log_q_c.chunks_exact(stride).enumerate() {
                let cost = assignment_cost(z, log_c, best_cost);
                if cost < best_cost {
                    best_cost = cost;
                    best_c = c;
                }
            }
            *cluster = best_c;
        }

        // A seed has zero distance to its own prototype. Keep that assignment
        // on ties, otherwise even K distinct seeds can collapse to one label.
        for (c, &seed_z) in seeds.iter().enumerate() {
            z_to_c[seed_z] = c;
        }

        // Alternating conditional-KL assignment and prototype updates
        let mut c_counts_tmp = vec![0u64; k_curr * stride];
        let mut c_ns_tmp = vec![0u64; k_curr * n_s];
        let mut members = vec![0usize; k_curr];

        for _iter in 0..max_iter {
            c_counts_tmp.fill(0);
            c_ns_tmp.fill(0);
            members.fill(0);

            for z in 0..n_z {
                let c = z_to_c[z];
                members[c] += 1;
                for idx in 0..stride {
                    c_counts_tmp[c * stride + idx] += z_counts[z * stride + idx];
                }
                for s in 0..n_s {
                    c_ns_tmp[c * n_s + s] += z_ns[z * n_s + s];
                }
            }

            // Each cluster contains at least one joint remainder state.
            for c in 0..k_curr {
                for s in 0..n_s {
                    let total = c_ns_tmp[c * n_s + s];
                    let base = c * stride + s * n_y;
                    for y in 0..n_y {
                        log_q_c[base + y] =
                            conditional_probability(c_counts_tmp[base + y], total, n_y, alpha).log2();
                    }
                }
            }

            // Reassign states to lowest conditional-KL cluster
            let mut changed = false;
            for (z, cluster) in z_to_c.iter_mut().enumerate() {
                let current = *cluster;
                // Cardinality reduction belongs to the loss-checked merge phase.
                if members[current] == 1 {
                    continue;
                }
                let mut best_c = current;
                let mut best_cost = f64::INFINITY;
                for c in std::iter::once(current).chain((0..k_curr).filter(|&c| c != current)) {
                    let log_c = &log_q_c[c * stride..(c + 1) * stride];
                    let cost = assignment_cost(z, log_c, best_cost);
                    if cost + 1e-14 < best_cost {
                        best_cost = cost;
                        best_c = c;
                    }
                }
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
    let mut c_counts = vec![0u64; k_curr * stride];
    let mut c_ns = vec![0u64; k_curr * n_s];
    let mut c_active = vec![true; k_curr];
    for z in 0..n_z {
        let c = z_to_c[z];
        for idx in 0..stride {
            c_counts[c * stride + idx] += z_counts[z * stride + idx];
        }
        for s in 0..n_s {
            c_ns[c * n_s + s] += z_ns[z * n_s + s];
        }
    }

    let build_cluster_q = |c: usize, c_counts: &[u64], c_ns: &[u64]| -> Vec<f64> {
        let mut q = vec![0.0f64; stride];
        for s in 0..n_s {
            let total = c_ns[c * n_s + s];
            let base = c * stride + s * n_y;
            for y in 0..n_y {
                q[s * n_y + y] = conditional_probability(c_counts[base + y], total, n_y, alpha);
            }
        }
        q
    };

    let mut q_clusters: Vec<Vec<f64>> = (0..k_curr)
        .map(|c| build_cluster_q(c, &c_counts, &c_ns))
        .collect();

    // =========================================================================
    // Phase 2: Greedy agglomerative merging preserving CMI within `loss_tol`
    // =========================================================================
    let (mut cmi_curr, mut mi_rem_curr) =
        cmi_and_mi_from_counts(&c_counts, &c_active, n_s, n_y, n_total);
    let mut n_active = k_curr;

    while n_active > k_min {
        // Identify pair (a, b) with smallest weighted conditional JS divergence merge loss
        let active_ids: Vec<usize> = (0..k_curr).filter(|&c| c_active[c]).collect();
        let mut best_pair = (active_ids[0], active_ids[1]);
        let mut best_cost = f64::INFINITY;

        for ia in 0..active_ids.len() {
            let a = active_ids[ia];
            for ib in (ia + 1)..active_ids.len() {
                let b = active_ids[ib];
                let mut cost = 0.0;
                for s in 0..n_s {
                    let na = c_ns[a * n_s + s] as f64;
                    let nb = c_ns[b * n_s + s] as f64;
                    let nab = na + nb;
                    if nab > 0.0 {
                        let w1 = na / nab;
                        let w2 = nb / nab;
                        let pa = &q_clusters[a][s * n_y..(s + 1) * n_y];
                        let pb = &q_clusters[b][s * n_y..(s + 1) * n_y];
                        cost += (nab / n_total) * weighted_js_bits(pa, pb, w1, w2);
                    }
                }
                if cost < best_cost {
                    best_cost = cost;
                    best_pair = (a, b);
                }
            }
        }

        let (a, b) = best_pair;
        // Tentatively merge b into a to check exact relative information loss
        let mut trial_counts = c_counts.clone();
        let mut trial_active = c_active.clone();
        for idx in 0..stride {
            trial_counts[a * stride + idx] += trial_counts[b * stride + idx];
        }
        trial_active[b] = false;

        let (cmi_trial, mi_rem_trial) =
            cmi_and_mi_from_counts(&trial_counts, &trial_active, n_s, n_y, n_total);

        let rel_loss = if cmi_full > 1e-12 {
            (cmi_full - cmi_trial).abs() / cmi_full
        } else if mi_rem_full > 1e-12 {
            // Local convention motivated by Appendix C when the B.1 denominator vanishes.
            (mi_rem_full - mi_rem_trial).abs() / mi_rem_full
        } else {
            0.0
        };

        if rel_loss <= loss_tol {
            // Accept merge
            c_counts = trial_counts;
            c_active = trial_active;
            for s in 0..n_s {
                c_ns[a * n_s + s] += c_ns[b * n_s + s];
            }
            q_clusters[a] = build_cluster_q(a, &c_counts, &c_ns);
            for z in 0..n_z {
                if z_to_c[z] == b {
                    z_to_c[z] = a;
                }
            }
            cmi_curr = cmi_trial;
            mi_rem_curr = mi_rem_trial;
            n_active -= 1;
        } else {
            break;
        }
    }

    // Relabel surviving active clusters cleanly to 0..n_active
    let mut final_id: Vec<Option<i64>> = vec![None; k_curr];
    let mut counter = 0i64;
    for c in 0..k_curr {
        if c_active[c] {
            final_id[c] = Some(counter);
            counter += 1;
        }
    }
    let embedding: Vec<i64> = z_ids
        .iter()
        .map(|&z| final_id[z_to_c[z]].unwrap())
        .collect();

    let relative_cmi_loss = if cmi_full > 1e-12 {
        (cmi_full - cmi_curr).abs() / cmi_full
    } else if cmi_curr > 1e-12 {
        // Coarsening the conditioning set can introduce an association.
        f64::INFINITY
    } else {
        0.0
    };

    Ok(AcibResult {
        embedding,
        k_realized: n_active,
        n_unique_remainder: n_z,
        cmi_full,
        cmi_embedded: cmi_curr,
        relative_cmi_loss,
        mi_rem_full,
        mi_rem_embedded: mi_rem_curr,
    })
}

/// Build an exact empirical `DiscreteDist` (in bits) over `(source, embedding, target)`.
fn empirical_3var_dist(s: &[i64], e: &[i64], y: &[i64]) -> DiscreteDist {
    let n = s.len();
    let inv_n = 1.0 / (n as f64);
    let mut counts: FxHashMap<[i64; 3], u64> = FxHashMap::default();
    for t in 0..n {
        *counts.entry([s[t], e[t], y[t]]).or_insert(0) += 1;
    }
    let mut pairs: Vec<(Vec<i64>, f64)> = counts
        .into_iter()
        .map(|(k, c)| (k.to_vec(), (c as f64) * inv_n))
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
            let unq_s = (i_sy - red).max(0.0);
            let unq_e = (i_ey - red).max(0.0);
            let syn = i_sey - i_sy - i_ey + red;
            Ok((red, unq_s, unq_e, syn, i_sey))
        }
        "irr" | "rescaled" => {
            // Goodwell & Kumar (2017) rescaled redundancy I_rr
            let ms = discrete::get_marginal_distribution(&[0], dist);
            let me = discrete::get_marginal_distribution(&[1], dist);
            let (_, h_s) = discrete::shannon_entropy(&ms);
            let (_, h_e) = discrete::shannon_entropy(&me);
            let (_, i_se) = discrete::mutual_information(&[0], &[1], dist);
            let i_min_bound = (i_sy + i_ey - i_sey).max(0.0);
            let i_max_bound = i_sy.min(i_ey);
            let denom = h_s.min(h_e);
            let is_norm = if denom > 1e-15 {
                (i_se / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let red = i_min_bound + is_norm * (i_max_bound - i_min_bound);
            let unq_s = (i_sy - red).max(0.0);
            let unq_e = (i_ey - red).max(0.0);
            let syn = i_sey - i_sy - i_ey + red;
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
    let n = x.len() as f64;
    let mut cx: FxHashMap<i64, u64> = FxHashMap::default();
    let mut cy: FxHashMap<i64, u64> = FxHashMap::default();
    let mut cxy: FxHashMap<(i64, i64), u64> = FxHashMap::default();
    for i in 0..x.len() {
        *cx.entry(x[i]).or_insert(0) += 1;
        *cy.entry(y[i]).or_insert(0) += 1;
        *cxy.entry((x[i], y[i])).or_insert(0) += 1;
    }
    let mut terms = Vec::with_capacity(cxy.len());
    for ((xv, yv), c) in cxy {
        let pxy = (c as f64) / n;
        let px = (cx[&xv] as f64) / n;
        let py = (cy[&yv] as f64) / n;
        terms.push(pxy * (pxy / (px * py)).log2());
    }
    // Break exact ties by variable index independently of labels and hash seeds.
    terms.sort_unstable_by(f64::total_cmp);
    terms.iter().sum::<f64>().max(0.0)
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
        return Err("ePID requires at least 3 variables (source, target, and >=1 remainder).".into());
    }

    let source_vec: Vec<i64> = (0..n_samples).map(|t| data[[source_idx, t]]).collect();
    let target_vec: Vec<i64> = (0..n_samples).map(|t| data[[target_idx, t]]).collect();

    let mut rem_idxs: Vec<usize> = match remainder_idxs {
        Some(r) => {
            for &idx in r {
                if idx >= n_vars || idx == source_idx || idx == target_idx {
                    return Err("remainder_idxs must be valid variable indices distinct from source_idx and target_idx.".into());
                }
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
            scored.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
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
        None => (source_vec.clone(), acib.embedding.clone(), target_vec.clone()),
    };

    let dist = empirical_3var_dist(&s_pid, &e_pid, &y_pid);
    let (red, unq_s, unq_e, syn, total_mi) = two_source_pid_bits(&dist, redundancy)?;

    let h_y = entropy_1d_bits(&y_pid);
    let inv_hy = if h_y > 1e-15 { 1.0 / h_y } else { 0.0 };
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
        share_redundant: red * inv_hy,
        share_unique_source: unq_s * inv_hy,
        share_unique_remainder: unq_e * inv_hy,
        share_synergistic: syn * inv_hy,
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
    fn cached_kl_preserves_zero_mass_and_missing_support() {
        let p = [0.25_f64, 0.0, 0.75];
        let q = [0.5_f64, 0.0, 0.5];
        let d = kl_bits(&p, &p.map(f64::log2), &q.map(f64::log2));
        let expected = 0.75 * 1.5_f64.log2() - 0.25;
        assert!((d - expected).abs() < 1e-15);
        let missing = [1.0_f64, 0.0, 0.0];
        assert_eq!(
            kl_bits(&p, &p.map(f64::log2), &missing.map(f64::log2)),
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
        let res = epid_pair(&data.view(), 0, 2, None, None, "mmi", 12, 2, 0.5, 0.05, 40, Some(5))
            .unwrap();
        assert_eq!(res.k_realized, 2);
        assert!(res.synergistic > 0.98, "syn={}", res.synergistic);
        assert!(res.redundant < 0.02, "red={}", res.redundant);
        assert!(res.unique_source < 0.02, "unq_s={}", res.unique_source);
        assert!(res.unique_remainder < 0.02, "unq_e={}", res.unique_remainder);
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
        let res = epid_pair(&data.view(), 0, 3, None, None, "mmi", 12, 2, 0.5, 0.05, 40, Some(5))
            .unwrap();
        assert!(res.redundant > 0.98, "red={}", res.redundant);
        assert!(res.synergistic.abs() < 0.02);
        assert!(res.unique_source.abs() < 0.02);
        assert!(res.unique_remainder.abs() < 0.02);
    }
}
