use crate::core_math::{CompensatedSum, compensated_sum, powerset_nonempty};
use crate::spectra::Scores;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

pub type Source = Vec<usize>;
pub type Atom = Vec<Source>;
pub type ProductAtom = (Atom, Atom);

#[derive(Clone, Debug)]
pub struct Lattice<A> {
    pub atoms: Vec<A>,
    pub descendants: Vec<Vec<usize>>,
    pub children: Vec<Vec<usize>>,
    pub distance_from_top: Vec<usize>,
    pub top_idx: usize,
    pub bottom_idx: usize,
    /// Indices ordered so every descendant appears before its ancestors.
    pub topo_bottom_up: Vec<usize>,
}

fn mask_to_source(mask: u32, n: usize) -> Source {
    let mut s = Vec::new();
    for i in 0..n {
        if (mask & (1 << i)) != 0 {
            s.push(i);
        }
    }
    s
}

/// Generate all non-empty antichains over `0..n` (Williams-Beer redundancy lattice).
/// Supports n in 1..=4 (sizes: 1, 4, 18, 166).
pub fn build_single_lattice(num_inputs: usize) -> Result<Lattice<Atom>, String> {
    if num_inputs == 0 || num_inputs > 4 {
        return Err(format!(
            "nthwise supports single-target lattices for 1..=4 inputs, got {}",
            num_inputs
        ));
    }

    let max_mask: u32 = (1 << num_inputs) - 1;
    let all_masks: Vec<u32> = (1..=max_mask).collect();

    // Generate all non-empty antichains via backtracking
    let mut antichains: Vec<Vec<u32>> = Vec::new();
    let mut current: Vec<u32> = Vec::new();

    fn gen_antichains(
        all_masks: &[u32],
        start: usize,
        current: &mut Vec<u32>,
        out: &mut Vec<Vec<u32>>,
    ) {
        if !current.is_empty() {
            out.push(current.clone());
        }
        for i in start..all_masks.len() {
            let cand = all_masks[i];
            let compatible = current
                .iter()
                .all(|&m| (m & cand) != m && (m & cand) != cand);
            if compatible {
                current.push(cand);
                gen_antichains(all_masks, i + 1, current, out);
                current.pop();
            }
        }
    }

    gen_antichains(&all_masks, 0, &mut current, &mut antichains);

    // Canonicalize each antichain: sort sources by (len, lex)
    let mut mask_atoms: Vec<(Atom, Vec<u32>)> = antichains
        .into_iter()
        .map(|masks| {
            let mut pairs: Vec<(Source, u32)> = masks
                .into_iter()
                .map(|m| (mask_to_source(m, num_inputs), m))
                .collect();
            pairs.sort_by(|a, b| a.0.len().cmp(&b.0.len()).then_with(|| a.0.cmp(&b.0)));
            let atom: Atom = pairs.iter().map(|(s, _)| s.clone()).collect();
            let sorted_masks: Vec<u32> = pairs.into_iter().map(|(_, m)| m).collect();
            (atom, sorted_masks)
        })
        .collect();

    mask_atoms.sort_by(|a, b| a.0.cmp(&b.0));

    let num_nodes = mask_atoms.len();
    let atoms: Vec<Atom> = mask_atoms.iter().map(|(a, _)| a.clone()).collect();
    let masks_list: Vec<Vec<u32>> = mask_atoms.into_iter().map(|(_, m)| m).collect();

    // Partial order: a <= b iff for all mb in b, exists ma in a such that (ma & mb) == ma
    let mut descendants: Vec<Vec<usize>> = vec![Vec::new(); num_nodes];
    let mut desc_sets: Vec<FxHashSet<usize>> = vec![FxHashSet::default(); num_nodes];

    for b in 0..num_nodes {
        for a in 0..num_nodes {
            if a == b {
                continue;
            }
            let a_leq_b = masks_list[b]
                .iter()
                .all(|&mb| masks_list[a].iter().any(|&ma| (ma & mb) == ma));
            if a_leq_b {
                descendants[b].push(a);
                desc_sets[b].insert(a);
            }
        }
    }

    finalize_lattice(atoms, descendants, desc_sets)
}

/// Construct product lattice of two single-target lattices (for Phi-ID).
pub fn build_product_lattice(
    l1: &Lattice<Atom>,
    l2: &Lattice<Atom>,
) -> Lattice<ProductAtom> {
    let n1 = l1.atoms.len();
    let n2 = l2.atoms.len();
    let total = n1 * n2;

    let mut atoms = Vec::with_capacity(total);
    let mut descendants = Vec::with_capacity(total);
    let mut children = Vec::with_capacity(total);
    let mut distance_from_top = Vec::with_capacity(total);
    let index = |i: usize, j: usize| i * n2 + j;
    for i in 0..n1 {
        for j in 0..n2 {
            atoms.push((l1.atoms[i].clone(), l2.atoms[j].clone()));
            // The product downset includes the pairs in which just one
            // component is strictly smaller. Keep the previous pair order.
            let nx = l1.descendants[i].len() + 1;
            let ny = l2.descendants[j].len() + 1;
            let mut below = Vec::with_capacity(nx * ny - 1);
            for &a in &l1.descendants[i] {
                below.extend(l2.descendants[j].iter().map(|&b| index(a, b)));
                below.push(index(a, j));
            }
            below.extend(l2.descendants[j].iter().map(|&b| index(i, b)));
            descendants.push(below);
            // A cover changes exactly one coordinate by a cover. If both
            // changed there would be a node strictly between the two.
            let mut covers: Vec<_> = l1.children[i]
                .iter()
                .map(|&a| index(a, j))
                .chain(l2.children[j].iter().map(|&b| index(i, b)))
                .collect();
            covers.sort_unstable();
            children.push(covers);
            distance_from_top.push(l1.distance_from_top[i] + l2.distance_from_top[j]);
        }
    }
    let top_idx = index(l1.top_idx, l2.top_idx);
    let bottom_idx = index(l1.bottom_idx, l2.bottom_idx);
    let topo_bottom_up = bottom_up_order(&descendants, &distance_from_top);
    Lattice {
        atoms,
        descendants,
        children,
        distance_from_top,
        top_idx,
        bottom_idx,
        topo_bottom_up,
    }
}

// A strict descendant has a strictly smaller downset.
fn bottom_up_order(descendants: &[Vec<usize>], distance_from_top: &[usize]) -> Vec<usize> {
    let mut order: Vec<_> = (0..descendants.len()).collect();
    order.sort_by_key(|&i| {
        (
            descendants[i].len(),
            std::cmp::Reverse(distance_from_top[i]),
        )
    });
    order
}

fn finalize_lattice<A>(
    atoms: Vec<A>,
    descendants: Vec<Vec<usize>>,
    desc_sets: Vec<FxHashSet<usize>>,
) -> Result<Lattice<A>, String> {
    let num_nodes = atoms.len();
    let mut top_idx = 0;
    let mut bottom_idx = 0;
    for i in 0..num_nodes {
        if descendants[i].len() == num_nodes - 1 {
            top_idx = i;
        }
        if descendants[i].is_empty() {
            bottom_idx = i;
        }
    }

    // Immediate children (Hasse diagram edges): maximal elements of descendants[p]
    let mut children = vec![Vec::new(); num_nodes];
    for p in 0..num_nodes {
        let mut cands = desc_sets[p].clone();
        for &d in &descendants[p] {
            for &dd in &descendants[d] {
                cands.remove(&dd);
            }
        }
        let mut ch: Vec<usize> = cands.into_iter().collect();
        ch.sort_unstable();
        children[p] = ch;
    }

    // Shortest path distance from top (BFS)
    let mut distance_from_top = vec![usize::MAX; num_nodes];
    let mut queue = VecDeque::new();
    distance_from_top[top_idx] = 0;
    queue.push_back(top_idx);
    while let Some(u) = queue.pop_front() {
        let next_d = distance_from_top[u] + 1;
        for &v in &children[u] {
            if distance_from_top[v] == usize::MAX {
                distance_from_top[v] = next_d;
                queue.push_back(v);
            }
        }
    }

    let topo_bottom_up = bottom_up_order(&descendants, &distance_from_top);

    Ok(Lattice {
        atoms,
        descendants,
        children,
        distance_from_top,
        top_idx,
        bottom_idx,
        topo_bottom_up,
    })
}

/// Source surprisal, optionally paired with the local prior-minus-
/// posterior contrast on the same observations.
pub(crate) struct HminSource {
    h: Scores,
    delta: Option<Scores>,
}

impl HminSource {
    pub(crate) fn entropy(h: Scores) -> Self {
        Self { h, delta: None }
    }

    pub(crate) fn paired(mut posterior: Scores, prior: Scores) -> Self {
        for (post, &pre) in posterior.iter_mut().zip(&prior) {
            let mut d = -*post;
            d += pre;
            *post = d;
        }
        Self::contrast(prior, posterior)
    }

    pub(crate) fn contrast(h: Scores, delta: Scores) -> Self {
        Self {
            h,
            delta: Some(delta),
        }
    }
}

pub(crate) fn atom_row(values: Vec<f64>) -> ndarray::Array2<f64> {
    ndarray::Array1::from_vec(values).insert_axis(ndarray::Axis(0))
}

pub(crate) type LocalAtoms<T, A = Atom> = (Vec<(A, T)>, Vec<(A, f64)>);

// A redundancy antichain determines a downward closed collection of
// subsets that contain no source. In the single and product lattices,
// a cover adds one member to that collection. Recover the membership
// masks from the join-irreducibles (nodes with one lower cover).
// The zeta transform adds along each cover in increasing member order,
// so its inverse subtracts in reverse order. For four inputs this uses
// just the 452 covers, instead of every ordered pair of comparable nodes.
pub(crate) fn inverse_edges<A>(lattice: &Lattice<A>) -> Vec<(usize, usize)> {
    let mut masks = vec![0_u32; lattice.atoms.len()];
    let mut next = 1_u32;
    let mut edges = Vec::new();
    for &node in &lattice.topo_bottom_up {
        let children = &lattice.children[node];
        let mut mask = children.iter().fold(0, |m, &j| m | masks[j]);
        if children.len() == 1 {
            mask |= next;
            next <<= 1;
        }
        masks[node] = mask;
        for &child in children {
            debug_assert!((mask ^ masks[child]).is_power_of_two());
            edges.push((node, child));
        }
    }
    edges.sort_unstable_by_key(|&(i, j)| std::cmp::Reverse(masks[i] ^ masks[j]));
    edges
}

pub(crate) fn invert_covers(edges: &[(usize, usize)], values: &[f64]) -> Vec<f64> {
    let mut scores: Scores = values.iter().map(|&v| CompensatedSum::from(v)).collect();
    for &(i, j) in edges {
        let below = scores[j];
        scores[i] += -below;
    }
    scores.into_iter().map(CompensatedSum::total).collect()
}

/// Keep both parts of each score until inversion is complete. In
/// particular a very large surprisal shared by two joint scores
/// must cancel before either score is rounded for output.
pub(crate) fn invert_scores<'a, A: Clone, T>(
    lattice: &'a Lattice<A>,
    mut cumulative: impl FnMut(&'a A) -> Result<Scores, String>,
    array: impl Fn(Vec<f64>) -> T,
) -> Result<LocalAtoms<T, A>, String> {
    let mut atoms = lattice
        .atoms
        .iter()
        .map(&mut cumulative)
        .collect::<Result<Vec<_>, _>>()?;
    for (node, child) in inverse_edges(lattice) {
        let mut values = std::mem::take(&mut atoms[node]);
        for (v, &x) in values.iter_mut().zip(&atoms[child]) {
            *v += -x;
        }
        atoms[node] = values;
    }
    let mut point = Vec::with_capacity(atoms.len());
    let mut avg = Vec::with_capacity(atoms.len());
    for (atom, values) in lattice.atoms.iter().zip(atoms) {
        let row: Vec<_> = values.into_iter().map(CompensatedSum::total).collect();
        if row.is_empty() || row.iter().any(|v| !v.is_finite()) {
            return Err("Decomposition requires finite local scores".into());
        }
        let mean = compensated_sum(row.iter().copied()) / row.len() as f64;
        point.push((atom.clone(), array(row)));
        avg.push((atom.clone(), mean));
    }
    Ok((point, avg))
}

pub(crate) fn minimum<'a>(mut scores: impl Iterator<Item = &'a Scores>) -> Scores {
    let mut values = scores.next().expect("nonempty antichain").clone();
    for row in scores {
        for (best, &h) in values.iter_mut().zip(row) {
            let (a, b) = (h.total(), best.total());
            if a < b || (a == b && h.difference(*best) < 0.0) {
                *best = h;
            }
        }
    }
    values
}

/// Local IPM uses min h(A) + min h(B) - min h(A,B) on each pair of
/// antichains. For PID the target antichain has one joint source.
pub(crate) fn ipm_atoms<'a, A: Clone>(
    lattice: &'a Lattice<A>,
    sources: &FxHashMap<Source, Scores>,
    inputs: usize,
    groups: impl Fn(&'a A) -> (&'a Atom, &'a Atom),
) -> Result<LocalAtoms<ndarray::Array2<f64>, A>, String> {
    if sources.values().flatten().any(|v| !v.total().is_finite()) {
        return Err("IPM requires finite local scores".into());
    }
    invert_scores(
        lattice,
        |atom| {
            let (left, right) = groups(atom);
            let right: Atom = right
                .iter()
                .map(|b| b.iter().map(|&i| i + inputs).collect())
                .collect();
            let mut h = minimum(left.iter().map(|a| &sources[a]));
            let target = minimum(right.iter().map(|b| &sources[b]));
            let joint = minimum(left.iter().flat_map(|a| {
                right
                    .iter()
                    .map(move |b| &sources[&[a.as_slice(), b.as_slice()].concat()])
            }));
            for ((v, b), ab) in h.iter_mut().zip(target).zip(joint) {
                *v += b;
                *v += -ab;
            }
            Ok(h)
        },
        atom_row,
    )
}

// Use the ratio directly for each source-target pair. In particular
//     min h(A) + min h(B) - min h(A,B)
//   = max [i(A;B) - (h(A)-min h(A)) - (h(B)-min h(B))].
// The differences in parentheses are nonnegative, and vanish when the
// minimizing sources agree. Single-target PID uses only one B.
pub(crate) fn ratio_ipm<'a, A: Clone>(
    lattice: &'a Lattice<A>,
    left: &FxHashMap<Source, Scores>,
    right: &FxHashMap<Source, Scores>,
    ratios: &FxHashMap<Source, FxHashMap<Source, Scores>>,
    groups: impl Fn(&'a A) -> (&'a Atom, &'a Atom),
) -> Result<LocalAtoms<ndarray::Array2<f64>, A>, String> {
    invert_scores(
        lattice,
        |atom| {
            let (x, y) = groups(atom);
            let hx = minimum(x.iter().map(|a| &left[a]));
            let hy = minimum(y.iter().map(|b| &right[b]));
            let mut total = vec![CompensatedSum::from(f64::NEG_INFINITY); hx.len()];
            for b in y {
                let hb = &right[b];
                for a in x {
                    let ha = &left[a];
                    let info = &ratios[b][a];
                    for t in 0..hx.len() {
                        let mut score = info[t];
                        score += -ha[t].difference(hx[t]);
                        score += -hb[t].difference(hy[t]);
                        if score.difference(total[t]) > 0.0 {
                            total[t] = score;
                        }
                    }
                }
            }
            Ok(total)
        },
        atom_row,
    )
}

/// Differential PED and GID use the same minimum-surprisal redundancy.
/// Keep low parts through the minima and the entire Möbius inversion.
/// A held-out score can be much larger than the other coordinates.
pub(crate) fn hmin_atoms<T>(
    ids: &[usize],
    mut score: impl FnMut(&[usize]) -> Result<HminSource, String>,
    array: impl Fn(Vec<f64>) -> T,
) -> Result<LocalAtoms<T>, String> {
    let lattice = build_single_lattice(ids.len())?;
    let mut sources = FxHashMap::default();
    for key in powerset_nonempty(&(0..ids.len()).collect::<Vec<_>>()) {
        let mapped: Vec<_> = key.iter().map(|&i| ids[i]).collect();
        let source = score(&mapped)?;
        if source.h.is_empty()
            || source
                .h
                .iter()
                .chain(source.delta.iter().flatten())
                .any(|v| !v.total().is_finite())
        {
            return Err("Entropy decomposition requires finite local scores".into());
        }
        sources.insert(key, source);
    }
    invert_scores(
        &lattice,
        |atom| {
            let first = &sources[&atom[0]];
            let mut values = minimum(atom.iter().map(|key| &sources[key].h));
            if first.delta.is_some() {
                // For a prior minimum m, m - min(h - d) = max(d - (h - m)).
                // This remains accurate even when the update d is too small
                // to affect the rounded surprisal, or the minimizer changes.
                let mut contrast = vec![CompensatedSum::from(f64::NEG_INFINITY); values.len()];
                for key in atom {
                    let source = &sources[key];
                    let delta = source.delta.as_ref().ok_or("Missing posterior scores")?;
                    for (i, d) in delta.iter().copied().enumerate() {
                        let mut gap = source.h[i];
                        gap += -values[i];
                        let mut candidate = d;
                        candidate += -gap;
                        if candidate.difference(contrast[i]) > 0.0 {
                            contrast[i] = candidate;
                        }
                    }
                }
                values = contrast;
            }
            Ok(values)
        },
        array,
    )
}

/// Scalar Möbius inversion over a lattice: given `total_info[i]` for each node `i`,
/// returns `pi[i] = total_info[i] - sum_{d in descendants[i]} pi[d]`.
pub fn mobius_inversion_scalar<A>(lattice: &Lattice<A>, total_info: &[f64]) -> Vec<f64> {
    let n = lattice.atoms.len();
    let mut pi = vec![CompensatedSum::default(); n];
    for &node in &lattice.topo_bottom_up {
        let mut val = CompensatedSum::from(total_info[node]);
        for &d in &lattice.descendants[node] {
            val += -pi[d];
        }
        pi[node] = val;
    }
    pi.into_iter().map(CompensatedSum::total).collect()
}

/// Vectorized Möbius inversion over a lattice for sample arrays (each node has a `Vec<f64>` of length `T`).
pub fn mobius_inversion_vec<A>(lattice: &Lattice<A>, total_info: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lattice.atoms.len();
    let t = if n > 0 { total_info[0].len() } else { 0 };
    let mut pi: Vec<Scores> = vec![vec![CompensatedSum::default(); t]; n];
    for &node in &lattice.topo_bottom_up {
        let mut val: Scores = total_info[node]
            .iter()
            .map(|&v| CompensatedSum::from(v))
            .collect();
        for &d in &lattice.descendants[node] {
            let pd = &pi[d];
            for k in 0..t {
                val[k] += -pd[k];
            }
        }
        pi[node] = val;
    }
    pi.into_iter()
        .map(|r| r.into_iter().map(CompensatedSum::total).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // Applying the proposed inverse to every column of the incidence
    // matrix must give the identity. All operations here are integer.
    fn check_inverse<A>(lattice: &Lattice<A>) {
        let edges = inverse_edges(lattice);
        let n = lattice.atoms.len();
        let mut upper: Vec<_> = (0..n).map(|i| vec![i]).collect();
        for (i, below) in lattice.descendants.iter().enumerate() {
            for &j in below {
                upper[j].push(i);
            }
        }
        for (basis, above) in upper.iter().enumerate() {
            let mut column = vec![0_i64; n];
            for &i in above {
                column[i] = 1;
            }
            for &(node, child) in &edges {
                column[node] -= column[child];
            }
            for (i, &v) in column.iter().enumerate() {
                assert_eq!(v, i64::from(i == basis));
            }
        }
    }

    #[test]
    fn cover_inversion_is_exact_on_every_supported_lattice() {
        for i in 1..=4 {
            let x = build_single_lattice(i).unwrap();
            check_inverse(&x);
            if (2..=4).contains(&i) {
                for j in 2..=3 {
                    check_inverse(&build_product_lattice(
                        &x,
                        &build_single_lattice(j).unwrap(),
                    ));
                }
            }
        }
    }

    #[test]
    fn test_lattice_sizes_match_dedekind() {
        let l2 = build_single_lattice(2).unwrap();
        assert_eq!(l2.atoms.len(), 4);
        assert_eq!(l2.children.iter().map(|c| c.len()).sum::<usize>(), 4);
        assert_eq!(l2.atoms[l2.top_idx], vec![vec![0, 1]]);
        assert_eq!(l2.atoms[l2.bottom_idx], vec![vec![0], vec![1]]);

        let l3 = build_single_lattice(3).unwrap();
        assert_eq!(l3.atoms.len(), 18);
        assert_eq!(l3.children.iter().map(|c| c.len()).sum::<usize>(), 30);

        let l4 = build_single_lattice(4).unwrap();
        assert_eq!(l4.atoms.len(), 166);
        assert_eq!(l4.children.iter().map(|c| c.len()).sum::<usize>(), 452);

        let l22 = build_product_lattice(&l2, &l2);
        assert_eq!(l22.atoms.len(), 16);
        assert_eq!(l22.children.iter().map(|c| c.len()).sum::<usize>(), 32);

        let l23 = build_product_lattice(&l2, &l3);
        assert_eq!(l23.atoms.len(), 72);
        assert_eq!(l23.children.iter().map(|c| c.len()).sum::<usize>(), 192);

        let l33 = build_product_lattice(&l3, &l3);
        assert_eq!(l33.atoms.len(), 324);
        assert_eq!(l33.children.iter().map(|c| c.len()).sum::<usize>(), 1080);
    }

    #[test]
    fn small_joint_atom_survives_inversion() {
        let x = build_single_lattice(2).unwrap();
        let m = 2.0_f64.powi(60);
        let mut totals = vec![m; 4];
        totals[x.top_idx] = 2. * m;
        totals[x.bottom_idx] = 1.;
        let vector: Vec<_> = totals.iter().map(|&t| vec![t, -t]).collect();
        assert_eq!(mobius_inversion_scalar(&x, &totals)[x.top_idx], 1.);
        assert_eq!(invert_covers(&inverse_edges(&x), &totals)[x.top_idx], 1.);
        assert_eq!(mobius_inversion_vec(&x, &vector)[x.top_idx], [1., -1.]);
    }

    #[test]
    fn test_mobius_inversion() {
        let l2 = build_single_lattice(2).unwrap();
        let mut total = vec![0.0; 4];
        for (i, atom) in l2.atoms.iter().enumerate() {
            total[i] = match atom.as_slice() {
                [s] if s == &[0, 1] => 3.0,
                [s] if s == &[0] => 2.0,
                [s] if s == &[1] => 2.0,
                _ => 1.0,
            };
        }
        let pi = mobius_inversion_scalar(&l2, &total);
        let sum_pi: f64 = pi.iter().sum();
        assert!((sum_pi - 3.0).abs() < 1e-12);
        assert!((pi[l2.bottom_idx] - 1.0).abs() < 1e-12);
        assert!((pi[l2.top_idx] - 0.0).abs() < 1e-12);
    }
}
