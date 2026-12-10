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
            "Syntropy supports single-target lattices for 1..=4 inputs, got {}",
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
    let mut pair_to_idx: FxHashMap<(usize, usize), usize> = FxHashMap::default();

    for i in 0..n1 {
        for j in 0..n2 {
            let idx = atoms.len();
            atoms.push((l1.atoms[i].clone(), l2.atoms[j].clone()));
            pair_to_idx.insert((i, j), idx);
        }
    }

    // Precompute reflexive descendants for l1 and l2
    let d1: Vec<Vec<usize>> = (0..n1)
        .map(|i| {
            let mut v = l1.descendants[i].clone();
            v.push(i);
            v
        })
        .collect();
    let d2: Vec<Vec<usize>> = (0..n2)
        .map(|j| {
            let mut v = l2.descendants[j].clone();
            v.push(j);
            v
        })
        .collect();

    let mut descendants = vec![Vec::new(); total];
    let mut desc_sets = vec![FxHashSet::default(); total];

    for i in 0..n1 {
        for j in 0..n2 {
            let node = pair_to_idx[&(i, j)];
            for &di in &d1[i] {
                for &dj in &d2[j] {
                    if di == i && dj == j {
                        continue;
                    }
                    let child = pair_to_idx[&(di, dj)];
                    descendants[node].push(child);
                    desc_sets[node].insert(child);
                }
            }
        }
    }

    finalize_lattice(atoms, descendants, desc_sets).expect("valid product lattice")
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

    // Bottom-up topological order: sort by number of descendants ascending
    // (if a is a strict descendant of b, then descendants[a].len() < descendants[b].len()).
    let mut topo_bottom_up: Vec<usize> = (0..num_nodes).collect();
    topo_bottom_up.sort_by_key(|&i| (descendants[i].len(), std::cmp::Reverse(distance_from_top[i])));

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

/// Scalar Möbius inversion over a lattice: given `total_info[i]` for each node `i`,
/// returns `pi[i] = total_info[i] - sum_{d in descendants[i]} pi[d]`.
pub fn mobius_inversion_scalar<A>(lattice: &Lattice<A>, total_info: &[f64]) -> Vec<f64> {
    let n = lattice.atoms.len();
    let mut pi = vec![0.0; n];
    for &node in &lattice.topo_bottom_up {
        let mut val = total_info[node];
        for &d in &lattice.descendants[node] {
            val -= pi[d];
        }
        pi[node] = val;
    }
    pi
}

/// Vectorized Möbius inversion over a lattice for sample arrays (each node has a `Vec<f64>` of length `T`).
pub fn mobius_inversion_vec<A>(lattice: &Lattice<A>, total_info: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = lattice.atoms.len();
    let t = if n > 0 { total_info[0].len() } else { 0 };
    let mut pi: Vec<Vec<f64>> = vec![vec![0.0; t]; n];
    for &node in &lattice.topo_bottom_up {
        let mut val = total_info[node].clone();
        for &d in &lattice.descendants[node] {
            let pd = &pi[d];
            for k in 0..t {
                val[k] -= pd[k];
            }
        }
        pi[node] = val;
    }
    pi
}

#[cfg(test)]
mod tests {
    use super::*;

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
