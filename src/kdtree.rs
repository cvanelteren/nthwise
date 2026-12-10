use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

const LEAF_SIZE: usize = 16;

#[derive(Clone, Copy, Debug)]
enum Metric {
    Chebyshev,
    Euclidean,
    Manhattan,
    Minkowski(f64),
}

impl Metric {
    fn from_p(p: f64) -> Self {
        if p.is_infinite() {
            Metric::Chebyshev
        } else if (p - 2.0).abs() < 1e-12 {
            Metric::Euclidean
        } else if (p - 1.0).abs() < 1e-12 {
            Metric::Manhattan
        } else {
            Metric::Minkowski(p)
        }
    }

    /// Raw distance for internal priority queue comparison (squared for Euclidean).
    #[inline]
    fn raw_dist(self, a: &[f64], b: &[f64]) -> f64 {
        match self {
            Metric::Chebyshev => {
                let mut m = 0.0_f64;
                for i in 0..a.len() {
                    let d = (a[i] - b[i]).abs();
                    if d > m {
                        m = d;
                    }
                }
                m
            }
            Metric::Euclidean => {
                let mut s = 0.0_f64;
                for i in 0..a.len() {
                    let d = a[i] - b[i];
                    s += d * d;
                }
                s
            }
            Metric::Manhattan => {
                let mut s = 0.0_f64;
                for i in 0..a.len() {
                    s += (a[i] - b[i]).abs();
                }
                s
            }
            Metric::Minkowski(p) => {
                let mut s = 0.0_f64;
                for i in 0..a.len() {
                    s += (a[i] - b[i]).abs().powf(p);
                }
                s
            }
        }
    }

    #[inline]
    fn to_real_dist(self, raw: f64) -> f64 {
        match self {
            Metric::Chebyshev | Metric::Manhattan => raw,
            Metric::Euclidean => raw.sqrt(),
            Metric::Minkowski(p) => raw.powf(1.0 / p),
        }
    }

    #[inline]
    fn to_raw_radius(self, r: f64) -> f64 {
        if r < 0.0 {
            return -1.0;
        }
        match self {
            Metric::Chebyshev | Metric::Manhattan => r,
            Metric::Euclidean => r * r,
            Metric::Minkowski(p) => r.powf(p),
        }
    }

    #[inline]
    fn axis_raw(self, diff: f64) -> f64 {
        let a = diff.abs();
        match self {
            Metric::Chebyshev | Metric::Manhattan => a,
            Metric::Euclidean => a * a,
            Metric::Minkowski(p) => a.powf(p),
        }
    }

    #[inline]
    fn combine_raw(self, current: f64, delta: f64) -> f64 {
        match self {
            Metric::Chebyshev => current.max(delta),
            Metric::Euclidean | Metric::Manhattan | Metric::Minkowski(_) => current + delta,
        }
    }
}

enum Node {
    Leaf {
        start: usize,
        end: usize,
    },
    Internal {
        split_dim: usize,
        split_val: f64,
        left: usize,
        right: usize,
        bbox_min: Vec<f64>,
        bbox_max: Vec<f64>,
    },
}

/// Exact static KD-tree built with sliding midpoint rule (matches scipy.spatial.cKDTree).
pub struct KdTree {
    dim: usize,
    n_points: usize,
    /// Reordered point coordinates in tree order: length = n_points * dim.
    coords: Vec<f64>,
    /// Original index of each point in tree order.
    orig_indices: Vec<usize>,
    nodes: Vec<Node>,
    root: usize,
}

impl KdTree {
    /// Build a KD-tree from data of shape `(n_vars, n_samples)` (columns are points).
    pub fn from_cols(data: &ArrayView2<f64>) -> Self {
        let (dim, n_points) = data.dim();
        let mut pts = vec![0.0; n_points * dim];
        for i in 0..n_points {
            let base = i * dim;
            for d in 0..dim {
                pts[base + d] = data[[d, i]];
            }
        }
        Self::from_row_major(pts, n_points, dim)
    }

    /// Build a KD-tree from row-major points `(n_points x dim)`.
    pub fn from_row_major(pts: Vec<f64>, n_points: usize, dim: usize) -> Self {
        let mut idx: Vec<usize> = (0..n_points).collect();
        let mut nodes = Vec::with_capacity((n_points / LEAF_SIZE) * 2 + 1);

        let mut bbox_min = vec![f64::INFINITY; dim];
        let mut bbox_max = vec![f64::NEG_INFINITY; dim];
        for i in 0..n_points {
            let base = i * dim;
            for d in 0..dim {
                let v = pts[base + d];
                if v < bbox_min[d] {
                    bbox_min[d] = v;
                }
                if v > bbox_max[d] {
                    bbox_max[d] = v;
                }
            }
        }

        let root = if n_points == 0 {
            nodes.push(Node::Leaf { start: 0, end: 0 });
            0
        } else {
            Self::build_recursive(&pts, dim, &mut idx, 0, n_points, bbox_min, bbox_max, &mut nodes)
        };

        // Reorder coordinates into tree order for cache-friendly leaf scans
        let mut coords = vec![0.0; n_points * dim];
        for (new_pos, &orig) in idx.iter().enumerate() {
            let src = orig * dim;
            let dst = new_pos * dim;
            coords[dst..dst + dim].copy_from_slice(&pts[src..src + dim]);
        }

        Self {
            dim,
            n_points,
            coords,
            orig_indices: idx,
            nodes,
            root,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_recursive(
        pts: &[f64],
        dim: usize,
        idx: &mut [usize],
        start: usize,
        end: usize,
        bbox_min: Vec<f64>,
        bbox_max: Vec<f64>,
        nodes: &mut Vec<Node>,
    ) -> usize {
        let count = end - start;
        if count <= LEAF_SIZE {
            let id = nodes.len();
            nodes.push(Node::Leaf { start, end });
            return id;
        }

        // Choose dimension with largest spread
        let mut split_dim = 0;
        let mut max_spread = -1.0_f64;
        for d in 0..dim {
            let spread = bbox_max[d] - bbox_min[d];
            if spread > max_spread {
                max_spread = spread;
                split_dim = d;
            }
        }
        if max_spread <= 0.0 {
            // All points identical
            let id = nodes.len();
            nodes.push(Node::Leaf { start, end });
            return id;
        }

        // Sliding midpoint split
        let mut split_val = 0.5 * (bbox_min[split_dim] + bbox_max[split_dim]);
        let mut left_i = start;
        let mut right_i = end;
        while left_i < right_i {
            let v = pts[idx[left_i] * dim + split_dim];
            if v < split_val {
                left_i += 1;
            } else {
                right_i -= 1;
                idx.swap(left_i, right_i);
            }
        }

        // Slide if one side is empty
        if left_i == start {
            // All >= split_val; move minimum element to left
            let mut min_pos = start;
            let mut min_v = pts[idx[start] * dim + split_dim];
            for i in (start + 1)..end {
                let v = pts[idx[i] * dim + split_dim];
                if v < min_v {
                    min_v = v;
                    min_pos = i;
                }
            }
            idx.swap(start, min_pos);
            split_val = min_v;
            left_i = start + 1;
        } else if left_i == end {
            // All < split_val; move maximum element to right
            let mut max_pos = start;
            let mut max_v = pts[idx[start] * dim + split_dim];
            for i in (start + 1)..end {
                let v = pts[idx[i] * dim + split_dim];
                if v > max_v {
                    max_v = v;
                    max_pos = i;
                }
            }
            idx.swap(end - 1, max_pos);
            split_val = max_v;
            left_i = end - 1;
        }

        // Compute tight bounding boxes for left and right children
        let compute_bbox = |slice: &[usize]| -> (Vec<f64>, Vec<f64>) {
            let mut mn = vec![f64::INFINITY; dim];
            let mut mx = vec![f64::NEG_INFINITY; dim];
            for &pi in slice {
                let base = pi * dim;
                for d in 0..dim {
                    let v = pts[base + d];
                    if v < mn[d] {
                        mn[d] = v;
                    }
                    if v > mx[d] {
                        mx[d] = v;
                    }
                }
            }
            (mn, mx)
        };

        let (lmin, lmax) = compute_bbox(&idx[start..left_i]);
        let (rmin, rmax) = compute_bbox(&idx[left_i..end]);

        let node_id = nodes.len();
        nodes.push(Node::Leaf { start: 0, end: 0 }); // placeholder

        let left = Self::build_recursive(pts, dim, idx, start, left_i, lmin, lmax, nodes);
        let right = Self::build_recursive(pts, dim, idx, left_i, end, rmin, rmax, nodes);

        nodes[node_id] = Node::Internal {
            split_dim,
            split_val,
            left,
            right,
            bbox_min,
            bbox_max,
        };
        node_id
    }

    pub fn n_points(&self) -> usize {
        self.n_points
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    fn bbox_min_raw_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: Metric) -> f64 {
        let mut acc = 0.0_f64;
        for d in 0..q.len() {
            let v = q[d];
            let diff = if v < bmin[d] {
                bmin[d] - v
            } else if v > bmax[d] {
                v - bmax[d]
            } else {
                0.0
            };
            if diff > 0.0 {
                acc = metric.combine_raw(acc, metric.axis_raw(diff));
            }
        }
        acc
    }

    #[inline]
    fn bbox_max_raw_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: Metric) -> f64 {
        let mut acc = 0.0_f64;
        for d in 0..q.len() {
            let v = q[d];
            let diff = (v - bmin[d]).abs().max((v - bmax[d]).abs());
            acc = metric.combine_raw(acc, metric.axis_raw(diff));
        }
        acc
    }

    /// Query the `k` nearest neighbors of a single point `q` under Minkowski `p`-norm.
    /// Returns sorted `(distances, orig_indices)` of length `k`.
    pub fn query_one_knn(&self, q: &[f64], k: usize, p: f64) -> (Vec<f64>, Vec<usize>) {
        let metric = Metric::from_p(p);
        let k_eff = k.min(self.n_points);
        // Keep a small sorted buffer of (raw_dist, orig_idx), size <= k_eff.
        // For typical k (1..32), a tiny sorted Vec beats BinaryHeap due to zero indirection.
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k_eff + 1);
        self.knn_search(self.root, q, k_eff, metric, &mut best);

        let dists: Vec<f64> = best.iter().map(|&(rd, _)| metric.to_real_dist(rd)).collect();
        let idxs: Vec<usize> = best.iter().map(|&(_, i)| i).collect();
        (dists, idxs)
    }

    fn knn_search(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: Metric,
        best: &mut Vec<(f64, usize)>,
    ) {
        match &self.nodes[node_idx] {
            Node::Leaf { start, end } => {
                let dim = self.dim;
                for pos in *start..*end {
                    let pt = &self.coords[pos * dim..(pos + 1) * dim];
                    let rd = metric.raw_dist(q, pt);
                    let orig = self.orig_indices[pos];
                    if best.len() < k {
                        let insert_at = best
                            .binary_search_by(|&(d, idx)| {
                                d.total_cmp(&rd).then_with(|| idx.cmp(&orig))
                            })
                            .unwrap_or_else(|e| e);
                        best.insert(insert_at, (rd, orig));
                    } else if k > 0 {
                        let worst = best[k - 1];
                        if rd < worst.0 || (rd == worst.0 && orig < worst.1) {
                            best.pop();
                            let insert_at = best
                                .binary_search_by(|&(d, idx)| {
                                    d.total_cmp(&rd).then_with(|| idx.cmp(&orig))
                                })
                                .unwrap_or_else(|e| e);
                            best.insert(insert_at, (rd, orig));
                        }
                    }
                }
            }
            Node::Internal {
                split_dim,
                split_val,
                left,
                right,
                bbox_min,
                bbox_max,
            } => {
                if best.len() == k && k > 0 {
                    let min_d = Self::bbox_min_raw_dist(q, bbox_min, bbox_max, metric);
                    if min_d > best[k - 1].0 {
                        return;
                    }
                }
                let (near, far) = if q[*split_dim] < *split_val {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                self.knn_search(near, q, k, metric, best);
                let plane_raw = metric.axis_raw(q[*split_dim] - *split_val);
                if best.len() < k || (k > 0 && plane_raw <= best[k - 1].0) {
                    self.knn_search(far, q, k, metric, best);
                }
            }
        }
    }

    /// Parallel k-NN query for all points in `queries` (shape: dim x n_queries).
    pub fn query_batch_knn(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
        p: f64,
    ) -> (Array2<f64>, Array2<usize>) {
        let (dim, n_q) = queries.dim();
        let results: Vec<(Vec<f64>, Vec<usize>)> = (0..n_q)
            .into_par_iter()
            .map(|i| {
                let mut q = vec![0.0; dim];
                for d in 0..dim {
                    q[d] = queries[[d, i]];
                }
                self.query_one_knn(&q, k, p)
            })
            .collect();

        let mut dists = Array2::<f64>::zeros((n_q, k));
        let mut idxs = Array2::<usize>::zeros((n_q, k));
        for (i, (dv, iv)) in results.into_iter().enumerate() {
            for j in 0..dv.len() {
                dists[[i, j]] = dv[j];
                idxs[[i, j]] = iv[j];
            }
        }
        (dists, idxs)
    }

    /// Count how many points in the tree fall within distance <= raw_r of `q`.
    fn count_ball_node(&self, node_idx: usize, q: &[f64], raw_r: f64, metric: Metric) -> usize {
        if raw_r.is_nan() || q.iter().any(|x| x.is_nan()) {
            return 0;
        }
        match &self.nodes[node_idx] {
            Node::Leaf { start, end } => {
                let dim = self.dim;
                let mut cnt = 0;
                for pos in *start..*end {
                    let pt = &self.coords[pos * dim..(pos + 1) * dim];
                    if metric.raw_dist(q, pt) <= raw_r {
                        cnt += 1;
                    }
                }
                cnt
            }
            Node::Internal {
                left,
                right,
                bbox_min,
                bbox_max,
                ..
            } => {
                let min_d = Self::bbox_min_raw_dist(q, bbox_min, bbox_max, metric);
                if min_d > raw_r {
                    return 0;
                }
                let max_d = Self::bbox_max_raw_dist(q, bbox_min, bbox_max, metric);
                if max_d <= raw_r {
                    return self.subtree_size(node_idx);
                }
                self.count_ball_node(*left, q, raw_r, metric)
                    + self.count_ball_node(*right, q, raw_r, metric)
            }
        }
    }

    fn subtree_size(&self, node_idx: usize) -> usize {
        match &self.nodes[node_idx] {
            Node::Leaf { start, end } => end - start,
            Node::Internal { left, right, .. } => {
                self.subtree_size(*left) + self.subtree_size(*right)
            }
        }
    }

    /// Count neighbors within per-query radii `eps` (matching `knn.utils.get_counts_from_tree`).
    /// When `exclude_self` is true, subtracts 1 (clamped at 0).
    pub fn count_within_radii(
        &self,
        queries: &ArrayView2<f64>,
        eps: &[f64],
        strict: bool,
        exclude_self: bool,
        p: f64,
    ) -> Vec<usize> {
        let (dim, n_q) = queries.dim();
        let metric = Metric::from_p(p);
        (0..n_q)
            .into_par_iter()
            .map(|i| {
                let r = if strict { eps[i].next_down() } else { eps[i] };
                if r < 0.0 {
                    return 0;
                }
                let raw_r = metric.to_raw_radius(r);
                let mut q = vec![0.0; dim];
                for d in 0..dim {
                    q[d] = queries[[d, i]];
                }
                let cnt = self.count_ball_node(self.root, &q, raw_r, metric);
                if exclude_self {
                    cnt.saturating_sub(1)
                } else {
                    cnt
                }
            })
            .collect()
    }

    /// Count total pairs `(i, j)` with `dist(query_tree[i], self[j]) <= r` under Minkowski `p`.
    pub fn count_neighbors_from_rows(&self, query_rows: &[f64], n_queries: usize, r: f64, p: f64) -> u64 {
        if r < 0.0 || n_queries == 0 || self.n_points == 0 {
            return 0;
        }
        let dim = self.dim;
        let metric = Metric::from_p(p);
        let raw_r = metric.to_raw_radius(r);
        (0..n_queries)
            .into_par_iter()
            .map(|i| {
                let q = &query_rows[i * dim..(i + 1) * dim];
                self.count_ball_node(self.root, q, raw_r, metric) as u64
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kdtree_exact_knn_and_counts() {
        // 1D points 0..100
        let n = 100;
        let mut data = Array2::<f64>::zeros((1, n));
        for i in 0..n {
            data[[0, i]] = i as f64;
        }
        let tree = KdTree::from_cols(&data.view());
        let (dists, idxs) = tree.query_batch_knn(&data.view(), 2, f64::INFINITY);
        for i in 0..n {
            assert_eq!(idxs[[i, 0]], i);
            assert_eq!(dists[[i, 0]], 0.0);
            assert_eq!(dists[[i, 1]], 1.0);
        }
        let eps = vec![1.0; n];
        let strict_counts = tree.count_within_radii(&data.view(), &eps, true, true, f64::INFINITY);
        assert!(strict_counts.iter().all(|&c| c == 0));

        let nonstrict = tree.count_within_radii(&data.view(), &eps, false, true, f64::INFINITY);
        assert_eq!(nonstrict[0], 1);
        assert_eq!(nonstrict[50], 2);
        assert_eq!(nonstrict[99], 1);
    }
}
