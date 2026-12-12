use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

const LEAF_SIZE: usize = 16;

/// Inputs are absolute coordinate differences. Scaling by the largest
/// entry keeps the powers representable even when the norm is very large
/// or very small. Avoid the extra pass for ordinary Euclidean distances.
#[inline]
fn lp_norm(values: impl Iterator<Item = f64> + Clone, p: f64) -> f64 {
    if p == 1.0 {
        return values.sum();
    }
    if p == 2.0 {
        let squares: f64 = values.clone().map(|x| x * x).sum();
        if squares.is_normal() {
            return squares.sqrt();
        }
    }
    let largest = values.clone().fold(0.0_f64, f64::max);
    if p.is_infinite() || largest == 0.0 || !largest.is_finite() {
        return largest;
    }
    let scaled = values.map(|x| x / largest);
    if p == 2.0 {
        largest * scaled.map(|x| x * x).sum::<f64>().sqrt()
    } else {
        largest * scaled.map(|x| x.powf(p)).sum::<f64>().powf(1.0 / p)
    }
}

/// KSG-2 must measure each projected boundary with exactly the norm
/// used by the search and the subsequent radius count.
#[inline]
pub(crate) fn lp_distance(a: &[f64], b: &[f64], p: f64) -> f64 {
    Metric::Lp(p).distance(a, b)
}

#[derive(Clone, Copy, Debug)]
enum Metric {
    Lp(f64),
    // KSG joint distance is the maximum of the marginal distances.
    // The two offsets delimit up to three consecutive coordinate groups.
    Product { p: f64, first: usize, second: usize },
}

impl Metric {
    fn product(p: f64, first: usize, second: usize) -> Self {
        if p.is_infinite() {
            Metric::Lp(p)
        } else {
            Metric::Product { p, first, second }
        }
    }

    /// Use the same norm for point distances and the nearest and farthest
    /// corners of bounding boxes. The caller supplies absolute differences.
    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        match self {
            Metric::Lp(p) => lp_norm((0..dim).map(&diff), p),
            Metric::Product { p, first, second } => {
                let dist = |i, j| lp_norm((i..j).map(&diff), p);
                dist(0, first)
                    .max(dist(first, second))
                    .max(dist(second, dim))
            }
        }
    }

    #[inline]
    fn distance(self, a: &[f64], b: &[f64]) -> f64 {
        self.norm(a.len(), |i| (a[i] - b[i]).abs())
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
            Self::build_recursive(
                &pts, dim, &mut idx, 0, n_points, bbox_min, bbox_max, &mut nodes,
            )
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
        let mut split_val = bbox_min[split_dim].midpoint(bbox_max[split_dim]);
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
    fn bbox_min_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: Metric) -> f64 {
        metric.norm(q.len(), |d| {
            let v = q[d];
            if v < bmin[d] {
                bmin[d] - v
            } else if v > bmax[d] {
                v - bmax[d]
            } else {
                0.0
            }
        })
    }

    #[inline]
    fn bbox_max_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: Metric) -> f64 {
        metric.norm(q.len(), |d| {
            (q[d] - bmin[d]).abs().max((q[d] - bmax[d]).abs())
        })
    }

    /// Query the `k` nearest neighbors of a single point `q` under Minkowski `p`-norm.
    /// Returns sorted `(distances, orig_indices)` of length `k`.
    pub fn query_one_knn(&self, q: &[f64], k: usize, p: f64) -> (Vec<f64>, Vec<usize>) {
        self.query_one_metric(q, k, Metric::Lp(p))
    }

    fn query_one_metric(&self, q: &[f64], k: usize, metric: Metric) -> (Vec<f64>, Vec<usize>) {
        let k_eff = k.min(self.n_points);
        // Keep a small sorted buffer of (distance, orig_idx), size <= k_eff.
        // For typical k (1..32), a tiny sorted Vec beats BinaryHeap due to zero indirection.
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k_eff + 1);
        self.knn_search(self.root, q, k_eff, metric, &mut best);

        let dists: Vec<f64> = best.iter().map(|&(rd, _)| rd).collect();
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
                    let rd = metric.distance(q, pt);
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
                    let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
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
                let plane_dist = (q[*split_dim] - *split_val).abs();
                if best.len() < k || (k > 0 && plane_dist <= best[k - 1].0) {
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
        self.query_batch_metric(queries, k, Metric::Lp(p))
    }

    pub(crate) fn query_product_knn(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
        p: f64,
        first: usize,
        second: usize,
    ) -> (Array2<f64>, Array2<usize>) {
        self.query_batch_metric(queries, k, Metric::product(p, first, second))
    }

    fn query_batch_metric(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
        metric: Metric,
    ) -> (Array2<f64>, Array2<usize>) {
        let (dim, n_q) = queries.dim();
        let results: Vec<(Vec<f64>, Vec<usize>)> = (0..n_q)
            .into_par_iter()
            .map(|i| {
                let mut q = vec![0.0; dim];
                for d in 0..dim {
                    q[d] = queries[[d, i]];
                }
                self.query_one_metric(&q, k, metric)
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

    /// Compare the distance itself on open KSG-1 balls and closed
    /// KSG-2 and sample-entropy balls. Re-exponentiating the radius
    /// can move boundary points to the wrong side of the test.
    fn count_ball_node<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: Metric,
    ) -> usize {
        let inside = |d: f64| if STRICT { d < radius } else { d <= radius };
        match &self.nodes[node_idx] {
            Node::Leaf { start, end } => {
                let dim = self.dim;
                let mut cnt = 0;
                for pos in *start..*end {
                    let pt = &self.coords[pos * dim..(pos + 1) * dim];
                    if inside(metric.distance(q, pt)) {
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
                let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                if !inside(min_d) {
                    return 0;
                }
                let max_d = Self::bbox_max_dist(q, bbox_min, bbox_max, metric);
                if inside(max_d) {
                    return self.subtree_size(node_idx);
                }
                self.count_ball_node::<STRICT>(*left, q, radius, metric)
                    + self.count_ball_node::<STRICT>(*right, q, radius, metric)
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
        self.count_product_radii(queries, eps, strict, exclude_self, p, queries.nrows())
    }

    pub(crate) fn count_product_radii(
        &self,
        queries: &ArrayView2<f64>,
        eps: &[f64],
        strict: bool,
        exclude_self: bool,
        p: f64,
        first: usize,
    ) -> Vec<usize> {
        let (dim, n_q) = queries.dim();
        let metric = if first == dim {
            Metric::Lp(p)
        } else {
            Metric::product(p, first, dim)
        };
        (0..n_q)
            .into_par_iter()
            .map(|i| {
                let r = eps[i];
                if r.is_nan() || r < 0.0 || (strict && r == 0.0) {
                    return 0;
                }
                let mut q = vec![0.0; dim];
                for d in 0..dim {
                    q[d] = queries[[d, i]];
                }
                if q.iter().any(|x| x.is_nan()) {
                    return 0;
                }
                let cnt = if strict {
                    self.count_ball_node::<true>(self.root, &q, r, metric)
                } else {
                    self.count_ball_node::<false>(self.root, &q, r, metric)
                };
                if exclude_self {
                    cnt.saturating_sub(1)
                } else {
                    cnt
                }
            })
            .collect()
    }

    /// Count total pairs `(i, j)` with `dist(query_tree[i], self[j]) <= r` under Minkowski `p`.
    pub fn count_neighbors_from_rows(
        &self,
        query_rows: &[f64],
        n_queries: usize,
        r: f64,
        p: f64,
    ) -> u64 {
        if r.is_nan() || r < 0.0 || n_queries == 0 || self.n_points == 0 {
            return 0;
        }
        let dim = self.dim;
        let metric = Metric::Lp(p);
        (0..n_queries)
            .into_par_iter()
            .map(|i| {
                let q = &query_rows[i * dim..(i + 1) * dim];
                if q.iter().any(|x| x.is_nan()) {
                    return 0;
                }
                self.count_ball_node::<false>(self.root, q, r, metric) as u64
            })
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn template_and_ksg_radius_boundaries() {
        let data = ndarray::array![[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]];
        let tree = KdTree::from_cols(&data.view());
        // Squaring sqrt(3) rounds down. A closed ball must still include
        // the neighbor at exactly the distance reported by the tree.
        let r = 3.0_f64.sqrt();
        let (distances, _) = tree.query_batch_knn(&data.view(), 2, 2.0);
        assert_eq!(distances[[0, 1]], r);
        let count = |strict| tree.count_within_radii(&data.view(), &[r, r], strict, true, 2.0);
        assert_eq!(count(true), [0, 0]);
        assert_eq!(count(false), [1, 1]);
        assert_eq!(tree.count_neighbors_from_rows(&[0.0; 3], 1, r, 2.0), 2);
        for scale in [1e-180, 1.0, 1e180] {
            for p in [1.5, 2.0, 6.0, 2000.0] {
                let distance = lp_distance(&[0.0; 3], &[scale; 3], p);
                assert!((distance / scale - 3.0_f64.powf(1.0 / p)).abs() < 1e-14);
            }
        }
    }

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
