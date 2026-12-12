use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

const LEAF_SIZE: usize = 16;

/// Inputs are absolute coordinate differences. Scaling by the largest
/// entry keeps the powers representable even when the norm is very large
/// or very small. Avoid the extra pass for ordinary Euclidean distances.
#[inline]
fn lp_norm(mut values: impl ExactSizeIterator<Item = f64> + Clone, p: f64) -> f64 {
    if values.len() <= 1 {
        return values.next().unwrap_or(0.0);
    }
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
    Lp(p).distance(a, b)
}

/// Point distances and both bounds of a search box must use the same norm.
/// Dispatch once per batch so the common max norm needs no general Lp
/// arithmetic or runtime metric checks while traversing the tree.
trait Norm: Copy + Sync {
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64;

    #[inline]
    fn distance(self, a: &[f64], b: &[f64]) -> f64 {
        self.norm(a.len(), |i| (a[i] - b[i]).abs())
    }
}

#[derive(Clone, Copy)]
struct Lp(f64);

impl Norm for Lp {
    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        lp_norm((0..dim).map(&diff), self.0)
    }
}

/// KSG joint distance is the maximum of the marginal distances.
/// The two offsets delimit up to three consecutive coordinate groups.
#[derive(Clone, Copy)]
struct Product {
    p: f64,
    first: usize,
    second: usize,
}

impl Norm for Product {
    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        let dist = |i, j| lp_norm((i..j).map(&diff), self.p);
        let d = dist(0, self.first).max(dist(self.first, self.second));
        if self.second == dim {
            d
        } else {
            d.max(dist(self.second, dim))
        }
    }
}

#[derive(Clone, Copy)]
struct Chebyshev;

impl Norm for Chebyshev {
    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        // The small dimensions dominate marginal and template searches.
        if dim == 2 {
            return diff(0).max(diff(1));
        }
        if dim == 3 {
            return diff(0).max(diff(1)).max(diff(2));
        }
        let mut largest = 0.0;
        for i in 0..dim {
            let d = diff(i);
            if d > largest {
                largest = d;
            }
        }
        largest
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
        count: usize,
        bbox_min: Box<[f64]>,
        bbox_max: Box<[f64]>,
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

        let root = Self::build_recursive(&pts, dim, &mut idx, 0, n_points, &mut nodes);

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

    fn build_recursive(
        pts: &[f64],
        dim: usize,
        idx: &mut [usize],
        start: usize,
        end: usize,
        nodes: &mut Vec<Node>,
    ) -> usize {
        let count = end - start;
        if count <= LEAF_SIZE {
            let id = nodes.len();
            nodes.push(Node::Leaf { start, end });
            return id;
        }

        // Only internal nodes need bounds. Scan one axis at a time so
        // both extrema can stay in registers throughout the inner loop.
        let mut bbox_min = Vec::with_capacity(dim);
        let mut bbox_max = Vec::with_capacity(dim);
        let mut split_dim = 0;
        let mut max_spread = -1.0_f64;
        for d in 0..dim {
            let mut min = f64::INFINITY;
            let mut max = f64::NEG_INFINITY;
            for &i in &idx[start..end] {
                let v = pts[i * dim + d];
                if v < min {
                    min = v;
                }
                if v > max {
                    max = v;
                }
            }
            bbox_min.push(min);
            bbox_max.push(max);
            let spread = max - min;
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

        let node_id = nodes.len();
        nodes.push(Node::Leaf { start: 0, end: 0 }); // placeholder

        let left = Self::build_recursive(pts, dim, idx, start, left_i, nodes);
        let right = Self::build_recursive(pts, dim, idx, left_i, end, nodes);

        nodes[node_id] = Node::Internal {
            split_dim,
            split_val,
            left,
            right,
            count,
            bbox_min: bbox_min.into_boxed_slice(),
            bbox_max: bbox_max.into_boxed_slice(),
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
    fn bbox_min_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: impl Norm) -> f64 {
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
    fn bbox_max_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: impl Norm) -> f64 {
        metric.norm(q.len(), |d| {
            (q[d] - bmin[d]).abs().max((q[d] - bmax[d]).abs())
        })
    }

    /// Query the `k` nearest neighbors of a single point `q` under Minkowski `p`-norm.
    /// Returns sorted `(distances, orig_indices)` of length `k`.
    pub fn query_one_knn(&self, q: &[f64], k: usize, p: f64) -> (Vec<f64>, Vec<usize>) {
        let k_eff = k.min(self.n_points);
        if k_eff == 0 {
            return (Vec::new(), Vec::new());
        }
        // Keep a small sorted buffer of (distance, orig_idx), size <= k_eff.
        // For typical k (1..32), a tiny sorted Vec beats BinaryHeap due to zero indirection.
        let mut best: Vec<(f64, usize)> = Vec::with_capacity(k_eff);
        if p.is_infinite() {
            self.knn_search(self.root, q, k_eff, Chebyshev, &mut best);
        } else {
            self.knn_search(self.root, q, k_eff, Lp(p), &mut best);
        }

        let dists: Vec<f64> = best.iter().map(|&(rd, _)| rd).collect();
        let idxs: Vec<usize> = best.iter().map(|&(_, i)| i).collect();
        (dists, idxs)
    }

    fn knn_search(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: impl Norm,
        best: &mut Vec<(f64, usize)>,
    ) {
        match &self.nodes[node_idx] {
            Node::Leaf { start, end } => {
                let dim = self.dim;
                for pos in *start..*end {
                    let pt = &self.coords[pos * dim..(pos + 1) * dim];
                    let rd = metric.distance(q, pt);
                    let orig = self.orig_indices[pos];
                    if best.len() == k {
                        let worst = best[k - 1];
                        if rd > worst.0 || (rd == worst.0 && orig >= worst.1) {
                            continue;
                        }
                        best.pop();
                    }
                    let insert_at = best.partition_point(|&(d, idx)| {
                        d.total_cmp(&rd).then_with(|| idx.cmp(&orig)).is_lt()
                    });
                    best.insert(insert_at, (rd, orig));
                }
            }
            Node::Internal {
                split_dim,
                split_val,
                left,
                right,
                bbox_min,
                bbox_max,
                ..
            } => {
                if best.len() == k {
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
                if best.len() < k || plane_dist <= best[k - 1].0 {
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
        if p.is_infinite() {
            self.query_batch(queries, k, Chebyshev)
        } else {
            self.query_batch(queries, k, Lp(p))
        }
    }

    pub(crate) fn query_product_knn(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
        p: f64,
        first: usize,
        second: usize,
    ) -> (Array2<f64>, Array2<usize>) {
        if p.is_infinite() {
            self.query_batch(queries, k, Chebyshev)
        } else {
            self.query_batch(queries, k, Product { p, first, second })
        }
    }

    fn query_batch(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
        metric: impl Norm,
    ) -> (Array2<f64>, Array2<usize>) {
        let (dim, n_q) = queries.dim();
        let k_eff = k.min(self.n_points);
        let mut dists = Array2::zeros((n_q, k));
        let mut idxs = Array2::zeros((n_q, k));
        if k_eff == 0 {
            return (dists, idxs);
        }

        // Reuse scratch space across a worker's queries and write each
        // sorted result straight to its destination, including for strided inputs.
        dists
            .as_slice_mut()
            .unwrap()
            .par_chunks_mut(k)
            .zip(idxs.as_slice_mut().unwrap().par_chunks_mut(k))
            .enumerate()
            .for_each_init(
                || (vec![0.0; dim], Vec::with_capacity(k_eff)),
                |(q, best), (i, (ds, ids))| {
                    for d in 0..dim {
                        q[d] = queries[[d, i]];
                    }
                    best.clear();
                    self.knn_search(self.root, q, k_eff, metric, best);
                    for (j, &(distance, index)) in best.iter().enumerate() {
                        ds[j] = distance;
                        ids[j] = index;
                    }
                },
            );
        (dists, idxs)
    }

    /// Distances alone, in the original order of the query samples.
    /// WKV uses a different reference tree for its cross-sample term.
    pub(crate) fn kth_distances(&self, queries: &Self, k: usize, p: f64) -> Vec<f64> {
        if p.is_infinite() {
            self.kth_by(queries, k, Chebyshev)
        } else {
            self.kth_by(queries, k, Lp(p))
        }
    }

    pub(crate) fn kth_product_distances(
        &self,
        k: usize,
        p: f64,
        first: usize,
        second: usize,
    ) -> Vec<f64> {
        if p.is_infinite() {
            self.kth_by(self, k, Chebyshev)
        } else {
            self.kth_by(self, k, Product { p, first, second })
        }
    }

    fn kth_by(&self, queries: &Self, k: usize, metric: impl Norm) -> Vec<f64> {
        debug_assert_eq!(queries.dim, self.dim);
        if k == 0 || k > self.n_points {
            return vec![0.0; queries.n_points];
        }

        // Query nearby points together. The estimators only consume the
        // final distance, so avoid allocating two n-by-k result matrices.
        let radii: Vec<f64> = (0..queries.n_points)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(k),
                |best, pos| {
                    let q = &queries.coords[pos * self.dim..(pos + 1) * self.dim];
                    best.clear();
                    self.knn_search(self.root, q, k, metric, best);
                    best[k - 1].0
                },
            )
            .collect();
        queries.original_order(&radii)
    }

    fn original_order<T: Default + Copy>(&self, values: &[T]) -> Vec<T> {
        let mut ordered = vec![T::default(); self.n_points];
        for (&idx, &value) in self.orig_indices.iter().zip(values) {
            ordered[idx] = value;
        }
        ordered
    }

    /// Compare the distance itself on open KSG-1 balls and closed
    /// KSG-2 and sample-entropy balls. Re-exponentiating the radius
    /// can move boundary points to the wrong side of the test.
    fn count_ball_node<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: impl Norm,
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
                count,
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
                    return *count;
                }
                self.count_ball_node::<STRICT>(*left, q, radius, metric)
                    + self.count_ball_node::<STRICT>(*right, q, radius, metric)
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
        if p.is_infinite() {
            self.count_radii(queries, eps, strict, exclude_self, Chebyshev)
        } else {
            self.count_radii(queries, eps, strict, exclude_self, Lp(p))
        }
    }

    fn count_radii(
        &self,
        queries: &ArrayView2<f64>,
        eps: &[f64],
        strict: bool,
        exclude_self: bool,
        metric: impl Norm,
    ) -> Vec<usize> {
        let (dim, n_q) = queries.dim();
        (0..n_q)
            .into_par_iter()
            .map_init(
                || vec![0.0; dim],
                |q, i| {
                    let r = eps[i];
                    if r.is_nan() || r < 0.0 || (strict && r == 0.0) {
                        return 0;
                    }
                    for d in 0..dim {
                        q[d] = queries[[d, i]];
                    }
                    if q.iter().any(|x| x.is_nan()) {
                        return 0;
                    }
                    let cnt = if strict {
                        self.count_ball_node::<true>(self.root, q, r, metric)
                    } else {
                        self.count_ball_node::<false>(self.root, q, r, metric)
                    };
                    if exclude_self {
                        cnt.saturating_sub(1)
                    } else {
                        cnt
                    }
                },
            )
            .collect()
    }

    /// Count neighbors of the indexed points, excluding each point itself.
    /// In one dimension every Lp distance is the absolute difference.
    pub(crate) fn marginal_counts(
        points: &ArrayView2<f64>,
        eps: &[f64],
        strict: bool,
        p: f64,
    ) -> Vec<usize> {
        if points.nrows() == 1 {
            let row = points.row(0);
            let mut sorted = row.to_vec();
            sorted.sort_unstable_by(f64::total_cmp);
            return (0..row.len())
                .into_par_iter()
                .map(|i| {
                    let x = row[i];
                    let r = eps[i];
                    // Compare the differences themselves. Forming x ± r
                    // first can round a tied boundary to the wrong side.
                    let (lo, hi) = if strict {
                        (
                            sorted.partition_point(|&v| x - v >= r),
                            sorted.partition_point(|&v| v - x < r),
                        )
                    } else {
                        (
                            sorted.partition_point(|&v| x - v > r),
                            sorted.partition_point(|&v| v - x <= r),
                        )
                    };
                    hi.saturating_sub(lo + 1)
                })
                .collect();
        }
        let tree = Self::from_cols(points);
        if p.is_infinite() {
            tree.marginal_by(eps, strict, Chebyshev)
        } else {
            tree.marginal_by(eps, strict, Lp(p))
        }
    }

    /// KSG conditional MI projects the joint radius onto Z, XZ and YZ.
    /// The Z projection alone has an empty first group.
    pub(crate) fn product_counts(
        points: &ArrayView2<f64>,
        eps: &[f64],
        p: f64,
        first: usize,
    ) -> Vec<usize> {
        let second = points.nrows();
        if p.is_infinite() || first == 0 || first == second {
            return Self::marginal_counts(points, eps, true, p);
        }
        Self::from_cols(points).marginal_by(eps, true, Product { p, first, second })
    }

    fn marginal_by(&self, eps: &[f64], strict: bool, metric: impl Norm) -> Vec<usize> {
        let counts: Vec<usize> = (0..self.n_points)
            .into_par_iter()
            .map(|pos| {
                let q = &self.coords[pos * self.dim..(pos + 1) * self.dim];
                let r = eps[self.orig_indices[pos]];
                let count = if strict {
                    self.count_ball_node::<true>(self.root, q, r, metric)
                } else {
                    self.count_ball_node::<false>(self.root, q, r, metric)
                };
                count.saturating_sub(1)
            })
            .collect();
        self.original_order(&counts)
    }

    pub(crate) fn count_self_pairs(&self, r: f64, p: f64) -> u64 {
        self.count_neighbors_from_rows(&self.coords, self.n_points, r, p)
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
        if p.is_infinite() {
            self.count_rows(query_rows, n_queries, r, Chebyshev)
        } else {
            self.count_rows(query_rows, n_queries, r, Lp(p))
        }
    }

    fn count_rows(&self, query_rows: &[f64], n_queries: usize, r: f64, metric: impl Norm) -> u64 {
        let dim = self.dim;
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
    fn tree_order_queries_match_full_search_on_strided_and_tied_points() {
        let data = Array2::from_shape_fn((4, 97), |(d, i)| ((7 * i + d * i * i) % 29) as f64);
        let points = data.view();
        let queries = data.slice(ndarray::s![.., ..;-2]);
        let tree = KdTree::from_cols(&points);
        let query_tree = KdTree::from_cols(&queries);
        for p in [1.0, 1.5, 2.0, f64::INFINITY] {
            let k = 7;
            let (ds, ids) = tree.query_batch_knn(&queries, k, p);
            let kth = tree.kth_distances(&query_tree, k, p);
            for (i, q) in queries.columns().into_iter().enumerate() {
                let mut expected: Vec<_> = points
                    .columns()
                    .into_iter()
                    .enumerate()
                    .map(|(j, x)| (lp_distance(&q.to_vec(), &x.to_vec(), p), j))
                    .collect();
                expected.sort_by(|a, b| a.partial_cmp(b).unwrap());
                assert_eq!(kth[i], expected[k - 1].0);
                for j in 0..k {
                    assert_eq!((ds[[i, j]], ids[[i, j]]), expected[j]);
                }
            }
            let grouped = tree.kth_product_distances(k, p, 1, 3);
            let (ds, _) = tree.query_product_knn(&points, k, p, 1, 3);
            assert_eq!(grouped, ds.column(k - 1).to_vec());
            for strict in [true, false] {
                assert_eq!(
                    KdTree::marginal_counts(&points, &grouped, strict, p),
                    tree.count_within_radii(&points, &grouped, strict, true, p)
                );
            }
        }
        let (ds, ids) = tree.query_batch_knn(&queries, 0, 2.0);
        assert_eq!(ds.dim(), (queries.ncols(), 0));
        assert_eq!(ids.dim(), ds.dim());
    }

    #[test]
    fn scalar_counts_compare_differences_at_rounded_boundaries() {
        // For q = 1 and r = 2^-53, q + r rounds to q. A search on the
        // rounded endpoint could drop valid matches, including duplicates.
        let half_ulp = f64::EPSILON / 2.0;
        let points = ndarray::array![[1.0, 1.0, 1.0 - half_ulp, -1.0, -0.0, 0.0, 1e180, -1e180]];
        let x = points.row(0);
        for r in [0.0, half_ulp, 1.0, 1e180, f64::INFINITY] {
            for strict in [true, false] {
                let eps = vec![r; x.len()];
                let expected: Vec<_> = (0..x.len())
                    .map(|i| {
                        (0..x.len())
                            .filter(|&j| {
                                let d = (x[i] - x[j]).abs();
                                i != j && if strict { d < r } else { d <= r }
                            })
                            .count()
                    })
                    .collect();
                for p in [1.0, 1.5, 2.0, f64::INFINITY] {
                    assert_eq!(
                        KdTree::marginal_counts(&points.view(), &eps, strict, p),
                        expected
                    );
                }
            }
        }
    }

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
