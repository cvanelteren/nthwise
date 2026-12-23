use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

const LEAF_SIZE: usize = 16;
// Fixed-stride radius scans amortize traversal over more points.
// Keep nearest-neighbor leaves small to limit candidate comparisons.
const COUNT_LEAF_SIZE: usize = 48;

/// KSG distinguishes a point on the boundary from a point one ulp
/// inside it. The same multiset of nonnegative powers must therefore
/// give the same radius in any order, including in the leaf scans.
#[inline]
fn sum_powers(mut values: impl ExactSizeIterator<Item = f64>) -> f64 {
    match values.len() {
        0..=2 => values.sum(),
        3 => {
            let a = values.next().unwrap();
            let b = values.next().unwrap();
            let c = values.next().unwrap();
            if a.is_nan() || b.is_nan() || c.is_nan() {
                return f64::NAN;
            }
            // A query inside one of the box intervals leaves at most
            // two nonzero terms. Their sum is already order independent.
            if a == 0.0 || b == 0.0 || c == 0.0 {
                return a + b + c;
            }
            let (lo, hi) = (a.min(b), a.max(b));
            crate::core_math::compensated_sum([lo.min(c), hi.min(c).max(lo), hi.max(c)])
        }
        _ => {
            let mut short = [0.0; 16];
            let mut long;
            let terms = if values.len() <= short.len() {
                &mut short[..values.len()]
            } else {
                long = vec![0.0; values.len()];
                long.as_mut_slice()
            };
            for (term, x) in terms.iter_mut().zip(values) {
                *term = x;
            }
            terms.sort_unstable_by(f64::total_cmp);
            crate::core_math::compensated_sum(terms.iter().copied())
        }
    }
}

/// Inputs are absolute coordinate differences. Avoid the scaling pass
/// for ordinary Euclidean distances.
#[inline]
pub(crate) fn lp_norm(mut values: impl ExactSizeIterator<Item = f64> + Clone, p: f64) -> f64 {
    if values.len() <= 1 {
        return values.next().unwrap_or(0.0);
    }
    if p == 1.0 {
        return sum_powers(values);
    }
    if p == 2.0 {
        // Only take the unscaled square-sum path when squares >= dim * 1e-285
        // and finite, so individual subnormal squares (<= 2.225e-308) can never
        // sum back into the normal range with lost precision and cause a
        // non-monotonic jump against scaled_norm.
        let dim = values.len();
        let min_safe_sq = (dim as f64) * 1.0e-285;
        if dim == 2 {
            let mut pair = values.clone();
            let x = pair.next().unwrap();
            let y = pair.next().unwrap();
            let sq = x * x + y * y;
            if (sq >= min_safe_sq && sq.is_finite()) || (x == 0.0 && y == 0.0) {
                return sq.sqrt();
            }
            return scaled_norm(values, p);
        }
        let squares = sum_powers(values.clone().map(|x| x * x));
        if squares >= min_safe_sq && squares.is_finite() {
            return squares.sqrt();
        }
    }
    scaled_norm(values, p)
}

#[inline(never)]
fn scaled_norm(values: impl ExactSizeIterator<Item = f64> + Clone, p: f64) -> f64 {
    let mut largest = 0.0_f64;
    let mut active = 0usize;
    for v in values.clone() {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > largest {
            largest = v;
        }
        if v != 0.0 {
            active += 1;
        }
    }
    // A one-axis distance is identical to its scalar projection.
    // Taking a noninteger power and its inverse can shift that tie.
    if p.is_infinite() || active <= 1 || !largest.is_finite() {
        return largest;
    }
    if p == 2.0 {
        // Scaling by a coordinate can round equal squared lengths in
        // opposite directions. KSG counts points strictly inside a ball.
        let unit = crate::core_math::binary_unit(largest);
        let raw = unit * sum_powers(values.map(|x| (x / unit).powi(2))).sqrt();
        return if raw.is_nan() { f64::NAN } else { raw.max(largest) };
    }
    // Choose an even binary exponent so equal sums of integer or
    // half-integer powers stay equal. Scaled values are below four.
    // For very large p, keep every power bounded by one instead.
    let unit = if p <= 256.0 && largest.is_normal() {
        let base = crate::core_math::binary_unit(largest);
        if (base.to_bits() >> 52) & 1 == 0 {
            base * 0.5
        } else {
            base
        }
    } else {
        largest
    };
    let sum = sum_powers(values.map(|x| (x / unit).powf(p)));
    let root = sum.powf(1.0 / p);
    // Correct rounding of 1/p, e.g. 216^(1/3) just below 6, for
    // comparisons with a one-dimensional marginal.
    let root = if p <= 256.0 {
        root + (sum - root.powf(p)) * (root / sum / p)
    } else {
        root
    };
    let raw = unit * root;
    // Every Lp norm satisfies ||v||_p >= max_i |v_i|. Clamp to largest so
    // non-exact powf/root rounding on a tiny second coordinate never drops
    // below a one-axis projection.
    if raw.is_nan() {
        f64::NAN
    } else {
        raw.max(largest)
    }
}

#[inline]
fn max_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// Widen a bounding-box distance slightly for finite Lp norms so non-exact
/// libm powf/root rounding can never falsely prune or bulk-accept a subtree.
#[inline]
fn widen_lp_bound(d: f64, upper: bool) -> f64 {
    if !d.is_finite() || d == 0.0 {
        return d;
    }
    const SLACK: f64 = 64.0 * f64::EPSILON;
    if upper {
        let scaled = d * (1.0 + SLACK);
        if scaled > d {
            scaled
        } else {
            f64::from_bits(d.to_bits().saturating_add(4))
        }
    } else {
        let scaled = d * (1.0 - SLACK);
        if scaled < d {
            scaled
        } else {
            f64::from_bits(d.to_bits().saturating_sub(4))
        }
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
pub(crate) trait Norm: Copy + Sync {
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64;

    /// Signed distance along one axis, also used to locate the
    /// query relative to the endpoints of a search box.
    #[inline]
    fn gap(self, q: f64, target: f64) -> f64 {
        q - target
    }

    /// Enlarge a bound if the pointwise test retains extra precision.
    #[inline]
    fn bound(self, d: f64, _dim: usize, _upper: bool) -> f64 {
        d
    }

    // A fixed-stride scan can handle a whole leaf at once. All other
    // cases use the pointwise distance, including scaled finite norms.
    #[inline]
    fn count_leaf<const STRICT: bool>(self, _points: &[f64], _q: &[f64], _r: f64) -> Option<usize> {
        None
    }

    /// Vectorized Structure-of-Arrays leaf counter (`len` points, `dim`
    /// contiguous axis slices of length `len`).
    #[inline]
    fn count_leaf_soa<const STRICT: bool>(
        self,
        _soa: &[f64],
        _aos: &[f64],
        _len: usize,
        _q: &[f64],
        _r: f64,
        _all_finite: bool,
    ) -> Option<usize> {
        None
    }

    /// Vectorized Structure-of-Arrays leaf scan for k-NN search.
    /// Returns `true` if handled, `false` to fall back to the scalar AoS loop.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn knn_leaf_soa(
        self,
        _soa: &[f64],
        _aos: &[f64],
        _orig_indices: &[usize],
        _len: usize,
        _q: &[f64],
        _k: usize,
        _all_finite: bool,
        _best: &mut Vec<(f64, usize)>,
    ) -> bool {
        false
    }

    #[inline]
    fn distance(self, a: &[f64], b: &[f64]) -> f64 {
        self.norm(a.len(), |i| self.gap(a[i], b[i]).abs())
    }
}

#[derive(Clone, Copy)]
struct Euclidean;

impl Norm for Euclidean {
    #[inline(always)]
    fn bound(self, d: f64, _dim: usize, upper: bool) -> f64 {
        widen_lp_bound(d, upper)
    }

    #[inline(always)]
    fn count_leaf_soa<const STRICT: bool>(
        self,
        soa: &[f64],
        aos: &[f64],
        len: usize,
        q: &[f64],
        r: f64,
        all_finite: bool,
    ) -> Option<usize> {
        if !all_finite {
            return None;
        }
        match q.len() {
            2 => count_euclidean_soa_fixed::<2, STRICT>(soa, aos, len, q, r),
            3 => count_euclidean_soa_fixed::<3, STRICT>(soa, aos, len, q, r),
            4 => count_euclidean_soa_fixed::<4, STRICT>(soa, aos, len, q, r),
            d if d >= 2 => count_euclidean_soa_general::<STRICT>(soa, aos, len, q, r),
            _ => None,
        }
    }

    #[inline(always)]
    fn knn_leaf_soa(
        self,
        soa: &[f64],
        aos: &[f64],
        orig_indices: &[usize],
        len: usize,
        q: &[f64],
        k: usize,
        all_finite: bool,
        best: &mut Vec<(f64, usize)>,
    ) -> bool {
        if !all_finite || best.len() < k {
            return false;
        }
        match q.len() {
            2 => knn_euclidean_soa_fixed::<2>(soa, aos, orig_indices, len, q, k, best),
            3 => knn_euclidean_soa_fixed::<3>(soa, aos, orig_indices, len, q, k, best),
            4 => knn_euclidean_soa_fixed::<4>(soa, aos, orig_indices, len, q, k, best),
            d if d >= 2 => knn_euclidean_soa_general(soa, aos, orig_indices, len, q, k, best),
            _ => false,
        }
    }

    #[inline(always)]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        match dim {
            0 => 0.0,
            1 => diff(0),
            2 => {
                let x = diff(0);
                let y = diff(1);
                let sq = x * x + y * y;
                if (sq >= 2.0e-285 && sq.is_finite()) || (x == 0.0 && y == 0.0) {
                    sq.sqrt()
                } else {
                    scaled_norm((0..2).map(&diff), 2.0)
                }
            }
            3 => {
                let a = diff(0);
                let b = diff(1);
                let c = diff(2);
                if a == 0.0 && b == 0.0 && c == 0.0 {
                    return 0.0;
                }
                let a2 = a * a;
                let b2 = b * b;
                let c2 = c * c;
                let fast = a2 + b2 + c2;
                if fast >= 3.0e-285 && fast.is_finite() {
                    // Preserve exact order-independent sum_powers semantics.
                    let s = if a2 == 0.0 || b2 == 0.0 || c2 == 0.0 {
                        fast
                    } else {
                        let (lo, hi) = (a2.min(b2), a2.max(b2));
                        crate::core_math::compensated_sum([
                            lo.min(c2),
                            hi.min(c2).max(lo),
                            hi.max(c2),
                        ])
                    };
                    s.sqrt()
                } else {
                    scaled_norm((0..3).map(&diff), 2.0)
                }
            }
            _ => lp_norm((0..dim).map(&diff), 2.0),
        }
    }
}

#[derive(Clone, Copy)]
struct Lp(f64);

impl Norm for Lp {
    #[inline]
    fn bound(self, d: f64, _dim: usize, upper: bool) -> f64 {
        if self.0.is_finite() {
            widen_lp_bound(d, upper)
        } else {
            d
        }
    }

    #[inline(always)]
    fn count_leaf_soa<const STRICT: bool>(
        self,
        soa: &[f64],
        aos: &[f64],
        len: usize,
        q: &[f64],
        r: f64,
        all_finite: bool,
    ) -> Option<usize> {
        if self.0 != 2.0 || !all_finite {
            return None;
        }
        match q.len() {
            2 => count_euclidean_soa_fixed::<2, STRICT>(soa, aos, len, q, r),
            3 => count_euclidean_soa_fixed::<3, STRICT>(soa, aos, len, q, r),
            4 => count_euclidean_soa_fixed::<4, STRICT>(soa, aos, len, q, r),
            d if d >= 2 => count_euclidean_soa_general::<STRICT>(soa, aos, len, q, r),
            _ => None,
        }
    }

    #[inline(always)]
    fn knn_leaf_soa(
        self,
        soa: &[f64],
        aos: &[f64],
        orig_indices: &[usize],
        len: usize,
        q: &[f64],
        k: usize,
        all_finite: bool,
        best: &mut Vec<(f64, usize)>,
    ) -> bool {
        if self.0 != 2.0 || !all_finite || best.len() < k {
            return false;
        }
        match q.len() {
            2 => knn_euclidean_soa_fixed::<2>(soa, aos, orig_indices, len, q, k, best),
            3 => knn_euclidean_soa_fixed::<3>(soa, aos, orig_indices, len, q, k, best),
            4 => knn_euclidean_soa_fixed::<4>(soa, aos, orig_indices, len, q, k, best),
            d if d >= 2 => knn_euclidean_soa_general(soa, aos, orig_indices, len, q, k, best),
            _ => false,
        }
    }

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
    fn bound(self, d: f64, _dim: usize, upper: bool) -> f64 {
        if self.p.is_finite() {
            widen_lp_bound(d, upper)
        } else {
            d
        }
    }

    #[inline(always)]
    fn knn_leaf_soa(
        self,
        soa: &[f64],
        aos: &[f64],
        orig_indices: &[usize],
        len: usize,
        q: &[f64],
        k: usize,
        all_finite: bool,
        best: &mut Vec<(f64, usize)>,
    ) -> bool {
        if self.p != 2.0 || !all_finite || best.len() < k {
            return false;
        }
        knn_product_l2_soa(self, soa, aos, orig_indices, len, q, k, best)
    }

    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        let dist = |i, j| lp_norm((i..j).map(&diff), self.p);
        let d = max_nan(dist(0, self.first), dist(self.first, self.second));
        if self.second == dim {
            d
        } else {
            max_nan(d, dist(self.second, dim))
        }
    }
}

#[derive(Clone, Copy)]
struct Chebyshev;

impl Norm for Chebyshev {
    #[inline(always)]
    fn count_leaf_soa<const STRICT: bool>(
        self,
        soa: &[f64],
        _aos: &[f64],
        len: usize,
        q: &[f64],
        r: f64,
        all_finite: bool,
    ) -> Option<usize> {
        if !all_finite {
            return None;
        }
        match q.len() {
            1 => Some(count_max_norm_soa_fixed::<1, STRICT>(soa, len, q, r)),
            2 => Some(count_max_norm_soa_fixed::<2, STRICT>(soa, len, q, r)),
            3 => Some(count_max_norm_soa_fixed::<3, STRICT>(soa, len, q, r)),
            4 => Some(count_max_norm_soa_fixed::<4, STRICT>(soa, len, q, r)),
            _ => Some(count_max_norm_soa_general::<STRICT>(soa, len, q, r)),
        }
    }

    #[inline(always)]
    fn knn_leaf_soa(
        self,
        soa: &[f64],
        _aos: &[f64],
        orig_indices: &[usize],
        len: usize,
        q: &[f64],
        k: usize,
        all_finite: bool,
        best: &mut Vec<(f64, usize)>,
    ) -> bool {
        if !all_finite {
            return false;
        }
        match q.len() {
            1 => knn_chebyshev_soa_fixed::<1>(soa, orig_indices, len, q, k, best),
            2 => knn_chebyshev_soa_fixed::<2>(soa, orig_indices, len, q, k, best),
            3 => knn_chebyshev_soa_fixed::<3>(soa, orig_indices, len, q, k, best),
            4 => knn_chebyshev_soa_fixed::<4>(soa, orig_indices, len, q, k, best),
            _ => knn_chebyshev_soa_general(soa, orig_indices, len, q, k, best),
        }
        true
    }

    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        let mut largest = 0.0;
        for i in 0..dim {
            let d = diff(i);
            if d.is_nan() {
                return f64::NAN;
            }
            if d > largest {
                largest = d;
            }
        }
        largest
    }
}

#[inline]
fn insert_knn_candidate(best: &mut Vec<(f64, usize)>, k: usize, rd: f64, orig: usize) {
    if best.len() == k {
        let worst = best[k - 1];
        if rd > worst.0 || (rd == worst.0 && orig >= worst.1) {
            return;
        }
        best.pop();
    }
    let insert_at = best.partition_point(|&(d, idx)| {
        d.total_cmp(&rd).then_with(|| idx.cmp(&orig)).is_lt()
    });
    best.insert(insert_at, (rd, orig));
}

#[inline]
fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Vectorized SoA max-norm (Chebyshev) ball count for fixed small dimensions.
/// Axis-major layout allows contiguous 4-wide (`f64x4` AVX2 / `2 x f64x2` SSE2)
/// loads and branchless mask accumulation with zero register spills.
#[inline(always)]
fn count_max_norm_soa_fixed<const D: usize, const STRICT: bool>(
    soa: &[f64],
    len: usize,
    q: &[f64],
    radius: f64,
) -> usize {
    const W: usize = 4;
    let q: &[f64; D] = q.try_into().unwrap();
    let mut total = 0usize;
    let mut i = 0;
    while i + W <= len {
        let mut inside = [true; W];
        for d in 0..D {
            let qd = q[d];
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = (qd - ax[lane]).abs();
                inside[lane] &= if STRICT { diff < radius } else { diff <= radius };
            }
        }
        total += usize::from(inside[0])
            + usize::from(inside[1])
            + usize::from(inside[2])
            + usize::from(inside[3]);
        i += W;
    }
    while i < len {
        let mut inside = true;
        for d in 0..D {
            let diff = (q[d] - soa[d * len + i]).abs();
            inside &= if STRICT { diff < radius } else { diff <= radius };
        }
        total += usize::from(inside);
        i += 1;
    }
    total
}

/// Vectorized SoA max-norm (Chebyshev) ball count for arbitrary dimension.
#[inline(always)]
fn count_max_norm_soa_general<const STRICT: bool>(
    soa: &[f64],
    len: usize,
    q: &[f64],
    radius: f64,
) -> usize {
    const W: usize = 4;
    let dim = q.len();
    let mut total = 0usize;
    let mut i = 0;
    while i + W <= len {
        let mut inside = [true; W];
        for (d, &qd) in q.iter().enumerate() {
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = (qd - ax[lane]).abs();
                inside[lane] &= if STRICT { diff < radius } else { diff <= radius };
            }
        }
        total += usize::from(inside[0])
            + usize::from(inside[1])
            + usize::from(inside[2])
            + usize::from(inside[3]);
        i += W;
    }
    while i < len {
        let mut inside = true;
        for d in 0..dim {
            let diff = (q[d] - soa[d * len + i]).abs();
            inside &= if STRICT { diff < radius } else { diff <= radius };
        }
        total += usize::from(inside);
        i += 1;
    }
    total
}

/// Vectorized SoA Euclidean (`L_2`) ball count for fixed small dimensions.
/// Uses a tight squared-distance safety band around `radius^2` so almost all
/// points resolve in pure SIMD without `sqrt` or sorting; points inside the
/// boundary band fall back to exact order-independent `Lp(2.0).distance`.
#[inline(always)]
fn count_euclidean_soa_fixed<const D: usize, const STRICT: bool>(
    soa: &[f64],
    aos: &[f64],
    len: usize,
    q: &[f64],
    radius: f64,
) -> Option<usize> {
    let max_safe_r = 0.5 * (f64::MAX / (D as f64)).sqrt();
    if !(radius > 1.0e-140 && radius < max_safe_r) {
        return None;
    }
    const W: usize = 4;
    let q_arr: &[f64; D] = q.try_into().unwrap();
    let limit = radius * radius;
    let band = ((8.0 + 4.0 * D as f64) * f64::EPSILON) * limit;

    let mut total = 0usize;
    let mut i = 0;
    while i + W <= len {
        let mut sq = [0.0f64; W];
        for d in 0..D {
            let qd = q_arr[d];
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = qd - ax[lane];
                sq[lane] += diff * diff;
            }
        }
        let mut any_boundary = false;
        let mut block_cnt = 0usize;
        for lane in 0..W {
            let s = sq[lane];
            any_boundary |= (s - limit).abs() <= band;
            block_cnt += usize::from(s < limit);
        }
        if !any_boundary {
            total += block_cnt;
        } else {
            for lane in 0..W {
                let s = sq[lane];
                if (s - limit).abs() > band {
                    total += usize::from(s < limit);
                } else {
                    let pt = &aos[(i + lane) * D..(i + lane + 1) * D];
                    let d = Lp(2.0).distance(q, pt);
                    total += usize::from(if STRICT { d < radius } else { d <= radius });
                }
            }
        }
        i += W;
    }
    while i < len {
        let mut sq = 0.0f64;
        for d in 0..D {
            let diff = q_arr[d] - soa[d * len + i];
            sq += diff * diff;
        }
        if (sq - limit).abs() > band {
            total += usize::from(sq < limit);
        } else {
            let pt = &aos[i * D..(i + 1) * D];
            let d = Lp(2.0).distance(q, pt);
            total += usize::from(if STRICT { d < radius } else { d <= radius });
        }
        i += 1;
    }
    Some(total)
}

/// Vectorized SoA Euclidean (`L_2`) ball count for arbitrary dimension `>= 2`.
#[inline(always)]
fn count_euclidean_soa_general<const STRICT: bool>(
    soa: &[f64],
    aos: &[f64],
    len: usize,
    q: &[f64],
    radius: f64,
) -> Option<usize> {
    let dim = q.len();
    let max_safe_r = 0.5 * (f64::MAX / (dim as f64)).sqrt();
    if !(radius > 1.0e-140 && radius < max_safe_r) {
        return None;
    }
    const W: usize = 4;
    let limit = radius * radius;
    let band = ((8.0 + 4.0 * dim as f64) * f64::EPSILON) * limit;

    let mut total = 0usize;
    let mut i = 0;
    while i + W <= len {
        let mut sq = [0.0f64; W];
        for (d, &qd) in q.iter().enumerate() {
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = qd - ax[lane];
                sq[lane] += diff * diff;
            }
        }
        let mut any_boundary = false;
        let mut block_cnt = 0usize;
        for lane in 0..W {
            let s = sq[lane];
            any_boundary |= (s - limit).abs() <= band;
            block_cnt += usize::from(s < limit);
        }
        if !any_boundary {
            total += block_cnt;
        } else {
            for lane in 0..W {
                let s = sq[lane];
                if (s - limit).abs() > band {
                    total += usize::from(s < limit);
                } else {
                    let pt = &aos[(i + lane) * dim..(i + lane + 1) * dim];
                    let d = Lp(2.0).distance(q, pt);
                    total += usize::from(if STRICT { d < radius } else { d <= radius });
                }
            }
        }
        i += W;
    }
    while i < len {
        let mut sq = 0.0f64;
        for d in 0..dim {
            let diff = q[d] - soa[d * len + i];
            sq += diff * diff;
        }
        if (sq - limit).abs() > band {
            total += usize::from(sq < limit);
        } else {
            let pt = &aos[i * dim..(i + 1) * dim];
            let d = Lp(2.0).distance(q, pt);
            total += usize::from(if STRICT { d < radius } else { d <= radius });
        }
        i += 1;
    }
    Some(total)
}

/// Vectorized SoA k-NN leaf scan for Chebyshev (`L_inf`) with fixed small dimension.
#[inline(always)]
fn knn_chebyshev_soa_fixed<const D: usize>(
    soa: &[f64],
    orig_indices: &[usize],
    len: usize,
    q: &[f64],
    k: usize,
    best: &mut Vec<(f64, usize)>,
) {
    const W: usize = 4;
    let q_arr: &[f64; D] = q.try_into().unwrap();
    let mut i = 0;
    while i + W <= len {
        let mut dist = [0.0f64; W];
        for d in 0..D {
            let qd = q_arr[d];
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = (qd - ax[lane]).abs();
                dist[lane] = dist[lane].max(diff);
            }
        }
        if best.len() == k {
            let worst_d = best[k - 1].0;
            let any_cand = (dist[0] <= worst_d)
                | (dist[1] <= worst_d)
                | (dist[2] <= worst_d)
                | (dist[3] <= worst_d);
            if !any_cand {
                i += W;
                continue;
            }
        }
        for lane in 0..W {
            insert_knn_candidate(best, k, dist[lane], orig_indices[i + lane]);
        }
        i += W;
    }
    while i < len {
        let mut dist = 0.0f64;
        for d in 0..D {
            dist = dist.max((q_arr[d] - soa[d * len + i]).abs());
        }
        insert_knn_candidate(best, k, dist, orig_indices[i]);
        i += 1;
    }
}

/// Vectorized SoA k-NN leaf scan for Chebyshev (`L_inf`) with arbitrary dimension.
#[inline(always)]
fn knn_chebyshev_soa_general(
    soa: &[f64],
    orig_indices: &[usize],
    len: usize,
    q: &[f64],
    k: usize,
    best: &mut Vec<(f64, usize)>,
) {
    const W: usize = 4;
    let dim = q.len();
    let mut i = 0;
    while i + W <= len {
        let mut dist = [0.0f64; W];
        for (d, &qd) in q.iter().enumerate() {
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = (qd - ax[lane]).abs();
                dist[lane] = dist[lane].max(diff);
            }
        }
        if best.len() == k {
            let worst_d = best[k - 1].0;
            let any_cand = (dist[0] <= worst_d)
                | (dist[1] <= worst_d)
                | (dist[2] <= worst_d)
                | (dist[3] <= worst_d);
            if !any_cand {
                i += W;
                continue;
            }
        }
        for lane in 0..W {
            insert_knn_candidate(best, k, dist[lane], orig_indices[i + lane]);
        }
        i += W;
    }
    while i < len {
        let mut dist = 0.0f64;
        for d in 0..dim {
            dist = dist.max((q[d] - soa[d * len + i]).abs());
        }
        insert_knn_candidate(best, k, dist, orig_indices[i]);
        i += 1;
    }
}

/// Vectorized SoA k-NN leaf scan for Euclidean (`L_2`) using a conservative
/// squared-distance SIMD pruning filter; surviving candidates use exact `Lp(2.0).distance`.
#[inline(always)]
fn knn_euclidean_soa_fixed<const D: usize>(
    soa: &[f64],
    aos: &[f64],
    orig_indices: &[usize],
    len: usize,
    q: &[f64],
    k: usize,
    best: &mut Vec<(f64, usize)>,
) -> bool {
    let max_safe_r = 0.5 * (f64::MAX / (D as f64)).sqrt();
    let mut worst_d = best[k - 1].0;
    if !(worst_d > 1.0e-140 && worst_d < max_safe_r) {
        return false;
    }
    const W: usize = 4;
    let q_arr: &[f64; D] = q.try_into().unwrap();
    let slack = 1.0 + (8.0 + 4.0 * D as f64) * f64::EPSILON;
    let mut hi = (worst_d * worst_d) * slack;

    let mut i = 0;
    while i + W <= len {
        let mut sq = [0.0f64; W];
        for d in 0..D {
            let qd = q_arr[d];
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = qd - ax[lane];
                sq[lane] += diff * diff;
            }
        }
        let any_cand = (sq[0] <= hi) | (sq[1] <= hi) | (sq[2] <= hi) | (sq[3] <= hi);
        if any_cand {
            for lane in 0..W {
                if sq[lane] <= hi {
                    let pt = &aos[(i + lane) * D..(i + lane + 1) * D];
                    let rd = Lp(2.0).distance(q, pt);
                    insert_knn_candidate(best, k, rd, orig_indices[i + lane]);
                    let new_worst = best[k - 1].0;
                    if new_worst != worst_d {
                        worst_d = new_worst;
                        hi = if worst_d > 1.0e-140 {
                            (worst_d * worst_d) * slack
                        } else {
                            1.0e-278
                        };
                    }
                }
            }
        }
        i += W;
    }
    while i < len {
        let mut sq = 0.0f64;
        for d in 0..D {
            let diff = q_arr[d] - soa[d * len + i];
            sq += diff * diff;
        }
        if sq <= hi {
            let pt = &aos[i * D..(i + 1) * D];
            let rd = Lp(2.0).distance(q, pt);
            insert_knn_candidate(best, k, rd, orig_indices[i]);
            let new_worst = best[k - 1].0;
            if new_worst != worst_d {
                worst_d = new_worst;
                hi = if worst_d > 1.0e-140 {
                    (worst_d * worst_d) * slack
                } else {
                    1.0e-278
                };
            }
        }
        i += 1;
    }
    true
}

#[inline(always)]
fn knn_euclidean_soa_general(
    soa: &[f64],
    aos: &[f64],
    orig_indices: &[usize],
    len: usize,
    q: &[f64],
    k: usize,
    best: &mut Vec<(f64, usize)>,
) -> bool {
    let dim = q.len();
    let max_safe_r = 0.5 * (f64::MAX / (dim as f64)).sqrt();
    let mut worst_d = best[k - 1].0;
    if !(worst_d > 1.0e-140 && worst_d < max_safe_r) {
        return false;
    }
    const W: usize = 4;
    let slack = 1.0 + (8.0 + 4.0 * dim as f64) * f64::EPSILON;
    let mut hi = (worst_d * worst_d) * slack;

    let mut i = 0;
    while i + W <= len {
        let mut sq = [0.0f64; W];
        for (d, &qd) in q.iter().enumerate() {
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = qd - ax[lane];
                sq[lane] += diff * diff;
            }
        }
        let any_cand = (sq[0] <= hi) | (sq[1] <= hi) | (sq[2] <= hi) | (sq[3] <= hi);
        if any_cand {
            for lane in 0..W {
                if sq[lane] <= hi {
                    let pt = &aos[(i + lane) * dim..(i + lane + 1) * dim];
                    let rd = Lp(2.0).distance(q, pt);
                    insert_knn_candidate(best, k, rd, orig_indices[i + lane]);
                    let new_worst = best[k - 1].0;
                    if new_worst != worst_d {
                        worst_d = new_worst;
                        hi = if worst_d > 1.0e-140 {
                            (worst_d * worst_d) * slack
                        } else {
                            1.0e-278
                        };
                    }
                }
            }
        }
        i += W;
    }
    while i < len {
        let mut sq = 0.0f64;
        for d in 0..dim {
            let diff = q[d] - soa[d * len + i];
            sq += diff * diff;
        }
        if sq <= hi {
            let pt = &aos[i * dim..(i + 1) * dim];
            let rd = Lp(2.0).distance(q, pt);
            insert_knn_candidate(best, k, rd, orig_indices[i]);
            let new_worst = best[k - 1].0;
            if new_worst != worst_d {
                worst_d = new_worst;
                hi = if worst_d > 1.0e-140 {
                    (worst_d * worst_d) * slack
                } else {
                    1.0e-278
                };
            }
        }
        i += 1;
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn knn_product_l2_soa(
    metric: Product,
    soa: &[f64],
    aos: &[f64],
    orig_indices: &[usize],
    len: usize,
    q: &[f64],
    k: usize,
    best: &mut Vec<(f64, usize)>,
) -> bool {
    let dim = q.len();
    let max_safe_r = 0.5 * (f64::MAX / (dim as f64)).sqrt();
    let mut worst_d = best[k - 1].0;
    if !(worst_d > 1.0e-140 && worst_d < max_safe_r) {
        return false;
    }
    const W: usize = 4;
    let slack = 1.0 + (8.0 + 4.0 * dim as f64) * f64::EPSILON;
    let mut hi = (worst_d * worst_d) * slack;

    let mut i = 0;
    while i + W <= len {
        let mut sq1 = [0.0f64; W];
        for (d, &qd) in q[..metric.first].iter().enumerate() {
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = qd - ax[lane];
                sq1[lane] += diff * diff;
            }
        }
        let mut sq2 = [0.0f64; W];
        for d in metric.first..metric.second {
            let qd = q[d];
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                let diff = qd - ax[lane];
                sq2[lane] += diff * diff;
            }
        }
        let mut sq_max = [0.0f64; W];
        for lane in 0..W {
            sq_max[lane] = sq1[lane].max(sq2[lane]);
        }
        if metric.second < dim {
            let mut sq3 = [0.0f64; W];
            for d in metric.second..dim {
                let qd = q[d];
                let ax = &soa[d * len + i..d * len + i + W];
                for lane in 0..W {
                    let diff = qd - ax[lane];
                    sq3[lane] += diff * diff;
                }
            }
            for lane in 0..W {
                sq_max[lane] = sq_max[lane].max(sq3[lane]);
            }
        }
        let any_cand =
            (sq_max[0] <= hi) | (sq_max[1] <= hi) | (sq_max[2] <= hi) | (sq_max[3] <= hi);
        if any_cand {
            for lane in 0..W {
                if sq_max[lane] <= hi {
                    let pt = &aos[(i + lane) * dim..(i + lane + 1) * dim];
                    let rd = metric.distance(q, pt);
                    insert_knn_candidate(best, k, rd, orig_indices[i + lane]);
                    let new_worst = best[k - 1].0;
                    if new_worst != worst_d {
                        worst_d = new_worst;
                        hi = if worst_d > 1.0e-140 {
                            (worst_d * worst_d) * slack
                        } else {
                            1.0e-278
                        };
                    }
                }
            }
        }
        i += W;
    }
    while i < len {
        let mut s1 = 0.0f64;
        for d in 0..metric.first {
            let diff = q[d] - soa[d * len + i];
            s1 += diff * diff;
        }
        let mut s2 = 0.0f64;
        for d in metric.first..metric.second {
            let diff = q[d] - soa[d * len + i];
            s2 += diff * diff;
        }
        let mut s_max = s1.max(s2);
        if metric.second < dim {
            let mut s3 = 0.0f64;
            for d in metric.second..dim {
                let diff = q[d] - soa[d * len + i];
                s3 += diff * diff;
            }
            s_max = s_max.max(s3);
        }
        if s_max <= hi {
            let pt = &aos[i * dim..(i + 1) * dim];
            let rd = metric.distance(q, pt);
            insert_knn_candidate(best, k, rd, orig_indices[i]);
            let new_worst = best[k - 1].0;
            if new_worst != worst_d {
                worst_d = new_worst;
                hi = if worst_d > 1.0e-140 {
                    (worst_d * worst_d) * slack
                } else {
                    1.0e-278
                };
            }
        }
        i += 1;
    }
    true
}

enum Node {
    Leaf {
        start: usize,
        end: usize,
        repeated: bool,
    },
    Internal {
        split_dim: usize,
        split_val: f64,
        left: usize,
        right: usize,
        count: usize,
        /// Offset into `KdTree::bboxes`: `[bbox_offset .. bbox_offset + dim]` is
        /// `bbox_min` and `[bbox_offset + dim .. bbox_offset + 2 * dim]` is `bbox_max`.
        bbox_offset: usize,
    },
}

/// Exact static KD-tree built with sliding midpoint rule (matches scipy.spatial.cKDTree).
pub struct KdTree {
    dim: usize,
    n_points: usize,
    /// Reordered point coordinates in tree order (AoS): length = n_points * dim.
    coords: Vec<f64>,
    /// Per-leaf Structure-of-Arrays coordinates: for each leaf `[start..end)`
    /// of length `len = end - start`, axis `d` sits at
    /// `leaf_soa[start * dim + d * len .. start * dim + (d + 1) * len]`.
    leaf_soa: Vec<f64>,
    /// Flat contiguous bounding boxes for all internal nodes (`[min..., max...]`),
    /// eliminating per-node heap allocations and keeping min/max in one cache line.
    bboxes: Vec<f64>,
    /// True iff all indexed coordinates are finite (enables branchless SIMD scans).
    all_finite: bool,
    /// Original index of each point in tree order.
    orig_indices: Vec<usize>,
    nodes: Vec<Node>,
    root: usize,
}

impl KdTree {
    /// Build a KD-tree from data of shape `(n_vars, n_samples)` (columns are points).
    pub fn from_cols(data: &ArrayView2<f64>) -> Self {
        Self::from_row_major(Self::copy_points(data), data.ncols(), data.nrows())
    }

    fn copy_points(data: &ArrayView2<f64>) -> Vec<f64> {
        let (dim, n_points) = data.dim();
        let mut pts = vec![0.0; n_points * dim];
        for i in 0..n_points {
            let base = i * dim;
            for d in 0..dim {
                pts[base + d] = data[[d, i]];
            }
        }
        pts
    }

    /// Build a KD-tree from row-major points `(n_points x dim)`.
    pub fn from_row_major(pts: Vec<f64>, n_points: usize, dim: usize) -> Self {
        Self::build(pts, n_points, dim, LEAF_SIZE)
    }

    pub(crate) fn for_counts(pts: Vec<f64>, n_points: usize, dim: usize, p: f64) -> Self {
        let leaf_size = if (p.is_infinite() || p == 2.0) && dim >= 2 {
            COUNT_LEAF_SIZE
        } else {
            LEAF_SIZE
        };
        Self::build(pts, n_points, dim, leaf_size)
    }

    fn build(pts: Vec<f64>, n_points: usize, dim: usize, leaf_size: usize) -> Self {
        let mut idx: Vec<usize> = (0..n_points).collect();
        let est_leaves = (n_points / leaf_size).max(1);
        let mut nodes = Vec::with_capacity(est_leaves * 2 + 1);
        let mut bboxes = Vec::with_capacity(est_leaves * 2 * dim);

        let root = Self::build_recursive(
            &pts,
            dim,
            &mut idx,
            0,
            n_points,
            leaf_size,
            &mut nodes,
            &mut bboxes,
        );

        // Reorder coordinates into tree order and build per-leaf SoA blocks
        // so all axes of a leaf stay hot in L1 cache for SIMD scans.
        let mut coords = vec![0.0; n_points * dim];
        let mut all_finite = true;
        for (new_pos, &orig) in idx.iter().enumerate() {
            let src = orig * dim;
            let dst = new_pos * dim;
            let row = &pts[src..src + dim];
            if all_finite && row.iter().any(|v| !v.is_finite()) {
                all_finite = false;
            }
            coords[dst..dst + dim].copy_from_slice(row);
        }

        let mut leaf_soa = vec![0.0; n_points * dim];
        for node in &nodes {
            if let Node::Leaf { start, end, .. } = *node {
                let len = end - start;
                let base = start * dim;
                for d in 0..dim {
                    let dst = &mut leaf_soa[base + d * len..base + (d + 1) * len];
                    for i in 0..len {
                        dst[i] = coords[(start + i) * dim + d];
                    }
                }
            }
        }

        Self {
            dim,
            n_points,
            coords,
            leaf_soa,
            bboxes,
            all_finite,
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
        leaf_size: usize,
        nodes: &mut Vec<Node>,
        bboxes: &mut Vec<f64>,
    ) -> usize {
        let count = end - start;
        if count <= leaf_size {
            let id = nodes.len();
            nodes.push(Node::Leaf {
                start,
                end,
                repeated: false,
            });
            return id;
        }

        // Only internal nodes need bounds. Scan one axis at a time so
        // both extrema can stay in registers throughout the inner loop.
        let bbox_offset = bboxes.len();
        bboxes.resize(bbox_offset + 2 * dim, 0.0);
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
            bboxes[bbox_offset + d] = min;
            bboxes[bbox_offset + dim + d] = max;
            let spread = max - min;
            if spread > max_spread {
                max_spread = spread;
                split_dim = d;
            }
        }
        if max_spread <= 0.0 {
            bboxes.truncate(bbox_offset);
            // All points are identical. Only the first k indices in the
            // tie order can ever contribute to a k-neighbor search.
            idx[start..end].sort_unstable();
            let id = nodes.len();
            nodes.push(Node::Leaf {
                start,
                end,
                repeated: true,
            });
            return id;
        }

        // With tight bounds and distinct endpoints both children will
        // be nonempty unless the midpoint rounds to the minimum. Slide
        // to the maximum then, keeping all copies of the minimum together.
        let lo = bboxes[bbox_offset + split_dim];
        let hi = bboxes[bbox_offset + dim + split_dim];
        let mid = lo.midpoint(hi);
        let split_val = if mid > lo { mid } else { hi };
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

        debug_assert!(start < left_i && left_i < end);

        let node_id = nodes.len();
        nodes.push(Node::Leaf {
            start,
            end,
            repeated: false,
        }); // placeholder

        let left = Self::build_recursive(pts, dim, idx, start, left_i, leaf_size, nodes, bboxes);
        let right = Self::build_recursive(pts, dim, idx, left_i, end, leaf_size, nodes, bboxes);

        nodes[node_id] = Node::Internal {
            split_dim,
            split_val,
            left,
            right,
            count,
            bbox_offset,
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
            let left = -metric.gap(q[d], bmin[d]);
            let right = metric.gap(q[d], bmax[d]);
            if left.is_nan() || right.is_nan() {
                return f64::NAN;
            }
            let gap = if left > right { left } else { right };
            if gap > 0.0 { gap } else { 0.0 }
        })
    }

    #[inline]
    fn bbox_max_dist(q: &[f64], bmin: &[f64], bmax: &[f64], metric: impl Norm) -> f64 {
        metric.norm(q.len(), |d| {
            // For an ordered interval the farther endpoint is always
            // given by max(q - min, max - q), even outside the interval.
            let left = metric.gap(q[d], bmin[d]);
            let right = -metric.gap(q[d], bmax[d]);
            if left.is_nan() || right.is_nan() {
                return f64::NAN;
            }
            if left > right { left } else { right }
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
        let finite = self.all_finite && q.iter().all(|v| v.is_finite());
        let use_avx2 = has_avx2_fma();
        if p.is_infinite() {
            self.knn_search_dispatch(self.root, q, k_eff, Chebyshev, finite, use_avx2, &mut best);
        } else if p == 2.0 {
            self.knn_search_dispatch(self.root, q, k_eff, Euclidean, finite, use_avx2, &mut best);
        } else {
            self.knn_search_dispatch(self.root, q, k_eff, Lp(p), finite, use_avx2, &mut best);
        }

        let dists: Vec<f64> = best.iter().map(|&(rd, _)| rd).collect();
        let idxs: Vec<usize> = best.iter().map(|&(_, i)| i).collect();
        (dists, idxs)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn knn_search_dispatch(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: impl Norm,
        all_finite: bool,
        use_avx2: bool,
        best: &mut Vec<(f64, usize)>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller checked `has_avx2_fma()` once per batch/query so the
            // entire tree traversal and all SoA leaf scans inline under AVX2+FMA.
            unsafe { self.knn_search_avx2(node_idx, q, k, metric, all_finite, best) };
            return;
        }
        let _ = use_avx2;
        self.knn_search(node_idx, q, k, metric, all_finite, best);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn knn_search_avx2(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: impl Norm,
        all_finite: bool,
        best: &mut Vec<(f64, usize)>,
    ) {
        match &self.nodes[node_idx] {
            Node::Leaf {
                start,
                end,
                repeated,
            } => {
                let dim = self.dim;
                let stop = if *repeated {
                    (*end).min(*start + k)
                } else {
                    *end
                };
                if !*repeated {
                    let len = *end - *start;
                    let soa = &self.leaf_soa[*start * dim..*end * dim];
                    let aos = &self.coords[*start * dim..*end * dim];
                    let origs = &self.orig_indices[*start..*end];
                    if metric.knn_leaf_soa(soa, aos, origs, len, q, k, all_finite, best) {
                        return;
                    }
                }
                for pos in *start..stop {
                    let pt = &self.coords[pos * dim..(pos + 1) * dim];
                    let rd = metric.distance(q, pt);
                    let orig = self.orig_indices[pos];
                    insert_knn_candidate(best, k, rd, orig);
                }
            }
            Node::Internal {
                split_dim,
                split_val,
                left,
                right,
                bbox_offset,
                ..
            } => {
                if best.len() == k {
                    let dim = self.dim;
                    let bbox_min = &self.bboxes[*bbox_offset..*bbox_offset + dim];
                    let bbox_max = &self.bboxes[*bbox_offset + dim..*bbox_offset + 2 * dim];
                    let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                    if metric.bound(min_d, q.len(), false) > best[k - 1].0 {
                        return;
                    }
                }
                let (near, far) = if q[*split_dim] < *split_val {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                unsafe { self.knn_search_avx2(near, q, k, metric, all_finite, best) };
                let plane_dist = (q[*split_dim] - *split_val).abs();
                if best.len() < k || !(plane_dist > best[k - 1].0) {
                    unsafe { self.knn_search_avx2(far, q, k, metric, all_finite, best) };
                }
            }
        }
    }

    fn knn_search(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: impl Norm,
        all_finite: bool,
        best: &mut Vec<(f64, usize)>,
    ) {
        match &self.nodes[node_idx] {
            Node::Leaf {
                start,
                end,
                repeated,
            } => {
                let dim = self.dim;
                let stop = if *repeated {
                    (*end).min(*start + k)
                } else {
                    *end
                };
                if !*repeated {
                    let len = *end - *start;
                    let soa = &self.leaf_soa[*start * dim..*end * dim];
                    let aos = &self.coords[*start * dim..*end * dim];
                    let origs = &self.orig_indices[*start..*end];
                    if metric.knn_leaf_soa(soa, aos, origs, len, q, k, all_finite, best) {
                        return;
                    }
                }
                for pos in *start..stop {
                    let pt = &self.coords[pos * dim..(pos + 1) * dim];
                    let rd = metric.distance(q, pt);
                    let orig = self.orig_indices[pos];
                    insert_knn_candidate(best, k, rd, orig);
                }
            }
            Node::Internal {
                split_dim,
                split_val,
                left,
                right,
                bbox_offset,
                ..
            } => {
                if best.len() == k {
                    let dim = self.dim;
                    let bbox_min = &self.bboxes[*bbox_offset..*bbox_offset + dim];
                    let bbox_max = &self.bboxes[*bbox_offset + dim..*bbox_offset + 2 * dim];
                    let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                    if metric.bound(min_d, q.len(), false) > best[k - 1].0 {
                        return;
                    }
                }
                let (near, far) = if q[*split_dim] < *split_val {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                self.knn_search(near, q, k, metric, all_finite, best);
                let plane_dist = (q[*split_dim] - *split_val).abs();
                if best.len() < k || !(plane_dist > best[k - 1].0) {
                    self.knn_search(far, q, k, metric, all_finite, best);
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
        } else if p == 2.0 {
            self.query_batch(queries, k, Euclidean)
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
        let use_avx2 = has_avx2_fma();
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
                    let finite = self.all_finite && q.iter().all(|v| v.is_finite());
                    self.knn_search_dispatch(self.root, q, k_eff, metric, finite, use_avx2, best);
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
        } else if p == 2.0 {
            self.kth_by(queries, k, Euclidean)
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
        let both_finite = self.all_finite && queries.all_finite;
        let use_avx2 = has_avx2_fma();
        let radii: Vec<f64> = (0..queries.n_points)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(k),
                |best, pos| {
                    let q = &queries.coords[pos * self.dim..(pos + 1) * self.dim];
                    best.clear();
                    let finite = both_finite || (self.all_finite && q.iter().all(|v| v.is_finite()));
                    self.knn_search_dispatch(self.root, q, k, metric, finite, use_avx2, best);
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

    #[inline]
    fn count_ball_dispatch<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: impl Norm,
        all_finite: bool,
        use_avx2: bool,
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller checked `has_avx2_fma()` once per batch/query so the
            // entire tree traversal and all SoA leaf scans inline under AVX2+FMA.
            return unsafe {
                self.count_ball_node_avx2::<STRICT>(node_idx, q, radius, metric, all_finite)
            };
        }
        let _ = use_avx2;
        self.count_ball_node::<STRICT>(node_idx, q, radius, metric, all_finite)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn count_ball_node_avx2<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: impl Norm,
        all_finite: bool,
    ) -> usize {
        let inside = |d: f64| if STRICT { d < radius } else { d <= radius };
        match &self.nodes[node_idx] {
            Node::Leaf {
                start,
                end,
                repeated,
            } => {
                let dim = self.dim;
                if *repeated {
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    return if inside(metric.distance(q, pt)) {
                        end - start
                    } else {
                        0
                    };
                }
                let len = *end - *start;
                let soa = &self.leaf_soa[*start * dim..*end * dim];
                let aos = &self.coords[*start * dim..*end * dim];
                if let Some(count) =
                    metric.count_leaf_soa::<STRICT>(soa, aos, len, q, radius, all_finite)
                {
                    return count;
                }
                if let Some(count) = metric.count_leaf::<STRICT>(aos, q, radius) {
                    return count;
                }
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
                bbox_offset,
                ..
            } => {
                let dim = self.dim;
                let bbox_min = &self.bboxes[*bbox_offset..*bbox_offset + dim];
                let bbox_max = &self.bboxes[*bbox_offset + dim..*bbox_offset + 2 * dim];
                let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                if !min_d.is_nan() && !inside(metric.bound(min_d, q.len(), false)) {
                    return 0;
                }
                let max_d = Self::bbox_max_dist(q, bbox_min, bbox_max, metric);
                if !max_d.is_nan() && inside(metric.bound(max_d, q.len(), true)) {
                    return *count;
                }
                unsafe {
                    self.count_ball_node_avx2::<STRICT>(*left, q, radius, metric, all_finite)
                        + self.count_ball_node_avx2::<STRICT>(*right, q, radius, metric, all_finite)
                }
            }
        }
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
        all_finite: bool,
    ) -> usize {
        let inside = |d: f64| if STRICT { d < radius } else { d <= radius };
        match &self.nodes[node_idx] {
            Node::Leaf {
                start,
                end,
                repeated,
            } => {
                let dim = self.dim;
                if *repeated {
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    return if inside(metric.distance(q, pt)) {
                        end - start
                    } else {
                        0
                    };
                }
                let len = *end - *start;
                let soa = &self.leaf_soa[*start * dim..*end * dim];
                let aos = &self.coords[*start * dim..*end * dim];
                if let Some(count) =
                    metric.count_leaf_soa::<STRICT>(soa, aos, len, q, radius, all_finite)
                {
                    return count;
                }
                if let Some(count) = metric.count_leaf::<STRICT>(aos, q, radius) {
                    return count;
                }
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
                bbox_offset,
                ..
            } => {
                let dim = self.dim;
                let bbox_min = &self.bboxes[*bbox_offset..*bbox_offset + dim];
                let bbox_max = &self.bboxes[*bbox_offset + dim..*bbox_offset + 2 * dim];
                let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                if !min_d.is_nan() && !inside(metric.bound(min_d, q.len(), false)) {
                    return 0;
                }
                let max_d = Self::bbox_max_dist(q, bbox_min, bbox_max, metric);
                if !max_d.is_nan() && inside(metric.bound(max_d, q.len(), true)) {
                    return *count;
                }
                self.count_ball_node::<STRICT>(*left, q, radius, metric, all_finite)
                    + self.count_ball_node::<STRICT>(*right, q, radius, metric, all_finite)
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
        } else if p == 2.0 {
            self.count_radii(queries, eps, strict, exclude_self, Euclidean)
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
        let finite_points = if eps.iter().any(|&r| r.is_infinite() && r > 0.0) {
            Some(
                (0..self.n_points)
                    .filter(|&j| {
                        let base = j * dim;
                        self.coords[base..base + dim].iter().all(|v| v.is_finite())
                    })
                    .count(),
            )
        } else {
            None
        };
        let use_avx2 = has_avx2_fma();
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
                    let q_finite = q.iter().all(|x| x.is_finite());
                    let all_finite = self.all_finite && q_finite;
                    let cnt = if r.is_infinite() && r > 0.0 && q_finite {
                        // Any two finite points have finite Minkowski distance < +inf
                        // even if a raw coordinate difference overflows f64::MAX.
                        finite_points.unwrap_or(0)
                    } else if strict {
                        self.count_ball_dispatch::<true>(self.root, q, r, metric, all_finite, use_avx2)
                    } else {
                        self.count_ball_dispatch::<false>(self.root, q, r, metric, all_finite, use_avx2)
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
                    if r.is_infinite() && r > 0.0 && x.is_finite() {
                        let finite_cnt = sorted.iter().filter(|v| v.is_finite()).count();
                        return finite_cnt.saturating_sub(1);
                    }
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
        let tree = Self::for_counts(Self::copy_points(points), points.ncols(), points.nrows(), p);
        if p.is_infinite() {
            tree.marginal_by(eps, strict, Chebyshev)
        } else if p == 2.0 {
            tree.marginal_by(eps, strict, Euclidean)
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
        let use_avx2 = has_avx2_fma();
        let counts: Vec<usize> = (0..self.n_points)
            .into_par_iter()
            .map(|pos| {
                let q = &self.coords[pos * self.dim..(pos + 1) * self.dim];
                let r = eps[self.orig_indices[pos]];
                let finite = self.all_finite;
                let count = if strict {
                    self.count_ball_dispatch::<true>(self.root, q, r, metric, finite, use_avx2)
                } else {
                    self.count_ball_dispatch::<false>(self.root, q, r, metric, finite, use_avx2)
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
        if p.is_infinite() {
            self.count_rows(query_rows, n_queries, r, Chebyshev)
        } else if p == 2.0 {
            self.count_rows(query_rows, n_queries, r, Euclidean)
        } else {
            self.count_rows(query_rows, n_queries, r, Lp(p))
        }
    }

    pub(crate) fn count_rows(
        &self,
        query_rows: &[f64],
        n_queries: usize,
        r: f64,
        metric: impl Norm,
    ) -> u64 {
        if r.is_nan() || r < 0.0 || n_queries == 0 || self.n_points == 0 {
            return 0;
        }
        let dim = self.dim;
        let use_avx2 = has_avx2_fma();
        (0..n_queries)
            .into_par_iter()
            .map(|i| {
                let q = &query_rows[i * dim..(i + 1) * dim];
                if q.iter().any(|x| x.is_nan()) {
                    return 0;
                }
                let finite = self.all_finite && q.iter().all(|x| x.is_finite());
                self.count_ball_dispatch::<false>(self.root, q, r, metric, finite, use_avx2) as u64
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
    fn adjacent_floats_with_many_ties_split_into_two_leaves() {
        let n = 2048;
        let points = Array2::from_shape_fn((1, n), |(_, i)| 1.0 + (i % 2) as f64 * f64::EPSILON);
        let tree = KdTree::from_cols(&points.view());
        assert_eq!(tree.nodes.len(), 3);
        let (ds, ids) = tree.query_one_knn(&[1.0], 4, f64::INFINITY);
        assert_eq!(ds, [0.0; 4]);
        assert_eq!(ids, [0, 2, 4, 6]);
        let (_, odd) = tree.query_one_knn(&[1.0 + f64::EPSILON], 4, 2.0);
        assert_eq!(odd, [1, 3, 5, 7]);
        let pairs = (n * n) as u64;
        assert_eq!(tree.count_self_pairs(0.0, 2.0), pairs / 2);
        assert_eq!(tree.count_self_pairs(f64::EPSILON, f64::INFINITY), pairs);
    }

    #[test]
    fn short_max_norm_scans_match_direct_counts_at_every_length() {
        for dim in [2, 3] {
            let q = [0.0, 0.5, -0.5];
            let pts: Vec<_> = (0..COUNT_LEAF_SIZE * dim)
                .map(|i| ((i * 43) % 17) as f64 / 8.0 - 1.0)
                .collect();
            for len in 0..=COUNT_LEAF_SIZE {
                let tree = KdTree::for_counts(pts[..len * dim].to_vec(), len, dim, f64::INFINITY);
                let distances = pts.chunks_exact(dim).take(len).map(|p| {
                    p.iter()
                        .zip(q)
                        .map(|(&x, y)| (x - y).abs())
                        .fold(0.0, f64::max)
                });
                let r = 0.875;
                let open = tree.count_ball_node::<true>(tree.root, &q[..dim], r, Chebyshev, true);
                let closed = tree.count_ball_node::<false>(tree.root, &q[..dim], r, Chebyshev, true);
                assert_eq!(open, distances.clone().filter(|&d| d < r).count());
                assert_eq!(closed, distances.filter(|&d| d <= r).count());
            }
        }
    }

    #[test]
    fn euclidean_scans_handle_extreme_scales_and_exact_ties() {
        for dim in [2, 3] {
            let q = vec![0.0; dim];
            let scales = [0.0, 1e-250, 1e-155, 1e-100, 1.0, 1e100, 1e153, 1e250];
            let pts: Vec<_> = scales.iter().flat_map(|&v| vec![v; dim]).collect();
            let ds: Vec<_> = pts
                .chunks_exact(dim)
                .map(|p| lp_distance(&q, p, 2.0))
                .collect();
            let tree = KdTree::for_counts(pts, scales.len(), dim, 2.0);
            for &r in &ds {
                let open = tree.count_ball_node::<true>(tree.root, &q, r, Lp(2.0), true);
                let closed = tree.count_ball_node::<false>(tree.root, &q, r, Lp(2.0), true);
                assert_eq!(open, ds.iter().filter(|&&d| d < r).count());
                assert_eq!(closed, ds.iter().filter(|&&d| d <= r).count());
            }
        }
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
    fn euclidean_leaf_matches_the_reported_distance_on_both_sides_of_every_tie() {
        let query = [0.0; 3];
        for exponent in [-550, -508, -330, 0, 330, 508, 550] {
            let unit = 2.0_f64.powi(exponent);
            let mut pts = Vec::new();
            for i in 1..=12 {
                let a = unit * i as f64 / 16.0;
                let b = unit * 2.0_f64.powi(-26);
                for row in [[a, b, b], [b, a, b], [b, b, a], [a, a, a]] {
                    pts.extend(row);
                }
            }
            let distances: Vec<_> = pts
                .chunks_exact(3)
                .map(|p| lp_distance(&query, p, 2.0))
                .collect();
            let tree = KdTree::for_counts(pts, distances.len(), 3, 2.0);
            for d in &distances {
                for bits in d.to_bits() - 3..=d.to_bits() + 3 {
                    let r = f64::from_bits(bits);
                    assert_eq!(
                        tree.count_ball_node::<true>(tree.root, &query, r, Lp(2.0), true),
                        distances.iter().filter(|&&v| v < r).count()
                    );
                    assert_eq!(
                        tree.count_ball_node::<false>(tree.root, &query, r, Lp(2.0), true),
                        distances.iter().filter(|&&v| v <= r).count()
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

    #[test]
    fn randomized_kdtree_matches_bruteforce_across_norms_and_scales() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        let mut rng = ChaCha8Rng::seed_from_u64(20261214);
        let norms = [1.0, 1.5, 2.0, 3.0, 7.5, 300.0, f64::INFINITY];
        let scales = [1e-150, 1.0, 1e150];

        for &dim in &[1usize, 2, 3, 4] {
            for &n in &[17usize, 55] {
                for &scale in &scales {
                    // Mix smooth random points, tied coordinates, tiny perturbations,
                    // and exact duplicate clusters to stress pruning & bulk acceptance.
                    let mut data = Array2::<f64>::zeros((dim, n));
                    let anchor = 1.643716885653872 * scale;
                    for col in 0..n {
                        match col % 7 {
                            0 => {
                                // Exact duplicates
                                for r in 0..dim {
                                    data[[r, col]] = anchor * (r as f64 + 1.0);
                                }
                            }
                            1 => {
                                // Axis-aligned with tiny perturbation (triggers non-monotonicity if unguarded)
                                data[[0, col]] = anchor;
                                for r in 1..dim {
                                    data[[r, col]] = if col % 2 == 0 {
                                        0.0
                                    } else {
                                        scale * 1e-300 * (col as f64)
                                    };
                                }
                            }
                            2 => {
                                // Quantized grid to create many distance ties
                                for r in 0..dim {
                                    data[[r, col]] =
                                        (rng.random_range(-2..=2) as f64) * 0.5 * scale;
                                }
                            }
                            _ => {
                                for r in 0..dim {
                                    data[[r, col]] = rng.random_range(-3.0..3.0) * scale;
                                }
                            }
                        }
                    }
                    let tree = KdTree::from_cols(&data.view());
                    let k = 4usize.min(n);

                    for &p in &norms {
                        let (batch_d, batch_i) = tree.query_batch_knn(&data.view(), k, p);
                        let mut radii = Vec::with_capacity(n);
                        for q_idx in 0..n {
                            let q: Vec<f64> = (0..dim).map(|r| data[[r, q_idx]]).collect();
                            let mut brute: Vec<(f64, usize)> = (0..n)
                                .map(|j| {
                                    let pt: Vec<f64> = (0..dim).map(|r| data[[r, j]]).collect();
                                    let d = if p.is_infinite() {
                                        Chebyshev.distance(&q, &pt)
                                    } else {
                                        Lp(p).distance(&q, &pt)
                                    };
                                    (d, j)
                                })
                                .collect();
                            brute.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                            let (one_d, one_i) = tree.query_one_knn(&q, k, p);
                            for t in 0..k {
                                assert_eq!(
                                    one_d[t], brute[t].0,
                                    "query_one_knn dist mismatch (dim={dim}, n={n}, scale={scale:e}, p={p}, q={q_idx}, t={t})"
                                );
                                assert_eq!(
                                    one_i[t], brute[t].1,
                                    "query_one_knn idx mismatch (dim={dim}, n={n}, scale={scale:e}, p={p}, q={q_idx}, t={t})"
                                );
                                assert_eq!(batch_d[[q_idx, t]], brute[t].0);
                                assert_eq!(batch_i[[q_idx, t]], brute[t].1);
                            }
                            radii.push(brute[k - 1].0);
                        }

                        // Differential check of strict and closed radius counts at exact k-th radii
                        for strict in [true, false] {
                            let counts = tree.count_within_radii(&data.view(), &radii, strict, true, p);
                            for q_idx in 0..n {
                                let q: Vec<f64> = (0..dim).map(|r| data[[r, q_idx]]).collect();
                                let r = radii[q_idx];
                                let expected = (0..n)
                                    .filter(|&j| {
                                        let pt: Vec<f64> = (0..dim).map(|d| data[[d, j]]).collect();
                                        let dist = if p.is_infinite() {
                                            Chebyshev.distance(&q, &pt)
                                        } else {
                                            Lp(p).distance(&q, &pt)
                                        };
                                        if strict { dist < r } else { dist <= r }
                                    })
                                    .count()
                                    .saturating_sub(1);
                                assert_eq!(
                                    counts[q_idx], expected,
                                    "count_within_radii mismatch (dim={dim}, n={n}, scale={scale:e}, p={p}, strict={strict}, q={q_idx})"
                                );
                            }
                        }

                        // Also test Product norm when dim >= 2
                        if dim >= 2 {
                            let split = dim / 2;
                            let prod_kth = tree.kth_product_distances(k, p, split, dim);
                            let metric = Product {
                                p,
                                first: split,
                                second: dim,
                            };
                            for q_idx in 0..n {
                                let q: Vec<f64> = (0..dim).map(|r| data[[r, q_idx]]).collect();
                                let mut brute: Vec<f64> = (0..n)
                                    .map(|j| {
                                        let pt: Vec<f64> =
                                            (0..dim).map(|r| data[[r, j]]).collect();
                                        if p.is_infinite() {
                                            Chebyshev.distance(&q, &pt)
                                        } else {
                                            metric.distance(&q, &pt)
                                        }
                                    })
                                    .collect();
                                brute.sort_by(f64::total_cmp);
                                assert_eq!(
                                    prod_kth[q_idx],
                                    brute[k - 1],
                                    "kth_product_distances mismatch (dim={dim}, n={n}, scale={scale:e}, p={p}, q={q_idx})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
