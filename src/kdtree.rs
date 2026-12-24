use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use std::sync::OnceLock;

const LEAF_SIZE: usize = 24;
// Fixed-stride radius scans amortize traversal over more points.
// Keep nearest-neighbor leaves small to limit candidate comparisons.
const COUNT_LEAF_SIZE: usize = 48;
const PAR_BUILD_MIN: usize = 1024;
const PAR_PART_MIN: usize = 12288;
const LEAF_BIT: u32 = 1 << 31;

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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_max_norm_soa_avx2_fixed<const D: usize, const STRICT: bool>(
    soa: &[f64],
    len: usize,
    q: &[f64],
    radius: f64,
) -> usize {
    use std::arch::x86_64::*;
    debug_assert!(soa.len() >= D * len);
    let q_arr: &[f64; D] = q.try_into().unwrap();
    let sign_mask = _mm256_set1_pd(-0.0);
    let rv = _mm256_set1_pd(radius);
    let mut qv = [_mm256_setzero_pd(); D];
    for d in 0..D {
        qv[d] = _mm256_set1_pd(q_arr[d]);
    }
    let base = soa.as_ptr();
    let mut total = 0usize;
    let mut i = 0usize;
    while i + 4 <= len {
        let mut mask = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        for d in 0..D {
            let v = unsafe { _mm256_loadu_pd(base.add(d * len + i)) };
            let diff = _mm256_andnot_pd(sign_mask, _mm256_sub_pd(qv[d], v));
            let cmp = if STRICT {
                _mm256_cmp_pd::<_CMP_LT_OQ>(diff, rv)
            } else {
                _mm256_cmp_pd::<_CMP_LE_OQ>(diff, rv)
            };
            mask = _mm256_and_pd(mask, cmp);
        }
        total += (_mm256_movemask_pd(mask) as u32).count_ones() as usize;
        i += 4;
    }
    while i < len {
        let mut inside = true;
        for d in 0..D {
            let diff = (q_arr[d] - soa[d * len + i]).abs();
            inside &= if STRICT { diff < radius } else { diff <= radius };
        }
        total += usize::from(inside);
        i += 1;
    }
    total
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
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked (and inside `avx2` target_feature functions this folds away).
        return unsafe { count_max_norm_soa_avx2_fixed::<D, STRICT>(soa, len, q, radius) };
    }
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

#[derive(Clone, Copy)]
struct CompactNode {
    split_val: f64,
    a: u32,
    b: u32,
    c: u32,
    tag: u32,
}

impl CompactNode {
    #[inline(always)]
    fn leaf(start: usize, end: usize, repeated: bool) -> Self {
        Self {
            split_val: 0.0,
            a: start as u32,
            b: end as u32,
            c: 0,
            tag: LEAF_BIT | u32::from(repeated),
        }
    }

    #[inline(always)]
    fn internal(
        split_dim: usize,
        split_val: f64,
        left: usize,
        right: usize,
        bbox_idx: usize,
    ) -> Self {
        Self {
            split_val,
            a: left as u32,
            b: right as u32,
            c: bbox_idx as u32,
            tag: split_dim as u32,
        }
    }

    #[inline(always)]
    fn is_leaf(self) -> bool {
        (self.tag & LEAF_BIT) != 0
    }

    #[inline(always)]
    fn repeated(self) -> bool {
        (self.tag & 1) != 0
    }

    #[inline(always)]
    fn start(self) -> usize {
        self.a as usize
    }

    #[inline(always)]
    fn end(self) -> usize {
        self.b as usize
    }

    #[inline(always)]
    fn left(self) -> usize {
        self.a as usize
    }

    #[inline(always)]
    fn right(self) -> usize {
        self.b as usize
    }

    #[inline(always)]
    fn bbox_idx(self) -> usize {
        self.c as usize
    }

    #[inline(always)]
    fn split_dim(self) -> usize {
        self.tag as usize
    }
}

struct Subtree {
    nodes: Vec<CompactNode>,
    bboxes: Vec<f64>,
    internal_counts: Vec<u32>,
    internal_starts: Vec<u32>,
    root: usize,
}

#[inline(always)]
fn swap_points(coords: &mut [f64], dim: usize, i: usize, j: usize) {
    let a = i * dim;
    let b = j * dim;
    match dim {
        1 => coords.swap(a, b),
        2 => {
            coords.swap(a, b);
            coords.swap(a + 1, b + 1);
        }
        3 => {
            coords.swap(a, b);
            coords.swap(a + 1, b + 1);
            coords.swap(a + 2, b + 2);
        }
        4 => {
            coords.swap(a, b);
            coords.swap(a + 1, b + 1);
            coords.swap(a + 2, b + 2);
            coords.swap(a + 3, b + 3);
        }
        _ => {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            let (left, right) = coords.split_at_mut(hi);
            left[lo..lo + dim].swap_with_slice(&mut right[..dim]);
        }
    }
}

fn compute_bbox_serial(coords: &[f64], dim: usize, bmin: &mut [f64], bmax: &mut [f64]) {
    bmin.fill(f64::INFINITY);
    bmax.fill(f64::NEG_INFINITY);
    match dim {
        1 => {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for &v in coords {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
            bmin[0] = lo;
            bmax[0] = hi;
        }
        2 => {
            let (mut lo0, mut hi0) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut lo1, mut hi1) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in coords.chunks_exact(2) {
                let (v0, v1) = (p[0], p[1]);
                if v0 < lo0 { lo0 = v0; }
                if v0 > hi0 { hi0 = v0; }
                if v1 < lo1 { lo1 = v1; }
                if v1 > hi1 { hi1 = v1; }
            }
            bmin[0] = lo0; bmax[0] = hi0;
            bmin[1] = lo1; bmax[1] = hi1;
        }
        3 => {
            let (mut lo0, mut hi0) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut lo1, mut hi1) = (f64::INFINITY, f64::NEG_INFINITY);
            let (mut lo2, mut hi2) = (f64::INFINITY, f64::NEG_INFINITY);
            for p in coords.chunks_exact(3) {
                let (v0, v1, v2) = (p[0], p[1], p[2]);
                if v0 < lo0 { lo0 = v0; }
                if v0 > hi0 { hi0 = v0; }
                if v1 < lo1 { lo1 = v1; }
                if v1 > hi1 { hi1 = v1; }
                if v2 < lo2 { lo2 = v2; }
                if v2 > hi2 { hi2 = v2; }
            }
            bmin[0] = lo0; bmax[0] = hi0;
            bmin[1] = lo1; bmax[1] = hi1;
            bmin[2] = lo2; bmax[2] = hi2;
        }
        4 => {
            let mut lo = [f64::INFINITY; 4];
            let mut hi = [f64::NEG_INFINITY; 4];
            for p in coords.chunks_exact(4) {
                for d in 0..4 {
                    let v = p[d];
                    if v < lo[d] { lo[d] = v; }
                    if v > hi[d] { hi[d] = v; }
                }
            }
            bmin.copy_from_slice(&lo);
            bmax.copy_from_slice(&hi);
        }
        _ => {
            for p in coords.chunks_exact(dim) {
                for d in 0..dim {
                    let v = p[d];
                    if v < bmin[d] { bmin[d] = v; }
                    if v > bmax[d] { bmax[d] = v; }
                }
            }
        }
    }
}

fn compute_bbox_parallel(coords: &[f64], dim: usize) -> (Vec<f64>, Vec<f64>) {
    const CHUNK_PTS: usize = 2048;
    coords
        .par_chunks(CHUNK_PTS * dim)
        .map(|chunk| {
            let mut lo = vec![f64::INFINITY; dim];
            let mut hi = vec![f64::NEG_INFINITY; dim];
            compute_bbox_serial(chunk, dim, &mut lo, &mut hi);
            (lo, hi)
        })
        .reduce(
            || (vec![f64::INFINITY; dim], vec![f64::NEG_INFINITY; dim]),
            |(mut alo, mut ahi), (blo, bhi)| {
                for d in 0..dim {
                    if blo[d] < alo[d] { alo[d] = blo[d]; }
                    if bhi[d] > ahi[d] { ahi[d] = bhi[d]; }
                }
                (alo, ahi)
            },
        )
}

#[inline]
fn partition_inplace_serial(
    coords: &mut [f64],
    orig: &mut [usize],
    dim: usize,
    split_dim: usize,
    split_val: f64,
) -> usize {
    let mut l = 0usize;
    let mut r = orig.len();
    while l < r {
        if coords[l * dim + split_dim] < split_val {
            l += 1;
        } else {
            r -= 1;
            if l < r {
                orig.swap(l, r);
                swap_points(coords, dim, l, r);
            }
        }
    }
    l
}

/// Parallel partition scattering `src` -> `dst` (zero copy-back via ping-pong).
#[allow(clippy::too_many_arguments)]
fn partition_scatter_parallel(
    src_coords: &mut [f64],
    src_orig: &mut [usize],
    dst_coords: &mut [std::mem::MaybeUninit<f64>],
    dst_orig: &mut [std::mem::MaybeUninit<usize>],
    dim: usize,
    split_dim: usize,
    split_val: f64,
) -> usize {
    const CHUNK_PTS: usize = 2048;
    let n = src_orig.len();
    let left_counts: Vec<usize> = src_coords
        .par_chunks_mut(CHUNK_PTS * dim)
        .zip(src_orig.par_chunks_mut(CHUNK_PTS))
        .map(|(c_chunk, o_chunk)| partition_inplace_serial(c_chunk, o_chunk, dim, split_dim, split_val))
        .collect();

    let n_chunks = left_counts.len();
    let mut left_offs = Vec::with_capacity(n_chunks);
    let mut right_offs = Vec::with_capacity(n_chunks);
    let mut total_left = 0usize;
    let mut total_right = 0usize;
    for (ci, &lc) in left_counts.iter().enumerate() {
        let chunk_len = if ci + 1 == n_chunks {
            n - ci * CHUNK_PTS
        } else {
            CHUNK_PTS
        };
        left_offs.push(total_left);
        right_offs.push(total_right);
        total_left += lc;
        total_right += chunk_len - lc;
    }

    if total_left == 0 || total_left == n {
        return total_left;
    }

    struct SyncMutF64(*mut f64);
    unsafe impl Sync for SyncMutF64 {}
    impl SyncMutF64 {
        #[inline(always)]
        fn ptr(&self) -> *mut f64 {
            self.0
        }
    }
    struct SyncMutUsize(*mut usize);
    unsafe impl Sync for SyncMutUsize {}
    impl SyncMutUsize {
        #[inline(always)]
        fn ptr(&self) -> *mut usize {
            self.0
        }
    }

    let dst_c = SyncMutF64(dst_coords.as_mut_ptr().cast::<f64>());
    let dst_o = SyncMutUsize(dst_orig.as_mut_ptr().cast::<usize>());

    src_coords
        .par_chunks(CHUNK_PTS * dim)
        .zip(src_orig.par_chunks(CHUNK_PTS))
        .enumerate()
        .for_each(|(ci, (c_chunk, o_chunk))| {
            let lc = left_counts[ci];
            let rc = o_chunk.len() - lc;
            let lo = left_offs[ci];
            let ro = total_left + right_offs[ci];
            // SAFETY: Disjoint destination ranges `[lo..lo+lc)` and `[ro..ro+rc)` cover `0..n`.
            unsafe {
                if lc > 0 {
                    std::ptr::copy_nonoverlapping(
                        c_chunk.as_ptr(),
                        dst_c.ptr().add(lo * dim),
                        lc * dim,
                    );
                    std::ptr::copy_nonoverlapping(o_chunk.as_ptr(), dst_o.ptr().add(lo), lc);
                }
                if rc > 0 {
                    std::ptr::copy_nonoverlapping(
                        c_chunk.as_ptr().add(lc * dim),
                        dst_c.ptr().add(ro * dim),
                        rc * dim,
                    );
                    std::ptr::copy_nonoverlapping(o_chunk.as_ptr().add(lc), dst_o.ptr().add(ro), rc);
                }
            }
        });

    total_left
}

/// Exact static KD-tree built with sliding midpoint rule (matches scipy.spatial.cKDTree).
pub struct KdTree {
    dim: usize,
    n_points: usize,
    /// Reordered point coordinates in tree order (AoS): length = n_points * dim.
    coords: Vec<f64>,
    /// Lazy per-leaf Structure-of-Arrays coordinates: built on first radius-count
    /// or full k-NN index query so distance-only `kth` searches avoid doubling footprint.
    leaf_soa: OnceLock<Vec<f64>>,
    /// Flat contiguous bounding boxes for all internal nodes (`[min..., max...]`),
    /// eliminating per-node heap allocations and keeping min/max in one cache line.
    bboxes: Vec<f64>,
    /// Point count per internal node (indexed by `CompactNode::bbox_idx`).
    internal_counts: Vec<u32>,
    /// Start offset in `coords` per internal node (indexed by `CompactNode::bbox_idx`).
    internal_starts: Vec<u32>,
    /// True iff all indexed coordinates are finite (enables branchless SIMD scans).
    all_finite: bool,
    /// Original index of each point in tree order.
    orig_indices: Vec<usize>,
    nodes: Vec<CompactNode>,
    root: usize,
}

impl KdTree {
    /// Build a KD-tree from data of shape `(n_vars, n_samples)` (columns are points).
    pub fn from_cols(data: &ArrayView2<f64>) -> Self {
        let (pts, all_finite) = Self::copy_points_checked(data);
        Self::build_internal(pts, data.ncols(), data.nrows(), LEAF_SIZE, all_finite, false)
    }

    fn copy_points_checked(data: &ArrayView2<f64>) -> (Vec<f64>, bool) {
        let (dim, n_points) = data.dim();
        let total = n_points * dim;
        if total == 0 {
            return (Vec::new(), true);
        }

        // Fast path: F-contiguous `(dim, n_points)` is already row-major `(n_points, dim)`.
        let strides = data.strides();
        let is_col_major_points = (dim == 1 && strides[1] == 1)
            || (n_points == 1 && strides[0] == 1)
            || (strides[0] == 1 && strides[1] == dim as isize);
        if is_col_major_points {
            if let Some(src) = data.as_slice_memory_order() {
                if total >= 16384 {
                    let mut pts: Vec<f64> = Vec::with_capacity(total);
                    let spare = &mut pts.spare_capacity_mut()[..total];
                    let finite = spare
                        .par_chunks_mut(8192)
                        .zip(src.par_chunks(8192))
                        .map(|(dst, s)| {
                            let mut ok = true;
                            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                                ok &= v.is_finite();
                                d.write(v);
                            }
                            ok
                        })
                        .reduce(|| true, |a, b| a && b);
                    // SAFETY: All `total` slots were written above.
                    unsafe { pts.set_len(total) };
                    return (pts, finite);
                }
                let finite = src.iter().all(|v| v.is_finite());
                return (src.to_vec(), finite);
            }
        }

        // Fast path: C-contiguous `(dim, n_points)` transposed in parallel chunks.
        if let Some(src) = data.as_slice() {
            if total >= 8192 {
                const CHUNK_COLS: usize = 1024;
                let mut pts: Vec<f64> = Vec::with_capacity(total);
                let spare = &mut pts.spare_capacity_mut()[..total];
                let finite = spare
                    .par_chunks_mut(CHUNK_COLS * dim)
                    .enumerate()
                    .map(|(ci, dst)| {
                        let c0 = ci * CHUNK_COLS;
                        let len = dst.len() / dim;
                        let mut ok = true;
                        match dim {
                            2 => {
                                let r0 = &src[c0..c0 + len];
                                let r1 = &src[n_points + c0..n_points + c0 + len];
                                for i in 0..len {
                                    let v0 = r0[i];
                                    let v1 = r1[i];
                                    ok &= v0.is_finite() & v1.is_finite();
                                    dst[i * 2].write(v0);
                                    dst[i * 2 + 1].write(v1);
                                }
                            }
                            3 => {
                                let r0 = &src[c0..c0 + len];
                                let r1 = &src[n_points + c0..n_points + c0 + len];
                                let r2 = &src[2 * n_points + c0..2 * n_points + c0 + len];
                                for i in 0..len {
                                    let v0 = r0[i];
                                    let v1 = r1[i];
                                    let v2 = r2[i];
                                    ok &= v0.is_finite() & v1.is_finite() & v2.is_finite();
                                    let base = i * 3;
                                    dst[base].write(v0);
                                    dst[base + 1].write(v1);
                                    dst[base + 2].write(v2);
                                }
                            }
                            _ => {
                                for i in 0..len {
                                    let base = i * dim;
                                    for d in 0..dim {
                                        let v = src[d * n_points + c0 + i];
                                        ok &= v.is_finite();
                                        dst[base + d].write(v);
                                    }
                                }
                            }
                        }
                        ok
                    })
                    .reduce(|| true, |a, b| a && b);
                // SAFETY: All `total` slots were written above.
                unsafe { pts.set_len(total) };
                return (pts, finite);
            }
            let mut pts = vec![0.0; total];
            let mut finite = true;
            for i in 0..n_points {
                let base = i * dim;
                for d in 0..dim {
                    let v = src[d * n_points + i];
                    finite &= v.is_finite();
                    pts[base + d] = v;
                }
            }
            return (pts, finite);
        }

        // Generic strided fallback
        let mut pts = vec![0.0; total];
        let mut finite = true;
        for i in 0..n_points {
            let base = i * dim;
            for d in 0..dim {
                let v = data[[d, i]];
                finite &= v.is_finite();
                pts[base + d] = v;
            }
        }
        (pts, finite)
    }

    /// Build a KD-tree from row-major points `(n_points x dim)`.
    pub fn from_row_major(pts: Vec<f64>, n_points: usize, dim: usize) -> Self {
        let all_finite = if pts.len() >= 16384 {
            pts.par_chunks(8192)
                .map(|c| c.iter().all(|v| v.is_finite()))
                .reduce(|| true, |a, b| a && b)
        } else {
            pts.iter().all(|v| v.is_finite())
        };
        Self::build_internal(pts, n_points, dim, LEAF_SIZE, all_finite, false)
    }

    pub(crate) fn for_counts(pts: Vec<f64>, n_points: usize, dim: usize, p: f64) -> Self {
        let leaf_size = if (p.is_infinite() || p == 2.0) && dim >= 2 {
            COUNT_LEAF_SIZE
        } else {
            LEAF_SIZE
        };
        let all_finite = if pts.len() >= 16384 {
            pts.par_chunks(8192)
                .map(|c| c.iter().all(|v| v.is_finite()))
                .reduce(|| true, |a, b| a && b)
        } else {
            pts.iter().all(|v| v.is_finite())
        };
        let eager_soa = all_finite && (p.is_infinite() || p == 2.0);
        Self::build_internal(pts, n_points, dim, leaf_size, all_finite, eager_soa)
    }

    fn build_leaf_soa(coords: &[f64], nodes: &[CompactNode], n_points: usize, dim: usize) -> Vec<f64> {
        let mut leaf_soa = vec![0.0; n_points * dim];
        if n_points * dim >= 8192 {
            struct SyncMutF64(*mut f64);
            unsafe impl Sync for SyncMutF64 {}
            impl SyncMutF64 {
                #[inline(always)]
                fn ptr(&self) -> *mut f64 {
                    self.0
                }
            }
            let dst_base = SyncMutF64(leaf_soa.as_mut_ptr());
            nodes.par_iter().for_each(|&node| {
                if node.is_leaf() {
                    let start = node.start();
                    let end = node.end();
                    let len = end - start;
                    let base = start * dim;
                    for d in 0..dim {
                        // SAFETY: Each leaf owns a strictly disjoint `[start*dim .. end*dim)` slice.
                        unsafe {
                            let dst = dst_base.ptr().add(base + d * len);
                            for i in 0..len {
                                dst.add(i).write(coords[(start + i) * dim + d]);
                            }
                        }
                    }
                }
            });
        } else {
            for &node in nodes {
                if node.is_leaf() {
                    let start = node.start();
                    let end = node.end();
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
        }
        leaf_soa
    }

    #[inline]
    fn leaf_soa(&self) -> &[f64] {
        self.leaf_soa
            .get_or_init(|| Self::build_leaf_soa(&self.coords, &self.nodes, self.n_points, self.dim))
    }

    fn build_internal(
        mut coords: Vec<f64>,
        n_points: usize,
        dim: usize,
        leaf_size: usize,
        all_finite: bool,
        eager_soa: bool,
    ) -> Self {
        assert!(n_points <= (u32::MAX / 2) as usize);
        let mut orig_indices: Vec<usize> = if n_points >= 8192 {
            (0..n_points).into_par_iter().collect()
        } else {
            (0..n_points).collect()
        };

        let sub = if n_points >= PAR_BUILD_MIN && dim > 0 {
            if n_points >= PAR_PART_MIN {
                let mut scratch_coords: Vec<std::mem::MaybeUninit<f64>> =
                    Vec::with_capacity(n_points * dim);
                let mut scratch_orig: Vec<std::mem::MaybeUninit<usize>> =
                    Vec::with_capacity(n_points);
                let sc_slice = &mut scratch_coords.spare_capacity_mut()[..n_points * dim];
                let so_slice = &mut scratch_orig.spare_capacity_mut()[..n_points];
                // SAFETY: `MaybeUninit<MaybeUninit<T>>` has the same layout as `MaybeUninit<T>`.
                let sc_slice: &mut [std::mem::MaybeUninit<f64>] = unsafe {
                    std::slice::from_raw_parts_mut(sc_slice.as_mut_ptr().cast(), sc_slice.len())
                };
                let so_slice: &mut [std::mem::MaybeUninit<usize>] = unsafe {
                    std::slice::from_raw_parts_mut(so_slice.as_mut_ptr().cast(), so_slice.len())
                };
                Self::build_subtree_parallel(
                    &mut coords,
                    &mut orig_indices,
                    Some((sc_slice, so_slice)),
                    false,
                    0,
                    dim,
                    leaf_size,
                    all_finite,
                )
            } else {
                Self::build_subtree_parallel(
                    &mut coords,
                    &mut orig_indices,
                    None,
                    false,
                    0,
                    dim,
                    leaf_size,
                    all_finite,
                )
            }
        } else {
            let est_leaves = (n_points / leaf_size).max(1);
            let mut nodes = Vec::with_capacity(est_leaves * 2 + 1);
            let mut bboxes = Vec::with_capacity(est_leaves * 2 * dim);
            let mut internal_counts = Vec::with_capacity(est_leaves + 1);
            let mut internal_starts = Vec::with_capacity(est_leaves + 1);
            let root = Self::build_serial_into(
                &mut coords,
                &mut orig_indices,
                0,
                dim,
                leaf_size,
                all_finite,
                &mut nodes,
                &mut bboxes,
                &mut internal_counts,
                &mut internal_starts,
            );
            Subtree {
                nodes,
                bboxes,
                internal_counts,
                internal_starts,
                root,
            }
        };

        let leaf_soa = OnceLock::new();
        if eager_soa {
            let _ = leaf_soa.set(Self::build_leaf_soa(&coords, &sub.nodes, n_points, dim));
        }

        Self {
            dim,
            n_points,
            coords,
            leaf_soa,
            bboxes: sub.bboxes,
            internal_counts: sub.internal_counts,
            internal_starts: sub.internal_starts,
            all_finite,
            orig_indices,
            nodes: sub.nodes,
            root: sub.root,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_subtree_parallel(
        primary_coords: &mut [f64],
        primary_orig: &mut [usize],
        mut scratch: Option<(&mut [std::mem::MaybeUninit<f64>], &mut [std::mem::MaybeUninit<usize>])>,
        in_scratch: bool,
        offset: usize,
        dim: usize,
        leaf_size: usize,
        all_finite: bool,
    ) -> Subtree {
        let count = primary_orig.len();
        if count < PAR_BUILD_MIN {
            if in_scratch {
                let (sc, so) = scratch.expect("scratch present when in_scratch");
                // SAFETY: `in_scratch` guarantees every element of `sc`/`so` was initialized
                // by the preceding `partition_scatter_parallel`.
                unsafe {
                    primary_coords.copy_from_slice(std::slice::from_raw_parts(
                        sc.as_ptr().cast::<f64>(),
                        sc.len(),
                    ));
                    primary_orig.copy_from_slice(std::slice::from_raw_parts(
                        so.as_ptr().cast::<usize>(),
                        so.len(),
                    ));
                }
            }
            let est_leaves = (count / leaf_size).max(1);
            let mut nodes = Vec::with_capacity(est_leaves * 2 + 1);
            let mut bboxes = Vec::with_capacity(est_leaves * 2 * dim);
            let mut internal_counts = Vec::with_capacity(est_leaves + 1);
            let mut internal_starts = Vec::with_capacity(est_leaves + 1);
            let root = Self::build_serial_into(
                primary_coords,
                primary_orig,
                offset,
                dim,
                leaf_size,
                all_finite,
                &mut nodes,
                &mut bboxes,
                &mut internal_counts,
                &mut internal_starts,
            );
            return Subtree {
                nodes,
                bboxes,
                internal_counts,
                internal_starts,
                root,
            };
        }

        let (bmin, bmax) = {
            let active_coords: &[f64] = if in_scratch {
                let sc = &scratch.as_ref().expect("scratch present").0;
                // SAFETY: `in_scratch` guarantees `sc` is fully initialized.
                unsafe { std::slice::from_raw_parts(sc.as_ptr().cast::<f64>(), sc.len()) }
            } else {
                primary_coords
            };
            if count >= PAR_PART_MIN {
                compute_bbox_parallel(active_coords, dim)
            } else {
                let mut lo = vec![f64::INFINITY; dim];
                let mut hi = vec![f64::NEG_INFINITY; dim];
                compute_bbox_serial(active_coords, dim, &mut lo, &mut hi);
                (lo, hi)
            }
        };

        let mut split_dim = 0usize;
        let mut max_spread = -1.0_f64;
        for d in 0..dim {
            let spread = bmax[d] - bmin[d];
            if spread > max_spread {
                max_spread = spread;
                split_dim = d;
            }
        }
        if !(max_spread > 0.0) {
            if in_scratch {
                let (sc, so) = scratch.expect("scratch present");
                // SAFETY: `in_scratch` guarantees `sc`/`so` are fully initialized.
                unsafe {
                    primary_coords.copy_from_slice(std::slice::from_raw_parts(
                        sc.as_ptr().cast::<f64>(),
                        sc.len(),
                    ));
                    primary_orig.copy_from_slice(std::slice::from_raw_parts(
                        so.as_ptr().cast::<usize>(),
                        so.len(),
                    ));
                }
            }
            let is_repeated = all_finite || {
                let first = &primary_coords[..dim];
                primary_coords.chunks_exact(dim).all(|p| p == first)
            };
            if is_repeated {
                primary_orig.sort_unstable();
            }
            return Subtree {
                nodes: vec![CompactNode::leaf(offset, offset + count, is_repeated)],
                bboxes: Vec::new(),
                internal_counts: Vec::new(),
                internal_starts: Vec::new(),
                root: 0,
            };
        }

        let lo = bmin[split_dim];
        let hi = bmax[split_dim];
        let mid = lo.midpoint(hi);
        let split_val = if !lo.is_finite() || !hi.is_finite() {
            0.0
        } else if mid > lo {
            mid
        } else {
            hi
        };

        let (mid_pos, next_in_scratch) = if count >= PAR_PART_MIN {
            if let Some((sc, so)) = scratch.as_mut() {
                let m = if in_scratch {
                    // SAFETY: `in_scratch` guarantees `sc`/`so` are fully initialized;
                    // `primary_coords`/`primary_orig` have identical layout to `MaybeUninit`.
                    let (sc_init, so_init, pc_uninit, po_uninit) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(sc.as_mut_ptr().cast::<f64>(), sc.len()),
                            std::slice::from_raw_parts_mut(
                                so.as_mut_ptr().cast::<usize>(),
                                so.len(),
                            ),
                            std::slice::from_raw_parts_mut(
                                primary_coords.as_mut_ptr().cast::<std::mem::MaybeUninit<f64>>(),
                                primary_coords.len(),
                            ),
                            std::slice::from_raw_parts_mut(
                                primary_orig.as_mut_ptr().cast::<std::mem::MaybeUninit<usize>>(),
                                primary_orig.len(),
                            ),
                        )
                    };
                    partition_scatter_parallel(
                        sc_init,
                        so_init,
                        pc_uninit,
                        po_uninit,
                        dim,
                        split_dim,
                        split_val,
                    )
                } else {
                    partition_scatter_parallel(
                        primary_coords,
                        primary_orig,
                        sc,
                        so,
                        dim,
                        split_dim,
                        split_val,
                    )
                };
                if m == 0 || m == count {
                    (m, in_scratch)
                } else {
                    (m, !in_scratch)
                }
            } else {
                let m = partition_inplace_serial(primary_coords, primary_orig, dim, split_dim, split_val);
                (m, false)
            }
        } else {
            if in_scratch {
                let (sc, so) = scratch.take().expect("scratch present");
                // SAFETY: `in_scratch` guarantees `sc`/`so` are fully initialized.
                unsafe {
                    primary_coords.copy_from_slice(std::slice::from_raw_parts(
                        sc.as_ptr().cast::<f64>(),
                        sc.len(),
                    ));
                    primary_orig.copy_from_slice(std::slice::from_raw_parts(
                        so.as_ptr().cast::<usize>(),
                        so.len(),
                    ));
                }
            } else {
                scratch = None;
            }
            let m = partition_inplace_serial(primary_coords, primary_orig, dim, split_dim, split_val);
            (m, false)
        };

        if mid_pos == 0 || mid_pos == count {
            if next_in_scratch {
                let (sc, so) = scratch.expect("scratch present");
                // SAFETY: `next_in_scratch` guarantees `sc`/`so` are fully initialized.
                unsafe {
                    primary_coords.copy_from_slice(std::slice::from_raw_parts(
                        sc.as_ptr().cast::<f64>(),
                        sc.len(),
                    ));
                    primary_orig.copy_from_slice(std::slice::from_raw_parts(
                        so.as_ptr().cast::<usize>(),
                        so.len(),
                    ));
                }
            }
            return Subtree {
                nodes: vec![CompactNode::leaf(offset, offset + count, false)],
                bboxes: Vec::new(),
                internal_counts: Vec::new(),
                internal_starts: Vec::new(),
                root: 0,
            };
        }

        let (c_left, c_right) = primary_coords.split_at_mut(mid_pos * dim);
        let (o_left, o_right) = primary_orig.split_at_mut(mid_pos);
        let (s_left, s_right) = match scratch {
            Some((sc, so)) => {
                let (scl, scr) = sc.split_at_mut(mid_pos * dim);
                let (sol, sor) = so.split_at_mut(mid_pos);
                (Some((scl, sol)), Some((scr, sor)))
            }
            None => (None, None),
        };
        let (mut left_sub, right_sub) = rayon::join(
            || {
                Self::build_subtree_parallel(
                    c_left,
                    o_left,
                    s_left,
                    next_in_scratch,
                    offset,
                    dim,
                    leaf_size,
                    all_finite,
                )
            },
            || {
                Self::build_subtree_parallel(
                    c_right,
                    o_right,
                    s_right,
                    next_in_scratch,
                    offset + mid_pos,
                    dim,
                    leaf_size,
                    all_finite,
                )
            },
        );

        // Merge right_sub and root into left_sub to avoid copying left_sub.
        let node_off = left_sub.nodes.len() as u32;
        let bbox_off = left_sub.internal_counts.len() as u32;
        left_sub.nodes.reserve(right_sub.nodes.len() + 1);
        for mut nd in right_sub.nodes {
            if !nd.is_leaf() {
                nd.a += node_off;
                nd.b += node_off;
                nd.c += bbox_off;
            }
            left_sub.nodes.push(nd);
        }
        left_sub.bboxes.extend_from_slice(&right_sub.bboxes);
        left_sub
            .internal_counts
            .extend_from_slice(&right_sub.internal_counts);
        left_sub
            .internal_starts
            .extend_from_slice(&right_sub.internal_starts);

        let root_bbox_idx = left_sub.internal_counts.len();
        left_sub.bboxes.extend_from_slice(&bmin);
        left_sub.bboxes.extend_from_slice(&bmax);
        left_sub.internal_counts.push(count as u32);
        left_sub.internal_starts.push(offset as u32);
        let root_id = left_sub.nodes.len();
        left_sub.nodes.push(CompactNode::internal(
            split_dim,
            split_val,
            left_sub.root,
            right_sub.root + node_off as usize,
            root_bbox_idx,
        ));
        left_sub.root = root_id;
        left_sub
    }

    #[allow(clippy::too_many_arguments)]
    fn build_serial_into(
        coords: &mut [f64],
        orig: &mut [usize],
        offset: usize,
        dim: usize,
        leaf_size: usize,
        all_finite: bool,
        nodes: &mut Vec<CompactNode>,
        bboxes: &mut Vec<f64>,
        internal_counts: &mut Vec<u32>,
        internal_starts: &mut Vec<u32>,
    ) -> usize {
        let count = orig.len();
        if count <= leaf_size || dim == 0 {
            let id = nodes.len();
            nodes.push(CompactNode::leaf(offset, offset + count, false));
            return id;
        }

        let bbox_idx = internal_counts.len();
        let bbox_offset = bboxes.len();
        bboxes.resize(bbox_offset + 2 * dim, 0.0);
        let (bmin_slice, bmax_slice) = bboxes[bbox_offset..bbox_offset + 2 * dim].split_at_mut(dim);
        compute_bbox_serial(coords, dim, bmin_slice, bmax_slice);

        let mut split_dim = 0usize;
        let mut max_spread = -1.0_f64;
        for d in 0..dim {
            let spread = bmax_slice[d] - bmin_slice[d];
            if spread > max_spread {
                max_spread = spread;
                split_dim = d;
            }
        }
        if !(max_spread > 0.0) {
            bboxes.truncate(bbox_offset);
            let is_repeated = all_finite || {
                let first = &coords[..dim];
                coords.chunks_exact(dim).all(|p| p == first)
            };
            if is_repeated {
                orig.sort_unstable();
            }
            let id = nodes.len();
            nodes.push(CompactNode::leaf(offset, offset + count, is_repeated));
            return id;
        }

        let lo = bmin_slice[split_dim];
        let hi = bmax_slice[split_dim];
        let mid = lo.midpoint(hi);
        let split_val = if !lo.is_finite() || !hi.is_finite() {
            0.0
        } else if mid > lo {
            mid
        } else {
            hi
        };

        let mid_pos = partition_inplace_serial(coords, orig, dim, split_dim, split_val);
        if mid_pos == 0 || mid_pos == count {
            bboxes.truncate(bbox_offset);
            let id = nodes.len();
            nodes.push(CompactNode::leaf(offset, offset + count, false));
            return id;
        }

        internal_counts.push(count as u32);
        internal_starts.push(offset as u32);
        let node_id = nodes.len();
        nodes.push(CompactNode::leaf(offset, offset + count, false)); // placeholder

        let (c_left, c_right) = coords.split_at_mut(mid_pos * dim);
        let (o_left, o_right) = orig.split_at_mut(mid_pos);
        let left = Self::build_serial_into(
            c_left,
            o_left,
            offset,
            dim,
            leaf_size,
            all_finite,
            nodes,
            bboxes,
            internal_counts,
            internal_starts,
        );
        let right = Self::build_serial_into(
            c_right,
            o_right,
            offset + mid_pos,
            dim,
            leaf_size,
            all_finite,
            nodes,
            bboxes,
            internal_counts,
            internal_starts,
        );

        nodes[node_id] = CompactNode::internal(split_dim, split_val, left, right, bbox_idx);
        node_id
    }

    pub fn n_points(&self) -> usize {
        self.n_points
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub(crate) fn orig_indices(&self) -> &[usize] {
        &self.orig_indices
    }

    #[inline]
    pub(crate) fn all_finite(&self) -> bool {
        self.all_finite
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
        let soa = if finite && (p.is_infinite() || p == 2.0) {
            self.leaf_soa()
        } else {
            &[]
        };
        if p.is_infinite() {
            self.knn_search_dispatch(self.root, q, k_eff, Chebyshev, finite, use_avx2, soa, &mut best);
        } else if p == 2.0 {
            self.knn_search_dispatch(self.root, q, k_eff, Euclidean, finite, use_avx2, soa, &mut best);
        } else {
            self.knn_search_dispatch(self.root, q, k_eff, Lp(p), finite, use_avx2, soa, &mut best);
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
        leaf_soa: &[f64],
        best: &mut Vec<(f64, usize)>,
    ) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller checked `has_avx2_fma()` once per batch/query so the
            // entire tree traversal and all SoA leaf scans inline under AVX2+FMA.
            unsafe {
                self.knn_search_avx2(node_idx, q, k, metric, all_finite, leaf_soa, best)
            };
            return;
        }
        let _ = use_avx2;
        self.knn_search(node_idx, q, k, metric, all_finite, leaf_soa, best);
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn knn_search_avx2(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: impl Norm,
        all_finite: bool,
        leaf_soa: &[f64],
        best: &mut Vec<(f64, usize)>,
    ) {
        let node = self.nodes[node_idx];
        if node.is_leaf() {
            let start = node.start();
            let end = node.end();
            let repeated = node.repeated();
            let dim = self.dim;
            let stop = if repeated { end.min(start + k) } else { end };
            if !repeated && !leaf_soa.is_empty() {
                let len = end - start;
                let soa = &leaf_soa[start * dim..end * dim];
                let aos = &self.coords[start * dim..end * dim];
                let origs = &self.orig_indices[start..end];
                if metric.knn_leaf_soa(soa, aos, origs, len, q, k, all_finite, best) {
                    return;
                }
            }
            for pos in start..stop {
                let pt = &self.coords[pos * dim..(pos + 1) * dim];
                let rd = metric.distance(q, pt);
                let orig = self.orig_indices[pos];
                insert_knn_candidate(best, k, rd, orig);
            }
        } else {
            let dim = self.dim;
            let split_dim = node.split_dim();
            let split_val = node.split_val;
            if best.len() == k {
                let bbox_offset = node.bbox_idx() * 2 * dim;
                let bbox_min = &self.bboxes[bbox_offset..bbox_offset + dim];
                let bbox_max = &self.bboxes[bbox_offset + dim..bbox_offset + 2 * dim];
                let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                if metric.bound(min_d, q.len(), false) > best[k - 1].0 {
                    return;
                }
            }
            let (near, far) = if q[split_dim] < split_val {
                (node.left(), node.right())
            } else {
                (node.right(), node.left())
            };
            unsafe { self.knn_search_avx2(near, q, k, metric, all_finite, leaf_soa, best) };
            let plane_dist = (q[split_dim] - split_val).abs();
            if best.len() < k || !(plane_dist > best[k - 1].0) {
                unsafe { self.knn_search_avx2(far, q, k, metric, all_finite, leaf_soa, best) };
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn knn_search(
        &self,
        node_idx: usize,
        q: &[f64],
        k: usize,
        metric: impl Norm,
        all_finite: bool,
        leaf_soa: &[f64],
        best: &mut Vec<(f64, usize)>,
    ) {
        let node = self.nodes[node_idx];
        if node.is_leaf() {
            let start = node.start();
            let end = node.end();
            let repeated = node.repeated();
            let dim = self.dim;
            let stop = if repeated { end.min(start + k) } else { end };
            if !repeated && !leaf_soa.is_empty() {
                let len = end - start;
                let soa = &leaf_soa[start * dim..end * dim];
                let aos = &self.coords[start * dim..end * dim];
                let origs = &self.orig_indices[start..end];
                if metric.knn_leaf_soa(soa, aos, origs, len, q, k, all_finite, best) {
                    return;
                }
            }
            for pos in start..stop {
                let pt = &self.coords[pos * dim..(pos + 1) * dim];
                let rd = metric.distance(q, pt);
                let orig = self.orig_indices[pos];
                insert_knn_candidate(best, k, rd, orig);
            }
        } else {
            let dim = self.dim;
            let split_dim = node.split_dim();
            let split_val = node.split_val;
            if best.len() == k {
                let bbox_offset = node.bbox_idx() * 2 * dim;
                let bbox_min = &self.bboxes[bbox_offset..bbox_offset + dim];
                let bbox_max = &self.bboxes[bbox_offset + dim..bbox_offset + 2 * dim];
                let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
                if metric.bound(min_d, q.len(), false) > best[k - 1].0 {
                    return;
                }
            }
            let (near, far) = if q[split_dim] < split_val {
                (node.left(), node.right())
            } else {
                (node.right(), node.left())
            };
            self.knn_search(near, q, k, metric, all_finite, leaf_soa, best);
            let plane_dist = (q[split_dim] - split_val).abs();
            if best.len() < k || !(plane_dist > best[k - 1].0) {
                self.knn_search(far, q, k, metric, all_finite, leaf_soa, best);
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
            self.query_batch(queries, k, Chebyshev, true)
        } else if p == 2.0 {
            self.query_batch(queries, k, Euclidean, true)
        } else {
            self.query_batch(queries, k, Lp(p), false)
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
            self.query_batch(queries, k, Chebyshev, true)
        } else {
            self.query_batch(queries, k, Product { p, first, second }, p == 2.0)
        }
    }

    fn query_batch(
        &self,
        queries: &ArrayView2<f64>,
        k: usize,
        metric: impl Norm,
        want_soa: bool,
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
        let leaf_soa = if want_soa && self.all_finite {
            self.leaf_soa()
        } else {
            &[]
        };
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
                    self.knn_search_dispatch(
                        self.root, q, k_eff, metric, finite, use_avx2, leaf_soa, best,
                    );
                    for (j, &(distance, index)) in best.iter().enumerate() {
                        ds[j] = distance;
                        ids[j] = index;
                    }
                },
            );
        (dists, idxs)
    }

    /// Distances alone, in `queries`' tree order (avoids intermediate scatter when fused).
    pub(crate) fn kth_distances_in_tree_order(&self, queries: &Self, k: usize, p: f64) -> Vec<f64> {
        if p.is_infinite() {
            self.kth_by_tree_order_chebyshev(queries, k)
        } else if p == 2.0 {
            self.kth_by_tree_order_euclidean(queries, k)
        } else {
            self.kth_by_tree_order_generic(queries, k, Lp(p))
        }
    }

    /// Distances alone, in the original order of the query samples.
    /// WKV uses a different reference tree for its cross-sample term.
    pub(crate) fn kth_distances(&self, queries: &Self, k: usize, p: f64) -> Vec<f64> {
        let radii = self.kth_distances_in_tree_order(queries, k, p);
        queries.original_order(&radii)
    }

    pub(crate) fn kth_product_distances(
        &self,
        k: usize,
        p: f64,
        first: usize,
        second: usize,
    ) -> Vec<f64> {
        let radii = if p.is_infinite() {
            self.kth_by_tree_order_chebyshev(self, k)
        } else {
            self.kth_by_tree_order_generic(self, k, Product { p, first, second })
        };
        self.original_order(&radii)
    }

    fn kth_by_tree_order_chebyshev(&self, queries: &Self, k: usize) -> Vec<f64> {
        debug_assert_eq!(queries.dim, self.dim);
        if k == 0 || k > self.n_points {
            return vec![0.0; queries.n_points];
        }
        let both_finite = self.all_finite && queries.all_finite;
        let use_avx2 = has_avx2_fma();
        if both_finite && k <= 16 {
            let dim = self.dim;
            let n_q = queries.n_points;
            let mut out: Vec<f64> = Vec::with_capacity(n_q);
            let spare = &mut out.spare_capacity_mut()[..n_q];
            spare.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
                let base = ci * 64;
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let pos = base + j;
                    let q = &queries.coords[pos * dim..(pos + 1) * dim];
                    let val = {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            // SAFETY: `has_avx2_fma()` verified above.
                            unsafe { self.kth_chebyshev_small_avx2(q, k) }
                        } else {
                            self.kth_chebyshev_small(q, k)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            self.kth_chebyshev_small(q, k)
                        }
                    };
                    slot.write(val);
                }
            });
            // SAFETY: All `n_q` slots were initialized above.
            unsafe { out.set_len(n_q) };
            return out;
        }
        self.kth_by_fallback(queries, k, Chebyshev, true)
    }

    fn kth_by_tree_order_euclidean(&self, queries: &Self, k: usize) -> Vec<f64> {
        debug_assert_eq!(queries.dim, self.dim);
        if k == 0 || k > self.n_points {
            return vec![0.0; queries.n_points];
        }
        let both_finite = self.all_finite && queries.all_finite;
        let use_avx2 = has_avx2_fma();
        if both_finite && k <= 16 {
            let dim = self.dim;
            let n_q = queries.n_points;
            let mut out: Vec<f64> = Vec::with_capacity(n_q);
            let spare = &mut out.spare_capacity_mut()[..n_q];
            spare.par_chunks_mut(64).enumerate().for_each(|(ci, chunk)| {
                let base = ci * 64;
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let pos = base + j;
                    let q = &queries.coords[pos * dim..(pos + 1) * dim];
                    let val = {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            // SAFETY: `has_avx2_fma()` verified above.
                            unsafe { self.kth_euclidean_small_avx2(q, k) }
                        } else {
                            self.kth_euclidean_small(q, k)
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        {
                            self.kth_euclidean_small(q, k)
                        }
                    };
                    slot.write(val);
                }
            });
            // SAFETY: All `n_q` slots were initialized above.
            unsafe { out.set_len(n_q) };
            return out;
        }
        self.kth_by_fallback(queries, k, Euclidean, true)
    }

    fn kth_by_tree_order_generic(&self, queries: &Self, k: usize, metric: impl Norm) -> Vec<f64> {
        debug_assert_eq!(queries.dim, self.dim);
        if k == 0 || k > self.n_points {
            return vec![0.0; queries.n_points];
        }
        let both_finite = self.all_finite && queries.all_finite;
        if both_finite && k <= 16 {
            let dim = self.dim;
            return (0..queries.n_points)
                .into_par_iter()
                .map(|pos| {
                    let q = &queries.coords[pos * dim..(pos + 1) * dim];
                    self.kth_generic_small(q, k, metric)
                })
                .collect();
        }
        self.kth_by_fallback(queries, k, metric, false)
    }

    fn kth_by_fallback(
        &self,
        queries: &Self,
        k: usize,
        metric: impl Norm,
        want_soa: bool,
    ) -> Vec<f64> {
        let both_finite = self.all_finite && queries.all_finite;
        let use_avx2 = has_avx2_fma();
        let leaf_soa = if want_soa && self.all_finite {
            self.leaf_soa()
        } else {
            &[]
        };
        (0..queries.n_points)
            .into_par_iter()
            .map_init(
                || Vec::with_capacity(k),
                |best, pos| {
                    let q = &queries.coords[pos * self.dim..(pos + 1) * self.dim];
                    best.clear();
                    let finite =
                        both_finite || (self.all_finite && q.iter().all(|v| v.is_finite()));
                    self.knn_search_dispatch(
                        self.root, q, k, metric, finite, use_avx2, leaf_soa, best,
                    );
                    best[k - 1].0
                },
            )
            .collect()
    }

    #[inline(always)]
    fn cheb_bbox_min_dist(&self, q: &[f64], bbox_idx: usize) -> f64 {
        let dim = self.dim;
        let off = bbox_idx * 2 * dim;
        let bmin = &self.bboxes[off..off + dim];
        let bmax = &self.bboxes[off + dim..off + 2 * dim];
        match dim {
            1 => {
                let g = (bmin[0] - q[0]).max(q[0] - bmax[0]);
                if g > 0.0 { g } else { 0.0 }
            }
            2 => {
                let g0 = (bmin[0] - q[0]).max(q[0] - bmax[0]);
                let g1 = (bmin[1] - q[1]).max(q[1] - bmax[1]);
                let m = if g0 > g1 { g0 } else { g1 };
                if m > 0.0 { m } else { 0.0 }
            }
            3 => {
                let g0 = (bmin[0] - q[0]).max(q[0] - bmax[0]);
                let g1 = (bmin[1] - q[1]).max(q[1] - bmax[1]);
                let g2 = (bmin[2] - q[2]).max(q[2] - bmax[2]);
                let m = g0.max(g1).max(g2);
                if m > 0.0 { m } else { 0.0 }
            }
            _ => {
                let mut m = 0.0_f64;
                for d in 0..dim {
                    let g = (bmin[d] - q[d]).max(q[d] - bmax[d]);
                    if g > m {
                        m = g;
                    }
                }
                m
            }
        }
    }

    #[inline(always)]
    fn scan_cheb_leaf_small(&self, q: &[f64], start: usize, end: usize, kth: &mut SmallKth) {
        let dim = self.dim;
        let pts = &self.coords[start * dim..end * dim];
        let mut w = kth.worst;
        match dim {
            1 => {
                let q0 = q[0];
                for &p0 in pts {
                    let d = (q0 - p0).abs();
                    if d < w {
                        kth.push(d);
                        w = kth.worst;
                    }
                }
            }
            2 => {
                let (q0, q1) = (q[0], q[1]);
                for pt in pts.chunks_exact(2) {
                    let d0 = (q0 - pt[0]).abs();
                    if d0 < w {
                        let d1 = (q1 - pt[1]).abs();
                        let d = if d1 > d0 { d1 } else { d0 };
                        if d < w {
                            kth.push(d);
                            w = kth.worst;
                        }
                    }
                }
            }
            3 => {
                let (q0, q1, q2) = (q[0], q[1], q[2]);
                for pt in pts.chunks_exact(3) {
                    let d0 = (q0 - pt[0]).abs();
                    if d0 < w {
                        let d1 = (q1 - pt[1]).abs();
                        let d = if d1 > d0 { d1 } else { d0 };
                        if d < w {
                            let d2 = (q2 - pt[2]).abs();
                            let d = if d2 > d { d2 } else { d };
                            if d < w {
                                kth.push(d);
                                w = kth.worst;
                            }
                        }
                    }
                }
            }
            4 => {
                let (q0, q1, q2, q3) = (q[0], q[1], q[2], q[3]);
                for pt in pts.chunks_exact(4) {
                    let d0 = (q0 - pt[0]).abs();
                    if d0 < w {
                        let d1 = (q1 - pt[1]).abs();
                        let mut d = if d1 > d0 { d1 } else { d0 };
                        if d < w {
                            let d2 = (q2 - pt[2]).abs();
                            if d2 > d { d = d2; }
                            if d < w {
                                let d3 = (q3 - pt[3]).abs();
                                if d3 > d { d = d3; }
                                if d < w {
                                    kth.push(d);
                                    w = kth.worst;
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                for pt in pts.chunks_exact(dim) {
                    let mut d = 0.0_f64;
                    let mut pruned = false;
                    for ax in 0..dim {
                        let ad = (q[ax] - pt[ax]).abs();
                        if ad > d {
                            d = ad;
                            if d >= w {
                                pruned = true;
                                break;
                            }
                        }
                    }
                    if !pruned && d < w {
                        kth.push(d);
                        w = kth.worst;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn kth_chebyshev_small_impl(&self, q: &[f64], k: usize) -> f64 {
        use std::mem::MaybeUninit;
        let mut kth = SmallKth::new(k);
        let mut stack: [MaybeUninit<(u32, f64)>; 64] = [MaybeUninit::uninit(); 64];
        let mut overflow: Vec<(u32, f64)> = Vec::new();
        let mut sp = 0usize;
        let mut cur = self.root;
        let mut check_bbox = false;

        loop {
            let node = self.nodes[cur];
            if node.is_leaf() {
                let start = node.start();
                let end = node.end();
                if node.repeated() {
                    let dim = self.dim;
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    let d = Chebyshev.distance(q, pt);
                    let reps = (end - start).min(k);
                    kth.push_repeated(d, reps);
                } else {
                    self.scan_cheb_leaf_small(q, start, end, &mut kth);
                }
                loop {
                    let next = if !overflow.is_empty() {
                        overflow.pop()
                    } else if sp > 0 {
                        sp -= 1;
                        // SAFETY: `stack[sp]` was initialized when `sp` was incremented.
                        Some(unsafe { stack[sp].assume_init() })
                    } else {
                        None
                    };
                    match next {
                        Some((nid, lb)) => {
                            if kth.is_full() && lb >= kth.worst {
                                continue;
                            }
                            cur = nid as usize;
                            check_bbox = true;
                            break;
                        }
                        None => return kth.worst,
                    }
                }
            } else {
                if check_bbox && kth.is_full() {
                    if self.cheb_bbox_min_dist(q, node.bbox_idx()) >= kth.worst {
                        loop {
                            let next = if !overflow.is_empty() {
                                overflow.pop()
                            } else if sp > 0 {
                                sp -= 1;
                                // SAFETY: `stack[sp]` was initialized when `sp` was incremented.
                                Some(unsafe { stack[sp].assume_init() })
                            } else {
                                None
                            };
                            match next {
                                Some((nid, lb)) => {
                                    if kth.is_full() && lb >= kth.worst {
                                        continue;
                                    }
                                    cur = nid as usize;
                                    check_bbox = true;
                                    break;
                                }
                                None => return kth.worst,
                            }
                        }
                        continue;
                    }
                }
                let diff = q[node.split_dim()] - node.split_val;
                let (near, far) = if diff < 0.0 {
                    (node.left(), node.right())
                } else {
                    (node.right(), node.left())
                };
                let plane_dist = diff.abs();
                if !kth.is_full() || plane_dist < kth.worst {
                    if sp < stack.len() {
                        stack[sp].write((far as u32, plane_dist));
                        sp += 1;
                    } else {
                        overflow.push((far as u32, plane_dist));
                    }
                }
                cur = near;
                check_bbox = false;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn kth_chebyshev_small_avx2(&self, q: &[f64], k: usize) -> f64 {
        self.kth_chebyshev_small_impl(q, k)
    }

    fn kth_chebyshev_small(&self, q: &[f64], k: usize) -> f64 {
        self.kth_chebyshev_small_impl(q, k)
    }

    #[inline(always)]
    fn kth_euclidean_small_impl(&self, q: &[f64], k: usize) -> f64 {
        let mut kth = SmallKth::new(k);
        let mut stack = [(0u32, 0.0_f64); 128];
        let mut overflow: Vec<(u32, f64)> = Vec::new();
        let mut sp = 0usize;
        let mut cur = self.root;
        let mut check_bbox = false;
        let dim = self.dim;
        let max_safe_r = 0.5 * (f64::MAX / (dim.max(1) as f64)).sqrt();
        let slack = 1.0 + (8.0 + 4.0 * dim as f64) * f64::EPSILON;

        loop {
            let node = self.nodes[cur];
            if node.is_leaf() {
                let start = node.start();
                let end = node.end();
                if node.repeated() {
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    let d = Euclidean.distance(q, pt);
                    let reps = (end - start).min(k);
                    kth.push_repeated(d, reps);
                } else {
                    let pts = &self.coords[start * dim..end * dim];
                    let w = kth.worst;
                    if kth.is_full() && dim >= 2 && w > 1.0e-140 && w < max_safe_r {
                        let mut hi = (w * w) * slack;
                        for pt in pts.chunks_exact(dim) {
                            let mut sq = 0.0_f64;
                            for ax in 0..dim {
                                let diff = q[ax] - pt[ax];
                                sq += diff * diff;
                            }
                            if sq <= hi {
                                let d = Euclidean.distance(q, pt);
                                if d < kth.worst {
                                    kth.push(d);
                                    let nw = kth.worst;
                                    hi = if nw > 1.0e-140 {
                                        (nw * nw) * slack
                                    } else {
                                        1.0e-278
                                    };
                                }
                            }
                        }
                    } else {
                        for pt in pts.chunks_exact(dim) {
                            let d = Euclidean.distance(q, pt);
                            kth.push(d);
                        }
                    }
                }
                loop {
                    let next = if !overflow.is_empty() {
                        overflow.pop()
                    } else if sp > 0 {
                        sp -= 1;
                        Some(stack[sp])
                    } else {
                        None
                    };
                    match next {
                        Some((nid, lb)) => {
                            if kth.is_full() && lb > kth.worst {
                                continue;
                            }
                            cur = nid as usize;
                            check_bbox = true;
                            break;
                        }
                        None => return kth.worst,
                    }
                }
            } else {
                if check_bbox && kth.is_full() {
                    let off = node.bbox_idx() * 2 * dim;
                    let bmin = &self.bboxes[off..off + dim];
                    let bmax = &self.bboxes[off + dim..off + 2 * dim];
                    let min_d = Self::bbox_min_dist(q, bmin, bmax, Euclidean);
                    if Euclidean.bound(min_d, dim, false) > kth.worst {
                        loop {
                            let next = if !overflow.is_empty() {
                                overflow.pop()
                            } else if sp > 0 {
                                sp -= 1;
                                Some(stack[sp])
                            } else {
                                None
                            };
                            match next {
                                Some((nid, lb)) => {
                                    if kth.is_full() && lb > kth.worst {
                                        continue;
                                    }
                                    cur = nid as usize;
                                    check_bbox = true;
                                    break;
                                }
                                None => return kth.worst,
                            }
                        }
                        continue;
                    }
                }
                let diff = q[node.split_dim()] - node.split_val;
                let (near, far) = if diff < 0.0 {
                    (node.left(), node.right())
                } else {
                    (node.right(), node.left())
                };
                let plane_dist = diff.abs();
                if !kth.is_full() || !(plane_dist > kth.worst) {
                    if sp < stack.len() {
                        stack[sp] = (far as u32, plane_dist);
                        sp += 1;
                    } else {
                        overflow.push((far as u32, plane_dist));
                    }
                }
                cur = near;
                check_bbox = false;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn kth_euclidean_small_avx2(&self, q: &[f64], k: usize) -> f64 {
        self.kth_euclidean_small_impl(q, k)
    }

    fn kth_euclidean_small(&self, q: &[f64], k: usize) -> f64 {
        self.kth_euclidean_small_impl(q, k)
    }

    fn kth_generic_small(&self, q: &[f64], k: usize, metric: impl Norm) -> f64 {
        let mut kth = SmallKth::new(k);
        let mut stack = [(0u32, 0.0_f64); 128];
        let mut overflow: Vec<(u32, f64)> = Vec::new();
        let mut sp = 0usize;
        let mut cur = self.root;
        let mut check_bbox = false;
        let dim = self.dim;

        loop {
            let node = self.nodes[cur];
            if node.is_leaf() {
                let start = node.start();
                let end = node.end();
                if node.repeated() {
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    let d = metric.distance(q, pt);
                    let reps = (end - start).min(k);
                    kth.push_repeated(d, reps);
                } else {
                    for pos in start..end {
                        let pt = &self.coords[pos * dim..(pos + 1) * dim];
                        let d = metric.distance(q, pt);
                        kth.push(d);
                    }
                }
                loop {
                    let next = if !overflow.is_empty() {
                        overflow.pop()
                    } else if sp > 0 {
                        sp -= 1;
                        Some(stack[sp])
                    } else {
                        None
                    };
                    match next {
                        Some((nid, lb)) => {
                            if kth.is_full() && lb > kth.worst {
                                continue;
                            }
                            cur = nid as usize;
                            check_bbox = true;
                            break;
                        }
                        None => return kth.worst,
                    }
                }
            } else {
                if check_bbox && kth.is_full() {
                    let off = node.bbox_idx() * 2 * dim;
                    let bmin = &self.bboxes[off..off + dim];
                    let bmax = &self.bboxes[off + dim..off + 2 * dim];
                    let min_d = Self::bbox_min_dist(q, bmin, bmax, metric);
                    if metric.bound(min_d, dim, false) > kth.worst {
                        loop {
                            let next = if !overflow.is_empty() {
                                overflow.pop()
                            } else if sp > 0 {
                                sp -= 1;
                                Some(stack[sp])
                            } else {
                                None
                            };
                            match next {
                                Some((nid, lb)) => {
                                    if kth.is_full() && lb > kth.worst {
                                        continue;
                                    }
                                    cur = nid as usize;
                                    check_bbox = true;
                                    break;
                                }
                                None => return kth.worst,
                            }
                        }
                        continue;
                    }
                }
                let diff = q[node.split_dim()] - node.split_val;
                let (near, far) = if diff < 0.0 {
                    (node.left(), node.right())
                } else {
                    (node.right(), node.left())
                };
                let plane_dist = diff.abs();
                if !kth.is_full() || !(plane_dist > kth.worst) {
                    if sp < stack.len() {
                        stack[sp] = (far as u32, plane_dist);
                        sp += 1;
                    } else {
                        overflow.push((far as u32, plane_dist));
                    }
                }
                cur = near;
                check_bbox = false;
            }
        }
    }

    fn original_order<T: Default + Copy>(&self, values: &[T]) -> Vec<T> {
        let mut ordered = vec![T::default(); self.n_points];
        for (&idx, &value) in self.orig_indices.iter().zip(values) {
            ordered[idx] = value;
        }
        ordered
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn count_ball_dispatch<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: impl Norm,
        all_finite: bool,
        use_avx2: bool,
        leaf_soa: &[f64],
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller checked `has_avx2_fma()` once per batch/query so the
            // entire tree traversal and all SoA leaf scans inline under AVX2+FMA.
            return unsafe {
                self.count_ball_node_avx2::<STRICT>(
                    node_idx, q, radius, metric, all_finite, leaf_soa,
                )
            };
        }
        let _ = use_avx2;
        self.count_ball_node::<STRICT>(node_idx, q, radius, metric, all_finite, leaf_soa)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn count_ball_node_avx2<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: impl Norm,
        all_finite: bool,
        leaf_soa: &[f64],
    ) -> usize {
        let inside = |d: f64| if STRICT { d < radius } else { d <= radius };
        let node = self.nodes[node_idx];
        if node.is_leaf() {
            let start = node.start();
            let end = node.end();
            let dim = self.dim;
            if node.repeated() {
                let pt = &self.coords[start * dim..(start + 1) * dim];
                return if inside(metric.distance(q, pt)) {
                    end - start
                } else {
                    0
                };
            }
            let len = end - start;
            let aos = &self.coords[start * dim..end * dim];
            if !leaf_soa.is_empty() {
                let soa = &leaf_soa[start * dim..end * dim];
                if let Some(count) =
                    metric.count_leaf_soa::<STRICT>(soa, aos, len, q, radius, all_finite)
                {
                    return count;
                }
            }
            if let Some(count) = metric.count_leaf::<STRICT>(aos, q, radius) {
                return count;
            }
            let mut cnt = 0;
            for pos in start..end {
                let pt = &self.coords[pos * dim..(pos + 1) * dim];
                if inside(metric.distance(q, pt)) {
                    cnt += 1;
                }
            }
            cnt
        } else {
            let dim = self.dim;
            let bbox_idx = node.bbox_idx();
            let bbox_offset = bbox_idx * 2 * dim;
            let bbox_min = &self.bboxes[bbox_offset..bbox_offset + dim];
            let bbox_max = &self.bboxes[bbox_offset + dim..bbox_offset + 2 * dim];
            let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
            if !min_d.is_nan() && !inside(metric.bound(min_d, q.len(), false)) {
                return 0;
            }
            let max_d = Self::bbox_max_dist(q, bbox_min, bbox_max, metric);
            if !max_d.is_nan() && inside(metric.bound(max_d, q.len(), true)) {
                return self.internal_counts[bbox_idx] as usize;
            }
            unsafe {
                self.count_ball_node_avx2::<STRICT>(
                    node.left(), q, radius, metric, all_finite, leaf_soa,
                ) + self.count_ball_node_avx2::<STRICT>(
                    node.right(), q, radius, metric, all_finite, leaf_soa,
                )
            }
        }
    }

    /// Compare the distance itself on open KSG-1 balls and closed
    /// KSG-2 and sample-entropy balls. Re-exponentiating the radius
    /// can move boundary points to the wrong side of the test.
    #[allow(clippy::too_many_arguments)]
    fn count_ball_node<const STRICT: bool>(
        &self,
        node_idx: usize,
        q: &[f64],
        radius: f64,
        metric: impl Norm,
        all_finite: bool,
        leaf_soa: &[f64],
    ) -> usize {
        let inside = |d: f64| if STRICT { d < radius } else { d <= radius };
        let node = self.nodes[node_idx];
        if node.is_leaf() {
            let start = node.start();
            let end = node.end();
            let dim = self.dim;
            if node.repeated() {
                let pt = &self.coords[start * dim..(start + 1) * dim];
                return if inside(metric.distance(q, pt)) {
                    end - start
                } else {
                    0
                };
            }
            let len = end - start;
            let aos = &self.coords[start * dim..end * dim];
            if !leaf_soa.is_empty() {
                let soa = &leaf_soa[start * dim..end * dim];
                if let Some(count) =
                    metric.count_leaf_soa::<STRICT>(soa, aos, len, q, radius, all_finite)
                {
                    return count;
                }
            }
            if let Some(count) = metric.count_leaf::<STRICT>(aos, q, radius) {
                return count;
            }
            let mut cnt = 0;
            for pos in start..end {
                let pt = &self.coords[pos * dim..(pos + 1) * dim];
                if inside(metric.distance(q, pt)) {
                    cnt += 1;
                }
            }
            cnt
        } else {
            let dim = self.dim;
            let bbox_idx = node.bbox_idx();
            let bbox_offset = bbox_idx * 2 * dim;
            let bbox_min = &self.bboxes[bbox_offset..bbox_offset + dim];
            let bbox_max = &self.bboxes[bbox_offset + dim..bbox_offset + 2 * dim];
            let min_d = Self::bbox_min_dist(q, bbox_min, bbox_max, metric);
            if !min_d.is_nan() && !inside(metric.bound(min_d, q.len(), false)) {
                return 0;
            }
            let max_d = Self::bbox_max_dist(q, bbox_min, bbox_max, metric);
            if !max_d.is_nan() && inside(metric.bound(max_d, q.len(), true)) {
                return self.internal_counts[bbox_idx] as usize;
            }
            self.count_ball_node::<STRICT>(node.left(), q, radius, metric, all_finite, leaf_soa)
                + self.count_ball_node::<STRICT>(
                    node.right(), q, radius, metric, all_finite, leaf_soa,
                )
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
            self.count_radii(queries, eps, strict, exclude_self, Chebyshev, true)
        } else if p == 2.0 {
            self.count_radii(queries, eps, strict, exclude_self, Euclidean, true)
        } else {
            self.count_radii(queries, eps, strict, exclude_self, Lp(p), false)
        }
    }

    fn count_radii(
        &self,
        queries: &ArrayView2<f64>,
        eps: &[f64],
        strict: bool,
        exclude_self: bool,
        metric: impl Norm,
        want_soa: bool,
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
        let leaf_soa = if want_soa && self.all_finite {
            self.leaf_soa()
        } else {
            &[]
        };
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
                        self.count_ball_dispatch::<true>(
                            self.root, q, r, metric, all_finite, use_avx2, leaf_soa,
                        )
                    } else {
                        self.count_ball_dispatch::<false>(
                            self.root, q, r, metric, all_finite, use_avx2, leaf_soa,
                        )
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

    /// Zero-copy 1D marginal neighbor counts (excluding self) via parallel sort + binary search.
    pub(crate) fn marginal_counts_1d(
        row: ndarray::ArrayView1<f64>,
        eps: &[f64],
        strict: bool,
    ) -> Vec<usize> {
        let mut sorted = row.to_vec();
        if sorted.len() >= 4096 {
            sorted.par_sort_unstable_by(f64::total_cmp);
        } else {
            sorted.sort_unstable_by(f64::total_cmp);
        }
        let finite_cnt = if eps.iter().any(|&r| r.is_infinite() && r > 0.0) {
            sorted.iter().filter(|v| v.is_finite()).count()
        } else {
            0
        };
        (0..row.len())
            .into_par_iter()
            .map(|i| {
                let x = row[i];
                let r = eps[i];
                if r.is_infinite() && r > 0.0 && x.is_finite() {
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
            return Self::marginal_counts_1d(points.row(0), eps, strict);
        }
        let (pts, all_finite) = Self::copy_points_checked(points);
        let leaf_size = if (p.is_infinite() || p == 2.0) && points.nrows() >= 2 {
            COUNT_LEAF_SIZE
        } else {
            LEAF_SIZE
        };
        let eager_soa = all_finite && (p.is_infinite() || p == 2.0);
        let tree =
            Self::build_internal(pts, points.ncols(), points.nrows(), leaf_size, all_finite, eager_soa);
        if p.is_infinite() {
            if tree.all_finite {
                return tree.marginal_cheb_fast(eps, strict);
            }
            tree.marginal_by(eps, strict, Chebyshev, true)
        } else if p == 2.0 {
            tree.marginal_by(eps, strict, Euclidean, true)
        } else {
            tree.marginal_by(eps, strict, Lp(p), false)
        }
    }

    fn marginal_cheb_fast(&self, eps: &[f64], strict: bool) -> Vec<usize> {
        let use_avx2 = has_avx2_fma();
        let leaf_soa = self.leaf_soa();
        let dim = self.dim;
        let counts: Vec<usize> = (0..self.n_points)
            .into_par_iter()
            .map(|pos| {
                let r = eps[self.orig_indices[pos]];
                if r.is_nan() || r < 0.0 || (strict && r == 0.0) {
                    return 0;
                }
                if r.is_infinite() && r > 0.0 {
                    return self.n_points.saturating_sub(1);
                }
                let q = &self.coords[pos * dim..(pos + 1) * dim];
                let cnt = if strict {
                    self.count_ball_cheb_dispatch::<true>(q, r, use_avx2, leaf_soa)
                } else {
                    self.count_ball_cheb_dispatch::<false>(q, r, use_avx2, leaf_soa)
                };
                cnt.saturating_sub(1)
            })
            .collect();
        self.original_order(&counts)
    }

    #[inline]
    fn count_ball_cheb_dispatch<const STRICT: bool>(
        &self,
        q: &[f64],
        radius: f64,
        use_avx2: bool,
        leaf_soa: &[f64],
    ) -> usize {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller checked `has_avx2_fma()`.
            return unsafe { self.count_ball_cheb_iter_avx2::<STRICT>(q, radius, leaf_soa) };
        }
        let _ = use_avx2;
        self.count_ball_cheb_iter::<STRICT>(q, radius, leaf_soa)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn count_ball_cheb_iter_avx2<const STRICT: bool>(
        &self,
        q: &[f64],
        radius: f64,
        leaf_soa: &[f64],
    ) -> usize {
        self.count_ball_cheb_iter_inner::<STRICT, true>(q, radius, leaf_soa)
    }

    fn count_ball_cheb_iter<const STRICT: bool>(
        &self,
        q: &[f64],
        radius: f64,
        leaf_soa: &[f64],
    ) -> usize {
        self.count_ball_cheb_iter_inner::<STRICT, false>(q, radius, leaf_soa)
    }

    #[inline(always)]
    fn count_ball_cheb_iter_inner<const STRICT: bool, const AVX2: bool>(
        &self,
        q: &[f64],
        radius: f64,
        leaf_soa: &[f64],
    ) -> usize {
        use std::mem::MaybeUninit;
        let mut stack: [MaybeUninit<u32>; 64] = [MaybeUninit::uninit(); 64];
        let mut overflow: Vec<u32> = Vec::new();
        let mut sp = 0usize;
        let mut cur = self.root;
        let dim = self.dim;
        let mut total = 0usize;

        loop {
            let node = self.nodes[cur];
            if node.is_leaf() {
                let start = node.start();
                let end = node.end();
                let len = end - start;
                if node.repeated() {
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    let d = Chebyshev.distance(q, pt);
                    if if STRICT { d < radius } else { d <= radius } {
                        total += len;
                    }
                } else {
                    let soa = &leaf_soa[start * dim..end * dim];
                    #[cfg(target_arch = "x86_64")]
                    if AVX2 {
                        // SAFETY: `AVX2 == true` only when called from `count_ball_cheb_iter_avx2`.
                        total += unsafe {
                            match dim {
                                1 => count_max_norm_soa_avx2_fixed::<1, STRICT>(soa, len, q, radius),
                                2 => count_max_norm_soa_avx2_fixed::<2, STRICT>(soa, len, q, radius),
                                3 => count_max_norm_soa_avx2_fixed::<3, STRICT>(soa, len, q, radius),
                                4 => count_max_norm_soa_avx2_fixed::<4, STRICT>(soa, len, q, radius),
                                _ => count_max_norm_soa_general::<STRICT>(soa, len, q, radius),
                            }
                        };
                    } else {
                        total += match dim {
                            1 => count_max_norm_soa_fixed::<1, STRICT>(soa, len, q, radius),
                            2 => count_max_norm_soa_fixed::<2, STRICT>(soa, len, q, radius),
                            3 => count_max_norm_soa_fixed::<3, STRICT>(soa, len, q, radius),
                            4 => count_max_norm_soa_fixed::<4, STRICT>(soa, len, q, radius),
                            _ => count_max_norm_soa_general::<STRICT>(soa, len, q, radius),
                        };
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let _ = AVX2;
                        total += match dim {
                            1 => count_max_norm_soa_fixed::<1, STRICT>(soa, len, q, radius),
                            2 => count_max_norm_soa_fixed::<2, STRICT>(soa, len, q, radius),
                            3 => count_max_norm_soa_fixed::<3, STRICT>(soa, len, q, radius),
                            4 => count_max_norm_soa_fixed::<4, STRICT>(soa, len, q, radius),
                            _ => count_max_norm_soa_general::<STRICT>(soa, len, q, radius),
                        };
                    }
                }
            } else {
                let bbox_idx = node.bbox_idx();
                let off = bbox_idx * 2 * dim;
                let bmin = &self.bboxes[off..off + dim];
                let bmax = &self.bboxes[off + dim..off + 2 * dim];
                let mut min_d = 0.0_f64;
                let mut max_d = 0.0_f64;
                match dim {
                    2 => {
                        let q0 = q[0];
                        let q1 = q[1];
                        let g0 = (bmin[0] - q0).max(q0 - bmax[0]);
                        let g1 = (bmin[1] - q1).max(q1 - bmax[1]);
                        min_d = g0.max(g1).max(0.0);
                        let f0 = (q0 - bmin[0]).max(bmax[0] - q0);
                        let f1 = (q1 - bmin[1]).max(bmax[1] - q1);
                        max_d = f0.max(f1);
                    }
                    3 => {
                        let (q0, q1, q2) = (q[0], q[1], q[2]);
                        let g0 = (bmin[0] - q0).max(q0 - bmax[0]);
                        let g1 = (bmin[1] - q1).max(q1 - bmax[1]);
                        let g2 = (bmin[2] - q2).max(q2 - bmax[2]);
                        min_d = g0.max(g1).max(g2).max(0.0);
                        let f0 = (q0 - bmin[0]).max(bmax[0] - q0);
                        let f1 = (q1 - bmin[1]).max(bmax[1] - q1);
                        let f2 = (q2 - bmin[2]).max(bmax[2] - q2);
                        max_d = f0.max(f1).max(f2);
                    }
                    _ => {
                        for d in 0..dim {
                            let qd = q[d];
                            let g = (bmin[d] - qd).max(qd - bmax[d]);
                            if g > min_d {
                                min_d = g;
                            }
                            let f = (qd - bmin[d]).max(bmax[d] - qd);
                            if f > max_d {
                                max_d = f;
                            }
                        }
                    }
                }
                let ok_min = if STRICT { min_d < radius } else { min_d <= radius };
                if ok_min {
                    let ok_max = if STRICT { max_d < radius } else { max_d <= radius };
                    if ok_max {
                        total += self.internal_counts[bbox_idx] as usize;
                    } else {
                        let right = node.right() as u32;
                        if sp < stack.len() {
                            stack[sp].write(right);
                            sp += 1;
                        } else {
                            overflow.push(right);
                        }
                        cur = node.left();
                        continue;
                    }
                }
            }
            if !overflow.is_empty() {
                cur = overflow.pop().unwrap() as usize;
            } else if sp > 0 {
                sp -= 1;
                // SAFETY: `stack[sp]` was written when `sp` was incremented.
                cur = unsafe { stack[sp].assume_init() } as usize;
            } else {
                return total;
            }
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
        Self::from_cols(points).marginal_by(eps, true, Product { p, first, second }, false)
    }

    fn marginal_by(&self, eps: &[f64], strict: bool, metric: impl Norm, want_soa: bool) -> Vec<usize> {
        let use_avx2 = has_avx2_fma();
        let leaf_soa = if want_soa && self.all_finite {
            self.leaf_soa()
        } else {
            &[]
        };
        let counts: Vec<usize> = (0..self.n_points)
            .into_par_iter()
            .map(|pos| {
                let q = &self.coords[pos * self.dim..(pos + 1) * self.dim];
                let r = eps[self.orig_indices[pos]];
                let finite = self.all_finite;
                let count = if strict {
                    self.count_ball_dispatch::<true>(
                        self.root, q, r, metric, finite, use_avx2, leaf_soa,
                    )
                } else {
                    self.count_ball_dispatch::<false>(
                        self.root, q, r, metric, finite, use_avx2, leaf_soa,
                    )
                };
                count.saturating_sub(1)
            })
            .collect();
        self.original_order(&counts)
    }

    pub(crate) fn count_self_pairs(&self, r: f64, p: f64) -> u64 {
        self.count_neighbors_from_rows(&self.coords, self.n_points, r, p)
    }

    /// Single-tree Chebyshev pair counter for Sample Entropy: simultaneously counts
    /// pairs within closed L_inf radius `r` in the indexed `m`-dim space AND in the
    /// `(m+1)`-dim space extended by `extra_orig[i]` (one extra coordinate per point).
    pub(crate) fn count_self_pairs_chebyshev_ext(&self, extra_orig: &[f64], r: f64) -> (u64, u64) {
        if r.is_nan() || r < 0.0 || self.n_points == 0 {
            return (0, 0);
        }
        debug_assert_eq!(extra_orig.len(), self.n_points);
        debug_assert!(self.all_finite);
        let mut extra = vec![0.0_f64; self.n_points];
        for (pos, &orig) in self.orig_indices.iter().enumerate() {
            extra[pos] = extra_orig[orig];
        }
        let dim = self.dim;
        let use_avx2 = has_avx2_fma();
        let leaf_soa = self.leaf_soa();
        (0..self.n_points)
            .into_par_iter()
            .map(|pos| {
                let q = &self.coords[pos * dim..(pos + 1) * dim];
                let q_ext = extra[pos];
                let (c_m, c_m1) = {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        // SAFETY: `has_avx2_fma()` verified above.
                        unsafe {
                            self.count_ball_cheb_ext_avx2(self.root, q, q_ext, r, leaf_soa, &extra)
                        }
                    } else {
                        self.count_ball_cheb_ext(self.root, q, q_ext, r, leaf_soa, &extra)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        self.count_ball_cheb_ext(self.root, q, q_ext, r, leaf_soa, &extra)
                    }
                };
                (c_m as u64, c_m1 as u64)
            })
            .reduce(|| (0u64, 0u64), |(a0, a1), (b0, b1)| (a0 + b0, a1 + b1))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn count_ball_cheb_ext_avx2(
        &self,
        node_idx: usize,
        q: &[f64],
        q_ext: f64,
        radius: f64,
        leaf_soa: &[f64],
        extra: &[f64],
    ) -> (usize, usize) {
        self.count_ball_cheb_ext_impl(node_idx, q, q_ext, radius, leaf_soa, extra)
    }

    fn count_ball_cheb_ext(
        &self,
        node_idx: usize,
        q: &[f64],
        q_ext: f64,
        radius: f64,
        leaf_soa: &[f64],
        extra: &[f64],
    ) -> (usize, usize) {
        self.count_ball_cheb_ext_impl(node_idx, q, q_ext, radius, leaf_soa, extra)
    }

    #[inline(always)]
    fn count_ball_cheb_ext_impl(
        &self,
        node_idx: usize,
        q: &[f64],
        q_ext: f64,
        radius: f64,
        leaf_soa: &[f64],
        extra: &[f64],
    ) -> (usize, usize) {
        use std::mem::MaybeUninit;
        let mut stack: [MaybeUninit<u32>; 64] = [MaybeUninit::uninit(); 64];
        let mut overflow: Vec<u32> = Vec::new();
        let mut sp = 0usize;
        let mut cur = node_idx;
        let dim = self.dim;
        let mut tot_m = 0usize;
        let mut tot_m1 = 0usize;

        loop {
            let node = self.nodes[cur];
            if node.is_leaf() {
                let start = node.start();
                let end = node.end();
                let len = end - start;
                if node.repeated() {
                    let pt = &self.coords[start * dim..(start + 1) * dim];
                    if Chebyshev.distance(q, pt) <= radius {
                        tot_m += len;
                        tot_m1 += count_1d_closed(&extra[start..end], q_ext, radius);
                    }
                } else {
                    let soa = &leaf_soa[start * dim..end * dim];
                    let ext = &extra[start..end];
                    let (cm, cm1) = match dim {
                        1 => count_max_norm_soa_ext_fixed::<1>(soa, ext, len, q, q_ext, radius),
                        2 => count_max_norm_soa_ext_fixed::<2>(soa, ext, len, q, q_ext, radius),
                        3 => count_max_norm_soa_ext_fixed::<3>(soa, ext, len, q, q_ext, radius),
                        4 => count_max_norm_soa_ext_fixed::<4>(soa, ext, len, q, q_ext, radius),
                        _ => count_max_norm_soa_ext_general(soa, ext, len, q, q_ext, radius),
                    };
                    tot_m += cm;
                    tot_m1 += cm1;
                }
            } else {
                let bbox_idx = node.bbox_idx();
                let off = bbox_idx * 2 * dim;
                let bmin = &self.bboxes[off..off + dim];
                let bmax = &self.bboxes[off + dim..off + 2 * dim];
                let mut min_d = 0.0_f64;
                let mut max_d = 0.0_f64;
                for d in 0..dim {
                    let qd = q[d];
                    let dl = bmin[d] - qd;
                    let dr = qd - bmax[d];
                    let g = if dl > dr { dl } else { dr };
                    if g > min_d {
                        min_d = g;
                    }
                    let fl = qd - bmin[d];
                    let fr = bmax[d] - qd;
                    let f = if fl > fr { fl } else { fr };
                    if f > max_d {
                        max_d = f;
                    }
                }
                if min_d <= radius {
                    if max_d <= radius {
                        let start = self.internal_starts[bbox_idx] as usize;
                        let count = self.internal_counts[bbox_idx] as usize;
                        tot_m += count;
                        tot_m1 += count_1d_closed(&extra[start..start + count], q_ext, radius);
                    } else {
                        let right = node.right() as u32;
                        if sp < stack.len() {
                            stack[sp].write(right);
                            sp += 1;
                        } else {
                            overflow.push(right);
                        }
                        cur = node.left();
                        continue;
                    }
                }
            }
            if !overflow.is_empty() {
                cur = overflow.pop().unwrap() as usize;
            } else if sp > 0 {
                sp -= 1;
                // SAFETY: `stack[sp]` was initialized when `sp` was incremented.
                cur = unsafe { stack[sp].assume_init() } as usize;
            } else {
                return (tot_m, tot_m1);
            }
        }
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
            self.count_rows_impl(query_rows, n_queries, r, Chebyshev, true)
        } else if p == 2.0 {
            self.count_rows_impl(query_rows, n_queries, r, Euclidean, true)
        } else {
            self.count_rows_impl(query_rows, n_queries, r, Lp(p), false)
        }
    }

    pub(crate) fn count_rows(
        &self,
        query_rows: &[f64],
        n_queries: usize,
        r: f64,
        metric: impl Norm,
    ) -> u64 {
        self.count_rows_impl(query_rows, n_queries, r, metric, false)
    }

    fn count_rows_impl(
        &self,
        query_rows: &[f64],
        n_queries: usize,
        r: f64,
        metric: impl Norm,
        want_soa: bool,
    ) -> u64 {
        if r.is_nan() || r < 0.0 || n_queries == 0 || self.n_points == 0 {
            return 0;
        }
        let dim = self.dim;
        let use_avx2 = has_avx2_fma();
        let leaf_soa = if want_soa && self.all_finite {
            self.leaf_soa()
        } else {
            &[]
        };
        (0..n_queries)
            .into_par_iter()
            .map(|i| {
                let q = &query_rows[i * dim..(i + 1) * dim];
                if q.iter().any(|x| x.is_nan()) {
                    return 0;
                }
                let finite = self.all_finite && q.iter().all(|x| x.is_finite());
                self.count_ball_dispatch::<false>(
                    self.root, q, r, metric, finite, use_avx2, leaf_soa,
                ) as u64
            })
            .sum()
    }
}

/// Vectorized 1D closed-ball count `|q - x| <= radius`.
#[inline(always)]
fn count_1d_closed(xs: &[f64], q: f64, radius: f64) -> usize {
    const W: usize = 4;
    let len = xs.len();
    let mut total = 0usize;
    let mut i = 0;
    while i + W <= len {
        let c0 = usize::from((q - xs[i]).abs() <= radius);
        let c1 = usize::from((q - xs[i + 1]).abs() <= radius);
        let c2 = usize::from((q - xs[i + 2]).abs() <= radius);
        let c3 = usize::from((q - xs[i + 3]).abs() <= radius);
        total += c0 + c1 + c2 + c3;
        i += W;
    }
    while i < len {
        total += usize::from((q - xs[i]).abs() <= radius);
        i += 1;
    }
    total
}

/// Simultaneous `m`-dim and `(m+1)`-dim SoA Chebyshev closed-ball counter.
#[inline(always)]
fn count_max_norm_soa_ext_fixed<const D: usize>(
    soa: &[f64],
    extra: &[f64],
    len: usize,
    q: &[f64],
    q_ext: f64,
    radius: f64,
) -> (usize, usize) {
    const W: usize = 4;
    let q_arr: &[f64; D] = q.try_into().unwrap();
    let mut tot_m = 0usize;
    let mut tot_m1 = 0usize;
    let mut i = 0;
    while i + W <= len {
        let mut inside = [true; W];
        for d in 0..D {
            let qd = q_arr[d];
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                inside[lane] &= (qd - ax[lane]).abs() <= radius;
            }
        }
        let ex = &extra[i..i + W];
        let mut in1 = [false; W];
        for lane in 0..W {
            in1[lane] = inside[lane] & ((q_ext - ex[lane]).abs() <= radius);
        }
        tot_m += usize::from(inside[0])
            + usize::from(inside[1])
            + usize::from(inside[2])
            + usize::from(inside[3]);
        tot_m1 += usize::from(in1[0])
            + usize::from(in1[1])
            + usize::from(in1[2])
            + usize::from(in1[3]);
        i += W;
    }
    while i < len {
        let mut inside = true;
        for d in 0..D {
            inside &= (q_arr[d] - soa[d * len + i]).abs() <= radius;
        }
        if inside {
            tot_m += 1;
            tot_m1 += usize::from((q_ext - extra[i]).abs() <= radius);
        }
        i += 1;
    }
    (tot_m, tot_m1)
}

#[inline(always)]
fn count_max_norm_soa_ext_general(
    soa: &[f64],
    extra: &[f64],
    len: usize,
    q: &[f64],
    q_ext: f64,
    radius: f64,
) -> (usize, usize) {
    const W: usize = 4;
    let dim = q.len();
    let mut tot_m = 0usize;
    let mut tot_m1 = 0usize;
    let mut i = 0;
    while i + W <= len {
        let mut inside = [true; W];
        for (d, &qd) in q.iter().enumerate() {
            let ax = &soa[d * len + i..d * len + i + W];
            for lane in 0..W {
                inside[lane] &= (qd - ax[lane]).abs() <= radius;
            }
        }
        let ex = &extra[i..i + W];
        let mut in1 = [false; W];
        for lane in 0..W {
            in1[lane] = inside[lane] & ((q_ext - ex[lane]).abs() <= radius);
        }
        tot_m += usize::from(inside[0])
            + usize::from(inside[1])
            + usize::from(inside[2])
            + usize::from(inside[3]);
        tot_m1 += usize::from(in1[0])
            + usize::from(in1[1])
            + usize::from(in1[2])
            + usize::from(in1[3]);
        i += W;
    }
    while i < len {
        let mut inside = true;
        for d in 0..dim {
            inside &= (q[d] - soa[d * len + i]).abs() <= radius;
        }
        if inside {
            tot_m += 1;
            tot_m1 += usize::from((q_ext - extra[i]).abs() <= radius);
        }
        i += 1;
    }
    (tot_m, tot_m1)
}

/// Fixed-capacity distance-only top-`k` tracker (`k <= 16`) for finite queries.
/// Keeps the current k-th smallest distance `worst` in a register and ignores
/// any candidate `>= worst` with a single comparison.
struct SmallKth {
    buf: [f64; 16],
    len: usize,
    k: usize,
    worst: f64,
    worst_idx: usize,
}

impl SmallKth {
    #[inline(always)]
    fn new(k: usize) -> Self {
        Self {
            buf: [f64::INFINITY; 16],
            len: 0,
            k,
            worst: f64::INFINITY,
            worst_idx: 0,
        }
    }

    #[inline(always)]
    fn is_full(&self) -> bool {
        self.len == self.k
    }

    #[inline(always)]
    fn recompute_worst(&mut self) {
        let mut wi = 0usize;
        let mut wv = self.buf[0];
        for i in 1..self.k {
            let v = self.buf[i];
            if v > wv {
                wv = v;
                wi = i;
            }
        }
        self.worst = wv;
        self.worst_idx = wi;
    }

    #[inline(always)]
    fn push(&mut self, d: f64) {
        if self.len < self.k {
            self.buf[self.len] = d;
            self.len += 1;
            if self.len == self.k {
                self.recompute_worst();
            }
        } else if d < self.worst {
            self.buf[self.worst_idx] = d;
            self.recompute_worst();
        }
    }

    #[inline(always)]
    fn push_repeated(&mut self, d: f64, count: usize) {
        for _ in 0..count {
            if self.len == self.k && d >= self.worst {
                break;
            }
            self.push(d);
        }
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
                let soa = tree.leaf_soa();
                let open = tree.count_ball_node::<true>(tree.root, &q[..dim], r, Chebyshev, true, soa);
                let closed = tree.count_ball_node::<false>(tree.root, &q[..dim], r, Chebyshev, true, soa);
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
            let soa = tree.leaf_soa();
            for &r in &ds {
                let open = tree.count_ball_node::<true>(tree.root, &q, r, Lp(2.0), true, soa);
                let closed = tree.count_ball_node::<false>(tree.root, &q, r, Lp(2.0), true, soa);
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
            let soa = tree.leaf_soa();
            for d in &distances {
                for bits in d.to_bits() - 3..=d.to_bits() + 3 {
                    let r = f64::from_bits(bits);
                    assert_eq!(
                        tree.count_ball_node::<true>(tree.root, &query, r, Lp(2.0), true, soa),
                        distances.iter().filter(|&&v| v < r).count()
                    );
                    assert_eq!(
                        tree.count_ball_node::<false>(tree.root, &query, r, Lp(2.0), true, soa),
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

    #[test]
    fn parallel_build_ping_pong_and_nan_leaf_invariants() {
        // 1. Exercise parallel ping-pong scatter path (n >= PAR_PART_MIN = 12288)
        let n = 13_000usize;
        let dim = 3usize;
        let mut data = Array2::<f64>::zeros((dim, n));
        let mut state = 0x517cc1b727220a95_u64;
        for j in 0..n {
            for d in 0..dim {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
                data[[d, j]] = u * 10.0 - 5.0;
            }
        }
        let tree = KdTree::from_cols(&data.view());
        let radii = vec![0.4; n];
        let strict_counts =
            tree.count_within_radii(&data.view(), &radii, true, true, f64::INFINITY);
        let closed_counts =
            tree.count_within_radii(&data.view(), &radii, false, true, f64::INFINITY);
        for q_idx in (0..n).step_by(503) {
            let q = [data[[0, q_idx]], data[[1, q_idx]], data[[2, q_idx]]];
            let mut exp_s = 0usize;
            let mut exp_c = 0usize;
            for j in 0..n {
                if j == q_idx {
                    continue;
                }
                let d = (q[0] - data[[0, j]])
                    .abs()
                    .max((q[1] - data[[1, j]]).abs())
                    .max((q[2] - data[[2, j]]).abs());
                if d < 0.4 {
                    exp_s += 1;
                }
                if d <= 0.4 {
                    exp_c += 1;
                }
            }
            assert_eq!(strict_counts[q_idx], exp_s);
            assert_eq!(closed_counts[q_idx], exp_c);
        }

        // 2. Mixed {NaN, identical-finite} leaf must NOT be classified as `repeated = true`
        let n_nan = 32usize;
        let mut nan_data = Array2::<f64>::zeros((2, n_nan));
        for j in 0..n_nan {
            nan_data[[0, j]] = 0.0;
            nan_data[[1, j]] = if j % 2 == 0 { f64::NAN } else { 1.0 };
        }
        let nan_tree = KdTree::from_cols(&nan_data.view());
        let nan_radii = vec![0.5; n_nan];
        let counts =
            nan_tree.count_within_radii(&nan_data.view(), &nan_radii, false, true, f64::INFINITY);
        for j in 0..n_nan {
            if j % 2 == 0 {
                // NaN query matches nothing
                assert_eq!(counts[j], 0, "NaN point {j} should have 0 neighbors");
            } else {
                // Finite point matches only the other 15 finite points, never NaN points
                assert_eq!(
                    counts[j], 15,
                    "Finite point {j} should match only the 15 other finite points"
                );
            }
        }
    }
}
