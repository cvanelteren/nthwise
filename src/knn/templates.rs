//! Matching radii in raw and standardized template coordinates.
use crate::core_math::{CompensatedSum, binary_unit, moments::Row, row_center};
use crate::kdtree::{Norm, lp_norm};
use ndarray::ArrayView1;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use rustc_hash::{FxHashMap, FxHashSet};

/// Retain the residual of the root. Rounding the square root before the
/// division by n can move the population SD by a unit in the last place.
fn sqrt(value: CompensatedSum) -> CompensatedSum {
    let root = value.total().sqrt();
    let mut result = CompensatedSum::from(root);
    if root > 0.0 {
        let mut residual = value;
        residual += -result.times(result);
        result += residual.total() / (2.0 * root);
    }
    result
}

/// Binary scaling avoids overflow and underflow in the second moment.
/// Use a sample near the mean as the origin so its squared offset from
/// the mean is at most the variance. Keep the low parts of the centered
/// differences themselves, including for noninteger measurements.
fn moments(series: &mut [f64], center: bool) -> (CompensatedSum, CompensatedSum) {
    let magnitude = series.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let unit = binary_unit(magnitude);
    for v in series.iter_mut() {
        *v /= unit;
    }
    let (origin, shift) = row_center(ArrayView1::from(&*series));
    let anchor = series
        .iter()
        .copied()
        .min_by(|a, b| {
            ((a - origin) - shift)
                .abs()
                .total_cmp(&((b - origin) - shift).abs())
        })
        .unwrap();
    let mut sum = CompensatedSum::default();
    let mut squares = CompensatedSum::default();
    let mut can_shift = center;
    for &v in series.iter() {
        let mut d = CompensatedSum::from(v);
        d += -anchor;
        can_shift &= d.difference(d.total().into()) == 0.0;
        sum += d;
        squares += d.times(d);
    }
    let n = CompensatedSum::from(series.len() as f64);
    let mut variance = squares.times(n);
    variance += -sum.times(sum);
    let sd = sqrt(variance).quotient(n);
    let mut mean = sum.quotient(n);
    if can_shift {
        // With a large common offset the subtraction is exact. Remove
        // it once so even the approximate search uses small coordinates.
        for v in series {
            *v -= anchor;
        }
    } else {
        mean += anchor;
    }
    (mean, sd)
}

pub(super) fn sample_radius(x: &mut [f64], r: f64) -> f64 {
    if r.is_infinite() && r > 0.0 {
        return f64::INFINITY;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut magnitude = 0.0_f64;
    for &v in x.iter() {
        lo = lo.min(v);
        hi = hi.max(v);
        magnitude = magnitude.max(v.abs());
    }
    if magnitude == 0.0 || lo == hi {
        return 0.0;
    }
    // Compute the population SD on a temporary copy so `moments` can apply its
    // own power-of-two scaling without disturbing ordinary-scale inputs.
    // For subnormal signals (magnitude < MIN_POSITIVE), lift by an exact power
    // of two first so `copy` sits in [1, 2) with zero rounding loss.
    let unit1 = binary_unit(magnitude);
    let mut copy: Vec<f64> = x.iter().map(|&v| v / unit1).collect();
    let copy_mag = copy.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let unit2 = if copy_mag > 0.0 && copy_mag < 1.0 {
        let u = binary_unit(copy_mag);
        for v in &mut copy {
            *v /= u;
        }
        u
    } else {
        1.0
    };
    let mut mom_buf = copy.clone();
    let sd_scaled = moments(&mut mom_buf, false).1.total();
    let sd_unscaled = (sd_scaled * unit2) * unit1;
    let radius_unscaled = r * sd_unscaled;
    // Stay in original units whenever span, SD, and radius are normal finite
    // values (matching the documented rounded-SD convention bit-for-bit).
    // At extreme scales where `hi - lo` or `r * sd` overflows, or `sd` / `r * sd`
    // underflows into subnormals/zero, keep both `x` and `radius` in the exact
    // power-of-two scaled coordinates (`copy`, `r * sd_scaled`).
    let need_rescale = !(hi - lo).is_finite()
        || !radius_unscaled.is_finite()
        || (sd_scaled > 0.0 && sd_unscaled < f64::MIN_POSITIVE)
        || (sd_scaled > 0.0 && r > 0.0 && radius_unscaled < f64::MIN_POSITIVE);
    if need_rescale {
        x.copy_from_slice(&copy);
        r * sd_scaled
    } else {
        radius_unscaled
    }
}

/// At r=0 compare standardized coordinates exactly. Write a row as
/// integers times a common binary unit, which cancels on standardizing.
/// If u_i = n*x_i - sum(x), V = n*sum(x²) - sum(x)², the signed square
/// of the z-score is u_i*abs(u_i)/V. Equal cross products get one ID.
/// A constant row represents the zero coordinate.
fn tiny_radius(x: &mut [f64], y: &mut [f64], r: f64, p: f64) -> Metric {
    fn weights(row: &[f64]) -> (Vec<BigInt>, BigInt) {
        let n = row.len();
        let (mut entries, sum) = Row::new(ArrayView1::from(row)).into_weights();
        let mut squares = BigInt::zero();
        for v in &mut entries {
            squares += &*v * &*v;
            *v *= n;
            *v -= &sum;
        }
        let variance = squares * n - &sum * &sum;
        (entries, variance.max(1.into()))
    }

    let (u, vx) = weights(x);
    let (v, vy) = weights(y);
    let product = &vx * &vy;
    let mut ids = FxHashMap::default();
    for (row, entries, other) in [(&mut *x, u, vy), (&mut *y, v, vx)] {
        for (z, t) in row.iter_mut().zip(entries) {
            let code = ids.len();
            *z = *ids.entry(t.abs() * t * &other).or_insert(code) as f64;
        }
    }

    // A nonzero difference of signed squares has magnitude at least
    // 1/(Vx*Vy). For |z| <= sqrt(n), it is at most 2*sqrt(n) times
    // the coordinate gap. Use exact IDs at a positive radius only
    // when every unequal gap exceeds 2*r, including rounding room.
    let radius = BigRational::from_float(r).unwrap();
    if &(radius.numer() * 4usize * x.len() * &product) < radius.denom() {
        return Metric::Raw;
    }

    // Near-identical rows can have a nonzero standardized gap of order
    // 1e-16 or smaller. Keep at least 128 binary places relative to r.
    // Replace each coordinate by its rank for the tree and GPU ordering.
    // The rank looks up a signed fixed-point z-score for subtraction.
    let bits = 128 + (-r.log2()).ceil() as usize;
    let mut entries: Vec<_> = ids.into_iter().collect();
    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut rank = vec![0; entries.len()];
    let mut scores = Vec::with_capacity(entries.len());
    for (key, old) in entries {
        rank[old] = scores.len();
        let magnitude = ((key.abs() << (2 * bits)) / &product).sqrt();
        scores.push(if key.is_negative() {
            -magnitude
        } else {
            magnitude
        });
    }
    for z in x.iter_mut().chain(y) {
        *z = rank[*z as usize] as f64;
    }
    Metric::Fine(Fine { scores, bits, p, r })
}

pub(super) struct Fine {
    scores: Vec<BigInt>,
    bits: usize,
    p: f64,
    r: f64,
}

impl Fine {
    fn value(&self, x: BigInt) -> f64 {
        if self.bits < 990 {
            return x.to_f64().unwrap() * f64::from_bits((1023 - self.bits as u64) << 52);
        }
        // The power of two itself can underflow for subnormal radii.
        BigRational::new_raw(x, BigInt::from(1u8) << self.bits)
            .to_f64()
            .unwrap()
    }

    fn delta(&self, q: f64, target: f64) -> BigInt {
        &self.scores[q as usize] - &self.scores[target as usize]
    }
}

impl Norm for &Fine {
    fn gap(self, q: f64, target: f64) -> f64 {
        self.value(self.delta(q, target))
    }

    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        lp_norm((0..dim).map(&diff), self.p)
    }

    fn distance(self, a: &[f64], b: &[f64]) -> f64 {
        let terms = a.iter().zip(b).map(|(&x, &y)| self.delta(x, y));
        if self.p == 1.0 {
            self.value(terms.map(|v| v.abs()).sum())
        } else if self.p == 2.0 {
            self.value(terms.map(|v| &v * &v).sum::<BigInt>().sqrt())
        } else {
            lp_norm(terms.map(|v| self.value(v).abs()), self.p)
        }
    }

    fn bound(self, d: f64, dim: usize, upper: bool) -> f64 {
        let margin = (self.r * (64.0 * f64::EPSILON) + f64::from_bits(1)) * dim as f64;
        if upper { d + margin } else { d - margin }
    }
}

pub(super) enum Metric {
    Raw,
    Fine(Fine),
    Scaled(CrossBall),
}

#[derive(Clone, Copy)]
struct Standardize {
    mean: CompensatedSum,
    slope: CompensatedSum,
    sd: f64,
}

impl Standardize {
    fn new(row: &mut [f64]) -> Self {
        let (mean, sd) = moments(row, true);
        let slope = if sd.total() == 0.0 {
            CompensatedSum::default()
        } else {
            CompensatedSum::from(1.0).quotient(sd)
        };
        Self {
            mean,
            slope,
            sd: sd.total(),
        }
    }

    #[inline]
    fn fast(self, v: f64) -> f64 {
        (v - self.mean.total()) * self.slope.total()
    }

    fn precise(self, v: f64) -> CompensatedSum {
        let mut d = CompensatedSum::from(v);
        d += -self.mean;
        d.times(self.slope)
    }
}

/// A population z-score has magnitude at most sqrt(n). The margin
/// leaves headroom for both affine maps and the norm. It only selects
/// the calculation to use, it never widens the matching tolerance.
#[derive(Clone, Copy)]
pub(super) struct CrossBall {
    x: Standardize,
    y: Standardize,
    p: f64,
    r: f64,
    error: f64,
}

fn prepare(x: &mut [f64], y: &mut [f64], r: f64, p: f64) -> Metric {
    // At very small radii cancellation of two nearly equal z-scores
    // can consume most of the extra precision in their low parts.
    if r < f64::EPSILON.sqrt() {
        return tiny_radius(x, y, r, p);
    }
    Metric::Scaled(CrossBall {
        x: Standardize::new(x),
        y: Standardize::new(y),
        p,
        r,
        error: 64.0 * f64::EPSILON * (x.len() as f64).sqrt(),
    })
}

pub(super) fn cross_ball(x: &mut [f64], y: &mut [f64], r: f64, p: f64) -> Metric {
    let metric = prepare(x, y, r, p);
    // The max norm only tests scalar gaps. Rule out ambiguous endpoints
    // before searching, so ordinary rows can use the fixed-stride scan.
    let Metric::Scaled(ball) = &metric else {
        return metric;
    };
    if p.is_infinite() && ball.clear_endpoints(x, y) {
        for v in x {
            *v = ball.x.fast(*v);
        }
        for v in y {
            *v = ball.y.fast(*v);
        }
        return Metric::Raw;
    }
    metric
}

impl CrossBall {
    fn clear_endpoints(&self, x: &[f64], y: &[f64]) -> bool {
        // A z-score is bounded by sqrt(n). The chosen bin width
        // puts its index below 2^44, so a coordinate within the error
        // margin of an endpoint must be in its bin or either neighbor.
        // Occupied bins only request the more precise comparisons.
        let width = 8.0 * self.error;
        let bin = |z: f64| (z / width).floor() as i64;
        let occupied: FxHashSet<_> = y.iter().map(|&v| bin(self.y.fast(v))).collect();
        x.iter().all(|&v| {
            let q = self.x.fast(v);
            [q - self.r, q + self.r].into_iter().all(|edge| {
                let k = bin(edge);
                !occupied.contains(&k)
                    && !occupied.contains(&k.saturating_sub(1))
                    && !occupied.contains(&k.saturating_add(1))
            })
        })
    }

    fn precise_gap(&self, a: f64, b: f64) -> CompensatedSum {
        self.x.precise(a).subtract(self.y.precise(b))
    }
    #[inline]
    fn margin(&self, dim: usize) -> f64 {
        if self.p.is_infinite() {
            self.error
        } else {
            self.error * dim as f64
        }
    }

    #[inline(never)]
    fn precise_distance(&self, a: &[f64], b: &[f64]) -> f64 {
        let terms = a.iter().zip(b).map(|(&x, &y)| self.precise_gap(x, y));
        if self.p == 1.0 {
            let mut total = CompensatedSum::default();
            for d in terms {
                total += if d.total() < 0.0 { -d } else { d };
            }
            return total.total();
        }
        if self.p == 2.0 {
            let mut sq = CompensatedSum::default();
            for d in terms.clone() {
                sq += d.times(d);
            }
            if sq.total().is_normal() {
                return sqrt(sq).total();
            }
        }
        lp_norm(terms.map(|d| d.total().abs()), self.p)
    }

    // Convert the query to the target units once per leaf. Only pairs
    // near the boundary need the compensated sum of standardized squares.
    #[inline]
    fn count_euclidean<const D: usize>(&self, points: &[f64], q: &[f64]) -> usize {
        let scale = self.y.sd;
        let center: [f64; D] =
            std::array::from_fn(|i| self.x.fast(q[i]) * scale + self.y.mean.total());
        let delta = self.margin(D);
        let lo = ((self.r - delta).max(0.0) * scale).powi(2);
        let hi = ((self.r + delta) * scale).powi(2);
        let mut count = 0;
        for point in points.chunks_exact(D) {
            let mut sq = 0.0;
            for i in 0..D {
                sq += (point[i] - center[i]).powi(2);
            }
            if sq < lo || (sq <= hi && self.precise_distance(q, point) <= self.r) {
                count += 1;
            }
        }
        count
    }
}

impl Norm for &CrossBall {
    #[inline]
    fn count_leaf<const STRICT: bool>(self, points: &[f64], q: &[f64], _r: f64) -> Option<usize> {
        if STRICT || self.p != 2.0 || self.y.slope.total() == 0.0 {
            return None;
        }
        match q.len() {
            2 => Some(self.count_euclidean::<2>(points, q)),
            3 => Some(self.count_euclidean::<3>(points, q)),
            _ => None,
        }
    }

    #[inline]
    fn gap(self, x: f64, y: f64) -> f64 {
        self.x.fast(x) - self.y.fast(y)
    }

    #[inline]
    fn norm(self, dim: usize, diff: impl Fn(usize) -> f64) -> f64 {
        if self.p.is_infinite() {
            return (0..dim).map(diff).fold(0.0, f64::max);
        }
        if self.p == 2.0 {
            // Standardized coordinates are bounded. Any underflow
            // lies inside the margin where points are reevaluated.
            return (0..dim).map(|i| diff(i).powi(2)).sum::<f64>().sqrt();
        }
        lp_norm((0..dim).map(&diff), self.p)
    }

    #[inline]
    fn distance(self, a: &[f64], b: &[f64]) -> f64 {
        let d = self.norm(a.len(), |i| self.gap(a[i], b[i]).abs());
        if (d - self.r).abs() <= self.margin(a.len()) {
            return self.precise_distance(a, b);
        }
        d
    }

    #[inline]
    fn bound(self, d: f64, dim: usize, upper: bool) -> f64 {
        // An uncertain box must be visited, never accepted or rejected
        // in bulk. Only actual points determine membership.
        if upper {
            d + self.margin(dim)
        } else {
            d - self.margin(dim)
        }
    }
}

/// Keep the same signed comparison on the host when building the GPU
/// rank intervals. Both scales are nonnegative, so each row stays sorted.
#[cfg(feature = "gpu")]
pub(crate) fn max_gap(
    x: &mut [f64],
    y: Option<&mut [f64]>,
    r: f64,
    normalize: bool,
) -> (f64, impl Fn(f64, f64) -> f64 + use<>) {
    let (radius, metric) = match y {
        _ if !normalize || (y.is_none() && r == 0.0) => (r, Metric::Raw),
        None => (sample_radius(x, r), Metric::Raw),
        Some(y) => (r, prepare(x, y, r, f64::INFINITY)),
    };
    (radius, move |a, b| match &metric {
        Metric::Raw => a - b,
        Metric::Fine(points) => points.gap(a, b),
        Metric::Scaled(pair) => {
            let gap = pair.gap(a, b);
            if (gap.abs() - radius).abs() <= pair.error {
                pair.precise_gap(a, b).total()
            } else {
                gap
            }
        }
    })
}
