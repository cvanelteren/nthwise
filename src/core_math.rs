pub(crate) mod fixed;
pub(crate) mod moments;
mod support;
pub(crate) use support::{SAMPLE_RESOLUTION, Support};

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use num_complex::Complex64;
use std::f64::consts::{LN_2, PI};

pub const LN_TWO_PI: f64 = 1.8378770664093453; // ln(2*pi)
pub const LN_TWO_PI_E: f64 = 2.8378770664093453; // ln(2*pi*e)
pub const TWO_PI: f64 = 2.0 * PI;
pub const INV_LN_2: f64 = std::f64::consts::LOG2_E;
pub const LOG_2: f64 = LN_2;

/// Exact equality of products of nonnegative finite binary64 values.
/// Two 53-bit significands fit in a u128, even when the ordinary
/// products would both underflow or round to the same floating value.
pub(crate) fn same_product(a: f64, b: f64, c: f64, d: f64) -> bool {
    if a * b != c * d || ![a, b, c, d].iter().all(|v| v.is_finite() && *v >= 0.0) {
        return false;
    }
    if a == 0.0 || b == 0.0 || c == 0.0 || d == 0.0 {
        return (a == 0.0 || b == 0.0) == (c == 0.0 || d == 0.0);
    }
    let product = |x, y| {
        let (mx, ex) = binary_parts(x);
        let (my, ey) = binary_parts(y);
        (mx * my, ex + ey)
    };
    product(a, b) == product(c, d)
}

// Factor each nonzero mass into an odd significand and a power of
// two. The common exponent bias cancels in equal-length products.
pub(crate) fn binary_parts(v: f64) -> (u128, u32) {
    let bits = v.to_bits();
    let exp = (bits >> 52) as u32;
    let significand = bits & ((1u64 << 52) - 1) | (u64::from(exp != 0) << 52);
    let zeros = significand.trailing_zeros();
    ((significand >> zeros) as u128, exp.max(1) + zeros)
}

/// Exact product of three finite, nonnegative probabilities for a
/// Markov cycle. At most 159 bits, stored as a low word and the rest.
pub(crate) fn cycle_product(a: f64, b: f64, c: f64) -> (u64, u128, u32) {
    if a == 0.0 || b == 0.0 || c == 0.0 {
        return (0, 0, 0);
    }
    let (a, ea) = binary_parts(a);
    let (b, eb) = binary_parts(b);
    let (c, ec) = binary_parts(c);
    let ab = a * b;
    let low = (ab as u64 as u128) * c;
    (low as u64, (ab >> 64) * c + (low >> 64), ea + eb + ec)
}

/// Local log ratio and the nonnegative KL summand p log(p/q) - p + q,
/// both in nats. The linear terms sum to zero over two probability laws.
/// A zero posterior weight contributes q and has no local score.
pub(crate) fn kl_cell(p: f64, q: f64) -> (f64, f64) {
    kl_cell_with_delta(p, q, p - q)
}

/// The caller may know p-q more accurately than either rounded mass.
pub(crate) fn kl_cell_with_delta(p: f64, q: f64, diff: f64) -> (f64, f64) {
    if p == 0.0 {
        return (0.0, q);
    }
    if diff.abs() <= 0.5 * q {
        let x = diff / q;
        let lr = x.ln_1p();
        let term = if x.abs() < 1e-3 {
            // (1+x) log(1+x) - x, through x^6.
            q * x * x * (0.5 + x * (-1.0 / 6.0 + x * (1.0 / 12.0 + x * (-0.05 + x / 30.0))))
        } else {
            p.mul_add(lr, -diff)
        };
        (lr, term)
    } else {
        // Use the ratio directly for well-separated masses when representable.
        // Subtracting two large logs can lose even an exact ratio of two.
        let ratio = p / q;
        let lr = if ratio.is_normal() {
            ratio.ln()
        } else {
            p.ln() - q.ln()
        };
        (lr, p.mul_add(lr, q - p))
    }
}

/// Plug-in MI for a sparse contingency table. Each item gives the
/// observed cell count and the two corresponding marginal counts.
/// Work with counts so independent cells cancel exactly. The missing
/// cells contribute their expected counts to the shifted KL sum.
pub(crate) fn count_mi_bits(
    n: usize,
    cells: impl IntoIterator<Item = (usize, usize, usize)>,
) -> f64 {
    count_information(n, cells.into_iter().map(|c| (c, ())), |_, _| {}) * (INV_LN_2 / n as f64)
}

/// Return n times the information in nats. Report each local value in
/// the same cell order, so conditional estimates can reuse the counts.
pub(crate) fn count_information<T>(
    n: usize,
    cells: impl IntoIterator<Item = ((usize, usize, usize), T)>,
    mut record: impl FnMut(T, f64),
) -> f64 {
    let m = n as i128;
    let mut missing = m * m;
    let sum = compensated_sum(cells.into_iter().map(|((joint, row, col), i)| {
        let product = row as i128 * col as i128;
        missing -= product;
        let delta = (joint as i128 * m - product) as f64 / n as f64;
        let (log_ratio, kl) = kl_cell_with_delta(joint as f64, product as f64 / n as f64, delta);
        record(i, log_ratio);
        kl
    }));
    sum + missing as f64 / n as f64
}

/// x - log(1+x) without losing its second-order leading term.
pub(crate) fn log1p_remainder(x: f64) -> f64 {
    if x.abs() < 1e-3 {
        x * x * (0.5 + x * (-1.0 / 3.0 + x * (0.25 + x * (-0.2 + x * (1.0 / 6.0 - x / 7.0)))))
    } else {
        x - x.ln_1p()
    }
}

/// High-precision digamma function psi(x) = d/dx ln(Gamma(x)), accurate to ~1e-15.
pub fn digamma(mut x: f64) -> f64 {
    if x == f64::INFINITY || x.is_nan() {
        return x;
    }
    if x <= 0.0 {
        if x == x.floor() {
            return f64::NAN;
        }
        // Reflection formula: psi(x) = psi(1 - x) - pi / tan(pi * x)
        // Reduce modulo one *before* multiplying by pi. Near a pole
        // the unreduced product may lose the entire fractional part.
        let fraction = x - x.round();
        let other = digamma(1.0 - x);
        return if fraction.abs() == 0.5 {
            other
        } else {
            other - PI / (PI * fraction).tan()
        };
    }
    // Near the positive root r the recurrence subtracts nearly equal
    // terms. Expand in t=x-r with coefficients (-1)^(j+1) ζ(j+1,r)
    // for j=1..8. For |t|<0.01 the omitted tail is < 3e-18 |t|.
    let offset = x - 1.4616321449683622;
    if offset.abs() < 0.01 {
        let t = offset - 9.549995429965697e-17;
        let coefficients = [
            0.9676722454476212_f64,
            -0.4427631689835921,
            0.258499760955651,
            -0.16394270544240652,
            0.10782405069126237,
            -0.07219956125645471,
            0.04880428816414311,
            -0.03316112647484736,
        ];
        return t * coefficients
            .iter()
            .rev()
            .fold(0.0_f64, |v, &a| v.mul_add(t, a));
    }
    let mut result = 0.0;
    while x < 8.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    result += x.ln() - 0.5 * inv
        - inv2
            * (1.0 / 12.0
                - inv2
                    * (1.0 / 120.0
                        - inv2
                            * (1.0 / 252.0
                                - inv2
                                    * (1.0 / 240.0
                                        - inv2
                                            * (1.0 / 132.0
                                                - inv2 * (691.0 / 32760.0 - inv2 / 12.0))))));
    result
}

/// High-precision error function erf(x) using Cody's rational Chebyshev approximation (~1e-15).
pub fn erf(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return -erf(-x);
    }
    if x > 6.0 {
        return 1.0;
    }
    // Use complementary erfc for x >= 0.5
    if x >= 0.5 {
        return 1.0 - erfc(x);
    }
    // Taylor series converges rapidly for |x| < 0.5
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    for n in 1..25 {
        term *= -x2 / (n as f64);
        sum += term / (2 * n + 1) as f64;
        if term.abs() < 1e-17 {
            break;
        }
    }
    sum * (2.0 / PI.sqrt())
}

/// High-precision complementary error function erfc(x), accurate to ~1e-15.
pub fn erfc(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 0.5 {
        return 1.0 - erf(x);
    }
    if x >= 28.0 {
        return 0.0;
    }
    // Cody (1969) rational approximations for erfc
    if x <= 4.0 {
        // Cody (1969) coefficients in descending degree order (x^8 down to x^0)
        const P: [f64; 9] = [
            2.15311535474403846e-8,
            5.64188496988670089e-1,
            8.88314979438837594e0,
            6.61191906371416295e1,
            2.98635138197400131e2,
            8.81952221241769090e2,
            1.71204761263407058e3,
            2.05107837782607147e3,
            1.23033935479799725e3,
        ];
        const Q: [f64; 9] = [
            1.0,
            1.57449261107098347e1,
            1.17693950891312499e2,
            5.37181101862009858e2,
            1.62138957456669019e3,
            3.29079923573345963e3,
            4.36261909014324716e3,
            3.43936767414372164e3,
            1.23033935480374942e3,
        ];
        let mut p = P[0];
        let mut q = Q[0];
        for i in 1..9 {
            p = p * x + P[i];
            q = q * x + Q[i];
        }
        (-x * x).exp() * (p / q)
    } else {
        let xx = x * x;
        let half = (-0.5 * xx).exp();
        half * (half * scaled_erfc_tail(x) * (-x).mul_add(x, xx).exp())
    }
}

/// exp(x²) erfc(x), x > 4. Evaluated without forming either factor.
fn scaled_erfc_tail(x: f64) -> f64 {
    const P: [f64; 6] = [
        1.63153871373020978e-2,
        3.05326634961232344e-1,
        3.60344899949804439e-1,
        1.25781726111229246e-1,
        1.60837851487422766e-2,
        6.58749161529837803e-4,
    ];
    const Q: [f64; 6] = [
        1.0,
        2.56852019228982242e0,
        1.87295284992346047e0,
        5.27905102951428412e-1,
        6.05183413124413191e-2,
        2.33520497626869185e-3,
    ];
    let z = 1.0 / (x * x);
    let mut p = P[0];
    let mut q = Q[0];
    for i in 1..6 {
        p = p * z + P[i];
        q = q * z + Q[i];
    }
    (1.0 / PI.sqrt() - z * p / q) / x
}

/// Inverse standard normal CDF (Acklam's approximation + 1 Halley step -> machine precision).
pub fn norm_ppf(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return f64::NAN;
    }
    if p == 0.0 {
        return f64::NEG_INFINITY;
    }
    if p > 0.5 {
        // Evaluate the smaller tail. The upper CDF can round to 1.
        return -norm_ppf(1.0 - p);
    }
    if p == 0.5 {
        return 0.0;
    }

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    let p_low = 0.02425;

    let x = if p < p_low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    };

    // Halley correction u = (Phi(x) - p) / phi(x). Keep the CDF
    // relative to its midpoint near zero. In the far tail both
    // probabilities may be subnormal even though u is well resolved.
    let z = -x / std::f64::consts::SQRT_2;
    let u = if z > 4.0 {
        let scale = 0.5 * scaled_erfc_tail(z);
        let log_cdf = (-0.5 * x).mul_add(x, scale.ln());
        -scale * TWO_PI.sqrt() * (p.ln() - log_cdf).exp_m1()
    } else {
        let err = if z < 0.5 {
            (0.5 - p) - 0.5 * erf(z)
        } else {
            0.5 * erfc(z) - p
        };
        err * TWO_PI.sqrt() * (0.5 * x * x).exp()
    };
    x - u / (1.0 + 0.5 * x * u)
}

/// 1-based average ranks matching `scipy.stats.rankdata(x, method="average")`.
pub fn rankdata_average(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    if x.iter().any(|v| v.is_nan()) {
        return vec![f64::NAN; n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| x[a].total_cmp(&x[b]));

    let mut ranks = vec![0.0; n];
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && x[order[j]] == x[order[i]] {
            j += 1;
        }
        // Average of 1-based ranks (i+1)..=j is 0.5 * ((i + 1) + j)
        let avg_rank = 0.5 * ((i + 1 + j) as f64);
        for k in i..j {
            ranks[order[k]] = avg_rank;
        }
        i = j;
    }
    ranks
}

/// Quantile-discretize continuous data of shape (n_vars, n_samples) into 0..n_bins.
pub fn quantile_discretize(data: &ArrayView2<f64>, n_bins: usize) -> Array2<i64> {
    let (n_vars, n_samples) = data.dim();
    let mut out = Array2::<i64>::zeros((n_vars, n_samples));
    let nb = n_bins.max(2);
    for v in 0..n_vars {
        let row: Vec<f64> = (0..n_samples).map(|t| data[[v, t]]).collect();
        let ranks = rankdata_average(&row);
        for t in 0..n_samples {
            let u = (ranks[t] - 0.5) / (n_samples as f64);
            let b = (u * (nb as f64)).floor() as usize;
            out[[v, t]] = b.min(nb - 1) as i64;
        }
    }
    out
}

/// Neumaier summation keeps small terms even if the running total
/// is later cancelled by another term of opposite sign.
#[derive(Default, Clone, Copy)]
pub(crate) struct CompensatedSum {
    sum: f64,
    err: f64,
}

impl std::ops::AddAssign<f64> for CompensatedSum {
    fn add_assign(&mut self, value: f64) {
        let next = self.sum + value;
        self.err += if !next.is_finite() {
            0.0
        } else if self.sum.abs() >= value.abs() {
            (self.sum - next) + value
        } else {
            (value - next) + self.sum
        };
        self.sum = next;
    }
}

impl CompensatedSum {
    #[inline]
    pub(crate) fn total(self) -> f64 {
        self.sum + self.err
    }

    #[inline]
    pub(crate) fn err(self) -> f64 {
        self.err
    }

    // Error-free renormalization after cancellation, before multiplying.
    fn parts(self) -> (f64, f64) {
        let hi = self.total();
        if !hi.is_finite() {
            return (hi, 0.0);
        }
        let z = hi - self.sum;
        (hi, (self.sum - (hi - z)) + (self.err - z))
    }

    pub(crate) fn times(self, rhs: Self) -> Self {
        let (a, da) = self.parts();
        let (b, db) = rhs.parts();
        let sum = a * b;
        if !sum.is_finite() {
            return Self::from(sum);
        }
        Self {
            sum,
            err: a.mul_add(b, -sum) + (a * db + da * b),
        }
    }

    pub(crate) fn quotient(self, rhs: Self) -> Self {
        let (hi, lo) = self.parts();
        let (rhi, _) = rhs.parts();
        let sum = hi / rhi;
        if !sum.is_finite() {
            return Self::from(sum);
        }
        let mut rem = Self { sum: hi, err: lo };
        rem += -rhs.times(Self::from(sum));
        let (rem_hi, _) = rem.parts();
        Self {
            sum,
            err: rem_hi / rhi,
        }
    }

    // Convert nats only after summing and inverting the signed atoms.
    // The correction is log2(e) minus its nearest binary64 value.
    pub(crate) fn bits(self) -> f64 {
        self.times(Self {
            sum: INV_LN_2,
            err: 2.0355273740931033e-17,
        })
        .total()
    }

    pub(crate) fn difference(mut self, other: Self) -> f64 {
        self += -other;
        self.total()
    }

    /// Keep both low parts together, so exchanging the two inputs
    /// only changes the sign even when the leading terms cancel.
    pub(crate) fn subtract(self, other: Self) -> Self {
        let (a, da) = self.parts();
        let (b, db) = other.parts();
        let mut d = Self::from(a);
        d += -b;
        d += da - db;
        d
    }

    // Keep the low part until *after* comparing or subtracting densities.
    // In particular, do not lose an O(1) score next to a large squared
    // distance on a held-out observation.
    pub(crate) fn divided(self, n: f64) -> Self {
        let (hi, lo) = self.parts();
        let q = hi / n;
        if !q.is_finite() {
            return Self::from(q);
        }
        let rem = (-q).mul_add(n, hi);
        Self {
            sum: q,
            err: (rem + lo) / n,
        }
    }
}

impl From<f64> for CompensatedSum {
    fn from(sum: f64) -> Self {
        Self { sum, err: 0.0 }
    }
}

impl std::ops::Neg for CompensatedSum {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            sum: -self.sum,
            err: -self.err,
        }
    }
}

impl std::ops::AddAssign<Self> for CompensatedSum {
    fn add_assign(&mut self, value: Self) {
        *self += value.sum;
        *self += value.err;
    }
}

pub(crate) fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = CompensatedSum::default();
    for value in values {
        sum += value;
    }
    sum.total()
}

/// Error-free Shewchuk floating-point expansion for cancellation-safe sums
/// of `CompensatedSum` terms of widely different magnitudes.
#[derive(Default)]
pub(crate) struct ExactSum {
    terms: Vec<f64>,
}

impl ExactSum {
    pub(crate) fn clear(&mut self) {
        self.terms.clear();
    }

    pub(crate) fn push(&mut self, mut b: f64) {
        if b == 0.0 {
            return;
        }
        if !b.is_finite() {
            let combined = match self.terms.last().copied() {
                Some(prev) if !prev.is_finite() => prev + b,
                _ => b,
            };
            self.terms.clear();
            self.terms.push(combined);
            return;
        }
        let mut out = 0;
        for i in 0..self.terms.len() {
            let a = self.terms[i];
            let s = a + b;
            if !s.is_finite() {
                self.terms.clear();
                self.terms.push(s);
                return;
            }
            let bv = s - a;
            let q = (a - (s - bv)) + (b - bv);
            if q != 0.0 {
                self.terms[out] = q;
                out += 1;
            }
            b = s;
        }
        self.terms.truncate(out);
        if b != 0.0 {
            self.terms.push(b);
        }
    }

    pub(crate) fn add(&mut self, value: CompensatedSum) {
        let (hi, lo) = value.parts();
        self.push(hi);
        self.push(lo);
    }

    /// Compress the expansion (Shewchuk `Compress`) and return the top
    /// non-overlapping components as a `CompensatedSum`.
    pub(crate) fn to_compensated(&mut self) -> CompensatedSum {
        let n = self.terms.len();
        if n == 0 {
            return CompensatedSum::default();
        }
        if n == 1 {
            return CompensatedSum::from(self.terms[0]);
        }
        if !self.terms[n - 1].is_finite() {
            return CompensatedSum::from(self.terms[n - 1]);
        }
        let mut q = self.terms[n - 1];
        let mut bottom = n - 1;
        for i in (0..n - 1).rev() {
            let e = self.terms[i];
            let next = q + e;
            if !next.is_finite() {
                return CompensatedSum::from(next);
            }
            let bv = next - q;
            let err = (q - (next - bv)) + (e - bv);
            if err != 0.0 {
                self.terms[bottom] = next;
                bottom -= 1;
                q = err;
            } else {
                q = next;
            }
        }
        self.terms[bottom] = q;
        let mut top = 0;
        for i in (bottom + 1)..n {
            let e = self.terms[i];
            let next = e + q;
            if !next.is_finite() {
                return CompensatedSum::from(next);
            }
            let bv = next - e;
            let err = (e - (next - bv)) + (q - bv);
            if err != 0.0 {
                self.terms[top] = err;
                top += 1;
            }
            q = next;
        }
        self.terms[top] = q;
        self.terms.truncate(top + 1);
        let mut out = CompensatedSum::default();
        for &v in self.terms.iter().rev() {
            out += v;
        }
        out
    }
}

/// Compute a permutation-invariant, cancellation-safe two-part sample mean
/// `(origin, shift)` so `((v - origin) - shift)` preserves small changes on
/// large offsets without losing small values next to huge cancelling terms.
pub(crate) fn row_center(row: ArrayView1<'_, f64>) -> (f64, f64) {
    let n = row.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let nf = n as f64;
    let origin = row[0];
    if origin.is_finite() {
        let mut diff_sum = CompensatedSum::default();
        let mut diff_abs = 0.0_f64;
        for &v in row {
            let d = v - origin;
            diff_sum += d;
            diff_abs += d.abs();
        }
        let total_diff = diff_sum.total();
        let shift = total_diff / nf;
        let mean = origin + shift;
        if diff_abs.is_finite()
            && mean.is_finite()
            && (diff_abs == 0.0
                || total_diff.abs() >= 1e-6 * diff_abs
                || diff_abs <= 1e-6 * origin.abs() * nf)
            && mean.abs() >= 1e-6 * origin.abs()
        {
            let z = mean - origin;
            return (mean, (origin - (mean - z)) + (shift - z));
        }
    }
    let mut max_abs = 0.0_f64;
    for &v in row {
        if !v.is_finite() {
            return (row.iter().copied().sum::<f64>() / nf, 0.0);
        }
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 {
        return (0.0, 0.0);
    }
    // Scale down by an exact power of two if the unscaled sum could overflow.
    if max_abs > f64::MAX / (2.0 * nf) {
        let unit = binary_unit(max_abs);
        let mut total = ExactSum::default();
        for &v in row {
            total.push(v / unit);
        }
        let (hi, lo) = total.to_compensated().divided(nf).parts();
        return (hi * unit, lo * unit);
    }
    let mut total = ExactSum::default();
    for &v in row {
        total.push(v);
    }
    total.to_compensated().divided(nf).parts()
}

/// Power-of-two unit for a positive magnitude. Clamp only for subnormals.
pub(crate) fn binary_unit(m: f64) -> f64 {
    let exponent = m.to_bits() & (0x7ff_u64 << 52);
    f64::from_bits(exponent).max(f64::MIN_POSITIVE)
}

/// Use exact binary changes of units only if forming second moments in
/// the original units risks overflow or underflow. Leave headroom for
/// summing samples and for subtracting nearby observations.
pub(crate) fn covariance_units(x: &ArrayView2<f64>) -> Option<Vec<f64>> {
    let mut scales = None;
    for (i, row) in x.rows().into_iter().enumerate() {
        let m = row.iter().map(|v| v.abs()).fold(0.0, f64::max);
        if m > 0.0 && m.is_finite() && !(1e-130..=1e130).contains(&m) {
            let units = scales.get_or_insert_with(|| vec![1.0; x.nrows()]);
            units[i] = binary_unit(m);
        }
    }
    scales
}

pub(crate) fn in_units(x: &ArrayView2<f64>, units: &[f64]) -> Array2<f64> {
    let mut y = x.to_owned();
    for (mut row, &unit) in y.rows_mut().into_iter().zip(units) {
        row.mapv_inplace(|v| v / unit);
    }
    y
}

// Restore two binary units (and an optional binary sampling-frequency
// divisor). Their product can overflow even when the result is finite.
pub(crate) fn rescale_product(value: f64, a: f64, b: f64, divisor: f64) -> f64 {
    let exponent = |x: f64| (x.to_bits() >> 52) as i32 - 1023;
    scale_pow_two(value, exponent(a) + exponent(b) - exponent(divisor))
}

pub(crate) fn scale_pow_two(mut value: f64, mut shift: i32) -> f64 {
    if value == 0.0 || !value.is_finite() {
        return value;
    }
    let power = |e: i32| f64::from_bits(((1023 + e) as u64) << 52);
    while shift > 1023 {
        value *= power(1023);
        shift -= 1023;
        if !value.is_finite() {
            return value;
        }
    }
    while shift < -1022 {
        value *= power(-512);
        shift += 512;
        if value == 0.0 {
            return value;
        }
    }
    value * power(shift)
}

pub(crate) fn rational_to_compensated(r: &num_rational::BigRational) -> CompensatedSum {
    use num_traits::ToPrimitive;
    let hi = r.to_f64().unwrap_or(f64::NAN);
    if !hi.is_finite() {
        return CompensatedSum::from(hi);
    }
    let lo = num_rational::BigRational::from_float(hi)
        .and_then(|h| (r - h).to_f64())
        .unwrap_or(0.0);
    CompensatedSum { sum: hi, err: lo }
}

/// Compute covariance matrix of `data` (n_vars x n_samples) with given `ddof`.
pub fn cov_matrix(data: &ArrayView2<f64>, ddof: f64) -> Array2<f64> {
    let Some(units) = covariance_units(data) else {
        return scaled_cov_matrix(data, ddof);
    };
    let mut cov = scaled_cov_matrix(&in_units(data, &units).view(), ddof);
    for ((i, j), v) in cov.indexed_iter_mut() {
        *v = rescale_product(*v, units[i], units[j], 1.0);
    }
    cov
}

pub(crate) fn scaled_cov_matrix(data: &ArrayView2<f64>, ddof: f64) -> Array2<f64> {
    let (n_vars, n_samples) = data.dim();
    let means: Vec<_> = data.rows().into_iter().map(row_center).collect();

    let denom = (n_samples as f64) - ddof;
    let mut cov = Array2::<f64>::zeros((n_vars, n_vars));
    let mut used_gemm = false;
    if n_vars >= 8
        && n_samples >= 64
        && n_samples > n_vars
        && (n_vars as u128) * (n_vars as u128) * (n_samples as u128) >= 32_768
        && denom > 0.0
        && denom.is_finite()
    {
        let mut centered = Array2::<f64>::zeros((n_vars, n_samples));
        let mut max_abs = 0.0_f64;
        let mut all_finite = true;
        for i in 0..n_vars {
            let (xi, mi) = means[i];
            let src = data.row(i);
            let mut dst = centered.row_mut(i);
            for (d, &v) in dst.iter_mut().zip(src) {
                let c = (v - xi) - mi;
                if !c.is_finite() {
                    all_finite = false;
                } else {
                    let a = c.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                *d = c;
            }
        }
        let safe_hi = (f64::MAX / (4.0 * (n_samples as f64))).sqrt();
        if all_finite && (max_abs == 0.0 || (max_abs >= 1e-140 && max_abs <= safe_hi)) {
            use rayon::prelude::*;
            let work = (n_vars as u128) * (n_vars as u128) * (n_samples as u128);
            let n_chunks = if work >= 512_000 {
                rayon::current_num_threads().min(n_samples / 256).max(1)
            } else {
                1
            };
            let gram = if n_chunks > 1 {
                let chunk_len = n_samples.div_ceil(n_chunks);
                (0..n_chunks)
                    .into_par_iter()
                    .filter_map(|c| {
                        let start = c * chunk_len;
                        let end = (start + chunk_len).min(n_samples);
                        if start >= end {
                            return None;
                        }
                        let slice = centered.slice(ndarray::s![.., start..end]);
                        Some(slice.dot(&slice.t()))
                    })
                    .reduce(
                        || Array2::<f64>::zeros((n_vars, n_vars)),
                        |mut acc, part| {
                            acc += &part;
                            acc
                        },
                    )
            } else {
                centered.dot(&centered.t())
            };
            for i in 0..n_vars {
                cov[[i, i]] = gram[[i, i]] / denom;
                for j in (i + 1)..n_vars {
                    let val = 0.5 * (gram[[i, j]] + gram[[j, i]]) / denom;
                    cov[[i, j]] = val;
                    cov[[j, i]] = val;
                }
            }
            // Uncompensated products can make an exact multivariate
            // constraint look like a small positive variance. Pairwise
            // correlations alone cannot detect constraints such as Z=X+Y.
            // In that regime recover the compensated moments below.
            used_gemm =
                cholesky_lower(&cov.view()).is_ok_and(|l| !refine_residuals(&cov.view(), &l));
        }
    }
    if !used_gemm {
        for i in 0..n_vars {
            let (xi, mi) = means[i];
            for j in i..n_vars {
                let (xj, mj) = means[j];
                let val = compensated_sum(
                    (0..n_samples).map(|t| ((data[[i, t]] - xi) - mi) * ((data[[j, t]] - xj) - mj)),
                ) / denom;
                cov[[i, j]] = val;
                cov[[j, i]] = val;
            }
        }
    }
    // Nearly collinear coordinates can have a conditional variance
    // comparable to the rounding error in a single product. Repeat
    // those moments with two-part centering, products and division.
    let mut refine = vec![false; n_vars];
    for i in 0..n_vars {
        for j in 0..i {
            if cov[[i, j]].abs() > 0.99 * cov[[i, i]].sqrt() * cov[[j, j]].sqrt() {
                refine[i] = true;
                refine[j] = true;
            }
        }
    }
    for i in 0..n_vars {
        if !refine[i] {
            continue;
        }
        for j in i..n_vars {
            if !refine[j] {
                continue;
            }
            let delta = |k: usize, t: usize| {
                let (m, shift) = means[k];
                let mut d = CompensatedSum::from(data[[k, t]]);
                d += -m;
                d += -shift;
                d
            };
            let mut s = CompensatedSum::default();
            for t in 0..n_samples {
                s += delta(i, t).times(delta(j, t));
            }
            let v = s.divided(denom).total();
            cov[[i, j]] = v;
            cov[[j, i]] = v;
        }
    }
    // A residual even at the last bit can turn into a full node role
    // after normalization. Use exact centered products for uncertain
    // cross moments. The bound triggers recomputation, never clipping.
    for i in 0..n_vars {
        for j in 0..i {
            let bound = 32. * f64::EPSILON * cov[[i, i]].sqrt() * cov[[j, j]].sqrt();
            if bound.is_finite() && bound > 0. && cov[[i, j]].abs() <= bound {
                let v = moments::cross(data.row(i), data.row(j), denom);
                cov[[i, j]] = v;
                cov[[j, i]] = v;
            }
        }
    }
    cov
}

/// Extract square submatrix cov[idxs, idxs].
pub fn submatrix(mat: &ArrayView2<f64>, idxs: &[usize]) -> Array2<f64> {
    let k = idxs.len();
    let mut out = Array2::<f64>::zeros((k, k));
    for (r, &ri) in idxs.iter().enumerate() {
        for (c, &ci) in idxs.iter().enumerate() {
            out[[r, c]] = mat[[ri, ci]];
        }
    }
    out
}

/// Extract rectangular submatrix mat[rows, cols].
pub fn submatrix_rect(mat: &ArrayView2<f64>, rows: &[usize], cols: &[usize]) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros((rows.len(), cols.len()));
    for (r, &ri) in rows.iter().enumerate() {
        for (c, &ci) in cols.iter().enumerate() {
            out[[r, c]] = mat[[ri, ci]];
        }
    }
    out
}

/// Returns true if `idxs` selects every row `0..nrows` in order.
#[inline]
pub(crate) fn is_identity_idxs(idxs: &[usize], nrows: usize) -> bool {
    idxs.len() == nrows && idxs.iter().enumerate().all(|(i, &idx)| i == idx)
}

/// Extract selected rows from data (n_vars x n_samples).
pub fn subrows(data: &ArrayView2<f64>, idxs: &[usize]) -> Array2<f64> {
    let n_samples = data.ncols();
    let mut out = Array2::<f64>::zeros((idxs.len(), n_samples));
    if let Some(out_slice) = out.as_slice_mut() {
        for (r, &ri) in idxs.iter().enumerate() {
            let dst = &mut out_slice[r * n_samples..(r + 1) * n_samples];
            let row = data.row(ri);
            if let Some(src) = row.as_slice() {
                dst.copy_from_slice(src);
            } else {
                for (d, &v) in dst.iter_mut().zip(row.iter()) {
                    *d = v;
                }
            }
        }
    }
    out
}

/// Lower triangular Cholesky factorization A = L L^T.
pub fn cholesky_lower(a: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    if n != a.ncols() {
        return Err("Matrix must be square for Cholesky".into());
    }
    let mut l = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[[i, j]];
            for k in 0..j {
                sum -= l[[i, k]] * l[[j, k]];
            }
            if i == j {
                if sum <= 0.0 || !sum.is_finite() {
                    return Err("Matrix is not positive definite".into());
                }
                l[[i, j]] = sum.sqrt();
            } else {
                l[[i, j]] = sum / l[[j, j]];
            }
        }
    }
    Ok(l)
}

// A residual with less than 1/256 of its original variance loses
// eight or more bits when computed by an ordinary Cholesky update.
pub(crate) const REFINE_STD_RATIO: f64 = 1.0 / 16.0;

// A covariance entry rounded to binary64 has a relative error of at
// most half an epsilon for normal inputs. Cauchy-Schwarz converts it to
// a common absolute error in correlation units.
pub(crate) const COV_ROUNDING: f64 = 0.5 * f64::EPSILON;

fn safe_volume(n: usize) -> f64 {
    COV_ROUNDING * (n as f64).powi(2)
}

/// A chain of moderate regressions can resolve a channel almost
/// exactly even when no individual pivot is small. For the correlation
/// matrix R, 1/(R⁻¹)ᵢᵢ is the fraction of variance left after *all*
/// other channels are known. det(R) bounds each such fraction below.
/// Use this cheap bound before forming the inverse triangular factor.
pub(crate) fn refine_residuals(cov: &ArrayView2<f64>, l: &Array2<f64>) -> bool {
    let n = cov.nrows();
    let mut volume = 1.0;
    for i in 1..n {
        let r = l[[i, i]] / cov[[i, i]].sqrt();
        if r <= REFINE_STD_RATIO {
            return true;
        }
        volume *= r;
    }
    if volume > REFINE_STD_RATIO {
        return false;
    }
    let mut scaled = l.to_owned();
    for (i, mut row) in scaled.rows_mut().into_iter().enumerate() {
        row /= cov[[i, i]].sqrt();
    }
    let Ok(inverse) = invert_lower_triangular(&scaled.view()) else {
        return true;
    };
    inverse
        .columns()
        .into_iter()
        .any(|col| col.dot(&col) >= REFINE_STD_RATIO.recip().powi(2))
}

/// Conservative covariance Cholesky without borderline exact-SPD recovery,
/// used for fitted-observation rank decisions and leave-one-out checks on
/// singular parents.
pub(crate) fn conservative_covariance_cholesky(a: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    if let Ok(l) = cholesky_lower(a) {
        let mut volume = 1.0;
        if (0..a.nrows()).all(|i| {
            let r = l[[i, i]] / a[[i, i]].sqrt();
            volume *= r * r;
            r > REFINE_STD_RATIO
        }) && volume > safe_volume(a.nrows())
            && (volume > REFINE_STD_RATIO.powi(2) || !refine_residuals(a, &l))
        {
            return Ok(l);
        }
    }
    accurate_cholesky_with_policy(a, false)
}

/// Test a covariance pivot against its own variance, not the largest
/// variance in the matrix. Round-off in sqrt(v)^2 can otherwise turn a
/// duplicate coordinate into an independent one with tiny variance.
pub(crate) fn covariance_cholesky(a: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    if let Ok(l) = cholesky_lower(a) {
        // Use the ordinary factor for well-resolved pivots. A small
        // diagonal after elimination warrants recomputing the residuals
        // before taking any square roots.
        let mut volume = 1.0;
        if (0..a.nrows()).all(|i| {
            let r = l[[i, i]] / a[[i, i]].sqrt();
            volume *= r * r;
            r > REFINE_STD_RATIO
        }) && volume > safe_volume(a.nrows())
            && (volume > REFINE_STD_RATIO.powi(2) || !refine_residuals(a, &l))
        {
            return Ok(l);
        }
    }
    accurate_cholesky_with_policy(a, true)
}

/// LDL^T on binary-scaled coordinates. Keep the low parts of successive
/// Schur complements so e.g. two noisy copies of a common source give
/// the same residual volume whichever one is eliminated first.
pub(crate) struct CovarianceFactors {
    pub(crate) units: Vec<f64>,
    pub(crate) work: Array2<CompensatedSum>,
}

impl CovarianceFactors {
    /// Once the residual is much smaller than the original observations,
    /// rounded square roots in L can dominate a standard triangular solve.
    pub(crate) fn for_residuals(cov: &ArrayView2<f64>, l: &Array2<f64>) -> Option<Self> {
        let n = cov.nrows();
        if refine_residuals(cov, l) {
            eliminate_covariance(cov, n).ok()
        } else {
            None
        }
    }

    /// Apply D^(-1/2) B^(-1) to centered observations for an LDL^T
    /// factorization with unit lower triangular B. Keep each residual
    /// in variance units until all later coordinates have used it.
    pub(crate) fn whiten(&self, x: &mut Array2<f64>) {
        let mut residual = vec![CompensatedSum::default(); x.nrows()];
        for mut col in x.columns_mut() {
            for i in 0..col.len() {
                let mut v = CompensatedSum::from(col[i] / self.units[i]);
                for (j, &z) in residual[..i].iter().enumerate() {
                    v += -self.work[[i, j]].times(z);
                }
                residual[i] = v;
                col[i] = v.total() / self.work[[i, i]].total().sqrt();
            }
        }
    }
}

/// Certify a borderline positive-definite covariance matrix whose single
/// near-null direction falls near `COV_ROUNDING`, yet is provably real by
/// either:
/// 1. Off-block coupling (`n >= 3`): a coordinate with O(1) conditional
///    variance couples to the single near-null direction well above noise.
/// 2. Single exact dyadic near-proportional pair (`n >= 2`, including
///    block-diagonal): exactly one near-proportional pair has normalized
///    minor `> COV_ROUNDING` and, after exact power-of-two `binary_unit`
///    scaling, its absolute scaled cross moment equals one scaled diagonal.
/// Rejects exact singular, indefinite, multi-nullity, multi-pair ambiguous,
/// and rounded rank-(n-1) matrices (`I - 1/n`, `a @ a.T`, `[x, 3x]`).
fn certified_borderline_spd_form(a: &ArrayView2<f64>) -> Option<moments::Form> {
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    let n = a.nrows();
    if !(2..=16).contains(&n) || a.ncols() != n || !finite_symmetric(a) {
        return None;
    }
    let scales: Vec<f64> = (0..n)
        .map(|i| {
            let v = a[[i, i]];
            if v > 0.0 && v.is_finite() {
                Some(v.sqrt())
            } else {
                None
            }
        })
        .collect::<Option<Vec<_>>>()?;
    let units: Vec<f64> = scales.iter().map(|&s| binary_unit(s)).collect();
    let mut corr = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        corr[[i, i]] = 1.0;
        for j in 0..i {
            let entry = if a[[i, j]] == a[[j, i]] {
                a[[i, j]]
            } else {
                a[[i, j]].midpoint(a[[j, i]])
            };
            let (sa, sb) = (scales[i], scales[j]);
            let r = (entry / sa.min(sb)) / sa.max(sb);
            if !r.is_finite() {
                return None;
            }
            corr[[i, j]] = r;
            corr[[j, i]] = r;
        }
    }
    let norm_bits = |v: f64| (if v == 0.0 { 0.0 } else { v }).to_bits();
    let keys: Vec<(Vec<u64>, Vec<u64>)> = (0..n)
        .map(|i| {
            let mut abs_row: Vec<f64> = (0..n).map(|j| corr[[i, j]].abs()).collect();
            abs_row.sort_unstable_by(f64::total_cmp);
            let mut signed_row: Vec<f64> = (0..n).map(|j| corr[[i, j]]).collect();
            signed_row.sort_unstable_by(f64::total_cmp);
            (
                abs_row.into_iter().map(norm_bits).collect(),
                signed_row.into_iter().map(norm_bits).collect(),
            )
        })
        .collect();
    let mut canon: Vec<usize> = (0..n).collect();
    canon.sort_unstable_by(|&i, &j| keys[i].cmp(&keys[j]));
    let corr_canon = Array2::from_shape_fn((n, n), |(i, j)| corr[[canon[i], canon[j]]]);
    let (evals, evecs) = jacobi_symmetric_eigen(&corr_canon.view());
    let max_eval = evals.iter().copied().fold(0.0, f64::max);
    if !(max_eval > 0.0) || !max_eval.is_finite() {
        return None;
    }
    let neg_limit = 4.0 * f64::EPSILON * (n as f64) * max_eval;
    let zero_limit = 3.5 * f64::EPSILON * ((n as f64) * max_eval).sqrt();
    let small_limit = 64.0 * zero_limit;
    let mut small_cols = Vec::new();
    let mut min_pos_eval = f64::INFINITY;
    for (col, &ev) in evals.iter().enumerate() {
        if !ev.is_finite() || ev < -neg_limit {
            return None;
        }
        if ev <= small_limit {
            small_cols.push(col);
        } else {
            min_pos_eval = min_pos_eval.min(ev);
        }
    }
    if small_cols.len() != 1 || !min_pos_eval.is_finite() || !(min_pos_eval > small_limit) {
        return None;
    }
    let cond = max_eval / min_pos_eval;
    if !cond.is_finite() {
        return None;
    }
    let noise_floor = 64.0 * f64::EPSILON * (n as f64) * cond;
    let min_col = small_cols[0];
    let candidates: Vec<usize> = if n >= 3 {
        (0..n)
            .filter(|&c| {
                let v = evecs[[c, min_col]].abs();
                v > noise_floor && v < 0.05
            })
            .map(|c| canon[c])
            .collect()
    } else {
        Vec::new()
    };

    // Certificate 2: single exact dyadic near-proportional pair (covers n=2
    // and block-diagonal / independent-axis cases without touching rounded
    // rank-one copies or multi-pair near-rank-one matrices).
    let sd: Vec<f64> = (0..n)
        .map(|i| (a[[i, i]] / units[i]) / units[i])
        .collect();
    let near_limit = safe_volume(n).max(64.0 * f64::EPSILON);
    let mut near_pairs = 0usize;
    let mut dyadic_pair = false;
    for i in 0..n {
        let ai = CompensatedSum::from(sd[i]);
        for j in 0..i {
            let entry = if a[[i, j]] == a[[j, i]] {
                a[[i, j]]
            } else {
                a[[i, j]].midpoint(a[[j, i]])
            };
            let (ui, uj) = (units[i], units[j]);
            let sc = (entry / ui.min(uj)) / ui.max(uj);
            if !sc.is_finite() {
                return None;
            }
            let bj = CompensatedSum::from(sd[j]);
            let ab = ai.times(bj);
            let c = CompensatedSum::from(sc);
            let minor = ab.subtract(c.times(c)).total();
            let ab_val = ab.total();
            if minor.is_finite() && minor <= near_limit * ab_val {
                near_pairs += 1;
                let abs_c = sc.abs();
                if minor > COV_ROUNDING * ab_val && (abs_c == sd[i] || abs_c == sd[j]) {
                    dyadic_pair = true;
                }
            }
        }
    }
    let dyadic_certified = near_pairs == 1 && dyadic_pair;

    if candidates.is_empty() && !dyadic_certified {
        return None;
    }
    // Exact BigRational LDL^T certifies strict positive definiteness over Q.
    let form = moments::Form::from_entries((0..n).collect(), 0, |i, j| {
        let entry = if i == j || a[[i, j]] == a[[j, i]] {
            a[[i, j]]
        } else {
            a[[i, j]].midpoint(a[[j, i]])
        };
        BigRational::from_float(entry).ok_or_else(|| "Non-finite covariance entry".into())
    })
    .ok()?;
    if dyadic_certified {
        return Some(form);
    }
    let factor = form.factor();
    let max_cond_inv = BigRational::from_integer(1_000_000.into());
    for j in candidates {
        // Compute column j of B^{-1} to evaluate (A^{-1})_{jj} = sum_{i>=j} (B^{-1})_{ij}^2 / D_i.
        let mut u = vec![BigRational::zero(); n];
        u[j] = BigRational::one();
        for i in (j + 1)..n {
            let mut s = BigRational::zero();
            for k in j..i {
                if !u[k].is_zero() && !factor[i][k].is_zero() {
                    s += &factor[i][k] * &u[k];
                }
            }
            u[i] = -s;
        }
        let mut prec_jj = BigRational::zero();
        for i in j..n {
            if !u[i].is_zero() {
                prec_jj += &u[i] * &u[i] / &factor[i][i];
            }
        }
        let a_jj = BigRational::from_float(a[[j, j]])?;
        if &a_jj * &prec_jj < max_cond_inv {
            return Some(form);
        }
    }
    None
}

/// Partition `0..n` into sorted connected components under exact nonzero
/// off-diagonal entries `a[[i, j]] != 0.0 || a[[j, i]] != 0.0`.
pub(crate) fn covariance_components(a: &ArrayView2<f64>) -> Vec<Vec<usize>> {
    let n = a.nrows();
    let mut visited = vec![false; n];
    let mut components = Vec::new();
    let mut stack = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for v in 0..n {
                if !visited[v] && (a[[u, v]] != 0.0 || a[[v, u]] != 0.0) {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        components.push(comp);
    }
    components
}

/// Recover block-diagonal 106-bit `CovarianceFactors` for a disconnected
/// covariance matrix when one or more connected components require the
/// borderline SPD certificate (`size <= 16` each) and all remaining
/// components pass conservative Cholesky. Preserves additivity across
/// independent blocks without running `BigRational` on large dense matrices.
fn borderline_spd_factors(a: &ArrayView2<f64>) -> Option<CovarianceFactors> {
    let n = a.nrows();
    if n < 2 || a.ncols() != n || !finite_symmetric(a) || a.diag().iter().any(|&v| !(v > 0.0)) {
        return None;
    }
    let components = covariance_components(a);
    if components.len() == 1 {
        let form = certified_borderline_spd_form(a)?;
        return form_to_factors(a, &form).ok();
    }
    let mut units = vec![1.0; n];
    let mut work = Array2::<CompensatedSum>::default((n, n));
    let mut used_borderline = false;
    for comp in components {
        if comp.len() == 1 {
            let i = comp[0];
            let v = a[[i, i]];
            let u = binary_unit(v.sqrt());
            units[i] = u;
            work[[i, i]] = CompensatedSum::from((v / u) / u);
            continue;
        }
        let sub = submatrix(a, &comp);
        let block_factors = if conservative_covariance_cholesky(&sub.view()).is_ok() {
            eliminate_covariance_with_policy(&sub.view(), comp.len(), false).ok()?
        } else {
            let form = certified_borderline_spd_form(&sub.view())?;
            used_borderline = true;
            form_to_factors(&sub.view(), &form).ok()?
        };
        for (p, &ip) in comp.iter().enumerate() {
            units[ip] = block_factors.units[p];
            for (q, &iq) in comp[..=p].iter().enumerate() {
                work[[ip, iq]] = block_factors.work[[p, q]];
            }
        }
    }
    if !used_borderline {
        return None;
    }
    Some(CovarianceFactors { units, work })
}

fn factors_to_cholesky(factors: &CovarianceFactors) -> Result<Array2<f64>, String> {
    let n = factors.units.len();
    let mut l = Array2::<f64>::zeros((n, n));
    for k in 0..n {
        let root = factors.work[[k, k]].total().sqrt();
        let diag = root * factors.units[k];
        if !(diag > 0.0) || !diag.is_finite() {
            return Err("Matrix is not positive definite".into());
        }
        l[[k, k]] = diag;
        for i in (k + 1)..n {
            let w = factors.work[[i, k]].total();
            if w != 0.0 {
                let v = (root * w) * factors.units[i];
                if !v.is_finite() {
                    return Err("Matrix is not positive definite".into());
                }
                l[[i, k]] = v;
            }
        }
    }
    Ok(l)
}

pub(crate) fn is_certified_borderline_spd(a: &ArrayView2<f64>) -> bool {
    certified_borderline_spd_form(a).is_some()
}

fn form_to_factors(a: &ArrayView2<f64>, form: &moments::Form) -> Result<CovarianceFactors, String> {
    use num_rational::BigRational;
    let n = a.nrows();
    let units: Vec<f64> = a.diag().iter().map(|&v| binary_unit(v.sqrt())).collect();
    let u_rat: Vec<BigRational> = units
        .iter()
        .map(|&u| BigRational::from_float(u).ok_or_else(|| "Invalid covariance scale".to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let factor = form.factor();
    let mut work = Array2::<CompensatedSum>::default((n, n));
    for i in 0..n {
        let diag = &factor[i][i] / (&u_rat[i] * &u_rat[i]);
        let d_comp = rational_to_compensated(&diag);
        if !(d_comp.total() > 0.0) || !d_comp.total().is_finite() {
            return Err("Matrix is not positive definite at working precision".into());
        }
        work[[i, i]] = d_comp;
        for j in 0..i {
            let scaled = &factor[i][j] * &u_rat[j] / &u_rat[i];
            work[[i, j]] = rational_to_compensated(&scaled);
        }
    }
    Ok(CovarianceFactors { units, work })
}

/// Exact `BigRational` LDL^T converted to 106-bit `CovarianceFactors` for
/// principal submatrices of an already-certified SPD covariance, decomposed
/// per exact-zero connected component so large disconnected matrices never
/// allocate full-size `BigRational` factors.
pub(crate) fn exact_factors(a: &ArrayView2<f64>) -> Result<CovarianceFactors, String> {
    use num_rational::BigRational;
    let n = a.nrows();
    if n != a.ncols() || !finite_symmetric(a) || a.diag().iter().any(|&v| !(v > 0.0)) {
        return Err("Matrix is not positive definite".into());
    }
    let components = covariance_components(a);
    if components.len() == 1 {
        if n > 16 {
            return eliminate_covariance_with_policy(a, n, false);
        }
        let form = moments::Form::from_entries((0..n).collect(), 0, |i, j| {
            let entry = if i == j || a[[i, j]] == a[[j, i]] {
                a[[i, j]]
            } else {
                a[[i, j]].midpoint(a[[j, i]])
            };
            BigRational::from_float(entry).ok_or_else(|| "Non-finite covariance entry".into())
        })?;
        return form_to_factors(a, &form);
    }
    let mut units = vec![1.0; n];
    let mut work = Array2::<CompensatedSum>::default((n, n));
    for comp in components {
        if comp.len() == 1 {
            let i = comp[0];
            let v = a[[i, i]];
            let u = binary_unit(v.sqrt());
            units[i] = u;
            work[[i, i]] = CompensatedSum::from((v / u) / u);
            continue;
        }
        let sub = submatrix(a, &comp);
        let block_factors = eliminate_covariance_with_policy(&sub.view(), comp.len(), false)
            .or_else(|_| {
                if comp.len() > 16 {
                    return Err("Matrix is not positive definite at working precision".into());
                }
                let form = moments::Form::from_entries((0..comp.len()).collect(), 0, |i, j| {
                    let entry = if i == j || sub[[i, j]] == sub[[j, i]] {
                        sub[[i, j]]
                    } else {
                        sub[[i, j]].midpoint(sub[[j, i]])
                    };
                    BigRational::from_float(entry)
                        .ok_or_else(|| "Non-finite covariance entry".into())
                })?;
                form_to_factors(&sub.view(), &form)
            })?;
        for (p, &ip) in comp.iter().enumerate() {
            units[ip] = block_factors.units[p];
            for (q, &iq) in comp[..=p].iter().enumerate() {
                work[[ip, iq]] = block_factors.work[[p, q]];
            }
        }
    }
    Ok(CovarianceFactors { units, work })
}

fn eliminate_covariance_with_policy(
    a: &ArrayView2<f64>,
    count: usize,
    allow_borderline: bool,
) -> Result<CovarianceFactors, String> {
    let n = a.nrows();
    if n != a.ncols() || a.diag().iter().any(|&v| v <= 0.0 || !v.is_finite()) {
        return Err("Matrix is not positive definite".into());
    }
    let units: Vec<_> = a.diag().iter().map(|&v| binary_unit(v.sqrt())).collect();
    let work = Array2::from_shape_fn((n, n), |(i, j)| {
        CompensatedSum::from(a[[i, j]] / units[i].min(units[j]) / units[i].max(units[j]))
    });
    match eliminate_scaled(work, units, count) {
        Ok(factors) => Ok(factors),
        Err(err) => {
            if allow_borderline && count == n {
                if let Some(factors) = borderline_spd_factors(a) {
                    return Ok(factors);
                }
            }
            Err(err)
        }
    }
}

pub(crate) fn eliminate_covariance(
    a: &ArrayView2<f64>,
    count: usize,
) -> Result<CovarianceFactors, String> {
    eliminate_covariance_with_policy(a, count, true)
}

pub(crate) fn eliminate_scaled(
    mut work: Array2<CompensatedSum>,
    units: Vec<f64>,
    count: usize,
) -> Result<CovarianceFactors, String> {
    let n = units.len();
    let var = work.diag().mapv(CompensatedSum::total);
    for k in 0..count {
        let d = work[[k, k]];
        let pivot = d.total();
        if !pivot.is_finite() || pivot <= COV_ROUNDING * var[k] {
            return Err("Matrix is not positive definite at working precision".into());
        }
        // Descending order lets the eliminated lower column store the
        // regression coefficients after the last use of each original.
        for i in (k + 1..n).rev() {
            let b = work[[i, k]].quotient(d);
            for j in k + 1..=i {
                let product = b.times(work[[j, k]]);
                work[[i, j]] += -product;
            }
            work[[i, k]] = b;
        }
    }
    Ok(CovarianceFactors { units, work })
}

fn accurate_cholesky_with_policy(
    a: &ArrayView2<f64>,
    allow_borderline: bool,
) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    let Ok(CovarianceFactors { units, work }) =
        eliminate_covariance_with_policy(a, n, allow_borderline)
    else {
        if allow_borderline {
            if let Some(factors) = borderline_spd_factors(a) {
                return factors_to_cholesky(&factors);
            }
        }
        return Err("Matrix is not positive definite at working precision".into());
    };
    let var = Array1::from_shape_fn(n, |i| a[[i, i]] / units[i] / units[i]);
    let mut volume = 1.0;
    let mut l = Array2::zeros((n, n));
    for k in 0..n {
        let pivot = work[[k, k]].total();
        let root = pivot.sqrt();
        volume *= pivot / var[k];
        l[[k, k]] = root;
        for i in k + 1..n {
            l[[i, k]] = root * work[[i, k]].total();
        }
    }
    // For the precision P in binary units, b = P[:,i]/P[i,i]
    // has residual variance 1/P[i,i]. Compare it with the possible
    // rounding in bᵀ C b. Independent extra coordinates have b[j] = 0.
    // det(corr) <= 1/(C[j,j] P[j,j]) and |P[i,j]|² <= P[i,i] P[j,j]
    // make this test unnecessary when det(corr) > n² * COV_ROUNDING.
    if volume <= safe_volume(n) {
        let inv = invert_lower_triangular(&l.view())?;
        let std = var.mapv(f64::sqrt);
        for col in inv.columns() {
            let weighted = compensated_sum(
                inv.columns()
                    .into_iter()
                    .zip(&std)
                    .map(|(other, &s)| s * col.dot(&other).abs()),
            );
            if COV_ROUNDING * weighted * weighted >= col.dot(&col) {
                if allow_borderline {
                    if let Some(factors) = borderline_spd_factors(a) {
                        return factors_to_cholesky(&factors);
                    }
                }
                return Err("Numerically singular covariance matrix".into());
            }
        }
    }
    for (mut row, unit) in l.rows_mut().into_iter().zip(units) {
        row *= unit;
    }
    Ok(l)
}

/// Invert a lower triangular matrix L (returns L^{-1}).
pub fn invert_lower_triangular(l: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = l.nrows();
    let mut inv = vec![0.0_f64; n * n];
    for i in 0..n {
        let diag = l[[i, i]];
        if diag == 0.0 || !diag.is_finite() {
            return Err("Singular triangular matrix".into());
        }
        let (prev, rest) = inv.split_at_mut(i * n);
        let row_i = &mut rest[..n];
        for k in 0..i {
            let lik = l[[i, k]];
            if lik != 0.0 {
                let row_k = &prev[k * n..k * n + k + 1];
                for j in 0..=k {
                    row_i[j] -= lik * row_k[j];
                }
            }
        }
        for v in &mut row_i[..i] {
            *v /= diag;
        }
        row_i[i] = 1.0 / diag;
    }
    Array2::from_shape_vec((n, n), inv).map_err(|e| e.to_string())
}

/// LU decomposition with partial pivoting. Returns (lu_combined, piv, sign).
pub fn lu_decomp(a: &ArrayView2<f64>) -> (Array2<f64>, Vec<usize>, f64) {
    let n = a.nrows();
    let mut lu = a.to_owned();
    let mut piv: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;

    for k in 0..n {
        let mut max_row = k;
        let mut max_val = lu[[k, k]].abs();
        for i in (k + 1)..n {
            let v = lu[[i, k]].abs();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_row != k {
            piv.swap(k, max_row);
            sign = -sign;
            for j in 0..n {
                let tmp = lu[[k, j]];
                lu[[k, j]] = lu[[max_row, j]];
                lu[[max_row, j]] = tmp;
            }
        }
        let pivot = lu[[k, k]];
        if pivot.abs() == 0.0 {
            continue;
        }
        for i in (k + 1)..n {
            let factor = lu[[i, k]] / pivot;
            lu[[i, k]] = factor;
            for j in (k + 1)..n {
                let lkj = lu[[k, j]];
                lu[[i, j]] -= factor * lkj;
            }
        }
    }
    (lu, piv, sign)
}

/// Sign and log(|det(A)|) matching `np.linalg.slogdet`.
pub fn slogdet(a: &ArrayView2<f64>) -> (f64, f64) {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "Determinant requires a square matrix");
    if n == 0 {
        return (1.0, 0.0);
    }
    if n == 1 {
        let v = a[[0, 0]];
        if v == 0.0 {
            return (0.0, f64::NEG_INFINITY);
        }
        return (v.signum(), v.abs().ln());
    }
    if a.iter().any(|v| v.is_nan()) {
        return (f64::NAN, f64::NAN);
    }
    // The Cholesky shortcut reads just the lower triangle. Even a
    // small absolute asymmetry can change the sign after rescaling.
    if let Some(l) = (a == a.t()).then(|| covariance_cholesky(a).ok()).flatten() {
        return (1.0, compensated_sum(l.diag().iter().map(|d| 2.0 * d.ln())));
    }
    let (lu, _, mut sign) = lu_decomp(a);
    let mut logdet = CompensatedSum::default();
    for i in 0..n {
        let d = lu[[i, i]];
        if d.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        if d == 0.0 {
            return (0.0, f64::NEG_INFINITY);
        }
        if d < 0.0 {
            sign = -sign;
        }
        logdet += d.abs().ln();
    }
    (sign, logdet.total())
}

/// Solve A x = b using LU with partial pivoting.
pub fn solve_vec(a: &ArrayView2<f64>, b: &ArrayView1<f64>) -> Result<Array1<f64>, String> {
    let n = a.nrows();
    if a.ncols() != n || b.len() != n {
        return Err("Linear solve requires a square matrix and a matching right hand side".into());
    }
    let (lu, piv, _) = lu_decomp(a);
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut sum = b[piv[i]];
        for j in 0..i {
            sum -= lu[[i, j]] * y[j];
        }
        y[i] = sum;
    }
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let diag = lu[[i, i]];
        if diag == 0.0 || !diag.is_finite() {
            return Err("Singular matrix in linear solve".into());
        }
        let mut sum = y[i];
        for j in (i + 1)..n {
            sum -= lu[[i, j]] * x[j];
        }
        x[i] = sum / diag;
    }
    Ok(x)
}

/// Solve A X = B using LU with partial pivoting.
pub fn solve_mat(a: &ArrayView2<f64>, b: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    if a.ncols() != n || b.nrows() != n {
        return Err("Linear solve requires a square matrix and a matching right hand side".into());
    }
    let m = b.ncols();
    let (lu, piv, _) = lu_decomp(a);
    let mut x = Array2::<f64>::zeros((n, m));
    let mut y = vec![0.0; n];

    for col in 0..m {
        for i in 0..n {
            let mut sum = b[[piv[i], col]];
            for j in 0..i {
                sum -= lu[[i, j]] * y[j];
            }
            y[i] = sum;
        }
        for i in (0..n).rev() {
            let diag = lu[[i, i]];
            if diag == 0.0 || !diag.is_finite() {
                return Err("Singular matrix in matrix solve".into());
            }
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= lu[[i, j]] * x[[j, col]];
            }
            x[[i, col]] = sum / diag;
        }
    }
    Ok(x)
}

/// Invert a general square matrix via LU.
pub fn invert_matrix(a: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    let n = a.nrows();
    let eye = Array2::<f64>::eye(n);
    solve_mat(a, &eye.view())
}

/// Cyclic Jacobi symmetric eigendecomposition: returns (eigenvalues, V) with A = V diag(w) V^T.
pub fn jacobi_symmetric_eigen(a: &ArrayView2<f64>) -> (Vec<f64>, Array2<f64>) {
    let n = a.nrows();
    if a.iter().any(|v| !v.is_finite()) {
        return (vec![f64::NAN; n], Array2::from_elem((n, n), f64::NAN));
    }
    let mut d = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            d[[i, j]] = a[[i, j]].midpoint(a[[j, i]]);
        }
    }
    let mut v = Array2::<f64>::eye(n);
    if n <= 1 {
        let vals = if n == 1 { vec![d[[0, 0]]] } else { vec![] };
        return (vals, v);
    }

    let tol = f64::EPSILON * d.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let max_sweeps = 100;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[[p, q]].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[[p, q]];
                if apq.abs() <= tol {
                    continue;
                }
                let app = d[[p, p]];
                let aqq = d[[q, q]];
                let tau = aqq.midpoint(-app) / apq;
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d[[p, p]] = app - t * apq;
                d[[q, q]] = aqq + t * apq;
                d[[p, q]] = 0.0;
                d[[q, p]] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let drp = d[[r, p]];
                        let drq = d[[r, q]];
                        let nrp = c * drp - s * drq;
                        let nrq = s * drp + c * drq;
                        d[[r, p]] = nrp;
                        d[[p, r]] = nrp;
                        d[[r, q]] = nrq;
                        d[[q, r]] = nrq;
                    }
                    let vrp = v[[r, p]];
                    let vrq = v[[r, q]];
                    v[[r, p]] = c * vrp - s * vrq;
                    v[[r, q]] = s * vrp + c * vrq;
                }
            }
        }
    }

    let evals: Vec<f64> = (0..n).map(|i| d[[i, i]]).collect();
    (evals, v)
}

/// Rank of D⁻¹ C D⁻¹. A variance of zero forces its entire row to zero.
pub(crate) fn covariance_rank(cov: &ArrayView2<f64>) -> Result<usize, String> {
    let n = cov.nrows();
    let invalid = "Gaussian covariance must be positive semidefinite";
    let mut scales = Vec::with_capacity(n);
    for i in 0..n {
        let v = cov[[i, i]];
        if v < 0.0 || (v == 0.0 && cov.row(i).iter().any(|&x| x != 0.0)) {
            return Err(invalid.into());
        }
        scales.push(if v == 0.0 { 1.0 } else { v.sqrt() });
    }
    let mut corr = cov.to_owned();
    for ((i, j), c) in corr.indexed_iter_mut() {
        let (a, b) = (scales[i], scales[j]);
        *c = (*c / a.min(b)) / a.max(b);
    }
    if !finite_symmetric(&corr.view()) {
        return Err(invalid.into());
    }
    let (mut values, _) = jacobi_symmetric_eigen(&corr.view());
    let tol = f64::EPSILON * n as f64 * values.iter().copied().fold(0.0, f64::max);
    for v in &mut values {
        if *v < -tol || !v.is_finite() {
            return Err(invalid.into());
        }
        if *v <= tol {
            *v = 0.0;
        }
    }
    Ok(values.iter().filter(|&&v| v > 0.0).count())
}

/// Multivariate normal logpdf for samples `x` (shape: n_vars x n_samples) with `mean` and `cov`.
/// When `allow_singular` is true, use volume on the affine support.
/// Observations off that support have log density negative infinity.
pub fn multivariate_normal_logpdf(
    x: &ArrayView2<f64>,
    mean: &[f64],
    cov: &ArrayView2<f64>,
    allow_singular: bool,
) -> Result<Vec<f64>, String> {
    if x.iter().chain(mean).any(|v| !v.is_finite()) {
        return Err("Gaussian observations and means must be finite".into());
    }
    logpdf_in_units(x, mean, cov, allow_singular, None)
}

/// When extreme sample magnitudes require rescaling the rows of x, the
/// density includes the change of volume in the original coordinates.
pub(crate) fn logpdf_in_units(
    x: &ArrayView2<f64>,
    mean: &[f64],
    cov: &ArrayView2<f64>,
    allow_singular: bool,
    units: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    let k = x.nrows();
    if cov.nrows() != k || cov.ncols() != k || mean.len() != k {
        return Err("Dimension mismatch in multivariate_normal_logpdf".into());
    }
    if !finite_symmetric(cov) {
        return Err("Gaussian covariance must be finite and symmetric".into());
    }

    // Fast path: Cholesky for non-singular SPD covariance
    if let Ok(l) = covariance_cholesky(cov) {
        let shift = units.map_or(0.0, |u| u.iter().map(|s| s.ln()).sum::<f64>());
        return Ok(cholesky_logpdf_parts(x, mean, cov, &l)
            .into_iter()
            .map(|v| v.total() - shift)
            .collect());
    }

    if !allow_singular {
        return Err("Singular covariance matrix".into());
    }

    Ok(Support::new(cov)?.logpdf(x, mean, units))
}

// Retain the normalizer and the contributions of small coordinates
// through differences of cross-entropies on held-out data.
pub(crate) fn cholesky_logpdf_parts(
    x: &ArrayView2<f64>,
    mean: &[f64],
    cov: &ArrayView2<f64>,
    l: &Array2<f64>,
) -> Vec<CompensatedSum> {
    let (k, n_samples) = x.dim();
    let logdet = 2.0 * l.diag().iter().map(|d| d.ln()).sum::<f64>();
    let const_term = -0.5 * ((k as f64) * LN_TWO_PI + logdet);
    let mut out = vec![CompensatedSum::from(const_term); n_samples];
    if let Some(f) = CovarianceFactors::for_residuals(cov, l) {
        let mut u = Array2::from_shape_fn(x.dim(), |(i, t)| x[[i, t]] - mean[i]);
        f.whiten(&mut u);
        for (t, (s, col)) in out.iter_mut().zip(u.columns()).enumerate() {
            for &zi in col {
                *s += (-0.5 * zi) * zi;
            }
            if !s.total().is_finite() {
                *s = cholesky_logpdf_column_fallback(x, t, mean, l, const_term);
            }
        }
        return out;
    }
    if k >= 8 && n_samples >= 64 {
        use rayon::prelude::*;
        const CHUNK: usize = 128;
        let solve_chunk = |t0: usize, chunk_out: &mut [CompensatedSum]| {
            let len = chunk_out.len();
            let mut z = vec![0.0_f64; k * len];
            for i in 0..k {
                let m = mean[i];
                let src = x.row(i);
                let dst = &mut z[i * len..(i + 1) * len];
                for c in 0..len {
                    dst[c] = src[t0 + c] - m;
                }
            }
            for i in 0..k {
                let (prev, rest) = z.split_at_mut(i * len);
                let zi = &mut rest[..len];
                for j in 0..i {
                    let lij = l[[i, j]];
                    if lij != 0.0 {
                        let zj = &prev[j * len..(j + 1) * len];
                        for c in 0..len {
                            zi[c] -= lij * zj[c];
                        }
                    }
                }
                let lii = l[[i, i]];
                for c in 0..len {
                    let v = zi[c] / lii;
                    zi[c] = v;
                    chunk_out[c] += (-0.5 * v) * v;
                }
            }
            for c in 0..len {
                if !chunk_out[c].total().is_finite() {
                    chunk_out[c] = cholesky_logpdf_column_fallback(
                        x,
                        t0 + c,
                        mean,
                        l,
                        const_term,
                    );
                }
            }
        };
        if (k as u128) * (k as u128) * (n_samples as u128) >= 262_144 {
            out.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(idx, chunk_out)| solve_chunk(idx * CHUNK, chunk_out));
        } else {
            for (idx, chunk_out) in out.chunks_mut(CHUNK).enumerate() {
                solve_chunk(idx * CHUNK, chunk_out);
            }
        }
        return out;
    }
    let mut z = vec![0.0; k];
    for t in 0..n_samples {
        // Forward substitution L z = (x_t - mean)
        for i in 0..k {
            let mut s = x[[i, t]] - mean[i];
            for j in 0..i {
                s -= l[[i, j]] * z[j];
            }
            let zi = s / l[[i, i]];
            z[i] = zi;
            out[t] += (-0.5 * zi) * zi;
        }
        if !out[t].total().is_finite() {
            out[t] = cholesky_logpdf_column_fallback(x, t, mean, l, const_term);
        }
    }
    out
}

/// Rescaled fallback for `cholesky_logpdf_parts` when forward substitution overflows
/// (e.g., cross-scale evaluation `eval ~ 1e200` against `fit ~ 1e-200`), returning
/// `-inf` for finite/infinite off-scale vectors instead of `inf - inf = NaN`.
fn cholesky_logpdf_column_fallback(
    x: &ArrayView2<f64>,
    t: usize,
    mean: &[f64],
    l: &Array2<f64>,
    const_term: f64,
) -> CompensatedSum {
    let k = x.nrows();
    if !const_term.is_finite() || l.iter().any(|v| !v.is_finite()) {
        return CompensatedSum::from(f64::NAN);
    }
    let mut has_inf = false;
    let mut max_half = 0.0_f64;
    for i in 0..k {
        let xi = x[[i, t]];
        let mi = mean[i];
        if xi.is_nan() || mi.is_nan() {
            return CompensatedSum::from(f64::NAN);
        }
        if !xi.is_finite() || !mi.is_finite() {
            has_inf = true;
            continue;
        }
        let half_d = 0.5 * xi - 0.5 * mi;
        max_half = max_half.max(half_d.abs());
    }
    if has_inf {
        // At least one finite-mean coordinate is infinitely far under nonsingular L.
        return CompensatedSum::from(f64::NEG_INFINITY);
    }
    if max_half == 0.0 {
        return CompensatedSum::from(const_term);
    }
    // Work in half-differences scaled by an exact power of two so neither
    // `x - mean` nor `z_i^2` can overflow or underflow prematurely.
    let scale = binary_unit(max_half);
    let mut z = vec![0.0; k];
    let mut z_max = 0.0_f64;
    for i in 0..k {
        let raw_d = x[[i, t]] - mean[i];
        let half_d = if raw_d.is_finite() {
            0.5 * raw_d
        } else {
            0.5 * x[[i, t]] - 0.5 * mean[i]
        };
        let mut s = half_d / scale;
        for j in 0..i {
            s -= l[[i, j]] * z[j];
        }
        let zi = s / l[[i, i]];
        if !zi.is_finite() {
            return CompensatedSum::from(f64::NEG_INFINITY);
        }
        z[i] = zi;
        z_max = z_max.max(zi.abs());
    }
    if z_max == 0.0 {
        return CompensatedSum::from(const_term);
    }
    let z_norm = z_max
        * z.iter()
            .map(|&v| {
                let r = v / z_max;
                r * r
            })
            .sum::<f64>()
            .sqrt();
    // True ||L^-1 (x - mean)|| = 2 * scale * z_norm, so -0.5 ||.||^2 = -2 * (scale * z_norm)^2.
    let half_norm = scale * z_norm;
    if !half_norm.is_finite() {
        return CompensatedSum::from(f64::NEG_INFINITY);
    }
    let quad = (-2.0 * half_norm) * half_norm;
    if !quad.is_finite() {
        return CompensatedSum::from(f64::NEG_INFINITY);
    }
    let mut out = CompensatedSum::from(const_term);
    out += quad;
    out
}

pub(crate) fn finite_symmetric(a: &ArrayView2<f64>) -> bool {
    let n = a.nrows();
    a.ncols() == n && a.iter().all(|v| v.is_finite()) && (0..n).all(|i| {
        (0..i).all(|j| {
            let scale = a[[i, i]].abs().sqrt() * a[[j, j]].abs().sqrt();
            (a[[i, j]] - a[[j, i]]).abs() <= 1e-10 * scale
        })
    })
}

/// Complex LU with partial pivoting returning `(sign_unit_complex, log_abs_det)`.
pub fn complex_slogdet(a: &ArrayView2<Complex64>) -> (Complex64, f64) {
    let n = a.nrows();
    assert_eq!(n, a.ncols(), "Determinant requires a square matrix");
    if a.iter().any(|z| z.re.is_nan() || z.im.is_nan()) {
        return (Complex64::new(f64::NAN, f64::NAN), f64::NAN);
    }
    let size = |z: Complex64| {
        if z.re.is_nan() || z.im.is_nan() {
            f64::NAN
        } else {
            z.re.abs().max(z.im.abs())
        }
    };
    let mut lu = a.to_owned();
    let mut sign = Complex64::new(1.0, 0.0);
    for k in 0..n {
        let mut max_row = k;
        let mut max_val = lu[[k, k]].norm();
        for i in (k + 1)..n {
            let v = lu[[i, k]].norm();
            if v > max_val {
                max_val = v;
                max_row = i;
            }
        }
        if max_row != k {
            sign = -sign;
            for j in 0..n {
                let tmp = lu[[k, j]];
                lu[[k, j]] = lu[[max_row, j]];
                lu[[max_row, j]] = tmp;
            }
        }
        let pivot = lu[[k, k]];
        let scale = size(pivot);
        if scale.is_nan() {
            return (Complex64::new(f64::NAN, f64::NAN), f64::NAN);
        }
        if scale == 0.0 {
            return (Complex64::new(0.0, 0.0), f64::NEG_INFINITY);
        }
        for i in (k + 1)..n {
            // Dividing by the unscaled complex pivot would square its
            // norm and may underflow or overflow for a well-conditioned LU.
            let factor = (lu[[i, k]] / scale) / (pivot / scale);
            lu[[i, k]] = factor;
            for j in (k + 1)..n {
                let lkj = lu[[k, j]];
                lu[[i, j]] -= factor * lkj;
            }
        }
    }
    let mut logdet = CompensatedSum::default();
    for i in 0..n {
        let d = lu[[i, i]];
        let scale = size(d);
        let unit = d / scale;
        let norm = unit.norm();
        sign *= unit / norm;
        logdet += scale.ln();
        logdet += norm.ln();
    }
    (sign, logdet.total())
}

/// Composite Simpson's rule matching `scipy.integrate.simpson(y, x=x)` for uniformly spaced x.
pub fn simpson_uniform(y: &[f64], dx: f64) -> f64 {
    let n = y.len();
    if n < 2 {
        return 0.0;
    }
    if n == 2 {
        return 0.5 * dx * (y[0] + y[1]);
    }
    let simpson_odd = |slice: &[f64]| -> f64 {
        let m = slice.len();
        let mut s = slice[0] + slice[m - 1];
        for i in 1..(m - 1) {
            s += if i % 2 == 1 {
                4.0 * slice[i]
            } else {
                2.0 * slice[i]
            };
        }
        s * dx / 3.0
    };

    if n % 2 == 1 {
        simpson_odd(y)
    } else {
        // Matches scipy.integrate.simpson (>= 1.12): composite Simpson on 0..n-1
        // plus Cartwright's parabolic correction for the last interval.
        simpson_odd(&y[..(n - 1)])
            + (dx / 12.0) * (-y[n - 3] + 8.0 * y[n - 2] + 5.0 * y[n - 1])
    }
}

/// C(n, k), saturating when the exact coefficient exceeds u128.
/// Callers compare this count with a usize sampling budget.
pub fn binom(n: usize, k: usize) -> u128 {
    if k > n {
        return 0;
    }
    let mut res = 1u128;
    for i in 0..k.min(n - k) {
        let factor = (n - i) as u128;
        let divisor = (i + 1) as u128;
        res = match res.checked_mul(factor) {
            Some(product) => product / divisor,
            None => {
                // Both the remainder and the factor fit in usize.
                (res / divisor)
                    .saturating_mul(factor)
                    .saturating_add((res % divisor) * factor / divisor)
            }
        };
        if res == u128::MAX {
            break;
        }
    }
    res
}

pub(crate) fn check_indices(n: usize, groups: &[&[usize]]) -> Result<(), String> {
    if groups.iter().any(|g| g.iter().any(|&i| i >= n)) {
        return Err(format!("Variable indices must lie in 0..{n}"));
    }
    Ok(())
}

/// A full set of groups must fit in the address space, including its indices.
/// Sampled algorithms that don't materialize this collection need no such check.
pub(crate) fn check_subset_size(n: usize, k: Option<usize>) -> Result<(), String> {
    let count = match k {
        Some(k) => binom(n, k),
        None if n < u128::BITS as usize => 1_u128 << n,
        None => u128::MAX,
    };
    let indices = k.unwrap_or(n / 2) as u128;
    let bytes = size_of::<Vec<usize>>() as u128 + indices * size_of::<usize>() as u128;
    if count > isize::MAX as u128 / bytes {
        return Err("The requested set of subsets is too large to enumerate".into());
    }
    Ok(())
}

/// Generate all k-combinations of `items` in lexicographical order.
pub fn combinations<T: Copy>(items: &[T], k: usize) -> Vec<Vec<T>> {
    if k > items.len() {
        return Vec::new();
    }
    if k == items.len() {
        return vec![items.to_vec()];
    }
    let mut result = Vec::new();
    let mut current = Vec::with_capacity(k);
    fn backtrack<T: Copy>(
        items: &[T],
        k: usize,
        start: usize,
        current: &mut Vec<T>,
        result: &mut Vec<Vec<T>>,
    ) {
        if current.len() == k {
            result.push(current.clone());
            return;
        }
        let needed = k - current.len();
        if items.len() - start < needed {
            return;
        }
        for i in start..=(items.len() - needed) {
            current.push(items[i]);
            backtrack(items, k, i + 1, current, result);
            current.pop();
        }
    }
    backtrack(items, k, 0, &mut current, &mut result);
    result
}

fn sampled_positions(
    n: usize,
    order: usize,
    budget: usize,
    rng: &mut rand_chacha::ChaCha8Rng,
) -> Vec<Vec<usize>> {
    use rand::seq::SliceRandom;
    let mut seen = rustc_hash::FxHashSet::default();
    for _ in 0..budget {
        let mut pool = (0..n).collect::<Vec<_>>();
        pool.shuffle(rng);
        pool.truncate(order);
        pool.sort_unstable();
        seen.insert(pool);
    }
    seen.into_iter().collect()
}

/// Preserve the order of the selected coordinates even when estimating TSE
/// from a sample. An autoregressive density depends on coordinate order.
pub(crate) fn tse_subsets(
    ids: &[usize],
    order: usize,
    budget: usize,
    rng: &mut rand_chacha::ChaCha8Rng,
) -> Vec<Vec<usize>> {
    if binom(ids.len(), order) <= budget as u128 {
        return combinations(ids, order);
    }
    let mut subsets = sampled_positions(ids.len(), order, budget, rng);
    for group in &mut subsets {
        for pos in group {
            *pos = ids[*pos];
        }
    }
    subsets
}

/// Sample a set of order-alpha sources. A given seed and order must
/// select the same groups for both sides of any spectrum difference.
pub(crate) fn alpha_subsets(
    n: usize,
    alpha: usize,
    num_samples: Option<usize>,
    seed: u64,
) -> Vec<Vec<usize>> {
    use rand::SeedableRng;
    match num_samples {
        None => combinations(&(0..n).collect::<Vec<_>>(), alpha),
        Some(ns) if binom(n, alpha) <= ns as u128 => {
            combinations(&(0..n).collect::<Vec<_>>(), alpha)
        }
        Some(ns) => {
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
            sampled_positions(n, alpha, ns, &mut rng)
        }
    }
}

/// Generate all nonempty subsets of `items` ordered by size 1..=len.
pub fn powerset_nonempty<T: Copy>(items: &[T]) -> Vec<Vec<T>> {
    let mut res = Vec::new();
    for k in 1..=items.len() {
        res.extend(combinations(items, k));
    }
    res
}

/// PID treats the whole target as a single event. Its proper subsets are
/// never used. Keeping them out also avoids fitting unrelated singular laws.
pub(crate) fn pid_subsets(inputs: usize, targets: usize) -> Vec<Vec<usize>> {
    let mut groups = powerset_nonempty(&(0..inputs).collect::<Vec<_>>());
    let target: Vec<_> = (inputs..inputs + targets).collect();
    for i in 0..groups.len() {
        let mut joint = groups[i].clone();
        joint.extend_from_slice(&target);
        groups.push(joint);
    }
    groups.push(target);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn product_comparison_keeps_both_binary_significands() {
        let min = f64::from_bits(1);
        assert!(same_product(min, 0.5, min + min, 0.25));
        assert!(!same_product(min, 0.25, min, 0.125));
        assert!(!same_product(min, min, 0.0, min));
        assert!(same_product(f64::MAX, 6.0, f64::MAX / 2.0, 12.0));
        assert!(!same_product(f64::MAX, 6.0, f64::MAX, 5.0));
        assert!(!same_product(
            1.0 - f64::EPSILON,
            1.0 + f64::EPSILON,
            1.0,
            1.0
        ));
        assert!(!same_product(f64::NAN, 0.0, 0.0, 1.0));
    }

    #[test]
    fn binomial_sampling_budgets_do_not_wrap() {
        assert_eq!(binom(130, 65), 95067625827960698145584333020095113100);
        assert_eq!(binom(131, 66), 188694833082770476622296176145946360850);
        assert_eq!(binom(132, 66), u128::MAX);
        assert_eq!(binom(256, 258), 0);
        assert_eq!(binom(256, 255), 256);
        assert!(check_subset_size(128, Some(1)).is_ok());
        assert!(check_subset_size(128, Some(64)).is_err());
        assert!(check_subset_size(128, None).is_err());
        assert!(combinations(&[1, 2, 3], usize::MAX).is_empty());
        assert_eq!(combinations(&[1, 2, 3], 0), vec![Vec::<u8>::new()]);
    }

    #[test]
    fn one_joint_target_never_requires_its_proper_subsets() {
        for n in 2..=4 {
            for d in [1, 3, 70] {
                let groups = pid_subsets(n, d);
                assert_eq!(groups.len(), 2 * ((1 << n) - 1) + 1);
                for g in groups {
                    let labels = g.iter().filter(|&&i| i >= n).count();
                    assert!(labels == 0 || labels == d);
                }
            }
        }
    }

    #[test]
    fn kl_cell_keeps_ratios_and_quadratic_terms() {
        assert_eq!(kl_cell(0.0, 0.25), (0.0, 0.25));
        assert_eq!(kl_cell(0.25, 0.125).0, LOG_2);
        assert_eq!(kl_cell(1.0, f64::from_bits(1)).0, -f64::from_bits(1).ln());
        let x = 2.0_f64.powi(-40);
        let (lr, shifted) = kl_cell((1.0 + x) / 2.0, 0.5);
        assert_eq!(lr, x.ln_1p());
        assert!((shifted / (x * x / 4.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_digamma_known_values() {
        // psi(1) = -gamma = -0.5772156649015329
        assert!((digamma(1.0) + 0.5772156649015329).abs() < 1e-13);
        // psi(2) = 1 - gamma
        assert!((digamma(2.0) - (1.0 - 0.5772156649015329)).abs() < 1e-13);
        // psi(0.5) = -gamma - 2 ln 2
        assert!((digamma(0.5) - (-0.5772156649015329 - 2.0 * LN_2)).abs() < 1e-13);
        // psi(100) ~ 4.600161852738087
        assert!((digamma(100.0) - 4.6001618527380874).abs() < 1e-12);
    }

    #[test]
    fn test_norm_ppf_and_erf() {
        assert!((erf(0.0)).abs() < 1e-15);
        assert!((erf(1.0) - 0.8427007929497149).abs() < 1e-14);
        assert!((norm_ppf(0.5)).abs() < 1e-15);
        assert!((norm_ppf(0.975) - 1.959963984540054).abs() < 1e-12);
        assert!((norm_ppf(0.001) + 3.090232306167813).abs() < 1e-12);
    }

    #[test]
    fn test_linalg_basic() {
        let a = Array2::from_shape_vec((2, 2), vec![4.0, 2.0, 2.0, 3.0]).unwrap();
        let (s, ld) = slogdet(&a.view());
        assert_eq!(s, 1.0);
        assert!((ld - 8.0_f64.ln()).abs() < 1e-13);

        let inv = invert_matrix(&a.view()).unwrap();
        let prod = a.dot(&inv);
        assert!((prod[[0, 0]] - 1.0).abs() < 1e-13);
        assert!((prod[[1, 1]] - 1.0).abs() < 1e-13);
        assert!(prod[[0, 1]].abs() < 1e-13);
    }

    #[test]
    fn test_rankdata_average() {
        let r = rankdata_average(&[3.0, 1.0, 2.0, 1.0]);
        assert_eq!(r, vec![4.0, 1.5, 3.0, 1.5]);
    }

    #[test]
    fn test_exact_sum_preserves_tiny_terms_across_cancellation() {
        let s = 2.0_f64.powi(-43);
        let tiny = CompensatedSum::from(s).quotient(CompensatedSum::from(18.0));
        let mut exact = ExactSum::default();
        exact.add(CompensatedSum::from(1.0 + s));
        exact.add(-tiny);
        exact.add(CompensatedSum::from(-1.0));
        let got = exact.to_compensated();
        let expected = CompensatedSum::from(s).subtract(tiny);
        let diff = got.subtract(expected).total().abs();
        assert!(diff < 1e-30 * s, "diff={diff:e}");
    }
}
