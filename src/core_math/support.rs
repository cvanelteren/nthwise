//! Gaussian densities on a positive-rank affine support.
use super::{
    CompensatedSum, LN_TWO_PI, binary_unit, covariance_rank, moments::Form, scale_pow_two,
};
use ndarray::{Array2, ArrayView2};
use num_rational::BigRational;
use num_traits::Zero;

// Ignore reconstruction noise in rounded linear combinations. This is
// a tolerance on observed standard deviations, before taking squares.
pub(crate) const SAMPLE_RESOLUTION: f64 = 16.0 * f64::EPSILON;

/// A pivoted LDLᵀ factorization of the covariance in binary units.
/// Eigenvalues of the correlation matrix identify well-resolved directions.
/// For borderline pivots, check the candidate principal submatrix directly.
/// Reconstructing the support from its eigenvectors can introduce tiny
/// angles between exactly dependent coordinates. A change of physical
/// units can then magnify the spurious directions without bound.
pub(crate) struct Support<'a> {
    cov: Option<ArrayView2<'a, f64>>,
    scales: Vec<f64>,
    pivots: Vec<usize>,
    variances: Vec<CompensatedSum>,
    lower: Array2<CompensatedSum>,
    residual: Vec<f64>,
    constant: Vec<bool>,
}

impl<'a> Support<'a> {
    pub(crate) fn new(cov: &ArrayView2<'a, f64>) -> Result<Self, String> {
        Self::with_prefix(cov, 0)
    }

    /// Keep a known independent conditioning block first.
    pub(crate) fn with_prefix(cov: &ArrayView2<'a, f64>, prefix: usize) -> Result<Self, String> {
        let rank = covariance_rank(cov)?;
        let n = cov.nrows();
        let constant: Vec<_> = cov.diag().iter().map(|&v| v == 0.0).collect();
        let scales: Vec<_> = cov
            .diag()
            .iter()
            .map(|&v| if v > 0.0 { binary_unit(v.sqrt()) } else { 1.0 })
            .collect();
        let scaled = |i: usize, j: usize| {
            let (a, b) = (scales[i], scales[j]);
            CompensatedSum::from(cov[[i, j]] / a.min(b) / a.max(b))
        };
        let mut diag: Vec<_> = (0..n).map(|i| scaled(i, i)).collect();
        let original: Vec<_> = diag.iter().map(|d| d.total()).collect();
        let mut lower = Array2::<CompensatedSum>::default((n, n));
        let mut variances = Vec::with_capacity(rank);
        let mut pivots = Vec::with_capacity(rank);
        let mut selected = constant.clone();
        for col in 0..n {
            // Pivot on the largest unexplained fraction of variance.
            // A conservative eigenvalue threshold alone can discard a
            // real direction when an unrelated channel is appended.
            let fraction = |i: usize| diag[i].total() / original[i];
            let pivot = if col < prefix {
                if diag[col].total() <= 0.0 {
                    return Err("Dependent conditioning basis".into());
                }
                col
            } else {
                let mut candidates: Vec<_> = (0..n)
                    .filter(|&i| !selected[i] && fraction(i) > super::COV_ROUNDING)
                    .collect();
                candidates
                    .sort_unstable_by(|&i, &j| fraction(j).total_cmp(&fraction(i)).then(j.cmp(&i)));
                let Some(i) = candidates.into_iter().find(|&i| {
                    if col < rank && fraction(i) > super::safe_volume(n) {
                        return true;
                    }
                    let mut trial = pivots.clone();
                    trial.push(i);
                    super::covariance_cholesky(&super::submatrix(cov, &trial).view()).is_ok()
                }) else {
                    break;
                };
                i
            };
            selected[pivot] = true;
            let variance = diag[pivot];
            diag[pivot] = CompensatedSum::default();
            lower[[pivot, col]] = 1.0.into();
            for i in 0..n {
                if selected[i] {
                    continue;
                }
                let mut cross = scaled(i, pivot);
                for k in 0..col {
                    cross += -lower[[i, k]].times(lower[[pivot, k]]).times(variances[k]);
                }
                let b = cross.quotient(variance);
                lower[[i, col]] = b;
                diag[i] += -b.times(cross);
            }
            variances.push(variance);
            pivots.push(pivot);
        }
        let lower = lower.slice_move(ndarray::s![.., ..pivots.len()]);
        let residual = diag.into_iter().map(|d| d.total().abs().sqrt()).collect();
        Ok(Self {
            cov: Some(*cov),
            scales,
            pivots,
            variances,
            lower,
            residual,
            constant,
        })
    }

    pub(crate) fn basis(&self) -> &[usize] {
        &self.pivots
    }

    /// Project the centered sample rows directly. Squaring a small
    /// innovation can lose it entirely when a Gram matrix is formed.
    /// Each row is already expressed in its own binary unit. Use two
    /// projection passes to keep small directions orthogonal.
    pub(crate) fn observed(
        centered: &Array2<CompensatedSum>,
        units: &[f64],
        ids: &[usize],
        prefix: usize,
    ) -> Result<Self, String> {
        Self::observed_with_evidence(centered, units, ids, prefix, &[])
    }

    pub(crate) fn observed_with_evidence(
        centered: &Array2<CompensatedSum>,
        units: &[f64],
        ids: &[usize],
        prefix: usize,
        related: &[bool],
    ) -> Result<Self, String> {
        Self::project(centered, units, ids, prefix, related, SAMPLE_RESOLUTION)
    }

    /// Full-dimensional estimators must make the rank decision before
    /// choosing a particular variable order for a triangular solve.
    /// Enforcing the cutoff a second time in a different order can
    /// change the decision for the same set of measured channels.
    pub(crate) fn observed_factors(
        centered: &Array2<CompensatedSum>,
        units: &[f64],
        ids: &[usize],
    ) -> Result<super::CovarianceFactors, String> {
        let n = ids.len();
        if n >= centered.ncols() {
            return Err("Singular Gaussian sample".into());
        }
        let support = Self::observed(centered, units, ids, 0)?;
        if support.pivots.len() != n {
            return Err("Singular Gaussian sample".into());
        }
        if support.pivots.iter().copied().eq(0..n) {
            return Ok(support.into_factors());
        }
        Self::project(centered, units, ids, n, &[], 0.0).map(Self::into_factors)
    }

    fn project(
        centered: &Array2<CompensatedSum>,
        units: &[f64],
        ids: &[usize],
        prefix: usize,
        related: &[bool],
        resolution: f64,
    ) -> Result<Self, String> {
        let n = ids.len();
        let m = centered.ncols();
        if prefix >= m {
            return Err("Singular Gaussian sample".into());
        }
        let scales: Vec<_> = ids.iter().map(|&i| units[i]).collect();
        let mut rows = centered.select(ndarray::Axis(0), ids);
        let dot = |a: &Array2<CompensatedSum>, i: usize, j: usize| {
            let mut s = CompensatedSum::default();
            for (&x, &y) in a.row(i).iter().zip(a.row(j)) {
                s += x.times(y);
            }
            s.divided(m as f64)
        };
        let mut diag: Vec<_> = (0..n).map(|i| dot(&rows, i, i)).collect();
        let original = diag.clone();
        let constant: Vec<_> = original.iter().map(|v| v.total() == 0.0).collect();
        // The first step has equal unexplained fractions. Prefer the
        // direction most separated from the others. The sum of squared
        // sines depends on the angles, not the physical units. Keep the
        // low parts to separate the endpoints of a nearly parallel chain.
        let mut separation = vec![CompensatedSum::default(); n];
        if prefix == 0 && n > 2 {
            for i in 0..n {
                if constant[i] {
                    continue;
                }
                for j in 0..i {
                    if constant[j] {
                        continue;
                    }
                    let c = dot(&rows, i, j);
                    let norm = original[i].times(original[j]);
                    let distance = norm.subtract(c.times(c)).quotient(norm);
                    separation[i] += distance;
                    separation[j] += distance;
                }
            }
        }
        let mut lower = Array2::default((n, n));
        let mut pivots = Vec::new();
        let mut variances = Vec::new();
        let mut selected = constant.clone();
        for col in 0..n.min(m - 1) {
            let fraction = |i: usize| diag[i].total() / original[i].total();
            let eligible = |i: usize| !selected[i] && fraction(i) > resolution.powi(2);
            let p = if col < prefix {
                if !eligible(col) {
                    return Err("Singular Gaussian sample".into());
                }
                col
            } else {
                let best = |i: &usize, j: &usize| {
                    let compare = |a: CompensatedSum, b| {
                        a.subtract(b)
                            .total()
                            .partial_cmp(&0.0)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    };
                    compare(diag[*i].times(original[*j]), diag[*j].times(original[*i]))
                        .then_with(|| compare(separation[*i], separation[*j]))
                        .then_with(|| compare(original[*i], original[*j]))
                        .then_with(|| scales[*i].total_cmp(&scales[*j]))
                };
                let Some(i) = (0..n).filter(|&i| eligible(i)).max_by(best) else {
                    break;
                };
                // If two candidates differ by less than the angular
                // resolution, prefer one backed by an exact relation
                // over a rounded copy of it.
                if related.is_empty() || related[i] {
                    i
                } else {
                    let near = fraction(i).sqrt() - SAMPLE_RESOLUTION;
                    (0..n)
                        .filter(|&k| related[k] && eligible(k) && fraction(k).sqrt() >= near)
                        .max_by(best)
                        .unwrap_or(i)
                }
            };
            let variance = diag[p];
            selected[p] = true;
            diag[p] = CompensatedSum::default();
            lower[[p, col]] = CompensatedSum::from(1.);
            for i in 0..n {
                if selected[i] {
                    continue;
                }
                for _ in 0..2 {
                    let coef = dot(&rows, i, p).quotient(variance);
                    lower[[i, col]] += coef;
                    for t in 0..m {
                        let term = coef.times(rows[[p, t]]);
                        rows[[i, t]] += -term;
                    }
                }
                diag[i] = dot(&rows, i, i);
            }
            pivots.push(p);
            variances.push(variance);
        }
        Ok(Self {
            cov: None,
            scales,
            lower: lower.slice_move(ndarray::s![.., ..pivots.len()]),
            pivots,
            variances,
            residual: diag.iter().map(|d| d.total().sqrt()).collect(),
            constant,
        })
    }

    /// Export the unpivoted regression coefficients and innovations.
    pub(crate) fn into_factors(mut self) -> super::CovarianceFactors {
        debug_assert!(self.pivots.iter().copied().eq(0..self.scales.len()));
        for (i, v) in self.variances.into_iter().enumerate() {
            self.lower[[i, i]] = v;
        }
        super::CovarianceFactors {
            units: self.scales,
            work: self.lower,
        }
    }

    /// A small innovation or very unequal physical units can amplify
    /// the area swept out by nearly parallel rows. Request an exact
    /// calculation when those scales differ by more than 20 bits.
    pub(crate) fn sensitive_volume(&self, units: Option<&[f64]>) -> bool {
        let level = |i: usize| self.scales[i].log2() + units.map_or(0.0, |u| u[i].log2());
        let high = (0..self.scales.len())
            .filter(|&i| !self.constant[i])
            .map(level)
            .fold(f64::NEG_INFINITY, f64::max);
        self.pivots
            .iter()
            .zip(&self.variances)
            .any(|(&i, v)| high - (level(i) + 0.5 * v.total().log2()) > 20.0)
    }

    /// Log of the volume factor from independent coordinates to the
    /// marginal support, excluding any external units of the basis.
    pub(crate) fn log_embedding(&self, units: Option<&[f64]>) -> f64 {
        let basis = self
            .pivots
            .iter()
            .zip(&self.variances)
            .map(|(&i, v)| self.scales[i].ln() + 0.5 * v.total().ln())
            .sum::<f64>();
        0.5 * self.log_pdet(units) - basis
    }

    pub(super) fn logpdf(
        &self,
        x: &ArrayView2<f64>,
        mean: &[f64],
        units: Option<&[f64]>,
    ) -> Vec<f64> {
        let base = -0.5 * (self.pivots.len() as f64 * LN_TWO_PI + self.log_pdet(units));
        self.half_distances(x, mean)
            .into_iter()
            .map(|d| d.map_or(f64::NEG_INFINITY, |v| base - v))
            .collect()
    }

    /// The Mahalanobis norm uses independent coordinates only. All other
    /// observations must satisfy the same linear equations as the model.
    /// None denotes an observation off the support. A valid observation
    /// can have a squared distance larger than the largest finite f64.
    pub(crate) fn half_distances(&self, x: &ArrayView2<f64>, mean: &[f64]) -> Vec<Option<f64>> {
        let n = x.nrows();
        let rank = self.pivots.len();
        let roots: Vec<_> = self.variances.iter().map(|d| d.total().sqrt()).collect();
        let mut innovations = vec![CompensatedSum::default(); rank];
        let mut selected = vec![false; n];
        for &i in &self.pivots {
            selected[i] = true;
        }
        let mut out = Vec::with_capacity(x.ncols());
        for sample in x.columns() {
            // Keep the entire vector in common binary units until
            // after the support test, with room for squaring residuals.
            let exp = |v: f64| (v.abs().to_bits() >> 52) as i32;
            let shift = (0..n)
                .map(|i| exp(sample[i]).max(exp(mean[i])) - exp(self.scales[i]) - 460)
                .fold(0, i32::max);
            let one = scale_pow_two(1., -shift);
            let centered = |i: usize| {
                let v = if shift == 0 {
                    (sample[i] - mean[i]) / self.scales[i]
                } else {
                    let k = 1023 - exp(self.scales[i]) - shift;
                    scale_pow_two(sample[i], k) - scale_pow_two(mean[i], k)
                };
                CompensatedSum::from(v)
            };
            let mut maha = CompensatedSum::default();
            for (j, &i) in self.pivots.iter().enumerate() {
                let mut d = centered(i);
                for (h, &prev) in innovations[..j].iter().enumerate() {
                    d += -self.lower[[i, h]].times(prev);
                }
                innovations[j] = d;
                maha += (d.total() / roots[j]).powi(2);
            }
            let outside = (0..n).any(|i| {
                if selected[i] {
                    return false;
                }
                if self.constant[i] {
                    return sample[i] != mean[i];
                }
                let mut d = centered(i);
                let mut size = d.total().abs();
                for (j, &u) in innovations.iter().enumerate() {
                    let term = self.lower[[i, j]].times(u);
                    d += -term;
                    size += term.total().abs();
                }
                // Compare reconstruction error with the size of the
                // linear combination and its unresolved standard deviation.
                let roundoff = 32.0 * f64::EPSILON * n as f64 * (one + size);
                let uncertainty = self.residual[i] * (one + maha.total().sqrt());
                d.total().abs() > roundoff + uncertainty
            });
            out.push((!outside).then(|| scale_pow_two(0.5 * maha.total(), 2 * shift)));
        }
        out
    }

    /// Did an ambiguous small angle exist in the original covariance?
    /// A rounded cross moment can rotate two proportional channels by
    /// one ulp in the projection. Check their Schur complement against
    /// the already selected rows exactly, before changing physical units.
    fn has_small_direction(cov: &ArrayView2<f64>, given: &[usize], i: usize, norm: f64) -> bool {
        let Ok(form) = Form::new(cov, given.to_vec(), 0) else {
            return false;
        };
        let row: Vec<_> = cov
            .row(i)
            .iter()
            .map(|&v| BigRational::from_float(v).expect("finite covariance"))
            .collect();
        let delta = &row[i] - form.distance(&row);
        // An actual angle must also explain the conditional variance
        // in the original coordinates. The stored binary unit lies
        // between one half and one times the marginal standard deviation.
        if delta <= BigRational::zero() {
            return false;
        }
        let length2 = &row[i] * BigRational::from_float(norm * norm).unwrap();
        delta <= &length2 * BigRational::from_integer(2.into())
            && delta * BigRational::from_integer(8.into()) >= length2
    }

    /// Reorder the support directions by their length in physical units.
    /// The rows of L have inner product uᵀ D v in the LDLᵀ factorization.
    /// Deferring the square roots until *after* orthogonalization keeps
    /// small angles between large coordinates, even below one binary64 ulp.
    fn support_factor(&self, units: Option<&[f64]>) -> (Array2<f64>, f64) {
        let rank = self.pivots.len();
        let n = self.scales.len();
        let mut rows = self.lower.clone();
        let mut order: Vec<_> = (0..n).collect();
        // Keep powers of two separately. Their product, or the physical
        // standard deviation of a subnormal row, may not fit in f64.
        if let Some(units) = units {
            for (i, &unit) in units.iter().enumerate() {
                let mantissa = unit / binary_unit(unit);
                if mantissa != 1.0 {
                    for v in rows.row_mut(i) {
                        *v = v.times(CompensatedSum::from(mantissa));
                    }
                }
            }
        }
        let exponent = |x: f64| (x.to_bits() >> 52) as i32 - 1023;
        let mut scales: Vec<_> = self
            .scales
            .iter()
            .enumerate()
            .map(|(i, &s)| exponent(s) + units.map_or(0, |u| exponent(u[i])))
            .collect();
        let mut a = Array2::zeros((n, rank));
        let dot = |m: &Array2<CompensatedSum>, i: usize, j: usize| {
            let mut s = CompensatedSum::default();
            for (k, &variance) in self.variances.iter().enumerate() {
                s += m[[i, k]].times(m[[j, k]]).times(variance);
            }
            s
        };
        // A cross moment rounded by one ulp can create a spurious angle
        // of order eps / sqrt(D[k]) when the other channel has a small
        // innovation. In that range verify the original Schur complement.
        let rounding = 16.0 * n as f64 * f64::EPSILON;
        let smallest = self
            .variances
            .iter()
            .map(|d| d.total().sqrt())
            .fold(1., f64::min);
        // A supplied matrix provides independent evidence for a tiny
        // angle. Fitted exact dependencies are handled from observations
        // before this fallback for numerically dependent measurements.
        let noise = if self.cov.is_none() {
            SAMPLE_RESOLUTION
        } else {
            (rounding / smallest).min(0.25 * smallest)
        };
        let tol = rounding * rounding;
        let mut log_scale = 0.0;
        for j in 0..rank {
            let mut pivot = j;
            let mut largest = f64::NEG_INFINITY;
            for i in j..n {
                let norm = dot(&rows, i, i).total().sqrt();
                if norm <= tol
                    || (norm <= noise
                        && !self.cov.as_ref().is_some_and(|c| {
                            Self::has_small_direction(c, &order[..j], order[i], norm)
                        }))
                {
                    rows.row_mut(i).fill(CompensatedSum::default());
                    continue;
                }
                let length = scales[i] as f64 + norm.log2();
                if length > largest {
                    pivot = i;
                    largest = length;
                }
            }
            if pivot != j {
                for k in 0..rank {
                    rows.swap((j, k), (pivot, k));
                    a.swap((j, k), (pivot, k));
                }
                scales.swap(j, pivot);
                order.swap(j, pivot);
            }
            let variance = dot(&rows, j, j);
            let root = variance.total().sqrt();
            // The column maximum is at the pivot. Scale every column
            // independently to keep the final QR in range.
            a[[j, j]] = 1.0;
            log_scale += scales[j] as f64 * std::f64::consts::LN_2 + root.ln();
            for i in j + 1..n {
                let b = dot(&rows, i, j).quotient(variance);
                for k in 0..rank {
                    let projection = b.times(rows[[j, k]]);
                    rows[[i, k]] += -projection;
                }
                a[[i, j]] = scale_pow_two(b.total(), scales[i] - scales[j]);
            }
        }
        (a, log_scale)
    }

    /// If C = A Aᵀ, then pdet(C) = det(Aᵀ A).
    /// Use Givens QR for the volume without squaring the condition number.
    pub(crate) fn log_pdet(&self, units: Option<&[f64]>) -> f64 {
        let (mut a, log_scale) = self.support_factor(units);
        for j in 0..a.ncols() {
            for i in j + 1..a.nrows() {
                let (x, y) = (a[[j, j]], a[[i, j]]);
                if y == 0.0 {
                    continue;
                }
                let r = x.hypot(y);
                let (c, s) = (x / r, y / r);
                a[[j, j]] = r;
                for k in j + 1..a.ncols() {
                    let (u, v) = (a[[j, k]], a[[i, k]]);
                    a[[j, k]] = c * u + s * v;
                    a[[i, k]] = c * v - s * u;
                }
            }
        }
        2.0 * (log_scale + a.diag().iter().map(|d| d.abs().ln()).sum::<f64>())
    }
}
