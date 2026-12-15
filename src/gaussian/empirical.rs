//! Empirical Gaussian laws with nearly dependent channels.
//!
//! Factoring a rounded covariance can create a small angle between a
//! channel and an exact multiple of it. A change of measurement units
//! can then turn the spurious angle into most of the support volume.
//! Keep the low parts from centering through the triangular solve.
use super::{Innovations, LocalGaussian, Scores, submatrix};
use crate::core_math::{
    CompensatedSum, CovarianceFactors, ExactSum, LN_TWO_PI, REFINE_STD_RATIO, SAMPLE_RESOLUTION,
    Support, binary_unit, conservative_covariance_cholesky, covariance_cholesky, eliminate_scaled,
    refine_residuals,
};
use ndarray::{Array2, ArrayView1, ArrayView2, s};
use num_rational::BigRational;
use num_traits::Zero;

pub(crate) struct Sample {
    units: Vec<f64>,
    rescaled: Vec<f64>,
    centered: Array2<CompensatedSum>,
    gram: Array2<CompensatedSum>,
}

/// Original (uncentered) measurements, used only while selecting a
/// support. Calls on an already independent basis need no copy of them.
type Observations<'a, 'd> = (&'a LocalGaussian<'d>, &'a [usize]);

fn innovation_with(
    f: &CovarianceFactors,
    value: CompensatedSum,
    previous: &[CompensatedSum],
    exact: &mut ExactSum,
) -> CompensatedSum {
    match previous.len() {
        0 => value,
        1 => value.subtract(f.work[[1, 0]].times(previous[0])),
        k => {
            exact.clear();
            exact.add(value);
            for (j, &v) in previous.iter().enumerate() {
                exact.add(-f.work[[k, j]].times(v));
            }
            exact.to_compensated()
        }
    }
}

pub(super) fn innovation(
    f: &CovarianceFactors,
    value: CompensatedSum,
    previous: &[CompensatedSum],
) -> CompensatedSum {
    let mut exact = ExactSum::default();
    innovation_with(f, value, previous, &mut exact)
}

impl Sample {
    fn new(data: &ArrayView2<f64>, ids: &[usize], c: &Array2<f64>) -> Result<Self, String> {
        let units: Vec<_> = c
            .diag()
            .iter()
            .map(|&v| if v > 0.0 { binary_unit(v.sqrt()) } else { 1.0 })
            .collect();
        let rescaled = vec![1.0; units.len()];
        let mut centered = Self::centered_rows(data, ids, &units)?;
        let mut gram = Self::moments(&centered);
        if Self::align_copies(data, ids, &mut centered, &gram) {
            gram = Self::moments(&centered);
        }
        Ok(Self {
            units,
            rescaled,
            centered,
            gram,
        })
    }

    /// A rounded change of units can manufacture an axis when a small
    /// residual is magnified by a later pivot exchange. Use the original
    /// measurement if an exact relation singles it out, and only if a
    /// binary multiplier reproduces the other row sample for sample.
    fn align_copies(
        data: &ArrayView2<'_, f64>,
        ids: &[usize],
        centered: &mut Array2<CompensatedSum>,
        gram: &Array2<CompensatedSum>,
    ) -> bool {
        use crate::core_math::moments::{Row, in_relations};
        // A nontrivial exact relation needs at least three distinct
        // directions in addition to the proposed copy.
        if ids.len() < 4 {
            return false;
        }
        let mut related = None;
        let mut changed = false;
        for i in 0..ids.len() {
            let var = gram[[i, i]];
            if !(var.total() > 0.0) {
                continue;
            }
            let mut source: Option<(usize, CompensatedSum)> = None;
            for j in 0..ids.len() {
                if i == j || !(gram[[j, j]].total() > 0.0) {
                    continue;
                }
                let norm = var.times(gram[[j, j]]);
                let cross = gram[[i, j]];
                if norm.subtract(cross.times(cross)).total()
                    > 2.0 * SAMPLE_RESOLUTION.powi(2) * norm.total()
                {
                    continue;
                }
                let slope = cross.quotient(gram[[j, j]]);
                let mut error = CompensatedSum::default();
                for (&v, &u) in centered.row(i).iter().zip(centered.row(j)) {
                    let d = v.subtract(u.times(slope));
                    error += d.times(d);
                }
                // Below the squared error floor of the compensated fit
                // the rows are already proportional at working precision.
                let relative = error.total() / var.total() / data.ncols() as f64;
                if relative <= f64::EPSILON.powi(4)
                    || relative > SAMPLE_RESOLUTION.powi(2)
                    || !rounded_multiple(data.row(ids[j]), data.row(ids[i]))
                {
                    continue;
                }
                let (rows, exact) = related.get_or_insert_with(|| {
                    let rows: Vec<_> = ids.iter().map(|&id| Row::new(data.row(id))).collect();
                    let exact = in_relations(&rows);
                    (rows, exact)
                });
                if exact[i] || !exact[j] {
                    continue;
                }
                if let Some((prev, _)) = source {
                    // Repeating the same direction is not an ambiguity.
                    let a = &rows[prev];
                    let b = &rows[j];
                    let cross = a.covariance(b);
                    if &cross * &cross == a.covariance(a) * b.covariance(b) {
                        continue;
                    }
                    // Several distinct axes fit. Leave the tie to exact_embedding.
                    source = None;
                    break;
                }
                source = Some((j, slope));
            }
            if let Some((j, slope)) = source {
                for col in 0..data.ncols() {
                    centered[[i, col]] = centered[[j, col]].times(slope);
                }
                changed = true;
            }
        }
        changed
    }

    fn centered_rows(
        data: &ArrayView2<f64>,
        ids: &[usize],
        units: &[f64],
    ) -> Result<Array2<CompensatedSum>, String> {
        let n = ids.len();
        let m = data.ncols();
        let mut centered = Array2::default((n, m));
        for (i, &id) in ids.iter().enumerate() {
            let row = data.row(id);
            if row.iter().any(|v| !v.is_finite()) {
                return Err("Gaussian observations must be finite".into());
            }
            let origin = row[0] / units[i];
            let mut sum = CompensatedSum::default();
            let mut centered_row = centered.row_mut(i);
            for (dest, &v) in centered_row.iter_mut().zip(row) {
                let mut d = CompensatedSum::from(v / units[i]);
                d += -origin;
                sum += d;
                *dest = d;
            }
            let shift = sum.divided(m as f64);
            for v in centered_row.iter_mut() {
                *v = v.subtract(shift);
            }
        }
        Ok(centered)
    }

    fn moments(centered: &Array2<CompensatedSum>) -> Array2<CompensatedSum> {
        let (n, m) = centered.dim();
        let mut gram = Array2::default((n, n));
        for i in 0..n {
            for j in 0..=i {
                let mut sum = CompensatedSum::default();
                for (&a, &b) in centered.row(i).iter().zip(centered.row(j)) {
                    sum += a.times(b);
                }
                let v = sum.divided(m as f64);
                gram[[i, j]] = v;
                gram[[j, i]] = v;
            }
        }
        gram
    }

    pub(crate) fn full(data: &ArrayView2<f64>, cov: &Array2<f64>) -> Result<Self, String> {
        Self::new(data, &(0..data.nrows()).collect::<Vec<_>>(), cov)
    }

    fn sub_sample(&self, ids: &[usize]) -> Self {
        let n = ids.len();
        Self {
            units: ids.iter().map(|&i| self.units[i]).collect(),
            rescaled: ids.iter().map(|&i| self.rescaled[i]).collect(),
            centered: self.centered.select(ndarray::Axis(0), ids),
            gram: Array2::from_shape_fn((n, n), |(i, j)| self.gram[[ids[i], ids[j]]]),
        }
    }

    fn support(&self, order: &[usize], prefix: usize) -> Result<Support<'static>, String> {
        Support::observed_with_scales(&self.centered, &self.units, order, prefix, &self.rescaled)
    }

    fn select(
        &self,
        order: &[usize],
        prefix: usize,
        observations: Option<Observations<'_, '_>>,
    ) -> Result<Support<'static>, String> {
        let support = self.support(order, prefix)?;
        let Some((model, ids)) = observations else {
            return Ok(support);
        };
        // There must be both a rounded dependence and an exact one
        // for the original observations to distinguish the candidates.
        if support.basis().len() + 1 >= order.len() || support.basis().len() < 2 {
            return Ok(support);
        }
        let units = model
            .units
            .as_ref()
            .map(|u| order.iter().map(|&i| u[ids[i]]).collect::<Vec<_>>());
        if !support.sensitive_volume(units.as_deref()) {
            return Ok(support);
        }
        use crate::core_math::moments::{Row, in_relations};
        let rows: Vec<_> = order
            .iter()
            .map(|&i| Row::new(model.data.row(ids[i])))
            .collect();
        let related = in_relations(&rows);
        if related.iter().all(|&b| b) || !related.iter().any(|&b| b) {
            return Ok(support);
        }
        Support::observed_with_evidence_and_scales(
            &self.centered,
            &self.units,
            order,
            prefix,
            &related,
            &self.rescaled,
        )
    }

    fn independent(
        &self,
        given: &[usize],
        block: &[usize],
        observations: Option<Observations<'_, '_>>,
    ) -> Result<Vec<usize>, String> {
        let all = [given, block].concat();
        let support = self.select(&all, given.len(), observations)?;
        Ok(support.basis()[given.len()..]
            .iter()
            .map(|&i| all[i])
            .collect())
    }

    fn reduce(
        &self,
        x: &[usize],
        y: &[usize],
        z: &[usize],
        observations: Option<Observations<'_, '_>>,
    ) -> Result<[Vec<usize>; 3], String> {
        let given = self.independent(&[], z, observations)?;
        Ok([
            self.independent(&given, x, observations)?,
            self.independent(&given, y, observations)?,
            given,
        ])
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        self.factors(&(0..self.units.len()).collect::<Vec<_>>())
            .map(|_| ())
    }

    /// Resolve each marginal before asking whether another group
    /// explains it. A small direction in an otherwise large marginal
    /// must keep its own scale when computing the conditional rank.
    /// The triangular transform has determinant one. Record any binary
    /// change of units separately for the conditional density.
    fn prepare_marginals(&mut self, blocks: &[&[usize]]) -> Result<(), String> {
        let mut changed = false;
        for &block in blocks {
            if block.len() < 2 {
                continue;
            }
            let mut f = self.factors(block)?;
            let mut scale: Vec<_> = (0..block.len())
                .map(|i| binary_unit(f.work[[i, i]].total().sqrt()))
                .collect();
            if scale.iter().all(|&s| s >= REFINE_STD_RATIO) {
                continue;
            }
            // Orthogonalize nearly parallel pairs before non-orthogonal O(1)
            // directions so cancellation happens directly (at full 106-bit
            // precision) rather than through an intermediate non-dyadic
            // linear combination of unrelated channels.
            let mut ordered: Vec<usize> = block.to_vec();
            if block.len() > 2 {
                let sin2 = |u: usize, v: usize| {
                    let guu = self.gram[[u, u]];
                    let gvv = self.gram[[v, v]];
                    let guv = self.gram[[u, v]];
                    let norm = guu.times(gvv);
                    norm.subtract(guv.times(guv)).quotient(norm).total()
                };
                let mut best_pair = (0usize, 1usize, f64::INFINITY);
                for a in 0..block.len() {
                    for b in (a + 1)..block.len() {
                        let d = sin2(block[a], block[b]);
                        if d < best_pair.2 {
                            best_pair = (a, b, d);
                        }
                    }
                }
                if best_pair.2 < 1e-6 {
                    let mut used = vec![false; block.len()];
                    ordered.clear();
                    ordered.push(block[best_pair.0]);
                    ordered.push(block[best_pair.1]);
                    used[best_pair.0] = true;
                    used[best_pair.1] = true;
                    while ordered.len() < block.len() {
                        let mut best_next = (0usize, f64::INFINITY);
                        for (k, &id) in block.iter().enumerate() {
                            if used[k] {
                                continue;
                            }
                            let d = ordered
                                .iter()
                                .map(|&u| sin2(id, u))
                                .fold(f64::INFINITY, f64::min);
                            if d < best_next.1 {
                                best_next = (k, d);
                            }
                        }
                        used[best_next.0] = true;
                        ordered.push(block[best_next.0]);
                    }
                    f = self.ordered_factors(&ordered)?;
                    scale = (0..ordered.len())
                        .map(|i| binary_unit(f.work[[i, i]].total().sqrt()))
                        .collect();
                }
            }
            changed = true;
            let mut residual = vec![CompensatedSum::default(); ordered.len()];
            let mut exact = ExactSum::default();
            for mut col in self.centered.columns_mut() {
                for (i, &id) in ordered.iter().enumerate() {
                    let d = innovation_with(&f, col[id], &residual[..i], &mut exact);
                    residual[i] = d;
                    col[id] = d.divided(scale[i]);
                }
            }
            for (&id, s) in ordered.iter().zip(scale) {
                self.units[id] *= s;
                if s < 1.0 {
                    self.rescaled[id] *= s;
                }
            }
        }
        if changed {
            self.gram = Self::moments(&self.centered);
        }
        Ok(())
    }

    /// Resolve each conditional block against `given` before checking
    /// whether the remaining blocks are jointly independent. `given`
    /// stays unchanged while each resolved block becomes orthogonal to
    /// `given` and keeps its own binary scale.
    fn prepare_conditional(&mut self, given: &[usize], blocks: &[&[usize]]) -> Result<(), String> {
        if given.is_empty() {
            return Ok(());
        }
        let g = given.len();
        let mut changed = false;
        for &block in blocks {
            if block.is_empty() {
                continue;
            }
            let order = [given, block].concat();
            let f = self.ordered_factors(&order)?;
            let scale: Vec<_> = (g..order.len())
                .map(|i| binary_unit(f.work[[i, i]].total().sqrt()))
                .collect();
            changed = true;
            let mut residual = vec![CompensatedSum::default(); order.len()];
            let mut exact = ExactSum::default();
            for mut col in self.centered.columns_mut() {
                for (i, &id) in order.iter().enumerate() {
                    let d = innovation_with(&f, col[id], &residual[..i], &mut exact);
                    residual[i] = d;
                    if i >= g {
                        col[id] = d.divided(scale[i - g]);
                    }
                }
            }
            for (&id, s) in block.iter().zip(scale) {
                self.units[id] *= s;
                if s < 1.0 {
                    self.rescaled[id] *= s;
                }
            }
        }
        if changed {
            self.gram = Self::moments(&self.centered);
        }
        Ok(())
    }

    fn ordered_factors(&self, order: &[usize]) -> Result<CovarianceFactors, String> {
        Support::project_ordered(&self.centered, &self.units, order)
    }

    pub(super) fn factors(&self, order: &[usize]) -> Result<CovarianceFactors, String> {
        let n = order.len();
        let gram = Array2::from_shape_fn((n, n), |(i, j)| self.gram[[order[i], order[j]]]);
        let units = order.iter().map(|&i| self.units[i]).collect();
        // Several moderately small pivots in succession can lose a
        // direction in the Gram solve. Track the squared volume of
        // the normalized rows and project the observations directly
        // if the combined loss can reach the original precision.
        if let Some(f) = eliminate_scaled(gram, units, n).ok().filter(|f| {
            let mut relative = 1.0;
            order.iter().enumerate().all(|(i, &id)| {
                relative *= f.work[[i, i]].total() / self.gram[[id, id]].total();
                relative > 128.0 * f64::EPSILON
            })
        }) {
            return Ok(f);
        }
        Support::observed_factors_with_scales(&self.centered, &self.units, order, &self.rescaled)
    }

    pub(crate) fn information(&self, x: &[usize], y: &[usize], z: &[usize]) -> Result<f64, String> {
        if x.is_empty() || y.is_empty() {
            return Ok(0.0);
        }
        let order = [z, x, y].concat();
        let Ok(full) = self.factors(&order) else {
            let nz = z.len();
            let xy = nz + x.len();
            let mut work = self.sub_sample(&order);
            let z_ids: Vec<_> = (0..nz).collect();
            let x_ids: Vec<_> = (nz..xy).collect();
            let y_ids: Vec<_> = (xy..order.len()).collect();
            let z = work.independent(&[], &z_ids, None)?;
            let x = work.independent(&[], &x_ids, None)?;
            let y = work.independent(&[], &y_ids, None)?;
            work.prepare_marginals(&[&z, &x, &y])?;
            let [x, y, z] = work.reduce(&x, &y, &z, None)?;
            if x.is_empty() || y.is_empty() {
                return Ok(0.0);
            }
            work.prepare_conditional(&z, &[&x, &y])?;
            let order = [&z[..], &x, &y].concat();
            let Ok(full) = work.factors(&order) else {
                return Ok(f64::INFINITY);
            };
            let reduced = work.ordered_factors(&[z.as_slice(), &y].concat())?;
            return Innovations::ratio_against(&full, &reduced, z.len(), x.len(), None);
        };
        let reduced = self.ordered_factors(&[z, y].concat())?;
        Innovations::ratio_against(&full, &reduced, z.len(), x.len(), None)
    }

    pub(crate) fn total_correlation(&self, order: &[usize]) -> Result<f64, String> {
        if order.len() < 2 {
            return Ok(0.0);
        }
        let f = self.factors(order)?;
        let mut total = CompensatedSum::default();
        for (i, &id) in order.iter().enumerate().skip(1) {
            let marginal = self.gram[[id, id]];
            let residual = f.work[[i, i]];
            let explained = marginal.subtract(residual).total();
            total += 0.5 * (explained / residual.total()).ln_1p();
        }
        Ok(total.total())
    }

    /// For the conditional product, keep the same target projection for
    /// both sources and put their residuals in orthogonal subspaces.
    /// The within-source Gram matrices are unchanged and the cross block
    /// contains only the shared projection. The common factor of three
    /// in the sample lengths cancels in the information ratio.
    fn product_information(&self, target: usize, right: usize) -> Result<f64, String> {
        let (n, m) = self.centered.dim();
        let full = self.factors(&(0..n).collect::<Vec<_>>())?;
        let mut rows = Array2::default((n - target, 3 * m));
        let mut residual = vec![CompensatedSum::default(); target];
        for (t, col) in self.centered.columns().into_iter().enumerate() {
            for i in 0..n {
                let mut projection = CompensatedSum::default();
                for (j, &v) in residual[..target.min(i)].iter().enumerate() {
                    projection += full.work[[i, j]].times(v);
                }
                let difference = col[i].subtract(projection);
                if i < target {
                    residual[i] = difference;
                } else {
                    let offset = if i < right { m } else { 2 * m };
                    rows[[i - target, t]] = projection;
                    rows[[i - target, offset + t]] = difference;
                }
            }
        }
        let factors = |start: usize| {
            let ids: Vec<_> = (start - target..n - target).collect();
            Support::observed_factors(&rows, &self.units[target..], &ids)
        };
        Innovations::ratio_against(&factors(target)?, &factors(right)?, 0, right - target, None)
    }

    /// Evaluate a fitted component on any observations. Use its training
    /// center even for samples contributed by another class of a mixture.
    pub(crate) fn logpdf(
        mut self,
        fit: &ArrayView2<f64>,
        eval: &ArrayView2<f64>,
    ) -> Result<Scores, String> {
        let order: Vec<_> = (0..fit.nrows()).collect();
        let f = self.factors(&order)?;
        let mut base = CompensatedSum::default();
        for i in order.iter().copied() {
            base += -f.units[i].ln() - 0.5 * (LN_TWO_PI + f.work[[i, i]].total().ln());
        }
        if fit.as_ptr() != eval.as_ptr()
            || fit.dim() != eval.dim()
            || fit.strides() != eval.strides()
        {
            self.centered = Array2::from_shape_fn(eval.dim(), |(i, t)| {
                let mut d = CompensatedSum::from(eval[[i, t]] / self.units[i]);
                d += -fit[[i, 0]] / self.units[i];
                d += self.centered[[i, 0]];
                d
            });
        }
        let standardized = self.standardized(&order, &f, 0);
        Ok(standardized
            .columns()
            .into_iter()
            .map(|col| {
                let mut score = base;
                for &u in col {
                    if !u.is_finite() {
                        return CompensatedSum::from(f64::NEG_INFINITY);
                    }
                    score += (-0.5 * u) * u;
                }
                score
            })
            .collect())
    }

    pub(super) fn standardized(
        &self,
        order: &[usize],
        f: &CovarianceFactors,
        skip: usize,
    ) -> Array2<f64> {
        Self::solve(&self.centered, order, f, skip)
    }

    fn solve(
        centered: &Array2<CompensatedSum>,
        order: &[usize],
        f: &CovarianceFactors,
        skip: usize,
    ) -> Array2<f64> {
        let mut out = Array2::zeros((order.len() - skip, centered.ncols()));
        let mut residual = vec![CompensatedSum::default(); order.len()];
        let mut exact = ExactSum::default();
        for (t, col) in centered.columns().into_iter().enumerate() {
            for (i, &id) in order.iter().enumerate() {
                let d = innovation_with(f, col[id], &residual[..i], &mut exact);
                residual[i] = d;
                if i >= skip {
                    out[[i - skip, t]] = d.total() / f.work[[i, i]].total().sqrt();
                }
            }
        }
        out
    }
}

/// Use the given covariance for the triangular solve. Only the center
/// comes from the data. A tiny rounding error in a stored centered
/// observation can be substantially amplified by the inverse factor.
pub(super) fn supplied_observations(
    data: &ArrayView2<f64>,
    ids: &[usize],
    f: &CovarianceFactors,
    skip: usize,
) -> Result<Option<Array2<f64>>, String> {
    let centered = Sample::centered_rows(data, ids, &f.units)?;
    if centered.iter().any(|v| !v.total().is_finite()) {
        // The data can lie far outside the scale of a supplied model.
        // Leave those observations to the overflow-aware score path.
        return Ok(None);
    }
    let order: Vec<_> = (0..ids.len()).collect();
    Ok(Some(Sample::solve(&centered, &order, f, skip)))
}

pub(crate) fn needs_refinement(c: &Array2<f64>) -> bool {
    match covariance_cholesky(&c.view()) {
        Ok(l) => refine_residuals(&c.view(), &l),
        Err(_) => true,
    }
}

/// Is there a finite binary64 multiplier that reproduces every
/// observation? A fitted slope can miss it when the origin is far
/// from the data. Rounded multiplication by a fixed magnitude is
/// monotone. Each mismatch rules out half the remaining bit patterns.
fn rounded_multiple(source: ArrayView1<'_, f64>, copy: ArrayView1<'_, f64>) -> bool {
    let pairs = source.iter().zip(copy.iter());
    let Some((&a, &b)) = pairs.clone().find(|&(_, &y)| y != 0.0) else {
        return true;
    };
    let negative = a.is_sign_negative() != b.is_sign_negative();
    if pairs.clone().any(|(&x, &y)| {
        y != 0.0 && (x == 0.0 || (x.is_sign_negative() != y.is_sign_negative()) != negative)
    }) {
        return false;
    }
    let (mut lo, mut hi) = (1, f64::MAX.to_bits());
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let scale = f64::from_bits(mid);
        let mismatch = pairs
            .clone()
            .map(|(&x, &y)| (scale * x.abs(), y.abs()))
            .find(|(actual, expected)| actual != expected);
        match mismatch {
            None => return true,
            Some((v, y)) if v < y => lo = mid + 1,
            Some(_) => hi = mid - 1,
        }
    }
    false
}

impl LocalGaussian<'_> {
    /// Let E be orthogonal innovations of the retained basis B. For
    /// physical fitted rows X = A B, Q = Cov(X,E) = A Cov(B,E).
    /// The squared embedding volume is det(Qᵀ Q) / det(Cov(B))²,
    /// since the change of basis is unit triangular up to permutation.
    /// Use exact cross moments when units can amplify tiny angles.
    fn exact_embedding(&self, x: &[usize], basis: &[usize]) -> Option<f64> {
        use crate::core_math::moments::{Form, Row};
        let rows: Vec<_> = x.iter().map(|&i| Row::new(self.data.row(i))).collect();
        let units: Vec<_> = x
            .iter()
            .map(|&i| BigRational::from_float(self.units.as_ref().map_or(1.0, |u| u[i])))
            .collect::<Option<_>>()?;
        let mut remaining = basis.to_vec();
        let original: Vec<_> = rows.iter().map(|r| r.covariance(r)).collect();
        let mut residual = original.clone();
        let resolution = BigRational::from_float(SAMPLE_RESOLUTION.powi(2))?;
        let limit: Vec<_> = residual.iter().map(|v| v * &resolution).collect();
        let mut resolved = vec![basis.len(); x.len()];
        let mut columns: Vec<Vec<BigRational>> = Vec::with_capacity(basis.len());
        let mut variances = Vec::with_capacity(basis.len());
        for j in 0..basis.len() {
            // Fit the directions with the largest physical spread first.
            let pivot = remaining
                .iter()
                .enumerate()
                .max_by_key(|&(_, &i)| (&residual[i] * &units[i] * &units[i], x[i]))?
                .0;
            let p = remaining.swap_remove(pivot);
            let mut column: Vec<_> = rows.iter().map(|r| r.covariance(&rows[p])).collect();
            for (prev, variance) in columns.iter().zip(&variances) {
                let factor = &prev[p] / variance;
                for (v, u) in column.iter_mut().zip(prev) {
                    *v -= u * &factor;
                }
            }
            let variance = &column[p];
            if variance.is_zero() {
                return None;
            }
            for (i, v) in column.iter().enumerate() {
                residual[i] -= v * v / variance;
                if residual[i] <= limit[i] {
                    resolved[i] = resolved[i].min(j + 1);
                }
            }
            variances.push(variance.clone());
            columns.push(column);
        }
        // Prefer a single measured direction when it already explains
        // a rounded row. Its closest multiple can be a combination of
        // several innovations, so it need not be a prefix of the fit.
        for i in 0..rows.len() {
            if residual[i].is_zero() {
                continue;
            }
            let candidates: Vec<_> = (0..rows.len())
                .filter(|&k| residual[k].is_zero() && !original[k].is_zero())
                .map(|k| {
                    let cross = rows[i].covariance(&rows[k]);
                    let slope = &cross / &original[k];
                    (&original[i] - cross * &slope, k, slope)
                })
                .filter(|v| v.0 <= limit[i])
                .map(|(error, k, slope)| {
                    // Nearly parallel rows can both be within the
                    // tolerance. Prefer a multiple that reproduces
                    // every stored observation in the input precision.
                    let copy = rounded_multiple(self.data.row(x[k]), self.data.row(x[i]));
                    ((!copy, error), k, slope)
                })
                .collect();
            if let Some(best) = candidates.iter().map(|(key, ..)| key).min() {
                // Equal errors can occur on distinct measured axes.
                // Average their fitted projections so input order and
                // repeated copies of one axis cannot break the tie.
                let mut fits: Vec<Vec<BigRational>> = candidates
                    .iter()
                    .filter(|(key, ..)| key == best)
                    .map(|(_, k, slope)| columns.iter().map(|c| &c[*k] * slope).collect())
                    .collect();
                fits.sort_unstable();
                fits.dedup();
                let count = BigRational::from_integer(fits.len().into());
                for (j, column) in columns.iter_mut().enumerate() {
                    column[i] = fits.iter().map(|fit| &fit[j]).sum::<BigRational>() / &count;
                }
                resolved[i] = basis.len();
            }
        }
        // Keep every coefficient of an exact relation. For a rounded
        // copy, stop at the first adequate fit so rounding noise cannot
        // assign it a large loading on a channel with very small units.
        for (j, column) in columns.iter_mut().enumerate() {
            for (i, v) in column.iter_mut().enumerate() {
                if j >= resolved[i] && !residual[i].is_zero() {
                    *v = BigRational::zero();
                } else {
                    *v *= &units[i];
                }
            }
        }
        let gram = Form::from_entries((0..basis.len()).collect(), 0, |i, j| {
            Ok(columns[i].iter().zip(&columns[j]).map(|(a, b)| a * b).sum())
        })
        .ok()?;
        let det: BigRational = variances.iter().product();
        Some(0.5 * super::quadratic::log_ratio(&(gram.determinant() / (&det * &det))))
    }

    pub(super) fn validate(&self, ids: &[usize]) -> Result<(), String> {
        let c = submatrix(&self.cov.view(), ids);
        let check = super::validate_local_model(&c.view());
        if self.fitted
            && check.is_err()
            && Sample::new(&self.data.view(), ids, &c)?.validate().is_ok()
        {
            return Ok(());
        }
        check
    }

    /// Nullity `d = m - rank` and dependent coordinate positions (in `0..active.len()`)
    /// resolved directly from centered sample observations via exact triangular
    /// back-substitution in `CompensatedSum`. Invariant to measurement units and
    /// free of `1 - row_sq` cancellation. Returns `Ok(None)` if full rank or if
    /// the rank / nullspace support is borderline.
    pub(super) fn fitted_nullspace(
        &self,
        active: &[usize],
    ) -> Result<Option<(usize, Vec<usize>)>, String> {
        let m = active.len();
        if m < 2 {
            return Ok(None);
        }
        let sample = Sample::new(
            &self.data.view(),
            active,
            &submatrix(&self.cov.view(), active),
        )?;
        let order: Vec<usize> = (0..m).collect();
        let support = sample.support(&order, 0)?;
        if support.basis().len() >= m {
            return Ok(None);
        }
        let gram_diag: Vec<f64> = (0..m).map(|i| sample.gram[[i, i]].total()).collect();
        Ok(support.nullspace_support(&gram_diag))
    }

    pub(super) fn singular_information(
        &self,
        x: &[usize],
        y: &[usize],
        z: &[usize],
    ) -> Result<Scores, String> {
        let ids = [z, x, y].concat();
        let mut sample = Sample::new(&self.data.view(), &ids, &submatrix(&self.cov.view(), &ids))?;
        let xy = z.len() + x.len();
        let marginal =
            |a, b| sample.independent(&[], &(a..b).collect::<Vec<_>>(), Some((self, &ids)));
        let (z, x, y) = (
            marginal(0, z.len())?,
            marginal(z.len(), xy)?,
            marginal(xy, ids.len())?,
        );
        sample.prepare_marginals(&[&z, &x, &y])?;
        let [x, y, z] = sample.reduce(&x, &y, &z, None)?;
        let mut scores = vec![CompensatedSum::default(); self.data.ncols()];
        if x.is_empty() || y.is_empty() {
            return Ok(scores);
        }
        sample.prepare_conditional(&z, &[&x, &y])?;
        let order = [&z[..], &x, &y].concat();
        let Ok(full) = sample.factors(&order) else {
            return Ok(vec![CompensatedSum::from(f64::INFINITY); self.data.ncols()]);
        };
        let reduced = sample.ordered_factors(&[z.as_slice(), &y].concat())?;
        let obs = sample.standardized(&order, &full, z.len());
        Innovations::ratio_against(&full, &reduced, z.len(), x.len(), Some((&obs, &mut scores)))?;
        Ok(scores)
    }

    /// Explicit covariances define the law themselves. Only an estimated
    /// covariance can recover the precision lost when storing moments.
    pub(super) fn precise_scores(
        &self,
        x: &[usize],
        y: &[usize],
        c: &Array2<f64>,
    ) -> Result<Option<Scores>, String> {
        if c.nrows() < 2 || x.is_empty() {
            return Ok(None);
        }
        let full = if self.fitted {
            conservative_covariance_cholesky(&c.view())
        } else {
            covariance_cholesky(&c.view())
        };
        if full.as_ref().is_ok_and(|l| !refine_residuals(&c.view(), l)) {
            return Ok(None);
        }
        let ny = y.len();
        let ids = [y, x].concat();
        if !self.fitted {
            if full.is_err() || !crate::core_math::finite_symmetric(&c.view()) {
                return Ok(None);
            }
            let f = crate::core_math::eliminate_covariance(&c.view(), ids.len())?;
            return Ok(supplied_observations(&self.data.view(), &ids, &f, ny)?
                .map(|z| Self::density_scores(&z, &f, ny, self.log_units(x))));
        }
        if let Some(model) = full
            .as_ref()
            .err()
            .and_then(|_| self.pooled_measurements(&[x, y]))
        {
            return model.precise_scores(x, y, &submatrix(&model.cov.view(), &ids));
        }
        let mut sample = Sample::new(&self.data.view(), &ids, c)?;
        let mut volume = self.log_units(x);
        let mut order: Vec<_> = (0..ny).collect();
        if full.is_err() {
            order = sample.independent(&[], &order, Some((self, &ids)))?;
        }
        let skip = order.len();
        if full.is_err() {
            let support =
                sample.select(&(ny..ids.len()).collect::<Vec<_>>(), 0, Some((self, &ids)))?;
            let units = self
                .units
                .as_ref()
                .map(|u| x.iter().map(|&i| u[i]).collect::<Vec<_>>());
            if !support.basis().is_empty() && support.basis().len() < x.len() {
                volume = if support.sensitive_volume(units.as_deref()) {
                    self.exact_embedding(x, support.basis())
                } else {
                    None
                }
                .unwrap_or_else(|| support.log_embedding(units.as_deref()));
            }
            order.extend(support.basis().iter().map(|&i| ny + i));
        } else {
            order.extend(ny..ids.len());
        }
        // A point mass, or an additional loss of rank given Y.
        if skip != 0 && full.is_err() {
            sample.prepare_marginals(&[&order[..skip], &order[skip..]])?;
        }
        let factors = sample.factors(&order);
        if order.len() == skip || (full.is_err() && factors.is_err()) {
            return Ok(Some(vec![
                CompensatedSum::from(f64::NEG_INFINITY);
                self.data.ncols()
            ]));
        }
        let f = factors?;
        let z = sample.standardized(&order, &f, skip);
        Ok(Some(Self::density_scores(&z, &f, skip, volume)))
    }

    fn density_scores(z: &Array2<f64>, f: &CovarianceFactors, skip: usize, volume: f64) -> Scores {
        let mut base = CompensatedSum::from(volume);
        for i in skip..f.units.len() {
            base += f.units[i].ln() + 0.5 * (LN_TWO_PI + f.work[[i, i]].total().ln());
        }
        z.columns()
            .into_iter()
            .map(|col| {
                let mut v = base;
                for &u in col {
                    v += (0.5 * u) * u;
                }
                v
            })
            .collect()
    }

    pub(super) fn fitted_innovations(
        &self,
        ids: &[usize],
        c: &Array2<f64>,
        given: usize,
    ) -> Result<Option<Innovations>, String> {
        if !self.fitted || ids.len() < 2 {
            return Ok(None);
        }
        if !conservative_covariance_cholesky(&c.view())
            .is_ok_and(|l| refine_residuals(&c.view(), &l))
        {
            return Ok(None);
        }
        let sample = Sample::new(&self.data.view(), ids, c)?;
        let Ok(factors) = sample.factors(&(0..ids.len()).collect::<Vec<_>>()) else {
            return Ok(None);
        };
        Ok(Some(Innovations {
            factors,
            given,
            sample: Some(sample),
        }))
    }

    /// Compare standardized marginal and joint innovations in the same
    /// binary units. The powers used for normalization cancel exactly.
    pub(super) fn fitted_tc(
        &self,
        ids: &[usize],
        c: &Array2<f64>,
        l: Option<&Array2<f64>>,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.fitted || l.is_some_and(|l| !refine_residuals(&c.view(), l)) {
            return Ok(None);
        }
        let sample = Sample::new(&self.data.view(), ids, c)?;
        let order: Vec<_> = (0..ids.len()).collect();
        let Ok(f) = sample.factors(&order) else {
            return Ok(None);
        };
        let z = sample.standardized(&order, &f, 0);
        let mut scores = vec![CompensatedSum::default(); self.data.ncols()];
        for i in order {
            let var = sample.gram[[i, i]].total();
            let log = 0.5 * (var / f.work[[i, i]].total()).ln();
            for (t, s) in scores.iter_mut().enumerate() {
                let x = sample.centered[[i, t]].total() / var.sqrt();
                let u = z[[i, t]];
                *s += log;
                *s += 0.5 * (x - u) * (x + u);
            }
        }
        Ok(Some(crate::spectra::row(scores)))
    }
}

/// Selected coordinates in one law, shared by every edge of a PID.
pub(crate) struct Decomposition {
    pub(super) cov: Array2<f64>,
    sample: Option<Sample>,
}

impl Decomposition {
    pub(super) fn new(
        ids: &[usize],
        data: Option<&ArrayView2<f64>>,
        cov: Option<&ArrayView2<f64>>,
    ) -> Result<Self, String> {
        if let Some(c) = cov {
            if c.nrows() != c.ncols()
                || data.is_some_and(|d| d.nrows() != c.nrows() || d.ncols() == 0)
            {
                return Err("Supply a square covariance matching the observations".into());
            }
            crate::core_math::check_indices(c.nrows(), &[ids])?;
            return Ok(Self {
                cov: submatrix(c, ids),
                sample: None,
            });
        }
        let d = data.ok_or("Provide data or a square covariance matrix.")?;
        crate::core_math::check_indices(d.nrows(), &[ids])?;
        Self::fit(&super::subrows(d, ids).view())
    }

    fn fit(rows: &ArrayView2<f64>) -> Result<Self, String> {
        let model = LocalGaussian::new(rows, None)?;
        let c = model.cov.view();
        let sample =
            if !conservative_covariance_cholesky(&c).is_ok_and(|l| !refine_residuals(&c, &l)) {
                Some(Sample::full(&model.data.view(), &c.to_owned())?)
            } else {
                None
            };
        Ok(Self {
            cov: model.cov.into_owned(),
            sample,
        })
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.sample.as_ref().is_some_and(|s| s.validate().is_ok()) {
            return Ok(());
        }
        super::validate_local_model(&self.cov.view())
    }

    /// Lagged curves require a nonsingular joint fit. Check that fit
    /// on the aligned observations before computing the information.
    pub(crate) fn lagged_information(
        rows: &ArrayView2<f64>,
        x: &[usize],
        y: &[usize],
    ) -> Result<f64, String> {
        let fit = Self::fit(rows)?;
        fit.validate()?;
        fit.information(x, y, &[])
    }

    pub(super) fn information(&self, x: &[usize], y: &[usize], z: &[usize]) -> Result<f64, String> {
        if let Some(s) = &self.sample {
            s.information(x, y, z)
        } else {
            Ok(super::conditional_mutual_information(
                x,
                y,
                z,
                &self.cov.view(),
            ))
        }
    }

    /// The cross block of the conditional product is C_0Y C_YY^-1 C_Y1.
    /// Keep its low parts until the last solve so the completion does not
    /// lose the residual variance of a nearly deterministic source.
    pub(super) fn product_information(&self, t: usize, right: usize) -> Result<f64, String> {
        let n = self.cov.nrows();
        if let Some(s) = &self.sample {
            return s.product_information(t, right);
        }
        let f = crate::core_math::eliminate_covariance(&self.cov.view(), t)?;
        let mut gram = Array2::from_shape_fn((n - t, n - t), |(i, j)| {
            let (u, v) = (f.units[t + i], f.units[t + j]);
            CompensatedSum::from(self.cov[[t + i, t + j]] / u.min(v) / u.max(v))
        });
        for i in t..right {
            for j in right..n {
                let mut value = CompensatedSum::default();
                for k in 0..t {
                    value += f.work[[i, k]].times(f.work[[j, k]]).times(f.work[[k, k]]);
                }
                gram[[i - t, j - t]] = value;
                gram[[j - t, i - t]] = value;
            }
        }
        let y = gram.slice(s![right - t.., right - t..]).to_owned();
        let full = eliminate_scaled(gram, f.units[t..].to_vec(), n - t)?;
        let reduced = eliminate_scaled(y, f.units[right..].to_vec(), n - right)?;
        Innovations::ratio_against(&full, &reduced, 0, right - t, None)
    }
}
