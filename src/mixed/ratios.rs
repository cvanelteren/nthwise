//! Evaluate mixed information as log density ratios. A residual in a
//! difference of entropies can otherwise turn a zero into a nonzero
//! information share or node role after normalization.
mod precise;

use super::*;
use crate::core_math::moments::Row;
use num_rational::BigRational;
use num_traits::ToPrimitive;
use std::cell::OnceCell;

pub(super) fn discrete_cmi(
    d: &ArrayView2<i64>,
    x: &[usize],
    y: &[usize],
    z: &[usize],
) -> (Array2<f64>, f64) {
    let mut local = Array2::zeros((1, d.ncols()));
    if x.is_empty() || y.is_empty() {
        return (local, 0.0);
    }
    let labels = select_discrete_rows(d, z);
    let mut total = CompensatedSum::default();
    for (_, cols) in group_discrete_states(&labels.view()) {
        let mut nx = FxHashMap::default();
        let mut ny = FxHashMap::default();
        let mut joint = FxHashMap::default();
        for &t in &cols {
            let state = |idx: &[usize]| idx.iter().map(|&i| d[[i, t]]).collect::<Vec<_>>();
            let a = state(x);
            let b = state(y);
            *nx.entry(a.clone()).or_insert(0usize) += 1;
            *ny.entry(b.clone()).or_insert(0usize) += 1;
            joint.entry((a, b)).or_insert_with(Vec::new).push(t);
        }
        let cells = joint
            .iter()
            .map(|((a, b), ids)| ((ids.len(), nx[a], ny[b]), ids));
        total += crate::core_math::count_information(cols.len(), cells, |ids, r| {
            for &t in ids {
                local[[0, t]] = r;
            }
        });
    }
    (local, total.total() / d.ncols() as f64)
}

/// Cache exact sufficient statistics only for fits whose separation
/// is too small to resolve by subtracting rounded moments.
struct ExactMoments {
    mean: Vec<BigRational>,
    cov: Vec<Vec<BigRational>>,
}

impl ExactMoments {
    fn new(data: &Array2<f64>) -> Self {
        let rows: Vec<_> = data.rows().into_iter().map(Row::new).collect();
        Self {
            mean: rows.iter().map(Row::mean).collect(),
            cov: rows
                .iter()
                .enumerate()
                .map(|(i, x)| rows[..=i].iter().map(|y| x.covariance(y)).collect())
                .collect(),
        }
    }
}

/// A pooled fit is the same reference for every class in the group.
/// Fit it once, using a binary unit for each row.
pub(super) struct GaussianReference<'a> {
    raw: ArrayView2<'a, f64>,
    units: Vec<f64>,
    scaled: Array2<f64>,
    mean: Vec<(f64, f64)>,
    cov: Array2<f64>,
    refine: bool,
    exact: OnceCell<ExactMoments>,
}

impl<'a> GaussianReference<'a> {
    pub(super) fn new(data: ArrayView2<'a, f64>) -> Result<Self, String> {
        if data.ncols() <= data.nrows() {
            return Err("Each Gaussian state needs more samples than continuous dimensions".into());
        }
        let units = data
            .rows()
            .into_iter()
            .map(|r| crate::core_math::binary_unit(r.iter().map(|v| v.abs()).fold(0., f64::max)))
            .collect::<Vec<_>>();
        let scaled = crate::core_math::in_units(&data, &units);
        let mean = scaled.rows().into_iter().map(row_center).collect();
        let cov = scaled_cov_matrix(&scaled.view(), 0.);
        let refine = empirical::needs_refinement(&cov);
        Ok(Self {
            raw: data,
            units,
            scaled,
            mean,
            cov,
            refine,
            exact: OnceCell::new(),
        })
    }

    fn separate_fits(&self, cp: &ArrayView2<f64>) -> Result<(Scores, f64), String> {
        let mut delta = gaussian_scores(cp, cp)?;
        for (s, r) in delta.iter_mut().zip(gaussian_scores(&self.raw, cp)?) {
            *s += -r;
        }
        let mean =
            crate::core_math::compensated_sum(delta.iter().map(|s| s.total())) / cp.ncols() as f64;
        if mean < 1e-6 {
            // A tiny change in residual variance can be invisible in
            // both rounded covariances. Compare the original samples.
            return precise::ratio(cp, &self.raw);
        }
        Ok((delta, mean))
    }

    pub(super) fn ratio(&self, cp: &ArrayView2<f64>) -> Result<(Scores, f64), String> {
        if cp.ncols() <= cp.nrows() {
            return Err("Each Gaussian state needs more samples than continuous dimensions".into());
        }
        // With extremely different units the variance of one fit can
        // underflow in common coordinates. Fit separately in that case.
        if self.refine
            || cp.rows().into_iter().zip(&self.units).any(|(r, &unit)| {
                let m = r.iter().map(|v| v.abs()).fold(0., f64::max) / unit;
                !(1e-130..=1e130).contains(&m)
            })
        {
            return self.separate_fits(cp);
        }
        let x = crate::core_math::in_units(cp, &self.units);
        let mut mu = ndarray::Array1::from_shape_fn(x.nrows(), |i| {
            let (a, da) = row_center(x.row(i));
            let (b, db) = self.mean[i];
            crate::core_math::compensated_sum([a, -b, da, -db])
        });
        let mut p = scaled_cov_matrix(&x.view(), 0.);
        if p.nrows() > 1 && empirical::needs_refinement(&p) {
            return self.separate_fits(cp);
        }
        let q = &self.cov;
        let close = mu
            .iter()
            .enumerate()
            .all(|(i, m)| m.abs() <= 1e-5 * q[[i, i]].sqrt())
            && p.indexed_iter().all(|((i, j), v)| {
                (v - q[[i, j]]).abs() <= 1e-5 * q[[i, i]].sqrt() * q[[j, j]].sqrt()
            });
        if !close {
            return gaussian::fitted_kl_parts(&p.view(), &q.view(), &x.view(), &mu.view(), None);
        }
        // Subtract the rational moments before rounding, even for
        // repeated or permuted copies of the reference observations.
        let a = ExactMoments::new(&x);
        let b = self.exact.get_or_init(|| ExactMoments::new(&self.scaled));
        let mut q = q.clone();
        let mut delta = Array2::zeros(p.dim());
        for i in 0..x.nrows() {
            mu[i] = (&a.mean[i] - &b.mean[i]).to_f64().unwrap();
            for j in 0..=i {
                let (vp, vq) = (&a.cov[i][j], &b.cov[i][j]);
                p[[i, j]] = vp.to_f64().unwrap();
                q[[i, j]] = vq.to_f64().unwrap();
                delta[[i, j]] = (vp - vq).to_f64().unwrap();
                delta[[j, i]] = delta[[i, j]];
                p[[j, i]] = p[[i, j]];
                q[[j, i]] = q[[i, j]];
            }
        }
        gaussian::fitted_kl_parts(&p.view(), &q.view(), &x.view(), &mu.view(), Some(&delta))
    }
}

/// A log mixture ratio on observations from component i. Include the
/// own-component weight explicitly, so equal component densities give
/// a ratio of exactly one for any class sizes. Keep relative changes
/// with expm1 near zero and use a shifted exponential for large ratios.
fn mixture_ratio(i: usize, classes: &[Array2<f64>], n: f64) -> Result<(Scores, f64), String> {
    let own = classes[i].view();
    let m = own.ncols();
    let mut peaks = vec![0.0; m];
    let mut sums = vec![CompensatedSum::from(m as f64); m];
    let mut changes = vec![CompensatedSum::default(); m];
    let mut small = true;
    let mut mean = CompensatedSum::default();
    for (j, other) in classes.iter().enumerate() {
        if i == j {
            continue;
        }
        let (log_ratio, kl) = GaussianReference::new(other.view())?.ratio(&own)?;
        let w = other.ncols() as f64;
        if small {
            mean += w * kl;
        }
        for (t, ratio) in log_ratio.into_iter().enumerate() {
            let r = -ratio.total();
            if r.is_nan() {
                peaks[t] = f64::NAN;
                sums[t] = CompensatedSum::from(f64::NAN);
                small = false;
                continue;
            }
            if r > peaks[t] {
                sums[t] = sums[t].times(CompensatedSum::from((peaks[t] - r).exp()));
                peaks[t] = r;
            }
            sums[t] += w * (r - peaks[t]).exp();
            if r <= 0.5 {
                changes[t] += w * r.exp_m1();
            }
            small &= r.abs() <= 0.5;
            if small {
                // In the small-change regime separate the first-order
                // term, whose empirical mean is the analytic fitted KL.
                let remainder = if r.abs() < 1e-3 {
                    r * r * (0.5 + r * (1. / 6. + r * (1. / 24. + r * (1. / 120. + r / 720.))))
                } else {
                    r.exp_m1() - r
                };
                mean += -w * remainder / m as f64;
            }
        }
    }
    let mut result = Vec::with_capacity(m);
    let mut total = CompensatedSum::default();
    for t in 0..m {
        let u = changes[t].total() / n;
        let delta = if peaks[t].is_nan() {
            f64::NAN
        } else if peaks[t] <= 0.5 && u >= -0.5 {
            -u.ln_1p()
        } else {
            -peaks[t] - (sums[t].total() / n).ln()
        };
        result.push(CompensatedSum::from(delta));
        total += delta;
        if small {
            mean += n * crate::core_math::log1p_remainder(u) / m as f64;
        }
    }
    let avg = if small {
        mean.total() / n
    } else {
        total.total() / m as f64
    };
    Ok((result, avg))
}

/// Accumulate local contributions and analytic group averages separately.
struct Information {
    local: Scores,
    sum: CompensatedSum,
    magnitude: f64,
}

impl Information {
    fn add(&mut self, cols: &[usize], local: Scores, avg: f64, sign: f64) {
        for (&t, v) in cols.iter().zip(local) {
            self.local[t] += if sign > 0.0 { v } else { -v };
        }
        self.sum += sign * avg * cols.len() as f64;
        self.magnitude += avg.abs() * cols.len() as f64;
    }

    /// Evaluate each component once on all observations in a group.
    /// A shared running maximum keeps every exponential in [0,1].
    /// For nearly equal densities use the paired formula above to
    /// preserve the second-order signal in the class average.
    fn add_mixture(
        &mut self,
        groups: &[&[usize]],
        classes: &[Array2<f64>],
        observations: &ArrayView2<f64>,
        sign: f64,
    ) -> Result<(), String> {
        let n = observations.ncols();
        // A projected mixture subtracts two log sums. Even when each
        // log is small, rounding the normalized masses near 1 produces
        // absolute error of order epsilon per observation. Include this
        // scale when deciding whether to recompute the contrast.
        if sign < 0. {
            self.magnitude += n as f64;
        }
        let mut own = Vec::with_capacity(n);
        let mut peak = vec![CompensatedSum::from(f64::NEG_INFINITY); n];
        let mut mass = vec![0.; n];
        for component in classes {
            let w = component.ncols();
            let logp = gaussian_scores(&component.view(), observations)?;
            own.extend_from_slice(&logp[own.len()..own.len() + w]);
            for (t, v) in logp.into_iter().enumerate() {
                if v.total() == f64::NEG_INFINITY {
                    continue;
                }
                let delta = v.difference(peak[t]);
                if delta > 0. {
                    mass[t] = mass[t] * (-delta).exp() + w as f64;
                    peak[t] = v;
                } else {
                    mass[t] += w as f64 * delta.exp();
                }
            }
        }
        let mut offset = 0;
        for (i, &cols) in groups.iter().enumerate() {
            let mut local = Vec::with_capacity(cols.len());
            let mut total = CompensatedSum::default();
            let mut size = 0.0_f64;
            for t in offset..offset + cols.len() {
                let mut s = own[t];
                s += -peak[t];
                s += -(mass[t] / n as f64).ln();
                total += s;
                size = size.max(s.total().abs());
                local.push(s);
            }
            let avg = total.total() / cols.len() as f64;
            if size < 1e-3 || avg.abs() < 1e-7 || !avg.is_finite() {
                let (local, avg) = mixture_ratio(i, classes, n as f64)?;
                self.add(cols, local, avg, sign);
            } else {
                self.add(cols, local, avg, sign);
            }
            offset += cols.len();
        }
        Ok(())
    }

    /// h(A,U) = h(A) + h(U|F) + log[f(U|F)/f(U|A)], where F is
    /// the complete class and A its projection on selected labels.
    fn add_projection(
        &mut self,
        model: &ClassModel<'_>,
        ids: &[usize],
        sign: f64,
    ) -> Result<(), String> {
        let (a, u) = split_coordinates(ids, model.d.nrows());
        if u.is_empty() {
            return Ok(());
        }
        let mut coarse = FxHashMap::default();
        for cols in &model.fine {
            let label: Vec<_> = a.iter().map(|&i| model.d[[i, cols[0]]]).collect();
            coarse
                .entry(label)
                .or_insert_with(Vec::new)
                .push(cols.as_slice());
        }
        let data = subrows(&model.c.view(), &u);
        for groups in coarse.values().filter(|g| g.len() > 1) {
            let fit = |cols: &[usize]| gather_continuous_cols(&data.view(), cols);
            let classes: Vec<_> = groups.iter().map(|cols| fit(cols)).collect();
            let all: Vec<_> = groups
                .iter()
                .flat_map(|cols| cols.iter().copied())
                .collect();
            let pooled = fit(&all);
            if model.mixture {
                self.add_mixture(groups, &classes, &pooled.view(), sign)?;
            } else {
                let reference = GaussianReference::new(pooled.view())?;
                for (cols, class) in groups.iter().zip(&classes) {
                    let (local, avg) = reference.ratio(&class.view())?;
                    self.add(cols, local, avg, sign);
                }
            }
        }
        Ok(())
    }
}

struct ClassModel<'a> {
    d: ArrayView2<'a, i64>,
    c: ArrayView2<'a, f64>,
    fine: Vec<Vec<usize>>,
    mixture: bool,
}

impl ClassModel<'_> {
    /// -log P(label | given) via the mass of alternative labels. When
    /// the observations reveal a class almost exactly, subtracting two
    /// log densities would discard the entire conditional entropy.
    fn label_surprisal(&self, labels: &[usize], given: &[usize]) -> Result<Vec<f64>, String> {
        let (a, u) = split_coordinates(given, self.d.nrows());
        let data = subrows(&self.c, &u);
        let mut matched = vec![CompensatedSum::from(f64::NEG_INFINITY); self.c.ncols()];
        let mut rest = matched.clone();
        let groups: FxHashMap<_, _> =
            group_discrete_states(&select_discrete_rows(&self.d, &a).view())
                .into_iter()
                .collect();
        for cols in &self.fine {
            let key: Vec<_> = a.iter().map(|&i| self.d[[i, cols[0]]]).collect();
            let eval = &groups[&key];
            let h = if u.is_empty() {
                vec![CompensatedSum::default(); eval.len()]
            } else {
                let fit = gather_continuous_cols(&data.view(), cols);
                let obs = gather_continuous_cols(&data.view(), eval);
                gaussian_scores(&fit.view(), &obs.view())?
            };
            let weight = (cols.len() as f64).ln();
            for (&t, mut s) in eval.iter().zip(h) {
                if s.total() == f64::NEG_INFINITY {
                    continue;
                }
                s += weight;
                let target = if labels
                    .iter()
                    .all(|&i| self.d[[i, t]] == self.d[[i, cols[0]]])
                {
                    &mut matched[t]
                } else {
                    &mut rest[t]
                };
                let d = s.difference(*target);
                if d > 0. {
                    *target = s;
                }
                *target += (-d.abs()).exp().ln_1p();
            }
        }
        Ok(rest
            .into_iter()
            .zip(matched)
            .map(|(r, m)| {
                let d = r.difference(m);
                d.max(0.) + (-d.abs()).exp().ln_1p()
            })
            .collect())
    }

    fn revealed_label(
        &self,
        side: &[usize],
        other: &[usize],
        z: &[usize],
    ) -> Result<Option<Estimate>, String> {
        if side.iter().any(|&i| i >= self.d.nrows()) {
            return Ok(None);
        }
        let mut h = self.label_surprisal(side, z)?;
        if h.iter().any(|&v| v > 1e-6) {
            return Ok(None);
        }
        let given = self.label_surprisal(side, &[other, z].concat())?;
        let mut scale = CompensatedSum::default();
        for (v, w) in h.iter_mut().zip(given) {
            scale += *v + w;
            *v -= w;
        }
        let sum = crate::core_math::compensated_sum(h.iter().copied());
        // If even the sum of both uncertainties is subnormal, the
        // putative cancellation residual is smaller than one output ulp.
        if scale.total().is_normal() && sum.abs() <= 1e-8 * scale.total() {
            return Ok(None);
        }
        let avg = sum / h.len() as f64;
        Ok(Some((
            ndarray::Array1::from(h).insert_axis(ndarray::Axis(0)),
            avg,
        )))
    }

    /// Certify X independent of (Y, continuous Z, latent labels) given
    /// discrete Z. Class counts must factor, each Gaussian must be
    /// block diagonal, and each block must depend only on its own
    /// labels and discrete Z. This is sufficient even after integrating
    /// out unobserved classes or conditioning on the continuous Z.
    fn factors(&self, x: &[usize], y: &[usize], z: &[usize]) -> bool {
        let nd = self.d.nrows();
        let (dx, cx) = split_coordinates(x, nd);
        let (mut dy, mut cy) = split_coordinates(y, nd);
        let (dz, cz) = split_coordinates(z, nd);
        if self.mixture {
            for i in 0..nd {
                if !dx.contains(&i) && !dy.contains(&i) && !dz.contains(&i) {
                    dy.push(i);
                }
            }
        }
        if discrete_cmi(&self.d, &dx, &dy, &dz).1 != 0.0 {
            return false;
        }
        cy.extend(cz);
        let data = subrows(&self.c, &[cx.as_slice(), cy.as_slice()].concat());
        let mut left = FxHashMap::default();
        let mut right = FxHashMap::default();
        for cols in &self.fine {
            let fitted = ExactMoments::new(&gather_continuous_cols(&data.view(), cols));
            let split = cx.len();
            if fitted.cov[split..]
                .iter()
                .any(|row| row[..split].iter().any(|v| *v != BigRational::default()))
            {
                return false;
            }
            for (labels, range, seen) in [
                (&dx, 0..split, &mut left),
                (&dy, split..data.nrows(), &mut right),
            ] {
                let key: Vec<_> = labels
                    .iter()
                    .chain(&dz)
                    .map(|&i| self.d[[i, cols[0]]])
                    .collect();
                let mut moments = fitted.mean[range.clone()].to_vec();
                for row in &fitted.cov[range.clone()] {
                    moments.extend_from_slice(&row[range.start..]);
                }
                if seen
                    .insert(key, moments.clone())
                    .is_some_and(|prev| prev != moments)
                {
                    return false;
                }
            }
        }
        true
    }
}

pub(super) fn label_given_continuous(
    d: &ArrayView2<i64>,
    c: &ArrayView2<f64>,
) -> Result<Estimate, String> {
    let fine = group_discrete_states(d)
        .into_iter()
        .map(|(_, cols)| cols)
        .collect();
    let model = ClassModel {
        d: d.view(),
        c: c.view(),
        fine,
        mixture: true,
    };
    let labels: Vec<_> = (0..d.nrows()).collect();
    let continuous: Vec<_> = (d.nrows()..d.nrows() + c.nrows()).collect();
    let h = model.label_surprisal(&labels, &continuous)?;
    let avg = crate::core_math::compensated_sum(h.iter().copied()) / h.len() as f64;
    Ok((ndarray::Array1::from(h).insert_axis(ndarray::Axis(0)), avg))
}

/// CMI = discrete CMI + within-class continuous CMI + the four
/// projection terms. Pooled fits use the selected labels. A mixture
/// integrates over all unobserved labels from the original joint model.
pub(super) fn gaussian_cmi(
    d: &ArrayView2<i64>,
    c: &ArrayView2<f64>,
    x: &[usize],
    y: &[usize],
    z: &[usize],
    mixture: bool,
) -> Result<(Array2<f64>, f64), String> {
    let (dx, cx) = split_coordinates(x, d.nrows());
    let (dy, cy) = split_coordinates(y, d.nrows());
    let (dz, cz) = split_coordinates(z, d.nrows());
    let (local, mean) = discrete_cmi(d, &dx, &dy, &dz);
    let n = c.ncols() as f64;
    let mut result = Information {
        local: crate::spectra::scores(local),
        sum: CompensatedSum::from(n * mean),
        magnitude: n * mean.abs(),
    };
    let xyz = [x, y, z].concat();
    let (labels, _) = split_coordinates(&xyz, d.nrows());
    let fine = if mixture {
        group_discrete_states(d)
    } else {
        group_discrete_states(&select_discrete_rows(d, &labels).view())
    };
    let model = ClassModel {
        d: d.view(),
        c: c.view(),
        fine: fine.into_iter().map(|(_, v)| v).collect(),
        mixture,
    };
    let full = subrows(c, &[cz.as_slice(), cx.as_slice(), cy.as_slice()].concat());
    let given: Vec<_> = (0..cz.len()).collect();
    let left: Vec<_> = (cz.len()..cz.len() + cx.len()).collect();
    let right: Vec<_> = (cz.len() + cx.len()..full.nrows()).collect();
    for cols in &model.fine {
        let fit = GaussianRatio::new(gather_continuous_cols(&full.view(), cols))?;
        if !left.is_empty() && !right.is_empty() {
            let (point, avg) = fit.conditional_information(&left, &right, &given)?;
            result.add(cols, crate::spectra::scores(point), avg, 1.);
        }
    }
    result.add_projection(&model, &[x, z].concat(), 1.)?;
    result.add_projection(&model, &[y, z].concat(), 1.)?;
    result.add_projection(&model, z, -1.)?;
    if mixture && labels.len() < d.nrows() {
        result.add_projection(&model, &xyz, -1.)?;
    }
    // Marginal mixtures may be identical despite large, nonzero
    // component contrasts. Only a proof from counts and exact moments
    // can replace a cancellation residual by zero.
    if result.magnitude > 0.0 && result.sum.total().abs() <= f64::EPSILON.sqrt() * result.magnitude
    {
        if mixture && !cz.is_empty() {
            if let Some(value) = model.revealed_label(x, y, z)? {
                return Ok(value);
            }
            if let Some(value) = model.revealed_label(y, x, z)? {
                return Ok(value);
            }
        }
        if model.factors(x, y, z) || model.factors(y, x, z) {
            return Ok((Array2::zeros((1, c.ncols())), 0.0));
        }
        return precise::cmi(&model, x, y, z);
    }
    Ok((crate::spectra::row(result.local), result.sum.total() / n))
}

pub(super) fn ipm<'a, A: Clone>(
    lattice: &'a crate::lattices::Lattice<A>,
    sets: (&[usize], &[usize]),
    target_sets: &Atom,
    data: (&ArrayView2<i64>, &ArrayView2<f64>),
    estimator: (&str, usize),
    groups: impl Fn(&'a A) -> (&'a Atom, &'a Atom),
) -> Result<crate::lattices::LocalAtoms<Array2<f64>, A>, String> {
    let (inputs, target) = sets;
    let (d, c) = data;
    let (method, k) = estimator;
    let mut left = FxHashMap::default();
    let mut right = FxHashMap::default();
    let mut ratios = FxHashMap::default();
    let project = |ids: &[usize], s: &[usize]| s.iter().map(|&i| ids[i]).collect::<Vec<_>>();
    let h = |s: &[usize]| subset_entropy(s, d, c, method, k).map(|p| crate::spectra::scores(p.0));
    let sources = powerset_nonempty(&(0..inputs.len()).collect::<Vec<_>>());
    for a in &sources {
        left.insert(a.clone(), h(&project(inputs, a))?);
    }
    for b in target_sets {
        let y = project(target, b);
        let hy = if target_sets.len() == 1 {
            vec![CompensatedSum::default(); c.ncols()]
        } else {
            h(&y)?
        };
        right.insert(b.clone(), hy);
        let mut info = FxHashMap::default();
        for a in &sources {
            let (local, _) = subset_mutual_information(&project(inputs, a), &y, d, c, method, k)?;
            info.insert(a.clone(), crate::spectra::scores(local));
        }
        ratios.insert(b.clone(), info);
    }
    crate::lattices::ratio_ipm(lattice, &left, &right, &ratios, groups)
}

pub(super) fn applies(method: &str, ids: &[usize], nd: usize) -> bool {
    matches!(method, "gaussian" | "gaussian_mixture") || ids.iter().all(|&i| i < nd)
}

type Estimate = (Array2<f64>, f64);

/// TC adds I(X_i ; earlier). DTC adds I(X_i ; later | earlier).
/// Together they give delta_k = DTC + (1-k) TC. These forms also
/// hold for local scores and for finite-history entropy rates.
pub(super) fn chain(
    ids: &[usize],
    n: usize,
    order: Option<i64>,
    mut info: impl FnMut(&[usize], &[usize], &[usize]) -> Result<Estimate, String>,
) -> Result<Estimate, String> {
    let mut scores = vec![CompensatedSum::default(); n];
    let mut mean = CompensatedSum::default();
    let mut add = |(local, avg): Estimate, w: f64| {
        mean += w * avg;
        for (total, &v) in scores.iter_mut().zip(&local) {
            *total += w * v;
        }
    };
    let weight = order.map_or(1., |k| 1. - k as f64);
    if ids.len() == 2 {
        add(
            info(&ids[..1], &ids[1..], &[])?,
            weight + f64::from(order.is_some()),
        );
    } else {
        for i in 1..ids.len() {
            if weight != 0.0 {
                add(info(&ids[..i], &ids[i..=i], &[])?, weight);
            }
            if order.is_some() {
                add(info(&ids[i - 1..i], &ids[i..], &ids[..i - 1])?, 1.);
            }
        }
    }
    Ok((crate::spectra::row(scores), mean.total()))
}

pub(super) fn co_information(
    ids: &[usize],
    n: usize,
    mut info: impl FnMut(&[usize], &[usize], &[usize]) -> Result<Estimate, String>,
) -> Result<Estimate, String> {
    let (a, b) = (&ids[..1], &ids[1..2]);
    let (local, avg) = info(a, b, &[])?;
    let mut scores = crate::spectra::scores(local);
    let mut mean = CompensatedSum::from(avg);
    for s in powerset_nonempty(&ids[2..]) {
        let w = if s.len() % 2 == 0 { 1. } else { -1. };
        let (part, value) = info(a, b, &s)?;
        mean += w * value;
        for (total, &v) in scores.iter_mut().zip(&part) {
            *total += w * v;
        }
    }
    debug_assert_eq!(scores.len(), n);
    Ok((crate::spectra::row(scores), mean.total()))
}
