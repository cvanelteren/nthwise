mod delta;
pub(crate) mod empirical;
mod measurements;
mod quadratic;
mod schur;
mod walk;
#[cfg(feature = "python")]
pub(crate) use quadratic::extended_sources;

use crate::core_math::CompensatedSum;
use crate::core_math::{
    LN_TWO_PI, LN_TWO_PI_E, TWO_PI, combinations, compensated_sum,
    conservative_covariance_cholesky, cov_matrix, covariance_cholesky, invert_matrix,
    logpdf_in_units, norm_ppf, powerset_nonempty, rankdata_average, refine_residuals, row_center,
    submatrix, subrows, tse_subsets,
};
use crate::discrete::IDepResult;
use crate::lattices::{
    Atom, HminSource, LATTICE_TILE, Lattice, LocalAtoms, ProductAtom, SyncMutPtr, atom_row,
    build_product_lattice, build_single_lattice, cached_single_lattice, hmin_atoms,
    invert_tile_compensated, invert_tile_f64, mobius_inversion_scalar, ratio_ipm,
};
use crate::spectra::Scores;
use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2, CowArray, Ix2};
use num_complex::Complex64;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use rustfft::FftPlanner;

// =========================================================================
// Utilities
// =========================================================================

pub fn covariance_to_correlation(cov: &ArrayView2<f64>) -> Array2<f64> {
    let n = cov.nrows();
    let std: Vec<_> = cov.diag().iter().map(|v| v.sqrt()).collect();
    let mut corr = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (std[i], std[j]);
            corr[[i, j]] = if !(a > 0.0 && b > 0.0) {
                f64::NAN
            } else if cov[[i, i]] == cov[[j, j]] && cov[[i, i]] > 0.0 {
                cov[[i, j]] / cov[[i, i]]
            } else {
                // For a valid covariance the first quotient is bounded by
                // the other standard deviation. Divide by the smaller first.
                let r = (cov[[i, j]] / a.min(b)) / a.max(b);
                if (r.abs() - 1.0).abs() <= 4.0 * f64::EPSILON {
                    // sqrt(x)*sqrt(y) can put an exact rank-one pair on
                    // either side of one. Test xy=z² exactly.
                    let z = cov[[i, j]].abs();
                    if crate::core_math::same_product(cov[[i, i]], cov[[j, j]], z, z) {
                        r.signum()
                    } else {
                        r
                    }
                } else {
                    r
                }
            };
        }
    }
    corr
}

pub fn correlation_to_mutual_information(cov: &ArrayView2<f64>) -> Array2<f64> {
    let n = cov.nrows();
    let mut mi = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            if i == j {
                mi[[i, j]] = f64::NAN;
            } else {
                let r = cov[[i, j]];
                mi[[i, j]] = if r.abs() > 0.5 {
                    -0.5 * (-r).mul_add(r, 1.0).ln()
                } else {
                    -0.5 * (-r * r).ln_1p()
                };
            }
        }
    }
    mi
}

pub fn copula_transform(x: &ArrayView2<f64>) -> (Array2<f64>, Array2<f64>) {
    let (n_vars, n_samples) = x.dim();
    let mut z = Array2::<f64>::zeros((n_vars, n_samples));
    let nf = n_samples as f64;
    for i in 0..n_vars {
        let row: Vec<f64> = (0..n_samples).map(|t| x[[i, t]]).collect();
        let ranks = rankdata_average(&row);
        for t in 0..n_samples {
            // Opposite ranks have exactly opposite normal scores. Round
            // their common lower-tail probability only once, even for ties.
            let rank = ranks[t] - 0.5;
            let lower = norm_ppf(rank.min(nf - rank) / nf);
            z[[i, t]] = if rank > nf / 2.0 { -lower } else { lower };
        }
    }
    let cov_z = cov_matrix(&z.view(), 1.0);
    let r = covariance_to_correlation(&cov_z.view());
    (z, r)
}

pub fn resolve_cov(cov: Option<&ArrayView2<f64>>, data: &ArrayView2<f64>) -> Result<Array2<f64>, String> {
    match cov {
        None => {
            if data.ncols() == 0 || !data.iter().all(|v| v.is_finite()) {
                return Err("Covariance requires a nonempty sample of finite observations".into());
            }
            let c = cov_matrix(data, 0.0);
            for (row, &v) in data.rows().into_iter().zip(c.diag()) {
                if !v.is_finite() || (v == 0.0 && row.iter().any(|&x| x != row[0])) {
                    return Err("A sample variance cannot be represented in these units".into());
                }
            }
            Ok(c)
        }
        Some(c) => {
            if c.nrows() != data.nrows() || c.ncols() != data.nrows() {
                return Err(
                    "The data and given covariance matrix must have the same dimensionality".into(),
                );
            }
            Ok(c.to_owned())
        }
    }
}

// A fitted law may have perfectly finite log densities even when its
// covariance would overflow in the original units. Borrow ordinary data
// and supplied covariances. Own only estimates or rescaled observations.
struct LocalGaussian<'a> {
    fitted: bool,
    data: CowArray<'a, f64, Ix2>,
    cov: CowArray<'a, f64, Ix2>,
    units: Option<Vec<f64>>,
}

impl<'a> LocalGaussian<'a> {
    fn new(data: &ArrayView2<'a, f64>, cov: Option<&ArrayView2<'a, f64>>) -> Result<Self, String> {
        if data.ncols() == 0 {
            return Err("Gaussian estimates need at least one observation".into());
        }
        if let Some(c) = cov {
            if c.dim() != (data.nrows(), data.nrows()) {
                return Err(
                    "The data and given covariance matrix must have the same dimensionality".into(),
                );
            }
            return Ok(Self {
                fitted: false,
                data: (*data).into(),
                cov: (*c).into(),
                units: None,
            });
        }
        let units = crate::core_math::covariance_units(data);
        let x: CowArray<'_, f64, Ix2> = match &units {
            None => (*data).into(),
            Some(u) => crate::core_math::in_units(data, u).into(),
        };
        let c = crate::core_math::scaled_cov_matrix(&x.view(), 0.0);
        Ok(Self {
            fitted: true,
            data: x,
            cov: c.into(),
            units,
        })
    }

    fn project(&self, ids: &[usize]) -> Result<Self, String> {
        crate::core_math::check_indices(self.data.nrows(), &[ids])?;
        Ok(Self {
            fitted: self.fitted,
            data: subrows(&self.data.view(), ids).into(),
            cov: submatrix(&self.cov.view(), ids).into(),
            units: self
                .units
                .as_ref()
                .map(|u| ids.iter().map(|&i| u[i]).collect()),
        })
    }

    fn log_units(&self, ids: &[usize]) -> f64 {
        self.units
            .as_ref()
            .map_or(0.0, |u| ids.iter().map(|&i| u[i].ln()).sum())
    }

    fn conditional_surprisal(
        &self,
        selected: &[usize],
        given: &[usize],
    ) -> Result<Array2<f64>, String> {
        conditional_scores(self, selected, given)
    }

    // PED/GID require a density on the full selected space.
    fn surprisal_parts(&self, ids: &[usize]) -> Result<Scores, String> {
        let c = submatrix(&self.cov.view(), ids);
        if let Some(h) = self.precise_scores(ids, &[], &c)? {
            return Ok(h);
        }
        let mut x = subrows(&self.data.view(), ids);
        let means = center_rows_or_keep_mean(&mut x);
        let l = covariance_cholesky(&c.view())?;
        let mut h = crate::core_math::cholesky_logpdf_parts(&x.view(), &means, &c.view(), &l);
        let shift = self.log_units(ids);
        for v in &mut h {
            *v = -*v;
            *v += shift;
        }
        Ok(h)
    }

    fn surprisal(&self, ids: &[usize]) -> Result<Array2<f64>, String> {
        let c = submatrix(&self.cov.view(), ids);
        if let Some(h) = self.precise_scores(ids, &[], &c)? {
            return Ok(crate::spectra::row(h));
        }
        let mut x = subrows(&self.data.view(), ids);
        if x.iter().any(|v| !v.is_finite()) {
            return Err("Gaussian observations must be finite".into());
        }
        let means = center_rows_or_keep_mean(&mut x);
        if !ids.is_empty() && c.iter().all(|&v| v == 0.0) {
            return Ok(Array2::from_shape_fn((1, x.ncols()), |(_, t)| {
                if (0..ids.len()).all(|i| x[[i, t]] == means[i]) {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            }));
        }
        let units = self
            .units
            .as_ref()
            .map(|u| ids.iter().map(|&i| u[i]).collect::<Vec<_>>());
        let mut logp = logpdf_in_units(&x.view(), &means, &c.view(), true, units.as_deref())?;
        for v in &mut logp {
            *v = -*v;
        }
        Array2::from_shape_vec((1, x.ncols()), logp).map_err(|e| e.to_string())
    }
}

fn center_rows_or_keep_mean(x: &mut Array2<f64>) -> Vec<f64> {
    let mut means = vec![0.0; x.nrows()];
    for (i, mut row) in x.rows_mut().into_iter().enumerate() {
        let (origin, shift) = row_center(row.view());
        if row.iter().any(|&v| !((v - origin) - shift).is_finite()) {
            means[i] = origin + shift;
        } else {
            row.mapv_inplace(|v| (v - origin) - shift);
        }
    }
    means
}

fn resolve_idxs(idxs: Option<&[usize]>, n: usize) -> Vec<usize> {
    match idxs {
        Some(s) => s.to_vec(),
        None => (0..n).collect(),
    }
}

// =========================================================================
// Shannon measures (nats)
// =========================================================================

// A finite log |det| alone can make an indefinite matrix look like a covariance.
fn covariance_logdet(cov: &ArrayView2<f64>) -> f64 {
    if !crate::core_math::finite_symmetric(cov) {
        return f64::NAN;
    }
    if let Ok(l) = covariance_cholesky(cov) {
        return 2.0 * l.diag().iter().map(|d| d.ln()).sum::<f64>();
    }
    if crate::core_math::covariance_rank(cov).is_ok() {
        f64::NEG_INFINITY
    } else {
        f64::NAN
    }
}

pub fn differential_entropy(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if cov.nrows() != cov.ncols() || idxs_.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    let sub = submatrix(cov, &idxs_);
    let k = idxs_.len() as f64;
    let logdet = covariance_logdet(&sub.view());
    0.5 * (k * LN_TWO_PI_E + logdet)
}

pub fn local_differential_entropy(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let ids = resolve_idxs(idxs, data.nrows());
    crate::core_math::check_indices(data.nrows(), &[&ids])?;
    if ids.len() == 1 && cov.is_none() && data.ncols() > 0 {
        let row = data.row(ids[0]);
        if row.iter().any(|v| !v.is_finite()) {
            return Err("Gaussian observations must be finite".into());
        }
        return Ok(local_differential_entropy_1d(&row).insert_axis(ndarray::Axis(0)));
    }
    LocalGaussian::new(data, cov)?.surprisal(&ids)
}

pub fn local_differential_entropy_1d(data: &ArrayView1<f64>) -> Array1<f64> {
    let n = data.len();
    if data.iter().any(|v| !v.is_finite()) {
        return Array1::from_elem(n, f64::NAN);
    }
    if let Some(units) = crate::core_math::covariance_units(&data.insert_axis(ndarray::Axis(0))) {
        let scaled = data.mapv(|v| v / units[0]);
        return local_differential_entropy_1d(&scaled.view()) + units[0].ln();
    }
    let (origin, shift) = row_center(*data);
    let residual = |v: f64| (v - origin) - shift;
    let scale = data.iter().map(|&v| residual(v).abs()).fold(0.0, f64::max);
    if scale == 0.0 {
        return Array1::from_elem(n, f64::NEG_INFINITY);
    }
    let std = (data
        .iter()
        .map(|&v| (residual(v) / scale).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let const_term = 0.5 * TWO_PI.ln() + scale.ln() + std.ln();
    Array1::from_iter(data.iter().map(|&v| {
        let z = (residual(v) / scale) / std;
        const_term + 0.5 * z * z
    }))
}

// Given a valid singular Gaussian law, retain a basis within each
// variable block. A row in the span of the conditioning variables and
// earlier retained rows is already known under that conditioning.
fn independent_coordinates(cov: &ArrayView2<f64>, given: &[usize], block: &[usize]) -> Vec<usize> {
    let ids = [given, block].concat();
    let c = submatrix(cov, &ids);
    if covariance_cholesky(&c.view()).is_ok() {
        return block.to_vec();
    }
    let Ok(support) = crate::core_math::Support::with_prefix(&c.view(), given.len()) else {
        return block.to_vec();
    };
    support
        .basis()
        .iter()
        .skip(given.len())
        .map(|&i| ids[i])
        .collect()
}

fn reduced_coordinates(
    cov: &ArrayView2<f64>,
    x: &[usize],
    y: &[usize],
    z: &[usize],
) -> [Vec<usize>; 3] {
    let given = independent_coordinates(cov, &[], z);
    [
        independent_coordinates(cov, &given, x),
        independent_coordinates(cov, &given, y),
        given,
    ]
}

fn check_observed_support(
    data: &ArrayView2<f64>,
    cov: &ArrayView2<f64>,
    indices: &[usize],
) -> Result<(), String> {
    let c = submatrix(cov, indices);
    let mut x = subrows(data, indices);
    if !crate::core_math::finite_symmetric(&c.view()) || x.iter().any(|v| !v.is_finite()) {
        return Err(
            "Gaussian support requires finite observations and a symmetric covariance".into(),
        );
    }
    for mut row in x.rows_mut() {
        let (origin, shift) = row_center(row.view());
        row.mapv_inplace(|v| (v - origin) - shift);
    }
    let support = crate::core_math::Support::new(&c.view())?;
    if support
        .half_distances(&x.view(), &vec![0.0; indices.len()])
        .iter()
        .any(Option::is_none)
    {
        return Err("Sample outside the support of the Gaussian law".into());
    }
    Ok(())
}

// Coordinates are ordered Z, X, Y. Keep the complete LDL^T factors
// after conditioning on Z. Rounding the trailing covariance and
// factoring again can erase small directions inside the Y block.
struct Innovations {
    sample: Option<empirical::Sample>,
    factors: crate::core_math::CovarianceFactors,
    given: usize,
}

impl Innovations {
    fn new(cov: &Array2<f64>, given: usize) -> Option<Self> {
        let n = cov.nrows();
        if given == 0 || given >= n || !crate::core_math::finite_symmetric(&cov.view()) {
            return None;
        }
        // Apply the same rank test as for unconditional information.
        covariance_cholesky(&cov.view()).ok()?;
        let factors = crate::core_math::eliminate_covariance(&cov.view(), n).ok()?;
        Some(Self {
            factors,
            given,
            sample: None,
        })
    }

    fn log_volume(&self) -> f64 {
        crate::core_math::compensated_sum(
            (self.given..self.factors.units.len())
                .map(|i| self.factors.units[i].ln() + 0.5 * self.factors.work[[i, i]].total().ln()),
        )
    }

    fn standardized(&self, data: &ArrayView2<f64>, ids: &[usize]) -> Result<Array2<f64>, String> {
        if let Some(sample) = &self.sample {
            return Ok(sample.standardized(
                &(0..ids.len()).collect::<Vec<_>>(),
                &self.factors,
                self.given,
            ));
        }
        if let Some(z) = empirical::supplied_observations(data, ids, &self.factors, self.given)? {
            return Ok(z);
        }
        let mut x = subrows(data, ids);
        if x.iter().any(|v| !v.is_finite()) {
            return Err("Gaussian observations must be finite".into());
        }
        for mut row in x.rows_mut() {
            let (origin, shift) = row_center(row.view());
            row.mapv_inplace(|v| (v - origin) - shift);
        }
        self.factors.whiten(&mut x);
        Ok(x.slice_move(ndarray::s![self.given.., ..]))
    }

    // Transform the standardized (X,Y)|Z innovations into the Y|Z
    // innovations. The rows have unit norm because the Y marginal is
    // unchanged. Keep both triangular factors until after the solve.
    fn conditional_ratio(
        &self,
        cov: &Array2<f64>,
        nx: usize,
        local: Option<(&Array2<f64>, &mut [CompensatedSum])>,
    ) -> Result<f64, String> {
        let nz = self.given;
        let yz: Vec<_> = (0..nz).chain(nz + nx..cov.nrows()).collect();
        let other = if let Some(sample) = &self.sample {
            sample.factors(&yz)?
        } else {
            let sub = submatrix(&cov.view(), &yz);
            crate::core_math::eliminate_covariance(&sub.view(), yz.len())
                .or_else(|_| crate::core_math::exact_factors(&sub.view()))?
        };
        Self::ratio_against(&self.factors, &other, nz, nx, local)
    }

    fn ratio_against(
        full: &crate::core_math::CovarianceFactors,
        reduced: &crate::core_math::CovarianceFactors,
        nz: usize,
        nx: usize,
        mut local: Option<(&Array2<f64>, &mut [CompensatedSum])>,
    ) -> Result<f64, String> {
        let p = &full.work;
        let q = &reduced.work;
        let ny = p.nrows() - nz - nx;
        let mut terms = Array2::from_elem((ny, nx + ny), CompensatedSum::default());
        let mut r = vec![0.0; nx + ny];
        let mut mi = 0.0;
        for i in 0..ny {
            let row = nz + nx + i;
            let col = nx + i;
            let v = q[[nz + i, nz + i]].total();
            terms[[i, col]] = CompensatedSum::from(1.0);
            for j in 0..col {
                let mut t = p[[row, nz + j]];
                for k in j.saturating_sub(nx)..i {
                    t += -q[[nz + i, nz + k]].times(terms[[k, j]]);
                }
                terms[[i, j]] = t;
                r[j] = t.total() * (p[[nz + j, nz + j]].total() / v).sqrt();
            }
            let diag = (p[[row, row]].total() / v).sqrt();
            let r2 = crate::core_math::compensated_sum(r[..col].iter().map(|b| b * b));
            let (d, delta) = if r2 < 0.5 {
                (-0.5 * (-r2).ln_1p(), -r2 / (diag + 1.0))
            } else {
                (-diag.ln(), diag - 1.0)
            };
            mi += d;
            if let Some((obs, scores)) = &mut local {
                for (t, x) in obs.columns().into_iter().enumerate() {
                    let change = crate::core_math::compensated_sum(
                        (0..col)
                            .map(|j| r[j] * x[j])
                            .chain(std::iter::once(delta * x[col])),
                    );
                    scores[t] += d;
                    scores[t] += change * (x[col] + 0.5 * change);
                }
            }
        }
        Ok(mi)
    }
}

pub fn conditional_entropy(idxs_x: &[usize], idxs_y: &[usize], cov: &ArrayView2<f64>) -> f64 {
    // Put the conditioning variables first. The trailing block of the
    // Cholesky factor then describes the conditional law of X given Y.
    let order = [idxs_y, idxs_x].concat();
    if cov.nrows() != cov.ncols() || order.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    let c = submatrix(cov, &order);
    if let Some(law) = Innovations::new(&c, idxs_y.len()) {
        return 0.5 * idxs_x.len() as f64 * LN_TWO_PI_E + law.log_volume();
    }
    if !crate::core_math::finite_symmetric(&c.view()) {
        return f64::NAN;
    }
    if let Ok(l) = covariance_cholesky(&c.view()) {
        return l
            .diag()
            .iter()
            .skip(idxs_y.len())
            .map(|v| v.ln() + 0.5 * LN_TWO_PI_E)
            .sum();
    }
    if crate::core_math::covariance_rank(&c.view()).is_err() {
        return f64::NAN;
    }
    let basis = independent_coordinates(cov, &[], idxs_y);
    if basis.len() < idxs_y.len() {
        return conditional_entropy(idxs_x, &basis, cov);
    }
    f64::NEG_INFINITY
}

pub fn local_conditional_entropy(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Array2<f64>, String> {
    LocalGaussian::new(data, cov)?.conditional_surprisal(idxs_x, idxs_y)
}

fn conditional_scores(
    model: &LocalGaussian<'_>,
    idxs_x: &[usize],
    idxs_y: &[usize],
) -> Result<Array2<f64>, String> {
    let data = &model.data.view();
    let cov_ = &model.cov;
    let order = [idxs_y, idxs_x].concat();
    crate::core_math::check_indices(data.nrows(), &[&order])?;
    if idxs_y.is_empty() {
        return model.surprisal(idxs_x);
    }
    let c = submatrix(&cov_.view(), &order);
    if let Some(h) = model.precise_scores(idxs_x, idxs_y, &c)? {
        return Ok(crate::spectra::row(h));
    }
    if let Some(law) = Innovations::new(&c, idxs_y.len()) {
        let residual = law.standardized(data, &order)?;
        let base =
            law.log_volume() + model.log_units(idxs_x) + 0.5 * idxs_x.len() as f64 * TWO_PI.ln();
        return Ok(Array2::from_shape_fn((1, data.ncols()), |(_, t)| {
            base + residual.column(t).iter().map(|&v| 0.5 * v * v).sum::<f64>()
        }));
    }
    if !crate::core_math::finite_symmetric(&c.view()) {
        return Err("Gaussian conditional entropy needs a finite symmetric covariance".into());
    }
    let Ok(l) = covariance_cholesky(&c.view()) else {
        check_observed_support(data, &cov_.view(), &order)?;
        let basis = independent_coordinates(&cov_.view(), &[], idxs_y);
        if basis.len() < idxs_y.len() {
            return model.conditional_surprisal(idxs_x, &basis);
        }
        // Use the same support volume as the local marginal score.
        // For a full-rank coordinate basis B of X, the embedding from B
        // to X has constant volume factor sqrt(pdet(C_X) / det(C_B)).
        // Evaluate the conditional density on B directly, so large local
        // scores never have to be subtracted from one another.
        let target = independent_coordinates(&cov_.view(), &[], idxs_x);
        if !target.is_empty() && target.len() < idxs_x.len() {
            let marginal = submatrix(&cov_.view(), idxs_x);
            let support = crate::core_math::Support::new(&marginal.view())?;
            let units = model
                .units
                .as_ref()
                .map(|u| idxs_x.iter().map(|&i| u[i]).collect::<Vec<_>>());
            let mut volume = 0.5 * support.log_pdet(units.as_deref());
            let basis_cov = submatrix(&cov_.view(), &target);
            volume -= 0.5 * covariance_logdet(&basis_cov.view()) + model.log_units(&target);
            return Ok(model.conditional_surprisal(&target, idxs_y)? + volume);
        }
        // A point mass or a further rank loss under conditioning.
        return Ok(Array2::from_elem((1, data.ncols()), f64::NEG_INFINITY));
    };
    let mut u = subrows(data, &order);
    if u.iter().any(|v| !v.is_finite()) {
        return Err("Gaussian observations must be finite".into());
    }
    for mut row in u.rows_mut() {
        let (mean, correction) = row_center(row.view());
        row.mapv_inplace(|v| (v - mean) - correction);
    }
    whiten_covariance(&c.view(), &l, &mut u);
    let normalizer = 0.5 * idxs_x.len() as f64 * TWO_PI.ln()
        + l.diag()
            .iter()
            .skip(idxs_y.len())
            .map(|v| v.ln())
            .sum::<f64>()
        + model.log_units(idxs_x);
    Ok(Array2::from_shape_fn((1, data.ncols()), |(_, t)| {
        normalizer
            + (idxs_y.len()..order.len())
                .map(|i| (0.5 * u[[i, t]]) * u[[i, t]])
                .sum::<f64>()
    }))
}

pub fn mutual_information(idxs_x: &[usize], idxs_y: &[usize], cov: &ArrayView2<f64>) -> f64 {
    conditional_mutual_information(idxs_x, idxs_y, &[], cov)
}

pub fn local_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Array2<f64>, String> {
    local_conditional_mutual_information(idxs_x, idxs_y, &[], data, cov)
}

// Order the variables as Z, X, Y. Preserve both (Z,X) and (Z,Y)
// marginals and remove just the residual cross covariance of X and Y.
fn make_conditionally_independent(model: &mut Array2<f64>, lp: &Array2<f64>, z: usize, nx: usize) {
    let y = z + nx;
    for i in z..y {
        for j in y..model.nrows() {
            let shared = (0..z).map(|k| lp[[i, k]] * lp[[j, k]]).sum::<f64>();
            model[[i, j]] = shared;
            model[[j, i]] = shared;
        }
    }
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    cov: &ArrayView2<f64>,
) -> f64 {
    // I(X;Y|Z) = D(P || P(Z)P(X|Z)P(Y|Z)). Put Z first so the shared
    // part of the X,Y covariance is the dot product of their Z columns.
    let order = [idxs_z, idxs_x, idxs_y].concat();
    if cov.nrows() != cov.ncols() || order.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    let model = submatrix(cov, &order);
    if let Some(law) = Innovations::new(&model, idxs_z.len()) {
        return law
            .conditional_ratio(&model, idxs_x.len(), None)
            .unwrap_or(f64::NAN);
    }
    if !crate::core_math::finite_symmetric(&model.view()) {
        return f64::NAN;
    }
    let Ok(lp) = covariance_cholesky(&model.view()) else {
        if crate::core_math::covariance_rank(&model.view()).is_err() {
            return f64::NAN;
        }
        let [x, y, z] = reduced_coordinates(cov, idxs_x, idxs_y, idxs_z);
        if x.len() + y.len() + z.len() == order.len() {
            // Both conditional marginals have full rank, but their joint
            // law is singular, so they share a continuous component.
            return f64::INFINITY;
        }
        return conditional_mutual_information(&x, &y, &z, cov);
    };
    let mut q = model.clone();
    make_conditionally_independent(&mut q, &lp, idxs_z.len(), idxs_x.len());
    if let Ok(lq) = covariance_cholesky(&q.view()) {
        return kl_from_factors(lp, &lq);
    }
    if idxs_z.is_empty() {
        let ny = idxs_y.len();
        let nx = idxs_x.len();
        let sub_y = submatrix(cov, idxs_y);
        if let (Ok(full), Ok(reduced)) = (
            crate::core_math::eliminate_covariance(&model.view(), model.nrows())
                .or_else(|_| crate::core_math::exact_factors(&model.view())),
            crate::core_math::eliminate_covariance(&sub_y.view(), ny)
                .or_else(|_| crate::core_math::exact_factors(&sub_y.view())),
        ) {
            return Innovations::ratio_against(&full, &reduced, 0, nx, None).unwrap_or(f64::NAN);
        }
    }
    f64::NAN
}

pub fn local_conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Array2<f64>, String> {
    Ok(crate::spectra::row(conditional_information_parts(
        idxs_x, idxs_y, idxs_z, data, cov,
    )?))
}

fn conditional_information_parts(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<Scores, String> {
    let model = LocalGaussian::new(data, cov)?;
    information_for(&model, idxs_x, idxs_y, idxs_z)
}

fn information_for(
    model: &LocalGaussian<'_>,
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
) -> Result<Scores, String> {
    let data = &model.data.view();
    let cov_ = &model.cov;
    let raw_order = [idxs_z, idxs_x, idxs_y].concat();
    crate::core_math::check_indices(data.nrows(), &[&raw_order])?;
    let mut z = Vec::with_capacity(idxs_z.len());
    for &i in idxs_z {
        if !z.contains(&i) {
            z.push(i);
        }
    }
    let mut x = Vec::with_capacity(idxs_x.len());
    for &i in idxs_x {
        if !z.contains(&i) && !x.contains(&i) {
            x.push(i);
        }
    }
    let mut y = Vec::with_capacity(idxs_y.len());
    for &i in idxs_y {
        if !z.contains(&i) && !y.contains(&i) {
            y.push(i);
        }
    }
    if x.is_empty() || y.is_empty() {
        if model.fitted {
            if raw_order
                .iter()
                .any(|&i| data.row(i).iter().any(|v| !v.is_finite()))
            {
                return Err("Gaussian observations must be finite".into());
            }
        } else {
            check_observed_support(data, &cov_.view(), &raw_order)?;
        }
        return Ok(vec![CompensatedSum::default(); data.ncols()]);
    }
    let idxs_x = x.as_slice();
    let idxs_y = y.as_slice();
    let idxs_z = z.as_slice();
    let order = [idxs_z, idxs_x, idxs_y].concat();
    let p = submatrix(&cov_.view(), &order);
    if let Some(law) = model
        .fitted_innovations(&order, &p, idxs_z.len())?
        .or_else(|| Innovations::new(&p, idxs_z.len()))
    {
        let residual = law.standardized(data, &order)?;
        let mut scores = vec![CompensatedSum::default(); data.ncols()];
        let mi = law.conditional_ratio(&p, idxs_x.len(), Some((&residual, &mut scores)))?;
        let mut revisit = Vec::new();
        for (t, col) in residual.columns().into_iter().enumerate() {
            let peak = col.iter().map(|x| x * x).fold(0.0, f64::max);
            if law.sample.is_none() && quadratic::unresolved(peak, scores[t].total()) {
                revisit.push(t);
            }
        }
        if !revisit.is_empty() {
            let reference = quadratic::Reference::Conditional {
                given: idxs_z.len(),
                inputs: idxs_x.len(),
            };
            let delta = quadratic::differences(
                &p.view(),
                reference,
                &subrows(data, &order).view(),
                &revisit,
            )?;
            for (t, value) in revisit.into_iter().zip(delta) {
                scores[t] = CompensatedSum::from(mi);
                scores[t] += value;
            }
        }
        return Ok(scores);
    }
    let Ok(lp) = (if model.fitted {
        crate::core_math::conservative_covariance_cholesky(&p.view())
    } else {
        covariance_cholesky(&p.view())
    }) else {
        if model.fitted {
            if let Some(fit) = model.pooled_measurements(&[idxs_x, idxs_y, idxs_z]) {
                return information_for(&fit, idxs_x, idxs_y, idxs_z);
            }
            return model.singular_information(idxs_x, idxs_y, idxs_z);
        }
        check_observed_support(data, &cov_.view(), &order)?;
        let [x, y, z] = reduced_coordinates(&cov_.view(), idxs_x, idxs_y, idxs_z);
        if x.len() + y.len() + z.len() == order.len() {
            return Ok(vec![CompensatedSum::from(f64::INFINITY); data.ncols()]);
        }
        return information_for(model, &x, &y, &z);
    };
    let mut q = p.clone();
    make_conditionally_independent(&mut q, &lp, idxs_z.len(), idxs_x.len());
    let selected = subrows(data, &order);
    match local_kl_parts(&p.view(), &q.view(), &selected.view()) {
        Ok(scores) => Ok(scores),
        Err(err) => {
            if !model.fitted && idxs_z.is_empty() {
                let ny = idxs_y.len();
                let nx = idxs_x.len();
                let sub_y = submatrix(&cov_.view(), idxs_y);
                let full = crate::core_math::eliminate_covariance(&p.view(), p.nrows())
                    .or_else(|_| crate::core_math::exact_factors(&p.view()))?;
                let reduced = crate::core_math::eliminate_covariance(&sub_y.view(), ny)
                    .or_else(|_| crate::core_math::exact_factors(&sub_y.view()))?;
                let residual =
                    if let Some(z) = empirical::supplied_observations(data, &order, &full, 0)? {
                        z
                    } else {
                        let mut x = subrows(data, &order);
                        if x.iter().any(|v| !v.is_finite()) {
                            return Err("Gaussian observations must be finite".into());
                        }
                        for mut row in x.rows_mut() {
                            let (origin, shift) = row_center(row.view());
                            row.mapv_inplace(|v| (v - origin) - shift);
                        }
                        full.whiten(&mut x);
                        x
                    };
                let mut scores = vec![CompensatedSum::default(); data.ncols()];
                let mi =
                    Innovations::ratio_against(&full, &reduced, 0, nx, Some((&residual, &mut scores)))?;
                let mut revisit = Vec::new();
                for (t, col) in residual.columns().into_iter().enumerate() {
                    let peak = col.iter().map(|x| x * x).fold(0.0, f64::max);
                    if quadratic::unresolved(peak, scores[t].total()) {
                        revisit.push(t);
                    }
                }
                if !revisit.is_empty() {
                    let reference = quadratic::Reference::Conditional {
                        given: 0,
                        inputs: nx,
                    };
                    let delta = quadratic::differences(
                        &p.view(),
                        reference,
                        &selected.view(),
                        &revisit,
                    )?;
                    for (t, value) in revisit.into_iter().zip(delta) {
                        scores[t] = CompensatedSum::from(mi);
                        scores[t] += value;
                    }
                }
                return Ok(scores);
            }
            Err(err)
        }
    }
}

// B = Lq⁻¹ Lp. The trace is ||B||² and the log
// determinant ratio is -2 sum(log Bii). Group the diagonal terms so
// neither a small shift nor weak dependence vanishes in a subtraction of d.
fn kl_from_factors(mut b: Array2<f64>, lq: &Array2<f64>) -> f64 {
    let mut sum = 0.0;
    for i in 0..b.nrows() {
        for j in 0..i {
            let prev = (j..i).map(|k| lq[[i, k]] * b[[k, j]]).sum::<f64>();
            let bij = (b[[i, j]] - prev) / lq[[i, i]];
            b[[i, j]] = bij;
            sum += 0.5 * bij * bij;
        }
        let scale = b[[i, i]] / lq[[i, i]];
        let log_scale = || b[[i, i]].ln() - lq[[i, i]].ln();
        let x = scale - 1.0;
        sum += if x.abs() < 1e-4 {
            // Taylor series of (1+x)^2 - 1 - 2 log(1+x) through x^6.
            x * x * (1.0 + x * (-1.0 / 3.0 + x * (0.25 + x * (-0.2 + x / 6.0))))
        } else if scale < 0.5 {
            0.5 * scale * scale
                - 0.5
                - if scale.is_normal() {
                    scale.ln()
                } else {
                    log_scale()
                }
        } else {
            0.5 * x * x + (x - x.ln_1p())
        };
        b[[i, i]] = scale;
        if !sum.is_finite() {
            return f64::INFINITY;
        }
    }
    sum
}

// W = Lq⁻¹ (P-Q) Lq⁻ᵀ. For nearby models, subtract the *covariances*
// before factoring, since even different variances can have the same
// rounded square root. Use the usual Cholesky formula away from identity.
fn small_covariance_change(
    p: &ArrayView2<f64>,
    q: &ArrayView2<f64>,
    lq: &Array2<f64>,
) -> Option<(Array2<f64>, f64)> {
    if p.indexed_iter()
        .any(|((i, j), v)| (v - q[[i, j]]).abs() > 0.01 * q[[i, i]].sqrt() * q[[j, j]].sqrt())
    {
        return None;
    }
    standardized_change(p, q, lq, None)
}

fn standardized_change(
    p: &ArrayView2<f64>,
    q: &ArrayView2<f64>,
    lq: &Array2<f64>,
    exact_delta: Option<&Array2<f64>>,
) -> Option<(Array2<f64>, f64)> {
    let w = if let Some(f) = crate::core_math::CovarianceFactors::for_residuals(q, lq) {
        // W = D^(-1/2) B^(-1) Δ B^(-T) D^(-1/2) in binary units.
        // Keep both low parts through both solves. Rounding the first
        // solve can make even Δ proportional to Q look anisotropic.
        let mut a = Array2::from_shape_fn(q.dim(), |(i, j)| {
            let d = match exact_delta {
                Some(delta) => CompensatedSum::from(delta[[i, j]]),
                None => CompensatedSum::from(p[[i, j]]).subtract(q[[i, j]].into()),
            };
            let (x, y) = (f.units[i], f.units[j]);
            d.divided(x.min(y)).divided(x.max(y))
        });
        let mut residual = vec![CompensatedSum::default(); q.nrows()];
        for _ in 0..2 {
            for mut col in a.columns_mut() {
                for i in 0..col.len() {
                    residual[i] = empirical::innovation(&f, col[i], &residual[..i]);
                    col[i] = residual[i];
                }
            }
            a.swap_axes(0, 1);
        }
        let roots = f.work.diag().mapv(|x| x.total().sqrt());
        Array2::from_shape_fn(q.dim(), |(i, j)| {
            a[[i.max(j), i.min(j)]].total() / (roots[i] * roots[j])
        })
    } else {
        let inv = crate::core_math::invert_lower_triangular(&lq.view()).ok()?;
        let delta;
        let change = match exact_delta {
            Some(d) => d,
            None => {
                delta = p - q;
                &delta
            }
        };
        inv.dot(change).dot(&inv.t())
    };
    let norm = w.iter().map(|x| x * x).sum::<f64>();
    if !norm.is_finite() || norm > 1e-4 {
        return None;
    }
    // KL with a common mean is 1/2 sum(lambda - log(1+lambda)).
    let (values, _) = crate::core_math::jacobi_symmetric_eigen(&w.view());
    let kl = 0.5
        * values
            .into_iter()
            .map(crate::core_math::log1p_remainder)
            .sum::<f64>();
    Some((w, kl))
}

fn whiten_covariance(c: &ArrayView2<f64>, l: &Array2<f64>, x: &mut Array2<f64>) {
    if let Some(f) = crate::core_math::CovarianceFactors::for_residuals(c, l) {
        f.whiten(x);
    } else {
        whiten(l, x);
    }
}

fn whiten(l: &Array2<f64>, x: &mut Array2<f64>) {
    for mut column in x.columns_mut() {
        for i in 0..column.len() {
            for j in 0..i {
                column[i] -= l[[i, j]] * column[j];
            }
            column[i] /= l[[i, i]];
        }
    }
}

pub fn kullback_leibler_divergence(
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    mu_posterior: Option<&ArrayView1<f64>>,
    mu_prior: Option<&ArrayView1<f64>>,
) -> Result<f64, String> {
    let k = cov_posterior.nrows();
    if cov_prior.dim() != (k, k)
        || cov_posterior.ncols() != k
        || mu_posterior.is_some_and(|m| m.len() != k || m.iter().any(|v| !v.is_finite()))
        || mu_prior.is_some_and(|m| m.len() != k || m.iter().any(|v| !v.is_finite()))
    {
        return Err("Gaussian KL needs matching dimensions and finite means".into());
    }
    if !crate::core_math::finite_symmetric(cov_posterior)
        || !crate::core_math::finite_symmetric(cov_prior)
    {
        return Err("Gaussian KL needs finite, symmetric covariance matrices".into());
    }
    let lp = covariance_cholesky(cov_posterior)?;
    let lq = covariance_cholesky(cov_prior)?;
    // Halve both means before subtracting opposite large values.
    let mut scale = 0.5;
    let d = match (mu_posterior, mu_prior) {
        (Some(mp), Some(mq)) => {
            let mut dx = mq.to_owned() - mp.to_owned();
            if dx.iter().any(|v| !v.is_finite()) {
                dx = mq.mapv(|v| 0.5 * v) - mp.mapv(|v| 0.5 * v);
                scale = 2.0;
            }
            Some(dx)
        }
        (Some(mp), None) => Some(-mp.to_owned()),
        (None, Some(mq)) => Some(mq.to_owned()),
        (None, None) => None,
    };
    let shift = d.map_or(0.0, |diff| {
        let mut u = diff.insert_axis(ndarray::Axis(1));
        whiten_covariance(cov_prior, &lq, &mut u);
        u.iter().map(|&x| (scale * x) * x).sum::<f64>()
    });
    let kl = small_covariance_change(cov_posterior, cov_prior, &lq)
        .map_or_else(|| kl_from_factors(lp, &lq), |(_, value)| value);
    Ok(kl + shift)
}

pub fn local_kullback_leibler_divergence(
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    data: &ArrayView2<f64>,
) -> Result<Array2<f64>, String> {
    Ok(crate::spectra::row(local_kl_parts(
        cov_posterior,
        cov_prior,
        data,
    )?))
}

/// Score two Gaussian fits on the observations of the posterior fit.
/// Its empirical first and second moments coincide with the fitted ones,
/// so the analytic KL is the mean even when the local scores cancel.
pub(crate) fn fitted_kl_parts(
    p: &ArrayView2<f64>,
    q: &ArrayView2<f64>,
    data: &ArrayView2<f64>,
    mu_p_minus_q: &ArrayView1<f64>,
    exact_delta: Option<&Array2<f64>>,
) -> Result<(Scores, f64), String> {
    let lq = covariance_cholesky(q)?;
    let change = exact_delta.and_then(|d| standardized_change(p, q, &lq, Some(d)));
    let mut mean = if let Some((_, kl)) = &change {
        *kl
    } else {
        kullback_leibler_divergence(p, q, None, None)?
    };
    let mut scores = local_kl_with_change(p, q, data, change)?;
    if mu_p_minus_q.iter().any(|&v| v != 0.0) {
        let mut shift = mu_p_minus_q.to_owned().insert_axis(ndarray::Axis(1));
        whiten_covariance(q, &lq, &mut shift);
        mean += shift.iter().map(|&v| 0.5 * v * v).sum::<f64>();
        let mut u = data.to_owned();
        for mut row in u.rows_mut() {
            let (origin, correction) = row_center(row.view());
            row.mapv_inplace(|v| (v - origin) - correction);
        }
        whiten_covariance(q, &lq, &mut u);
        for (t, s) in scores.iter_mut().enumerate() {
            for (i, &v) in shift.iter().enumerate() {
                *s += 0.5 * v * v;
                *s += v * u[[i, t]];
            }
        }
    }
    Ok((scores, mean))
}

fn local_kl_parts(
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    data: &ArrayView2<f64>,
) -> Result<Scores, String> {
    local_kl_with_change(cov_posterior, cov_prior, data, None)
}

fn local_kl_with_change(
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    data: &ArrayView2<f64>,
    change: Option<(Array2<f64>, f64)>,
) -> Result<Scores, String> {
    let (k, n) = data.dim();
    if n == 0
        || data.iter().any(|v| !v.is_finite())
        || [cov_prior, cov_posterior]
            .iter()
            .any(|c| c.dim() != (k, k) || !crate::core_math::finite_symmetric(c))
    {
        return Err(
            "Gaussian local KL needs finite samples and matching symmetric covariances".into(),
        );
    }
    let lp = covariance_cholesky(cov_posterior)?;
    let lq = covariance_cholesky(cov_prior)?;
    if change.is_none() && cov_posterior == cov_prior {
        return Ok(vec![CompensatedSum::default(); n]);
    }
    let mut u = data.to_owned();
    for mut row in u.rows_mut() {
        let (origin, shift) = row_center(row.view());
        row.mapv_inplace(|x| (x - origin) - shift);
    }
    let whiten_centered =
        |cov: &ArrayView2<f64>, l: &Array2<f64>, z: &mut Array2<f64>| -> Result<(), String> {
            if let Some(f) = crate::core_math::CovarianceFactors::for_residuals(cov, l) {
                let ids: Vec<_> = (0..k).collect();
                if let Some(values) = empirical::supplied_observations(data, &ids, &f, 0)? {
                    *z = values;
                } else {
                    f.whiten(z);
                }
            } else {
                whiten(l, z);
            }
            Ok(())
        };
    let mut revisit = Vec::new();
    let exact = change.is_some();
    let change = change.or_else(|| small_covariance_change(cov_posterior, cov_prior, &lq));
    let (mut out, normalizer) = if let Some((w, kl)) = change {
        // For u = Lq⁻¹(x - mean), I-(I+W)⁻¹ = W-W(I+W)⁻¹W.
        // Center the first-order term analytically to retain the quadratic
        // signal at observations where the first-order term vanishes.
        whiten_centered(cov_prior, &lq, &mut u)?;
        let mut wu = w.dot(&u);
        let mut out = vec![CompensatedSum::from(kl); n];
        let l = crate::core_math::cholesky_lower(&(&w + Array2::<f64>::eye(k)).view())?;
        for t in 0..n {
            for i in 0..k {
                out[t] += 0.5 * (u[[i, t]] * wu[[i, t]] - w[[i, i]]);
            }
        }
        whiten(&l, &mut wu);
        for (t, s) in out.iter_mut().enumerate() {
            for &v in wu.column(t) {
                *s += -0.5 * v * v;
            }
            let peak = u.column(t).iter().map(|x| x * x).fold(0.0, f64::max);
            if !exact && quadratic::unresolved(peak, s.total()) {
                revisit.push(t);
            }
        }
        let mut log_ratio = CompensatedSum::from(kl);
        for &v in w.diag() {
            log_ratio += -0.5 * v;
        }
        (out, log_ratio)
    } else {
        let mut v = u.clone();
        whiten_centered(cov_prior, &lq, &mut u)?;
        whiten_centered(cov_posterior, &lp, &mut v)?;
        let mut log_ratio = CompensatedSum::default();
        for i in 0..k {
            let ratio = lq[[i, i]] / lp[[i, i]];
            log_ratio += if ratio.is_normal() {
                ratio.ln()
            } else {
                lq[[i, i]].ln() - lp[[i, i]].ln()
            };
        }
        let mut out = vec![log_ratio; n];
        for t in 0..n {
            let mut peak = 0.0_f64;
            for i in 0..k {
                let (a, b) = (u[[i, t]], v[[i, t]]);
                peak = peak.max(a * a).max(b * b);
                if (a.abs() - b.abs()).abs() < 0.5 * a.abs().max(b.abs()) {
                    out[t] += 0.5 * (a - b) * (a + b);
                } else {
                    out[t] += 0.5 * a * a;
                    out[t] += -0.5 * b * b;
                }
            }
            if quadratic::unresolved(peak, out[t].total()) {
                revisit.push(t);
            }
        }
        (out, log_ratio)
    };
    if !revisit.is_empty() {
        let reference = quadratic::Reference::Prior(*cov_prior);
        let delta = quadratic::differences(cov_posterior, reference, data, &revisit)?;
        for (t, value) in revisit.into_iter().zip(delta) {
            out[t] = normalizer;
            out[t] += value;
        }
    }
    Ok(out)
}

// =========================================================================
// Multivariate MI (nats)
// =========================================================================

pub fn total_correlation(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if cov.nrows() != cov.ncols() || idxs_.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    if idxs_
        .iter()
        .any(|&i| !cov[[i, i]].is_finite() || cov[[i, i]] < 0.0)
    {
        return f64::NAN;
    }
    if idxs_.iter().any(|&i| cov[[i, i]] == 0.0) {
        let c = submatrix(cov, &idxs_);
        if !crate::core_math::finite_symmetric(&c.view())
            || crate::core_math::covariance_rank(&c.view()).is_err()
        {
            return f64::NAN;
        }
        let active: Vec<_> = idxs_.into_iter().filter(|&i| cov[[i, i]] > 0.0).collect();
        return total_correlation(cov, Some(&active));
    }
    if idxs_.len() <= 1 {
        return 0.0;
    }
    let selected = submatrix(cov, &idxs_);
    if !crate::core_math::finite_symmetric(&selected.view()) {
        return f64::NAN;
    }
    // Do not round a nearly singular covariance to a correlation
    // matrix before factoring. The last bits of the original entries
    // may determine the entire conditional variance.
    let Ok(l) = covariance_cholesky(&selected.view()) else {
        return -covariance_logdet(&selected.view()) / 2.0;
    };
    // R² for the regression on preceding coordinates is the sum of the
    // squared off-diagonal entries in the corresponding Cholesky row.
    (1..l.nrows())
        .map(|i| {
            let std = selected[[i, i]].sqrt();
            let r2 = (0..i).map(|j| (l[[i, j]] / std).powi(2)).sum::<f64>();
            if r2 < 0.5 {
                -0.5 * (-r2).ln_1p()
            } else {
                -(l[[i, i]] / std).ln()
            }
        })
        .sum()
}

pub fn local_total_correlation(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let model = LocalGaussian::new(data, cov)?;
    total_correlation_for(&model, &idxs_)
}

fn total_correlation_for(
    model: &LocalGaussian<'_>,
    idxs_: &[usize],
) -> Result<Array2<f64>, String> {
    let data = &model.data.view();
    let cov_ = &model.cov;
    if idxs_.iter().any(|&i| i >= data.nrows()) || data.ncols() == 0 {
        return Err("Invalid index or empty Gaussian sample".into());
    }
    if idxs_.len() <= 1 {
        if let Some(&i) = idxs_.first() {
            let var = cov_[[i, i]];
            let row = data.row(i);
            if !var.is_finite()
                || var < 0.0
                || row.iter().any(|v| !v.is_finite())
                || (var == 0.0 && row.iter().any(|&v| v != row[0]))
            {
                return Err("Expected finite observations supported by the Gaussian law".into());
            }
        }
        return Ok(Array2::zeros((1, data.ncols())));
    }
    let p = submatrix(&cov_.view(), idxs_);
    let factor = if model.fitted {
        crate::core_math::conservative_covariance_cholesky(&p.view())
    } else {
        covariance_cholesky(&p.view())
    };
    if let Some(scores) = model.fitted_tc(idxs_, &p, factor.as_ref().ok())? {
        return Ok(scores);
    }
    if factor.is_err() {
        if !model.fitted {
            check_observed_support(data, &cov_.view(), idxs_)?;
        }
        let active: Vec<_> = idxs_
            .iter()
            .copied()
            .filter(|&i| cov_[[i, i]] > 0.0)
            .collect();
        if active.len() < idxs_.len() {
            return total_correlation_for(model, &active);
        }
        return Ok(Array2::from_elem((1, data.ncols()), f64::INFINITY));
    }
    let q = Array2::from_diag(&p.diag());
    local_kullback_leibler_divergence(&p.view(), &q.view(), &subrows(data, idxs_).view())
}

/// Verify that `idxs[a]` and `idxs[b]` are genuinely proportional across
/// every column of `cov` in normalized correlation units. Rejects
/// near-collinear triples such as `(Z, W, Z + 2^-26 * W)` whose pairwise
/// Cholesky fails while cross-correlations differ materially from `a`.
fn is_proportional_pair(cov: &ArrayView2<f64>, idxs: &[usize], a: usize, b: usize) -> bool {
    let (ia, ib) = (idxs[a], idxs[b]);
    let (va, vb) = (cov[[ia, ia]], cov[[ib, ib]]);
    if !(va > 0.0 && vb > 0.0) {
        return false;
    }
    let (sa, sb) = (va.sqrt(), vb.sqrt());
    let r_ab = (cov[[ia, ib]] / sa.min(sb)) / sa.max(sb);
    if (r_ab.abs() - 1.0).abs() > 16.0 * f64::EPSILON {
        return false;
    }
    let sign = r_ab.signum();
    for &ij in idxs {
        let vj = cov[[ij, ij]];
        if vj == 0.0 {
            if cov[[ia, ij]] != 0.0 || cov[[ib, ij]] != 0.0 {
                return false;
            }
            continue;
        }
        let sj = vj.sqrt();
        let r_aj = (cov[[ia, ij]] / sa.min(sj)) / sa.max(sj);
        let r_bj = (cov[[ib, ij]] / sb.min(sj)) / sb.max(sj);
        if (r_bj - sign * r_aj).abs() > 16.0 * f64::EPSILON {
            return false;
        }
    }
    true
}

/// Certify an exact rational basis of the right kernel over the original
/// binary64 entries. Returns `None` if the matrix is asymmetric, non-finite,
/// or strictly indefinite; returns `Some(vec![])` if strictly positive definite.
fn exact_covariance_kernel(
    cov: &ArrayView2<f64>,
    active: &[usize],
) -> Option<Vec<Vec<num_bigint::BigInt>>> {
    use crate::core_math::moments::Row;
    use num_bigint::BigInt;
    use num_traits::{Signed, Zero};

    let n = active.len();
    let mut seen = vec![false; n];
    let mut kernel: Vec<Vec<BigInt>> = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut block = vec![start];
        seen[start] = true;
        let mut next = 0;
        while next < block.len() {
            let i = active[block[next]];
            next += 1;
            for (p, &j) in active.iter().enumerate() {
                let x = cov[[i, j]];
                if !x.is_finite() || x != cov[[j, i]] {
                    return None;
                }
                if x != 0.0 && !seen[p] {
                    block.push(p);
                    seen[p] = true;
                }
            }
        }
        if block.len() == 1 {
            let v = cov[[active[start], active[start]]];
            if !v.is_finite() || v < 0.0 {
                return None;
            }
            if v == 0.0 {
                let mut rel = vec![BigInt::zero(); n];
                rel[start] = BigInt::from(1u8);
                kernel.push(rel);
            }
            continue;
        }
        // Positive row scaling leaves the right kernel and pivot signs
        // unchanged. Row uses a separate exact power of two for each row.
        let ids: Vec<_> = block.iter().map(|&i| active[i]).collect();
        let c = submatrix(cov, &ids);
        let mut a: Vec<_> = c
            .rows()
            .into_iter()
            .map(|r| Row::new(r).into_weights().0)
            .collect();
        let mut prev = BigInt::from(1u8);
        for k in 0..block.len() {
            let (before, tail) = a.split_at_mut(k);
            let (row, after) = tail.split_first_mut()?;
            let pivot = &row[k];
            if pivot.is_negative() {
                return None;
            }
            if pivot.is_zero() {
                // In a PSD Schur complement a zero diagonal implies a zero row.
                if row[k + 1..].iter().any(|x| !x.is_zero()) {
                    return None;
                }
                // Back-substitute only for a dependent column. Scaling the
                // free variable by the last nonzero principal determinant
                // makes every coefficient integral by Cramer's rule.
                let mut relation = vec![BigInt::zero(); k + 1];
                relation[k].clone_from(&prev);
                for (i, r) in before.iter().enumerate().rev() {
                    if r[i].is_zero() {
                        continue;
                    }
                    let sum: BigInt = r[i + 1..=k]
                        .iter()
                        .zip(&relation[i + 1..])
                        .map(|(x, y)| x * y)
                        .sum();
                    if !sum.is_zero() {
                        if !(&sum % &r[i]).is_zero() {
                            return None;
                        }
                        relation[i] = -sum / &r[i];
                    }
                }
                let mut full_vec = vec![BigInt::zero(); n];
                for (j, coeff) in relation.into_iter().enumerate() {
                    full_vec[block[j]] = coeff;
                }
                kernel.push(full_vec);
                continue;
            }
            // Fraction-free elimination. The minor identity makes each
            // division exact, including after skipped zero pivots.
            for r in after {
                let (left, right) = r.split_at_mut(k + 1);
                for (x, y) in right.iter_mut().zip(&row[k + 1..]) {
                    *x = (&*x * pivot - &left[k] * y) / &prev;
                }
            }
            prev.clone_from(pivot);
        }
    }
    Some(kernel)
}

/// Certify rank and the support of the nullspace over the original binary64
/// entries. Only used after the usual Cholesky test has flagged a singular
/// covariance. Independent blocks contribute additively to the nullity.
fn exact_covariance_nullspace(
    cov: &ArrayView2<f64>,
    active: &[usize],
) -> Option<(usize, Vec<usize>)> {
    use num_traits::Zero;
    let kernel = exact_covariance_kernel(cov, active)?;
    let n = active.len();
    let indices = (0..n)
        .filter(|&col| kernel.iter().any(|row| !row[col].is_zero()))
        .collect();
    Some((kernel.len(), indices))
}

/// Compute the nullity `d` and dependent active indices (in `0..active.len()`)
/// of a single PSD covariance block in O(m^2) memory and permutation-invariant
/// canonical row order. Returns `None` if full rank or if the spectrum /
/// nullspace support is borderline. The last field records whether the
/// relation was certified on the supplied binary64 values.
fn correlation_nullspace(
    cov: &ArrayView2<f64>,
    active: &[usize],
) -> Option<(usize, Vec<usize>, bool)> {
    let m = active.len();
    if m < 2 {
        return None;
    }
    let scales: Vec<f64> = active.iter().map(|&id| cov[[id, id]].sqrt()).collect();
    let units: Vec<f64> = scales
        .iter()
        .map(|&s| crate::core_math::binary_unit(s))
        .collect();
    let mut corr = Array2::<f64>::zeros((m, m));
    for i in 0..m {
        corr[[i, i]] = 1.0;
        for j in 0..i {
            let (a, b) = (scales[i], scales[j]);
            let entry = cov[[active[i], active[j]]].midpoint(cov[[active[j], active[i]]]);
            let r = (entry / a.min(b)) / a.max(b);
            if !r.is_finite() {
                return None;
            }
            corr[[i, j]] = r;
            corr[[j, i]] = r;
        }
    }
    let certify = |needed: bool| {
        if !needed {
            return None;
        }
        exact_covariance_nullspace(cov, active).filter(|&(d, _)| d > 0)
    };
    // Keep the quadratic fast path for proportional channels. A nonzero
    // minor, even one below the usual rounding tolerance, can be evidence
    // of another direction in an exactly singular covariance.
    let signs: Vec<f64> = (0..m).map(|i| corr[[0, i]].signum()).collect();
    let all_near_one = (0..m)
        .all(|i| (0..=i).all(|j| (corr[[i, j]] - signs[i] * signs[j]).abs() <= 4.0 * f64::EPSILON));
    if all_near_one {
        let mut nonzero_minor = false;
        let rounded_rank_one = (0..m).all(|i| {
            let ui = units[i];
            let a = crate::core_math::CompensatedSum::from((cov[[active[i], active[i]]] / ui) / ui);
            (0..i).all(|j| {
                let uj = units[j];
                let b =
                    crate::core_math::CompensatedSum::from((cov[[active[j], active[j]]] / uj) / uj);
                let entry = cov[[active[i], active[j]]].midpoint(cov[[active[j], active[i]]]);
                let c = crate::core_math::CompensatedSum::from((entry / ui.min(uj)) / ui.max(uj));
                let ab = a.times(b);
                let minor = ab.subtract(c.times(c)).total();
                nonzero_minor |= minor != 0.0;
                let ab_val = ab.total();
                minor.is_finite()
                    && minor >= -2.0 * f64::EPSILON * ab_val
                    && minor < 1.875 * f64::EPSILON * ab_val
            })
        });
        if let Some((d, support)) = certify(nonzero_minor) {
            return Some((d, support, true));
        }
        return if rounded_rank_one {
            Some((m - 1, (0..m).collect(), !nonzero_minor))
        } else {
            None
        };
    }
    // Canonicalize row order by permutation-invariant sorted row profiles so
    // Jacobi rotation rounding cannot depend on variable ordering.
    let norm_bits = |v: f64| (if v == 0.0 { 0.0 } else { v }).to_bits();
    let keys: Vec<(Vec<u64>, Vec<u64>)> = (0..m)
        .map(|i| {
            let mut abs_row: Vec<f64> = (0..m).map(|j| corr[[i, j]].abs()).collect();
            abs_row.sort_unstable_by(f64::total_cmp);
            let mut signed_row: Vec<f64> = (0..m).map(|j| corr[[i, j]]).collect();
            signed_row.sort_unstable_by(f64::total_cmp);
            (
                abs_row.into_iter().map(norm_bits).collect(),
                signed_row.into_iter().map(norm_bits).collect(),
            )
        })
        .collect();
    let mut canon: Vec<usize> = (0..m).collect();
    canon.sort_unstable_by(|&a, &b| keys[a].cmp(&keys[b]));
    let corr_canon = Array2::from_shape_fn((m, m), |(a, b)| corr[[canon[a], canon[b]]]);
    let (evals, evecs) = crate::core_math::jacobi_symmetric_eigen(&corr_canon.view());
    let max_eval = evals.iter().copied().fold(0.0, f64::max);
    if !(max_eval > 0.0) {
        return None;
    }
    let neg_limit = 4.0 * f64::EPSILON * (m as f64) * max_eval;
    let zero_limit = 3.5 * f64::EPSILON * ((m as f64) * max_eval).sqrt();
    let pos_limit = 64.0 * zero_limit;
    let mut null_cols = Vec::new();
    let mut min_pos_eval = f64::INFINITY;
    let mut borderline_eval = false;
    for (col, &ev) in evals.iter().enumerate() {
        if ev < -neg_limit {
            return None;
        }
        if ev <= zero_limit {
            null_cols.push(col);
        } else if ev < pos_limit {
            borderline_eval = true;
        } else {
            min_pos_eval = min_pos_eval.min(ev);
        }
    }
    let d = null_cols.len();
    // A small positive eigenvalue may already have rounded to zero. Accept
    // an exact singular PSD certificate without applying another cutoff to
    // its pivots. A rounded Gram matrix can be full rank or even slightly
    // indefinite, in which case retain the existing numerical rank policy.
    if let Some((exact_d, support)) = certify(borderline_eval || d >= 2) {
        return Some((exact_d, support, true));
    }
    if borderline_eval || d == 0 || d >= m - 1 || !min_pos_eval.is_finite() {
        return None;
    }
    // Use linear nullspace row norms against the Davis-Kahan perturbation floor
    // so genuinely dependent coordinates with small linear loadings (e.g. 1e-7)
    // are never dropped by squaring.
    let cond = max_eval / min_pos_eval;
    let noise_floor = 3.0 * f64::EPSILON * (m as f64).sqrt() * cond;
    let dep_floor = 16.0 * noise_floor;
    if !dep_floor.is_finite() || dep_floor >= 0.1 {
        return None;
    }
    let mut dep_canon = Vec::new();
    let mut ind_canon = Vec::new();
    for c in 0..m {
        let row_norm = null_cols
            .iter()
            .map(|&col| evecs[[c, col]].powi(2))
            .sum::<f64>()
            .sqrt();
        if row_norm > dep_floor {
            dep_canon.push(c);
        } else if row_norm > noise_floor {
            return None;
        } else {
            ind_canon.push(c);
        }
    }
    // Cross-check every excluded coordinate directly against the raw correlation
    // block so weak couplings near the noise floor (e.g. 2^-48) never silently drop.
    if !ind_canon.is_empty() {
        let res_limit = 2.0 * f64::EPSILON * (m as f64) * cond.min(4.0);
        for &c in &ind_canon {
            let mut res_sq = 0.0_f64;
            for &col in &null_cols {
                let mut dot = 0.0_f64;
                for &a in &dep_canon {
                    dot += corr_canon[[c, a]] * evecs[[a, col]];
                }
                res_sq += dot * dot;
            }
            if !res_sq.is_finite() || res_sq.sqrt() > res_limit {
                return None;
            }
        }
    }
    let mut dep: Vec<usize> = dep_canon.into_iter().map(|c| canon[c]).collect();
    dep.sort_unstable();
    Some((d, dep, false))
}

fn tc_finite_pseudodet(cov: &ArrayView2<f64>, ids: &[usize]) -> Result<f64, String> {
    let act: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&id| cov[[id, id]] > 0.0)
        .collect();
    if act.len() <= 1 {
        return Ok(0.0);
    }
    let mat = submatrix(cov, &act);
    let sup = crate::core_math::Support::new(&mat.view())?;
    let sum_diag: f64 = act.iter().map(|&id| cov[[id, id]].ln()).sum();
    Ok(0.5 * (sum_diag - sup.log_pdet(None)))
}

// The same rank decision applies to global values and to local scores
// evaluated on the support of a supplied Gaussian law.
enum SuppliedDelta {
    Limit(f64),
    Copy(usize, usize),
    ExactCopy(Vec<usize>),
    FinitePart,
}

fn divergent_delta(k: usize, nullity: usize, involved: usize) -> f64 {
    // Every involved coordinate removes one power of the regularizer
    // from a leave-one-out determinant. A tie with multiple relations
    // leaves a perturbation-dependent finite part.
    match involved.cmp(&k.saturating_mul(nullity)) {
        std::cmp::Ordering::Greater => f64::INFINITY,
        std::cmp::Ordering::Less => f64::NEG_INFINITY,
        std::cmp::Ordering::Equal => f64::NAN,
    }
}

fn supplied_delta(cov: &ArrayView2<f64>, ids: &[usize], k: usize) -> SuppliedDelta {
    use SuppliedDelta::{Copy, ExactCopy, FinitePart, Limit};

    // Constant coordinates stay fixed. All positions below refer to
    // the selected list, which can include a repeated coordinate.
    let active: Vec<_> = (0..ids.len())
        .filter(|&p| cov[[ids[p], ids[p]]] > 0.0)
        .collect();
    let variables: Vec<_> = active.iter().map(|&p| ids[p]).collect();
    let relations = correlation_nullspace(cov, &variables);
    if let Some((d @ 2.., dep, true)) = &relations {
        // Deleting one channel cannot remove two independent relations.
        // An exact certificate saves a factorization for every deletion.
        return Limit(divergent_delta(k, *d, dep.len()));
    }

    // For rounded models, cross-check the numerical rank against the
    // actual leave-one-out solves. Keep only the indices of full-rank sets.
    let mut finite = Vec::new();
    for &i in &active {
        let rem: Vec<_> = active
            .iter()
            .filter(|&&j| j != i)
            .map(|&j| ids[j])
            .collect();
        if crate::core_math::conservative_covariance_cholesky(&submatrix(cov, &rem).view()).is_ok()
        {
            finite.push(i);
            if finite.len() > k {
                return Limit(f64::INFINITY);
            }
        }
    }
    let Some((d, dep, exact)) = relations else {
        return Limit(f64::NAN);
    };
    if d >= 2 && finite.is_empty() {
        return Limit(divergent_delta(k, d, dep.len()));
    }
    if d != 1 || dep.len() < 2 {
        return Limit(f64::NAN);
    }
    let positions: Vec<_> = dep.iter().map(|&i| active[i]).collect();
    if positions != finite {
        // A genuine copy and a very close third channel can make both
        // reduced Cholesky solves fail. Only an exact PSD certificate
        // identifies a unique pair in that case.
        if exact && dep.len() == 2 && finite.iter().all(|i| positions.contains(i)) {
            if k > 2 {
                return Limit(f64::NEG_INFINITY);
            }
            let mut independent = vec![variables[dep[0]]];
            independent.extend(
                (0..variables.len())
                    .filter(|i| !dep.contains(i))
                    .map(|i| variables[i]),
            );
            return ExactCopy(independent);
        }
        return Limit(f64::NAN);
    }
    if positions.len() == 2 && !is_proportional_pair(cov, ids, positions[0], positions[1]) {
        return Limit(f64::NAN);
    }
    if positions.len() < k {
        return Limit(f64::NEG_INFINITY);
    }
    if k == 2 {
        return Copy(positions[0], positions[1]);
    }
    FinitePart
}

pub fn delta_k(k: i64, cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if let Some(fast) = delta::FastDelta::fit(k, cov, &idxs_) {
        return fast.mean();
    }
    let n = idxs_.len();
    let tc = total_correlation(cov, Some(&idxs_));
    // A nonconstant coordinate determined by the rest has infinite
    // MI with the rest. DTC contains that term plus nonnegative CMIs.
    // Thus DTC + (1-k) TC diverges for k <= 1, even if a leave-one-out
    // subset remains singular. For k >= 2 use the exact PSD limit theorem.
    if tc == f64::INFINITY {
        if k <= 1 {
            return tc;
        }
        if k == n as i64 {
            let mut sum_parts = 0.0;
            for i in 0..n {
                let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
                sum_parts += total_correlation(cov, Some(&rem));
            }
            return -sum_parts;
        }
        if k > n as i64 {
            return f64::NEG_INFINITY;
        }
        match supplied_delta(cov, &idxs_, k as usize) {
            SuppliedDelta::Limit(value) => return value,
            SuppliedDelta::ExactCopy(ids) => {
                return quadratic::copy_delta(cov, &ids, None).map_or(f64::NAN, |v| v[0]);
            }
            SuppliedDelta::Copy(a, b) => {
                let red_b: Vec<usize> = (0..n).filter(|&j| j != b).map(|j| idxs_[j]).collect();
                let red_a: Vec<usize> = (0..n).filter(|&j| j != a).map(|j| idxs_[j]).collect();
                let rest: Vec<usize> = (0..n)
                    .filter(|&j| j != a && j != b)
                    .map(|j| idxs_[j])
                    .collect();
                let val_b =
                    delta_k(2, cov, Some(&red_b)) - mutual_information(&[idxs_[a]], &rest, cov);
                let val_a =
                    delta_k(2, cov, Some(&red_a)) - mutual_information(&[idxs_[b]], &rest, cov);
                if val_b.is_finite()
                    && val_a.is_finite()
                    && (val_b - val_a).abs() <= 1e-9 * (1.0 + val_b.abs().max(val_a.abs()))
                {
                    return 0.5 * (val_b + val_a);
                }
                return f64::NAN;
            }
            SuppliedDelta::FinitePart => {}
        }
        let Ok(whole_tc) = tc_finite_pseudodet(cov, &idxs_) else {
            return f64::NAN;
        };
        let mut parts = 0.0;
        for i in 0..n {
            let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
            let Ok(v) = tc_finite_pseudodet(cov, &rem) else {
                return f64::NAN;
            };
            parts += v;
        }
        let val = (n as f64 - k as f64) * whole_tc - parts;
        return if val.is_finite() { val } else { f64::NAN };
    }
    if n >= 3 && tc.is_finite() {
        let sub = submatrix(cov, &idxs_);
        let components = crate::core_math::covariance_components(&sub.view());
        if components.len() > 1 {
            let mut total = CompensatedSum::default();
            for comp in components {
                if comp.len() >= 2 {
                    let block: Vec<usize> = comp.into_iter().map(|p| idxs_[p]).collect();
                    total += delta_k(k, cov, Some(&block));
                }
            }
            return total.total();
        }
        if n <= 16 && crate::core_math::is_certified_borderline_spd(&sub.view()) {
            if let Ok(vals) = quadratic::exact_delta_k(k, cov, &idxs_, None) {
                if vals[0].is_finite() {
                    return vals[0];
                }
            }
        }
    }
    let whole = (n as f64 - k as f64) * tc;
    let mut sum_parts = 0.0;
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        let part = total_correlation(cov, Some(&rem));
        if tc.is_finite() && !part.is_finite() && n <= 16 {
            if let Ok(vals) = quadratic::exact_delta_k(k, cov, &idxs_, None) {
                if vals[0].is_finite() {
                    return vals[0];
                }
            }
        }
        sum_parts += part;
    }
    whole - sum_parts
}

pub fn local_delta_k(
    k: i64,
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let model = LocalGaussian::new(data, cov)?;
    local_delta_k_for(k, &model, &idxs_)
}

fn local_tc_finite_for(
    model: &LocalGaussian<'_>,
    ids: &[usize],
    shape: (usize, usize),
) -> Result<Array2<f64>, String> {
    let act: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| model.cov[[i, i]] > 0.0)
        .collect();
    if act.len() <= 1 {
        return Ok(Array2::zeros(shape));
    }
    let mut sum = Array2::zeros(shape);
    for &i in &act {
        sum += &model.surprisal(&[i])?;
    }
    sum -= &model.surprisal(&act)?;
    Ok(sum)
}

fn local_delta_k_for(
    k: i64,
    model: &LocalGaussian<'_>,
    idxs_: &[usize],
) -> Result<Array2<f64>, String> {
    if let Some(scores) =
        delta::FastDelta::fit(k, &model.cov.view(), idxs_).and_then(|fast| fast.local(model, idxs_))
    {
        return Ok(scores);
    }
    let cov_ = &model.cov;
    let n = idxs_.len();
    let tc = total_correlation_for(model, idxs_)?;
    let singular = tc.iter().all(|&v| v == f64::INFINITY)
        && (model.fitted || total_correlation(&cov_.view(), Some(idxs_)) == f64::INFINITY);
    if singular {
        if k <= 1 {
            return Ok(tc);
        }
        if k == n as i64 {
            let mut sum_parts = Array2::<f64>::zeros(tc.raw_dim());
            for i in 0..n {
                let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
                sum_parts += &total_correlation_for(model, &rem)?;
            }
            return Ok(-sum_parts);
        }
        if k > n as i64 {
            return Ok(Array2::from_elem(tc.raw_dim(), f64::NEG_INFINITY));
        }
        let ku = k as usize;
        if model.fitted {
            // Resolve rank and nullspace support directly from centered observations
            // so weak innovations lost in the rounded covariance cannot flip synergy to redundancy.
            let active_pos: Vec<usize> = (0..n)
                .filter(|&p| cov_[[idxs_[p], idxs_[p]]] > 0.0)
                .collect();
            let active_ids: Vec<usize> = active_pos.iter().map(|&p| idxs_[p]).collect();
            let Some((d, dep_act)) = model.fitted_nullspace(&active_ids)? else {
                return Ok(Array2::from_elem(tc.raw_dim(), f64::NAN));
            };
            let order = dep_act.len() as isize - (k as isize) * (d as isize);
            if order > 0 {
                return Ok(Array2::from_elem(tc.raw_dim(), f64::INFINITY));
            }
            if order < 0 {
                return Ok(Array2::from_elem(tc.raw_dim(), f64::NEG_INFINITY));
            }
            if d == 1 && dep_act.len() == ku {
                if ku == 2 {
                    let (a, b) = (active_pos[dep_act[0]], active_pos[dep_act[1]]);
                    let red_b: Vec<usize> = (0..n).filter(|&j| j != b).map(|j| idxs_[j]).collect();
                    let red_a: Vec<usize> = (0..n).filter(|&j| j != a).map(|j| idxs_[j]).collect();
                    let rest: Vec<usize> = (0..n)
                        .filter(|&j| j != a && j != b)
                        .map(|j| idxs_[j])
                        .collect();
                    let red_b_tc = total_correlation_for(model, &red_b)?;
                    let red_a_tc = total_correlation_for(model, &red_a)?;
                    if red_b_tc.iter().any(|v| !v.is_finite())
                        || red_a_tc.iter().any(|v| !v.is_finite())
                    {
                        return Ok(Array2::from_elem(tc.raw_dim(), f64::NAN));
                    }
                    let cmi_b = information_for(model, &[idxs_[b]], &rest, &[idxs_[a]])?;
                    let cmi_a = information_for(model, &[idxs_[a]], &rest, &[idxs_[b]])?;
                    if cmi_b
                        .iter()
                        .chain(cmi_a.iter())
                        .any(|v| !v.total().is_finite() || v.total().abs() > 1e-12)
                    {
                        return Ok(Array2::from_elem(tc.raw_dim(), f64::NAN));
                    }
                    let val_b = local_delta_k_for(2, model, &red_b)?
                        - crate::spectra::row(information_for(model, &[idxs_[a]], &rest, &[])?);
                    let val_a = local_delta_k_for(2, model, &red_a)?
                        - crate::spectra::row(information_for(model, &[idxs_[b]], &rest, &[])?);
                    let agree = val_b.iter().zip(val_a.iter()).all(|(&vb, &va)| {
                        vb.is_finite()
                            && va.is_finite()
                            && (vb - va).abs() <= 1e-9 * (1.0 + vb.abs().max(va.abs()))
                    });
                    if agree {
                        return Ok((val_b + val_a) * 0.5);
                    }
                    return Ok(Array2::from_elem(tc.raw_dim(), f64::NAN));
                }
                let whole = local_tc_finite_for(model, idxs_, tc.dim())? * (n as f64 - k as f64);
                let mut sum_parts = Array2::<f64>::zeros(whole.raw_dim());
                for i in 0..n {
                    let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
                    sum_parts += &local_tc_finite_for(model, &rem, tc.dim())?;
                }
                return Ok(whole - sum_parts);
            }
            return Ok(Array2::from_elem(tc.raw_dim(), f64::NAN));
        }

        // The support check has already run in total_correlation_for.
        match supplied_delta(&cov_.view(), idxs_, ku) {
            SuppliedDelta::Limit(value) => return Ok(Array2::from_elem(tc.raw_dim(), value)),
            SuppliedDelta::ExactCopy(ids) => {
                let values = quadratic::copy_delta(&cov_.view(), &ids, Some(&model.data.view()))?;
                return Ok(Array1::from_vec(values).insert_axis(ndarray::Axis(0)));
            }
            SuppliedDelta::Copy(a, b) => {
                let red_b: Vec<usize> = (0..n).filter(|&j| j != b).map(|j| idxs_[j]).collect();
                let red_a: Vec<usize> = (0..n).filter(|&j| j != a).map(|j| idxs_[j]).collect();
                let rest: Vec<usize> = (0..n)
                    .filter(|&j| j != a && j != b)
                    .map(|j| idxs_[j])
                    .collect();
                let val_b = local_delta_k_for(2, model, &red_b)?
                    - crate::spectra::row(information_for(model, &[idxs_[a]], &rest, &[])?);
                let val_a = local_delta_k_for(2, model, &red_a)?
                    - crate::spectra::row(information_for(model, &[idxs_[b]], &rest, &[])?);
                let agree = val_b.iter().zip(val_a.iter()).all(|(&vb, &va)| {
                    vb.is_finite()
                        && va.is_finite()
                        && (vb - va).abs() <= 1e-9 * (1.0 + vb.abs().max(va.abs()))
                });
                if agree {
                    return Ok((val_b + val_a) * 0.5);
                }
                return Ok(Array2::from_elem(tc.raw_dim(), f64::NAN));
            }
            SuppliedDelta::FinitePart => {}
        }
        let whole = local_tc_finite_for(model, idxs_, tc.dim())? * (n as f64 - k as f64);
        let mut sum_parts = Array2::<f64>::zeros(whole.raw_dim());
        for i in 0..n {
            let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
            sum_parts += &local_tc_finite_for(model, &rem, tc.dim())?;
        }
        return Ok(whole - sum_parts);
    }
    if !model.fitted && n >= 3 && tc.iter().all(|v| v.is_finite()) {
        let sub = submatrix(&cov_.view(), idxs_);
        let components = crate::core_math::covariance_components(&sub.view());
        if components.len() > 1 {
            let mut total = Array2::<f64>::zeros(tc.raw_dim());
            for comp in components {
                if comp.len() >= 2 {
                    let block: Vec<usize> = comp.into_iter().map(|p| idxs_[p]).collect();
                    total += &local_delta_k_for(k, model, &block)?;
                }
            }
            return Ok(total);
        }
        if n <= 16 && crate::core_math::is_certified_borderline_spd(&sub.view()) {
            let vals = quadratic::exact_delta_k(k, &cov_.view(), idxs_, Some(&model.data.view()))?;
            return Ok(Array1::from_vec(vals).insert_axis(ndarray::Axis(0)));
        }
    }
    let whole = tc * (n as f64 - k as f64);
    let mut sum_parts = Array2::<f64>::zeros(whole.raw_dim());
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs_[j]).collect();
        let part = match total_correlation_for(model, &rem) {
            Ok(v) if v.iter().all(|x| x.is_finite()) => v,
            other => {
                if !model.fitted && n <= 16 && whole.iter().all(|x| x.is_finite()) {
                    if let Ok(vals) =
                        quadratic::exact_delta_k(k, &cov_.view(), idxs_, Some(&model.data.view()))
                    {
                        return Ok(Array1::from_vec(vals).insert_axis(ndarray::Axis(0)));
                    }
                }
                other?
            }
        };
        sum_parts += &part;
    }
    Ok(whole - sum_parts)
}

pub fn s_information(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    delta_k(0, cov, idxs)
}

pub fn local_s_information(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    local_delta_k(0, data, cov, idxs)
}

pub fn dual_total_correlation(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    delta_k(1, cov, idxs)
}

pub fn local_dual_total_correlation(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    local_delta_k(1, data, cov, idxs)
}

pub fn o_information(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    -delta_k(2, cov, idxs)
}

pub fn local_o_information(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    Ok(-local_delta_k(2, data, cov, idxs)?)
}

pub fn description_complexity(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let n = idxs.map(|s| s.len()).unwrap_or_else(|| cov.nrows());
    let dtc = dual_total_correlation(cov, idxs);
    if n == 0 {
        return if dtc.is_nan() { f64::NAN } else { 0.0 };
    }
    dtc / (n as f64)
}

pub fn local_description_complexity(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let n = idxs.map(|s| s.len()).unwrap_or_else(|| data.nrows());
    let dtc = local_delta_k(1, data, cov, idxs)?;
    if n == 0 {
        return Ok(dtc);
    }
    Ok(dtc / (n as f64))
}

fn exact_bigint_rank(kernel: &[Vec<num_bigint::BigInt>], cols: &[usize]) -> usize {
    use num_bigint::BigInt;
    use num_traits::Zero;

    let d = kernel.len();
    let m = cols.len();
    if d == 0 || m == 0 {
        return 0;
    }
    let mut a: Vec<Vec<BigInt>> = kernel
        .iter()
        .map(|row| cols.iter().map(|&c| row[c].clone()).collect())
        .collect();
    let mut rank = 0;
    let mut prev = BigInt::from(1u8);
    for col in 0..m {
        let Some(piv_rel) = (rank..d).find(|&r| !a[r][col].is_zero()) else {
            continue;
        };
        a.swap(rank, piv_rel);
        let pivot = a[rank][col].clone();
        for r in (rank + 1)..d {
            let factor = a[r][col].clone();
            for c in (col + 1)..m {
                a[r][c] = (&a[r][c] * &pivot - &factor * &a[rank][c]) / &prev;
            }
            a[r][col] = BigInt::zero();
        }
        prev = pivot;
        rank += 1;
        if rank == d {
            break;
        }
    }
    rank
}

fn tc_finite_pseudodet_rank(
    corr: &ArrayView2<f64>,
    ids: &[usize],
    rank: usize,
) -> Result<f64, String> {
    let k = ids.len();
    if k <= 1 || rank == 0 {
        return Ok(0.0);
    }
    if rank == 1 {
        return Ok(-0.5 * (k as f64).ln());
    }
    let sub = submatrix(corr, ids);
    let (mut evals, _) = crate::core_math::jacobi_symmetric_eigen(&sub.view());
    evals.sort_unstable_by(|a, b| b.total_cmp(a));
    if rank > evals.len() || evals[..rank].iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err("Rank-consistent pseudodeterminant failed".into());
    }
    let log_pdet: f64 = evals[..rank].iter().map(|v| v.ln()).sum();
    Ok(-0.5 * log_pdet)
}

enum SingularCoInfoPlan {
    ExactFullRank,
    Limit(f64),
    DropPos(usize),
    FinitePart(Vec<(Vec<usize>, usize)>),
}

fn singular_co_information_plan_from_kernel(
    n: usize,
    kernel: &[Vec<num_bigint::BigInt>],
) -> SingularCoInfoPlan {
    use num_traits::Zero;
    let d = kernel.len();
    if d == 0 {
        return SingularCoInfoPlan::ExactFullRank;
    }
    let exists_uninvolved = (0..n).any(|c| kernel.iter().all(|row| row[c].is_zero()));
    let local_ids: Vec<usize> = (0..n).collect();
    let mut mobius_nullity: i64 = 0;
    let mut subset_ranks = Vec::new();
    let mut exact_copy_drop: Option<usize> = None;
    for k in 2..=n {
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        for s in combinations(&local_ids, k) {
            let comp: Vec<usize> = (0..n).filter(|c| !s.contains(c)).collect();
            let nullity_s = d - exact_bigint_rank(kernel, &comp);
            let rank_s = k - nullity_s;
            mobius_nullity += sign * (nullity_s as i64);
            if k == 2 && rank_s == 1 && exact_copy_drop.is_none() {
                exact_copy_drop = Some(s[1]);
            }
            subset_ranks.push((s, rank_s));
        }
    }
    if mobius_nullity > 0 {
        SingularCoInfoPlan::Limit(f64::NEG_INFINITY)
    } else if mobius_nullity < 0 {
        SingularCoInfoPlan::Limit(f64::INFINITY)
    } else if !exists_uninvolved {
        SingularCoInfoPlan::Limit(f64::NAN)
    } else if let Some(drop_pos) = exact_copy_drop {
        SingularCoInfoPlan::DropPos(drop_pos)
    } else {
        SingularCoInfoPlan::FinitePart(subset_ranks)
    }
}

fn singular_co_information_plan(cov: &ArrayView2<f64>, ids: &[usize]) -> SingularCoInfoPlan {
    let n = ids.len();
    if let Some(kernel) = exact_covariance_kernel(cov, ids) {
        return singular_co_information_plan_from_kernel(n, &kernel);
    }
    // Rounded / inexact floating-point covariance: require a single
    // non-borderline full-matrix nullspace decision before declaring a limit.
    let Some((d, dep, _)) = correlation_nullspace(cov, ids) else {
        return SingularCoInfoPlan::Limit(f64::NAN);
    };
    if d == 1 {
        if dep.len() == n {
            return SingularCoInfoPlan::Limit(if n % 2 == 1 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
        if dep.len() == 2 {
            return if is_proportional_pair(cov, ids, dep[0], dep[1]) {
                SingularCoInfoPlan::DropPos(dep[1])
            } else {
                SingularCoInfoPlan::Limit(f64::NAN)
            };
        }
        let local_ids: Vec<usize> = (0..n).collect();
        let mut subset_ranks = Vec::new();
        for k in 2..=n {
            for s in combinations(&local_ids, k) {
                let rank_s = if dep.iter().all(|p| s.contains(p)) {
                    k - 1
                } else {
                    k
                };
                subset_ranks.push((s, rank_s));
            }
        }
        return SingularCoInfoPlan::FinitePart(subset_ranks);
    }
    // Multi-dimensional numerical nullspace on a rounded covariance: keep one
    // consistent basis from the full correlation matrix.
    let sub = submatrix(cov, ids);
    let corr = covariance_to_correlation(&sub.view());
    let (evals, evecs) = crate::core_math::jacobi_symmetric_eigen(&corr.view());
    let max_eval = evals.iter().copied().fold(0.0, f64::max);
    let zero_limit = 3.5 * f64::EPSILON * ((n as f64) * max_eval).sqrt();
    let pos_cols: Vec<usize> = evals
        .iter()
        .enumerate()
        .filter(|&(_, &ev)| ev > zero_limit)
        .map(|(idx, _)| idx)
        .collect();
    let r_full = pos_cols.len();
    if r_full + d != n || r_full == 0 {
        return SingularCoInfoPlan::Limit(f64::NAN);
    }
    let min_pos = pos_cols
        .iter()
        .map(|&c| evals[c])
        .fold(f64::INFINITY, f64::min);
    let sub_tol = 64.0 * f64::EPSILON * (n as f64) * max_eval;
    let b = Array2::from_shape_fn((n, r_full), |(i, j)| {
        evecs[[i, pos_cols[j]]] * evals[pos_cols[j]].sqrt()
    });
    let local_ids: Vec<usize> = (0..n).collect();
    let mut mobius_nullity: i64 = 0;
    let mut subset_ranks = Vec::new();
    let mut exact_copy_drop: Option<usize> = None;
    for k in 2..=n {
        let sign: i64 = if k % 2 == 1 { 1 } else { -1 };
        for s in combinations(&local_ids, k) {
            let mut gram = Array2::<f64>::zeros((k, k));
            for (a, &ia) in s.iter().enumerate() {
                for (c, &ic) in s.iter().enumerate() {
                    let dot: f64 = (0..r_full).map(|m| b[[ia, m]] * b[[ic, m]]).sum();
                    gram[[a, c]] = dot;
                }
            }
            let (sev, _) = crate::core_math::jacobi_symmetric_eigen(&gram.view());
            if sev
                .iter()
                .any(|&v| v > sub_tol && v < 0.01 * min_pos)
            {
                return SingularCoInfoPlan::Limit(f64::NAN);
            }
            let rank_s = sev.iter().filter(|&&v| v > sub_tol).count();
            let nullity_s = k.saturating_sub(rank_s);
            mobius_nullity += sign * (nullity_s as i64);
            if k == 2
                && rank_s == 1
                && exact_copy_drop.is_none()
                && is_proportional_pair(cov, ids, s[0], s[1])
            {
                exact_copy_drop = Some(s[1]);
            }
            subset_ranks.push((s, rank_s));
        }
    }
    let exists_uninvolved = dep.len() < n;
    if mobius_nullity > 0 {
        SingularCoInfoPlan::Limit(f64::NEG_INFINITY)
    } else if mobius_nullity < 0 {
        SingularCoInfoPlan::Limit(f64::INFINITY)
    } else if !exists_uninvolved {
        SingularCoInfoPlan::Limit(f64::NAN)
    } else if let Some(drop_pos) = exact_copy_drop {
        SingularCoInfoPlan::DropPos(drop_pos)
    } else {
        SingularCoInfoPlan::FinitePart(subset_ranks)
    }
}

fn is_covariance_connected(cov: &ArrayView2<f64>, ids: &[usize]) -> bool {
    let n = ids.len();
    if n <= 1 {
        return true;
    }
    let mut visited = vec![false; n];
    let mut stack = vec![0usize];
    visited[0] = true;
    let mut count = 1usize;
    while let Some(u) = stack.pop() {
        let iu = ids[u];
        for v in 0..n {
            if !visited[v] {
                let iv = ids[v];
                if cov[[iu, iv]] != 0.0 || cov[[iv, iu]] != 0.0 {
                    visited[v] = true;
                    count += 1;
                    stack.push(v);
                }
            }
        }
    }
    count == n
}

/// True when `ids` has `4..=8` positive-variance coordinates and the graph of
/// strong correlations (`|corr(i, j)| > threshold`) is disconnected, meaning
/// co-information is governed by weak bridges that cancel against strong blocks.
fn is_weakly_joined(cov: &ArrayView2<f64>, ids: &[usize], threshold: f64) -> bool {
    let n = ids.len();
    if !(4..=8).contains(&n) {
        return false;
    }
    let mut stds = [0.0_f64; 8];
    for (p, &i) in ids.iter().enumerate() {
        let v = cov[[i, i]];
        if !(v > 0.0 && v.is_finite()) {
            return false;
        }
        stds[p] = v.sqrt();
    }
    let mut visited = [false; 8];
    let mut stack = [0usize; 8];
    let mut top = 1usize;
    visited[0] = true;
    let mut count = 1usize;
    while top > 0 {
        top -= 1;
        let u = stack[top];
        let iu = ids[u];
        for v in 0..n {
            if visited[v] {
                continue;
            }
            let iv = ids[v];
            let a = cov[[iu, iv]];
            let b = cov[[iv, iu]];
            if !a.is_finite() || !b.is_finite() {
                return false;
            }
            let c = a.midpoint(b);
            let corr = (c / stds[u].min(stds[v])) / stds[u].max(stds[v]);
            if corr.abs() > threshold {
                visited[v] = true;
                stack[top] = v;
                top += 1;
                count += 1;
            }
        }
    }
    count < n
}

fn reduced_co_information_global(cov: &ArrayView2<f64>, reduced: &[usize]) -> f64 {
    let sub = submatrix(cov, reduced);
    if covariance_cholesky(&sub.view()).is_ok() {
        return co_information(cov, Some(reduced));
    }
    if let Some(kernel) = exact_covariance_kernel(cov, reduced) {
        if kernel.is_empty() {
            return quadratic::exact_co_information(cov, reduced, None)
                .map_or(f64::NAN, |v| v[0]);
        }
    }
    co_information(cov, Some(reduced))
}

fn reduced_co_information_local(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    reduced: &[usize],
) -> Result<Array2<f64>, String> {
    if let Some(c) = cov {
        let sub = submatrix(c, reduced);
        if covariance_cholesky(&sub.view()).is_err() {
            if let Some(kernel) = exact_covariance_kernel(c, reduced) {
                if kernel.is_empty() {
                    let vals = quadratic::exact_co_information(c, reduced, Some(data))?;
                    return Ok(Array1::from_vec(vals).insert_axis(ndarray::Axis(0)));
                }
            }
        }
    }
    local_co_information(data, cov, Some(reduced))
}

pub fn co_information(cov: &ArrayView2<f64>, idxs: Option<&[usize]>) -> f64 {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    if cov.nrows() != cov.ncols() || idxs_.iter().any(|&i| i >= cov.nrows()) {
        return f64::NAN;
    }
    if idxs_.is_empty() {
        return if covariance_logdet(cov).is_nan() {
            f64::NAN
        } else {
            0.0
        };
    }
    if idxs_.len() == 1 {
        return differential_entropy(cov, Some(&idxs_));
    }
    let sub = submatrix(cov, &idxs_);
    if covariance_logdet(&sub.view()).is_nan() {
        return f64::NAN;
    }
    if idxs_.iter().any(|&v| cov[[v, v]] == 0.0) {
        return 0.0;
    }
    if idxs_.len() == 2 {
        return total_correlation(cov, Some(&idxs_));
    }
    if idxs_.len() == 3 {
        return o_information(cov, Some(&idxs_));
    }
    let tc_whole = total_correlation(cov, Some(&idxs_));
    if tc_whole.is_nan() {
        return f64::NAN;
    }
    if tc_whole == f64::INFINITY {
        return match singular_co_information_plan(cov, &idxs_) {
            SingularCoInfoPlan::ExactFullRank => {
                quadratic::exact_co_information(cov, &idxs_, None).map_or(f64::NAN, |v| v[0])
            }
            SingularCoInfoPlan::Limit(v) => v,
            SingularCoInfoPlan::DropPos(pos) => {
                let reduced: Vec<usize> = idxs_
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != pos)
                    .map(|(_, &v)| v)
                    .collect();
                reduced_co_information_global(cov, &reduced)
            }
            SingularCoInfoPlan::FinitePart(subset_ranks) => {
                let corr = covariance_to_correlation(&sub.view());
                let mut co = 0.0;
                for (s, rank_s) in subset_ranks {
                    let sign = if s.len() % 2 == 0 { 1.0 } else { -1.0 };
                    let Ok(v) = tc_finite_pseudodet_rank(&corr.view(), &s, rank_s) else {
                        return f64::NAN;
                    };
                    co += sign * v;
                }
                if co.is_finite() { co } else { f64::NAN }
            }
        };
    }
    if !is_covariance_connected(cov, &idxs_) {
        return 0.0;
    }
    // At orders 9 and 10 the subset sum and the walk series are
    // expensive. Try the conditional products first and fall back when
    // their ratio is too close to one to retain the significant digits.
    if (9..=schur::MAX_DIM).contains(&idxs_.len()) {
        if let Some(value) = schur::fast(cov, &idxs_) {
            return value;
        }
    }
    if let Some(vals) = walk::weak(cov, &idxs_, None) {
        return vals[0];
    }
    // At order >= 2 the coefficient of each individual entropy vanishes
    // by inclusion-exclusion. Sum signed TCs to retain weak dependence.
    let mut co = CompensatedSum::default();
    let mut scale = 0.0_f64;
    for k in 2..=idxs_.len() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for s in combinations(&idxs_, k) {
            let tc = total_correlation(cov, Some(&s));
            co += sign * tc;
            scale = scale.max(tc.abs());
        }
    }
    let total = co.total();
    if idxs_.len() <= 8
        && (!total.is_finite()
            || (scale > 0.0 && total.abs() <= 1e-6 * scale)
            || is_weakly_joined(cov, &idxs_, 0.002))
    {
        if let Some(v) = schur::fast(cov, &idxs_) {
            return v;
        }
        if let Ok(vals) = quadratic::exact_co_information(cov, &idxs_, None) {
            if vals[0].is_finite() {
                return vals[0];
            }
        }
    }
    total
}

pub fn local_co_information(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
) -> Result<Array2<f64>, String> {
    let ids = resolve_idxs(idxs, data.nrows());
    crate::core_math::check_indices(data.nrows(), &[&ids])?;
    crate::core_math::check_subset_size(ids.len(), None)?;
    if ids.len() == 1 {
        return local_differential_entropy(data, cov, Some(&ids));
    }
    if ids.len() == 3 {
        return local_o_information(data, cov, Some(&ids));
    }
    let model = LocalGaussian::new(data, cov)?;
    if ids.is_empty() {
        return Ok(Array2::zeros((1, data.ncols())));
    }
    if ids.iter().any(|&v| model.cov[[v, v]] == 0.0) {
        if !model.fitted {
            check_observed_support(&model.data.view(), &model.cov.view(), &ids)?;
        } else if ids
            .iter()
            .any(|&v| model.data.row(v).iter().any(|x| !x.is_finite()))
        {
            return Err("Gaussian observations must be finite".into());
        }
        return Ok(Array2::zeros((1, data.ncols())));
    }
    if ids.len() == 2 {
        return total_correlation_for(&model, &ids);
    }
    // For supplied covariances, certify exact kernel relations before
    // floating-point Support::new can misclassify a distinct near-collinear channel.
    if !model.fitted {
        let sub = submatrix(&model.cov.view(), &ids);
        if covariance_cholesky(&sub.view()).is_err() {
            if let Some(kernel) = exact_covariance_kernel(&model.cov.view(), &ids) {
                quadratic::check_kernel_support(&model.data.view(), &ids, &kernel)?;
                return match singular_co_information_plan_from_kernel(ids.len(), &kernel) {
                    SingularCoInfoPlan::ExactFullRank => {
                        let vals = quadratic::exact_co_information(
                            &model.cov.view(),
                            &ids,
                            Some(&model.data.view()),
                        )?;
                        Ok(Array1::from_vec(vals).insert_axis(ndarray::Axis(0)))
                    }
                    SingularCoInfoPlan::Limit(v) => Ok(Array2::from_elem((1, data.ncols()), v)),
                    SingularCoInfoPlan::DropPos(pos) => {
                        let reduced: Vec<usize> = ids
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != pos)
                            .map(|(_, &v)| v)
                            .collect();
                        reduced_co_information_local(data, cov, &reduced)
                    }
                    SingularCoInfoPlan::FinitePart(_) => {
                        let mut co = Array2::<f64>::zeros((1, data.ncols()));
                        for k in 2..=ids.len() {
                            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                            for s in combinations(&ids, k) {
                                co.scaled_add(
                                    sign,
                                    &local_tc_finite_for(&model, &s, (1, data.ncols()))?,
                                );
                            }
                        }
                        Ok(co)
                    }
                };
            }
        }
    }
    let tc_all = total_correlation_for(&model, &ids)?;
    let singular = tc_all.iter().all(|&v| v == f64::INFINITY)
        && (model.fitted || total_correlation(&model.cov.view(), Some(&ids)) == f64::INFINITY);
    if singular {
        if model.fitted {
            if let Some((1, dep)) = model.fitted_nullspace(&ids)? {
                if dep.len() == 2 {
                    let reduced: Vec<usize> = ids
                        .iter()
                        .enumerate()
                        .filter(|&(i, _)| i != dep[1])
                        .map(|(_, &v)| v)
                        .collect();
                    return local_co_information(data, None, Some(&reduced));
                }
                if dep.len() == ids.len() {
                    let lim = if ids.len() % 2 == 1 {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                    return Ok(Array2::from_elem((1, data.ncols()), lim));
                }
            }
        }
        return match singular_co_information_plan(&model.cov.view(), &ids) {
            SingularCoInfoPlan::ExactFullRank => {
                let vals = quadratic::exact_co_information(
                    &model.cov.view(),
                    &ids,
                    Some(&model.data.view()),
                )?;
                Ok(Array1::from_vec(vals).insert_axis(ndarray::Axis(0)))
            }
            SingularCoInfoPlan::Limit(v) => Ok(Array2::from_elem((1, data.ncols()), v)),
            SingularCoInfoPlan::DropPos(pos) => {
                let reduced: Vec<usize> = ids
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != pos)
                    .map(|(_, &v)| v)
                    .collect();
                reduced_co_information_local(data, cov, &reduced)
            }
            SingularCoInfoPlan::FinitePart(_) => {
                let mut co = Array2::<f64>::zeros((1, data.ncols()));
                for k in 2..=ids.len() {
                    let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                    for s in combinations(&ids, k) {
                        co.scaled_add(sign, &local_tc_finite_for(&model, &s, (1, data.ncols()))?);
                    }
                }
                Ok(co)
            }
        };
    }
    if !model.fitted && !is_covariance_connected(&model.cov.view(), &ids) {
        return Ok(Array2::zeros((1, data.ncols())));
    }
    let fast = if ids.len() > 8 {
        schur::local(&model.cov.view(), &ids, &model.data.view())
            .or_else(|| walk::weak(&model.cov.view(), &ids, Some(&model.data.view())))
    } else {
        walk::weak(&model.cov.view(), &ids, Some(&model.data.view()))
            .or_else(|| schur::local(&model.cov.view(), &ids, &model.data.view()))
    };
    if let Some(vals) = fast {
        return Ok(Array1::from_vec(vals).insert_axis(ndarray::Axis(0)));
    }
    if is_weakly_joined(&model.cov.view(), &ids, 0.002) {
        if let Ok(exact) =
            quadratic::exact_co_information_kernel(&model.cov.view(), &ids, &model.data.view())
        {
            return Ok(exact);
        }
    }
    // The local inclusion-exclusion coefficients of the marginal
    // surprisals cancel, exactly as they do for the global measure.
    let m = data.ncols();
    let mut co = vec![CompensatedSum::default(); m];
    for k in 2..ids.len() {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        for s in combinations(&ids, k) {
            let part = match total_correlation_for(&model, &s) {
                Ok(part) => part,
                Err(err) => {
                    if !model.fitted && ids.len() <= 8 {
                        return quadratic::exact_co_information_kernel(
                            &model.cov.view(),
                            &ids,
                            &model.data.view(),
                        )
                        .or(Err(err));
                    }
                    return Err(err);
                }
            };
            for t in 0..m {
                co[t] += sign * part[[0, t]];
            }
        }
    }
    let full_sign = if ids.len() % 2 == 0 { 1.0 } else { -1.0 };
    for t in 0..m {
        co[t] += full_sign * tc_all[[0, t]];
    }
    if !model.fitted && ids.len() <= 8 && co.iter().any(|v| !v.total().is_finite()) {
        if let Ok(exact) =
            quadratic::exact_co_information_kernel(&model.cov.view(), &ids, &model.data.view())
        {
            return Ok(exact);
        }
    }
    Ok(crate::spectra::row(co))
}

pub fn tse_complexity(num_samples: usize, cov: &ArrayView2<f64>, seed: u64) -> f64 {
    let n = cov.nrows();
    let tc_whole = total_correlation(cov, None);
    // TSE averages cut MIs. Propagate NaN on invalid covariances, and return
    // +inf when a singleton is determined by the remaining coordinates.
    if !tc_whole.is_finite() {
        return tc_whole;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let all_idxs: Vec<usize> = (0..n).collect();

    let mut sum_diff = 0.0;
    for k in 1..n {
        let null_tc = (k as f64 / n as f64) * tc_whole;
        let subsets = tse_subsets(&all_idxs, k, num_samples, &mut rng);
        let exp_tc: f64 = subsets
            .iter()
            .map(|sub| total_correlation(cov, Some(sub)))
            .sum::<f64>()
            / (subsets.len() as f64);
        sum_diff += null_tc - exp_tc;
    }
    sum_diff
}

/// Gaussian Maximum-Entropy Covariance consistent with marginal constraints or order k
/// (Speed & Kiiveri 1986 Gaussian Iterative Proportional Scaling).
pub fn constrained_maximum_entropy_covariance(
    cov: &ArrayView2<f64>,
    marginal_constraints: Option<&[Vec<usize>]>,
    order: Option<usize>,
    max_iters: usize,
    tol: f64,
) -> Result<Array2<f64>, String> {
    if marginal_constraints.is_some() == order.is_some() {
        return Err("Give just one: fixed constraints or marginal order.".into());
    }
    let n = cov.nrows();
    if !tol.is_finite() || tol <= 0.0 || max_iters == 0 {
        return Err("Require a positive tolerance and iteration count".into());
    }
    let logdet = covariance_logdet(cov);
    if n == 0 || logdet.is_nan() || cov.diag().iter().any(|&v| v <= 0.0) {
        return Err("Gaussian IPS needs a valid covariance with positive variances".into());
    }
    let cov_sym = Array2::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            cov[[i, i]]
        } else {
            let (a, b) = (cov[[i, j]], cov[[j, i]]);
            if a == b { a } else { 0.5 * a + 0.5 * b }
        }
    });
    if let Some(ord) = order {
        if ord == 0 || ord > n {
            return Err(format!("order must be in 1..={}, got {}", n, ord));
        }
        if ord == 1 {
            let mut diag = Array2::<f64>::zeros((n, n));
            for i in 0..n {
                diag[[i, i]] = cov_sym[[i, i]];
            }
            return Ok(diag);
        }
        // For order >= 2, all pairwise covariances are constrained, which uniquely determines
        // the entire multivariate Gaussian covariance matrix! Symmetrize any roundoff asymmetry.
        return Ok(cov_sym);
    }

    let cliques = marginal_constraints.unwrap();
    if cliques.iter().any(|c| c.iter().enumerate().any(|(i, &v)| v >= n || c[..i].contains(&v))) {
        return Err("Each marginal must contain distinct, in-range indices".into());
    }
    let all_pairs_covered = (0..n).all(|i| {
        ((i + 1)..n).all(|j| cliques.iter().any(|c| c.contains(&i) && c.contains(&j)))
    });
    if all_pairs_covered {
        return Ok(cov_sym);
    }
    // IPS is equivariant under diagonal rescaling. Check the fit in
    // correlation units so tiny variances cannot satisfy it by accident.
    let target = covariance_to_correlation(&cov_sym.view());
    let mut k_mat = Array2::<f64>::eye(n);
    let mut sigma_cur = Array2::<f64>::eye(n);
    let inverses: Vec<_> = cliques
        .iter()
        .map(|c| {
            let block = submatrix(&target.view(), c);
            covariance_cholesky(&block.view())?;
            invert_matrix(&block.view())
        })
        .collect::<Result<_, String>>()?;

    for _ in 0..max_iters {
        for (c, inv_target) in cliques.iter().zip(&inverses) {
            if c.is_empty() {
                continue;
            }
            let cur_cc = submatrix(&sigma_cur.view(), c);
            let inv_cur = invert_matrix(&cur_cc.view())?;
            for (r, &ri) in c.iter().enumerate() {
                for (col, &ci) in c.iter().enumerate() {
                    k_mat[[ri, ci]] += inv_target[[r, col]] - inv_cur[[r, col]];
                }
            }
            // Enforce exact symmetry
            for i in 0..n {
                for j in (i + 1)..n {
                    let avg = 0.5 * (k_mat[[i, j]] + k_mat[[j, i]]);
                    k_mat[[i, j]] = avg;
                    k_mat[[j, i]] = avg;
                }
            }
            sigma_cur = invert_matrix(&k_mat.view())?;
        }
        if cliques.iter().all(|c| {
            c.iter().all(|&i| {
                c.iter()
                    .all(|&j| (sigma_cur[[i, j]] - target[[i, j]]).abs() <= tol)
            })
        }) {
            // Restore the specified entries exactly in physical units.
            // If that correction leaves the PD cone, refine the fit.
            let mut fit = Array2::from_shape_fn((n, n), |(i, j)| {
                let v = 0.5 * (sigma_cur[[i, j]] + sigma_cur[[j, i]]);
                v * (cov_sym[[i, i]].sqrt() * cov_sym[[j, j]].sqrt())
            });
            for i in 0..n {
                fit[[i, i]] = cov_sym[[i, i]];
            }
            for c in cliques {
                for &i in c {
                    for &j in c {
                        fit[[i, j]] = cov_sym[[i, j]];
                    }
                }
            }
            if covariance_cholesky(&fit.view()).is_ok() {
                return Ok(fit);
            }
        }
    }
    Err("Gaussian IPS did not match all constrained marginals within tolerance".into())
}

/// Gaussian Connected Information profile (Schneidman et al. 2003).
/// For multivariate Gaussians, I_C^(2) = TC(X) and I_C^(k) = 0 for all k >= 3.
pub fn connected_information(
    cov: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    maximum_order: Option<usize>,
) -> Result<Vec<f64>, String> {
    let idxs_ = resolve_idxs(idxs, cov.nrows());
    let n = idxs_.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    // Every order >= 2 fixes the full Gaussian covariance. Subtracting
    // the joint entropy from the independent entropy can round a small
    // positive TC to zero. Use the Cholesky evaluation directly.
    let tc = total_correlation(cov, Some(&idxs_));
    if tc.is_nan() {
        return Err("Gaussian connected information needs a valid covariance and indices".into());
    }
    let mut profile = vec![0.0; max_ord - 1];
    profile[0] = tc;
    Ok(profile)
}

// =========================================================================
// Decompositions (PED, PID, GID, Phi-ID, I_dep)
// =========================================================================

fn validate_local_model(cov: &ArrayView2<f64>) -> Result<(), String> {
    if !crate::core_math::finite_symmetric(cov) || covariance_cholesky(cov).is_err() {
        return Err("Gaussian decomposition requires a finite, positive definite covariance on the selected variables".into());
    }
    Ok(())
}

// Each antichain contains groups that recur in many other nodes.
// Reuse a single group MI across the lattice, including product lattices.
fn gaussian_mmi<'a, A: 'a>(
    model: &empirical::Decomposition,
    n_inputs: usize,
    lattice: &'a Lattice<A>,
    groups: impl Fn(&'a A) -> (&'a Atom, &'a Atom),
) -> Result<Vec<f64>, String> {
    let mut mi = FxHashMap::default();
    let mut total = Vec::with_capacity(lattice.atoms.len());
    for atom in &lattice.atoms {
        let (left, right) = groups(atom);
        let mut minimum = f64::INFINITY;
        for a in left {
            for b in right {
                let key = (a, b);
                let value = match mi.get(&key) {
                    Some(&v) => v,
                    None => {
                        let y: Vec<_> = b.iter().map(|&i| i + n_inputs).collect();
                        let v = model.information(a, &y, &[])?;
                        if !v.is_finite() {
                            return Err(
                                "MMI requires finite mutual informations for every selected group"
                                    .into(),
                            );
                        }
                        mi.insert(key, v);
                        v
                    }
                };
                minimum = minimum.min(value);
            }
        }
        total.push(minimum);
    }
    Ok(total)
}

pub fn local_precompute_sources(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    crate::core_math::check_subset_size(data.nrows(), None)?;
    precompute_sources(&LocalGaussian::new(data, cov)?)
}

fn precompute_sources(
    model: &LocalGaussian<'_>,
) -> Result<FxHashMap<Vec<usize>, Array2<f64>>, String> {
    let all_idxs: Vec<usize> = (0..model.data.nrows()).collect();
    model.validate(&all_idxs)?;
    let mut out = FxHashMap::default();
    for s in powerset_nonempty(&all_idxs) {
        let h = model.surprisal(&s)?;
        out.insert(s, h);
    }
    Ok(out)
}

pub fn hmin_differential_redundancy(
    atom: &Atom,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
) -> Vec<f64> {
    let key = |g: &[usize]| {
        let mut v = g.to_vec();
        v.sort_unstable();
        v.dedup();
        v
    };
    let n_samples = sources[&key(&atom[0])].ncols();
    let mut h_min = vec![f64::INFINITY; n_samples];
    for s in atom {
        let vals = &sources[&key(s)];
        for t in 0..n_samples {
            if vals[[0, t]] < h_min[t] {
                h_min[t] = vals[[0, t]];
            }
        }
    }
    h_min
}

pub fn mmi_differential_redundancy_pid(
    atom: &Atom,
    inputs: &[usize],
    target: &[usize],
    cov: &ArrayView2<f64>,
) -> f64 {
    if atom.is_empty() {
        return f64::NAN;
    }
    let mut mn = f64::INFINITY;
    for a in atom {
        let idxs_x: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
        let mi = mutual_information(&idxs_x, target, cov);
        if mi.is_nan() {
            return f64::NAN;
        }
        if mi < mn {
            mn = mi;
        }
    }
    mn
}

pub fn mmi_differential_redundancy_phiid(
    atom: &ProductAtom,
    inputs: &[usize],
    target: &[usize],
    cov: &ArrayView2<f64>,
) -> f64 {
    if atom.0.is_empty() || atom.1.is_empty() {
        return f64::NAN;
    }
    let mut mn = f64::INFINITY;
    for a in &atom.0 {
        let idxs_x: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
        for b in &atom.1 {
            let idxs_y: Vec<usize> = b.iter().map(|&y| target[y]).collect();
            let mi = mutual_information(&idxs_x, &idxs_y, cov);
            if mi.is_nan() {
                return f64::NAN;
            }
            if mi < mn {
                mn = mi;
            }
        }
    }
    mn
}

/// Combine supplied binary64 surprisals. For held-out data with large
/// densities or very weak dependence, use partial_information_decomposition
/// so the component differences are evaluated before rounding.
pub fn ipm_differential_redundancy_pid(
    atom: &Atom,
    num_inputs: usize,
    num_target: usize,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
) -> Vec<f64> {
    let target_local: Vec<usize> = (num_inputs..num_inputs + num_target).collect();
    let mn_inputs = hmin_differential_redundancy(atom, sources);
    let h_target = &sources[&target_local];
    let joint_atom: Atom = atom
        .iter()
        .map(|s| {
            let mut v = s.clone();
            v.extend_from_slice(&target_local);
            v.sort_unstable();
            v
        })
        .collect();
    let mn_joint = hmin_differential_redundancy(&joint_atom, sources);
    let n = mn_inputs.len();
    (0..n)
        .map(|t| crate::core_math::compensated_sum([mn_inputs[t], -mn_joint[t], h_target[[0, t]]]))
        .collect()
}

/// Combine supplied binary64 surprisals. Use integrated_information_decomposition
/// to retain the original density contrasts on extreme observations.
pub fn ipm_differential_redundancy_phiid(
    atom: &ProductAtom,
    num_inputs: usize,
    num_target: usize,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
) -> Vec<f64> {
    let target_local: Vec<usize> = (num_inputs..num_inputs + num_target).collect();
    let atom_targets: Atom = atom
        .1
        .iter()
        .map(|b| b.iter().map(|&i| target_local[i]).collect())
        .collect();
    let mn_inputs = hmin_differential_redundancy(&atom.0, sources);
    let mn_target = hmin_differential_redundancy(&atom_targets, sources);
    let n = mn_inputs.len();
    let mut mn_joint = vec![f64::INFINITY; n];
    for s1 in &atom.0 {
        for s2 in &atom_targets {
            let mut key = s1.clone();
            key.extend_from_slice(s2);
            key.sort_unstable();
            key.dedup();
            let vals = &sources[&key];
            for t in 0..n {
                if vals[[0, t]] < mn_joint[t] {
                    mn_joint[t] = vals[[0, t]];
                }
            }
        }
    }
    (0..n)
        .map(|t| crate::core_math::compensated_sum([mn_inputs[t], -mn_joint[t], mn_target[t]]))
        .collect()
}

struct FastGaussianSource {
    k: usize,
    vars: [usize; 4],
    l: [[f64; 4]; 4],
    const_term: f64,
    shift: f64,
    fast_const_ok: bool,
}

fn prepare_fast_ped(
    model: &LocalGaussian<'_>,
    idxs: &[usize],
) -> Result<Option<(Vec<FastGaussianSource>, Array2<f64>)>, String> {
    let n = idxs.len();
    let n_samples = model.data.ncols();
    let num_sources = (1usize << n) - 1;
    let mut sources = Vec::with_capacity(num_sources);
    let mut sub_ids = Vec::with_capacity(n);
    for mask in 1..=(num_sources) {
        sub_ids.clear();
        let mut vars = [0usize; 4];
        let mut k = 0usize;
        for i in 0..n {
            if (mask & (1usize << i)) != 0 {
                vars[k] = i;
                sub_ids.push(idxs[i]);
                k += 1;
            }
        }
        let c = submatrix(&model.cov.view(), &sub_ids);
        let factor = if model.fitted && k >= 2 {
            conservative_covariance_cholesky(&c.view())
        } else {
            covariance_cholesky(&c.view())
        };
        let Ok(chol) = factor else {
            return Ok(None);
        };
        if k >= 2 && refine_residuals(&c.view(), &chol) {
            return Ok(None);
        }
        let mut l = [[0.0_f64; 4]; 4];
        let mut logdet = 0.0_f64;
        for i in 0..k {
            logdet += chol[[i, i]].ln();
            for j in 0..=i {
                l[i][j] = chol[[i, j]];
            }
        }
        logdet *= 2.0;
        let const_term = 0.5 * ((k as f64) * LN_TWO_PI + logdet);
        let shift = model.log_units(&sub_ids);
        if !const_term.is_finite() || !shift.is_finite() {
            return Ok(None);
        }
        let base_c = const_term + shift;
        let fast_const_ok = const_term.abs() <= 64.0
            && shift.abs() <= 64.0
            && base_c.abs() >= 1e-3 * (const_term.abs() + shift.abs());
        sources.push(FastGaussianSource {
            k,
            vars,
            l,
            const_term,
            shift,
            fast_const_ok,
        });
    }

    // Extract and center the n <= 4 selected rows in parallel (one pass per row).
    let data = model.data.view();
    let mut x_vec = vec![0.0_f64; n * n_samples];
    let ok: bool = x_vec
        .par_chunks_mut(n_samples)
        .enumerate()
        .map(|(r, dst)| {
            let row = data.row(idxs[r]);
            if let Some(src) = row.as_slice() {
                dst.copy_from_slice(src);
            } else {
                for (d, &v) in dst.iter_mut().zip(row.iter()) {
                    *d = v;
                }
            }
            let (origin, shift) = row_center(ArrayView1::from(&*dst));
            let mut all_ok = true;
            for v in dst.iter_mut() {
                let c = (*v - origin) - shift;
                if !c.is_finite() {
                    all_ok = false;
                }
                *v = c;
            }
            all_ok
        })
        .reduce(|| true, |a, b| a && b);
    if !ok {
        return Ok(None);
    }
    let x_sub = Array2::from_shape_vec((n, n_samples), x_vec).expect("n x n_samples");
    Ok(Some((sources, x_sub)))
}

#[allow(clippy::too_many_arguments)]
fn eval_ped_tile(
    sources: &[FastGaussianSource],
    x_slice: &[f64],
    n_samples: usize,
    t0: usize,
    len: usize,
    atom_srcs: &[Vec<usize>],
    edges: &[(usize, usize)],
    use_avx2: bool,
    src_f64: &mut [[f64; LATTICE_TILE]],
    atom_buf: &mut [[f64; LATTICE_TILE]],
    src_cs: &mut Vec<[CompensatedSum; LATTICE_TILE]>,
    cs_buf: &mut Vec<[CompensatedSum; LATTICE_TILE]>,
    rev_chunk: &mut [bool],
) -> Result<(), String> {
    let num_sources = sources.len();
    let n_atoms = atom_srcs.len();
    let mut fast_ok = true;
    let mut any_revisit = false;

    for (s_idx, src) in sources.iter().enumerate() {
        let dst = &mut src_f64[s_idx];
        if !src.fast_const_ok {
            fast_ok = false;
        }
        let base_c = src.const_term + src.shift;
        let k = src.k;
        for j in 0..len {
            let t = t0 + j;
            let mut z = [0.0_f64; 4];
            let mut quad = 0.0_f64;
            for i in 0..k {
                let mut val = x_slice[src.vars[i] * n_samples + t];
                for jj in 0..i {
                    val -= src.l[i][jj] * z[jj];
                }
                let zi = val / src.l[i][i];
                z[i] = zi;
                quad += (0.5 * zi) * zi;
            }
            let h = base_c + quad;
            if !h.is_finite() || h.abs() > 65536.0 {
                rev_chunk[j] = true;
                any_revisit = true;
                fast_ok = false;
                dst[j] = 0.0;
            } else {
                let mag = base_c.abs() + quad;
                if h.abs() > 128.0 || (mag > 1.0 && h.abs() < 1e-3 * mag) {
                    fast_ok = false;
                }
                dst[j] = h;
            }
        }
        for j in len..LATTICE_TILE {
            dst[j] = 0.0;
        }
    }

    if fast_ok && !any_revisit {
        invert_tile_f64(atom_srcs, edges, src_f64, atom_buf, use_avx2);
        Ok(())
    } else {
        if src_cs.is_empty() {
            src_cs.resize(num_sources, [CompensatedSum::default(); LATTICE_TILE]);
            cs_buf.resize(n_atoms, [CompensatedSum::default(); LATTICE_TILE]);
        }
        for (s_idx, src) in sources.iter().enumerate() {
            let dst = &mut src_cs[s_idx];
            let k = src.k;
            for j in 0..len {
                let t = t0 + j;
                let mut z = [0.0_f64; 4];
                let mut cs = CompensatedSum::from(-src.const_term);
                for i in 0..k {
                    let mut val = x_slice[src.vars[i] * n_samples + t];
                    for jj in 0..i {
                        val -= src.l[i][jj] * z[jj];
                    }
                    let zi = val / src.l[i][i];
                    z[i] = zi;
                    cs += (-0.5 * zi) * zi;
                }
                cs = -cs;
                cs += src.shift;
                if !cs.total().is_finite() || cs.total().abs() > 65536.0 {
                    rev_chunk[j] = true;
                    cs = CompensatedSum::default();
                }
                dst[j] = cs;
            }
        }
        invert_tile_compensated(atom_srcs, edges, src_cs, cs_buf, atom_buf, len)
    }
}

fn try_fast_ped(
    model: &LocalGaussian<'_>,
    idxs: &[usize],
) -> Result<Option<(LocalAtoms<Array2<f64>>, Vec<bool>)>, String> {
    let n = idxs.len();
    let n_samples = model.data.ncols();
    if n_samples < LATTICE_TILE {
        return Ok(None);
    }
    let Some((sources, x_sub)) = prepare_fast_ped(model, idxs)? else {
        return Ok(None);
    };

    let cached = cached_single_lattice(n)?;
    let n_atoms = cached.lattice.atoms.len();
    let num_sources = sources.len();
    let edges = &cached.inverse_edges;
    let atom_srcs = &cached.atom_source_masks;
    let use_avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    const MACRO_TILE: usize = LATTICE_TILE * 2; // 128 samples (~79 balanced chunks for 10k)
    let n_chunks = n_samples.div_ceil(MACRO_TILE);
    let mut out_vecs: Vec<Vec<f64>> = (0..n_atoms)
        .map(|_| Vec::with_capacity(n_samples))
        .collect();
    let ptrs: Vec<SyncMutPtr> = out_vecs
        .iter_mut()
        .map(|v| SyncMutPtr(v.as_mut_ptr()))
        .collect();
    let mut chunk_sums = vec![0.0_f64; n_chunks * n_atoms];
    let mut revisit = vec![false; n_samples];
    let x_slice = x_sub.as_slice().expect("x_sub is C-contiguous");

    chunk_sums
        .par_chunks_mut(n_atoms)
        .zip(revisit.par_chunks_mut(MACRO_TILE))
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![[0.0_f64; LATTICE_TILE]; num_sources],
                    vec![[0.0_f64; LATTICE_TILE]; n_atoms],
                    Vec::<[CompensatedSum; LATTICE_TILE]>::new(),
                    Vec::<[CompensatedSum; LATTICE_TILE]>::new(),
                    vec![CompensatedSum::default(); n_atoms],
                )
            },
            |(src_f64, atom_buf, src_cs, cs_buf, accs),
             (chunk_idx, (sums_out, rev_macro))|
             -> Result<(), String> {
                let macro_t0 = chunk_idx * MACRO_TILE;
                let macro_len = rev_macro.len();
                for acc in accs.iter_mut() {
                    *acc = CompensatedSum::default();
                }
                let mut offset = 0usize;
                while offset < macro_len {
                    let t0 = macro_t0 + offset;
                    let len = (macro_len - offset).min(LATTICE_TILE);
                    let rev_chunk = &mut rev_macro[offset..offset + len];
                    eval_ped_tile(
                        &sources, x_slice, n_samples, t0, len, atom_srcs, edges, use_avx2,
                        src_f64, atom_buf, src_cs, cs_buf, rev_chunk,
                    )?;
                    for a in 0..n_atoms {
                        let dst_ptr = ptrs[a].ptr();
                        let vals = &atom_buf[a];
                        let acc = &mut accs[a];
                        for j in 0..len {
                            let v = vals[j];
                            if !v.is_finite() {
                                return Err("Decomposition requires finite local scores".into());
                            }
                            *acc += v;
                            // SAFETY: `[t0..t0+len)` lies inside this worker's disjoint macro-tile.
                            unsafe { dst_ptr.add(t0 + j).write(v) };
                        }
                    }
                    offset += len;
                }
                for a in 0..n_atoms {
                    sums_out[a] = accs[a].total();
                }
                Ok(())
            },
        )?;

    // SAFETY: Every macro-tile succeeded and initialized all `0..n_samples` elements of every buffer.
    for v in &mut out_vecs {
        unsafe { v.set_len(n_samples) };
    }
    let inv_n = 1.0 / (n_samples as f64);
    let mut point = Vec::with_capacity(n_atoms);
    let mut avg = Vec::with_capacity(n_atoms);
    for (a, (atom, row)) in cached.lattice.atoms.iter().zip(out_vecs).enumerate() {
        let mean = compensated_sum((0..n_chunks).map(|ci| chunk_sums[ci * n_atoms + a])) * inv_n;
        point.push((atom.clone(), atom_row(row)));
        avg.push((atom.clone(), mean));
    }
    Ok(Some(((point, avg), revisit)))
}

pub fn partial_entropy_decomposition(
    data: &ArrayView2<f64>,
    inputs: Option<&[usize]>,
    cov: Option<&ArrayView2<f64>>,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_idxs(inputs, data.nrows());
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    let model = LocalGaussian::new(data, cov)?;
    crate::core_math::check_indices(data.nrows(), &[&idxs])?;
    model.validate(&idxs)?;
    if let Some((mut result, revisit)) = try_fast_ped(&model, &idxs)? {
        quadratic::hmin(&model, None, &idxs, &revisit, &mut result)?;
        return Ok(result);
    }
    let mut revisit = vec![false; data.ncols()];
    let mut result = hmin_atoms(
        &idxs,
        |ids| {
            let mut h = model.surprisal_parts(ids)?;
            quadratic::mark(&mut h, &mut revisit);
            Ok(HminSource::entropy(h))
        },
        atom_row,
    )?;
    quadratic::hmin(&model, None, &idxs, &revisit, &mut result)?;
    Ok(result)
}

pub enum ContinuousPidOutput {
    Mmi(Vec<(Atom, f64)>),
    Ipm(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>),
}

fn gaussian_ipm<'a, A: Clone>(
    model: &LocalGaussian<'_>,
    n_inputs: usize,
    target_sets: &[Vec<usize>],
    lattice: &'a Lattice<A>,
    groups: impl Fn(&'a A) -> (&'a Atom, &'a Atom),
) -> Result<LocalAtoms<Array2<f64>, A>, String> {
    let data = &model.data.view();
    model.validate(&(0..data.nrows()).collect::<Vec<_>>())?;
    let inputs = powerset_nonempty(&(0..n_inputs).collect::<Vec<_>>());
    let mut left = FxHashMap::default();
    let mut right = FxHashMap::default();
    let mut ratios = FxHashMap::default();
    let mut revisit = vec![false; data.ncols()];
    for a in &inputs {
        let mut h = model.surprisal_parts(a)?;
        quadratic::mark(&mut h, &mut revisit);
        left.insert(a.clone(), h);
    }
    for b in target_sets {
        let mapped: Vec<_> = b.iter().map(|&i| i + n_inputs).collect();
        let mut h = if target_sets.len() == 1 {
            vec![CompensatedSum::default(); data.ncols()]
        } else {
            model.surprisal_parts(&mapped)?
        };
        quadratic::mark(&mut h, &mut revisit);
        right.insert(b.clone(), h);
        let mut scores = FxHashMap::default();
        for a in &inputs {
            let mut ratio = information_for(model, a, &mapped, &[])?;
            quadratic::mark(&mut ratio, &mut revisit);
            scores.insert(a.clone(), ratio);
        }
        ratios.insert(b.clone(), scores);
    }
    let mut result = ratio_ipm(lattice, &left, &right, &ratios, &groups)?;
    quadratic::ipm(
        model,
        n_inputs,
        target_sets,
        lattice,
        groups,
        &revisit,
        &mut result,
    )?;
    Ok(result)
}

pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: Option<&ArrayView2<f64>>,
    cov: Option<&ArrayView2<f64>>,
    redundancy_function: &str,
) -> Result<ContinuousPidOutput, String> {
    if target.is_empty() {
        return Err("PID requires at least one target variable".into());
    }
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Currently, nthwise only supports PIDs on 2, 3, and 4 inputs.".into());
    }
    let lattice = build_single_lattice(num_inputs)?;

    if redundancy_function == "mmi" {
        let law = empirical::Decomposition::new(&[inputs, target].concat(), data, cov)?;
        let y = vec![(0..target.len()).collect()];
        let total = gaussian_mmi(&law, num_inputs, &lattice, |a| (a, &y))?;
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPidOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let d = data.ok_or("You must provide data for the ipm redundancy function.")?;
    let mut joint = Vec::with_capacity(inputs.len() + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let model = LocalGaussian::new(d, cov)?.project(&joint)?;
    let y = vec![(0..target.len()).collect()];
    let (ptw, avg) = gaussian_ipm(&model, num_inputs, &y, &lattice, |a| (a, &y))?;
    Ok(ContinuousPidOutput::Ipm(ptw, avg))
}

pub enum ContinuousPhiIdOutput {
    Mmi(Vec<(ProductAtom, f64)>),
    Ipm(Vec<(ProductAtom, Array2<f64>)>, Vec<(ProductAtom, f64)>),
}

pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: Option<&ArrayView2<f64>>,
    cov: Option<&ArrayView2<f64>>,
    redundancy_function: &str,
) -> Result<ContinuousPhiIdOutput, String> {
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    let num_target = target.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Currently, nthwise only supports Phi-IDs on 2, 3, and 4 inputs.".into());
    }
    if !(2..=3).contains(&num_target) {
        return Err("Currently, nthwise only supports Phi-IDs on 2 and 3 targets.".into());
    }
    let l1 = build_single_lattice(num_inputs)?;
    let l2 = build_single_lattice(num_target)?;
    let lattice = build_product_lattice(&l1, &l2);

    if redundancy_function == "mmi" {
        let law = empirical::Decomposition::new(&[inputs, target].concat(), data, cov)?;
        let total = gaussian_mmi(&law, num_inputs, &lattice, |a| (&a.0, &a.1))?;
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPhiIdOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let d = data.ok_or("You must provide data for the ipm redundancy function.")?;
    let mut joint = Vec::with_capacity(num_inputs + num_target);
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let model = LocalGaussian::new(d, cov)?.project(&joint)?;
    let target_sets = powerset_nonempty(&(0..num_target).collect::<Vec<_>>());
    let (ptw, avg) = gaussian_ipm(&model, num_inputs, &target_sets, &lattice, |a| (&a.0, &a.1))?;
    Ok(ContinuousPhiIdOutput::Ipm(ptw, avg))
}

pub fn generalized_information_decomposition(
    inputs: &[usize],
    data: &ArrayView2<f64>,
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
) -> Result<(Vec<(Atom, Array2<f64>)>, Vec<(Atom, f64)>), String> {
    if !(2..=4).contains(&inputs.len()) {
        return Err("GID supports 2, 3, or 4 inputs.".into());
    }
    crate::core_math::check_indices(data.nrows(), &[inputs])?;
    if cov_prior.dim() != (data.nrows(), data.nrows()) || cov_posterior.dim() != cov_prior.dim() {
        return Err(
            "The data and both covariance matrices must have the same dimensionality".into(),
        );
    }
    let prior = LocalGaussian::new(data, Some(cov_prior))?;
    validate_local_model(&submatrix(cov_prior, inputs).view())?;
    validate_local_model(&submatrix(cov_posterior, inputs).view())?;
    let mut revisit = vec![false; data.ncols()];
    let mut result = hmin_atoms(
        inputs,
        |ids| {
            let mut delta = local_kl_parts(
                &submatrix(cov_posterior, ids).view(),
                &submatrix(cov_prior, ids).view(),
                &subrows(data, ids).view(),
            )?;
            let mut h = prior.surprisal_parts(ids)?;
            quadratic::mark(&mut h, &mut revisit);
            quadratic::mark(&mut delta, &mut revisit);
            Ok(HminSource::contrast(h, delta))
        },
        atom_row,
    )?;
    quadratic::hmin(&prior, Some(cov_posterior), inputs, &revisit, &mut result)?;
    Ok(result)
}

pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    cov: Option<&ArrayView2<f64>>,
    data: Option<&ArrayView2<f64>>,
) -> Result<IDepResult, String> {
    let order = [target, input_0, input_1].concat();
    if target.is_empty()
        || input_0.is_empty()
        || input_1.is_empty()
        || order
            .iter()
            .enumerate()
            .any(|(i, &v)| order[..i].contains(&v))
    {
        return Err(
            "I_dep requires a square covariance and distinct, nonempty, in-range groups".into(),
        );
    }
    if let (Some(c), Some(d)) = (cov, data) {
        if c.nrows() != c.ncols() || c.nrows() != d.nrows() {
            return Err(
                "The data and given covariance matrix must have the same dimensionality".into(),
            );
        }
        if d.ncols() == 0 {
            return Err("Gaussian data must contain at least one observation".into());
        }
    }
    let law = empirical::Decomposition::new(&order, if cov.is_some() { None } else { data }, cov)?;
    law.validate()?;
    let t = target.len();
    let right = t + input_0.len();
    let target: Vec<_> = (0..t).collect();
    let input_0: Vec<_> = (t..right).collect();
    let input_1: Vec<_> = (right..order.len()).collect();
    let a = law.information(&input_0, &target, &[])?;
    let b = law.information(&input_1, &target, &[])?;
    let shared = if t == 1 {
        // For a scalar target the completion has one canonical
        // correlation, R0*R1. Work with the unexplained variance for
        // strong predictors to avoid rounding the product to one.
        let (lo, hi) = (a.min(b), a.max(b));
        let r2 = -(-2.0 * lo).exp_m1();
        if r2 < 0.5 {
            -0.5 * (r2 * (-2.0 * hi).exp_m1()).ln_1p()
        } else {
            lo - 0.5 * (r2 * (2.0 * (lo - hi)).exp()).ln_1p()
        }
    } else {
        law.product_information(t, right)?
    };
    let (weak, other) = if a <= b {
        (&input_0, &input_1)
    } else {
        (&input_1, &input_0)
    };
    // A Gaussian is fully specified by its pairwise marginals.
    // Two equivalent expressions give the observed co-information.
    // Subtract the smaller pair of scores when correlations are weak.
    let sources = law.information(&input_0, &input_1, &[])?;
    if sources < a.min(b) {
        let co = sources - law.information(&input_0, &input_1, &target)?;
        if [a, b, shared, co].iter().all(|v| v.is_finite()) {
            let red = shared.max(co).min(a).min(b);
            return Ok(IDepResult {
                red,
                unq0: a - red,
                unq1: b - red,
                syn: (red - co).max(0.0),
            });
        }
    }
    let cmi = law.information(weak, &target, other)?;
    IDepResult::from_dependency_edges(a, b, shared, cmi, cmi)
}

// =========================================================================
// NEW: Alpha-Synergy Decomposition for Gaussian (Varley 2024)
// =========================================================================

pub fn alpha_synergistic_entropy(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, f64), String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    if num_samples.is_none() {
        crate::core_math::check_subset_size(n, Some(alpha))?;
    }
    if num_samples == Some(0) {
        return Err("num_samples must be positive".into());
    }
    if alpha == 0 || alpha > n {
        return Err(format!("alpha must be in 1..={}, got {}", n, alpha));
    }
    let model = LocalGaussian::new(data, cov)?;
    crate::core_math::check_indices(data.nrows(), &[&idxs_])?;
    model.validate(&idxs_)?;
    let h = model.surprisal(&idxs_)?;
    let (a, _) = alpha_entropy(&model, &idxs_, &h, alpha, num_samples, definition, seed)?;
    let mean = a.iter().sum::<f64>() / a.len() as f64;
    Ok((a, mean))
}

fn alpha_entropy(
    model: &LocalGaussian<'_>,
    idxs_: &[usize],
    h_whole: &Array2<f64>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let n = idxs_.len();
    let n_samples = model.data.ncols();

    if alpha == n {
        return Ok((h_whole.clone(), Array2::zeros((1, n_samples))));
    }

    let subsets = crate::core_math::alpha_subsets(n, alpha, num_samples, seed);
    let num_src = subsets.len() as f64;
    let init = match definition {
        "min" => f64::INFINITY,
        "max" => f64::NEG_INFINITY,
        _ => 0.0,
    };
    let mut agg = Array2::<f64>::from_elem((1, n_samples), init);

    // Also accumulate the complementary extremum. Successive orders
    // can differ by a few nats even when both share a huge log score.
    let mut comp = Array2::from_elem((1, n_samples), -init);
    for sub in &subsets {
        let src_set: FxHashSet<usize> = sub.iter().copied().collect();
        let comp_idxs: Vec<usize> = (0..n)
            .filter(|i| !src_set.contains(i))
            .map(|i| idxs_[i])
            .collect();
        let h_comp = model.surprisal(&comp_idxs)?;
        let cancellation = h_whole.iter().zip(h_comp.iter()).any(|(a, b)| {
            (a - b).abs() <= 1e-4 * (a.abs() + b.abs()) || !a.is_finite() || !b.is_finite()
        });
        let direct = if cancellation {
            let ids: Vec<_> = sub.iter().map(|&j| idxs_[j]).collect();
            Some(model.conditional_surprisal(&ids, &comp_idxs)?)
        } else {
            None
        };
        for t in 0..n_samples {
            let h = h_comp[[0, t]];
            let cond = direct
                .as_ref()
                .map_or_else(|| h_whole[[0, t]] - h, |a| a[[0, t]]);
            let (u, v) = (&mut agg[[0, t]], &mut comp[[0, t]]);
            match definition {
                "min" => {
                    *u = u.min(cond);
                    *v = v.max(h);
                }
                "max" => {
                    *u = u.max(cond);
                    *v = v.min(h);
                }
                _ => {
                    *u += cond / num_src;
                    *v += h / num_src;
                }
            }
        }
    }
    Ok((agg, comp))
}

pub fn partial_entropy_spectra(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let idxs_ = resolve_idxs(idxs, data.nrows());
    let n = idxs_.len();
    if num_samples.is_none() {
        crate::core_math::check_subset_size(n, None)?;
    }
    if n == 0 {
        return Err("Entropy spectra require at least one variable".into());
    }
    let n_samples = data.ncols();
    if num_samples == Some(0) || !matches!(definition, "min" | "max" | "avg") {
        return Err("Choose min, max or avg and a positive sample count".into());
    }
    crate::core_math::check_indices(data.nrows(), &[&idxs_])?;
    let model = LocalGaussian::new(data, cov)?;
    model.validate(&idxs_)?;
    let h = model.surprisal(&idxs_)?;

    let mut spectra = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0_f64; n_samples];
    let mut rem = h.clone();
    let mut avg_spec = Vec::with_capacity(n);

    for alpha in 1..=n {
        let (syn_a, complement) = alpha_entropy(
            &model,
            &idxs_,
            &h,
            alpha,
            num_samples,
            definition,
            seed.wrapping_add(alpha as u64),
        )?;
        let mut s_sum = 0.0;
        for t in 0..n_samples {
            let val = if rem[[0, t]].abs() + complement[[0, t]].abs()
                < syn_a[[0, t]].abs() + cum[t].abs()
            {
                rem[[0, t]] - complement[[0, t]]
            } else {
                syn_a[[0, t]] - cum[t]
            };
            rem[[0, t]] = complement[[0, t]];
            spectra[[alpha - 1, t]] = val;
            cum[t] = syn_a[[0, t]];
            s_sum += val;
        }
        avg_spec.push(s_sum / (n_samples as f64));
    }
    Ok((spectra, avg_spec))
}

// If h is a reference surprisal and d = h - h', track the difference
// between extrema without ever subtracting two entropy-sized numbers.
// max(h) - max(h - d) = min_i(d_i + max(h) - h_i).
// For minima reverse both signs. The update also handles tied extrema.
fn update_contrast(best: &mut f64, diff: &mut f64, h: f64, d: f64, maximum: bool) {
    let gap = h - *best;
    if maximum {
        *diff = (*diff + gap.max(0.0)).min(d - gap.min(0.0));
        *best = best.max(h);
    } else {
        *diff = (*diff + gap.min(0.0)).max(d - gap.max(0.0));
        *best = best.min(h);
    }
}

// Cumulative order a equals the full log ratio minus the remaining
// contrast of the complements. Differencing successive remainders gives
// each order, including the final order with an empty complement.
fn contrast_spectra(
    reference: &LocalGaussian<'_>,
    ids: &[usize],
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
    score: impl Fn(&[usize]) -> Result<Array2<f64>, String>,
    conditioned: impl Fn(&[usize], &[usize]) -> Result<Array2<f64>, String>,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let n = ids.len();
    let m = reference.data.ncols();
    if n == 0 || m == 0 || num_samples == Some(0) {
        return Err("Spectra require nonempty variables and a positive sample count".into());
    }
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("Choose min, max or avg for a spectrum".into());
    }
    if num_samples.is_none() {
        crate::core_math::check_subset_size(n, None)?;
    }
    // A very unlikely observation can contribute an enormous common
    // term to adjacent complements. In that case recover the order
    // from the two conditional laws on exactly the same sampled sets.
    let direct = |a: usize| -> Result<Array2<f64>, String> {
        let mut values = Array2::zeros((2, m));
        if a == 0 {
            return Ok(values);
        }
        let subsets =
            crate::core_math::alpha_subsets(n, a, num_samples, seed.wrapping_add(a as u64));
        for (j, selected) in subsets.iter().enumerate() {
            let comp: Vec<_> = (0..n)
                .filter(|i| selected.binary_search(i).is_err())
                .map(|i| ids[i])
                .collect();
            let group: Vec<_> = selected.iter().map(|&i| ids[i]).collect();
            let pair = [
                reference.conditional_surprisal(&group, &comp)?,
                conditioned(&group, &comp)?,
            ];
            for (mut out, scores) in values.rows_mut().into_iter().zip(pair) {
                for (value, &score) in out.iter_mut().zip(scores.iter()) {
                    *value = match definition {
                        "avg" => *value + score / subsets.len() as f64,
                        _ if j == 0 => score,
                        "min" => f64::min(*value, score),
                        _ => f64::max(*value, score),
                    };
                }
            }
        }
        Ok(values)
    };
    let mut previous = score(ids)?;
    let mut orders = Array2::<f64>::zeros((n, m));
    let mut averages = Vec::with_capacity(n);
    for a in 1..=n {
        let mut next = Array2::<f64>::zeros((1, m));
        if a < n {
            let subsets =
                crate::core_math::alpha_subsets(n, a, num_samples, seed.wrapping_add(a as u64));
            let mut best = vec![0.0; m];
            for (j, selected) in subsets.iter().enumerate() {
                let comp: Vec<_> = (0..n)
                    .filter(|i| selected.binary_search(i).is_err())
                    .map(|i| ids[i])
                    .collect();
                let d = score(&comp)?;
                if definition == "avg" {
                    next.scaled_add(1.0 / subsets.len() as f64, &d);
                } else {
                    let h = reference.surprisal(&comp)?;
                    for t in 0..m {
                        if j == 0 {
                            best[t] = h[[0, t]];
                            next[[0, t]] = d[[0, t]];
                        } else {
                            // A minimum conditional surprisal selects the
                            // maximum complementary surprisal and vice versa.
                            update_contrast(
                                &mut best[t],
                                &mut next[[0, t]],
                                h[[0, t]],
                                d[[0, t]],
                                definition == "min",
                            );
                        }
                    }
                }
            }
        }
        let mut row = orders.row_mut(a - 1);
        row.assign(&(&previous.row(0) - &next.row(0)));
        if row.iter().enumerate().any(|(t, &v)| {
            let magnitude = previous[[0, t]].abs().max(next[[0, t]].abs());
            magnitude > 1.0 && v.abs() < 1e-4 * magnitude
        }) {
            let old = direct(a - 1)?;
            let new = direct(a)?;
            for t in 0..m {
                let terms = [new[[0, t]], -new[[1, t]], -old[[0, t]], old[[1, t]]];
                let alt_size = terms.iter().map(|x| x.abs()).fold(0.0, f64::max);
                if alt_size < previous[[0, t]].abs().max(next[[0, t]].abs()) {
                    row[t] = crate::core_math::compensated_sum(terms);
                }
            }
        }
        averages.push(row.iter().sum::<f64>() / m as f64);
        previous = next;
    }
    Ok((orders, averages))
}

pub fn partial_kullback_leibler_spectra(
    data: &ArrayView2<f64>,
    cov_posterior: &ArrayView2<f64>,
    cov_prior: &ArrayView2<f64>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let ids = resolve_idxs(idxs, data.nrows());
    crate::core_math::check_indices(data.nrows(), &[&ids])?;
    if cov_prior.dim() != (data.nrows(), data.nrows()) || cov_posterior.dim() != cov_prior.dim() {
        return Err(
            "The data and both covariance matrices must have the same dimensionality".into(),
        );
    }
    let reference = LocalGaussian::new(data, Some(cov_prior))?;
    let posterior = LocalGaussian::new(data, Some(cov_posterior))?;
    contrast_spectra(
        &reference,
        &ids,
        num_samples,
        definition,
        seed,
        |s| {
            local_kullback_leibler_divergence(
                &submatrix(cov_posterior, s).view(),
                &submatrix(cov_prior, s).view(),
                &subrows(data, s).view(),
            )
        },
        |s, c| posterior.conditional_surprisal(s, c),
    )
}

pub fn partial_total_correlation_spectra(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    idxs: Option<&[usize]>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let ids = resolve_idxs(idxs, data.nrows());
    crate::core_math::check_indices(data.nrows(), &[&ids])?;
    let model = LocalGaussian::new(data, cov)?;
    model.validate(&ids)?;
    let independent = LocalGaussian {
        fitted: false,
        data: model.data.view().into(),
        cov: Array2::from_diag(&model.cov.diag()).into(),
        units: model.units.clone(),
    };
    contrast_spectra(
        &independent,
        &ids,
        num_samples,
        definition,
        seed,
        |s| total_correlation_for(&model, s),
        |s, c| model.conditional_surprisal(s, c),
    )
}

pub fn partial_information_spectra(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    if inputs.is_empty() || target.is_empty() {
        return Err("Information spectra require nonempty input and target groups".into());
    }
    crate::core_math::check_indices(data.nrows(), &[inputs, target])?;
    let model = LocalGaussian::new(data, cov)?;
    model.validate(&[inputs, target].concat())?;
    contrast_spectra(
        &model,
        inputs,
        num_samples,
        definition,
        seed,
        |s| information_for(&model, s, target, &[]).map(crate::spectra::row),
        |s, c| model.conditional_surprisal(s, &[c, target].concat()),
    )
}

// =========================================================================
// Temporal Spectral Rates (Pure Rust Welch CSD via rustfft!)
// =========================================================================

pub fn fftfreqs_hz(nperseg: usize, fs: f64) -> Vec<f64> {
    let m = nperseg as isize;
    let half = m / 2;
    let scale = fs / (nperseg as f64);
    let mut freqs = Vec::with_capacity(nperseg);
    // fftshift(fftfreq(nperseg, d=1/fs)):
    // For even m: -m/2 .. m/2 - 1
    // For odd m:  -(m-1)/2 .. (m-1)/2
    let start = -half;
    for k in 0..nperseg {
        freqs.push(((start + (k as isize)) as f64) * scale);
    }
    freqs
}

/// Construct Welch cross-spectral density tensor `S` of shape `(nperseg, N, N)` and `omega` of length `nperseg`,
/// matching `scipy.signal.csd(..., return_onesided=False, fs=fs, nperseg=nperseg)` with periodic Hann window,
/// 50% overlap, and constant detrending per segment!
pub fn construct_csd_tensor(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Array3<Complex64>, Vec<f64>) {
    let (mut s, units) = per_sample_spectrum(idxs, data, fs, nperseg);
    let fs_unit = crate::core_math::binary_unit(fs);
    let mantissa = fs / fs_unit;
    for ((_, i, j), val) in s.indexed_iter_mut() {
        let restore =
            |x| crate::core_math::rescale_product(x / mantissa, units[i], units[j], fs_unit);
        let power = val.re;
        *val = Complex64::new(restore(val.re), restore(val.im));
        if i == j && power > 0.0 && val.re == 0.0 {
            val.re = f64::NAN; // Power is outside the physical density's f64 range.
        }
    }
    let omega = fftfreqs_hz(s.shape()[0], TWO_PI);
    (s, omega)
}

#[inline]
fn fast_segment_center(seg: &[f64]) -> (f64, f64) {
    let m = seg.len();
    if m == 0 {
        return (0.0, 0.0);
    }
    let origin = seg[0];
    if origin.is_finite() && origin.abs() <= 1e6 {
        let mut diff_sum = 0.0_f64;
        let mut diff_abs = 0.0_f64;
        for &v in seg {
            let d = v - origin;
            diff_sum += d;
            diff_abs += d.abs();
        }
        let shift = diff_sum / (m as f64);
        let mean = origin + shift;
        if diff_abs.is_finite()
            && mean.is_finite()
            && diff_abs <= 1e6 * (m as f64)
            && (diff_abs == 0.0
                || diff_sum.abs() >= 1e-6 * diff_abs
                || diff_abs <= 1e-6 * origin.abs() * (m as f64))
            && mean.abs() >= 1e-6 * origin.abs()
        {
            let z = mean - origin;
            return (mean, (origin - (mean - z)) + (shift - z));
        }
    }
    row_center(ArrayView1::from(seg))
}

// Work in cycles per sample. This is fs times the density per Hz, so
// the sampling frequency cancels exactly, including for entropy rates.
// Only the public CSD needs physical units. Dependence ratios are
// invariant under the change of units, and entropy gains sum(log u_i).
fn per_sample_spectrum(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Array3<Complex64>, Vec<f64>) {
    // Single parallel pass over selected channels for both finiteness and scaling units.
    let (n_rows_data, n_samples_data) = data.dim();
    let strides = data.strides();
    let is_f_order = n_rows_data > 1
        && n_samples_data > 0
        && strides[0] == 1
        && strides[1] == n_rows_data as isize;
    let row_stats: Vec<(bool, f64)> = if is_f_order && n_samples_data >= 16384 {
        let src = data.as_slice_memory_order().expect("F-order contiguous");
        let n_ch = idxs.len();
        src.par_chunks(8192 * n_rows_data)
            .map(|chunk| {
                let mut local = vec![(true, 0.0_f64); n_ch];
                for col in chunk.chunks_exact(n_rows_data) {
                    for (ci, &r) in idxs.iter().enumerate() {
                        let v = col[r];
                        local[ci].0 &= v.is_finite();
                        let av = v.abs();
                        if av > local[ci].1 {
                            local[ci].1 = av;
                        }
                    }
                }
                local
            })
            .reduce(
                || vec![(true, 0.0_f64); n_ch],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        x.0 &= y.0;
                        if y.1 > x.1 {
                            x.1 = y.1;
                        }
                    }
                    a
                },
            )
    } else {
        idxs.par_iter()
            .map(|&r| {
                let row = data.row(r);
                let mut finite = true;
                let mut max_abs = 0.0_f64;
                for &v in row.iter() {
                    finite &= v.is_finite();
                    let av = v.abs();
                    if av > max_abs {
                        max_abs = av;
                    }
                }
                (finite, max_abs)
            })
            .collect()
    };
    let all_finite = row_stats.iter().all(|&(f, _)| f);
    let needs_units = row_stats
        .iter()
        .any(|&(_, m)| m > 0.0 && m.is_finite() && !(1e-130..=1e130).contains(&m));

    let (data, units, sel_idxs): (CowArray<'_, f64, Ix2>, Vec<f64>, Vec<usize>) = if needs_units {
        let u: Vec<f64> = row_stats
            .iter()
            .map(|&(_, m)| {
                if m > 0.0 && m.is_finite() && !(1e-130..=1e130).contains(&m) {
                    crate::core_math::binary_unit(m)
                } else {
                    1.0
                }
            })
            .collect();
        let sub = subrows(data, idxs);
        let scaled = crate::core_math::in_units(&sub.view(), &u);
        (scaled.into(), u, (0..idxs.len()).collect())
    } else {
        ((*data).into(), vec![1.0; idxs.len()], idxs.to_vec())
    };
    let n_ch = sel_idxs.len();
    let n_samples = data.ncols();
    let m = nperseg.min(n_samples);
    let noverlap = m / 2;
    let step = (m - noverlap).max(1);
    let n_segs = if n_samples >= m {
        (n_samples - m) / step + 1
    } else {
        1
    };

    // Periodic Hann window (scipy.signal.get_window('hann', m, fftbins=True))
    let window: Vec<f64> = (0..m)
        .map(|k| 0.5 - 0.5 * (TWO_PI * (k as f64) / (m as f64)).cos())
        .collect();
    let win_energy: f64 = window.iter().map(|w| w * w).sum();
    let scale = if all_finite && fs.is_finite() && fs > 0.0 {
        1.0 / (win_energy * n_segs as f64)
    } else {
        f64::NAN
    };

    let half_len = m / 2 + 1;
    let even_m = m >= 2 && m % 2 == 0;
    let mut planner = FftPlanner::<f64>::new();
    let fft_full = planner.plan_fft_forward(m);
    let fft_half = if even_m {
        Some(planner.plan_fft_forward(m / 2))
    } else {
        None
    };
    let twiddles: Vec<Complex64> = if fft_half.is_some() {
        let h = m / 2;
        (0..h)
            .map(|f| {
                let angle = -TWO_PI * (f as f64) / (m as f64);
                Complex64::new(angle.cos(), angle.sin())
            })
            .collect()
    } else {
        Vec::new()
    };
    // Fixed chunks and a fixed merge order make the result independent
    // of Rayon scheduling. Bound the scratch space for large spectra.
    let half_shift = m.div_ceil(2);
    let n_pairs = n_ch * (n_ch + 1) / 2;
    let chunks = (1_048_576 / (n_pairs * half_len).max(1))
        .clamp(1, 16)
        .min(n_segs);
    let data_f_slice: Option<(&[f64], usize)> = {
        let s = data.strides();
        let nr = data.nrows();
        if nr > 1 && n_samples > 0 && s[0] == 1 && s[1] == nr as isize {
            data.as_slice_memory_order().map(|sl| (sl, nr))
        } else {
            None
        }
    };
    let partials: Vec<_> = (0..chunks)
        .into_par_iter()
        .map(|chunk| {
            let mut acc = vec![Complex64::default(); n_pairs * half_len];
            let mut ch_ffts = vec![vec![Complex64::default(); half_len]; n_ch];
            let mut seg_bufs = vec![vec![0.0_f64; m]; n_ch];
            let mut seg_centers = vec![(0.0_f64, 0.0_f64); n_ch];
            let mut seg_max = vec![0.0_f64; n_ch];
            let mut buf_full = vec![Complex64::default(); m];
            let mut scratch_full = vec![Complex64::default(); fft_full.get_inplace_scratch_len()];
            let mut buf_half = if fft_half.is_some() {
                vec![Complex64::default(); m / 2]
            } else {
                Vec::new()
            };
            let mut scratch_half = match &fft_half {
                Some(fh) => vec![Complex64::default(); fh.get_inplace_scratch_len()],
                None => Vec::new(),
            };

            for seg in (chunk * n_segs / chunks)..((chunk + 1) * n_segs / chunks) {
                let start = seg * step;

                // Extract all selected channels for this segment once sequentially.
                if let Some((f_src, nr)) = data_f_slice {
                    let base = start * nr;
                    for k in 0..m {
                        let col = &f_src[base + k * nr..base + (k + 1) * nr];
                        for ci in 0..n_ch {
                            seg_bufs[ci][k] = col[sel_idxs[ci]];
                        }
                    }
                } else {
                    for ci in 0..n_ch {
                        let s = data.slice(ndarray::s![sel_idxs[ci], start..start + m]);
                        if let Some(sl) = s.as_slice() {
                            seg_bufs[ci].copy_from_slice(sl);
                        } else {
                            for k in 0..m {
                                seg_bufs[ci][k] = s[k];
                            }
                        }
                    }
                }

                // Center each channel and compute per-segment centered scale so shared DC offsets
                // or bursty spikes in other segments cannot bypass the 2-channel packing guard.
                for ci in 0..n_ch {
                    let s = &seg_bufs[ci];
                    let (o, sh) = fast_segment_center(s);
                    seg_centers[ci] = (o, sh);
                    let mut mx = 0.0_f64;
                    for &v in s {
                        let a = ((v - o) - sh).abs();
                        if a > mx {
                            mx = a;
                        }
                    }
                    seg_max[ci] = mx;
                }

                // Pack comparable-scale pairs of real channels into one complex FFT;
                // run mismatched or odd channels individually (half-size real FFT if even m).
                let mut ch = 0usize;
                while ch < n_ch {
                    let can_pack_pair = if ch + 1 < n_ch {
                        let (ma, mb) = (seg_max[ch], seg_max[ch + 1]);
                        ma > 0.0 && mb > 0.0 && ma <= 16.0 * mb && mb <= 16.0 * ma
                    } else {
                        false
                    };
                    if can_pack_pair {
                        let s0 = &seg_bufs[ch];
                        let s1 = &seg_bufs[ch + 1];
                        let (o0, sh0) = seg_centers[ch];
                        let (o1, sh1) = seg_centers[ch + 1];
                        for k in 0..m {
                            let w = window[k];
                            buf_full[k] = Complex64::new(
                                ((s0[k] - o0) - sh0) * w,
                                ((s1[k] - o1) - sh1) * w,
                            );
                        }
                        fft_full.process_with_scratch(&mut buf_full, &mut scratch_full);

                        let (first_slice, second_slice) = ch_ffts.split_at_mut(ch + 1);
                        let f0 = &mut first_slice[ch];
                        let f1 = &mut second_slice[0];
                        f0[0] = Complex64::new(buf_full[0].re, 0.0);
                        f1[0] = Complex64::new(buf_full[0].im, 0.0);
                        for f in 1..half_len {
                            let z1 = buf_full[f];
                            let z2 = buf_full[m - f];
                            f0[f] = Complex64::new(0.5 * (z1.re + z2.re), 0.5 * (z1.im - z2.im));
                            f1[f] = Complex64::new(0.5 * (z1.im + z2.im), 0.5 * (z2.re - z1.re));
                        }
                        ch += 2;
                    } else {
                        let s = &seg_bufs[ch];
                        let (o, sh) = seg_centers[ch];
                        let fc = &mut ch_ffts[ch];
                        if let Some(ref fh) = fft_half {
                            let h = m / 2;
                            for k in 0..h {
                                let re = ((s[2 * k] - o) - sh) * window[2 * k];
                                let im = ((s[2 * k + 1] - o) - sh) * window[2 * k + 1];
                                buf_half[k] = Complex64::new(re, im);
                            }
                            fh.process_with_scratch(&mut buf_half, &mut scratch_half);
                            let z0 = buf_half[0];
                            fc[0] = Complex64::new(z0.re + z0.im, 0.0);
                            fc[h] = Complex64::new(z0.re - z0.im, 0.0);
                            for f in 1..h {
                                let z1 = buf_half[f];
                                let z2 = buf_half[h - f];
                                let even =
                                    Complex64::new(0.5 * (z1.re + z2.re), 0.5 * (z1.im - z2.im));
                                let odd =
                                    Complex64::new(0.5 * (z1.im + z2.im), 0.5 * (z2.re - z1.re));
                                fc[f] = even + twiddles[f] * odd;
                            }
                        } else {
                            for k in 0..m {
                                buf_full[k] = Complex64::new(((s[k] - o) - sh) * window[k], 0.0);
                            }
                            fft_full.process_with_scratch(&mut buf_full, &mut scratch_full);
                            fc[..half_len].copy_from_slice(&buf_full[..half_len]);
                        }
                        ch += 1;
                    }
                }

                // Accumulate only non-redundant frequencies 0..=m/2 (Hermitian symmetry).
                let mut pair_idx = 0;
                for i in 0..n_ch {
                    let fi = &ch_ffts[i];
                    for j in 0..=i {
                        let base = pair_idx * half_len;
                        let fj = &ch_ffts[j];
                        let dst = &mut acc[base..base + half_len];
                        if i == j {
                            for f in 0..half_len {
                                let v = fi[f];
                                dst[f].re += v.re * v.re + v.im * v.im;
                            }
                        } else {
                            for f in 0..half_len {
                                dst[f] += fi[f].conj() * fj[f];
                            }
                        }
                        pair_idx += 1;
                    }
                }
            }
            acc
        })
        .collect();
    let csd_accum = partials
        .into_iter()
        .reduce(|mut a, b| {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
            a
        })
        .unwrap_or_default();

    let mut s_tensor = Array3::<Complex64>::zeros((m, n_ch, n_ch));
    let mut pair_idx = 0;
    for i in 0..n_ch {
        for j in 0..=i {
            let base = pair_idx * half_len;
            for f in 0..m {
                // fftshift mapping: src index in unshifted FFT -> dst index in shifted array
                let src = (f + half_shift) % m;
                let raw = if src < half_len {
                    csd_accum[base + src]
                } else {
                    csd_accum[base + (m - src)].conj()
                };
                let val = raw * scale;
                if i == j {
                    s_tensor[[f, i, i]] = Complex64::new(val.re, 0.0);
                } else {
                    s_tensor[[f, i, j]] = val;
                    s_tensor[[f, j, i]] = val.conj();
                }
            }
            pair_idx += 1;
        }
    }

    (s_tensor, units)
}

// The shifted FFT grid has m distinct bins on a circle. Integrate the closing
// interval too: periodic trapezoidal quadrature divided by 2π is the mean.
fn spectral_mean(ptw: Vec<f64>) -> (Vec<f64>, f64) {
    let avg = ptw.iter().sum::<f64>() / ptw.len() as f64;
    (ptw, avg)
}

// Each Welch bin is a Gram matrix. Reject a numerically rank-deficient bin
// instead of using log(abs(det)) of a round-off residual. Scaling each pivot
// relative to its own channel keeps the check independent of physical units.
fn spectral_factor(s: &ArrayView2<Complex64>, check_volume: bool) -> Option<Array2<Complex64>> {
    let n = s.nrows();
    let mut l = Array2::<Complex64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut r = s[[i, j]];
            for k in 0..j {
                r -= l[[i, k]] * l[[j, k]].conj();
            }
            if i == j {
                if !r.re.is_finite() || r.re <= f64::EPSILON * n as f64 * s[[i, i]].re {
                    return None;
                }
                l[[i, i]] = Complex64::new(r.re.sqrt(), 0.0);
            } else {
                l[[i, j]] = r / l[[j, j]].re;
            }
        }
    }
    // A dependent channel may produce a positive last pivot because
    // earlier solves rounded, especially after a channel permutation.
    // Test small normalized volumes in a real representation. Each
    // eigenvalue of the Hermitian matrix occurs twice in this block.
    let volume: f64 = (0..n).map(|i| l[[i, i]].re / s[[i, i]].re.sqrt()).product();
    if check_volume && volume <= 1.0 / 256.0 {
        return None;
    }
    if volume <= 2.0 * n as f64 * (std::f64::consts::E * f64::EPSILON).sqrt() {
        let real = Array2::from_shape_fn((2 * n, 2 * n), |(i, j)| {
            let z = s[[i % n, j % n]];
            match (i < n, j < n) {
                (true, false) => -z.im,
                (false, true) => z.im,
                _ => z.re,
            }
        });
        if crate::core_math::covariance_rank(&real.view()).ok()? < 2 * n {
            return None;
        }
    }
    Some(l)
}

// Whiten each marginal block separately. For MI the block diagonal
// model is S_X ⊕ S_Y, for TC it is diag(S). The whitened Cholesky rows
// have unit norm, so log(B_ii²) = log1p(-sum_{j<i} |B_ij|²) even when
// the diagonal has rounded to one. The X block contributes exactly zero.
fn spectral_dependence(s: &ArrayView2<Complex64>, split: Option<usize>) -> f64 {
    let Some(mut b) = spectral_factor(s, true) else {
        return f64::NAN;
    };
    let start = split.unwrap_or(0);
    let marginal = if split.is_some() && start + 1 < s.nrows() {
        let Some(y) = spectral_factor(&s.slice(ndarray::s![start.., start..]), true) else {
            return f64::NAN;
        };
        Some(y)
    } else {
        None
    };
    let mut total = 0.0;
    for i in start..b.nrows() {
        let scale = match &marginal {
            Some(y) => y[[i - start, i - start]].re,
            None => s[[i, i]].re.sqrt(),
        };
        let mut r2 = 0.0;
        for j in 0..i {
            let mut v = b[[i, j]];
            if let Some(y) = &marginal {
                for k in start.max(j)..i {
                    v -= y[[i - start, k - start]] * b[[k, j]];
                }
            }
            b[[i, j]] = v / scale;
            r2 += b[[i, j]].norm_sqr();
        }
        b[[i, i]] /= scale;
        total -= if r2 < 0.5 {
            0.5 * (-r2).ln_1p()
        } else {
            b[[i, i]].re.ln()
        };
    }
    total
}

/// Rank is relative to each channel's own scale. In an empty frequency
/// bin, all entries can consist solely of window and FFT roundoff. Bound
/// the amplitude error per FFT stage and square it for the power test.
/// Keep the public Welch tensor unchanged.
fn rate_spectrum(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Array3<Complex64>, Vec<f64>) {
    let (mut s, units) = per_sample_spectrum(idxs, data, fs, nperseg);
    let m = s.shape()[0];
    let rel = (8.0 * f64::EPSILON * (1.0 + (m as f64).log2())).powi(2);
    for i in 0..idxs.len() {
        let peak = (0..m).map(|f| s[[f, i, i]].re).fold(0.0, f64::max);
        for f in 0..m {
            if s[[f, i, i]].re <= rel * peak {
                for j in 0..idxs.len() {
                    s[[f, i, j]] = Complex64::default();
                    s[[f, j, i]] = Complex64::default();
                }
            }
        }
    }
    (s, units)
}

// A linear change of coordinates commutes with detrending, the Hann
// window and the FFT. In ill-conditioned bins, computing the Gram first
// loses the innovation. Orthogonalize the observations before the FFT,
// then restore log |det L| for the full set and each required marginal.
struct Welch<'a, 'd> {
    ids: &'a [usize],
    data: &'a ArrayView2<'d, f64>,
    s: Array3<Complex64>,
    units: Vec<f64>,
}

impl<'a, 'd> Welch<'a, 'd> {
    fn new(ids: &'a [usize], data: &'a ArrayView2<'d, f64>, fs: f64, m: usize) -> Self {
        let (s, units) = rate_spectrum(ids, data, fs, m);
        Self {
            ids,
            data,
            s,
            units,
        }
    }

    fn log_volume(&self, ids: &[usize]) -> Option<Vec<f64>> {
        let m = self.s.shape()[0];
        let n = ids.len();
        if self.s.is_empty() || (self.data.ncols() - m) / (m - m / 2) + 1 < n {
            return None;
        }
        let rows = Array2::from_shape_fn((n, self.data.ncols()), |(i, t)| {
            self.data[[self.ids[ids[i]], t]] / self.units[ids[i]]
        });
        let cov = crate::core_math::scaled_cov_matrix(&rows.view(), 0.0);
        let sample = empirical::Sample::full(&rows.view(), &cov).ok()?;
        let order: Vec<_> = (0..n).collect();
        let f = sample.factors(&order).ok()?;
        let jacobian = crate::core_math::compensated_sum(
            (0..n).map(|i| f.units[i].ln() + 0.5 * f.work[[i, i]].total().ln()),
        );
        let z = sample.standardized(&order, &f, 0);
        let (s, _) = rate_spectrum(&order, &z.view(), 1.0, m);
        Some(
            s.outer_iter()
                .map(|bin| {
                    spectral_factor(&bin, false).map_or(f64::NAN, |l| {
                        jacobian + l.diag().iter().map(|x| x.re.ln()).sum::<f64>()
                    })
                })
                .collect(),
        )
    }

    fn refine(&self, ids: &[usize], bins: &mut [f64], split: Option<usize>, entropy: Option<f64>) {
        if ids.len() < 2
            || bins.iter().all(|v| v.is_finite())
            || self.s.iter().any(|z| !z.is_finite())
        {
            return;
        }
        let Some(joint) = self.log_volume(ids) else {
            return;
        };
        let groups = if let Some(k) = split {
            let (Some(x), Some(y)) = (self.log_volume(&ids[..k]), self.log_volume(&ids[k..]))
            else {
                return;
            };
            Some((x, y))
        } else {
            None
        };
        for (f, bin) in bins.iter_mut().enumerate() {
            if bin.is_finite()
                || !joint[f].is_finite()
                || ids
                    .iter()
                    .any(|&i| !self.s[[f, i, i]].re.is_finite() || self.s[[f, i, i]].re <= 0.0)
            {
                continue;
            }
            if let Some(base) = entropy {
                *bin = base + joint[f];
            } else {
                let marginal = match &groups {
                    Some((x, y)) => x[f] + y[f],
                    None => {
                        0.5 * crate::core_math::compensated_sum(
                            ids.iter().map(|&i| self.s[[f, i, i]].re.ln()),
                        )
                    }
                };
                if marginal.is_finite() {
                    *bin = (marginal - joint[f]).max(0.0);
                }
            }
        }
    }

    fn total_correlation(&self, ids: &[usize]) -> Vec<f64> {
        let mut bins = tc_rate_from_csd(&self.s, ids);
        self.refine(ids, &mut bins, None, None);
        bins
    }
}

pub fn differential_entropy_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let n = idxs.len() as f64;
    let welch = Welch::new(idxs, data, fs, nperseg);
    let (s, units) = (&welch.s, &welch.units);
    let m = s.shape()[0];
    let const_term = n * LN_TWO_PI_E + 2.0 * units.iter().map(|u| u.ln()).sum::<f64>();
    let mut ptw: Vec<f64> = (0..m)
        .into_par_iter()
        .map(|f| {
            let mat = s.index_axis(ndarray::Axis(0), f);
            if mat.iter().any(|z| !z.is_finite()) {
                return f64::NAN;
            }
            let Some(l) = spectral_factor(&mat, true) else {
                return f64::NEG_INFINITY;
            };
            let logdet = 2.0 * l.diag().iter().map(|z| z.re.ln()).sum::<f64>();
            0.5 * (const_term + logdet)
        })
        .collect();
    welch.refine(
        &(0..idxs.len()).collect::<Vec<_>>(),
        &mut ptw,
        None,
        Some(0.5 * const_term),
    );
    spectral_mean(ptw)
}

pub fn mutual_information_rate(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let nx = idxs_x.len();
    let ny = idxs_y.len();
    let mut idxs_all = Vec::with_capacity(nx + ny);
    idxs_all.extend_from_slice(idxs_x);
    idxs_all.extend_from_slice(idxs_y);

    let welch = Welch::new(&idxs_all, data, fs, nperseg);
    let s = &welch.s;
    let m = s.shape()[0];

    let mut ptw: Vec<f64> = (0..m)
        .into_par_iter()
        .map(|f| spectral_dependence(&s.index_axis(ndarray::Axis(0), f), Some(nx)))
        .collect();
    welch.refine(
        &(0..idxs_all.len()).collect::<Vec<_>>(),
        &mut ptw,
        Some(nx),
        None,
    );
    spectral_mean(ptw)
}

fn tc_rate_from_csd(s: &Array3<Complex64>, sub_idxs: &[usize]) -> Vec<f64> {
    let m = s.shape()[0];
    let k = sub_idxs.len();
    (0..m)
        .into_par_iter()
        .map(|f| {
            let mut sub = Array2::<Complex64>::zeros((k, k));
            for (r, &ri) in sub_idxs.iter().enumerate() {
                for (c, &ci) in sub_idxs.iter().enumerate() {
                    sub[[r, c]] = s[[f, ri, ci]];
                }
            }
            spectral_dependence(&sub.view(), None)
        })
        .collect()
}

pub fn total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let welch = Welch::new(idxs, data, fs, nperseg);
    let all_local: Vec<usize> = (0..idxs.len()).collect();
    let ptw = welch.total_correlation(&all_local);
    spectral_mean(ptw)
}

pub fn k_wms_rate(
    idxs: &[usize],
    k: i64,
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let n = idxs.len();
    let welch = Welch::new(idxs, data, fs, nperseg);
    let m = welch.s.shape()[0];
    let all_local: Vec<usize> = (0..n).collect();
    let tc_whole = welch.total_correlation(&all_local);
    let coeff = n as f64 - k as f64;
    let mut ptw: Vec<f64> = tc_whole.into_iter().map(|v| v * coeff).collect();
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        let tc_r = welch.total_correlation(&rem);
        for f in 0..m {
            ptw[f] -= tc_r[f];
        }
    }
    spectral_mean(ptw)
}

pub fn s_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    k_wms_rate(idxs, 0, data, fs, nperseg)
}

pub fn dual_total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    k_wms_rate(idxs, 1, data, fs, nperseg)
}

pub fn o_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    fs: f64,
    nperseg: usize,
) -> (Vec<f64>, f64) {
    let (ptw, avg) = k_wms_rate(idxs, 2, data, fs, nperseg);
    (ptw.into_iter().map(|v| -v).collect(), -avg)
}

// =========================================================================
// Optimization (Simulated Annealing & Irreducible Synergy)
// =========================================================================

pub fn irreducible_synergy(cov: &ArrayView2<f64>, inputs: &[usize]) -> Result<bool, String> {
    let mut order = inputs.to_vec();
    order.sort_unstable();
    let inputs = &order;
    let val = o_information(cov, Some(inputs));
    // O subtracts up to n total correlations. Equality must not become
    // strict improvement, even when a deletion removes independent noise.
    let tc = total_correlation(cov, Some(inputs));
    let scale = if tc.is_finite() { tc } else { val.abs() };
    let tol = 32.0 * f64::EPSILON * inputs.len() as f64 * scale;
    if !val.is_finite() || val >= -tol {
        return Err("This only works for initially synergy-dominated subsets.".into());
    }
    let n = inputs.len();
    for i in 0..n {
        let reduced: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| inputs[j]).collect();
        let score = o_information(cov, Some(&reduced));
        if !score.is_finite() {
            return Err("Undefined O-information after removing a variable.".into());
        }
        if score < val - tol {
            return Ok(false);
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub fn simulated_annealing_with_fn<F>(
    cov: &ArrayView2<f64>,
    mut func: F,
    size: usize,
    mut temperature: f64,
    cooling_rate: f64,
    min_temperature: f64,
    iters_per_temperature: usize,
    convergence_window: usize,
    convergence_threshold: f64,
    seed: u64,
) -> Result<(Vec<usize>, f64, Vec<f64>), String>
where
    F: FnMut(&ArrayView2<f64>, &[usize]) -> Result<f64, String>,
{
    if !temperature.is_finite()
        || temperature <= 0.0
        || !min_temperature.is_finite()
        || min_temperature <= 0.0
        || !(0.0 < cooling_rate && cooling_rate < 1.0)
    {
        return Err("Temperatures must be finite and positive with 0 < cooling_rate < 1.".into());
    }
    if iters_per_temperature == 0
        || convergence_window == 0
        || !convergence_threshold.is_finite()
        || convergence_threshold < 0.0
    {
        return Err(
            "iters_per_temperature and convergence_window must be positive with finite nonnegative convergence_threshold.".into(),
        );
    }
    if cov.nrows() != cov.ncols() {
        return Err("Covariance matrix must be square.".into());
    }
    let n_total = cov.nrows();
    if size == 0 || size >= n_total {
        return Err("size must be in 1..cov.nrows()".into());
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut all: Vec<usize> = (0..n_total).collect();
    all.shuffle(&mut rng);
    let mut chosen: Vec<usize> = all[..size].to_vec();
    chosen.sort_unstable();
    let mut available: Vec<usize> = all[size..].to_vec();
    available.sort_unstable();

    let mut value = func(cov, &chosen)?;
    if !value.is_finite() {
        return Err("The annealing objective must be finite.".into());
    }
    let mut best_value = value;
    let mut best_set = chosen.clone();

    let mut cache: FxHashMap<Vec<usize>, f64> = FxHashMap::default();
    cache.insert(chosen.clone(), value);

    let mut values = Vec::new();
    let mut counter = 0usize;

    while temperature > min_temperature {
        for _ in 0..iters_per_temperature {
            let ci = rng.random_range(0..chosen.len());
            let ai = rng.random_range(0..available.len());
            let out_el = chosen[ci];
            let in_el = available[ai];

            let mut candidate = chosen.clone();
            candidate[ci] = in_el;
            candidate.sort_unstable();

            let new_value = if let Some(&cached) = cache.get(&candidate) {
                cached
            } else {
                let v = func(cov, &candidate)?;
                if !v.is_finite() {
                    return Err("The annealing objective must be finite.".into());
                }
                cache.insert(candidate.clone(), v);
                v
            };

            let diff = (new_value - value) / (value.abs() + 1e-9);
            if new_value > best_value {
                best_value = new_value;
                best_set = candidate.clone();
            }

            if diff > 0.0 || rng.random::<f64>() < (diff / temperature).exp() {
                chosen = candidate;
                available[ai] = out_el;
                available.sort_unstable();
                value = new_value;
            }
        }

        values.push(value);
        counter += 1;

        if counter > convergence_window {
            let slice = &values[counter - convergence_window..counter];
            let mean = slice.iter().sum::<f64>() / (convergence_window as f64);
            let var = slice
                .iter()
                .map(|&v| (v - mean).powi(2))
                .sum::<f64>()
                / (convergence_window as f64);
            let std = var.sqrt();
            if std < convergence_threshold {
                if value < best_value {
                    chosen = best_set.clone();
                    let best_hash: FxHashSet<usize> = chosen.iter().copied().collect();
                    available = (0..n_total).filter(|i| !best_hash.contains(i)).collect();
                    value = best_value;
                } else {
                    break;
                }
            }
        }
        let next = temperature * cooling_rate;
        if next >= temperature {
            break;
        }
        temperature = next;
    }

    Ok((best_set, best_value, values))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_extrema_match_exact_integer_differences() {
        for maximum in [false, true] {
            let select = |a: f64, b: f64| if maximum { a.max(b) } else { a.min(b) };
            for a in -3..=3 {
                for b in -3..=3 {
                    for x in -3..=3 {
                        for y in -3..=3 {
                            let (a, b, x, y) = (a as f64, b as f64, x as f64, y as f64);
                            let (mut h, mut d) = (a, a - x);
                            update_contrast(&mut h, &mut d, b, b - y, maximum);
                            assert_eq!(h, select(a, b));
                            assert_eq!(d, select(a, b) - select(x, y));
                        }
                    }
                }
            }
        }
    }

    fn equicorr(n: usize, rho: f64) -> Array2<f64> {
        let mut c = Array2::from_elem((n, n), rho);
        for i in 0..n {
            c[[i, i]] = 1.0;
        }
        c
    }

    #[test]
    fn test_gaussian_analytic_measures() {
        let cov = equicorr(4, 0.5);
        let tc = total_correlation(&cov.view(), None);
        let dtc = dual_total_correlation(&cov.view(), None);
        let o = o_information(&cov.view(), None);
        let s = s_information(&cov.view(), None);

        let tc_analytic = -1.5 * (0.5_f64).ln() - 0.5 * (2.5_f64).ln();
        assert!((tc - tc_analytic).abs() < 1e-12);
        assert!((tc - dtc - o).abs() < 1e-12);
        assert!((tc + dtc - s).abs() < 1e-12);

        // Connected information for Gaussian: [TC, 0, 0]
        let ci = connected_information(&cov.view(), None, None).unwrap();
        assert_eq!(ci.len(), 3);
        assert!((ci[0] - tc).abs() < 1e-12);
        assert!(ci[1].abs() < 1e-12);
        assert!(ci[2].abs() < 1e-12);
    }

    #[test]
    fn test_gaussian_maxent_markov_chain() {
        // Constrain pairs (0,1) and (1,2), leave (0,2) free -> Markov chain 0 - 1 - 2
        let cov = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, 0.6, 0.1, 0.6, 1.0, 0.5, 0.1, 0.5, 1.0],
        )
        .unwrap();
        let me = constrained_maximum_entropy_covariance(
            &cov.view(),
            Some(&[vec![0, 1], vec![1, 2]]),
            None,
            1000,
            1e-12,
        )
        .unwrap();
        // Exact Markov property: cov_02 = cov_01 * cov_12 / cov_11 = 0.30
        assert!((me[[0, 2]] - 0.3).abs() < 1e-9);
        assert!((me[[0, 1]] - 0.6).abs() < 1e-9);
        assert!((me[[1, 2]] - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_gaussian_idep_kay_ince() {
        let cov = Array2::from_shape_vec(
            (3, 3),
            vec![1.0, -0.2, 0.7, -0.2, 1.0, -0.7, 0.7, -0.7, 1.0],
        )
        .unwrap();
        let res = idep_partial_information_decomposition(&[0], &[1], &[2], Some(&cov.view()), None)
            .unwrap();
        let bits = 1.0 / std::f64::consts::LN_2;
        assert!((res.unq0 * bits - 0.2877).abs() < 1e-3);
        assert!((res.unq1 * bits - 0.2877).abs() < 1e-3);
        assert!((res.red * bits - 0.1981).abs() < 1e-3);
        assert!((res.syn * bits - 0.4504).abs() < 1e-3);
    }

    #[test]
    fn per_sample_spectrum_real_fft_and_dc_scale_guard() {
        // 1. Compare per_sample_spectrum against naive full complex FFT across odd/even/prime m
        let n_samples = 64usize;
        let mut data = Array2::<f64>::zeros((3, n_samples));
        for t in 0..n_samples {
            let tf = t as f64;
            data[[0, t]] = (0.3 * tf).sin() + 0.4 * (1.1 * tf).cos();
            data[[1, t]] = 0.7 * (0.3 * tf + 0.5).sin() - 0.2 * (0.9 * tf).sin();
            data[[2, t]] = -0.5 * (0.5 * tf).cos() + 0.3 * (1.7 * tf).sin();
        }
        let mut planner = FftPlanner::<f64>::new();
        for m in [2usize, 3, 4, 5, 6, 8, 15, 16] {
            let (csd, units) = per_sample_spectrum(&[0, 1, 2], &data.view(), 1.0, m);
            assert_eq!(units, vec![1.0, 1.0, 1.0]);
            assert_eq!(csd.dim(), (m, 3, 3));

            let step = (m - m / 2).max(1);
            let n_segs = (n_samples - m) / step + 1;
            let window: Vec<f64> = (0..m)
                .map(|k| 0.5 - 0.5 * (TWO_PI * (k as f64) / (m as f64)).cos())
                .collect();
            let win_energy: f64 = window.iter().map(|w| w * w).sum();
            let scale = 1.0 / (win_energy * n_segs as f64);
            let fft = planner.plan_fft_forward(m);
            let half_shift = m.div_ceil(2);

            let mut ref_csd = Array3::<Complex64>::zeros((m, 3, 3));
            for seg in 0..n_segs {
                let start = seg * step;
                let mut ffts = vec![vec![Complex64::default(); m]; 3];
                for ch in 0..3 {
                    let s = data.slice(ndarray::s![ch, start..start + m]);
                    let (o, sh) = row_center(s);
                    for k in 0..m {
                        ffts[ch][k] = Complex64::new(((s[k] - o) - sh) * window[k], 0.0);
                    }
                    fft.process(&mut ffts[ch]);
                }
                for i in 0..3 {
                    for j in 0..3 {
                        for dst in 0..m {
                            let src = (dst + half_shift) % m;
                            ref_csd[[dst, i, j]] += ffts[i][src].conj() * ffts[j][src] * scale;
                        }
                    }
                }
            }
            for f in 0..m {
                for i in 0..3 {
                    for j in 0..3 {
                        let diff = (csd[[f, i, j]] - ref_csd[[f, i, j]]).norm();
                        assert!(
                            diff < 1e-11,
                            "CSD mismatch at m={m}, ({f},{i},{j}): got {:?}, expected {:?}",
                            csd[[f, i, j]],
                            ref_csd[[f, i, j]]
                        );
                    }
                }
            }
        }

        // 2. Shared large DC offset + 1e6 AC amplitude ratio must NOT swamp channel 0 via packing
        let n_dc = 256usize;
        let mut dc_data = Array2::<f64>::zeros((2, n_dc));
        for t in 0..n_dc {
            let phase = TWO_PI * 7.0 * (t as f64) / 64.0;
            dc_data[[0, t]] = 1e6 + 1e-6 * phase.sin();
            dc_data[[1, t]] = 1e6 + 1.0 * (phase + 0.3).cos();
        }
        let (csd_pair, _) = per_sample_spectrum(&[0, 1], &dc_data.view(), 1.0, 64);
        let (csd_solo, _) = per_sample_spectrum(&[0], &dc_data.view(), 1.0, 64);
        for f in 0..64 {
            let a = csd_pair[[f, 0, 0]].re;
            let b = csd_solo[[f, 0, 0]].re;
            let rel = (a - b).abs() / b.abs().max(1e-24);
            assert!(
                rel < 1e-10,
                "DC-offset channel 0 swamped at f={f}: paired={a:e}, solo={b:e}"
            );
        }
    }
}
