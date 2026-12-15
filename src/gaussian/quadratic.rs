//! Rare fallback for held-out Gaussian log ratios. Two Mahalanobis
//! distances can each exceed 2^53 and still have a difference of order
//! one. Keep the binary inputs exact through the subtraction. Logarithms
//! and the final reported score still use double precision.
use ndarray::ArrayView2;
use num_rational::BigRational as Rational;
use num_traits::{ToPrimitive, Zero};

/// Use the ordinary path on typical in-sample observations. Revisit
/// large distances when cancellation discards at least 16 bits.
pub(super) fn unresolved(squared: f64, score: f64) -> bool {
    !score.is_finite() || (squared > 16384.0 && score.abs() * 65536.0 < squared)
}

pub(super) enum Reference<'a> {
    Prior(ArrayView2<'a, f64>),
    Conditional { given: usize, inputs: usize },
}

fn rational(x: f64) -> Result<Rational, String> {
    Rational::from_float(x).ok_or_else(|| "Gaussian ratios require finite observations".into())
}

use crate::core_math::moments::Form;

/// For a conditional ratio, the full coordinates are ordered Z,X,Y.
/// Only the trailing Y residuals enter the comparison with (Z,Y).
pub(super) fn differences(
    p: &ArrayView2<f64>,
    reference: Reference<'_>,
    data: &ArrayView2<f64>,
    columns: &[usize],
) -> Result<Vec<f64>, String> {
    let n = p.nrows();
    let (skip, other) = match reference {
        Reference::Prior(q) => (0, Form::new(&q, (0..n).collect(), 0)?),
        Reference::Conditional { given, inputs } => (
            given + inputs,
            Form::new(p, (0..given).chain(given + inputs..n).collect(), given)?,
        ),
    };
    let full = Form::new(p, (0..n).collect(), skip)?;
    let mut values = Vec::with_capacity(columns.len());
    for x in centered(data, columns)? {
        let half = (other.distance(&x) - full.distance(&x)) / Rational::from_integer(2.into());
        values.push(
            half.to_f64()
                .ok_or("Gaussian density ratio is out of range")?,
        );
    }
    Ok(values)
}

/// For one repeated axis X and remaining variables Y, let R = (X, Y).
/// Removing the copy gives Δ₂(X, X, Y) = Δ₂(R) − I(X; Y). Expanding
/// the right hand side cancels TC(Y), leaving (|R|−3) TC(R) minus
/// TC(R without j) for each j in Y. All these forms are full rank.
/// Use this only when ordinary Cholesky lost a certified direction.
pub(super) fn copy_delta(
    cov: &ArrayView2<f64>,
    independent: &[usize],
    data: Option<&ArrayView2<f64>>,
) -> Result<Vec<f64>, String> {
    let c = super::submatrix(cov, independent);
    let r = independent.len();
    let points = match data {
        Some(data) => centered(
            &super::subrows(data, independent).view(),
            &(0..data.ncols()).collect::<Vec<_>>(),
        )?,
        None => Vec::new(),
    };
    let mut log_volume = CompensatedSum::default();
    let mut corrections = vec![Rational::zero(); points.len()];
    let variances = c
        .diag()
        .iter()
        .map(|&v| rational(v))
        .collect::<Result<Vec<_>, _>>()?;
    let full = Form::new(&c.view(), (0..r).collect(), 0)?;
    let det = full.determinant();
    let floor = rational(crate::core_math::COV_ROUNDING)?;
    let borderline = crate::core_math::is_certified_borderline_spd(&c.view());
    for j in 0..=r {
        let ids: Vec<_> = (0..r).filter(|&i| j != i).collect();
        let reduced;
        let (joint, weight) = if j == r {
            (&full, r as i64 - 3)
        } else {
            reduced = Form::new(&c.view(), ids.clone(), 0)?;
            // det(C) / det(C without j) is Var(j | all others).
            // A rounded covariance can create a spurious last direction.
            // Test every coordinate, including the retained copy.
            if !borderline && det <= &floor * &variances[j] * reduced.determinant() {
                return Ok(vec![f64::NAN; points.len().max(1)]);
            }
            (&reduced, if j == 0 { 0 } else { -1 })
        };
        if weight == 0 || ids.len() < 2 {
            continue;
        }
        let product: Rational = ids.iter().map(|&i| &variances[i]).product();
        log_volume += weight as f64 * log_ratio(&(product / joint.determinant()));
        for (sum, point) in corrections.iter_mut().zip(&points) {
            let separate: Rational = ids
                .iter()
                .map(|&i| &point[i] * &point[i] / &variances[i])
                .sum();
            *sum += (separate - joint.distance(point)) * Rational::from_integer(weight.into());
        }
    }
    let mean = 0.5 * log_volume.total();
    if data.is_none() {
        return Ok(vec![mean]);
    }
    corrections
        .into_iter()
        .map(|q| {
            let half = q / Rational::from_integer(2.into());
            let v = half
                .to_f64()
                .filter(|x| x.is_finite())
                .ok_or("Gaussian density ratio is out of range")?;
            Ok(mean + v)
        })
        .collect()
}

/// Verify that centered observations satisfy every exact kernel relation of a
/// certified singular covariance matrix without letting a floating-point
/// eigenvalue threshold misclassify a distinct near-collinear channel.
pub(super) fn check_kernel_support(
    data: &ArrayView2<f64>,
    ids: &[usize],
    kernel: &[Vec<num_bigint::BigInt>],
) -> Result<(), String> {
    let sub = super::subrows(data, ids);
    if sub.iter().any(|v| !v.is_finite()) {
        return Err("Gaussian observations must be finite".into());
    }
    let cols: Vec<usize> = (0..sub.ncols()).collect();
    let points = centered(&sub.view(), &cols)?;
    let mut row_scale = vec![0.0_f64; sub.nrows()];
    for (r, row) in sub.rows().into_iter().enumerate() {
        let (o, s) = super::row_center(row);
        row_scale[r] = row
            .iter()
            .map(|&v| ((v - o) - s).abs())
            .fold(0.0, f64::max);
    }
    let rels: Vec<Vec<Rational>> = kernel
        .iter()
        .map(|k| k.iter().map(|c| Rational::from_integer(c.clone())).collect())
        .collect();
    for x in &points {
        for (rel, k_int) in rels.iter().zip(kernel) {
            let mut dot = Rational::zero();
            for (c, xi) in rel.iter().zip(x) {
                if !c.is_zero() {
                    dot += c * xi;
                }
            }
            if dot.is_zero() {
                continue;
            }
            let residual = dot.to_f64().unwrap_or(f64::INFINITY).abs();
            let norm: f64 = k_int
                .iter()
                .zip(&row_scale)
                .map(|(c, &s)| c.to_f64().unwrap_or(f64::INFINITY).abs() * s)
                .sum();
            if !residual.is_finite() || residual > 1e-8 * norm.max(1e-300) {
                return Err("Sample outside the support of the Gaussian law".into());
            }
        }
    }
    Ok(())
}

fn symmetrized_form(c: &ArrayView2<f64>, s: Vec<usize>) -> Result<Form, String> {
    Form::from_entries(s, 0, |i, j| {
        let entry = if i == j || c[[i, j]] == c[[j, i]] {
            c[[i, j]]
        } else {
            c[[i, j]].midpoint(c[[j, i]])
        };
        rational(entry)
    })
}

fn mul_ratio_pow(
    num: &mut num_bigint::BigInt,
    den: &mut num_bigint::BigInt,
    ratio: Rational,
    exp: i64,
) {
    if exp == 0 {
        return;
    }
    let (p, q) = ratio.into_raw();
    let count = exp.unsigned_abs() as u32;
    let pp = p.pow(count);
    let qq = q.pow(count);
    if exp > 0 {
        *num *= pp;
        *den *= qq;
    } else {
        *num *= qq;
        *den *= pp;
    }
}

/// Exact arbitrary-precision Gaussian `delta_k` (global and local) for a
/// certified full-rank positive-definite covariance where floating-point
/// leave-one-out TC terms lose precision or fail Cholesky.
pub(super) fn exact_delta_k(
    k: i64,
    cov: &ArrayView2<f64>,
    ids: &[usize],
    data: Option<&ArrayView2<f64>>,
) -> Result<Vec<f64>, String> {
    use num_bigint::BigInt;

    let c = super::submatrix(cov, ids);
    let n = ids.len();
    let points = match data {
        Some(data) => centered(
            &super::subrows(data, ids).view(),
            &(0..data.ncols()).collect::<Vec<_>>(),
        )?,
        None => Vec::new(),
    };
    let variances = c
        .diag()
        .iter()
        .map(|&v| rational(v))
        .collect::<Result<Vec<_>, _>>()?;
    let full = symmetrized_form(&c.view(), (0..n).collect())?;
    let mut loos = Vec::with_capacity(n);
    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).collect();
        loos.push(symmetrized_form(&c.view(), rem)?);
    }
    let marg_exp = 1i64.saturating_sub(k);
    let full_exp = k.saturating_sub(n as i64);
    let mean = if marg_exp.unsigned_abs() <= 64 && full_exp.unsigned_abs() <= 64 {
        let mut num = BigInt::from(1u8);
        let mut den = BigInt::from(1u8);
        for v in &variances {
            mul_ratio_pow(&mut num, &mut den, v.clone(), marg_exp);
        }
        mul_ratio_pow(&mut num, &mut den, full.determinant(), full_exp);
        for loo in &loos {
            mul_ratio_pow(&mut num, &mut den, loo.determinant(), 1);
        }
        0.5 * log_ratio_ints(&num, &den)
    } else {
        let mut acc = CompensatedSum::default();
        for v in &variances {
            acc += (marg_exp as f64) * log_ratio(v);
        }
        acc += (full_exp as f64) * log_ratio(&full.determinant());
        for loo in &loos {
            acc += log_ratio(&loo.determinant());
        }
        0.5 * acc.total()
    };
    if data.is_none() {
        return Ok(vec![mean]);
    }
    let marg_w = Rational::from_integer(marg_exp.into());
    let full_w = Rational::from_integer(full_exp.into());
    let two = Rational::from_integer(2.into());
    let mut out = Vec::with_capacity(points.len());
    for point in &points {
        let mut q = Rational::zero();
        if !marg_w.is_zero() {
            let marg: Rational = (0..n)
                .map(|i| &point[i] * &point[i] / &variances[i])
                .sum();
            q += marg * &marg_w;
        }
        if !full_w.is_zero() {
            q += full.distance(point) * &full_w;
        }
        for loo in &loos {
            q += loo.distance(point);
        }
        let half = (q / &two)
            .to_f64()
            .filter(|x| x.is_finite())
            .ok_or("Gaussian density ratio is out of range")?;
        out.push(mean + half);
    }
    Ok(out)
}

/// Exact arbitrary-precision Gaussian co-information (global and local)
/// for a certified full-rank positive-definite submatrix whose floating-point
/// evaluation suffers from near-collinearity or inclusion-exclusion cancellation.
pub(super) fn exact_co_information(
    cov: &ArrayView2<f64>,
    independent: &[usize],
    data: Option<&ArrayView2<f64>>,
) -> Result<Vec<f64>, String> {
    use num_bigint::BigInt;

    let c = super::submatrix(cov, independent);
    let r = independent.len();
    let points = match data {
        Some(data) => centered(
            &super::subrows(data, independent).view(),
            &(0..data.ncols()).collect::<Vec<_>>(),
        )?,
        None => Vec::new(),
    };
    let mut num = BigInt::from(1u8);
    let mut den = BigInt::from(1u8);
    let mut corrections = vec![Rational::zero(); points.len()];
    let local_ids: Vec<usize> = (0..r).collect();
    for k in 1..=r {
        let odd = k % 2 == 1;
        for s in crate::core_math::combinations(&local_ids, k) {
            let form = symmetrized_form(&c.view(), s)?;
            let (p, q) = form.determinant().into_raw();
            if odd {
                num *= p;
                den *= q;
            } else {
                den *= p;
                num *= q;
            }
            if !points.is_empty() {
                for (sum, point) in corrections.iter_mut().zip(&points) {
                    let dist = form.distance(point);
                    if odd {
                        *sum += dist;
                    } else {
                        *sum -= dist;
                    }
                }
            }
        }
    }
    let mean = 0.5 * log_ratio_ints(&num, &den);
    if data.is_none() {
        return Ok(vec![mean]);
    }
    let two = Rational::from_integer(2.into());
    corrections
        .into_iter()
        .map(|q| {
            let half = (q / &two)
                .to_f64()
                .filter(|x| x.is_finite())
                .ok_or("Gaussian density ratio is out of range")?;
            Ok(mean + half)
        })
        .collect()
}

/// Precompute the exact signed precision kernel `K = sum_S (-1)^{|S|-1} E_S C_S^{-1} E_S^T`
/// and exact determinant ratio once in `BigRational`, then evaluate all sample
/// columns in `O(r^2)` per sample using 106-bit `CompensatedSum` + `ExactSum`.
/// Cost is independent of batch size and cancels `z + x^T K x` before conversion.
pub(super) fn exact_co_information_kernel(
    cov: &ArrayView2<f64>,
    ids: &[usize],
    data: &ArrayView2<f64>,
) -> Result<Array2<f64>, String> {
    use crate::core_math::ExactSum;
    use num_bigint::BigInt;
    use num_traits::One;

    let r = ids.len();
    let m = data.ncols();
    let mut exps = Vec::with_capacity(r);
    for &id in ids {
        let v = cov[[id, id]];
        if !(v > 0.0 && v.is_finite()) {
            return Err("Gaussian ratio requires a positive definite covariance".into());
        }
        let u = crate::core_math::binary_unit(v.sqrt());
        exps.push(((u.to_bits() >> 52) as i32) - 1023);
    }
    let mut c = Array2::<f64>::zeros((r, r));
    for i in 0..r {
        for j in 0..r {
            let scaled =
                crate::core_math::scale_pow_two(cov[[ids[i], ids[j]]], -(exps[i] + exps[j]));
            if !scaled.is_finite() {
                return Err("Gaussian ratio requires finite covariance entries".into());
            }
            c[[i, j]] = scaled;
        }
    }
    let mut num = BigInt::from(1u8);
    let mut den = BigInt::from(1u8);
    let mut kernel = vec![vec![Rational::zero(); r]; r];
    let local_ids: Vec<usize> = (0..r).collect();
    for k in 1..=r {
        let odd = k % 2 == 1;
        for s in crate::core_math::combinations(&local_ids, k) {
            let form = symmetrized_form(&c.view(), s.clone())?;
            let (p, q) = form.determinant().into_raw();
            if odd {
                num *= p;
                den *= q;
            } else {
                den *= p;
                num *= q;
            }
            let factor = form.factor();
            let mut binv = vec![vec![Rational::zero(); k]; k];
            for a in 0..k {
                binv[a][a] = Rational::one();
                for b in 0..a {
                    let mut acc = Rational::zero();
                    for mid in b..a {
                        if !factor[a][mid].is_zero() && !binv[mid][b].is_zero() {
                            acc += &factor[a][mid] * &binv[mid][b];
                        }
                    }
                    binv[a][b] = -acc;
                }
            }
            for a in 0..k {
                for b in 0..=a {
                    let mut entry = Rational::zero();
                    for mid in a..k {
                        if !binv[mid][a].is_zero() && !binv[mid][b].is_zero() {
                            entry += &binv[mid][a] * &binv[mid][b] / &factor[mid][mid];
                        }
                    }
                    let (ra, rb) = (s[a], s[b]);
                    if odd {
                        kernel[ra][rb] += entry;
                    } else {
                        kernel[ra][rb] -= entry;
                    }
                }
            }
        }
    }
    let mut k_comp = Array2::<CompensatedSum>::default((r, r));
    for i in 0..r {
        for j in 0..=i {
            k_comp[[i, j]] = crate::core_math::rational_to_compensated(&kernel[i][j]);
        }
    }
    let ratio = Rational::new(num, den);
    let v = ratio.to_f64().unwrap_or(f64::INFINITY);
    let near_one = (0.5..=1.5).contains(&v);
    let (z_comp, rem, mean) = if near_one {
        let z_rat = &ratio - Rational::from_integer(1.into());
        let zc = crate::core_math::rational_to_compensated(&z_rat);
        let zf = zc.total();
        (zc, crate::core_math::log1p_remainder(zf), 0.0)
    } else {
        (CompensatedSum::default(), 0.0, 0.5 * log_ratio(&ratio))
    };

    let centers: Vec<(f64, f64)> = ids
        .iter()
        .map(|&id| {
            let row = data.row(id);
            if row.iter().any(|x| !x.is_finite()) {
                return Err("Gaussian observations must be finite".to_string());
            }
            Ok(super::row_center(row))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut out = Array2::<f64>::zeros((1, m));
    let mut x = vec![CompensatedSum::default(); r];
    let mut exact = ExactSum::default();
    for t in 0..m {
        for i in 0..r {
            let (origin, shift) = centers[i];
            let d = data[[ids[i], t]] - origin;
            let mut xi = if d.is_finite() {
                CompensatedSum::from(crate::core_math::scale_pow_two(d, -exps[i]))
            } else {
                let mut s = CompensatedSum::from(crate::core_math::scale_pow_two(
                    data[[ids[i], t]],
                    -exps[i],
                ));
                s += -crate::core_math::scale_pow_two(origin, -exps[i]);
                s
            };
            xi += -crate::core_math::scale_pow_two(shift, -exps[i]);
            if !xi.total().is_finite() {
                return Err("Gaussian density ratio is out of range".into());
            }
            x[i] = xi;
        }
        exact.clear();
        if near_one {
            exact.add(z_comp);
        }
        for i in 0..r {
            exact.add(k_comp[[i, i]].times(x[i]).times(x[i]));
            for j in 0..i {
                let cross = k_comp[[i, j]].times(x[i]).times(x[j]);
                exact.add(cross);
                exact.add(cross);
            }
        }
        let sum = exact.to_compensated();
        let score = if near_one {
            0.5 * sum.subtract(CompensatedSum::from(rem)).total()
        } else {
            mean + 0.5 * sum.total()
        };
        if !score.is_finite() {
            return Err("Gaussian density ratio is out of range".into());
        }
        out[[0, t]] = score;
    }
    Ok(out)
}

fn centered(data: &ArrayView2<f64>, columns: &[usize]) -> Result<Vec<Vec<Rational>>, String> {
    let count = Rational::from_integer(data.ncols().into());
    let mut out = vec![Vec::with_capacity(data.nrows()); columns.len()];
    for row in data.rows() {
        let mut sum = Rational::zero();
        for &v in row {
            sum += rational(v)?;
        }
        let mean = sum / &count;
        for (x, &t) in out.iter_mut().zip(columns) {
            x.push(rational(row[t])? - &mean);
        }
    }
    Ok(out)
}

use super::{Atom, Lattice, LocalAtoms, LocalGaussian, build_single_lattice};
use crate::core_math::{CompensatedSum, TWO_PI, compensated_sum, powerset_nonempty};
use crate::lattices::{Source, inverse_edges};
use ndarray::Array2;
use rustc_hash::FxHashMap;

/// Decompositions can cancel two different quadratic forms even if
/// every individual density ratio is well resolved. Re-evaluate only
/// the affected columns, keeping the fast lattice pass finite.
pub(super) fn mark(values: &mut [CompensatedSum], revisit: &mut [bool]) {
    for (v, flag) in values.iter_mut().zip(revisit) {
        if !v.total().is_finite() || v.total().abs() > 65536. {
            *flag = true;
            *v = CompensatedSum::default();
        }
    }
}

// A Gaussian surprisal is (quadratic + ln(volume²))/2. Multiplying
// and dividing the volume factors before taking logs preserves weak
// dependence even if two determinants are nearly equal.
#[derive(Clone)]
struct Score {
    quadratic: Rational,
    volume2: Rational,
}

pub(super) fn log_ratio_ints(num: &num_bigint::BigInt, den: &num_bigint::BigInt) -> f64 {
    log_ratio(&Rational::new(num.clone(), den.clone()))
}

pub(super) fn log_ratio(r: &Rational) -> f64 {
    let v = r.to_f64().unwrap_or(f64::INFINITY);
    if (0.5..=1.5).contains(&v) {
        return (r - Rational::from_integer(1.into()))
            .to_f64()
            .unwrap()
            .ln_1p();
    }
    if v.is_normal() {
        return v.ln();
    }
    let n = r.numer();
    let d = r.denom();
    let a = n.bits().saturating_sub(53);
    let b = d.bits().saturating_sub(53);
    ((n >> a).to_f64().unwrap() / (d >> b).to_f64().unwrap()).ln()
        + (a as f64 - b as f64) * std::f64::consts::LN_2
}

impl Score {
    fn value(&self) -> f64 {
        let half = &self.quadratic / Rational::from_integer(2.into());
        half.to_f64().unwrap_or(f64::NAN) + 0.5 * log_ratio(&self.volume2)
    }
    fn minus(&self, other: &Self) -> Self {
        Self {
            quadratic: &self.quadratic - &other.quadratic,
            volume2: &self.volume2 / &other.volume2,
        }
    }
    fn plus(&self, other: &Self) -> Self {
        Self {
            quadratic: &self.quadratic + &other.quadratic,
            volume2: &self.volume2 * &other.volume2,
        }
    }
}

fn least<'a>(entries: impl Iterator<Item = &'a Score>) -> &'a Score {
    entries
        .reduce(|x, y| {
            let smaller = if x.quadratic == y.quadratic {
                x.volume2 <= y.volume2
            } else {
                x.minus(y).value() <= 0.
            };
            if smaller { x } else { y }
        })
        .expect("nonempty antichain")
}

type Forms = FxHashMap<Source, (Form, Rational)>;

fn forms(model: &LocalGaussian<'_>, keys: impl Iterator<Item = Source>) -> Result<Forms, String> {
    let mut table = Forms::default();
    let rows = model.fitted.then(|| {
        model
            .data
            .rows()
            .into_iter()
            .map(crate::core_math::moments::Row::new)
            .collect::<Vec<_>>()
    });
    for key in keys {
        let f = if let Some(rows) = &rows {
            Form::from_entries(key.clone(), 0, |i, j| Ok(rows[i].covariance(&rows[j])))?
        } else {
            Form::new(&model.cov.view(), key.clone(), 0)?
        };
        let mut volume2 = f.determinant();
        for &i in &key {
            let unit = rational(model.units.as_ref().map_or(1., |u| u[i]))?;
            volume2 *= rational(TWO_PI)? * &unit * &unit;
        }
        table.insert(key, (f, volume2));
    }
    Ok(table)
}

fn evaluate(forms: &Forms, x: &[Rational]) -> FxHashMap<Source, Score> {
    forms
        .iter()
        .map(|(a, (f, v))| {
            (
                a.clone(),
                Score {
                    quadratic: f.distance(x),
                    volume2: v.clone(),
                },
            )
        })
        .collect()
}

fn replace<A>(
    data: &ArrayView2<f64>,
    revisit: &[bool],
    lattice: &Lattice<A>,
    result: &mut LocalAtoms<Array2<f64>, A>,
    cumulative: impl Fn(&[Rational]) -> Vec<Score>,
) -> Result<(), String> {
    let columns: Vec<_> = revisit
        .iter()
        .enumerate()
        .filter_map(|(i, &flag)| flag.then_some(i))
        .collect();
    let edges = inverse_edges(lattice);
    let selected = centered(data, &columns)?;
    for (t, x) in columns.into_iter().zip(selected) {
        let mut scores = cumulative(&x);
        for &(i, j) in &edges {
            scores[i] = scores[i].minus(&scores[j]);
        }
        for ((_, row), v) in result.0.iter_mut().zip(scores) {
            let value = v.value();
            if !value.is_finite() {
                return Err("Gaussian decomposition is out of range".into());
            }
            row[[0, t]] = value;
        }
    }
    for ((_, row), (_, mean)) in result.0.iter().zip(&mut result.1) {
        *mean = compensated_sum(row.iter().copied()) / row.len() as f64;
    }
    Ok(())
}

pub(super) fn hmin(
    model: &LocalGaussian<'_>,
    posterior: Option<&ArrayView2<f64>>,
    ids: &[usize],
    revisit: &[bool],
    result: &mut LocalAtoms<Array2<f64>>,
) -> Result<(), String> {
    if !revisit.contains(&true) {
        return Ok(());
    }
    let lattice = build_single_lattice(ids.len())?;
    let keys = powerset_nonempty(&(0..ids.len()).collect::<Vec<_>>());
    let post = posterior
        .map(|c| {
            let m = LocalGaussian::new(&model.data.view(), Some(c))?.project(ids)?;
            forms(&m, keys.iter().cloned())
        })
        .transpose()?;
    let model = model.project(ids)?;
    let pre = forms(&model, keys.into_iter())?;
    replace(&model.data.view(), revisit, &lattice, result, |x| {
        let h = evaluate(&pre, x);
        let other = post.as_ref().map(|f| evaluate(f, x));
        lattice
            .atoms
            .iter()
            .map(|a| {
                let v = least(a.iter().map(|s| &h[s]));
                match &other {
                    None => v.clone(),
                    Some(o) => v.minus(least(a.iter().map(|s| &o[s]))),
                }
            })
            .collect()
    })
}

pub(super) fn ipm<'a, A>(
    model: &LocalGaussian<'_>,
    n_inputs: usize,
    target_sets: &[Source],
    lattice: &'a Lattice<A>,
    groups: impl Fn(&'a A) -> (&'a Atom, &'a Atom),
    revisit: &[bool],
    result: &mut LocalAtoms<Array2<f64>, A>,
) -> Result<(), String> {
    if !revisit.contains(&true) {
        return Ok(());
    }
    let left = powerset_nonempty(&(0..n_inputs).collect::<Vec<_>>());
    let offset = |b: &Source| b.iter().map(|i| i + n_inputs).collect::<Source>();
    let right: Vec<_> = target_sets.iter().map(offset).collect();
    let joint = left
        .iter()
        .flat_map(|a| right.iter().map(move |b| [a.as_slice(), b].concat()));
    let table = forms(model, left.iter().chain(&right).cloned().chain(joint))?;
    replace(&model.data.view(), revisit, lattice, result, |x| {
        let h = evaluate(&table, x);
        lattice
            .atoms
            .iter()
            .map(|atom| {
                let (a, b) = groups(atom);
                let hx = least(a.iter().map(|s| &h[s]));
                let hy = least(b.iter().map(|s| &h[&offset(s)]));
                let pairs = a
                    .iter()
                    .flat_map(|s| b.iter().map(move |t| [s.as_slice(), &offset(t)].concat()));
                let hxy = least(pairs.map(|k| &h[&k]));
                hx.plus(hy).minus(hxy)
            })
            .collect()
    })
}

/// Return high-precision surprisals for the exceptionally large columns
/// of a source table. No observations or fitted parameters are retained.
#[cfg(feature = "python")]
pub(crate) fn extended_sources(
    data: &ArrayView2<f64>,
    cov: Option<&ArrayView2<f64>>,
    columns: &[usize],
) -> Result<(usize, FxHashMap<Source, Vec<num_bigint::BigInt>>), String> {
    crate::core_math::check_subset_size(data.nrows(), None)?;
    crate::core_math::check_indices(data.ncols(), &[columns])?;
    let model = LocalGaussian::new(data, cov)?;
    model.validate(&(0..data.nrows()).collect::<Vec<_>>())?;
    let selected = centered(&model.data.view(), columns)?;
    let keys = powerset_nonempty(&(0..data.nrows()).collect::<Vec<_>>());
    let log = crate::core_math::fixed::Fixed::new(1152);
    let mut scores = FxHashMap::default();
    for (key, (shape, volume)) in forms(&model, keys.into_iter())? {
        let (num, den) = volume.into_raw();
        let normalizer = log.log(num, den);
        let values = selected
            .iter()
            .map(|x| {
                let (n, d) = shape.distance(x).into_raw();
                ((n << log.bits) / d + &normalizer) >> 1
            })
            .collect();
        scores.insert(key, values);
    }
    Ok((log.bits, scores))
}
