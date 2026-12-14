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
            if det <= &floor * &variances[j] * reduced.determinant() {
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
            Ok(mean
                + half
                    .to_f64()
                    .ok_or("Gaussian density ratio is out of range")?)
        })
        .collect()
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
