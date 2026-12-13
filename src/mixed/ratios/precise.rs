//! Rare cancellation between different projected class mixtures.
//! For example, two nearly indistinguishable labels can both occur
//! within each of several well-separated unobserved populations.
//! Keep exact moments and quadratic forms through the projections,
//! then sum the four log densities and the sample average before
//! rounding to binary64.
use super::*;
use crate::core_math::moments::Form;
use num_bigint::BigInt;
use num_traits::{One, Zero};

use crate::core_math::fixed::Fixed;

struct Component {
    shape: Form,
    mean: Vec<BigRational>,
    normalizer: BigInt,
}

impl Component {
    fn fit(ctx: &Fixed, data: &ArrayView2<f64>, cols: &[usize]) -> Result<Self, String> {
        let est = ExactMoments::new(&gather_continuous_cols(data, cols));
        let shape = Form::from_entries((0..data.nrows()).collect(), 0, |i, j| {
            Ok(est.cov[i][j].clone())
        })?;
        let (num, den) = shape.determinant().into_raw();
        // Both n and powers of 2 pi cancel in the conditional MI ratio.
        let normalizer = ctx.log(cols.len().into(), 1.into()) - ctx.log(num, den) / 2;
        Ok(Self {
            shape,
            mean: est.mean,
            normalizer,
        })
    }

    fn score(&self, ctx: &Fixed, point: &[BigRational]) -> BigInt {
        let centered: Vec<_> = point.iter().zip(&self.mean).map(|(x, m)| x - m).collect();
        let (num, den) = self.shape.distance(&centered).into_raw();
        &self.normalizer - ((num << (ctx.bits - 1)) / den)
    }
}

fn evaluate(
    model: &ClassModel<'_>,
    x: &[usize],
    y: &[usize],
    z: &[usize],
    bits: usize,
) -> Result<Vec<BigInt>, String> {
    let ctx = Fixed::new(bits);
    let mut scores = vec![BigInt::zero(); model.c.ncols()];
    for (ids, positive) in [
        ([x, y, z].concat(), true),
        (z.to_vec(), true),
        ([x, z].concat(), false),
        ([y, z].concat(), false),
    ] {
        let (a, u) = split_coordinates(&ids, model.d.nrows());
        let data = subrows(&model.c, &u);
        let mut coarse = FxHashMap::default();
        for cols in &model.fine {
            let key: Vec<_> = a.iter().map(|&i| model.d[[i, cols[0]]]).collect();
            coarse
                .entry(key)
                .or_insert_with(Vec::new)
                .push(cols.as_slice());
        }
        for groups in coarse.values() {
            let cols: Vec<_> = groups
                .iter()
                .flat_map(|cols| cols.iter().copied())
                .collect();
            if u.is_empty() {
                let log = ctx.log(cols.len().into(), 1.into());
                let term = if positive { log } else { -log };
                for t in cols {
                    scores[t] += &term;
                }
                continue;
            }
            let fit = |cols: &[usize]| Component::fit(&ctx, &data.view(), cols);
            let components = if model.mixture {
                groups
                    .iter()
                    .map(|cols| fit(cols))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                vec![fit(&cols)?]
            };
            for t in cols {
                let obs: Vec<_> = data
                    .column(t)
                    .iter()
                    .map(|&x| BigRational::from_float(x).expect("finite Gaussian observation"))
                    .collect();
                let log = ctx.logsum(components.iter().map(|g| g.score(&ctx, &obs)).collect());
                if positive {
                    scores[t] += log;
                } else {
                    scores[t] -= log;
                }
            }
        }
    }
    Ok(scores)
}

fn resolve(
    evaluate: impl Fn(usize) -> Result<Vec<BigInt>, String>,
) -> Result<(Scores, f64), String> {
    let mut bits = 224;
    let mut scores = evaluate(bits)?;
    let mut sum: BigInt = scores.iter().sum();
    // A residue at the fixed point's own precision could itself become
    // a false nonzero share. Resolve down past binary64 subnormals.
    if sum.bits() < 96 {
        bits = 1216;
        scores = evaluate(bits)?;
        sum = scores.iter().sum();
    }
    let unit = BigInt::one() << bits;
    let avg = BigRational::new(sum, &unit * scores.len())
        .to_f64()
        .unwrap();
    let local = scores
        .into_iter()
        .map(|s| CompensatedSum::from(BigRational::new(s, unit.clone()).to_f64().unwrap()))
        .collect();
    Ok((local, avg))
}

pub(super) fn ratio(p: &ArrayView2<f64>, q: &ArrayView2<f64>) -> Result<(Scores, f64), String> {
    resolve(|bits| {
        let ctx = Fixed::new(bits);
        let fit = |data: &ArrayView2<f64>| -> Result<Component, String> {
            let mut law = Component::fit(&ctx, data, &(0..data.ncols()).collect::<Vec<_>>())?;
            // Here the two models each have one component of unit mass.
            law.normalizer -= ctx.log(data.ncols().into(), 1.into());
            Ok(law)
        };
        let post = fit(p)?;
        let prior = fit(q)?;
        Ok(p.columns()
            .into_iter()
            .map(|col| {
                let point: Vec<_> = col
                    .iter()
                    .map(|&v| BigRational::from_float(v).expect("finite Gaussian observation"))
                    .collect();
                post.score(&ctx, &point) - prior.score(&ctx, &point)
            })
            .collect())
    })
}

pub(super) fn cmi(
    model: &ClassModel<'_>,
    x: &[usize],
    y: &[usize],
    z: &[usize],
) -> Result<Estimate, String> {
    let (local, avg) = resolve(|bits| evaluate(model, x, y, z, bits))?;
    Ok((crate::spectra::row(local), avg))
}
