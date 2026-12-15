//! Exact moments of finite binary64 observations, used only when a
//! cancellation in floating point could change the independence test.
use super::binary_parts;
use ndarray::{ArrayView1, ArrayView2};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};

fn scaled(num: BigInt, den: BigInt, exp: i32) -> BigRational {
    if exp >= 0 {
        BigRational::new(num << exp, den)
    } else {
        BigRational::new(num, den << (-exp))
    }
}

/// Write each entry as an integer times the same power of two.
/// The common exponent keeps even subnormal samples exact.
pub(crate) struct Row {
    integers: Vec<BigInt>,
    sum: BigInt,
    exponent: i32,
}

impl Row {
    pub(crate) fn new(row: ArrayView1<'_, f64>) -> Self {
        let grid = row
            .iter()
            .filter(|&&v| v != 0.0)
            .map(|&v| binary_parts(v.abs()).1)
            .min()
            .unwrap_or(1);
        let integers: Vec<_> = row
            .iter()
            .map(|&x| {
                if x == 0.0 {
                    return BigInt::zero();
                }
                let (m, e) = binary_parts(x.abs());
                let sign = if x < 0.0 { -1 } else { 1 };
                BigInt::from(sign * m as i64) << (e - grid)
            })
            .collect();
        Self {
            sum: integers.iter().sum(),
            integers,
            exponent: grid as i32 - 1075,
        }
    }

    /// Integer weights for scale-free ratios, sharing the same binary unit.
    pub(crate) fn into_weights(self) -> (Vec<BigInt>, BigInt) {
        (self.integers, self.sum)
    }

    pub(crate) fn mean(&self) -> BigRational {
        scaled(self.sum.clone(), self.integers.len().into(), self.exponent)
    }

    pub(crate) fn covariance(&self, other: &Self) -> BigRational {
        let n = self.integers.len();
        let xy: BigInt = self
            .integers
            .iter()
            .zip(&other.integers)
            .map(|(x, y)| x * y)
            .sum();
        let numerator = xy * n - &self.sum * &other.sum;
        scaled(
            numerator,
            BigInt::from(n) * n,
            self.exponent + other.exponent,
        )
    }
}

/// Mark rows involved in an exact linear relation among distinct
/// directions after centering. Collapse proportional rows first.
/// Each remaining nonpivot gives a relation with the pivot rows.
/// These span the null space, so their combined support is independent
/// of which representatives became pivots.
pub(crate) fn in_relations(rows: &[Row]) -> Vec<bool> {
    relation_groups(rows).iter().map(Option::is_some).collect()
}

/// Connected components of the exact linear relations. The label is
/// arbitrary, but rows are linked exactly when a chain of overlapping
/// relations connects them. A repeated direction inherits the label of
/// its representative.
pub(crate) fn relation_groups(rows: &[Row]) -> Vec<Option<usize>> {
    let mut involved = vec![None; rows.len()];
    let mut copies = Vec::new();
    let mut pivots: Vec<usize> = Vec::new();
    let mut factors: Vec<Vec<BigRational>> = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        let mut variance = row.covariance(row);
        let mut coef = Vec::with_capacity(pivots.len() + 1);
        for (j, &p) in pivots.iter().enumerate() {
            let mut cross = row.covariance(&rows[p]);
            for (k, v) in coef.iter().enumerate() {
                cross -= v * &factors[j][k] * &factors[k][k];
            }
            let value = &cross / &factors[j][j];
            variance -= &value * cross;
            coef.push(value);
        }
        if variance.is_zero() {
            // Express the row in measured coordinates, undoing the
            // triangular transformation to orthogonal innovations.
            for j in (0..pivots.len()).rev() {
                if !coef[j].is_zero() {
                    let v = coef[j].clone();
                    for (k, prev) in coef[..j].iter_mut().enumerate() {
                        *prev -= &v * &factors[j][k];
                    }
                }
            }
            let active: Vec<_> = pivots
                .iter()
                .zip(&coef)
                .filter_map(|(&k, v)| (!v.is_zero()).then_some(k))
                .collect();
            match active.as_slice() {
                [] => {} // constant
                &[p] => copies.push((i, p)),
                indices => {
                    let mut joined = vec![false; i];
                    for &p in indices {
                        if let Some(label) = involved[p] {
                            joined[label] = true;
                        }
                        involved[p] = Some(i);
                    }
                    for label in involved[..i].iter_mut().flatten() {
                        if *label != i && joined[*label] {
                            *label = i;
                        }
                    }
                    involved[i] = Some(i);
                }
            }
        } else {
            pivots.push(i);
            coef.push(variance);
            factors.push(coef);
        }
    }
    for (i, p) in copies {
        involved[i] = involved[p];
    }
    involved
}

pub(super) fn cross(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>, denom: f64) -> f64 {
    let n = a.len();
    let mut value = Row::new(a).covariance(&Row::new(b));
    if denom != n as f64 {
        value *= BigRational::from_integer(n.into()) / BigRational::from_float(denom).unwrap();
    }
    value.to_f64().unwrap()
}

/// Unit lower triangular regression coefficients below the diagonal
/// and conditional variances on the diagonal. No square roots are needed.
pub(crate) struct Form {
    indices: Vec<usize>,
    skip: usize,
    factor: Vec<Vec<BigRational>>,
}

impl Form {
    pub(crate) fn new(
        cov: &ArrayView2<f64>,
        indices: Vec<usize>,
        skip: usize,
    ) -> Result<Self, String> {
        Self::from_entries(indices, skip, |i, j| {
            BigRational::from_float(cov[[i, j]])
                .ok_or_else(|| "Gaussian ratios require finite observations".into())
        })
    }
    pub(crate) fn from_entries(
        indices: Vec<usize>,
        skip: usize,
        entry: impl Fn(usize, usize) -> Result<BigRational, String>,
    ) -> Result<Self, String> {
        let n = indices.len();
        let mut f: Vec<Vec<BigRational>> = Vec::with_capacity(n);
        for (i, &u) in indices.iter().enumerate() {
            let mut row: Vec<BigRational> = Vec::with_capacity(i + 1);
            for (j, &v) in indices[..=i].iter().enumerate() {
                let mut value = entry(u, v)?;
                for k in 0..j {
                    let b = if j == i { &row[k] } else { &f[j][k] };
                    value -= &row[k] * b * &f[k][k];
                }
                if j < i {
                    value /= &f[j][j];
                } else if value <= BigRational::zero() {
                    return Err("Gaussian ratio requires a positive definite covariance".into());
                }
                row.push(value);
            }
            f.push(row);
        }
        Ok(Self {
            indices,
            skip,
            factor: f,
        })
    }

    pub(crate) fn factor(&self) -> &[Vec<BigRational>] {
        &self.factor
    }

    pub(crate) fn determinant(&self) -> BigRational {
        self.factor
            .iter()
            .enumerate()
            .map(|(i, row)| &row[i])
            .product()
    }

    pub(crate) fn distance(&self, x: &[BigRational]) -> BigRational {
        let mut sum = BigRational::zero();
        let mut residual = Vec::<BigRational>::with_capacity(self.indices.len());
        for (i, &idx) in self.indices.iter().enumerate() {
            let mut v = x[idx].clone();
            for (j, y) in residual.iter().enumerate() {
                v -= &self.factor[i][j] * y;
            }
            if i >= self.skip {
                sum += &v * &v / &self.factor[i][i];
            }
            residual.push(v);
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn exact_relations_among_distinct_directions_are_order_independent() {
        let data = array![
            [1., -1., 1., -1.],
            [1., 1., -1., -1.],
            [2., 0., 0., -2.],
            [-1., 1., 1., -1.],
            [2., -2., -2., 2.],
            [5., 5., 5., 5.],
            [6., 2., 2., -2.]
        ];
        // Only x, y, x+y and 2(x+y)+2 participate. A repeated third
        // direction and a constant are both irrelevant.
        let expected = [true, true, true, false, false, false, true];
        for mut order in [[0, 1, 2, 3, 4, 5, 6], [6, 4, 3, 1, 5, 0, 2]] {
            for _ in 0..order.len() {
                let rows = order.map(|i| Row::new(data.row(i)));
                assert_eq!(in_relations(&rows), order.map(|i| expected[i]));
                order.rotate_left(1);
            }
        }
    }
}
