//! Rank selection at the resolution of the original observations.
//!
//! Retaining an arbitrary member of a set of indistinguishable measured
//! axes can leak its rounding error into a small but resolved innovation.
//! Combine those measurements within each marginal before choosing a basis.

use super::LocalGaussian;
use crate::core_math::moments::{Row, relation_groups};
use crate::core_math::{
    CompensatedSum, SAMPLE_RESOLUTION, binary_parts, binary_unit, scaled_cov_matrix,
};
use ndarray::{Array2, ArrayView1};
use num_rational::BigRational;
use num_traits::ToPrimitive;

/// Remove a common odd factor of the significands before choosing a
/// binary unit. For instance, an exact multiplication by 3/2 multiplies
/// every odd part by three. Dividing by a common divisor introduces no
/// rounding of a normal result.
fn measurement_unit(row: ArrayView1<'_, f64>, std: f64) -> f64 {
    let mut common = 0;
    for &x in row {
        if x == 0.0 {
            continue;
        }
        let (mut odd, _) = binary_parts(x.abs());
        while odd != 0 {
            (common, odd) = (odd, common % odd);
        }
        if common == 1 {
            break;
        }
    }
    let factor = common.max(1) as f64;
    factor * binary_unit(std / factor)
}

/// Align signed binary units and ignore additive offsets. A difference
/// of two observed errors cannot exceed sqrt(2) times their joint norm.
fn possible_pair(
    x: ArrayView1<'_, f64>,
    y: ArrayView1<'_, f64>,
    a: f64,
    b: f64,
    limit: f64,
) -> Option<bool> {
    let diff = |u, v| CompensatedSum::from(u / a).subtract(CompensatedSum::from(v / b));
    let offset = diff(x[0], y[0]);
    let mut distinct = false;
    for (&u, &v) in x.iter().zip(y) {
        let d = diff(u, v).subtract(offset).total();
        if d.abs() > limit {
            return None;
        }
        distinct |= d != 0.0;
    }
    Some(distinct)
}

/// Compare centered RMS distance with the resolution threshold exactly.
/// The fast test above rules out unrelated rows before computing moments.
fn unresolved(x: &Row, y: &Row, a: f64, b: f64) -> bool {
    let a = BigRational::from_float(a).unwrap();
    let b = BigRational::from_float(b).unwrap();
    let u = x.covariance(x) / (&a * &a);
    let v = y.covariance(y) / (&b * &b);
    let cross = x.covariance(y) / (a * b);
    let distance = &u + &v - &cross - cross;
    distance <= u.min(v) * BigRational::from_float(SAMPLE_RESOLUTION.powi(2)).unwrap()
}

/// Align the observations before averaging. Subtracting the midrange
/// before rounding minimizes the largest magnitude to be stored. Exact
/// sums make the result independent of channel and observation order.
fn representative(mut values: Vec<Vec<BigRational>>) -> Option<Vec<f64>> {
    values.sort_unstable();
    values.dedup();
    if values.len() < 2 {
        return None;
    }
    let count = BigRational::from_integer(values.len().into());
    let mut total = values.pop()?;
    for row in values {
        for (sum, v) in total.iter_mut().zip(row) {
            *sum += v;
        }
    }
    let middle = (total.iter().min()? + total.iter().max()?) / BigRational::from_integer(2.into());
    total
        .into_iter()
        .map(|x| ((x - &middle) / &count).to_f64())
        .collect()
}

impl LocalGaussian<'_> {
    fn pool_group(
        &self,
        group: &[usize],
        shared: &[bool],
        data: &mut Option<Array2<f64>>,
        units: &mut [f64],
    ) {
        let n = group.len();
        if n < 2 || group.iter().any(|&i| !self.cov[[i, i]].is_finite()) {
            return;
        }
        let mut scales = vec![1.0; self.data.nrows()];
        for &i in group {
            scales[i] = measurement_unit(self.data.row(i), self.cov[[i, i]].sqrt());
        }
        let unit = |i| scales[i];
        let sign = |i, j| self.cov[[i, j]].signum();
        // Choose the power of two for a pair. Almost identical standard
        // deviations can lie on different sides of a unit boundary.
        let normalized = |i, a: f64| self.cov[[i, i]] / a / a;
        let align = |i, j| {
            let (mut a, mut b) = (unit(i), unit(j));
            let (vi, vj) = (normalized(i, a), normalized(j, b));
            if vi > 2.0 * vj {
                a *= 2.0;
            } else if vj > 2.0 * vi {
                b *= 2.0;
            }
            (a, sign(i, j) * b)
        };
        let mut neighbors = vec![Vec::new(); n];
        let mut moments = None;
        let mut distinct = false;
        for (p, &i) in group.iter().enumerate() {
            neighbors[p].push(p);
            if self.cov[[i, i]] <= 0.0 {
                continue;
            }
            for (q, &j) in group.iter().enumerate().skip(p + 1) {
                let (a, b) = align(i, j);
                let (vi, vj) = (normalized(i, a), normalized(j, b));
                // The reverse triangle inequality bounds the difference
                // of standard deviations. Leave room for rounded variances.
                if (vi - vj).abs() > 4.0 * SAMPLE_RESOLUTION * vi.min(vj) {
                    continue;
                }
                let limit =
                    SAMPLE_RESOLUTION * (2.0 * vi.max(vj) * self.data.ncols() as f64).sqrt();
                let Some(different) =
                    possible_pair(self.data.row(i), self.data.row(j), a, b, limit)
                else {
                    continue;
                };
                if different {
                    let rows = moments.get_or_insert_with(|| {
                        group
                            .iter()
                            .map(|&id| Row::new(self.data.row(id)))
                            .collect::<Vec<_>>()
                    });
                    if !unresolved(&rows[p], &rows[q], a, b) {
                        continue;
                    }
                    distinct = true;
                }
                neighbors[p].push(q);
                neighbors[q].push(p);
            }
        }
        if !distinct {
            return;
        }
        // Preserve any exact relation reaching outside a cluster.
        // A relation entirely inside the cluster (e.g. a pair and
        // its midpoint) does not distinguish an additional axis.
        let relations = relation_groups(&moments.unwrap());
        let mut external = vec![false; n];
        for (p, &label) in relations.iter().enumerate() {
            if let Some(k) = label {
                external[k] |= neighbors[p] != neighbors[k];
            }
        }
        let mut ids: Vec<_> = (0..n)
            .filter(|&p| relations[p].is_none_or(|k| !external[k]))
            .collect();
        // Require identical neighborhoods. Taking a transitive
        // closure could merge the ends of a chain of close rows.
        ids.sort_unstable_by_key(|&p| &neighbors[p]);
        for ties in ids.chunk_by(|&p, &q| neighbors[p] == neighbors[q]) {
            if ties.len() < 2 || ties.iter().any(|&p| shared[group[p]]) {
                continue;
            }
            let root = group[ties[0]];
            let scale = |i| {
                let (a, b) = align(root, i);
                (unit(root) / a) * b
            };
            let values = ties
                .iter()
                .map(|&p| {
                    let i = group[p];
                    let row = self.data.row(i);
                    let normalized = |x| BigRational::from_float(x / scale(i)).unwrap();
                    let offset = normalized(row[0]);
                    row.iter().map(|&x| normalized(x) - &offset).collect()
                })
                .collect();
            let Some(mean) = representative(values) else {
                continue;
            };
            let out = data.get_or_insert_with(|| self.data.to_owned());
            for &p in ties {
                let i = group[p];
                // Keep the odd factor in the physical unit. Reapplying it
                // to the mean could make it a new rounded observation.
                let a = scale(i);
                let power = binary_unit(a.abs()).copysign(a);
                units[i] = self.units.as_ref().map_or(1.0, |u| u[i]) * (a / power);
                for (v, &x) in out.row_mut(i).iter_mut().zip(&mean) {
                    *v = x * power;
                }
            }
        }
    }

    /// Keep target, source and conditioning blocks separate.
    pub(super) fn pooled_measurements(&self, groups: &[&[usize]]) -> Option<Self> {
        let mut counts = vec![0usize; self.data.nrows()];
        for &group in groups {
            let mut seen = vec![false; self.data.nrows()];
            for &i in group {
                if i < counts.len() && !seen[i] {
                    seen[i] = true;
                    counts[i] += 1;
                }
            }
        }
        let shared: Vec<bool> = counts.into_iter().map(|c| c > 1).collect();
        let mut data = None;
        let mut units = self
            .units
            .clone()
            .unwrap_or_else(|| vec![1.0; self.data.nrows()]);
        for &group in groups {
            self.pool_group(group, &shared, &mut data, &mut units);
        }
        let data = data?;
        Some(Self {
            fitted: true,
            cov: scaled_cov_matrix(&data.view(), 0.0).into(),
            data: data.into(),
            units: Some(units),
        })
    }
}
