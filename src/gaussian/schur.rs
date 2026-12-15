use crate::core_math::{CompensatedSum as D, ExactSum, binary_unit, row_center};
use ndarray::ArrayView2;
type Work = [[D; 8]; 8];

/// Each determinant for a set S excluding the last variable cancels
/// against the same factor in the determinant for S and the last variable.
/// Only its conditional variance for each S remains. Reuse the Schur
/// complement for S when adding one more conditioning variable.
fn visit<const LOCAL: bool>(
    c: &Work,
    start: usize,
    last: usize,
    odd: bool,
    products: &mut [D; 2],
    residual: &Work,
    kernel: &mut Work,
) -> Option<()> {
    let v = c[last][last];
    if !(v.total() >= 0.1 && v.total() <= 4.0) {
        return None;
    }
    products[odd as usize] = products[odd as usize].times(v);
    if LOCAL {
        let w = &residual[last];
        for i in 0..=last {
            if w[i].total() == 0.0 {
                continue;
            }
            let a = if odd { -w[i] } else { w[i] }.quotient(v);
            for j in 0..=i {
                if w[j].total() != 0.0 {
                    kernel[i][j] = kernel[i][j].subtract(-a.times(w[j]));
                }
            }
        }
    }
    for i in start..last {
        let p = c[i][i];
        if !(p.total() >= 0.1) {
            return None;
        }
        let mut next = Work::default();
        let mut coeff = Work::default();
        for j in i + 1..=last {
            let beta = c[j][i].quotient(p);
            if LOCAL {
                for s in 0..=i {
                    coeff[j][s] = residual[j][s].subtract(beta.times(residual[i][s]));
                }
                coeff[j][j] = D::from(1.);
            }
            for k in i + 1..=j {
                next[j][k] = c[j][k].subtract(beta.times(c[k][i]));
            }
        }
        visit::<LOCAL>(&next, i + 1, last, !odd, products, &coeff, kernel)?;
    }
    Some(())
}

fn assemble<const LOCAL: bool>(
    cov: &ArrayView2<f64>,
    ids: &[usize],
) -> Option<(f64, Work, [f64; 8])> {
    let n = ids.len();
    if !(4..=8).contains(&n) {
        return None;
    }
    let mut c = Work::default();
    let mut u = [0.; 8];
    for (i, &a) in ids.iter().enumerate() {
        let var = cov[[a, a]];
        if !(var.is_finite() && var > 0.) {
            return None;
        }
        u[i] = binary_unit(var.sqrt());
        for j in 0..=i {
            let b = ids[j];
            let entry = cov[[a, b]].midpoint(cov[[b, a]]);
            let scaled = (entry / u[i].min(u[j])) / u[i].max(u[j]);
            if !scaled.is_finite() {
                return None;
            }
            c[i][j] = D::from(scaled);
        }
    }
    let mut products = [D::from(1.0); 2];
    let mut residual = Work::default();
    let mut kernel = Work::default();
    if LOCAL {
        for i in 0..n {
            residual[i][i] = D::from(1.0);
        }
    }
    visit::<LOCAL>(&c, 0, n - 1, false, &mut products, &residual, &mut kernel)?;
    let delta = products[0]
        .subtract(products[1])
        .quotient(products[1])
        .total();
    let value = 0.5 * delta.ln_1p();
    (delta.abs() > 1.0e-21 && delta.abs() < 0.1 && value.is_finite()).then_some((value, kernel, u))
}

pub(super) fn fast(cov: &ArrayView2<f64>, ids: &[usize]) -> Option<f64> {
    assemble::<false>(cov, ids).map(|p| p.0)
}

/// The matching conditional quadratic term for each subset is a rank-one
/// update w w^T / Var(last | S), where w acts on the scaled observation.
pub(super) fn local(
    cov: &ArrayView2<f64>,
    ids: &[usize],
    data: &ArrayView2<f64>,
) -> Option<Vec<f64>> {
    let (mean, kernel, units) = assemble::<true>(cov, ids)?;
    scores(
        ids,
        data,
        &units.map(D::from),
        D::from(2.0 * mean),
        |i, j| kernel[i][j],
    )
}

/// Apply the symmetric quadratic kernel to centred observations. Preserve both
/// components of each product and reserve floating-point expansions for
/// columns whose large signed terms nearly cancel.
pub(super) fn scores(
    ids: &[usize],
    data: &ArrayView2<f64>,
    units: &[D],
    delta: D,
    kernel: impl Fn(usize, usize) -> D,
) -> Option<Vec<f64>> {
    let n = ids.len();
    let mu: Vec<_> = ids.iter().map(|&i| row_center(data.row(i))).collect();
    let mut out = Vec::with_capacity(data.ncols());
    let mut z = [D::default(); 8];
    let mut exact = ExactSum::default();
    for t in 0..data.ncols() {
        let mut sum = delta;
        let mut largest = delta.total().abs();
        for i in 0..n {
            let (origin, shift) = mu[i];
            let mut u = D::from(data[[ids[i], t]]);
            u += -origin;
            u += -shift;
            z[i] = u.quotient(units[i]);
            if !z[i].total().is_finite() {
                return None;
            }
            let diagonal = kernel(i, i).times(z[i]).times(z[i]);
            sum += diagonal;
            largest = largest.max(diagonal.total().abs());
            for j in 0..i {
                let v = kernel(i, j).times(z[i]).times(z[j]);
                sum += v;
                sum += v;
                largest = largest.max(v.total().abs());
            }
        }
        let mut total = sum.total();
        if !total.is_finite() || (largest > 0.0 && total.abs() <= 1.0e-8 * largest) {
            exact.clear();
            exact.add(delta);
            for i in 0..n {
                exact.add(kernel(i, i).times(z[i]).times(z[i]));
                for j in 0..i {
                    let v = kernel(i, j).times(z[i]).times(z[j]);
                    exact.add(v);
                    exact.add(v);
                }
            }
            total = exact.to_compensated().total();
        }
        if !total.is_finite() {
            return None;
        }
        out.push(0.5 * total);
    }
    Some(out)
}
