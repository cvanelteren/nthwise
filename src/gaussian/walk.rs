use crate::core_math::CompensatedSum as D;
use ndarray::ArrayView2;

fn dd_sqrt(v: f64) -> D {
    let s0 = v.sqrt();
    let mut s = D::from(s0);
    let sq = s.times(s);
    if sq.total().is_finite() {
        let err = D::from(v).subtract(sq);
        let step = err.quotient(D::from(2.0).times(s));
        if step.total().is_finite() {
            s += step;
        }
    }
    s
}

/// Evaluate weak-coupling Gaussian co-information (`4 <= n <= 8`) via the
/// visited-vertex walk series for `log det(I + E)` and `(I + E)^{-1}`.
/// Alternating subset sums eliminate every walk missing at least one vertex,
/// avoiding catastrophic cancellation without arbitrary-precision arithmetic.
pub(super) fn weak(
    c: &ArrayView2<f64>,
    ids: &[usize],
    data: Option<&ArrayView2<f64>>,
) -> Option<Vec<f64>> {
    let n = ids.len();
    if !(4..=8).contains(&n) {
        return None;
    }
    let mut units = Vec::with_capacity(n);
    for &i in ids {
        let v = c[[i, i]];
        if !(v > 0.0 && v.is_finite()) {
            return None;
        }
        let u = dd_sqrt(v);
        if !(u.total() > 0.0 && u.total().is_finite()) {
            return None;
        }
        units.push(u);
    }
    let mut r = vec![D::default(); n * n];
    let mut row_norm = 0_f64;
    for i in 0..n {
        let mut row = 0.0;
        for j in 0..n {
            if i == j {
                continue;
            }
            let a = c[[ids[i], ids[j]]];
            let b = c[[ids[j], ids[i]]];
            if !a.is_finite() || !b.is_finite() {
                return None;
            }
            let v = a.midpoint(b);
            let (lo, hi) = if units[i].total() <= units[j].total() {
                (units[i], units[j])
            } else {
                (units[j], units[i])
            };
            let x = D::from(v).quotient(lo).quotient(hi);
            let xf = x.total();
            if !xf.is_finite() || xf.abs() > 0.005 {
                return None;
            }
            r[i * n + j] = x;
            row += xf.abs();
        }
        row_norm = row_norm.max(row);
    }
    if row_norm > 0.025 {
        return None;
    }
    if let Some(x) = data {
        if ids.iter().any(|&i| x.row(i).iter().any(|v| !v.is_finite())) {
            return None;
        }
    }
    if row_norm == 0.0 {
        return Some(vec![0.0; data.map_or(1, |x| x.ncols())]);
    }
    // Alternating subset sums eliminate all walks missing any vertex.
    // The full-mask diagonal gives the log determinant series via tr(E^k)/k.
    // Full-mask entries give the signed precision matrix for each observation.
    let all = (1usize << n) - 1;
    let last = n + (39.0 / (-row_norm.log10())).ceil() as usize;
    let mut now = vec![D::default(); (all + 1) * n];
    let mut next = now.clone();
    let mut prec = vec![D::default(); n * n];
    let mut delta = D::default();
    for start in 0..n {
        now.fill(D::default());
        now[(1 << start) * n + start] = D::from(1.0);
        for k in 1..=last {
            next.fill(D::default());
            for mask in 1..=all {
                if mask & (1 << start) == 0 {
                    continue;
                }
                for i in 0..n {
                    let z = now[mask * n + i];
                    if z.total() == 0.0 {
                        continue;
                    }
                    for j in 0..n {
                        if i == j || r[i * n + j].total() == 0.0 {
                            continue;
                        }
                        next[(mask | (1 << j)) * n + j] += z.times(r[i * n + j]);
                    }
                }
            }
            std::mem::swap(&mut now, &mut next);
            if k < n - 1 {
                continue;
            }
            let sign = (k + n) % 2 == 1;
            for j in 0..n {
                let v = now[all * n + j];
                let s = if sign { v } else { -v };
                prec[start * n + j] += s;
                if start == j {
                    delta += -s.quotient(D::from(k as f64));
                }
            }
        }
    }
    let Some(x) = data else {
        let v = 0.5 * delta.total();
        return v.is_finite().then_some(vec![v]);
    };
    super::schur::scores(ids, x, &units, delta, |i, j| prec[i * n + j])
}
