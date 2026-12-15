use super::schur::MAX_DIM;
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

/// Evaluate weak-coupling Gaussian co-information (`4 <= n <= 10`) via the
/// visited-vertex walk series for `log det(I + E)` and `(I + E)^{-1}`.
/// Alternating subset sums eliminate every walk missing at least one vertex,
/// avoiding catastrophic cancellation without arbitrary-precision arithmetic.
pub(super) fn weak(
    c: &ArrayView2<f64>,
    ids: &[usize],
    data: Option<&ArrayView2<f64>>,
) -> Option<Vec<f64>> {
    let n = ids.len();
    if !(4..=MAX_DIM).contains(&n) {
        return None;
    }
    // For 9–10 variables this is the fallback after the Schur products
    // nearly cancel. One moderate pair can mask much weaker connections.
    // The infinity norm bounds each successive power of the off-diagonal
    // matrix, so a limit of 1/4 still gives geometric convergence.
    let (entry_limit, row_limit) = if n > 8 { (0.25, 0.25) } else { (0.005, 0.025) };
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
            if !xf.is_finite() || xf.abs() > entry_limit {
                return None;
            }
            r[i * n + j] = x;
            row += xf.abs();
        }
        row_norm = row_norm.max(row);
    }
    if row_norm > row_limit {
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
        let start_bit = 1usize << start;
        now.fill(D::default());
        now[start_bit * n + start] = D::from(1.0);
        for k in 1..=last {
            next.fill(D::default());
            // A step can add at most one vertex. Skip masks that cannot
            // reach the full set in the remaining series terms.
            let min_visited = n.saturating_sub(last - k + 1);
            let max_visited = k.min(n);
            for mask in 1..=all {
                if mask & start_bit == 0 {
                    continue;
                }
                let visited = mask.count_ones() as usize;
                if visited < min_visited || visited > max_visited {
                    continue;
                }
                let must_expand = visited + (last - k) < n;
                let mut rem = mask;
                while rem != 0 {
                    let i = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let z = now[mask * n + i];
                    if z.total() == 0.0 {
                        continue;
                    }
                    for j in 0..n {
                        if i == j || (must_expand && (mask & (1 << j)) != 0) {
                            continue;
                        }
                        let weight = r[i * n + j];
                        if weight.total() == 0.0 {
                            continue;
                        }
                        next[(mask | (1 << j)) * n + j] += z.times(weight);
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
