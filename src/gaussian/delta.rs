//! Gaussian interactions for well-resolved, positive definite laws.
//!
//! Write the correlation Cholesky factor as L = D (I + B), where D
//! contains its diagonal and B is strictly lower triangular. Let
//! S = (I + B)⁻¹, g_i = ||B[i,:]||² and q_i = ||S[:,i]||² - 1.
//! The precision P = L⁻ᵀ L⁻¹ satisfies P_ii = (1+g_i)(1+q_i).
//! Consequently Δ_k = ∑ I(X_i; X_{-i}) - k TC can be evaluated from
//! one factorization, even when individual leave-one-out terms would
//! lose the weak dependence in a subtraction of nearly equal volumes.

use super::{CompensatedSum, LocalGaussian, row_center, submatrix};
use crate::core_math::{
    cholesky_lower, compensated_sum, finite_symmetric, invert_lower_triangular, log1p_remainder,
    refine_residuals,
};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

pub(super) struct FastDelta {
    mean: f64,
    k: f64,
    cov: Array2<f64>,
    s: Array2<f64>,
    g: Vec<f64>,
    q: Vec<f64>,
}

impl FastDelta {
    pub(super) fn fit(k: i64, cov: &ArrayView2<f64>, ids: &[usize]) -> Option<Self> {
        let n = ids.len();
        if n < 3 || cov.nrows() != cov.ncols() || ids.iter().any(|&i| i >= cov.nrows()) {
            return None;
        }
        let mut c = submatrix(cov, ids);
        if !finite_symmetric(&c.view()) {
            return None;
        }
        // Accepted covariances can differ by roundoff across the diagonal.
        // Factor and evaluate the kernel on the same symmetric matrix.
        for i in 0..n {
            for j in 0..i {
                let value = c[[i, j]].midpoint(c[[j, i]]);
                c[[i, j]] = value;
                c[[j, i]] = value;
            }
        }
        let mut b = cholesky_lower(&c.view()).ok()?;
        if refine_residuals(&c.view(), &b) {
            return None;
        }
        let mut g = Vec::with_capacity(n);
        for i in 0..n {
            let pivot = b[[i, i]];
            for j in 0..i {
                b[[i, j]] /= pivot;
            }
            b[[i, i]] = 1.0;
            g.push(compensated_sum((0..i).map(|j| b[[i, j]].powi(2))));
        }
        let s = invert_lower_triangular(&b.view()).ok()?;
        let q: Vec<_> = (0..n)
            .map(|j| compensated_sum((j + 1..n).map(|i| s[[i, j]].powi(2))))
            .collect();
        let mut tc = CompensatedSum::default();
        let mut delta2 = CompensatedSum::default();
        for i in 0..n {
            let term = g[i].ln_1p();
            tc += term;
            delta2 += q[i].ln_1p();
            delta2 += -term;
        }
        let tc = 0.5 * tc.total();
        if tc > 0.0 && (tc < 1e-4 || delta2.total().abs() < 1e-5 * tc) {
            // The leading terms in sum(log1p(q) - log1p(g)) cancel.
            // Use S + B = -B(S-I) below the diagonal to recover the
            // difference of squares without losing a weak third axis.
            delta2 = CompensatedSum::default();
            for i in 0..n {
                delta2 += log1p_remainder(g[i]);
                delta2 += -log1p_remainder(q[i]);
                for j in 0..i {
                    let diff = b[[i, j]] - s[[i, j]];
                    if diff != 0.0 {
                        let cross = compensated_sum((j + 1..i).map(|r| b[[i, r]] * s[[r, j]]));
                        delta2 += cross * diff;
                    }
                }
            }
        }
        let k = k as f64;
        let mean = 0.5 * delta2.total() + (2.0 - k) * tc;
        if !mean.is_finite() {
            return None;
        }
        Some(Self {
            mean,
            k,
            cov: c,
            s,
            g,
            q,
        })
    }

    pub(super) fn mean(&self) -> f64 {
        self.mean
    }

    /// The pointwise correction for standardized x is
    /// xᵀ [(1-k)I + kP - P diag(P)⁻¹ P] x / 2.
    /// Write F for P with a zero diagonal and A = F diag(P)⁻¹ F.
    /// At k=2 the off-diagonal is -A_ij. Since P C = I in correlation
    /// units, the diagonal is sum_{j≠i} A_ij C_ij. This avoids
    /// subtracting three large squared distances for every observation.
    fn kernel(self, std: &[f64]) -> Array2<f64> {
        let n = std.len();
        // Only local scores need the inverse factor L⁻¹ = S D⁻¹.
        let mut inverse = self.s;
        let mut excess = self.q;
        for j in 0..n {
            excess[j] += self.g[j] * (1.0 + excess[j]);
            let scale = (1.0 + self.g[j]).sqrt();
            for i in j..n {
                inverse[[i, j]] *= scale;
            }
        }
        let mut f = inverse.t().dot(&inverse);
        f.diag_mut().fill(0.0);
        let mut scaled = f.clone();
        for (i, mut row) in scaled.rows_mut().into_iter().enumerate() {
            row /= 1.0 + excess[i];
        }
        let mut a = f.dot(&scaled);
        for i in 0..n {
            let mut diag = CompensatedSum::from((self.k - 2.0) * excess[i]);
            for j in 0..n {
                if i == j {
                    continue;
                }
                let corr = self.cov[[i, j]] / std[i].min(std[j]) / std[i].max(std[j]);
                diag += a[[i, j]] * corr;
                a[[i, j]] = (self.k - 2.0) * f[[i, j]] - a[[i, j]];
            }
            a[[i, i]] = diag.total();
        }
        a
    }

    pub(super) fn local(self, model: &LocalGaussian<'_>, ids: &[usize]) -> Option<Array2<f64>> {
        let n = ids.len();
        let m = model.data.ncols();
        let mean = self.mean;
        let std: Vec<_> = ids.iter().map(|&i| model.cov[[i, i]].sqrt()).collect();
        let kernel = self.kernel(&std);
        let centers: Vec<_> = ids.iter().map(|&i| row_center(model.data.row(i))).collect();
        let mut out = vec![0.0; m];
        const CHUNK: usize = 256;
        let evaluate = |(block, dst): (usize, &mut [f64])| {
            let x = Array2::from_shape_fn((n, dst.len()), |(i, j)| {
                let (origin, shift) = centers[i];
                ((model.data[[ids[i], block * CHUNK + j]] - origin) - shift) / std[i]
            });
            let projection = kernel.dot(&x);
            for (j, value) in dst.iter_mut().enumerate() {
                let term = compensated_sum((0..n).map(|i| x[[i, j]] * projection[[i, j]]));
                *value = mean + 0.5 * term;
            }
        };
        if n.saturating_mul(n).saturating_mul(m) >= 131_072 {
            out.par_chunks_mut(CHUNK).enumerate().for_each(evaluate);
        } else {
            out.chunks_mut(CHUNK).enumerate().for_each(evaluate);
        }
        if out.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Array2::from_shape_vec((1, m), out).ok()
    }
}
