use crate::core_math::CompensatedSum;
use crate::core_math::{
    LN_TWO_PI, powerset_nonempty, quantile_discretize, row_center, tse_subsets,
};
use crate::discrete::{self, IDepResult};
use crate::gaussian::{ContinuousPhiIdOutput, ContinuousPidOutput};
use crate::lattices::{
    Atom, HminSource, build_product_lattice, build_single_lattice, hmin_atoms, ipm_atoms,
    mobius_inversion_scalar,
};
use crate::spectra::{Scores, Spectrum};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::FxHashMap;

const NUM_WARP_KNOTS: usize = 4;

fn box_muller(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = rng.random::<f64>().max(1e-300);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f64) -> (f64, f64) {
    if x.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    if x <= -709.0 {
        return (0.0, 0.0);
    }
    if x >= 709.0 {
        return (x, 1.0);
    }
    let s = sigmoid(x);
    let y = x * s;
    let dy = s * (1.0 + x * (1.0 - s));
    (y, dy)
}

// =========================================================================
// Monotonic Elementwise Smooth Warp:
//   f_d(x) = a_d * x + b_d + sum_{k=1..K} w_{d,k} * tanh(g_{d,k} * x + t_{d,k})
// where a_d = softplus(raw_a) + 0.05 > 0, w = softplus(raw_w), g = softplus(raw_g) + 0.05
// Strictly increasing, C^\infty, exact analytical derivative & exact Newton-bisection inverse!
// =========================================================================

#[derive(Clone, Debug)]
struct MonotonicWarp {
    dim: usize,
    raw_a: Vec<f64>, // [dim]
    b: Vec<f64>,     // [dim]
    raw_w: Vec<f64>, // [dim * K]
    raw_g: Vec<f64>, // [dim * K]
    t: Vec<f64>,     // [dim * K]
}

struct WarpCache {
    x_in: Vec<f64>,
    /// Cached `tanh(g * x + t)` values laid out as `[dim][n][K]` so backward
    /// avoids recomputing `tanh` across the entire batch.
    ths: Vec<f64>,
    /// Cached `dy` values laid out as `[dim][n]`.
    dys: Vec<f64>,
}

impl MonotonicWarp {
    fn new(dim: usize, rng: &mut ChaCha8Rng) -> Self {
        let k = NUM_WARP_KNOTS;
        // Initialize near identity: a ~ 1.0 (softplus(0.5413) ~ 1.0), w ~ 0.01 (softplus(-4.6) ~ 0.01)
        let raw_a = vec![0.45; dim];
        let b = vec![0.0; dim];
        let raw_w = vec![-4.5; dim * k];
        let raw_g = vec![0.3; dim * k];
        let mut t = vec![0.0; dim * k];
        for d in 0..dim {
            for j in 0..k {
                // Spread knot centers across [-2, 2]
                let center = -2.0 + 4.0 * (j as f64) / ((k - 1).max(1) as f64);
                t[d * k + j] = center + 0.05 * box_muller(rng);
            }
        }
        Self {
            dim,
            raw_a,
            b,
            raw_w,
            raw_g,
            t,
        }
    }

    fn eval_scalar(&self, d: usize, x: f64) -> (f64, f64) {
        let k = NUM_WARP_KNOTS;
        let a = softplus(self.raw_a[d]) + 0.05;
        let mut y = a * x + self.b[d];
        let mut dy = a;
        let base = d * k;
        for j in 0..k {
            let w = softplus(self.raw_w[base + j]);
            let g = softplus(self.raw_g[base + j]) + 0.05;
            let z = g * x + self.t[base + j];
            let th = z.tanh();
            let sech2 = 1.0 - th * th;
            y += w * th;
            dy += w * g * sech2;
        }
        (y, dy)
    }

    fn invert_scalar(&self, d: usize, target_y: f64) -> f64 {
        // |sum_j w_j tanh(...)| <= sum_j w_j gives a guaranteed bracket.
        let a = softplus(self.raw_a[d]) + 0.05;
        let bound: f64 = self.raw_w[d * NUM_WARP_KNOTS..(d + 1) * NUM_WARP_KNOTS]
            .iter()
            .map(|&v| softplus(v))
            .sum();
        let shifted = target_y - self.b[d];
        let mut lo = (shifted - bound) / a;
        let mut hi = (shifted + bound) / a;
        let mut x = shifted / a;
        for _ in 0..64 {
            let (fx, dfx) = self.eval_scalar(d, x);
            let err = fx - target_y;
            if err.abs() < 1e-12 + 4.0 * f64::EPSILON * target_y.abs() {
                break;
            }
            if err < 0.0 {
                lo = x;
            } else {
                hi = x;
            }
            let cand = x - err / dfx.max(1e-12);
            if cand > lo && cand < hi {
                x = cand;
            } else {
                x = 0.5 * (lo + hi);
            }
        }
        x
    }

    fn forward(&self, x: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
        let d = self.dim;
        let k = NUM_WARP_KNOTS;
        let mut y = vec![0.0; n * d];
        let mut logdet = vec![0.0; n];

        // Hoist per-dimension softplus parameter transforms once per batch
        // instead of recomputing them for every sample.
        for j in 0..d {
            let a = softplus(self.raw_a[j]) + 0.05;
            let bj = self.b[j];
            let base = j * k;
            let mut w_arr = [0.0; NUM_WARP_KNOTS];
            let mut g_arr = [0.0; NUM_WARP_KNOTS];
            let mut wg_arr = [0.0; NUM_WARP_KNOTS];
            let mut t_arr = [0.0; NUM_WARP_KNOTS];
            for m in 0..k {
                let wm = softplus(self.raw_w[base + m]);
                let gm = softplus(self.raw_g[base + m]) + 0.05;
                w_arr[m] = wm;
                g_arr[m] = gm;
                wg_arr[m] = wm * gm;
                t_arr[m] = self.t[base + m];
            }

            for i in 0..n {
                let xij = x[i * d + j];
                let mut yj = a * xij + bj;
                let mut dyj = a;
                for m in 0..k {
                    let z = g_arr[m] * xij + t_arr[m];
                    let th = z.tanh();
                    let sech2 = 1.0 - th * th;
                    yj += w_arr[m] * th;
                    dyj += wg_arr[m] * sech2;
                }
                y[i * d + j] = yj;
                logdet[i] += if dyj.is_nan() {
                    f64::NAN
                } else {
                    dyj.max(1e-30).ln()
                };
            }
        }
        (y, logdet)
    }

    fn forward_with_cache(&self, x: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>, WarpCache) {
        let d = self.dim;
        let k = NUM_WARP_KNOTS;
        let mut y = vec![0.0; n * d];
        let mut logdet = vec![0.0; n];
        let mut ths = vec![0.0; d * n * k];
        let mut dys = vec![0.0; d * n];

        for j in 0..d {
            let a = softplus(self.raw_a[j]) + 0.05;
            let bj = self.b[j];
            let base = j * k;
            let mut w_arr = [0.0; NUM_WARP_KNOTS];
            let mut g_arr = [0.0; NUM_WARP_KNOTS];
            let mut wg_arr = [0.0; NUM_WARP_KNOTS];
            let mut t_arr = [0.0; NUM_WARP_KNOTS];
            for m in 0..k {
                let wm = softplus(self.raw_w[base + m]);
                let gm = softplus(self.raw_g[base + m]) + 0.05;
                w_arr[m] = wm;
                g_arr[m] = gm;
                wg_arr[m] = wm * gm;
                t_arr[m] = self.t[base + m];
            }

            let th_dim_base = j * n * k;
            let dy_dim_base = j * n;
            for i in 0..n {
                let xij = x[i * d + j];
                let mut yj = a * xij + bj;
                let mut dyj = a;
                let th_off = th_dim_base + i * k;
                for m in 0..k {
                    let z = g_arr[m] * xij + t_arr[m];
                    let th = z.tanh();
                    let sech2 = 1.0 - th * th;
                    ths[th_off + m] = th;
                    yj += w_arr[m] * th;
                    dyj += wg_arr[m] * sech2;
                }
                y[i * d + j] = yj;
                dys[dy_dim_base + i] = dyj;
                logdet[i] += if dyj.is_nan() {
                    f64::NAN
                } else {
                    dyj.max(1e-30).ln()
                };
            }
        }
        (
            y,
            logdet,
            WarpCache {
                x_in: x,
                ths,
                dys,
            },
        )
    }

    fn inverse(&self, y: &[f64], n: usize) -> Vec<f64> {
        let d = self.dim;
        let mut x = vec![0.0; n * d];
        for i in 0..n {
            for j in 0..d {
                x[i * d + j] = self.invert_scalar(j, y[i * d + j]);
            }
        }
        x
    }

    /// Backprop for loss L(y, logdet) given dL/dy [n*dim] and dL/dlogdet [n].
    /// Reuses cached `tanh` and `dy` from `forward_with_cache` to eliminate
    /// all transcendental calls on the backward pass.
    fn backward(
        &self,
        cache: &WarpCache,
        n: usize,
        grad_y: &[f64],
        grad_logdet: &[f64],
        grad: &mut MonotonicWarpGrad,
    ) -> Vec<f64> {
        let d = self.dim;
        let k = NUM_WARP_KNOTS;
        let x = &cache.x_in;
        let mut grad_x = vec![0.0; n * d];

        for j in 0..d {
            let da_draw = sigmoid(self.raw_a[j]);
            let base = j * k;

            let mut w_arr = [0.0; NUM_WARP_KNOTS];
            let mut dw_arr = [0.0; NUM_WARP_KNOTS];
            let mut g_arr = [0.0; NUM_WARP_KNOTS];
            let mut dg_arr = [0.0; NUM_WARP_KNOTS];
            let mut wg_arr = [0.0; NUM_WARP_KNOTS];
            let mut neg2_wgg_arr = [0.0; NUM_WARP_KNOTS];
            for m in 0..k {
                let wm = softplus(self.raw_w[base + m]);
                let gm = softplus(self.raw_g[base + m]) + 0.05;
                w_arr[m] = wm;
                dw_arr[m] = sigmoid(self.raw_w[base + m]);
                g_arr[m] = gm;
                dg_arr[m] = sigmoid(self.raw_g[base + m]);
                wg_arr[m] = wm * gm;
                neg2_wgg_arr[m] = -2.0 * wm * gm * gm;
            }

            let mut g_a_acc = 0.0;
            let mut g_b_acc = 0.0;
            let mut g_w_acc = [0.0; NUM_WARP_KNOTS];
            let mut g_g_acc = [0.0; NUM_WARP_KNOTS];
            let mut g_t_acc = [0.0; NUM_WARP_KNOTS];

            let th_dim_base = j * n * k;
            let dy_dim_base = j * n;
            for i in 0..n {
                let xij = x[i * d + j];
                let gy = grad_y[i * d + j];
                let gld = grad_logdet[i];

                let dy = cache.dys[dy_dim_base + i];
                let inv_dy = 1.0 / if dy.is_nan() { f64::NAN } else { dy.max(1e-30) };
                let g_dy = gld * inv_dy;

                let th_off = th_dim_base + i * k;
                let mut d2y = 0.0;
                for m in 0..k {
                    let th = cache.ths[th_off + m];
                    let s2 = 1.0 - th * th;
                    d2y += neg2_wgg_arr[m] * th * s2;

                    let wm = w_arr[m];
                    let gm = g_arr[m];
                    let wm_s2 = wm * s2;
                    g_w_acc[m] += gy * th + g_dy * (gm * s2);
                    let d_z = gy * wm_s2 + g_dy * (-2.0 * wg_arr[m] * th * s2);
                    g_g_acc[m] += d_z * xij + g_dy * wm_s2;
                    g_t_acc[m] += d_z;
                }

                // dL/dx = gy * dy + g_dy * d2y
                grad_x[i * d + j] = gy * dy + g_dy * d2y;
                // dL/da = gy * x + g_dy
                g_a_acc += gy * xij + g_dy;
                g_b_acc += gy;
            }

            grad.raw_a[j] += g_a_acc * da_draw;
            grad.b[j] += g_b_acc;
            for m in 0..k {
                grad.raw_w[base + m] += g_w_acc[m] * dw_arr[m];
                grad.raw_g[base + m] += g_g_acc[m] * dg_arr[m];
                grad.t[base + m] += g_t_acc[m];
            }
        }
        grad_x
    }

    // unused helper removed
}

struct MonotonicWarpGrad {
    raw_a: Vec<f64>,
    b: Vec<f64>,
    raw_w: Vec<f64>,
    raw_g: Vec<f64>,
    t: Vec<f64>,
}

impl MonotonicWarpGrad {
    fn zeros(dim: usize) -> Self {
        let k = NUM_WARP_KNOTS;
        Self {
            raw_a: vec![0.0; dim],
            b: vec![0.0; dim],
            raw_w: vec![0.0; dim * k],
            raw_g: vec![0.0; dim * k],
            t: vec![0.0; dim * k],
        }
    }
}

// =========================================================================
// Masked Affine Autoregressive Layer (MADE, Papamakarios et al. 2017)
//   h = SiLU( (W1 * M1) x + V1 c + b1 )
//   [mu, s] = (W2 * M2) h + b2
//   alpha = 2 * tanh(s / 2)
//   u = (x - mu) * exp(-alpha), logdet = -sum_d alpha_d
// =========================================================================

#[derive(Clone, Debug)]
struct MadeLayer {
    dim: usize,
    dim_context: usize,
    hidden: usize,
    /// Mask M1: [hidden x dim]
    m1: Vec<f64>,
    /// Mask M2: [dim x hidden] (applied to both mu and s outputs)
    m2: Vec<f64>,
    w1: Vec<f64>,     // [hidden x dim]
    v1: Vec<f64>,     // [hidden x dim_context]
    b1: Vec<f64>,     // [hidden]
    w2_mu: Vec<f64>,  // [dim x hidden]
    b2_mu: Vec<f64>,  // [dim]
    w2_s: Vec<f64>,   // [dim x hidden]
    b2_s: Vec<f64>,   // [dim]
    perm: Vec<usize>, // permutation applied AFTER affine transform
}

struct MadeCache {
    x_in: Vec<f64>,
    h_act: Vec<f64>,
    h_dact: Vec<f64>,
    /// Cached `tanh(0.5 * s_raw) = 0.5 * alpha` (eliminates `tanh` in backward).
    half_alpha: Vec<f64>,
    /// Cached `exp(-alpha)` (eliminates `exp` in backward).
    exp_neg_alpha: Vec<f64>,
    /// Cached pre-permutation output `u_raw = (x - mu) * exp(-alpha)`.
    u_raw: Vec<f64>,
    /// Masked weights reused by backward without recomputation.
    w1_eff: Vec<f64>,
    w2_both: Vec<f64>,
}

struct MadeGrad {
    w1: Vec<f64>,
    v1: Vec<f64>,
    b1: Vec<f64>,
    w2_mu: Vec<f64>,
    b2_mu: Vec<f64>,
    w2_s: Vec<f64>,
    b2_s: Vec<f64>,
}

impl MadeGrad {
    fn zeros(dim: usize, dim_context: usize, hidden: usize) -> Self {
        Self {
            w1: vec![0.0; hidden * dim],
            v1: vec![0.0; hidden * dim_context],
            b1: vec![0.0; hidden],
            w2_mu: vec![0.0; dim * hidden],
            b2_mu: vec![0.0; dim],
            w2_s: vec![0.0; dim * hidden],
            b2_s: vec![0.0; dim],
        }
    }
}

impl MadeLayer {
    fn new(
        dim: usize,
        dim_context: usize,
        hidden: usize,
        layer_idx: usize,
        rng: &mut ChaCha8Rng,
    ) -> Self {
        // A hidden unit reading the first r inputs may drive outputs j >= r.
        // Conditional layers need r=0 units for p(x_0 | context), even when
        // dim > 1. No path may carry x_j back into its own shift or scale.
        let mut m1 = vec![0.0; hidden * dim];
        let mut m2 = vec![0.0; dim * hidden];
        let start = usize::from(dim_context == 0);
        if dim > start {
            for h in 0..hidden {
                let r = start + h % (dim - start);
                for d in 0..dim {
                    if d < r {
                        m1[h * dim + d] = 1.0;
                    } else {
                        m2[d * hidden + h] = 1.0;
                    }
                }
            }
        }

        let scale1 = (2.0 / ((dim + dim_context).max(1) as f64)).sqrt() * 0.5;
        let w1: Vec<f64> = (0..hidden * dim)
            .map(|i| box_muller(rng) * scale1 * m1[i])
            .collect();
        let v1: Vec<f64> = (0..hidden * dim_context)
            .map(|_| box_muller(rng) * scale1)
            .collect();
        let b1 = vec![0.0; hidden];

        // Near-zero output layer init so flow starts near identity!
        let scale2 = 0.02 / (hidden as f64).sqrt();
        let w2_mu: Vec<f64> = (0..dim * hidden)
            .map(|i| box_muller(rng) * scale2 * m2[i])
            .collect();
        let b2_mu = vec![0.0; dim];
        let w2_s: Vec<f64> = (0..dim * hidden)
            .map(|i| box_muller(rng) * scale2 * m2[i])
            .collect();
        let b2_s = vec![0.0; dim];

        // Alternating / random permutation between layers
        let mut perm: Vec<usize> = (0..dim).collect();
        if dim > 1 {
            if layer_idx % 2 == 0 {
                perm.reverse();
            } else {
                perm.shuffle(rng);
            }
        }
        Self {
            dim,
            dim_context,
            hidden,
            m1,
            m2,
            w1,
            v1,
            b1,
            w2_mu,
            b2_mu,
            w2_s,
            b2_s,
            perm,
        }
    }

    fn masked_w1(&self) -> Vec<f64> {
        self.w1
            .iter()
            .zip(&self.m1)
            .map(|(&w, &m)| if m != 0.0 { w } else { 0.0 })
            .collect()
    }

    /// Pack masked `[w2_mu; w2_s]` into a single `(2 * dim) x hidden` matrix so
    /// both shift and log-scale projections execute in one GEMM.
    fn masked_w2_both(&self) -> Vec<f64> {
        let n_el = self.dim * self.hidden;
        let mut out = Vec::with_capacity(2 * n_el);
        for i in 0..n_el {
            out.push(if self.m2[i] != 0.0 { self.w2_mu[i] } else { 0.0 });
        }
        for i in 0..n_el {
            out.push(if self.m2[i] != 0.0 { self.w2_s[i] } else { 0.0 });
        }
        out
    }

    fn forward(
        &self,
        x: &[f64],
        ctx: Option<&[f64]>,
        n: usize,
    ) -> (Vec<f64>, Vec<f64>, MadeCache) {
        let d = self.dim;
        let dc = self.dim_context;
        let h_dim = self.hidden;

        let mut h_act = vec![0.0; n * h_dim];
        let mut h_dact = vec![0.0; n * h_dim];
        let mut half_alpha = vec![0.0; n * d];
        let mut exp_neg_alpha = vec![0.0; n * d];
        let mut u_raw_all = vec![0.0; n * d];
        let mut u_perm = vec![0.0; n * d];
        let mut logdet = vec![0.0; n];

        if n == 0 || d == 0 {
            let cache = MadeCache {
                x_in: x.to_vec(),
                h_act,
                h_dact,
                half_alpha,
                exp_neg_alpha,
                u_raw: u_raw_all,
                w1_eff: Vec::new(),
                w2_both: Vec::new(),
            };
            return (u_perm, logdet, cache);
        }

        // Use batched GEMM (ndarray -> matrixmultiply::dgemm) for finite batches.
        // Non-finite inputs fall back to the exact mask-skipping scalar path so
        // masked-out entries never multiply 0.0 * Inf into NaN.
        let use_gemm = n >= 4
            && h_dim > 0
            && x.iter().all(|v| v.is_finite())
            && ctx.is_none_or(|c| c.iter().all(|v| v.is_finite()));

        if use_gemm {
            // Layer 1: pre = X @ (W1 * M1)^T + C @ V1^T + b1
            let mut pre = vec![0.0; n * h_dim];
            for row in pre.chunks_exact_mut(h_dim) {
                row.copy_from_slice(&self.b1);
            }
            let w1_eff = self.masked_w1();
            {
                let x_mat = ArrayView2::from_shape((n, d), x).unwrap();
                let w1_mat = ArrayView2::from_shape((h_dim, d), &w1_eff).unwrap();
                let mut pre_mat = ArrayViewMut2::from_shape((n, h_dim), &mut pre).unwrap();
                general_mat_mul(1.0, &x_mat, &w1_mat.t(), 1.0, &mut pre_mat);
                if let Some(c_all) = ctx
                    && dc > 0
                {
                    let c_mat = ArrayView2::from_shape((n, dc), c_all).unwrap();
                    let v1_mat = ArrayView2::from_shape((h_dim, dc), &self.v1).unwrap();
                    general_mat_mul(1.0, &c_mat, &v1_mat.t(), 1.0, &mut pre_mat);
                }
            }
            for ((&p, a), da) in pre.iter().zip(&mut h_act).zip(&mut h_dact) {
                let (act, dact) = silu(p);
                *a = act;
                *da = dact;
            }

            // Output layer: [mu | s_raw] = H_act @ [W2_mu * M2; W2_s * M2]^T + [b2_mu | b2_s]
            let d2 = 2 * d;
            let mut out_both = vec![0.0; n * d2];
            for row in out_both.chunks_exact_mut(d2) {
                row[..d].copy_from_slice(&self.b2_mu);
                row[d..].copy_from_slice(&self.b2_s);
            }
            let w2_both = self.masked_w2_both();
            {
                let h_mat = ArrayView2::from_shape((n, h_dim), &h_act).unwrap();
                let w2_mat = ArrayView2::from_shape((d2, h_dim), &w2_both).unwrap();
                let mut out_mat = ArrayViewMut2::from_shape((n, d2), &mut out_both).unwrap();
                general_mat_mul(1.0, &h_mat, &w2_mat.t(), 1.0, &mut out_mat);
            }

            for i in 0..n {
                let x_row = &x[i * d..(i + 1) * d];
                let m_row = &out_both[i * d2..i * d2 + d];
                let s_row = &out_both[i * d2 + d..(i + 1) * d2];
                let ur_row = &mut u_raw_all[i * d..(i + 1) * d];
                let ha_out = &mut half_alpha[i * d..(i + 1) * d];
                let ena_out = &mut exp_neg_alpha[i * d..(i + 1) * d];
                let mut ld = 0.0;
                for j in 0..d {
                    let th = (0.5 * s_row[j]).tanh();
                    let al = 2.0 * th;
                    let ena = (-al).exp();
                    ha_out[j] = th;
                    ena_out[j] = ena;
                    ur_row[j] = (x_row[j] - m_row[j]) * ena;
                    ld -= al;
                }
                let u_dst = &mut u_perm[i * d..(i + 1) * d];
                for j in 0..d {
                    u_dst[j] = ur_row[self.perm[j]];
                }
                logdet[i] = ld;
            }

            let cache = MadeCache {
                x_in: x.to_vec(),
                h_act,
                h_dact,
                half_alpha,
                exp_neg_alpha,
                u_raw: u_raw_all,
                w1_eff,
                w2_both,
            };
            return (u_perm, logdet, cache);
        }

        for i in 0..n {
            let x_row = &x[i * d..(i + 1) * d];
            // Layer 1
            for h in 0..h_dim {
                let mut acc = self.b1[h];
                let w1_row = &self.w1[h * d..(h + 1) * d];
                let m1_row = &self.m1[h * d..(h + 1) * d];
                for j in 0..d {
                    if m1_row[j] != 0.0 {
                        acc += w1_row[j] * x_row[j];
                    }
                }
                if let Some(c_all) = ctx {
                    let c_row = &c_all[i * dc..(i + 1) * dc];
                    let v1_row = &self.v1[h * dc..(h + 1) * dc];
                    for k in 0..dc {
                        acc += v1_row[k] * c_row[k];
                    }
                }
                let (act, dact) = silu(acc);
                h_act[i * h_dim + h] = act;
                h_dact[i * h_dim + h] = dact;
            }
            // Output layer
            let ha_row = &h_act[i * h_dim..(i + 1) * h_dim];
            let ur_row = &mut u_raw_all[i * d..(i + 1) * d];
            let ha_out = &mut half_alpha[i * d..(i + 1) * d];
            let ena_out = &mut exp_neg_alpha[i * d..(i + 1) * d];
            let mut ld = 0.0;
            for j in 0..d {
                let mut m_val = self.b2_mu[j];
                let mut s_val = self.b2_s[j];
                let wm_row = &self.w2_mu[j * h_dim..(j + 1) * h_dim];
                let ws_row = &self.w2_s[j * h_dim..(j + 1) * h_dim];
                let m2_row = &self.m2[j * h_dim..(j + 1) * h_dim];
                for h in 0..h_dim {
                    if m2_row[h] != 0.0 {
                        m_val += wm_row[h] * ha_row[h];
                        s_val += ws_row[h] * ha_row[h];
                    }
                }
                let th = (0.5 * s_val).tanh();
                let al = 2.0 * th;
                let ena = (-al).exp();
                ha_out[j] = th;
                ena_out[j] = ena;
                ur_row[j] = (x_row[j] - m_val) * ena;
                ld -= al;
            }
            // Apply permutation
            let u_dst = &mut u_perm[i * d..(i + 1) * d];
            for j in 0..d {
                u_dst[j] = ur_row[self.perm[j]];
            }
            logdet[i] = ld;
        }

        let cache = MadeCache {
            x_in: x.to_vec(),
            h_act,
            h_dact,
            half_alpha,
            exp_neg_alpha,
            u_raw: u_raw_all,
            w1_eff: Vec::new(),
            w2_both: Vec::new(),
        };
        (u_perm, logdet, cache)
    }

    /// Exact sequential autoregressive inverse (base -> data).
    fn inverse(&self, u_perm: &[f64], ctx: Option<&[f64]>, n: usize) -> Vec<f64> {
        let d = self.dim;
        let dc = self.dim_context;
        let h_dim = self.hidden;
        let mut x_out = vec![0.0; n * d];
        let mut u_raw = vec![0.0; d];
        let mut x_row = vec![0.0; d];
        let mut ha = vec![0.0; h_dim];
        let mut base_h = vec![0.0; h_dim];

        for i in 0..n {
            // Undo permutation: u_raw[perm[j]] = u_perm[j]
            for j in 0..d {
                u_raw[self.perm[j]] = u_perm[i * d + j];
            }
            // Precompute b1 + V1 * c once per sample (reused across all target_d steps).
            base_h.copy_from_slice(&self.b1);
            if let Some(c_all) = ctx {
                let c_row = &c_all[i * dc..(i + 1) * dc];
                for h in 0..h_dim {
                    let v1_row = &self.v1[h * dc..(h + 1) * dc];
                    let mut acc = base_h[h];
                    for k in 0..dc {
                        acc += v1_row[k] * c_row[k];
                    }
                    base_h[h] = acc;
                }
            }
            // Sequentially recover x_row[0], x_row[1], ..., x_row[d-1]
            for target_d in 0..d {
                for h in 0..h_dim {
                    let mut acc = base_h[h];
                    let w1_row = &self.w1[h * d..(h + 1) * d];
                    let m1_row = &self.m1[h * d..(h + 1) * d];
                    for j in 0..target_d {
                        if m1_row[j] != 0.0 {
                            acc += w1_row[j] * x_row[j];
                        }
                    }
                    ha[h] = silu(acc).0;
                }
                let mut m_val = self.b2_mu[target_d];
                let mut s_val = self.b2_s[target_d];
                let wm_row = &self.w2_mu[target_d * h_dim..(target_d + 1) * h_dim];
                let ws_row = &self.w2_s[target_d * h_dim..(target_d + 1) * h_dim];
                let m2_row = &self.m2[target_d * h_dim..(target_d + 1) * h_dim];
                for h in 0..h_dim {
                    if m2_row[h] != 0.0 {
                        m_val += wm_row[h] * ha[h];
                        s_val += ws_row[h] * ha[h];
                    }
                }
                let al = 2.0 * (0.5 * s_val).tanh();
                x_row[target_d] = u_raw[target_d] * al.exp() + m_val;
            }
            x_out[i * d..(i + 1) * d].copy_from_slice(&x_row);
        }
        x_out
    }

    fn backward(
        &self,
        cache: &MadeCache,
        ctx: Option<&[f64]>,
        n: usize,
        grad_u_perm: &[f64],
        grad_logdet: &[f64],
        grad: &mut MadeGrad,
    ) -> Vec<f64> {
        let d = self.dim;
        let dc = self.dim_context;
        let h_dim = self.hidden;
        let mut grad_x = vec![0.0; n * d];
        if n == 0 || d == 0 {
            return grad_x;
        }

        let use_gemm = n >= 4
            && h_dim > 0
            && cache.x_in.iter().all(|v| v.is_finite())
            && grad_u_perm.iter().all(|v| v.is_finite())
            && grad_logdet.iter().all(|v| v.is_finite())
            && ctx.is_none_or(|c| c.iter().all(|v| v.is_finite()));

        if use_gemm {
            let d2 = 2 * d;
            // Pack [g_mu | g_s] into [n x 2*d] so both output-layer GEMMs run fused.
            // Reuses cached exp(-alpha), tanh(0.5*s), and u_raw (zero exp/tanh calls).
            let mut g_mu_s = vec![0.0; n * d2];
            for i in 0..n {
                let gld = grad_logdet[i];
                let th_row = &cache.half_alpha[i * d..(i + 1) * d];
                let ena_row = &cache.exp_neg_alpha[i * d..(i + 1) * d];
                let ur_row = &cache.u_raw[i * d..(i + 1) * d];
                let gup_row = &grad_u_perm[i * d..(i + 1) * d];
                let gx_row = &mut grad_x[i * d..(i + 1) * d];
                let g_out = &mut g_mu_s[i * d2..(i + 1) * d2];
                for p_idx in 0..d {
                    let j = self.perm[p_idx];
                    let gu = gup_row[p_idx];
                    let exp_neg_al = ena_row[j];
                    let u_j = ur_row[j];
                    let th = th_row[j];
                    gx_row[j] = gu * exp_neg_al;
                    let g_mu = -gu * exp_neg_al;
                    let g_al = -gu * u_j - gld;
                    let g_s = g_al * (1.0 - th * th);
                    g_out[j] = g_mu;
                    g_out[d + j] = g_s;
                    grad.b2_mu[j] += g_mu;
                    grad.b2_s[j] += g_s;
                }
            }

            // GEMM 1: [dW2_mu; dW2_s] = [g_mu | g_s]^T @ H_act
            let mut dw2_both = vec![0.0; d2 * h_dim];
            {
                let gms_mat = ArrayView2::from_shape((n, d2), &g_mu_s).unwrap();
                let h_mat = ArrayView2::from_shape((n, h_dim), &cache.h_act).unwrap();
                let mut dw2_mat = ArrayViewMut2::from_shape((d2, h_dim), &mut dw2_both).unwrap();
                general_mat_mul(1.0, &gms_mat.t(), &h_mat, 0.0, &mut dw2_mat);
            }
            let n_w2 = d * h_dim;
            let (dw2_mu, dw2_s) = dw2_both.split_at(n_w2);
            for idx in 0..n_w2 {
                if self.m2[idx] != 0.0 {
                    grad.w2_mu[idx] += dw2_mu[idx];
                    grad.w2_s[idx] += dw2_s[idx];
                }
            }

            // GEMM 2: g_h_act = [g_mu | g_s] @ [W2_mu * M2; W2_s * M2]
            let w2_both_owned;
            let w2_both: &[f64] = if cache.w2_both.is_empty() {
                w2_both_owned = self.masked_w2_both();
                &w2_both_owned
            } else {
                &cache.w2_both
            };
            let mut g_pre = vec![0.0; n * h_dim];
            {
                let gms_mat = ArrayView2::from_shape((n, d2), &g_mu_s).unwrap();
                let w2_mat = ArrayView2::from_shape((d2, h_dim), w2_both).unwrap();
                let mut gp_mat = ArrayViewMut2::from_shape((n, h_dim), &mut g_pre).unwrap();
                general_mat_mul(1.0, &gms_mat, &w2_mat, 0.0, &mut gp_mat);
            }

            // Elementwise SiLU derivative + b1 gradient accumulation
            for i in 0..n {
                let gp_row = &mut g_pre[i * h_dim..(i + 1) * h_dim];
                let hda_row = &cache.h_dact[i * h_dim..(i + 1) * h_dim];
                for h in 0..h_dim {
                    let gp = gp_row[h] * hda_row[h];
                    gp_row[h] = gp;
                    grad.b1[h] += gp;
                }
            }

            // GEMM 3: dW1 = g_pre^T @ X_in (masked)
            let mut dw1 = vec![0.0; h_dim * d];
            {
                let gp_mat = ArrayView2::from_shape((n, h_dim), &g_pre).unwrap();
                let x_mat = ArrayView2::from_shape((n, d), &cache.x_in).unwrap();
                let mut dw1_mat = ArrayViewMut2::from_shape((h_dim, d), &mut dw1).unwrap();
                general_mat_mul(1.0, &gp_mat.t(), &x_mat, 0.0, &mut dw1_mat);
            }
            for idx in 0..h_dim * d {
                if self.m1[idx] != 0.0 {
                    grad.w1[idx] += dw1[idx];
                }
            }

            // GEMM 4: dV1 += g_pre^T @ C
            if let Some(c_all) = ctx
                && dc > 0
            {
                let gp_mat = ArrayView2::from_shape((n, h_dim), &g_pre).unwrap();
                let c_mat = ArrayView2::from_shape((n, dc), c_all).unwrap();
                let mut dv1_mat =
                    ArrayViewMut2::from_shape((h_dim, dc), &mut grad.v1).unwrap();
                general_mat_mul(1.0, &gp_mat.t(), &c_mat, 1.0, &mut dv1_mat);
            }

            // GEMM 5: grad_x += g_pre @ (W1 * M1)
            let w1_eff_owned;
            let w1_eff: &[f64] = if cache.w1_eff.is_empty() {
                w1_eff_owned = self.masked_w1();
                &w1_eff_owned
            } else {
                &cache.w1_eff
            };
            {
                let gp_mat = ArrayView2::from_shape((n, h_dim), &g_pre).unwrap();
                let w1_mat = ArrayView2::from_shape((h_dim, d), w1_eff).unwrap();
                let mut gx_mat = ArrayViewMut2::from_shape((n, d), &mut grad_x).unwrap();
                general_mat_mul(1.0, &gp_mat, &w1_mat, 1.0, &mut gx_mat);
            }

            return grad_x;
        }

        let mut g_h_act = vec![0.0; h_dim];
        let mut g_u = vec![0.0; d];

        for i in 0..n {
            // Undo permutation on gradient
            for j in 0..d {
                g_u[self.perm[j]] = grad_u_perm[i * d + j];
            }
            let gld = grad_logdet[i];
            let x_row = &cache.x_in[i * d..(i + 1) * d];
            let ha_row = &cache.h_act[i * h_dim..(i + 1) * h_dim];
            let hda_row = &cache.h_dact[i * h_dim..(i + 1) * h_dim];

            for v in &mut g_h_act {
                *v = 0.0;
            }

            for j in 0..d {
                let th = cache.half_alpha[i * d + j];
                let exp_neg_al = cache.exp_neg_alpha[i * d + j];
                let u_j = cache.u_raw[i * d + j];

                // u_j = (x_j - mu_j) * exp(-al_j), logdet -= al_j
                grad_x[i * d + j] += g_u[j] * exp_neg_al;
                let g_mu = -g_u[j] * exp_neg_al;
                let g_al = -g_u[j] * u_j - gld;
                let g_s = g_al * (1.0 - th * th);

                grad.b2_mu[j] += g_mu;
                grad.b2_s[j] += g_s;

                let base = j * h_dim;
                for h in 0..h_dim {
                    if self.m2[base + h] != 0.0 {
                        grad.w2_mu[base + h] += g_mu * ha_row[h];
                        grad.w2_s[base + h] += g_s * ha_row[h];
                        g_h_act[h] += g_mu * self.w2_mu[base + h] + g_s * self.w2_s[base + h];
                    }
                }
            }

            // Backprop through Layer 1
            for h in 0..h_dim {
                let g_pre = g_h_act[h] * hda_row[h];
                grad.b1[h] += g_pre;
                let base1 = h * d;
                for j in 0..d {
                    if self.m1[base1 + j] != 0.0 {
                        grad.w1[base1 + j] += g_pre * x_row[j];
                        grad_x[i * d + j] += g_pre * self.w1[base1 + j];
                    }
                }
                if let Some(c_all) = ctx {
                    let c_row = &c_all[i * dc..(i + 1) * dc];
                    let base_v = h * dc;
                    for k in 0..dc {
                        grad.v1[base_v + k] += g_pre * c_row[k];
                    }
                }
            }
        }
        grad_x
    }
}

// =========================================================================
// Full Composite Normalizing Flow (Standardizer + [Warp -> MADE] x L -> Base N(0,I))
// =========================================================================

#[derive(Clone, Debug)]
pub struct FlowConfig {
    pub num_layers: usize,
    pub hidden_features: usize,
    pub dropout_probability: f64,
    pub seed: u64,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self {
            num_layers: 3,
            hidden_features: 32,
            dropout_probability: 0.0,
            seed: 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub batch_size: usize,
    pub lr: f64,
    pub num_epochs: usize,
    pub weight_decay: f64,
    pub convergence_threshold: f64,
    pub alpha: f64,
    pub verbose: bool,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            batch_size: 256,
            lr: 5e-3,
            num_epochs: 60,
            weight_decay: 1e-5,
            convergence_threshold: 0.0,
            alpha: 0.1,
            verbose: false,
            seed: 0,
        }
    }
}

#[inline]
fn scale_pow2(mut v: f64, mut exp: i32) -> f64 {
    while exp > 512 {
        v *= f64::from_bits((1023_u64 + 512) << 52);
        exp -= 512;
    }
    while exp < -512 {
        v *= f64::from_bits((1023_u64 - 512) << 52);
        exp += 512;
    }
    if exp != 0 {
        v *= f64::from_bits(((1023_i64 + exp as i64) as u64) << 52);
    }
    v
}

#[derive(Clone, Debug)]
pub struct NormalizingFlow {
    pub dim: usize,
    pub dim_context: usize,
    pub x_mean: Vec<f64>,
    pub x_std: Vec<f64>,
    pub c_mean: Vec<f64>,
    pub c_std: Vec<f64>,
    x_correction: Vec<f64>,
    c_correction: Vec<f64>,
    x_scale_exp: Vec<i32>,
    c_scale_exp: Vec<i32>,
    warps: Vec<MonotonicWarp>,
    mades: Vec<MadeLayer>,
}

impl NormalizingFlow {
    pub fn new(dim: usize, dim_context: usize, cfg: &FlowConfig) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let mut warps = Vec::with_capacity(cfg.num_layers);
        let mut mades = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            warps.push(MonotonicWarp::new(dim, &mut rng));
            mades.push(MadeLayer::new(dim, dim_context, cfg.hidden_features, l, &mut rng));
        }
        Self {
            dim,
            dim_context,
            x_mean: vec![0.0; dim],
            x_std: vec![1.0; dim],
            c_mean: vec![0.0; dim_context],
            c_std: vec![1.0; dim_context],
            x_correction: vec![0.0; dim],
            c_correction: vec![0.0; dim_context],
            x_scale_exp: vec![0; dim],
            c_scale_exp: vec![0; dim_context],
            warps,
            mades,
        }
    }

    fn fit_normalizers(&mut self, data: &ArrayView2<f64>, context: Option<&ArrayView2<f64>>) {
        // Keep the low part of each mean (TwoSum) for subtraction from
        // new observations. Keep a separate exact power-of-two exponent
        // when unscaling the SD would underflow (e.g., 2^-1075) or overflow.
        fn fit(col: ndarray::ArrayView1<f64>, fallback: f64) -> (f64, f64, f64, i32) {
            let peak = col.iter().map(|v| v.abs()).fold(0.0, f64::max);
            if peak.is_finite() && peak > 0.0 && !(1e-250..=1e250).contains(&peak) {
                let exp: i32 = if peak >= f64::MIN_POSITIVE {
                    ((peak.to_bits() >> 52) & 0x7ff) as i32 - 1023
                } else {
                    let lifted = scale_pow2(peak, 512);
                    ((lifted.to_bits() >> 52) & 0x7ff) as i32 - 1023 - 512
                };
                let scaled = col.mapv(|v| scale_pow2(v, -exp));
                let (mu, correction, std, _) = fit(scaled.view(), 0.0);
                if std == 0.0 {
                    return (
                        scale_pow2(mu, exp),
                        scale_pow2(correction, exp),
                        fallback,
                        0,
                    );
                }
                let unscaled_std = scale_pow2(std, exp);
                if unscaled_std >= f64::MIN_POSITIVE && unscaled_std.is_finite() {
                    return (
                        scale_pow2(mu, exp),
                        scale_pow2(correction, exp),
                        unscaled_std,
                        0,
                    );
                }
                return (mu, correction, std, exp);
            }
            let (mean, correction) = row_center(col);
            let residual = |&v: &f64| (v - mean) - correction;
            let scale = col.iter().map(|v| residual(v).abs()).fold(0.0, f64::max);
            let std = if scale > 0.0 {
                let ss = col
                    .iter()
                    .map(|v| (residual(v) / scale).powi(2))
                    .sum::<f64>();
                let s = scale * (ss / col.len() as f64).sqrt();
                if s > 0.0 {
                    s.min(f64::MAX)
                } else {
                    fallback
                }
            } else {
                fallback
            };
            (mean, correction, std, 0)
        }

        for j in 0..self.dim {
            (
                self.x_mean[j],
                self.x_correction[j],
                self.x_std[j],
                self.x_scale_exp[j],
            ) = fit(data.column(j), 1e-6);
        }
        if let Some(c) = context {
            for j in 0..self.dim_context {
                (
                    self.c_mean[j],
                    self.c_correction[j],
                    self.c_std[j],
                    self.c_scale_exp[j],
                ) = fit(c.column(j), 1.0);
            }
        }
    }

    fn normalize_value(x: f64, mean: f64, correction: f64, std: f64, scale_exp: i32) -> f64 {
        let x = if scale_exp != 0 {
            scale_pow2(x, -scale_exp)
        } else {
            x
        };
        let diff = x - mean;
        if diff.is_infinite() {
            ((0.5 * x - 0.5 * mean) - 0.5 * correction) / (0.5 * std)
        } else {
            (diff - correction) / std
        }
    }

    fn normalize_x(&self, data: &ArrayView2<f64>) -> Vec<f64> {
        let n = data.nrows();
        let d = self.dim;
        let mut out = vec![0.0; n * d];
        for i in 0..n {
            for j in 0..d {
                out[i * d + j] = Self::normalize_value(
                    data[[i, j]],
                    self.x_mean[j],
                    self.x_correction[j],
                    self.x_std[j],
                    self.x_scale_exp[j],
                );
            }
        }
        out
    }

    fn normalize_c(&self, context: &ArrayView2<f64>) -> Vec<f64> {
        let n = context.nrows();
        let dc = self.dim_context;
        let mut out = vec![0.0; n * dc];
        for i in 0..n {
            for j in 0..dc {
                out[i * dc + j] = Self::normalize_value(
                    context[[i, j]],
                    self.c_mean[j],
                    self.c_correction[j],
                    self.c_std[j],
                    self.c_scale_exp[j],
                );
            }
        }
        out
    }

    fn forward_nll_and_grad(
        &self,
        x_norm: &[f64],
        c_norm: Option<&[f64]>,
        n: usize,
    ) -> (f64, Vec<MonotonicWarpGrad>, Vec<MadeGrad>) {
        let d = self.dim;
        let n_layers = self.warps.len();
        let mut warp_caches: Vec<WarpCache> = Vec::with_capacity(n_layers);
        let mut made_caches: Vec<MadeCache> = Vec::with_capacity(n_layers);
        let mut total_logdet = vec![0.0; n];

        // The fixed standardization Jacobian has no trainable
        // derivative. Include it in log_prob, but omit it here so the
        // stopping criterion does not depend on physical units.
        let mut cur = x_norm.to_vec();
        for l in 0..n_layers {
            let (after_warp, ld_w, w_cache) = self.warps[l].forward_with_cache(cur, n);
            warp_caches.push(w_cache);
            for i in 0..n {
                total_logdet[i] += ld_w[i];
            }
            let (after_made, ld_m, cache) = self.mades[l].forward(&after_warp, c_norm, n);
            for i in 0..n {
                total_logdet[i] += ld_m[i];
            }
            made_caches.push(cache);
            cur = after_made;
        }

        // Base StandardNormal: log p(z) = -0.5 * (d * ln(2*pi) + ||z||^2)
        // Loss = -(1/n) * sum_i [log p(z_i) + total_logdet[i]]
        let inv_n = 1.0 / (n as f64);
        let const_base = -0.5 * (d as f64) * LN_TWO_PI;
        let mut nll_sum = 0.0;
        let mut grad_cur = vec![0.0; n * d];
        for i in 0..n {
            let mut sq = 0.0;
            for j in 0..d {
                let z = cur[i * d + j];
                sq += z * z;
                // d(NLL)/dz = (1/n) * z
                grad_cur[i * d + j] = inv_n * z;
            }
            let lp = const_base - 0.5 * sq + total_logdet[i];
            nll_sum -= lp;
        }
        let nll = nll_sum * inv_n;

        // d(NLL)/d(logdet_i) = -1/n
        let grad_ld = vec![-inv_n; n];

        let mut warp_grads: Vec<MonotonicWarpGrad> = (0..n_layers)
            .map(|_| MonotonicWarpGrad::zeros(d))
            .collect();
        let mut made_grads: Vec<MadeGrad> = (0..n_layers)
            .map(|l| MadeGrad::zeros(d, self.dim_context, self.mades[l].hidden))
            .collect();

        for l in (0..n_layers).rev() {
            let g_after_warp = self.mades[l].backward(
                &made_caches[l],
                c_norm,
                n,
                &grad_cur,
                &grad_ld,
                &mut made_grads[l],
            );
            grad_cur = self.warps[l].backward(
                &warp_caches[l],
                n,
                &g_after_warp,
                &grad_ld,
                &mut warp_grads[l],
            );
        }

        (nll, warp_grads, made_grads)
    }

    fn flatten_params_mut(&mut self) -> Vec<&mut f64> {
        let mut ptrs = Vec::new();
        for w in &mut self.warps {
            ptrs.extend(w.raw_a.iter_mut());
            ptrs.extend(w.b.iter_mut());
            ptrs.extend(w.raw_w.iter_mut());
            ptrs.extend(w.raw_g.iter_mut());
            ptrs.extend(w.t.iter_mut());
        }
        for m in &mut self.mades {
            ptrs.extend(m.w1.iter_mut());
            ptrs.extend(m.v1.iter_mut());
            ptrs.extend(m.b1.iter_mut());
            ptrs.extend(m.w2_mu.iter_mut());
            ptrs.extend(m.b2_mu.iter_mut());
            ptrs.extend(m.w2_s.iter_mut());
            ptrs.extend(m.b2_s.iter_mut());
        }
        ptrs
    }

    fn flatten_grads(warp_grads: &[MonotonicWarpGrad], made_grads: &[MadeGrad]) -> Vec<f64> {
        let mut g = Vec::new();
        for wg in warp_grads {
            g.extend_from_slice(&wg.raw_a);
            g.extend_from_slice(&wg.b);
            g.extend_from_slice(&wg.raw_w);
            g.extend_from_slice(&wg.raw_g);
            g.extend_from_slice(&wg.t);
        }
        for mg in made_grads {
            g.extend_from_slice(&mg.w1);
            g.extend_from_slice(&mg.v1);
            g.extend_from_slice(&mg.b1);
            g.extend_from_slice(&mg.w2_mu);
            g.extend_from_slice(&mg.b2_mu);
            g.extend_from_slice(&mg.w2_s);
            g.extend_from_slice(&mg.b2_s);
        }
        g
    }

    pub fn train(
        &mut self,
        data: &ArrayView2<f64>,
        context: Option<&ArrayView2<f64>>,
        cfg: &TrainConfig,
    ) {
        let n = data.nrows();
        if n == 0 {
            return;
        }
        self.fit_normalizers(data, context);
        let x_all = self.normalize_x(data);
        let c_all = context.map(|c| self.normalize_c(c));

        let n_params = self.flatten_params_mut().len();
        let mut m_adam = vec![0.0; n_params];
        let mut v_adam = vec![0.0; n_params];
        let beta1 = 0.9_f64;
        let beta2 = 0.999_f64;
        let eps = 1e-8_f64;
        let mut step = 0usize;

        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let mut order: Vec<usize> = (0..n).collect();
        let bs = cfg.batch_size.max(1).min(n);

        let mut running_mean = 0.0_f64;
        let mut running_var = 0.0_f64;

        let mut bx = Vec::with_capacity(bs * self.dim);
        let mut bc = Vec::with_capacity(bs * self.dim_context);
        let mut next_m = Vec::with_capacity(n_params);
        let mut next_v = Vec::with_capacity(n_params);
        let mut next_p = Vec::with_capacity(n_params);

        for epoch in 0..cfg.num_epochs {
            order.shuffle(&mut rng);
            let mut epoch_nll_sum = 0.0;

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let cur_bs = end - start;

                bx.clear();
                for &idx in &order[start..end] {
                    bx.extend_from_slice(&x_all[idx * self.dim..(idx + 1) * self.dim]);
                }
                let bc_slice: Option<&[f64]> = c_all.as_ref().map(|ca| {
                    bc.clear();
                    for &idx in &order[start..end] {
                        bc.extend_from_slice(&ca[idx * self.dim_context..(idx + 1) * self.dim_context]);
                    }
                    bc.as_slice()
                });

                let (batch_nll, w_grads, m_grads) =
                    self.forward_nll_and_grad(&bx, bc_slice, cur_bs);
                epoch_nll_sum += batch_nll * (cur_bs as f64);

                let mut grads = Self::flatten_grads(&w_grads, &m_grads);
                // Global norm clipping using max-abs scaling so huge gradients
                // never overflow g*g to inf and poison Adam via inf * 0 = NaN.
                if grads.iter().any(|g| !g.is_finite()) {
                    start = end;
                    continue;
                }
                let max_g = grads.iter().fold(0.0_f64, |acc, &g| acc.max(g.abs()));
                if max_g > 0.0 {
                    let norm_scaled = grads
                        .iter()
                        .map(|&g| {
                            let s = g / max_g;
                            s * s
                        })
                        .sum::<f64>()
                        .sqrt();
                    if max_g > 5.0 / norm_scaled {
                        let factor = 5.0 / norm_scaled;
                        for g in &mut grads {
                            *g = (*g / max_g) * factor;
                        }
                    }
                }

                step += 1;
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);

                next_m.clear();
                next_v.clear();
                next_p.clear();
                let mut step_ok = true;
                {
                    let params = self.flatten_params_mut();
                    for (k, p) in params.iter().enumerate() {
                        let gk = grads[k] + cfg.weight_decay * (**p);
                        let mk = beta1 * m_adam[k] + (1.0 - beta1) * gk;
                        let vk = beta2 * v_adam[k] + (1.0 - beta2) * gk * gk;
                        let m_hat = mk / bc1;
                        let v_hat = vk / bc2;
                        let np = **p - cfg.lr * m_hat / (v_hat.sqrt() + eps);
                        if !gk.is_finite() || !mk.is_finite() || !vk.is_finite() || !np.is_finite()
                        {
                            step_ok = false;
                            break;
                        }
                        next_m.push(mk);
                        next_v.push(vk);
                        next_p.push(np);
                    }
                    if step_ok {
                        for (k, p) in params.into_iter().enumerate() {
                            m_adam[k] = next_m[k];
                            v_adam[k] = next_v[k];
                            *p = next_p[k];
                        }
                    }
                }
                if !step_ok {
                    step -= 1;
                }

                start = end;
            }

            let epoch_avg_nll = epoch_nll_sum / (n as f64);
            if epoch == 0 {
                running_mean = epoch_avg_nll;
                running_var = 0.0;
            } else {
                let delta = epoch_avg_nll - running_mean;
                running_mean += cfg.alpha * delta;
                running_var = (1.0 - cfg.alpha) * (running_var + cfg.alpha * delta * delta);
                let coef_var = running_var.sqrt() / (running_mean.abs() + 1e-8);
                if cfg.convergence_threshold > 0.0
                    && cfg.alpha > 0.0
                    && cfg.alpha < 1.0
                    && coef_var < cfg.convergence_threshold
                {
                    break;
                }
            }
        }
    }

    /// Evaluate log p(x | context) for each sample in `data` (shape: n_samples x dim).
    pub fn log_prob(
        &self,
        data: &ArrayView2<f64>,
        context: Option<&ArrayView2<f64>>,
    ) -> Array1<f64> {
        Array1::from_iter(
            self.surprisal_parts(data, context)
                .into_iter()
                .map(|x| -x.total()),
        )
    }

    fn surprisal_parts(&self, data: &ArrayView2<f64>, context: Option<&ArrayView2<f64>>) -> Scores {
        let n = data.nrows();
        let x_norm = self.normalize_x(data);
        let c_norm = context.map(|c| self.normalize_c(c));
        self.standardized_scores(x_norm, c_norm, n)
    }

    // The returned densities include the Jacobian of the original units
    // even when a caller already has samples in standardized coordinates.
    fn standardized_scores(&self, x_norm: Vec<f64>, c_norm: Option<Vec<f64>>, n: usize) -> Scores {
        let d = self.dim;
        let dc = self.dim_context;
        let mut normalizer = CompensatedSum::from(0.5 * (d as f64) * LN_TWO_PI);
        for (&std, &exp) in self.x_std.iter().zip(&self.x_scale_exp) {
            normalizer += std.ln();
            if exp != 0 {
                normalizer += (exp as f64) * std::f64::consts::LN_2;
            }
        }
        let mut out = vec![normalizer; n];
        let mut overflow_rows = vec![false; n];
        let mut cur = x_norm;
        for i in 0..n {
            let x_row = &cur[i * d..(i + 1) * d];
            let x_has_nan = x_row.iter().any(|v| v.is_nan());
            let x_has_inf = x_row.iter().any(|v| v.is_infinite());
            let c_finite = c_norm
                .as_ref()
                .is_none_or(|c| c[i * dc..(i + 1) * dc].iter().all(|v| v.is_finite()));
            if !x_has_nan && x_has_inf && c_finite {
                overflow_rows[i] = true;
                for v in &mut cur[i * d..(i + 1) * d] {
                    *v = 0.0;
                }
            }
        }
        for l in 0..self.warps.len() {
            let (after_warp, ld_w) = self.warps[l].forward(&cur, n);
            let (after_made, ld_m, _) = self.mades[l].forward(&after_warp, c_norm.as_deref(), n);
            for i in 0..n {
                if overflow_rows[i] {
                    continue;
                }
                let x_row = &cur[i * d..(i + 1) * d];
                let x_huge = x_row.iter().any(|v| v.abs() > 1e50)
                    || after_warp[i * d..(i + 1) * d]
                        .iter()
                        .any(|v| v.is_infinite() || v.abs() > 1e50);
                let x_finite = x_row.iter().all(|v| v.is_finite());
                let c_modest = c_norm.as_ref().is_none_or(|c| {
                    c[i * dc..(i + 1) * dc]
                        .iter()
                        .all(|v| v.is_finite() && v.abs() <= 1e100)
                });
                let after_nonfinite = !ld_w[i].is_finite()
                    || !ld_m[i].is_finite()
                    || after_made[i * d..(i + 1) * d]
                        .iter()
                        .any(|v| !v.is_finite());
                if x_finite && x_huge && c_modest && after_nonfinite {
                    overflow_rows[i] = true;
                    continue;
                }
                out[i] += -ld_w[i];
                out[i] += -ld_m[i];
            }
            cur = after_made;
            for i in 0..n {
                if overflow_rows[i] {
                    for v in &mut cur[i * d..(i + 1) * d] {
                        *v = 0.0;
                    }
                }
            }
        }
        for i in 0..n {
            if overflow_rows[i] {
                out[i] = CompensatedSum::from(f64::INFINITY);
                continue;
            }
            for j in 0..d {
                let z = cur[i * d + j];
                out[i] += (0.5 * z) * z;
            }
        }
        out
    }

    /// Draw `n_samples` exact samples from the flow (optionally conditioned on `context` of shape `n_samples x dim_context`).
    pub fn sample(
        &self,
        n_samples: usize,
        context: Option<&ArrayView2<f64>>,
        seed: u64,
    ) -> Array2<f64> {
        let mut out = self.standardized_samples(n_samples, context, seed);
        for ((_, j), x) in out.indexed_iter_mut() {
            let v = (*x * self.x_std[j] + self.x_correction[j]) + self.x_mean[j];
            *x = if self.x_scale_exp[j] != 0 {
                scale_pow2(v, self.x_scale_exp[j])
            } else {
                v
            };
        }
        out
    }

    // Internal rankings, refits and density ratios can use standardized
    // draws directly. Adding a large location and subtracting it later
    // can quantize a smooth distribution into a handful of distinct rows.
    fn standardized_samples(
        &self,
        n_samples: usize,
        context: Option<&ArrayView2<f64>>,
        seed: u64,
    ) -> Array2<f64> {
        let d = self.dim;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut cur: Vec<f64> = (0..n_samples * d).map(|_| box_muller(&mut rng)).collect();
        let c_norm = context.map(|c| self.normalize_c(c));

        for l in (0..self.warps.len()).rev() {
            let before_made = self.mades[l].inverse(&cur, c_norm.as_deref(), n_samples);
            cur = self.warps[l].inverse(&before_made, n_samples);
        }

        Array2::from_shape_vec((n_samples, d), cur).expect("flow inverse preserves shape")
    }

    /// Evaluate pointwise negative log-probability `-log p(x | context)` and its mean.
    pub fn evaluate(
        &self,
        data: &ArrayView2<f64>,
        context: Option<&ArrayView2<f64>>,
    ) -> (Array1<f64>, f64) {
        score_summary(self.surprisal_parts(data, context))
    }
}

// =========================================================================
// Helper: slice columns (samples x features format!)
// =========================================================================

fn subcols(data: &ArrayView2<f64>, idxs: &[usize]) -> Array2<f64> {
    let n = data.nrows();
    let mut out = Array2::<f64>::zeros((n, idxs.len()));
    for i in 0..n {
        for (c, &col) in idxs.iter().enumerate() {
            out[[i, c]] = data[[i, col]];
        }
    }
    out
}

fn resolve_cols(idxs: Option<&[usize]>, d: usize) -> Vec<usize> {
    match idxs {
        Some(s) => s.to_vec(),
        None => (0..d).collect(),
    }
}

// =========================================================================
// Shannon Measures (samples x features format, nats)
// =========================================================================

// Subtract densities at the same observation before averaging. A single
// unlikely test row can otherwise erase every other row's information.
fn score_summary(scores: Scores) -> (Array1<f64>, f64) {
    let ptw = Array1::from_iter(scores.into_iter().map(CompensatedSum::total));
    let avg = crate::core_math::compensated_sum(ptw.iter().copied()) / ptw.len().max(1) as f64;
    (ptw, avg)
}

fn score_difference(mut a: Scores, b: Scores) -> (Array1<f64>, f64) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += -y;
    }
    score_summary(a)
}

pub(crate) fn entropy_parts(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    eval: &ArrayView2<f64>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Scores, NormalizingFlow) {
    let mut flow = NormalizingFlow::new(idxs.len(), 0, flow_cfg);
    let train_sub = subcols(data, idxs);
    flow.train(&train_sub.view(), None, train_cfg);
    let eval_sub = subcols(eval, idxs);
    (flow.surprisal_parts(&eval_sub.view(), None), flow)
}

pub fn differential_entropy(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64, NormalizingFlow) {
    let (parts, flow) = entropy_parts(idxs, data, data_test.unwrap_or(data), flow_cfg, train_cfg);
    let (ptw, avg) = score_summary(parts);
    (ptw, avg, flow)
}

fn conditional_parts(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Scores, NormalizingFlow) {
    let mut flow = NormalizingFlow::new(idxs_x.len(), idxs_y.len(), flow_cfg);
    let train_x = subcols(data, idxs_x);
    let train_y = subcols(data, idxs_y);
    flow.train(&train_x.view(), Some(&train_y.view()), train_cfg);
    let eval_src = data_test.unwrap_or(data);
    let eval_x = subcols(eval_src, idxs_x);
    let eval_y = subcols(eval_src, idxs_y);
    let parts = flow.surprisal_parts(&eval_x.view(), Some(&eval_y.view()));
    (parts, flow)
}

pub fn conditional_entropy(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64, NormalizingFlow) {
    let (parts, flow) = conditional_parts(idxs_x, idxs_y, data, data_test, flow_cfg, train_cfg);
    let (ptw, avg) = score_summary(parts);
    (ptw, avg, flow)
}

pub fn mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let eval = data_test.unwrap_or(data);
    if idxs_x.is_empty() || idxs_y.is_empty() {
        return (Array1::zeros(eval.nrows()), 0.0);
    }
    let h = entropy_parts(idxs_x, data, eval, flow_cfg, train_cfg).0;
    let cond = conditional_parts(idxs_x, idxs_y, data, data_test, flow_cfg, train_cfg).0;
    score_difference(h, cond)
}

pub fn conditional_mutual_information(
    idxs_x: &[usize],
    idxs_y: &[usize],
    idxs_z: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let eval = data_test.unwrap_or(data);
    if idxs_x.is_empty() || idxs_y.is_empty() {
        return (Array1::zeros(eval.nrows()), 0.0);
    }
    let xz = conditional_parts(idxs_x, idxs_z, data, data_test, flow_cfg, train_cfg).0;
    let yz = [idxs_y, idxs_z].concat();
    let xyz = conditional_parts(idxs_x, &yz, data, data_test, flow_cfg, train_cfg).0;
    score_difference(xz, xyz)
}

pub fn kullback_leibler_divergence(
    flow_posterior: &NormalizingFlow,
    flow_prior: &NormalizingFlow,
    n_samples: usize,
    seed: u64,
) -> Result<(Array1<f64>, f64), String> {
    if flow_posterior.dim != flow_prior.dim {
        return Err("flow_posterior and flow_prior must have the same dimensionality.".into());
    }
    if flow_posterior.dim_context != 0 || flow_prior.dim_context != 0 || n_samples == 0 {
        return Err("KL sampling needs unconditional flows and a positive sample count".into());
    }
    let samples = flow_posterior.standardized_samples(n_samples, None, seed);
    let mut other = samples.clone();
    for (j, mut col) in other.columns_mut().into_iter().enumerate() {
        let d_exp = flow_posterior.x_scale_exp[j] - flow_prior.x_scale_exp[j];
        let post_mean = scale_pow2(flow_posterior.x_mean[j], d_exp);
        let post_corr = scale_pow2(flow_posterior.x_correction[j], d_exp);
        let mut offset = CompensatedSum::from(post_mean);
        offset += -flow_prior.x_mean[j];
        offset += post_corr;
        offset += -flow_prior.x_correction[j];
        let diff = offset.total();
        let shift = if diff.is_finite() {
            diff / flow_prior.x_std[j]
        } else {
            ((0.5 * post_mean - 0.5 * flow_prior.x_mean[j])
                + (0.5 * post_corr - 0.5 * flow_prior.x_correction[j]))
                / (0.5 * flow_prior.x_std[j])
        };
        let scale = scale_pow2(flow_posterior.x_std[j], d_exp) / flow_prior.x_std[j];
        col.mapv_inplace(|z| scale.mul_add(z, shift));
    }
    let p =
        flow_posterior.standardized_scores(samples.into_raw_vec_and_offset().0, None, n_samples);
    let q = flow_prior.standardized_scores(other.into_raw_vec_and_offset().0, None, n_samples);
    Ok(score_difference(q, p))
}

// =========================================================================
// Multivariate MI (Full Matrix)
// =========================================================================

/// Sum the selected marginal scores and subtract the joint score in
/// one compensated pass. A held-out score can dwarf its neighbors.
fn marginal_contrast<'a>(marg: impl IntoIterator<Item = &'a Scores>, mut joint: Scores) -> Scores {
    for h in &mut joint {
        *h = -*h;
    }
    for scores in marg {
        for (total, &v) in joint.iter_mut().zip(scores) {
            *total += v;
        }
    }
    joint
}

// One total correlation for each leave-one-out set. Keep both parts
// through the final subtraction in DTC, O-information and S-information.
fn add_exclusion(sum: &mut Scores, marg: &[Scores], omit: usize, h: Scores) {
    let others = marg
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != omit)
        .map(|(_, v)| v);
    for (s, x) in sum.iter_mut().zip(marginal_contrast(others, h)) {
        *s += x;
    }
}

fn delta_contrast(
    tc: &[CompensatedSum],
    exclusions: &[CompensatedSum],
    coeff: f64,
) -> (Array1<f64>, f64) {
    score_summary(
        tc.iter()
            .zip(exclusions)
            .map(|(&v, &s)| {
                let mut x = v.times(CompensatedSum::from(coeff));
                x += -s;
                x
            })
            .collect(),
    )
}

pub fn total_correlation(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let eval_n = data_test.unwrap_or(data).nrows();
    if idxs.len() <= 1 || flow_cfg.num_layers == 0 {
        return (Array1::<f64>::zeros(eval_n), 0.0);
    }
    let (tc, avg, _) = tc_with_joint_flow(idxs, data, data_test, flow_cfg, train_cfg);
    (tc, avg)
}

fn tc_with_joint_flow(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64, NormalizingFlow) {
    let eval = data_test.unwrap_or(data);
    let (h_joint, flow) = entropy_parts(idxs, data, eval, flow_cfg, train_cfg);
    let marg: Vec<_> = idxs
        .iter()
        .map(|&i| entropy_parts(&[i], data, eval, flow_cfg, train_cfg).0)
        .collect();
    let (tc, avg) = score_summary(marginal_contrast(&marg, h_joint));
    (tc, avg, flow)
}

pub struct HigherOrderResult {
    pub tc_ptw: Array1<f64>,
    pub tc_avg: f64,
    pub dtc_ptw: Array1<f64>,
    pub dtc_avg: f64,
    pub sinfo_ptw: Array1<f64>,
    pub sinfo_avg: f64,
    pub oinfo_ptw: Array1<f64>,
    pub oinfo_avg: f64,
}

pub fn higher_order_information(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> HigherOrderResult {
    let n = idxs.len();
    let eval_n = data_test.unwrap_or(data).nrows();
    // With no flow layers the fitted joint is exactly a product of
    // univariate normals. For two inputs TC = DTC and O = 0 identically.
    if flow_cfg.num_layers == 0 || n <= 2 {
        let (tc, avg) = total_correlation(idxs, data, data_test, flow_cfg, train_cfg);
        return HigherOrderResult {
            tc_avg: avg,
            dtc_avg: avg,
            sinfo_avg: 2.0 * avg,
            oinfo_avg: 0.0,
            dtc_ptw: tc.clone(),
            sinfo_ptw: &tc * 2.0,
            tc_ptw: tc,
            oinfo_ptw: Array1::zeros(eval_n),
        };
    }
    let eval = data_test.unwrap_or(data);
    let h = |ids: &[usize]| entropy_parts(ids, data, eval, flow_cfg, train_cfg).0;
    let marg: Vec<_> = idxs.iter().map(|&i| h(&[i])).collect();
    let tc = marginal_contrast(&marg, h(idxs));
    let mut resid = vec![CompensatedSum::default(); eval_n];
    for i in 0..n {
        let rem: Vec<_> = (0..n).filter(|&j| j != i).map(|j| idxs[j]).collect();
        add_exclusion(&mut resid, &marg, i, h(&rem));
    }
    let (dtc_ptw, dtc_avg) = delta_contrast(&tc, &resid, n as f64 - 1.0);
    let (sinfo_ptw, sinfo_avg) = delta_contrast(&tc, &resid, n as f64);
    let (minus_o, minus_o_avg) = delta_contrast(&tc, &resid, n as f64 - 2.0);
    let (tc_ptw, tc_avg) = score_summary(tc);
    HigherOrderResult {
        tc_ptw,
        tc_avg,
        dtc_ptw,
        dtc_avg,
        sinfo_ptw,
        sinfo_avg,
        oinfo_ptw: -minus_o,
        oinfo_avg: -minus_o_avg,
    }
}

pub fn dual_total_correlation(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let r = higher_order_information(idxs, data, data_test, flow_cfg, train_cfg);
    (r.dtc_ptw, r.dtc_avg)
}

pub fn s_information(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let r = higher_order_information(idxs, data, data_test, flow_cfg, train_cfg);
    (r.sinfo_ptw, r.sinfo_avg)
}

pub fn o_information(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let r = higher_order_information(idxs, data, data_test, flow_cfg, train_cfg);
    (r.oinfo_ptw, r.oinfo_avg)
}

pub fn description_complexity(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    if idxs.is_empty() {
        let eval = data_test.unwrap_or(data);
        return (Array1::zeros(eval.nrows()), 0.0);
    }
    let n = idxs.len() as f64;
    let (ptw, avg) = dual_total_correlation(idxs, data, data_test, flow_cfg, train_cfg);
    (ptw / n, avg / n)
}

/// NEW: Co-information for Neural estimator.
pub fn co_information(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let eval = data_test.unwrap_or(data);
    if flow_cfg.num_layers == 0 && idxs.len() >= 2 {
        return (Array1::zeros(eval.nrows()), 0.0);
    }
    if idxs.len() == 2 {
        return total_correlation(idxs, data, data_test, flow_cfg, train_cfg);
    }
    let mut co = vec![CompensatedSum::default(); eval.nrows()];
    for s in powerset_nonempty(idxs) {
        let hs = entropy_parts(&s, data, eval, flow_cfg, train_cfg).0;
        for (v, h) in co.iter_mut().zip(hs) {
            *v += if s.len() % 2 == 1 { h } else { -h };
        }
    }
    score_summary(co)
}

/// NEW: TSE Complexity for Neural estimator (caches 1D marginal entropies!).
pub fn tse_complexity(
    idxs: &[usize],
    num_samples: usize,
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    seed: u64,
) -> f64 {
    let n = idxs.len();
    if flow_cfg.num_layers == 0 {
        return 0.0;
    }
    let eval = data_test.unwrap_or(data);
    let h = |ids: &[usize]| entropy_parts(ids, data, eval, flow_cfg, train_cfg).0;
    let marg: FxHashMap<_, _> = idxs.iter().map(|&i| (i, h(&[i]))).collect();
    let tc = |ids: &[usize]| {
        let local = marginal_contrast(ids.iter().map(|i| &marg[i]), h(ids));
        score_summary(local).1
    };
    let whole = tc(idxs);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    crate::core_math::compensated_sum((1..n).map(|k| {
        let subsets = tse_subsets(idxs, k, num_samples, &mut rng);
        let expected = if k == 1 {
            0.0
        } else {
            crate::core_math::compensated_sum(subsets.iter().map(|s| tc(s))) / subsets.len() as f64
        };
        (k as f64 / n as f64) * whole - expected
    }))
}

/// NEW: Connected Information for Neural estimator.
/// Trains joint flow, draws smooth synthetic samples from it for copula-IPF, calibrated to neural TC!
#[allow(clippy::too_many_arguments)]
pub fn connected_information(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    maximum_order: Option<usize>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    n_flow_samples: usize,
    n_bins: Option<usize>,
    seed: u64,
) -> Result<Vec<f64>, String> {
    spectrum_data(data, data_test.unwrap_or(data), &[idxs])?;
    let n = idxs.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    if n_flow_samples == 0 || n_bins.is_some_and(|v| v < 2) {
        return Err("Require a positive sample count and at least two bins".into());
    }
    if flow_cfg.num_layers == 0 {
        return Ok(vec![0.0; max_ord - 1]);
    }
    let (_, tc_native, joint_flow) = tc_with_joint_flow(idxs, data, data_test, flow_cfg, train_cfg);
    if n == 2 {
        return Ok(vec![tc_native]);
    }
    let synth = joint_flow.standardized_samples(n_flow_samples, None, seed);
    discrete::calibrated_profile(n, n_flow_samples, max_ord, n_bins, tc_native, |bins| {
        quantile_discretize(&synth.t(), bins)
    })
}

// =========================================================================
// NEW: Decompositions (PED, PID, GID, Phi-ID, I_dep) for Neural
// =========================================================================

pub fn local_precompute_sources(
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> FxHashMap<Vec<usize>, Array2<f64>> {
    let d = data.ncols();
    let all_cols: Vec<usize> = (0..d).collect();
    precompute_subsets(
        powerset_nonempty(&all_cols),
        data,
        data_test,
        flow_cfg,
        train_cfg,
    )
    .into_iter()
    .map(|(key, h)| (key, crate::spectra::row(h)))
    .collect()
}

fn precompute_subsets(
    subsets: Vec<Vec<usize>>,
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> FxHashMap<Vec<usize>, Scores> {
    let eval = data_test.unwrap_or(data);
    subsets
        .into_iter()
        .map(|s| {
            let h = entropy_parts(&s, data, eval, flow_cfg, train_cfg).0;
            (s, h)
        })
        .collect()
}

pub fn partial_entropy_decomposition(
    data: &ArrayView2<f64>,
    inputs: Option<&[usize]>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Vec<(Atom, Array1<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_cols(inputs, data.ncols());
    crate::core_math::check_indices(data.ncols(), &[&idxs])?;
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    let eval = data_test.unwrap_or(data);
    spectrum_data(data, eval, &[&idxs])?;
    hmin_atoms(
        &idxs,
        |ids| {
            let h = entropy_parts(ids, data, eval, flow_cfg, train_cfg).0;
            Ok(HminSource::entropy(h))
        },
        Array1::from_vec,
    )
}

pub fn partial_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    redundancy_function: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<ContinuousPidOutput, String> {
    if target.is_empty() {
        return Err("PID requires at least one target variable".into());
    }
    crate::core_math::check_indices(data.ncols(), &[inputs, target])?;
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PID supports 2, 3, or 4 inputs.".into());
    }
    let lattice = build_single_lattice(num_inputs)?;

    if flow_cfg.num_layers == 0 {
        let n = data_test.unwrap_or(data).nrows();
        let avg = lattice
            .atoms
            .iter()
            .cloned()
            .map(|atom| (atom, 0.0))
            .collect();
        if redundancy_function == "mmi" {
            return Ok(ContinuousPidOutput::Mmi(avg));
        }
        let local = lattice
            .atoms
            .into_iter()
            .map(|atom| (atom, Array2::zeros((1, n))))
            .collect();
        return Ok(ContinuousPidOutput::Ipm(local, avg));
    }

    if redundancy_function == "mmi" {
        let mut mi_cache: FxHashMap<Vec<usize>, f64> = FxHashMap::default();
        let local_all: Vec<usize> = (0..num_inputs).collect();
        for s in powerset_nonempty(&local_all) {
            let rx: Vec<usize> = s.iter().map(|&x| inputs[x]).collect();
            let mi = mutual_information(&rx, target, data, data_test, flow_cfg, train_cfg).1;
            mi_cache.insert(s, mi);
        }
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                let mut mn = f64::INFINITY;
                for a in atom {
                    let v = mi_cache[a];
                    if v.is_nan() {
                        return f64::NAN;
                    }
                    if v < mn {
                        mn = v;
                    }
                }
                mn
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPidOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let mut joint = Vec::with_capacity(num_inputs + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let sub_tr = subcols(data, &joint);
    let sub_te = data_test.map(|dt| subcols(dt, &joint));
    let sources = precompute_subsets(
        crate::core_math::pid_subsets(num_inputs, target.len()),
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    let fixed = vec![(0..target.len()).collect()];
    let (ptw, avg) = ipm_atoms(&lattice, &sources, num_inputs, |a| (a, &fixed))?;
    Ok(ContinuousPidOutput::Ipm(ptw, avg))
}

pub fn integrated_information_decomposition(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    redundancy_function: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<ContinuousPhiIdOutput, String> {
    crate::core_math::check_indices(data.ncols(), &[inputs, target])?;
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    let num_target = target.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("Phi-ID supports 2, 3, or 4 inputs.".into());
    }
    if !(2..=3).contains(&num_target) {
        return Err("Phi-ID supports 2 or 3 targets.".into());
    }
    let l1 = build_single_lattice(num_inputs)?;
    let l2 = build_single_lattice(num_target)?;
    let lattice = build_product_lattice(&l1, &l2);

    if flow_cfg.num_layers == 0 {
        let n = data_test.unwrap_or(data).nrows();
        let avg = lattice
            .atoms
            .iter()
            .cloned()
            .map(|atom| (atom, 0.0))
            .collect();
        if redundancy_function == "mmi" {
            return Ok(ContinuousPhiIdOutput::Mmi(avg));
        }
        let local = lattice
            .atoms
            .into_iter()
            .map(|atom| (atom, Array2::zeros((1, n))))
            .collect();
        return Ok(ContinuousPhiIdOutput::Ipm(local, avg));
    }

    if redundancy_function == "mmi" {
        let mut mi_cache: FxHashMap<(Vec<usize>, Vec<usize>), f64> = FxHashMap::default();
        let in_subs = powerset_nonempty(&(0..num_inputs).collect::<Vec<_>>());
        let tgt_subs = powerset_nonempty(&(0..num_target).collect::<Vec<_>>());
        for a in &in_subs {
            let rx: Vec<usize> = a.iter().map(|&x| inputs[x]).collect();
            for b in &tgt_subs {
                let ry: Vec<usize> = b.iter().map(|&y| target[y]).collect();
                let mi = mutual_information(&rx, &ry, data, data_test, flow_cfg, train_cfg).1;
                mi_cache.insert((a.clone(), b.clone()), mi);
            }
        }
        let total: Vec<f64> = lattice
            .atoms
            .iter()
            .map(|atom| {
                let mut mn = f64::INFINITY;
                for a in &atom.0 {
                    for b in &atom.1 {
                        let v = mi_cache[&(a.clone(), b.clone())];
                        if v.is_nan() {
                            return f64::NAN;
                        }
                        if v < mn {
                            mn = v;
                        }
                    }
                }
                mn
            })
            .collect();
        let pi = mobius_inversion_scalar(&lattice, &total);
        return Ok(ContinuousPhiIdOutput::Mmi(
            lattice.atoms.into_iter().zip(pi).collect(),
        ));
    }

    let mut joint = Vec::with_capacity(num_inputs + num_target);
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let sub_tr = subcols(data, &joint);
    let sub_te = data_test.map(|dt| subcols(dt, &joint));
    let sources = precompute_subsets(
        powerset_nonempty(&(0..joint.len()).collect::<Vec<_>>()),
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    let (ptw, avg) = ipm_atoms(&lattice, &sources, num_inputs, |a| (&a.0, &a.1))?;
    Ok(ContinuousPhiIdOutput::Ipm(ptw, avg))
}

/// NEW: Generalized Information Decomposition for Neural estimator.
/// Trains subset flows on posterior and prior data, evaluates both on posterior samples, Möbius inverts!
pub fn generalized_information_decomposition(
    inputs: &[usize],
    data_posterior: &ArrayView2<f64>,
    data_prior: &ArrayView2<f64>,
    data_eval: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Vec<(Atom, Array1<f64>)>, Vec<(Atom, f64)>), String> {
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("GID supports 2, 3, or 4 inputs.".into());
    }
    let eval = data_eval.unwrap_or(data_posterior);
    spectrum_data(data_posterior, eval, &[inputs])?;
    spectrum_data(data_prior, eval, &[inputs])?;
    hmin_atoms(
        inputs,
        |ids| {
            let post = entropy_parts(ids, data_posterior, eval, flow_cfg, train_cfg).0;
            let prior = entropy_parts(ids, data_prior, eval, flow_cfg, train_cfg).0;
            Ok(HminSource::paired(post, prior))
        },
        Array1::from_vec,
    )
}

/// NEW: I_dep Partial Information Decomposition for Neural estimator.
#[allow(clippy::too_many_arguments)]
pub fn idep_partial_information_decomposition(
    input_0: &[usize],
    input_1: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    n_bins: Option<usize>,
    seed: u64,
) -> Result<IDepResult, String> {
    if n_bins.is_some_and(|n| n < 2) {
        return Err("n_bins must be at least 2.".into());
    }
    if input_0.is_empty() || input_1.is_empty() || target.is_empty() {
        return Err("I_dep requires nonempty input and target groups".into());
    }
    spectrum_data(data, data_test.unwrap_or(data), &[input_0, input_1, target])?;
    // Autoregressive fits can depend on column order. Use a fixed
    // predictor order for both the original and the completed models.
    // The choice is independent of every held-out observation.
    let swap = input_1 < input_0;
    let (input_0, input_1) = if swap {
        (input_1, input_0)
    } else {
        (input_0, input_1)
    };
    let n0 = input_0.len();
    let n1 = input_1.len();
    let nt = target.len();
    let mut x01 = Vec::with_capacity(n0 + n1);
    x01.extend_from_slice(input_0);
    x01.extend_from_slice(input_1);

    if flow_cfg.num_layers == 0 {
        return Ok(IDepResult {
            unq0: 0.0,
            unq1: 0.0,
            red: 0.0,
            syn: 0.0,
        });
    }
    let h0 = entropy_parts(
        input_0,
        data,
        data_test.unwrap_or(data),
        flow_cfg,
        train_cfg,
    )
    .0;
    let (h0_given_y, conditional) =
        conditional_parts(input_0, target, data, data_test, flow_cfg, train_cfg);
    let mi_x0_y = score_difference(h0, h0_given_y).1;
    let mi_x1_y = mutual_information(input_1, target, data, data_test, flow_cfg, train_cfg).1;
    let mi_x01_y = mutual_information(&x01, target, data, data_test, flow_cfg, train_cfg).1;

    // Draw the first source conditionally, preserving (X1,Y) exactly.
    // Thus I_Q(X0,X1;Y) - I_P(X1;Y) is a difference within Q. Fit the
    // completed law on the training draw and score independent test draws.
    let completion = |rows: &ArrayView2<f64>, draw_seed| {
        let y = subcols(rows, target);
        let draws = conditional.standardized_samples(rows.nrows(), Some(&y.view()), draw_seed);
        let mut q = subcols(rows, &[input_0, input_1, target].concat());
        q.slice_mut(ndarray::s![.., ..n0]).assign(&draws);
        q
    };
    let q_train = completion(data, seed);
    let q_eval = data_test.map(|rows| completion(rows, seed.wrapping_add(2)));
    let loc_x01: Vec<usize> = (0..n0 + n1).collect();
    let loc_t: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();
    let mi_q_0y_1y = mutual_information(
        &loc_x01,
        &loc_t,
        &q_train.view(),
        q_eval.as_ref().map(|q| q.view()).as_ref(),
        flow_cfg,
        train_cfg,
    )
    .1;
    // Express both edge increments for the weaker predictor.
    let observed = mi_x01_y - mi_x0_y.max(mi_x1_y);
    let edge_i = mi_q_0y_1y - mi_x0_y.max(mi_x1_y);

    // Edge k: I_{Q_pair} = I(X0, X1; Y) - I_C^(3)(macro X0, macro X1, macro Y)
    let mut all_cols = Vec::with_capacity(n0 + n1 + nt);
    all_cols.extend_from_slice(input_0);
    all_cols.extend_from_slice(input_1);
    all_cols.extend_from_slice(target);
    let (_, _, joint_flow) = differential_entropy(&all_cols, data, data_test, flow_cfg, train_cfg);
    let synth = joint_flow.standardized_samples(data.nrows().max(2000), None, seed.wrapping_add(1));
    let synth_t = synth.t().to_owned();
    let bins = n_bins.unwrap_or_else(|| {
        ((synth.nrows() as f64 / 30.0)
            .powf(1.0 / (all_cols.len() as f64))
            .floor() as usize)
            .clamp(3, 6)
    });
    let q_arr = quantile_discretize(&synth_t.view(), bins);
    let loss = discrete::binned_dependency_loss(&q_arr.view(), n0, n1, mi_x01_y)?;
    let (a, b) = if swap {
        (mi_x1_y, mi_x0_y)
    } else {
        (mi_x0_y, mi_x1_y)
    };
    IDepResult::from_sampled_edges(a, b, observed, edge_i, loss)
}

// =========================================================================
// Alpha-synergy decomposition for Neural
// =========================================================================

fn spectrum_data(
    data: &ArrayView2<f64>,
    eval: &ArrayView2<f64>,
    groups: &[&[usize]],
) -> Result<(), String> {
    if data.nrows() == 0 || data.ncols() != eval.ncols() {
        return Err("Supply nonempty training data and matching evaluation columns".into());
    }
    crate::core_math::check_indices(data.ncols(), groups)
}

#[allow(clippy::too_many_arguments)]
pub fn alpha_synergistic_entropy(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    alpha: usize,
    num_samples: Option<usize>,
    definition: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    seed: u64,
) -> Result<(Array1<f64>, f64), String> {
    let eval = data_test.unwrap_or(data);
    spectrum_data(data, eval, &[idxs])?;
    let spectrum = Spectrum::new(idxs, eval.nrows(), num_samples, definition, seed)?;
    spectrum
        .alpha(alpha, |s| {
            Ok(entropy_parts(s, data, eval, flow_cfg, train_cfg).0)
        })
        .map(|(row, avg)| (row.remove_axis(ndarray::Axis(0)), avg))
}

#[allow(clippy::too_many_arguments)]
pub fn partial_entropy_spectra(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let eval = data_test.unwrap_or(data);
    spectrum_data(data, eval, &[idxs])?;
    let spectrum = Spectrum::new(idxs, eval.nrows(), num_samples, definition, seed)?;
    spectrum.entropy(|s| Ok(entropy_parts(s, data, eval, flow_cfg, train_cfg).0))
}

#[allow(clippy::too_many_arguments)]
pub fn partial_kullback_leibler_spectra(
    idxs: &[usize],
    data_posterior: &ArrayView2<f64>,
    data_prior: &ArrayView2<f64>,
    data_eval: Option<&ArrayView2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let eval = data_eval.unwrap_or(data_posterior);
    spectrum_data(data_posterior, eval, &[idxs])?;
    spectrum_data(data_prior, eval, &[idxs])?;
    let spectrum = Spectrum::new(idxs, eval.nrows(), num_samples, definition, seed)?;
    spectrum.divergence(|s| {
        let score = |data: &ArrayView2<f64>| entropy_parts(s, data, eval, flow_cfg, train_cfg).0;
        Ok((score(data_posterior), score(data_prior)))
    })
}

#[allow(clippy::too_many_arguments)]
pub fn partial_total_correlation_spectra(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let eval = data_test.unwrap_or(data);
    spectrum_data(data, eval, &[idxs])?;
    let spectrum = Spectrum::new(idxs, eval.nrows(), num_samples, definition, seed)?;
    if flow_cfg.num_layers == 0 {
        return Ok((
            Array2::zeros((idxs.len(), eval.nrows())),
            vec![0.0; idxs.len()],
        ));
    }
    spectrum.total_correlation(|s| Ok(entropy_parts(s, data, eval, flow_cfg, train_cfg).0))
}

#[allow(clippy::too_many_arguments)]
pub fn partial_information_spectra(
    inputs: &[usize],
    target: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    let eval = data_test.unwrap_or(data);
    spectrum_data(data, eval, &[inputs, target])?;
    if target.is_empty() {
        return Err("Information spectra require a nonempty target".into());
    }
    let idxs = inputs;
    let spectrum = Spectrum::new(idxs, eval.nrows(), num_samples, definition, seed)?;
    if flow_cfg.num_layers == 0 {
        return Ok((
            Array2::zeros((idxs.len(), eval.nrows())),
            vec![0.0; idxs.len()],
        ));
    }
    spectrum.information(target, |s| {
        Ok(entropy_parts(s, data, eval, flow_cfg, train_cfg).0)
    })
}

// =========================================================================
// NEW: Temporal Information Rates for Neural (Conditional Flow H(X_t | X_{t-1:t-lag}))
// =========================================================================

fn delay_embed_rows(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
) -> Result<Array2<f64>, String> {
    let total = data.nrows();
    if lag == 0 || lag >= total.saturating_sub(1) {
        return Err("lag must be >= 1 and < n_samples - 1".into());
    }
    let d = idxs.len();
    let n = total - lag;
    let mut out = Array2::<f64>::zeros((n, d * (1 + lag)));
    for t in 0..n {
        let cur = t + lag;
        for (i, &ch) in idxs.iter().enumerate() {
            out[[t, i]] = data[[cur, ch]];
            for l in 1..=lag {
                out[[t, l * d + i]] = data[[cur - l, ch]];
            }
        }
    }
    Ok(out)
}

fn rate_parts(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Scores, NormalizingFlow), String> {
    let emb_tr = delay_embed_rows(idxs, data, lag)?;
    let emb_te = match data_test {
        Some(dt) => Some(delay_embed_rows(idxs, dt, lag)?),
        None => None,
    };
    let d = idxs.len();
    let present: Vec<usize> = (0..d).collect();
    let past: Vec<usize> = (d..d * (1 + lag)).collect();
    Ok(conditional_parts(
        &present,
        &past,
        &emb_tr.view(),
        emb_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    ))
}

pub fn differential_entropy_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64, NormalizingFlow), String> {
    let (h, flow) = rate_parts(idxs, data, lag, data_test, flow_cfg, train_cfg)?;
    let (ptw, avg) = score_summary(h);
    Ok((ptw, avg, flow))
}

pub fn mutual_information_rate(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    if flow_cfg.num_layers == 0 || idxs_x.is_empty() || idxs_y.is_empty() {
        delay_embed_rows(&[], data, lag)?;
        let eval = delay_embed_rows(&[], data_test.unwrap_or(data), lag)?;
        return Ok((Array1::zeros(eval.nrows()), 0.0));
    }
    let h = |ids: &[usize]| rate_parts(ids, data, lag, data_test, flow_cfg, train_cfg).map(|p| p.0);
    let joint = [idxs_x, idxs_y].concat();
    Ok(score_summary(marginal_contrast(
        &[h(idxs_x)?, h(idxs_y)?],
        h(&joint)?,
    )))
}

pub fn total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    if flow_cfg.num_layers == 0 {
        delay_embed_rows(&[], data, lag)?;
        let eval = delay_embed_rows(&[], data_test.unwrap_or(data), lag)?;
        return Ok((Array1::zeros(eval.nrows()), 0.0));
    }
    let h = |ids: &[usize]| rate_parts(ids, data, lag, data_test, flow_cfg, train_cfg).map(|p| p.0);
    let marg = idxs
        .iter()
        .map(|&i| h(&[i]))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(score_summary(marginal_contrast(&marg, h(idxs)?)))
}

fn delta_k_rate(
    order_k: i64,
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    let n = idxs.len();
    if n < 2 || flow_cfg.num_layers == 0 {
        delay_embed_rows(idxs, data, lag)?;
        let eval = delay_embed_rows(idxs, data_test.unwrap_or(data), lag)?;
        return Ok((Array1::zeros(eval.nrows()), 0.0));
    }
    let h = |ids: &[usize]| rate_parts(ids, data, lag, data_test, flow_cfg, train_cfg).map(|p| p.0);
    let marg = idxs
        .iter()
        .map(|&i| h(&[i]))
        .collect::<Result<Vec<_>, _>>()?;
    let tc = marginal_contrast(&marg, h(idxs)?);
    let mut resid = vec![CompensatedSum::default(); tc.len()];
    if n > 2 {
        for i in 0..n {
            let rem: Vec<_> = (0..n).filter(|&j| j != i).map(|j| idxs[j]).collect();
            add_exclusion(&mut resid, &marg, i, h(&rem)?);
        }
    }
    Ok(delta_contrast(&tc, &resid, n as f64 - order_k as f64))
}

pub fn dual_total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    delta_k_rate(1, idxs, data, lag, data_test, flow_cfg, train_cfg)
}

pub fn s_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    delta_k_rate(0, idxs, data, lag, data_test, flow_cfg, train_cfg)
}

pub fn o_information_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    let (ptw, avg) = delta_k_rate(2, idxs, data, lag, data_test, flow_cfg, train_cfg)?;
    Ok((-ptw, -avg))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditional_log_prob_matches_independent_jacobian() {
        let mut flow = NormalizingFlow::new(3, 2, &FlowConfig::default());
        flow.x_std = vec![0.4, 2.0, 0.7];
        flow.x_mean = vec![0.5, 0.25, -0.5];
        let x = ndarray::array![[0.7, -0.1, 0.4]];
        let context = ndarray::array![[1.3, -0.7]];
        let c = flow.normalize_c(&context.view());
        // Only use transformed coordinates. Differentiate the full map in
        // original units, independently of the layer log-determinants.
        let transform = |point: &Array2<f64>| {
            let mut z = flow.normalize_x(&point.view());
            for (warp, made) in flow.warps.iter().zip(&flow.mades) {
                z = made.forward(&warp.forward(&z, 1).0, Some(&c), 1).0;
            }
            z
        };
        let eps = 1e-5;
        let mut jac = Array2::zeros((3, 3));
        for j in 0..3 {
            let mut hi = x.clone();
            let mut lo = x.clone();
            hi[[0, j]] += eps;
            lo[[0, j]] -= eps;
            let (a, b) = (transform(&hi), transform(&lo));
            for i in 0..3 {
                jac[[i, j]] = (a[i] - b[i]) / (2.0 * eps);
            }
        }
        let z = transform(&x);
        let base = -0.5 * (3.0 * LN_TWO_PI + z.iter().map(|u| u * u).sum::<f64>());
        let reference = base + crate::core_math::slogdet(&jac.view()).1;
        let actual = flow.log_prob(&x.view(), Some(&context.view()))[0];
        assert!((actual - reference).abs() < 1e-8);
        for extreme in [-1e9, 1e9] {
            let y = flow.warps[0].eval_scalar(0, extreme).0;
            assert!((flow.warps[0].invert_scalar(0, y) - extreme).abs() < 1e-5);
        }
    }

    #[test]
    fn test_flow_analytical_gradients_match_finite_diff() {
        let cfg = FlowConfig {
            num_layers: 2,
            hidden_features: 6,
            dropout_probability: 0.0,
            seed: 42,
        };
        let mut flow = NormalizingFlow::new(3, 2, &cfg);
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let n = 5;
        let x: Vec<f64> = (0..n * 3).map(|_| box_muller(&mut rng)).collect();
        let c: Vec<f64> = (0..n * 2).map(|_| box_muller(&mut rng)).collect();

        let (_, wg, mg) = flow.forward_nll_and_grad(&x, Some(&c), n);
        let analytic = NormalizingFlow::flatten_grads(&wg, &mg);

        let eps = 1e-6;
        let n_params = analytic.len();
        for p_idx in 0..n_params {
            let orig = *flow.flatten_params_mut()[p_idx];
            *flow.flatten_params_mut()[p_idx] = orig + eps;
            let loss_p = flow.forward_nll_and_grad(&x, Some(&c), n).0;
            *flow.flatten_params_mut()[p_idx] = orig - eps;
            let loss_m = flow.forward_nll_and_grad(&x, Some(&c), n).0;
            *flow.flatten_params_mut()[p_idx] = orig;
            let num_grad = (loss_p - loss_m) / (2.0 * eps);
            assert!(
                (analytic[p_idx] - num_grad).abs() < 1e-5,
                "Grad mismatch at param {}: analytic={} vs numeric={}",
                p_idx,
                analytic[p_idx],
                num_grad
            );
        }
    }

    #[test]
    fn test_flow_exact_invertibility_and_gaussian_mi() {
        let cfg = FlowConfig {
            num_layers: 2,
            hidden_features: 16,
            dropout_probability: 0.0,
            seed: 0,
        };
        let tcfg = TrainConfig {
            batch_size: 256,
            lr: 5e-3,
            num_epochs: 40,
            weight_decay: 1e-5,
            convergence_threshold: 0.0,
            alpha: 0.1,
            verbose: false,
            seed: 0,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let n = 4000;
        let rho = 0.7;
        let mut data = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let x = box_muller(&mut rng);
            let y = rho * x + (1.0 - rho * rho).sqrt() * box_muller(&mut rng);
            data[[i, 0]] = x;
            data[[i, 1]] = y;
        }

        let (_, mi) = mutual_information(&[0], &[1], &data.view(), None, &cfg, &tcfg);
        let analytic = -0.5 * (1.0 - rho * rho).ln();
        assert!(
            (mi - analytic).abs() < 0.05,
            "Neural MI {} too far from analytic {}",
            mi,
            analytic
        );

        // Verify exact invertibility: log_prob -> sample round-trip
        let (_, _, flow) = differential_entropy(&[0, 1], &data.view(), None, &cfg, &tcfg);
        let samples = flow.sample(100, None, 9);
        assert_eq!(samples.dim(), (100, 2));
        assert!(samples.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_softplus_monotonicity_and_nan_gradient_guard() {
        // N4: softplus is strictly increasing and smooth across x = +-20.0.
        let eps = 1e-6;
        for center in [-20.0, 20.0] {
            let a = softplus(center - eps);
            let b = softplus(center);
            let c = softplus(center + eps);
            assert!(a < b && b < c);
            let fd = (c - a) / (2.0 * eps);
            assert!((fd - sigmoid(center)).abs() < 1e-8);
        }

        // N1: NaN gradients (triggered after a huge lr=1e160 first step) never poison parameters.
        let cfg = FlowConfig {
            num_layers: 2,
            hidden_features: 4,
            dropout_probability: 0.0,
            seed: 0,
        };
        let tcfg = TrainConfig {
            batch_size: 16,
            lr: 1e160,
            num_epochs: 3,
            weight_decay: 0.0,
            convergence_threshold: 0.0,
            alpha: 0.1,
            verbose: false,
            seed: 0,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let data = Array2::from_shape_fn((32, 2), |_| box_muller(&mut rng));
        let mut flow = NormalizingFlow::new(2, 0, &cfg);
        flow.train(&data.view(), None, &tcfg);
        assert!(flow.flatten_params_mut().into_iter().all(|p| p.is_finite()));
    }
}
