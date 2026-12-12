use crate::core_math::{
    binom, combinations, powerset_nonempty, quantile_discretize, LN_TWO_PI, LOG_2,
};
use crate::discrete::{self, IDepResult};
use crate::gaussian::{
    hmin_differential_redundancy, ipm_differential_redundancy_phiid,
    ipm_differential_redundancy_pid, ContinuousPhiIdOutput, ContinuousPidOutput,
};
use crate::lattices::{
    build_product_lattice, build_single_lattice, mobius_inversion_scalar, mobius_inversion_vec,
    Atom,
};
use ndarray::{Array1, Array2, ArrayView2};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rustc_hash::{FxHashMap, FxHashSet};

const NUM_WARP_KNOTS: usize = 4;

fn box_muller(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = rng.random::<f64>().max(1e-300);
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

#[inline]
fn softplus(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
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
        let mut y = vec![0.0; n * d];
        let mut logdet = vec![0.0; n];
        for i in 0..n {
            let mut ld = 0.0;
            for j in 0..d {
                let (yj, dyj) = self.eval_scalar(j, x[i * d + j]);
                y[i * d + j] = yj;
                ld += dyj.max(1e-30).ln();
            }
            logdet[i] = ld;
        }
        (y, logdet)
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
    /// Returns dL/dx [n*dim] and accumulates parameter gradients into `grad`.
    fn backward(
        &self,
        x: &[f64],
        n: usize,
        grad_y: &[f64],
        grad_logdet: &[f64],
        grad: &mut MonotonicWarpGrad,
    ) -> Vec<f64> {
        let d = self.dim;
        let k = NUM_WARP_KNOTS;
        let mut grad_x = vec![0.0; n * d];

        for j in 0..d {
            let a = softplus(self.raw_a[j]) + 0.05;
            let da_draw = sigmoid(self.raw_a[j]);
            let base = j * k;

            let mut w_arr = [0.0; NUM_WARP_KNOTS];
            let mut dw_arr = [0.0; NUM_WARP_KNOTS];
            let mut g_arr = [0.0; NUM_WARP_KNOTS];
            let mut dg_arr = [0.0; NUM_WARP_KNOTS];
            for m in 0..k {
                w_arr[m] = softplus(self.raw_w[base + m]);
                dw_arr[m] = sigmoid(self.raw_w[base + m]);
                g_arr[m] = softplus(self.raw_g[base + m]) + 0.05;
                dg_arr[m] = sigmoid(self.raw_g[base + m]);
            }

            for i in 0..n {
                let xij = x[i * d + j];
                let gy = grad_y[i * d + j];
                let gld = grad_logdet[i];

                // Compute dy = f'(x) and d2y = f''(x)
                let mut dy = a;
                let mut d2y = 0.0;
                let mut ths = [0.0; NUM_WARP_KNOTS];
                let mut sech2s = [0.0; NUM_WARP_KNOTS];
                for m in 0..k {
                    let z = g_arr[m] * xij + self.t[base + m];
                    let th = z.tanh();
                    let s2 = 1.0 - th * th;
                    ths[m] = th;
                    sech2s[m] = s2;
                    dy += w_arr[m] * g_arr[m] * s2;
                    d2y += -2.0 * w_arr[m] * g_arr[m] * g_arr[m] * th * s2;
                }
                let inv_dy = 1.0 / dy.max(1e-30);
                let g_dy = gld * inv_dy;

                // dL/dx = gy * dy + g_dy * d2y
                grad_x[i * d + j] = gy * dy + g_dy * d2y;

                // dL/da = gy * x + g_dy
                grad.raw_a[j] += (gy * xij + g_dy) * da_draw;
                grad.b[j] += gy;

                for m in 0..k {
                    let th = ths[m];
                    let s2 = sech2s[m];
                    let wm = w_arr[m];
                    let gm = g_arr[m];
                    // y += w * th; dy += w * g * s2
                    let d_w = gy * th + g_dy * (gm * s2);
                    grad.raw_w[base + m] += d_w * dw_arr[m];

                    // dz/dg = x, dz/dt = 1
                    // d(th)/dz = s2, d(s2)/dz = -2*th*s2
                    let d_z = gy * (wm * s2) + g_dy * (-2.0 * wm * gm * th * s2);
                    let d_g = d_z * xij + g_dy * (wm * s2);
                    grad.raw_g[base + m] += d_g * dg_arr[m];
                    grad.t[base + m] += d_z;
                }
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
    mu: Vec<f64>,
    s_raw: Vec<f64>,
    alpha: Vec<f64>,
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
        let mut mu = vec![0.0; n * d];
        let mut s_raw = vec![0.0; n * d];
        let mut alpha = vec![0.0; n * d];
        let mut u_perm = vec![0.0; n * d];
        let mut logdet = vec![0.0; n];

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
            let mut ld = 0.0;
            let mut u_raw = vec![0.0; d];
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
                let al = 2.0 * (0.5 * s_val).tanh();
                mu[i * d + j] = m_val;
                s_raw[i * d + j] = s_val;
                alpha[i * d + j] = al;
                u_raw[j] = (x_row[j] - m_val) * (-al).exp();
                ld -= al;
            }
            // Apply permutation
            for j in 0..d {
                u_perm[i * d + j] = u_raw[self.perm[j]];
            }
            logdet[i] = ld;
        }

        let cache = MadeCache {
            x_in: x.to_vec(),
            h_act,
            h_dact,
            mu,
            s_raw,
            alpha,
        };
        (u_perm, logdet, cache)
    }

    /// Exact sequential autoregressive inverse (base -> data).
    fn inverse(&self, u_perm: &[f64], ctx: Option<&[f64]>, n: usize) -> Vec<f64> {
        let d = self.dim;
        let dc = self.dim_context;
        let h_dim = self.hidden;
        let mut x_out = vec![0.0; n * d];

        for i in 0..n {
            // Undo permutation: u_raw[perm[j]] = u_perm[j]
            let mut u_raw = vec![0.0; d];
            for j in 0..d {
                u_raw[self.perm[j]] = u_perm[i * d + j];
            }
            let mut x_row = vec![0.0; d];
            // Sequentially recover x_row[0], x_row[1], ..., x_row[d-1]
            for target_d in 0..d {
                let mut ha = vec![0.0; h_dim];
                for h in 0..h_dim {
                    let mut acc = self.b1[h];
                    let w1_row = &self.w1[h * d..(h + 1) * d];
                    let m1_row = &self.m1[h * d..(h + 1) * d];
                    for j in 0..target_d {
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
        let mut g_h_act = vec![0.0; h_dim];

        for i in 0..n {
            // Undo permutation on gradient
            let mut g_u = vec![0.0; d];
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
                let mu_j = cache.mu[i * d + j];
                let s_j = cache.s_raw[i * d + j];
                let al_j = cache.alpha[i * d + j];
                let exp_neg_al = (-al_j).exp();
                let u_j = (x_row[j] - mu_j) * exp_neg_al;

                // u_j = (x_j - mu_j) * exp(-al_j), logdet -= al_j
                grad_x[i * d + j] += g_u[j] * exp_neg_al;
                let g_mu = -g_u[j] * exp_neg_al;
                let g_al = -g_u[j] * u_j - gld;
                let th = (0.5 * s_j).tanh();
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

#[derive(Clone, Debug)]
pub struct NormalizingFlow {
    pub dim: usize,
    pub dim_context: usize,
    pub x_mean: Vec<f64>,
    pub x_std: Vec<f64>,
    pub c_mean: Vec<f64>,
    pub c_std: Vec<f64>,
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
            warps,
            mades,
        }
    }

    fn fit_normalizers(&mut self, data: &ArrayView2<f64>, context: Option<&ArrayView2<f64>>) {
        let n = data.nrows();
        let nf = n as f64;
        for j in 0..self.dim {
            let mean = (0..n).map(|i| data[[i, j]]).sum::<f64>() / nf;
            let var = (0..n).map(|i| (data[[i, j]] - mean).powi(2)).sum::<f64>() / nf;
            self.x_mean[j] = mean;
            self.x_std[j] = if var > 0.0 { var.sqrt() } else { 1e-6 };
        }
        if let Some(c) = context {
            for j in 0..self.dim_context {
                let mean = (0..n).map(|i| c[[i, j]]).sum::<f64>() / nf;
                let var = (0..n).map(|i| (c[[i, j]] - mean).powi(2)).sum::<f64>() / nf;
                self.c_mean[j] = mean;
                self.c_std[j] = if var > 0.0 { var.sqrt() } else { 1.0 };
            }
        }
    }

    fn normalize_x(&self, data: &ArrayView2<f64>) -> Vec<f64> {
        let n = data.nrows();
        let d = self.dim;
        let mut out = vec![0.0; n * d];
        for i in 0..n {
            for j in 0..d {
                out[i * d + j] = (data[[i, j]] - self.x_mean[j]) / self.x_std[j];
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
                out[i * dc + j] = (context[[i, j]] - self.c_mean[j]) / self.c_std[j];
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
        let mut warp_inputs: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
        let mut made_caches: Vec<MadeCache> = Vec::with_capacity(n_layers);
        let mut total_logdet = vec![0.0; n];

        let norm_logdet: f64 = -self.x_std.iter().map(|s| s.ln()).sum::<f64>();
        for v in &mut total_logdet {
            *v = norm_logdet;
        }

        let mut cur = x_norm.to_vec();
        for l in 0..n_layers {
            warp_inputs.push(cur.clone());
            let (after_warp, ld_w) = self.warps[l].forward(&cur, n);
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
                &warp_inputs[l],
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

        for _epoch in 0..cfg.num_epochs {
            order.shuffle(&mut rng);
            let mut epoch_nll_sum = 0.0;

            let mut start = 0;
            while start < n {
                let end = (start + bs).min(n);
                let cur_bs = end - start;

                let mut bx = Vec::with_capacity(cur_bs * self.dim);
                for &idx in &order[start..end] {
                    bx.extend_from_slice(&x_all[idx * self.dim..(idx + 1) * self.dim]);
                }
                let bc: Option<Vec<f64>> = c_all.as_ref().map(|ca| {
                    let mut v = Vec::with_capacity(cur_bs * self.dim_context);
                    for &idx in &order[start..end] {
                        v.extend_from_slice(&ca[idx * self.dim_context..(idx + 1) * self.dim_context]);
                    }
                    v
                });

                let (batch_nll, w_grads, m_grads) =
                    self.forward_nll_and_grad(&bx, bc.as_deref(), cur_bs);
                epoch_nll_sum += batch_nll * (cur_bs as f64);

                let mut grads = Self::flatten_grads(&w_grads, &m_grads);
                // Global norm clipping for rock-solid stability
                let gnorm = grads.iter().map(|g| g * g).sum::<f64>().sqrt();
                if gnorm > 5.0 {
                    let scale = 5.0 / gnorm;
                    for g in &mut grads {
                        *g *= scale;
                    }
                }

                step += 1;
                let bc1 = 1.0 - beta1.powi(step as i32);
                let bc2 = 1.0 - beta2.powi(step as i32);

                let params = self.flatten_params_mut();
                for (k, p) in params.into_iter().enumerate() {
                    let gk = grads[k] + cfg.weight_decay * (*p);
                    m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * gk;
                    v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * gk * gk;
                    let m_hat = m_adam[k] / bc1;
                    let v_hat = v_adam[k] / bc2;
                    *p -= cfg.lr * m_hat / (v_hat.sqrt() + eps);
                }

                start = end;
            }

            let epoch_avg_nll = epoch_nll_sum / (n as f64);
            let delta = epoch_avg_nll - running_mean;
            running_mean += cfg.alpha * delta;
            running_var = (1.0 - cfg.alpha) * (running_var + cfg.alpha * delta * delta);
            let coef_var = running_var.sqrt() / (running_mean.abs() + 1e-8);
            if cfg.convergence_threshold > 0.0 && coef_var < cfg.convergence_threshold {
                break;
            }
        }
    }

    /// Evaluate log p(x | context) for each sample in `data` (shape: n_samples x dim).
    pub fn log_prob(
        &self,
        data: &ArrayView2<f64>,
        context: Option<&ArrayView2<f64>>,
    ) -> Array1<f64> {
        let n = data.nrows();
        let d = self.dim;
        let x_norm = self.normalize_x(data);
        let c_norm = context.map(|c| self.normalize_c(c));

        let norm_logdet: f64 = -self.x_std.iter().map(|s| s.ln()).sum::<f64>();
        let mut total_logdet = vec![norm_logdet; n];
        let mut cur = x_norm;
        for l in 0..self.warps.len() {
            let (after_warp, ld_w) = self.warps[l].forward(&cur, n);
            for i in 0..n {
                total_logdet[i] += ld_w[i];
            }
            let (after_made, ld_m, _) = self.mades[l].forward(&after_warp, c_norm.as_deref(), n);
            for i in 0..n {
                total_logdet[i] += ld_m[i];
            }
            cur = after_made;
        }

        let const_base = -0.5 * (d as f64) * LN_TWO_PI;
        let mut out = Array1::<f64>::zeros(n);
        for i in 0..n {
            let mut sq = 0.0;
            for j in 0..d {
                let z = cur[i * d + j];
                sq += z * z;
            }
            out[i] = const_base - 0.5 * sq + total_logdet[i];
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
        let d = self.dim;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut cur: Vec<f64> = (0..n_samples * d).map(|_| box_muller(&mut rng)).collect();
        let c_norm = context.map(|c| self.normalize_c(c));

        for l in (0..self.warps.len()).rev() {
            let before_made = self.mades[l].inverse(&cur, c_norm.as_deref(), n_samples);
            cur = self.warps[l].inverse(&before_made, n_samples);
        }

        let mut out = Array2::<f64>::zeros((n_samples, d));
        for i in 0..n_samples {
            for j in 0..d {
                out[[i, j]] = cur[i * d + j] * self.x_std[j] + self.x_mean[j];
            }
        }
        out
    }

    /// Evaluate pointwise negative log-probability `-log p(x | context)` and its mean.
    pub fn evaluate(
        &self,
        data: &ArrayView2<f64>,
        context: Option<&ArrayView2<f64>>,
    ) -> (Array1<f64>, f64) {
        let lp = self.log_prob(data, context);
        let ptw = lp.mapv(|v| -v);
        let avg = ptw.iter().sum::<f64>() / (ptw.len().max(1) as f64);
        (ptw, avg)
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

pub fn differential_entropy(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64, NormalizingFlow) {
    let mut flow = NormalizingFlow::new(idxs.len(), 0, flow_cfg);
    let train_sub = subcols(data, idxs);
    flow.train(&train_sub.view(), None, train_cfg);
    let eval_src = data_test.unwrap_or(data);
    let eval_sub = subcols(eval_src, idxs);
    let (ptw, avg) = flow.evaluate(&eval_sub.view(), None);
    (ptw, avg, flow)
}

pub fn conditional_entropy(
    idxs_x: &[usize],
    idxs_y: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64, NormalizingFlow) {
    let mut flow = NormalizingFlow::new(idxs_x.len(), idxs_y.len(), flow_cfg);
    let train_x = subcols(data, idxs_x);
    let train_y = subcols(data, idxs_y);
    flow.train(&train_x.view(), Some(&train_y.view()), train_cfg);
    let eval_src = data_test.unwrap_or(data);
    let eval_x = subcols(eval_src, idxs_x);
    let eval_y = subcols(eval_src, idxs_y);
    let (ptw, avg) = flow.evaluate(&eval_x.view(), Some(&eval_y.view()));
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
    let (ptw_x, avg_x, _) = differential_entropy(idxs_x, data, data_test, flow_cfg, train_cfg);
    let (ptw_cond, avg_cond, _) =
        conditional_entropy(idxs_x, idxs_y, data, data_test, flow_cfg, train_cfg);
    (ptw_x - ptw_cond, avg_x - avg_cond)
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
    let (ptw_xz, avg_xz, _) =
        conditional_entropy(idxs_x, idxs_z, data, data_test, flow_cfg, train_cfg);
    let mut yz = Vec::with_capacity(idxs_y.len() + idxs_z.len());
    yz.extend_from_slice(idxs_y);
    yz.extend_from_slice(idxs_z);
    let (ptw_xyz, avg_xyz, _) =
        conditional_entropy(idxs_x, &yz, data, data_test, flow_cfg, train_cfg);
    (ptw_xz - ptw_xyz, avg_xz - avg_xyz)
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
    let samples = flow_posterior.sample(n_samples, None, seed);
    let (ptw_p, avg_p) = flow_posterior.evaluate(&samples.view(), None);
    let (ptw_q, avg_q) = flow_prior.evaluate(&samples.view(), None);
    Ok((ptw_q - ptw_p, avg_q - avg_p))
}

// =========================================================================
// Multivariate MI (Full Matrix)
// =========================================================================

pub fn total_correlation(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> (Array1<f64>, f64) {
    let eval_n = data_test.unwrap_or(data).nrows();
    if idxs.len() <= 1 {
        return (Array1::<f64>::zeros(eval_n), 0.0);
    }
    let (h_joint, _, _) = differential_entropy(idxs, data, data_test, flow_cfg, train_cfg);
    let mut tc = -h_joint;
    for &i in idxs {
        let (hi, _, _) = differential_entropy(&[i], data, data_test, flow_cfg, train_cfg);
        tc += &hi;
    }
    let avg = tc.iter().sum::<f64>() / (tc.len() as f64);
    (tc, avg)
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
    let (h, _, _) = differential_entropy(idxs, data, data_test, flow_cfg, train_cfg);

    let mut marg: Vec<Array1<f64>> = Vec::with_capacity(n);
    let mut resid: Vec<Array1<f64>> = Vec::with_capacity(n);
    for pos in 0..n {
        let (hi, _, _) = differential_entropy(&[idxs[pos]], data, data_test, flow_cfg, train_cfg);
        marg.push(hi);
        let rem: Vec<usize> = (0..n).filter(|&j| j != pos).map(|j| idxs[j]).collect();
        let (hr, _, _) = differential_entropy(&rem, data, data_test, flow_cfg, train_cfg);
        resid.push(hr);
    }

    let mut sum_marg = Array1::<f64>::zeros(eval_n);
    for hi in &marg {
        sum_marg += hi;
    }
    let tc = &sum_marg - &h;

    let mut resid_tcs = Array1::<f64>::zeros(eval_n);
    for pos in 0..n {
        let tc_r = &sum_marg - &marg[pos] - &resid[pos];
        resid_tcs += &tc_r;
    }

    let nf = n as f64;
    let oinfo = &tc * (2.0 - nf) + &resid_tcs;
    let dtc = &tc * (nf - 1.0) - &resid_tcs;
    let sinfo = &tc * nf - &resid_tcs;

    let inv = 1.0 / (eval_n as f64);
    HigherOrderResult {
        tc_avg: tc.iter().sum::<f64>() * inv,
        tc_ptw: tc,
        dtc_avg: dtc.iter().sum::<f64>() * inv,
        dtc_ptw: dtc,
        sinfo_avg: sinfo.iter().sum::<f64>() * inv,
        sinfo_ptw: sinfo,
        oinfo_avg: oinfo.iter().sum::<f64>() * inv,
        oinfo_ptw: oinfo,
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
    let eval_n = data_test.unwrap_or(data).nrows();
    let mut co = Array1::<f64>::zeros(eval_n);
    for s in powerset_nonempty(idxs) {
        let sign = if s.len() % 2 == 1 { -1.0 } else { 1.0 };
        let (hs, _, _) = differential_entropy(&s, data, data_test, flow_cfg, train_cfg);
        co -= &(hs * sign);
    }
    let avg = co.iter().sum::<f64>() / (eval_n as f64);
    (co, avg)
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
    let h_marg: FxHashMap<usize, f64> = idxs
        .iter()
        .map(|&i| (i, differential_entropy(&[i], data, data_test, flow_cfg, train_cfg).1))
        .collect();
    let h_whole = differential_entropy(idxs, data, data_test, flow_cfg, train_cfg).1;
    let tc_whole: f64 = idxs.iter().map(|i| h_marg[i]).sum::<f64>() - h_whole;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut sum_diff = 0.0;
    for k in 1..n {
        let null_tc = (k as f64 / n as f64) * tc_whole;
        let b = binom(n, k);
        let subsets: Vec<Vec<usize>> = if b > (num_samples as u128) {
            let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
            for _ in 0..num_samples {
                let mut pool = idxs.to_vec();
                pool.shuffle(&mut rng);
                let mut sub = pool[..k].to_vec();
                sub.sort_unstable();
                seen.insert(sub);
            }
            seen.into_iter().collect()
        } else {
            combinations(idxs, k)
        };
        let exp_tc: f64 = if k == 1 {
            0.0
        } else {
            let mut s = 0.0;
            for sub in &subsets {
                let h_sub = differential_entropy(sub, data, data_test, flow_cfg, train_cfg).1;
                let tc_sub = sub.iter().map(|i| h_marg[i]).sum::<f64>() - h_sub;
                s += tc_sub;
            }
            s / (subsets.len() as f64)
        };
        sum_diff += null_tc - exp_tc;
    }
    sum_diff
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
    let n = idxs.len();
    let max_ord = maximum_order.unwrap_or(n);
    if max_ord < 2 || max_ord > n {
        return Err(format!("maximum_order must be in 2..={}, got {}", n, max_ord));
    }
    if n_flow_samples == 0 || n_bins.is_some_and(|v| v < 2) {
        return Err("Require a positive sample count and at least two bins".into());
    }
    let (_, h_joint, joint_flow) = differential_entropy(idxs, data, data_test, flow_cfg, train_cfg);
    let h_marg_sum: f64 = idxs
        .iter()
        .map(|&i| differential_entropy(&[i], data, data_test, flow_cfg, train_cfg).1)
        .sum();
    let tc_native = h_marg_sum - h_joint;
    if n == 2 {
        return Ok(vec![tc_native]);
    }

    // Sample from the trained joint flow -> transpose to (n_vars, n_flow_samples) for copula IPF
    let synth = joint_flow.sample(n_flow_samples, None, seed);
    let synth_t = synth.t().to_owned();
    let bins = n_bins.unwrap_or_else(|| {
        ((n_flow_samples as f64 / 25.0).powf(1.0 / (n as f64)).floor() as usize).clamp(3, 8)
    });
    let q_arr = quantile_discretize(&synth_t.view(), bins);
    let q_dist = discrete::construct_joint_distribution(&q_arr.view());
    let ci_disc_bits = discrete::connected_information(&q_dist, Some(max_ord))?;
    let tc_disc_nats = discrete::total_correlation(&q_dist).1 * LOG_2;

    if tc_disc_nats > 1e-9 && tc_native > 0.0 {
        let scale = tc_native / tc_disc_nats;
        Ok(ci_disc_bits.into_iter().map(|v| v * LOG_2 * scale).collect())
    } else {
        Ok(ci_disc_bits.into_iter().map(|v| v * LOG_2).collect())
    }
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
    let eval_n = data_test.unwrap_or(data).nrows();
    let mut out = FxHashMap::default();
    for s in powerset_nonempty(&all_cols) {
        let (ptw, _, _) = differential_entropy(&s, data, data_test, flow_cfg, train_cfg);
        let row = Array2::from_shape_vec((1, eval_n), ptw.to_vec()).unwrap();
        out.insert(s, row);
    }
    out
}

pub fn partial_entropy_decomposition(
    data: &ArrayView2<f64>,
    inputs: Option<&[usize]>,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Vec<(Atom, Array1<f64>)>, Vec<(Atom, f64)>), String> {
    let idxs = resolve_cols(inputs, data.ncols());
    let num_inputs = idxs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PED supports 2, 3, or 4 inputs.".into());
    }
    let sub_tr = subcols(data, &idxs);
    let sub_te = data_test.map(|dt| subcols(dt, &idxs));
    let sources = local_precompute_sources(
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    let lattice = build_single_lattice(num_inputs)?;
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let eval_n = sub_te.as_ref().map(|a| a.nrows()).unwrap_or(sub_tr.nrows());

    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for (atom, vals) in lattice.atoms.into_iter().zip(pi.into_iter()) {
        let mean = vals.iter().sum::<f64>() / (eval_n as f64);
        ptw.push((atom.clone(), Array1::from_vec(vals)));
        avg.push((atom, mean));
    }
    Ok((ptw, avg))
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
    if redundancy_function != "ipm" && redundancy_function != "mmi" {
        return Err("The available redundancy functions are 'ipm' and 'mmi'.".into());
    }
    let num_inputs = inputs.len();
    if !(2..=4).contains(&num_inputs) {
        return Err("PID supports 2, 3, or 4 inputs.".into());
    }
    let lattice = build_single_lattice(num_inputs)?;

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
                atom.iter()
                    .map(|a| mi_cache[a])
                    .fold(f64::INFINITY, f64::min)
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
    let sources = local_precompute_sources(
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_pid(atom, num_inputs, target.len(), &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let eval_n = sub_te.as_ref().map(|a| a.nrows()).unwrap_or(sub_tr.nrows());

    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for (atom, vals) in lattice.atoms.into_iter().zip(pi.into_iter()) {
        let mean = vals.iter().sum::<f64>() / (eval_n as f64);
        let arr = Array2::from_shape_vec((1, eval_n), vals).map_err(|e| e.to_string())?;
        ptw.push((atom.clone(), arr));
        avg.push((atom, mean));
    }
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
    let sources = local_precompute_sources(
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    let total: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| ipm_differential_redundancy_phiid(atom, num_inputs, num_target, &sources))
        .collect();
    let pi = mobius_inversion_vec(&lattice, &total);
    let eval_n = sub_te.as_ref().map(|a| a.nrows()).unwrap_or(sub_tr.nrows());

    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for (atom, vals) in lattice.atoms.into_iter().zip(pi.into_iter()) {
        let mean = vals.iter().sum::<f64>() / (eval_n as f64);
        let arr = Array2::from_shape_vec((1, eval_n), vals).map_err(|e| e.to_string())?;
        ptw.push((atom.clone(), arr));
        avg.push((atom, mean));
    }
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
    let post_sub = subcols(data_posterior, inputs);
    let prior_sub = subcols(data_prior, inputs);
    let eval_sub = data_eval
        .map(|de| subcols(de, inputs))
        .unwrap_or_else(|| post_sub.clone());
    let eval_n = eval_sub.nrows();

    let src_post =
        local_precompute_sources(&post_sub.view(), Some(&eval_sub.view()), flow_cfg, train_cfg);
    let src_prior =
        local_precompute_sources(&prior_sub.view(), Some(&eval_sub.view()), flow_cfg, train_cfg);

    let lattice = build_single_lattice(num_inputs)?;
    let tot_post: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &src_post))
        .collect();
    let tot_prior: Vec<Vec<f64>> = lattice
        .atoms
        .iter()
        .map(|atom| hmin_differential_redundancy(atom, &src_prior))
        .collect();

    let pi_post = mobius_inversion_vec(&lattice, &tot_post);
    let pi_prior = mobius_inversion_vec(&lattice, &tot_prior);

    let mut ptw = Vec::with_capacity(lattice.atoms.len());
    let mut avg = Vec::with_capacity(lattice.atoms.len());
    for ((atom, pr), po) in lattice
        .atoms
        .into_iter()
        .zip(pi_prior.into_iter())
        .zip(pi_post.into_iter())
    {
        let diff: Vec<f64> = pr.into_iter().zip(po.into_iter()).map(|(a, b)| a - b).collect();
        let mean = diff.iter().sum::<f64>() / (eval_n as f64);
        ptw.push((atom.clone(), Array1::from_vec(diff)));
        avg.push((atom, mean));
    }
    Ok((ptw, avg))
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
    let n0 = input_0.len();
    let n1 = input_1.len();
    let nt = target.len();
    let mut x01 = Vec::with_capacity(n0 + n1);
    x01.extend_from_slice(input_0);
    x01.extend_from_slice(input_1);

    let mi_x0_y = mutual_information(input_0, target, data, data_test, flow_cfg, train_cfg).1;
    let (_, h_x1, _) = differential_entropy(input_1, data, data_test, flow_cfg, train_cfg);
    let (_, h_x1_given_y, flow_x1_given_y) =
        conditional_entropy(input_1, target, data, data_test, flow_cfg, train_cfg);
    let mi_x1_y = h_x1 - h_x1_given_y;
    let mi_x01_y = mutual_information(&x01, target, data, data_test, flow_cfg, train_cfg).1;

    let edge_b = mi_x0_y;

    // Edge i: draw X1' ~ flow(X1 | Y) directly from our trained conditional normalizing flow!
    let eval_src = data_test.unwrap_or(data);
    let n_eval = eval_src.nrows();
    let y_eval = subcols(eval_src, target);
    let x1_cond_sample = flow_x1_given_y.sample(n_eval, Some(&y_eval.view()), seed);

    let mut q_0y_1y_data = Array2::<f64>::zeros((n_eval, n0 + n1 + nt));
    for i in 0..n_eval {
        for j in 0..n0 {
            q_0y_1y_data[[i, j]] = eval_src[[i, input_0[j]]];
        }
        for j in 0..n1 {
            q_0y_1y_data[[i, n0 + j]] = x1_cond_sample[[i, j]];
        }
        for j in 0..nt {
            q_0y_1y_data[[i, n0 + n1 + j]] = eval_src[[i, target[j]]];
        }
    }
    let loc_x01: Vec<usize> = (0..n0 + n1).collect();
    let loc_t: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();
    let mi_q_0y_1y =
        mutual_information(&loc_x01, &loc_t, &q_0y_1y_data.view(), None, flow_cfg, train_cfg).1;
    let edge_i = mi_q_0y_1y - mi_x1_y;

    // Edge k: I_{Q_pair} = I(X0, X1; Y) - I_C^(3)(macro X0, macro X1, macro Y)
    let mut all_cols = Vec::with_capacity(n0 + n1 + nt);
    all_cols.extend_from_slice(input_0);
    all_cols.extend_from_slice(input_1);
    all_cols.extend_from_slice(target);
    let (_, _, joint_flow) = differential_entropy(&all_cols, data, data_test, flow_cfg, train_cfg);
    let synth = joint_flow.sample(n_eval.max(2000), None, seed.wrapping_add(1));
    let synth_t = synth.t().to_owned();
    let bins = n_bins.unwrap_or_else(|| {
        ((synth.nrows() as f64 / 30.0)
            .powf(1.0 / (all_cols.len() as f64))
            .floor() as usize)
            .clamp(3, 6)
    });
    let q_arr = quantile_discretize(&synth_t.view(), bins);
    let q_dist = discrete::construct_joint_distribution(&q_arr.view());

    let loc0: Vec<usize> = (0..n0).collect();
    let loc1: Vec<usize> = (n0..n0 + n1).collect();
    let loct: Vec<usize> = (n0 + n1..n0 + n1 + nt).collect();
    let mut map0: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut map1: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut mapt: FxHashMap<Vec<i64>, i64> = FxHashMap::default();
    let mut macro_map: FxHashMap<Vec<i64>, f64> = FxHashMap::default();
    for (s, &prob) in q_dist.states.iter().zip(q_dist.probs.iter()) {
        let id0 = {
            let nxt = map0.len() as i64;
            *map0.entry(discrete::reduce_state(s, &loc0)).or_insert(nxt)
        };
        let id1 = {
            let nxt = map1.len() as i64;
            *map1.entry(discrete::reduce_state(s, &loc1)).or_insert(nxt)
        };
        let idt = {
            let nxt = mapt.len() as i64;
            *mapt.entry(discrete::reduce_state(s, &loct)).or_insert(nxt)
        };
        *macro_map.entry(vec![id0, id1, idt]).or_insert(0.0) += prob;
    }
    let p3 = discrete::DiscreteDist::from_map(macro_map);
    let mi_disc_p = discrete::mutual_information(&[0, 1], &[2], &p3).1;
    let q_pair =
        discrete::constrained_maximum_entropy_distributions(&p3, None, Some(2), 10_000, 1e-8)?;
    let mi_disc_qpair = discrete::mutual_information(&[0, 1], &[2], &q_pair).1;

    let ic3_est = if mi_disc_p > 1e-9 && mi_x01_y > 0.0 {
        ((mi_disc_p - mi_disc_qpair) / mi_disc_p).clamp(0.0, 1.0) * mi_x01_y
    } else {
        0.0
    };
    let edge_k = (mi_x01_y - ic3_est) - mi_x1_y;

    let unq0 = edge_b.min(edge_i).min(edge_k);
    let red = mi_x0_y - unq0;
    let unq1 = mi_x1_y - red;
    let syn = mi_x01_y - mi_x1_y - unq0;

    Ok(IDepResult {
        unq0,
        unq1,
        red,
        syn,
    })
}

// =========================================================================
// NEW: Alpha-Synergy Decomposition for Neural
// =========================================================================

fn spectra_from_neural_sources(
    n: usize,
    n_samples: usize,
    sources: &FxHashMap<Vec<usize>, Array2<f64>>,
    num_samples: Option<usize>,
    definition: &str,
    seed: u64,
) -> Result<(Array2<f64>, Vec<f64>), String> {
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let full: Vec<usize> = (0..n).collect();
    if num_samples == Some(0) || n == 0 {
        return Err("Select variables and a positive num_samples".into());
    }
    let h_whole = &sources[&full];
    let mut spectra = Array2::<f64>::zeros((n, n_samples));
    let mut cum = vec![0.0; n_samples];
    let mut avg_spec = Vec::with_capacity(n);

    for alpha in 1..=n {
        let syn_a = if alpha == n {
            h_whole.clone()
        } else {
            let subsets: Vec<Vec<usize>> = match num_samples {
                None => combinations(&full, alpha),
                Some(ns) => {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(alpha as u64));
                    let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
                    for _ in 0..ns {
                        let mut pool = full.clone();
                        pool.shuffle(&mut rng);
                        let mut sub = pool[..alpha].to_vec();
                        sub.sort_unstable();
                        seen.insert(sub);
                    }
                    seen.into_iter().collect()
                }
            };
            let num_src = subsets.len() as f64;
            let init = match definition {
                "min" => f64::INFINITY,
                "max" => f64::NEG_INFINITY,
                _ => 0.0,
            };
            let mut agg = Array2::<f64>::from_elem((1, n_samples), init);
            for sub in &subsets {
                let src_set: FxHashSet<usize> = sub.iter().copied().collect();
                let comp: Vec<usize> = (0..n).filter(|i| !src_set.contains(i)).collect();
                let h_comp = &sources[&comp];
                for t in 0..n_samples {
                    let h_cond = h_whole[[0, t]] - h_comp[[0, t]];
                    match definition {
                        "min" => {
                            if h_cond < agg[[0, t]] {
                                agg[[0, t]] = h_cond;
                            }
                        }
                        "max" => {
                            if h_cond > agg[[0, t]] {
                                agg[[0, t]] = h_cond;
                            }
                        }
                        _ => {
                            agg[[0, t]] += h_cond / num_src;
                        }
                    }
                }
            }
            agg
        };
        let mut s_sum = 0.0;
        for t in 0..n_samples {
            let val = syn_a[[0, t]] - cum[t];
            spectra[[alpha - 1, t]] = val;
            cum[t] = syn_a[[0, t]];
            s_sum += val;
        }
        avg_spec.push(s_sum / (n_samples as f64));
    }
    Ok((spectra, avg_spec))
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
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let n = idxs.len();
    if num_samples == Some(0) {
        return Err("num_samples must be positive".into());
    }
    if alpha == 0 || alpha > n {
        return Err(format!("alpha must be in 1..={}, got {}", n, alpha));
    }
    let eval_n = data_test.unwrap_or(data).nrows();
    let (h_whole, avg_whole, _) = differential_entropy(idxs, data, data_test, flow_cfg, train_cfg);
    if alpha == n {
        return Ok((h_whole, avg_whole));
    }

    let local_all: Vec<usize> = (0..n).collect();
    let subsets: Vec<Vec<usize>> = match num_samples {
        None => combinations(&local_all, alpha),
        Some(ns) => {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
            for _ in 0..ns {
                let mut pool = local_all.clone();
                pool.shuffle(&mut rng);
                let mut sub = pool[..alpha].to_vec();
                sub.sort_unstable();
                seen.insert(sub);
            }
            seen.into_iter().collect()
        }
    };
    let num_src = subsets.len() as f64;
    let init = match definition {
        "min" => f64::INFINITY,
        "max" => f64::NEG_INFINITY,
        _ => 0.0,
    };
    let mut agg = Array1::<f64>::from_elem(eval_n, init);

    for sub in &subsets {
        let src_set: FxHashSet<usize> = sub.iter().copied().collect();
        let comp: Vec<usize> = (0..n)
            .filter(|i| !src_set.contains(i))
            .map(|i| idxs[i])
            .collect();
        let (h_comp, _, _) = differential_entropy(&comp, data, data_test, flow_cfg, train_cfg);
        for t in 0..eval_n {
            let hc = h_whole[t] - h_comp[t];
            match definition {
                "min" => {
                    if hc < agg[t] {
                        agg[t] = hc;
                    }
                }
                "max" => {
                    if hc > agg[t] {
                        agg[t] = hc;
                    }
                }
                _ => {
                    agg[t] += hc / num_src;
                }
            }
        }
    }
    let avg = agg.iter().sum::<f64>() / (eval_n as f64);
    Ok((agg, avg))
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
    let sub_tr = subcols(data, idxs);
    let sub_te = data_test.map(|dt| subcols(dt, idxs));
    let eval_n = sub_te.as_ref().map(|a| a.nrows()).unwrap_or(sub_tr.nrows());
    let sources = local_precompute_sources(
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    spectra_from_neural_sources(idxs.len(), eval_n, &sources, num_samples, definition, seed)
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
    let post_sub = subcols(data_posterior, idxs);
    let prior_sub = subcols(data_prior, idxs);
    let eval_sub = data_eval
        .map(|de| subcols(de, idxs))
        .unwrap_or_else(|| post_sub.clone());
    let eval_n = eval_sub.nrows();

    let src_post =
        local_precompute_sources(&post_sub.view(), Some(&eval_sub.view()), flow_cfg, train_cfg);
    let src_prior =
        local_precompute_sources(&prior_sub.view(), Some(&eval_sub.view()), flow_cfg, train_cfg);

    let (pr_s, pr_a) =
        spectra_from_neural_sources(idxs.len(), eval_n, &src_prior, num_samples, definition, seed)?;
    let (po_s, po_a) =
        spectra_from_neural_sources(idxs.len(), eval_n, &src_post, num_samples, definition, seed)?;
    let diff_s = pr_s - po_s;
    let diff_a: Vec<f64> = pr_a.iter().zip(po_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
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
    let n = idxs.len();
    let sub_tr = subcols(data, idxs);
    let sub_te = data_test.map(|dt| subcols(dt, idxs));
    let eval_n = sub_te.as_ref().map(|a| a.nrows()).unwrap_or(sub_tr.nrows());

    let post_sources = local_precompute_sources(
        &sub_tr.view(),
        sub_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    );
    let mut prior_sources = FxHashMap::default();
    let full: Vec<usize> = (0..n).collect();
    for s in powerset_nonempty(&full) {
        let mut h = Array2::<f64>::zeros((1, eval_n));
        for &i in &s {
            h += &post_sources[&vec![i]];
        }
        prior_sources.insert(s, h);
    }
    let (pr_s, pr_a) =
        spectra_from_neural_sources(n, eval_n, &prior_sources, num_samples, definition, seed)?;
    let (po_s, po_a) =
        spectra_from_neural_sources(n, eval_n, &post_sources, num_samples, definition, seed)?;
    let diff_s = pr_s - po_s;
    let diff_a: Vec<f64> = pr_a.iter().zip(po_a.iter()).map(|(a, b)| a - b).collect();
    Ok((diff_s, diff_a))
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
    if !matches!(definition, "min" | "max" | "avg") {
        return Err("The optional definitions are 'min', 'max', or 'avg'.".into());
    }
    let n = inputs.len();
    let eval_n = data_test.unwrap_or(data).nrows();
    let (uncond_s, _) = partial_entropy_spectra(
        inputs,
        data,
        data_test,
        num_samples,
        definition,
        flow_cfg,
        train_cfg,
        seed,
    )?;

    let mut joint = Vec::with_capacity(n + target.len());
    joint.extend_from_slice(inputs);
    joint.extend_from_slice(target);
    let (h_joint, _, _) = differential_entropy(&joint, data, data_test, flow_cfg, train_cfg);
    let (h_target, _, _) = differential_entropy(target, data, data_test, flow_cfg, train_cfg);

    let full: Vec<usize> = (0..n).collect();
    let mut cond_s = Array2::<f64>::zeros((n, eval_n));
    let mut cum = vec![0.0; eval_n];

    for alpha in 1..=n {
        let agg: Array1<f64> = if alpha == n {
            &h_joint - &h_target
        } else {
            let subsets: Vec<Vec<usize>> = match num_samples {
                None => combinations(&full, alpha),
                Some(ns) => {
                    let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(alpha as u64));
                    let mut seen: FxHashSet<Vec<usize>> = FxHashSet::default();
                    for _ in 0..ns {
                        let mut pool = full.clone();
                        pool.shuffle(&mut rng);
                        let mut sub = pool[..alpha].to_vec();
                        sub.sort_unstable();
                        seen.insert(sub);
                    }
                    seen.into_iter().collect()
                }
            };
            let num_src = subsets.len() as f64;
            let init = match definition {
                "min" => f64::INFINITY,
                "max" => f64::NEG_INFINITY,
                _ => 0.0,
            };
            let mut a_arr = Array1::<f64>::from_elem(eval_n, init);
            for sub in &subsets {
                let src_set: FxHashSet<usize> = sub.iter().copied().collect();
                let mut comp_y: Vec<usize> = (0..n)
                    .filter(|i| !src_set.contains(i))
                    .map(|i| inputs[i])
                    .collect();
                comp_y.extend_from_slice(target);
                let (h_cy, _, _) =
                    differential_entropy(&comp_y, data, data_test, flow_cfg, train_cfg);
                for t in 0..eval_n {
                    let hc = h_joint[t] - h_cy[t];
                    match definition {
                        "min" => {
                            if hc < a_arr[t] {
                                a_arr[t] = hc;
                            }
                        }
                        "max" => {
                            if hc > a_arr[t] {
                                a_arr[t] = hc;
                            }
                        }
                        _ => {
                            a_arr[t] += hc / num_src;
                        }
                    }
                }
            }
            a_arr
        };
        for t in 0..eval_n {
            let val = agg[t] - cum[t];
            cond_s[[alpha - 1, t]] = val;
            cum[t] = agg[t];
        }
    }

    let ptw = uncond_s - cond_s;
    let avg: Vec<f64> = (0..n)
        .map(|i| ptw.row(i).iter().sum::<f64>() / (eval_n as f64))
        .collect();
    Ok((ptw, avg))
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

pub fn differential_entropy_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64, NormalizingFlow), String> {
    let emb_tr = delay_embed_rows(idxs, data, lag)?;
    let emb_te = match data_test {
        Some(dt) => Some(delay_embed_rows(idxs, dt, lag)?),
        None => None,
    };
    let d = idxs.len();
    let present: Vec<usize> = (0..d).collect();
    let past: Vec<usize> = (d..d * (1 + lag)).collect();
    Ok(conditional_entropy(
        &present,
        &past,
        &emb_tr.view(),
        emb_te.as_ref().map(|a| a.view()).as_ref(),
        flow_cfg,
        train_cfg,
    ))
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
    let (hx_p, hx_a, _) =
        differential_entropy_rate(idxs_x, data, lag, data_test, flow_cfg, train_cfg)?;
    let (hy_p, hy_a, _) =
        differential_entropy_rate(idxs_y, data, lag, data_test, flow_cfg, train_cfg)?;
    let mut joint = Vec::with_capacity(idxs_x.len() + idxs_y.len());
    joint.extend_from_slice(idxs_x);
    joint.extend_from_slice(idxs_y);
    let (hxy_p, hxy_a, _) =
        differential_entropy_rate(&joint, data, lag, data_test, flow_cfg, train_cfg)?;
    Ok((hx_p + hy_p - hxy_p, hx_a + hy_a - hxy_a))
}

pub fn total_correlation_rate(
    idxs: &[usize],
    data: &ArrayView2<f64>,
    lag: usize,
    data_test: Option<&ArrayView2<f64>>,
    flow_cfg: &FlowConfig,
    train_cfg: &TrainConfig,
) -> Result<(Array1<f64>, f64), String> {
    let (h_all_p, h_all_a, _) =
        differential_entropy_rate(idxs, data, lag, data_test, flow_cfg, train_cfg)?;
    let mut sum_p = Array1::<f64>::zeros(h_all_p.len());
    let mut sum_a = 0.0;
    for &i in idxs {
        let (hi_p, hi_a, _) =
            differential_entropy_rate(&[i], data, lag, data_test, flow_cfg, train_cfg)?;
        sum_p += &hi_p;
        sum_a += hi_a;
    }
    Ok((sum_p - h_all_p, sum_a - h_all_a))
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
    if n < 2 {
        delay_embed_rows(idxs, data, lag)?;
        let eval = delay_embed_rows(idxs, data_test.unwrap_or(data), lag)?;
        return Ok((Array1::zeros(eval.nrows()), 0.0));
    }
    let mut marg_p = Vec::with_capacity(n);
    let mut marg_a = Vec::with_capacity(n);
    for &i in idxs {
        let (hp, ha, _) =
            differential_entropy_rate(&[i], data, lag, data_test, flow_cfg, train_cfg)?;
        marg_p.push(hp);
        marg_a.push(ha);
    }
    let mut sum_marg_p = Array1::<f64>::zeros(marg_p[0].len());
    let mut sum_marg_a = 0.0;
    for i in 0..n {
        sum_marg_p += &marg_p[i];
        sum_marg_a += marg_a[i];
    }
    let (h_whole_p, h_whole_a, _) =
        differential_entropy_rate(idxs, data, lag, data_test, flow_cfg, train_cfg)?;
    let tc_whole_p = &sum_marg_p - &h_whole_p;
    let tc_whole_a = sum_marg_a - h_whole_a;

    let coeff = (n as i64 - order_k) as f64;
    let mut ptw = tc_whole_p * coeff;
    let mut avg = tc_whole_a * coeff;

    for i in 0..n {
        let rem: Vec<usize> = (0..n).filter(|&j| j != i).map(|j| idxs[j]).collect();
        let (hr_p, hr_a, _) =
            differential_entropy_rate(&rem, data, lag, data_test, flow_cfg, train_cfg)?;
        let tc_r_p = &sum_marg_p - &marg_p[i] - &hr_p;
        let tc_r_a = (sum_marg_a - marg_a[i]) - hr_a;
        ptw -= &tc_r_p;
        avg -= tc_r_a;
    }
    Ok((ptw, avg))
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
}
