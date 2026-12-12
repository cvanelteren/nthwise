//! Experimental sample entropy on a Vulkan or Metal compute device.
//!
//! Only the length-two maximum-norm estimator is supported. Preparation
//! and the final logarithm use the same f64 operations as the KD-tree
//! estimators. Only integer rank comparisons are sent to the device.
//! Reuse a [`TemplateCounter`] to amortize device and buffer creation.

mod compute;

use crate::knn::standardize_templates;
use rayon::prelude::*;

pub use compute::devices;

/// A reusable counter for sample entropy and cross-sample entropy.
pub struct TemplateCounter {
    // None selects the identical integer counting algorithm on Rayon.
    gpu: Option<compute::Engine>,
}

impl TemplateCounter {
    /// Select a hardware adapter by the name returned by [`devices`].
    /// With no name, prefer a discrete GPU. No implicit CPU fallback.
    pub fn new(device: Option<&str>) -> Result<Self, String> {
        Ok(Self {
            gpu: Some(compute::Engine::new(device)?),
        })
    }

    /// Use the same rank-based algorithm on the CPU without opening a device.
    pub fn cpu() -> Self {
        Self { gpu: None }
    }

    /// Name of the selected adapter, or `cpu` for the CPU control.
    pub fn device(&self) -> &str {
        self.gpu.as_ref().map_or("cpu", |g| g.name.as_str())
    }

    /// Sample entropy for length two and maximum norm, in nats.
    /// Normalize by the population standard deviation when requested.
    pub fn sample_entropy(
        &mut self,
        data: &[f64],
        r: f64,
        normalize_r: bool,
    ) -> Result<f64, String> {
        self.evaluate(data, None, r, normalize_r && r > 0.0)
    }

    /// Cross-sample entropy for equal-length, independently standardized
    /// series, length two and maximum norm, in nats.
    pub fn cross_sample_entropy(&mut self, x: &[f64], y: &[f64], r: f64) -> Result<f64, String> {
        self.evaluate(x, Some(y), r, true)
    }

    fn evaluate(
        &mut self,
        x: &[f64],
        y: Option<&[f64]>,
        r: f64,
        normalize: bool,
    ) -> Result<f64, String> {
        if y.is_some_and(|ys| ys.len() != x.len()) {
            return Err("Both time series must have the same length".into());
        }
        if !r.is_finite()
            || r < 0.0
            || x.iter()
                .chain(y.unwrap_or_default())
                .any(|v| !v.is_finite())
        {
            return Err("Require finite time series and a finite nonnegative radius".into());
        }
        if x.len() <= 2 {
            return Ok(f64::INFINITY);
        }
        if x.len() > u32::MAX as usize {
            return Err("Input exceeds the 32-bit rank limit".into());
        }
        if let Some(gpu) = &self.gpu {
            gpu.check_size(x.len() - 2)?;
        }
        let input = Matches::prepare(x, y, r, normalize);
        let (short, long) = match &mut self.gpu {
            Some(gpu) => gpu.count(&input)?,
            None => input.on_cpu(),
        };
        // For one series each unordered pair contributes twice to the
        // original counts. The factor of two cancels in the ratio.
        if long == 0 || short == 0 {
            Ok(f64::INFINITY)
        } else {
            Ok((-((long as f64) / (short as f64)).ln()).max(0.0))
        }
    }
}

/// For each extendible template, the first two integers delimit a run
/// of candidates. The other four encode two half-open rank intervals.
struct Matches {
    queries: Vec<[u32; 6]>,
    candidates: Vec<[u32; 2]>,
}

fn ordered_indices(x: &[f64]) -> Vec<usize> {
    let mut order: Vec<_> = (0..x.len()).collect();
    order.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
    order
}

impl Matches {
    fn prepare(x: &[f64], y: Option<&[f64]>, r: f64, normalize: bool) -> Self {
        let n = x.len() - 2;
        let mut x = x.to_vec();
        let mut other = y.map(<[f64]>::to_vec);
        if normalize {
            standardize_templates(&mut x);
            if let Some(z) = &mut other {
                standardize_templates(z);
            }
        }
        let target = other.as_deref().unwrap_or(&x);
        let order = ordered_indices(&x);
        let second = other.as_deref().map(ordered_indices);
        let target_order = second.as_ref().unwrap_or(&order);

        // All observations can occur in the second and third positions.
        // Only the first n can start a template of length three.
        let mut rank = vec![0u32; x.len()];
        let mut starts = Vec::with_capacity(x.len() + 1);
        starts.push(0u32);
        for (p, &j) in target_order.iter().enumerate() {
            rank[j] = p as u32;
            starts.push(starts[p] + u32::from(j < n));
        }
        let candidates = target_order
            .iter()
            .copied()
            .filter(|&j| j < n)
            .map(|j| [rank[j + 1], rank[j + 2]])
            .collect();

        // For sorted x, both endpoints advance monotonically. Compare
        // the differences themselves so rounding x +/- r cannot move a tie.
        let mut bounds = vec![[0u32; 2]; x.len()];
        let (mut lo, mut hi) = (0, 0);
        for &i in &order {
            while lo < target.len() && x[i] - target[target_order[lo]] > r {
                lo += 1;
            }
            while hi < target.len() && target[target_order[hi]] - x[i] <= r {
                hi += 1;
            }
            bounds[i] = [lo as u32, hi as u32];
        }
        let queries = order
            .iter()
            .copied()
            .filter(|&i| i < n)
            .enumerate()
            .map(|(pos, i)| {
                let [a, b] = bounds[i];
                let [c, d] = bounds[i + 1];
                let [e, f] = bounds[i + 2];
                // Keep all cross-series matches. For self-comparison the
                // strict upper triangle excludes the diagonal and duplicates.
                let start = if y.is_some() {
                    starts[a as usize]
                } else {
                    pos as u32 + 1
                };
                [start, starts[b as usize], c, d, e, f]
            })
            .collect();
        Self {
            queries,
            candidates,
        }
    }

    fn on_cpu(&self) -> (u64, u64) {
        self.queries
            .par_iter()
            .map(|&[a, b, c, d, e, f]| {
                let (mut small, mut big) = (0u32, 0u32);
                for &[x, y] in &self.candidates[a as usize..b as usize] {
                    let yes = x.wrapping_sub(c) < d - c;
                    let more = y.wrapping_sub(e) < f - e;
                    small += u32::from(yes);
                    big += u32::from(yes & more);
                }
                (u64::from(small), u64::from(big))
            })
            .reduce(|| (0, 0), |(a, b), (c, d)| (a + c, b + d))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn brute(x: &[f64], other: Option<&[f64]>, r: f64) -> (u64, u64) {
        let y = other.unwrap_or(x);
        let mut totals = (0, 0);
        for (i, p) in x.windows(3).enumerate() {
            for (j, q) in y.windows(3).enumerate() {
                if other.is_none() && j <= i {
                    continue;
                }
                if (p[0] - q[0]).abs() <= r && (p[1] - q[1]).abs() <= r {
                    totals.0 += 1;
                    totals.1 += u64::from((p[2] - q[2]).abs() <= r);
                }
            }
        }
        totals
    }

    #[test]
    fn rank_intervals_match_direct_inclusive_distances() {
        let hi = f64::MAX;
        let tiny = f64::from_bits(1);
        let x = [
            0.0, -0.0, tiny, 1.0, 0.25, 0.75, hi, -hi, 1.0, 1.0, -tiny, 0.5, 0.25,
        ];
        let mut y = x;
        y.rotate_left(3);
        for r in [
            0.0,
            tiny,
            f64::from_bits(0.25f64.to_bits() - 1),
            0.25,
            0.5,
            1.0,
            hi,
        ] {
            for other in [None, Some(y.as_slice())] {
                let input = Matches::prepare(&x, other, r, false);
                assert_eq!(input.on_cpu(), brute(&x, other, r));
            }
        }
    }

    #[test]
    fn rank_results_match_kd_tree_and_identical_cross_series_include_diagonal() {
        let x = Array2::from_shape_fn((2, 113), |(d, t)| ((d * 47 + t * t + 13 * t) % 19) as f64);
        let x0 = x.row(0);
        let x1 = x.row(1);
        let mut counter = TemplateCounter::cpu();
        let a = x0.as_slice().unwrap();
        let b = x1.as_slice().unwrap();
        for r in [0.0, 0.2, 1.0, 20.0] {
            for normalize in [true, false] {
                assert_eq!(
                    counter.sample_entropy(a, r, normalize).unwrap(),
                    crate::knn::sample_entropy(0, &x.view(), 2, r, normalize, f64::INFINITY)
                );
            }
            assert_eq!(
                counter.cross_sample_entropy(a, b, r).unwrap(),
                crate::knn::cross_sample_entropy(0, 1, &x.view(), 2, r, f64::INFINITY)
            );
        }
        let z = [1., 2., 3.];
        assert_eq!(counter.sample_entropy(&z, 0., true).unwrap(), f64::INFINITY);
        assert_eq!(counter.cross_sample_entropy(&z, &z, 0.).unwrap(), 0.);
    }

    #[test]
    fn available_hardware_returns_the_same_integer_counts() {
        for name in devices() {
            let mut backend = compute::Engine::new(Some(&name)).unwrap();
            // Exercise a second dispatch row and reuse buffers on shorter signals.
            for n in [65_541, 1024, 67, 3, 257] {
                let x: Vec<_> = (0..n).map(|t| ((t as u64 * 7919) % 65537) as f64).collect();
                let mut y = x.clone();
                y.reverse();
                for other in [None, Some(y.as_slice())] {
                    let input =
                        Matches::prepare(&x, other, if n > 1024 { 3. } else { 20000. }, false);
                    assert_eq!(
                        backend.count(&input).unwrap(),
                        input.on_cpu(),
                        "{name}, n={n}"
                    );
                }
            }
        }
    }
}
