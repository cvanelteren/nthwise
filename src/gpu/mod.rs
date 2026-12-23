//! Experimental sample entropy on a Vulkan or Metal compute device.
//!
//! Only the length-two maximum-norm estimator is supported. Preparation
//! and the final logarithm use the same f64 operations as the KD-tree
//! estimators. Only integer rank comparisons are sent to the device.
//! Reuse a [`TemplateCounter`] to amortize device and buffer creation.

mod compute;

use crate::knn::max_gap;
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

    /// Batched sample entropy for multiple series in nats, packing GPU work
    /// into minimal compute submissions when running on hardware.
    pub fn sample_entropy_batch(
        &mut self,
        series: &[&[f64]],
        r: f64,
        normalize_r: bool,
    ) -> Result<Vec<f64>, String> {
        let pairs: Vec<(&[f64], Option<&[f64]>)> = series.iter().map(|&x| (x, None)).collect();
        self.evaluate_batch(&pairs, r, normalize_r && r > 0.0)
    }

    /// Batched cross-sample entropy for multiple equal-length series pairs in
    /// nats, packing GPU work into minimal compute submissions on hardware.
    pub fn cross_sample_entropy_batch(
        &mut self,
        pairs: &[(&[f64], &[f64])],
        r: f64,
    ) -> Result<Vec<f64>, String> {
        let items: Vec<(&[f64], Option<&[f64]>)> =
            pairs.iter().map(|&(x, y)| (x, Some(y))).collect();
        self.evaluate_batch(&items, r, true)
    }

    fn validate_pair(
        &self,
        x: &[f64],
        y: Option<&[f64]>,
        r: f64,
    ) -> Result<bool, String> {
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
            return Ok(false);
        }
        if x.len() > u32::MAX as usize {
            return Err("Input exceeds the 32-bit rank limit".into());
        }
        if let Some(gpu) = &self.gpu {
            gpu.check_size(x.len() - 2)?;
        }
        Ok(true)
    }

    #[inline]
    fn finish_counts(short: u64, long: u64) -> f64 {
        // For one series each unordered pair contributes twice to the
        // original counts. The factor of two cancels in the ratio.
        if long == 0 || short == 0 {
            f64::INFINITY
        } else {
            (-((long as f64) / (short as f64)).ln()).max(0.0)
        }
    }

    fn evaluate(
        &mut self,
        x: &[f64],
        y: Option<&[f64]>,
        r: f64,
        normalize: bool,
    ) -> Result<f64, String> {
        if !self.validate_pair(x, y, r)? {
            return Ok(f64::INFINITY);
        }
        let input = Matches::prepare(x, y, r, normalize);
        let (short, long) = match &mut self.gpu {
            Some(gpu) => gpu.count(&input)?,
            None => input.on_cpu(),
        };
        Ok(Self::finish_counts(short, long))
    }

    fn evaluate_batch(
        &mut self,
        items: &[(&[f64], Option<&[f64]>)],
        r: f64,
        normalize: bool,
    ) -> Result<Vec<f64>, String> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            return Ok(vec![self.evaluate(items[0].0, items[0].1, r, normalize)?]);
        }
        let mut active_indices = Vec::with_capacity(items.len());
        for (idx, &(x, y)) in items.iter().enumerate() {
            if self.validate_pair(x, y, r)? {
                active_indices.push(idx);
            }
        }
        let mut out = vec![f64::INFINITY; items.len()];
        if active_indices.is_empty() {
            return Ok(out);
        }

        // Prepare signals in parallel across CPU cores before batched dispatch.
        let prepared: Vec<Matches> = active_indices
            .par_iter()
            .map(|&idx| {
                let (x, y) = items[idx];
                Matches::prepare_serial(x, y, r, normalize)
            })
            .collect();

        let counts: Vec<(u64, u64)> = match &mut self.gpu {
            Some(gpu) => gpu.count_batch(&prepared)?,
            None => prepared.iter().map(Matches::on_cpu).collect(),
        };
        for (&idx, (short, long)) in active_indices.iter().zip(counts) {
            out[idx] = Self::finish_counts(short, long);
        }
        Ok(out)
    }
}

/// Structure-of-Arrays representation of template queries and candidate ranks.
/// Each query specifies a candidate slice `[start, end)` and two half-open rank
/// intervals encoded as `[low, span]` where `span = high - low`.
struct Matches {
    q_range: Vec<[u32; 2]>,
    q_y: Vec<[u32; 2]>,
    q_z: Vec<[u32; 2]>,
    cand_y: Vec<u32>,
    cand_z: Vec<u32>,
}

fn ordered_indices(x: &[f64], parallel: bool) -> Vec<usize> {
    let mut order: Vec<_> = (0..x.len()).collect();
    if parallel && x.len() >= 16_384 {
        order.par_sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
    } else {
        order.sort_unstable_by(|&i, &j| x[i].total_cmp(&x[j]));
    }
    order
}

/// Branchless SIMD-friendly wrapping-sub interval check over SoA candidate ranks.
/// Keeping the scalar accumulator simple lets LLVM select the exact native
/// vector width (SSE2 4-wide, AVX2 8-wide, NEON 4-wide) with zero stack spills.
#[inline(always)]
fn count_query_soa_core(
    ys: &[u32],
    zs: &[u32],
    y0: u32,
    y_span: u32,
    z0: u32,
    z_span: u32,
) -> (u32, u32) {
    debug_assert_eq!(ys.len(), zs.len());
    let mut small = 0u32;
    let mut big = 0u32;
    for (&y, &z) in ys.iter().zip(zs) {
        let yes = y.wrapping_sub(y0) < y_span;
        let more = z.wrapping_sub(z0) < z_span;
        small += u32::from(yes);
        big += u32::from(yes & more);
    }
    (small, big)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_range_avx2(m: &Matches, lo: usize, hi: usize) -> (u64, u64) {
    let mut small = 0u64;
    let mut big = 0u64;
    for idx in lo..hi {
        let [a, b] = m.q_range[idx];
        if a >= b {
            continue;
        }
        let [y0, y_span] = m.q_y[idx];
        let [z0, z_span] = m.q_z[idx];
        let (s, g) = count_query_soa_core(
            &m.cand_y[a as usize..b as usize],
            &m.cand_z[a as usize..b as usize],
            y0,
            y_span,
            z0,
            z_span,
        );
        small += u64::from(s);
        big += u64::from(g);
    }
    (small, big)
}

impl Matches {
    #[inline]
    fn len(&self) -> usize {
        self.q_range.len()
    }

    fn prepare(x: &[f64], y: Option<&[f64]>, r: f64, normalize: bool) -> Self {
        Self::prepare_impl(x, y, r, normalize, true)
    }

    fn prepare_serial(x: &[f64], y: Option<&[f64]>, r: f64, normalize: bool) -> Self {
        Self::prepare_impl(x, y, r, normalize, false)
    }

    fn prepare_impl(
        x: &[f64],
        y: Option<&[f64]>,
        r: f64,
        normalize: bool,
        parallel_sort: bool,
    ) -> Self {
        let n = x.len() - 2;
        let mut x = x.to_vec();
        let mut other = y.map(<[f64]>::to_vec);
        let (r, gap) = max_gap(&mut x, other.as_deref_mut(), r, normalize);
        let target = other.as_deref().unwrap_or(&x);
        let order = ordered_indices(&x, parallel_sort);
        let second = other
            .as_deref()
            .map(|ys| ordered_indices(ys, parallel_sort));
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

        let mut cand_y = Vec::with_capacity(n);
        let mut cand_z = Vec::with_capacity(n);
        for &j in target_order {
            if j < n {
                cand_y.push(rank[j + 1]);
                cand_z.push(rank[j + 2]);
            }
        }

        // For sorted x, both endpoints advance monotonically. Compare
        // the differences themselves so rounding x +/- r cannot move a tie.
        let mut bounds = vec![[0u32; 2]; x.len()];
        let (mut lo, mut hi) = (0, 0);
        for &i in &order {
            while lo < target.len() && gap(x[i], target[target_order[lo]]) > r {
                lo += 1;
            }
            while hi < target.len() && -gap(x[i], target[target_order[hi]]) <= r {
                hi += 1;
            }
            bounds[i] = [lo as u32, hi as u32];
        }

        let mut q_range = Vec::with_capacity(n);
        let mut q_y = Vec::with_capacity(n);
        let mut q_z = Vec::with_capacity(n);
        let is_cross = y.is_some();
        let mut pos = 0u32;
        for &i in &order {
            if i < n {
                let [a, b] = bounds[i];
                let [c, d] = bounds[i + 1];
                let [e, f] = bounds[i + 2];
                // Keep all cross-series matches. For self-comparison the
                // strict upper triangle excludes the diagonal and duplicates.
                let start = if is_cross {
                    starts[a as usize]
                } else {
                    pos + 1
                };
                q_range.push([start, starts[b as usize]]);
                q_y.push([c, d - c]);
                q_z.push([e, f - e]);
                pos += 1;
            }
        }

        Self {
            q_range,
            q_y,
            q_z,
            cand_y,
            cand_z,
        }
    }

    #[inline]
    fn count_range_generic(&self, lo: usize, hi: usize) -> (u64, u64) {
        let mut small = 0u64;
        let mut big = 0u64;
        for idx in lo..hi {
            let [a, b] = self.q_range[idx];
            if a >= b {
                continue;
            }
            let [y0, y_span] = self.q_y[idx];
            let [z0, z_span] = self.q_z[idx];
            let (s, g) = count_query_soa_core(
                &self.cand_y[a as usize..b as usize],
                &self.cand_z[a as usize..b as usize],
                y0,
                y_span,
                z0,
                z_span,
            );
            small += u64::from(s);
            big += u64::from(g);
        }
        (small, big)
    }

    #[inline]
    fn count_range(&self, lo: usize, hi: usize, use_avx2: bool) -> (u64, u64) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            // SAFETY: caller verified `is_x86_feature_detected!("avx2")`.
            return unsafe { count_range_avx2(self, lo, hi) };
        }
        let _ = use_avx2;
        self.count_range_generic(lo, hi)
    }

    fn on_cpu(&self) -> (u64, u64) {
        let n = self.q_range.len();
        if n == 0 {
            return (0, 0);
        }
        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let use_avx2 = false;

        const BLOCK: usize = 64;
        let workers = rayon::current_num_threads().max(1);
        if workers == 1 || n < 512 {
            return self.count_range(0, n, use_avx2);
        }
        // Coarse card-dealt block chunking: each 64-query block keeps
        // overlapping candidate windows warm in L1/L2 cache while interleaving
        // dense distribution peaks and sparse tails evenly across workers.
        let n_blocks = n.div_ceil(BLOCK);
        let n_tasks = workers.min(n_blocks);
        (0..n_tasks)
            .into_par_iter()
            .map(|worker| {
                let (mut small, mut big) = (0u64, 0u64);
                let mut b = worker;
                while b < n_blocks {
                    let lo = b * BLOCK;
                    let hi = (lo + BLOCK).min(n);
                    let (s, g) = self.count_range(lo, hi, use_avx2);
                    small += s;
                    big += g;
                    b += n_tasks;
                }
                (small, big)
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
    fn batch_api_matches_single_calls_on_cpu_and_hardware() {
        let sigs: Vec<Vec<f64>> = [2, 3, 67, 513, 2049]
            .into_iter()
            .enumerate()
            .map(|(k, n)| {
                (0..n)
                    .map(|t| (((t as u64 + k as u64 * 17) * 7919) % 65537) as f64)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f64]> = sigs.iter().map(Vec::as_slice).collect();
        let rev: Vec<Vec<f64>> = sigs
            .iter()
            .map(|s| s.iter().copied().rev().collect())
            .collect();
        let pairs: Vec<(&[f64], &[f64])> = sigs
            .iter()
            .zip(&rev)
            .map(|(a, b)| (a.as_slice(), b.as_slice()))
            .collect();

        let mut cpu = TemplateCounter::cpu();
        let cpu_single: Vec<f64> = refs
            .iter()
            .map(|s| cpu.sample_entropy(s, 0.2, true).unwrap())
            .collect();
        let cpu_batch = cpu.sample_entropy_batch(&refs, 0.2, true).unwrap();
        assert_eq!(cpu_batch, cpu_single);

        let cpu_xsingle: Vec<f64> = pairs
            .iter()
            .map(|&(a, b)| cpu.cross_sample_entropy(a, b, 0.2).unwrap())
            .collect();
        let cpu_xbatch = cpu.cross_sample_entropy_batch(&pairs, 0.2).unwrap();
        assert_eq!(cpu_xbatch, cpu_xsingle);

        for name in devices() {
            let mut gpu = TemplateCounter::new(Some(&name)).unwrap();
            assert_eq!(
                gpu.sample_entropy_batch(&refs, 0.2, true).unwrap(),
                cpu_single,
                "GPU batch sample_entropy mismatch on {name}"
            );
            assert_eq!(
                gpu.cross_sample_entropy_batch(&pairs, 0.2).unwrap(),
                cpu_xsingle,
                "GPU batch cross_sample_entropy mismatch on {name}"
            );
        }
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
