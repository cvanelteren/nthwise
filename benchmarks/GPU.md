# Experimental sample entropy on the GPU

The optional `gpu` feature implements sample entropy and cross-sample entropy for **template length two and the maximum norm**. It uses [wgpu](https://wgpu.rs/) through Vulkan or Metal. I tested Vulkan on an NVIDIA GeForce RTX 2060 Max-Q and an AMD Radeon integrated GPU under Linux. Metal has not been tested.

The ordinary `nthwise.knn` functions keep their CPU implementation. This experiment adds an explicit counter so a caller can reuse a device, compute pipeline and buffers. It requires no CuPy or CUDA installation.

## Build and run

In a virtual environment with the project's Python dependencies and maturin, run the following from the repository root.

```sh
maturin develop --release --locked --features python,gpu --bindings pyo3
```

```python
import numpy as np
from nthwise import gpu

print(gpu.devices())
x, y = np.random.default_rng(42).standard_normal((2, 20_000))
counter = gpu.TemplateCounter()
print(counter.device)
print(counter.sample_entropy(x, r=0.2))
print(counter.cross_sample_entropy(x, y, r=0.2))
```

Pass a device name from `gpu.devices()` to select an adapter. By default the counter prefers a discrete GPU. An unavailable adapter raises an error. Use `gpu.TemplateCounter("cpu")` for the same algorithm with Rayon. The experimental CPU control also requires the feature. Without the feature, `gpu.devices()` returns an empty list. A Rust caller can use `nthwise::gpu::TemplateCounter` with the same Cargo feature.

## Algorithm

For a series of length `N`, only the first `N − 2` positions can start both a two-point and a three-point template. Sort observations by value and keep each observation's original position. For each query value, two advancing pointers find the first and last admissible ranks in the target signal. Compare differences with the inclusive radius in double precision. This keeps boundary ties and uses the existing Rust normalization.

Each query scans just the admissible starts for the first coordinate. Testing the next two ranks counts matches for both lengths in one pass. For one series, only the upper triangle is counted. Skipping the diagonal excludes self-matches and the factor of two cancels in the ratio. Cross-sample entropy counts every matching pair between the series, including aligned starts. The estimate is the negative natural logarithm of the long count divided by the short count, with infinity for zero matches.

The GPU receives integer intervals and ranks. Each workgroup produces two 32-bit counts for one query. Rust sums these into 64-bit totals. This keeps the floating-point boundary decisions on the CPU and avoids a pairwise distance matrix.

Storage is linear in the signal length. Running time is proportional to the sorting cost plus the number of candidate pairs. Wide windows and repeated values can still give quadratic work. The original tree can be faster on such data. Large inputs must fit the device's storage buffer limit.

## When does the GPU save time?

With nthwise v0.4.5 on a Ryzen 9 4900HS and 16 Rayon workers, the CPU finished first for a single call including setup at both lengths tested. When we processed consecutive signals on the same device, the RTX 2060 Max-Q first took less total time at **12 signals of 100,000 samples** or **174 signals of 20,000 samples**. These are the first crossings of the median times. At the end of each batch the RTX won all six paired trials. Processing 64 longer signals took 1.36 s on the RTX and 2.42 s on the CPU. Processing 400 shorter signals took 1.30 s and 1.64 s respectively.

<p>
  <img src="../docs/public/benchmarks/sample-length.svg" alt="Alternating devices after setup, RTX speedup was 1.07× at 1,024 samples and 0.75× at 100,000 samples. Radeon speedup was 0.90× and 1.24×." width="46%" />
  <img src="../docs/public/benchmarks/sample-session.svg" alt="Including setup, RTX speedup reached 1.77× for 64 consecutive signals of 100,000 samples and 1.26× for 400 signals of 20,000 samples." width="46%" />
</p>

The plots divide median CPU time by median GPU time for sample entropy on standard Gaussian noise with `r=0.2`. Both use the same rank algorithm. The first experiment alternates devices after setup. At 100,000 samples the existing KD-tree took 69.2 ms per call, the CPU rank counter took 34.5 ms, the RTX took 45.9 ms and the integrated Radeon took 27.8 ms. Comparing the GPU to the tree alone would attribute the algorithm change to the GPU.

The second experiment sends a batch to one device. The intervals between GPU calls are shorter. In an earlier diagnostic run, `nvidia-smi` reported a 300 MHz clock during the alternating 100,000-sample calls and 975 MHz during the consecutive GPU calls. Power management may help explain why the RTX won the long batch despite losing the alternating comparison. Signal length alone does not predict which device will be faster.

The [timings](../docs/public/benchmarks/sample-entropy.csv) give milliseconds per call for `warm` rows and total milliseconds through each signal for `session` rows. The `rtx_wins` column counts paired rounds or sessions in which the RTX finished first. Only the RTX and CPU took part in the session experiment. The input also matters. On a binary signal of 4,096 samples, the CPU rank counter took 0.65 ms and the RTX took 2.19 ms after setup.

## Reproduce the comparison

Use the same release build for all methods. The first script includes transfers, readback and the host work in each timed call. It warms each method and rotates the execution order. The second runs six fresh Python processes per backend and length on distinct signals. It includes initialization and the first call, and excludes imports and random input generation.

```sh
export RAYON_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/compare_gpu.py warm.json --rounds 20
python benchmarks/compare_gpu_batches.py batches.json
python benchmarks/compare_gpu.py warm-2.json --rounds 20
python benchmarks/compare_gpu.py warm-3.json --rounds 20
python -m pytest tests/test_gpu.py
cargo test --locked --release --features gpu
(cd formal && lake build && lake env lean -DwarningAsError=true AxiomAudit.lean)
```

The benchmark balances the order of methods, so the round count must be divisible by the number of adapters plus two. For the figures we pooled the individual rounds from three fresh runs of 20 rounds each with two GPUs, the RTX 2060 Max-Q and the integrated Radeon. We used Python 3.12.16 and NumPy 2.5.5.

Rebuild the figures from the committed CSV with UltraPlot. This step requires no GPU. Pass `--refresh warm.json batches.json --additional-warm warm-2.json warm-3.json` to replace the CSV with a new run on these adapters. The script checks the adapter names so other hardware cannot silently inherit the labels. The homepage reads the CSV for its figures and text. Run `python benchmarks/update_readme.py` to refresh the GitHub overview and check that the interpretation still applies.

```sh
micromamba run -n ultraplot-dev python benchmarks/plot_gpu.py --preview target/gpu-figures
```

The [Lean proofs](../formal/TemplateCounts.lean) cover the inclusive rank interval, unsigned membership test, off-diagonal pair symmetry and count ratio. Rust and Python tests check floating-point inputs, the implementation and the hardware path when available.
