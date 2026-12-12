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

## Reproduce the comparison

Use the same release build for all methods. The first script includes transfers, readback and the host work in each timed call. It warms each method and rotates the execution order. The second runs six fresh Python processes per backend and length on distinct signals. It includes initialization and the first call, and excludes imports and random input generation.

```sh
export RAYON_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python benchmarks/compare_gpu.py measurements.json --rounds 12
python benchmarks/compare_gpu_batches.py batches.json
python -m pytest tests/test_gpu.py
cargo test --locked --release --features gpu
(cd formal && lake build && lake env lean -DwarningAsError=true AxiomAudit.lean)
```

The [Lean proofs](../formal/TemplateCounts.lean) cover the inclusive rank interval, unsigned membership test, off-diagonal pair symmetry and count ratio. Rust and Python tests check floating-point inputs, the implementation and the hardware path when available.
