<img src="assets/logo.svg" alt="jointly logo" align="left" width="90" />

# jointly

Multivariate information theory in Rust with Python bindings.

<br clear="left"/>

`jointly` is a Rust reimplementation and extension of Thomas F. Varley's [`syntropy`](https://github.com/thosvarley/syntropy) library. It keeps the Python API conventions of `syntropy` and compiles the numerical core to native Rust with PyO3. It also completes the full 19 by 5 matrix of measures and estimators.

Upstream `syntropy` implements 50 of the 95 cells in code (its README marks 57). `jointly` implements and tests all 95 cells across discrete, Gaussian, k-nearest-neighbor (KNN), neural, and mixed discrete-continuous estimators. The neural module uses a pure-Rust normalizing flow, so you do not need PyTorch or `nflows`.

## Speedups over upstream syntropy

<p align="center">
  <img src="assets/benchmarks_speedup.png" alt="jointly vs upstream syntropy benchmark speedups" width="100%">
</p>

Every upstream measure matches Python `syntropy` to floating-point precision (maximum absolute difference `<= 2.6e-14` across all 13 benchmark tasks). On CPU, `jointly` runs `1.3x` to `311.4x` faster than upstream `syntropy`. Most tasks run `5x` to `54x` faster.

| Estimator | Task | jointly (ms) | syntropy (ms) | Speedup | Max abs diff |
|---|---|---:|---:|---:|---:|
| Gaussian | Simulated Annealing (8 vars) | 0.10 | 29.88 | 311.4x | `0.00e+00` |
| Discrete | PhiID `i_sx` (4 vars, 16 atoms) | 0.24 | 12.98 | 53.8x | `3.67e-16` |
| Gaussian | O-Info Rate (3 x 500k CSD) | 24.37 | 1140.93 | 46.8x | `4.16e-17` |
| Discrete | PED `h_sx` (4 vars, 166 atoms) | 3.08 | 129.14 | 41.9x | `7.36e-16` |
| KNN | O-Information KSG (3 x 30k) | 74.09 | 1760.97 | 23.8x | `1.57e-15` |
| Discrete | Connected Info (4 vars, IPF) | 0.05 | 1.14 | 22.4x | `4.44e-16` |
| Discrete | Lempel-Ziv TC (3 x 8k) | 0.91 | 19.31 | 21.2x | `0.00e+00` |
| KNN | Mutual Info KSG-1 (30k) | 25.15 | 501.22 | 19.9x | `2.83e-15` |
| KNN | Sample Entropy (20k, m=2) | 17.21 | 190.07 | 11.0x | `0.00e+00` |
| KNN | KL Divergence WKV (3 x 30k) | 23.87 | 145.05 | 6.1x | `7.77e-16` |
| KNN | Differential Entropy (3 x 30k) | 13.59 | 77.49 | 5.7x | `3.11e-15` |
| Mixed | Mutual Info KNN (25k) | 16.80 | 89.27 | 5.3x | `2.62e-14` |
| Gaussian | PED (4 vars x 10k) | 85.41 | 110.17 | 1.3x | `9.77e-15` |

Run `python benchmarks/compare_bench.py` to regenerate `benchmarks/results.json`. Then run `python benchmarks/plot_benchmarks.py` with `ultraplot` to redraw the figure.

## Measure matrix

`x` marks measures ported from upstream `syntropy`. `+` marks measures that `jointly` adds. All 95 cells have unit and integration tests.

| Measure | Discrete | Gaussian | KNN | Neural | Mixed |
|---|:---:|:---:|:---:|:---:|:---:|
| Entropy | x | x | x | x | x |
| Conditional Entropy | x | x | + | x | x |
| Mutual Information | x | x | x | x | x |
| Conditional Mutual Information | x | x | x | x | + |
| Kullback-Leibler Divergence | x | x | x | x | + |
| Total Correlation | x | x | x | x | + |
| Dual Total Correlation | x | x | x | + | + |
| O-Information | x | x | x | + | + |
| S-Information | x | x | x | + | + |
| Co-Information | x | x | + | + | + |
| TSE Complexity | x | x | + | + | + |
| Partial Information Decomposition (PID) | x | x | + | + | + |
| Partial Entropy Decomposition (PED) | x | x | + | + | + |
| Generalized Information Decomposition (GID) | x | x | + | + | + |
| Integrated Information Decomposition (PhiID) | x | x | + | + | + |
| Information Rates (Temporal) | x | x | x / + | + | + |
| Connected Information | x | + | + | + | + |
| Alpha-Synergy Decomposition | x | + | + | + | + |
| I_dep Decomposition | + | x | + | + | + |

## Additions beyond syntropy

Each estimator adds measures that upstream `syntropy` left out:

1. Discrete adds exact `idep_partial_information_decomposition` on the 3-macro-variable dependency lattice. It computes the conditional-independence model analytically and fits the pairwise maximum-entropy model with iterative proportional fitting. On the binary AND gate, it matches James, Emenheiser, and Crutchfield (2018): `red = 0.0817`, `unq0 = unq1 = 0.2296`, and `syn = 0.2704` bits. Discrete also adds Lempel-Ziv dual total correlation, S-information, and O-information. The lattice module builds antichain lattices in code (up to `(4, 2)`) instead of shipping `.pickle` files.
2. Gaussian adds `constrained_maximum_entropy_covariance` using Speed and Kiiveri iterative proportional scaling, plus `connected_information`. It also adds all five alpha-synergy functions: `alpha_synergistic_entropy`, `partial_entropy_spectra`, `partial_kullback_leibler_spectra`, `partial_total_correlation_spectra`, and `partial_information_spectra`.
3. KNN adds shared-radius `conditional_entropy` and volume-bias-canceling `co_information`. For two variables, `co_information` matches KSG-1 mutual information to machine precision. For three variables, it matches KSG O-information. KNN also adds `description_complexity`, `tse_complexity`, `connected_information`, PED, PID (`mmi` and `ipm`), and PhiID (`mmi` and `ipm`). Its GID atoms sum to `kullback_leibler_divergence` exactly. It also includes `idep_partial_information_decomposition`, all five alpha-synergy spectra, and six delay-embedded KSG information rates.
4. Neural uses a pure-Rust normalizing flow with data standardization, monotonic warps, MADE affine autoregressive layers, analytical reverse-mode gradients, and AdamW. It adds standalone DTC, S-information, O-information, Co-information, description complexity, TSE complexity, and connected information. It also adds PED, PID, GID, PhiID, `I_dep`, all five alpha-synergy spectra, and six conditional-flow information rates.
5. Mixed fills all 16 open rows: CMI, chain-rule mixed KL divergence, multivariate MI, TSE complexity, and connected information. It also adds mixed PED, PID, GID, PhiID, `I_dep`, alpha-synergy, and mixed information rates. Every mixed measure supports `continuous_estimator` set to `"gaussian"`, `"knn"`, or `"neural"`.

## Fixes relative to upstream syntropy

When we compared `jointly` against upstream `syntropy`, we found and fixed three bugs in the upstream Python code:

- `gaussian.total_correlation(cov, idxs)` called `covariance_to_correlation(cov)` instead of `covariance_to_correlation(cov_)`. That returned the full-matrix total correlation whenever `idxs` named a subset of a non-unit-diagonal covariance matrix.
- `discrete.estimators.panzeri_treves_mutual_information` passed the original `idxs_x` and `idxs_y` after slicing `data`, rather than the local indices of the slice.
- `neural.multivariate_mi` allocated output buffers with `data.shape[0]` instead of `eval_data.shape[0]`, which crashed whenever `data_test` had a different length.

## Quick start

Discrete distribution measures return bits (`log2`), as in `syntropy`. Finite-sample discrete estimators, Gaussian, KNN, neural, and mixed measures return nats (`ln`).

```python
import numpy as np
import jointly as jt
from jointly.discrete.distributions import AND_DIST, XOR_DIST

# 1. Discrete O-information and exact I_dep (bits)
_, omega = jt.discrete.o_information(XOR_DIST)
idep_and = jt.discrete.idep_partial_information_decomposition(
    inputs=((0,), (1,)), target=(2,), joint_distribution=AND_DIST
)
print(f"XOR O-info: {omega:.3f} bits")
print("AND I_dep:", {k: round(v, 4) for k, v in idep_and.items()})

# 2. Gaussian connected information and alpha-synergy (nats)
rng = np.random.default_rng(0)
cov = np.array([[1.0, 0.6, 0.36], [0.6, 1.0, 0.6], [0.36, 0.6, 1.0]])
data = rng.multivariate_normal(np.zeros(3), cov, size=5000).T
ci = jt.gaussian.connected_information(cov)
_, pes = jt.gaussian.partial_entropy_spectra(data, cov=cov)

# 3. KNN Co-information and PID (nats)
_, co = jt.knn.co_information(data, k=5)
pid_knn = jt.knn.partial_information_decomposition(
    (0, 1), (2,), data, k=5, redundancy_function="mmi"
)

# 4. Pure-Rust neural normalizing flow (no PyTorch needed)
_, mi_neural = jt.neural.mutual_information((0,), (1,), data.T)

# 5. Mixed discrete-continuous higher-order synergy (nats)
d0 = rng.integers(0, 2, size=5000)
d1 = rng.integers(0, 2, size=5000)
c = (3.0 * (d0 ^ d1) + 0.5 * rng.standard_normal(5000))[None, :]
_, o_mixed = jt.mixed.o_information(
    np.vstack([d0, d1]), c, continuous_estimator="knn", k=5
)
```

## Installation and testing

Install a Rust toolchain (1.85+) and `maturin` to build from source.

```bash
# Build and install the Python package in release mode
maturin develop --release

# Run Rust unit tests (16 tests)
cargo test --release

# Run head-to-head comparison and full 19x5 matrix tests (28 tests)
python -m pytest tests/ -v
```

`jointly` also passes all 201 non-PyTorch tests from the upstream `syntropy` test suite.

## Credits and citation

`jointly` builds on the API design, test fixtures, and conventions of [`thosvarley/syntropy`](https://github.com/thosvarley/syntropy) by Thomas F. Varley. If you use `jointly` in published work, cite `syntropy` as well:

```bibtex
@software{syntropy,
  author = {Varley, Thomas F.},
  title = {Syntropy: Multivariate Information Theory for Python},
  url = {https://github.com/thosvarley/syntropy},
}
```

## License

MIT License.
