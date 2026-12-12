<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/banner_dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/banner_light.svg" />
    <img alt="nthwise: Multivariate information theory in Rust and Python" src="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/banner_light.svg" width="560" />
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/nthwise/"><img src="https://img.shields.io/pypi/v/nthwise?style=flat&color=FD5F00&labelColor=290C56&logo=pypi&logoColor=white" alt="PyPI" /></a>
  <a href="https://crates.io/crates/nthwise"><img src="https://img.shields.io/crates/v/nthwise?style=flat&color=FD5F00&labelColor=290C56&logo=rust&logoColor=white" alt="crates.io" /></a>
  <a href="https://nthwise.readthedocs.io"><img src="https://img.shields.io/readthedocs/nthwise?style=flat&labelColor=290C56&logo=readthedocs&logoColor=white" alt="Documentation" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.9+" /></a>
  <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-1.85+-FD5F00?style=flat&logo=rust&logoColor=white" alt="Rust 1.85+" /></a>
  <a href="https://github.com/cvanelteren/nthwise/pulls"><img src="https://img.shields.io/badge/PRs-welcome-FD5F00?style=flat&logo=github" alt="PRs Welcome" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/cvanelteren/nthwise.svg?style=flat&color=808080" alt="License: MIT" /></a>
</p>

`nthwise` is a fast multivariate information theory library in Rust with Python bindings. It estimates Shannon measures, higher-order interactions, partial information decompositions, and dynamical information flows on discrete, continuous, and mixed data.

The package supports discrete, Gaussian, k-nearest-neighbor (KNN), normalizing flow (neural), and mixed discrete-continuous estimators. The core numerical kernels compile to native Rust with Rayon parallelism. The neural backend trains normalizing flows in pure Rust and needs no PyTorch installation.

The [measure audit](MEASURE_AUDIT.md) gives equations, paper references, corrections and limitations for each backend. The [Lean project](formal/README.md) verifies identities used in the audit.

## Benchmarks

<p align="center">
  <img src="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/benchmarks_speedup.png" alt="nthwise CPU speedups over dit and syntropy" width="100%" />
</p>

We benchmarked `nthwise` against [`dit`](https://github.com/dit/dit) (v2.4) and [`syntropy`](https://github.com/thosvarley/syntropy) on the same inputs. The figure, timings and differences below reflect the [original dit results](benchmarks/results_dit.json) and [original syntropy results](benchmarks/results.json). These predate the estimator corrections. See the [current numerical comparisons](MEASURE_AUDIT.md#verification) for the audited revision.

- Against `dit` (9 discrete and PID tasks), `nthwise` runs 32.5x to 490.1x faster. Closed-form measures agree within `7.77e-16` bits, and iterative proportional fitting (IPF) measures agree within `8.95e-8` bits.
- Against `syntropy` (13 discrete, Gaussian, KNN, and mixed tasks), `nthwise` runs 1.3x to 311.4x faster. Every result agrees within `2.62e-14`.
- At network scale, full 8-variable `ePID` (56 ordered pairs, 25,000 samples, ACIB compression) runs in 88.6 ms. Discrete Information Impact on 10 variables (20,000 samples, 16 lags) runs in 72.8 ms.

The [experimental GPU benchmark](benchmarks/GPU.md#when-does-the-gpu-save-time) compares sample entropy on the same counting algorithm across devices. The largest savings came from reusing a GPU for long signals.

<details>
<summary>Full benchmark tables (dit and syntropy)</summary>

### Comparison with `dit` (v2.4)

| Task | nthwise (ms) | dit (ms) | Speedup | Max abs diff |
|---|---:|---:|---:|---:|
| PID `I_pm` (3->1, 18 atoms) | 0.23 | 111.28 | 490.1x | `2.14e-16` |
| Connected Info (4 vars, IPF) | 0.05 | 16.56 | 327.9x | `8.95e-08` |
| PID `I_dep` (3 vars, IPF) | 0.04 | 13.28 | 313.3x | `5.75e-08` |
| PID `I_sx` (3->1, 18 atoms) | 0.26 | 62.33 | 242.9x | `3.40e-16` |
| PID `I_min` (3->1, 18 atoms) | 0.11 | 7.20 | 66.1x | `1.39e-17` |
| PID `I_min` (4->1, 166 atoms) | 2.49 | 139.81 | 56.1x | `5.55e-17` |
| PID `I_mmi` (4->1, 166 atoms) | 2.90 | 147.57 | 50.9x | `1.67e-16` |
| O-Information (6 vars) | 0.15 | 5.41 | 36.9x | `0.00e+00` |
| TSE Complexity (6 vars) | 0.32 | 10.25 | 32.5x | `7.77e-16` |

### Comparison with `syntropy`

| Estimator | Task | nthwise (ms) | syntropy (ms) | Speedup | Max abs diff |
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

Run `python benchmarks/compare_dit.py` and `python benchmarks/compare_bench.py` to rebuild the JSON tables. Run `python benchmarks/plot_benchmarks.py` with `ultraplot` to redraw the chart.

</details>

## Supported measures

“Yes” indicates an available estimator. The [audit](MEASURE_AUDIT.md#coverage) distinguishes direct formulas, numerical solutions and approximations.

- Discrete probability tables, ePID and discrete impact use bits. The finite-sample routines in `discrete.estimators` and the continuous and mixed backends use nats.
- For the unit-step impact sums in the papers use `horizon="discrete_infinite"` or `"discrete_finite"`. The default `"infinite"` integrates a fitted transient over continuous time.
- For multimodal mixed data, `continuous_estimator="gaussian_mixture"` marginalizes class-conditional Gaussian densities. The pooled `"gaussian"` approximation can overestimate MI.
- KNN, neural and mixed connected-information and `I_dep` profiles can use discretization or resampling. See the audit for the calibration and interpretation of these estimates.

| Measure | Discrete | Gaussian | KNN | Neural | Mixed |
|---|:---:|:---:|:---:|:---:|:---:|
| Entropy | Yes | Yes | Yes | Yes | Yes |
| Conditional Entropy | Yes | Yes | Yes | Yes | Yes |
| Mutual Information | Yes | Yes | Yes | Yes | Yes |
| Conditional Mutual Information | Yes | Yes | Yes | Yes | Yes |
| Kullback-Leibler Divergence | Yes | Yes | Yes | Yes | Yes |
| Total Correlation | Yes | Yes | Yes | Yes | Yes |
| Dual Total Correlation | Yes | Yes | Yes | Yes | Yes |
| O-Information | Yes | Yes | Yes | Yes | Yes |
| S-Information | Yes | Yes | Yes | Yes | Yes |
| Co-Information | Yes | Yes | Yes | Yes | Yes |
| TSE Complexity | Yes | Yes | Yes | Yes | Yes |
| Partial Information Decomposition (PID) | Yes | Yes | Yes | Yes | Yes |
| Partial Entropy Decomposition (PED) | Yes | Yes | Yes | Yes | Yes |
| Generalized Information Decomposition (GID) | Yes | Yes | Yes | Yes | Yes |
| Integrated Information Decomposition (PhiID) | Yes | Yes | Yes | Yes | Yes |
| Connected Information | Yes | Yes | Yes | Yes | Yes |
| Alpha-Synergy Decomposition | Yes | Yes | Yes | Yes | Yes |
| `I_dep` Decomposition | Yes | Yes | Yes | Yes | Yes |
| Information Rates (Temporal) | Yes | Yes | Yes | Yes | Yes |
| Information Impact ($\mu_i$) | Yes | Yes | Yes | Yes | Yes |
| Asymptotic Information ($\omega_i$) | Yes | Yes | Yes | Yes | Yes |

## Installation and testing

Install from PyPI, or build from source with Rust (1.85+) and `maturin`:

```bash
# Install from PyPI
pip install nthwise

# Or build from source in release mode
maturin develop --release

# Run Rust unit tests
cargo test --release

# Run Python verification tests and report optional dependencies
python -m pytest tests/ -v -rs

# Alternatively, run the suite and check public Python function coverage
python tests/check_measure_coverage.py -q -rs
```

The verification suite includes independent finite-law, density, distance and spectral calculations. Comparisons with `dit` and `syntropy` run when available. The [verification notes](MEASURE_AUDIT.md#verification) explain the difference from the upstream Chao–Shen test.

## References and citation

A Zenodo release and DOI for `nthwise` will follow with `v0.1.0` (draft note in [paper/paper.md](paper/paper.md)).

`nthwise` implements methods from the papers below and follows API patterns from [`syntropy`](https://github.com/thosvarley/syntropy) and [`dit`](https://github.com/dit/dit). Cite the matching papers when you use these measures:

```bibtex
@article{vanelteren2022dynamic,
  author = {van Elteren, Casper and Quax, Rick and Sloot, Peter M. A.},
  title = {Dynamic importance of network nodes is poorly predicted by static structural features},
  journal = {Physica A: Statistical Mechanics and its Applications},
  volume = {593},
  pages = {126889},
  year = {2022},
  doi = {10.1016/j.physa.2022.126889},
}

@article{vanelteren2024cascades,
  author = {van Elteren, Casper and Quax, Rick and Sloot, Peter M. A.},
  title = {Cascades Towards Noise-Induced Transitions on Networks Revealed Using Information Flows},
  journal = {Entropy},
  volume = {26},
  number = {12},
  pages = {1050},
  year = {2024},
  doi = {10.3390/e26121050},
}

@article{hourican2026epid,
  author = {Hourican, Cillian and Dignum, Eric and Quax, Rick and Roy, Debraj},
  title = {Scalable partial information decomposition for symptom networks via supervised embeddings},
  journal = {arXiv preprint arXiv:2609.13203},
  year = {2026},
}

@article{james2018dit,
  author = {James, Ryan G. and Ellison, Christopher J. and Crutchfield, James P.},
  title = {dit: a Python package for discrete information theory},
  journal = {Journal of Open Source Software},
  volume = {3},
  number = {25},
  pages = {738},
  year = {2018},
  doi = {10.21105/joss.00738},
}

@software{varley_syntropy,
  author = {Varley, Thomas F.},
  title = {Syntropy: Multivariate Information Theory for Python},
  url = {https://github.com/thosvarley/syntropy},
}
```

## License

MIT License.
