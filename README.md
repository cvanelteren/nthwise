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
  <a href="#references-and-citation"><img src="https://img.shields.io/badge/DOI-reserved-536277?style=flat&labelColor=290C56" alt="Zenodo DOI reserved" /></a>
</p>

`nthwise` is a fast multivariate information theory library in Rust with Python bindings. It estimates Shannon measures, higher-order interactions, partial information decompositions, and dynamical information flows on discrete, continuous, and mixed data.

The package supports discrete, Gaussian, k-nearest-neighbor (KNN), normalizing flow (neural), and mixed discrete-continuous estimators. The core numerical kernels compile to native Rust with Rayon parallelism. The neural backend trains normalizing flows in pure Rust and needs no PyTorch installation.

The [measure audit](MEASURE_AUDIT.md) gives equations, paper references, corrections and limitations for each backend. The [Lean project](formal/README.md) verifies identities used in the audit.

## Benchmarks

The [interactive charts](https://cvanelteren.github.io/nthwise/#speedups) show each task and both run times. The [benchmark notes](benchmarks/README.md) describe the inputs and how to repeat the measurements.

<!-- start generated CPU benchmarks -->
On an AMD Ryzen 9 4900HS with 16 Rayon threads, the median speedup for nthwise 0.3.0 was **65.4×** across 9 comparisons with dit 2.4 and **26.7×** across 13 comparisons with syntropy. Each ratio compares median times over 20 rounds after warmup. The largest absolute difference was 8.97e-08.

<p align="center">
  <img src="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/benchmarks_cpu.png" alt="Median CPU times for nthwise versus dit and syntropy on log scales. Every task falls below the equal-time line. The table below gives all timings." width="100%" />
</p>

Each square compares the same task in both libraries. Below the equal-time line, nthwise took less time. The lighter lines mark 10× and 100× speedups. The dotted line and Pearson’s *r* describe the linear fit and correlation of the log runtimes. Some tasks have nearly identical timings and overlap.

<details>
<summary>CPU timings and numerical differences from 2026-12-12 (UTC)</summary>

Compared with [dit 2.4](benchmarks/results_dit.json)

| Task | nthwise (ms) | dit (ms) | Speedup | Max. absolute difference |
|---|---:|---:|---:|---:|
| PID I_dep (3 vars, IPF) | 0.0310 | 18.8635 | 608.98× | 2.93e-12 |
| PID I_pm (3 → 1, 18 atoms) | 0.2525 | 124.6372 | 493.59× | 2.02e-16 |
| Connected Info (4 vars, IPF) | 0.0429 | 19.1590 | 446.40× | 1.29e-10 |
| PID I_sx (3 → 1, 18 atoms) | 0.2285 | 74.6117 | 326.55× | 2.29e-16 |
| PID I_min (3 → 1, 18 atoms) | 0.1225 | 8.0104 | 65.38× | 2.22e-16 |
| PID I_min (4 → 1, 166 atoms) | 3.2406 | 165.0144 | 50.92× | 2.49e-16 |
| PID I_mmi (4 → 1, 166 atoms) | 3.4879 | 169.3466 | 48.55× | 2.42e-16 |
| O-Information (6 vars) | 0.1646 | 7.7863 | 47.31× | 2.78e-16 |
| TSE Complexity (6 vars) | 0.3446 | 14.5002 | 42.08× | 6.66e-16 |

Compared with [syntropy f6ca750](benchmarks/results.json)

| Task | nthwise (ms) | syntropy (ms) | Speedup | Max. absolute difference |
|---|---:|---:|---:|---:|
| Simulated Annealing (8 vars) | 0.1480 | 49.6485 | 335.52× | 0 |
| PhiID i_sx (4 vars, 16 atoms) | 0.2296 | 12.7028 | 55.33× | 3.76e-16 |
| O-Information KSG (3 × 30k) | 60.9223 | 3171.5695 | 52.06× | 1.57e-15 |
| Mutual Info KSG-1 (30k) | 18.3871 | 853.8024 | 46.43× | 2.83e-15 |
| O-Info Rate (3 × 500k CSD) | 49.0262 | 2007.4323 | 40.95× | 9.71e-17 |
| PED h_sx (4 vars, 166 atoms) | 5.1509 | 140.0909 | 27.20× | 7.36e-16 |
| Connected Info (4 vars, IPF) | 0.0405 | 1.0810 | 26.67× | 8.97e-08 |
| Lempel-Ziv TC (3 × 8k) | 1.0973 | 27.8438 | 25.38× | 0 |
| Sample Entropy (20k, m=2) | 19.9949 | 267.3321 | 13.37× | 0 |
| Differential Entropy (3 × 30k) | 20.7659 | 275.9532 | 13.29× | 4.00e-15 |
| KL Divergence WKV (3 × 30k) | 37.7248 | 425.7955 | 11.29× | 3.89e-16 |
| Mutual Info KNN (25k) | 28.5294 | 158.4141 | 5.55× | 2.58e-14 |
| PED (4 vars × 10k) | 105.6866 | 152.9580 | 1.45× | 8.44e-15 |

Standalone tasks without a reference implementation in this suite

| Task | nthwise (ms) |
|---|---:|
| ePID network (8 × 25k) | 132.78 |
| Information impact (10 × 20k, 16 lags) | 261.22 |

</details>
<!-- end generated CPU benchmarks -->

In a [separate comparison with v0.2.0](benchmarks/revisions/README.md), the sum of median times for 21 CPU tasks fell from 362.1 to 220.1 ms. The optimized code ran faster on 17 of those tasks. The five nearest-neighbor tasks accounted for most of the savings.

### GPU sample entropy

The [optional GPU counter](https://cvanelteren.github.io/nthwise/tutorials/gpu/) computes sample entropy and cross-sample entropy for one-dimensional signals with length-two templates and the maximum norm. The standard installation uses the CPU.

For a 100,000-sample signal, the RTX 2060 Max-Q took 15.4 ms after setup and the CPU took 29.9 ms with the same algorithm. Including setup, the GPU first finished ahead after 19 signals of that length in the [batch experiment](benchmarks/GPU.md#when-does-the-gpu-save-time). For a single short signal, use the CPU.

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

Install from PyPI or build from a checkout with Rust and `maturin` in an activated virtual environment.

```bash
# Install from PyPI
pip install nthwise

# Or build from source in release mode
maturin develop --release --locked

# To enable the experimental GPU counter in a source build
maturin develop --release --locked --features python,gpu --bindings pyo3

# Run Rust unit tests
cargo test --release

# Run Python verification tests and report optional dependencies
python -m pytest tests/ -v -rs

# Alternatively, run the suite and check public Python function coverage
python tests/check_measure_coverage.py -q -rs
```

The verification suite includes independent finite-law, density, distance and spectral calculations. Comparisons with `dit` and `syntropy` run when available. The [verification notes](MEASURE_AUDIT.md#verification) explain the difference from the upstream Chao–Shen test.

Local builds take the package version from `Cargo.toml`. When publishing a tagged release such as `v1.2.3`, the [PyPI workflow](.github/workflows/publish-pypi.yml) sets the Cargo version and lockfile in the build checkout from the tag. Maturin uses that version for the source archive and wheels. In Python, `nthwise.__version__` reads the installed distribution metadata.

## References and citation

If you publish results computed with nthwise, please cite the version you used and the original papers describing the measures.

Zenodo has reserved the DOI below for 0.3.1. It will resolve once the archive is public.

> van Elteren, Casper (2026). *nthwise: High-Speed Multivariate Information Theory in Rust and Python* (version 0.3.1). Zenodo. `10.5281/zenodo.25145877`

The [citation file](CITATION.cff) contains the metadata. Starting with 0.3.1, the Python helper returns a citation for the installed version and works offline.

```python
import nthwise

print(nthwise.cite())        # BibTeX
print(nthwise.cite("text"))  # Plain text
```

The [project paper](paper/paper.md) describes the library and its original benchmarks.

`nthwise` implements methods from the papers below and follows API patterns from [`syntropy`](https://github.com/thosvarley/syntropy) and [`dit`](https://github.com/dit/dit).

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
