---
title: "nthwise: Multivariate Information Theory in Rust and Python"
authors:
  - name: Casper van Elteren
    affiliation: Computational Science Lab, University of Amsterdam
date: 2026-12-10
keywords:
  - information theory
  - partial information decomposition
  - higher-order interactions
  - complex networks
  - rust
  - python
license: Apache-2.0
repository: https://github.com/cvanelteren/nthwise
---

# nthwise: Multivariate Information Theory in Rust and Python

## Summary

`nthwise` is an open-source library for multivariate information theory in Rust with PyO3 Python bindings. Studies in complex networks, neuroscience, and psychopathology use higher-order interaction measures, partial information decompositions (PID), and dynamical information flows. Existing Python packages such as `dit` and `syntropy` have clean interfaces. Pure-Python lattice traversals, iterative proportional fitting (IPF), and nearest-neighbor searches still create CPU bottlenecks on real datasets.

`nthwise` compiles its core numerical kernels to native Rust with Rayon parallelism and exposes a NumPy-based Python API. It implements 21 measures across 5 estimator backends for discrete, Gaussian, k-nearest-neighbor, pure-Rust normalizing flow, and mixed discrete-continuous estimation. Together these cover 105 tested measure-estimator combinations. In addition to Shannon and multivariate measures, `nthwise` includes dynamical Information Impact and Asymptotic Information (`nthwise.impact`) and scalable Embedding-based PID (`nthwise.epid`).

## Architecture and capabilities

- The 5 backends return analytical values or finite-sample estimates. For example, the discrete backend computes Connected Information from constrained maximum-entropy distributions, while the nearest-neighbor backend estimates the contributions above order two using discretized data. The neural module trains affine autoregressive normalizing flows with analytical reverse-mode gradients and AdamW directly in Rust. Users need no PyTorch installation.
- `nthwise` builds antichain redundancy lattices in Rust (up to 4 inputs and `(4, 2)` product lattices for PhiID) and runs fast Mobius transforms. The maximum-entropy solvers for Connected Information and `I_dep` use discrete IPF or Gaussian Speed-Kiiveri iterative proportional scaling, with direct solutions for some constraints.
- `nthwise.impact` implements Integrated Mutual Information ($\mu_i$), Asymptotic Information ($\omega_i$), and interventional Causal Impact ($\Gamma$) from van Elteren, Quax, and Sloot (2022, 2024). It includes Panzeri-Treves bias correction, exact Markov transition-matrix propagation, and macrostate-partitioned node roles $r_i = \max_{\langle S \rangle} \mu^*(s_i \mid \langle S \rangle) - \max_{\langle S \rangle} \omega^*(s_i)$. A bound-constrained variable-projection solver fits double-exponential decay curves in parallel. The discrete horizons sum information at unit time steps, while the default integrates the fitted transient over continuous time.
- `nthwise.epid` implements the deterministic two-phase Agglomerative Conditional Information Bottleneck (ACIB) from Hourican, Dignum, Quax, and Roy (2026). ACIB compresses each multivariate remainder into a compact discrete proxy before parallel two-source PID runs on all $p(p-1)$ directed pairs. It supports `mmi`, `imin`, `irr`, `ipm`, `isx`, and `idep` redundancy, target-entropy shares, and normalized CMI.

## Performance and verification

![nthwise CPU speedups over dit and syntropy](../assets/benchmarks_speedup.png)

We benchmarked `nthwise` on CPU against `dit` (v2.4) and `syntropy` on the same inputs and checked numerical agreement on every workload. The timings and numerical differences below predate the corrections to the estimators described in the [measure audit](../MEASURE_AUDIT.md).

| Comparison | Tasks | Speedup Range | Median Speedup | Max Absolute Difference |
|---|---:|---:|---:|---:|
| `nthwise` vs. `dit` v2.4 (discrete and PID) | 9 | `32.5x` to `490.1x` | `66.1x` | `<= 7.77e-16` (closed-form), `<= 8.95e-8` (IPF) |
| `nthwise` vs. `syntropy` (discrete, Gaussian, KNN, mixed) | 13 | `1.3x` to `311.4x` | `21.2x` | `<= 2.62e-14` |

Peak speedups over `dit` reach 490.1x on 3-source `I_pm` PID (`0.23 ms` vs. `111.28 ms`) and 327.9x on 4-variable Connected Information (`0.05 ms` vs. `16.56 ms`). `nthwise` also runs 313.3x faster than `dit` on `I_dep` PID (`0.04 ms` vs. `13.28 ms`), 242.9x faster on `I_sx` PID (`0.26 ms` vs. `62.33 ms`), and 56.1x faster on 4-source 166-atom `I_min` PID (`2.49 ms` vs. `139.81 ms`). Against `syntropy`, Gaussian simulated annealing runs 311.4x faster (`0.10 ms` vs. `29.88 ms`). At network scale, `nthwise.epid.epid_network` runs on all 56 directed pairs of an 8-variable dataset ($N = 25{,}000$) in 88.6 ms. `nthwise.discrete.information_impact` runs on 10 variables ($N = 20{,}000$, 16 lags) in 72.8 ms.

Rust and Python tests check the implementation against the mathematical definitions across all estimators. The suite tests analytical gates (XOR, AND, RDN, COPY, and UNQ), closed-form equicorrelated Gaussian formulas, Markov conditional independence, and Gauss-Hermite mixed mutual information. It checks Glauber kinetic Ising detailed-balance and data-processing theorems alongside Hourican et al.'s Appendix J and Figure 1 models. Numerical comparisons with `dit` v2.4 use tolerances for iterative fits. Of the 201 non-PyTorch `syntropy` tests, 200 pass. The remaining test assumes that the Chao-Shen estimate equals the empirical entropy when no singleton occurs, although the probability of observing a category can still be less than one.

## Availability

We release the source code, benchmarks, and test suite under the Apache-2.0 License at [https://github.com/cvanelteren/nthwise](https://github.com/cvanelteren/nthwise).

## References

- Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026). Scalable partial information decomposition for symptom networks via supervised embeddings. *arXiv:2609.13203*.

- James, R. G., Ellison, C. J., & Crutchfield, J. P. (2018). dit: a Python package for discrete information theory. *Journal of Open Source Software*, 3(25), 738. https://doi.org/10.21105/joss.00738

- van Elteren, C., Quax, R., & Sloot, P. M. A. (2022). Dynamic importance of network nodes is poorly predicted by static structural features. *Physica A*, 593, 126889. https://doi.org/10.1016/j.physa.2022.126889

- van Elteren, C., Quax, R., & Sloot, P. M. A. (2024). Cascades Towards Noise-Induced Transitions on Networks Revealed Using Information Flows. *Entropy*, 26(12), 1050. https://doi.org/10.3390/e26121050

- Varley, T. F. Syntropy: Multivariate Information Theory for Python. https://github.com/thosvarley/syntropy
