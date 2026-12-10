---
title: "jointly: High-Speed Multivariate Information Theory in Rust and Python"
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
license: MIT
repository: https://github.com/cvanelteren/jointly
---

# jointly: High-Speed Multivariate Information Theory in Rust and Python

## Summary

`jointly` is an open-source library for multivariate information theory written in Rust with PyO3 Python bindings. Complex network, neuroscience, and psychopathology studies need higher-order interaction metrics, partial information decompositions (PID), and dynamical information flows. Existing Python packages such as `dit` and `syntropy` offer expressive APIs. Pure-Python lattice traversals, iterative proportional fitting (IPF), and nearest-neighbor estimators still create CPU bottlenecks at empirical scales.

`jointly` compiles every numerical core to native Rust with multi-core Rayon parallelism and keeps a clean NumPy-based Python API. It implements 21 information-theoretic measures across 5 estimator families: discrete, Gaussian, k-nearest-neighbor, pure-Rust normalizing flow, and mixed discrete-continuous. That covers 105 tested measure-estimator combinations. Beyond standard Shannon and multivariate quantities, `jointly` includes native dynamical Information Impact and Asymptotic Information (`jointly.impact`) and scalable Embedding-based PID (`jointly.epid`).

## Architecture and Key Capabilities

- **Unified multi-estimator core:** All 5 backends share consistent semantics and return exact analytical or finite-sample estimates. The neural module trains affine autoregressive normalizing flows with analytical reverse-mode gradients and AdamW directly in Rust. Users need no PyTorch installation.
- **Exact algebraic lattices and IPF solvers:** `jointly` builds antichain redundancy lattices in Rust (up to 4 inputs and `(4, 2)` product lattices for PhiID) and applies fast Mobius transforms. Constrained maximum-entropy solvers use native discrete IPF and Gaussian Speed-Kiiveri iterative proportional scaling for Connected Information and `I_dep`.
- **Dynamical network flows (`jointly.impact`):** Implements Integrated Mutual Information ($\mu_i$), Asymptotic Information ($\omega_i$), and interventional Causal Impact ($\Gamma$) from van Elteren, Quax, and Sloot (2022, 2024). It also provides Panzeri-Treves bias correction, exact Markov transition-matrix propagation, and macrostate-partitioned node roles $r_i = \max_{\langle S \rangle} \mu^*(s_i \mid \langle S \rangle) - \max_{\langle S \rangle} \omega^*(s_i)$. A bound-constrained variable-projection solver fits double-exponential decay curves in parallel.
- **Scalable ePID (`jointly.epid`):** Implements the deterministic two-phase Agglomerative Conditional Information Bottleneck (ACIB) from Hourican, Dignum, Quax, and Roy (2026). ACIB compresses each multivariate remainder into a compact discrete proxy before parallel two-source PID runs on all $p(p-1)$ directed pairs. It supports `mmi`, `imin`, `irr`, `ipm`, `isx`, and `idep` redundancy, target-entropy shares, and normalized CMI.

## Performance and Verification

![jointly CPU speedups over dit and syntropy](../assets/benchmarks_speedup.png)

We benchmarked `jointly` on CPU against `dit` (v2.4) and `syntropy` on the same inputs and verified numerical parity across every workload:

| Comparison | Tasks | Speedup Range | Median Speedup | Max Absolute Difference |
|---|---:|---:|---:|---:|
| `jointly` vs. `dit` v2.4 (discrete & PID) | 9 | `32.5x` - `490.1x` | `66.1x` | `<= 7.77e-16` (closed-form), `<= 8.95e-8` (IPF) |
| `jointly` vs. `syntropy` (discrete, Gaussian, KNN, mixed) | 13 | `1.3x` - `311.4x` | `21.2x` | `<= 2.62e-14` |

Headline speedups reach **490.1x** over `dit` on 3-source `I_pm` PID (`0.23 ms` vs. `111.28 ms`) and **327.9x** on 4-variable Connected Information (`0.05 ms` vs. `16.56 ms`). `jointly` also runs **313.3x** faster than `dit` on `I_dep` PID (`0.04 ms` vs. `13.28 ms`), **242.9x** faster on `I_sx` PID (`0.26 ms` vs. `62.33 ms`), and **56.1x** faster on 4-source 166-atom `I_min` PID (`2.49 ms` vs. `139.81 ms`). Against `syntropy`, Gaussian simulated annealing runs **311.4x** faster (`0.10 ms` vs. `29.88 ms`). At network scale, `jointly.epid.epid_network` processes all 56 directed pairs of an 8-variable dataset ($N = 25{,}000$) in **88.6 ms**. `jointly.discrete.information_impact` processes 10 variables ($N = 20{,}000$, 16 lags) in **72.8 ms**.

A test suite of 21 Rust unit tests and 60 Python tests verifies correctness across all estimators. The suite checks analytical gates (XOR, AND, RDN, COPY, and UNQ), closed-form equicorrelated Gaussian formulas, Markov conditional independence, and Gauss-Hermite mixed mutual information. It also verifies Glauber kinetic Ising detailed-balance and data-processing theorems alongside Hourican et al.'s Appendix J and Figure 1 models. Finally, it checks exact `dit` v2.4 parity and passes all 201 non-PyTorch `syntropy` tests.

## Availability

We release the source code, benchmarks, and test suite under the MIT License at [https://github.com/cvanelteren/jointly](https://github.com/cvanelteren/jointly).

## References

- Hourican, C., Dignum, E., Quax, R., & Roy, D. (2026). Scalable partial information decomposition for symptom networks via supervised embeddings. *arXiv:2609.13203*.

- James, R. G., Ellison, C. J., & Crutchfield, J. P. (2018). dit: a Python package for discrete information theory. *Journal of Open Source Software*, 3(25), 738. https://doi.org/10.21105/joss.00738

- van Elteren, C., Quax, R., & Sloot, P. M. A. (2022). Dynamic importance of network nodes is poorly predicted by static structural features. *Physica A*, 593, 126889. https://doi.org/10.1016/j.physa.2022.126889

- van Elteren, C., Quax, R., & Sloot, P. M. A. (2024). Cascades Towards Noise-Induced Transitions on Networks Revealed Using Information Flows. *Entropy*, 26(12), 1050. https://doi.org/10.3390/e26121050

- Varley, T. F. Syntropy: Multivariate Information Theory for Python. https://github.com/thosvarley/syntropy
