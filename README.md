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
  <a href="https://pepy.tech/projects/nthwise"><img src="https://static.pepy.tech/personalized-badge/nthwise?period=total&amp;units=none&amp;left_color=black&amp;right_color=orange&amp;left_text=Downloads" alt="Total PyPI downloads" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/cvanelteren/nthwise.svg?style=flat&color=808080" alt="License: MIT" /></a>
  <a href="https://doi.org/10.5281/zenodo.25145876"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25145876.svg" alt="Zenodo archive" /></a>
</p>

**nthwise** is a Rust and Python library for multivariate information theory. Measure how much information variables share, separate redundancy from synergy, and trace information flow through networks. It works with discrete, continuous and mixed data.

```bash
pip install nthwise
```

[Tutorials](https://cvanelteren.github.io/nthwise/tutorials/) — [Python API](https://cvanelteren.github.io/nthwise/api/) — [Rust API](https://docs.rs/nthwise/) — [Measure definitions](MEASURE_AUDIT.md) — [Lean proofs](formal/README.md)

## Benchmarks

<!-- start generated CPU benchmarks -->
<a href="https://cvanelteren.github.io/nthwise/?view=dit#speedups">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/benchmarks_cpu_dark.png?v=adb6d38267cd" />
    <img src="https://raw.githubusercontent.com/cvanelteren/nthwise/main/assets/benchmarks_cpu.png?v=0ed72320c841" alt="Speedups over dit for 9 CPU tasks, with nthwise time per call in parentheses" width="100%" />
  </picture>
</a>

On an AMD Ryzen 9 4900HS with 16 threads, nthwise achieved median speedups of **409.3×** over dit (9 tasks) and **26.6×** over syntropy (13 tasks). We timed each task over 20 rounds on identical inputs.

[Release build benchmarks over 12 rounds](https://cvanelteren.github.io/nthwise/#release-benchmarks) — From v0.4.0 to v0.4.5, the 6 discrete PID tasks together ran **1.05× faster**. The full 21-task CPU suite took **6.7% less time** (194.0 ms → 181.0 ms).
<!-- end generated CPU benchmarks -->

[Speedup vs dit](https://cvanelteren.github.io/nthwise/?view=dit#speedups) — [Speedup vs syntropy](https://cvanelteren.github.io/nthwise/?view=syntropy#speedups) — [Run times](https://cvanelteren.github.io/nthwise/?view=runtime#speedups)

## GPU support

<!-- start generated GPU benchmarks -->
The default installation runs on the CPU. The [optional GPU backend](https://cvanelteren.github.io/nthwise/tutorials/gpu/) computes sample entropy and cross-sample entropy with length-two templates. The CPU finished first for one signal. For 64 consecutive signals of 100,000 samples each, sample entropy took **1.36 s** on an RTX 2060 Max-Q and **2.42 s** on the CPU, including setup on both. [See when setup pays off](https://cvanelteren.github.io/nthwise/#gpu-sample-entropy).
<!-- end generated GPU benchmarks -->

## Example

Neither input alone predicts the output of XOR. Together they determine the output, giving one bit of synergy.

```python
from nthwise import discrete

xor = {(x, y, x ^ y): 0.25 for x in (0, 1) for y in (0, 1)}
pid = discrete.idep_partial_information_decomposition(((0,), (1,)), (2,), xor)
print(pid["syn"])  # 1.0
```

## Citation

<!-- start generated release citation -->
Please cite [nthwise 0.4.5 on GitHub](https://github.com/cvanelteren/nthwise/releases/tag/v0.4.5) and the [original papers for the measures you use](MEASURE_AUDIT.md).

```bibtex
@software{nthwise-0.4.5,
  author = {van Elteren, Casper},
  title = {{nthwise: High-Speed Multivariate Information Theory in Rust and Python}},
  version = {0.4.5},
  year = {2026},
  url = {https://github.com/cvanelteren/nthwise/releases/tag/v0.4.5}
}
```
<!-- end generated release citation -->

In Python, `nthwise.cite()` returns BibTeX and `nthwise.cite("text")` returns plain text.
