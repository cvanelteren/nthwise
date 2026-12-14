# Benchmarks

The [interactive charts](https://cvanelteren.github.io/nthwise/#speedups) read the [dit results](results_dit.json) and [syntropy results](results.json) at build time. The [release comparison](revisions/README.md) measures changes in startup, discrete PID and Gaussian O-information on the same machine. The [GPU experiment](GPU.md) compares devices using the same sample entropy algorithm.

## CPU comparisons

Each task uses the same fixed input for nthwise and its reference library. We time calls from Python after generating the inputs. Each implementation runs twice before measurement. The second call estimates how many calls to batch, aiming for at least 2 ms and limiting each batch to 100 calls. We alternate which implementation runs first. The JSON files record the number of calls in each batch and the time per call in milliseconds for every round.

For each task we divide the median reference time by the median nthwise time. A speedup of 2× means nthwise took half the time. The headline number for a library is the median of its task ratios. This gives each task equal weight. The [separate comparison across revisions](revisions/README.md) sums task times to show the cost of running the suite.

The [README figure](../assets/benchmarks_cpu.svg) shows the default [dit view](https://cvanelteren.github.io/nthwise/?view=dit#speedups). The [syntropy view](https://cvanelteren.github.io/nthwise/?view=syntropy#speedups) and [paired run times](https://cvanelteren.github.io/nthwise/?view=runtime#speedups) use the same recorded measurements. The numbers in parentheses give the median nthwise time per call.

We compare the last results of both batches in every round and report the largest absolute difference in the units of the measure. The scripts reject mismatched shapes, missing atoms, nonfinite results and differences over `1e-10`, allowing `1e-6` for iterative proportional fitting. Those thresholds check the chosen fixtures. They do not bound the error on other inputs.

- For the Gaussian O-information rate, both calculations average every bin of the two-sided periodic spectrum. We use syntropy’s spectrum because its scalar integral omits the wraparound interval.
- The annealing task uses an eight-dimensional identity covariance and compares the objective value. All candidate subsets tie on this input. Its speedup is specific to this simple search.
- The ePID network and information impact timings have no matching reference task in this suite. We report their times separately and leave both out of the speedup summaries.
- The sample entropy comparison with syntropy uses the default CPU KD-tree. The GPU experiment uses a separate rank counter on both devices.

## How much did timing vary?

For v0.4.0 we ran the suites separately from each other, builds and tests. The charts include the middle 50% of each set of timings in the expandable table. We repeated the complete suite with six Rayon workers and restricted both libraries to the same six physical cores.

| Setup | Median versus dit | Median versus syntropy |
|---|---:|---:|
| 16 threads, default CPU affinity | [425.4×](results_dit.json) | [27.9×](results.json) |
| Six physical cores | [432.1×](six-cores/results_dit.json) | [27.2×](six-cores/results.json) |

Both sets use the same distributions, machine and versions. Background activity varied. To repeat the second run on this machine, set `RAYON_NUM_THREADS=6` and prefix both benchmark commands with `taskset -c 2,4,6,8,10,12`. Choose the CPU list for your machine.

The JSON files also contain process CPU time per call in `nthwise_cpu_rounds_ms` and `baseline_cpu_rounds_ms`. CPU time sums across all threads and can exceed elapsed time. All speedups use elapsed time. In the 16-thread dit run, other work used an estimated 1.85 of 16 logical CPUs on average. For the syntropy run the estimate was 1.88. These estimates subtract the benchmark's CPU time from system-wide busy time. The [pinned PID checks](revisions/README.md#discrete-pid) measured scheduling delay for each worker.

The two ratios answer different questions. On the four-source MMI example, the default run took 0.186 ms for nthwise and 144 ms for dit, a ratio of 774×. In a separate test of the two published PyPI wheels, v0.4.0 took 0.161 ms and v0.3.2 took 2.87 ms, a ratio of 17.8×.

## Repeat the CPU run

We used a release build on Linux with an AMD Ryzen 9 4900HS, CPython 3.12.16 and the versions below. Run these commands from the repository root with Rust available. Recordings include the machine and library versions. Background activity, thread count and the distribution of input values can all affect timing.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install . dit==2.4 numpy==2.5.5 scipy==1.18.1 networkx==3.7
export SYNTROPY_UPSTREAM_DIR="$(mktemp -d)"
git clone https://github.com/thosvarley/syntropy.git "$SYNTROPY_UPSTREAM_DIR"
git -C "$SYNTROPY_UPSTREAM_DIR" checkout --detach f6ca7508ada126ead728f5be7a67ca20d6e96a7e
export RAYON_NUM_THREADS=16 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python benchmarks/compare_dit.py
python benchmarks/compare_bench.py
```

These commands replace both recorded result files. Render the CPU figure before refreshing the README. Each PNG records a checksum of the dit results so the README check can flag outdated charts. The README and website also read the [published PyPI timings](revisions/pypi/suite.json). If only those timings change, skip the plotting step.

```sh
micromamba run -n ultraplot-dev python benchmarks/plot_benchmarks.py
python benchmarks/update_readme.py
python benchmarks/update_readme.py --check
```

The historical [v0.2.0 data](https://github.com/cvanelteren/nthwise/tree/v0.2.0/benchmarks) and the original figure referenced by the project paper remain available.
