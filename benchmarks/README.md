# Benchmarks

The [interactive charts](https://cvanelteren.github.io/nthwise/#speedups) read the [dit results](results_dit.json) and [syntropy results](results.json) at build time. The [revision comparison](revisions/README.md) measures the change from earlier versions of nthwise on the same machine. The [GPU experiment](GPU.md) compares devices using the same sample entropy algorithm.

## CPU comparisons

Each task uses the same fixed input for nthwise and its reference library. We time calls from Python after generating the inputs. Each implementation runs twice before measurement. The second call estimates how many calls to batch, aiming for at least 2 ms and limiting each batch to 100 calls. We alternate which implementation runs first. The JSON files record the number of calls in each batch and the time per call in milliseconds for every round.

For each task we divide the median reference time by the median nthwise time. A speedup of 2× means nthwise took half the time. The headline number for a library is the median of its task ratios. This gives each task equal weight. The [separate comparison across revisions](revisions/README.md) sums task times to show the cost of running the suite.

The [README figure](../assets/benchmarks_cpu.svg) plots each task’s median runtime in the reference library against its runtime in nthwise. The solid guides show equal time, 10× and 100× speedups. We fit the dotted line by least squares on the base-10 logarithms of the paired times, with the reference time on the horizontal axis. Pearson’s *r* measures how closely the two log runtimes vary together across tasks. The distance below the equal-time line shows the speedup. Two four-input PID estimates nearly coincide in the dit panel, as do sample entropy and differential entropy in the syntropy panel.

We compare the last results of both batches in every round and report the largest absolute difference in the units of the measure. The scripts reject mismatched shapes, missing atoms, nonfinite results and differences over `1e-10`, allowing `1e-6` for iterative proportional fitting. Those thresholds check the chosen fixtures. They do not bound the error on other inputs.

- For the Gaussian O-information rate, both calculations average every bin of the two-sided periodic spectrum. We use syntropy’s spectrum because its scalar integral omits the wraparound interval.
- The annealing task uses an eight-dimensional identity covariance and compares the objective value. All candidate subsets tie on this input. Its speedup is specific to this simple search.
- The ePID network and information impact timings have no matching reference task in this suite. We report their times separately and leave both out of the speedup summaries.
- The sample entropy comparison with syntropy uses the default CPU KD-tree. The GPU experiment uses a separate rank counter on both devices.

## How much did timing vary?

Other processes were running on the laptop, so the charts include the middle 50% of each set of timings in the expandable table. Individual calls varied, particularly for nearest-neighbor measures. We ran the complete suite again with six Rayon workers and restricted both libraries to the same six physical cores. The median ratios were similar, although some individual measurements changed substantially.

| Setup | Median versus dit | Median versus syntropy |
|---|---:|---:|
| 16 threads, default CPU affinity | [65.4×](results_dit.json) | [26.7×](results.json) |
| Six physical cores | [64.5×](six-cores/results_dit.json) | [27.5×](six-cores/results.json) |

These are separate runs with different background activity. They do not isolate the effect of worker count. To repeat the second run on this machine, set `RAYON_NUM_THREADS=6` and prefix both benchmark commands with `taskset -c 2,4,6,8,10,12`. Choose the CPU list for your machine.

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

These commands replace both recorded result files. Refresh the README and the CPU figure with the commands below. The Astro site reads both JSON files directly. The historical [v0.2.0 data](https://github.com/cvanelteren/nthwise/tree/v0.2.0/benchmarks) and the original figure referenced by the project paper remain available.

```sh
python benchmarks/update_readme.py
micromamba run -n ultraplot-dev python benchmarks/plot_benchmarks.py
python benchmarks/update_readme.py --check
```
