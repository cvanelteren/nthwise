# CPU performance across releases

[The homepage](https://cvanelteren.github.io/nthwise/#release-benchmarks) compares v0.4.0 with the published v0.3.2 Linux wheel. The runs used CPython 3.12.16 on an AMD Ryzen 9 4900HS with eight physical cores and 16 hardware threads. NumPy 2.5.5 and SciPy 1.18.1 each used one BLAS thread. Timings are in milliseconds. Each experiment ran separately from builds and tests.

## Discrete PID

The fixed four-source example has 32 joint states and 166 atoms. Source groups recur across those atoms. v0.4.0 computes the 15 distinct source scores once, then looks up the scores for each atom. MMI takes the minimum of the mutual informations. The Williams–Beer measure takes the minimum for each target outcome before averaging. Only the lattice structure persists between calls.

| Task | v0.3.2 | v0.4.0 | Speedup |
|---|---:|---:|---:|
| Dependency PID, two sources | 28.6 µs | 23.7 µs | 1.21× |
| Williams–Beer, three sources | 106 µs | 31.9 µs | 3.31× |
| MMI, four sources | 2.96 ms | 0.168 ms | 17.6× |
| Williams–Beer, four sources | 2.72 ms | 0.167 ms | 16.3× |
| Shared exclusions, three sources | 171 µs | 138 µs | 1.24× |
| Pointwise specificity and ambiguity, three sources | 195 µs | 169 µs | 1.15× |

The [two runs](pid.json) used [logical CPU 9](pid-9.json) and [CPU 15](pid-15.json) on different physical cores. The driver rotated four builds through every timing position and randomized task order for 32 rounds per run. Each number in the table is the median of 64 times per call. The other builds were the earlier v0.3.0 benchmark code and the initial v0.4.0 candidate at [0a16f28](https://github.com/cvanelteren/nthwise/commit/0a16f28). The direct [dit comparison](../results_dit.json) used the default CPU affinity and a separate set of rounds.

Across the two pinned runs the system used 2.87 of the 16 logical CPUs on average, including the benchmark. The sibling hardware thread was busy about 6% of the time. We measured CPU use from the change in Linux `/proc/stat` over each run. For each timed batch we also read the worker thread’s CPU clock and run queue time from `/proc/thread-self/schedstat`. In v0.4.0 the measured scheduler delay accounted for 0.18% and 0.38% of elapsed time. The v0.3.2 shares were 0.05% and 0.30%. This checks scheduling contention. Background processes and CPU boost clocks can still affect absolute times.

## Imports, MMI batches and Gaussian O-information

[Release timings](releases.json) cover three different workloads.

- **Startup** starts immediately before importing nthwise in a fresh interpreter. We timed 11 processes per version after one warmup, with and without NumPy already loaded. The first PID result includes loading the discrete module.
- **Two-source MMI** uses precomputed binary distributions from 128 observations each. The 156 examples are the start of the 5,850-example batch. We timed all four atoms and the redundancy scorer separately. For each of ten alternating rounds we took the median of three repeats, batching the smaller workload six times. Both the import and discrete cases used a single logical CPU.
- **Gaussian O-information** uses five Rayon threads. Each size uses identical simulated observations in both versions. We timed five rounds after warmup and compared every returned score, including its shape. Supplied covariance excludes fitting. Fitted covariance includes it. The largest speedups occur on the larger examples, where v0.4.0 reuses a single matrix factorization.

To rerun these comparisons, unpack the two CPU wheels into separate directories. Use one Python environment with the benchmark dependencies described in the [CPU setup](../README.md#repeat-the-cpu-run). Choose a logical CPU that is available on your machine, or omit `--cpu` to leave affinity unrestricted.

```sh
python benchmarks/revisions/compare_release.py "$old_wheel_dir" "$new_wheel_dir" /tmp/releases.json --cpu 15
```

## Four builds on the same 21 tasks

Across [12 rounds](suite.json), the sum of the 21 task medians fell from **170.3 ms** in v0.3.2 to **165.7 ms** in v0.4.0, a 2.7% reduction. The original code took **299.6 ms**. We counted connected information once and excluded the 18 extra cases.

| Sum of median times | Original | v0.2.0 | v0.3.2 | v0.4.0 |
|---|---:|---:|---:|---:|
| All 21 tasks | 299.6 ms | 333.5 ms | 170.3 ms | 165.7 ms |
| Six discrete PID tasks | 6.34 ms | 6.26 ms | 6.40 ms | 0.801 ms |
| Five nearest-neighbor tasks | 157.0 ms | 188.8 ms | 72.5 ms | 73.8 ms |
| Separate ePID network | 183.8 ms | 222.9 ms | 61.5 ms | 62.9 ms |

v0.4.0 had lower median times on 11 of the 21 tasks than v0.3.2. The six PID tasks together took about one eighth as long. The five nearest-neighbor tasks together took 1.7% longer. The suite uses 16 Rayon workers and includes neither import time nor the large local Gaussian examples above. The original implementation differs mathematically on some inputs, as documented in the [measure audit](../../MEASURE_AUDIT.md).

To repeat the 21-task comparison, follow the historical build instructions below for the original and audit checkouts. Use the same two wheel directories as above for the released versions. The PID control uses the same driver with the task filter and one Rayon thread. The two additional wheel directories refer to the v0.3.0 benchmark revision [8bfef1b](https://github.com/cvanelteren/nthwise/commit/8bfef1b) and [0a16f28](https://github.com/cvanelteren/nthwise/commit/0a16f28).

```bash
REVISION_LABELS=original,v0.2.0,v0.3.2,v0.4.0 RAYON_NUM_THREADS=16 \
    python benchmarks/revisions/compare.py "$tmp/audit" "$tmp/original-wheel" \
    "$tmp/audit-wheel" "$old_wheel_dir" "$new_wheel_dir" "$tmp/suite.json" 12
for cpu in 9 15; do
    ONLY='Discrete / PID ' REVISION_LABELS=v0.3.0,v0.3.2,initial,v0.4.0 RAYON_NUM_THREADS=1 \
        taskset -c "$cpu" python benchmarks/revisions/compare.py "$tmp/audit" \
        "$v030_wheel_dir" "$old_wheel_dir" "$initial_wheel_dir" "$new_wheel_dir" "$tmp/pid-$cpu.json" 32
done
```

## Historical comparison before v0.3.1

We compared four optimized builds on one AMD Ryzen 9 4900HS under Linux with 16 Rayon workers. The [timings](ryzen-4900hs.json) give milliseconds per call. Each inner array holds a single round, in the order given by `labels`.

| Data column | Revision | Code |
|---|---|---|
| `original` | [330ba0f](https://github.com/cvanelteren/nthwise/commit/330ba0f) | Before the measure audit |
| `main` | [4ee57fe](https://github.com/cvanelteren/nthwise/commit/4ee57fe) | Audited code, tagged v0.2.0 |
| `before_vectorization` | [c0cd3dc](https://github.com/cvanelteren/nthwise/commit/c0cd3dc) | Initial changes to reuse calculations |
| `optimized` | [a21a1ac](https://github.com/cvanelteren/nthwise/commit/a21a1ac) | CPU optimizations included in v0.3.0 |

For each task we took the median of 12 rounds. The two baseline suites share one connected information task. Summing the medians of the 21 distinct tasks gives **323.5 ms** for the original, **362.1 ms** for v0.2.0 and **220.1 ms** for the optimized code. The last build took less time on 17 of 21 tasks than v0.2.0. The five nearest-neighbor tasks fell from 207.9 to 78.4 ms. A different mix of tasks will give a different overall change.

The 18 cases labelled `Extra` are outside that total. One of these, the ePID network with eight ternary variables and 25,000 samples, took 236.8 ms in v0.2.0 and 77.9 ms with the optimizations.

We used the corrected results in v0.2.0 to check the optimizations. The original code differs mathematically on some inputs, as described in the [measure audit](../../MEASURE_AUDIT.md). The separate [cross-library timings](../README.md) compare nthwise with dit and syntropy. They used another run and include a separate timing for each reference library.

### Repeat the comparison

We used CPython 3.12.9, NumPy 2.5.5, SciPy 1.18.1, NetworkX 3.7, maturin 1.15.0 and rustc 1.96.1. Run the Bash commands from the repository root in an activated virtual environment with those dependencies. A full checkout is required. The driver uses the benchmark functions from the pinned audit revision, including its inputs and normalized fixtures. It runs each wheel in its own process, warms up each task, batches short calls, shuffles task order and rotates the build order so each build runs in each position equally often.

```bash
set -euo pipefail
tmp=$(mktemp -d)
py=$(command -v python)
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS ONLY REVISION_LABELS
build_revision() {
    local name=$1 revision=$2
    mkdir -p "$tmp/$name" "$tmp/$name-dist"
    git archive "$revision" | tar -xf - -C "$tmp/$name"
    (cd "$tmp/$name" && maturin build --locked --release -i "$py" --out "$tmp/$name-dist")
    "$py" -m zipfile -e "$tmp/$name-dist/"*.whl "$tmp/$name-wheel"
}
build_revision original 330ba0f4bccdb824d54cbff04b4c2d4dce052bc4
build_revision audit 4ee57fedb084eef5eefd6880e71e46418b472a72
build_revision pre c0cd3dc16458bcd8da36559de64e4304a6f1356b
build_revision optimized a21a1ac9fe4aa2983f483d78dd6738a39db2c7a3
RAYON_NUM_THREADS=16 "$py" benchmarks/revisions/compare.py "$tmp/audit" \
    "$tmp"/{original,audit,pre,optimized}-wheel "$tmp/revisions.json" 12
```
