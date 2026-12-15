# CPU performance across releases

[The homepage](https://cvanelteren.github.io/nthwise/#release-benchmarks) compares the CPU wheels published on PyPI for v0.4.0 and v0.4.5. We used CPython 3.12.16 on Linux x86-64, an AMD Ryzen 9 4900HS with eight physical cores and 16 hardware threads, NumPy 2.5.5 and SciPy 1.18.1. BLAS used one thread. We ran each benchmark separately from builds and tests.

## Discrete PID

The fixed four-source example has 32 joint states and 166 atoms. Both versions reuse the scores of the 15 different source groups within a single call. Each time below is the median of 64 measurements.

| Task | v0.4.0 | v0.4.5 | Speedup |
|---|---:|---:|---:|
| Dependency PID, two sources | 24 µs | 25.2 µs | 0.953× |
| Williams–Beer, three sources | 32 µs | 34.1 µs | 0.937× |
| MMI, four sources | 166 µs | 170 µs | 0.977× |
| Williams–Beer, four sources | 166 µs | 170 µs | 0.978× |
| Shared exclusions, three sources | 139 µs | 141 µs | 0.988× |
| Pointwise specificity and ambiguity, three sources | 171 µs | 174 µs | 0.98× |

The [two runs](pypi/pid.json) used [logical CPU 11](pypi/pid-11.json) and [CPU 15](pypi/pid-15.json) on different physical cores. We rotated four builds through every timing position and randomized task order over 32 rounds per core. The two controls were v0.3.2 and the local v0.4.5 CPU build. The [comparison with dit](../results_dit.json) used default CPU affinity and separate rounds.

Including the benchmark, the system used 3.56 of 16 logical CPUs on average. No timed worker spent more than 0.195% of elapsed time waiting for the CPU. We measured CPU use from Linux `/proc/stat` and scheduling delays from `/proc/thread-self/schedstat`. Background processes and CPU boost clocks can still affect results.

The six PID tasks together took 1.7% less time in the 16-thread suite below. On a single pinned core each of the six medians was slightly higher in v0.4.5. Four-source MMI took 2.4% longer. The small differences depend on the setup.

## Imports, MMI batches and Gaussian O-information

[The release timings](pypi/releases.json) cover imports and the first call in fresh interpreters. We excluded Python startup. For two-source MMI we timed ten alternating rounds on 156 and 5,850 precomputed distributions. Each distribution contains 128 observations. The Gaussian tests used five Rayon threads and five rounds after warmup. The largest absolute difference between the local scores was 0 nats.

## Four builds on the same 21 tasks

We summed the median time per task across 36 rounds in the [full suite](pypi/suite.json). The total counts connected information once and excludes imports, the large Gaussian cases above and the 18 extra experiments. Other work used an estimated 2.52 of the 16 logical CPUs on average. The [original implementation](https://github.com/cvanelteren/nthwise/commit/330ba0f) predates the [measure audit](../../MEASURE_AUDIT.md).

| Sum of median times | Original | v0.3.2 | v0.4.0 | v0.4.5 |
|---|---:|---:|---:|---:|
| All 21 tasks | 321.8 ms | 178.2 ms | 176.1 ms | 178.7 ms |
| Six discrete PID tasks | 6.519 ms | 6.824 ms | 0.820 ms | 0.806 ms |
| Nearest neighbors | 172.4 ms | 79.9 ms | 80.2 ms | 79.5 ms |
| Gaussian partial entropy decomposition | 89.6 ms | 60.2 ms | 64.2 ms | 64.3 ms |

The published comparison pools 3 runs of 12 rounds each. The [local build comparison](suite.json), [pinned PID checks](pid.json) and [startup and Gaussian tests](releases.json) were recorded before publication and remain separate.

To repeat the tests, unpack each wheel into its own directory. The instructions below explain how to build the original version and obtain the benchmark inputs at revision `4ee57fe`. Set `CONTROL` to the local v0.4.5 CPU build and run the pinned test separately on each core.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONHASHSEED=0
python benchmarks/revisions/compare_release.py "$V40" "$V45" releases.json --cpu 3
REVISION_LABELS=original,v0.3.2,v0.4.0,v0.4.5 RAYON_NUM_THREADS=16 \
  python benchmarks/revisions/compare.py "$BASE" "$ORIGINAL" "$V32" "$V40" "$V45" suite.json 12
ONLY='^Discrete / PID ' REVISION_LABELS=v0.3.2,v0.4.0,local,v0.4.5 RAYON_NUM_THREADS=1 \
  taskset -c 11 python benchmarks/revisions/compare.py "$BASE" "$V32" "$V40" "$CONTROL" "$V45" pid-11.json 32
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
