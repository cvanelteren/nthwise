# CPU performance across revisions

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

## Repeat the comparison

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
