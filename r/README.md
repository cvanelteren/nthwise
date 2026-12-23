# nthwise for R

R package wrapping the `nthwise` Rust core via its C99 FFI (`nthwise-c`).

## Build, Install, and Check

```bash
cargo build -p nthwise-c --release
export NTHWISE_LIB_DIR="$(pwd)/target/release"
export NTHWISE_INCLUDE_DIR="$(pwd)/c/include"
R CMD build r
R CMD check --no-manual nthwise_*.tar.gz
```

## Example

```r
library(nthwise)

states <- matrix(
  c(0L, 0L, 0L,
    0L, 1L, 1L,
    1L, 0L, 1L,
    1L, 1L, 0L),
  nrow = 4L, byrow = TRUE
)
xor_dist <- discrete_dist(states, rep(0.25, 4L))
discrete_idep_pid(1L, 2L, 3L, xor_dist)$syn  # 1.0
```

All R functions use standard 1-based indexing and native R matrices.
