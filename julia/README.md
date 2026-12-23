# Nthwise.jl

Julia bindings for `nthwise` built on the C99 FFI (`nthwise-c`).

## Build and Test

```bash
cargo build -p nthwise-c --release
julia --project=julia -e 'using Pkg; Pkg.test()'
```

## Example

```julia
using Nthwise

xor_dist = Dict(
    (0, 0, 0) => 0.25,
    (0, 1, 1) => 0.25,
    (1, 0, 1) => 0.25,
    (1, 1, 0) => 0.25,
)
pid = Nthwise.Discrete.idep_partial_information_decomposition([1], [2], [3], xor_dist)
println(pid.syn)  # 1.0
```

All Julia APIs use standard 1-based indexing and native Julia matrices. Set `ENV["NTHWISE_LIB"]` to override shared-library discovery.
