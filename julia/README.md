# Nthwise.jl

Idiomatic Julia bindings for [nthwise](https://github.com/cvanelteren/nthwise), a high-speed pure-Rust library for multivariate information theory across discrete, Gaussian, k-nearest-neighbor (KNN), neural normalizing-flow, and mixed estimators—including Partial Information Decomposition (PID), ePID, PhiID, spectra, and Information Impact.

This subdirectory contains the Julia package (`Nthwise`) inside the main `nthwise` monorepo. It calls into the C99 ABI exported by the `nthwise-c` crate (`libnthwise_c`), exposing 1-based Julia indexing, native Julia arrays, and full 1:1 feature parity with the Python, C99, and R bindings.

## Installation

Once `nthwise_c_jll` (via Yggdrasil) and `Nthwise` are registered in the Julia General registry:

```julia
using Pkg
Pkg.add("Nthwise")
```

To use a local checkout before registration:

```bash
cargo build -p nthwise-c --release
julia --project=julia -e 'using Pkg; Pkg.test()'
```

## Quick Start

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

## Native Library Resolution & Local Overrides

Prebuilt native libraries are designed to ship automatically through [`nthwise_c_jll`](https://github.com/JuliaBinaryWrappers/nthwise_c_jll.jl) via the Yggdrasil recipe in [`packaging/yggdrasil/N/nthwise_c/build_tarballs.jl`](../packaging/yggdrasil/N/nthwise_c/build_tarballs.jl).

At runtime, `Nthwise.library_path()` resolves `libnthwise_c` in the following order:

1. Explicit runtime override via `Nthwise.set_library!(path)`
2. `ENV["NTHWISE_LIB"]`
3. `ENV["CARGO_TARGET_DIR"]/{release,debug}/`
4. Local Rust workspace `target/{release,debug}/` (for development and CI)
5. `julia/deps/` (legacy local directory)
6. Prebuilt artifact from `nthwise_c_jll` (which also supports `Preferences.jl` overrides via `set_preferences!("LocalPreferences.toml", "nthwise_c_jll", "libnthwise_c_path" => "/path/to/libnthwise_c.so")`)
7. System library search path (`Libdl.find_library`)

## Documentation & License

- Main repository and benchmarks: [github.com/cvanelteren/nthwise](https://github.com/cvanelteren/nthwise)
- API documentation: [nthwise.readthedocs.io](https://nthwise.readthedocs.io)
- C99 header contract: [`c/include/nthwise.h`](../c/include/nthwise.h)
- Yggdrasil packaging recipe and submission guide: [`packaging/yggdrasil/README.md`](../packaging/yggdrasil/README.md)
- License: Apache-2.0 ([`LICENSE`](LICENSE))
