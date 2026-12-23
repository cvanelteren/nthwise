"""
    Nthwise

Idiomatic Julia bindings for [nthwise](https://github.com/cvanelteren/nthwise)
via the `libnthwise_c` C99 ABI.
"""
module Nthwise

using Libdl
# Uncomment once nthwise_c_jll is registered in Julia General and added to
# julia/Project.toml [deps]:
# using nthwise_c_jll

include("ffi.jl")
include("lattices.jl")
include("discrete.jl")
include("gaussian.jl")
include("knn.jl")
include("neural.jl")
include("mixed.jl")
include("impact.jl")
include("epid.jl")

export version,
    library_path,
    set_library!,
    Lattices,
    Discrete,
    Gaussian,
    KNN,
    Neural,
    Mixed,
    Impact,
    EPID

end # module Nthwise
