# Low-level C99 FFI bridge and shared marshalling helpers for Nthwise.jl.

const _LIB_LOCK = ReentrantLock()
const _LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _LIB_PATH = Ref{String}("")
const _RETIRED_LIB_HANDLES = Ptr{Cvoid}[]
const _HANDLES_CREATED = Ref{Bool}(false)
const _SYM_CACHE = Dict{Symbol, Ptr{Cvoid}}()

function _mark_handle_created!()
    _HANDLES_CREATED[] = true
    return nothing
end

function _jll_module()
    if isdefined(@__MODULE__, :nthwise_c_jll)
        return getfield(@__MODULE__, :nthwise_c_jll)
    end
    pkgid = Base.identify_package(@__MODULE__, "nthwise_c_jll")
    if pkgid !== nothing
        try
            return Base.require(pkgid)
        catch
        end
    end
    for (pid, mod) in Base.loaded_modules
        if pid.name == "nthwise_c_jll"
            return mod
        end
    end
    return nothing
end

function _jll_lib_path(jll = _jll_module())::Union{String, Nothing}
    try
        if jll !== nothing && jll.is_available()
            cand = jll.get_libnthwise_c_path()
            return (!isempty(cand) && isfile(cand)) ? cand : nothing
        end
    catch
        return nothing
    end
    return nothing
end

function _default_lib_candidates()::Vector{String}
    ext = Libdl.dlext
    libnames = Sys.iswindows() ? ("nthwise_c.$ext", "libnthwise_c.$ext") : ("libnthwise_c.$ext",)
    repo_root = normpath(joinpath(@__DIR__, "..", ".."))
    pkg_root = normpath(joinpath(@__DIR__, ".."))
    candidates = String[]

    env_path = get(ENV, "NTHWISE_LIB", "")
    if !isempty(env_path)
        push!(candidates, env_path)
    end

    cargo_target = get(ENV, "CARGO_TARGET_DIR", "")
    if !isempty(cargo_target)
        for profile in ("release", "debug")
            for libname in libnames
                push!(candidates, joinpath(cargo_target, profile, libname))
            end
        end
    end

    for profile in ("release", "debug")
        for libname in libnames
            push!(candidates, joinpath(repo_root, "target", profile, libname))
        end
    end

    for libname in libnames
        push!(candidates, joinpath(pkg_root, "deps", libname))
    end

    jll = _jll_lib_path()
    if jll !== nothing
        push!(candidates, jll)
    end

    found = Libdl.find_library(["libnthwise_c", "nthwise_c"])
    if !isempty(found)
        push!(candidates, found)
    end

    push!(candidates, first(libnames))
    return candidates
end

"""
    library_path() -> String

Return the resolved path to `libnthwise_c`.

Resolution order:
1. Explicit override via [`set_library!`](@ref)
2. `ENV["NTHWISE_LIB"]`
3. `ENV["CARGO_TARGET_DIR"]/{release,debug}/`
4. Local Rust workspace `target/{release,debug}/` (for development and CI)
5. `julia/deps/` (legacy local build directory)
6. Prebuilt artifact from `nthwise_c_jll` (respects `Preferences.jl` overrides)
7. System library search path (`Libdl.find_library`)
"""
function library_path()::String
    lock(_LIB_LOCK) do
        if !isempty(_LIB_PATH[])
            return _LIB_PATH[]
        end
        candidates = _default_lib_candidates()
        for cand in candidates
            if isfile(cand)
                resolved = abspath(cand)
                _LIB_PATH[] = resolved
                return resolved
            end
        end
        return last(candidates)
    end
end

"""
    set_library!(path::AbstractString)

Override the shared library path used by `Nthwise` before making FFI calls.
Pass `""` to clear the cached path and re-run automatic library discovery.
"""
function set_library!(path::AbstractString)
    lock(_LIB_LOCK) do
        if _LIB_HANDLE[] != C_NULL
            if _HANDLES_CREATED[]
                # Keep previously loaded handles mapped so GC finalizers on
                # native objects (Lattice, DiscreteDist, NormalizingFlow) can
                # never jump into unmapped memory.
                push!(_RETIRED_LIB_HANDLES, _LIB_HANDLE[])
            else
                Libdl.dlclose(_LIB_HANDLE[])
            end
            _LIB_HANDLE[] = C_NULL
        end
        empty!(_SYM_CACHE)
        _LIB_PATH[] = String(path)
    end
    return path
end

function _ensure_loaded()::Ptr{Cvoid}
    lock(_LIB_LOCK) do
        if _LIB_HANDLE[] != C_NULL
            return _LIB_HANDLE[]
        end
        path = library_path()
        handle = Libdl.dlopen_e(path)
        if handle == C_NULL
            error(
                "Failed to load nthwise C ABI library (`$path`). " *
                "Install `nthwise_c_jll`, build locally with `cargo build -p nthwise-c --release`, " *
                "or set `ENV[\"NTHWISE_LIB\"]`.",
            )
        end
        _LIB_HANDLE[] = handle
        return handle
    end
end

function _sym(name::Symbol)::Ptr{Cvoid}
    lock(_LIB_LOCK) do
        return get!(_SYM_CACHE, name) do
            Libdl.dlsym(_ensure_loaded(), name)
        end
    end
end

const NTHWISE_OK = Int32(0)

struct NthwiseError <: Exception
    code::Int32
    message::String
end

Base.showerror(io::IO, e::NthwiseError) = print(io, "NthwiseError($(e.code)): $(e.message)")

function _last_error()::String
    ptr = ccall(_sym(:nthwise_last_error), Cstring, ())
    return ptr == C_NULL ? "" : unsafe_string(ptr)
end

@inline function _check(status::Int32)
    if status != NTHWISE_OK
        throw(NthwiseError(status, _last_error()))
    end
    return nothing
end

"""
    Nthwise.version() -> String

Return the version string of the linked `nthwise_c` native library.
"""
function version()::String
    ptr = ccall(_sym(:nthwise_version), Cstring, ())
    return unsafe_string(ptr)
end

# -------------------------------------------------------------------------
# POD C structs matching nthwise.h
# -------------------------------------------------------------------------

struct CIDepResult
    unq0::Float64
    unq1::Float64
    red::Float64
    syn::Float64
end

struct CAmalgamatedPid
    unique_source::Float64
    unique_remainder::Float64
    redundant::Float64
    synergistic::Float64
end

struct FlowConfig
    num_layers::Csize_t
    hidden_features::Csize_t
    dropout_probability::Float64
    seed::UInt64
end

function FlowConfig(;
    num_layers::Integer = 3,
    hidden_features::Integer = 32,
    dropout_probability::Real = 0.0,
    seed::Integer = 0,
)
    return FlowConfig(
        Csize_t(num_layers),
        Csize_t(hidden_features),
        Float64(dropout_probability),
        UInt64(seed),
    )
end

struct TrainConfig
    batch_size::Csize_t
    lr::Float64
    num_epochs::Csize_t
    weight_decay::Float64
    convergence_threshold::Float64
    alpha::Float64
    verbose::Bool
    seed::UInt64
end

function TrainConfig(;
    batch_size::Integer = 256,
    lr::Real = 5e-3,
    num_epochs::Integer = 60,
    weight_decay::Real = 1e-5,
    convergence_threshold::Real = 0.0,
    alpha::Real = 0.1,
    verbose::Bool = false,
    seed::Integer = 0,
)
    return TrainConfig(
        Csize_t(batch_size),
        Float64(lr),
        Csize_t(num_epochs),
        Float64(weight_decay),
        Float64(convergence_threshold),
        Float64(alpha),
        Bool(verbose),
        UInt64(seed),
    )
end

struct CAcibSummary
    n_samples::Csize_t
    k_realized::Csize_t
    n_unique_remainder::Csize_t
    cmi_full::Float64
    cmi_embedded::Float64
    relative_cmi_loss::Float64
    mi_rem_full::Float64
    mi_rem_embedded::Float64
end

struct CEpidPairSummary
    source_idx::Csize_t
    target_idx::Csize_t
    n_samples::Csize_t
    k_realized::Csize_t
    redundant::Float64
    unique_source::Float64
    unique_remainder::Float64
    synergistic::Float64
    total_mi::Float64
    target_entropy::Float64
    share_redundant::Float64
    share_unique_source::Float64
    share_unique_remainder::Float64
    share_synergistic::Float64
    cmi::Float64
    ncmi::Float64
    cmi_embedded::Float64
    relative_cmi_loss::Float64
end

# -------------------------------------------------------------------------
# Array layout & indexing conversions
# -------------------------------------------------------------------------
# Julia arrays are column-major and 1-based; C99 FFI expects row-major and 0-based.

function _to_rm2_f64(mat::AbstractMatrix{<:Real})::Tuple{Vector{Float64}, Csize_t, Csize_t}
    nr, nc = size(mat)
    buf = Vector{Float64}(undef, nr * nc)
    k = 1
    @inbounds for i in 1:nr
        for j in 1:nc
            buf[k] = Float64(mat[i, j])
            k += 1
        end
    end
    return buf, Csize_t(nr), Csize_t(nc)
end

function _to_rm2_i64(mat::AbstractMatrix{<:Integer})::Tuple{Vector{Int64}, Csize_t, Csize_t}
    nr, nc = size(mat)
    buf = Vector{Int64}(undef, nr * nc)
    k = 1
    @inbounds for i in 1:nr
        for j in 1:nc
            buf[k] = Int64(mat[i, j])
            k += 1
        end
    end
    return buf, Csize_t(nr), Csize_t(nc)
end

function _from_rm2(buf::Vector{T}, nr::Integer, nc::Integer)::Matrix{T} where {T}
    out = Matrix{T}(undef, Int(nr), Int(nc))
    k = 1
    @inbounds for i in 1:Int(nr)
        for j in 1:Int(nc)
            out[i, j] = buf[k]
            k += 1
        end
    end
    return out
end

function _to_rm3_f64(arr::AbstractArray{<:Real, 3})::Tuple{Vector{Float64}, Csize_t, Csize_t, Csize_t}
    d0, d1, d2 = size(arr)
    buf = Vector{Float64}(undef, d0 * d1 * d2)
    k = 1
    @inbounds for i in 1:d0, j in 1:d1, l in 1:d2
        buf[k] = Float64(arr[i, j, l])
        k += 1
    end
    return buf, Csize_t(d0), Csize_t(d1), Csize_t(d2)
end

function _from_rm3(buf::Vector{T}, d0::Integer, d1::Integer, d2::Integer)::Array{T, 3} where {T}
    out = Array{T, 3}(undef, Int(d0), Int(d1), Int(d2))
    k = 1
    @inbounds for i in 1:Int(d0), j in 1:Int(d1), l in 1:Int(d2)
        out[i, j, l] = buf[k]
        k += 1
    end
    return out
end

function _idx0(idxs::AbstractVector{<:Integer})::Vector{Csize_t}
    out = Vector{Csize_t}(undef, length(idxs))
    for (k, v) in enumerate(idxs)
        v >= 1 || throw(ArgumentError("Julia indices must be >= 1, got $v"))
        out[k] = Csize_t(v - 1)
    end
    return out
end

_idx0(idx::Integer) = _idx0([idx])

function _idx0_opt(idxs)
    if idxs === nothing
        return Csize_t[], C_NULL, Csize_t(0)
    end
    v = _idx0(idxs)
    return v, (isempty(v) ? Ptr{Csize_t}(C_NULL) : pointer(v)), Csize_t(length(v))
end

# -------------------------------------------------------------------------
# Opaque decomposition handle extraction
# -------------------------------------------------------------------------

function _extract_atom_side(ptr::Ptr{Cvoid}, atom_idx::Csize_t, side::Csize_t)
    ns = ccall(
        _sym(:nthwise_decomp_atom_n_sources),
        Csize_t,
        (Ptr{Cvoid}, Csize_t, Csize_t),
        ptr,
        atom_idx,
        side,
    )
    sources = Vector{Tuple{Vararg{Int}}}(undef, Int(ns))
    for s in 0:(Int(ns) - 1)
        len = ccall(
            _sym(:nthwise_decomp_atom_source_len),
            Csize_t,
            (Ptr{Cvoid}, Csize_t, Csize_t, Csize_t),
            ptr,
            atom_idx,
            side,
            Csize_t(s),
        )
        v = Vector{Csize_t}(undef, Int(len))
        _check(
            ccall(
                _sym(:nthwise_decomp_atom_source_copy),
                Int32,
                (Ptr{Cvoid}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}),
                ptr,
                atom_idx,
                side,
                Csize_t(s),
                v,
            ),
        )
        sources[s + 1] = Tuple(Int(x) + 1 for x in v)
    end
    return Tuple(sources)
end

function _extract_decomp(ptr::Ptr{Cvoid})
    try
        n_atoms = Int(ccall(_sym(:nthwise_decomp_n_atoms), Csize_t, (Ptr{Cvoid},), ptr))
        is_prod = ccall(_sym(:nthwise_decomp_is_product), Bool, (Ptr{Cvoid},), ptr)
        has_local = ccall(_sym(:nthwise_decomp_has_local), Bool, (Ptr{Cvoid},), ptr)
        is_disc = ccall(_sym(:nthwise_decomp_is_local_discrete), Bool, (Ptr{Cvoid},), ptr)
        n_local = Int(ccall(_sym(:nthwise_decomp_n_local_samples), Csize_t, (Ptr{Cvoid},), ptr))

        avgs = Vector{Float64}(undef, n_atoms)
        _check(ccall(_sym(:nthwise_decomp_copy_avg), Int32, (Ptr{Cvoid}, Ptr{Float64}), ptr, avgs))

        atoms = Vector{Any}(undef, n_atoms)
        avg_dict = Dict{Any, Float64}()
        for i in 0:(n_atoms - 1)
            a = if is_prod
                (_extract_atom_side(ptr, Csize_t(i), Csize_t(0)),
                 _extract_atom_side(ptr, Csize_t(i), Csize_t(1)))
            else
                _extract_atom_side(ptr, Csize_t(i), Csize_t(0))
            end
            atoms[i + 1] = a
            avg_dict[a] = avgs[i + 1]
        end

        if !has_local
            return (local_values = nothing, avg = avg_dict)
        elseif is_disc
            sw = Int(ccall(_sym(:nthwise_decomp_local_state_width), Csize_t, (Ptr{Cvoid},), ptr))
            states_buf = Vector{Int64}(undef, n_local * sw)
            vals_buf = Vector{Float64}(undef, n_local * n_atoms)
            _check(
                ccall(
                    _sym(:nthwise_decomp_copy_local_discrete),
                    Int32,
                    (Ptr{Cvoid}, Ptr{Int64}, Ptr{Float64}),
                    ptr,
                    states_buf,
                    vals_buf,
                ),
            )
            ptw_dict = Dict{Tuple{Vararg{Int64}}, Dict{Any, Float64}}()
            for r in 0:(n_local - 1)
                st = Tuple(states_buf[r * sw + 1:(r + 1) * sw])
                inner = Dict{Any, Float64}()
                for a_i in 1:n_atoms
                    inner[atoms[a_i]] = vals_buf[r * n_atoms + a_i]
                end
                ptw_dict[st] = inner
            end
            return (local_values = ptw_dict, avg = avg_dict)
        else
            ptw_dict = Dict{Any, Vector{Float64}}()
            for i in 0:(n_atoms - 1)
                v = Vector{Float64}(undef, n_local)
                _check(
                    ccall(
                        _sym(:nthwise_decomp_copy_local_continuous),
                        Int32,
                        (Ptr{Cvoid}, Csize_t, Ptr{Float64}),
                        ptr,
                        Csize_t(i),
                        v,
                    ),
                )
                ptw_dict[atoms[i + 1]] = v
            end
            return (local_values = ptw_dict, avg = avg_dict)
        end
    finally
        ccall(_sym(:nthwise_decomp_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function _extract_impact_result(ptr::Ptr{Cvoid})
    try
        nn = Int(ccall(_sym(:nthwise_impact_result_n_nodes), Csize_t, (Ptr{Cvoid},), ptr))
        nl = Int(ccall(_sym(:nthwise_impact_result_n_lags), Csize_t, (Ptr{Cvoid},), ptr))
        imp = Vector{Float64}(undef, nn)
        asym = Vector{Float64}(undef, nn)
        roles = Vector{Float64}(undef, nn)
        mi_buf = Vector{Float64}(undef, nn * nl)
        fit_buf = Vector{Float64}(undef, nn * nl)
        mse = Vector{Float64}(undef, nn)
        lags = Vector{Float64}(undef, nl)
        _check(
            ccall(
                _sym(:nthwise_impact_result_copy),
                Int32,
                (
                    Ptr{Cvoid},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                ),
                ptr,
                imp,
                asym,
                roles,
                mi_buf,
                fit_buf,
                mse,
                lags,
            ),
        )
        params = Vector{Vector{Float64}}(undef, nn)
        for i in 0:(nn - 1)
            np = Int(ccall(_sym(:nthwise_impact_result_n_params), Csize_t, (Ptr{Cvoid}, Csize_t), ptr, Csize_t(i)))
            p = Vector{Float64}(undef, np)
            _check(
                ccall(
                    _sym(:nthwise_impact_result_copy_params),
                    Int32,
                    (Ptr{Cvoid}, Csize_t, Ptr{Float64}),
                    ptr,
                    Csize_t(i),
                    p,
                ),
            )
            params[i + 1] = p
        end
        return (
            impact = imp,
            asymptotic = asym,
            roles = roles,
            mi_curves = _from_rm2(mi_buf, nn, nl),
            fitted_curves = _from_rm2(fit_buf, nn, nl),
            mse = mse,
            params = params,
            lags = lags,
        )
    finally
        ccall(_sym(:nthwise_impact_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function _extract_partitioned_impact_result(ptr::Ptr{Cvoid})
    try
        np_ref = Ref{Csize_t}(0)
        nn_ref = Ref{Csize_t}(0)
        nl_ref = Ref{Csize_t}(0)
        _check(
            ccall(
                _sym(:nthwise_partitioned_impact_result_dims),
                Int32,
                (Ptr{Cvoid}, Ref{Csize_t}, Ref{Csize_t}, Ref{Csize_t}),
                ptr,
                np_ref,
                nn_ref,
                nl_ref,
            ),
        )
        np, nn, nl = Int(np_ref[]), Int(nn_ref[]), Int(nl_ref[])
        parts = Vector{Int64}(undef, np)
        imp_buf = Vector{Float64}(undef, np * nn)
        asym_buf = Vector{Float64}(undef, np * nn)
        roles = Vector{Float64}(undef, nn)
        mi_buf = Vector{Float64}(undef, np * nn * nl)
        fit_buf = Vector{Float64}(undef, np * nn * nl)
        mse_buf = Vector{Float64}(undef, np * nn)
        lags = Vector{Float64}(undef, nl)
        _check(
            ccall(
                _sym(:nthwise_partitioned_impact_result_copy),
                Int32,
                (
                    Ptr{Cvoid},
                    Ptr{Int64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                    Ptr{Float64},
                ),
                ptr,
                parts,
                imp_buf,
                asym_buf,
                roles,
                mi_buf,
                fit_buf,
                mse_buf,
                lags,
            ),
        )
        return (
            partitions = parts,
            impact = _from_rm2(imp_buf, np, nn),
            asymptotic = _from_rm2(asym_buf, np, nn),
            roles = roles,
            mi_curves = _from_rm3(mi_buf, np, nn, nl),
            fitted_curves = _from_rm3(fit_buf, np, nn, nl),
            mse = _from_rm2(mse_buf, np, nn),
            lags = lags,
        )
    finally
        ccall(_sym(:nthwise_partitioned_impact_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function _format_atom_label(atom)::String
    io = IOBuffer()
    print(io, "(")
    for (i, src) in enumerate(atom)
        i > 1 && print(io, ", ")
        print(io, "(")
        for (j, v) in enumerate(src)
            j > 1 && print(io, ", ")
            v >= 1 || throw(ArgumentError("Julia atom indices must be >= 1, got $v"))
            print(io, Int(v) - 1)
        end
        length(src) == 1 && print(io, ",")
        print(io, ")")
    end
    length(atom) == 1 && print(io, ",")
    print(io, ")")
    return String(take!(io))
end

function _representational_complexity(avg::AbstractDict; comparator = min)::Float64
    use_max = if comparator === min || comparator === minimum || comparator == :min || comparator == "min"
        false
    elseif comparator === max || comparator === maximum || comparator == :max || comparator == "max"
        true
    else
        throw(ArgumentError("comparator must be min/minimum or max/maximum"))
    end
    labels = String[]
    vals = Float64[]
    for (atom, v) in avg
        push!(labels, _format_atom_label(atom))
        push!(vals, Float64(v))
    end
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_representational_complexity_from_labels),
            Int32,
            (Ptr{Cstring}, Ptr{Float64}, Csize_t, Bool, Ref{Float64}),
            labels,
            vals,
            Csize_t(length(vals)),
            use_max,
            out,
        ),
    )
    return out[]
end

function _pack_conditionals_4d(tensors::AbstractVector{<:AbstractArray{<:Real, 3}})
    nsnaps = length(tensors)
    nsnaps > 0 || throw(ArgumentError("conditional must be non-empty"))
    nl, nn, nst = size(tensors[1])
    block = nl * nn * nst
    buf = Vector{Float64}(undef, nsnaps * block)
    k = 1
    for t in tensors
        size(t) == (nl, nn, nst) || throw(ArgumentError("all conditional tensors must share shape (n_lags, n_nodes, n_states)"))
        @inbounds for i in 1:nl, j in 1:nn, s in 1:nst
            buf[k] = Float64(t[i, j, s])
            k += 1
        end
    end
    return buf, Csize_t(nsnaps), Csize_t(nl), Csize_t(nn), Csize_t(nst)
end
