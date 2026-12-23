module Discrete

using ..Nthwise:
    _sym,
    _check,
    _to_rm2_i64,
    _from_rm2,
    _idx0,
    _idx0_opt,
    _extract_decomp,
    _extract_impact_result,
    _representational_complexity,
    _mark_handle_created!,
    CIDepResult

mutable struct DiscreteDist
    ptr::Ptr{Cvoid}
    function DiscreteDist(ptr::Ptr{Cvoid})
        _mark_handle_created!()
        d = new(ptr)
        finalizer(d) do obj
            if obj.ptr != C_NULL
                ccall(_sym(:nthwise_discrete_dist_free), Cvoid, (Ptr{Cvoid},), obj.ptr)
                obj.ptr = C_NULL
            end
        end
        return d
    end
end

n_states(d::DiscreteDist) = Int(ccall(_sym(:nthwise_discrete_dist_n_states), Csize_t, (Ptr{Cvoid},), d.ptr))
n_vars(d::DiscreteDist) = Int(ccall(_sym(:nthwise_discrete_dist_n_vars), Csize_t, (Ptr{Cvoid},), d.ptr))

"""
    DiscreteDist(states::AbstractMatrix{<:Integer}, probs::AbstractVector{<:Real})
    DiscreteDist(mapping::AbstractDict{<:Tuple, <:Real})

Construct a discrete joint probability distribution. `states` has shape `(n_states, n_vars)`.
"""
function DiscreteDist(states::AbstractMatrix{<:Integer}, probs::AbstractVector{<:Real})
    buf, ns, nv = _to_rm2_i64(states)
    p = Float64.(collect(probs))
    length(p) == Int(ns) || throw(ArgumentError("states rows and probs length must match"))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_dist_new),
            Int32,
            (Csize_t, Csize_t, Ptr{Int64}, Ptr{Float64}, Ref{Ptr{Cvoid}}),
            ns,
            nv,
            buf,
            p,
            ref,
        ),
    )
    return DiscreteDist(ref[])
end

function DiscreteDist(mapping::AbstractDict)
    isempty(mapping) && throw(ArgumentError("Distribution dictionary must be non-empty"))
    ks = collect(keys(mapping))
    nv = length(first(ks))
    ns = length(ks)
    states = Matrix{Int64}(undef, ns, nv)
    probs = Vector{Float64}(undef, ns)
    for (i, k) in enumerate(ks)
        length(k) == nv || throw(ArgumentError("All states must have the same length"))
        for j in 1:nv
            states[i, j] = Int64(k[j])
        end
        probs[i] = Float64(mapping[k])
    end
    return DiscreteDist(states, probs)
end

_as_dist(d::DiscreteDist) = d
_as_dist(d::AbstractDict) = DiscreteDist(d)

function to_dict(d::DiscreteDist)::Dict{Tuple{Vararg{Int64}}, Float64}
    ns = n_states(d)
    nv = n_vars(d)
    sbuf = Vector{Int64}(undef, ns * nv)
    pbuf = Vector{Float64}(undef, ns)
    _check(ccall(_sym(:nthwise_discrete_dist_copy), Int32, (Ptr{Cvoid}, Ptr{Int64}, Ptr{Float64}), d.ptr, sbuf, pbuf))
    out = Dict{Tuple{Vararg{Int64}}, Float64}()
    for i in 0:(ns - 1)
        st = Tuple(sbuf[i * nv + 1:(i + 1) * nv])
        out[st] = pbuf[i + 1]
    end
    return out
end

function construct_joint_distribution(data::AbstractMatrix{<:Integer})::DiscreteDist
    buf, nv, ns = _to_rm2_i64(data)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_discrete_construct_joint_dist), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ref{Ptr{Cvoid}}), buf, nv, ns, ref))
    return DiscreteDist(ref[])
end

function generate_closed_distribution(n::Integer; seed::Integer = 0)::DiscreteDist
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_discrete_generate_closed_dist), Int32, (Csize_t, UInt64, Ref{Ptr{Cvoid}}), Csize_t(n), UInt64(seed), ref))
    return DiscreteDist(ref[])
end

function get_marginal_distribution(idxs, dist)::DiscreteDist
    d = _as_dist(dist)
    ix = _idx0(idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_marginal_dist),
            Int32,
            (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ref{Ptr{Cvoid}}),
            d.ptr,
            ix,
            Csize_t(length(ix)),
            ref,
        ),
    )
    return DiscreteDist(ref[])
end

function dirichlet_probabilities(
    data::AbstractMatrix{<:Integer};
    prior::Union{AbstractString, AbstractVector{<:Real}} = "jeffreys",
    alphabet::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
)::DiscreteDist
    buf, nv, ns = _to_rm2_i64(data)
    pname = prior isa AbstractString ? String(prior) : nothing
    pcustom = prior isa AbstractVector ? Float64.(collect(prior)) : Float64[]
    abuf, alen = if alphabet === nothing
        Int64[], Csize_t(0)
    else
        ab, ar, ac = _to_rm2_i64(alphabet)
        ac == nv || throw(ArgumentError("alphabet columns must match n_vars"))
        ab, ar
    end
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_dirichlet_probs),
            Int32,
            (
                Ptr{Int64},
                Csize_t,
                Csize_t,
                Cstring,
                Ptr{Float64},
                Csize_t,
                Ptr{Int64},
                Csize_t,
                Ref{Ptr{Cvoid}},
            ),
            buf,
            nv,
            ns,
            pname === nothing ? C_NULL : pname,
            isempty(pcustom) ? C_NULL : pcustom,
            Csize_t(length(pcustom)),
            isempty(abuf) ? C_NULL : abuf,
            alen,
            ref,
        ),
    )
    return DiscreteDist(ref[])
end

function constrained_maximum_entropy_distributions(
    dist;
    marginal_constraints = nothing,
    order::Union{Nothing, Integer} = nothing,
    max_iters::Integer = 1000,
    tol::Real = 1e-8,
)::DiscreteDist
    d = _as_dist(dist)
    cflat = Csize_t[]
    clens = Csize_t[]
    if marginal_constraints !== nothing
        for g in marginal_constraints
            g0 = _idx0(g)
            append!(cflat, g0)
            push!(clens, Csize_t(length(g0)))
        end
    end
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_maxent_dist),
            Int32,
            (
                Ptr{Cvoid},
                Ptr{Csize_t},
                Ptr{Csize_t},
                Csize_t,
                Bool,
                Csize_t,
                Csize_t,
                Float64,
                Ref{Ptr{Cvoid}},
            ),
            d.ptr,
            isempty(cflat) ? C_NULL : cflat,
            isempty(clens) ? C_NULL : clens,
            Csize_t(length(clens)),
            order !== nothing,
            order === nothing ? Csize_t(0) : Csize_t(order),
            Csize_t(max_iters),
            Float64(tol),
            ref,
        ),
    )
    return DiscreteDist(ref[])
end

# -------------------------------------------------------------------------
# Shannon & Multivariate MI
# -------------------------------------------------------------------------

function _dist_scalar_local(sym::Symbol, dist)
    d = _as_dist(dist)
    ns = n_states(d)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, ns)
    _check(ccall(_sym(sym), Int32, (Ptr{Cvoid}, Ref{Float64}, Ptr{Float64}), d.ptr, avg, loc))
    return (local_values = loc, avg = avg[])
end

shannon_entropy(dist) = _dist_scalar_local(:nthwise_discrete_shannon_entropy, dist)
total_correlation(dist) = _dist_scalar_local(:nthwise_discrete_total_correlation, dist)
s_information(dist) = _dist_scalar_local(:nthwise_discrete_s_information, dist)
dual_total_correlation(dist) = _dist_scalar_local(:nthwise_discrete_dual_total_correlation, dist)
o_information(dist) = _dist_scalar_local(:nthwise_discrete_o_information, dist)
description_complexity(dist) = _dist_scalar_local(:nthwise_discrete_description_complexity, dist)
co_information(dist) = _dist_scalar_local(:nthwise_discrete_co_information, dist)

function delta_k(k::Integer, dist)
    d = _as_dist(dist)
    ns = n_states(d)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, ns)
    _check(
        ccall(
            _sym(:nthwise_discrete_delta_k),
            Int32,
            (Ptr{Cvoid}, Int64, Ref{Float64}, Ptr{Float64}),
            d.ptr,
            Int64(k),
            avg,
            loc,
        ),
    )
    return (local_values = loc, avg = avg[])
end

function conditional_entropy(idxs_x, idxs_y, dist)::Float64
    d = _as_dist(dist)
    ix = _idx0(idxs_x)
    iy = _idx0(idxs_y)
    avg = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_conditional_entropy),
            Int32,
            (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}),
            d.ptr,
            ix,
            Csize_t(length(ix)),
            iy,
            Csize_t(length(iy)),
            avg,
        ),
    )
    return avg[]
end

function mutual_information(idxs_x, idxs_y, dist)::Float64
    d = _as_dist(dist)
    ix = _idx0(idxs_x)
    iy = _idx0(idxs_y)
    avg = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_mutual_information),
            Int32,
            (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}),
            d.ptr,
            ix,
            Csize_t(length(ix)),
            iy,
            Csize_t(length(iy)),
            avg,
        ),
    )
    return avg[]
end

function conditional_mutual_information(idxs_x, idxs_y, idxs_z, dist)::Float64
    d = _as_dist(dist)
    ix = _idx0(idxs_x)
    iy = _idx0(idxs_y)
    iz = _idx0(idxs_z)
    avg = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_conditional_mutual_information),
            Int32,
            (
                Ptr{Cvoid},
                Ptr{Csize_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ref{Float64},
            ),
            d.ptr,
            ix,
            Csize_t(length(ix)),
            iy,
            Csize_t(length(iy)),
            iz,
            Csize_t(length(iz)),
            avg,
        ),
    )
    return avg[]
end

function kullback_leibler_divergence(post, prior)
    p = _as_dist(post)
    q = _as_dist(prior)
    ns = n_states(p)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, ns)
    _check(
        ccall(
            _sym(:nthwise_discrete_kl_divergence),
            Int32,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Float64}, Ptr{Float64}),
            p.ptr,
            q.ptr,
            avg,
            loc,
        ),
    )
    return (local_values = loc, avg = avg[])
end

function tse_complexity(dist; num_samples::Integer = 100, seed::Integer = 0)::Float64
    d = _as_dist(dist)
    val = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_tse_complexity),
            Int32,
            (Ptr{Cvoid}, Csize_t, UInt64, Ref{Float64}),
            d.ptr,
            Csize_t(num_samples),
            UInt64(seed),
            val,
        ),
    )
    return val[]
end

function connected_information(dist; maximum_order::Union{Nothing, Integer} = nothing)::Vector{Float64}
    d = _as_dist(dist)
    nv = n_vars(d)
    max_ord = maximum_order === nothing ? nv : Int(maximum_order)
    out = Vector{Float64}(undef, max(max_ord - 1, 0))
    len_ref = Ref{Csize_t}(0)
    _check(
        ccall(
            _sym(:nthwise_discrete_connected_information),
            Int32,
            (Ptr{Cvoid}, Bool, Csize_t, Ptr{Float64}, Ref{Csize_t}),
            d.ptr,
            maximum_order !== nothing,
            maximum_order === nothing ? Csize_t(0) : Csize_t(maximum_order),
            isempty(out) ? C_NULL : out,
            len_ref,
        ),
    )
    return out[1:Int(len_ref[])]
end

# -------------------------------------------------------------------------
# Decompositions
# -------------------------------------------------------------------------

function partial_entropy_decomposition(dist; redundancy_function::AbstractString = "hmin")
    d = _as_dist(dist)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_ped),
            Int32,
            (Ptr{Cvoid}, Cstring, Ref{Ptr{Cvoid}}),
            d.ptr,
            String(redundancy_function),
            ref,
        ),
    )
    return _extract_decomp(ref[])
end

function partial_information_decomposition(
    inputs,
    target,
    dist;
    redundancy_function::AbstractString = "imin",
)
    d = _as_dist(dist)
    inp = _idx0(inputs)
    tgt = _idx0(target)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_pid),
            Int32,
            (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Ref{Ptr{Cvoid}}),
            d.ptr,
            inp,
            Csize_t(length(inp)),
            tgt,
            Csize_t(length(tgt)),
            String(redundancy_function),
            ref,
        ),
    )
    return _extract_decomp(ref[])
end

function integrated_information_decomposition(
    inputs,
    target,
    dist;
    redundancy_function::AbstractString = "mmi",
)
    d = _as_dist(dist)
    inp = _idx0(inputs)
    tgt = _idx0(target)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_phiid),
            Int32,
            (Ptr{Cvoid}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Ref{Ptr{Cvoid}}),
            d.ptr,
            inp,
            Csize_t(length(inp)),
            tgt,
            Csize_t(length(tgt)),
            String(redundancy_function),
            ref,
        ),
    )
    return _extract_decomp(ref[])
end

function generalized_information_decomposition(
    post,
    prior;
    redundancy_function::AbstractString = "hmin",
)
    p = _as_dist(post)
    q = _as_dist(prior)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_discrete_gid),
            Int32,
            (Ptr{Cvoid}, Ptr{Cvoid}, Cstring, Ref{Ptr{Cvoid}}),
            p.ptr,
            q.ptr,
            String(redundancy_function),
            ref,
        ),
    )
    return _extract_decomp(ref[])
end

function idep_partial_information_decomposition(input_0, input_1, target, dist)
    d = _as_dist(dist)
    i0 = _idx0(input_0)
    i1 = _idx0(input_1)
    tgt = _idx0(target)
    out = Ref{CIDepResult}()
    _check(
        ccall(
            _sym(:nthwise_discrete_idep_pid),
            Int32,
            (
                Ptr{Cvoid},
                Ptr{Csize_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Ref{CIDepResult},
            ),
            d.ptr,
            i0,
            Csize_t(length(i0)),
            i1,
            Csize_t(length(i1)),
            tgt,
            Csize_t(length(tgt)),
            out,
        ),
    )
    r = out[]
    return (unq0 = r.unq0, unq1 = r.unq1, red = r.red, syn = r.syn)
end

# -------------------------------------------------------------------------
# Alpha-synergy & Spectra
# -------------------------------------------------------------------------

function alpha_synergistic_entropy(
    dist,
    alpha::Integer;
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    d = _as_dist(dist)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_states(d))
    _check(
        ccall(
            _sym(:nthwise_discrete_alpha_synergistic_entropy),
            Int32,
            (Ptr{Cvoid}, Csize_t, Bool, Csize_t, Cstring, UInt64, Ref{Float64}, Ptr{Float64}),
            d.ptr,
            Csize_t(alpha),
            num_samples !== nothing,
            num_samples === nothing ? Csize_t(0) : Csize_t(num_samples),
            String(definition),
            UInt64(seed),
            avg,
            loc,
        ),
    )
    return (local_values = loc, avg = avg[])
end

function partial_entropy_spectra(
    dist;
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    d = _as_dist(dist)
    ns, nv = n_states(d), n_vars(d)
    avg = Vector{Float64}(undef, nv)
    loc = Vector{Float64}(undef, ns * nv)
    _check(
        ccall(
            _sym(:nthwise_discrete_partial_entropy_spectra),
            Int32,
            (Ptr{Cvoid}, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
            d.ptr,
            num_samples !== nothing,
            num_samples === nothing ? Csize_t(0) : Csize_t(num_samples),
            String(definition),
            UInt64(seed),
            avg,
            loc,
        ),
    )
    return (local_values = _from_rm2(loc, ns, nv), avg = avg)
end

function partial_kullback_leibler_spectra(
    post,
    prior;
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    p = _as_dist(post)
    q = _as_dist(prior)
    ns, nv = n_states(p), n_vars(p)
    avg = Vector{Float64}(undef, nv)
    loc = Vector{Float64}(undef, ns * nv)
    _check(
        ccall(
            _sym(:nthwise_discrete_partial_kl_spectra),
            Int32,
            (Ptr{Cvoid}, Ptr{Cvoid}, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
            p.ptr,
            q.ptr,
            num_samples !== nothing,
            num_samples === nothing ? Csize_t(0) : Csize_t(num_samples),
            String(definition),
            UInt64(seed),
            avg,
            loc,
        ),
    )
    return (local_values = _from_rm2(loc, ns, nv), avg = avg)
end

function partial_total_correlation_spectra(
    dist;
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    d = _as_dist(dist)
    ns, nv = n_states(d), n_vars(d)
    avg = Vector{Float64}(undef, nv)
    loc = Vector{Float64}(undef, ns * nv)
    _check(
        ccall(
            _sym(:nthwise_discrete_partial_tc_spectra),
            Int32,
            (Ptr{Cvoid}, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
            d.ptr,
            num_samples !== nothing,
            num_samples === nothing ? Csize_t(0) : Csize_t(num_samples),
            String(definition),
            UInt64(seed),
            avg,
            loc,
        ),
    )
    return (local_values = _from_rm2(loc, ns, nv), avg = avg)
end

function partial_information_spectra(
    inputs,
    target,
    dist;
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "imin",
    seed::Integer = 0,
)::Vector{Float64}
    d = _as_dist(dist)
    inp = _idx0(inputs)
    tgt = _idx0(target)
    out = Vector{Float64}(undef, length(inp))
    _check(
        ccall(
            _sym(:nthwise_discrete_partial_info_spectra),
            Int32,
            (
                Ptr{Cvoid},
                Ptr{Csize_t},
                Csize_t,
                Ptr{Csize_t},
                Csize_t,
                Bool,
                Csize_t,
                Cstring,
                UInt64,
                Ptr{Float64},
            ),
            d.ptr,
            inp,
            Csize_t(length(inp)),
            tgt,
            Csize_t(length(tgt)),
            num_samples !== nothing,
            num_samples === nothing ? Csize_t(0) : Csize_t(num_samples),
            String(definition),
            UInt64(seed),
            out,
        ),
    )
    return out
end

# -------------------------------------------------------------------------
# Lempel-Ziv & Bias-Corrected Estimators
# -------------------------------------------------------------------------

function lempel_ziv_complexity(seq::AbstractVector{<:Integer})::Float64
    s = UInt64.(collect(seq))
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_discrete_lz_complexity), Int32, (Ptr{UInt64}, Csize_t, Ref{Float64}), s, Csize_t(length(s)), out))
    return out[]
end

function lempel_ziv_mutual_information(x::AbstractVector{<:Integer}, y::AbstractVector{<:Integer})::Float64
    length(x) == length(y) || throw(ArgumentError("x and y must have identical length"))
    xs = UInt64.(collect(x))
    ys = UInt64.(collect(y))
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_lz_mutual_information),
            Int32,
            (Ptr{UInt64}, Ptr{UInt64}, Csize_t, Ref{Float64}),
            xs,
            ys,
            Csize_t(length(xs)),
            out,
        ),
    )
    return out[]
end

function conditional_lempel_ziv_complexity(x::AbstractVector{<:Integer}, y::AbstractVector{<:Integer})::Float64
    length(x) == length(y) || throw(ArgumentError("x and y must have identical length"))
    xs = UInt64.(collect(x))
    ys = UInt64.(collect(y))
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_conditional_lz_complexity),
            Int32,
            (Ptr{UInt64}, Ptr{UInt64}, Csize_t, Ref{Float64}),
            xs,
            ys,
            Csize_t(length(xs)),
            out,
        ),
    )
    return out[]
end

function lempel_ziv_total_correlation(data::AbstractMatrix{<:Integer})::Float64
    buf, nv, ns = _to_rm2_i64(data)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_discrete_lz_total_correlation), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ref{Float64}), buf, nv, ns, out))
    return out[]
end

function lempel_ziv_delta_k(k::Integer, data::AbstractMatrix{<:Integer})::Float64
    buf, nv, ns = _to_rm2_i64(data)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_discrete_lz_delta_k), Int32, (Int64, Ptr{Int64}, Csize_t, Csize_t, Ref{Float64}), Int64(k), buf, nv, ns, out))
    return out[]
end

lempel_ziv_dual_total_correlation(data::AbstractMatrix{<:Integer}) = -lempel_ziv_delta_k(size(data, 1) - 1, data) + lempel_ziv_total_correlation(data)
lempel_ziv_s_information(data::AbstractMatrix{<:Integer}) = lempel_ziv_total_correlation(data) + lempel_ziv_dual_total_correlation(data)
lempel_ziv_o_information(data::AbstractMatrix{<:Integer}) = lempel_ziv_total_correlation(data) - lempel_ziv_dual_total_correlation(data)

function cross_lempel_ziv_complexity(
    x::AbstractVector{<:Integer},
    y::AbstractVector{<:Integer};
    method::AbstractString = "lz78",
)::Float64
    xs = UInt64.(collect(x))
    ys = UInt64.(collect(y))
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_cross_lz_complexity),
            Int32,
            (Ptr{UInt64}, Csize_t, Ptr{UInt64}, Csize_t, Cstring, Ref{Float64}),
            xs,
            Csize_t(length(xs)),
            ys,
            Csize_t(length(ys)),
            String(method),
            out,
        ),
    )
    return out[]
end

function _bias_ent(sym::Symbol, data::AbstractMatrix{<:Integer})::Float64
    buf, nv, ns = _to_rm2_i64(data)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(sym), Int32, (Ptr{Int64}, Csize_t, Csize_t, Ref{Float64}), buf, nv, ns, out))
    return out[]
end

miller_madow_entropy(data::AbstractMatrix{<:Integer}) = _bias_ent(:nthwise_discrete_miller_madow_entropy, data)
grassberger_entropy(data::AbstractMatrix{<:Integer}) = _bias_ent(:nthwise_discrete_grassberger_entropy, data)
chao_shen_entropy(data::AbstractMatrix{<:Integer}) = _bias_ent(:nthwise_discrete_chao_shen_entropy, data)

function dirichlet_entropy(
    data::AbstractMatrix{<:Integer};
    alphabet::Union{Nothing, AbstractMatrix{<:Integer}} = nothing,
    alpha::Union{Nothing, Real} = nothing,
)::Float64
    buf, nv, ns = _to_rm2_i64(data)
    abuf, alen = if alphabet === nothing
        Int64[], Csize_t(0)
    else
        ab, ar, ac = _to_rm2_i64(alphabet)
        ac == nv || throw(ArgumentError("alphabet columns must match n_vars"))
        ab, ar
    end
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_dirichlet_entropy),
            Int32,
            (Ptr{Int64}, Csize_t, Csize_t, Ptr{Int64}, Csize_t, Bool, Float64, Ref{Float64}),
            buf,
            nv,
            ns,
            isempty(abuf) ? C_NULL : abuf,
            alen,
            alpha !== nothing,
            alpha === nothing ? 0.0 : Float64(alpha),
            out,
        ),
    )
    return out[]
end

function panzeri_treves_mutual_information(idxs_x, idxs_y, data::AbstractMatrix{<:Integer})::Float64
    buf, nv, ns = _to_rm2_i64(data)
    ix = _idx0(idxs_x)
    iy = _idx0(idxs_y)
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_discrete_panzeri_treves_mi),
            Int32,
            (Ptr{Int64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}),
            buf,
            nv,
            ns,
            ix,
            Csize_t(length(ix)),
            iy,
            Csize_t(length(iy)),
            out,
        ),
    )
    return out[]
end

representational_complexity(avg::AbstractDict; comparator = min)::Float64 =
    _representational_complexity(avg; comparator = comparator)

function information_decay(
    data::AbstractMatrix{<:Integer};
    lags = 0:15,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    bias_correction::Bool = false,
)::Matrix{Float64}
    db, nv, ns = _to_rm2_i64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out * length(lg))
    GC.@preserve tv sv begin
        _check(
            ccall(
                _sym(:nthwise_impact_discrete_decay),
                Int32,
                (Ptr{Int64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Bool, Ptr{Float64}),
                db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), bias_correction, out,
            ),
        )
    end
    return _from_rm2(out, n_out, length(lg))
end

function information_impact(
    data::AbstractMatrix{<:Integer};
    lags = 0:15,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    horizon::AbstractString = "infinite",
    bias_correction::Bool = false,
)
    db, nv, ns = _to_rm2_i64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(
            ccall(
                _sym(:nthwise_impact_discrete),
                Int32,
                (Ptr{Int64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Bool, Ref{Ptr{Cvoid}}),
                db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(horizon), bias_correction, ref,
            ),
        )
    end
    return _extract_impact_result(ref[])
end

function asymptotic_information(
    data::AbstractMatrix{<:Integer};
    lags = 0:15,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    bias_correction::Bool = false,
)::Vector{Float64}
    db, nv, ns = _to_rm2_i64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out)
    GC.@preserve tv sv begin
        _check(
            ccall(
                _sym(:nthwise_impact_discrete_asymptotic),
                Int32,
                (Ptr{Int64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Bool, Ptr{Float64}),
                db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), bias_correction, out,
            ),
        )
    end
    return out
end

export DiscreteDist,
    n_states,
    n_vars,
    to_dict,
    construct_joint_distribution,
    generate_closed_distribution,
    get_marginal_distribution,
    dirichlet_probabilities,
    constrained_maximum_entropy_distributions,
    shannon_entropy,
    conditional_entropy,
    mutual_information,
    conditional_mutual_information,
    kullback_leibler_divergence,
    total_correlation,
    delta_k,
    s_information,
    dual_total_correlation,
    o_information,
    description_complexity,
    co_information,
    tse_complexity,
    connected_information,
    partial_entropy_decomposition,
    partial_information_decomposition,
    integrated_information_decomposition,
    generalized_information_decomposition,
    representational_complexity,
    idep_partial_information_decomposition,
    alpha_synergistic_entropy,
    partial_entropy_spectra,
    partial_kullback_leibler_spectra,
    partial_total_correlation_spectra,
    partial_information_spectra,
    lempel_ziv_complexity,
    lempel_ziv_mutual_information,
    conditional_lempel_ziv_complexity,
    lempel_ziv_total_correlation,
    lempel_ziv_delta_k,
    lempel_ziv_dual_total_correlation,
    lempel_ziv_s_information,
    lempel_ziv_o_information,
    cross_lempel_ziv_complexity,
    information_decay,
    information_impact,
    asymptotic_information,
    miller_madow_entropy,
    grassberger_entropy,
    chao_shen_entropy,
    dirichlet_entropy,
    panzeri_treves_mutual_information

end # module Discrete
