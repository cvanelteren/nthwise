module Gaussian

using ..Nthwise:
    _sym,
    _check,
    _to_rm2_f64,
    _from_rm2,
    _from_rm3,
    _idx0,
    _idx0_opt,
    _extract_decomp,
    _extract_impact_result,
    _representational_complexity,
    CIDepResult

function estimate_covariance(data::AbstractMatrix{<:Real})::Matrix{Float64}
    buf, nv, ns = _to_rm2_f64(data)
    out = Vector{Float64}(undef, Int(nv * nv))
    _check(ccall(_sym(:nthwise_gaussian_estimate_covariance), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}), buf, nv, ns, out))
    return _from_rm2(out, nv, nv)
end

function covariance_to_correlation(cov::AbstractMatrix{<:Real})::Matrix{Float64}
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    buf, nv, _ = _to_rm2_f64(cov)
    out = Vector{Float64}(undef, Int(nv * nv))
    _check(ccall(_sym(:nthwise_gaussian_covariance_to_correlation), Int32, (Ptr{Float64}, Csize_t, Ptr{Float64}), buf, nv, out))
    return _from_rm2(out, nv, nv)
end

function correlation_to_mutual_information(cov::AbstractMatrix{<:Real})::Matrix{Float64}
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    buf, nv, _ = _to_rm2_f64(cov)
    out = Vector{Float64}(undef, Int(nv * nv))
    _check(ccall(_sym(:nthwise_gaussian_correlation_to_mi), Int32, (Ptr{Float64}, Csize_t, Ptr{Float64}), buf, nv, out))
    return _from_rm2(out, nv, nv)
end

function copula_transform(data::AbstractMatrix{<:Real})
    buf, nv, ns = _to_rm2_f64(data)
    z = Vector{Float64}(undef, Int(nv * ns))
    r = Vector{Float64}(undef, Int(nv * ns))
    _check(ccall(_sym(:nthwise_gaussian_copula_transform), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Float64}), buf, nv, ns, z, r))
    return (_from_rm2(z, nv, ns), _from_rm2(r, nv, ns))
end

function _opt_cov(cov, nv::Csize_t)
    if cov === nothing
        return Float64[], Ptr{Float64}(C_NULL)
    end
    cb, r, c = _to_rm2_f64(cov)
    (r == nv && c == nv) || throw(ArgumentError("cov must have shape ($nv, $nv)"))
    return cb, pointer(cb)
end

# -------------------------------------------------------------------------
# Shannon & Multivariate MI
# -------------------------------------------------------------------------

function _cov_measure(sym::Symbol, cov::AbstractMatrix{<:Real}; idxs = nothing)::Float64
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    cb, nv, _ = _to_rm2_f64(cov)
    iv, ip, il = _idx0_opt(idxs)
    out = Ref{Float64}(0.0)
    GC.@preserve iv begin
        _check(ccall(_sym(sym), Int32, (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}), cb, nv, ip, il, out))
    end
    return out[]
end

function _local_measure(sym::Symbol, data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    iv, ip, il = _idx0_opt(idxs)
    out = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb iv begin
        _check(ccall(_sym(sym), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Ptr{Float64}), db, nv, ns, cp, ip, il, out))
    end
    return out
end

differential_entropy(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_differential_entropy, cov; idxs = idxs)
local_differential_entropy(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_differential_entropy, data; cov = cov, idxs = idxs)
total_correlation(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_total_correlation, cov; idxs = idxs)
local_total_correlation(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_total_correlation, data; cov = cov, idxs = idxs)
s_information(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_s_information, cov; idxs = idxs)
local_s_information(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_s_information, data; cov = cov, idxs = idxs)
dual_total_correlation(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_dual_total_correlation, cov; idxs = idxs)
local_dual_total_correlation(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_dual_total_correlation, data; cov = cov, idxs = idxs)
o_information(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_o_information, cov; idxs = idxs)
local_o_information(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_o_information, data; cov = cov, idxs = idxs)
description_complexity(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_description_complexity, cov; idxs = idxs)
local_description_complexity(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_description_complexity, data; cov = cov, idxs = idxs)
co_information(cov::AbstractMatrix{<:Real}; idxs = nothing) = _cov_measure(:nthwise_gaussian_co_information, cov; idxs = idxs)
local_co_information(data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing) = _local_measure(:nthwise_gaussian_local_co_information, data; cov = cov, idxs = idxs)

function local_differential_entropy(data::AbstractVector{<:Real})::Vector{Float64}
    d = Float64.(collect(data))
    out = Vector{Float64}(undef, length(d))
    _check(ccall(_sym(:nthwise_gaussian_local_differential_entropy_1d), Int32, (Ptr{Float64}, Csize_t, Ptr{Float64}), d, Csize_t(length(d)), out))
    return out
end

function delta_k(k::Integer, cov::AbstractMatrix{<:Real}; idxs = nothing)::Float64
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    cb, nv, _ = _to_rm2_f64(cov)
    iv, ip, il = _idx0_opt(idxs)
    out = Ref{Float64}(0.0)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_gaussian_delta_k), Int32, (Int64, Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}), Int64(k), cb, nv, ip, il, out))
    end
    return out[]
end

function local_delta_k(k::Integer, data::AbstractMatrix{<:Real}; cov = nothing, idxs = nothing)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    iv, ip, il = _idx0_opt(idxs)
    out = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb iv begin
        _check(ccall(_sym(:nthwise_gaussian_local_delta_k), Int32, (Int64, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Ptr{Float64}), Int64(k), db, nv, ns, cp, ip, il, out))
    end
    return out
end

function conditional_entropy(idxs_x, idxs_y, cov::AbstractMatrix{<:Real})::Float64
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    cb, nv, _ = _to_rm2_f64(cov)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_gaussian_conditional_entropy), Int32, (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}), cb, nv, ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), out))
    return out[]
end

function local_conditional_entropy(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; cov = nothing)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    out = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_gaussian_local_conditional_entropy), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}), db, nv, ns, cp, ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), out))
    end
    return out
end

function mutual_information(idxs_x, idxs_y, cov::AbstractMatrix{<:Real})::Float64
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    cb, nv, _ = _to_rm2_f64(cov)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_gaussian_mutual_information), Int32, (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}), cb, nv, ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), out))
    return out[]
end

function local_mutual_information(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; cov = nothing)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    out = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_gaussian_local_mutual_information), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}), db, nv, ns, cp, ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), out))
    end
    return out
end

function conditional_mutual_information(idxs_x, idxs_y, idxs_z, cov::AbstractMatrix{<:Real})::Float64
    size(cov, 1) == size(cov, 2) || throw(ArgumentError("cov must be square"))
    cb, nv, _ = _to_rm2_f64(cov)
    ix, iy, iz = _idx0(idxs_x), _idx0(idxs_y), _idx0(idxs_z)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_gaussian_conditional_mutual_information), Int32, (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}), cb, nv, ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), iz, Csize_t(length(iz)), out))
    return out[]
end

function local_conditional_mutual_information(idxs_x, idxs_y, idxs_z, data::AbstractMatrix{<:Real}; cov = nothing)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    ix, iy, iz = _idx0(idxs_x), _idx0(idxs_y), _idx0(idxs_z)
    out = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb begin
        _check(ccall(_sym(:nthwise_gaussian_local_conditional_mutual_information), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}), db, nv, ns, cp, ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), iz, Csize_t(length(iz)), out))
    end
    return out
end

function kullback_leibler_divergence(
    cov_posterior::AbstractMatrix{<:Real},
    cov_prior::AbstractMatrix{<:Real};
    mu_posterior::Union{Nothing, AbstractVector{<:Real}} = nothing,
    mu_prior::Union{Nothing, AbstractVector{<:Real}} = nothing,
)::Float64
    size(cov_posterior) == size(cov_prior) || throw(ArgumentError("Covariance shapes must match"))
    cp, nv, _ = _to_rm2_f64(cov_posterior)
    cq, _, _ = _to_rm2_f64(cov_prior)
    mp = mu_posterior === nothing ? Float64[] : Float64.(collect(mu_posterior))
    mq = mu_prior === nothing ? Float64[] : Float64.(collect(mu_prior))
    out = Ref{Float64}(0.0)
    _check(
        ccall(
            _sym(:nthwise_gaussian_kl_divergence),
            Int32,
            (Ptr{Float64}, Ptr{Float64}, Csize_t, Ptr{Float64}, Ptr{Float64}, Ref{Float64}),
            cp,
            cq,
            nv,
            isempty(mp) ? C_NULL : mp,
            isempty(mq) ? C_NULL : mq,
            out,
        ),
    )
    return out[]
end

function local_kullback_leibler_divergence(
    cov_posterior::AbstractMatrix{<:Real},
    cov_prior::AbstractMatrix{<:Real},
    data::AbstractMatrix{<:Real},
)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    cp, _, _ = _to_rm2_f64(cov_posterior)
    cq, _, _ = _to_rm2_f64(cov_prior)
    out = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_gaussian_local_kl_divergence), Int32, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}), cp, cq, db, nv, ns, out))
    return out
end

function tse_complexity(cov::AbstractMatrix{<:Real}; num_samples::Integer = 100, seed::Integer = 0)::Float64
    cb, nv, _ = _to_rm2_f64(cov)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_gaussian_tse_complexity), Int32, (Ptr{Float64}, Csize_t, Csize_t, UInt64, Ref{Float64}), cb, nv, Csize_t(num_samples), UInt64(seed), out))
    return out[]
end

function connected_information(cov::AbstractMatrix{<:Real}; idxs = nothing, maximum_order::Union{Nothing, Integer} = nothing)::Vector{Float64}
    cb, nv, _ = _to_rm2_f64(cov)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    mo = maximum_order === nothing ? d : Int(maximum_order)
    out = Vector{Float64}(undef, max(mo - 1, 0))
    len_ref = Ref{Csize_t}(0)
    GC.@preserve iv begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_connected_information),
                Int32,
                (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Ptr{Float64}, Ref{Csize_t}),
                cb,
                nv,
                ip,
                il,
                maximum_order !== nothing,
                maximum_order === nothing ? Csize_t(0) : Csize_t(maximum_order),
                isempty(out) ? C_NULL : out,
                len_ref,
            ),
        )
    end
    return out[1:Int(len_ref[])]
end

# -------------------------------------------------------------------------
# Decompositions
# -------------------------------------------------------------------------

function partial_entropy_decomposition(data::AbstractMatrix{<:Real}; inputs = nothing, cov = nothing)
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    iv, ip, il = _idx0_opt(inputs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve cb iv begin
        _check(ccall(_sym(:nthwise_gaussian_ped), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Ref{Ptr{Cvoid}}), db, nv, ns, ip, il, cp, ref))
    end
    return _extract_decomp(ref[])
end

function partial_information_decomposition(
    inputs,
    target;
    data::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    cov::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    redundancy_function::AbstractString = "mmi",
)
    (data !== nothing || cov !== nothing) || throw(ArgumentError("Provide data and/or cov"))
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nv, ns = data === nothing ? (Float64[], Csize_t(size(cov, 1)), Csize_t(0)) : _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve db cb begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_pid),
                Int32,
                (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Cstring, Ref{Ptr{Cvoid}}),
                inp,
                Csize_t(length(inp)),
                tgt,
                Csize_t(length(tgt)),
                data === nothing ? C_NULL : pointer(db),
                nv,
                ns,
                cp,
                String(redundancy_function),
                ref,
            ),
        )
    end
    return _extract_decomp(ref[])
end

function integrated_information_decomposition(
    inputs,
    target;
    data::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    cov::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    redundancy_function::AbstractString = "mmi",
)
    (data !== nothing || cov !== nothing) || throw(ArgumentError("Provide data and/or cov"))
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nv, ns = data === nothing ? (Float64[], Csize_t(size(cov, 1)), Csize_t(0)) : _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve db cb begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_phiid),
                Int32,
                (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Cstring, Ref{Ptr{Cvoid}}),
                inp,
                Csize_t(length(inp)),
                tgt,
                Csize_t(length(tgt)),
                data === nothing ? C_NULL : pointer(db),
                nv,
                ns,
                cp,
                String(redundancy_function),
                ref,
            ),
        )
    end
    return _extract_decomp(ref[])
end

function generalized_information_decomposition(
    inputs,
    data::AbstractMatrix{<:Real},
    cov_posterior::AbstractMatrix{<:Real},
    cov_prior::AbstractMatrix{<:Real},
)
    inp = _idx0(inputs)
    db, nv, ns = _to_rm2_f64(data)
    cp, _, _ = _to_rm2_f64(cov_posterior)
    cq, _, _ = _to_rm2_f64(cov_prior)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_gaussian_gid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Float64}, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), db, nv, ns, cp, cq, ref))
    return _extract_decomp(ref[])
end

function idep_partial_information_decomposition(
    input_0,
    input_1,
    target;
    cov::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
    data::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
)
    (data !== nothing || cov !== nothing) || throw(ArgumentError("Provide cov and/or data"))
    i0, i1, tgt = _idx0(input_0), _idx0(input_1), _idx0(target)
    db, nv, ns = data === nothing ? (Float64[], Csize_t(size(cov, 1)), Csize_t(0)) : _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    out = Ref{CIDepResult}()
    GC.@preserve db cb begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_idep_pid),
                Int32,
                (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Ptr{Float64}, Csize_t, Csize_t, Ref{CIDepResult}),
                i0,
                Csize_t(length(i0)),
                i1,
                Csize_t(length(i1)),
                tgt,
                Csize_t(length(tgt)),
                cp,
                data === nothing ? C_NULL : pointer(db),
                nv,
                ns,
                out,
            ),
        )
    end
    r = out[]
    return (unq0 = r.unq0, unq1 = r.unq1, red = r.red, syn = r.syn)
end

# -------------------------------------------------------------------------
# Alpha-synergy, Spectra, Temporal Rates, Optimization
# -------------------------------------------------------------------------

function alpha_synergistic_entropy(
    data::AbstractMatrix{<:Real},
    alpha::Integer;
    cov = nothing,
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve cb iv begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_alpha_synergistic_entropy),
                Int32,
                (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Csize_t, Bool, Csize_t, Cstring, UInt64, Ref{Float64}, Ptr{Float64}),
                db, nv, ns, cp, ip, il, Csize_t(alpha), num_samples !== nothing,
                num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), UInt64(seed), avg, loc,
            ),
        )
    end
    return (local_values = loc, avg = avg[])
end

function partial_entropy_spectra(
    data::AbstractMatrix{<:Real};
    cov = nothing,
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve cb iv begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_partial_entropy_spectra),
                Int32,
                (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
                db, nv, ns, cp, ip, il, num_samples !== nothing,
                num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), UInt64(seed), avg, loc,
            ),
        )
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_kullback_leibler_spectra(
    data::AbstractMatrix{<:Real},
    cov_posterior::AbstractMatrix{<:Real},
    cov_prior::AbstractMatrix{<:Real};
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    db, nv, ns = _to_rm2_f64(data)
    cp, _, _ = _to_rm2_f64(cov_posterior)
    cq, _, _ = _to_rm2_f64(cov_prior)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve iv begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_partial_kl_spectra),
                Int32,
                (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
                db, nv, ns, cp, cq, ip, il, num_samples !== nothing,
                num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), UInt64(seed), avg, loc,
            ),
        )
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_total_correlation_spectra(
    data::AbstractMatrix{<:Real};
    cov = nothing,
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve cb iv begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_partial_tc_spectra),
                Int32,
                (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
                db, nv, ns, cp, ip, il, num_samples !== nothing,
                num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), UInt64(seed), avg, loc,
            ),
        )
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_information_spectra(
    inputs,
    target,
    data::AbstractMatrix{<:Real};
    cov = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    seed::Integer = 0,
)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nv, ns = _to_rm2_f64(data)
    cb, cp = _opt_cov(cov, nv)
    d = length(inp)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve cb begin
        _check(
            ccall(
                _sym(:nthwise_gaussian_partial_info_spectra),
                Int32,
                (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Bool, Csize_t, Cstring, UInt64, Ptr{Float64}, Ptr{Float64}),
                inp, Csize_t(d), tgt, Csize_t(length(tgt)), db, nv, ns, cp, num_samples !== nothing,
                num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), UInt64(seed), avg, loc,
            ),
        )
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function fftfreqs_hz(nperseg::Integer, fs::Real)::Vector{Float64}
    out = Vector{Float64}(undef, Int(nperseg))
    _check(ccall(_sym(:nthwise_gaussian_fftfreqs_hz), Int32, (Csize_t, Float64, Ptr{Float64}), Csize_t(nperseg), Float64(fs), out))
    return out
end

function construct_csd_tensor(idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256)
    id = _idx0(idxs)
    db, nv, ns = _to_rm2_f64(data)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_gaussian_construct_csd_tensor), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Csize_t, Ref{Ptr{Cvoid}}), id, Csize_t(length(id)), db, nv, ns, Float64(fs), Csize_t(nperseg), ref))
    ptr = ref[]
    try
        d_ref, nf_ref = Ref{Csize_t}(0), Ref{Csize_t}(0)
        _check(ccall(_sym(:nthwise_csd_result_dims), Int32, (Ptr{Cvoid}, Ref{Csize_t}, Ref{Csize_t}), ptr, d_ref, nf_ref))
        d, nf = Int(d_ref[]), Int(nf_ref[])
        re = Vector{Float64}(undef, d * d * nf)
        im = Vector{Float64}(undef, d * d * nf)
        omega = Vector{Float64}(undef, nf)
        _check(ccall(_sym(:nthwise_csd_result_copy), Int32, (Ptr{Cvoid}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}), ptr, re, im, omega))
        tensor = complex.(_from_rm3(re, d, d, nf), _from_rm3(im, d, d, nf))
        return (csd = tensor, omega = omega)
    finally
        ccall(_sym(:nthwise_csd_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function _gauss_rate(sym::Symbol, idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256)
    id = _idx0(idxs)
    db, nv, ns = _to_rm2_f64(data)
    m = min(Int(nperseg), Int(ns))
    avg = Ref{Float64}(0.0)
    spec = Vector{Float64}(undef, m)
    nf = Ref{Csize_t}(0)
    _check(ccall(_sym(sym), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Csize_t, Ref{Float64}, Ptr{Float64}, Ref{Csize_t}), id, Csize_t(length(id)), db, nv, ns, Float64(fs), Csize_t(nperseg), avg, spec, nf))
    return (spectral = spec[1:Int(nf[])], avg = avg[])
end

differential_entropy_rate(idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256) = _gauss_rate(:nthwise_gaussian_differential_entropy_rate, idxs, data; fs = fs, nperseg = nperseg)
total_correlation_rate(idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256) = _gauss_rate(:nthwise_gaussian_total_correlation_rate, idxs, data; fs = fs, nperseg = nperseg)
s_information_rate(idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256) = _gauss_rate(:nthwise_gaussian_s_information_rate, idxs, data; fs = fs, nperseg = nperseg)
dual_total_correlation_rate(idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256) = _gauss_rate(:nthwise_gaussian_dual_total_correlation_rate, idxs, data; fs = fs, nperseg = nperseg)
o_information_rate(idxs, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256) = _gauss_rate(:nthwise_gaussian_o_information_rate, idxs, data; fs = fs, nperseg = nperseg)

function mutual_information_rate(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, nv, ns = _to_rm2_f64(data)
    m = min(Int(nperseg), Int(ns))
    avg = Ref{Float64}(0.0)
    spec = Vector{Float64}(undef, m)
    nf = Ref{Csize_t}(0)
    _check(ccall(_sym(:nthwise_gaussian_mutual_information_rate), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Csize_t, Ref{Float64}, Ptr{Float64}, Ref{Csize_t}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), db, nv, ns, Float64(fs), Csize_t(nperseg), avg, spec, nf))
    return (spectral = spec[1:Int(nf[])], avg = avg[])
end

function k_wms_rate(idxs, k::Integer, data::AbstractMatrix{<:Real}; fs::Real = 1.0, nperseg::Integer = 256)
    id = _idx0(idxs)
    db, nv, ns = _to_rm2_f64(data)
    m = min(Int(nperseg), Int(ns))
    avg = Ref{Float64}(0.0)
    spec = Vector{Float64}(undef, m)
    nf = Ref{Csize_t}(0)
    _check(ccall(_sym(:nthwise_gaussian_k_wms_rate), Int32, (Ptr{Csize_t}, Csize_t, Int64, Ptr{Float64}, Csize_t, Csize_t, Float64, Csize_t, Ref{Float64}, Ptr{Float64}, Ref{Csize_t}), id, Csize_t(length(id)), Int64(k), db, nv, ns, Float64(fs), Csize_t(nperseg), avg, spec, nf))
    return (spectral = spec[1:Int(nf[])], avg = avg[])
end

function constrained_maximum_entropy_covariance(
    cov::AbstractMatrix{<:Real};
    marginal_constraints = nothing,
    order::Union{Nothing, Integer} = nothing,
    max_iters::Integer = 1000,
    tol::Real = 1e-8,
)::Matrix{Float64}
    cb, nv, _ = _to_rm2_f64(cov)
    cflat, clens = Csize_t[], Csize_t[]
    if marginal_constraints !== nothing
        for g in marginal_constraints
            g0 = _idx0(g)
            append!(cflat, g0)
            push!(clens, Csize_t(length(g0)))
        end
    end
    out = Vector{Float64}(undef, Int(nv * nv))
    _check(
        ccall(
            _sym(:nthwise_gaussian_maxent_covariance),
            Int32,
            (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Csize_t, Float64, Ptr{Float64}),
            cb, nv, isempty(cflat) ? C_NULL : cflat, isempty(clens) ? C_NULL : clens,
            Csize_t(length(clens)), order !== nothing, order === nothing ? Csize_t(0) : Csize_t(order),
            Csize_t(max_iters), Float64(tol), out,
        ),
    )
    return _from_rm2(out, nv, nv)
end

function irreducible_synergy(cov::AbstractMatrix{<:Real}, inputs)::Bool
    cb, nv, _ = _to_rm2_f64(cov)
    inp = _idx0(inputs)
    flag = Ref{Bool}(false)
    _check(ccall(_sym(:nthwise_gaussian_irreducible_synergy), Int32, (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Bool}), cb, nv, inp, Csize_t(length(inp)), flag))
    return flag[]
end

function simulated_annealing(
    cov::AbstractMatrix{<:Real},
    size_k::Integer;
    objective::AbstractString = "neg_o_information",
    temperature::Real = 1.0,
    cooling_rate::Real = 0.99,
    min_temperature::Real = 1e-3,
    iters_per_temperature::Integer = 50,
    convergence_window::Integer = 10,
    convergence_threshold::Real = 1e-6,
    seed::Integer = 0,
)
    cb, nv, _ = _to_rm2_f64(cov)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(
        ccall(
            _sym(:nthwise_gaussian_simulated_annealing),
            Int32,
            (Ptr{Float64}, Csize_t, Cstring, Csize_t, Float64, Float64, Float64, Csize_t, Csize_t, Float64, UInt64, Ref{Ptr{Cvoid}}),
            cb, nv, String(objective), Csize_t(size_k), Float64(temperature), Float64(cooling_rate),
            Float64(min_temperature), Csize_t(iters_per_temperature), Csize_t(convergence_window),
            Float64(convergence_threshold), UInt64(seed), ref,
        ),
    )
    ptr = ref[]
    try
        best_val = ccall(_sym(:nthwise_sa_result_best_val), Float64, (Ptr{Cvoid},), ptr)
        slen = Int(ccall(_sym(:nthwise_sa_result_set_len), Csize_t, (Ptr{Cvoid},), ptr))
        tlen = Int(ccall(_sym(:nthwise_sa_result_trace_len), Csize_t, (Ptr{Cvoid},), ptr))
        bset = Vector{Csize_t}(undef, slen)
        trace = Vector{Float64}(undef, tlen)
        _check(ccall(_sym(:nthwise_sa_result_copy), Int32, (Ptr{Cvoid}, Ptr{Csize_t}, Ptr{Float64}), ptr, bset, trace))
        return (best_set = Int.(bset) .+ 1, best_val = best_val, trace = trace)
    finally
        ccall(_sym(:nthwise_sa_result_free), Cvoid, (Ptr{Cvoid},), ptr)
    end
end

function neg_o_information(cov::AbstractMatrix{<:Real}; idxs = nothing)::Float64
    cb, nv, _ = _to_rm2_f64(cov)
    iv, ip, il = _idx0_opt(idxs)
    out = Ref{Float64}(0.0)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_gaussian_neg_o_information), Int32, (Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}), cb, nv, ip, il, out))
    end
    return out[]
end

representational_complexity(avg::AbstractDict; comparator = min)::Float64 =
    _representational_complexity(avg; comparator = comparator)

function information_decay(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
)::Matrix{Float64}
    db, nv, ns = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out * length(lg))
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_gaussian_decay), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Ptr{Float64}), db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), out))
    end
    return _from_rm2(out, n_out, length(lg))
end

function information_impact(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    horizon::AbstractString = "infinite",
)
    db, nv, ns = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_gaussian), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Ref{Ptr{Cvoid}}), db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(horizon), ref))
    end
    return _extract_impact_result(ref[])
end

function asymptotic_information(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_gaussian_asymptotic), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Ptr{Float64}), db, nv, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), out))
    end
    return out
end

export estimate_covariance,
    covariance_to_correlation,
    correlation_to_mutual_information,
    copula_transform,
    differential_entropy,
    local_differential_entropy,
    conditional_entropy,
    local_conditional_entropy,
    mutual_information,
    local_mutual_information,
    conditional_mutual_information,
    local_conditional_mutual_information,
    kullback_leibler_divergence,
    local_kullback_leibler_divergence,
    total_correlation,
    local_total_correlation,
    delta_k,
    local_delta_k,
    s_information,
    local_s_information,
    dual_total_correlation,
    local_dual_total_correlation,
    o_information,
    local_o_information,
    neg_o_information,
    description_complexity,
    local_description_complexity,
    co_information,
    local_co_information,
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
    fftfreqs_hz,
    construct_csd_tensor,
    differential_entropy_rate,
    mutual_information_rate,
    total_correlation_rate,
    k_wms_rate,
    s_information_rate,
    dual_total_correlation_rate,
    o_information_rate,
    information_decay,
    information_impact,
    asymptotic_information,
    constrained_maximum_entropy_covariance,
    irreducible_synergy,
    simulated_annealing

end # module Gaussian
