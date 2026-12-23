module KNN

using ..Nthwise:
    _sym,
    _check,
    _to_rm2_f64,
    _from_rm2,
    _idx0,
    _idx0_opt,
    _extract_decomp,
    _extract_impact_result,
    _representational_complexity,
    CIDepResult

function differential_entropy(
    data::AbstractMatrix{<:Real};
    k::Integer = 3,
    idxs = nothing,
    p::Real = Inf,
    noise_level::Real = 0.0,
    seed::Integer = 0,
)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_differential_entropy), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Float64, Float64, UInt64, Ref{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, Float64(p), Float64(noise_level), UInt64(seed), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function conditional_entropy(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; k::Integer = 3, p::Real = Inf)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, nv, ns = _to_rm2_f64(data)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_knn_conditional_entropy), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), Csize_t(k), db, nv, ns, Float64(p), avg, loc))
    return (local_values = loc, avg = avg[])
end

function mutual_information(
    idxs_x,
    idxs_y,
    data::AbstractMatrix{<:Real};
    k::Integer = 3,
    algorithm::Integer = 1,
    p::Real = Inf,
)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, nv, ns = _to_rm2_f64(data)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_knn_mutual_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), Csize_t(k), db, nv, ns, Csize_t(algorithm), Float64(p), avg, loc))
    return (local_values = loc, avg = avg[])
end

function conditional_mutual_information(idxs_x, idxs_y, idxs_z, data::AbstractMatrix{<:Real}; k::Integer = 3, p::Real = Inf)
    ix, iy, iz = _idx0(idxs_x), _idx0(idxs_y), _idx0(idxs_z)
    db, nv, ns = _to_rm2_f64(data)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_knn_conditional_mutual_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), iz, Csize_t(length(iz)), Csize_t(k), db, nv, ns, Float64(p), avg, loc))
    return (local_values = loc, avg = avg[])
end

function kullback_leibler_divergence(
    posterior_data::AbstractMatrix{<:Real},
    prior_data::AbstractMatrix{<:Real};
    k::Integer = 3,
    p::Real = Inf,
)
    pb, nv, npost = _to_rm2_f64(posterior_data)
    qb, nv2, nprior = _to_rm2_f64(prior_data)
    nv == nv2 || throw(ArgumentError("posterior and prior must have the same number of rows"))
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(npost))
    _check(ccall(_sym(:nthwise_knn_kl_divergence), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), pb, nv, npost, qb, nprior, Csize_t(k), Float64(p), avg, loc))
    return (local_values = loc, avg = avg[])
end

function total_correlation(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing, algorithm::Integer = 1)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_total_correlation), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ref{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, Csize_t(algorithm), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function _knn_multi(sym::Symbol, data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(sym), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ref{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

dual_total_correlation(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing) = _knn_multi(:nthwise_knn_dual_total_correlation, data; k = k, idxs = idxs)
s_information(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing) = _knn_multi(:nthwise_knn_s_information, data; k = k, idxs = idxs)
o_information(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing) = _knn_multi(:nthwise_knn_o_information, data; k = k, idxs = idxs)
description_complexity(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing) = _knn_multi(:nthwise_knn_description_complexity, data; k = k, idxs = idxs)

function co_information(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing, p::Real = Inf)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_co_information), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, Float64(p), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function tse_complexity(data::AbstractMatrix{<:Real}; k::Integer = 3, num_samples::Integer = 100, idxs = nothing, algorithm::Integer = 1, seed::Integer = 0)::Float64
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    out = Ref{Float64}(0.0)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_tse_complexity), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, UInt64, Ref{Float64}), db, nv, ns, Csize_t(k), Csize_t(num_samples), ip, il, Csize_t(algorithm), UInt64(seed), out))
    end
    return out[]
end

function connected_information(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing, maximum_order::Union{Nothing, Integer} = nothing, n_bins::Union{Nothing, Integer} = nothing)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    mo = maximum_order === nothing ? d : Int(maximum_order)
    out = Vector{Float64}(undef, max(mo - 1, 0))
    len_ref = Ref{Csize_t}(0)
    GC.@preserve iv begin
        _check(
            ccall(
                _sym(:nthwise_knn_connected_information),
                Int32,
                (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Bool, Csize_t, Ptr{Float64}, Ref{Csize_t}),
                db, nv, ns, Csize_t(k), ip, il,
                maximum_order !== nothing, maximum_order === nothing ? Csize_t(0) : Csize_t(maximum_order),
                n_bins !== nothing, n_bins === nothing ? Csize_t(0) : Csize_t(n_bins),
                isempty(out) ? C_NULL : out, len_ref,
            ),
        )
    end
    return out[1:Int(len_ref[])]
end

function partial_entropy_decomposition(data::AbstractMatrix{<:Real}; k::Integer = 3, inputs = nothing, p::Real = Inf)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(inputs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_ped), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Float64, Ref{Ptr{Cvoid}}), db, nv, ns, Csize_t(k), ip, il, Float64(p), ref))
    end
    return _extract_decomp(ref[])
end

function partial_information_decomposition(inputs, target, data::AbstractMatrix{<:Real}; k::Integer = 3, redundancy_function::AbstractString = "mmi", algorithm::Integer = 1, p::Real = Inf)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nv, ns = _to_rm2_f64(data)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_knn_pid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Cstring, Csize_t, Float64, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), tgt, Csize_t(length(tgt)), db, nv, ns, Csize_t(k), String(redundancy_function), Csize_t(algorithm), Float64(p), ref))
    return _extract_decomp(ref[])
end

function integrated_information_decomposition(inputs, target, data::AbstractMatrix{<:Real}; k::Integer = 3, redundancy_function::AbstractString = "mmi", algorithm::Integer = 1, p::Real = Inf)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nv, ns = _to_rm2_f64(data)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_knn_phiid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Cstring, Csize_t, Float64, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), tgt, Csize_t(length(tgt)), db, nv, ns, Csize_t(k), String(redundancy_function), Csize_t(algorithm), Float64(p), ref))
    return _extract_decomp(ref[])
end

function generalized_information_decomposition(inputs, posterior_data::AbstractMatrix{<:Real}, prior_data::AbstractMatrix{<:Real}; k::Integer = 3, p::Real = Inf)
    inp = _idx0(inputs)
    pb, nv, npost = _to_rm2_f64(posterior_data)
    qb, nv2, nprior = _to_rm2_f64(prior_data)
    nv == nv2 || throw(ArgumentError("posterior and prior must have identical rows"))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_knn_gid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Float64, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), pb, nv, npost, qb, nprior, Csize_t(k), Float64(p), ref))
    return _extract_decomp(ref[])
end

function idep_partial_information_decomposition(input_0, input_1, target, data::AbstractMatrix{<:Real}; k::Integer = 3, algorithm::Integer = 1, p::Real = Inf, n_bins::Union{Nothing, Integer} = nothing, seed::Integer = 0)
    i0, i1, tgt = _idx0(input_0), _idx0(input_1), _idx0(target)
    db, nv, ns = _to_rm2_f64(data)
    out = Ref{CIDepResult}()
    _check(
        ccall(
            _sym(:nthwise_knn_idep_pid),
            Int32,
            (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Float64, Bool, Csize_t, UInt64, Ref{CIDepResult}),
            i0, Csize_t(length(i0)), i1, Csize_t(length(i1)), tgt, Csize_t(length(tgt)),
            db, nv, ns, Csize_t(k), Csize_t(algorithm), Float64(p),
            n_bins !== nothing, n_bins === nothing ? Csize_t(0) : Csize_t(n_bins), UInt64(seed), out,
        ),
    )
    r = out[]
    return (unq0 = r.unq0, unq1 = r.unq1, red = r.red, syn = r.syn)
end

function alpha_synergistic_entropy(data::AbstractMatrix{<:Real}, alpha::Integer; k::Integer = 3, idxs = nothing, num_samples::Union{Nothing, Integer} = nothing, definition::AbstractString = "min", p::Real = Inf, seed::Integer = 0)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_alpha_synergistic_entropy), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Bool, Csize_t, Cstring, Float64, UInt64, Ref{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, Csize_t(alpha), num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), Float64(p), UInt64(seed), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function partial_entropy_spectra(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing, num_samples::Union{Nothing, Integer} = nothing, definition::AbstractString = "min", p::Real = Inf, seed::Integer = 0)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_partial_entropy_spectra), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Float64, UInt64, Ptr{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), Float64(p), UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_kullback_leibler_spectra(posterior_data::AbstractMatrix{<:Real}, prior_data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing, num_samples::Union{Nothing, Integer} = nothing, definition::AbstractString = "min", p::Real = Inf, seed::Integer = 0)
    pb, nv, npost = _to_rm2_f64(posterior_data)
    qb, nv2, nprior = _to_rm2_f64(prior_data)
    nv == nv2 || throw(ArgumentError("posterior and prior must have identical rows"))
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(npost))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_partial_kl_spectra), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Float64, UInt64, Ptr{Float64}, Ptr{Float64}), pb, nv, npost, qb, nprior, Csize_t(k), ip, il, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), Float64(p), UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, npost), avg = avg)
end

function partial_total_correlation_spectra(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing, num_samples::Union{Nothing, Integer} = nothing, definition::AbstractString = "min", p::Real = Inf, seed::Integer = 0)
    db, nv, ns = _to_rm2_f64(data)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nv) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_knn_partial_tc_spectra), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Float64, UInt64, Ptr{Float64}, Ptr{Float64}), db, nv, ns, Csize_t(k), ip, il, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), Float64(p), UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_information_spectra(inputs, target, data::AbstractMatrix{<:Real}; k::Integer = 3, num_samples::Union{Nothing, Integer} = nothing, definition::AbstractString = "min", p::Real = Inf, seed::Integer = 0)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nv, ns = _to_rm2_f64(data)
    d = length(inp)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    _check(ccall(_sym(:nthwise_knn_partial_info_spectra), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Bool, Csize_t, Cstring, Float64, UInt64, Ptr{Float64}, Ptr{Float64}), inp, Csize_t(d), tgt, Csize_t(length(tgt)), db, nv, ns, Csize_t(k), num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), Float64(p), UInt64(seed), avg, loc))
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function sample_entropy(idx::Integer, data::AbstractMatrix{<:Real}; m::Integer = 2, r::Real = 0.2, normalize_r::Bool = true, norm::Real = Inf)::Float64
    db, nv, ns = _to_rm2_f64(data)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_knn_sample_entropy), Int32, (Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Float64, Bool, Float64, Ref{Float64}), Csize_t(idx - 1), db, nv, ns, Csize_t(m), Float64(r), Bool(normalize_r), Float64(norm), out))
    return out[]
end

function cross_sample_entropy(idx_x::Integer, idx_y::Integer, data::AbstractMatrix{<:Real}; m::Integer = 2, r::Real = 0.2, norm::Real = Inf)::Float64
    db, nv, ns = _to_rm2_f64(data)
    out = Ref{Float64}(0.0)
    _check(ccall(_sym(:nthwise_knn_cross_sample_entropy), Int32, (Csize_t, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Float64, Float64, Ref{Float64}), Csize_t(idx_x - 1), Csize_t(idx_y - 1), db, nv, ns, Csize_t(m), Float64(r), Float64(norm), out))
    return out[]
end

function _knn_rate(sym::Symbol, idxs, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf)
    id = _idx0(idxs)
    db, nv, ns = _to_rm2_f64(data)
    n_eff = max(Int(ns) - Int(lag), 0)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    _check(ccall(_sym(sym), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), id, Csize_t(length(id)), db, nv, ns, Csize_t(k), Csize_t(lag), Float64(p), avg, loc))
    return (local_values = loc, avg = avg[])
end

differential_entropy_rate(idxs, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf) = _knn_rate(:nthwise_knn_differential_entropy_rate, idxs, data; k = k, lag = lag, p = p)
total_correlation_rate(idxs, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf) = _knn_rate(:nthwise_knn_total_correlation_rate, idxs, data; k = k, lag = lag, p = p)
dual_total_correlation_rate(idxs, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf) = _knn_rate(:nthwise_knn_dual_total_correlation_rate, idxs, data; k = k, lag = lag, p = p)
s_information_rate(idxs, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf) = _knn_rate(:nthwise_knn_s_information_rate, idxs, data; k = k, lag = lag, p = p)
o_information_rate(idxs, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf) = _knn_rate(:nthwise_knn_o_information_rate, idxs, data; k = k, lag = lag, p = p)

function mutual_information_rate(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; k::Integer = 3, lag::Integer = 1, p::Real = Inf)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, nv, ns = _to_rm2_f64(data)
    n_eff = max(Int(ns) - Int(lag), 0)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    _check(ccall(_sym(:nthwise_knn_mutual_information_rate), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Csize_t, Float64, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), db, nv, ns, Csize_t(k), Csize_t(lag), Float64(p), avg, loc))
    return (local_values = loc, avg = avg[])
end

mutual_information_1(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; k::Integer = 3, p::Real = Inf) =
    mutual_information(idxs_x, idxs_y, data; k = k, algorithm = 1, p = p)

mutual_information_2(idxs_x, idxs_y, data::AbstractMatrix{<:Real}; k::Integer = 3, p::Real = Inf) =
    mutual_information(idxs_x, idxs_y, data; k = k, algorithm = 2, p = p)

total_correlation_1(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing) =
    total_correlation(data; k = k, idxs = idxs, algorithm = 1)

total_correlation_2(data::AbstractMatrix{<:Real}; k::Integer = 3, idxs = nothing) =
    total_correlation(data; k = k, idxs = idxs, algorithm = 2)

function local_precompute_sources(
    data::AbstractMatrix{<:Real};
    k::Integer = 5,
    p::Real = Inf,
)::Dict{Tuple{Vararg{Int}}, Vector{Float64}}
    db, nv, ns = _to_rm2_f64(data)
    d = Int(nv)
    n_subsets = (1 << d) - 1
    buf = Vector{Float64}(undef, n_subsets * Int(ns))
    _check(ccall(_sym(:nthwise_knn_local_precompute_sources), Int32, (Ptr{Float64}, Csize_t, Csize_t, Csize_t, Float64, Ptr{Float64}), db, nv, ns, Csize_t(k), Float64(p), buf))
    out = Dict{Tuple{Vararg{Int}}, Vector{Float64}}()
    n_s = Int(ns)
    for mask in 1:n_subsets
        key = Tuple(i for i in 1:d if ((mask >> (i - 1)) & 1) != 0)
        offset = (mask - 1) * n_s
        out[key] = buf[offset + 1:offset + n_s]
    end
    return out
end

representational_complexity(avg::AbstractDict; comparator = min)::Float64 =
    _representational_complexity(avg; comparator = comparator)

function information_decay(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    k::Integer = 5,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    algorithm::Integer = 1,
    p::Real = Inf,
)::Matrix{Float64}
    db, nv, ns = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out * length(lg))
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_knn_decay), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Csize_t, Float64, Ptr{Float64}), db, nv, ns, lg, Csize_t(length(lg)), Csize_t(k), tp, tl, sp, sl, String(mode), Csize_t(algorithm), Float64(p), out))
    end
    return _from_rm2(out, n_out, length(lg))
end

function information_impact(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    k::Integer = 5,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    horizon::AbstractString = "infinite",
    algorithm::Integer = 1,
    p::Real = Inf,
)
    db, nv, ns = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_knn), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Csize_t, Float64, Ref{Ptr{Cvoid}}), db, nv, ns, lg, Csize_t(length(lg)), Csize_t(k), tp, tl, sp, sl, String(mode), String(model), String(horizon), Csize_t(algorithm), Float64(p), ref))
    end
    return _extract_impact_result(ref[])
end

function asymptotic_information(
    data::AbstractMatrix{<:Real};
    lags = 1:16,
    k::Integer = 5,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    algorithm::Integer = 1,
    p::Real = Inf,
)::Vector{Float64}
    db, nv, ns = _to_rm2_f64(data)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nv) : length(tv)
    out = Vector{Float64}(undef, n_out)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_knn_asymptotic), Int32, (Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Csize_t, Float64, Ptr{Float64}), db, nv, ns, lg, Csize_t(length(lg)), Csize_t(k), tp, tl, sp, sl, String(mode), String(model), Csize_t(algorithm), Float64(p), out))
    end
    return out
end

export differential_entropy,
    conditional_entropy,
    mutual_information,
    mutual_information_1,
    mutual_information_2,
    conditional_mutual_information,
    kullback_leibler_divergence,
    total_correlation,
    total_correlation_1,
    total_correlation_2,
    dual_total_correlation,
    s_information,
    o_information,
    description_complexity,
    co_information,
    tse_complexity,
    connected_information,
    local_precompute_sources,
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
    sample_entropy,
    cross_sample_entropy,
    differential_entropy_rate,
    mutual_information_rate,
    total_correlation_rate,
    dual_total_correlation_rate,
    s_information_rate,
    o_information_rate,
    information_decay,
    information_impact,
    asymptotic_information

end # module KNN
