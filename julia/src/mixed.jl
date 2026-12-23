module Mixed

using ..Nthwise:
    _sym,
    _check,
    _to_rm2_i64,
    _to_rm2_f64,
    _from_rm2,
    _idx0,
    _idx0_opt,
    _extract_decomp,
    _extract_impact_result,
    _representational_complexity,
    CIDepResult

function _check_mixed(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real})
    size(d, 2) == size(c, 2) || throw(ArgumentError("discrete and continuous matrices must have equal sample counts (columns)"))
    db, nd, ns = _to_rm2_i64(d)
    cb, nc, _ = _to_rm2_f64(c)
    return db, nd, cb, nc, ns
end

function shannon_entropy(discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_mixed_shannon_entropy), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, String(continuous_estimator), Csize_t(k), avg, loc))
    return (local_values = loc, avg = avg[])
end

function conditional_entropy(discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; conditional::AbstractString = "discrete", continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_mixed_conditional_entropy), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, String(conditional), String(continuous_estimator), Csize_t(k), avg, loc))
    return (local_values = loc, avg = avg[])
end

function mutual_information(discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_mixed_mutual_information), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, String(continuous_estimator), Csize_t(k), avg, loc))
    return (local_values = loc, avg = avg[])
end

function conditional_mutual_information(idxs_x, idxs_y, idxs_z, discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    ix, iy, iz = _idx0(idxs_x), _idx0(idxs_y), _idx0(idxs_z)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    _check(ccall(_sym(:nthwise_mixed_conditional_mutual_information), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), iz, Csize_t(length(iz)), db, nd, cb, nc, ns, String(continuous_estimator), Csize_t(k), avg, loc))
    return (local_values = loc, avg = avg[])
end

function kullback_leibler_divergence(discrete_posterior::AbstractMatrix{<:Integer}, continuous_posterior::AbstractMatrix{<:Real}, discrete_prior::AbstractMatrix{<:Integer}, continuous_prior::AbstractMatrix{<:Real}; continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    dp, nd, cp, nc, npost = _check_mixed(discrete_posterior, continuous_posterior)
    dq, nd2, cq, nc2, nprior = _check_mixed(discrete_prior, continuous_prior)
    (nd == nd2 && nc == nc2) || throw(ArgumentError("posterior and prior must have identical variable counts"))
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(npost))
    _check(ccall(_sym(:nthwise_mixed_kl_divergence), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Int64}, Ptr{Float64}, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), dp, nd, cp, nc, npost, dq, cq, nprior, String(continuous_estimator), Csize_t(k), avg, loc))
    return (local_values = loc, avg = avg[])
end

function _mixed_multi(sym::Symbol, discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; idxs = nothing, continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(sym), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, ip, il, String(continuous_estimator), Csize_t(k), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

total_correlation(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_multi(:nthwise_mixed_total_correlation, d, c; kwargs...)
dual_total_correlation(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_multi(:nthwise_mixed_dual_total_correlation, d, c; kwargs...)
s_information(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_multi(:nthwise_mixed_s_information, d, c; kwargs...)
o_information(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_multi(:nthwise_mixed_o_information, d, c; kwargs...)
description_complexity(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_multi(:nthwise_mixed_description_complexity, d, c; kwargs...)
co_information(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_multi(:nthwise_mixed_co_information, d, c; kwargs...)

function partial_entropy_decomposition(discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; inputs = nothing, continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(inputs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_ped), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Csize_t, Ref{Ptr{Cvoid}}), db, nd, cb, nc, ns, ip, il, String(continuous_estimator), Csize_t(k), ref))
    end
    return _extract_decomp(ref[])
end

function partial_information_decomposition(inputs, target, discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; redundancy_function::AbstractString = "mmi", continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_mixed_pid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Cstring, Csize_t, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), tgt, Csize_t(length(tgt)), db, nd, cb, nc, ns, String(redundancy_function), String(continuous_estimator), Csize_t(k), ref))
    return _extract_decomp(ref[])
end

function integrated_information_decomposition(inputs, target, discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; redundancy_function::AbstractString = "mmi", continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_mixed_phiid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Cstring, Csize_t, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), tgt, Csize_t(length(tgt)), db, nd, cb, nc, ns, String(redundancy_function), String(continuous_estimator), Csize_t(k), ref))
    return _extract_decomp(ref[])
end

function idep_partial_information_decomposition(input_0, input_1, target, discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; continuous_estimator::AbstractString = "gaussian", k::Integer = 3, n_bins::Union{Nothing, Integer} = nothing, seed::Integer = 0)
    i0, i1, tgt = _idx0(input_0), _idx0(input_1), _idx0(target)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    out = Ref{CIDepResult}()
    _check(ccall(_sym(:nthwise_mixed_idep_pid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Cstring, Csize_t, Bool, Csize_t, UInt64, Ref{CIDepResult}), i0, Csize_t(length(i0)), i1, Csize_t(length(i1)), tgt, Csize_t(length(tgt)), db, nd, cb, nc, ns, String(continuous_estimator), Csize_t(k), n_bins !== nothing, n_bins === nothing ? Csize_t(0) : Csize_t(n_bins), UInt64(seed), out))
    r = out[]
    return (unq0 = r.unq0, unq1 = r.unq1, red = r.red, syn = r.syn)
end

function _mixed_rate(sym::Symbol, discrete_vars::AbstractMatrix{<:Integer}, continuous_vars::AbstractMatrix{<:Real}; idxs = nothing, lag::Integer = 1, continuous_estimator::AbstractString = "gaussian", k::Integer = 3)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    n_eff = max(Int(ns) - Int(lag), 0)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    GC.@preserve iv begin
        _check(ccall(_sym(sym), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), ip, il, db, nd, cb, nc, ns, Csize_t(lag), String(continuous_estimator), Csize_t(k), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

shannon_entropy_rate(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_rate(:nthwise_mixed_shannon_entropy_rate, d, c; kwargs...)
total_correlation_rate(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_rate(:nthwise_mixed_total_correlation_rate, d, c; kwargs...)
dual_total_correlation_rate(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_rate(:nthwise_mixed_dual_total_correlation_rate, d, c; kwargs...)
s_information_rate(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_rate(:nthwise_mixed_s_information_rate, d, c; kwargs...)
o_information_rate(d::AbstractMatrix{<:Integer}, c::AbstractMatrix{<:Real}; kwargs...) = _mixed_rate(:nthwise_mixed_o_information_rate, d, c; kwargs...)

function mutual_information_rate(
    idxs_x,
    idxs_y,
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    lag::Integer = 1,
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
)
    ix, iy = _idx0(idxs_x), _idx0(idxs_y)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    n_eff = max(Int(ns) - Int(lag), 0)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, n_eff)
    _check(ccall(_sym(:nthwise_mixed_mutual_information_rate), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Cstring, Csize_t, Ref{Float64}, Ptr{Float64}), ix, Csize_t(length(ix)), iy, Csize_t(length(iy)), db, nd, cb, nc, ns, Csize_t(lag), String(continuous_estimator), Csize_t(k), avg, loc))
    return (local_values = loc, avg = avg[])
end

function tse_complexity(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    num_samples::Integer = 100,
    idxs = nothing,
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    seed::Integer = 0,
)::Float64
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    out = Ref{Float64}(0.0)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_tse_complexity), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Csize_t, UInt64, Ref{Float64}), db, nd, cb, nc, ns, Csize_t(num_samples), ip, il, String(continuous_estimator), Csize_t(k), UInt64(seed), out))
    end
    return out[]
end

function connected_information(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    idxs = nothing,
    maximum_order::Union{Nothing, Integer} = nothing,
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    n_bins::Union{Nothing, Integer} = nothing,
)::Vector{Float64}
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nd + nc) : length(iv)
    mo = maximum_order === nothing ? d : Int(maximum_order)
    out = Vector{Float64}(undef, max(mo - 1, 0))
    len_ref = Ref{Csize_t}(0)
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_connected_information), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Csize_t, Bool, Csize_t, Ptr{Float64}, Ref{Csize_t}), db, nd, cb, nc, ns, ip, il, maximum_order !== nothing, maximum_order === nothing ? Csize_t(0) : Csize_t(maximum_order), String(continuous_estimator), Csize_t(k), n_bins !== nothing, n_bins === nothing ? Csize_t(0) : Csize_t(n_bins), isempty(out) ? C_NULL : out, len_ref))
    end
    return out[1:Int(len_ref[])]
end

function generalized_information_decomposition(
    inputs,
    discrete_posterior::AbstractMatrix{<:Integer},
    continuous_posterior::AbstractMatrix{<:Real},
    discrete_prior::AbstractMatrix{<:Integer},
    continuous_prior::AbstractMatrix{<:Real};
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
)
    inp = _idx0(inputs)
    dp, nd, cp, nc, npost = _check_mixed(discrete_posterior, continuous_posterior)
    dq, nd2, cq, nc2, nprior = _check_mixed(discrete_prior, continuous_prior)
    (nd == nd2 && nc == nc2) || throw(ArgumentError("posterior and prior must have identical variable counts"))
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    _check(ccall(_sym(:nthwise_mixed_gid), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Int64}, Ptr{Float64}, Csize_t, Cstring, Csize_t, Ref{Ptr{Cvoid}}), inp, Csize_t(length(inp)), dp, nd, cp, nc, npost, dq, cq, nprior, String(continuous_estimator), Csize_t(k), ref))
    return _extract_decomp(ref[])
end

representational_complexity(avg::AbstractDict; comparator = min)::Float64 =
    _representational_complexity(avg; comparator = comparator)

function alpha_synergistic_entropy(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real},
    alpha::Integer;
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    seed::Integer = 0,
)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    avg = Ref{Float64}(0.0)
    loc = Vector{Float64}(undef, Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_alpha_synergistic_entropy), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Csize_t, Bool, Csize_t, Cstring, Cstring, Csize_t, UInt64, Ref{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, ip, il, Csize_t(alpha), num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), String(continuous_estimator), Csize_t(k), UInt64(seed), avg, loc))
    end
    return (local_values = loc, avg = avg[])
end

function partial_entropy_spectra(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    seed::Integer = 0,
)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nd + nc) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_partial_entropy_spectra), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Cstring, Csize_t, UInt64, Ptr{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, ip, il, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), String(continuous_estimator), Csize_t(k), UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_kullback_leibler_spectra(
    discrete_posterior::AbstractMatrix{<:Integer},
    continuous_posterior::AbstractMatrix{<:Real},
    discrete_prior::AbstractMatrix{<:Integer},
    continuous_prior::AbstractMatrix{<:Real};
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    seed::Integer = 0,
)
    dp, nd, cp, nc, npost = _check_mixed(discrete_posterior, continuous_posterior)
    dq, nd2, cq, nc2, nprior = _check_mixed(discrete_prior, continuous_prior)
    (nd == nd2 && nc == nc2) || throw(ArgumentError("posterior and prior must have identical variable counts"))
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nd + nc) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(npost))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_partial_kl_spectra), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Int64}, Ptr{Float64}, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Cstring, Csize_t, UInt64, Ptr{Float64}, Ptr{Float64}), dp, nd, cp, nc, npost, dq, cq, nprior, ip, il, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), String(continuous_estimator), Csize_t(k), UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, npost), avg = avg)
end

function partial_total_correlation_spectra(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    idxs = nothing,
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    seed::Integer = 0,
)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    iv, ip, il = _idx0_opt(idxs)
    d = idxs === nothing ? Int(nd + nc) : length(iv)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    GC.@preserve iv begin
        _check(ccall(_sym(:nthwise_mixed_partial_tc_spectra), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Bool, Csize_t, Cstring, Cstring, Csize_t, UInt64, Ptr{Float64}, Ptr{Float64}), db, nd, cb, nc, ns, ip, il, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), String(continuous_estimator), Csize_t(k), UInt64(seed), avg, loc))
    end
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function partial_information_spectra(
    inputs,
    target,
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    num_samples::Union{Nothing, Integer} = nothing,
    definition::AbstractString = "min",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
    seed::Integer = 0,
)
    inp, tgt = _idx0(inputs), _idx0(target)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    d = length(inp)
    avg = Vector{Float64}(undef, d)
    loc = Vector{Float64}(undef, d * Int(ns))
    _check(ccall(_sym(:nthwise_mixed_partial_info_spectra), Int32, (Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Bool, Csize_t, Cstring, Cstring, Csize_t, UInt64, Ptr{Float64}, Ptr{Float64}), inp, Csize_t(d), tgt, Csize_t(length(tgt)), db, nd, cb, nc, ns, num_samples !== nothing, num_samples === nothing ? Csize_t(0) : Csize_t(num_samples), String(definition), String(continuous_estimator), Csize_t(k), UInt64(seed), avg, loc))
    return (local_values = _from_rm2(loc, d, ns), avg = avg)
end

function information_decay(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
)::Matrix{Float64}
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nd + nc) : length(tv)
    out = Vector{Float64}(undef, n_out * length(lg))
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_mixed_decay), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Csize_t, Ptr{Float64}), db, nd, cb, nc, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(continuous_estimator), Csize_t(k), out))
    end
    return _from_rm2(out, n_out, length(lg))
end

function information_impact(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    horizon::AbstractString = "infinite",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
)
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    ref = Ref{Ptr{Cvoid}}(C_NULL)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_mixed), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Cstring, Csize_t, Ref{Ptr{Cvoid}}), db, nd, cb, nc, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(horizon), String(continuous_estimator), Csize_t(k), ref))
    end
    return _extract_impact_result(ref[])
end

function asymptotic_information(
    discrete_vars::AbstractMatrix{<:Integer},
    continuous_vars::AbstractMatrix{<:Real};
    lags = 1:16,
    target_idxs = nothing,
    source_idxs = nothing,
    mode::AbstractString = "node_to_system",
    model::AbstractString = "double_exp",
    continuous_estimator::AbstractString = "gaussian",
    k::Integer = 3,
)::Vector{Float64}
    db, nd, cb, nc, ns = _check_mixed(discrete_vars, continuous_vars)
    lg = Csize_t.(collect(lags))
    tv, tp, tl = _idx0_opt(target_idxs)
    sv, sp, sl = _idx0_opt(source_idxs)
    n_out = target_idxs === nothing ? Int(nd + nc) : length(tv)
    out = Vector{Float64}(undef, n_out)
    GC.@preserve tv sv begin
        _check(ccall(_sym(:nthwise_impact_mixed_asymptotic), Int32, (Ptr{Int64}, Csize_t, Ptr{Float64}, Csize_t, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Ptr{Csize_t}, Csize_t, Cstring, Cstring, Cstring, Csize_t, Ptr{Float64}), db, nd, cb, nc, ns, lg, Csize_t(length(lg)), tp, tl, sp, sl, String(mode), String(model), String(continuous_estimator), Csize_t(k), out))
    end
    return out
end

export shannon_entropy,
    conditional_entropy,
    mutual_information,
    conditional_mutual_information,
    kullback_leibler_divergence,
    total_correlation,
    dual_total_correlation,
    s_information,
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
    shannon_entropy_rate,
    mutual_information_rate,
    total_correlation_rate,
    dual_total_correlation_rate,
    s_information_rate,
    o_information_rate,
    information_decay,
    information_impact,
    asymptotic_information

end # module Mixed
