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
    partial_entropy_decomposition,
    partial_information_decomposition,
    integrated_information_decomposition,
    idep_partial_information_decomposition,
    shannon_entropy_rate,
    total_correlation_rate,
    dual_total_correlation_rate,
    s_information_rate,
    o_information_rate

end # module Mixed
